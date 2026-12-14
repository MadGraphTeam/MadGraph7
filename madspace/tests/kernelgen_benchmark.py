"""Throughput of the kernelgen kernels against the hand-written ones.

Usage: python kernelgen_benchmark.py [--rounds 3] [--batch 65536] [--out file.json]

Each kernel runs as a one-instruction madspace function on one thread. Every
(SIMD mode, MADSPACE_KERNELGEN) pair is a separate process, and the processes
of the two kernel versions alternate, round after round. Inputs are passed with
batch stride one, the internal layout, so that no copy is timed.
"""

import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

# kernels whose backward pass is timed, besides the madnis ones
TIMED_BACKWARD = {
    "rqs_find_bin", "rqs_forward", "rqs_inverse", "softmax", "softmax_prior",
    "reduce_product", "mul", "relu", "leaky_relu", "elu", "gelu", "sigmoid",
    "softplus", "scaled_tanh",
}  # fmt: skip


def worker(batch, repeats, kernels):
    import torch
    from kernelgen_cases import (
        REGISTRY,
        base_name,
        madspace_function,
        make_inputs,
        tensor_inputs,
    )

    import madspace as ms
    from madspace.torch import FunctionModule

    placed_count = [0]

    def placed(arr):
        # a copy at a few cache lines into its block, as the madspace CPU
        # allocator staggers tensors: page-aligned inputs all fall into the same
        # L1 cache sets, which makes kernels up to 2x slower by chance
        placed_count[0] += 1
        offset = 8 * (placed_count[0] % 64)
        block = torch.empty(arr.size + offset, dtype=torch.from_numpy(arr).dtype)
        t = block[offset:].view(arr.shape)
        t.copy_(torch.from_numpy(arr))
        return t

    def batch_minor(arr, single):
        if single:
            return torch.tensor(arr)
        if arr.ndim == 1:
            return placed(np.ascontiguousarray(arr))
        # (batch, ...) view on (..., batch) storage: batch stride one
        t = placed(np.ascontiguousarray(np.moveaxis(arr, 0, -1)))
        return t.permute(arr.ndim - 1, *range(arr.ndim - 1))

    context = ms.Context(ms.cpu_device(), 1)
    results = {}
    for kernel in kernels:
        kdef = REGISTRY[kernel]
        args = make_inputs(kernel, batch)
        inputs = [batch_minor(args[n], t.single) for n, t in tensor_inputs(kdef)]
        runtime = ms.FunctionRuntime(madspace_function(kernel, args), context)
        runtime.call(inputs)
        times = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            runtime.call(inputs)
            times.append(time.perf_counter() - t0)
        results[kernel] = float(np.median(times)) / batch * 1e9
        if kernel.startswith("madnis_") or base_name(kernel) in TIMED_BACKWARD:
            module = FunctionModule(madspace_function(kernel, args), context)
            grad_inputs = [
                x.clone().requires_grad_(x.is_floating_point()) for x in inputs
            ]
            times = []
            for i in range(repeats + 1):
                outs = module(*grad_inputs)
                outs = outs if isinstance(outs, (tuple, list)) else (outs,)
                grads = [torch.ones_like(o) for o in outs]
                t0 = time.perf_counter()
                torch.autograd.backward(outs, grads)
                if i:
                    times.append(time.perf_counter() - t0)
            results[f"{kernel}:backward"] = float(np.median(times)) / batch * 1e9
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--batch", type=int, default=65536)
    parser.add_argument("--repeats", type=int, default=15)
    parser.add_argument("--modes", default="scalar,simd_128")
    # MADSPACE_KERNELGEN values: 0 hand-written, 1 generated
    parser.add_argument("--variants", default="0,1")
    parser.add_argument("--out")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--kernels", help="comma-separated subset of the kernels")
    args = parser.parse_args()

    from kernelgen_cases import KERNELS

    kernels = args.kernels.split(",") if args.kernels else KERNELS
    if args.worker:
        print(json.dumps(worker(args.batch, args.repeats, kernels)))
        return

    runs = {}
    for _ in range(args.rounds):
        for mode in args.modes.split(","):
            for kg in args.variants.split(","):
                env = dict(os.environ, MADSPACE_SIMD_MODE=mode, MADSPACE_KERNELGEN=kg)
                cmd = [sys.executable, __file__, "--worker", "--batch", str(args.batch),
                       "--repeats", str(args.repeats)]  # fmt: skip
                if args.kernels:
                    cmd += ["--kernels", args.kernels]
                out = subprocess.run(
                    cmd, env=env, check=True, capture_output=True, text=True
                )
                for kernel, ns in json.loads(out.stdout.splitlines()[-1]).items():
                    runs.setdefault((mode, kernel), {}).setdefault(kg, []).append(ns)

    variants = args.variants.split(",")
    table = []
    for (mode, kernel), r in sorted(runs.items()):
        row = dict(mode=mode, kernel=kernel)
        for kg in variants:
            row[f"ns_{kg}"] = min(r[kg])
            row[f"ratio_{kg}"] = min(r[kg]) / min(r["0"])
        table.append(row)
    for mode in args.modes.split(","):
        rows = [t for t in table if t["mode"] == mode]
        print(f"\n{mode}: ns/event, best of {args.rounds} rounds, batch {args.batch}")
        head = " ".join(f"{'ns_' + kg:>8s}" for kg in variants)
        ratios = " ".join(f"{kg + '/0':>7s}" for kg in variants[1:])
        print(f"{'kernel':45s} {head} {ratios}")
        for t in rows:
            ns = " ".join(f"{t['ns_' + kg]:8.2f}" for kg in variants)
            rt = " ".join(f"{t['ratio_' + kg]:7.3f}" for kg in variants[1:])
            print(f"{t['kernel']:45s} {ns} {rt}")
        for kg in variants[1:]:
            ratio = np.array([t[f"ratio_{kg}"] for t in rows])
            print(f"geometric mean {kg}/0: {np.exp(np.log(ratio).mean()):.3f}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(table, f, indent=1)


if __name__ == "__main__":
    main()

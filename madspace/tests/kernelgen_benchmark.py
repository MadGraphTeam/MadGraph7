"""Throughput of the kernels of the instructions ported to kernelgen, in one
madspace installation or compared between several (e.g. one from before the
hand-written kernels were removed).

Usage: python kernelgen_benchmark.py [--rounds 3] [--batch 65536] [--out file.json]
                                    [--device cpu|cuda] [--installs dir0,dir1]

Each kernel runs as a one-instruction madspace function on one thread, or on
the GPU with --device cuda (the SIMD modes then do not matter: use one). Every
(SIMD mode, installation) pair is a separate process, and the processes of the
installations alternate, round after round; ratios are relative to the first.
--installs: directories put in front of PYTHONPATH, empty for the environment's
madspace. Inputs are passed with batch stride one, the internal layout, so that
no copy is timed.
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


def _keep_cuda_pool():
    """Keeps the memory that cudaFreeAsync returns to the default pool of the
    device: by default the pool gives it back at every synchronization, and the
    next cudaMallocAsync maps it again, which takes longer (0.4 to 3 ms for the
    outputs of a batch of 10^6) and varies more from one process to the next
    than most kernels take."""
    import ctypes

    cuda = ctypes.CDLL("libcuda.so.1")
    pool = ctypes.c_void_p()
    if cuda.cuDeviceGetDefaultMemPool(ctypes.byref(pool), 0) != 0:
        raise RuntimeError("cuDeviceGetDefaultMemPool failed")
    threshold = ctypes.c_uint64(2**64 - 1)
    release_threshold = 4  # CU_MEMPOOL_ATTR_RELEASE_THRESHOLD
    if cuda.cuMemPoolSetAttribute(pool, release_threshold, ctypes.byref(threshold)):
        raise RuntimeError("cuMemPoolSetAttribute failed")


def worker(batch, repeats, kernels, device="cpu", keep_pool=True):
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
            return torch.tensor(arr, device=device)
        if arr.ndim == 1:
            t = placed(np.ascontiguousarray(arr))
        else:
            # (batch, ...) view on (..., batch) storage: batch stride one
            t = placed(np.ascontiguousarray(np.moveaxis(arr, 0, -1)))
            t = t.permute(arr.ndim - 1, *range(arr.ndim - 1))
        if device == "cpu":
            return t
        out = torch.empty_strided(t.shape, t.stride(), dtype=t.dtype, device=device)
        return out.copy_(t)

    on_gpu = device != "cpu"

    def sync():
        if on_gpu:
            torch.cuda.synchronize()

    if on_gpu:
        context = ms.Context(ms.cuda_device())
        if keep_pool:
            _keep_cuda_pool()
        # the first kernels of a process ran up to 1.5x slower without it
        # (clocks), whichever version came first
        x = torch.rand(2048, 2048, device=device)
        t0 = time.perf_counter()
        while time.perf_counter() - t0 < 1.0:
            x = torch.tanh(x @ x)
        sync()
    else:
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
            sync()
            t0 = time.perf_counter()
            runtime.call(inputs)
            sync()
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
                sync()
                t0 = time.perf_counter()
                torch.autograd.backward(outs, grads)
                sync()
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
    parser.add_argument("--installs", default="")
    parser.add_argument("--out")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--kernels", help="comma-separated subset of the kernels")
    parser.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    # GPU: time the allocation of the outputs too, as the pool releases memory at
    # every synchronization by default (see _keep_cuda_pool)
    parser.add_argument("--release-pool", action="store_true")
    args = parser.parse_args()

    from kernelgen_cases import KERNELS

    kernels = args.kernels.split(",") if args.kernels else KERNELS
    if args.worker:
        result = worker(
            args.batch, args.repeats, kernels, args.device, not args.release_pool
        )
        print(json.dumps(result))
        return

    installs = args.installs.split(",")
    variants = [str(i) for i in range(len(installs))]
    runs = {}
    for _ in range(args.rounds):
        for mode in args.modes.split(","):
            for kg, install in zip(variants, installs):
                env = dict(os.environ, MADSPACE_SIMD_MODE=mode)
                if install:
                    path = os.environ.get("PYTHONPATH")
                    env["PYTHONPATH"] = install + (os.pathsep + path if path else "")
                cmd = [sys.executable, __file__, "--worker", "--batch", str(args.batch),
                       "--repeats", str(args.repeats), "--device", args.device]  # fmt: skip
                if args.release_pool:
                    cmd.append("--release-pool")
                if args.kernels:
                    cmd += ["--kernels", args.kernels]
                out = subprocess.run(
                    cmd, env=env, check=True, capture_output=True, text=True
                )
                for kernel, ns in json.loads(out.stdout.splitlines()[-1]).items():
                    runs.setdefault((mode, kernel), {}).setdefault(kg, []).append(ns)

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

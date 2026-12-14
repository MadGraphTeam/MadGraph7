"""Throughput of whole phase-space mappings (forward and inverse functions) in
two madspace installations, e.g. one from before the hand-written kernels were
removed. Usage: python kernelgen_mapping_benchmark.py <batch> <repeats>
<install 0> <install 1>, from outside the repo, the installs directories put in
front of PYTHONPATH. Each (SIMD mode, installation) pair runs in its own
process; rounds alternate.
"""

import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def worker(batch, repeats):
    import torch

    import madspace as ms

    sys.path.insert(0, HERE)
    from kernelgen_mappings import MAPPINGS

    ctx = ms.Context(ms.cpu_device(), 1)
    torch.manual_seed(0)
    res = {}
    for name, make in MAPPINGS.items():
        m = make()
        r = torch.rand(batch, m.random_dim(), dtype=torch.float64)
        p, x1, x2, _ = m.map_forward([r], [])
        for direction, fn, inputs in [
            ("forward", m.forward_function(), [r]),
            ("inverse", m.inverse_function(), [p, x1, x2]),
        ]:
            rt = ms.FunctionRuntime(fn, ctx)
            rt.call(inputs)
            ts = []
            for _ in range(repeats):
                t0 = time.perf_counter()
                rt.call(inputs)
                ts.append(time.perf_counter() - t0)
            res[f"{name}:{direction}"] = float(np.median(ts)) / batch * 1e9
    return res


def main():
    if sys.argv[1] == "--worker":
        print(json.dumps(worker(int(sys.argv[2]), int(sys.argv[3]))))
        return
    batch, rounds, repeats = int(sys.argv[1]), 3, int(sys.argv[2])
    installs = sys.argv[3:5]
    runs = {}
    for _ in range(rounds):
        for mode in ("scalar", "simd_128"):
            for kg, install in zip(("0", "1"), installs):
                path = os.environ.get("PYTHONPATH")
                env = dict(
                    os.environ,
                    MADSPACE_SIMD_MODE=mode,
                    PYTHONPATH=install + (os.pathsep + path if path else ""),
                )
                out = subprocess.run(
                    [sys.executable, __file__, "--worker", str(batch), str(repeats)],
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                for k, ns in json.loads(out.stdout.splitlines()[-1]).items():
                    runs.setdefault((mode, k), {}).setdefault(kg, []).append(ns)
    for mode in ("scalar", "simd_128"):
        print(
            f"\n{mode}, batch {batch}: ns/event (best of {rounds})   install 0  "
            "install 1  1/0"
        )
        rat = []
        for (md, k), r in sorted(runs.items()):
            if md != mode:
                continue
            a, b = min(r["0"]), min(r["1"])
            rat.append(b / a)
            print(f"  {k:24s} {a:8.1f} {b:8.1f} {b / a:7.3f}")
        print(f"  geometric mean {np.exp(np.mean(np.log(rat))):.3f}")


main()

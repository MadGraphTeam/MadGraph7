"""The cut kernels over a vector of observables.

cut_all / cut_any apply one window [min, max] (two scalars, as the instruction
set declares them) to every observable of a vector: all of them inside, or at
least one inside. A kernel that took the bounds as FIn<T, 1> would make the
runtime build a 2-dimensional view of a 1-dimensional tensor from unset shape
and stride entries, so min[i] would read out of bounds (a memory fault on HIP,
silently min[0] on CPU and CUDA). kernelgen/generate.py (check_signature) now
rejects such a mismatch when the kernels are generated.
"""

import torch
from madspace_testing import default_context

import madspace as ms

N_OBS = 4
LOW, HIGH = 1.0, 2.0

# rows: all inside, one outside below, one outside above, all outside, on the
# edges (inside: the window is closed)
OBS = torch.tensor(
    [
        [1.2, 1.5, 1.9, 1.1],
        [0.5, 1.5, 1.9, 1.1],
        [1.2, 1.5, 2.5, 1.1],
        [0.1, 3.0, 2.5, 0.9],
        [1.0, 2.0, 1.0, 2.0],
    ]
)


def run_cuts():
    fb = ms.FunctionBuilder(
        ms.NamedTypes([("obs", ms.batch_float_array(N_OBS))]),
        ms.NamedTypes([("all", ms.batch_float), ("any", ms.batch_float)]),
    )
    obs = fb.input(0)
    fb.output(0, fb.cut_all(obs, LOW, HIGH))
    fb.output(1, fb.cut_any(obs, LOW, HIGH))
    runtime = ms.FunctionRuntime(fb.function(), default_context())
    return [torch.from_dlpack(t) for t in runtime.call([OBS])]


def test_cut_all_and_any_apply_one_window_to_every_observable():
    cut_all, cut_any = run_cuts()
    inside = (OBS >= LOW) & (OBS <= HIGH)
    torch.testing.assert_close(cut_all, inside.all(dim=1).double(), rtol=0, atol=0)
    torch.testing.assert_close(cut_any, inside.any(dim=1).double(), rtol=0, atol=0)

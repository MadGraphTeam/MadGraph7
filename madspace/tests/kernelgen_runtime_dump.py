"""Runs the kernelgen kernels through the madspace runtime and saves the outputs,
and the input grads of the differentiable ones, to an npz file. Run by
test_kernelgen.py once with MADSPACE_KERNELGEN=0 and once with =1."""

import sys

import numpy as np
import torch
from kernelgen_cases import (
    KERNELS,
    REGISTRY,
    madspace_function,
    make_inputs,
    run_madspace,
)

import madspace as ms
from madspace.torch import FunctionModule


# Memory layouts of the ellipsis inputs (n, extra..., event...): row-major,
# batch-minor and batch-minor with the extra dimensions last. They give extra
# loops in the scalar code, the extra dimensions merged into the batch and extra
# loops in the vector code.
def row_major(a):
    return torch.tensor(a)


def batch_minor(a):
    return torch.from_numpy(np.asfortranarray(a))


def batch_minor_extra_last(a):
    perm = (0, *range(2, a.ndim), 1)
    inv = np.argsort(perm)
    return torch.from_numpy(np.asfortranarray(a.transpose(perm))).permute(*inv)


LAYOUTS = {"c": row_major, "f": batch_minor, "x": batch_minor_extra_last}
DIFFERENTIABLE_MATH = {"add", "sub", "div", "sqrt", "square", "log", "pow"}

results = {}
for kernel in KERNELS:
    # odd batch size: the scalar code handles the last entries
    args = make_inputs(kernel, 1001)
    if REGISTRY[kernel].trace().ellipsis:
        for tag, layout in LAYOUTS.items():
            for name, value in run_madspace(kernel, args, layout=layout).items():
                results[f"{kernel}:{name}:{tag}"] = value
    else:
        for name, value in run_madspace(kernel, args).items():
            results[f"{kernel}:{name}"] = value
    if not kernel.startswith("madnis_") and kernel not in DIFFERENTIABLE_MATH:
        continue
    module = FunctionModule(madspace_function(kernel), ms.Context(ms.cpu_device(), 1))
    inputs = [
        torch.tensor(args[name], requires_grad=True)
        for name, _ in REGISTRY[kernel].inputs
    ]
    out = module(*inputs)
    grad = torch.linspace(-1.0, 2.0, out.numel(), dtype=torch.float64)
    out.backward(grad.reshape(out.shape))
    for (name, _), tensor in zip(REGISTRY[kernel].inputs, inputs):
        if tensor.grad is not None:
            results[f"{kernel}:{name}_grad"] = tensor.grad.numpy()

np.savez(sys.argv[1], **results)

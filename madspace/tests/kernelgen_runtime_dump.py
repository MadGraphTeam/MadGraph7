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

results = {}
for kernel in KERNELS:
    # odd batch size: the scalar code handles the last entries
    args = make_inputs(kernel, 1001)
    for name, value in run_madspace(kernel, args).items():
        results[f"{kernel}:{name}"] = value
    if not kernel.startswith("madnis_"):
        continue
    module = FunctionModule(madspace_function(kernel), ms.Context(ms.cpu_device(), 1))
    inputs = [
        torch.tensor(args[name], requires_grad=True)
        for name, _ in REGISTRY[kernel].inputs
    ]
    out = module(*inputs)
    out.backward(torch.linspace(-1.0, 2.0, len(out), dtype=torch.float64))
    for (name, _), tensor in zip(REGISTRY[kernel].inputs, inputs):
        if tensor.grad is not None:
            results[f"{kernel}:{name}_grad"] = tensor.grad.numpy()

np.savez(sys.argv[1], **results)

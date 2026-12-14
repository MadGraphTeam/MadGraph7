"""Runs the kernelgen kernels through the madspace runtime and saves the outputs,
and the input grads of the differentiable ones, to an npz file. Run by
test_kernelgen.py once with MADSPACE_KERNELGEN=0 and once with =1, on the
device of the second argument (cpu, default, or cuda)."""

import sys

import numpy as np
import torch
from kernelgen_cases import (
    ACTIVATIONS,
    device_context,
    KERNELS,
    REGISTRY,
    RQS32,
    base_name,
    madspace_function,
    make_inputs,
    run_madspace,
    tensor_inputs,
)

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
# kernels whose backward pass is compared, besides the madnis ones
DIFFERENTIABLE = {
    "add", "sub", "div", "sqrt", "square", "log", "pow", "rqs_find_bin",
    "rqs_forward", "rqs_inverse", "softmax", "softmax_prior", "reduce_product",
    "mul", "convert_float32", "convert_float64", *ACTIVATIONS, *RQS32, "gather",
    "select", "select_with_float32", "sample_discrete_probs_inverse",
}  # fmt: skip

device = sys.argv[2] if len(sys.argv) > 2 else "cpu"
results = {}
for kernel in KERNELS:
    # odd batch size: the scalar code handles the last entries
    args = make_inputs(kernel, 1001)
    if REGISTRY[kernel].trace().ellipsis:
        for tag, layout in LAYOUTS.items():
            outputs = run_madspace(kernel, args, layout=layout, device=device)
            for name, value in outputs.items():
                results[f"{kernel}:{name}:{tag}"] = value
    else:
        for name, value in run_madspace(kernel, args, device=device).items():
            results[f"{kernel}:{name}"] = value
    if not kernel.startswith("madnis_") and base_name(kernel) not in DIFFERENTIABLE:
        continue
    if kernel == "rqs_find_bin":
        # for an input clamped to 1 the hand-written backward adds the gradient
        # of cumwidth to the last bin too, which cumwidth does not depend on
        args = dict(args, input=np.clip(args["input"], 0.0, 0.999))
    module = FunctionModule(madspace_function(kernel, args), device_context(device))
    inputs = [
        torch.tensor(args[name], device=device, requires_grad=t.dtype in ("f", "s"))
        for name, t in tensor_inputs(REGISTRY[kernel])
    ]
    outs = module(*inputs)
    outs = outs if isinstance(outs, (tuple, list)) else (outs,)
    loss = 0.0
    for k, out in enumerate(outs):
        grad = torch.linspace(
            -1.0, 2.0 + k, out.numel(), dtype=out.dtype, device=device
        )
        loss = loss + (out * grad.reshape(out.shape)).sum()
    loss.backward()
    for (name, _), tensor in zip(tensor_inputs(REGISTRY[kernel]), inputs):
        if tensor.grad is not None:
            results[f"{kernel}:{name}_grad"] = tensor.grad.cpu().numpy()

np.savez(sys.argv[1], **results)

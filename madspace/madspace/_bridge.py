"""Helpers shared by the JAX and TensorFlow interfaces: output shapes of a
Function and its forward and backward calls on DLPack-compatible arrays."""

import numpy as np

from . import _madspace_py_loader as me

_NUMPY_DTYPES = {
    me.DataType.float64: np.dtype(np.float64),
    me.DataType.float32: np.dtype(np.float32),
    me.DataType.int32: np.dtype(np.int32),
}


def numpy_dtype(dtype: me.DataType) -> np.dtype:
    try:
        return _NUMPY_DTYPES[dtype]
    except KeyError:
        raise TypeError(f"arguments of type {dtype} are not supported") from None


def batch_size(function: me.Function, shapes: list[tuple[int, ...]]) -> int:
    """The batch size of the arguments: the leading dimension of the first
    input with the batch dimension of the function."""
    for value, shape in zip(function.inputs, shapes):
        if value.type.batch_size == me.batch_size:
            return shape[0]
    raise ValueError("the function has no input with a batch dimension")


def output_specs(
    function: me.Function, shapes: list[tuple[int, ...]]
) -> list[tuple[tuple[int, ...], np.dtype]]:
    """Shape and dtype of every output, for inputs of the given shapes."""
    specs = []
    for value in function.outputs:
        t = value.type
        if t.batch_size == me.batch_size:
            lead = batch_size(function, shapes)
        elif t.batch_size == me.BatchSize.one:
            lead = 1
        else:
            raise ValueError(
                "outputs with a batch size other than that of the inputs are not "
                "supported"
            )
        specs.append(((lead, *t.shape), numpy_dtype(t.dtype)))
    return specs


def input_dtypes(function: me.Function) -> list[np.dtype]:
    return [numpy_dtype(value.type.dtype) for value in function.inputs]


# instructions that draw from the runtime's random number generator
_RANDOM_INSTRUCTIONS = {"random", "random_int", "unweight"}


def check_gradients(function: me.Function):
    """The backward pass evaluates the function again, which would draw new
    random numbers: refuse such functions."""
    if any(c.instruction.name in _RANDOM_INSTRUCTIONS for c in function.instructions):
        raise NotImplementedError(
            "gradients of functions that draw random numbers are only available "
            "through madspace.torch, which keeps the state of the forward pass"
        )


def differentiable_inputs(function: me.Function) -> list[bool]:
    return [dtype.kind == "f" for dtype in input_dtypes(function)]


def forward(runtime: me.FunctionRuntime, args: list) -> list:
    """The outputs, as madspace tensors (DLPack producers)."""
    return runtime.call(list(args))


def backward(
    runtime: me.FunctionRuntime,
    function: me.Function,
    args: list,
    output_grads: list,
) -> list:
    """Input grads for the given output grads, as madspace tensors, None where
    an input has none. The forward pass runs again, so that no state is kept
    between the calls."""
    check_gradients(function)
    requires_grad = differentiable_inputs(function)
    _, saved, eval_grad = runtime.call_with_grad(list(args), requires_grad)
    input_grads, _ = runtime.call_backward(list(output_grads), saved, eval_grad)
    return [
        grad if wanted else None for grad, wanted in zip(input_grads, requires_grad)
    ]

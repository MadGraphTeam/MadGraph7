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


def differentiable_inputs(function: me.Function) -> list[bool]:
    return [dtype.kind == "f" for dtype in input_dtypes(function)]


def forward(runtime: me.FunctionRuntime, args: list) -> list:
    """The outputs, as madspace tensors (DLPack producers)."""
    return runtime.call(list(args))


class GradState:
    """The state the backward pass needs, passed from the forward pass through
    the framework as extra arrays (residuals), like the torch interface keeps it
    on its autograd context: no second forward pass, so functions drawing random
    numbers get the gradients of the events they returned.

    Every local of the function with a static type is a residual array; those
    the forward pass did not keep are zeros. Which locals are kept, and the
    instructions whose gradients are evaluated, depend only on the function,
    so they are recorded on the first call and checked on later ones."""

    def __init__(self, function: me.Function):
        self.function = function
        self.requires_grad = differentiable_inputs(function)
        self.locals = []  # (local index, batched, shape, dtype)
        for index, value in enumerate(function.locals):
            t = value.type
            if t.batch_size not in (me.batch_size, me.BatchSize.one):
                continue
            try:
                dtype = numpy_dtype(t.dtype)
            except TypeError:
                continue
            self.locals.append((index, t.batch_size == me.batch_size, t.shape, dtype))
        self._kept = None
        self._eval_grad = None

    def specs(self, shapes: list[tuple[int, ...]]):
        """Shape and dtype of every residual, for inputs of the given shapes.
        Residuals are transposed: madspace stores tensors batch-minor, so the
        copies into and out of the framework need no transposition."""
        batch = batch_size(self.function, shapes)
        return [
            ((batch if batched else 1, *shape)[::-1], dtype)
            for _, batched, shape, dtype in self.locals
        ]

    def forward(self, runtime: me.FunctionRuntime, args: list, shapes: list):
        """Outputs (madspace tensors) and residuals (numpy arrays, see specs)
        for arguments of the given shapes."""
        outputs, saved, eval_grad = runtime.call_with_grad(
            list(args), self.requires_grad
        )
        static = {index for index, *_ in self.locals}
        kept = [i for i, local in enumerate(saved) if local is not None]
        if any(i not in static for i in kept):
            raise NotImplementedError(
                "gradients of functions whose batch size changes inside are only "
                "available through madspace.torch"
            )
        if self._kept is None:
            self._kept, self._eval_grad = kept, list(eval_grad)
        elif kept != self._kept or list(eval_grad) != self._eval_grad:
            raise RuntimeError("the state kept for the backward pass changed")
        batch = batch_size(self.function, shapes)
        residuals = []
        for index, batched, shape, dtype in self.locals:
            local = saved[index]
            if local is None:
                residuals.append(
                    np.zeros((batch if batched else 1, *shape)[::-1], dtype)
                )
            else:
                residuals.append(np.ascontiguousarray(np.from_dlpack(local).T))
        return outputs, residuals

    def backward(
        self, runtime: me.FunctionRuntime, residuals: list, output_grads: list
    ) -> list:
        """Input grads for the given output grads, as madspace tensors, None
        where an input has none. Residuals: CPU arrays as returned by forward."""
        if self._kept is None:
            raise RuntimeError("backward pass before a forward pass")
        saved = [None] * len(self.function.locals)
        kept = set(self._kept)
        for (index, *_), residual in zip(self.locals, residuals):
            if index in kept:
                saved[index] = np.asarray(residual).T
        input_grads, _ = runtime.call_backward(
            list(output_grads), saved, self._eval_grad
        )
        return [
            grad if wanted else None
            for grad, wanted in zip(input_grads, self.requires_grad)
        ]

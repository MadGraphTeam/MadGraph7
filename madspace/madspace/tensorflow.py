"""Calling madspace functions from TensorFlow, differentiable with
tf.GradientTape and usable inside tf.function.

Inputs go to madspace through DLPack. Results come back through NumPy:
madspace stores tensors batch-minor, which the DLPack import of TensorFlow
does not accept, so this interface runs on the CPU only for now. Gradients are
taken with respect to the inputs; the state the backward pass needs is passed
to it as extra tensors, so functions drawing random numbers get the gradients
of the events they returned.
Trainable globals of the function (e.g. network weights) get no gradients
here, use madspace.torch.FunctionModule for those."""

import numpy as np
import tensorflow as tf

from . import _bridge
from . import _madspace_py_loader as me


class _DLPackTensor:
    """An eager TensorFlow tensor seen through the DLPack protocol, which
    TensorFlow tensors do not implement themselves."""

    def __init__(self, tensor: tf.Tensor):
        self.tensor = tensor

    def __dlpack__(self, stream=None, **kwargs):
        return tf.experimental.dlpack.to_dlpack(self.tensor)

    def __dlpack_device__(self):
        spec = tf.DeviceSpec.from_string(self.tensor.device)
        if spec.device_type == "GPU":
            return (2, spec.device_index or 0)  # kDLCUDA
        return (1, 0)  # kDLCPU


def _to_tf(tensor) -> tf.Tensor:
    """A madspace tensor as a TensorFlow tensor (a row-major copy)."""
    if tensor.__dlpack_device__()[0] != 1:  # kDLCPU
        raise NotImplementedError("the TensorFlow interface runs on the CPU only")
    return tf.convert_to_tensor(np.ascontiguousarray(np.from_dlpack(tensor)))


class TensorFlowFunction:
    """A madspace Function as a differentiable TensorFlow function. Called with
    one tensor per function input, it returns one tensor, or a tuple of tensors
    if the function has several outputs.

    TensorFlow does not tell a function whether a gradient tape records it, so
    every call keeps the state of the backward pass. With differentiable=False
    the calls skip that (for inference), and taking a gradient raises."""

    def __init__(
        self,
        function: me.Function,
        context: me.Context | None = None,
        differentiable: bool = True,
    ):
        self.function = function
        self.differentiable = differentiable
        self.runtime = (
            me.FunctionRuntime(function)
            if context is None
            else me.FunctionRuntime(function, context)
        )
        self._in_dtypes = [
            tf.as_dtype(dtype) for dtype in _bridge.input_dtypes(function)
        ]
        self._differentiable = _bridge.differentiable_inputs(function)
        self._grad_state = _bridge.GradState(function)

    def __call__(self, *args):
        if len(args) != len(self._in_dtypes):
            raise ValueError(
                f"expected {len(self._in_dtypes)} arguments, got {len(args)}"
            )
        args = [
            tf.convert_to_tensor(arg, dtype=dtype)
            for arg, dtype in zip(args, self._in_dtypes)
        ]
        outputs = self._apply(*args)
        return outputs[0] if len(outputs) == 1 else tuple(outputs)

    def _apply(self, *args):
        @tf.custom_gradient
        def apply(*args):
            if not self.differentiable:
                return self._forward_only(args), self._no_grad
            outputs, residuals = self._forward(args)

            def grad(*output_grads):
                return self._backward(args, residuals, output_grads)

            return outputs, grad

        return apply(*args)

    @staticmethod
    def _no_grad(*output_grads):
        raise RuntimeError(
            "TensorFlowFunction created with differentiable=False has no gradients"
        )

    def _forward_only(self, args):
        """Outputs, without the state of a backward pass."""

        def host(*host_args):
            outputs = _bridge.forward(
                self.runtime, [_DLPackTensor(arg) for arg in host_args]
            )
            return [_to_tf(out) for out in outputs]

        dtypes = [
            tf.as_dtype(_bridge.numpy_dtype(value.type.dtype))
            for value in self.function.outputs
        ]
        results = tf.py_function(host, list(args), dtypes)
        if all(arg.shape.is_fully_defined() for arg in args):
            shapes = [tuple(arg.shape) for arg in args]
            for result, (shape, _) in zip(
                results, _bridge.output_specs(self.function, shapes)
            ):
                result.set_shape(shape)
        return results

    def _forward(self, args):
        """Outputs and the residuals of the backward pass."""
        static = all(arg.shape.is_fully_defined() for arg in args)
        n_out = len(self.function.outputs)

        def host(*host_args):
            shapes = [tuple(arg.shape) for arg in host_args]
            outputs, residuals = self._grad_state.forward(
                self.runtime, [_DLPackTensor(arg) for arg in host_args], shapes
            )
            return [_to_tf(out) for out in outputs] + [
                tf.convert_to_tensor(res) for res in residuals
            ]

        dtypes = [
            tf.as_dtype(_bridge.numpy_dtype(value.type.dtype))
            for value in self.function.outputs
        ] + [tf.as_dtype(dtype) for *_, dtype in self._grad_state.locals]
        results = tf.py_function(host, list(args), dtypes)
        if static:
            shapes = [tuple(arg.shape) for arg in args]
            specs = _bridge.output_specs(self.function, shapes)
            specs += self._grad_state.specs(shapes)
            for result, (shape, _) in zip(results, specs):
                result.set_shape(shape)
        return results[:n_out], results[n_out:]

    def _backward(self, args, residuals, output_grads):
        float_args = [arg for arg, wanted in zip(args, self._differentiable) if wanted]
        n_grads = len(output_grads)
        # unconnected outputs come as None: madspace takes zeros there
        output_grads = [
            tf.zeros_like(out) if grad is None else grad
            for out, grad in zip(self._forward_shapes(args), output_grads)
        ]

        n_res = len(residuals)

        def host(*host_args):
            grads = self._grad_state.backward(
                self.runtime,
                [r.numpy() for r in host_args[n_grads : n_grads + n_res]],
                [_DLPackTensor(g) for g in host_args[:n_grads]],
            )
            result = []
            host_inputs = host_args[n_grads + n_res :]
            for arg, grad, wanted in zip(host_inputs, grads, self._differentiable):
                if not wanted:
                    continue
                if grad is None:
                    result.append(tf.zeros_like(arg))
                else:
                    result.append(tf.reshape(_to_tf(grad), tf.shape(arg)))
            return result

        float_grads = iter(
            tf.py_function(
                host,
                [*output_grads, *residuals, *args],
                [arg.dtype for arg in float_args],
            )
        )
        grads = []
        for arg, wanted in zip(args, self._differentiable):
            if wanted:
                grad = next(float_grads)
                grad.set_shape(arg.shape)
                grads.append(grad)
            else:
                grads.append(None)
        return grads

    def _forward_shapes(self, args):
        """Zero tensors of the output shapes and dtypes, for missing grads."""
        lead = None
        for value, arg in zip(self.function.inputs, args):
            if value.type.batch_size == me.batch_size:
                lead = tf.shape(arg)[0]
                break
        zeros = []
        for value in self.function.outputs:
            t = value.type
            first = lead if t.batch_size == me.batch_size else 1
            zeros.append(
                tf.zeros(
                    tf.concat([[first], tf.constant(list(t.shape), tf.int32)], 0),
                    tf.as_dtype(_bridge.numpy_dtype(t.dtype)),
                )
            )
        return zeros

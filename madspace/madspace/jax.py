"""Calling madspace functions from JAX, differentiable with jax.grad and
usable under jax.jit.

The function runs on the host through jax.pure_callback: arrays on an
accelerator are copied to the CPU and back. Gradients are taken with respect
to the inputs; the state the backward pass needs is passed to it as residual
arrays, so functions drawing random numbers get the gradients of the events
they returned. Trainable
globals of the function (e.g. network weights) get no gradients here, use
madspace.torch.FunctionModule for those."""

import jax
import jax.numpy as jnp
import numpy as np

from . import _bridge
from . import _madspace_py_loader as me


class JaxFunction:
    """A madspace Function as a differentiable JAX function. Called with one
    array per function input, it returns one array, or a tuple of arrays if the
    function has several outputs."""

    def __init__(self, function: me.Function, context: me.Context | None = None):
        self.function = function
        self.runtime = (
            me.FunctionRuntime(function)
            if context is None
            else me.FunctionRuntime(function, context)
        )
        self._in_dtypes = _bridge.input_dtypes(function)
        out_dtypes = [_bridge.numpy_dtype(v.type.dtype) for v in function.outputs]
        uses_float64 = np.dtype(np.float64) in self._in_dtypes + out_dtypes
        if uses_float64 and not jax.config.jax_enable_x64:
            raise RuntimeError(
                "this function uses float64, which JAX only supports after "
                'jax.config.update("jax_enable_x64", True)'
            )
        self._differentiable = _bridge.differentiable_inputs(function)
        self._grad_state = _bridge.GradState(function)
        self._apply = jax.custom_vjp(self._forward)
        self._apply.defvjp(self._forward_with_residuals, self._backward)

    def __call__(self, *args):
        if len(args) != len(self._in_dtypes):
            raise ValueError(
                f"expected {len(self._in_dtypes)} arguments, got {len(args)}"
            )
        args = tuple(
            jnp.asarray(arg, dtype=dtype) for arg, dtype in zip(args, self._in_dtypes)
        )
        outputs = self._apply(*args)
        return outputs[0] if len(outputs) == 1 else outputs

    def _forward(self, *args):
        specs = _bridge.output_specs(self.function, [arg.shape for arg in args])

        def host(*host_args):
            outputs = _bridge.forward(self.runtime, host_args)
            return tuple(np.from_dlpack(out) for out in outputs)

        return jax.pure_callback(
            host,
            tuple(jax.ShapeDtypeStruct(shape, dtype) for shape, dtype in specs),
            *args,
        )

    def _forward_with_residuals(self, *args):
        shapes = [arg.shape for arg in args]
        specs = _bridge.output_specs(self.function, shapes)
        residual_specs = self._grad_state.specs(shapes)
        n_out = len(specs)

        def host(*host_args):
            outputs, residuals = self._grad_state.forward(
                self.runtime, host_args, shapes
            )
            return (*(np.from_dlpack(out) for out in outputs), *residuals)

        results = jax.pure_callback(
            host,
            tuple(
                jax.ShapeDtypeStruct(shape, dtype)
                for shape, dtype in specs + residual_specs
            ),
            *args,
        )
        return tuple(results[:n_out]), (args, tuple(results[n_out:]))

    def _backward(self, saved, output_grads):
        args, residuals = saved
        float_args = [arg for arg, wanted in zip(args, self._differentiable) if wanted]
        # cotangents of integer outputs are float0: madspace takes zeros there
        output_grads = [
            jnp.zeros(grad.shape, np.int32) if grad.dtype == jax.dtypes.float0 else grad
            for grad in output_grads
        ]
        n_grads = len(output_grads)

        def host(*host_args):
            grads = self._grad_state.backward(
                self.runtime, host_args[n_grads:], host_args[:n_grads]
            )
            result = []
            for arg, grad, wanted in zip(args, grads, self._differentiable):
                if not wanted:
                    continue
                if grad is None:
                    result.append(np.zeros(arg.shape, arg.dtype))
                else:
                    result.append(np.from_dlpack(grad).reshape(arg.shape))
            return tuple(result)

        float_grads = iter(
            jax.pure_callback(
                host,
                tuple(jax.ShapeDtypeStruct(a.shape, a.dtype) for a in float_args),
                *output_grads,
                *residuals,
            )
        )
        # integer inputs have float0 cotangents
        return tuple(
            (
                next(float_grads)
                if wanted
                else np.zeros(arg.shape, dtype=jax.dtypes.float0)
            )
            for arg, wanted in zip(args, self._differentiable)
        )

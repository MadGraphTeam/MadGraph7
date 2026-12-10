"""The JAX and TensorFlow interfaces against the madspace runtime: outputs
and input gradients through a phase-space mapping."""

import importlib.util
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import madspace as ms

E_CM = 13000.0
MASSES = [0.0, 0.0, 173.0, 173.0, 0.0]  # g g -> t t~ g


@pytest.fixture(scope="module")
def mapping():
    return ms.PhaseSpaceMapping(MASSES, E_CM, mode="propagator")


@pytest.fixture(scope="module")
def reference(mapping):
    """Inputs, outputs and the gradient of log(det) + sum of the gluon p_x,
    from the madspace runtime."""
    r = np.random.default_rng(0).uniform(0.05, 0.95, (64, mapping.random_dim()))
    runtime = ms.FunctionRuntime(mapping.forward_function())
    outputs, saved, eval_grad = runtime.call_with_grad([r], [True])
    outputs = [np.from_dlpack(out).copy() for out in outputs]
    momenta, _, _, det = outputs
    momenta_grad = np.zeros_like(momenta)
    momenta_grad[:, 4, 1] = 1.0
    output_grads = [
        momenta_grad,
        np.zeros_like(outputs[1]),
        np.zeros_like(outputs[2]),
        1.0 / det,
    ]
    (grad,), _ = runtime.call_backward(output_grads, saved, eval_grad)
    return r, outputs, np.from_dlpack(grad).copy()


def assert_close(ours, ref):
    np.testing.assert_allclose(ours, ref, rtol=1e-12, atol=1e-12 * np.abs(ref).max())


def test_jax(mapping, reference):
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from madspace.jax import JaxFunction

    r, ref_outputs, ref_grad = reference
    func = JaxFunction(mapping.forward_function())
    for ours, ref in zip(func(jnp.asarray(r)), ref_outputs):
        assert_close(np.asarray(ours), ref)

    def loss(r):
        momenta, _, _, det = func(r)
        return jnp.log(det).sum() + momenta[:, 4, 1].sum()

    assert_close(np.asarray(jax.grad(loss)(jnp.asarray(r))), ref_grad)
    assert_close(np.asarray(jax.jit(jax.grad(loss))(jnp.asarray(r))), ref_grad)


def _tensorflow_check(r, ref_outputs, ref_grad):
    import tensorflow as tf

    from madspace.tensorflow import TensorFlowFunction

    mapping = ms.PhaseSpaceMapping(MASSES, E_CM, mode="propagator")
    func = TensorFlowFunction(mapping.forward_function())
    for ours, ref in zip(func(r), ref_outputs):
        assert_close(ours.numpy(), ref)

    def grad(r):
        with tf.GradientTape() as tape:
            tape.watch(r)
            momenta, _, _, det = func(r)
            loss = tf.reduce_sum(tf.math.log(det)) + tf.reduce_sum(momenta[:, 4, 1])
        return tape.gradient(loss, r)

    assert_close(grad(tf.constant(r)).numpy(), ref_grad)
    assert_close(tf.function(grad)(tf.constant(r)).numpy(), ref_grad)


@pytest.mark.skipif(
    importlib.util.find_spec("tensorflow") is None, reason="tensorflow not installed"
)
def test_tensorflow(reference, tmp_path):
    # in a fresh process: conftest imports torch, and torch and TensorFlow
    # crash in one process on macOS
    r, outputs, grad = reference
    outs = {f"out{i}": out for i, out in enumerate(outputs)}
    np.savez(tmp_path / "ref.npz", r=r, grad=grad, **outs)
    script = (
        "import sys, numpy as np\n"
        f"sys.path.insert(0, {str(Path(__file__).parent)!r})\n"
        "from test_bridges import _tensorflow_check\n"
        f"ref = np.load({str(tmp_path / 'ref.npz')!r})\n"
        f"outputs = [ref[f'out{{i}}'] for i in range({len(outputs)})]\n"
        "_tensorflow_check(ref['r'], outputs, ref['grad'])\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script], capture_output=True, text=True
    )
    assert result.returncode == 0, result.stderr[-3000:]


def test_unused_outputs(mapping, reference):
    """Outputs that do not enter the loss get zero cotangents."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    import jax.numpy as jnp

    from madspace.jax import JaxFunction

    r, _, _ = reference
    func = JaxFunction(mapping.forward_function())
    grad = jax.grad(lambda r: jnp.log(func(r)[3]).sum())(jnp.asarray(r))
    assert np.isfinite(np.asarray(grad)).all()


def test_random_has_no_gradient():
    """The backward pass evaluates the function again, which would draw new
    random numbers: the bridges refuse to differentiate such functions."""
    jax = pytest.importorskip("jax")
    jax.config.update("jax_enable_x64", True)
    from madspace.jax import JaxFunction

    fb = ms.FunctionBuilder(
        ms.NamedTypes([("x", ms.batch_float)]), ms.NamedTypes([("y", ms.batch_float)])
    )
    x = fb.input(0)
    fb.output(0, fb.add(x, fb.squeeze(fb.random(fb.batch_size([x]), 1))))
    function = JaxFunction(fb.function())
    assert function(np.zeros(4)).shape == (4,)
    with pytest.raises(NotImplementedError, match="random numbers"):
        jax.grad(lambda r: function(r).sum())(np.zeros(4))

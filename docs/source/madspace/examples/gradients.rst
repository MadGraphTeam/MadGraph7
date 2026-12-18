Gradients through a phase-space mapping
==========================================

A phase-space mapping is a differentiable function of its random numbers: the momenta and
the Jacobian ``det`` change smoothly as the random numbers move, apart from the edges of
cuts. MadSpace computes the derivatives with backward kernels that are generated from the
same source as the mapping itself, so gradients can flow from a loss on the momenta or on
the phase-space weight back to the random numbers, and from there to whatever produced
them, such as a normalizing flow. This example takes such gradients with PyTorch, checks
them against finite differences, and uses them to train a simple remapping of the random
numbers. The last section shows the same with JAX and TensorFlow.

Gradients of the mapping are computed on the CPU. On a GPU, MadSpace raises an error
when a backward pass reaches one of these kernels.

Differentiating the Jacobian
------------------------------

:py:class:`madspace.torch.FunctionModule` wraps a compiled MadSpace function as a PyTorch
module. Here it wraps the forward function of the ``g g > t t~ g`` mapping from the
:doc:`first example <simple-mappings>`, this time in ``"propagator"`` mode, which samples
the invariants of a Feynman diagram:

.. code-block:: python

    import numpy as np
    import torch
    import madspace as ms
    from madspace.torch import FunctionModule

    torch.set_default_dtype(torch.float64)
    torch.manual_seed(0)

    E_CM = 13000.0
    masses = [0.0, 0.0, 173.0, 173.0, 0.0]  # g g -> t t~ g
    mapping = ms.PhaseSpaceMapping(masses, E_CM, mode="propagator")
    forward = FunctionModule(mapping.forward_function())
    print(f"random numbers per event: {mapping.random_dim()}")

::

    random numbers per event: 7

Called on a tensor that requires gradients, the module records itself in the autograd graph
like any other PyTorch operation. The gradient of ``log(det)`` with respect to the random
numbers of the first event:

.. code-block:: python

    r = torch.rand(100, mapping.random_dim()).requires_grad_()
    momenta, x1, x2, det = forward(r)
    torch.log(det).sum().backward()
    print(r.grad[0])

::

    tensor([-2.7834e+01,  0.0000e+00, -3.4384e+00, -3.2976e-17,  7.9737e+00,
             0.0000e+00,  1.1769e+01])

The zeros belong to the azimuthal angles: rotating an event about the beam axis does not
change its weight.

Checking against finite differences
--------------------------------------

Central differences give an independent estimate of the same derivatives:

.. code-block:: python

    def log_det(r):
        with torch.no_grad():
            return torch.log(forward(r)[3])

    h = 1e-6
    fd = torch.stack([
        (log_det(r + h * e) - log_det(r - h * e)) / (2 * h)
        for e in torch.eye(mapping.random_dim())
    ], dim=1)
    deviation = (fd - r.grad).abs() / r.grad.abs().max(dim=1, keepdim=True).values
    print(f"median relative deviation: {deviation.median():.1e}")

::

    median relative deviation: 6.6e-12

The median is the meaningful number here. ``det`` carries rounding noise of order
:math:`10^{-11}`, from cancellations in the ranges of the invariants, and a step of
:math:`10^{-6}` turns that noise into errors of order :math:`10^{-5}` for some of the
finite differences. The gradient itself is exact up to rounding.

Training through the mapping
------------------------------

With gradients available, anything in front of the mapping can be trained on a loss that
depends on the momenta. As a small example, take a toy integrand peaked at small transverse
momentum of the gluon, and a trainable remapping of the unit hypercube,
:math:`r = \sigma(a\,\mathrm{logit}(u) + b)` in every dimension, placed in front of the
mapping. The weight of a point is the integrand times both Jacobians:

.. code-block:: python

    def integrand(momenta):
        # a toy integrand peaked at small gluon transverse momentum
        pt2 = momenta[:, 4, 1] ** 2 + momenta[:, 4, 2] ** 2
        return 1.0 / (pt2 + 50.0**2)


    class Warp(torch.nn.Module):
        """r = sigmoid(a * logit(u) + b) per dimension, a trainable remapping of the
        unit hypercube in front of the phase-space mapping."""

        def __init__(self, dim):
            super().__init__()
            self.log_a = torch.nn.Parameter(torch.zeros(dim))
            self.b = torch.nn.Parameter(torch.zeros(dim))

        def forward(self, u):
            a = self.log_a.exp()
            z = a * torch.logit(u) + self.b
            r = torch.sigmoid(z)
            # dr/du = a r (1 - r) / (u (1 - u))
            jac = (a * r * (1 - r) / (u * (1 - u))).prod(dim=1)
            return r, jac


    warp = Warp(mapping.random_dim())
    optimizer = torch.optim.Adam(warp.parameters(), lr=0.02)

    def weights(n):
        u = torch.rand(n, mapping.random_dim()).clamp(1e-6, 1 - 1e-6)
        r, jac = warp(u)
        momenta, x1, x2, det = forward(r)
        return integrand(momenta) * det * jac

The integral is the mean of the weights, whatever the parameters of the warp. Its variance
is not: the loss below is the second moment of the weights, normalized by the squared
integral, whose gradient flows through the integrand, through the momenta and the Jacobian
of the phase-space mapping, and into the parameters of the warp:

.. code-block:: python

    with torch.no_grad():
        w = weights(100000)
        print(f"before: mean {w.mean():.4e}, relative std {w.std() / w.mean():.2f}")

    for step in range(300):
        optimizer.zero_grad()
        w = weights(2000)
        loss = (w**2).mean() / w.mean().detach() ** 2
        loss.backward()
        optimizer.step()

    with torch.no_grad():
        w = weights(100000)
        print(f"after:  mean {w.mean():.4e}, relative std {w.std() / w.mean():.2f}")

::

    before: mean 1.0821e-02, relative std 22.61
    after:  mean 1.0537e-02, relative std 1.77

The relative standard deviation of the weights drops by more than a factor of ten. The two
means agree within the Monte Carlo uncertainty of the untrained estimate, about 7%. A
normalizing flow in place of the warp is trained the same way, see :doc:`flow-training`.

JAX and TensorFlow
--------------------

The same function can be called from JAX and from TensorFlow, through
:py:class:`madspace.jax.JaxFunction` and :py:class:`madspace.tensorflow.TensorFlowFunction`.
Both take arrays of their own library, return arrays of their own library, and are
differentiable: with ``jax.grad`` (also under ``jax.jit``), and with ``tf.GradientTape``
(also inside ``tf.function``):

.. code-block:: python
    :class: no-run

    import jax
    import jax.numpy as jnp
    from madspace.jax import JaxFunction

    jax.config.update("jax_enable_x64", True)
    forward_jax = JaxFunction(mapping.forward_function())

    def loss(r):
        momenta, x1, x2, det = forward_jax(r)
        return jnp.log(det).sum()

    r_numpy = r.detach().numpy()
    grad = jax.jit(jax.grad(loss))(jnp.asarray(r_numpy))

.. code-block:: python
    :class: no-run

    import tensorflow as tf
    from madspace.tensorflow import TensorFlowFunction

    forward_tf = TensorFlowFunction(mapping.forward_function())
    r_tf = tf.Variable(r.detach().numpy())
    with tf.GradientTape() as tape:
        momenta, x1, x2, det = forward_tf(r_tf)
        loss = tf.reduce_sum(tf.math.log(det))
    grad = tape.gradient(loss, r_tf)

Both interfaces take gradients with respect to the inputs of the function. Like the PyTorch
interface, they pass the state of the forward pass on to the backward pass, so functions that
draw random numbers internally get the gradients of the events they returned. Trainable parameters held by MadSpace itself, such as
the weights of a :py:class:`Flow <madspace.Flow>`, get gradients only through
:py:class:`FunctionModule <madspace.torch.FunctionModule>`. The JAX interface runs the
function through ``jax.pure_callback``, which copies arrays on an accelerator to the host;
the TensorFlow interface runs on the CPU only. TensorFlow does not tell a function whether a
gradient tape records it, so ``TensorFlowFunction`` keeps the state for the backward pass on every
call; for calls without gradients, ``TensorFlowFunction(function, differentiable=False)`` skips it
and is about twice as fast. With the versions tested (PyTorch 2.14,
TensorFlow 2.22), importing both into one Python process crashes on macOS.

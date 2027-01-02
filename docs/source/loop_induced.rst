Loop-induced processes
======================

A loop-induced process has no tree-level diagrams, such as :math:`g g \to h h`. Generate
it with ``[noborn=QCD]`` and a model with loop information, ``sm`` is replaced by
``loop_sm``:

.. code-block:: text

    generate g g > h h [noborn=QCD]
    output mg7 gghh
    launch

The phase-space channels come from the loop diagrams with each loop shrunk to a point. The
events contain helicities and colour flows as for tree-level processes.

Matrix elements
---------------

The option ``--loop_provider`` of ``output mg7`` sets where the loop matrix elements come
from:

``--loop_provider=madloop`` (default)
    MadLoop, for all supported processes. It runs in one process for each thread, so
    the run appears as several ``loop_worker`` processes. A Fortran compiler is required.
    Install COLLIER with ``install collier`` before the output: without it, results at small
    transverse momenta can be wrong.

``--loop_provider=pyamplicol``
    pyAmpliCol, which needs ``install pyamplicol``. It took 3 to 6 times less time per point
    than MadLoop in the processes tested. It is limited to processes with a single colour flow, such as
    :math:`g g \to h h`, :math:`g g \to z z` or :math:`u \bar u \to h g`. Squared orders,
    decay chains, polarisations and required or forbidden s-channels are refused, too.

The matrix elements are compiled at the start of the first run. They take the parameters
from ``Cards/param_card.dat`` and run on CPUs only.

Channel weights
---------------

``sde_strategy`` in the ``[phasespace]`` section is ``"denominators"`` by default for
loop-induced processes, which usually needs fewer points. ``"diagrams"`` is available with
MadLoop only.

Helicity sampling
-----------------

By default the helicities are summed at every phase-space point. Setting ``helicity_mode`` to
``"sample"`` in the ``[phasespace]`` section evaluates one helicity per point instead. This
took about half the time for 10000 events of :math:`g g \to z z` and of
:math:`g g \to e^+ e^- \mu^+ \mu^-`, with both providers. With MadNIS, the networks
also learn the helicity probabilities, and with pyAmpliCol the training took 2.5 to 4 times
less time. Sampling is not expected to help for :math:`g g \to h h`, which has only four
helicities. Keep ``me_frame = [1, 2]``: with
helicities in the lab frame sampling is less efficient for massive particles.

Helicity frame
--------------

The helicities of massive particles depend on the frame, set by ``me_frame`` in the
``[beam]`` section. For loop-induced processes the default is ``[1, 2]``, the partonic
centre-of-mass frame, as in MadEvent. Other unpolarised processes use the lab frame.

Unstable points
---------------

The end of the run reports how many points were stable, rescued at higher precision, of
unknown accuracy or unstable. Unstable points have weight zero. There is a warning if they
are more than 0.1% of all points, since the cross section can then be too small.
pyAmpliCol runs without stability tests, so it counts every point as stable unless
the evaluation fails.

Gridpacks
---------

:doc:`Gridpacks <gridpacks>` and the :doc:`cluster mode <cluster>` work as for other
processes. A gridpack contains the compiled matrix elements and, with MadLoop, the shared
libraries they need. ``include_source = true`` is not supported.

Loop matrix elements are slow. To create a gridpack faster, lower ``max_batch_size`` in
the ``[vegas]`` section, for example to 1000. In cluster mode, ``fix_max_weight = false`` in
the ``[cluster]`` section avoids generating many events in the training jobs.

Limitations
-----------

- The interference of a loop-induced with a tree-level process (``[LIxtree=...]``) needs
  ``output madevent``.
- Channels in which a contact vertex, or a loop shrunk to one, sits inside a t-channel have
  no phase-space mapping. They are left out, and the other channels cover their phase space.

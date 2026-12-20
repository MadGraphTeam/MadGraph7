MC@NLO matching options
=======================

The following options apply to NLO process directories. They use the
NLO run and shower cards in ``Cards/``. Leave them at their defaults to
reproduce the original matching choice.

Weak jets in FxFx
-----------------

Use ``deltar_fxfx_match_weak`` in ``Cards/shower_card.dat`` to study the
jet-matching veto in a joint FxFx and MC@NLO-Δ or MC@NLO-Δr run with
PYTHIA 8. These runs use ``ickkw = 3`` and ``fxfx_delta = True`` in the
NLO run card. Ordinary MC@NLO and unmerged showers do not support the
variation.

In some clustering histories a light parton belongs to a weak branch
of the hard process. The LHE file labels this parton separately. The
default (``F``) excludes such partons from the QCD matching subset.
They can still contribute to physical jets. With the following setting
the veto treats them as ordinary light partons instead.

.. code-block:: text

   deltar_fxfx_match_weak = T

Re-shower the same hard events with this choice at **every** Born
multiplicity. For example, in a merged W + 0, 1, 2 jets sample change
all three shower cards together. Use the same merging scale in each
sample. The variation changes which events pass the veto, so recompute
the accepted cross sections as well as the shapes.

This is a diagnostic. It keeps the weak labels in the input file,
the hard-event weights, the clustering used for the hard calculation
and the shower starting scales fixed. It does not implement a new
hard-process merging prescription. A closer agreement of two curves
under this variation alone cannot establish the accuracy of either
prediction.

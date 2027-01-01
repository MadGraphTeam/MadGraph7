# Loops with the same propagators are reduced several times

Measured on 2027-01-01 with the standalone C++ virtual (branch
`claude/standalone-loop-virtual-madmatrix`, 5e4cdb54ab). Nothing is changed in the code yet.

## Cause

MadLoop adds the numerators of the loops with the same propagators and reduces them once
(`identify_loop_groups`, `madgraph/loop/loop_helas_objects.py`). The key,
`get_denominators`, is made of `tuple(last_loop_wf.get_struct_external_leg_ids())`. That method
returns a `set`, which is `misc.OrderedSet` in `helas_objects.py`: the tuple follows the order
in which the legs were attached, and `(1, 2)` and `(2, 1)` make two groups. The fix is
`tuple(sorted(...))`. The same line is in `main`, `v1.0.1`, `v1.1.0`,
`claude/merge-loop-branches` and mg5amcnlo 3.x / 3.8.2.

## Effect

| process | groups now | groups needed | one helicity | helicity sum |
|---|---|---|---|---|
| g g > t t~ | 28 | 26 | x1.02 | x1.01 |
| g g > g g | 60 | 40 | x1.05 | x1.04 |
| g g > t t~ g | 272 | 164 | x1.13 | x1.05 |
| g g > g g g | 551 | 236 | x1.12 | x1.05 |

Time of the whole virtual, Ninja, Mac (simd_128), 8 events per call, groups merged in the
generated `LoopNumerator.h`. With NinjaRS and its integral cache (Cascade Lake, simd_512,
g g > t t~ g, 3 alternating runs): **x1.17** with one helicity (5.27 -> 4.49 ms per event;
reduction 4.18 -> 3.64, glue 0.68 -> 0.48) and x1.09 for the helicity sum (17.0 -> 15.6 ms).
Most duplicates are two- and three-point loops; the pentagons have none, so the gain is smaller
than the ratio of the counts.

Checks: 200 points per process, finite part and poles. Largest difference of the finite part
1.7e-10 up to g g > t t~ g; g g > g g g has a median of 7e-14 and a worst point of 3e-4,
which both versions give an accuracy of 5e-4 to 7e-4 (no quadruple-precision rescue). The line
itself was tested for g g > t t~ g: 164 groups in the C++ and in the Fortran, and the same
finite part (1e-12 on the Fortran check point).

## The gluon tensor in loops

Not worth it. Without any four-gluon vertex (an upper limit, with wrong results) the virtual of
g g > t t~ g gains x1.04 with one helicity and x1.07 for the helicity sum. The tensor can
replace exactly only the structure that pairs the two tree gluons (`VVVV1`), one third of these
updates; the other two pair a loop gluon with a tree gluon, and absorbing them multiplies the
numerator by a denominator, which changes the R2 terms. At NLO the tensor is useful for the
real-emission trees.

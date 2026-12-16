# Fixed-order integration and reproducibility

The fixed-order scheduler in `madgraph/interface/amcatnlo_run_interface.py`
plans one batch at a time. A group is identified by its subprocess directory,
channel number and channel type. Groups can include several MINT channels.
The only synchronization points are between complete batches.

## Automatic accuracy

1. **Setup.** Run each group unsplit with the existing 5% target and up to
   six iterations with increasing point counts. Groups run concurrently.
   Record the last iteration size \(L_g\) for each group.
2. **Refinement.** Reserve about 15% of the projected work for five local
   adaptive iterations. Run at most
   \(\min(P,\lfloor 0.15 N_g / (5\cdot 2L_g)\rfloor)\) replicas, where
   \(P\) is the local core count or cluster size. A group with a zero
   replica count keeps its setup grid. Each replica starts from the same
   grid and updates its own copy. Merge the final grids once using the
   existing grid combination rules.
3. **Production.** Project the required work again and add a 10% margin.
   Each replica gets one fresh iteration on the frozen grid, with at least
   \(L_g\) points. Only production samples enter the reported result.
   Check the precision when the entire batch has returned. If the total
   error exceeds 1.2 times the target, replace each group above its error
   budget with a fresh frozen batch of at least twice its previous size.
   Keep the other groups' production samples.

For signed total \(S\), absolute rates \(A_g\), and requested relative
precision \(r\), the absolute error goal of group \(g\) is
\(d_g=r|S|\sqrt{A_g/\sum_h A_h}\). A group with signed uncertainty
\(e_g\) from \(n_g\) samples projects \(N_g=n_g(e_g/d_g)^2\). The
doubling setup represents its work by twice its last iteration size.
The scheduler limits extrapolation from noisy measurements to 100 times
the previous work per replica per available slot.

All replicas of a group have equal size, with a cross-section multiplier
of one over their count. MINT rounds the requested point count to whole
hypercubes while respecting the minimum. The Fortran loop counter can
require more jobs than simultaneous slots.

## Estimator

For iteration \(k\) with \(n_k\) points use \(w_k=n_k\sqrt{k}\) while
adapting and \(w_k=n_k\) when frozen. With
\(a_k=w_k/\sum_j w_j\), the estimate and its propagated variance are

\[
  \hat S=\sum_k a_k S_k, \qquad \hat V=\sum_k a_k^2 e_k^2.
\]

The weights do not depend on the iteration's own measured error. This
avoids suppressing upward fluctuations that come with large errors.
Default HwU bins, including empty iterations, use the same coefficients.
Scale and PDF sums use their equivalent per-point weights. Manual runs
(`req_acc_fo = -1`) retain the requested grid and integration iteration
counts and use the adaptive estimator.

The error estimate measures Monte Carlo fluctuations. Rare unsampled
regions and selection by the batch stopping rule can still affect its
coverage. Test coverage with independent seeds at fixed physics settings.

## Reproducibility

Use an explicit nonzero seed, the same code, inputs, numerical environment,
and worker count. Each submitted job gets a RANMAR stream number in
canonical group and split order. The next batch continues above the
highest stream number in the completed checkpoint. Frozen jobs preserve
the grids on disk, including the integer sampler. A restart samples
from the saved grids with fresh stream numbers.

To compare repeated runs, check `res_*.txt`, `summary.txt` and
`MADatNLO.HwU` under `Events/<run>`. Raw job files and logs contain
timings. Timings and completion order do not enter the schedule.

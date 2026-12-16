# Owner FKS partition and resolution diagnostic (guarded Δr, mode 1)

A hard group is assigned a resolution by its outer FKS sector (the
owner). A competing soft or collinear limit can be much closer. This
replay checks how much of the proposed transfer comes from those regions,
and how often a merged H group has several owners or folds.

## What it does

Run `owner_limits.py replay EXPORT WORK` on a finished DY + jet control.

1. Copies EXPORT to `WORK/replay` (symlinks kept). The original export is never
   touched.
2. Instruments two files in the private copy.
   * `deltar_mint.f`: the module `owner_observer.f` is prepended to the file.
     `deltar_apply` is renamed `deltar_apply_orig`, and a new `deltar_apply`
     wrapper calls it and then `owner_observe()`.
   * `mint_module.f90`: after `call check_upper_bound(vn,found_point)` in `gen`,
     one call logs (counter, vn, hit, f(1), f(2), bound) for every MINT proposal.

   The observer draws no random numbers and writes only its own files.
3. Rebuilds `madevent_mintMC` (`make -j1`), using up to `--jobs` workers
   (default 3) at the requested niceness (default 18).
4. Replays step 2 in every channel with nonzero events, using the original
   `input_app.txt` with `MG7_MINT_AUDIT=0` and `MG7_MC_DECISIONS` unset.
5. Compares the blake2b digest of every `<event>` block, in order, with the
   original `events.lhe`. The result goes to `WORK/digests.json`, which also
   holds SHA-256 values over the ordered digests. If any channel differs, the
   run aborts.

Each channel has four observer outputs.

| file | content |
|---|---|
| `owner_groups.bin` | one float64 record per merged H group with nonzero rows, for every `deltar_apply` call (22 header fields, see `HEAD` in the script, then `momenta(0:3,1:nexternal)` of the leader) |
| `owner_mixed.dat` | member lines of groups with more than one event owner or fold |
| `owner_proposals.dat` | one line per MINT proposal |
| `owner_sectors.dat` | FKS sector table (fks_i, fks_j, particle types, pdg, `fks_j_from_i`) |

`owner_limits.py analyse WORK` writes four files in `WORK/analysis/`.

* `summary.csv`: the numerical summary.
* `moved_kown_vs_ratio.csv`: the moved weight, binned in k_own/Q and k_min/k_own.
* `channels.csv`: proposal counts and normalisation per channel.
* `rows.npz`: one row per H group.

## Definitions

* The **measure** accounts for the MINT sampling density. Each ordinary
  proposal draws a cell in proportion to its envelope U. For a channel c
  sum a group quantity X using
  `J (n_c2/N) sum(X/U) / sum(F/U)`. Here F is the original absolute point
  norm, J the total step-1 absolute rate in pb and n_c2 the observed
  ordinary hits in c among N events. Both sums include rejected proposals,
  and F/U is uncapped even when it exceeds one. The virtual stream contains
  no H. This estimates the unclipped quantity *within* each channel and
  stream conditional on the observed mixture. A plain mean of proposals
  would overcount cells with high bounds.
* **moved** is Σ_rows |unwgt|·(1−deltar_keep). This is the diagnostic transfer
  in mode 1. **eligible** is the |H| of rows that deltar_apply could pair. The
  S row is nonzero with the opposite sign, and q = max(scaleMCcut, deltar_qfactor × kt) < start.
* **Q** is the S start scale `emsca_S_hard` of the picked owner, the same Q
  that the damping uses.
* **k_own** is `deltar_pairing.resolution(momenta, fks_i(owner), fks_j(owner))`.
  It is recomputed in Python as a check.
* **k_min** is the minimum, over all final coloured legs f of the owner
  configuration, of pT_f, and over all final coloured pairs of the Durham kT,
  min(|p_f|,|p_g|)·sqrt(2(1−cos θ_fg)). This uses the same frame and
  definition as `resolution`. The argmin is labelled `beam:n` or `pair:n-m`.
  The H momenta `momenta(:,:,i)` are stored in the Born (tilde) frame.
  ISR frames can have E1 ≠ E2. The beam pT is invariant under the longitudinal
  boost. The Durham expression is frame dependent. The two beam energies
  agree for all final-sister rows of this replay.
* **k_sing** is k_min restricted to the limits that are FKS-singular in the
  owner configuration.
  * a pair (k, beam l) from `fks_j_from_i` gives |p_k|·sqrt(2(1−cos θ_k,l)),
    which tends to pT_k only for the same beam (labelled `beamL:k`);
  * a final pair (k, l) gives Durham(k, l) (labelled `pair:k-l`);
  * every final gluon g gives pT_g for its soft limit (labelled `soft:g`).

  k_min alone also counts non-singular corners, for example q ∥ q' of
  different flavours, or a quark along the beam that is not its FKS partner.
  `resolution()` always includes pT_i, so k_sing > k_own is possible (check
  row). Such rows have no non-owner limit.
* **S_own** is recomputed from `fks_Sij.f` as S = h / Σ_pairs d_ij/d_kl with
  d_kl = (E_k E_l/(√ŝ/2)²)^fks_a (1−cos θ_kl)^fks_b. Energies are taken in the
  partonic CM. The pairs are the unordered pairs of `fks_j_from_i`, and h_damp
  applies only to a final gluon–gluon owner pair. fks_a and fks_b are read from
  `fks_powers.inc`. The energies are E = p·(p1+p2)/√ŝ, as in `get_cms_energy`.

## Reproduce

Use the same environment as the [main validation](../README.md).
Run from the MadGraph7 checkout, with `EXPORT` set to the 10k guarded,
symmetric mode-1 DY + jet run. Choose a new `WORK` outside that export.

```sh
D=tests/validation/deltar
python "$D/owner_limits/owner_limits.py" replay "$EXPORT" "$WORK" --jobs 3
python "$D/owner_limits/owner_limits.py" analyse "$WORK"
```

The additional cross-check uses a separate sign replay of the **same**
export. It verifies the hit and stream identity, the absolute and signed
norms, and the equality between twice the H transfer and the loss of
absolute norm over S and H for every proposal.

```sh
python "$D/trace_signs.py" "$EXPORT" "$TRACE" --proposals
python "$D/owner_limits/owner_limits.py" analyse "$WORK" --proposals "$TRACE"
```

## Result and scope

The archived [summary](../../../../dev/notes/amcatnlo_deltar/data/owner_summary.csv)
covers 171,197 proposals including 163,768 ordinary attempts. All 10,000
events were reproduced in order. None of the 6,687,867 H groups mixes
owners or folds. Of the one-sided transfer of 7.17 pb, fractions
4.67 × 10⁻⁷ and 4.97 × 10⁻¹⁰ come from k_sing/k_own below 0.1 and 0.03,
respectively. This finite sample tests the suspected limits of the
prescription. Small fitted tails cannot establish the asymptotic powers.

* This observer is for scalar step 2, `MCExplicitKLSum` on,
  `MCGroupHistoryRows` off, and the massless jet benchmark with
  `useenergy=.true.`. It stops if the replay changes an event.
* The resolved-region S_own reconstruction omits the soft-limit rescaling
  `E_ii_resc`. Neither reconstructed quantity affects generation.
* The competing resolution is a diagnostic. At fixed k_own it need not
  agree with the ordering variable of either shower.

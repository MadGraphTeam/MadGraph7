# MadLoop with the loops kept: checks of the code of 2027-01-02

The parent folder found that the virtual of a bound state needs the loops with a gluon across a W, Z, photon or Higgs boson, with a filter
that kept them in memory. MadLoop now keeps them itself (`loop_onia.select_gluon_across_boson`, `docs/onia_loop.md`). Here the output of the
plain code is checked. Widths of W, Z, H are 0 and mu_R = sqrt(s), unless noted. Units: Born alpha_s/(2 pi). "1/eps off": computed minus `ONIA_IR_POLES`.

## Which loops are kept

All loops with a gluon next to the boson, in processes with bound states only. One exception: the loops with a photon are left out, with a
warning, if their soft photons leave a pole of QED (`loop_onia.soft_photon_poles`).

The recommendation of the parent folder was to leave the photon, Z and Higgs loops out if the process also has a pure QCD part. That is **not** done: these
loops are the QCD correction of the boson-exchange part, like those with a W. Leaving them out is wrong in the mixed term:
- `z > Bc+ Bc- QED=3 QCD=2` (split orders bypassed, since `output` refuses such a Born): 1/eps off by 0.20 without the Z loops, 6e-15 with them.
- `c c~ > etab(1|1S08) / z h t t~ QED=2 QCD=2 [sqrvirt=QCD]`, a loop-induced process that `output` writes: |M|^2 = 1.1155e-7 without the photon loops
  (the pure QCD result) and 9.6854e-8 with them. The poles are 0 in both.

## Results

- **The records of the parent folder** (variant `keep`) are reproduced bit for bit by the plain code: u d~ > Jpsi c s~, u s > Bc+ d b, u d~ > B*c+ g,
  u d~ > Bc1H+ g, B*c+ > c s~ g, Bc+ > etac u d~, u u~ > Jpsi g, u u~ > Jpsi[8] g, Upsilon > c c~ g, z > Bc+ Bc-.
- **New points, two gauges** (`data/<case>_<code>_<gauge>.json`; U unitary, F Feynman; `final`: the code as committed, `head`: a first version, which
  differs for the last process in the Feynman gauge only, `base`: 0714979dac):

  | Process | Points | 1/eps off, DP / QP | Gauges, finite part |
  |---|---|---|---|
  | u d~ > Jpsi(1\|3S11) c s~ / t t~ | 20, 150 GeV | 6e-10 / 2e-12 (both 150 GeV points have code 420 in QP, one with wrong poles) | to 1e-8 in DP, to all digits in QP at 20 GeV |
  | u s > Bc+(1\|1S01) d b / t t~ | 35, 260 GeV | 3e-8 / 3e-14 | equal to all digits |
  | d d~ > Jpsi(1\|3S18) g / h t t~ QED=2 QCD=1 (photon, Z) | 13, 70, 400 GeV | 4e-11 / - | - |
  | u d~ > Upsilon(1\|3S11) w+ g / z h t t~ QED=3 QCD=1 | 130, 600 GeV | 2e-11 / - | equal to 11 digits |
  | c s~ > Upsilon(1\|3S11) w+ g / z h t t~ QED=3 QCD=1 | 130, 600 GeV | 3e-11 / - | to 9e-5 (the Z is excluded, the Borns differ by up to 4e-5) |
- **Photons** (`data/photon_table.json`, `case.py`, `tree.py`). Where the rule keeps the photon loops, the poles are right (worst 9e-10 in DP, 5e-12 in QP): 12 processes
  with a neutral S wave, one or two bound states, external photon or W. Where it leaves them out, the pole is wrong both without and with them: u u~ > Bc+ Bc-,
  h > Bc+ Bc-, h > Jpsi Jpsi, h > Jpsi c c~, u u~ > Jpsi(1|3P08) g, Upsilon(1|3P08) > c c~ g, e+ e- > Bc+ Bc-. For the first four the excess equals the QED
  pole from tree amplitudes (the eikonal factors times Re A_QCD A_Born*) to 9 digits. Their virtual stays incomplete.
- **A W elsewhere in the diagram does not matter.** A first version also left the photon loops out if a W or its Goldstone boson was inside the diagrams. That was wrong:
  `c s~ > Upsilon w+ g` in the Feynman gauge was off by up to 2.3 in the finite part (37.20 for 34.94) with right poles and code 213.
- **Complex-mass scheme.** u d~ > Bc1H+(1|3P11) g at 20 GeV, 80.42 GeV and 150 GeV with the physical widths: 1/eps right to 1e-12 in QP, the two gauges equal to 2e-15. So P waves work
  there since df7b121657. u u~ > Jpsi[8] g at the Z resonance: 1/eps right to 7e-11 in DP.
- **Widths.** With the card width, Jpsi(1|3S11) > s s~ g through a W: 1/eps off by -0.018 at one of four points (the W can be timelike). After the output of a
  decay in the same session the spacelike W had its width too: u s > Bc+ d b off by 0.009 to 0.05. The output now resets this.
- **Ordinary processes** are unchanged: 33 processes give the same diagrams, in the same order, with the same messages.

## Limits

- **Rank 8 in the unitary gauge.** With two W or Z bosons and a gluon in one loop plus one more gluon (or a photon radiated from the W) the integrals have rank 8, and TIRust
  serves 7. MadLoop stops: `u s > Bc+(1|1S01) d b a`, `u d~ > B*c+ g a`, `c s~ > Upsilon w+ g` with the Z. A P wave adds a rank: `s s~ > chic1(1|3P11) z` returns code 420 and
  wrong poles at all points. The first two gave a number before, an incomplete one (1/eps of the first off by up to 0.46). `output` warns. The Feynman gauge works: 1/eps right to 9e-11
  and 2e-9 in DP.
- **Loop-induced octet P waves through a W or Z** (`u u~ > Jpsi(1|3P18) QED=2 QCD=0 [sqrvirt=QCD]`) have a physical infrared pole, which `ONIA_IR_POLES` does not predict. Before the change
  their output stopped with an `IndexError`.
- **Forced QP** returns code 420 at some points, as before, with or without the kept loops. DP is right there.
- There is no independent calculation of any of these finite parts.

## Files

`rf.py` (points and runs of the table; `CASE:CODE:GAUGE`, with X the folder of the code copies), `mg_sum.py` (no split orders), `case.py`, `tree.py`, `mg_photon.py` (photons),
`records.py` (comparison with the parent's records). The logs are in `campaigns/gluon_kept` beside the repository.

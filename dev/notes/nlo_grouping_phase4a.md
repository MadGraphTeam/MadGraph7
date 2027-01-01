# NLO flavour grouping, phase 4a: grouped against ungrouped with the Fortran exporter

Validation of `set nlo_flavor_grouping True` with `--me_exporter=fortran`, levels L1, L2, L5, L6, L7 and L10 of `dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md`. Every comparison is one request generated twice from the same tree, with grouping on (both `nlo_flavor_grouping` and `apply_flavor_grouping`) and with both off.

The results are those of 2026-12-25 and 26, on the tree below. "State on 2026-12-30" says what has changed since.

Setup:

- Tree: `e9e93f5acc` of the branch `claude/nlo-flavour-madmatrix-reactivation-5757c9`. The K49 fix (`b84c6a5d7e`) came later; it is only in the P5 row (grouped side) and in the virtual of P7. "main" is `985f4e3d5d`.
- Machine: the cp3 partition of manneback, GCC 13.3, Python 3.12, LHAPDF 6.5.5. The structure comparison and the unit tests also ran on macOS arm64.
- L6 and L7: 13 TeV, `NNPDF31_nlo_as_0118` (303400) member 0, seeds 42, 43 and 44 on both sides, and also 45 to 47 for the ungrouped events, which give the control. Exceptions: `p p > e+ e- j j` has events for 42 to 44 on both sides with the virtual, and 15 grouped and 18 ungrouped seeds with `[real=QCD]`; four leptons have 6 grouped seeds; `p p > w+ w- h h` 9 grouped and 12 ungrouped ones; `p p > t t~ j j` has 3 and 4. `jetalgo=-1`, `jetradius=0.4`, `ptj=30`, `etaj=4.5` unless the kit says otherwise. Events have the MC subtraction of PYTHIA8.
- Rates only for processes whose Born set is closed under QCD splittings (all of `p` and `j`): a partial label has no finite rate of its own.

Scripts, tables and reference samples: `~/Documents/mg7_nlo_grouping_phase4a/` (`README.md` there). The script names below are those of its `results/kit/`.

## State on 2026-12-30

Checked on `612db03c5b`, which has K31, K41, K48, K49, K50 to K54 and later commits of v1.0.1 on top of the tree above:

- **L1 again, with the `structure` function of `TestNLOGroupingStructure` instead of the kit's tool.** 138 requests, those of the two tables and of the kit, without the eight largest (`p p > j j`, `p p > e+ e- j j`, `p p > t t~ j j`, a1, llj, ckmjj, ckmwwj, vbf) and the seven of the low-memory mode: grouped and ungrouped have the same sectors, pairs, Born and virtual rows, and the numbers of sectors of the tables. 29 of them, all those with several process lines among them, were repeated with the refusals of K57 and K58 (`8c6cd6802a`): the same.
- **K31 is fixed (`105a4f26bb`).** Six requests of the kit were refused in the first pass, because two of their grouped Borns share physical flavours. They generate now, equal to the ungrouped ones: `q q > q q` with q = u c and then `r r > r r` with r = d s b (73 sectors), `e+ e- > b b~` and then `e+ e- > j j` (10), `e+ e- > qall aa` (10), `g q > j x` with x = g b, and `g q > jb j` with b quarks in jb but not in j (100 each), and `p p > e+ e- j` with `p p > lp lm j` (760). They are not in the tables: L2 to L7 were not run for them here, see `dev/notes/nlo_flavour_grouping_validation.md` for the checks of the fix.
- **K48:** a restriction that names some members of a merged group only is refused at NLO with grouping on. The rows `vexb` and `vexu` can no longer be generated grouped. **K47 is open.**
- The two acceptance tests below pass (macOS arm64, gfortran 16): 13 and 3 minutes of CPU time with two cores, the first one with the build of CutTools and IREGI.
- **Not repeated:** the matrix elements, limits, rates and events (L2, L5, L6, L7) and L10. K54 does not touch the CPU times below: its cause came with v1.0.1, after this tree.

## Method

- **L1, structure (G1).** A tool that is not part of the generator lists, for both sides, the physical FKS sectors (real row, i, j, parent and Born row), S-function pairs, colour and charge links, identical-particle factors and the rows of Born and virtual. "(*)" in the table: same physical sectors, another partition into FKS configurations. A grouped configuration is a class of rows with identical matrix elements (K13), so the numbers of configurations can differ.
- **L2, matrix elements at equal momenta.** A main program linked with the objects of a `P*` directory evaluates Born, Born with the azimuthal terms, S functions, colour links, reals and split orders (or the virtual and its poles) for given physical flavours and momenta. The largest relative difference is listed.
- **L5, limits (G3).** `test_ME` and `test_MC` of every configuration of both outputs. The table lists tested/existing configurations.
- **L6, rates (G4).** The table lists grouped / ungrouped and the difference in standard deviations. Grouped and ungrouped runs with the same seed can follow the same random numbers when their Born does not depend on the flavour, so differences below 1 are common and the width of the pulls is below 1.
- **L7, events (G5).** At parton level: S and H fractions, `SCALUP`, flavours of the beams and of the emission, and the kinematic distributions. Then the same events after a Pythia 8.313 parton shower (the settings of the aMC@NLO driver, no hadronisation, no MPI): jets of radius 0.4 above 20 GeV and the colourless system. "p < 0.05" counts the variables whose chi2 has a probability below 0.05; the control compares the odd with the even ungrouped seeds.

## Results

| Process | L1 | L5, grouped; ungrouped | L2 Born and reals | L2 virtual | L6 fixed order, pb | L6 MC@NLO, pb | L7 negative weights | L7 events: p < 0.05 | L7 after Pythia8 |
|---|---|---|---|---|---|---|---|---|---|
| `P1 p p > e+ e-` | 40 sectors | 16/16 + MC 16/16; 16/16 + MC 16/16 | 120 points, 5e-16 | 60 points, 1e-15 | 842.51 ± 1 / 842.56 ± 0.88: -0.04 | 841.5 ± 2.9 / 843.4 ± 1.6: -0.57 | 0.1127 / 0.1130 (-0.2) | 0 of 20 (control 0), smallest 0.0799 | 0 of 16 (control 2), smallest 0.1643 |
| `P2 p p > e+ e- j` | 380 sectors | 112/112 + MC 112/112; 112/112 + MC 112/112 | 1140 points, 6e-16 | 270 points, 3e-14 | 161.5 ± 0.31 / 161.32 ± 0.3: +0.43 | 160.27 ± 0.85 / 161.6 ± 0.43: -1.39 | 0.2707 / 0.2728 (-0.7) | 0 of 25 (control 1), smallest 0.1038 | 0 of 16 (control 0), smallest 0.1792 |
| `P3 p p > t t~` | 68 sectors | 20/20 + MC 20/20; 20/20 + MC 20/20 | 204 points, 3e-16 | 108 points, 2e-16 | 658.9 ± 0.69 / 660.12 ± 0.71: -1.23 | 660.63 ± 1.8 / 658.6 ± 1.2: +0.93 | 0.2130 / 0.2148 (-0.8) | 0 of 20 (control 0), smallest 0.1821 | 1 of 16 (control 1), smallest 0.0309 |
| `P4 p p > t t~ j` | 470 sectors | 68/68 + MC 68/68; 68/68 + MC 68/68 | 1410 points, 2e-16 | 465 points, 1e-15 | 393.27 ± 1 / 393.05 ± 0.73: +0.17 | 394.99 ± 1.8 / 394.89 ± 1.4: +0.04 | 0.3133 / 0.3159 (-0.8) | 0 of 25 (control 0), smallest 0.4506 | 1 of 16 (control 2), smallest 0.0056 |
| `P5 p p > w+ j, CKM (c)` | 264 sectors | 168/168 + MC 168/168; 168/168 + MC 168/168 | 792 points, 0e+00 | 216 points, 3e-16 | 16104 ± 31 / 16054 ± 30: +1.16 | 16092 ± 71 / 16066 ± 49: +0.30 | 0.2599 / 0.2573 (+0.9) | 1 of 21 (control 0), smallest 0.0363 | 0 of 16 (control 1), smallest 0.0664 |
| `P5 [real=QCD]` | 264 sectors | 168/168 + MC 168/168; 168/168 + MC 168/168 | 792 points, 0e+00 | – | 14604 ± 27 / 14568 ± 32: +0.86 | 14534 ± 58 / 14568 ± 42: -0.46 | 0.2699 / 0.2710 (-0.3) | 1 of 21 (control 0), smallest 0.0121 | 2 of 16 (control 2), smallest 0.0134 |
| `P6 p p > w+ w-` | 32 sectors | 16/16 + MC 16/16; 16/16 + MC 16/16 | 96 points, 1e-15 | 48 points, 2e-13 | 104.92 ± 0.16 / 105.05 ± 0.13: -0.65 | 105.16 ± 0.36 / 104.95 ± 0.2: +0.49 | 0.0734 / 0.0717 (+0.9) | 0 of 19 (control 0), smallest 0.0638 | 1 of 16 (control 3), smallest 0.0208 |
| `P6 p p > w+ w- [QED] (a)` | 70 sectors | 38/38, 32 fail; 38/38, 32 fail | 210 points, 5e-16 | 96 points, 1e-13 | 80.188 ± 0.079 / 80.116 ± 0.078: +0.65 | – | – | – | – |
| `P7 p p > w+ j [QCD QED] (a)` | 204 sectors | 102/102; 102/102 | 612 points, 3e-16 | 216 points, 2e-16 | 15053 ± 62 / 14963 ± 51: +1.12 | – | – | – | – |
| `P8 p p > e+ e- j j` | 1450 sectors (*) | 412/412 + MC 412/412; 364/364 + MC 364/364 | 4350 points, 1e-15 | 1344 points, 2e-11 | 42.394 ± 0.16 / 42.263 ± 0.16: +0.59 | 42.189 ± 0.3 / 42.23 ± 0.24: -0.11 | 0.3313 / 0.3239 (+1.9) | 1 of 27 (control 0), smallest 0.0335 | 4 of 16 (control 2), smallest 0.0224 |
| `P8 [real=QCD]` | 1450 sectors (*) | 412/412 + MC 412/412; 364/364 + MC 364/364 | 4350 points, 1e-15 | – | – | 28.4 ± 0.098 / 28.367 ± 0.072: +0.27 | 0.3716 / 0.3714 (+0.2) | 0 of 27 (control 0), smallest 0.0708 | 2 of 16 (control 0), smallest 0.0127 |
| `P10 p p > w+{0} j` | 152 sectors | 56/56 + MC 56/56; 56/56 + MC 56/56 | 456 points, 0e+00 | 108 points, 3e-08 | 4143.6 ± 7.1 / 4146.9 ± 6.8: -0.33 | 4130.2 ± 14 / 4138.1 ± 8.8: -0.49 | 0.2491 / 0.2454 (+1.2) | 0 of 21 (control 3), smallest 0.6027 | 1 of 16 (control 1), smallest 0.0216 |
| `E1 e+ e- > j j` | 8 sectors | 4/4 + MC 4/4; 4/4 + MC 4/4 | 24 points, 3e-16 | 24 points, 1e-15 | 2.2018 ± 0.0023 / 2.2063 ± 0.0022: -1.44 | 2.1999 ± 0.0043 / 2.2023 ± 0.0023: -0.50 | 0.0666 / 0.0648 (+1.0) | 0 of 18 (control 0), smallest 0.1124 | 2 of 12 (control 1), smallest 0.0091 |
| `E2 e+ e- > t t~, mu+ mu- > t t~` | 4 sectors (*) | 4/4 + MC 4/4; 2/2 + MC 2/2 | 12 points, 0e+00 | 12 points, 0e+00 | 1.2484 ± 0.00071 / 1.2484 ± 0.00073: -0.02 | 1.247 ± 0.0012 / 1.2466 ± 0.0012: +0.28 | 0.0768 / 0.0785 (-0.9) | 2 of 20 (control 0), smallest 0.0274 | 1 of 15 (control 2), smallest 0.0246 |
| `E3 e+ e- > b b~ b b~` | 2 sectors | 2/2 + MC 2/2; 2/2 + MC 2/2 | 6 points, 0e+00 | 6 points, 6e-16 | 0.0065919 ± 2.4e-05 / 0.0066136 ± 2.2e-05: -0.67 | 0.0067025 ± 4.8e-05 / 0.0066193 ± 3e-05: +1.48 | 0.2846 / 0.2850 (-0.1) | 0 of 18 (control 0), smallest 0.1288 | 0 of 12 (control 0), smallest 0.4201 |
| `p p > t j $$ w+ w-` | 48 sectors | 24/24 + MC 24/24; 24/24 + MC 24/24 | 144 points, 0e+00 | 96 points, 0e+00 | 129.3 ± 0.15 / 129.37 ± 0.18: -0.30 | 130.41 ± 0.61 / 129.52 ± 0.41: +1.21 | 0.2894 / 0.2882 (+0.4) | 0 of 21 (control 2), smallest 0.0591 | 1 of 16 (control 1), smallest 0.0357 |
| `p p > j j (b)` | 1478 sectors (*) | 148/148 + MC 148/148; 136/136 + MC 136/136 | 4434 points, 4e-16 | 2049 points, 4e-15 | -5.5463e+07 ± 2.4e+05 / -5.5227e+07 ± 2.8e+05: -0.64 | -5.2217e+07 ± 2.3e+06 / -5.2105e+07 ± 1.6e+06: -0.04 | 0.5454 / 0.5423 (+0.9) | 0 of 18 (control 0), smallest 0.0700 | 1 of 14 (control 1), smallest 0.0019 |
| `p p > lp lm lp lm` | 120 sectors | 32/32 + MC 32/32; 32/32 + MC 32/32 | 360 points, 2e-15 | 180 points, 7e-14 | 0.024208 ± 4e-05 / 0.024216 ± 3.6e-05: -0.15 | 0.024118 ± 5.2e-05 / 0.024251 ± 4.5e-05: -1.93 | 0.1015 / 0.1033 (-1.1) | 1 of 39 (control 2), smallest 0.0315 | 0 of 16 (control 2), smallest 0.0667 |
| `p p > w+ w- h h` | 16 sectors | 16/16 + MC 16/16; 16/16 + MC 16/16 | 48 points, 0e+00 | 48 points, 1e-11 | 9.454e-06 ± 1.5e-08 / 9.4543e-06 ± 1.2e-08: -0.01 | 9.4726e-06 ± 1.2e-08 / 9.4664e-06 ± 8.8e-09: +0.42 | 0.0508 / 0.0501 (+0.7) | 0 of 23 (control 1), smallest 0.0936 | 0 of 16 (control 0), smallest 0.0602 |
| `p p > t t~ j j (d)` | 1830 sectors (*) | 188/188 + MC 188/188; 172/172 + MC 172/172 | 5490 points, 5e-16 | 2055 points, 2e-11 | – | – | – | – | – |
| `p p > t t~ j j [real=QCD]` | 1830 sectors (*) | 188/188 + MC 188/188; 172/172 + MC 172/172 | 5490 points, 5e-16 | – | – | 109.73 ± 0.65 / 109 ± 0.58: +0.84 | 0.3898 / 0.3860 (+1.5) | 0 of 27 (control 5), smallest 0.1132 | 0 of 16 (control 0), smallest 0.1415 |
| `w+ > j j` | 4 sectors | 2/2 + MC 1/2; 2/2 + MC 1/2 | 12 points, 0e+00 | – | 1.4173 ± 0.00034 / 1.4173 ± 0.00034: +0.00 | – | – | – | – |
| `z > j j` | – | – | – | – | 1.76 ± 0.00044 / 1.7609 ± 0.00045: -1.45 | – | – | – | – |

Rates and events use `[QCD]` unless the row says otherwise. L1, L2 (Born and reals) and L5 used the `[real=...]` version of the request.

- (a) The rates of this row are `[real=QED]` or `[real=QCD QED]` ones: the poles of P6 fail on both sides, and the extra-counterterm Born of P7 needs PR #679, which this tree did not have. The virtual of P7 is the full `[QCD QED]` one, both sides with the K49 fix. The rate of P7 has the leading Born order only, `QED^2=2 QCD^2=2`, see "Not caused by grouping".
- (b) A consistency check, not a physical rate: it is negative on both sides, also in the `g g > g g` channels, which have nothing to group. The same pt cut on both jets is the likely reason.
- (c) Grouped side with the K49 fix (`b84c6a5d7e`) on top of the tree below. Without it the output stops.
- (d) No rate with the virtual: `g g > t t~ g g` alone needs about 100 core hours for the first integration step, so a run does not fit in the two days of the queue. The virtual is compared at equal momenta instead, and the events with `[real=QCD]`.

The grouped virtuals of the other rows were generated before the K49 fix. A scan of their code (`loopmask.py`) finds no loop group with the first defect, and they agree with the ungrouped ones.

Reading of the table:

- **Rates (G4) pass.** 38 comparisons: every pull is below 3 (largest −1.93, four leptons MC@NLO), mean −0.03 ± 0.16, width 0.81. Four leptons had −2.34 with the three planned grouped seeds; the value listed includes three more, which were added because of that pull.
- The six ungrouped MC@NLO seeds of E3 scatter more than their errors (chi2 18.2 for 5), the grouped ones do not (2.6 for 2): a property of the integration of this process, not of grouping.
- **Events (G5) pass.** 18 cells together: 6 of 410 probabilities are below 0.05 (control 14), after the shower 17 of 277 (control 21). Fisher combination of each variable over its cells: the smallest is 0.35 for alpha_s among the variables that every cell has, and 0.16 for pt(j1) after the shower. The values pile up near 1, probably because runs with the same seed partly follow the same random numbers, see L6. The fractions of negative weights agree in every cell. No sign of a wrong shower scale.
- **y(j1) and cos theta of `p p > e+ e- j j`, open since K22, agree.** With 15 grouped and 18 ungrouped `[real=QCD]` seeds, and probabilities taken from random regroupings of whole seeds, eta(j1) has 0.82 and cos theta 0.83, and none of the 27 variables is below 0.05. The first 3 and 6 seeds alone had 6 of 27 below 0.05 (control 1), and eta(j2) stayed low (0.0007) with 9 and 12. A third sample, with that one test fixed before the runs, gave 0.051 with the opposite pattern; with all seeds eta(j2) has 0.38.
- **WWhh.** The last Higgs boson of the event record had a probability of 0.0001 in pt. The two Higgs bosons are not interchangeable in the record, on both sides (pt of the first against the last: chi2 846 for 12 ungrouped, 158 grouped), and how much depends on the set of integration channels. This is not physical: a Higgs taken at random has 0.70. The larger pt of the two had 0.022, and 0.99 in six new seeds per side, a test fixed before the runs. With all seeds (9 and 12, used in the table) no variable is below 0.05. `evcmp.py` now orders identical particles in pt.
- **P10, 3e-8 in the virtual:** the accuracy of the reduction. On one side alone, Ninja and COLLIER differ by 2.3e-8, and with CutTools the two sides agree to 8e-16.
- **CPU time at fixed order** (from the logs of these runs, shared nodes, not a benchmark). For the same relative error the grouped runs need 5.6 times more for four leptons, 4.0 for `p p > e+ e- j j` (one seed), 2.2 to 2.7 for `p p > w+ w-` (QCD and QED), `p p > w+ w- h h`, `p p > w+ j` with CKM and `e+ e- > j j`, 0.6 to 1.5 for the others and 0.3 for P7. A grouped point computes every flavour row (the Born costs 4 times more per point in four leptons), and more points were used. MC@NLO: 0.6 to 1.5.

Other requests of L1, L2 and L5. Unless the request says otherwise: `loop_sm-no_b_mass`; `p` and `j` are the gluon and all massless quarks of the model, `q` and `qx` the quarks and the antiquarks, `lp` and `lm` electrons and muons, `bb` is b and b~.

| Name | Request | L1 | L5, grouped; ungrouped | L2 |
|---|---|---|---|---|
| E3m0 | `e+ e- > b b~ b b~ [real=QCD]` | 2 sectors | 2/2 + MC 2/2; 2/2 + MC 2/2 | 6 points, 5e-16 |
| P10z | `p p > z{T} j [real=QCD]` | 380 sectors | 112/112 + MC 112/112; 112/112 + MC 112/112 | 1140 points, 1e-14 |
| a1 | `p p > e+ e- j [real=QCD]; add p p > mu+ mu- j [real=QCD]` | 760 sectors (*) | 224/224 + MC 224/224; 112/112 + MC 112/112 | 2280 points, 6e-16 |
| a2 | `p p > z j [real=QCD]; add p p > w+ j [real=QCD]` | 532 sectors | 168/168 + MC 168/168; 168/168 + MC 168/168 | 1596 points, 4e-14 |
| a3 | `p p > e+ e- [real=QCD]; add p p > b b~ [real=QCD]` | 124 sectors | – | – |
| a5 | `g u > e+ e- u [real=QCD]; add g d > e+ e- d [real=QCD]` | 28 sectors | 20/20 + MC 20/20; 20/20 + MC 20/20 | 84 points, 4e-16 |
| a6 | `g u > z u [real=QCD]; add g b > z b [real=QCD]` | 28 sectors | 20/20 + MC 20/20; 20/20 + MC 20/20 | 84 points, 6e-15 |
| aaqall | `e+ e- > aa qall [real=QCD]`, `qall = u d c s b u~ c~ d~ s~ b~`, `aa = u d c s b b~` | 10 sectors | – | – |
| addid | `e+ e- > j j [real=QCD] @1; add e+ e- > b b~ [real=QCD] @2` | 12 sectors | – | – |
| addother | `p p > w+ [real=QCD] @0; add p p > w+ j [real=QCD] @1` | 168 sectors | – | – |
| addrev | `p p > z [real=QCD]; add p p > w+ [real=QCD]` | 56 sectors | – | – |
| addsame | `e+ e- > j j [real=QCD]; add e+ e- > j j [real=QCD]` | 10 sectors | – | – |
| addsub | `e+ e- > j j [real=QCD]; add e+ e- > b b~ [real=QCD]` | 10 sectors | – | – |
| addsubL | `e+ e- > j j [real=QCD]; add e+ e- > b b~ [real=QCD]`, low-memory mode | 10 sectors | – | – |
| b1 | `p p > e+ e- j [real=QCD]; add p p > e+ ve j [real=QCD]` | 532 sectors | 168/168 + MC 168/168; 168/168 + MC 168/168 | 1596 points, 6e-16 |
| b3 | `u u~ > z g [real=QCD]; add g u > z u [real=QCD]; add d d~ > z g [real=QCD]` | 34 sectors | – | – |
| b4 | `p p > w+ [real=QCD]; add p p > w- [real=QCD]; add p p > z [real=QCD]` | 72 sectors | – | – |
| b5 | `p p > e+ e- j [real=QCD]`, low-memory mode | 380 sectors | – | – |
| b6 | `p p > z j [real=QCD]`, `p = g u d~`, `j = g u d~`, low-memory mode | 56 sectors | – | – |
| b7 | `p p > w+ j [real=QCD]`, `loop_sm-ckm`, low-memory mode | 264 sectors | – | – |
| b8 | `p p > lp lm [real=QCD]`, low-memory mode | 80 sectors | – | – |
| bbj | `p p > b b~ j [real=QCD]` | 466 sectors | 137/137 + MC 137/137; 137/137 + MC 137/137 | 1398 points, 1e-15 |
| big | `q qx > lp lm q qx QCD=2 QED=2 [real=QCD]` | – | 60/60; 60/60 | 1620 points, 7e-16 |
| big2 | `lp lm > q qx q qx [real=QCD]` | – | 20/20; 20/20 | 300 points, 5e-16 |
| ckmjj | `p p > w+ j j [real=QCD]`, `loop_sm-ckm` | 1320 sectors (*) | 768/768 + MC 768/768; 720/720 + MC 720/720 | 3960 points, 5e-16 |
| ckmtj | `p p > t j $$ w+ w- [real=QCD]`, `loop_sm-ckm` | 192 sectors | 144/144 + MC 144/144; 144/144 + MC 144/144 | 576 points, 0e+00 |
| ckmwj | `p p > w+ j [real=QCD]`, `loop_sm-ckm` | 264 sectors | 168/168 + MC 168/168; 168/168 + MC 168/168 | 792 points, 0e+00 |
| ckmwwj | `p p > w+ w- j [real=QCD]`, `loop_sm-ckm` | 528 sectors | 456/528, 262 fail + MC 76/528; 24/528, 6 fail + MC 2/528 | 1584 points, 4e-13 |
| dollar | `p p > e+ e- j $$ z [real=QCD]` | 380 sectors | 112/112 + MC 112/112; 112/112 + MC 112/112 | 1140 points, 0e+00 |
| ee4j | `e+ e- > j j j j [real=QCD]` | 90 sectors | 32/32 + MC 32/32; 32/32 + MC 32/32 | 270 points, 5e-16 |
| eebb | `e+ e- > q qx b b~ [real=QCD]` | 18 sectors | 10/10 + MC 10/10; 10/10 + MC 10/10 | 54 points, 5e-16 |
| eebbj | `e+ e- > bb j [real=QCD]` | 2 sectors | – | – |
| eebbj2 | `e+ e- > j b b~ [real=QCD]` | 8 sectors | 6/6 + MC 6/6; 6/6 + MC 6/6 | 24 points, 6e-16 |
| eebbz | `e+ e- > j j z [real=QCD]` | 10 sectors | 4/4 + MC 4/4; 4/4 + MC 4/4 | 30 points, 8e-16 |
| eejjj | `e+ e- > j j j [real=QCD]` | 40 sectors | – | – |
| forbt | `p p > e+ e- j / a [real=QCD]` | – | 112/112; 112/112 | 1140 points, 2e-14 |
| gdbbdj | `g d > bb d j [real=QCD]` | 16 sectors | 12/12 + MC 12/12; 12/12 + MC 12/12 | 48 points, 4e-16 |
| gdbbdjL | `g d > bb d j [real=QCD]`, low-memory mode | 16 sectors | – | – |
| gdbbjj | `g d > bb j j [real=QCD]` | 16 sectors | – | – |
| gqxbj | `g q > x jb [real=QCD]`, `jb = g u d c s b u~ d~ c~ s~ b~`, `x = g b b~` | 100 sectors | – | – |
| gqxjb | `g q > x jb [real=QCD]`, `jb = g u d c s b u~ d~ c~ s~ b~`, `x = g b` | 100 sectors | – | – |
| i1 | `u u > u u [real=QCD]` | 5 sectors | 5/5 + MC 5/5; 5/5 + MC 5/5 | 15 points, 0e+00 |
| i2 | `g g > j j [real=QCD]` | 148 sectors | – | – |
| i3 | `q q > z q q QED=1 [real=QCD]` | 145 sectors (*) | 58/58 + MC 58/58; 34/34 + MC 34/34 | 435 points, 1e-15 |
| i4 | `q q > w+ w+ d2 d2 QCD=0 QED=4 [real=QCD]`, `q = u c`, `d2 = d s` | 22 sectors | 17/17 + MC 17/17; 17/17 + MC 17/17 | 66 points, 2e-15 |
| i5 | `e+ e- > q qx q qx [real=QCD]`, `q = u d`, `qx = u~ d~` | 8 sectors | 8/8 + MC 8/8; 8/8 + MC 8/8 | 24 points, 5e-16 |
| i6 | `p p > z z [real=QCD]` | 40 sectors | – | – |
| i7 | `p p > a a j [real=QCD]` | 380 sectors | 112/112 + MC 112/112; 112/112 + MC 112/112 | 1140 points, 0e+00 |
| j1j2 | `e+ e- > j1 j2 [real=QCD]`, `j1 = c d b~`, `j2 = g c u d b d~ s` | 4 sectors (*) | 4/4 + MC 4/4; 2/2 + MC 2/2 | 12 points, 3e-16 |
| llj | `p p > lp lm j [real=QCD]`, `lp = e+ mu+ ta+`, `lm = e- mu- ta-` | 1140 sectors | 224/224 + MC 224/224; 224/224 + MC 224/224 | 3420 points, 1e-15 |
| nob1 | `p p > t b~ j $$ w+ w- [real=QCD]`, `loop_sm` | 112 sectors | 40/40 + MC 40/40; 40/40 + MC 40/40 | 336 points, 0e+00 |
| nob2 | `p p > e+ e- b b~ [real=QCD]`, `loop_sm` | 68 sectors | – | – |
| polbbj | `e+ e- > z{0} bb j [real=QCD]` | 2 sectors | – | – |
| ppbbdj | `p p > bb d j [real=QCD]`, `p = g u d c s u~ d~ c~ s~` | 32 sectors | – | – |
| qeddy | `p p > e+ e- [real=QED]`, `p = g u c d s u~ c~ d~ s~ a`, `loop_qcd_qed_sm` | 70 sectors | 38/38; 38/38 | 210 points, 2e-15 |
| qedll | `p p > lp lm [real=QED]`, `loop_qcd_qed_sm` | 96 sectors | 24/24; 24/24 | 288 points, 2e-15 |
| qedwj | `p p > w+ j [real=QED]`, `loop_qcd_qed_sm` | 152 sectors | 76/76; 76/76 | 456 points, 3e-16 |
| qqzbb | `q qx > z b b~ [real=QCD]` | 30 sectors | 18/18 + MC 18/18; 18/18 + MC 18/18 | 90 points, 7e-16 |
| slasha | `p p > e+ e- j / a [real=QCD]` | 380 sectors | – | – |
| ssww | `p p > w+ w+ j j QCD=0 QED=4 [real=QCD]`, `loop_sm` | 116 sectors | 70/70 + MC 70/70; 70/70 + MC 70/70 | 348 points, 3e-15 |
| tdec | `t > b j j QED=2 QCD=0 [real=QCD]`, `loop_sm` | 6 sectors | 3/3 + MC 1/3; 3/3 + MC 1/3 | 18 points, 0e+00 |
| tdecl | `t > b lp vl QED=2 QCD=0 [real=QCD]`, `lp = e+ mu+ ta+`, `vl = ve vm vt`, `loop_sm` | 3 sectors | – | – |
| topL | `p p > t j $$ w+ w- [real=QCD]`, low-memory mode | 48 sectors | – | – |
| ttj_gudU | `p p > t t~ j [real=QCD]`, `p = g u d u~`, `j = g u d u~` | 150 sectors | 96/104 + MC 104/104; 98/104 + MC 104/104 | 450 points, 2e-16 |
| va1 | `p p > e+ e- [QCD]; add p p > mu+ mu- [QCD]` | 80 sectors (*) | 32/32; 16/16 | 120 points, 1e-15 |
| vbf | `p p > h j j QCD=0 $$ w+ w- z [real=QCD]` | 734 sectors (*) | 332/332 + MC 332/332; 284/284 + MC 284/284 | 2202 points, 3e-15 |
| vexb | `p p > t t~ / b [QCD]`, `p = g u c d s u~ c~ d~ s~` | – | – | 108 points, 3e-15 |
| vexu | `p p > e+ e- / u [QCD]` | – | – | **different**, 48 points (K48, refused now) |
| vjj | `g u > j j [QCD]` | 20 sectors | 11/11; 11/11 | 12 points, 0e+00 |
| vll4 | `u u~ > lp lm lp lm [QCD]` | 12 sectors | 8/8; 8/8 | 18 points, 1e-14 |
| vx1 | `p p > z j [QCD]`, `p = g u d~`, `j = g u d~` | 56 sectors | 44/44; 44/44 | 36 points, 1e-15 |
| vx11 | `e+ e- > x y [QCD]`, `x = u u~ d`, `y = d d~ u~ g` | 4 sectors | 4/4; 4/4 | 12 points, 1e-15 |
| vx4 | `u q > u q [QCD]`, `q = u d` | 11 sectors | 11/11; 11/11 | 21 points, 2e-16 |
| vx7 | `a1 a2 > w+ j [QCD]`, `a1 = u d~`, `a2 = u~ d g` | 28 sectors | 20/20; 20/20 | 18 points, 0e+00 |
| wdec3 | `w+ > j j j QED=1 QCD=1 [real=QCD]`, `loop_sm` | 14 sectors | 6/6 + MC 1/6; 6/6 + MC 1/6 | 42 points, 0e+00 |
| wj | `p p > w+ j [real=QCD]` | 152 sectors | 56/56 + MC 56/56; 56/56 + MC 56/56 | 456 points, 0e+00 |
| wwj | `p p > w+ w- j [real=QCD]` | 380 sectors | 208/208, 74 fail + MC 208/208; 208/208, 72 fail + MC 208/208 | 1140 points, 6e-15 |
| x1 | `p p > z j [real=QCD]`, `p = g u d~`, `j = g u d~` | 56 sectors | 44/44 + MC 44/44; 44/44 + MC 44/44 | 168 points, 4e-14 |
| x10 | `u u~ > lp lm lp lm [real=QCD]`, `lm = e- mu- ta-` | 12 sectors | 8/8 + MC 8/8; 8/8 + MC 8/8 | 36 points, 7e-16 |
| x11 | `e+ e- > x y [real=QCD]`, `x = u u~ d`, `y = d d~ u~ g` | 4 sectors | 4/4 + MC 4/4; 4/4 + MC 4/4 | 12 points, 3e-16 |
| x12 | `e+ e- > x y g [real=QCD]`, `x = u c d s`, `y = u~ c~ b~` | 16 sectors | 6/6 + MC 6/6; 6/6 + MC 6/6 | 48 points, 4e-16 |
| x13 | `l q > l q [real=QCD]`, `l = e- mu-`, `q = u c b` | 18 sectors | 6/6 + MC 6/6; 6/6 + MC 6/6 | 54 points, 4e-16 |
| x14 | `p p > a j [real=QCD]`, `p = g b b~ u u~`, `j = g d d~ b` | 68 sectors | 52/52 + MC 52/52; 52/52 + MC 52/52 | 204 points, 0e+00 |
| x2 | `p p > z j [real=QCD]`, `p = g u d s u~ d~ s~`, `j = g c b c~ b~` | 60 sectors | 32/32 + MC 32/32; 32/32 + MC 32/32 | 180 points, 5e-15 |
| x3 | `p p > j j [real=QCD]`, `p = g u u~`, `j = g u u~ c c~` | 210 sectors | 140/140 + MC 140/140; 140/140 + MC 140/140 | 630 points, 0e+00 |
| x4 | `u q > u q [real=QCD]`, `q = u d` | 11 sectors | 11/11 + MC 11/11; 11/11 + MC 11/11 | 33 points, 0e+00 |
| x5 | `q r > q r [real=QCD]`, `q = u d s`, `r = d b` | 35 sectors | 11/11 + MC 11/11; 11/11 + MC 11/11 | 105 points, 0e+00 |
| x6 | `q qx > e+ e- g [real=QCD]`, `q = u c d`, `qx = u~ s~ b~` | 10 sectors | 8/8 + MC 8/8; 8/8 + MC 8/8 | 30 points, 2e-16 |
| x7 | `a1 a2 > w+ j [real=QCD]`, `a1 = u d~`, `a2 = u~ d g` | 28 sectors | 20/20 + MC 20/20; 20/20 + MC 20/20 | 84 points, 0e+00 |
| x8 | `p p > w+ w- j [real=QCD]`, `p = g u d u~ d~`, `j = g u d u~ d~` | 152 sectors | 152/152 + MC 152/152; 152/152 + MC 152/152 | 456 points, 6e-15 |
| x9 | `p p > lp lm [real=QCD]`, `lm = e- ta-`, `p = u d u~ d~ g` | 16 sectors | 16/16 + MC 16/16; 16/16 + MC 16/16 | 48 points, 5e-16 |
| y1 | `p p > w+ w- j [real=QCD]`, `p = g u d b~`, `j = g u s d~ b` | 28 sectors | 28/28 + MC 28/28; 28/28 + MC 28/28 | 84 points, 1e-15 |
| y10 | `q qx > w+ g [real=QCD]`, `q = u c`, `qx = d~ s~`, `loop_sm-ckm` | 36 sectors | 24/24 + MC 24/24; 24/24 + MC 24/24 | 108 points, 0e+00 |
| y11 | `p p > w+ j [real=QCD]`, `p = g u d~ s`, `j = g u~ c d`, `loop_sm-ckm` | 66 sectors | 56/56 + MC 56/56; 56/56 + MC 56/56 | 198 points, 0e+00 |
| y12 | `p p > z j [real=QCD]`, `p = g b b~`, `j = g u u~ b` | 48 sectors | 36/36 + MC 36/36; 36/36 + MC 36/36 | 144 points, 4e-14 |
| y13 | `e+ e- > z x y [real=QCD]`, `x = u d s`, `y = u~ c~ d~` | 4 sectors | 4/4 + MC 4/4; 4/4 + MC 4/4 | 12 points, 8e-16 |
| y14 | `e+ e- > x y x y [real=QCD]`, `x = u d s`, `y = u~ d~ b~` | 8 sectors | 8/8 + MC 8/8; 8/8 + MC 8/8 | 24 points, 5e-16 |
| y15 | `lp lm > q qx g [real=QCD]`, `q = u d`, `qx = u~ s~` | 16 sectors | 6/6 + MC 6/6; 6/6 + MC 6/6 | 48 points, 4e-16 |
| y16 | `p p > lp vl j [real=QCD]`, `lp = e+ mu+ ta+`, `vl = ve vm vt` | 456 sectors | – | – |
| y17 | `p p > lp lm vl vx [real=QCD]`, `vl = ve vm`, `vx = ve~ vm~`, `p = u u~ d d~` | 96 sectors (*) | 48/48 + MC 48/48; 80/80 + MC 80/80 | 288 points, 3e-15 |
| y18 | `q qx > lp lm [real=QED]`, `lm = e- mu- ta-`, `q = u d`, `qx = u~ d~ s~`, `loop_qcd_qed_sm` | 24 sectors | 12/12; 12/12 | 72 points, 2e-16 |
| y19 | `p p > t t~ QCD^2=2 QED^2=2 [real=QED]`, `p = u c d s u~ c~ d~ s~`, `loop_qcd_qed_sm` | 96 sectors | 48/48; 48/48 | 288 points, 3e-16 |
| y20 | `p p > z j [real=QED]`, `p = g u u~ d`, `j = g u c~ d`, `loop_qcd_qed_sm` | 70 sectors | 60/60; 60/60 | 210 points, 9e-14 |
| y3 | `q1 q2 > z j [real=QCD]`, `q1 = u d s~`, `q2 = c b~ u~`, `j = g u d~` | 10 sectors | 8/8 + MC 8/8; 8/8 + MC 8/8 | 30 points, 5e-15 |
| y4 | `q1 q2 > q1 q3 [real=QCD]`, `q1 = u d`, `q2 = u s`, `q3 = d s` | 18 sectors (*) | 12/12 + MC 12/12; 6/6 + MC 6/6 | 54 points, 2e-16 |
| y5 | `q1 q2 > z q3 q3 QED=1 [real=QCD]`, `q1 = u d`, `q2 = u s`, `q3 = u d s` | 23 sectors | 23/23 + MC 23/23; 23/23 + MC 23/23 | 69 points, 1e-15 |
| y6 | `q qx > q qx [real=QCD]`, `q = d s b`, `qx = d~ s~ b~` | 90 sectors | 18/18 + MC 18/18; 18/18 + MC 18/18 | 270 points, 0e+00 |
| y7 | `q qx > z q qx QED=1 [real=QCD]`, `qx = u~ d~` | 72 sectors | 60/60 + MC 60/60; 60/60 + MC 60/60 | 216 points, 9e-16 |
| y8 | `g jx > j j [real=QCD]`, `jx = g u u~` | 188 sectors | – | – |
| y9 | `q qx > w+ g [real=QCD]`, `q = u c`, `qx = d~ s~` | 20 sectors | 8/8 + MC 8/8; 8/8 + MC 8/8 | 60 points, 0e+00 |
| z3 | `p p > e+ e- j / z [real=QCD]` | 380 sectors | – | – |
| z4 | `p p > a j [real=QCD]` | 380 sectors | 112/112 + MC 112/112; 112/112 + MC 112/112 | 1140 points, 0e+00 |
| z5 | `p p > w+{T} w-{0} [real=QCD]` | 40 sectors | – | – |
| z6 | `p p > h z [real=QCD]` | 40 sectors | – | – |
| z7 | `g g > z b b~ QED=1 [real=QCD]` | 24 sectors | 16/16 + MC 16/16; 16/16 + MC 16/16 | 72 points, 3e-15 |
| zbbj | `z > bb j QED=1 QCD=0 [real=QCD]` | 2 sectors | – | – |
| zdec3 | `z > j j j QED=1 QCD=1 [real=QCD]` | 40 sectors | – | – |
| zdecp | `z > a1 a2 QED=1 QCD=0 [real=QCD]`, `a1 = u d b`, `a2 = u~ s~ b~ g` | 4 sectors | 4/4 + MC 1/4; 4/4 + MC 2/4 | 12 points, 4e-16 |
| zj4 | `p p > z j [real=QCD]`, `p = g u c u~ c~`, `j = g u c u~ c~` | 152 sectors | 56/56 + MC 56/56; 56/56 + MC 56/56 | 456 points, 4e-14 |
| zjnob | `p p > z jx [real=QCD]`, `jx = g u d c s b u~ c~ d~ s~` | 352 sectors | – | – |
| zjqed | `p p > z j QCD^2=2 QED^2=2 [real=QED]`, `loop_qcd_qed_sm` | 280 sectors | 136/136; 136/136 | 840 points, 9e-14 |
| zzj | `p p > z z j [real=QCD]` | 380 sectors | 112/112 + MC 112/112; 112/112 + MC 112/112 | 1140 points, 2e-14 |

## Defects found

| No. | Kind | Where | What |
|---|---|---|---|
| K47 | stop, **still open** | `launch_ext_program.py` (`limits_input`) | `launch` of `output standalone_fortran --fks --limits` dies at configuration 51 of a P directory. Example: `define q = u d s c b; generate q q > z q q QED=1 [real=QCD]` with `loop_sm-no_b_mass`, 58 configurations. The aMC@NLO interface is not affected. |
| K48 | silent, wrong content; **fixed** | `diagram_generation.py`, `madgraph_interface.py` | A forbidden member of a merged group is ignored at tree level. `g q > z q / b [real=QCD]`, q = u d s c b, keeps the b row. It is also in the LO grouping of main (`g q > z q / b`). At NLO, `p p > t t~ / b [QCD]` keeps reals with an internal b (4 configurations), and `p p > e+ e- / u [QCD]` keeps the reals of the u u~ row but not its loops: the grouped output stops at the pole check, where the ungrouped one makes that directory `[LOonly=QCD]`. Fixed at LO in `18a266e681`. At NLO such a request is refused since then with grouping on: "can not name some flavors only of a merged particle". |
| K49 | stop, with a wrong virtual behind it; **fixed** | `helas_call_writers.py`, `helas_objects.py`, `loop_helas_objects.py` | Grouped virtuals whose rows attach different wavefunctions, with or without the CKM matrix, see below. Fixed in `b84c6a5d7e`, and in the C++ virtual of the mg7 outputs in `b700c02896`. |

### K49: momenta and flavours of the loops of a grouped virtual

Reproducer: `set nlo_flavor_grouping True; import model loop_sm-ckm; define q = u c; define qx = d~ s~; generate q qx > w+ g [virt=QCD]`, or `p p > w+ j [QCD]`. The rows u d~ and c s~ are right, the rows u s~ and c d~ are not. There are two causes.

1. **Momenta of the reduction.** Loops with the same denominators are added and reduced once, with the external momenta of the wavefunctions attached to the group's first loop. Those wavefunctions are only computed for the rows of that loop: here the W is attached to the quark by one wavefunction for the diagonal couplings and another for the others. The u s~ row was reduced with the momenta of an earlier phase-space point. MadLoop's own check then stops with "energy is not conserved (flag:CT692)". That check looks at one sign of the violation only. `compile` still returns 0 and prints no error, and the later run stops.
2. **Flavour mask of a loop.** A loop amplitude took the mask of its whole diagram, and the R2 counterterms of the W vertex, all in one diagram, cover every row. The vertex loops with the diagonal couplings were therefore also evaluated for u s~, where they join a c to the external u. The virtual is then up to 30 % off, and the single pole with it. The first cause hides this one, and the pole check would catch it in an NLO run, but not in a standalone `[virt=QCD]` output.

The first cause is not limited to the CKM matrix. The review of the fix found it in the grouped `u q > u q [virt=QCD QED]` with `loop_qcd_qed_sm` (diagonal CKM): the row u d > u d got the wrong momenta next to u u > u u, and that call never returned.

**The fix is merged on the NLO branch (`b84c6a5d7e`).** Each row is reduced with the first loop kept for it, and a loop is kept only for the rows it closes for. `GroupedLoopCkmFlavorTest` covers both causes and is named in the workflow. Checks:

- Phase 4a: the 216 points of `p p > w+ j [QCD]` agree to 3e-16 and all 120 pole checks pass, against a stop in each of the 6 directories before. `p p > w+ w-` (QCD and QED), `u u~ > lp lm lp lm` and `u q > u q` do not change. Rates and events agree (row P5).
- Independent review (another session, not repeated here): 15 grouped processes against ungrouped, with |Vus| and |Vcd| made different, crossed legs, W-, W exchange between quark lines, five reductions and quadruple precision, all within MadLoop's accuracy. With the fix all rows of `u q > u q [virt=QCD QED]` agree to 1.5e-12.

## Not caused by grouping

- `p p > w+ w- j` with `loop_sm-ckm` stops in `test_MC` with "more than one possibility for clustering" (`cluster.f`), on both sides. **Main has it too**: `g u > w+ w- c [real=QCD]`.
- Many limits of `p p > w+ w- j` fail on both sides, in the same sectors. With `loop_sm-no_b_mass` all failing configurations have a b quark in the initial state (32 ungrouped, 33 grouped, of 208; same sectors except one). A t > w+ b resonance close to the test points is the likely reason; this was not proven. At equal momenta the two sides agree.
- `p p > w+ w- [QED]`: soft-photon limits settle 1e-4 to 1e-3 away from 1 at some points, and the single poles of MadFKS and MadLoop differ by 0.05 to 0.4 %, on both sides. `launch` with the virtual is refused ("Poles do not cancel"). Not the W width: the same with WW = 0 compiled in. The cause is unknown.
- The photon recombination accepts one photon only: `p p > w+ j QED^2=4 QCD^2=4 [real=QCD QED]` with `loop_qcd_qed_sm` stops at launch with "too many photons 2" (`recmom.f:146`, from `u d~ > w+ a a`), on both sides. Without the recombination (`lepphreco = quarkphreco = False`) the launch works but the ungrouped rate does not converge (4e9 ± 4e9 pb after three steps): a quark and a collinear photon are then two objects for the cuts. With `QED^2=2 QCD^2=2` there is no final state with two photons, the recombination stays on, and the rate converges.
- `MLReductionLib = 1` (CutTools alone, double precision) fails every pole check of `p p > w+{0} j [QCD]`, 216 of 216, with the same numbers on both sides; the default list `6|7|1` passes. Not followed up.
- `CTModeRun = 4` (quadruple precision) in `MadLoopParams.dat` makes `BinothLHA` spin in its first call: `p p > w+{0} j [QCD]` wrote no point in 24 CPU hours in any of the 12 directories, on both sides. Not followed up.
- `test_ME` can end early at `Error #1 in eikonal_reduced` (massive emitter, 1-y below 1e-8, about 7e-5 per point). The interface then prints "Passed", because `parse_test_mx_log` only looks for "FAILED".
- `import model sm; customize_model ...; generate ... [QCD]` loads `loop_sm` and silently drops the changes. An edited `loop_sm` is kept.
- The four-fermion test model has no QED order, so any NLO request with it stops with `KeyError: 'QED'`, on both sides.

## L10, robustness

| Item | Result |
|---|---|
| Four-fermion model (K9) | The fallback to physical flavours works and says so. No NLO rate is possible with the test model (above). |
| Forbidden particles | `p p > e+ e- j / a`: 112 configurations equal, to 2e-14 (Born with azimuthal terms) and 1e-15 (all the rest); `/ b` and `/ u` are K48, refused now; `$` is refused on both sides |
| Restricted models | `loop_sm`, `loop_sm-no_b_mass` and `loop_sm-ckm` generate; each is used in the table |
| `--mask=False` | No effect on an aMC@NLO output: the files are identical. `help output` lists it for madevent and standalone_fortran only. |
| More than 64 mask bits (K11) | `q q~ > lp lm q q~ [real=QCD]`, 90 real rows and two mask words: 60 configurations equal to 7e-16 and all limits pass. `lp lm > q q~ q q~` as well (20 configurations, 5e-16). |
| Model edited after the import | Refused when the output needs physical flavours, as it must. With grouping on the edited model is kept. |
| Mixed flavour classes | The stops "Cannot sum different physical Born classes" and "Physical FKS class" (`fks_singular.f`) were never reached, in any `test_MC` or run of this note |
| Loop-induced (P9) | `g g > z z`, `g g > w+ w-`, `g g > h g` and `g q > h q` `[noborn=QCD]`: equal to 1e-14 at the point of `check_sa.f` |
| P7, `[QCD QED]` | The Fortran Born of the extra counterterms divided twice by `DENOM` on the tree of this note, on both sides. Fixed since by PR #679 (`daa7665745`); P7 was not run again. |

## Tests added

- `TestNLOGroupingStructure` (`tests/unit_tests/fks/`), 6 tests: numbers of physical sectors and Born rows, against the independent L1 tool. A lost sector, a doubled sector, wrong factors and unfiltered pairs each make a test fail.
- `test_calculate_xsect_nlo_grouped_dy_vs_mg5` and `test_gen_evt_nlo_grouped_dy_vs_mg5` (`tests/acceptance_tests/test_cmd_amcatnlo.py`): fixed order and parton-level MC@NLO events of the grouped `p p > e+ e- [QCD]` against the MG5 v3.8.0 rate, 1.5 minutes each on the cluster once CutTools and IREGI are built.

## Traps for the next phase

- `compile` returns 0 when `check_poles` stops: count the PASSED lines, 20 per directory.
- `grep " 0 FAILED"` also matches the `test_MC` half of a line. Compare "x of y configurations" as well.
- `param_card.dat` is compiled in (`Source/param_card.inc`): a changed width needs `libmodel` rebuilt.
- Pythia8 needs `PDF:lepton = off` for e+ e- events without ISR, or half of the events fail.
- Comparing samples: `P8r.*` also matches seeds added later. Two "independent" samples that shared files showed a false 5 sd effect; `repbins.py` now refuses that. Histograms with many sparse bins give too small chi2 probabilities; `perm.py` takes them from regroupings of the seeds.
- The labels of identical particles in the events are not physical.
- A job killed by its time limit leaves an intermediate "Total cross section" in the log: require the end of the run.
- Never run two jobs in one output directory, and start several generations in a tree only after CutTools and IREGI are built in it.

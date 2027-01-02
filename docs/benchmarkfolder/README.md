# MadLoop for quarkonium at one loop: report

`benchmark.pdf` is the validation, reducer and performance report of the
one-loop virtuals of processes with S-wave and P-wave bound states in MadLoop
(branch `onia_loop`; usage and design in `docs/onia_loop.md`), with the S-wave
onium + jet virtuals against the MG5 2.5.5 onia outputs, the decays of bound
states and the loop-induced processes with bound states.

| Path | Content |
|---|---|
| `benchmark.typ`, `style.typ` | the report (Typst 0.15), in the style of the pyAmpliCol one-loop report |
| `data/*.json` | the tables of the report, written by `scripts/collect.py` |
| `data/raw/` | the campaign records behind them (`validate.json`: TIRust, 100 saved points per case, at e88930756f on the pin e4f03f1, 2027-01-01; `reducers.json`: every library, 10 points, and `pwave/validate_pwave21.json`: the 2 -> 1 P waves, 100 saved points, both of the same run (the records of the former pin 6ba4b53, 2026-12-03 at feb08a8fb2, are in git: `git show e88930756f:docs/benchmarkfolder/data/raw/validate.json`, and so on for the other two and `research/mg255_swave/data/cmp_*.json`, those of 2026-11-27 at 47557d1af4); `validate_before_guard.json`, the first three cases before the bound-state reducer guard; `timing/*.json`: changes A to E, timed at 9b466c0e3b on 2026-12-03 (15 pairs, each process on an idle core; `timing_4ba297a911/`: the campaign before); `timing_A_B_B2/`: the first three alone; `pwave/`: `pw_check.py` and `ps_term.py` of the P-wave cases, and the J/psi chi_cJ runs; `two_pwave/`: the two-P-wave comparison and runs, and `appb_*` of `research/two_pwave/appendix_b.py` and `research/pwave_fd/unequal_mass.py` against app. B of the two-P-wave manuscript; `validate_tirust*.json`: the J/psi eta_c case on unpinned TIRust builds; `v16all/`: every example rerun on TIRust da7902b + bridge v16, with the 2.5.5 points also in quadruple precision and with the heavy quarks excluded from the loops, and `pinned1c130a81_*`, the validation and 2.5.5 records of the old pin; `pin_e4f/`: the pin e4f03f1 (since 2026-12-08): `campaign/`, the v16all campaign on it with `compare_v16.py` against the 6ba4b53 and da7902b records (`compare.txt`), `val/`, the run script of the validation and the reducers with `compare_val.py` against the 6ba4b53 records in git, `two_pwave/`, g g > chic1 chib0, and `stability/`, the 44 stability profiles (suffix `e4f`, `e4fep` with the 80-bit switch); `pin6ba/`: the former pin 6ba4b53, its scratch build script, the v16all campaign on it with `compare_v16.py` against the da7902b records, and the near-threshold g g > Jpsi g points of `onia_fks`), scratch paths replaced by `WORK` |
| `scripts/collect.py` | campaign results to `data/*.json` |
| `research/literature.md` | analytic references and their conventions |
| `research/perf_audit.md`, `research/perf_audit_results/` | the MadLoop Fortran performance audit |
| `research/tirust_qp_repro/` | reproducers of the open TIRust items |
| `research/mg255_swave/` | the S-wave onium + jet comparison with MG5 2.5.5 (`data/cmp_*.json`) |
| `research/swave22/` | the 2 -> 2 S-wave processes in six frames and their Ward identity, in double and quadruple precision (README there) |
| `research/aa_bcbc/` | a a > Bc+ B*c- at six points against the analytic amplitudes of arXiv:2005.07317 (README there; `data/aa_bcbc.json` is read by `benchmark.typ`) |
| `research/bc_octet_decay/` | the 1/eps pole of decaying P-wave octets with unequal constituent masses: the R -> 1/R branch of `ONIA_PW_SOFT_POLE` (README there; `data/summary.json` is read by `benchmark.typ`) |
| `research/gluon_across_w/` | the loops with a gluon across a W, Z, photon or Higgs boson, which MadLoop dropped for `[virt=QCD]` up to 0714979dac and now keeps with bound states: which processes, how much, and whether the virtual with them is complete (README there; `summary.json` is read by `benchmark.typ`) |
| `research/pwave_fd/` | the P-wave checks: finite differences, literature values, poles |
| `research/onium_decay/` | the one-loop decays of bound states: He and Huang's H > l+ l- a, colour octets against their productions, P waves into P waves (`data/`, read by `collect.py --decays`) |
| `research/loop_induced/` | the loop-induced processes: frames, precision, HELAC-Onia, finite differences, the pole of two P waves (`data/`, read by `collect.py --loop-induced`) |
| `research/stability/` | the stability profiles (after appendix C of arXiv:1604.01363): `stability.py` |
| `research/estimate_gap/` | the trace of MadLoop's estimate gap at the softest u u~ > eta_c g point (double-precision loop coefficients of two nearly degenerate pentagons, amplified by the contraction) |
| `scripts/stability_plot.py`, `figures/stability.svg`, `figures/stability_octets.svg`, `figures/stability_v16.svg`, `figures/stability_v16_octets.svg`, `figures/stability_pin.svg`, `figures/stability_pin_octets.svg`; `scripts/stability_e4f.py`, `figures/stability_e4f.svg`, `figures/stability_e4f_octets.svg`, `data/stability_e4f.json` | their figures (the P-wave colour octets in the second; then TIRust da7902b + bridge v16, and the former pin 6ba4b53, against the builds of the records) and `data/stability.json`; the profiles on the pin e4f03f1 (`data/raw/pin_e4f/stability`) against the former pin |

## Reproduction

From the repository root, with the toolchain of `tools/tirust_env.sh` and
TIRust installed (`install tirust`):

```sh
source tools/tirust_env.sh
# validation: every S-wave case and the 2 -> 1 P waves, TIRust, 100 saved points
# (--momenta RECORD.json evaluates the points saved in a record: data/raw/pin_e4f/val/run_val.sh)
python3 tools/onia_loop_validate.py --work WORK/val --cases swave --libs 9 \
    --npoints 100 --jobs 11 --json WORK/validate.json
python3 tools/onia_loop_validate.py --work WORK/val --cases pwave --libs 9 \
    --npoints 100 --jobs 9 --json WORK/validate_pwave21.json
# reducers: every S-wave case, every library, 10 points each
python3 tools/onia_loop_validate.py --work WORK/red --cases swave --libs 9 3 8 6 7 1 \
    --npoints 10 --timeout 240 --jobs 11 --json WORK/reducers.json
# timing: one call per process, baseline checkout first (see the report)
python3 tools/onia_loop_timing.py --root base=BASELINE_CHECKOUT --root cand=. \
    --model loop_sm --process "g g > t t~ [virt=QCD]" --work WORK/gg_ttx \
    --libs "6|7|1" --npoints 100 --pairs 15 --json WORK/timing/gg_ttx.json
# the report (data/raw/ holds the records of the report; copy WORK/*.json there)
cd docs/benchmarkfolder
python3 scripts/collect.py --validation data/raw/validate.json \
    --validation-extra data/raw/validate_tirust08cca00.json data/raw/validate_tirustda7902b.json \
    --reducers data/raw/reducers.json --timing data/raw/timing \
    --two-pwave data/raw/two_pwave --v16all data/raw/v16all \
    --mg255 research/mg255_swave/data --pwave data/raw/pwave \
    --decays research/onium_decay/data --loop-induced research/loop_induced/data \
    --git $(git rev-parse --short=10 HEAD) --date YYYY-MM-DD
typst compile benchmark.typ benchmark.pdf
```

Build the PDF in the environment of `tools/tirust_env.sh`: its
`TYPST_FONT_PATHS` gives Typst the Libertinus and DejaVu fonts, the bold face
of DejaVu Sans included. Without it the table headers are set in another face,
the tables wrap differently and the page count changes (41 instead of 42
pages on 2026-11-29); the text is the same.

The timing processes and settings are those of the timing table of the
report. The 2.5.5 and P-wave inputs are made by the scripts of
`research/mg255_swave` and `research/pwave_fd` (their READMEs). On this host `make` needs `SHELL` set to an existing bash
(`make SHELL=$(command -v bash)`), as `/bin/bash` is missing.

## The TIRust benchmark workspace

On `main` this directory is the git-ignored workspace of the TIRust benchmark
bundle (`docs/tirust-benchmarks.md`), which also has a `benchmark.typ`,
`benchmark.pdf`, `style.typ` and `README.md`. Its restore tool refuses to
overwrite changed files, so restore that bundle in a checkout without this
report.

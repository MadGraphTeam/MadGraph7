# First-emission survival on common Born states

This measurement separates the radiation law from the remaining ingredients
of the matched event. It compares MG's conditional list survival with the
frequency of empty Pythia showers above a threshold, using identical Born
momenta, incoming flavours, colours and recorded starting scales.

The reference here is a **positive Born ensemble**. It is distinct from the
signed MC@NLO–Δ event prediction in the differential comparisons. The selection
of the S scale owner in a full NLO event can change when several sectors
contribute to its weight. The matching table per colour line, the product
over marked sites in Δr, the first emission in the shower, and the final
vector recoil are different quantities.

## Workflow

Run from the MadGraph7 root. Use a private work directory, a configured
`PYTHIA8` pointing at the installed shower and its `PYTHIA8DATA`, and the
same run environment as for `generate.py`. The example uses Drell–Yan.

```sh
L=tests/validation/deltar/local_emission
S=$L/sudakov
mkdir -p "$WORK/procs"
python3 -I "$L/generate.py" "$WORK/procs/dy" dy --prepare-only \
    --mode 3 --folds 1 --jobs 2 --events 15000 --seed 61001
python3 -I "$S/patch_probe.py" "$WORK/procs/dy"
python3 -I "$S/run_mg.py" "$WORK" dy probe 15000 61001
python3 -I "$S/parse_probe.py" "$WORK/data/dy_probe" 1
g++ -std=c++17 -O2 -I"$PYTHIA8/include" "$S/py_first.cc" \
    -L"$PYTHIA8/lib" -lpythia8 -ldl -o "$WORK/py_first"
python3 -I "$S/replay.py" "$WORK" "$WORK/py_first" dy
python3 -I "$S/survival.py" "$WORK" "$WORK/results" dy
python3 -m pytest -q "$S/test_survival.py"
```

The probe edits **only a new export**. Never pass an installation, an
analysis sample or a directory with prior probe data. The instrumented
events and grids have no NLO interpretation. Give each process its own
directory under `procs`. For the Higgs benchmark, pass the path to the
same restricted HEFT model to `generate.py --model`.

| Process | N | seed | folds | production variant in parse step |
|---|---:|---:|---|---:|
| dy | 15000 | 61001 | 111 | 1 |
| higgs | 8000 | 61002 | 111 | 1 |
| top | 10000 | 61003 | 111 | 2 |
| jet | 15000 | 61004 | 221 | 1 |

Repeat the first four Python commands with the appropriate process,
counts and seed. Use `--folds 2` for jet. Use `--ordering 1` for top
so the massive proposal covers the union of the two ordering regions.
The last two Python scripts accept several process names. The CSV
`first_survival_runs.csv` says which measurements enter a given figure.
The first three samples used the two radiation sources from MG7 revision
`c83353e304`. Jet uses the sources at `ce9ba5ffab` with ordered debits,
sharing and the additional massive-quark radiation threshold disabled.
Rebuilding can change paths and process IDs in the unique probe tags.
Cross-check measured values and internal identities across new exports.

### What is held fixed

1. Form the two full lists on the original real-emission maps. Keep the
   Born state and all marks in common between variants. The
   live calculation uses either the beam transverse momentum and Durham
   distance (1) or reconstructed evolution pT (2). The third variant
   uses evolution pT and an ISR screening scale of 2 GeV. It changes
   the hazard by the screening factor and the scale of the running
   coupling. All variants use kernel 1, ratio 1.5, screen 1, density 1,
   qcut 1 GeV and the evolved PDF ratio. The underlying incoming Born
   flavours raise the floor for heavy quarks. The stored marks for the
   live variant must agree exactly with the production arrays.
2. After forming the matched weight, retain only the positive Born
   contribution. The accepted row carries no Sudakov weight. Preserve
   the original S starts on the generated LHE. The DRP identifier joins
   the selected flavour to its two lists after event shuffling.
   The parser verifies that all events are S, have equal positive weights,
   and have a unique match. It checks kinematics, the zero-scale value
   against the production empty weight, and monotonicity. For every scale
   it independently sums all marks strictly above threshold **at one
   site** before taking the product over sites. Event-weight clipping,
   if present, is common to all radiation prescriptions on this ensemble.
3. The Pythia recorder observes each accepted ISR and FSR of system 0
   on the final successful try. The first is defined by shower order.
   All QED, MPI, primordial transverse momentum, hadronization and heavy
   particle decays are disabled. The reference uses the original directed
   scales. One empty-state replay lowers these to the minimum of the
   original scale and the Born floor, another sets every active scale to
   that floor. Kinematics and colours are unchanged. Trial files must be
   complete and indexed, with zero failures.
4. Seeds start at 1001 for the full shower, 2001 for the minimum
   continuation and 3001 for the common ceiling. The same ranges are
   reused on different processes. Comparisons and errors are local
   to one process. The small campaign uses 12 full trials and 6 of
   each continuation per Born event. The extended study adds
   `--ref 120 --cont 60 --controls 48` to both `replay.py` and `survival.py`
   in a separate work directory with the same `data`.
   The additional full showers use internal PDF set 15 instead of 13
   (4001 onward), set 15 with two-loop shower running at 0.119 (5001),
   or the original PDF and coupling with ISR pT0Ref = 0.5 GeV (6001).
   Each variant has independent shower seeds. These are diagnostic
   changes to the reference rate. The nominal prediction is fixed.
5. The pilot was generated with the same hazard calculation, followed by
   replacement of the signed weight by the Born record before the final
   signed-sum check. The packaged probe performs that check before
   replacement. The u ū DY test channel reproduced all 210 pilot events
   after removing the private directory and PID tag. The first 500
   reference showers per process in the three-process pilot replayed
   byte for byte with the packaged recorder. Its replay wrapper also
   records the hash of every input, executable and trial file.

## Reading the tables

The variable t is a threshold in GeV. For each event let G be the average
of the two MG products, P the indicator average of the full Pythia
showers with first evolution pT ≤ t, and C the corresponding average in
the empty-state replay. An empty shower always passes. The switch from
MG to the shower is at the event-dependent floor c. For z = max(t,c),
G(t) = G(z) and C(t) = 1 above c. We compute

```
rate_part    = (G(z) - P(z)) C(t)
restart_part = P(z) C(t) - P(t)
change_damp  = G(t) C(t) - P(t)
```

The two terms sum to the full difference on every row. The two shower
passes in the product have independent seeds conditional on the Born.
The row includes all repeated showers and both lists. Its statistical
error comes from the sample standard deviation across Born events
divided by the square root of their number. Never propagate errors
between these columns or between thresholds as independent.

* `py_t` uses Pythia's first evolution scale. `py_q` uses a minimum
  transverse resolution reconstructed on that first shower emission.
  It is only an auxiliary diagnostic. For a coloured Born there can be
  several candidate emitter pairs.
* `q`, `t` and `damp` are the raw list survivals in variants 1–3.
  `shower_t` and `shower_damp` include the S0 continuation. A hard
  complement has no place in a measurement of the Born shower alone.
* `first_forced` counts first backward conversions in the heavy-quark
  threshold band above the given t. `change_common` changes only the
  directed scales of the empty-state shower. `_se` signifies a paired
  standard error in the same units as the corresponding column.
* All entries are probabilities or differences of probabilities.
  Multiply by 100 for percent or percentage points, respectively.

## Which part of the kernel changes the radiation probability?

Use the positive Born exports of the previous section, with all of their
step-2 split inputs still present. This replay compiles private copies of
the channels, reuses the same random numbers and checks that the accepted
Born events agree. The first three variants must also reproduce both the
stored survival and the sum of intensities on each of the two lists. A
second pass varies the G terms in the subtraction. That pass must deliver
the identical Born sample, with different radiation coefficients allowed.

```sh
source env.sh
T=MadGraph7/tests/validation/deltar/local_emission/sudakov
W=local_radiation/paired_check
for p in dy higgs top
do
    x=local_radiation/paired_sudakov/procs/$p
    nice -n 18 python3 -I "$T/response_probe.py" "$x" "$W/response/$p"
    nice -n 18 python3 -I "$T/response_probe.py" "$x" "$W/response/${p}off" --off
    nice -n 18 python3 -I "$T/response_analysis.py" "$W/extended" "$W/cpana" \
        "$p" "$W/response/$p" --off "$W/response/${p}off"
done
```

The output columns for ISR and FSR are *competing* first-emission
probabilities. The sum gives the total probability, including the
within-event correlation in its error. The intensity columns instead
give mean sums of the screened rates before competition. All thresholds
are at least 10 GeV, above the largest empty-state restart.

The reference for these comparisons is the third MG variant (evolution
ordering and ISR damping). `unbound` removes the upper bound on the
positive native MC term. `born_alpha` replaces the Born powers of the
strong coupling in the hazard by their value on the Born. `spectator`
evaluates the PDFs on the non-emitting beam, or both beams for FSR,
at the Born scale using the real momentum fractions. `both` applies both
scale replacements. The one-loop option uses five flavours above
10 GeV. The hard difference, remnant and signed sample are outside this
Born-shower test. A shift in its probability is not a prediction of an
equal shift in a matched cross section.

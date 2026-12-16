# Production shower of deltar_mode 3 events

`../run.py` showers deltar_mode 3 files in two Pythia8 instances:

- S0 events use the production settings;
- W and F events use the same settings with `TimeShower:globalRecoil = off`.

Production MG7 has one instance. `mcatnlo_shower.pythia8_settings` sets it up
so that it gives the same shower.

## The rule

The contract records `deltar_mode = 3`. Then:

| Born | production settings | why it is the same shower |
|---|---|---|
| colour singlet (n = 0) | `globalRecoil = off` | S0 events have no coloured final parton when Pythia8 prepares global recoil (`SimpleTimeShower::prepareGlobal`, before any resonance decay). Their dipoles are never in a hard system, so the flag has no effect on them. |
| coloured (n > 0) | `globalRecoil = on`, `nPartonsInBorn = n` | W and F events have n + 1 coloured partons. Pythia8 empties their list of hard partons (`nHard > nFinalBorn`), which gives local recoil. That is the same code path as `globalRecoil = off`. S0 events (n partons) keep the production recoil. |

n is `born_coloured_partons`. In mode 3 it comes from the labels: the
multiplicity of S0 events, or that of W/F events minus one (pure QCD). This
also works when no S0 event was scanned.

The shower is refused (`ShowerInterfaceError`) in these cases:

- the labels are inconsistent or absent;
- n is unknown;
- the events are merged or have npNLO attributes;
- `mcatnlo_delta` is off;
- the events have QED matching;
- the shower is not PYTHIA8;
- the file has an unknown `deltar_mode`.

## Backward compatibility

- A contract without the field reads as `deltar_mode = 0` (modes 0, 1 and 2),
  and those contracts are written exactly as before.
- Older mode-3 files get `deltar_mode = 3` from the `<MGRunCard>` of the same
  header.
- Such a file may have recorded `born_coloured_partons = -1`, because no S0
  event was scanned (higgs_anchor is one). `from_banner(banner, event_file)`
  derives the value from the events. The run interface does not pass the
  event file yet, so for now the shower refuses these files and says how to
  set the value.

## Check

`check_production.py` runs the validation driver `shower.cc` four times per
file, all with `--event-seeds` and the same seed:

| run | what it is |
|---|---|
| `ref` | the tested continuation (`--ceiling clamp --h-global-recoil off`) |
| `prod` | one instance in the default loop, with the production `globalRecoil` and `nPartonsInBorn` |
| `audit` | `prod` plus the non-perturbing `--ceiling audit`, for the per-emission record |
| `old` | control: the settings before this change |

It passes if `prod` and `audit` reproduce `ref` byte for byte: the event rows,
plus the emission record except the instance column. It also checks the
production locked values against what the driver verified after init.

```sh
source env.sh
python3 MadGraph7/tests/validation/deltar/local_emission/continuation/production/check_production.py \
    --driver BUILD/shower_deltar --out OUT FILE.lhe.gz [FILE ...]
```

## Results (2026-12-16)

Driver: `shower.cc` sha256 `462417568c11edd6…`, Pythia 8.318. Each run showered
every event of the file. Outputs are in `local_radiation/production_recoil/`.

**prod and audit against ref.** All event rows and all emission records are
byte-identical. The production locked values equal the values the driver
verified.

| file | events (S0 / W / F, or S / H) | n | prod settings | S0/S events with a global first FSR (ref = prod) |
|---|---|---|---|---|
| jet_first | 48 / 6166 / 3786 | 1 | `nPartonsInBorn = 1` | 6 |
| top_band | 42 / 71993 / 2965 | 2 | `nPartonsInBorn = 2` | 0 |
| dy_anchor | 2374 / 87793 / 9833 | 0 | `globalRecoil = off` | 0 |
| higgs_anchor (no S0) | 0 / 90780 / 9220 | 0 from W/F | `globalRecoil = off` | 0 |
| dy_first, higgs_first, top_first (seed of the stored run) | as stored | 0, 0, 2 | as above | 0 |
| q0 = 7 copies of top_band and jet_first | as above | 2, 1 | `nPartonsInBorn` | 0, 7 |
| mode 0 top_ref (stress test) | 79949 S / 20051 H | 2 | `nPartonsInBorn = 2` | 12238 |
| mode 0 jet_baseline (stress test) | 26982 S / 23018 H | 1 | `nPartonsInBorn = 1` | 5913 |

**old control.** For DY and Higgs, the settings before this change differ on
most H rows:

| file | W rows | F rows |
|---|---|---|
| dy_anchor | 68972 of 87793 | 6177 of 9833 |
| higgs_anchor | 75711 of 90780 | 7550 of 9220 |

For a coloured Born the old settings were already right, and they give
identical rows.

**Stored references.** `continuation_actual/work/observables/{dy,higgs,top}_first`
are reproduced byte for byte by the same command, with no event seeds. The
production single instance with production seeding (one random stream) agrees
with them statistically: `compare.py` chi2/ndf ≤ 6.6/7 for every observable.
The events are the same in both runs, so that error is conservative.

## Caveats

**Pythia8 counter.** `Info` counter 40 counts rejected trial emissions and is
never reset. Through it, Pythia8's `globalRecoilMode = 2` test depends on how
many events the same instance showered before. This can only matter for a
coloured Born, and only while that count is still smaller than the number of
FSR trials of the current event, which means the first events of a run.

**Identity needs `--event-seeds`.** Byte identity is shown with
`--event-seeds`. Without it, one instance and two instances draw from
different random streams, so the showers agree only statistically.

**MPI rescattering.** With MPI and `MultipartonInteractions:allowRescatter =
on`, `globalRecoil` also controls rescattering for a colour-singlet Born. Both
are off by default.

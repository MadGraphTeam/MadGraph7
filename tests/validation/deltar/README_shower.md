# Validation shower driver for MC@NLO, MC@NLO-Δ and MC@NLO-Δr

`shower.cc` showers one unmerged MG7 MC@NLO event file with Pythia 8 and
writes one CSV row per LHE event, so that independent samples (nominal, Δ,
Δr) can be compared bin by bin. It is for validation only. It never changes
a weight: every row carries the original signed LHE weight and S/H tag.

## Build

Run these commands from the MadGraph7 root with `PYTHIA8` pointing at
the Pythia 8.318 installation. The driver uses the bundled fjcore and
ordinary Pythia. The generation hook is only needed at unweighting.

```sh
export PYTHIA8DATA="$PYTHIA8/share/Pythia8/xmldoc"
FJ=Template/NLO/Source/FJCORE
g++ -O2 -std=c++17 -Wall -I"$FJ" -I"$PYTHIA8/include" \
    tests/validation/deltar/shower.cc "$FJ/fjcore.cc" \
    -L"$PYTHIA8/lib" -Wl,-rpath,"$PYTHIA8/lib" -lpythia8 -ldl -o shower_deltar
```

## Run

```sh
gzip -dc Events/run_01/events.lhe.gz > sample.lhe
./shower_deltar --lhe sample.lhe --out sample --seed 1 > sample.log
```

Outputs `<out>.csv` and `<out>.summary.txt`. The last stdout line is
`DELTAR_SHOWER_SUMMARY ...`. Exit status: 0 ok, 1 set-up error,
2 too many failed events, 3 a locked setting changed after `init()`.

| Option | Default | Meaning |
|---|---|---|
| `--lhe F` | required | uncompressed LHE file |
| `--out P` | required | output prefix |
| `--nevents N` | all | shower the first N events |
| `--seed S` | 20261215 | `Random:seed` (1–900000000); the run is deterministic for a given seed |
| `--event-seeds` | off | Reseed per LHE index for paired ceiling replays |
| `--mode M` | `auto` | `auto`, `nominal`, `delta` or `deltar`. `auto` reads the header (see below) |
| `--n-born N` | auto | `TimeShower:nPartonsInBorn` |
| `--pdf P` | `13` | `PDF:pSet`. 13 is the MG7 fallback when Pythia has no LHAPDF6, as here |
| `--stable L` | `6,23,24,25` | PDG ids made stable (antiparticles too) |
| `--decay-mec on/off/auto` | `auto` | `TimeShower:MEcorrections`; auto = off when the contract lists NLO-corrected decays |
| `--jet-r`, `--jet-ptmin`, `--jet-ymax` | 0.4, 10 GeV, 5 | anti-kT jets; `--jet-ymax 0` removes the rapidity cut |
| `--max-errors N` | N/10+1 | abort after more failed events |
| `--set 'K = V'` | – | extra Pythia setting, repeatable. Changing a locked setting needs `--allow-unsafe` and is marked `OVERRIDDEN` in the summary |
| `--allow-shower-mismatch` | off | accept files generated for another shower (technical tests only) |
| `--print N` | 0 | list the first N showered events |

For a comparison, use the same options and seeds for all samples. Use
different seeds for statistically independent shower replicas.

## Fixed configuration

The configuration mirrors `pythia8_settings()` in
`madgraph/various/mcatnlo_shower.py` for unmerged QCD. Each setting is
read back after `init()`, and the summary lists each one with its source
and the value found.

- **Matching** (as MG7): simple shower, `pTmaxMatch = 1`,
  `pTmaxFudge = 1`, global recoil for the first FSR emission of S events
  (`globalRecoil`, `nMaxGlobalRecoil = 1`, `globalRecoilMode = 2`,
  `nMaxGlobalBranch = 1`, `limitPTmaxGlobal`), `nPartonsInBorn`,
  `dampenBeamRecoil = off`, `weightGluonToQuark = 1`,
  `recoilDeadCone = on`, `SpaceShower:rapidityOrder = off`,
  `SpaceShower:dipoleRecoil = off`.
- **Scales:** nominal mode uses `Beams:setProductionScalesFromLHEF = off`.
  Δ and Δr use `setProductionScalesFromLHEF = on` and
  `setDipoleShowerStartingScalesFromLHEF = on`, and the LHEF reader is
  told to read `<scales>`. Δ and Δr get identical shower settings. Only the
  label differs.
- **ME corrections:** `SpaceShower:MEcorrections = off`,
  `TimeShower:MEextended = off`, `MEafterFirst = off`,
  `TimeShower:MEcorrections` follows `--decay-mec`.
- **Masses:** each `<MonteCarloMasses>` entry except the gluon is used as
  `m0`, and the param-card masses of 6, 23, 24 and 25 are used as well.
  These are verified. The param-card widths are set as MG7 does, but they
  are not verified: Pythia recomputes them at init, and in MG7 they are a
  free setting too.
- **Couplings, PDF:** α_s(M_Z) = 0.118 at first order without CMW,
  `alphaEMorder = 0`, internal PDF 13.
- **Switched off:** MPI, all QED radiation (`QEDshowerByQ/L/Other/Gamma`),
  primordial kT and `HadronLevel:all`. Turning off `HadronLevel:all`
  removes hadronisation and also stops τ and hadron decays. Beam remnants
  stay on, as in MG7. FxFx is off.
- **Heavy particles** in `--stable` are stable. Decays already written in
  the LHE file are kept.

`auto` mode and the Born multiplicity come from the header.
`<MCatNLOMatching>` is read when present, otherwise `<MGRunCard>`:

- `mcatnlo_delta = T` gives Δ.
- A non-zero `deltar_mode` gives Δr (1 is closure, 2 is transfer). If
  there is no `deltar_mode`, any true entry whose name contains `deltar`
  gives Δr.
- All `deltar_*` values are copied into `header_delta_flags` in the
  summary.
- FxFx (`ickkw = 3`) is refused.
- A `parton_shower` other than PYTHIA8 is refused unless you pass
  `--allow-shower-mismatch`.

`nPartonsInBorn` is taken from the first of these that applies: `--n-born`,
−1 when every event has npNLO, the contract's `born_coloured_partons`, then
the unique coloured production multiplicity of the S events.

## CSV columns

One row per LHE event **read**, in file order (`ievt` is the 0-based index).
Missing quantities are `nan`.

| Column | Meaning |
|---|---|
| `status` | 0 ok; 1 Pythia failed this event; 2 Pythia skipped it inside a later `next()`; bit 4: Pythia's weight has a different sign from the LHE weight; bit 8: \|Σ pT\| of the final state > 10⁻³·SCALUP (or a non-finite value) |
| `sh`, `isorh` | `S`/`H` from `#aMCatNLO` (1/2). Without the tag: `S?`/`H?` from the coloured multiplicity |
| `ncol`, `nup`, `scalup` | coloured production-level final partons, NUP, SCALUP |
| `w_lhe` | original signed XWGTUP. **Use this weight** |
| `w_py` | `pythia.info.weight()` (0 for failed events); a cross-check |
| `ll_*` | pair of the leading lepton (id > 0, incl. ν) and the leading antilepton: `m`, `pt`, `y`, `cos_cs`, `phi_cs` (Collins–Soper; the particle with id > 0 is the reference; φ ∈ [0, 2π)) |
| `x_*` | m, pT, y of all final-state particles that are **not** jet inputs (leptons, photons, stable t/W/Z/H, ...): the recoiling colour-singlet or heavy system |
| `nj`, `j1_*`, `j2_*` | anti-kT jets passing the cuts, and pt, y, φ, m of the first two |
| `ntop`, `natop`, `tt_*`, `t_pt`, `tbar_pt` | stable top pair, if present |
| `nh`, `h_pt`, `h_y`, `h_m` | stable Higgs, if present |
| `sumpt` | \|Σ pT\| of the final state (momentum check) |

Jet inputs are the final-state particles with colour, except top quarks.
With hadronisation off this means partons and remnant diquarks.

## Normalisation

`N_read` is the number of rows. The summary gives `norm_factor`:
`1/N_read` for `event_norm = average` (the MG7 default) and
`N_file/N_read` for `sum`. Then

```
dσ/dX (bin) = norm_factor · Σ_{rows with status & 3 == 0, X in bin} w_lhe / Δx
```

Failed and skipped events (status 1 and 2) stay in `N_read` with zero
weight, as in MG7's `mcatnlo_pythia8.cc`. `sigma_showered_pb` in the summary
is this sum over all bins. `sigma_lhe_read_pb` includes the failed events,
and `sigma_S_pb` and `sigma_H_pb` split it by tag. For unit-sign
(unweighted) samples, |w_lhe| is constant, so the negative fraction is
`negative/events_ok`. Status bits 4 and 8 flag events but do not remove
them; inspect them before you use them.

## Provenance in `<out>.summary.txt`

The summary records the LHE path, its size and FNV-1a-64 hash, and the
Pythia and fjcore versions. It also gives the requested, header and used
modes, the header flags, event_norm, the beams, the seed, the jet
definition and the S/H/untagged/`<scales>` counts. It ends with the
counters, cross sections, warnings, extra settings and the full verified
list of locked settings.

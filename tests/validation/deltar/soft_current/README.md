# Soft-current test of the native MC kernels

This test compares the MG7 native MC@NLO-Δ kernels (PYTHIA8, KL sum) with the exact real matrix element at single real points of 2→2 Borns plus one gluon. The test covers three Borns.

- gg→tt̄ and uū→tt̄ are the colour-flow controls.
- uū→e⁺e⁻ is the colour-singlet null control.

The driver builds the probe inside private copies, using the generated matrix elements, native maps and subtraction routines from the two completed exports. It leaves both source exports intact.

## Run

```sh
# Run here after building the two symminspect samples in $work.
python -I run_soft_current.py --top "$work/top_symminspect" \
    --dy "$work/dy_symminspect" --work "$work/current" --jobs 3 --nice 15
# Use --quick for a smoke test, or --reference FILE for the earlier scan format.
```

The exit code is 0 when every fatal assertion passes. The work directory receives the following files.

- `copies/` holds the private export copies (about 140 MB). Delete it when done.
- `raw.csv` has one row per Born point, gluon direction and energy. The file `soft_directions.csv` keeps the angular slice for the report at 500 GeV and cosθ = 0.5.
- `summary.csv` has one row per Born (process, √ŝ, cosθ) and k_T. Here k_T = 0 means the lowest energy used to probe the soft limit.
- `checks.txt` lists every check as PASS, FAIL (fatal) or NOTE (reported only).
- `logs/` holds the probe output.

The full grid takes about 30 s on 3 cores.

## What the driver does

1. It validates each export. The run card must set PYTHIA8, `mcatnlo_delta`, `ickkw = 0`, two proton beams and equal beam energies. `FKS_params.dat` must set `MCExplicitKLSum = .true.`
2. It fingerprints each source export (paths, sizes, mtimes) and copies it without `Events/` or `HTML/`. It fails if any link in the copy points into the source.
3. It builds `soft_probe` in each copied P directory. `test_soft_col_limits.f` is extracted unchanged except for renaming its main program. Compile flags and the object list come from the export's makefile. A link object that is missing is compiled from the copy's own source.
4. The probe validates the process. It requires a 2→2 Born with massless beams, a real gluon as `i_fks`, and the owner's complete history set in `mc_histories.inc` with identity permutations. The histories must cover each coloured Born leg once as `j_fks`. Each history is set up as in the native H sum in `driver_mintMC.f`, with `native_mapping`, `set_native_history` and the single native recoil group.
5. It runs the grid with at most 3 processes at the chosen nice level. It then summarises, asserts and re-fingerprints the sources.

## Definitions

All quantities are evaluated at one physical real point. The partonic CM frame has p₁ and p₂ along ±z at √ŝ/2. The gluon is k = ω(1, n(η, φ)). The final pair carries p₁+p₂−k, with leg 3 at polar angle θ and azimuth 0 in its rest frame.

- **R** is `smatrix_real_frame` at that point.
- **M_b** is the native kernel of history b. It is `compute_MCsubtraction_kl` at the point returned by `generate_native_momenta`, multiplied by `fks_Hij` and summed over leading Born flows. G is off (α < 0) and production damping is included. M = Σ_b M_b, with M_ISR for j_fks ≤ 2 and M_FSR for j_fks > 2.
- **E_exact** is the full-colour massive eikonal g² Σ_{m<n} C_mn W_mn / ν at the ω → 0 Born. Here C_mn is `sborn_sf_frame`, W_mn = 2p_m·p_n/(p_m·k p_n·k) − m_m²/(p_m·k)² − m_n²/(p_n·k)², and ν is fixed by colour conservation Σ_n C_1n = ν C_1 B.
- **E_LC** is g² B Σ_flows f_k Σ_(connected m,n) (N_c/2) W_mn, where f_k is the normalised |JAMP_k|² of each leading flow.
- **E_LCF** uses the same dipoles with each end carrying its PYTHIA8 colour factor (C_F for a triplet, C_A/2 per gluon end). The ends are split by W_m = W_mn p_n·k/((p_m+p_n)·k).
- **x** = E_exact/M for the soft probe and R/M at fixed k_T. When x < 1 the summed MC kernels exceed the reference. The sign of a complete H weight also depends on Δ, the G terms, flavours and cuts.
- **x_int(|η|<a)** is the ratio of the dη dφ integrals over |η| ≤ a and φ ∈ [0, π] at fixed gluon k_T. The integrals use the trapezoid rule on 25 η and 5 φ nodes. Soft-limit rows are reweighted by ω² sin²θ to the fixed-k_T measure. A window that kinematics truncates (ω > 0.45√ŝ) is left empty.
- **x_ring(|η|=a)** is the same ratio on the two rings η = ±a, integrated over φ.
- **colour** = ∫E_exact/∫E_LC, **kinematic** = ∫E_LCF/∫M, **isr** = ∫M_ISR/∫E_exact and **fsr** = ∫M_FSR/∫E_exact. The k_T rows use R in place of E_exact for isr and fsr.
- **dev_RE_w** is the maximum of |R/E_exact − 1| over directions for each of the three nominal gluon energies. All energies in the soft scan below use nominal values in GeV multiplied by max(1, √ŝ / 1000 GeV). This factor is 2 at 2 TeV.

All results are per Born point. The test forms no average over Born points or luminosity, and no colour statement pools Born points.

## Assertions

The following assertions are fatal.

- Every probe completes, with zero inverse-map failures and only finite values.
- Process ids, history j_fks set, PYTHIA8, `mcatnlo_delta` and `ickkw` match.
- Colour conservation holds to 10⁻⁶ for every coloured leg.
- **Strict soft.** max |R/E_exact − 1| < 2·10⁻⁴ at nominal ω = 10⁻³ GeV, and it falls at least 5× from 10⁻² to 10⁻³ GeV.
- **Kernel soft scaling.** ω²M_b agrees between 10⁻² and 10⁻³ GeV to 10⁻³ wherever M_b ≠ 0, and no ISR kernel vanishes.
- **Null control (uū→e⁺e⁻).** max |E_exact/M − 1| < 2·10⁻⁴ at ω = 10⁻³ GeV, and |x_int(|η|<1) − 1| < 10⁻² for k_T ≤ 0.1√ŝ.
- With `--reference`, every matched row agrees to a relative 10⁻⁶ in R, E_exact, E_LC, E_LCF and every M_b.
- Each soft history has reconstructed ξ ≥ 2·10⁻⁶ up to rounding, above the MG7 technical soft cut. Both source exports are unchanged.

The remaining diagnostics check the ISR identity g² B C_a W⁽ᵃ⁾₁₂, where W⁽ᵃ⁾₁₂ = 2p₁·p₂ / [(p_a·k) ((p₁+p₂)·k)], the top-pair excess at |η| < 3 and any FSR kernels vanishing between the two lowest energies.

## Results in the guarded diagnostic samples

The full grid has gg→tt̄ and uū→tt̄ at √ŝ ∈ {360, 400, 500, 700, 1000, 2000} GeV and cosθ ∈ {0, 0.5, 0.9}. It has uū→e⁺e⁻ at {91.2, 500} GeV and cosθ ∈ {0, 0.5}. It uses 125 directions with |η| ≤ 3, nominal ω ∈ {0.1, 0.01, 0.001} GeV and k_T ∈ {3, 6, 10, 20, 40} GeV. The 925 checks with the optional reference passed. On the 28,240 shared rows the largest relative deviation was 4.9·10⁻⁸, consistent with the reference print precision.

**Controls**

- **Strict soft limit.** max |R/E_exact − 1| at nominal 10⁻³ GeV is 1.2·10⁻⁶ to 1.5·10⁻⁵ for tt̄ and up to 8·10⁻⁵ for DY at the Z peak. It falls by 10× per decade of ω.
- **Null control.** uū→e⁺e⁻ gives E_exact/M = 1 within 8.4·10⁻⁵ at the Z peak and 1.7·10⁻⁶ at 500 GeV, at every direction. At √ŝ = 500 GeV, x_int(|η|<1) = 0.99996, 0.9996 and 0.9945 at k_T = 3, 10 and 40 GeV. The colour ratio is exactly 8/9 = 2C_F/N_c, as expected from E_LC's N_c/2 normalisation.
- **ISR identity.** Each flow-summed incoming kernel agrees with its end of the beam–beam dipole, including the emitter colour factor, within 9·10⁻⁵ at all Born points and directions in the scan.

**Collinear convergence.** x_ring(|η|=3) is 0.985–0.998 for gg→tt̄ and 0.971–0.995 for uū→tt̄. The overshoot is central.

**Convergence from soft to finite k_T.** For √ŝ ≤ 1000 GeV, x_int(|η|<1) at k_T = 3 GeV agrees with the soft limit to ≤ 3.2%. The worst case is near threshold.

**Technical cut at 2 TeV.** MG7’s `classify_mc_kernel_limits` zeros the bare kernel at ξ < 10⁻⁶. At √ŝ = 2000 GeV and ω = 0.001 GeV the test was exactly on that boundary. Rounding the inverse-map ξ sent 85–123 of the 250 outgoing contributions below the cut for a given Born angle. The massive global-recoil support check passed. With the lowest energy raised to 0.002 GeV the losses vanish. The central and wider integrals now agree with the 3 GeV gluon-k_T test within 0.12%. This adjustment affects the diagnostic only.

**Citable values.** Every x below is the native-kernel ratio. Colour = ∫E_exact/∫E_LC and kinematic = ∫E_LCF/∫M.

| Born | √ŝ [GeV] | cosθ | x(η=0,φ=π/2) | x_int \|η\|<1 | x_int \|η\|<3 | x_ring \|η\|=3 | colour \|η\|<3 | kinematic \|η\|<3 |
|---|---|---|---|---|---|---|---|---|
| gg→tt̄ | 400 | 0 | 0.769 | 0.809 | 0.914 | 0.998 | 1.024 | 0.891 |
| gg→tt̄ | 400 | 0.5 | 0.698 | 0.748 | 0.885 | 0.997 | 1.018 | 0.867 |
| gg→tt̄ | 400 | 0.9 | 0.573 | 0.640 | 0.825 | 0.993 | 1.009 | 0.818 |
| gg→tt̄ | 1000 | 0 | 0.758 | 0.808 | 0.907 | 0.998 | 1.009 | 0.885 |
| gg→tt̄ | 1000 | 0.5 | 0.578 | 0.624 | 0.824 | 0.997 | 0.993 | 0.820 |
| gg→tt̄ | 1000 | 0.9 | 0.368 | 0.382 | 0.637 | 0.985 | 0.974 | 0.652 |
| gg→tt̄ | 2000 | 0 | 0.754 | 0.771 | 0.880 | 0.998 | 0.999 | 0.861 |
| gg→tt̄ | 2000 | 0.5 | 0.565 | 0.615 | 0.810 | 0.998 | 0.982 | 0.808 |
| gg→tt̄ | 2000 | 0.9 | 0.354 | 0.361 | 0.616 | 0.992 | 0.960 | 0.635 |
| uū→tt̄ | 400 | 0 | 0.406 | 0.516 | 0.767 | 0.993 | 0.866 | 0.787 |
| uū→tt̄ | 400 | 0.5 | 0.290 | 0.406 | 0.709 | 0.991 | 0.898 | 0.702 |
| uū→tt̄ | 400 | 0.9 | 0.197 | 0.305 | 0.640 | 0.986 | 0.932 | 0.610 |
| uū→tt̄ | 1000 | 0 | 0.437 | 0.618 | 0.780 | 0.994 | 0.868 | 0.798 |
| uū→tt̄ | 1000 | 0.5 | 0.281 | 0.421 | 0.680 | 0.993 | 0.918 | 0.658 |
| uū→tt̄ | 1000 | 0.9 | 0.157 | 0.187 | 0.459 | 0.972 | 1.046 | 0.390 |
| uū→tt̄ | 2000 | 0 | 0.437 | 0.622 | 0.756 | 0.994 | 0.871 | 0.771 |
| uū→tt̄ | 2000 | 0.5 | 0.281 | 0.475 | 0.684 | 0.994 | 0.915 | 0.664 |
| uū→tt̄ | 2000 | 0.9 | 0.156 | 0.205 | 0.467 | 0.984 | 1.040 | 0.399 |

The full soft grid gives the following ranges for |η| < 3.

- gg→tt̄ has x_int 0.62–0.92, colour 0.96–1.03 and kinematic 0.64–0.90.
- uū→tt̄ has x_int 0.46–0.78, colour 0.87–1.05 and kinematic 0.39–0.80.

The kinematic factor is below 0.90 at every tt̄ Born point. The colour factor is within 4% of 1 for gg→tt̄ at every point. In the central window |η| < 1 the colour factor spreads further (gg 0.90–1.07, uū 0.82–2.2) where the leading-colour eikonal is small.

## Limitations

- Only 2→2 Borns with a real gluon are covered. The test uses one native recoil group and identity history permutations and fails otherwise. Quark-emission histories (qg channels) are not tested.
- The kernels are the raw native kernels with G off and Born flows summed. The G replacement, flow sampling, α_s and PDF factors of the full H weight are not part of the comparison.
- The PYTHIA8 shower itself is not run. M is MG7's emulation of the first emission. Agreement of the support and azimuthal pattern with the real shower is outside this test.
- Born kinematics are fixed at x₁ = x₂. No luminosity weighting is applied, so the numbers describe individual Born points.
- The scan tests the limiting forms of the perturbative kernels. The shower has a separate infrared cutoff. The very soft probes do not represent generated Pythia emissions.
- Trapezoid integration on a 25 × 5 grid with φ nodes at 0.003 and π − 0.003 rad carries an estimated quadrature uncertainty of a few per mille on the integrated ratios.

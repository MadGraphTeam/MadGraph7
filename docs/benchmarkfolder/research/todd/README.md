# The mirror-odd finite part of e+ ve > chic0 c s~

The P-wave virtual of `e+ ve > chic0(1|3P01) c s~ / t t~ b b~ QED=2 [virt=QCD]` at 20 GeV has a large finite part that changes sign under the reflection p_y -> -p_y (seed-1 points of `tools/onia_loop_check.py`, mu = 20 GeV, units of Born x alpha_s/(2 pi)):

| Point | Born | Finite, even part | Finite, odd part | 1/eps, odd part (the i pi P -> S term) |
|---|---|---|---|---|
| 0 | 1.089e-11 | 0.1855 | -66.357 | -0.0879 |
| 1 | 8.257e-11 | 66.699 | -6.398 | -0.0566 |

It is a naive-T-odd correlation: absorptive parts of the loop times the vector-axial couplings of the W. These checks (2026-12-09, onia_loop at b8ad2fdbd2, TIRust pin e4f03f1) find it correct where it can be checked.

| Check | Script | Result |
|---|---|---|
| Photons alone, `e+ e- > chic0 c c~ / z` | `todd_check.py G` | odd part 4e-14 and 1e-13 (even part 92 and 97) |
| CP: `e- ve~ > chic0 c~ s` at the reflected points | `todd_check.py CP` | equal to the process at the points, 1e-13 |
| Quadruple precision (`CTModeRun 4`) | `todd_check.py P` | equal to double precision, 4e-13 |
| W width 0 | `todd_check.py P` | unchanged (one s-channel W: its phase cancels in the ratio) |
| mu = 5, 10, 40 GeV | `muscan.py` | d(odd part)/d ln mu^2 = odd 1/eps coefficient = `ipi_pole_norm`, 1e-10 |
| Derivative against finite differences, \|q0\| = 0.54 GeV | `fd3.py` (`pw_fd3_driver.f`) | TIRust dual derivative (doubled lines included) against central differences of the values with TIRust, CutTools, NinjaRS, h = 4e-3 and 1e-3 GeV (Richardson): 6e-11 .. 1.5e-8, every component |
| The same, \|q0\| = 0.054 GeV | `Q0SCALE=0.1 fd3.py 1e-3 4e-4` | h = 1e-3 and 4e-4 GeV: CutTools 5e-9 .. 3.4e-7, NinjaRS up to 1.7e-6, TIRust values up to 5.5e-6 (the rounding of the differences) |
| q -> 0, mean of +q and -q | `qscan2.py +1`, `qscan2.py -1`, `pfit2.py` | odd part extrapolates to the threshold value: 1e-5 (point 0) and 1e-4 .. 5e-3 (point 1) with 1/q, ln(q)/q, 1, q, q ln q, q^2, q^3; 1e-4 .. 2e-3 (point 0) with other polynomial terms; 2 to 4 % at point 1 with a ln q term added. Even part: 1e-3 and 1e-5 |
| S-wave analog `e+ ve > Jpsi(1\|3S11) c s~` at q0 != 0 | `todd_check.py S` | odd part (-0.52, -0.65) equal with TIRust, CutTools, IREGI, NinjaRS to 1e-11 (IREGI 1e-8) |
| S-wave, q -> 0, mean of +q and -q | `sscan.py 1`, `sscan.py -1` | CutTools' odd part extrapolates to TIRust's threshold value to 8e-7 |

Notes:
- **Direction of q.** Along one direction of q the limit q -> 0 is not the threshold value. The potential region leaves a term of order v^0 that is odd in the direction of q (S wave: +0.557 against +0.042 at point 0), and a P wave also has 1/q^2 and ln(q)/q^2 terms. The mean of +q and -q removes them, as `relative_momentum_scan` of `tools/onia_loop_check.py` does.
- **Finite differences.** `fd3.py` uses the test modes of `../pwave_fd/` (`fd_patch.py`, `fd_patch2.py`, `fd_patch3.py`, applied unchanged to the generated `onia_loop.f`). Mode 1 freezes the weights at the base point. Mode 2 evaluates the values with them, where no doubled line is needed, so CutTools and NinjaRS can reduce them. The bound state has mass 2 sqrt(m^2 + q^2) at each point.
- **Size.** The odd part is below 1e-3 of the even part in the S-wave analog and 10 % of it at point 1 of the P wave. At point 0 the even part nearly cancels and the Born is 8 times smaller, so the odd part looks large there. Odd part x Born is about the same at both points (7.2e-10 and 5.3e-10). Why the P wave has so much more than the S wave is not worked out here.

The paths in the scripts are those of the scratch workspace in which they ran. `run.sh` and `run_fd3.sh` set the environment (`tools/tirust_env.sh`, `TIRUST_LIB`). `data/` holds the results (`res_*.json`) and the logs of the first runs.

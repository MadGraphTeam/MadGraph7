settings: kernel 1, sudakov_remnant True, run_hard False, running True, qcut 1, ratio 1.5, density 1, imode 2
points 1842, Born rows 3684 (B > 0: 2784, B < 0: 0), points without sites 450

**1. Replay and identities (max relative deviation)**

| check | value |
|---|---|
| NumPy replica vs production k, y, F, F^(1), F^(2), base, half_diff, W, H*, S0, E0, debits | 1.1e-16 |
| r, C, C13, B, N rebuilt from the raw weight lines | 0 |
| sum rule S0 + sum W = N - sum F_dep | 6.5e-17 |
| W = E[B y + k (A - B)]/2 (B k cancels before abs) | 2.6e-15 |
| W = E/(2D)[B Rs + m (run A - B)] from native r, C (scale: max B E m/(2D)) | 5.4e-16 |
| crossed: A_l = N - F^(3-l) - debit_(3-l), rows | 1.6e-16 (2784 rows, 0 real-only rows with base 0 excluded) |

**2. Marks by branch of split_real (count of evaluated marks)**

| branch | X folds | Y sites (emitter leg) | share of F on X | what happens |
|---|---|---|---|---|
| born_fail | 28556 of 184348 (15.5%) | 0 of 1664900 (0%) | 19% | Born cut failed: all R to F (even below q0) |
| sub_cut | 11654 of 184348 (6.32%) | 44426 of 1664900 (2.67%) | 0% | q <= qcut: projected on Born (F = 0) |
| floor | 2536 of 184348 (1.38%) | 191526 of 1664900 (11.5%) | 0% | qcut < q <= q0 (c/b floor): projected |
| real_negative | 14 of 184348 (0.00759%) | 131 of 1664900 (0.00787%) | -1.05e-08% | R < 0: R to F (signed) |
| C_without_R | 0 of 184348 (0%) | 0 of 1664900 (0%) | 0% | R = 0, C != 0: nothing (C only in N) |
| outside_g | 0 of 184348 (0%) | 0 of 1664900 (0%) | 0% | g = 0: all R to F |
| C_negative | 0 of 184348 (0%) | 0 of 1664900 (0%) | 0% | C < 0: m = 0, R to F |
| C_zero | 72145 of 184348 (39.1%) | 202054 of 1664900 (12.1%) | 28.2% | C = 0 (MC dead zone): m = 0, R to F |
| target_clamp | 26554 of 184348 (14.4%) | 226806 of 1664900 (13.6%) | 48.4% | 0 < C < R/r: m = C, Rs = r C < R |
| native | 36137 of 184348 (19.6%) | 960910 of 1664900 (57.7%) | 4.43% | R/r <= C <= r R: m = C, Rs = R |
| kernel_clamp | 6752 of 184348 (3.66%) | 39047 of 1664900 (2.35%) | 1.51e-06% | C > r R: m = r R < C, Rs = R |
| total | 184348 | 1664900 | 417 (raw, before the remnant weight) | |

Y marks with C > 0 (resolved): sum m / sum C = 0.996; m/C < 1 on 45799 of 1296206 (X and Y), min m/C 0.00133; resolved Y real in Rs: sum Rs / sum R = 0.994
screens (fold, leg with m > 0): 2413 of 177307 (1.36%) saturated, min d = 0.0207

**3. Same Y point, before abs: native R - C, H*, W (units of the Y estimator, B/(2 flat g))**

| quantity at resolved Y marks | negative marks | negative mass / abs mass |
|---|---|---|
| native undamped H = R - C | 482283 of 1428817 (33.8%) | 0.388 |
| H*/2 = B E (Rs - m)/(2D) | 460036 of 1428817 (32.2%) | 0.367 |
| W = H*/2 + E k A/2 | 88836 of 1428817 (6.22%) | 0.116 |

cancelled term sum B E m/(2D) = 522, against sum |W| = 890; leading B E Rs/(2D): 553 (negative part 0); remainder E m (run A - B)/(2D): +325 / -194
W < 0 needs run A < (1 - 1/r) B: violations 0; run A/B at negative W: median -0.388, max 0.333 (n = 88836)
negative W mass at resolved Y marks by origin: A < 0 99.4%, 0 <= A < B 0.56%, A >= B 0.000579%; with run < 1 - 1/r: 0.00648% (30322 of 88836 (34.1%) negative marks)
incoming c/b real below its shower floor (q < floor, kept resolved): 150368 of 1428817 (10.5%) resolved Y marks, 32959 of 88836 (37.1%) negative W marks, 0.0733% of the negative W mass
Born rows with N <= 0: 74 of 2784 (2.66%); lists with A_l < 0: 395 of 5568 (7.09%); negative W mass on rows with N <= 0: 86.9%, negative S0 mass on them: 100%
running factor run at resolved Y marks: median 1.5, 1% 7.72e-08, 99% 21.3, min 1.16e-10, max 4.16e+04; run < 1 - 1/r on 104453 of 1428817 (7.31%)

**4. Debit, crossed remnant and S0 (per Born row with B > 0)**

| quantity | median | min | max |
|---|---|---|---|
| debit_l / B | 0.0382 | -0.178 | 0.343 |
| A_l / B | 1.04 | -9.07 | 36.8 |
| half_diff / B | 0 | -4.58 | 1.33 |
| F_dep / F_raw (Sudakov weight of F) | 0.887 | 0.00112 | 1 |
| S0 / B | 3.83e-06 | -2.42 | 0.158 |

F^(1) vs F^(2): sum |F^(1) - F^(2)| / sum |F_raw| = 0.0457

**5. Classes at the physical coupling (all rows)**

| class | negative entries | negative mass / abs mass | abs mass share |
|---|---|---|---|
| S0 | 171 of 2784 (6.14%) rows | 0.875 | 0.239% |
| W | 88836 of 1171555 (7.58%) marks | 0.116 | 72.5% |
| F (deposited) | 14 of 98962 (0.0141%) marks | 5.37e-12 | 27.3% |
| all | | 0.0862 | 100% |

negative W mass from A < 0: 0.994, from A >= B: 5.79e-06
(sums over the sampled imode-2 points, not divided by the envelope: composition of the sample)

integrand level, first_audit.dat of the same run (1970 trials, 200 accepted; ratios of integrals, before unweighting):

| class | share of abs integral | negative fraction |
|---|---|---|
| S0 | 0.188% | 0.847 |
| W | 71.2% | 0.116 |
| F | 28.6% | 6.24e-12 |
| all | 100% | 0.0842 (cost (1-2f)^-2 = 1.446) |

negative H*/2 alone over abs W: 0.0491; negative W where H* < 0 over abs W: 0.0595

**6. Coupling scaling at fixed Born and draws (power between lam = 2^-20 and 2^-14; window moved up by 4 while the residual is at the 1e-13 rounding floor)**

| residual | expected | min | median | max | rows off by > 0.03 |
|---|---|---|---|---|---|
| W/lam - W1 | 1 | 0.9999 | 1.0000 | 1.0000 | 0 of 2784 |
| H*/lam - H1 | 1 | 1.0000 | 1.0000 | 1.0000 | 0 of 2784 |
| W - lam W1 - lam^2 W2 | 3 | 2.9762 | 2.9996 | 3.0098 | 0 of 2784 |
| S0 - B - lam W0_1 | 2 | 1.9863 | 2.0000 | 2.0740 | 1 of 2784 |
| 2 g W flat/B + F - lam R (resolved Y) | 2 | 1.9998 | 2.0000 | 2.0001 | 0 of 2784 |

off by > 0.03: S0 - B - lam W0_1 at point 1345 row 2: window power 2.0740, local power at the last two lam above 1e-14: 2.0010 (residual at lam = 1, 2^-10, 2^-20: 1.01, 5.55e-09, 4.24e-15)

Y marks with H1 < 0: 482283 of 1226763 (39.3%); with W1 < 0: 0

| lam | neg(H*)/lam | neg(W)/lam | neg(S0)/lam | neg(F)/lam |
|---|---|---|---|---|
| 1 | 85.3 | 103 | 2.57 | 1.8e-09 |
| 0.25 | 252 | 14.4 | 23.5 | 2.72e-08 |
| 0.0625 | 338 | 1.56e-05 | 0 | 3.93e-08 |
| 0.000977 | 372 | 0 | 0 | 4.38e-08 |
| 9.54e-07 | 373 | 0 | 0 | 4.39e-08 |
| 9.31e-10 | 373 | 0 | 0 | 4.39e-08 |

**7. X and Y evaluate the same real**

mirror (Y sites on the X points): 60000 pairs (253602 resolved marks); max rel. r vol 1.8e-14, r/flat 1.8e-14, C 3.7e-14, C13 3.4e-14, q 0, g 0, run 0, flat vol 2.9e-16; other legs zero: True

| imode-1 points: int Rs | points | X | Y | Y/X | pull |
|---|---|---|---|---|---|
| all | 11251 | 1.649 | 1.683 | 1.021 | +1.10 |
| leg1 | 11251 | 0.8782 | 0.9069 | 1.033 | +1.14 |
| leg2 | 11251 | 0.3539 | 0.3526 | 0.9963 | -0.17 |
| leg3 | 11251 | 0.4165 | 0.4234 | 1.016 | +1.26 |
| q[1,3) | 11251 | 0.6902 | 0.7146 | 1.035 | +0.95 |
| q[3,10) | 11251 | 0.5917 | 0.5935 | 1.003 | +0.13 |
| q[10,30) | 11251 | 0.2845 | 0.2937 | 1.033 | +1.75 |
| q[30,100) | 11251 | 0.0747 | 0.07346 | 0.9834 | -0.79 |
| q[100,300) | 11251 | 0.007315 | 0.007337 | 1.003 | +0.07 |
| q[300,1e+09) | 11251 | 0.0002065 | 0.0002176 | 1.054 | +0.27 |

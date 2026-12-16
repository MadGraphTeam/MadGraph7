settings: kernel 1, sudakov_remnant True, run_hard False, running True, qcut 1, ratio 1.5, density 1, imode 2
points 1175, Born rows 2350 (B > 0: 2350, B < 0: 0), points without sites 0

**1. Replay and identities (max relative deviation)**

| check | value |
|---|---|
| NumPy replica vs production k, y, F, F^(1), F^(2), base, half_diff, W, H*, S0, E0, debits | 1.3e-17 |
| r, C, C13, B, N rebuilt from the raw weight lines | 0 |
| sum rule S0 + sum W = N - sum F_dep | 1.6e-16 |
| W = E[B y + k (A - B)]/2 (B k cancels before abs) | 2.9e-15 |
| W = E/(2D)[B Rs + m (run A - B)] from native r, C (scale: max B E m/(2D)) | 1.6e-16 |
| crossed: A_l = N - F^(3-l) - debit_(3-l), rows | 1.6e-16 (2350 rows, 0 real-only rows with base 0 excluded) |

**2. Marks by branch of split_real (count of evaluated marks)**

| branch | X folds | Y sites (emitter leg) | share of F on X | what happens |
|---|---|---|---|---|
| born_fail | 0 of 37600 (0%) | 0 of 166000 (0%) | 0% | Born cut failed: all R to F (even below q0) |
| sub_cut | 2664 of 37600 (7.09%) | 3716 of 166000 (2.24%) | 0% | q <= qcut: projected on Born (F = 0) |
| floor | 706 of 37600 (1.88%) | 22684 of 166000 (13.7%) | 0% | qcut < q <= q0 (c/b floor): projected |
| real_negative | 24 of 37600 (0.0638%) | 57 of 166000 (0.0343%) | -3.58e-09% | R < 0: R to F (signed) |
| C_without_R | 0 of 37600 (0%) | 0 of 166000 (0%) | 0% | R = 0, C != 0: nothing (C only in N) |
| outside_g | 0 of 37600 (0%) | 0 of 166000 (0%) | 0% | g = 0: all R to F |
| C_negative | 0 of 37600 (0%) | 0 of 166000 (0%) | 0% | C < 0: m = 0, R to F |
| C_zero | 14694 of 37600 (39.1%) | 11278 of 166000 (6.79%) | 33.3% | C = 0 (MC dead zone): m = 0, R to F |
| target_clamp | 7379 of 37600 (19.6%) | 13026 of 166000 (7.85%) | 65.4% | 0 < C < R/r: m = C, Rs = r C < R |
| native | 11271 of 37600 (30%) | 113955 of 166000 (68.6%) | 1.3% | R/r <= C <= r R: m = C, Rs = R |
| kernel_clamp | 862 of 37600 (2.29%) | 1284 of 166000 (0.773%) | 0.0051% | C > r R: m = r R < C, Rs = R |
| total | 37600 | 166000 | 4.92e+04 (raw, before the remnant weight) | |

Y marks with C > 0 (resolved): sum m / sum C = 0.999; m/C < 1 on 2146 of 147777 (X and Y), min m/C 0.0787; resolved Y real in Rs: sum Rs / sum R = 0.995
screens (fold, leg with m > 0): 978 of 73923 (1.32%) saturated, min d = 0.0358

**3. Same Y point, before abs: native R - C, H*, W (units of the Y estimator, B/(2 flat g))**

| quantity at resolved Y marks | negative marks | negative mass / abs mass |
|---|---|---|
| native undamped H = R - C | 45200 of 139543 (32.4%) | 0.184 |
| H*/2 = B E (Rs - m)/(2D) | 44537 of 139543 (31.9%) | 0.197 |
| W = H*/2 + E k A/2 | 568 of 139543 (0.407%) | 3.5e-05 |

cancelled term sum B E m/(2D) = 2.75e+05, against sum |W| = 4.66e+05; leading B E Rs/(2D): 2.97e+05 (negative part 0); remainder E m (run A - B)/(2D): +1.77e+05 / -8.08e+03
W < 0 needs run A < (1 - 1/r) B: violations 0; run A/B at negative W: median -0.364, max 0.323 (n = 568)
negative W mass at resolved Y marks by origin: A < 0 60.6%, 0 <= A < B 39.4%, A >= B 0%; with run < 1 - 1/r: 0% (0 of 568 (0%) negative marks)
incoming c/b real below its shower floor (q < floor, kept resolved): 0 of 139543 (0%) resolved Y marks, 0 of 568 (0%) negative W marks, 0% of the negative W mass
Born rows with N <= 0: 10 of 2350 (0.426%); lists with A_l < 0: 35 of 4700 (0.745%); negative W mass on rows with N <= 0: 9.33%, negative S0 mass on them: 0.243%
running factor run at resolved Y marks: median 1.74, 1% 0.456, 99% 27.2, min 0.0476, max 1.8e+04; run < 1 - 1/r on 250 of 139543 (0.179%)

**4. Debit, crossed remnant and S0 (per Born row with B > 0)**

| quantity | median | min | max |
|---|---|---|---|
| debit_l / B | 0.0594 | -0.106 | 1.14 |
| A_l / B | 1.24 | -3.1 | 33.9 |
| half_diff / B | 0 | -0.395 | 0.466 |
| F_dep / F_raw (Sudakov weight of F) | 0.986 | 0.0413 | 1 |
| S0 / B | 0.0117 | -0.384 | 1.32 |

F^(1) vs F^(2): sum |F^(1) - F^(2)| / sum |F_raw| = 0.0423

**5. Classes at the physical coupling (all rows)**

| class | negative entries | negative mass / abs mass | abs mass share |
|---|---|---|---|
| S0 | 16 of 2350 (0.681%) rows | 0.000163 | 2.6% |
| W | 568 of 126652 (0.448%) marks | 3.5e-05 | 89.3% |
| F (deposited) | 24 of 22369 (0.107%) marks | 3.73e-12 | 8.1% |
| all | | 3.55e-05 | 100% |

negative W mass from A < 0: 0.606, from A >= B: 0
(sums over the sampled imode-2 points, not divided by the envelope: composition of the sample)

integrand level, first_audit.dat of the same run (1187 trials, 300 accepted; ratios of integrals, before unweighting):

| class | share of abs integral | negative fraction |
|---|---|---|
| S0 | 2.51% | 0.000131 |
| W | 88.4% | 3.48e-05 |
| F | 9.06% | 3.36e-12 |
| all | 100% | 3.4e-05 (cost (1-2f)^-2 = 1) |

negative H*/2 alone over abs W: 0.0153; negative W where H* < 0 over abs W: 2.34e-05

**6. Coupling scaling at fixed Born and draws (power between lam = 2^-20 and 2^-14; window moved up by 4 while the residual is at the 1e-13 rounding floor)**

| residual | expected | min | median | max | rows off by > 0.03 |
|---|---|---|---|---|---|
| W/lam - W1 | 1 | 0.9999 | 1.0000 | 1.0000 | 0 of 2350 |
| H*/lam - H1 | 1 | 0.9999 | 1.0000 | 1.0000 | 0 of 2350 |
| W - lam W1 - lam^2 W2 | 3 | 2.9931 | 3.0000 | 3.0095 | 0 of 2350 |
| S0 - B - lam W0_1 | 2 | 1.7938 | 2.0000 | 2.0523 | 2 of 2350 |
| 2 g W flat/B + F - lam R (resolved Y) | 2 | 1.9995 | 2.0000 | 2.0001 | 0 of 2350 |

off by > 0.03: S0 - B - lam W0_1 at point 145 row 2: window power 1.7938, local power at the last two lam above 1e-14: 1.9798 (residual at lam = 1, 2^-10, 2^-20: 0.397, 2.7e-10, 4.1e-16)

off by > 0.03: S0 - B - lam W0_1 at point 867 row 1: window power 2.0523, local power at the last two lam above 1e-14: 2.0043 (residual at lam = 1, 2^-10, 2^-20: 0.459, 2.32e-09, 1.83e-15)

Y marks with H1 < 0: 45200 of 128265 (35.2%); with W1 < 0: 0

| lam | neg(H*)/lam | neg(W)/lam | neg(S0)/lam | neg(F)/lam |
|---|---|---|---|---|
| 1 | 1.46e+04 | 16.3 | 2.21 | 1.58e-07 |
| 0.25 | 2.8e+04 | 1.23e-05 | 1.58e-05 | 1.09e-06 |
| 0.0625 | 3.3e+04 | 0 | 0 | 1.57e-06 |
| 0.000977 | 3.49e+04 | 0 | 0 | 1.76e-06 |
| 9.54e-07 | 3.49e+04 | 0 | 0 | 1.76e-06 |
| 9.31e-10 | 3.49e+04 | 0 | 0 | 1.76e-06 |

**7. X and Y evaluate the same real**

mirror (Y sites on the X points): 39232 pairs (72582 resolved marks); max rel. r vol 6.4e-16, r/flat 7.5e-16, C 3.2e-15, C13 5.5e-16, q 0, g 0, run 0, flat vol 3.4e-16; other legs zero: True

| imode-1 points: int Rs | points | X | Y | Y/X | pull |
|---|---|---|---|---|---|
| all | 11924 | 672.3 | 671.6 | 0.9989 | -0.07 |
| leg1 | 11924 | 393.4 | 388.5 | 0.9874 | -0.63 |
| leg2 | 11924 | 278.9 | 283.2 | 1.015 | +1.01 |
| q[1,3) | 11924 | 289.8 | 280.5 | 0.968 | -0.99 |
| q[3,10) | 11924 | 237.2 | 243.3 | 1.026 | +1.37 |
| q[10,30) | 11924 | 122.6 | 125.1 | 1.02 | +1.47 |
| q[30,100) | 11924 | 22.72 | 22.65 | 0.997 | -0.17 |
| q[100,300) | 11924 | 0.005001 | 0.01568 | 3.135 | +1.86 |
| q[300,1e+09) | 11924 | 0.0001071 | 0.000188 | 1.755 | +1.42 |

settings: kernel 1, sudakov_remnant True, run_hard False, running True, qcut 1, ratio 1.5, density 1, imode 2
points 1018, Born rows 1018 (B > 0: 1018, B < 0: 0), points without sites 0

**1. Replay and identities (max relative deviation)**

| check | value |
|---|---|
| NumPy replica vs production k, y, F, F^(1), F^(2), base, half_diff, W, H*, S0, E0, debits | 8.1e-18 |
| r, C, C13, B, N rebuilt from the raw weight lines | 0 |
| sum rule S0 + sum W = N - sum F_dep | 1.3e-17 |
| W = E[B y + k (A - B)]/2 (B k cancels before abs) | 5.6e-16 |
| W = E/(2D)[B Rs + m (run A - B)] from native r, C (scale: max B E m/(2D)) | 2.9e-16 |
| crossed: A_l = N - F^(3-l) - debit_(3-l), rows | 1.8e-17 (1018 rows, 0 real-only rows with base 0 excluded) |

**2. Marks by branch of split_real (count of evaluated marks)**

| branch | X folds | Y sites (emitter leg) | share of F on X | what happens |
|---|---|---|---|---|
| born_fail | 0 of 89584 (0%) | 0 of 940181 (0%) | 0% | Born cut failed: all R to F (even below q0) |
| sub_cut | 6688 of 89584 (7.47%) | 16390 of 940181 (1.74%) | 0% | q <= qcut: projected on Born (F = 0) |
| floor | 0 of 89584 (0%) | 0 of 940181 (0%) | 0% | qcut < q <= q0 (c/b floor): projected |
| real_negative | 8 of 89584 (0.00893%) | 98 of 940181 (0.0104%) | -4.77e-09% | R < 0: R to F (signed) |
| C_without_R | 0 of 89584 (0%) | 0 of 940181 (0%) | 0% | R = 0, C != 0: nothing (C only in N) |
| outside_g | 0 of 89584 (0%) | 0 of 940181 (0%) | 0% | g = 0: all R to F |
| C_negative | 0 of 89584 (0%) | 0 of 940181 (0%) | 0% | C < 0: m = 0, R to F |
| C_zero | 38489 of 89584 (43%) | 54228 of 940181 (5.77%) | 48.9% | C = 0 (MC dead zone): m = 0, R to F |
| target_clamp | 16616 of 89584 (18.5%) | 94159 of 940181 (10%) | 51.1% | 0 < C < R/r: m = C, Rs = r C < R |
| native | 27471 of 89584 (30.7%) | 774200 of 940181 (82.3%) | 0% | R/r <= C <= r R: m = C, Rs = R |
| kernel_clamp | 312 of 89584 (0.348%) | 1106 of 940181 (0.118%) | 0% | C > r R: m = r R < C, Rs = R |
| total | 89584 | 940181 | 3.12e+03 (raw, before the remnant weight) | |

Y marks with C > 0 (resolved): sum m / sum C = 1; m/C < 1 on 1418 of 913864 (X and Y), min m/C 0.0566; resolved Y real in Rs: sum Rs / sum R = 0.998
screens (fold, leg with m > 0): 33 of 83088 (0.0397%) saturated, min d = 0.596

**3. Same Y point, before abs: native R - C, H*, W (units of the Y estimator, B/(2 flat g))**

| quantity at resolved Y marks | negative marks | negative mass / abs mass |
|---|---|---|
| native undamped H = R - C | 616329 of 923693 (66.7%) | 0.24 |
| H*/2 = B E (Rs - m)/(2D) | 615419 of 923693 (66.6%) | 0.091 |
| W = H*/2 + E k A/2 | 49847 of 923693 (5.4%) | 1.62e-08 |

cancelled term sum B E m/(2D) = 1.18e+04, against sum |W| = 3.04e+04; leading B E Rs/(2D): 1.29e+04 (negative part 0); remainder E m (run A - B)/(2D): +1.75e+04 / -50.1
W < 0 needs run A < (1 - 1/r) B: violations 0; run A/B at negative W: median 4.22e-07, max 0.295 (n = 49847)
negative W mass at resolved Y marks by origin: A < 0 2.36%, 0 <= A < B 10.4%, A >= B 87.2%; with run < 1 - 1/r: 94.5% (49380 of 49847 (99.1%) negative marks)
incoming c/b real below its shower floor (q < floor, kept resolved): 147990 of 923693 (16%) resolved Y marks, 49406 of 49847 (99.1%) negative W marks, 94.5% of the negative W mass
Born rows with N <= 0: 1 of 1018 (0.0982%); lists with A_l < 0: 2 of 2036 (0.0982%); negative W mass on rows with N <= 0: 2.36%, negative S0 mass on them: 100%
running factor run at resolved Y marks: median 1.53, 1% 8.95e-08, 99% 29.4, min 1.06e-09, max 1.02e+05; run < 1 - 1/r on 89341 of 923693 (9.67%)

**4. Debit, crossed remnant and S0 (per Born row with B > 0)**

| quantity | median | min | max |
|---|---|---|---|
| debit_l / B | 0.07 | -0.0712 | 0.215 |
| A_l / B | 1.9 | -0.994 | 3.41 |
| half_diff / B | 0 | -0.0238 | 0.0198 |
| F_dep / F_raw (Sudakov weight of F) | 0.993 | 0.133 | 1 |
| S0 / B | 8.51e-07 | -1.78e-05 | 0.00207 |

F^(1) vs F^(2): sum |F^(1) - F^(2)| / sum |F_raw| = 0.0114

**5. Classes at the physical coupling (all rows)**

| class | negative entries | negative mass / abs mass | abs mass share |
|---|---|---|---|
| S0 | 1 of 1018 (0.0982%) rows | 8.44e-10 | 0.000784% |
| W | 49847 of 868145 (5.74%) marks | 1.62e-08 | 90.9% |
| F (deposited) | 8 of 55113 (0.0145%) marks | 1.02e-11 | 9.07% |
| all | | 1.47e-08 | 100% |

negative W mass from A < 0: 0.0236, from A >= B: 0.872
(sums over the sampled imode-2 points, not divided by the envelope: composition of the sample)

integrand level, first_audit.dat of the same run (1018 trials, 300 accepted; ratios of integrals, before unweighting):

| class | share of abs integral | negative fraction |
|---|---|---|
| S0 | 0.000773% | 9.14e-10 |
| W | 90.9% | 1.61e-08 |
| F | 9.14% | 1.05e-11 |
| all | 100% | 1.47e-08 (cost (1-2f)^-2 = 1) |

negative H*/2 alone over abs W: 0.00422; negative W where H* < 0 over abs W: 1.59e-08

**6. Coupling scaling at fixed Born and draws (power between lam = 2^-20 and 2^-14; window moved up by 4 while the residual is at the 1e-13 rounding floor)**

| residual | expected | min | median | max | rows off by > 0.03 |
|---|---|---|---|---|---|
| W/lam - W1 | 1 | 1.0000 | 1.0000 | 1.0000 | 0 of 1018 |
| H*/lam - H1 | 1 | 1.0000 | 1.0000 | 1.0000 | 0 of 1018 |
| W - lam W1 - lam^2 W2 | 3 | 2.9789 | 2.9997 | 3.0037 | 0 of 1018 |
| S0 - B - lam W0_1 | 2 | 1.9884 | 2.0000 | 2.0245 | 0 of 1018 |
| 2 g W flat/B + F - lam R (resolved Y) | 2 | 1.9999 | 2.0000 | 2.0001 | 0 of 1018 |

Y marks with H1 < 0: 616329 of 869465 (70.9%); with W1 < 0: 0

| lam | neg(H*)/lam | neg(W)/lam | neg(S0)/lam | neg(F)/lam |
|---|---|---|---|---|
| 1 | 260 | 0.000491 | 2.21e-10 | 3.09e-08 |
| 0.25 | 1.3e+03 | 2.13e-05 | 0 | 1.01e-07 |
| 0.0625 | 2.08e+03 | 0 | 0 | 1.35e-07 |
| 0.000977 | 2.43e+03 | 0 | 0 | 1.48e-07 |
| 9.54e-07 | 2.43e+03 | 0 | 0 | 1.49e-07 |
| 9.31e-10 | 2.43e+03 | 0 | 0 | 1.49e-07 |

**7. X and Y evaluate the same real**

mirror (Y sites on the X points): 15392 pairs (155506 resolved marks); max rel. r vol 5.4e-16, r/flat 6.8e-16, C 1.5e-14, C13 1.5e-14, q 0, g 0, run 0, flat vol 2.9e-16; other legs zero: True

| imode-1 points: int Rs | points | X | Y | Y/X | pull |
|---|---|---|---|---|---|
| all | 12000 | 75.07 | 75.43 | 1.005 | +0.28 |
| leg1 | 12000 | 37.53 | 37.75 | 1.006 | +0.28 |
| leg2 | 12000 | 37.53 | 37.68 | 1.004 | +0.20 |
| q[1,3) | 12000 | 31.66 | 31.77 | 1.003 | +0.09 |
| q[3,10) | 12000 | 24.53 | 24.55 | 1.001 | +0.04 |
| q[10,30) | 12000 | 13.29 | 13.62 | 1.025 | +1.52 |
| q[30,100) | 12000 | 5.585 | 5.481 | 0.9814 | -1.36 |
| q[100,300) | 12000 | 0.006215 | 0.006582 | 1.059 | +0.81 |
| q[300,1e+09) | 12000 | 0 | 0 | n/a | +0.00 |

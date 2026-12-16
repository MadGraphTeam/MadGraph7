settings: kernel 1, sudakov_remnant True, run_hard False, running True, qcut 1, ratio 1.5, density 1, imode 2
points 777, Born rows 777 (B > 0: 777, B < 0: 0), points without sites 0

**1. Replay and identities (max relative deviation)**

| check | value |
|---|---|
| NumPy replica vs production k, y, F, F^(1), F^(2), base, half_diff, W, H*, S0, E0, debits | 2e-17 |
| r, C, C13, B, N rebuilt from the raw weight lines | 0 |
| sum rule S0 + sum W = N - sum F_dep | 2.3e-17 |
| W = E[B y + k (A - B)]/2 (B k cancels before abs) | 5.3e-16 |
| W = E/(2D)[B Rs + m (run A - B)] from native r, C (scale: max B E m/(2D)) | 1.9e-16 |
| crossed: A_l = N - F^(3-l) - debit_(3-l), rows | 2.3e-17 (777 rows, 0 real-only rows with base 0 excluded) |

**2. Marks by branch of split_real (count of evaluated marks)**

| branch | X folds | Y sites (emitter leg) | share of F on X | what happens |
|---|---|---|---|---|
| born_fail | 0 of 74592 (0%) | 0 of 847123 (0%) | 0% | Born cut failed: all R to F (even below q0) |
| sub_cut | 3339 of 74592 (4.48%) | 18615 of 847123 (2.2%) | 0% | q <= qcut: projected on Born (F = 0) |
| floor | 0 of 74592 (0%) | 0 of 847123 (0%) | 0% | qcut < q <= q0 (c/b floor): projected |
| real_negative | 0 of 74592 (0%) | 14 of 847123 (0.00165%) | 0% | R < 0: R to F (signed) |
| C_without_R | 0 of 74592 (0%) | 0 of 847123 (0%) | 0% | R = 0, C != 0: nothing (C only in N) |
| outside_g | 0 of 74592 (0%) | 0 of 847123 (0%) | 0% | g = 0: all R to F |
| C_negative | 1 of 74592 (0.00134%) | 0 of 847123 (0%) | 9.5e-05% | C < 0: m = 0, R to F |
| C_zero | 29116 of 74592 (39%) | 82373 of 847123 (9.72%) | 38.8% | C = 0 (MC dead zone): m = 0, R to F |
| target_clamp | 13582 of 74592 (18.2%) | 110488 of 847123 (13%) | 59.8% | 0 < C < R/r: m = C, Rs = r C < R |
| native | 20873 of 74592 (28%) | 612650 of 847123 (72.3%) | 1.39% | R/r <= C <= r R: m = C, Rs = R |
| kernel_clamp | 7681 of 74592 (10.3%) | 22983 of 847123 (2.71%) | 0% | C > r R: m = r R < C, Rs = R |
| total | 74592 | 847123 | 2.48e+04 (raw, before the remnant weight) | |

Y marks with C > 0 (resolved): sum m / sum C = 0.997; m/C < 1 on 30664 of 788257 (X and Y), min m/C 0.00201; resolved Y real in Rs: sum Rs / sum R = 0.999
screens (fold, leg with m > 0): 140 of 84502 (0.166%) saturated, min d = 0.681

**3. Same Y point, before abs: native R - C, H*, W (units of the Y estimator, B/(2 flat g))**

| quantity at resolved Y marks | negative marks | negative mass / abs mass |
|---|---|---|
| native undamped H = R - C | 341811 of 828494 (41.3%) | 0.664 |
| H*/2 = B E (Rs - m)/(2D) | 339132 of 828494 (40.9%) | 0.593 |
| W = H*/2 + E k A/2 | 18843 of 828494 (2.27%) | 3.99e-08 |

cancelled term sum B E m/(2D) = 1.03e+05, against sum |W| = 2.05e+05; leading B E Rs/(2D): 9.92e+04 (negative part 0); remainder E m (run A - B)/(2D): +1.06e+05 / -639
W < 0 needs run A < (1 - 1/r) B: violations 0; run A/B at negative W: median 4.12e-07, max 0.332 (n = 18843)
negative W mass at resolved Y marks by origin: A < 0 69.8%, 0 <= A < B 5.91%, A >= B 24.3%; with run < 1 - 1/r: 30% (18272 of 18843 (97%) negative marks)
incoming c/b real below its shower floor (q < floor, kept resolved): 108568 of 828494 (13.1%) resolved Y marks, 18307 of 18843 (97.2%) negative W marks, 30% of the negative W mass
Born rows with N <= 0: 0 of 777 (0%); lists with A_l < 0: 2 of 1554 (0.129%); negative W mass on rows with N <= 0: 0%, negative S0 mass on them: 0%
running factor run at resolved Y marks: median 1.35, 1% 1.2e-07, 99% 14.1, min 1.05e-12, max 4.03e+05; run < 1 - 1/r on 69723 of 828494 (8.42%)

**4. Debit, crossed remnant and S0 (per Born row with B > 0)**

| quantity | median | min | max |
|---|---|---|---|
| debit_l / B | -0.0228 | -0.188 | 0.271 |
| A_l / B | 1.47 | -0.194 | 4.5 |
| half_diff / B | 0 | -1.96 | 0.0387 |
| F_dep / F_raw (Sudakov weight of F) | 0.893 | 0.0342 | 1 |
| S0 / B | 1.99e-07 | -1.52e-08 | 0.000527 |

F^(1) vs F^(2): sum |F^(1) - F^(2)| / sum |F_raw| = 0.0346

**5. Classes at the physical coupling (all rows)**

| class | negative entries | negative mass / abs mass | abs mass share |
|---|---|---|---|
| S0 | 1 of 777 (0.129%) rows | 5.18e-10 | 0.000313% |
| W | 18843 of 740329 (2.55%) marks | 3.99e-08 | 90.8% |
| F (deposited) | 0 of 42742 (0%) marks | 0 | 9.25% |
| all | | 3.62e-08 | 100% |

negative W mass from A < 0: 0.698, from A >= B: 0.243
(sums over the sampled imode-2 points, not divided by the envelope: composition of the sample)

integrand level, first_audit.dat of the same run (777 trials, 150 accepted; ratios of integrals, before unweighting):

| class | share of abs integral | negative fraction |
|---|---|---|
| S0 | 0.000283% | 5.06e-10 |
| W | 90.7% | 3.72e-08 |
| F | 9.31% | 0 |
| all | 100% | 3.37e-08 (cost (1-2f)^-2 = 1) |

negative H*/2 alone over abs W: 0.0581; negative W where H* < 0 over abs W: 3.17e-08

**6. Coupling scaling at fixed Born and draws (power between lam = 2^-20 and 2^-14; window moved up by 4 while the residual is at the 1e-13 rounding floor)**

| residual | expected | min | median | max | rows off by > 0.03 |
|---|---|---|---|---|---|
| W/lam - W1 | 1 | 0.9999 | 1.0000 | 1.0000 | 0 of 777 |
| H*/lam - H1 | 1 | 1.0000 | 1.0000 | 1.0000 | 0 of 777 |
| W - lam W1 - lam^2 W2 | 3 | 2.9977 | 2.9998 | 3.0029 | 0 of 777 |
| S0 - B - lam W0_1 | 2 | 1.9979 | 2.0000 | 2.0007 | 0 of 777 |
| 2 g W flat/B + F - lam R (resolved Y) | 2 | 1.9999 | 2.0000 | 2.0000 | 0 of 777 |

Y marks with H1 < 0: 341811 of 746121 (45.8%); with W1 < 0: 0

| lam | neg(H*)/lam | neg(W)/lam | neg(S0)/lam | neg(F)/lam |
|---|---|---|---|---|
| 1 | 2.36e+04 | 0.00817 | 3.66e-10 | 0 |
| 0.25 | 6.65e+04 | 0.0279 | 0 | 0 |
| 0.0625 | 8.92e+04 | 0 | 0 | 0 |
| 0.000977 | 9.84e+04 | 0 | 0 | 0 |
| 9.54e-07 | 9.86e+04 | 0 | 0 | 0 |
| 9.31e-10 | 9.86e+04 | 0 | 0 | 0 |

**7. X and Y evaluate the same real**

mirror (Y sites on the X points): 33152 pairs (189922 resolved marks); max rel. r vol 1.5e-14, r/flat 1.5e-14, C 3.8e-14, C13 3.5e-14, q 0, g 0, run 0, flat vol 2.7e-16; other legs zero: True

| imode-1 points: int Rs | points | X | Y | Y/X | pull |
|---|---|---|---|---|---|
| all | 12000 | 937.6 | 924.6 | 0.9861 | -0.59 |
| leg1 | 12000 | 411.2 | 401 | 0.9751 | -0.83 |
| leg2 | 12000 | 405.8 | 402.1 | 0.991 | -0.30 |
| leg3 | 12000 | 60.52 | 61.35 | 1.014 | +1.32 |
| leg4 | 12000 | 60.07 | 60.12 | 1.001 | +0.08 |
| q[1,3) | 12000 | 362.4 | 351.6 | 0.9702 | -0.58 |
| q[3,10) | 12000 | 287.2 | 286.5 | 0.9975 | -0.08 |
| q[10,30) | 12000 | 170.3 | 171.8 | 1.009 | +0.36 |
| q[30,100) | 12000 | 102.8 | 99.51 | 0.9682 | -1.87 |
| q[100,300) | 12000 | 14.68 | 15 | 1.022 | +1.14 |
| q[300,1e+09) | 12000 | 0.1666 | 0.153 | 0.9183 | -0.99 |

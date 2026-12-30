# NLO limit test: the helicities of the MadMatrix reals

Dec 30, 2026 · `test_soft_col_limits` (`test_ME`, `test_MC`) of an `--me_exporter=mg7` output · base `34224056f6`

`test_ME` could fail, and stop the launch, although the matrix element was right. It now evaluates 16 ordinary points before its first step towards a limit.

## Cause

A MadMatrix library keeps the helicities that contribute to the first 16 events it is called with (`goodHelScanEvents`), and drops the others for good. With massless legs, a helicity contributes if its |M|² is above 1e-8/ncomb of the sum at one of these events.

`test_ME` started with the soft test. The first 16 events of a real were ten steps towards the soft limit of one point and six of a second one. In the soft limit the helicities that vanish in the Born drop out. At most a few of the 16 events could still show them, and with an unlucky pair of points none did. The collinear test, which comes next, then compared an incomplete real to a complete Born.

Two cases, both with massless b quarks:

| | seed (`SubProcesses/randinit`) | failure | helicities of `b~ g > b~ g g` |
|---|---|---|---|
| `b~ g > b~ g [real=QCD]`, ungrouped | 18, the only one of 1 to 100 | 49 of 100 collinear points, configuration 4 | 10 kept instead of 12 |
| `p p > bb j [real=QCD]`, grouped, `P0_Qxg_bxg` (needs the K31 fix) | 11 | 43 of 100 collinear points, configuration 3 | not recorded |

Flavour grouping plays no role. The Fortran exporter passes: its filter only drops exact zeros.

To count a repeated momentum once would not help: the 16 momenta are all different.

## Fix

`evaluate_ordinary_points` (`test_soft_col_limits.f`) runs before the tests of each Born graph. It evaluates the Born and the real of the FKS configuration at 16 points without a soft or collinear limit, as a run does.

- The points come from a fixed sequence, not from the random numbers. The choice in the test is the same for every seed, and the test points are the ones from before.
- It goes through the same calls as the test, so it holds for every exporter, backend and model. `madmatrix_choose_good_helicities`, which LO mg7 runs use, does not choose for models with running parameters.
- The runs are not touched: neither the libraries nor the integration programs change.

A choice on RAMBO points when the bridge loads the libraries would also have covered the test. It would change every run in the last digits, for a loss that was not seen in 1615 lists of real runs.

## What else learns its helicities

- **The run** does not take over the choice of the test. It lives in the memory of the test program, and every job learns its own.
- **`test_MC`** never evaluates a real: it compares the MC counterterms to limits made of the Born. The Born provider keeps the Borns it has evaluated, by momenta, so its library saw 16 different ordinary points (recorded at seed 18). It now gets the 16 points too.
- **`check_poles`** draws a new RAMBO point for every evaluation, so the Born and the virtual learn on ordinary points. The virtual's own filter is written to `MadLoop5_resources/HelFilter.dat` and is used by the run. Read in the code, not measured.

## Checks

macOS arm64, `simd_128`, double precision.

- Ungrouped, seeds 1 to 100: the only failure, seed 18, is gone. The logs of the other 99 seeds are the same to the byte.
- Grouped, seeds 0, 11, 22, 33, 44, 55: seed 11 passes now, and the other five logs are the same to the byte.
- Fortran exporter, seeds 0, 1, 2, 3, 18: the logs are the same to the byte.
- `test_MC`, ungrouped, seeds 0 and 18: passes with both drivers. The logs differ only in the lines printed when the libraries of the reals are loaded, which `test_MC` did not do before.
- A wrong real still fails, at seeds 0 and 18: with g 1 % too large (30 of 44 checks fail), and with one of the kept helicities never computed, for each of four rows tried (4 to 26 of 44 checks fail).
- Fixed-order run, ungrouped, `iseed` 11, with the old and the new driver: the grids and all numbers of the `res*.dat` are the same, but for the CPU times.

## Tests

- `test_soft_col_limits` (unit): the driver with a matrix element that learns as a library does. It loses a helicity without the ordinary points. The number of points must reach `goodHelScanEvents` of all backends.
- `test_limit_test_keeps_the_helicities_mg7` (acceptance): the ungrouped case above at seed 18.

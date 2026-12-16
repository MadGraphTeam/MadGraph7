#!/usr/bin/env python3
"""Standalone check of jet_soft.py against tabulated strict-soft ratios, and of the gate.

POINTS (default strict_soft_points.csv): DY+jet Born points (u u~ -> l l g and
u g -> l l u at sqrt(s) = 300 GeV, pT_j = 60 GeV, y_j = 0.5 and 1000 GeV, 150 GeV,
-1.0, x1 = x2) and gluon directions. rho_formula is an independent per-leg
evaluation of E_LCF / sum_legs F; rho_native is sym * E_LCF / sum_b M_b from MG7's
native PYTHIA8 kernels summed over all histories at xi = 2e-5, which differs from
the strict soft limit at O(xi). Prints one line per check and exits non-zero on failure.

  python3 -I -B check_formula.py [POINTS]
"""
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import jet_soft as js     # noqa: E402

NATIVE_TOL = 3e-4         # O(xi) residual of the native kernels at xi = 2e-5


def check_points(path, lines):
    rows = list(csv.DictReader(path.open()))
    ok = True
    for point in dict.fromkeys(r['point'] for r in rows):
        sel = [r for r in rows if r['point'] == point]
        f = lambda k: np.array([float(r[k]) for r in sel])
        n, sq, pt, y = len(sel), f('sqrts'), f('ptj'), f('yj')
        pj = np.column_stack([pt * np.cosh(y), pt, np.zeros(n), pt * np.sinh(y)])
        c, ph = f('cos_g'), f('phi_g')
        s = np.sqrt(1 - c ** 2)
        k = 1e-3 * np.column_stack([np.ones(n), s * np.cos(ph), s * np.sin(ph), c])
        cols = [f(k).astype(int) for k in ('col1', 'col2', 'colj')]
        rho, _, _, sup = js.soft_ratio(sq, k, pj, sq / 2, sq / 2, cols)
        df, dn = np.abs(rho / f('rho_formula') - 1), np.abs(rho / f('rho_native') - 1)
        ok &= bool(sup.all() and df.max() < 1e-9 and dn.max() < NATIVE_TOL)
        lines.append(f'{point}: {n} directions, supported {sup.all()}, max |rho/rho_formula-1| {df.max():.1e}, '
                     f'max |rho/rho_native-1| {dn.max():.1e} (tol {NATIVE_TOL:g}), '
                     f'rho in [{rho.min():.3f}, {rho.max():.3f}]')
    return ok


def check_gate(lines):
    x = np.geomspace(1e-7, 2., 400)
    rho, ptj, use = np.full(len(x), .4), np.full(len(x), 40.), np.ones(len(x), bool)
    f05 = js.gate_factor(rho, x, 8 / 3, ptj, use, .05)
    f025 = js.gate_factor(rho, x, 8 / 3, ptj, use, .025)
    fpow = js.gate_factor(rho, x, 8 / 3, ptj, use, .05, lam=np.inf)
    small = x < 1e-5
    slope = np.polyfit(np.log(x[small]), np.log(1 - f05[small]), 1)[0]
    mid = (x > .03) & (x < .3)
    rad = (1 - f05[mid]) / (1 - fpow[mid])          # share of the first-order change kept by the radiator
    ok = bool(np.all((f05 >= .4) & (f05 <= 1)) and np.all(f025 <= f05 + 1e-15) and np.all(fpow <= f05 + 1e-15)
              and np.all(f05[x >= 1] == 1) and np.all(js.gate_factor(rho, x, 8 / 3, ptj, ~use, .05) == 1)
              and 1.9 < slope < 2.0)
    lines.append(f'gate: f in [{f05.min():.3f}, 1]; c=.025 <= c=.05 <= 1; f = 1 for x >= 1 and off support; '
                 f'd ln(1-f)/d ln x at x < 1e-5 = {slope:.3f}; radiator factor at 0.03 < x < 0.3 '
                 f'(rho = 0.4, C = 8/3, Q = 40 GeV): {rad.min():.2f}-{rad.max():.2f}')
    return ok


def main():
    path = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / 'strict_soft_points.csv'
    lines = []
    res = [check_points(path, lines), check_gate(lines)]
    lines.append('PASS' if all(res) else f'FAIL {res}')
    print('\n'.join(lines))
    sys.exit(0 if all(res) else 1)


if __name__ == '__main__':
    main()

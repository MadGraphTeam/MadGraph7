#!/usr/bin/env python3
"""mu dependence of the mirror-odd finite part at threshold (TIRust, default
stability): d odd / d ln mu^2 against the odd 1/eps coefficient."""
import math, os, sys
ROOT = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import onia_loop_check as olc
HERE = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(HERE, 'out_P')
pdir = olc.subprocess_dir(out)
olc.set_reduction(out, [9], {'CTModeRun': '-1'})
m = olc.driver_masses(pdir)
pts = [p['momenta'] for p in olc.points_lib.generate_points(m[2:], count=2, energy=20., seed=1,
                                                           incoming_masses=tuple(m[:2]))]
mir = [[[v[0], v[1], -v[2], v[3]] for v in p] for p in pts]
res = {}
for mu in (20., 10., 5., 40.):
    a = olc.run_points(pdir, pts, warmup=0, mu=mu)
    b = olc.run_points(pdir, mir, warmup=0, mu=mu)
    res[mu] = [((x['finite_norm'] - y['finite_norm']) / 2, (x['single_norm'] - y['single_norm']) / 2,
                x['ret_code'], y['ret_code'], x['ipi_pole_norm']) for x, y in zip(a, b)]
for i in (0, 1):
    o20, s20 = res[20.][i][0], res[20.][i][1]
    for mu in (10., 5., 40.):
        o, s = res[mu][i][0], res[mu][i][1]
        L = math.log(mu ** 2 / 400.)
        print('p%d mu=%-4g odd finite %+.10e odd single %+.10e  (odd(mu)-odd(20))/ln(mu^2/20^2) %+.10e  rets %s %s' % (
            i, mu, o, s, (o - o20) / L, res[mu][i][2], res[mu][i][3]))
    print('p%d mu=20   odd finite %+.10e odd single %+.10e  ipi_pole_norm %+.10e' % (i, o20, s20, res[20.][i][4]))

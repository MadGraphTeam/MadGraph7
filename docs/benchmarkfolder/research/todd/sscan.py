#!/usr/bin/env python3
"""S wave e+ ve > Jpsi c s~: mirror-odd finite part at q -> 0 with CutTools
(and TIRust) against TIRust's threshold value."""
import json, math, os, sys
import numpy as np
ROOT = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import onia_loop_check as olc
HERE = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(HERE, 'out_S')
pdir = olc.subprocess_dir(out)
masses = olc.driver_masses(pdir)
mc = masses[2] / 2.
n = np.array([0.3, 0.2, 0.4]); n /= np.linalg.norm(n)
SIGN = float(sys.argv[1]) if len(sys.argv) > 1 else 1.
n = SIGN * n
def mirror(p):
    return [[v[0], v[1], -v[2], v[3]] for v in p]
def pts(q):
    fin = list(masses[2:]); fin[0] = 2. * math.sqrt(mc * mc + q * q)
    return [p['momenta'] for p in olc.points_lib.generate_points(
        fin, count=2, energy=20., seed=1, incoming_masses=tuple(masses[:2]))]
qs = list(np.geomspace(0.01, 0.3, 12))
out_d = {}
for lib, name in ((9, 'tirust'), (1, 'cuttools')):
    olc.set_reduction(out, [lib], {'CTModeRun': '1'})
    rows = {0: [], 1: []}
    for q in ([0.] if lib == 9 else []) + qs:
        m = pts(q)
        a = olc.run_points(pdir, m, warmup=0, mu=20., relmom=list(q * n))
        b = olc.run_points(pdir, [mirror(x) for x in m], warmup=0, mu=20.,
                           relmom=[q * n[0], -q * n[1], q * n[2]])
        for i in (0, 1):
            rows[i].append((q, (a[i]['finite_norm'] - b[i]['finite_norm']) / 2,
                            (a[i]['single_norm'] - b[i]['single_norm']) / 2))
    out_d[name] = rows
olc.set_reduction(out, [9], {'CTModeRun': '-1'})
json.dump(out_d, open(os.path.join(HERE, 'res_sscan_%+d.json' % SIGN + ''), 'w'), indent=1)
for i in (0, 1):
    thr = out_d['tirust'][i][0]
    print('p%d TIRust threshold odd finite %+.10e odd single %+.3e' % (i, thr[1], thr[2]))
    for name in ('tirust', 'cuttools'):
        r = [x for x in out_d[name][i] if x[0] > 0]
        q = np.array([x[0] for x in r]); y = np.array([x[1] for x in r])
        print('  %-8s q: %s' % (name, ' '.join('%.3g:%+.6e' % (a, b) for a, b in zip(q[::3], y[::3]))))
        for deg in (2, 3, 4):
            for qmax in (0.3, 0.1):
                sel = q <= qmax * 1.0001
                c = np.polyfit(q[sel], y[sel], deg)
                print('  %-8s poly deg %d q<=%-4g const %+.8e  rel to threshold %.2e  max resid %.1e' % (
                    name, deg, qmax, c[-1], abs(c[-1] / thr[1] - 1),
                    np.max(np.abs(np.polyval(c, q[sel]) - y[sel]))))
print('DONE')

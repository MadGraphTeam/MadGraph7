#!/usr/bin/env python3
"""Dense q scan of the full P-wave virtual (TIRust DP) of e+ ve > chic0 c s~
and fits of its even and odd finite parts: the constant against q = 0."""
import json, math, os, sys
import numpy as np
ROOT = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import onia_loop_check as olc
HERE = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(HERE, 'out_P')
pdir = olc.subprocess_dir(out)
olc.set_reduction(out, [9], {'CTModeRun': '1'})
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
qs = list(np.geomspace(3e-4, 0.15, 19))
data = {0: [], 1: []}
for q in [0.] + qs:
    m = pts(q)
    a = olc.run_points(pdir, m, warmup=0, mu=20., relmom=list(q * n))
    b = olc.run_points(pdir, [mirror(x) for x in m], warmup=0, mu=20.,
                       relmom=[q * n[0], -q * n[1], q * n[2]])
    for i in (0, 1):
        data[i].append((q, a[i]['finite_norm'], b[i]['finite_norm'], a[i]['single_norm'],
                        b[i]['single_norm'], a[i]['ret_code'], b[i]['ret_code']))
json.dump(data, open(os.path.join(HERE, 'res_qscan2_%+d.json' % SIGN), 'w'), indent=1)
olc.set_reduction(out, [9], {'CTModeRun': '-1'})
print('DONE', flush=True)

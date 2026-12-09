#!/usr/bin/env python3
"""P-wave dual derivative (TIRust, doubled lines) of e+ ve > chic0 c s~ against
central differences of the values (TIRust, CutTools, NinjaRS) at a relative
momentum q0 != 0, at the seed-1 points and their mirrors (q0 mirrored)."""
import json, math, os, subprocess, sys
ROOT = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import onia_loop_check as olc
HERE = os.path.dirname(os.path.abspath(__file__))
out = os.path.join(HERE, 'out_FD')
pdir = olc.subprocess_dir(out)
drv = os.path.join(pdir, 'pw_fd3_driver')
MU = 20.
HS = [float(x) for x in (sys.argv[1:] or ['4e-3', '1e-3'])]

def run(q0, recs):
    lines = ['%.17e %.17e %.17e 0 %d' % (q0[0], q0[1], q0[2], len(recs))]
    for mode, d, q, mom in recs:
        lines.append('%d %d %.17e %.17e %.17e %.17e' % (mode, d, q[0], q[1], q[2], MU))
        lines.extend(' '.join('%.17e' % c for c in v) for v in mom)
    p = subprocess.run([drv], cwd=pdir, input='\n'.join(lines) + '\n', capture_output=True,
                       text=True, timeout=3000)
    if p.returncode:
        raise RuntimeError(p.stdout[-1500:] + p.stderr[-1500:])
    res = []
    for l in p.stdout.splitlines():
        if l.startswith('REC'):
            f = l.split()
            res.append(dict(mode=int(f[2]), ret=int(f[3]), v=[float(x) for x in f[5:8]]))
    assert len(res) == len(recs), p.stdout[-2000:]
    return res

def dirs(q0):
    p = subprocess.run([drv], cwd=pdir, input='%.17e %.17e %.17e 0 0\n' % tuple(q0),
                       capture_output=True, text=True)
    return [[float(x) for x in l.split()[2:5]] for l in p.stdout.splitlines() if l.startswith('DIR')]

def mirror(p):
    return [[v[0], v[1], -v[2], v[3]] for v in p]

masses = olc.driver_masses(pdir)
mc = masses[2] / 2.

def point(i, q2, mir):
    fin = list(masses[2:])
    fin[0] = 2. * math.sqrt(mc * mc + q2)
    pts = olc.points_lib.generate_points(fin, count=2, energy=20., seed=1,
                                         incoming_masses=tuple(masses[:2]))
    m = pts[i]['momenta']
    return mirror(m) if mir else m

libs = [(9, 'tirust'), (1, 'cuttools'), (8, 'ninjars')]
summary = {}
for mir in (False, True):
    SC = float(os.environ.get('Q0SCALE', '1'))
    q0 = [SC * x for x in ([0.3, -0.2, 0.4] if mir else [0.3, 0.2, 0.4])]
    E = dirs(q0)
    qq = sum(x * x for x in q0)
    for i in (0, 1):
        tag = 'p%d_%s' % (i, 'mirror' if mir else 'orig')
        base = point(i, qq, mir)
        for lib, name in libs:
            olc.set_reduction(out, [lib], {'CTModeRun': '1', 'ImprovePSPoint': '-1'})
            recs = [(1, 0 if lib == 9 else -1, q0, base)]
            for h in HS:
                for k in (1, 2):
                    hs = h / k
                    mom = point(i, qq + hs * hs, mir)
                    for d in (1, 2):
                        for s in (1, -1):
                            recs.append((2, d, [q0[j] + s * hs * E[d - 1][j] for j in range(3)], mom))
            recs.append((1, 0 if lib == 9 else -1, q0, base))
            r = run(q0, recs)
            dual = r[-1]['v'] if lib == 9 else None
            if lib == 9:
                summary[tag] = {'dual': dual, 'dual_first': r[0]['v'], 'dual_ret': r[-1]['ret']}
                print('%s dual (TIRust, ret %d): %s  (first call %s)' % (
                    tag, r[-1]['ret'], ' '.join('%.12e' % x for x in dual),
                    ' '.join('%.3e' % (a / b - 1) if b else '-' for a, b in zip(r[0]['v'], dual))),
                    flush=True)
            n = 1
            for h in HS:
                fd = []
                for k in (1, 2):
                    hs = h / k
                    acc = [0., 0., 0.]
                    for d in (1, 2):
                        rp, rm = r[n], r[n + 1]
                        n += 2
                        for c in range(3):
                            acc[c] += (rp['v'][c] - rm['v'][c]) / (2 * hs)
                    fd.append(acc)
                rich = [(4 * b - a) / 3 for a, b in zip(fd[0], fd[1])]
                ref = summary[tag]['dual']
                rel = [abs(x - y) / abs(y) if y else abs(x) for x, y in zip(rich, ref)]
                rets = sorted(set(x['ret'] for x in r[1:-1]))
                summary[tag]['%s_h%g' % (name, h)] = {'fd': rich, 'rel': rel, 'rets': rets}
                print('  %-9s h=%-6g FD %s  rel %s  rets %s' % (
                    name, h, ' '.join('%.12e' % x for x in rich), ' '.join('%.2e' % x for x in rel),
                    rets), flush=True)
json.dump(summary, open(os.path.join(HERE, 'res_fd3_%s.json' % os.environ.get('Q0SCALE', '1')), 'w'), indent=1)
print('DONE', flush=True)

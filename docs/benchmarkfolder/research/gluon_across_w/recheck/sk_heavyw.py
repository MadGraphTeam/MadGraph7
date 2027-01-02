"""Heavy-W slope at points the study did not use (needs the A outputs of sk_run.py)."""
import json, math, os, re, sys
import numpy as np
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 5)); sys.path.insert(0, REPO + '/tools')
import onia_loop_check as olc
S = os.environ['SK_OUT']
src = open(os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'), 'heavyw.py')).read()
ns = {}
body = src[src.index('s0 = np.eye(2)'):src.index('def main():')]
exec('import numpy as np, math\n' + body, ns)
exec('import numpy as np, math\n' + body.replace('return (num / den).real', 'return num.real, den.real').replace('def ratio', 'def parts'), ns)   # also the sums
pts = [x['q'] for x in json.load(open(S + '/res/A_Udef.json'))['res'] if x['tag'] == 'new 35']
pts += [q['momenta'] for q in olc.points_lib.generate_points([6.25, 0.], count=2, energy=12., seed=4711, incoming_masses=(0., 0.))]
aew, gf = 1 / 132.507, 1.16639e-5
mw2 = lambda m: m * m / 2 + math.sqrt(m ** 4 / 4 - aew * math.pi * m * m / (gf * math.sqrt(2)))
mz = (1000., 2000., 4000., 8000.)
fin, born = {}, {}
for v in ('Udef', 'Ukeep'):
    d = S + '/out/A_' + v; p = olc.subprocess_dir(d); card = d + '/Cards/param_card.dat'; old = open(card).read()
    try:
        olc.set_widths(d, {23: 0., 24: 0., 25: 0.}); olc.set_reduction(d, [9], {'CTModeRun': 4, 'MLStabThres': '1.0d-3'})
        for M in mz:
            olc.set_masses(d, {23: M})
            for i, q in enumerate(pts):
                r = olc.run_points(p, [q], mu=20.)[0]; fin[v, M, i] = r['finite_norm']; born[v, M, i] = r['born']
    finally:
        open(card, 'w').write(old)
ref = None
for i, q in enumerate(pts):
    q = [np.array(x) for x in q]
    r = ns['ratio'](q[0], q[1], q[2], q[3], 1.55, 4.7); num, den = ns['parts'](q[0], q[1], q[2], q[3], 1.55, 4.7)
    b = born['Udef', 8000., i] * 1; ref = ref or b / den
    D = [fin['Ukeep', M, i] - fin['Udef', M, i] for M in mz]; E = [fin['Udef', M, i] for M in mz]
    s = lambda D: ['%.6f' % ((D[j + 1] - D[j]) / math.log(mw2(mz[j + 1]) / mw2(mz[j]))) for j in range(3)]
    print('point', i, 'predicted slope %.6f' % (-r), 'measured (kept - default)', s(D), 'default alone', s(E), '| Born/|A1|^2 relative to point 0: %.8f' % (b / den / ref), flush=True)

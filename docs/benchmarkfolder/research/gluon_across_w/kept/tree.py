"""tree.py NAME: the QED poles that soft/collinear photons across the quark lines give, from tree
amplitudes: (alpha/alpha_s) sum_{pairs on different lines} c_ij Re<A_QCD|A_Born> / |A_Born|^2,
with A_QCD the tree with two powers of g_s instead of e^2 (the gluon exchange). Re<A_QCD|A_Born>
from three tree-level outputs (squares of A_QCD, A_Born and of the sum). Compared with the computed
pole minus ONIA_IR_POLES of data/NAME_keep.json and NAME_rule.json. S waves only (no derivative)."""
import json, math, os, re, shutil, subprocess, sys
from case import CASES, OUT, HERE, olc
CASE_LEGS = {  # (physical leg, mass fraction parent constituent masses, outgoing charge, line of the quark in A_QCD)
    'h_bcbc': [(1, (1.55, 6.25), 2/3, 'c'), (1, (4.7, 6.25), 1/3, 'b'), (2, (4.7, 6.25), -1/3, 'b'), (2, (1.55, 6.25), -2/3, 'c')],
    'h_psipsi': [(1, (1.55, 3.1), 2/3, 'x'), (1, (1.55, 3.1), -2/3, 'y'), (2, (1.55, 3.1), 2/3, 'y'), (2, (1.55, 3.1), -2/3, 'x')],
    'h_psicc': [(1, (1.55, 3.1), 2/3, 'x'), (1, (1.55, 3.1), -2/3, 'y'), (2, (1., 1.), 2/3, 'y'), (3, (1., 1.), -2/3, 'x')],
    'bcbc_a': [(0, (0., 1.), -2/3, 'u'), (1, (0., 1.), 2/3, 'u'), (2, (1.55, 6.25), 2/3, 'c'), (2, (4.7, 6.25), 1/3, 'b'),
               (3, (4.7, 6.25), -1/3, 'b'), (3, (1.55, 6.25), -2/3, 'c')],
}
CASE_LEGS['ee_bcbc'] = [(0, (0., 1.), 1., 'e'), (1, (0., 1.), -1., 'e')] + CASE_LEGS['bcbc_a'][2:]
AEM = 1. / 132.507


def dot(a, b):
    return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]


def soft(legs, pt, mu, charge=True):
    """(double, single) pole of sum over pairs on different lines, units alpha/(2 pi) x 2 Re<M1|M0>/<M0|M0>."""
    c2 = c1 = 0.
    L = []
    for (i, (m, mtot), q, line) in legs:
        f = m / mtot if m else 1.
        L.append(([f * x for x in pt[i]], m if m and m != 1. else (0. if not m else None), q, line))
    L = [(p, math.sqrt(max(dot(p, p), 0.)) if m is None else m, q, l) for p, m, q, l in L]
    for a in range(len(L)):
        for b in range(a):
            (p, m, q, l), (k, n, r, j) = L[a], L[b]
            if l == j:
                continue
            qq, pk = q * r, abs(dot(p, k))
            if m and n:
                v = math.sqrt(max(0., 1. - (m * n / pk) ** 2))
                c1 += -2. * qq * (math.atanh(v) / v if v > 1e-6 else 1.)
            elif m or n:
                c2 += qq
                c1 += qq * math.log(mu * mu * max(m, n) ** 2 / (2. * pk) ** 2)
            else:
                c2 += 2. * qq
                c1 += 2. * qq * math.log(mu * mu / (2. * pk))
    return c2, c1


def tree(name, label, orders, pt, als):
    d = os.path.join(OUT, 'tree_%s_%s' % (name, label))
    if not os.path.isfile(d + '.built'):
        shutil.rmtree(d, ignore_errors=True)
        log = os.path.join(HERE, 'logs', 'gen_tree_%s_%s.log' % (name, label))
        open(log + '.mg', 'w').write('import model loop_sm_onia-c_mass\ngenerate %s %s\noutput standalone_fortran %s -f\n' % (
            CASES[name][0], orders, d))
        os.makedirs(d + '.cwd', exist_ok=True)
        with open(log, 'w') as out:
            subprocess.call([sys.executable, os.path.join(os.environ['MGW'], 'bin/madgraph'), log + '.mg'], stdout=out,
                            stderr=subprocess.STDOUT, cwd=d + '.cwd')
        olc.make(olc.subprocess_dir(d), 'check')
        olc.set_widths(d, {23: 0., 24: 0., 25: 0.})
        open(d + '.built', 'w').write('1')
    p = olc.subprocess_dir(d)
    card = os.path.join(d, 'Cards', 'param_card.dat')
    text, n = re.subn(r'(?m)^( *3 +)\S+( *# *aS)', r'\g<1>%.9e\g<2>' % als, open(card).read())
    assert n == 1, 'aS'
    open(card, 'w').write(text)
    open(os.path.join(p, 'PS.input'), 'w').write('\n'.join(' '.join('%.17e' % x for x in v) for v in pt) + '\n')
    res = subprocess.run(['./check'], cwd=p, capture_output=True, text=True).stdout
    return float(re.search(r'Matrix element =\s+(\S+)', res).group(1))


def main(name):
    o = dict(x.split('=') for x in CASES[name][1].split())
    a, b = int(o['QED']), int(o['QCD'])
    data = dict((v, json.load(open(os.path.join(HERE, 'data', '%s_%s.json' % (name, v))))) for v in ('rule', 'keep')
                if os.path.exists(os.path.join(HERE, 'data', '%s_%s.json' % (name, v))))
    ref = data.get('keep') or data['rule']
    label = os.environ.get('LABEL', 'DP')
    out = []
    for i, pt in enumerate(ref['points']):
        r = ref['runs'][label][i]
        als = r['ao2pi'] * 2 * math.pi
        s = [tree(name, l, orders, pt, als) for l, orders in (
            ('qcd', 'QED=%d QCD=%d' % (a - 2, b + 2)), ('born', 'QED=%d QCD=%d' % (a, b)), ('both', 'QED=%d QCD=%d' % (a, b + 2)))]
        ratio = (s[2] - s[0] - s[1]) / 2. / s[1]
        c2, c1 = soft(CASE_LEGS[name], pt, r['mu'])
        f = AEM / als * ratio
        line = '%-9s %-10s born/tree-1 %+.1e A_QCD/A_Born %+.6f | QED pole from trees c1 %+.8f c2 %+.2e' % (
            name, ref['tags'][i], r['born'] / s[1] - 1, ratio, f * c1, f * c2)
        rec = dict(name=name, tag=ref['tags'][i], squares=s, ratio=ratio, qed_c1=f * c1, qed_c2=f * c2, eikonal=c1)
        for v in data:
            q = data[v]['runs'][label][i]
            rec[v] = (q['single_norm'] - q['predicted_single_norm'], q['double_norm'] - q['predicted_double_norm'], q['ret_code'])
            line += ' | %s: c1-pred %+.8f c2-pred %+.2e code %d' % ((v,) + rec[v])
        if CASE_LEGS[name][0][3] != 'u' and name in ('h_bcbc',):
            line += ' | C_F eikonal/(QcQb) %+.8f' % (4. / 3. * c1 / (2. / 9.))
        out.append(rec)
        print(line, flush=True)
    json.dump(out, open(os.path.join(HERE, 'data', 'tree_%s.json' % name), 'w'), indent=1)


if __name__ == '__main__':
    for n in sys.argv[1:]:
        main(n)

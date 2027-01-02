"""Tasks 2 and 3: the virtual with the loops kept against the default one.

  compare.py NAME VARIANT ...    (common.py CASES, VARIANTS); data/cmp_NAME.json

Per variant: the widths of W, Z, H are 0; DP (the default mode, CTModeRun -1)
and QP (CTModeRun 4) at mu_R = sqrt(s) (the mass of a decaying state), and QP
at twice that scale. Results in units of Born alpha_s/(2 pi)."""
import json, math, os, sys
from common import olc, build, loops, points, CASES, NT, HERE
KEYS = ('born', 'finite', 'single', 'finite_norm', 'single_norm', 'double_norm', 'predicted_single_norm',
        'predicted_double_norm', 'ao2pi', 'ret_code', 'accuracy', 'mu')
WIDTHS = {23: 0., 24: 0., 25: 0.}


def evaluate(d, p, pts, mu, mode, lib=9):
    olc.set_reduction(d, [lib], {'CTModeRun': mode, 'MLStabThres': '1.0d-3'})
    out = []
    for q in pts:    # one process per energy: the filters are made at the first point
        out += [dict((k, r[k]) for k in KEYS) for r in olc.run_points(p, [q], mu=mu(q))]
    return out


def main(name, variants):
    path = os.path.join(HERE, 'data', 'cmp_%s.json' % name)
    out = json.load(open(path)) if os.path.exists(path) else dict(
        process=CASES[name][0] + ('' if ' / ' in CASES[name][0] else NT) + CASES[name][1] + ' [virt=QCD]', runs={}, loops={})
    nin = 1 if CASES[name][3] is None else 2
    scale = lambda q: math.sqrt(max(0., sum(v[0] for v in q[:nin]) ** 2 - sum(
        sum(v[i] for v in q[:nin]) ** 2 for i in (1, 2, 3))))
    for v in variants:
        d, p = build(name, v)
        olc.set_widths(d, WIDTHS)
        masses = olc.driver_masses(p)
        pts, tags = points(name, masses)
        out.update(masses=masses, tags=tags, points=pts)
        out['loops'][v] = loops(name, v)
        runs = out['runs'][v] = {}
        for label, mode, f in (('DP', -1, 1.), ('QP', 4, 1.), ('QP 2mu', 4, 2.)):
            runs[label] = evaluate(d, p, pts, lambda q: f * scale(q), mode)
            for t, r in zip(tags, runs[label]):
                print('%-12s %-7s %-7s %-10s born %.10e fin %.12f c1 %.12f pred %.12f c2 %.10f pred %.10f code %d' % (
                    name, v, label, t, r['born'], r['finite_norm'], r['single_norm'], r['predicted_single_norm'],
                    r['double_norm'], r['predicted_double_norm'], r['ret_code']), flush=True)
        json.dump(out, open(path, 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])

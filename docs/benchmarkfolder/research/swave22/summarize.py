#!/usr/bin/env python3
"""Tables of the frame and Ward checks from their result files.

    python3 -I summarize.py [DIR]      (default: data/ next to this script)

Reads DIR/frames_<case>.json and DIR/ward_<case>.json (frames.py, ward.py)
and prints, per case, the largest deviations over the stable results and
the results MadLoop reports unstable (return code >= 400).
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
FRAME_KEYS = ('d_born', 'd_finite', 'd_single', 'd_double', 'pole_vs_prediction')
MODE_NAMES = {'1': 'DP', '4': 'QP', '-1': 'default'}


def sci(x):
    return '-' if x is None else '%.1e' % x


def frames_table(paths):
    print('## Frames (largest deviation from the first frame, stable results)\n')
    print('| Case | Mode | points x frames | Born | finite | 1/eps | 1/eps^2 | poles - prediction | unstable (code) |')
    print('|---|---|---|---|---|---|---|---|---|')
    for path in paths:
        r = json.load(open(path))
        for mode in ('1', '4', '-1'):
            rows = r['modes'].get(mode)
            if not rows:
                continue
            w = r.get('worst', {}).get(mode, {})
            bad = [u for u in r.get('unstable', []) if u['mode'] == mode]
            bad_text = ', '.join('pt %d %s %d (fin %.1e)' % (u['point'], u['frame'], u['ret_code'],
                                                            u['d_finite']) for u in bad) or '0'
            print('| %s | %s | %d x %d | %s | %s | %s | %s | %s | %s |' % (
                r['case'], MODE_NAMES[mode], len(rows), len(rows[0]['frames']),
                *(sci(w.get(k)) for k in FRAME_KEYS), bad_text))
        if not r.get('finished'):
            print('| %s | (unfinished) | | | | | | | |' % r['case'])
    print()


def ward_table(paths):
    print('## Ward identity (largest value over targets and points; loop_half: smallest)\n')
    print('loop: target helicity summed on the Born side (trivial for outgoing legs); '
          'loop_h+/-: target helicity fixed on the Born side. c0, c1, c2: finite, 1/eps, '
          '1/eps^2 per Born alpha_s/2pi over max(1, |c_i|).\n')
    print('| Case | Targets | Prec. | tree sqrt(B(k)/B) | shift: Born, finite, 1/eps, 1/eps^2, pred. '
          '| loop: c0, c1, c2 | loop_h+: c0, c1, c2 | loop_h-: c0, c1, c2 '
          '| loop_noct: c0, c1, c2 | loop_half: c0, c1 | unstable |')
    print('|---|---|---|---|---|---|---|---|---|---|---|')
    for path in paths:
        r = json.load(open(path))
        w = r.get('worst', {})
        targets = ', '.join(t['label'] for t in r.get('targets', []))
        for prec in ('DP', 'QP'):
            if prec not in r['modes']:
                continue

            def g(mode, k):
                return sci(w.get('%s %s %s' % (prec, mode, k)))
            c3 = ('w_finite', 'w_single', 'w_double')
            bad = [u for u in r.get('unstable', []) if u['precision'] == prec]
            print('| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |' % (
                r['case'], targets, prec, g('tree', 'amp_ratio'),
                ', '.join(g('shift', k) for k in ('d_born', 'd_finite', 'd_single', 'd_double',
                                                  'd_prediction')),
                ', '.join(g('loop', k) for k in c3),
                ', '.join(g('loop_h+', k) for k in c3),
                ', '.join(g('loop_h-', k) for k in c3),
                ', '.join(g('loop_noct', k) for k in c3),
                ', '.join(g('loop_half', k) for k in ('w_finite', 'w_single')),
                len(bad)))
        if not r.get('finished'):
            print('| %s | (unfinished) | | | | | | | | | |' % r['case'])
    print()
    rows = [(json.load(open(p)), p) for p in paths]
    if any(r.get('groups') for r, _ in rows):
        print('## Loop group by loop group (DP, first point, counterterms dropped)\n')
        print('max_j |V\'_j| / max_j |V_j| and the number of groups with |V\'_j| > 1e-10 max |V_j|; '
              'sum: sum_j V\'_j (finite, 1/eps) per Born alpha_s/2pi.\n')
        print('| Case | Target | groups | loop (h summed): max ratio, nonzero, sum '
              '| loop_h+: max ratio, nonzero, sum |')
        print('|---|---|---|---|---|')
        for r, _ in rows:
            for label, g in (r.get('groups') or {}).items():
                def cell(k):
                    if k not in g:
                        return '-'
                    x = g[k]
                    return '%.1e, %d, %.1e / %.1e' % (x['max_over_physical'], x['nonzero'],
                                                     abs(x['sum_finite']), abs(x['sum_single']))
                print('| %s | %s | %d | %s | %s |' % (r['case'], label, g['ngroups'],
                                                    cell('loop'), cell('loop_h+')))
        print()


def main():
    d = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, 'data')
    frames = sorted(glob.glob(os.path.join(d, 'frames_*.json')))
    ward = sorted(glob.glob(os.path.join(d, 'ward_*.json')))
    if frames:
        frames_table(frames)
    if ward:
        ward_table(ward)
    revs = set()
    for path in frames + ward:
        r = json.load(open(path))
        revs.add((r.get('revision'), r.get('tirust')))
    print('revisions (repository, TIRust):', sorted(revs, key=str))


if __name__ == '__main__':
    main()

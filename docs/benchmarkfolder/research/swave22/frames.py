#!/usr/bin/env python3
"""Frame independence of the 2 -> 2 S-wave virtuals (the user's request of
2026-12-03, plan step 7; modelled on research/two_pwave/frames.py).

The virtual summed over the helicities and the bound-state polarisations is
Lorentz invariant, and so are its poles and the prediction of
ONIA_IR_POLES. At saved centre-of-mass points of a case (swave22_lib.CASES)
it is evaluated in six frames: the points themselves, a generic rotation
(Euler angles, not one of MadLoop's axis permutations), longitudinal boosts
of rapidity +1.2 and -2.0, a generic boost (velocity 0.6 along (1,2,3),
onia_loop_check.DECAY_BOOST) and that boost after the rotation. Every frame
uses the same mu_R. Printed per point and frame: the relative deviation of
the Born and of the finite part (per Born alpha_s/(2 pi)) from the first
frame, the absolute deviation of the 1/eps and 1/eps^2 coefficients (per
Born alpha_s/(2 pi), divided by max(1, |first frame|)), and the largest
deviation of the poles from ONIA_IR_POLES in that frame; in double
precision (CTModeRun 1, no stability test), quadruple precision (CTModeRun
4) and MadLoop's default (CTModeRun -1: the stability test, quadruple
precision for the points it finds unstable). The summary 'worst' takes the
frames whose result and first-frame result MadLoop reports stable (return
code below 400); the others are listed in 'unstable'.

    python3 -I frames.py CASE --work DIR --out OUT.json [--npoints 3]
                         [--qp-points 1] [--default-points 3]

DIR holds the outputs (one per case, generated once and reused).
"""
import argparse
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import swave22_lib as lib  # noqa: E402

olc = lib.olc


def rotation(alpha, beta, gamma):
    """R = Rz(alpha) Ry(beta) Rz(gamma)."""
    ca, sa, cb, sb, cg, sg = (math.cos(alpha), math.sin(alpha), math.cos(beta),
                              math.sin(beta), math.cos(gamma), math.sin(gamma))
    return [[ca * cb * cg - sa * sg, -ca * cb * sg - sa * cg, ca * sb],
            [sa * cb * cg + ca * sg, -sa * cb * sg + ca * cg, sa * sb],
            [-sb * cg, sb * sg, cb]]


def rotate(p, r):
    return [p[0]] + [sum(r[i][j] * p[j + 1] for j in range(3)) for i in range(3)]


ROT = rotation(0.7, 1.1, -0.4)
FRAMES = [
    ('identity', lambda p: list(p)),
    ('rotation', lambda p: rotate(p, ROT)),
    ('z boost y=+1.2', lambda p: olc.boost_vector(p, (0., 0., math.tanh(1.2)))),
    ('z boost y=-2.0', lambda p: olc.boost_vector(p, (0., 0., math.tanh(-2.0)))),
    ('generic boost', lambda p: olc.boost_vector(p, olc.DECAY_BOOST)),
    ('boost o rotation', lambda p: olc.boost_vector(rotate(p, ROT), olc.DECAY_BOOST)),
]
KEYS = ('d_born', 'd_finite', 'd_single', 'd_double', 'pole_vs_prediction')


def compare(ref, r):
    return dict(d_born=abs(r['born'] / ref['born'] - 1),
                d_finite=abs(r['finite_norm'] / ref['finite_norm'] - 1),
                d_single=abs(r['single_norm'] - ref['single_norm'])
                / max(1., abs(ref['single_norm'])),
                d_double=abs(r['double_norm'] - ref['double_norm'])
                / max(1., abs(ref['double_norm'])),
                pole_vs_prediction=max(abs(r['single_norm'] - r['predicted_single_norm']),
                                       abs(r['double_norm'] - r['predicted_double_norm'])))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('case', choices=sorted(lib.CASES))
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--npoints', type=int, default=3, help='points in double precision')
    ap.add_argument('--qp-points', type=int, default=1, help='points in quadruple precision')
    ap.add_argument('--default-points', type=int, default=None,
                    help="points in MadLoop's default mode (default: --npoints)")
    ap.add_argument('--timeout', type=float, default=7200)
    args = ap.parse_args(argv)
    outdir, pdir, masses = lib.prepare(args.case, args.work)
    ndef = args.npoints if args.default_points is None else args.default_points
    base, origin = lib.points(args.case, masses, max(args.npoints, args.qp_points, ndef))
    mu = lib.scale(args.case)
    result = lib.header(args.case, masses, base, origin)
    result.update(frames=[f for f, _ in FRAMES], rotation=ROT,
                  generic_boost=olc.DECAY_BOOST, modes={})

    def write():
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=1)

    try:
        for mode, npts in (('1', args.npoints), ('4', args.qp_points), ('-1', ndef)):
            lib.set_mode(outdir, mode)
            rows = result['modes'].setdefault(mode, [])
            for i, p in enumerate(base[:npts]):
                moved = [[f(v) for v in p] for _, f in FRAMES]
                t0 = time.time()
                out, _ = lib.run(pdir, moved, mu, timeout=args.timeout)
                row = dict(point=i, seconds=time.time() - t0, frames=[])
                for (name, _), r in zip(FRAMES, out):
                    d = dict(frame=name, ret_code=r['ret_code'], accuracy=r['accuracy'],
                             born=r['born'], finite_norm=r['finite_norm'],
                             single_norm=r['single_norm'], double_norm=r['double_norm'],
                             predicted_single_norm=r['predicted_single_norm'],
                             predicted_double_norm=r['predicted_double_norm'])
                    d.update(compare(out[0], r))
                    row['frames'].append(d)
                    print('%s CTModeRun %s pt %d %-17s born %.1e fin %.1e 1eps %.1e 2eps %.1e '
                          'poles-pred %.1e code %d' % (args.case, mode, i, name, d['d_born'],
                                                       d['d_finite'], d['d_single'],
                                                       d['d_double'], d['pole_vs_prediction'],
                                                       d['ret_code']), flush=True)
                rows.append(row)
                write()
    finally:
        lib.set_mode(outdir, -1)
    result['worst'], result['unstable'] = {}, []
    for m, rows in result['modes'].items():
        good = [d for row in rows for d in row['frames'][1:]
                if d['ret_code'] < 400 and row['frames'][0]['ret_code'] < 400]
        if good:
            result['worst'][m] = dict((k, max(d[k] for d in good)) for k in KEYS)
        result['unstable'].extend(dict(mode=m, point=row['point'], frame=d['frame'],
                                       ret_code=d['ret_code'], d_finite=d['d_finite'])
                                  for row in rows for d in row['frames'] if d['ret_code'] >= 400)
    result['finished'] = True
    write()
    print('%s worst deviation from the first frame (stable results): %s; unstable: %s'
          % (args.case, json.dumps(result['worst']), json.dumps(result['unstable'])), flush=True)


if __name__ == '__main__':
    main()

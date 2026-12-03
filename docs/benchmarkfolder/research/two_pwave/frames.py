#!/usr/bin/env python3
"""Frame independence of the two-P-wave virtual (plan Phase 4: rotation and
boost invariance of e+ e- > chic0(1|3P01) hc(1|1P11), after the rank fix
3e78819bf2).

The virtual summed over the polarisations is Lorentz invariant. At points in
the centre-of-mass frame it is evaluated in five frames: the points
themselves, a generic rotation (Euler angles, not one of MadLoop's axis
permutations), a boost along z (rapidity 1.2), a generic boost
(onia_loop_check.DECAY_BOOST) and that boost after the rotation. Every
frame uses the same mu. It prints, per point and frame, the relative
deviation of the Born, the finite part and the two poles (per Born alpha_s/
(2 pi)) from the first frame, in double precision (CTModeRun 1) and
quadruple precision (CTModeRun 4).

    frames.py OUTDIR OUT.json [--energy 10.58] [--npoints 4] [--qp-points 1]

OUTDIR is a standalone output of the process (TIRust, pin 6ba4b53 or later).
"""
import argparse
import json
import math
import os
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, '..', '..', '..', '..', 'tools'))
import onia_loop_check as olc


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
ZBOOST = (0., 0., math.tanh(1.2))
FRAMES = [
    ('identity', lambda p: p),
    ('rotation', lambda p: rotate(p, ROT)),
    ('z boost y=1.2', lambda p: olc.boost_vector(p, ZBOOST)),
    ('generic boost', lambda p: olc.boost_vector(p, olc.DECAY_BOOST)),
    ('boost o rotation', lambda p: olc.boost_vector(rotate(p, ROT), olc.DECAY_BOOST)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('outdir')
    ap.add_argument('out')
    ap.add_argument('--energy', type=float, default=10.58)
    ap.add_argument('--npoints', type=int, default=4)
    ap.add_argument('--qp-points', type=int, default=1)
    args = ap.parse_args()
    outdir = os.path.abspath(args.outdir)
    pdir = olc.subprocess_dir(outdir)
    olc.build_driver(pdir)
    masses = olc.driver_masses(pdir)
    points = olc.points_lib.generate_points(masses[2:], count=args.npoints, energy=args.energy,
                                            incoming_masses=tuple(masses[:2]))
    base = [p['momenta'] for p in points]
    mu = args.energy
    result = dict(energy=args.energy, mu=mu, masses=masses, frames=[f for f, _ in FRAMES],
                  rotation=ROT, z_boost=ZBOOST, generic_boost=olc.DECAY_BOOST, modes={})
    try:
        for mode, npts in (('1', args.npoints), ('4', args.qp_points)):
            olc.set_reduction(outdir, [9], {'CTModeRun': mode})
            rows = []
            for i, p in enumerate(base[:npts]):
                moved = [[f(v) for v in p] for _, f in FRAMES]
                t0 = time.time()
                out = olc.run_points(pdir, moved, mu=mu, warmup=1 if i == 0 else 0)
                dt = time.time() - t0
                ref = out[0]
                row = dict(point=i, momenta=p, seconds=dt, frames=[])
                for (name, _), r in zip(FRAMES, out):
                    d = dict(frame=name, ret_code=r['ret_code'], born=r['born'],
                             finite_norm=r['finite_norm'], single_norm=r['single_norm'],
                             double_norm=r['double_norm'],
                             d_born=abs(r['born'] / ref['born'] - 1),
                             d_finite=abs(r['finite_norm'] / ref['finite_norm'] - 1),
                             d_single=abs(r['single_norm'] - ref['single_norm'])
                             / max(1., abs(ref['single_norm'])),
                             d_double=abs(r['double_norm'] - ref['double_norm'])
                             / max(1., abs(ref['double_norm'])),
                             pole_vs_prediction=max(
                                 abs(r['single_norm'] - r['predicted_single_norm']),
                                 abs(r['double_norm'] - r['predicted_double_norm'])))
                    row['frames'].append(d)
                    print('CTModeRun %s pt %d %-17s born %.1e fin %.1e 1eps %.1e 2eps %.1e '
                          'poles-pred %.1e code %d' % (mode, i, name, d['d_born'], d['d_finite'],
                                                       d['d_single'], d['d_double'],
                                                       d['pole_vs_prediction'], d['ret_code']),
                          flush=True)
                rows.append(row)
                result['modes'][mode] = rows
                with open(args.out, 'w') as f:
                    json.dump(result, f, indent=1)
    finally:
        olc.set_reduction(outdir, [9], {'CTModeRun': '-1'})
    worst = dict((m, max(max(d[k] for k in ('d_born', 'd_finite', 'd_single', 'd_double'))
                         for row in rows for d in row['frames']))
                 for m, rows in result['modes'].items())
    result['worst'] = worst
    with open(args.out, 'w') as f:
        json.dump(result, f, indent=1)
    print('worst relative deviation from the first frame:', worst)


if __name__ == '__main__':
    main()

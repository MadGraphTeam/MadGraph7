"""Task 3, further checks of the loops kept.

  extras.py width  NAME VARIANT ...   the poles with the physical W and Z widths, at
                                      energies below, at and above the W mass (QP)
  extras.py frame  NAME VARIANT ...   the same points boosted: the HELAS gluon
                                      polarisations change by a multiple of the gluon
                                      momentum, so this is a Ward identity of the virtual
  extras.py libs   NAME VARIANT ...   other reductions: 9 TIRust, 1 CutTools, 3 IREGI
data/extras_MODE_NAME.json"""
import json, math, os, sys
from common import olc, build, points, CASES, HERE
from compare import evaluate, WIDTHS
PHYSW = {23: 2.441404, 24: 2.0476, 25: 6.38233934e-03}


def inv(q, nin):
    return math.sqrt(max(0., sum(v[0] for v in q[:nin]) ** 2 - sum(sum(v[i] for v in q[:nin]) ** 2 for i in (1, 2, 3))))


def show(name, v, label, r):
    print('%-10s %-7s %-22s born %.10e fin %.12f c1-pred %+.3e c2-pred %+.3e code %d' % (
        name, v, label, r['born'], r['finite_norm'], r['single_norm'] - r['predicted_single_norm'],
        r['double_norm'] - r['predicted_double_norm'], r['ret_code']), flush=True)


def main(mode, name, variants):
    out = []
    nin = 1 if CASES[name][3] is None else 2
    for v in variants:
        d, p = build(name, v)
        olc.set_widths(d, WIDTHS)
        masses = olc.driver_masses(p)
        if mode == 'width':
            en = ((80.42,) if name == 'wpsi_cs' else (20., 78., 80.42, 83., 150.)) if nin == 2 else (0.,)
            for w, tag in ((WIDTHS, 'width 0'), (PHYSW, 'width')):
                olc.set_widths(d, w)
                for e in en:
                    if nin == 2:
                        CASES[name] = CASES[name][:3] + ((e,),)
                    pts, _ = points(name, masses)
                    for i, r in enumerate(evaluate(d, p, pts, lambda q: inv(q, nin), 4)):
                        out.append(dict(r, variant=v, widths=tag, energy=e, point=i))
                        show(name, v, '%s %g GeV %d' % (tag, e, i), r)
            olc.set_widths(d, WIDTHS)
        elif mode == 'frame':
            pts, tags = points(name, masses)
            for label, qs in (('cms', pts), ('boosted', [[olc.boost_vector(k, olc.DECAY_BOOST) for k in q] for q in pts])):
                for t, r in zip(tags, evaluate(d, p, qs, lambda q: inv(q, nin), 4)):
                    out.append(dict(r, variant=v, frame=label, tag=t))
                    show(name, v, label + ' ' + t, r)
        elif mode == 'libs':
            pts, tags = points(name, masses)
            for lib in (9, 1, 3):
                for m, prec in ((-1, 'DP'), (4, 'QP')):
                    if lib == 3 and m == 4:
                        continue
                    try:
                        for t, r in zip(tags, evaluate(d, p, pts, lambda q: inv(q, nin), m, lib)):
                            out.append(dict(r, variant=v, lib=lib, precision=prec, tag=t))
                            show(name, v, 'lib %d %s %s' % (lib, prec, t), r)
                    except Exception as e:
                        print('lib', lib, prec, 'FAILED', repr(e)[:200], flush=True)
        json.dump(out, open(os.path.join(HERE, 'data', 'extras_%s_%s_%s.json' % (mode, name, '_'.join(variants))), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])

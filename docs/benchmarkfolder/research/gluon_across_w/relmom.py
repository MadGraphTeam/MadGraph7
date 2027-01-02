"""Task 3: an independent reduction of the kept loops. At the threshold (both
constituents at P/2-like momenta) CutTools and IREGI fail, for the default loops
too (docs/onia_loop.md). With a relative momentum of the constituents the
kinematics is regular: TIRust (9) against CutTools (1) and IREGI (3).
  relmom.py NAME VARIANT ...    data/relmom_NAME.json"""
import json, os, sys
from common import olc, build, points, HERE
from compare import WIDTHS
from extras import inv, CASES
name, out = sys.argv[1], []
nin = 1 if CASES[name][3] is None else 2
for v in sys.argv[2:]:
    d, p = build(name, v)
    olc.set_widths(d, WIDTHS)
    pts, tags = points(name, olc.driver_masses(p))
    for lib, mode in ((9, 4), (1, 4), (1, -1), (3, -1)):
        olc.set_reduction(d, [lib], {'CTModeRun': mode, 'MLStabThres': '1.0d-3'})
        for q, t in zip(pts, tags):
            r = olc.run_points(p, [q], mu=inv(q, nin), relmom=(0.31, 0.43, -0.37))[0]
            out.append(dict(variant=v, lib=lib, mode=mode, tag=t, born=r['born'], finite_norm=r['finite_norm'],
                            single_norm=r['single_norm'], double_norm=r['double_norm'], ret_code=r['ret_code']))
            print('%s %-5s lib %d mode %2d %-9s born %.10e fin %.12f c1 %.12f c2 %.10f code %d' % (
                name, v, lib, mode, t, r['born'], r['finite_norm'], r['single_norm'], r['double_norm'], r['ret_code']), flush=True)
json.dump(out, open(os.path.join(HERE, 'data', 'relmom_%s.json' % name), 'w'), indent=1)

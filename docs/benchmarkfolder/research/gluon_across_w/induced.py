"""Task 1, the loop-induced corner: u d~ > B*c+(1|3S18) has no tree amplitude by colour,
and its one-loop amplitude is only the gluon across the W. data/induced.json"""
import json, os, sys
from common import olc, build, points, loops, HERE
from compare import WIDTHS
out = {}
for name in ('3s18_ind', '3s18_ind_dec'):
    for v in ('def', 'keep', 'keepF'):
        k = '%s %s' % (name, v)
        try:
            d, p = build(name, v)
            olc.set_widths(d, WIDTHS)
            m = olc.driver_masses(p)
            pts, tags = points(name, m, 1)
            for mode in (-1, 4):
                olc.set_reduction(d, [9], {'CTModeRun': mode, 'MLStabThres': '1.0d-3'})
                r = olc.run_points(p, pts, mu=m[-1] if name == '3s18_ind' else m[0])[0]
                out['%s mode %d' % (k, mode)] = dict(loops=loops(name, v)[0], **dict((x, r[x]) for x in ('born', 'finite', 'single', 'double', 'ret_code')))
                print(k, mode, out['%s mode %d' % (k, mode)], flush=True)
        except Exception as e:
            out[k] = repr(e)[:300]
            print(k, out[k], flush=True)
json.dump(out, open(os.path.join(HERE, 'data', 'induced.json'), 'w'), indent=1)

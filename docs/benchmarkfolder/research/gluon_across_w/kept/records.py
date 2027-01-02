"""part1.py NAME: the plain worktree against the record of the variant 'keep' of the study."""
import json, sys
from gk import *
name = sys.argv[1]
d, p = build(name, 'new')
print(name, open(d + '/BUILT').read().strip(), said(name, 'new'), flush=True)
olc.set_widths(d, WIDTHS)
nin = olc.driver_nincoming(p)
out = dict(process=CASES[name][0], said=said(name, 'new'), masses=olc.driver_masses(p), runs=[])
if CASES[name][2] == 'recheck':
    rec = json.load(open(STUDY + '/recheck/results.json'))['F_points']
    pts, tags = [r['q'] for r in rec], ['rest %d' % i for i in range(len(rec))]
    ref = {'DP': [r['kept_DP'] for r in rec], 'QP': [r['kept'] for r in rec]}
    deflt = {'DP': [r['default_DP'] for r in rec], 'QP': [r['default'] for r in rec]}
else:
    rec = json.load(open('%s/data/cmp_%s.json' % (STUDY, CASES[name][2])))
    pts, tags = rec['points'], rec['tags']
    k = 'keep' if 'keep' in rec['runs'] else 'keepfix'
    ref, deflt, out['reference'] = rec['runs'][k], rec['runs']['def'], k
    assert max(abs(a - b) for a, b in zip(rec['masses'], out['masses'])) < 1e-9, (rec['masses'], out['masses'])
for label, mode in (('DP', -1), ('QP', 4)):
    for t, q, a, b, r in zip(tags, pts, ref[label], deflt[label], evaluate(d, p, pts, nin, mode)):
        rel = lambda k: (r[k] - a[k]) / max(1e-300, abs(a[k]))
        print(line(name, 'new', label, t, r), '| study code %d; new-study: born %+.1e (rel) fin %+.1e c1 %+.1e c2 %+.1e | study def: fin %.6f c1-pred %+.2e' % (
            a['ret_code'], rel('born'), r['finite_norm'] - a['finite_norm'], r['single_norm'] - a['single_norm'],
            r['double_norm'] - a['double_norm'], b['finite_norm'], b['single_norm'] - b['predicted_single_norm']), flush=True)
        out['runs'].append(dict(mode=label, tag=t, q=q, new=r, study_keep=a, study_def=b))
json.dump(out, open('%s/data/part1_%s.json' % (HERE, name), 'w'), indent=1)
print('DONE', name, flush=True)

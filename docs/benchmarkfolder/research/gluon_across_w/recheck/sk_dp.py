"""sk_dp.py CASE VARIANT: the points of res/CASE_VARIANT.json in the default (double precision) mode."""
import json, math, os, sys
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 5)); sys.path.insert(0, REPO + '/tools')
import onia_loop_check as olc
S = os.environ['SK_OUT']; case, v = sys.argv[1:3]
f = '%s/res/%s_%s.json' % (S, case, v); out = json.load(open(f))
d = '%s/out/%s_%s' % (S, case, v); p = olc.subprocess_dir(d)
extra = []
if case == 'C':
    u = json.load(open(os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'), 'data/unstable_point_wpsi_cs.json')))
    q = u.get('momenta') or u.get('q') or u['point']
    extra = [dict(tag='study 80.42 unstable', q=q)]
olc.set_reduction(d, [9], {'CTModeRun': -1, 'MLStabThres': '1.0d-3'})
nin = 1 if case in 'DEF' else 2
for x in out['res'] + extra:
    tot = [sum(a[i] for a in x['q'][:nin]) for i in range(4)]
    r = olc.run_points(p, [x['q']], mu=math.sqrt(tot[0] ** 2 - sum(t * t for t in tot[1:])))[0]
    x['DP'] = r
    print(case, v, 'DP %-22s fin %.9f c1-pred %+.3e c2-pred %+.1e code %d acc %.1e | QP fin %s code %s' % (x['tag'], r['finite_norm'], r['single_norm'] - r['predicted_single_norm'],
          r['double_norm'] - r['predicted_double_norm'], r['ret_code'], r['accuracy'], x.get('finite_norm'), x.get('ret_code')), flush=True)
json.dump(dict(out, res=out['res'] + extra), open(f.replace('.json', '_DP.json'), 'w'), indent=1)

"""More points of the built F outputs, kept against default."""
import json, os, sys
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 5)); sys.path.insert(0, REPO + '/tools')
import onia_loop_check as olc
S = os.environ['SK_OUT']
pts, out = None, {}
for v in ('Udef', 'Ukeep'):
    d = S + '/out/F_' + v; p = olc.subprocess_dir(d); m = olc.driver_masses(p)
    pts = olc.decay_points(m[1:], m[0], count=3, seed=4711) + olc.decay_points(m[1:], m[0], count=7, seed=99)
    for mode in (4, -1):
        olc.set_reduction(d, [9], {'CTModeRun': mode, 'MLStabThres': '1.0d-3'})
        out[v, mode] = [olc.run_points(p, [q], mu=m[0])[0] for q in pts]
inv = lambda a, b: (a[0] + b[0]) ** 2 - sum((a[i] + b[i]) ** 2 for i in (1, 2, 3))
rec = []
for i, q in enumerate(pts):
    a, b, c, e = out['Udef', 4][i], out['Ukeep', 4][i], out['Ukeep', -1][i], out['Udef', -1][i]
    rec.append(dict(q=q, default=a, kept=b, kept_DP=c, default_DP=e))
    print('%d m(ud) %.4f fin def %.9f keep %.9f diff %+.9f | c1-pred def %+.3e keep %+.3e | codes QP %d %d DP %d %d  DP-QP keep %.1e' % (i, inv(q[2], q[3]) ** .5,
          a['finite_norm'], b['finite_norm'], b['finite_norm'] - a['finite_norm'], a['single_norm'] - a['predicted_single_norm'], b['single_norm'] - b['predicted_single_norm'],
          a['ret_code'], b['ret_code'], e['ret_code'], c['ret_code'], c['finite_norm'] - b['finite_norm']), flush=True)
json.dump(rec, open(S + '/res/F_points.json', 'w'), indent=1)

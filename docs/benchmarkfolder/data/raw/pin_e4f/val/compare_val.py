#!/usr/bin/env python3
"""Compare validate.json, pwave/validate_pwave21.json and reducers.json of data/raw (TIRust e4f03f1, run_val.sh) with
the 6ba4b53 records they replaced, read from git at e88930756f
(git show e88930756f:docs/benchmarkfolder/data/raw/<file>): per case the largest relative change of Born and finite
part and absolute change of c1, c2, the same in units of the accuracy estimate (the larger of the two), the codes, and
the deviation from the reference.   compare_val.py > compare_val.txt"""
import json, os, subprocess
R = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # data/raw
old_record = lambda f: json.loads(subprocess.run(['git', 'show', 'e88930756f:docs/benchmarkfolder/data/raw/' + f], cwd=R,
                                                 capture_output=True, text=True, check=True).stdout)
rel = lambda a, b: abs(a - b) / max(abs(a), abs(b)) if a != b else 0.
f2 = lambda x: '-' if x is None else '%.1e' % x
for f in ('validate.json', 'pwave/validate_pwave21.json', 'reducers.json'):
    N = json.load(open(os.path.join(R, f))); O = {c['name']: c for c in old_record(f)}
    print('== %s: %d cases' % (os.path.basename(f), len(N)))
    for c in N:
        o = O[c['name']]
        same = c['momenta'] == o['momenta'] and c['process'] == o['process']
        for lib, v in c['libs'].items():
            w = o['libs'].get(lib)
            if w is None or 'points' not in v or 'points' not in w:
                print('%-11s lib %s: status %s (record %s)' % (c['name'], lib, v['status'], w and w['status'])); continue
            db = df = dp = ratio = 0.; changed = []
            for i, (p, q) in enumerate(zip(v['points'], w['points'])):
                if p['ret_code'] != q['ret_code']: changed.append((i, q['ret_code'], p['ret_code']))
                if p['ret_code'] >= 400 or q['ret_code'] >= 400: continue
                db = max(db, rel(p['born'], q['born'])); d = rel(p['finite_norm'], q['finite_norm']); df = max(df, d)
                dp = max([dp] + [abs(p[k] - q[k]) for k in ('single_norm', 'double_norm')])
                a = max(p['accuracy'], q['accuracy']); ratio = max(ratio, d / a if a > 0 else 0.)
            print('%-11s lib %s %s %3d/%-3d stable (record %s)  born %s fin %s (x%.2f of est.) poles %s | ref dev %s (record %s) pole dev %s%s%s'
                  % (c['name'], lib, v['status'], v['stable_points'], len(v['points']), w['stable_points'], f2(db), f2(df), ratio, f2(dp),
                     f2(v.get('max_deviation')), f2(w.get('max_deviation')), f2(v.get('max_pole_deviation')),
                     '' if same else '  MOMENTA DIFFER', '  codes %s' % changed[:4] if changed else ''))

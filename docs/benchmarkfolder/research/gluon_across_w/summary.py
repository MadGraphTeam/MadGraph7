"""data/*.json -> summary.json and the tables of README.md (printed)."""
import glob, json, os
HERE = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(HERE, 'data')
load = lambda n: json.load(open(os.path.join(D, n)))
out = dict(units='Born alpha_s/(2 pi)', classes={}, survey={})
for g in ('stock', 'vcb', 'vcbind', 'bench', 'lepton', 'induced'):
    p = os.path.join(D, 'survey_%s.json' % g)
    if not os.path.exists(p):
        continue
    s = out['survey'][g] = {}
    for k, r in load('survey_%s.json' % g).items():
        a = r['amplitudes']
        s[k] = dict(warning=r['warned'], born=sum(x['born'] for x in a), loops=sum(x['default'] for x in a),
                    dropped=sum(x['dropped_total'] for x in a),
                    dropped_cross=sum(n for x in a for t, n in x['dropped'].items() if t.startswith('cross')),
                    error=r.get('error'))
for path in sorted(glob.glob(os.path.join(D, 'cmp_*.json'))):
    r = json.load(open(path))
    name = os.path.basename(path)[4:-5]
    runs = r['runs']
    base = 'def' if 'def' in runs else None
    c = out['classes'][name] = dict(process=r['process'], tags=r['tags'], loops=dict((v, l[0]) for v, l in r['loops'].items()), runs={})
    print('\n%s: %s' % (name, r['process']))
    for v, l in c['loops'].items():
        print('   %-8s %s' % (v, l))
    for v, x in runs.items():
        q, d = x.get('QP'), x.get('DP')
        if not q:
            continue
        e = c['runs'][v] = dict(born=[a['born'] for a in q], finite=[a['finite_norm'] for a in q],
                                single=[a['single_norm'] for a in q], single_minus_predicted=[a['single_norm'] - a['predicted_single_norm'] for a in q],
                                double_minus_predicted=[a['double_norm'] - a['predicted_double_norm'] for a in q],
                                finite_DP_minus_QP=[a['finite_norm'] - b['finite_norm'] for a, b in zip(d, q)],
                                codes_DP=[a['ret_code'] for a in d], codes_QP=[a['ret_code'] for a in q])
        if v != base and base:
            b, b2, q2 = runs[base]['QP'], runs[base].get('QP 2mu'), x.get('QP 2mu')
            e['finite_minus_default'] = [a['finite_norm'] - z['finite_norm'] for a, z in zip(q, b)]
            e['single_minus_default'] = [a['single_norm'] - z['single_norm'] for a, z in zip(q, b)]
            if b2 and q2:
                e['finite_minus_default_at_2mu'] = [a['finite_norm'] - z['finite_norm'] for a, z in zip(q2, b2)]
        for i, t in enumerate(r['tags']):
            print('   %-8s %-10s born %.3e fin %13.6f  c1-pred %+.3e  c2-pred %+.1e  DP-QP %+.1e codes %d %d%s' % (
                v, t, e['born'][i], e['finite'][i], e['single_minus_predicted'][i], e['double_minus_predicted'][i],
                e['finite_DP_minus_QP'][i], e['codes_DP'][i], e['codes_QP'][i],
                '  | fin-def %+.6f c1-def %+.3e (2mu: %s)' % (e['finite_minus_default'][i], e['single_minus_default'][i],
                    '%+.6f' % e['finite_minus_default_at_2mu'][i] if 'finite_minus_default_at_2mu' in e else '-') if 'finite_minus_default' in e else ''))
    fe = [v for v in runs if v.endswith('F')]
    un = [v for v in ('keepfix', 'keep') if v in runs]
    if fe and un:
        m = max(abs(a['finite_norm'] - b['finite_norm']) for a, b in zip(runs[fe[0]]['QP'], runs[un[0]]['QP']))
        c['feynman_minus_unitary_max'] = m
        print('   Feynman - unitary (%s, %s), largest: %.1e' % (fe[0], un[0], m))
for n in ('heavyw', 'induced', 'relmom_3s11_prod', 'extras_frame_3s11_prod', 'extras_width_3p11_prod', 'extras_width_tch_bc_keepC',
          'extras_width_tch_bc_keep', 'extras_width_wpsi_cs_keep_keepC'):
    p = os.path.join(D, n + '.json')
    if os.path.exists(p):
        r = load(n + '.json')
        out[n] = r if n in ('heavyw', 'induced') else [dict((k, x[k]) for k in x if k not in ('finite', 'single', 'accuracy', 'ao2pi', 'mu')) for x in r]
json.dump(out, open(os.path.join(HERE, 'summary.json'), 'w'), indent=1)

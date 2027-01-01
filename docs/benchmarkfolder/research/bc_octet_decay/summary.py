"""data/*.json -> data/summary.json and the tables of README.md (printed)."""
import glob, json, os
D = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
J = lambda p: json.load(open(p))
rel = lambda r: abs(r['single_norm'] / r['predicted_single_norm'] - 1)
rel2 = lambda r: abs(r['double_norm'] / r['predicted_double_norm'] - 1)
S = dict(poles={}, reverse={}, keepw={}, equal={})
for p in sorted(glob.glob(D + '/poles_*.json')):
    d, n = J(p), os.path.basename(p)[6:-5]
    m = d['modes']
    dp = m['default'] + m['DP1'] + m['DP2']
    links = {}
    for r in d['controls']['as template']:
        for k in r['links']:
            links.setdefault(k['label'] + '/' + k['kind'], []).append(k['contr'])
    s = S['poles'][n] = dict(process=d['process'], computed=[r['single_norm'] for r in m['QP']], predicted=[r['predicted_single_norm'] for r in m['QP']],
        max_rel_dp=max(map(rel, dp)), max_rel_qp=max(map(rel, m['QP'])), max_rel2_dp=max(map(rel2, dp)), max_rel2_qp=max(map(rel2, m['QP'])),
        codes=sorted(set(r['ret_code'] for v in m.values() for r in v)),
        t_term=[sum(k['contr'] for k in r['links'] if k['kind'] == 'T') for r in d['controls']['as template']],
        control_shift={c: [r['predicted_single_norm'] - r['single_norm'] for r in v] for c, v in d['controls'].items()})
    print('%-13s c1 %s pred %s | DP %.1e QP %.1e | c2 DP %.1e QP %.1e | T %s | noR %s | %s' % (n, ['%.10f' % x for x in s['computed'][:2]], ['%.10f' % x for x in s['predicted'][:2]], s['max_rel_dp'], s['max_rel_qp'],
          s['max_rel2_dp'], s['max_rel2_qp'], ['%+.4f' % x for x in s['t_term'][:2]], ['%+.4f' % x for x in s['control_shift']['R not exchanged'][:2]], s['codes']))
for p in sorted(glob.glob(D + '/reverse_*.json')):
    d, n = J(p), os.path.basename(p)[8:-5]
    e = d['normalisation']['expected_born_ratio']
    q = lambda k: max(abs(r['decay'][k] / r['production'][k] - 1) for r in d['rows'])
    s = S['reverse'][n] = dict(npoints=len(d['rows']), born_ratio=e, max_rel_born=max(abs(r['born_ratio'] / e - 1) for r in d['rows']),
        max_rel_finite=q('finite_norm'), max_rel_single=q('single_norm'), max_rel_double=q('double_norm'), max_rel_predicted=q('predicted_single_norm'),
        codes=sorted(set(x['ret_code'] for r in d['rows'] for x in (r['decay'], r['production']))),
        finite={'%g/%g' % (r['m_c'], r['m_b']): r['decay']['finite_norm'] for r in d['rows'] if r['mode'] == 'QP' and r['tag'] == 'rest z'},
        single={'%g/%g' % (r['m_c'], r['m_b']): r['decay']['single_norm'] for r in d['rows'] if r['mode'] == 'QP' and r['tag'] == 'rest z'})
    print(n, s)
for p in sorted(glob.glob(D + '/keepw_*.json')):
    d, n = J(p), os.path.basename(p)[6:-5]
    s = S['keepw'][n] = {}
    for k, v in d['runs'].items():
        s[k] = dict(diff=[r['single_norm'] - r['predicted_single_norm'] for r in v], finite=[r['finite_norm'] for r in v],
                    delta_links=[sum(x['contr'] for x in r['links'] if x['kind'] == 'Delta') for r in v], computed=[r['single_norm'] for r in v], predicted=[r['predicted_single_norm'] for r in v])
        # what is left once the Delta links are taken out of the prediction
        s[k]['max_diff_without_delta'] = max(abs(a + b) for a, b in zip(s[k]['diff'], s[k]['delta_links']))
        s[k]['max_diff'] = max(map(abs, s[k]['diff']))
        print('%-13s %-22s max|c1-pred| %.1e, without the Delta links %.1e, fin %s' % (n, k, s[k]['max_diff'], s[k]['max_diff_without_delta'], ['%.9f' % x for x in s[k]['finite'][:2]]))
for p in sorted(glob.glob(D + '/equal_*.json')):
    d, n = J(p), os.path.basename(p)[6:-5]
    S['equal'][n] = {c: max(map(rel, v)) for c, v in d['controls'].items()}
    print(n, S['equal'][n])
json.dump(S, open(D + '/summary.json', 'w'), indent=1)

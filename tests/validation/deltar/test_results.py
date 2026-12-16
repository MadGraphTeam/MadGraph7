"""Algebraic checks on the published tables, independent of statistical noise."""
from collections import defaultdict
import csv
import math
from pathlib import Path


DATA = Path(__file__).resolve().parents[3] / 'dev/notes/amcatnlo_deltar/data'


def records(table):
    with (DATA / table).open(newline='') as stream:
        yield from csv.DictReader(stream)


def test_unweighted_rates_and_inclusive_bins():
    rates = {}
    for row in records('samples.csv'):
        key = row['process'], row['run']
        assert key not in rates
        n = int(row['n'])
        fraction = (int(row['negS']) + int(row['negH'])) / n
        assert fraction == float(row['fraction'])
        assert int(row['failed']) == int(row['flagged']) == 0
        rates[key] = float(row['shower_pb'])
        # The normalization J in the text integration log is rounded.
        assert math.isclose(rates[key], float(row['J']) * (1 - 2*fraction), rel_tol=1e-6)

    bins = defaultdict(list)
    for row in records('bins.csv'):
        key = row['process'], row['run']
        if key in rates:
            bins[key, row['observable']].append(float(row['pb']))
    assert {key for key, _ in bins} == rates.keys()
    for (key, observable), values in bins.items():
        assert math.isclose(math.fsum(values), rates[key], rel_tol=1e-10), (key, observable)


def test_independent_variations():
    bins = defaultdict(dict)
    for row in records('bins.csv'):
        key = row['process'], row['observable'], row['low']
        assert row['run'] not in bins[key]
        bins[key][row['run']] = float(row['pb'])

    ceiling = defaultdict(list)
    for (process, observable, low), b in bins.items():
        if 'closure' not in b:
            continue
        ref, transfer, cap = b['closure'], b['delta_transfer'], b['delta_ceiling']
        expected = {'pred_half': ref + transfer/2, 'pred_full': ref + transfer,
                    'pred_caponly': ref + cap, 'pred_ceiling': ref + transfer + cap,
                    'delta_both': transfer + cap}
        for name, value in expected.items():
            assert math.isclose(b[name], value, rel_tol=1e-10, abs_tol=1e-10), (
                process, observable, low, name)
        ceiling[process, observable].append(cap)
    # A ceiling can move events between bins, but the inclusive weight
    # must agree exactly for the two showers of each diagnostic event.
    assert ceiling
    for key, values in ceiling.items():
        assert abs(math.fsum(values)) < 1e-10, key


def keyed(name, *fields):
    by_key = {}
    for row in records(name + '.csv'):
        key = tuple(row[f] for f in fields)
        assert key not in by_key, (name, key)
        by_key[key] = row
    assert by_key
    return by_key


def test_generated_studies():
    for study in ('guarded', 'combined', 'confirmation', 'jet_confirmation', 'copies'):
        samples = keyed(study + '_samples', 'process', 'run')
        for key, row in samples.items():
            fraction = (int(row['negS']) + int(row['negH'])) / int(row['n'])
            assert float(row['fraction']) == fraction
            assert int(row['negV']) <= min(int(row['negS']), int(row['V']))
            assert int(row['failed']) == int(row['flagged']) == 0
            assert math.isclose(float(row['shower_pb']), float(row['J'])*(1-2*fraction),
                                rel_tol=1e-6), key
        if study in ('copies', 'combined'):
            for step in records(study + '_steps.csv'):
                before, after = (float(samples[step['process'], step[k]]['fraction'])
                                 for k in ('reference', 'run'))
                assert math.isclose(float(step['drop']), before - after, abs_tol=1e-14)
                assert math.isclose(float(step['saving']), 1-((1-2*before)/(1-2*after))**2,
                                    abs_tol=1e-14)


def test_mechanisms_partition_the_negatives():
    sample = keyed('guarded_samples', 'process', 'run')
    origin = keyed('guarded_origins', 'process', 'run')
    comp = keyed('guarded_composition', 'process', 'run')
    assert sample.keys() == origin.keys() == comp.keys()
    assert len(comp) == 16
    for key, row in comp.items():
        h, s = (sum(int(v) for k, v in row.items() if k.startswith(prefix))
                for prefix in ('h_', 's_'))
        v = int(row['negV'])
        assert h == int(origin[key]['negH']) == int(sample[key]['negH'])
        assert v == int(origin[key]['negV']) == int(sample[key]['negV'])
        assert s == int(origin[key]['negOrdinaryS'])
        assert s + v == int(sample[key]['negS'])
        assert h + s + v == int(row['neg']) == int(origin[key]['neg'])
        assert int(row['n']) == int(sample[key]['n'])
        if key[0] != 'jet':
            assert int(row['h_jet_cut']) == 0
            near = int(origin[key]['all_h_near_beam'])
            negative_near = int(origin[key]['h_near_beam'])
            assert 0 <= negative_near <= near
            assert 0 <= h-negative_near <= int(origin[key]['H'])-near
        else:
            assert origin[key]['all_h_near_beam'] == origin[key]['h_near_beam'] == ''
    for cut in records('guarded_migration.csv'):
        if cut['group'] == 'H':
            assert int(cut['neg_no_real']) == int(comp['jet', cut['run']]['h_jet_cut'])
        else:
            assert 0 <= int(cut['neg_pivotal']) <= int(cut['neg_failed_jet']) <= int(cut['neg'])


def test_jet_confirmation_at_actual_and_infinite_bound():
    samples = keyed('jet_confirmation_samples', 'run')
    comp = keyed('jet_confirmation_composition', 'run')
    cut = keyed('jet_confirmation_migration', 'run', 'group')
    trial = keyed('jet_confirmation_proposals', 'run', 'bound')
    assert len(comp) == len(samples) == 2
    for (name,), r in samples.items():
        c = comp[name,]
        for key, count in [('h_', 'negH'), ('s_', 'negS')]:
            assert sum(int(x) for k, x in c.items() if k.startswith(key)) == int(r[count])
        assert int(c['negV']) == 0
        assert int(c['h_jet_cut']) == int(cut[name, 'H']['neg_no_real'])
        assert 0 <= int(cut[name, 'S']['neg_pivotal']) <= int(r['negS'])
        actual = trial[name, '1']
        for bound in ('1', 'ideal'):
            a = trial[name, bound]
            assert int(a['attempts']) == int(r['attempts'])
            assert int(a['overshoots']) == int(r['over_novi'])
            assert float(a['observed']) == float(r['fraction'])
            parts = ('cut_H', 'other_H', 'cut_pivotal_S', 'other_S', 'V')
            assert math.isclose(sum(float(a[k]) for k in parts), float(a['neg']))
            assert math.isclose(float(a['neg']) - float(actual['neg']), float(a['shift']),
                                abs_tol=1.e-14)
            if name == 'repdirect':
                assert float(a['neg']) == float(a['projected'])


def test_pre_and_post_transfer_shares():
    for row in records('guarded_hard_shares.csv'):
        assert (row['moved'] == '') == (row['measure'] == 'after')
        assert math.isclose(sum(float(row[k] or 0) for k in
                            ('unallocated', 'unmarked_only', 'both', 'damping_only', 'moved')),
                            1, abs_tol=1e-11)
    estimates = keyed('guarded_fractions', 'process', 'profile')
    for row in records('guarded_sign_budget.csv'):
        loss = sum(float(row[k]) for k in ('virtual', 'unsupported', 'no_opposite',
                   'above_start', 'capacity', 'unmarked', 'damping', 'retry'))
        assert math.isclose(loss, float(row['retained']), abs_tol=1e-10)
        assert math.isclose(loss + float(row['moved']), int(row['n']), abs_tol=1e-10)
        if row['group'] == 'all':
            profile = {'guardinspect': '0', 'symminspect': '1'}[row['run']]
            expected = estimates[row['process'], profile]
            assert math.isclose(loss / float(row['total_abs']), float(expected['after']))
            assert math.isclose(float(row['drop']), float(expected['drop']))


def test_signed_bins_close_and_reproduce_legacy_replicas():
    samples = keyed('guarded_samples', 'process', 'run')
    totals = defaultdict(list)
    for row in records('guarded_bins.csv'):
        control, direct = {'0': ('guardinspect', 'guarded'), '1': ('symminspect', 'symmetric')}[row['profile']]
        # Large bins sum O(1e5) weights in a different order for each column.
        assert math.isclose(float(row['predicted_pb']),
                            float(row['baseline_pb']) + float(row['change_pb']),
                            rel_tol=1.e-11, abs_tol=1.e-10)
        for run, field in [(control, 'baseline_pb'), (direct, 'direct_pb')]:
            totals[row['process'], run, row['observable']].append(float(row[field]))
    assert {k[:2] for k in totals} == samples.keys()
    for (proc, run, obs), values in totals.items():
        assert math.isclose(math.fsum(values), float(samples[proc, run]['shower_pb']),
                            rel_tol=1e-10), (proc, run, obs)

    previous = keyed('ksafeaudit_replicas', 'process', 'observable', 'low')
    for row in records('profile_bins.csv'):
        if row['profile'] != 'legacy':
            continue
        ref = previous.pop((row['process'], row['observable'], row['low']))
        for a, b in [('pb', 'pb'), ('error_pb', 'error_pb'), ('change_pb', 'transfer_pb'),
                     ('change_error', 'transfer_err'), ('percent', 'percent'), ('error_percent', 'error_percent')]:
            assert math.isclose(float(row[a]), float(ref[b]), abs_tol=1e-10), (row, a)
    assert not previous


def test_same_trial_copy_estimates():
    samples = keyed('copies_samples', 'process', 'run')
    by_scope = keyed('copies_paired', 'process', 'run', 'scope')
    for (p, run, scope), row in by_scope.items():
        ref = samples[p, run]
        count = int(ref['n']) - (int(ref['V']) if scope == 'ordinary' else 0)
        assert int(row['n_blocks']) == count
        before, after = float(row['before']), float(row['after'])
        gain = float(row['abs_removed'])
        assert math.isclose(float(row['drop']), before-after, abs_tol=1e-12)
        assert math.isclose(float(row['negS_after'])+float(row['negH_after']), after)
        assert math.isclose(before, (after+gain/2)/(1+gain), abs_tol=1e-12)
        assert float(row['folded_without_labels']) <= after <= before


def test_post_shower_selections():
    selected = keyed('selected_signs', 'process', 'run', 'prediction', 'region')
    origins, composition = {}, {}
    cut_counts = {r['run']: int(r['any_failed_jet'])
                  for group in ('guarded', 'combined')
                  for r in records(group + '_migration.csv') if r['group'] == 'H'}
    for group in ('guarded', 'combined', 'undamped'):
        origins.update(keyed(group + '_origins', 'process', 'run'))
        composition.update(keyed(group + '_composition', 'process', 'run'))
    counts = ('totalH', 'totalOrdinaryS', 'totalV')
    for (proc, run, forecast, region), row in selected.items():
        n = int(row['n'])
        w = float(row['selected'])
        neg = float(row['neg'])
        assert math.isclose(sum(float(row[k]) for k in counts), w)
        for total, negative in zip(counts, ('negH', 'negOrdinaryS', 'negV'), strict=True):
            assert 0 <= float(row[negative]) <= float(row[total]) + 1e-10
        assert float(row['cutH']) <= float(row['totalCutH']) + 1e-10
        remaining_h = float(row['totalH']) - float(row['totalCutH'])
        assert 0 <= float(row['negH']) - float(row['cutH']) <= remaining_h + 1e-10
        assert math.isclose(sum(float(row[k]) for k in ('negH', 'negOrdinaryS', 'negV')), neg)
        assert 0 <= float(row['cutH']) <= float(row['negH']) + 1e-10
        assert 0 <= float(row['pivotalS']) <= float(row['negOrdinaryS']) + 1e-10
        assert math.isclose(w/n, float(row['acceptance']))
        assert math.isclose(neg/w, float(row['fraction']))
        eff = float(row['effective_per_generated'])
        assert math.isclose(w/n * (1 - 2*neg/w)**2, eff, abs_tol=1e-13)
        if forecast == '1':
            raw = selected[proc, run, '0', region]
            assert run == 'symminspect'
            assert math.isclose(float(row['drop']), float(raw['fraction'])-neg/w, abs_tol=1e-13)
            if row['saved']:
                assert math.isclose(eff*(1-float(row['saved'])),
                                    float(raw['effective_per_generated']))
        if region != 'all':
            continue
        assert math.isclose(w, n)
        if forecast == '0':
            origin = origins[proc, run]
            assert float(row['totalH']) == int(origin['H'])
            assert float(row['totalV']) == int(origin['V'])
            assert float(row['totalOrdinaryS']) == n - int(origin['H']) - int(origin['V'])
            # No H event in these files mixes passing and failing histories.
            assert float(row['totalCutH']) == (cut_counts[run] if proc == 'jet' else 0)
            comp = composition[proc, run]
            assert neg == int(comp['neg'])
            assert float(row['negV']) == int(comp['negV'])
            assert float(row['cutH']) == int(comp['h_jet_cut'])
        for quantity in ('selected', *counts, 'totalCutH', 'neg', 'negV', 'negH',
                         'negOrdinaryS', 'cutH', 'pivotalS'):
            parts = ('no_jet', '10_30', '30_50', '50_inf')
            total = sum(float(selected[proc, run, forecast, r][quantity]) for r in parts)
            assert math.isclose(total, float(row[quantity]), abs_tol=1e-12)
            above30 = sum(float(selected[proc, run, forecast, r][quantity]) for r in ('30_50', '50_inf'))
            above30_row = selected[proc, run, forecast, '30_inf']
            assert math.isclose(above30, float(above30_row[quantity]), abs_tol=1e-12)


def test_angular_response():
    variants = keyed('angular_summary', 'variant')
    for (variant,), row in variants.items():
        f = float(row['f_neg'])
        ratio = float(row['sigma_abs_ratio'])
        # The monitor writes six significant digits. S_neg includes the residual.
        assert math.isclose(f*ratio, float(row['H_neg'])+float(row['S_neg']), rel_tol=1.2e-5)
        assert math.isclose(float(row['S_neg']), float(row['S_neg_virtual']) +
                            float(row['S_neg_ordinary']), rel_tol=1.2e-5)
        assert math.isclose(float(row['cost_1_over_1m2f_sq']), (1-2*f)**-2, rel_tol=1.2e-5)
        assert math.isclose(float(row['dH']) + float(row['dS']),
                            float(row['balance_dH_plus_dS']), abs_tol=1.1e-7)
    calls = [r for r in records('angular_comparison.csv') if r['region'] == 'all']
    assert sum(int(r['gluons']) for r in calls) == 7109796
    assert sum(int(r['n']) for r in calls) == 7109652
    assert max(float(r['max_delta']) for r in calls) < 1e-5
    assert max(float(r['max_ratio_difference']) for r in calls) < 2e-5
    control = list(records('angular_dy_null.csv'))
    assert sum(int(r['tested']) for r in control) == 1279464
    assert max(float(r['max_ratio_error']) for r in control) < 1e-14
    for r in records('angular_scaling.csv'):
        assert float(r['min_xi_over_2e-6']) > .5
        assert int(r['zero_kernels']) == 0


def test_regenerated_coupling_scan():
    samples = keyed('joint_samples', 'level')
    rows = keyed('joint_response', 'level', 'observable')
    assert len(samples) == 7
    for (level,), sample in samples.items():
        lam = 2.**-int(level)
        assert float(sample['lam']) == lam
        assert math.isclose(float(sample['alpha']), .118*lam)
        assert math.isclose(float(sample['reduced_I']), float(sample['I'])/lam**2)
        assert int(sample['failed']) == int(sample['flagged']) == 0
        assert float(sample['fraction']) == (int(sample['negS']) + int(sample['negH']))/int(sample['n'])
        for name in ('pt30', 'jet30', 'pt100', 'moving'):
            row = rows[level, name]
            rate = float(row['rate'])
            assert math.isclose(rate, float(row['s_part'])+float(row['h_part']), abs_tol=1e-13)
            assert math.isclose(float(row['direct']) - rate,
                                float(rows[level, 'signed']['rate']), abs_tol=1e-13)
            assert math.isclose(float(row['delta_over_sqrt_lam']), rate/lam**.5)
            if name == 'moving':
                assert row['delta_over_lam2'] == ''
            else:
                assert math.isclose(float(row['delta_over_lam2']), rate/lam**2)


def test_bounded_proposal_and_full_top_events():
    rates = keyed('pilot_paired_rates', 'c', 'transfer')
    assert len(rates) == 10
    proposal, = records('pilot_proposal.csv')
    assert int(proposal['native_owner']) == 1
    assert int(proposal['views_before_transfer']) == len(rates)//2
    assert float(proposal['proposal_bound']) == 1.
    assert int(proposal['failed']) == int(proposal['flagged']) == 0
    native = rates['0.0', '0']
    total = defaultdict(float)
    for r in records('pilot_paired_bins.csv'):
        total[r['c'], r['transfer'], r['observable']] += float(r['pb'])
    for (c, t), r in rates.items():
        assert int(r['n']) == int(proposal['n']) == 400000
        assert int(r['gate_active']) == int(float(c) > 0.)
        i, j, f = (float(r[name]) for name in ('I', 'J', 'fraction'))
        assert 0. < j <= float(proposal['J']) + 1.e-8
        assert math.isclose(1.-2*f, i/j)
        assert math.isclose(f, float(r['negH'])+float(r['negS']))
        assert math.isclose(float(r['drop']), float(native['fraction'])-f)
        # The totals and event-wise changes have different summation orders.
        assert math.isclose(i, float(native['I'])+float(r['delta']), rel_tol=2.e-11)
        assert math.isclose(float(r['delta_H'])+float(r['delta_S']), float(r['delta']),
                            abs_tol=1.e-9)
        assert math.isclose(total[c, t, 'tt_pt'], i)
        if int(t):
            assert j <= float(rates[c, '0']['J'])
    direct = {r['run']: r for name in ('pilot_samples.csv', 'pilot_transfer_samples.csv')
              for r in records(name)}
    for r in records('pilot_composition.csv'):
        actual = direct[r['run']]
        assert int(r['n']) == int(actual['n']) == 200000
        assert int(r['negV']) == int(actual['V']) == 0
        parts = [sum(int(v) for k, v in r.items() if k.startswith(tag)) for tag in ('h_', 's_')]
        assert parts == [int(actual['negH']), int(actual['negS'])]
        assert sum(parts) == int(r['neg'])
        assert int(r['neg'])/int(r['n']) == float(actual['fraction'])


def test_flow_support_explains_missing_counterterms():
    missing = list(records('crossing_support.csv'))
    assert len(missing) == 29
    assert sum(r['missing_in'] == 'H' for r in missing) == 15
    for r in missing:
        assert r['flow_S'] != r['flow_H']
        assert r['partner_present'] != r['partner_missing']
        assert float(r['cap_missing']) < float(r['qMC']) <= float(r['cap_present'])
        assert 0. < float(r['F_present']) <= 1.


def test_weak_angular_event_join_and_repetitions():
    old = keyed('angular_weak_response', 'level', 'model', 'observable')
    events = keyed('angular_weak_samples', 'level')
    more = keyed('repeat_samples', 'level')
    rows = keyed('repeat_response', 'level', 'model', 'observable')
    assert len(more) == 5 and len(events) == 7
    assert sum(int(r['trials']) for r in more.values()) == 8716160
    for key, r in more.items():
        assert r['hash'] == events[key]['hash']
        assert r['lam'] == events[key]['lam']
        assert int(r['trials']) == int(r['ns'])*int(r['S_active']) + int(r['nh'])*int(r['H_active'])
        assert float(r['max_error']) <= 2.e-13
    for (lev, model, name), r in rows.items():
        if (lev, model, name) in old:
            base = old[lev, model, name]
            assert math.isclose(float(r['single']), float(base['change']), abs_tol=1.e-15)
        if name == 'inclusive':
            hs = sum(float(rows[lev, model, event]['change']) for event in ('H', 'S'))
            assert math.isclose(float(r['change']), hs, abs_tol=1.e-14)
        assert int(r['new_H']) <= int(r['new_nonzero']) <= int(more[lev,]['n'])
        assert math.isclose(float(r['mark_se']), .5*float(r['block_error']))
    original = keyed('veto_weak_values', 'level', 'c', 'transfer', 'observable')
    repeated = keyed('veto_weak_repeat_values', 'level', 'c', 'transfer', 'observable')
    for key, row in repeated.items():
        lev, c, t, obs = key
        if t == '0':
            assert row == original[key]
        if obs.endswith('_both'):
            parts = [repeated[lev, c, t, obs[:-4]+part] for part in ('hard', 'shower')]
            assert math.isclose(float(row['change']), sum(float(x['change']) for x in parts),
                                abs_tol=1.e-14)


def test_retry_calibration_and_isolation():
    angular = keyed('pilot_paired_rates', 'c', 'transfer')
    raw = keyed('restart_rates', 'c', 'transfer')
    for (c, t), r in raw.items():
        assert 0. < float(r['max_probability']) <= float(r['rate']) <= 1.
        assert math.isclose(float(angular[c, t]['delta_H']), float(r['gain_pb']))
        assert math.isclose(float(r['rate'])*float(r['candidate_pb']), float(r['gain_pb']))
    rates = keyed('balance_rates', 'c', 'transfer', 'balance')
    for (c, t, name), r in rates.items():
        own = float(angular['0.0', t]['delta_H'])
        assert math.isclose(own, float(r['transfer_gain_pb']))
        g = float(r['angle_pb'])
        assert math.isclose(g+own, float(raw[c, t]['gain_pb']))
        cap = float(r['raw_pb'] if name == 'same_raw' else r['both_pb'])
        target = g+own if name == 'combined' else g
        assert math.isclose(target, cap*float(r['unconstrained']))
        assert float(r['rate']) == min(1., float(r['unconstrained']))
        assert 0. < float(r['max_p']) <= float(r['rate']) <= 1.
    sums = defaultdict(float)
    for b in records('balance_bins.csv'):
        c, t, name, field = (b[k] for k in ('c', 'transfer', 'balance', 'variable'))
        key = c, t, name
        f, base, same = (float(b[k]) for k in ('prediction_pb', 'reference_pb', 'same_pb'))
        assert math.isclose((f/base-1.)*100., float(b['total_pct']), abs_tol=1.e-8)
        assert math.isclose((f/same-1.)*100., float(b['versus_same_pct']), abs_tol=1.e-8)
        assert bool(b['total_fit_err']) == (rates[key]['at_bound'] == '0')
        sums[c, t, name, field] += f
    for (c, t, _, _), total in sums.items():
        assert math.isclose(total, float(angular[c, t]['I']))
    for run in records('balance_counters.csv'):
        assert int(run['n']) == int(run['S'])+int(run['H']) == 200000
        assert int(run['discarded']) == float(run['restarted']) == float(run['random'])
        assert int(run['multiple']) == 0
        assert math.isclose(float(run['pull']),
                            (float(run['random'])-float(run['expected']))/math.sqrt(float(run['variance'])))


def test_recoil_replicas_keep_the_hard_events_and_signs():
    bins = keyed('retry_replica_bins', 'series', 'component', 'edge')
    assert len(bins) == 7*3*11
    for (series, part, edge), row in bins.items():
        delta = float(row['direct_pb'])-float(row['prediction_pb'])
        assert math.isclose(delta, float(row['residual_pb']), abs_tol=1.e-12)
        assert math.isclose(delta/float(row['residual_error']), float(row['pull']),
                            abs_tol=1.e-12)
        for key in ('prediction_pb', 'direct_pb'):
            if series == 'fresh':
                mean = sum(float(bins['seed'+str(i), part, edge][key]) for i in range(4))/4
                assert math.isclose(float(row[key]), mean, abs_tol=1.e-10)
            if series == 'original_minus_fresh':
                diff = float(bins['original', part, edge][key])-float(bins['fresh', part, edge][key])
                assert math.isclose(float(row[key]), diff, abs_tol=1.e-10)
            if part == 'full':
                summed = sum(float(bins[series, p, edge][key]) for p in ('hard', 'retry'))
                assert math.isclose(float(row[key]), summed, abs_tol=1.e-10)
    for series in {k[0] for k in bins}:
        for key in ('prediction_pb', 'direct_pb'):
            zero = math.fsum(float(r[key]) for (s, p, _), r in bins.items()
                             if (s, p) == (series, 'retry'))
            assert abs(zero) < 1.e-10
    c = keyed('retry_replica_counters', 'replica')
    assert set(c) == {(str(i),) for i in range(-1, 4)}
    for row in c.values():
        assert int(row['S'])+int(row['H']) == int(row['n']) == 200000
        assert int(row['multiple']) == 0
        assert int(row['discarded']) == float(row['restarted']) == float(row['random'])
    tail = keyed('hard_original_tail', 'component')
    for key in ('prediction_pb', 'direct_pb'):
        above = sum(float(tail[k,][key]) for k in ('kept', 'migrated_h', 'radiated_s'))
        assert math.isclose(above, float(bins['original', 'hard', '150'][key]))


def test_local_retry_preserves_the_hard_law():
    angular = keyed('pilot_paired_rates', 'c', 'transfer')
    local = keyed('local_rates', 'c', 'transfer')
    assert set(local) == {(c, t) for c in ('0.025', '0.05') for t in ('0', '1')}
    for (c, t), r in local.items():
        target, control = angular[c, t], angular['0.0', t]
        gain = float(target['delta_H'])-float(control['delta_H'])
        rate = float(r['retry_pb'])
        assert math.isclose(float(r['angle_h_pb']), gain)
        assert math.isclose(rate, float(r['fraction'])*float(target['J']))
        assert math.isclose(rate-gain, float(r['gap_pb']))
        assert 0. < float(r['fraction']) <= float(r['max_p']) <= 1.
        assert float(r['capped_s']) <= float(r['mean_share']) <= 1.-float(r['nonpositive_s'])

    direct = keyed('local_direct', 'sample')
    pilot = keyed('pilot_origins', 'run')
    assert direct.keys() == pilot.keys()
    for k, r in direct.items():
        s = pilot[k]
        assert r['digest'] == s['channel_fingerprint']
        assert r['n'] == s['n'] and r['neg'] == s['neg'] and r['neg_s'] == s['negS']
        assert int(r['n_s']) == int(s['n'])-int(s['H'])
        assert 0. < float(r['maximum']) <= 1.
        assert 0 < int(r['retries']) <= int(r['n_s'])-int(r['neg_s'])

    sums = defaultdict(float)
    bins = keyed('local_bins', 'c', 'transfer', 'variable', 'edge')
    fitted = keyed('balance_bins', 'c', 'transfer', 'balance', 'variable', 'edge')
    for (c, t, field, edge), r in bins.items():
        other = fitted[c, t, 'same', field, edge]
        for k in ('reference_pb', 'same_pb', 'hard_versus_same_pct'):
            assert math.isclose(float(r[k]), float(other[k]), abs_tol=1.e-9)
        base, same, result = (float(r[k]) for k in ('reference_pb', 'same_pb', 'prediction_pb'))
        hard = base*(1.+float(r['hard_total_pct'])/100.)
        assert math.isclose(hard, same*(1.+float(r['hard_versus_same_pct'])/100.))
        for ref, key in ((base, 'total_pct'), (same, 'versus_same_pct'), (hard, 'retry_only_pct')):
            assert math.isclose(result, ref*(1.+float(r[key])/100.))
        for key, value in (('before', hard), ('after', result)):
            sums[c, t, field, key] += value
    for (c, t, _, _), total in sums.items():
        assert math.isclose(total, float(angular[c, t]['I']))


def test_independent_hard_repeat():
    samples = keyed('hard_repeat_samples', 'run')
    seed = {name: int(row['seed']) for (name,), row in samples.items()}
    assert seed == {'anglepaired': 6888, 'angle05': 6881, 'joint025': 6887}
    assert len({r['hash'] for r in samples.values()}) == 3
    for (name,), row in samples.items():
        assert int(row['n']) == (400000 if name == 'anglepaired' else 200000)
        assert int(row['over_virt']) == int(row['failed']) == int(row['flagged']) == 0
    rates = keyed('hard_repeat_rates', 'run')
    trials = keyed('hard_repeat_proposals', 'run', 'bound')
    origins = keyed('hard_repeat_origins', 'run')
    parts = keyed('hard_repeat_composition', 'run')
    assert rates.keys() == parts.keys() == origins.keys() == {('angle05',), ('joint025',)}
    for k, rate in rates.items():
        sample, origin, comp = samples[k], origins[k], parts[k]
        assert sample['hash'] == origin['lhe_fnv1a64']
        assert int(origin['V']) == int(comp['negV']) == 0
        for prefix, field in [('h_', 'negH'), ('s_', 'negS')]:
            assert sum(int(x) for tag, x in comp.items() if tag.startswith(prefix)) == int(sample[field])
            assert int(origin[field]) == int(sample[field])
        obs = (int(sample['negH'])+int(sample['negS']))/int(sample['n'])
        assert math.isclose(obs, float(rate['observed']))
        se = math.hypot(float(rate['observed_error']), float(rate['predicted_error']))
        assert math.isclose((obs-float(rate['predicted']))/se, float(rate['pull']), abs_tol=1.e-10)
        for bound in ('1', 'ideal'):
            r = trials[k[0], bound]
            assert int(r['attempts']) == int(sample['attempts'])
            assert int(r['overshoots']) == int(sample['over_novi'])
            assert math.isclose(float(r['observed']), obs)
            assert math.isclose(sum(float(r[f]) for f in ('V', 'S', 'H')), float(r['neg']))
            assert math.isclose((obs-float(r['hit_mean']))/float(r['selection_se']),
                                float(r['selection_pull']), abs_tol=1.e-9)
            if k[0] == 'joint025':
                assert float(r['projected']) == float(r['neg'])

    # The independent ordinary-shower check has five spectra per run.
    # The replica check below uses different shower seeds for top recoil.
    spectra = defaultdict(list)
    for row in records('hard_repeat_bins.csv'):
        spectra[row['run'], row['observable']].append(row)
    checks = keyed('hard_repeat_checks', 'run', 'observable')
    assert len(checks) == 10 and spectra.keys() == checks.keys()
    assert sum(len(rows) for rows in spectra.values()) == 80
    for (run, observable), rows in spectra.items():
        assert len({r['low'] for r in rows}) == len(rows)
        pulls = []
        for r in rows:
            delta = float(r['observed']) - float(r['predicted'])
            se = math.hypot(float(r['observed_error']), float(r['predicted_error']))
            pulls.append(abs(delta)/se)
        assert math.isclose(max(pulls), float(checks[run, observable]['max_pull']))
        sample = samples[run,]
        signed = float(sample['J'])*(1.-2.*float(rates[run,]['observed']))
        assert math.isclose(sum(float(r['observed']) for r in rows), signed, rel_tol=1.e-7)
        reference = math.fsum(float(r['predicted']) for r in spectra[run, 'tt_pt'])
        assert math.isclose(sum(float(r['predicted']) for r in rows), reference)

    bins = keyed('hard_repeat_recoil', 'component', 'edge')
    assert len(bins) == 3*11
    tail = keyed('hard_repeat_tail', 'component')
    for (part, edge), r in bins.items():
        diff = float(r['direct_pb'])-float(r['prediction_pb'])
        assert math.isclose(diff, float(r['residual_pb']), abs_tol=1.e-12)
        assert math.isclose(diff/float(r['residual_error']), float(r['pull']), abs_tol=1.e-10)
        if part == 'full':
            for key in ('direct_pb', 'prediction_pb'):
                total = sum(float(bins[p, edge][key]) for p in ('hard', 'retry'))
                assert math.isclose(float(r[key]), total, abs_tol=1.e-10)
    for key in ('prediction_pb', 'direct_pb'):
        assert abs(sum(float(r[key]) for (p, _), r in bins.items() if p == 'retry')) < 1.e-10
        above = sum(float(tail[k,][key]) for k in ('kept', 'migrated_h', 'radiated_s'))
        assert math.isclose(above, float(tail['post_shower',][key]))
        assert math.isclose(above, float(bins['hard', '150'][key]))
    fresh = keyed('hard_repeat_counters', 'replica')
    assert fresh.keys() == {('4',)}
    counter = fresh['4',]
    reference = keyed('retry_replica_counters', 'replica')['-1',]
    assert float(counter['rate']) == float(reference['rate'])
    assert int(counter['discarded']) == float(counter['random']) == float(counter['restarted'])
    assert int(counter['multiple']) == 0

    published = keyed('pilot_paired_rates', 'c', 'transfer')
    for label in ('original', 'repeat'):
        efficiency = keyed(f'hard_{label}_efficiency', 'reference_transfer', 'c', 'transfer')
        assert len(efficiency) == 4
        for (ref, c, t), row in efficiency.items():
            a, b = float(row['before']), float(row['after'])
            assert math.isclose(float(row['drop']), a-b)
            assert math.isclose(float(row['saving']), 1.-((1.-2.*a)/(1.-2.*b))**2)
            assert float(row['saving_error']) > 0.
            if label == 'original':
                assert math.isclose(a, float(published['0.0', ref]['fraction']))
                assert math.isclose(b, float(published[c, t]['fraction']))
            elif (c, t) in [('0.05', '0'), ('0.025', '1')]:
                run = 'joint025' if t == '1' else 'angle05'
                assert math.isclose(b, float(rates[run,]['predicted']))
        assert efficiency['0', '0.0', '1']['after'] == efficiency['1', '0.025', '1']['before']


def test_fixed_grid_sign_draws():
    seeds = ('7887', '8887', '9887', '10887', '11887')
    channels = keyed('fixed_row_channels', 'seed', 'channel')
    data = keyed('fixed_row_seeds', 'seed')
    assert set(data) == {(k,) for k in (*seeds, 'all')}
    assert len(channels) == 210
    assert len({(r['ij'], r['kl']) for r in channels.values()}) == len(channels)
    groups = defaultdict(list)
    grids = defaultdict(set)
    for (seed, channel), row in channels.items():
        assert seed in seeds
        assert 0 <= int(row['negative']) <= int(row['n']) <= int(row['attempts'])
        assert 0 <= float(row['variance']) <= int(row['n'])/4
        groups[seed].append(row)
        groups['all'].append(row)
        grids[channel].add(row['grid_sha256'])
    assert len(grids) == 42 and all(len(grid) == 1 for grid in grids.values())
    for seed, rows in groups.items():
        summary = data[seed,]
        n = sum(int(r['n']) for r in rows)
        assert n == int(summary['n']) == (1000000 if seed == 'all' else 200000)
        negative = sum(int(r['negative']) for r in rows)
        assert negative == int(summary['negative'])
        mean = math.fsum(float(r['expected']) for r in rows)
        sd = math.sqrt(math.fsum(float(r['variance']) for r in rows))
        z = (negative-mean)/sd
        for field, value in [('expected', mean), ('count_error', sd), ('pull', z),
                             ('error', sd/n), ('difference', (negative-mean)/n),
                             ('normal_two_sided', math.erfc(abs(z)/math.sqrt(2.)))]:
            assert math.isclose(float(summary[field]), value, abs_tol=1.e-12)
        # One event changes z by 1/sd. Check the discrete result is close
        # on that scale without requiring equality to the normal approximation.
        probability = float(summary['count_tail'])
        assert 0. <= probability <= 1.
        assert abs(probability - float(summary['normal_two_sided'])) < 1./sd

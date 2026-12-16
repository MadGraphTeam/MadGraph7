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
    for study in ('guarded', 'combined', 'confirmation', 'copies'):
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
    for cut in records('guarded_migration.csv'):
        if cut['group'] == 'H':
            assert int(cut['neg_no_real']) == int(comp['jet', cut['run']]['h_jet_cut'])
        else:
            assert 0 <= int(cut['neg_pivotal']) <= int(cut['neg_failed_jet']) <= int(cut['neg'])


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
    origins = {}
    for group in ('guarded', 'combined', 'undamped'):
        origins.update(keyed(group + '_composition', 'process', 'run'))
    for (proc, run, forecast, region), row in selected.items():
        n = int(row['n'])
        w = float(row['selected'])
        neg = float(row['neg'])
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
            comp = origins[proc, run]
            assert neg == int(comp['neg'])
            assert float(row['negV']) == int(comp['negV'])
            assert float(row['cutH']) == int(comp['h_jet_cut'])
        for quantity in ('selected', 'neg', 'negV', 'negH', 'negOrdinaryS', 'cutH', 'pivotalS'):
            parts = ('no_jet', '10_30', '30_50', '50_inf')
            total = sum(float(selected[proc, run, forecast, r][quantity]) for r in parts)
            assert math.isclose(total, float(row[quantity]), abs_tol=1e-12)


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

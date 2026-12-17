"""Checks of absolute bins, correlated differences and jet counting."""
import csv
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import distributions as d
import weak_extra as w
from analyse import moments


def toy():
    # The 29 GeV jet can pass the low jet threshold but fails the Z+j selection.
    return dict(nj=np.array([0., 1., 2., 3., 2.]), j1_pt=np.array([np.nan, 31., 36., 90., 29.]),
                j2_pt=np.array([np.nan, np.nan, 27., 30., 19.]),
                w=np.array([10., -10., 10., 10., -10.]))


def test_missing_is_not_first_real_bin():
    a = toy()
    cls = np.array(['S0', 'W', 'W', 'F', 'W'])
    bins, signs, covs = d.bin_sample('toy', 'LHE', a, {'j2_pt': [-1, 10, 20, 30]}, cls,
                                     ['S0', 'W', 'F'], np.zeros(5), np.ones(5), .02)
    assert [(b['n'], b['neg']) for b in bins] == [(2, 1), (1, 1), (1, 0), (1, 0)]
    assert [b['pb'] for b in bins] == [0., -2., 2., 2.]
    assert sum(r['n'] for r in signs) == len(a['w'])
    assert sum(r['pb'] for r in signs) == a['w'].mean()
    m, c = covs['LHE', 'j2_pt']
    assert np.sum(c) == pytest.approx(moments(a['w'][:,None], .02)[1][0,0])
    assert c[2, 3] < 0.
    assert c[0, 0] > 0.  # cancellation does not eliminate uncertainty


def test_bounds_at_fixed_channel_mix():
    data = toy()
    cls = np.array(['H']*5)
    group = np.array([0, 0, 0, 1, 1])
    b = np.array([1., 4., 1., 1., 1.])
    rows, _, _ = d.bin_sample('toy', 'PS', data, {'j2_pt': [-1, 10, 20, 30]}, cls,
                              ['H'], group, b, 0.)
    # The first channel changes from (10 - 10 + 10)/3 to (10 - 40 + 10)/6.
    assert sum(r['mint_change_pb'] for r in rows) == pytest.approx(-4.0)


def test_angles_have_no_missing_bin():
    data = toy()
    data['cos_cs'] = np.linspace(-1, 1, 5)
    call = lambda: d.bin_sample('toy', 'PS', data, {'cos_cs': [-1., 0.]}, np.array(['H']*5),
                                ['H'], np.zeros(5), np.ones(5), 0.)
    rows, _, _ = call()
    assert [r['n'] for r in rows] == [2, 3]
    data['cos_cs'][0] = np.nan
    with pytest.raises(ValueError):
        call()


def test_jet_thresholds_and_multiplicity():
    a = toy()
    native = w.project(a, 'dy')
    jet = w.project(a, 'jet')
    np.testing.assert_equal(native['further'], [0., 0., 10., 20., -10.])
    np.testing.assert_equal(native['second_30'], np.zeros(5))  # strict threshold
    np.testing.assert_equal(jet['inclusive'], [0., 0., 10., 20., 0.])
    np.testing.assert_equal(jet['further'], [0., 0., 0., 10., 0.])
    for proc, ref in [('dy', native), ('jet', jet)]:
        rows = list(d.extra_moments(a, proc, 'toy', 0., np.zeros(5), np.ones(5)))
        for row in rows:
            vals = ref[row['observable']]
            assert row['pb'] == pytest.approx(np.mean(vals))
            assert row['se_pb'] == pytest.approx(np.std(vals, ddof=1)/np.sqrt(5))
        np.testing.assert_equal(ref['inclusive']-ref['at_least_one'], ref['further'])


@pytest.mark.parametrize('field,idx,x', [('nj', 1, .5), ('nj', 1, np.inf), ('nj', 1, -1.),
                                         ('j1_pt', 3, np.nan), ('j2_pt', 3, 100.)])
def test_corrupt_jet(field, idx, x):
    a = toy()
    a[field][idx] = x
    with pytest.raises(ValueError):
        w.project(a, 'top')


def test_independent_samples():
    meta = dict(tag='a', process='dy', seed=1, lhe_sha256='original')
    cov = {('PS', 'j2_pt'): (np.array([2., 3.]), np.eye(2))}
    alt = {('PS', 'j2_pt'): (np.array([15., 4.]), np.eye(2))}
    pair = dict(meta, tag='b', seed=2, lhe_sha256='new')
    test, = d.compare_observables([meta,cov], [pair,alt])
    assert test['rank'] == 1 and test['chi2'] == pytest.approx(.5)
    for k in ('seed', 'tag', 'lhe_sha256'):
        x = {**pair, k: meta[k]}
        with pytest.raises(ValueError):
            list(d.compare_observables([meta,cov], [x,alt]))


def test_first_order_null_and_deliberate_bias():
    rows = [dict(lam=a, process='top', mode=m, observable='further', count=75,
                 scaled_pb=500*a + (3 if m else 0.), scaled_se_pb=.5)
            for a in (.25, .125, .0625, .03125) for m in (0, 3)]
    tests = list(w.extrapolate(rows))
    for r in tests:
        assert r['intercept_pb'] == pytest.approx(0. if r['mode']=='0' else 3., abs=1.e-9)
        assert r['chi2'] < 1.e-16
    for r in rows:
        if r['lam'] == .03125:
            r['count'] = 24
    assert all(r['degree']==1 and r['n']==3 for r in w.extrapolate(rows))
    with pytest.raises(ValueError, match='duplicate'):
        list(w.extrapolate(rows+rows))


def test_archive_counts_and_signs():
    root = HERE.parents[3]/'dev/notes/amcatnlo_deltar/data'
    def read(name):
        with (root/f'first_{name}.csv').open() as f:
            return list(csv.DictReader(f))
    if not (root/'first_dist_runs.csv').is_file():
        pytest.skip('no accompanying developer note')
    front = {r['tag']: r for r in read('benchmarks')}
    runs, bins = read('dist_runs'), read('dist_bins')
    assert len(runs) == len(front) == 20
    assert len({r['lhe_sha256'] for r in runs}) == len(runs)
    for r in runs:
        assert r['jet_sha256']
        ref = front[r['tag']]
        assert ref['sha256'] == r['lhe_sha256']
        for stage in ['PS', 'LHE']:
            rows = [b for b in bins if (b['tag'], b['stage']) == (r['tag'],stage)]
            for var in {b['var'] for b in rows}:
                hist = [b for b in rows if b['var']==var]
                assert sum(int(b['n']) for b in hist)==int(ref['all_events'])
                assert sum(int(b['neg']) for b in hist)==int(ref['all_neg'])
                assert sum(float(b['pb']) for b in hist)==pytest.approx(float(r['signed']))

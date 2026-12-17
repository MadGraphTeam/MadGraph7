"""Replay the archived Drell–Yan controls without a generator or shower."""
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import balance_summary as balance
import collect_checks as checks
import paired_grid
import handoff_steps
import study

DATA = HERE / 'evidence'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture(scope='module')
def samples():
    return study.read(DATA)


def test_numeric_archive():
    actual = {str(x.relative_to(DATA)): digest(x) for x in DATA.rglob('*')
              if x.is_file() and x.name != 'sha256.json'}
    assert actual == json.loads((DATA / 'sha256.json').read_text())


def test_replay_signed_events(samples, tmp_path):
    checks.validate_signs(DATA, samples)
    study.summarize(samples, tmp_path)
    rates = checks.read(tmp_path / 'rates.csv')
    for r in rates:
        if r['region'] != 'all':
            continue
        if float(r['lo']) == 0 and math.isinf(float(r['hi'])):
            assert float(r['value_pb']) == pytest.approx(samples[r['tag']].meta['signed'])
        if r['ratio']:
            assert float(r['value_pb']) == pytest.approx(float(r['ratio']) * float(r['ref_pb']))
    # The endpoint observable deliberately excludes exact zero. Its
    # subtraction control reuses the same Delta file in both ratios.
    def primary(tag, other=''):
        return next(r for r in checks.read(tmp_path / 'steps.csv')
                    if r['tag'] == 'dy_' + tag and r['other'] == other and
                    r['region'] == 'all' and r['width'] == 'log' and float(r['q']) == 1.)
    plain = primary('livedeep')
    shaped = primary('shape2')
    change = primary('shape2', 'dy_livedeep')
    assert float(change['step']) == pytest.approx(float(shaped['step']) - float(plain['step']))
    assert float(change['step_se']) < math.hypot(float(shaped['step_se']), float(plain['step_se']))


def test_class_steps(samples):
    records = checks.read(DATA / 'boundary/classes.csv')
    rows = list(handoff_steps.analyze(records, samples))
    # All component rates have the same Delta denominator in each bin.
    for i in range(0, len(rows), 4):
        group = rows[i:i+4]
        assert group[-1]['component'] == 'sum'
        for k in ('left','right','step_pp'):
            assert sum(r[k] for r in group[:-1]) == pytest.approx(group[-1][k])
        assert 100*(group[-1]['right']-group[-1]['left']) == pytest.approx(group[-1]['step_pp'])
    changed = {r['component']:r for r in rows if r['tag']=='shape2' and r['minus']=='livedeep'}
    assert changed['F']['step_pp'] < -5*changed['F']['se_pp']
    for component in ('S0','W'):
        assert abs(changed[component]['step_pp']) < 2*changed[component]['se_pp']
    damaged = [dict(x) for x in records]
    damaged[0]['n'] = int(damaged[0]['n'])+1
    with pytest.raises(ValueError):
        list(handoff_steps.analyze(damaged, samples))


def test_signed_crossed_replays(samples):
    rows = list(paired_grid.analyze(samples, checks.read(DATA / 'intersections.csv')))
    values = {}
    for r in rows:
        assert math.isfinite(r['pb']) and 0 <= r['se_pb'] < math.inf
        key = r['profile'], r['region'], r['lo'], r['hi']
        values.setdefault(key, {})[r['term']] = r['pb']
    for v in values.values():
        assert v['common'] - v['nominal'] == pytest.approx(v['change'])
        assert v['generation'] + v['continuation'] - v['reference'] == pytest.approx(v['change'])
        assert v['interaction'] == pytest.approx(v['continuation_b'] - v['continuation_a'])


def test_floor_ledger():
    for mode in balance.FILES:
        rows = balance.measure(DATA / 'handoff', mode)
        # Across the three independently generated samples, integrated
        # empty-branch predictions close on the signed light-flavour counts.
        pulls = [float(r['pull']) for r in rows if r['group'] == 'light'
                 and r['contrast'] == 'S0 minus integral']
        assert len(pulls) == 3 and max(map(abs, pulls)) < 5
    for name in ('soft_nominal', 'soft_grid'):
        terms = {r['term']: float(r['pb']) for r in checks.read(DATA/'handoff'/(name+'.csv'))
                 if r['group'] == 'light'}
        assert terms['change_due_to_G'] == pytest.approx(terms['proxy_native'] - terms['proxy_no_G'])


def test_signed_transfer():
    for tag in checks.PROBES:
        table = {r['name']: float(r['value']) for r in checks.read(DATA/'transfer'/(tag+'.csv'))}
        assert table['credit_removed'] == pytest.approx(table['S0_gain'] + table['W_gain'])
        assert table['credit_removed'] == pytest.approx(-table['F_delta'])
        assert table['abs_moved_above'] < 1e-9
        assert table['abs_reduction'] == pytest.approx(table['before_abs'] - table['absolute'])
        assert table['negative_absolute'] == pytest.approx(.5*(1 - table['signed']/table['absolute']))
        assert 0 <= table['negative_absolute'] <= table['negative_before_abs']
    power = sorted(checks.read(DATA/'weak'/'profile.csv'), key=lambda r: float(r['lam']))
    assert len(power) == 5
    relative = []
    for r in power:
        lam = float(r['lam'])
        assert lam == .5**int(r['k'])
        # The stored intensities already have the tested powers divided out.
        loss = float(r['credit_loss'])
        assert loss == pytest.approx(float(r['empty_gain']) + lam*float(r['emitted_gain']))
        assert float(r['above']) < 1e-8
        relative.append(loss / float(r['limit']))
    assert np.all(np.diff(relative) < 0)
    assert .98 < relative[0] <= 1.


def test_unmodified_sudakov_below_floor():
    rows = sorted((r for r in checks.read(DATA/'survival.csv') if r['subset']=='light'),
                  key=lambda r: float(r['t']))
    low = [float(r['generator']) for r in rows if float(r['t'])<=1]
    assert len(low) >= 2 and max(low) == pytest.approx(min(low))
    assert float(rows[0]['t']) == 0
    for r in rows:
        assert float(r['gap']) == pytest.approx(float(r['continued']) - float(r['reference']))
        assert float(r['gap']) == pytest.approx(float(r['rate']) + float(r['restart']))


def test_proposal_controls(samples):
    root = DATA / 'headroom'
    pins = json.loads((root / 'build.json').read_text())
    for factor, tags in checks.HEADROOM.items():
        for label in tags:
            name = f'{label}_x{factor}'
            meta = samples[label].meta
            driver = 'mggrid' if label.endswith('_mggrid') else 'nominal'
            run = json.loads((root/(name+'.json')).read_text())
            table = root/(name+'.paired.csv')
            assert run['changes'] == digest(table)
            assert run['driver'] == pins[driver] and run['n'] == meta['n']
            assert run['lhe'] == meta['source']['lhe'] and run['original'] == meta['source']['obs']
            assert [c['factor'] for c in run['counters']] == [1,factor]
            for r in checks.read(table):
                key = (r['region'],float(r['lo']),float(r['hi']))
                signed, _ = samples[label].disjoint([key])
                assert float(r['before']) == pytest.approx(signed.item())
                assert float(r['change_pb']) == pytest.approx(float(r['after']) - float(r['before']))


@pytest.mark.parametrize('source', ['dy_flowtest', 'dy_flowfull'])
def test_showered_transfer(samples, source):
    rows = checks.read(DATA/'transfer'/(source+'.csv'))
    info = json.loads((DATA/'transfer'/(source+'.json')).read_text())
    meta = info['meta']
    idx = {r['outcome']: i for i, r in enumerate(rows)}
    shift = np.array([float(r['diff_pb']) for r in rows])
    cov = np.asarray(info['covariance'])
    assert cov.shape == (len(rows),)*2
    assert np.allclose(cov,cov.T)
    assert min(np.linalg.eigvalsh(cov)) > -1e-10
    for i,r in enumerate(rows):
        assert float(r['gain_pb']) - float(r['lost_pb']) == pytest.approx(shift[i],abs=1e-10)
        assert float(r['se_pb'])**2 == pytest.approx(cov[i,i])
        assert int(r['n']) == int(r['lost'])+int(r['gain'])
    assert shift[idx['all']] == pytest.approx(0.,abs=1e-10)
    assert shift[idx['F']] == pytest.approx(-meta['mint']['J']/2)
    assert sum(shift[idx[k]] for k in ['zero','nonzero_below1','one_to_two']) == pytest.approx(
        shift[idx['below2']])
    ref, d = samples['refdeep'].disjoint([('all',2**(-1/3),1.),('all',1.,2**(1/3))])
    u = np.array([idx['lower'],idx['upper']])
    k = np.array([-1.,1.])/ref
    h = -k*shift[u]/ref
    assert k@shift[u] == pytest.approx(info['result']['step'])
    assert k@cov[np.ix_(u,u)]@k + h@d@h == pytest.approx(info['result']['step_se']**2)


def test_recoil_origins(samples):
    import floor_response as fr
    for mode,tags in balance.FILES.items():
        ext = '' if mode=='nominal' else '_mggrid'
        for row in fr.analyze(samples,DATA/'handoff',mode,tags):
            # Compare to an entirely independent binning of the final states.
            key = {'zero':(0,study.POS),'positive_below1':(study.POS,1),
                   'below1':(0,1),'one_to_two':(1,2),'below2':(0,2)}[row['bin']]
            direct = study.rates(samples[row['tag']+ext],samples['refdeep'+ext],'all',*key)
            assert row['total'] == pytest.approx(direct['diff_pb'])
            assert row['total_se'] == pytest.approx(direct['diff_se_pb'])

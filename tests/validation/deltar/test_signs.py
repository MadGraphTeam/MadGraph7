"""Validation contracts independent of any downloaded event files."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse_coupling as coupling
import analyse_profiles as profiles
import analyse_signs as signs
import campaign
import sources
import trace_signs as trace


def test_hash_join():
    sample = {k: np.array([7, 8]) for k in trace.FIELDS}
    sample['digest'] = np.array([b'a'*24, b'b'*23 + b'\x00'], dtype='V24')
    keys = [item.tobytes() for item in sample['digest'][::-1]]
    assert signs.ordered(sample, keys)['w1'].tolist() == [8, 7]
    for invalid in ([keys[0]], keys + keys, [b'c'*24, keys[1]]):
        with pytest.raises(ValueError):
            signs.ordered(sample, invalid)


def test_jet_cut_and_sign_partitions(tmp_path):
    # Different origins despite identical signs. Both native subtractions
    # exceed a vanishing real if a generation cut removed that real term.
    d = {key: np.zeros(5) for key in trace.FIELDS + trace.CUT_FIELDS}
    d.update(mode=np.full(5, 2), kind=np.array([2,2,1,1,1]), stream=np.array([2,2,2,2,1]),
             raw=-np.ones(5), w1=np.array([0.,3.,0.,0.,0.]), w13=np.array([-1.,-4.,0.,0.,0.]),
             isr_mc=np.array([-.5,-2.,0.,0.,0.]), w2=np.array([0.,0.,4.,4.,0.]),
             offdiag=np.array([0.,0.,-6.,-2.,0.]), w14=np.array([0.,0.,0.,0.,-1.]),
             born_only=np.array([-1.,0.,-3.,0.,0.]), abs_born_only=np.array([1.,0.,3.,0.,0.]),
             both_pass=np.array([0.,-1.,-2.,-5.,0.]), abs_both_pass=np.array([0.,7.,2.,5.,0.]))
    d['jet_loss'], d['abs_jet_loss'] = d['born_only'], d['abs_born_only']
    info = signs.composition('jet', 'demo', d)
    assert info['h_jet_cut'] == info['h_needs_both'] == 1
    assert info['s_changed_only'] == info['s_needs_both'] == info['negV'] == 1
    h, s = signs.jet_migration('demo', d)
    assert h['neg_no_real'] == 1 and h['neg_mixed'] == 0
    assert s['neg_pivotal'] == s['neg_mixed'] == 1
    counts = signs.origins('jet', 'demo', d, (None,)*4 + (np.full(5, -1.),)*3)
    assert counts['h_initial_excess'] == counts['h_final_excess'] == 0
    assert counts['h_combined_only'] == 1
    jets = dict(status=np.zeros(5), nj=np.array([0, 1, 2, 1, 1]),
                j1_pt=np.array([np.nan, 10., 30., 29.99, 50.]))
    all_rows, zero, soft, middle, high, hard = signs.regions('jet', 'demo', d, jets)
    assert all_rows['neg'] == zero['neg'] + soft['neg'] + middle['neg'] + high['neg'] == 5
    assert zero['h_jet_cut'] == 1 and hard['h_jet_cut'] == 0
    assert hard['pivotalS'] == hard['negV'] == 1 and hard['neg'] == 2
    # Scaling a singleton residual stratum cannot change its mass.
    results = {x['part']: x for x in signs.sign_audit(
        'jet', 'demo', d, np.array([0,0,0,0,1]), np.array([2.,1.,1.,1.,8.]))}
    assert results['all']['over'] == 2 and results['all']['estimate'] == pytest.approx(1.)
    assert results['V']['estimate'] == pytest.approx(.2)
    assert results['jet_cut_H']['estimate'] == pytest.approx(.8*2/5)
    assert results['H']['shift'] == pytest.approx(-results['ordinary_S']['shift'])
    assert results['pivotal_S']['over_in_part'] == 0
    jets['nj'][0] = 1
    with pytest.raises(ValueError, match='missing'):
        list(signs.regions('jet', 'demo', d, jets))
    d['real_when_cut'][0] = 1.
    with pytest.raises(ValueError):
        signs.composition('jet', 'demo', d)
    # Two light jets carry no unambiguous emission identity.
    path = tmp_path/'two.lhe'
    path.write_text('<event>\n2 1 -1\n21 1\n2 1\n#aMCatNLO 2\n</event>\n')
    assert list(signs.read_kinematics(path, 1))[0][-2:] == (-1., -1.)
    with pytest.raises(ValueError):
        list(signs.read_kinematics(path))


def test_signed_mixture():
    # One selected H, one ordinary S with a changed incoming flavour, one V.
    sample = {k: np.zeros(3) for k in trace.FIELDS}
    sample.update(mode=np.ones(3), kind=np.array([2, 1, 1]), stream=np.array([2, 2, 1]),
                  raw=np.array([-1., -2., -3.]), keep=np.array([.75, 1., 1.]),
                  moved=np.array([.25, 0., 0.]), w1=np.array([2., 0., 0.]),
                  w13=np.array([-3., 0., 0.]), isr_mc=np.array([-3., 0., 0.]),
                  w2=np.array([0., 2., 0.]), w5=np.array([0., -4., 0.]),
                  offdiag=np.array([0., -4., 0.]), changed_remnant=np.array([0., -3., 0.]),
                  w14=np.array([0., 0., -3.]), virtual=np.array([0., 0., 1.]),
                  damping=np.array([.75, 0., 0.]), capacity=np.array([0., 1., 0.]))
    obs = np.array([[-1., -1., -1.], sample['kind'], sample['keep'], [1., 1., 0.],
                    [1., 0., 0.], [.05, -1., -1.], [.35, -1., -1.]])
    signs.check_trace(sample, obs, 1)
    counts = signs.origins('example', 'demo', sample, obs)
    assert counts['negH'] == counts['negOrdinaryS'] == counts['negV'] == 1
    assert counts['s_without_changed_remnant_nonnegative'] == 1
    assert counts['h_initial_excess'] == counts['h_gluon'] == 1
    sample['w13'][0] = 3.
    with pytest.raises(ValueError):
        signs.check_trace(sample, obs, 1)


def test_remaining_shares_use_the_correct_measure():
    # The first row was marked, with retention 1/4, the second retained in
    # full. Their probabilities after unweighting are respectively 1/5 and 4/5.
    d = {k: np.zeros(2) for k in trace.FIELDS}
    d.update(kind=np.full(2, 2), mode=np.ones(2), raw=-np.ones(2), start=np.ones(2),
             kt=np.array([.75, .5]), moved=np.array([.75, 0.]), keep=np.array([.25, 1.]),
             damping=np.array([.25, 0.]), unmarked=np.array([0., 1.]))
    before, predicted = signs.hard_shares('demo', 'diagnostic', d)
    assert before['moved'] == .375
    direct = {k: v[[0, 1, 1, 1, 1]] for k, v in d.items()}
    direct['mode'][:] = 2
    actual, = signs.hard_shares('demo', 'direct', direct)
    for key in ('unallocated', 'unmarked_only', 'both', 'damping_only'):
        assert predicted[key] == pytest.approx(actual[key])
    assert actual['damping_only'] == .2
    assert actual['both'] == .4
    alt, = signs.hard_shares('demo', 'direct', direct, symmetric=True)
    assert alt['both'] == pytest.approx(.8/3)
    with pytest.raises(ValueError, match='disabled profile'):
        list(signs.hard_shares('demo', 'direct', direct, damped=False))
    misses = {k: v[1:] for k, v in direct.items()}
    full, = signs.hard_shares('demo', 'direct', misses, damped=False)
    assert full['unmarked_only'] == 1.
    assert full['both'] == full['damping_only'] == 0.


def test_partner_sharing():
    row = np.array([0, 1, 1, 2, 3])
    k = np.array([2., 2., 4., 4., 2.])
    start = np.full(4, 10.)
    amount = np.array([1., 1., 3., 3., 1.])
    # Allocations to H0 and H2 are both halved. On S1 the hard partner
    # receives 3/4 and just misses the mark. H3 is guarded.
    trial = np.array([4., 4., 4., 5.])
    capacity = np.array([.5, 0., .5, 0.])
    expected = np.array([.1, .05, 0., .2])
    guard = np.array([.1, .05, 0., 0.])
    args = (4, row, k, np.maximum(3., k), amount, start, trial, capacity)
    weights = profiles.profile_weights(*args, expected, guard)
    np.testing.assert_allclose(weights['legacy'], expected)
    np.testing.assert_allclose(weights['linear'], guard)
    np.testing.assert_allclose(weights['undamped'], [.5, .25, 0., 0.])
    np.testing.assert_allclose(weights['symmetric'], [1./6, 1./12, 0., 0.])
    for bad in (expected/2, expected*1.02):
        with pytest.raises(ValueError):
            profiles.profile_weights(*args, expected, bad)


def test_payload(tmp_path):
    a, b = tmp_path/'a', tmp_path/'b'
    raw = '<event>\n1 2 3\n#aMCatNLO 2 DR1 1.0 0.0\n<scales x="5"/>\n</event>\n'
    a.write_text(raw)
    b.write_text(raw.replace('1.0', '0.9'))
    profiles.inspect_match(a, b)
    for bad in (raw.replace('5','7'), raw*2, raw[:-4], raw.replace('1 2 3', '3 2 1')):
        b.write_text(bad)
        with pytest.raises(ValueError):
            profiles.inspect_match(a, b)


def test_response():
    born = np.array([2., .1, 1.])
    soft = np.array([3., .4, 1.])
    p = np.array([.25, .5, .1])
    np.testing.assert_allclose(coupling.response(1., soft, born, 1., p), [.25, .2, .1])
    np.testing.assert_allclose(coupling.response(.5, soft, born, 1., .5*p),
                               [.0625, .0625, .025])
    power, err = coupling.power(p, p/4)
    assert power == 2. and err == 0.


def test_cards():
    template = dict(campaign.commands('dy', Path('out'), 2, None))['full']
    for case in sources.profile_cases('dy'):
        commands = case.commands(template)
        for key, value in (('guard', 'True'), ('damping', 'True'),
                           ('profile', str(case.profile)), ('mode', str(case.mode))):
            assert commands.count(f'set run_card deltar_{key} {value}') == 1
        assert 'set run_card folding 2 2 1' in commands
        assert case.fks()['MCExplicitKLSum'] == '.true.'
    assert 'set run_card deltar_guard False' in sources.pairing_case().commands(template)
    configs = {c.name: c for c in sources.combined_cases()}
    for base, case in zip(['combined', 'combinedrun'], sources.confirmation_cases()):
        expected = configs[base]
        assert case.seed != expected.seed and case.n == 200000
        assert sources.replace(case, seed=expected.seed, n=expected.n, name=base) == expected


def test_jet_only_trace_has_no_single_parton_spectrum(tmp_path, monkeypatch):
    def fake(trace_path, folder, proc, tag, regional, audits):
        assert proc == 'jet'
        r = dict(negH=3, negOrdinaryS=2, negV=0, V=0, run=tag)
        return r, [], [], [r], r, [r]

    monkeypatch.setattr(signs, 'study', fake)
    monkeypatch.setattr(sys, 'argv', ['analyse_signs.py', 'traces', 'files', 'controls',
                                      str(tmp_path), '--jet-confirm'])
    signs.main()
    assert not (tmp_path/'sign_kinematics.csv').exists()
    for name in ('composition', 'origins', 'hard_shares', 'migration'):
        lines = (tmp_path/(name+'.csv')).read_text().splitlines()
        assert len(lines) == 3
        assert 'repinspect' in lines[1] and 'repdirect' in lines[2]


@pytest.mark.parametrize('flag,tags', [
    ('--angular', ('angle05', 'angle025', 'joint05', 'joint025')),
    ('--angular-repeat', ('angle05', 'joint025')),
])
def test_angular_trace_sources(flag, tags, tmp_path, monkeypatch):
    visits = []

    def fake(trace_path, folder, proc, tag, regional, audits):
        assert proc == 'top' and regional is not None
        assert trace_path == Path('traces')/('top_'+tag)/'trace.npz'
        assert folder == Path('controls' if tag.startswith('angle') else 'files')
        visits.append(tag)
        r = dict(negH=3, negOrdinaryS=2, negV=0, V=0, run=tag)
        return r, [r], [], [r], r, []

    monkeypatch.setattr(signs, 'study', fake)
    monkeypatch.setattr(sys, 'argv', ['analyse_signs.py', 'traces', 'files', 'controls',
                                     str(tmp_path), flag])
    signs.main()
    assert tuple(visits) == tags

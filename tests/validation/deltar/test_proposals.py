"""Exact small examples for the mass, conditioning and sign-choice checks."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_proposals import BOUNDS, blocks, estimates, proposals
from check_row_sampling import summary


def trial(hit, j, hminus, sminus=0, transfer=0):
    vals = [0, hminus, 0, sminus, 0]
    after = [0, hminus-transfer, 0, sminus, 0]
    return [2, hit, j, j-2*(hminus+sminus), j-2*transfer, *vals, *after]


def test_read_rejects_early_stream_switch(tmp_path):
    data = np.array([trial(0, .5, 0), trial(1, 1, .5)])
    np.savetxt(tmp_path/'mint_audit.dat', [[2., 1.]])
    file = tmp_path/'sign_proposals.dat.gz'
    np.savetxt(file, data)
    np.testing.assert_array_equal(proposals(tmp_path, tmp_path, 1)[1], [False, True])
    data[0, 0] = 1
    np.savetxt(file, data)
    with pytest.raises(ValueError, match='switched streams'):
        proposals(tmp_path, tmp_path, 1)


def test_conditional_sign_test():
    x = summary([0, .5, 1], [0, 1, 1])
    assert x['negative'] == 2 and x['expectation'] == .5
    assert x['pull'] == pytest.approx(1)
    assert summary([1], [1])['pull'] == ''
    with pytest.raises(ValueError, match='impossible'):
        summary([0, 1], [1, 0])


def test_scalar_hit_estimator():
    a = np.array([trial(0, .5, 0), trial(1, 2, 1, transfer=.5), trial(1, .5, 0, .25)])
    x = blocks(a)
    assert len(x) == 2
    clipped, doubled, *_, ideal = estimates([x], class_shifts=True)
    assert clipped['neg'] == pytest.approx(.75/2)
    assert clipped['projected'] == pytest.approx(.5/1.5)
    assert clipped['shift'] == clipped['shift_error'] == 0
    assert clipped['other_H_shift'] == clipped['other_H_shift_error'] == 0
    assert clipped['other_H'] == pytest.approx(.5/2)
    assert ideal['neg'] == pytest.approx(1.25/3)
    assert ideal['projected'] == pytest.approx(.75/2)
    assert ideal['neg'] == doubled['neg']
    assert ideal['shift_error'] > 0
    assert ideal['other_H_shift'] == pytest.approx(1/3-.5/2)
    assert ideal['other_H_shift_error'] > 0
    assert ideal['shift'] == pytest.approx(ideal['other_H_shift'] + ideal['other_S_shift'])
    np.testing.assert_allclose(ideal['shift'], ideal['neg']-clipped['neg'])


def test_hit_counts_set_mixture_and_virtual_stays_fixed():
    a = np.array([trial(1, 4, 0), trial(1, 1, 0)])
    v = np.array([[1, 1, 6, -6, 6, *([0, 0, 0, 0, 6]*2)]])
    for result in estimates([blocks(a), blocks(v)]):
        assert result['V'] == pytest.approx(1/3)
        assert result['neg'] == result['projected'] == result['V']
        assert result['drop'] == 0
        assert abs(result['drop_error']) < 1e-10


def test_raised_grid_units_and_paired_error():
    """A replay records f/(8U). Converting both masses and bounds is essential."""
    # Four independent blocks, the first containing a rejected proposal.
    # The first two hits overflow the original bound. All ratios are in
    # units of the bound *used to generate* the fresh stream.
    rows = np.array([trial(0, .2, .1), trial(1, 2., 1.5, transfer=.2),
                     trial(1, .4, .1), trial(1, .1, 0., .02), trial(1, .09, .05)])
    by_bound = blocks(rows, np.asarray(BOUNDS)/8.)
    one, _, _, eight, _, ideal = estimates([by_bound], class_shifts=True)

    def independent(target):
        # Direct hit law, evaluated once per proposal, before forming blocks.
        hit = np.minimum(1., rows[:, 2]*8./target) if np.isfinite(target) else rows[:, 2]
        parts = np.stack([hit, hit*(rows[:, 5:10].sum(1)/rows[:, 2])], axis=1)
        mass, neg = np.vstack([parts[:2].sum(0), parts[2:]]).T
        f = neg.sum()/mass.sum()
        return f, (neg-f*mass)/mass.mean()

    first, psi = independent(1)
    assert one['neg'] == pytest.approx(first)
    for target, item in [(8, eight), (np.inf, ideal)]:
        value, response = independent(target)
        assert item['neg'] == pytest.approx(value)
        assert item['error'] == pytest.approx(response.std(ddof=1)/2)
        assert item['shift_error'] == pytest.approx((response-psi).std(ddof=1)/2)
        assert item['shift'] == pytest.approx(item['other_H_shift'] + item['other_S_shift'])
    assert one['neg'] != eight['neg'] != ideal['neg']


def test_envelope_check_requires_distinct_seeds_and_unit_identity(tmp_path):
    from check_envelopes import verify

    jobs = [tmp_path/key for key in ('original', 'reference', 'raised')]
    for i, path in enumerate(jobs):
        sub = path/'SubProcesses'
        channel = sub/'P0'/'GF1.0'
        channel.mkdir(parents=True)
        (sub/'nevents_unweighted').write_text('P0/GF1.0/events.lhe 1\n')
        (channel/'log.txt').write_text(f'Ranmar initialization seeds 12 {int(i==2)}\n')
        for name in ('events.lhe', 'mint_audit.dat'):
            (channel/name).write_text('nominal' if i != 2 else 'regenerated')
    verify(*jobs)
    (channel/'log.txt').write_text('Ranmar initialization seeds 12 0\n')
    with pytest.raises(ValueError, match='repeated'):
        verify(*jobs)
    (channel/'log.txt').write_text('Ranmar initialization seeds 12 1\n')
    for name in ('events.lhe', 'mint_audit.dat'):
        file = jobs[1]/'SubProcesses/P0/GF1.0'/name
        file.write_text('changed')
        with pytest.raises(ValueError, match='nominal'):
            verify(*jobs)
        file.write_text('nominal')


@pytest.mark.parametrize('change', ['split', 'reject', 'sign', 'residual', 'flipped'])
def test_malformed_proposals(change):
    a = np.array([trial(1, 1.25, .5), trial(1, 1., 0)])
    if change == 'split':
        a[1, 0] = 1
    elif change == 'reject':
        a[0, 1] = 0
    elif change == 'sign':
        a[0, 3] *= -1
    elif change == 'flipped':
        a[1, 1] = 0
    else:
        a[:, 0] = 1
    with pytest.raises(ValueError):
        blocks(a)

"""The summary page must count disjoint classes and label the reference for each change."""
from io import BytesIO
from pathlib import Path
import sys

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import benchmark_signs as data


def record(sh, w, label=''):
    return f'<event>\n 4 0 {w} 10 0 0\n#aMCatNLO {sh} 0 {label}\n</event>\n'.encode()


def test_signs_and_radiative_complement():
    text = (record(1, 2, 'DR3 0 1') + record(1, -2, 'DR3 0 1') +
            record(2, '2D0', 'DR3 1 3') + record(2, '-2D0', 'DR3 2 42'))
    n, neg = data.tally(BytesIO(text), True)
    assert [n[k] for k in data.CLASSES] == [2, 2, 0, 1, 1, 4]
    assert [neg[k] for k in data.CLASSES] == [1, 1, 0, 0, 1, 2]
    assert data.fraction(neg['V'], n['V']) is None
    assert data.fraction(neg['W'], n['W']) == 0.
    assert data.fraction(neg['S'], n['all']) == 25.
    assert data.fraction(neg['S'], n['S']) == 50.
    n, neg = data.tally(BytesIO(record(2, -1) + record(1, 1)), False)
    assert (n['H'], neg['H'], n['S'], neg['S'], neg['all']) == (1, 1, 1, 0, 1)


@pytest.mark.parametrize('raw,local', [
    (record(2, 1), True), (record(1, 1, 'DR3 0 1'), False),
    (record(1, 1, 'DR1 1 1'), False), (record(2, 1, 'DR3 0 1'), True),
    (record(1, 1, 'DR3 1 1'), True), (record(2, -1, 'DR3 2 NaN'), True),
    (record(1, 1, 'DR3 0 1 DR3 0 1'), True), (record(3, 1), False),
    (record(1, 0), False), (record(1, '-inf'), False), (record(1, -1)+record(2, 2), False),
    (record(1, -1).split(b'</event>')[0], False), (b'<event>\n', False),
    (record(1, 1).replace(b'#aMCatNLO', b'#invalid'), False),
    (record(1, 1, '\n#aMCatNLO 1 0'), False), (record(2, 1, 'DR3 1'), True),
])
def test_reject_invalid_records(raw, local):
    with pytest.raises(ValueError):
        data.tally(BytesIO(raw), local)


def test_adjacent_and_labeled_comparisons():
    rows = []
    for i, rate in enumerate([9., 6., 2., 3., .5]):
        rows.append(dict(process='dy', method=data.METHODS[i], H_rate_pct=rate,
                         S_rate_pct=rate if i != 4 else None, V_rate_pct=None,
                         all_rate_pct=rate))
    data.contrasts(rows)
    assert [r['change_baseline'] for r in rows] == [None, 'MC@NLO', 'Delta', 'Delta', 'DeltaR']
    assert [r['all_step_pp'] for r in rows] == [None, -3., -4., 1., -2.5]
    assert [r['all_change_pp'] for r in rows] == [None, -3., -4., -3., -2.5]
    assert [r['all_vs_equally_folded_Delta_pp'] for r in rows] == [None, None, None, -3., -1.5]
    assert rows[-1]['S_change_pp'] is None
    assert all(r['V_step_pp'] is None for r in rows)
    with pytest.raises(ValueError, match='duplicate'):
        data.contrasts(rows + rows[:1])


def test_rate_before_unweighting_uses_absolute_denominator(tmp_path):
    res = tmp_path/'res_1.txt'
    res.write_text('A channel: 4 +- 2\nTotal:\n 2.0e+1 +- 0.2 (1%)\n 1.5e+1 +- 0.3 (2%)\n')
    summary = data.rate_integrals(tmp_path)
    assert summary == dict(I_pb=15., dI_pb=.3, J_pb=20., dJ_pb=.2, step1_rate_pct=12.5)
    res.write_text('Total:\n 10 +- 1\n 20 +- 1\n')
    with pytest.raises(ValueError, match='invalid signed'):
        data.rate_integrals(tmp_path)


def test_stream_count_and_virtual_guard(tmp_path):
    (tmp_path/'nevents_unweighted').write_text('P0/GF1/events.lhe 2\nP0/GF2/events.lhe 0\n')
    path = tmp_path/'P0/GF1/mint_audit.dat'
    path.parent.mkdir(parents=True)
    path.with_name('events.lhe').write_text('<event>\n 4 0 1D0\n</event>\n<event>\n 4 0 -1\n</event>\n')
    path.write_text('2 .5\n2 .2\n')
    assert data.check_hits(tmp_path, 2, 1)['corrected_rate_pct'] == 50
    path.write_text('2 .5\n2 3D0\n')
    out = data.check_hits(tmp_path, 2, 1)
    assert out == dict(above_bound=1, above_bound_neg=1, lost_abs_pct=50.,
                       lost_neg_pct=50., corrected_rate_pct=75., corrected_se_pct=37.5)
    path.write_text('2 3\n2 .1\n')
    assert data.check_hits(tmp_path, 2)['corrected_rate_pct'] == 25
    with pytest.raises(ValueError, match='after merging'):
        data.check_hits(tmp_path, 2, 2)
    path.write_text('2 nan\n2 .1\n')
    with pytest.raises(ValueError, match='invalid'):
        data.check_hits(tmp_path, 2)
    path.write_text('2 .5\n2 .2\n')
    with pytest.raises(ValueError, match='hits'):
        data.check_hits(tmp_path, 1)
    path.write_text('2 .2\n1 .6\n')
    with pytest.raises(ValueError, match='residual'):
        data.check_hits(tmp_path, 2)

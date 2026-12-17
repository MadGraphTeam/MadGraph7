import copy
import json
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import survival as s
from make_lhe import fmt_scale
from parse_probe import survival
import patch_probe as probe


def test_production_anchors():
    root = Path(__file__).resolve().parents[5]/'Template/NLO/SubProcesses'
    for file, patch in [('deltar_local.f', probe.patch_local), ('write_event.f', probe.patch_write),
                        ('fks_singular.f', probe.patch_fks), ('weight_lines.f', probe.patch_lines)]:
        text = (root/file).read_text()
        patched = patch(text)
        assert patched != text
        if file == 'deltar_local.f':
            assert patched.index("error stop 'DeltaR: lost signed weight'") < patched.index(probe.OVERRIDE.strip())
            assert 'production hazard not reproduced' in patched
        with pytest.raises(SystemExit):
            patch(patched)


def test_sum_marks_before_product_and_strict_tie():
    marks = [(1, 2.0, .2), (1, 1.0, .4), (2, 4., .5)]
    assert survival(0, marks) == pytest.approx(.2)
    assert survival(1, marks) == pytest.approx(.4)
    assert survival(2, marks) == .5
    assert survival(4, marks) == 1.
    assert survival(0, marks+[(1, 3., .4)]) == 0.
    assert survival(0, []) == 1.


def test_group_reference_and_repeated_trials():
    t = np.array([0., 1., 2., 3.])
    ref = np.array([[0., 1.], [1., 3.], [1., 1.]])
    cont = np.array([[0., 0.], [2., 2.], [0., .5]])
    q0 = np.array([1., 2., 1.])
    sv = np.ones((3, 3, 2, 4))
    sv[:, 2, :, :3] = np.array([.1, .4, .8])[:, None, None]
    terms = s.split_difference(t, q0, sv, ref, cont)
    # For the first Born the native rate at q0 is one and the new
    # continuation always stays empty. The direct native rate at 0 is 1/2.
    np.testing.assert_allclose(terms['rate_part'][:, 0], [-.9, 0, -.1])
    np.testing.assert_allclose(terms['restart_part'][:, 0], [.5, 0, .5])
    assert not np.any(terms['restart_part'][:, 2:])
    a = s.cdf(t, ref)
    b = s.cdf(t, cont)
    calc = s.scores(sv, a, a, b, b, a)
    np.testing.assert_allclose(calc['change_damp'], terms['rate_part']+terms['restart_part'])
    assert not np.any(calc['change_common'])
    assert not np.isclose(calc['shower_damp'][:, 0].mean(), .5*np.mean([.1, .4, .8]))
    np.testing.assert_allclose(s.cdf(t, np.repeat(ref, 8, axis=1)), a)
    mean, se = s.average(calc['change_damp'])
    assert mean[0] == pytest.approx(0.)
    assert se[0] == pytest.approx(.4/np.sqrt(3))
    with pytest.raises(ValueError, match='continuation'):
        s.split_difference(t, q0, sv, ref, ref)


def example():
    checks = dict(n_lhe=2, n_records=2, weights_equal=True, all_positive=True, unused_records=0,
                  production_variant=1, nonmonotone_lists=0, lists_not_one_at_6500=0,
                  max_survival_recompute_err=2.e-16, max_exponent_recompute_relerr=1.e-15,
                  max_t0_vs_empty_err=0.)
    sv = np.ones((2, 3, 2, len(s.TGRID)))
    sv[..., :-1] = .5
    return [checks, sv, np.array([1., 2.]), sv[:, 0, :, 0].copy(), np.array(s.TGRID), ['a', 'b']]


@pytest.mark.parametrize('key,value', [('weights_equal', False), ('n_lhe', 1), ('n_records', 3),
                                       ('unused_records', 1), ('production_variant', 0),
                                       ('max_survival_recompute_err', np.nan),
                                       ('max_exponent_recompute_relerr', 1.e-3)])
def test_guard_check_file(key, value):
    args = example()
    s.validate(*args)
    args[0][key] = value
    with pytest.raises(ValueError):
        s.validate(*args)


def test_guard_survival():
    for j in range(6):
        args = copy.deepcopy(example())
        if j == 0:
            args[1][0, 0, 0, 20] = -0.1
        elif j == 1:
            args[1][0, 0, 0, 20] = np.nan
        elif j == 2:
            args[1][1, 2, 0, 7:-1] = .51  # changes below q0
        elif j == 3:
            args[1][0, 0, 0, -1] = .999
        elif j == 4:
            args[3][1, 0] = .8
        else:
            args[5][1] = 'a'
        with pytest.raises(ValueError):
            s.validate(*args)


def test_replica_integrity(tmp_path):
    root = tmp_path/'py'
    root.mkdir()
    lhe, trial = tmp_path/'ref.lhe', root/'ref_1001.csv'
    lhe.write_text('input')
    data = np.array([[0, 1, -1, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 5],
                     [1, 1, 2, 1, 0, .5, .5, 2, 1, 1, 0, 0, 0, 5]])
    def run():
        return s.read_trials(root, 'ref', 2, 1001, 1)
    def write(d):
        np.savetxt(trial, d, delimiter=',', header='header')
        rec = dict(lhe=s.sha(lhe), csv=s.sha(trial), seed=1001, variant='base', binary='ABC')
        trial.with_suffix('.json').write_text(json.dumps(rec))
    write(data)
    t, q, *_ = run()
    assert t.ravel().tolist() == [0., 2.]
    assert q.ravel().tolist() == [0., .5]
    lhe.write_text('other')
    with pytest.raises(ValueError, match='record'):
        run()
    for i in (0, 1, 2, 7, 8):
        altered = data.copy()
        altered[1, i] = 0.
        write(altered)
        with pytest.raises(ValueError):
            run()
    with pytest.raises(ValueError, match='replica set'):
        s.read_trials(root, 'ref', 2, 1001, 2)


@pytest.mark.parametrize('q', [0., 1., 2.**.5*1.5, 2.**.5*4.8, .3, 80.4])
def test_scale_roundtrip(q):
    assert float(fmt_scale(q)) == pytest.approx(q, rel=5.e-8)

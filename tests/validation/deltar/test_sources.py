"""Contracts for the source study and its paired statistics."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse
import analyse_sources as study
import campaign
import replicas
import sources


@pytest.mark.parametrize('process', ['dy', 'higgs', 'top'])
def test_independent_controls(process):
    base = dict(campaign.commands(process, Path('out'), 2, None))['full']
    params = Path(__file__).resolve().parents[3]/'Template/NLO/Cards/FKS_params.dat'
    default = params.read_text()
    assert '#MCVirtualInS\n.false.' in default
    cases = list(sources.cases(process))
    assert len({c.name for c in cases}) == len({c.seed for c in cases}) == len(cases)
    for case in cases:
        commands = case.commands(base, n=400)
        assert commands.count('set run_card nevents 400') == 1
        assert commands.count('set run_card deltar_cap 0') == 1
        for field in ['deltar_mode', 'deltar_damping', 'folding', 'born_spreading']:
            assert sum(c.startswith('set run_card ' + field + ' ') for c in commands) == 1
        assert f'set run_card deltar_damping {case.damping}' in commands
        assert f'set run_card deltar_mode {case.mode}' in commands
        card = sources.edit_fks(default, case.fks())
        for key, val in case.fks().items():
            assert f'#{key}\n{val}\n' in card
        if case.in_s:
            assert case.virtual_min != 1.
        if case.mode == 1:
            assert case.name.endswith('inspect')
    with pytest.raises(ValueError):
        sources.edit_fks(default, {'missing': '1'})


def test_predictions_and_savings(tmp_path):
    path = tmp_path/'test.lhe'
    path.write_text('#aMCatNLO 1 DR1 .2 0\n#aMCatNLO 2 DR1 0 0\n#aMCatNLO 1\n')
    keep, untagged = study.marks(path, dict(w=np.ones(3)))
    np.testing.assert_allclose(keep, [.2, 0, 1])
    np.testing.assert_array_equal(untagged, [False, False, True])
    with pytest.raises(ValueError):
        study.marks(path, dict(w=np.ones(4)))
    assert study.downstream(.25, 0) == .75
    assert study.downstream(.08, .08) == 0
    assert study.downstream(.08, .09) < 0
    with pytest.raises(ValueError):
        study.downstream(.25, .5)


def test_replicas_are_grouped_by_hard_event():
    event = dict(ievt=np.arange(4), w_lhe=np.array([10., 10., -10., 10.]),
                 isorh=np.ones(4), status=np.zeros(4))
    event['w'] = event['w_lhe']
    for variable in study.observables('top'):
        event[variable] = np.ones(4)
    # Copying a shower cannot improve the uncertainty on the hard sample.
    info = dict(dJ=0., J=10.)
    def single(n):
        return next(replicas.collect('top', 'test', event, info, [event.copy() for _ in range(n)],
                                     k=np.full(4, .75)))
    a, b = single(1), single(12)
    assert a['pb'] == b['pb'] == 5
    assert a['error_pb'] == b['error_pb'] == 5
    assert a['percent'] == b['percent'] == -25
    assert a['error_percent'] == b['error_percent'] == 0
    assert a['error_difference'] == b['error_difference'] == 0
    # Preserve negative bins rather than clipping them in plots or tests.
    m, cov = analyse.moments(np.array([[-1.], [-3.]]), 0.)
    assert m[0] == -2 and cov[0,0] == 1
    with pytest.raises(ValueError):
        study.compare((np.ones(1), np.zeros((1, 1))), (np.zeros(1), np.zeros((1, 1))))

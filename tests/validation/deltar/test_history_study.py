"""Tests of conditional overshoot estimates and history configurations."""
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from analyse_histories import audit, conditional_shift, records
from sources import history_cases, edit_fks


def test_overshoots_are_conditioned_on_the_stream():
    # One overshoot in each stream. Equal reweighting of a whole stream
    # must not change its normalization or any constant observable.
    group = np.array([0, 0, 1, 1])
    ratio = np.array([1., 3., 2., 2.])
    y = np.array([[0., 2.], [1., 2.], [4., 7.], [6., 7.]])
    change, error = conditional_shift(y, group, ratio)
    np.testing.assert_allclose(change, [1/8, 0])
    # The two influences in the first stream are +1/8 and -1/8.
    np.testing.assert_allclose(error, [1/16, 0])
    change, error = conditional_shift(y, group, np.ones(4))
    assert not np.any(change) and not np.any(error)


def test_recover_shuffled_strata_and_reject_bad_input(tmp_path):
    base = tmp_path / 'SubProcesses'
    lines = []
    for k in (1, 2):
        d = base / 'P0_a' / f'GF1.0_{k}'
        d.mkdir(parents=True)
        (d / 'mint_grids').write_text('grid')
        (d / 'events.lhe').write_text(f'<event>\n{k}\n</event>\n')
        (d / 'mint_audit.dat').write_text(f'2 {k}\n')
        lines.append(f'P0_a/GF1.0_{k}/events.lhe 1 1 1\n')
    (base / 'nevents_unweighted').write_text(''.join(lines))
    merged = tmp_path / 'events.lhe'
    merged.write_text('<event>\n2\n</event>\n<event>\n1\n</event>\n')
    info = dict(n=2, over_novi=1, over_virt=0)
    group, r = audit(tmp_path, merged, info, 0)
    assert list(group) == [0, 0] and list(r) == [2., 1.]
    with pytest.raises(ValueError, match='counters'):
        audit(tmp_path, merged, dict(info, over_novi=0), 0)
    (d / 'mint_grids').write_text('other')
    with pytest.raises(ValueError, match='split grids'):
        audit(tmp_path, merged, info, 0)
    merged.write_text('<event>\n2\n')
    with pytest.raises(ValueError, match='truncated event'):
        list(records(merged))


def test_independent_history_controls():
    top = {c.name: c for c in history_cases('top')}
    dy = {c.name: c for c in history_cases('dy')}
    assert dy['kref'].seed == dy['row'].seed
    assert len({c.seed for c in top.values()}) == len(top)
    assert top['rowflowsafe'].fks() == top['rowflow'].fks()
    assert top['rowflowslice'].fks() == dict(top['rowflow'].fks(), MCHistoryScaleFolds='2')
    assert top['row'].fks() == dict(top['kref'].fks(), MCGroupHistoryRows='.true.')
    assert top['flow'].fks() == dict(top['kref'].fks(), MCSumHistoryFlows='.true.')
    default = (Path(__file__).resolve().parents[3]/'Template/NLO/Cards/FKS_params.dat').read_text()
    for case in [*top.values(), *dy.values()]:
        assert case.kl and case.fold and not case.in_s and not case.hel_sum
        for key, val in case.fks().items():
            assert f'#{key}\n{val}\n' in edit_fks(default, case.fks())


def test_paired_negative_fractions():
    from analyse_paired import row_drop, transfer_drop

    # Two points each have |w| = 1. The second contains equal, opposite
    # terms. Collapsing identical labels there removes its entire mass.
    drop, error = row_drop(np.array([1., 0.]), np.array([0., 1.]))
    assert drop == .25 and error == .25
    with pytest.raises(ValueError):
        row_drop(np.array([1., 0.]), np.array([.2, 0.]))
    assert row_drop(np.array([.2, .3]), np.zeros(2)) == (0, 0)
    assert transfer_drop(np.array([1., 0., 0.]), np.array([0., 0., 1.]))[0] == 1/3
    assert transfer_drop(np.array([1., 0., 0.]), np.ones(3)) == (0, 0)


def test_virtual_control_changes_only_stream_choice_and_bound():
    from check_virtual_envelope import isolate
    grid = 'MAX 0.1 0.2\nMAX 1.25\nSUM 200.0 6.5 4.5 3.5 1.21 0.11\nIDE 13\nVSU 0\n'
    changed, target = isolate(grid, 8)
    assert target == 1.21
    assert changed == grid.replace('1.25', '10').replace('200.0', '0')
    for bad in [grid.replace('1.21', '0'), grid.replace('MAX 1.25', 'MAX 1.25 1.3')]:
        with pytest.raises(ValueError):
            isolate(bad, 8)
    with pytest.raises(ValueError):
        isolate(grid, 0)


@pytest.mark.parametrize('name', ['MCVirtualEnvelopeFactor', 'MCOrdinaryEnvelopeFactor'])
def test_factor_is_unity_by_default(name):
    card = (Path(__file__).resolve().parents[3]/'Template/NLO/Cards/FKS_params.dat').read_text()
    assert f'#{name}\n1.0d0\n' in card
    assert f'#{name}\n8\n' in edit_fks(card, {name: '8'})


@pytest.mark.skipif(not shutil.which('gfortran'), reason='Fortran compiler unavailable')
def test_fks_envelope_parameters_are_independent(tmp_path):
    """Run the production reader, including reloading an older card."""
    source = Path(__file__).resolve().parents[3]/'Template/NLO/SubProcesses/FKSParams.f90'
    (tmp_path/'orders.inc').write_text('integer, parameter :: nsplitorders=2\n')
    (tmp_path/'check.f90').write_text("""
program check
  use FKSParams
  implicit none
  call FKSParamReader('factors.dat',.false.,.true.)
  if (MCOrdinaryEnvelopeFactor/=4d0.or.MCVirtualEnvelopeFactor/=8d0) error stop 'values'
  call FKSParamReader('legacy.dat',.false.,.true.)
  if (MCOrdinaryEnvelopeFactor/=1d0.or.MCVirtualEnvelopeFactor/=1d0) error stop 'reset'
  print *, 'reader ok'
end program
""")
    (tmp_path/'legacy.dat').write_text('#NHelForMCoverHels\n4\n')
    subprocess.run(['gfortran', '-I.', str(source), 'check.f90', '-o', 'check'], cwd=tmp_path, check=True)
    card = tmp_path/'factors.dat'
    card.write_text('#MCOrdinaryEnvelopeFactor\n4\n#MCVirtualEnvelopeFactor\n8\n')
    p = subprocess.run(['./check'], cwd=tmp_path, capture_output=True, text=True, check=True)
    assert 'reader ok' in p.stdout
    for name in ('MCOrdinaryEnvelopeFactor', 'MCVirtualEnvelopeFactor'):
        for bad in ('0.75', 'NaN', 'Infinity'):
            card.write_text(f'#{name}\n{bad}\n')
            p = subprocess.run(['./check'], cwd=tmp_path, capture_output=True, text=True)
            assert p.returncode != 0 and name in p.stderr+p.stdout

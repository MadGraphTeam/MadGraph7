"""Contracts for the virtual-helicity comparison on synthetic run directories."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import analyse_helicities as hel
import sources


def write_logs(directory, case, jobs=(2, 2, 3), switched=None):
    directory.mkdir(parents=True)
    for step, n in enumerate(jobs):
        on = case.hel_sum and step > 0 if switched is None else switched
        job = (f'  > MCSumVirtualHelicities    =  {"T" if case.hel_sum else "F"}\n' +
               (hel.SWITCH + '\n' + hel.NO_MC + ': HelForMCoverHels=-1\n' if on else ''))
        (directory / f'alllogs_{step}.html').write_text(job*n)


def write_grid(export, channel, values, hel_sum, vsu='VSU 1 1 4 1. 2. 3. 4.'):
    path = export / 'SubProcesses/P0_gg_ttx' / channel / 'mint_grids'
    path.parent.mkdir(parents=True)
    path.write_text(f' AVE 0. 1.\n SUM {" ".join(map(str, values))}\n'
                    f' QSM {" ".join(".1" for _ in values)}\n' +
                    ('IDE 14\n' if hel_sum else '') + f' {vsu}\n')


def test_cases_share_seed_and_differ_only_by_helicity_sum():
    for proc in ('top', 'jet'):
        ref, alt = sources.helicity_cases(proc)
        assert (ref.name, alt.name, ref.hel_sum, alt.hel_sum) == ('helref', 'helsum', False, True)
        assert ref.seed == alt.seed and ref.n == alt.n
        assert ref.fks() == dict(alt.fks(), MCSumVirtualHelicities='.false.')
        assert alt.fks()['MCSumVirtualHelicities'] == '.true.'


def test_switch_only_after_training(tmp_path):
    ref, alt = sources.helicity_cases('top')
    write_logs(tmp_path / 'ref', ref)
    write_logs(tmp_path / 'alt', alt)
    assert hel.switches(tmp_path / 'ref', ref)['switched2'] == 0
    row = hel.switches(tmp_path / 'alt', alt)
    assert (row['switched0'], row['switched1'], row['switched2']) == (0, 2, 3)
    assert row['no_mc_hel2'] == row['jobs2'] == 3
    for name, case, on in [('early', alt, True), ('off', alt, False), ('wrong', ref, True)]:
        write_logs(tmp_path / name, case, switched=on)
        with pytest.raises(ValueError):
            hel.switches(tmp_path / name, case)
    with pytest.raises(ValueError):
        hel.switches(tmp_path / 'ref', alt)


def test_residual_from_unsplit_channels(tmp_path):
    values = [10., 7., .1, .2, 2., 1.] + [0.]*32
    write_grid(tmp_path, 'GF1.0', values, True)
    write_grid(tmp_path, 'GF2.0', [2*v for v in values], True)
    write_grid(tmp_path, 'GF2.0_1', [100*v for v in values], True)  # split copy, ignored
    channels = hel.grids(tmp_path)
    assert sorted(channels) == ['SubProcesses/P0_gg_ttx/GF1.0', 'SubProcesses/P0_gg_ttx/GF2.0']
    out = hel.residual(channels, True)
    assert out['channels'] == 2 and out['virt_residual_pb'] == 6. and out['grid_J'] == 36.
    assert np.isclose(out['virt_residual_error_pb'], np.sqrt(2)*.1)
    assert np.isclose(out['virt_residual_share'], 1/6)
    with pytest.raises(ValueError):
        hel.residual(channels, False)  # marker of the summed grid
    with pytest.raises(ValueError):
        hel.grids(tmp_path / 'missing')

"""DeltaR (IDE 16) grid marker: format, split-grid combination and the
Fortran/run.inc contract. Set DELTAR_GRID_CHANNEL to a step-2 channel of a
rebuilt export to also run the generation checks of check_deltar_grid.py."""
import os
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))
import check_deltar_grid as grid

MINT = ROOT / 'Template/NLO/SubProcesses/mint_module.f90'
RUN_INC = ROOT / 'Template/NLO/Source/run.inc'
SETTINGS = {'mode': 2, 'strength': 0.3, 'cap': 1.0, 'qfactor': 2.5, 'trials': 4,
            'damping': True, 'guard': True, 'profile': 3}
GRID = ('AVE 0.0 1.0\nMAX 2.0 3.0\nSUM 1.0 2.0\nQSM 0.1 0.2\nSPE 10 3 4\nAVE 0.5 0.6\n'
        'AVE 0.0 1.0\nMAX 2.0 3.0\nSUM 1.0 2.0\nQSM 0.1 0.2\nSPE 10 3 4\nAVE 0.5 0.6\n'
        'IDE 15\nIDE 11 2\nPOL 1\nPOL 1.0 2.0\nVSU 1 1 4 .25 -2 3 4\n')


def test_encoding_round_trip_is_exact():
    values = grid.encode(SETTINGS)
    assert len(values) == 10 and all(-2**31 <= v < 2**31 for v in values)
    assert grid.decode(values) == {k: SETTINGS[k] for k in grid.FIELDS}
    # Integer-only rows survive the split combiner's float round trip.
    assert [int(round(float(v))) for v in values] == values


def test_marker_position_and_edits():
    values = grid.encode(SETTINGS)
    marked = grid.with_marker(GRID, values)
    rows = marked.splitlines()
    assert rows[rows.index('IDE 11 2') + 1].startswith('IDE 16 ')
    assert rows[rows.index('IDE 11 2') + 2] == 'POL 1'
    assert grid.read_marker(marked) == values
    assert grid.without_marker(marked) == GRID
    assert grid.with_marker(marked, values) == marked
    with pytest.raises(ValueError):
        grid.read_marker(marked + rows[rows.index('IDE 11 2') + 1] + '\n')


def test_signed_zero_has_one_encoding():
    for field in ('strength', 'cap'):
        assert grid.encode({**SETTINGS, field: -0.}) == grid.encode({**SETTINGS, field: 0.})


@pytest.mark.parametrize('field', grid.FIELDS)
def test_each_alteration_changes_only_its_field(field):
    before = grid.decode(grid.encode(SETTINGS))
    after = grid.decode(grid.altered(grid.encode(SETTINGS), field))
    assert [k for k in grid.FIELDS if before[k] != after[k]] == [field]


@pytest.mark.parametrize('settings, expected', [
    ({}, True), ({'mode': 1}, False), ({'mode': 0}, False),
    ({'strength': 0.0, 'cap': 0.0}, False), ({'strength': 0.0}, True)])
def test_active_transfer(settings, expected):
    assert grid.active({**SETTINGS, **settings}) is expected


def test_run_card_inc_parsing_and_legacy_defaults():
    text = ('      DELTAR_MODE = 2\n      DELTAR_STRENGTH = 3.000000000000000D-01\n'
            '      DELTAR_CAP = 1.000000000000000D+00\n      DELTAR_QFACTOR = 2.500000000000000D+00\n'
            '      DELTAR_TRIALS = 4\n      DELTAR_DAMPING = .TRUE.\n')
    old = grid.run_card_settings(text)
    assert old['legacy'] == ['guard', 'profile'] and old['guard'] and old['profile'] == 0
    new = grid.run_card_settings(text + '      DELTAR_GUARD = .TRUE.\n      DELTAR_PROFILE = 3\n')
    assert new['legacy'] == [] and grid.encode(new) == grid.encode(SETTINGS)


def test_split_grid_combination_keeps_marker(tmp_path):
    pytest.importorskip('madgraph')
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOCmd
    command = object.__new__(aMCatNLOCmd)
    command.stop_for_runweb = True
    marked = grid.with_marker(GRID, grid.encode(SETTINGS)).replace('VSU 1 1 4 .25 -2 3 4\n', '')
    jobs = []
    for split in (1, 2):
        directory = tmp_path / f'all_G1_{split}'
        directory.mkdir()
        (directory / 'mint_grids').write_text(marked)
        (directory / 'grid.MC_integer').write_text('AVE 1 2\n')
        jobs.append({'dirname': str(directory), 'p_dir': 'P0_test', 'channel': '1'})
    (tmp_path / 'all_G1').mkdir()
    command.combine_split_order_grids(jobs)
    combined = (tmp_path / 'all_G1/mint_grids').read_text()
    assert grid.read_marker(combined) == grid.encode(SETTINGS)


def test_fortran_commons_match_run_inc():
    """mint_module.f90 cannot include fixed-form run.inc, so it repeats the
    commons. Names and types must agree with run.inc."""
    source = MINT.read_text()
    body = source[source.index('subroutine deltar_grid_marker'):
                  source.index('end subroutine deltar_grid_marker')]
    commons = dict(re.findall(r'common\s*/(\w+)/\s*(\w+)', body))
    assert set(commons.values()) == {'deltar_' + f for f in grid.FIELDS + ('mode',)}
    kinds = {}
    for kind, names in re.findall(r'(?m)^\s*(integer|double precision|logical)\s*::\s*(.+)$', body):
        kinds.update({n.strip(): kind for n in names.split(',')})
    run_inc = RUN_INC.read_text()
    declared = {name: kind for kind, name in re.findall(
        r'(?mi)^\s+(integer|double precision|logical)\s+(deltar_\w+)\s*$', run_inc)}
    for block, name in commons.items():
        assert re.search(rf'(?mi)^\s+common\s*/{block}/\s*{name}\s*$', run_inc), (block, name)
        assert declared.get(name, '').lower() == kinds[name], name


@pytest.mark.skipif('DELTAR_GRID_CHANNEL' not in os.environ,
                    reason='set DELTAR_GRID_CHANNEL to a rebuilt step-2 channel')
def test_generation_rejects_mismatched_grids():
    grid.verify(Path(os.environ['DELTAR_GRID_CHANNEL']),
                integrate_first=os.environ.get('DELTAR_GRID_INTEGRATE') == '1')

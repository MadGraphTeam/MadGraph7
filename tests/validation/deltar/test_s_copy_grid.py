"""MCSFoldCopies (IDE 17) grid marker: format next to the compound IDE 11..16
rows, split-grid combination, and the check_virtual_grid.py driver run
against a stand-in for ../madevent_mintMC that implements the intended
reader rules. A stand-in with one rule missing must make the driver fail.

Set S_COPY_GRID_CHANNEL to a step-2 channel of a rebuilt export with
MCSFoldCopies 2 or 4 to also run the check on madevent_mintMC itself."""
import os
import stat
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import check_virtual_grid as check
import check_deltar_grid
from sources import edit_fks

# Two channel blocks, then every older marker as written by the grid writer.
DELTAR = check_deltar_grid.encode({'strength': 0.3, 'cap': 1.0, 'qfactor': 2.5, 'trials': 4,
                                   'damping': True, 'guard': True, 'profile': 3})
BLOCK = 'AVE 0.0 1.0\nMAX 2.0 3.0\nSUM 1.0 2.0\nQSM 0.1 0.2\nSPE 10 3 4\nAVE 0.5 0.6\n'
COMPOUND = ('IDE 15\nIDE 14\nIDE 13\nIDE 12\nIDE 11 2\n'
            'IDE 16' + ''.join(f' {v}' for v in DELTAR) + '\n')
GRID = 2 * BLOCK + COMPOUND + 'POL 1\nPOL 1.0 2.0\n'
MARKER = [2, 1, 1, 1]
PARAMS = ('! Copies of the real energy fold.\n#MCHistoryScaleFolds\n2\n'
          f'#{check.FOLD_OPTION}\n2\n! Default :: 1\n')
REQUEST = ('-1 12      ! points, iterations\n'
           '2          ! MINT imode: 0 to set-up grids, 1 to perform integral, 2 generate events\n'
           '1 1 1      ! if imode is 1: Folding parameters for xi_i, y_ij and phi_i\n'
           '0 44716 ! process label and number of events requested for this job\n')

# Reader rules for imode 2 as specified for the Fortran implementation.
READER = r'''#!/usr/bin/env python3
import re, sys
from pathlib import Path
BROKEN = {broken!r}
request = sys.stdin.read()
assert Path('input_app.txt').read_text() == request
copies = int(re.search(r'(?m)^#MCSFoldCopies\n(\S+)', Path('FKS_params.dat').read_text())[1])
folds = [int(v) for v in re.search(r'(?m)^\s*(\d+)\s+(\d+)\s+(\d+)\s.*Folding', request).groups()]
rows = [r.split()[2:] for r in Path('mint_grids').read_text().splitlines()
        if r.split()[:2] == ['IDE', '17']]
def stop(message):
    print('ERROR STOP', message, 'mint_grids, rerun integration'); sys.exit(2)
if len(rows) > 1 and BROKEN != 'duplicate':
    stop('more than one MCSFoldCopies (IDE 17) row in')
if rows and (len(rows[0]) != 4 or not all(re.fullmatch(r'[+-]?\d+', v) for v in rows[0])):
    if BROKEN != 'malformed':
        stop('Malformed MCSFoldCopies (IDE 17) row in')
saved = [int(v) for v in rows[0] if re.fullmatch(r'\d+', v)][:4] if rows else None
if copies == 1:
    if saved is not None and BROKEN != 'off':
        stop('MCSFoldCopies differs from')
    if BROKEN == 'legacy':
        stop('MCSFoldCopies missing from')
elif saved is None:
    if BROKEN != 'missing':
        stop('MCSFoldCopies missing from')
else:
    expected = [copies] + folds
    if any(a != b for i, (a, b) in enumerate(zip(saved, expected)) if 'KEYP'[i] != BROKEN):
        stop('MCSFoldCopies differs from')
print('generated', re.search(r'(?m)^\s*\S+\s+(\d+).*events requested', request)[1], 'events')
'''


def make_channel(root, broken=None, grid=None):
    process = root / 'P0_test'
    channel = process / 'GF1.0'
    channel.mkdir(parents=True)
    reader = process / 'madevent_mintMC'
    reader.write_text(READER.format(broken=broken))
    reader.chmod(reader.stat().st_mode | stat.S_IXUSR)
    (channel / 'FKS_params.dat').write_text(PARAMS)
    (channel / 'input_app.txt').write_text(REQUEST)
    (channel / 'mint_grids').write_text(grid or check.with_fold_marker(GRID, MARKER))
    (channel / 'events.lhe').write_text('kept out of the copies\n')
    return channel


def snapshot(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob('*') if p.is_file()}


def test_marker_follows_compound_rows():
    marked = check.with_fold_marker(GRID, MARKER)
    rows = marked.splitlines()
    ide16 = next(i for i, r in enumerate(rows) if r.startswith('IDE 16 '))
    assert rows[ide16 + 1] == 'IDE 17 2 1 1 1' and rows[ide16 + 2] == 'POL 1'
    assert check.read_fold_marker(marked) == MARKER
    assert check.without_fold_marker(marked) == GRID
    assert check.with_fold_marker(marked, MARKER) == marked
    assert check_deltar_grid.read_marker(marked) == DELTAR
    # Without IDE 16 the row still closes the IDE block.
    plain = 2 * BLOCK + 'IDE 11 4\n'
    assert check.with_fold_marker(plain, [4, 1, 1, 1]).endswith('IDE 11 4\nIDE 17 4 1 1 1\n')
    assert check.read_fold_marker(GRID) is None


@pytest.mark.parametrize('grid', [check.with_fold_marker(GRID, MARKER) + 'IDE 17 2 1 1 1\n',
                                  check.with_fold_marker(GRID, [2, 1, 1]),
                                  check.with_fold_marker(GRID, [2, 1, 1, 1, 1])])
def test_malformed_markers_are_detected(grid):
    with pytest.raises(ValueError):
        check.read_fold_marker(grid)


@pytest.mark.parametrize('field', check.FOLD_FIELDS)
def test_each_alteration_changes_only_its_field(field):
    for values in ([2, 1, 1, 1], [4, 5, 2, 10]):
        after = check.altered_fold_marker(values, field)
        assert [f for f, a, b in zip(check.FOLD_FIELDS, values, after) if a != b] == [field]
        assert after[0] in check.FOLD_COPIES


def test_card_toggle_both_directions():
    off = edit_fks(PARAMS, {check.FOLD_OPTION: '1'})
    assert check.read_copies(off) == 1 and '#MCHistoryScaleFolds\n2\n' in off
    assert check.read_copies(edit_fks(off, {check.FOLD_OPTION: '4'})) == 4
    with pytest.raises(ValueError):
        check.read_copies(PARAMS + f'#{check.FOLD_OPTION}\n2\n')


def test_cases_cover_every_dimension():
    cases = check.fold_cases(PARAMS, REQUEST, check.with_fold_marker(GRID, MARKER))
    names = [c[0] for c in cases]
    assert len(set(names)) == len(names)
    for f in check.FOLD_FIELDS:
        assert f'grid {f}' in names and f'card {f}' in names or f == 'K'
    assert {'card K=4', 'card K=1 (on -> off)', 'missing marker (off -> on)',
            'duplicate marker', 'unchanged', 'legacy K=1'} <= set(names)
    accepted = {c[0] for c in cases if not c[4]}
    assert accepted == {'unchanged', 'legacy K=1'}
    for name, params, request, grid, _ in cases:
        # Each trial differs from the channel in exactly one input.
        changed = [params != PARAMS, request != REQUEST,
                   grid != check.with_fold_marker(GRID, MARKER)]
        assert sum(changed) == (0 if name == 'unchanged' else 2 if name == 'legacy K=1' else 1)
        assert check_deltar_grid.read_marker(grid) == DELTAR  # IDE 16 untouched


def test_split_grid_combination_keeps_compound_markers(tmp_path):
    pytest.importorskip('madgraph')
    from madgraph.interface.amcatnlo_run_interface import aMCatNLOCmd
    command = object.__new__(aMCatNLOCmd)
    command.stop_for_runweb = True
    marked = check.with_fold_marker(GRID, [4, 5, 2, 10])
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
    assert check.read_fold_marker(combined) == [4, 5, 2, 10]
    assert check_deltar_grid.read_marker(combined) == DELTAR
    ide = [r for r in combined.splitlines() if r.startswith('IDE')]
    assert ide == [r for r in marked.splitlines() if r.startswith('IDE')]


def test_driver_accepts_a_conforming_reader(tmp_path, capsys):
    channel = make_channel(tmp_path)
    before = snapshot(tmp_path)
    check.verify_fold_copies(channel, events=3, timeout=60)
    assert snapshot(tmp_path) == before  # private scratch copies were removed
    out = capsys.readouterr().out
    assert 'unchanged: generated' in out and 'legacy K=1: generated' in out
    assert out.count(': rejected') == 14


@pytest.mark.parametrize('broken', ['K', 'E', 'Y', 'P', 'off', 'missing', 'duplicate',
                                    'malformed', 'legacy'])
def test_driver_catches_a_missing_rule(tmp_path, broken):
    channel = make_channel(tmp_path, broken)
    with pytest.raises(AssertionError):
        check.verify_fold_copies(channel, timeout=60, keep_going=True)


@pytest.mark.parametrize('grid, params', [
    (GRID, PARAMS),                                                # marker-free grid
    (check.with_fold_marker(GRID, [2, 5, 1, 1]), PARAMS),          # stale folds
    (check.with_fold_marker(GRID, MARKER), PARAMS.replace('\n2\n! Default', '\n1\n! Default'))])
def test_driver_needs_an_enabled_matching_channel(tmp_path, grid, params):
    channel = make_channel(tmp_path, grid=grid)
    (channel / 'FKS_params.dat').write_text(params)
    with pytest.raises(ValueError):
        check.verify_fold_copies(channel)


@pytest.mark.skipif('S_COPY_GRID_CHANNEL' not in os.environ,
                    reason='set S_COPY_GRID_CHANNEL to a rebuilt step-2 channel')
def test_generation_rejects_mismatched_fold_copies():
    check.verify_fold_copies(Path(os.environ['S_COPY_GRID_CHANNEL']), keep_going=True)

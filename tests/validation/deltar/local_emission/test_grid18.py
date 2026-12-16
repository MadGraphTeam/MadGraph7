"""DeltaR mode 3 (IDE 18) stage-1 grid marker.

The Fortran checks compile the real grid procedures of mint_module.f90 into a
stub harness (grid18_tools.build_harness) and drive write_grids_to_file and
read_grids_from_file. The split-grid combination uses the real
amcatnlo_run_interface.combine_split_order_grids.

Set GRID18_CHANNEL to a step-2 channel (e.g. SubProcesses/P0_x/GF1.0) of a
rebuilt export to also run grid18_check.py against madevent_mintMC; set
GRID18_INTEGRATE=1 to rerun steps 0 and 1 first.
"""
import math
import os
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grid18_tools as g

ODD = {**g.SETTINGS, 'qcut': math.nextafter(0.1, 1.0), 'ratio': 1 + 2.0**-52,
       'density': 4 / 3, 'running': True, 'folds': (4, 2, 1)}


@pytest.fixture(scope='module')
def harness(tmp_path_factory):
    try:
        return g.build_harness(tmp_path_factory.mktemp('grid18_build'))
    except FileNotFoundError:
        pytest.skip('gfortran not found (source env.sh)')


def written(harness, directory, mode=3, imode=1, settings=g.SETTINGS, **kw):
    directory.mkdir(parents=True, exist_ok=True)
    result = g.run_harness(harness, directory, 'write', imode, mode, settings, **kw)
    assert result.returncode == 0 and 'HARNESS WROTE' in result.stdout, result.stderr
    return (directory / 'mint_grids').read_text()


def read(harness, directory, grid, mode=3, imode=2, settings=g.SETTINGS, **kw):
    directory.mkdir(parents=True, exist_ok=True)
    (directory / 'mint_grids').write_text(grid)
    return g.run_harness(harness, directory, 'read', imode, mode, settings, **kw)


def accepted(result):
    return result.returncode == 0 and 'HARNESS READ' in result.stdout and not g.stops(result)


def rejected_with(result, message):
    return result.returncode != 0 and g.stops(result) == [message] and 'HARNESS' not in result.stdout


# --------------------------------------------------------------- format ---

def test_python_encoding_round_trip_is_exact():
    for s in (g.SETTINGS, ODD):
        values = g.encode(s)
        assert len(values) == g.LENGTH and values[0] == 1
        assert all(-2**31 <= v < 2**31 for v in values)
        decoded = g.decode(values)
        assert {k: decoded[k] for k in s} == s
        # The combiner's float intermediary keeps every bit.
        assert [int(round(float(str(v)))) for v in values] == values
        assert g.problem(values) == ''
    assert any(v < 0 for v in g.encode(ODD))  # negative words are exercised
    assert g.problem(g.encode({**ODD, 'density': 1 / 3})) == 'density below 1'


def test_signed_zero_has_one_encoding():
    assert g.encode({**g.SETTINGS, 'qcut': -0.0}) == g.encode({**g.SETTINGS, 'qcut': 0.0})


@pytest.mark.parametrize('field', g.FIELDS[1:])
def test_each_alteration_changes_only_its_field(field):
    before = g.decode(g.encode(ODD))
    after = g.decode(g.altered(g.encode(ODD), field))
    changed = [k for k in before if before[k] != after[k]]
    assert changed == (['folds'] if field.startswith('fold_') else [field])


# --------------------------------------------------------- Fortran writer ---

def test_writer_emits_row_last_in_ide_block(harness, tmp_path):
    grid = written(harness, tmp_path, settings=ODD)
    rows = grid.splitlines()
    assert g.read_marker(grid) == g.encode(ODD)
    ide = [r for r in rows if r.startswith('IDE')]
    assert ide == ['IDE 15', 'IDE 18 ' + ' '.join(map(str, g.encode(ODD)))]
    at = rows.index(ide[-1])
    assert rows[at + 1].startswith('POL ')
    # Python placement helper agrees with the writer.
    assert g.with_marker(g.without_marker(grid), g.encode(ODD)) == grid


@pytest.mark.parametrize('mode', [0, 1, 2])
def test_other_modes_write_no_row(harness, tmp_path, mode):
    grid = written(harness, tmp_path, mode=mode, strength=0.3, cap=1.0)
    assert g.read_marker(grid) is None
    # Mode 2 keeps its IDE 16 row; other modes have none.
    assert ('IDE 16 ' in grid) is (mode == 2)


def test_fixed_order_writes_no_row(harness, tmp_path):
    assert 'IDE' not in written(harness, tmp_path, fixed_order=True)


@pytest.mark.parametrize('change', [{'copies': 2}, {'virtual_in_s': False},
                                    {'explicit_sum': False}, {'kl_sum': True},
                                    {'ratio': 0.5}, {'qcut': -1.0}, {'qcut': 0.0},
                                    {'density': 0.5}, {'density': float('inf')}])
def test_writer_refuses_invalid_settings_and_keeps_old_grid(harness, tmp_path, change):
    (tmp_path / 'mint_grids').write_text('previous grid\n')
    result = g.run_harness(harness, tmp_path, 'write', 1, 3, {**g.SETTINGS, **change})
    assert result.returncode != 0 and g.stops(result) == [g.SETTINGS_INVALID]
    assert (tmp_path / 'mint_grids').read_text() == 'previous grid\n'


def test_invalid_settings_ignored_outside_mode3(harness, tmp_path):
    grid = written(harness, tmp_path, mode=0, settings={**g.SETTINGS, 'ratio': 0.5, 'copies': 2})
    assert g.read_marker(grid) is None


# -------------------------------------------------------- round trips ---

def test_write_read_round_trip(harness, tmp_path):
    grid = written(harness, tmp_path / 'w', settings=ODD)
    assert accepted(read(harness, tmp_path / 'r', grid, settings=ODD))


def test_split_combination_keeps_all_bits(harness, tmp_path):
    pytest.importorskip('madgraph')
    directories = []
    for split in (1, 2):
        directory = tmp_path / f'all_G1_{split}'
        written(harness, directory, settings=ODD)
        directories.append(directory)
    combined = g.combine(directories, tmp_path / 'all_G1')
    assert g.read_marker(combined) == g.encode(ODD)
    assert [r for r in combined.splitlines() if r.startswith('IDE')] == \
        [r for r in (directories[0] / 'mint_grids').read_text().splitlines() if r.startswith('IDE')]
    assert accepted(read(harness, tmp_path / 'r', combined, settings=ODD))
    # One ulp of any double after combination is still caught.
    for field in g.DOUBLES:
        changed = {**ODD, field: math.nextafter(ODD[field], math.inf)}
        assert rejected_with(read(harness, tmp_path / f'r_{field}', combined, settings=changed),
                             g.DIFFERENT)


def test_combination_of_extreme_words(harness, tmp_path):
    """Words at the int32 limits survive the Python float intermediary."""
    pytest.importorskip('madgraph')
    base = written(harness, tmp_path / 'w')
    values = g.encode(g.SETTINGS)
    values[1:3] = g.words(g.double(-2**31, 0x3fefffff))      # low word -2**31
    values[3:5] = g.words(g.double(2**31 - 1, 0x3ff7ffff))   # low word 2**31-1
    grid = g.with_marker(base, values)
    directories = []
    for split in (1, 2):
        directory = tmp_path / f'all_G1_{split}'
        directory.mkdir()
        (directory / 'mint_grids').write_text(grid)
        directories.append(directory)
    assert g.read_marker(g.combine(directories, tmp_path / 'all_G1')) == values


# ----------------------------------------------------- stage-2 guards ---

def guard_cases(grid):
    """(name, grid, current mode, current settings, expected stop or None)."""
    v = g.read_marker(grid)
    bare = g.without_marker(grid)
    row = lambda fields: g.with_row(bare, fields)
    s = g.SETTINGS
    cases = [('unchanged', grid, 3, s, None),
             ('missing row (mode 3)', bare, 3, s, g.MISSING)]
    cases += [(f'row with deltar_mode {m}', grid, m, s, g.UNEXPECTED) for m in (0, 1, 2)]
    # Current settings differing from the grid, one at a time.
    for field, value in (('qcut', math.nextafter(1.0, 2)), ('ratio', math.nextafter(1.5, 0)),
                         ('density', 2.0), ('running', True), ('explicit_sum', False),
                         ('kl_sum', True), ('copies', 2), ('folds', (2, 1, 1)),
                         ('folds', (1, 2, 1)), ('folds', (1, 1, 2))):
        cases.append((f'current {field}={value}', grid, 3, {**s, field: value}, g.DIFFERENT))
    # Grid rows that must not parse or validate.
    for field in g.FIELDS[1:]:
        values = g.altered(v, field)
        expected = g.VERSIONED if field == 'version' else g.INVALID if g.problem(values) else None
        if expected == g.VERSIONED:
            cases.append(('grid version altered', row(values), 3, s, g.VERSIONED))
        elif expected is None:
            cases.append((f'grid {field} altered', row(values), 3, s, g.DIFFERENT))
        else:
            cases.append((f'grid {field} altered (invalid)', row(values), 3, s, g.INVALID))
    cases += [
        ('duplicate row', grid.replace('POL 1\n', 'IDE 18 ' + ' '.join(map(str, v)) + '\nPOL 1\n', 1),
         3, s, g.DUPLICATE),
        ('trailing token', row(v + [0]), 3, s, g.MALFORMED),
        ('trailing word', row(v + ['x']), 3, s, g.MALFORMED),
        ('short row', row(v[:-1]), 3, s, g.MALFORMED),
        ('empty row', row([]), 3, s, g.MALFORMED),
        ('null field', row(v[:-1] + [',']), 3, s, g.MALFORMED),
        ('slash terminator', row(v[:-1] + ['/']), 3, s, g.MALFORMED),
        ('repeat count', row([1, '2*0'] + v[3:]), 3, s, g.MALFORMED),
        ('real field', row(v[:-1] + ['1.0']), 3, s, g.MALFORMED),
        ('overflow', row(v[:-1] + ['99999999999']), 3, s, g.MALFORMED),
        ('version 2', row([2] + v[1:]), 3, s, g.VERSIONED),
        ('version 2 short', row([2]), 3, s, g.VERSIONED),
        ('version 0', row([0] + v[1:]), 3, s, g.VERSIONED),
        ('NaN qcut', row(v[:1] + g.words(math.nan) + v[3:]), 3, s, g.INVALID),
        ('Inf density', row(v[:5] + g.words(math.inf) + v[7:]), 3, s, g.INVALID),
        ('negative zero qcut', row(v[:1] + g.words(-0.0) + v[3:]), 3, s, g.INVALID),
        ('negative qcut', row(v[:1] + g.words(-1.0) + v[3:]), 3, s, g.INVALID),
        ('zero qcut', row(v[:1] + g.words(0.0) + v[3:]), 3, s, g.INVALID),
        ('ratio below 1', row(v[:3] + g.words(0.999) + v[5:]), 3, s, g.INVALID),
        ('density below 1', row(v[:5] + g.words(0.999) + v[7:]), 3, s, g.INVALID),
        ('logical 2', row(v[:7] + [2] + v[8:]), 3, s, g.INVALID),
        ('fold 0', row(v[:12] + [0] + v[13:]), 3, s, g.INVALID),
        ('copies 2', row(v[:11] + [2] + v[12:]), 3, s, g.INVALID),
    ]
    return cases


def test_guard_cases_are_distinct_and_one_change_each(harness, tmp_path):
    grid = written(harness, tmp_path)
    cases = guard_cases(grid)
    names = [c[0] for c in cases]
    assert len(set(names)) == len(names)
    for name, trial, mode, settings, expected in cases:
        changed = [trial != grid, mode != 3, settings != g.SETTINGS]
        assert sum(changed) == (0 if expected is None else 1), name


def test_stage2_guards(harness, tmp_path):
    grid = written(harness, tmp_path / 'w')
    failures = []
    for k, (name, trial, mode, settings, expected) in enumerate(guard_cases(grid)):
        result = read(harness, tmp_path / f'case{k}', trial, mode=mode, settings=settings,
                      strength=0.3 if mode == 2 else 0.0)
        ok = accepted(result) if expected is None else rejected_with(result, expected)
        if not ok:
            failures.append(f'{name}: expected {expected!r}, got rc={result.returncode} '
                            f'{g.stops(result)} {result.stdout[-300:]} {result.stderr[-300:]}')
    assert not failures, '\n'.join(failures)


def test_python_validator_matches_fortran(harness, tmp_path):
    grid = written(harness, tmp_path / 'w')
    for k, (name, trial, mode, settings, expected) in enumerate(guard_cases(grid)):
        if expected not in (g.INVALID, g.DIFFERENT) or name.startswith('current'):
            continue
        assert bool(g.problem(g.read_marker(trial))) is (expected == g.INVALID), name


@pytest.mark.parametrize('name', ['duplicate row', 'trailing token', 'version 2', 'copies 2'])
def test_rows_are_validated_at_step1_too(harness, tmp_path, name):
    grid = written(harness, tmp_path / 'w')
    case = next(c for c in guard_cases(grid) if c[0] == name)
    result = read(harness, tmp_path / 'r', case[1], imode=1)
    assert rejected_with(result, case[4])


@pytest.mark.parametrize('mode', [0, 1, 2, 3])
def test_step0_grids_feed_step1_in_every_mode(harness, tmp_path, mode):
    """Step 1 (imode=1) reads marker-free step-0 grids whatever deltar_mode;
    only generation compares the IDE 18 settings."""
    grid = written(harness, tmp_path / 'w', imode=0, mode=mode, strength=0.3)
    assert 'IDE' not in grid
    assert accepted(read(harness, tmp_path / 'r', grid, mode=mode, imode=1, strength=0.3))


def test_old_modes_unchanged(harness, tmp_path):
    """Mode 2 grids keep IDE 16 and generate with mode 2; mode 3 rejects them."""
    grid2 = written(harness, tmp_path / 'w2', mode=2, strength=0.3, cap=1.0)
    assert accepted(read(harness, tmp_path / 'r2', grid2, mode=2, strength=0.3, cap=1.0))
    assert rejected_with(read(harness, tmp_path / 'r3', grid2, mode=3), g.MISSING)
    grid0 = written(harness, tmp_path / 'w0', mode=0)
    assert accepted(read(harness, tmp_path / 'r0', grid0, mode=0))
    assert accepted(read(harness, tmp_path / 'r1', grid0, mode=1))


# ------------------------------------------------- run.inc contract ---

def test_fortran_commons_match_run_inc():
    """deltar3_grid_marker repeats the run.inc commons of the mode 3 inputs."""
    source = g.MINT.read_text()
    body = g.extract(source, 'deltar3_grid_marker')
    commons = dict(re.findall(r'common\s*/(\w+)/\s*(\w+)', body))
    names = {'deltar_mode', 'deltar_qcut', 'deltar_ratio', 'deltar_density', 'deltar_running'}
    assert set(commons.values()) == names
    kinds = {}
    for kind, declared in re.findall(r'(?m)^\s*(integer|double precision|logical)\s*::\s*(.+)$', body):
        kinds.update({n.strip(): kind for n in declared.split(',')})
    run_inc = g.RUN_INC.read_text()
    found = {name: kind.lower() for kind, name in re.findall(
        r'(?mi)^\s+(integer|double precision|logical)\s+(deltar_\w+)\s*$', run_inc)}
    if not (names - {'deltar_mode'}) & set(found):
        pytest.skip('run.inc does not declare the deltar_mode=3 inputs yet')
    for block, name in commons.items():
        assert re.search(rf'(?mi)^\s+common\s*/{block}/\s*{name}\s*$', run_inc), (block, name)
        assert found.get(name) == kinds[name], name


# ------------------------------------------- grid18_check stand-in ---

REQUEST = ('-1 12      ! points, iterations\n'
           '2          ! MINT imode: 0 to set-up grids, 1 to perform integral, 2 generate events\n'
           '4 2 1      ! if imode is 1: Folding parameters for xi_i, y_ij and phi_i\n'
           '0 44716 ! process label and number of events requested for this job\n')

# ../madevent_mintMC stand-in: the compiled grid reader with the export's
# run_card.inc settings and the request's imode and folds.
STAND_IN = r'''#!/usr/bin/env python3
import re, subprocess, sys
from pathlib import Path
sys.path.insert(0, {tools!r})
import grid18_tools as g
request = sys.stdin.read()
card = {{k.lower(): v for k, v in re.findall(r'(?mi)^\s+DELTAR_(\w+)\s*=\s*(\S+)\s*$',
        Path('../../../Source/run_card.inc').read_text())}}
real = lambda k: float(card[k].replace('D', 'E'))
imode = int(re.search(r'(?m)^\s*(-?\d+).*MINT imode', request)[1])
folds = tuple(int(v) for v in re.search(r'(?m)^\s*(\d+)\s+(\d+)\s+(\d+)\s.*Folding', request).groups())
settings = {{**g.SETTINGS, 'qcut': real('qcut'), 'ratio': real('ratio'), 'density': real('density'),
            'running': card['running'] == '.TRUE.', 'folds': folds}}
result = g.run_harness({binary!r}, '.', 'read', imode, int(card['mode']), settings)
print(result.stdout + result.stderr)
sys.exit(result.returncode)
'''


def fake_channel(root, binary, mode=3, grid=None):
    export = root / 'export'
    (export / 'Source').mkdir(parents=True)
    (export / 'Source/run_card.inc').write_text(
        f'      DELTAR_MODE = {mode}\n      DELTAR_QCUT = 1.000000000000000D+00\n'
        '      DELTAR_RATIO = 1.500000000000000D+00\n      DELTAR_DENSITY = 1.000000000000000D+00\n'
        '      DELTAR_RUNNING = .FALSE.\n')
    process = export / 'SubProcesses/P0_test'
    channel = process / 'GF1.0'
    channel.mkdir(parents=True)
    stand_in = process / 'madevent_mintMC'
    stand_in.write_text(STAND_IN.format(tools=str(HERE), binary=str(binary)))
    stand_in.chmod(0o755)
    (channel / 'input_app.txt').write_text(REQUEST)
    if grid is None:
        grid = written(binary, root / 'step1', mode=mode, settings={**g.SETTINGS, 'folds': (4, 2, 1)})
    (channel / 'mint_grids').write_text(grid)
    return channel


def snapshot(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob('*') if p.is_file()}


@pytest.mark.parametrize('mode', [3, 0])
def test_check_driver_accepts_the_real_reader(harness, tmp_path, capsys, mode):
    import grid18_check
    channel = fake_channel(tmp_path, harness, mode)
    before = snapshot(tmp_path / 'export')
    grid18_check.verify(channel, timeout=60)
    assert snapshot(tmp_path / 'export') == before
    out = capsys.readouterr().out
    assert 'unchanged: generated' in out
    assert out.count(': rejected') == (len(g.FIELDS) + 9 if mode == 3 else 1)


@pytest.mark.parametrize('mutation', [
    ('    if (imode==2.and..not.fixed_order) &\n         call check_deltar3_grid_marker(saved_deltar3,saved_deltar3_marker)\n', ''),
    ("    read(text,*,iostat=ios) values,extra_field\n    if (ios>=0) error stop 'Malformed DeltaR mode 3 (IDE 18) row in mint_grids, rerun integration'\n", ''),
    ("    if (seen) error stop 'mint_grids has more than one DeltaR mode 3 (IDE 18) row'\n", ''),
    ('    values(15)=ifold(ndim)\n', '    values(15)=1\n'),
    ("    if (saved.and.any(values/=saved_values)) then\n       write(*,*) 'ERROR: deltar_mode=3",
     "    if (saved.and.any(values(2:7)/=saved_values(2:7))) then\n       write(*,*) 'ERROR: deltar_mode=3"),
], ids=['no stage-2 check', 'no trailing check', 'no duplicate check', 'phi fold ignored',
        'only doubles compared'])
def test_check_driver_catches_a_broken_reader(tmp_path, mutation):
    import grid18_check
    source = g.MINT.read_text()
    assert source.count(mutation[0]) == 1
    mutated = tmp_path / 'mint_module.f90'
    mutated.write_text(source.replace(*mutation))
    (tmp_path / 'build').mkdir()
    binary = g.build_harness(tmp_path / 'build', mutated)
    channel = fake_channel(tmp_path, binary)
    with pytest.raises(AssertionError):
        grid18_check.verify(channel, timeout=60, keep_going=True)


def test_check_driver_needs_a_consistent_channel(harness, tmp_path):
    import grid18_check
    grid = written(harness, tmp_path / 'w', settings={**g.SETTINGS, 'folds': (1, 1, 1)})
    with pytest.raises(ValueError):  # folds of the grid differ from the request
        grid18_check.verify(fake_channel(tmp_path / 'a', harness, grid=grid), timeout=60)
    with pytest.raises(ValueError):  # mode 3 channel without a row
        grid18_check.verify(fake_channel(tmp_path / 'b', harness, grid=g.without_marker(grid)),
                            timeout=60)


# ------------------------------------------------ real generation ---

@pytest.mark.skipif('GRID18_CHANNEL' not in os.environ,
                    reason='set GRID18_CHANNEL to a rebuilt step-2 channel')
def test_generation_rejects_mismatched_grids():
    import grid18_check
    grid18_check.verify(Path(os.environ['GRID18_CHANNEL']),
                        integrate_first=os.environ.get('GRID18_INTEGRATE') == '1')

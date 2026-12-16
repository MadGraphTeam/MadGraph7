"""DeltaR mode 3 (IDE 18) stage-1 grid marker.

The Fortran checks compile the real grid procedures of mint_module.f90 into a
stub harness (grid18_tools.build_harness) and drive write_grids_to_file and
read_grids_from_file. The split-grid combination uses the real
amcatnlo_run_interface.combine_split_order_grids.

The row is at schema version 2 (deltar_kernel, deltar_sudakov_remnant and
deltar_run_hard appended). Version 1 grids, written before those settings
existed, must never generate with this build, in either direction: this
reader refuses version 1 rows and the version 1 reader (built from
V1_COMMIT when the git history is available) refuses version 2 rows. The
Python helpers still read version 1 rows for offline analysis (signs.py).

Set GRID18_CHANNEL to a step-2 channel (e.g. SubProcesses/P0_x/GF1.0) of a
rebuilt export to also run grid18_check.py against madevent_mintMC; set
GRID18_INTEGRATE=1 to rerun steps 0 and 1 first.
"""
import itertools
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grid18_tools as g

ODD = {**g.SETTINGS, 'qcut': math.nextafter(0.1, 1.0), 'ratio': 1 + 2.0**-52,
       'density': 4 / 3, 'running': True, 'folds': (4, 2, 1), 'kernel': 2,
       'sudakov_remnant': True, 'run_hard': False}
# The commit whose mint_module.f90 writes and reads version 1 rows.
V1_COMMIT = '9709044fd8'
V1_NOTE = 'Version 1 grids do not record deltar_kernel'
# Every combination of the settings version 2 adds.
NEW_SETTINGS = [dict(kernel=k, sudakov_remnant=r, run_hard=h)
                for k, r, h in itertools.product(g.KERNELS, (False, True), (True, False))]


@pytest.fixture(scope='module')
def harness(tmp_path_factory):
    try:
        return g.build_harness(tmp_path_factory.mktemp('grid18_build'))
    except FileNotFoundError:
        pytest.skip('gfortran not found (source env.sh)')


@pytest.fixture(scope='module')
def v1_harness(harness, tmp_path_factory):
    """The same harness around the version 1 grid procedures (V1_COMMIT)."""
    shown = subprocess.run(['git', '-C', str(g.ROOT), 'show',
                            f'{V1_COMMIT}:{g.MINT.relative_to(g.ROOT).as_posix()}'],
                           capture_output=True, text=True)
    if shown.returncode:
        pytest.skip(f'version 1 mint_module.f90 ({V1_COMMIT}) not in the git history')
    directory = tmp_path_factory.mktemp('grid18_v1_build')
    (directory / 'mint_module.f90').write_text(shown.stdout)
    assert 'deltar3_schema_version=1' in shown.stdout
    return g.build_harness(directory, directory / 'mint_module.f90')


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
    assert (g.VERSION, g.LENGTH) == (2, 18)
    for s in (g.SETTINGS, ODD):
        values = g.encode(s)
        assert len(values) == g.LENGTH and values[0] == g.VERSION
        assert all(-2**31 <= v < 2**31 for v in values)
        decoded = g.decode(values)
        assert {k: decoded[k] for k in s} == s
        # The combiner's float intermediary keeps every bit.
        assert [int(round(float(str(v)))) for v in values] == values
        assert g.problem(values) == ''
    assert any(v < 0 for v in g.encode(ODD))  # negative words are exercised
    assert g.problem(g.encode({**ODD, 'density': 1 / 3})) == 'density below 1'


def test_version2_appends_to_the_version1_layout():
    for s in (g.SETTINGS, ODD, *({**ODD, **n} for n in NEW_SETTINGS)):
        v1, v2 = g.encode(s, version=1), g.encode(s)
        assert len(v1) == 15 and v1[0] == 1 and v2[0] == 2
        assert v2[1:15] == v1[1:]
        assert v2[15:] == [s['kernel'], int(s['sudakov_remnant']), int(s['run_hard'])]
    assert g.encode(g.SETTINGS)[15:] == [0, 0, 1]  # setrun.f defaults
    assert len({tuple(g.encode({**g.SETTINGS, **n})) for n in NEW_SETTINGS}) == len(NEW_SETTINGS)


def test_version1_rows_remain_readable_offline(tmp_path):
    """Historical grids keep their analysis: read_marker, decode and problem
    accept version 1 rows; only the current-build mirror refuses them."""
    base = written_grid_text()
    for s in (g.SETTINGS, ODD):
        v1 = g.encode(s, version=1)
        values = g.read_marker(g.with_marker(base, v1))
        assert values == v1
        decoded = g.decode(values)
        assert decoded == {'version': 1, **{k: s[k] for k in g.SETTINGS
                                            if k not in ('kernel', 'sudakov_remnant', 'run_hard')}}
        assert g.problem(values) == ''
        assert g.problem(values, current=True) == 'unsupported schema version'
        assert g.problem(g.encode(s), current=True) == g.problem(g.encode(s)) == ''
    v1, v2 = g.encode(g.SETTINGS, version=1), g.encode(g.SETTINGS)
    for wrong in ([1] + v2[1:], [2] + v1[1:], [3] + v2[1:], []):
        with pytest.raises(ValueError):
            g.read_marker(g.with_row(base, wrong))
        assert g.problem(wrong)
    # Invalid version 1 rows are still reported as such.
    assert g.problem(v1[:7] + [2] + v1[8:]) == 'logical field'
    assert g.problem(v1[:11] + [2] + v1[12:]) == 'deltar_mode=3 requires copies=1'


def written_grid_text():
    """A marker-free grid in the writer's layout (no compiler needed)."""
    return ('AVE 0 1\nSPE 10 3 4\nAVE 0.5 0.25\n' * 2 + 'IDE 15\nPOL 1\n')


def test_signs_analyses_version1_and_version2_grids(tmp_path):
    """signs.py (read_grid, grid_checks) on historical and current grids."""
    pytest.importorskip('numpy')
    pytest.importorskip('scipy')
    import signs
    base = 'SUM 1.0 0.9 0 0 0\nQSM 0.1 0.1 0 0 0\n'
    for version, s in ((1, g.SETTINGS), (1, ODD), (2, g.SETTINGS), (2, ODD)):
        values = g.encode(s, version=version)
        path = tmp_path / f'v{version}_{len(list(tmp_path.iterdir()))}'
        path.write_text(base + 'IDE 18 ' + ' '.join(map(str, values)) + '\n')
        grid = signs.read_grid(path)
        assert grid['marker'] == values
        checks = []
        ex = SimpleNamespace(
            jobs=[SimpleNamespace(rel='P0/GF1.0', channel='P0/GF1.0')],
            grids={'P0/GF1.0': grid}, mode=3,
            check=lambda scope, name, state, value='', detail='':
                checks.append((name, state, value, detail)))
        signs.grid_checks(ex)
        valid = [c for c in checks if c[0] == 'ide18_valid']
        assert [c[1] for c in valid] == ['ok'], checks
        assert f"qcut={s['qcut']}" in valid[0][2] and f"folds={s['folds']}" in valid[0][2]
        assert not [c for c in checks if c[1] == 'fail'], checks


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
                                    {'density': 0.5}, {'density': float('inf')},
                                    {'kernel': 3}, {'kernel': -1}])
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
                         ('folds', (1, 2, 1)), ('folds', (1, 1, 2)), ('kernel', 1),
                         ('kernel', 2), ('sudakov_remnant', True), ('run_hard', False)):
        cases.append((f'current {field}={value}', grid, 3, {**s, field: value}, g.DIFFERENT))
    # Grid rows that must not parse or validate.
    for field in g.FIELDS[1:]:
        values = g.altered(v, field)
        expected = (g.VERSIONED if field == 'version' else
                    g.INVALID if g.problem(values, current=True) else None)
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
        ('version 3', row([3] + v[1:]), 3, s, g.VERSIONED),
        ('version 3 short', row([3]), 3, s, g.VERSIONED),
        ('version 0', row([0] + v[1:]), 3, s, g.VERSIONED),
        # Version 1 rows of the very same settings, as an older build wrote them.
        ('version 1 row', row(g.encode(s, version=1)), 3, s, g.VERSIONED),
        ('version 1 row, 18 fields', row([1] + v[1:]), 3, s, g.VERSIONED),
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
        ('kernel 3', row(v[:15] + [3] + v[16:]), 3, s, g.INVALID),
        ('kernel -1', row(v[:15] + [-1] + v[16:]), 3, s, g.INVALID),
        ('sudakov_remnant 2', row(v[:16] + [2] + v[17:]), 3, s, g.INVALID),
        ('run_hard -1', row(v[:17] + [-1]), 3, s, g.INVALID),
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
        assert bool(g.problem(g.read_marker(trial), current=True)) is (expected == g.INVALID), name


@pytest.mark.parametrize('name', ['duplicate row', 'trailing token', 'version 3', 'copies 2',
                                  'version 1 row', 'kernel 3'])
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


# ------------------------------------------- version 1 grids (v1 -> v2) ---

@pytest.mark.parametrize('new', NEW_SETTINGS, ids=lambda n: '-'.join(map(str, n.values())))
def test_version1_rows_never_generate(harness, tmp_path, new):
    """A version 1 row of otherwise identical settings is refused at imode=2
    whatever the new settings, including the defaults that reproduce the
    earlier mode 3, and also at imode=1 and outside mode 3."""
    current = {**ODD, **new}
    v1 = g.encode(current, version=1)
    grid = g.with_marker(written(harness, tmp_path / 'w', mode=0), v1)
    for imode, mode in ((2, 3), (1, 3), (2, 0)):
        result = read(harness, tmp_path / f'r{imode}{mode}', grid, mode=mode, imode=imode,
                      settings=current)
        assert rejected_with(result, g.VERSIONED), (imode, mode, result.stdout, result.stderr)
        assert V1_NOTE in result.stdout


def test_v1_writer_grids_are_refused(harness, v1_harness, tmp_path):
    """Grids written by the version 1 procedures generate with the version 1
    reader but not with this one."""
    for k, s in enumerate((g.SETTINGS, ODD)):
        grid = written(v1_harness, tmp_path / f'w{k}', settings=s)
        assert g.read_marker(grid) == g.encode(s, version=1)
        assert g.problem(g.read_marker(grid)) == ''      # still analysable offline
        assert accepted(read(v1_harness, tmp_path / f'old{k}', grid, settings=s))
        result = read(harness, tmp_path / f'new{k}', grid, settings=s)
        assert rejected_with(result, g.VERSIONED) and V1_NOTE in result.stdout
        # Same refusal at step 1 (a restart cannot quietly carry the row over).
        assert rejected_with(read(harness, tmp_path / f'step1_{k}', grid, settings=s, imode=1),
                             g.VERSIONED)
        # Apart from the IDE 18 row the two writers agree.
        assert g.without_marker(grid) == g.without_marker(
            written(harness, tmp_path / f'v2_{k}', settings=s))


def test_v2_grids_are_refused_by_the_v1_reader(harness, v1_harness, tmp_path):
    """The other direction: an older binary does not generate from a version 2
    grid, whatever the new settings were."""
    for k, new in enumerate(NEW_SETTINGS):
        s = {**ODD, **new}
        grid = written(harness, tmp_path / f'w{k}', settings=s)
        assert g.read_marker(grid) == g.encode(s)
        assert rejected_with(read(v1_harness, tmp_path / f'r{k}', grid, settings=s),
                             g.VERSIONED)


def test_new_settings_change_is_caught_both_ways(harness, tmp_path):
    """Every pair of distinct new-setting combinations: the grid of one does
    not generate with the other."""
    grids = {k: written(harness, tmp_path / f'w{k}', settings={**ODD, **n})
             for k, n in enumerate(NEW_SETTINGS)}
    failures = []
    for (a, grid), (b, new) in itertools.product(grids.items(), enumerate(NEW_SETTINGS)):
        result = read(harness, tmp_path / f'r{a}_{b}', grid, settings={**ODD, **new})
        ok = accepted(result) if a == b else rejected_with(result, g.DIFFERENT)
        if not ok:
            failures.append((NEW_SETTINGS[a], new, g.stops(result)))
    assert not failures, failures


# ------------------------------------------------- run.inc contract ---

def test_fortran_commons_match_run_inc():
    """deltar3_grid_marker repeats the run.inc commons of the mode 3 inputs."""
    source = g.MINT.read_text()
    body = g.extract(source, 'deltar3_grid_marker')
    commons = dict(re.findall(r'common\s*/(\w+)/\s*(\w+)', body))
    names = set(g.INPUTS)
    assert set(commons.values()) == names
    assert all(block == 'c_' + name for block, name in commons.items())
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
logical = lambda k: card[k] == '.TRUE.'
imode = int(re.search(r'(?m)^\s*(-?\d+).*MINT imode', request)[1])
folds = tuple(int(v) for v in re.search(r'(?m)^\s*(\d+)\s+(\d+)\s+(\d+)\s.*Folding', request).groups())
settings = {{**g.SETTINGS, 'qcut': real('qcut'), 'ratio': real('ratio'), 'density': real('density'),
            'running': logical('running'), 'kernel': int(card['kernel']),
            'sudakov_remnant': logical('sudakov_remnant'), 'run_hard': logical('run_hard'),
            'folds': folds}}
result = g.run_harness({binary!r}, '.', 'read', imode, int(card['mode']), settings)
print(result.stdout + result.stderr)
sys.exit(result.returncode)
'''


def fake_channel(root, binary, mode=3, grid=None, new=None):
    """A step-2 channel of a fake export; new overrides the version 2 settings."""
    new = {**{k: g.SETTINGS[k] for k in ('kernel', 'sudakov_remnant', 'run_hard')}, **(new or {})}
    export = root / 'export'
    (export / 'Source').mkdir(parents=True)
    (export / 'Source/run_card.inc').write_text(
        f'      DELTAR_MODE = {mode}\n      DELTAR_QCUT = 1.000000000000000D+00\n'
        '      DELTAR_RATIO = 1.500000000000000D+00\n      DELTAR_DENSITY = 1.000000000000000D+00\n'
        '      DELTAR_RUNNING = .FALSE.\n'
        f"      DELTAR_KERNEL = {new['kernel']}\n"
        f"      DELTAR_SUDAKOV_REMNANT = {g.fortran_logical(new['sudakov_remnant']).upper()}\n"
        f"      DELTAR_RUN_HARD = {g.fortran_logical(new['run_hard']).upper()}\n")
    process = export / 'SubProcesses/P0_test'
    channel = process / 'GF1.0'
    channel.mkdir(parents=True)
    stand_in = process / 'madevent_mintMC'
    stand_in.write_text(STAND_IN.format(tools=str(HERE), binary=str(binary)))
    stand_in.chmod(0o755)
    (channel / 'input_app.txt').write_text(REQUEST)
    if grid is None:
        grid = written(binary, root / 'step1', mode=mode,
                       settings={**g.SETTINGS, **new, 'folds': (4, 2, 1)})
    (channel / 'mint_grids').write_text(grid)
    return channel


def snapshot(directory):
    return {p.relative_to(directory): p.read_bytes() for p in directory.rglob('*') if p.is_file()}


@pytest.mark.parametrize('mode,new', [(3, {}), (3, NEW_SETTINGS[-1]), (0, {})],
                         ids=['mode3', 'mode3-new-settings', 'mode0'])
def test_check_driver_accepts_the_real_reader(harness, tmp_path, capsys, mode, new):
    import grid18_check
    channel = fake_channel(tmp_path, harness, mode, new=new)
    before = snapshot(tmp_path / 'export')
    grid18_check.verify(channel, timeout=60)
    assert snapshot(tmp_path / 'export') == before
    out = capsys.readouterr().out
    assert 'unchanged: generated' in out
    assert out.count(': rejected') == (len(g.FIELDS) + 11 if mode == 3 else 1)
    if mode == 3:
        assert f'version 1 row: rejected ({g.VERSIONED})' in out
        assert f'kernel 3: rejected ({g.INVALID})' in out


@pytest.mark.parametrize('mutation', [
    ('    if (imode==2.and..not.fixed_order) &\n         call check_deltar3_grid_marker(saved_deltar3,saved_deltar3_marker)\n', ''),
    ("    read(text,*,iostat=ios) values,extra_field\n    if (ios>=0) error stop 'Malformed DeltaR mode 3 (IDE 18) row in mint_grids, rerun integration'\n", ''),
    ("    if (seen) error stop 'mint_grids has more than one DeltaR mode 3 (IDE 18) row'\n", ''),
    ('    values(15)=ifold(ndim)\n', '    values(15)=1\n'),
    ("    if (saved.and.any(values/=saved_values)) then\n       write(*,*) 'ERROR: deltar_mode=3",
     "    if (saved.and.any(values(2:7)/=saved_values(2:7))) then\n       write(*,*) 'ERROR: deltar_mode=3"),
    ("    if (saved.and.any(values/=saved_values)) then\n       write(*,*) 'ERROR: deltar_mode=3",
     "    if (saved.and.any(values(1:15)/=saved_values(1:15))) then\n       write(*,*) 'ERROR: deltar_mode=3"),
    ("    elseif (values(16)<0.or.values(16)>2) then\n       problem='deltar_kernel is not 0, 1 or 2'\n", ''),
    ('    if (version/=deltar3_schema_version) then\n',
     '    if (version/=deltar3_schema_version.and.version/=1) then\n'),
], ids=['no stage-2 check', 'no trailing check', 'no duplicate check', 'phi fold ignored',
        'only doubles compared', 'version 2 fields not compared', 'kernel range unchecked',
        'version 1 let through'])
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
    good = written(harness, tmp_path / 'w2', settings={**g.SETTINGS, 'folds': (4, 2, 1)})
    v1 = g.with_marker(good, g.encode(g.decode(g.read_marker(good)), version=1))
    with pytest.raises(ValueError, match='version 1'):  # grids of an older build
        grid18_check.verify(fake_channel(tmp_path / 'c', harness, grid=v1), timeout=60)
    with pytest.raises(ValueError):  # new settings of the card differ from the grid
        grid18_check.verify(fake_channel(tmp_path / 'd', harness, grid=good,
                                         new={'run_hard': False}), timeout=60)


# ------------------------------------------------ real generation ---

@pytest.mark.skipif('GRID18_CHANNEL' not in os.environ,
                    reason='set GRID18_CHANNEL to a rebuilt step-2 channel')
def test_generation_rejects_mismatched_grids():
    import grid18_check
    grid18_check.verify(Path(os.environ['GRID18_CHANNEL']),
                        integrate_first=os.environ.get('GRID18_INTEGRATE') == '1')

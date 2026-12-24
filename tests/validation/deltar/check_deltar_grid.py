#!/usr/bin/env python3
"""Check the DeltaR (IDE 16) guard between MINT integration and generation.

Give an event-generation channel (for example SubProcesses/P0_x/GF1.0)
of an export built with the IDE 16 marker. The compiled settings are read
from Source/run_card.inc. The helper first checks the channel's mint_grids
row against them, then runs ../madevent_mintMC at imode=2 on altered
copies of the grid. The channel files and grid are never modified: each run
uses a temporary sibling directory, removed afterwards.

With --integrate, steps 0 and 1 are first rerun in a temporary directory, so
that grids from an older build can be replaced by a freshly marked one.
"""
import argparse
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

TAG = 'IDE 16'
FIELDS = ('strength', 'cap', 'qfactor', 'trials', 'damping', 'guard', 'profile')
MISSING = 'deltar_mode=2 row (IDE 16) missing from mint_grids'
UNEXPECTED = 'mint_grids of deltar_mode=2 (IDE 16) used without it'
DIFFERENT = 'DeltaR settings differ from mint_grids'
MALFORMED = 'Malformed DeltaR (IDE 16) row'
DUPLICATE = 'more than one DeltaR (IDE 16) row'
SKIPPED = ('events.lhe', 'mint_grids', 'log.txt')


def words(x):
    """Fortran transfer(double, int32(2)) on a little-endian machine."""
    return list(struct.unpack('<ii', struct.pack('<d', x)))


def double(lo, hi):
    return struct.unpack('<d', struct.pack('<ii', lo, hi))[0]


def encode(s):
    return (words(abs(s['strength'])) + words(abs(s['cap'])) + words(s['qfactor'])
            + [s['trials'], int(s['damping']), int(s['guard']), s['profile']])


def decode(values):
    if len(values) != 10:
        raise ValueError(f'{TAG} needs 10 integers, found {len(values)}')
    v = values
    return {'strength': double(*v[0:2]), 'cap': double(*v[2:4]), 'qfactor': double(*v[4:6]),
            'trials': v[6], 'damping': bool(v[7]), 'guard': bool(v[8]), 'profile': v[9]}


def active(s):
    return s['mode'] == 2 and (s['strength'] > 0 or s['cap'] > 0)


def run_card_settings(text):
    """DELTAR_* values of a generated run_card.inc with setrun.f defaults."""
    found = {k.lower(): v.strip() for k, v in
             re.findall(r'(?mi)^\s+DELTAR_(\w+)\s*=\s*(\S+)\s*$', text)}
    if 'mode' not in found:
        raise ValueError('run_card.inc has no DELTAR_MODE')
    real = lambda key, default: float(found.get(key, default).upper().replace('D', 'E'))
    logic = lambda key: found.get(key, '.TRUE.').upper() == '.TRUE.'
    return {'mode': int(found['mode']), 'strength': real('strength', '1'),
            'cap': real('cap', '0'), 'qfactor': real('qfactor', '1'),
            'trials': int(found.get('trials', '1')), 'damping': logic('damping'),
            'guard': logic('guard'), 'profile': int(found.get('profile', '0')),
            'legacy': sorted({'guard', 'profile'} - set(found))}


def marker_rows(grid):
    return [i for i, row in enumerate(grid.splitlines(True)) if row.split()[:2] == TAG.split()]


def read_marker(grid):
    rows = marker_rows(grid)
    if len(rows) > 1:
        raise ValueError(f'more than one {TAG} row')
    if not rows:
        return None
    return [int(v) for v in grid.splitlines()[rows[0]].split()[2:]]


def without_marker(grid):
    lines = grid.splitlines(True)
    return ''.join(row for i, row in enumerate(lines) if i not in marker_rows(grid))


def with_marker(grid, values):
    """Put the row where write_grids_to_file does: after the channel blocks
    and the older IDE rows, before any POL or VSU rows."""
    lines = without_marker(grid).splitlines(True)
    spe = [i for i, row in enumerate(lines) if row.split()[:1] == ['SPE']]
    if not spe:
        raise ValueError('mint_grids has no SPE row')
    at = spe[-1] + 2  # the virtual-fraction AVE row follows each SPE row
    while at < len(lines) and lines[at].split()[:1] == ['IDE']:
        at += 1
    row = TAG + ''.join(f' {v}' for v in values) + '\n'
    return ''.join(lines[:at] + [row] + lines[at:])


def altered(values, field):
    """Smallest meaningful change of one field: one ulp for reals."""
    v = list(values)
    k = FIELDS.index(field)
    if k < 3:
        x = double(v[2 * k], v[2 * k + 1])
        v[2 * k:2 * k + 2] = words(struct.unpack('<d', struct.pack('<q', struct.unpack(
            '<q', struct.pack('<d', x))[0] + 1))[0])
    elif field in ('damping', 'guard'):
        v[k + 3] = 1 - v[k + 3]
    else:
        v[k + 3] += 1
    return v


def scratch_copy(channel, prefix):
    scratch = Path(tempfile.mkdtemp(dir=channel.parent, prefix=prefix))
    for source in channel.iterdir():
        if source.is_file() and source.name not in SKIPPED and not source.name.startswith('log'):
            shutil.copyfile(source, scratch / source.name)
    return scratch


def set_input(request, imode=None, events=None, fold=None):
    lines = request.splitlines(True)
    for i, row in enumerate(lines):
        if imode is not None and 'MINT imode' in row:
            lines[i] = re.sub(r'^\s*-?\d+', str(imode), row)
        if fold is not None and 'Folding parameters' in row:
            lines[i] = re.sub(r'^\s*\d+\s+\d+\s+\d+', fold, row)
        if events is not None and 'number of events requested' in row:
            lines[i] = re.sub(r'^(\s*\S+\s+)\d+', rf'\g<1>{events}', row)
    return ''.join(lines)


def run(scratch, request, timeout):
    return subprocess.run(['../madevent_mintMC'], cwd=scratch, input=request,
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                          text=True, timeout=timeout)


def integrate(channel, request, timeout):
    scratch = scratch_copy(channel, 'test_deltar_int_')
    try:
        fold = re.search(r'(?m)^\s*(\d+\s+\d+\s+\d+)\s.*Folding parameters', request)[1]
        for imode in (0, 1):
            # As amcatnlo_run_interface: no folding while setting up grids.
            step = set_input(request, imode=imode, fold='1 1 1' if imode == 0 else fold)
            trial = run(scratch, step, timeout)
            if trial.returncode:
                raise AssertionError(f'step {imode} failed:\n' + trial.stdout[-2000:])
        return (scratch / 'mint_grids').read_text()
    finally:
        shutil.rmtree(scratch)


def generate(channel, grid, request, timeout):
    scratch = scratch_copy(channel, 'test_deltar_gen_')
    try:
        (scratch / 'mint_grids').write_text(grid)
        return run(scratch, request, timeout)
    finally:
        shutil.rmtree(scratch)


def verify(channel, events=2, timeout=600, integrate_first=False):
    channel = channel.resolve()
    settings = run_card_settings((channel.parent.parent.parent / 'Source/run_card.inc').read_text())
    if settings['legacy']:
        print('run_card.inc predates', ', '.join(settings['legacy']), '(using setrun.f defaults)')
    request = (channel / 'input_app.txt').read_text()
    if integrate_first:
        grid = integrate(channel, request, timeout)
    else:
        grid = (channel / 'mint_grids').read_text()
    request = set_input(request, imode=2, events=events)
    saved, transfer = read_marker(grid), active(settings)
    print(f"deltar_mode={settings['mode']} active transfer={transfer} marker={saved}")
    if transfer:
        if saved is None:
            raise AssertionError(f'active transfer but no {TAG} row: integrate with this build '
                                 '(or use --integrate)')
        if saved != encode(settings):
            raise AssertionError(f'{TAG} row {decode(saved)} differs from run_card.inc')
        cases = [('without marker', without_marker(grid), MISSING)]
        cases += [(f'altered {f}', with_marker(grid, altered(saved, f)), DIFFERENT)
                  for f in FIELDS]
        cases += [('extra field', with_marker(grid, saved + [0]), MALFORMED),
                  ('short marker', with_marker(grid, saved[:-1]), MALFORMED),
                  ('null field', with_marker(grid, saved[:-1] + [',']), MALFORMED),
                  ('duplicate marker', grid + '\nIDE 16 0\n', DUPLICATE)]
    else:
        if saved is not None:
            raise AssertionError(f'{TAG} row present without an active transfer')
        foreign = encode({**settings, 'strength': 1.0, 'cap': 0.0})
        cases = [('foreign marker', with_marker(grid, foreign), UNEXPECTED)]
    cases.append(('unchanged', grid, None))
    for name, trial_grid, expected in cases:
        trial = generate(channel, trial_grid, request, timeout)
        errors = [m for m in (MISSING, UNEXPECTED, DIFFERENT, MALFORMED, DUPLICATE) if m in trial.stdout]
        if expected is None:
            if trial.returncode or errors:
                raise AssertionError(f'{name}: generation failed\n' + trial.stdout[-2000:])
        elif not trial.returncode or errors != [expected]:
            raise AssertionError(f'{name}: expected {expected!r}\n' + trial.stdout[-2000:])
        print(f'{name}: ' + ('generated' if expected is None else f'rejected ({expected})'))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('channel', type=Path, help='step-2 channel, e.g. SubProcesses/P0_x/GF1.0')
    p.add_argument('--events', type=int, default=2, help='events for the accepted run')
    p.add_argument('--timeout', type=float, default=600)
    p.add_argument('--integrate', action='store_true', help='rerun steps 0 and 1 first')
    args = p.parse_args()
    verify(args.channel, args.events, args.timeout, args.integrate)

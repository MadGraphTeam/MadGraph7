#!/usr/bin/env python3
"""Integration check of the FKS grid markers using an exported channel after
successful step 2.

Run on an unsplit channel with the selected option enabled. Every trial runs
../madevent_mintMC in a new private temporary sibling directory (mkdtemp,
mode 0700) that is removed afterwards, so the original cards and grids remain
intact. Only FKS_params.dat, input_app.txt and mint_grids are altered in the
copies.

Boolean options and MCHistoryScaleFolds (IDE 15..11)
----------------------------------------------------
    check_virtual_grid.py SubProcesses/P0_x/GF1.0 --option MCVirtualInS

The channel card must enable the option and the grid must carry its marker.
The check flips the card with the marker kept, and removes the marker with
the card kept, and requires '<option> differs from mint_grids' both times.

MCSFoldCopies (IDE 17)
----------------------
    check_virtual_grid.py SubProcesses/P0_x/GF1.0 --option MCSFoldCopies \\
        [--events 2] [--timeout 600] [--expect REGEX]

FKS card: '#MCSFoldCopies' with the value K on the next line, K = 1
(disabled, legacy), 2 or 4. In unmerged NLO+PS with K > 1, steps with
imode >= 1 fold the real energy E*K times for the configured folding
parameters (E, Y, P) of input_app.txt, and the grid writer adds
'IDE 17 K E Y P' (four integers) after the other IDE rows, i.e. after
IDE 16 when that is present.

Requirements for the channel: imode 2 in input_app.txt, K in {2, 4} in
FKS_params.dat and exactly one 'IDE 17 K E Y P' row in mint_grids that
matches the card and the folding line. The trials, all at imode 2:

  accepted (generation must succeed, with --events events):
    unchanged                       card K, grid as integrated
    legacy K=1                      card K=1, marker-free grid, same folds
  rejected (nonzero exit, output matching --expect):
    grid K, grid E, grid Y, grid P  one marker integer altered
    card K=<other>                  2 <-> 4 with the marker kept
    card K=1 (on -> off)            option switched off, marker kept
    card E, card Y, card P          one folding parameter altered
    missing marker (off -> on)      card K with a marker-free grid
    duplicate marker, short marker, long marker, null field

Altered folds use 1, or 5 when the value already is 1, so that the reader
rather than the fold-divisor check of MINT is exercised. The default --expect accepts any message
mentioning MCSFoldCopies or IDE 17 together with mint_grids, so the precise
wording of the reader's error stops is free. Use --keep-going to run all
trials and report all failures at the end.

Offline tests of the helpers and of this driver against a stand-in reader:
    pytest tests/validation/deltar/test_s_copy_grid.py
Set S_COPY_GRID_CHANNEL to also run the check on a real step-2 channel.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from sources import edit_fks
from check_deltar_grid import set_input

MARKERS = {'MCVirtualInS': '15', 'MCSumVirtualHelicities': '14',
           'MCGroupHistoryRows': '13', 'MCSumHistoryFlows': '12', 'MCHistoryScaleFolds': '11'}

FOLD_OPTION = 'MCSFoldCopies'
FOLD_TAG = 'IDE 17'
FOLD_COPIES = (2, 4)
FOLD_FIELDS = ('K', 'E', 'Y', 'P')
FOLD_EXPECT = r'(?s)((MCSFoldCopies|IDE 17).*mint_grids|mint_grids.*(MCSFoldCopies|IDE 17))'
SKIPPED = ('FKS_params.dat', 'events.lhe', 'mint_grids', 'log.txt')


def verify(channel, option='MCVirtualInS'):
    channel = channel.resolve()
    params = (channel / 'FKS_params.dat').read_text()
    grid = (channel / 'mint_grids').read_text()
    value_on = re.search(r'(?m)^#' + option + r'\n(\S+)', params)[1]
    integer = option == 'MCHistoryScaleFolds'
    value_off = '1' if integer else '.false.'
    marker = 'IDE ' + MARKERS[option] + (' ' + value_on if integer else '') + '\n'
    if grid.count(marker) != 1 or value_on.lower() == value_off:
        raise ValueError(f'provide a step-2 channel with {option} enabled')
    request = (channel / 'input_app.txt').read_text()
    if not request.splitlines()[7].strip().startswith('2 '):
        raise ValueError('step-2 input required')
    for enabled in (False, True):
        with tempfile.TemporaryDirectory(dir=channel.parent, prefix='test_virtual_') as name:
            scratch = Path(name)
            for source in channel.iterdir():
                if source.is_file() and source.name not in ('FKS_params.dat', 'events.lhe',
                                                            'mint_grids', 'log.txt'):
                    shutil.copyfile(source, scratch / source.name)
            value = value_on if enabled else value_off
            (scratch / 'FKS_params.dat').write_text(edit_fks(params, {option: value}))
            (scratch / 'mint_grids').write_text(grid.replace(marker, '') if enabled else grid)
            trial = subprocess.run(['../madevent_mintMC'], cwd=scratch, input=request,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, timeout=60)
            if not trial.returncode or option + ' differs from mint_grids' not in trial.stdout:
                raise AssertionError(trial.stdout[-1500:])
            print(f'Correctly rejected {option} = {value} with the opposite grid mode')


# ---------------------------------------------------------------- IDE 17 --

def fold_rows(grid):
    return [i for i, row in enumerate(grid.splitlines(True))
            if row.split()[:2] == FOLD_TAG.split()]


def read_fold_marker(grid):
    """[K, E, Y, P] of the IDE 17 row, None without one."""
    rows = fold_rows(grid)
    if len(rows) > 1:
        raise ValueError(f'more than one {FOLD_TAG} row')
    if not rows:
        return None
    values = grid.splitlines()[rows[0]].split()[2:]
    if len(values) != len(FOLD_FIELDS):
        raise ValueError(f'{FOLD_TAG} needs {len(FOLD_FIELDS)} integers, found {len(values)}')
    return [int(v) for v in values]


def without_fold_marker(grid):
    rows = set(fold_rows(grid))
    return ''.join(row for i, row in enumerate(grid.splitlines(True)) if i not in rows)


def with_fold_marker(grid, values):
    """Put the row where the grid writer does: after the channel blocks and
    all other IDE rows (IDE 15..11, then IDE 16), before POL and VSU rows."""
    lines = without_fold_marker(grid).splitlines(True)
    spe = [i for i, row in enumerate(lines) if row.split()[:1] == ['SPE']]
    if not spe:
        raise ValueError('mint_grids has no SPE row')
    at = spe[-1] + 2  # the virtual-fraction AVE row follows each SPE row
    while at < len(lines) and lines[at].split()[:1] == ['IDE']:
        at += 1
    row = FOLD_TAG + ''.join(f' {v}' for v in values) + '\n'
    return ''.join(lines[:at] + [row] + lines[at:])


def read_folds(request):
    return [int(v) for v in re.search(
        r'(?m)^\s*(\d+)\s+(\d+)\s+(\d+)\s.*Folding parameters', request).groups()]


def read_imode(request):
    return int(re.search(r'(?m)^\s*(-?\d+)\s.*MINT imode', request)[1])


def read_copies(params):
    found = re.findall(r'(?m)^#' + FOLD_OPTION + r'\n\s*(\S+)', params)
    if len(found) != 1:
        raise ValueError(f'expected one #{FOLD_OPTION} entry in FKS_params.dat')
    return int(found[0])


def other_fold(value):
    return 5 if value == 1 else 1


def other_copies(value):
    return FOLD_COPIES[1 - FOLD_COPIES.index(value)]


def altered_fold_marker(values, field):
    v = list(values)
    k = FOLD_FIELDS.index(field)
    v[k] = other_copies(v[k]) if k == 0 else other_fold(v[k])
    return v


def fold_cases(params, request, grid):
    """(name, FKS_params.dat, input_app.txt, mint_grids, rejected) trials."""
    copies, folds = read_copies(params), read_folds(request)
    saved = read_fold_marker(grid)
    bare = without_fold_marker(grid)
    card = lambda k: edit_fks(params, {FOLD_OPTION: str(k)})

    def refold(k, value):
        f = list(folds)
        f[k] = value
        return set_input(request, fold=' '.join(map(str, f)))

    cases = [('unchanged', params, request, grid, False),
             ('legacy K=1', card(1), request, bare, False)]
    cases += [(f'grid {f}', params, request,
               with_fold_marker(grid, altered_fold_marker(saved, f)), True) for f in FOLD_FIELDS]
    cases += [(f'card K={other_copies(copies)}', card(other_copies(copies)), request, grid, True),
              ('card K=1 (on -> off)', card(1), request, grid, True)]
    cases += [(f'card {f}', params, refold(k, other_fold(folds[k])), grid, True)
              for k, f in enumerate(FOLD_FIELDS[1:])]
    marker = grid.splitlines(True)[fold_rows(grid)[0]]
    cases += [('missing marker (off -> on)', params, request, bare, True),
              ('duplicate marker', params, request, grid + marker, True),
              ('short marker', params, request, with_fold_marker(grid, saved[:-1]), True),
              ('long marker', params, request, with_fold_marker(grid, saved + [1]), True),
              ('null field', params, request, with_fold_marker(grid, saved[:-1] + [',']), True)]
    return cases


def run_trial(channel, params, request, grid, timeout):
    scratch = Path(tempfile.mkdtemp(dir=channel.parent, prefix='test_sfold_'))
    try:
        for source in channel.iterdir():
            if (source.is_file() and source.name not in SKIPPED
                    and not source.name.startswith('log')):
                shutil.copyfile(source, scratch / source.name)
        (scratch / 'FKS_params.dat').write_text(params)
        (scratch / 'input_app.txt').write_text(request)
        (scratch / 'mint_grids').write_text(grid)
        return subprocess.run(['../madevent_mintMC'], cwd=scratch, input=request,
                              stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                              text=True, timeout=timeout)
    finally:
        shutil.rmtree(scratch)


def verify_fold_copies(channel, events=2, timeout=600, expect=FOLD_EXPECT, keep_going=False):
    channel = channel.resolve()
    params = (channel / 'FKS_params.dat').read_text()
    request = (channel / 'input_app.txt').read_text()
    grid = (channel / 'mint_grids').read_text()
    copies, folds, saved = read_copies(params), read_folds(request), read_fold_marker(grid)
    if read_imode(request) != 2:
        raise ValueError('step-2 input required')
    if copies not in FOLD_COPIES or saved != [copies] + folds:
        raise ValueError(f'provide a step-2 channel with {FOLD_OPTION} in {FOLD_COPIES} and '
                         f'one matching {FOLD_TAG} row: card K={copies}, folds={folds}, '
                         f'marker={saved}')
    request = set_input(request, events=events)
    failures = []
    for name, p, r, g, rejected in fold_cases(params, request, grid):
        trial = run_trial(channel, p, r, g, timeout)
        matched = re.search(expect, trial.stdout) is not None
        ok = (trial.returncode != 0 and matched) if rejected else \
             (trial.returncode == 0 and not matched)
        if not ok:
            want = f'rejection matching {expect!r}' if rejected else 'successful generation'
            message = f'{name}: expected {want}\n' + trial.stdout[-2000:]
            if not keep_going:
                raise AssertionError(message)
            failures.append(message)
        print(f'{name}: ' + ('rejected' if rejected else 'generated') + ('' if ok else ' FAILED'))
    if failures:
        raise AssertionError('\n\n'.join(failures))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('channel', type=Path, help='step-2 channel, e.g. SubProcesses/P0_x/GF1.0')
    p.add_argument('--option', choices=list(MARKERS) + [FOLD_OPTION], default='MCVirtualInS')
    p.add_argument('--events', type=int, default=2, help=f'{FOLD_OPTION}: events per accepted run')
    p.add_argument('--timeout', type=float, default=600, help=f'{FOLD_OPTION}: seconds per run')
    p.add_argument('--expect', default=FOLD_EXPECT, help=f'{FOLD_OPTION}: rejection regex')
    p.add_argument('--keep-going', action='store_true', help=f'{FOLD_OPTION}: report all failures')
    args = p.parse_args()
    if args.option == FOLD_OPTION:
        verify_fold_copies(args.channel, args.events, args.timeout, args.expect, args.keep_going)
    else:
        verify(args.channel, args.option)

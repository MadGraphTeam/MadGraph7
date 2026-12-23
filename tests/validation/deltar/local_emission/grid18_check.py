#!/usr/bin/env python3
"""Check the DeltaR mode 3 (IDE 18) guard between MINT step 1 and generation.

Give an event-generation channel (for example SubProcesses/P0_x/GF1.0) of an
export built with the IDE 18 marker. The compiled settings are read from
Source/run_card.inc and the fold counts from the channel's input_app.txt.
The helper checks the channel's mint_grids row against them, then runs
../madevent_mintMC at imode=2 on altered copies of the grid and request. The
channel files are never modified: each run uses a temporary sibling
directory, removed afterwards (check_deltar_grid.scratch_copy).

For deltar_mode=3 every row alteration, a missing row, the version 1 to 10
rows of the same settings (as older builds wrote them) and changed
fold counts must stop generation with the matching message, and the unchanged
grid must generate. For other modes a valid foreign IDE 18 row must stop
generation. MCExplicitKLSum (row word 11, free from version 11) is read
from the FKS_params.dat the channel uses (default .false.). Grids made with
that sum have version 12 and are covered by test_grid22.py. With --integrate, steps 0 and 1 are first rerun in a temporary
directory.
"""
import argparse
from pathlib import Path
import re
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import check_deltar_grid as base
import grid18_tools as g


def run_card_settings(text):
    """deltar_mode=3 inputs of a generated run_card.inc, with the setrun.f
    defaults for settings an older card lacks."""
    found = {k.lower(): v.strip() for k, v in
             re.findall(r'(?mi)^\s+DELTAR_(\w+)\s*=\s*(\S+)\s*$', text)}
    if 'mode' not in found:
        raise ValueError('run_card.inc has no DELTAR_MODE')
    real = lambda key, default: float(found.get(key, default).upper().replace('D', 'E'))
    logical = lambda key, default: found.get(key, default).upper() == '.TRUE.'
    return {'mode': int(found['mode']), 'qcut': real('qcut', '1'), 'ratio': real('ratio', '1.5'),
            'density': real('density', '1'), 'running': logical('running', '.TRUE.'),
            'kernel': int(found.get('kernel', '1')),
            'sudakov_remnant': logical('sudakov_remnant', '.TRUE.'),
            'run_hard': logical('run_hard', '.FALSE.'),
            'screen': int(found.get('screen', '1')), 'pt0': real('pt0', '0'),
            'project': logical('project', '.FALSE.'), 'dipoles': logical('dipoles', '.TRUE.'),
            'pdf': logical('pdf', '.TRUE.'), 'ordering': int(found.get('ordering', '0')),
            'shared': real('shared', '0'), 'ordered': logical('ordered', '.FALSE.'),
            'fsr_ptmin': real('fsr_ptmin', '0'),
            'isr_cover': logical('isr_cover', '.FALSE.'),
            'evolution': int(found.get('evolution', '0')),
            'shower_pdf': int(found.get('shower_pdf', '0')),
            'isr_shape': int(found.get('isr_shape', '0')),
            'lattice': logical('lattice', '.FALSE.'),
            'label_average': logical('label_average', '.FALSE.'),
            'isr_control': int(found.get('isr_control', '0')),
            **{k: logical(k, '.FALSE.') for k in g.ADDED[6]}}


CARD_KEYS = g.CARD


def fks_kl_sum(channel):
    """MCExplicitKLSum of the FKS_params.dat madevent_mintMC reads in the
    channel (the channel, its process directory, SubProcesses, then Cards),
    False when none is found."""
    channel = Path(channel)
    export = channel.parent.parent.parent
    for path in (channel / 'FKS_params.dat', channel.parent / 'FKS_params.dat',
                 export / 'SubProcesses/FKS_params.dat', export / 'Cards/FKS_params.dat'):
        if path.is_file():
            lines = [ln.strip() for ln in path.read_text(errors='replace').splitlines()]
            if '#MCExplicitKLSum' not in lines:
                return False
            i = lines.index('#MCExplicitKLSum') + 1
            while i < len(lines) and (not lines[i] or lines[i].startswith('!')):
                i += 1
            if i == len(lines):
                return False
            value = lines[i].split()[0].lower()
            if value not in ('.true.', '.false.', 't', 'f'):
                raise ValueError(f'{path}: MCExplicitKLSum is {lines[i]!r}')
            return value in ('.true.', 't')
    return False


def request_folds(request):
    match = re.search(r'(?m)^\s*(\d+)\s+(\d+)\s+(\d+)\s.*Folding parameters', request)
    if not match:
        raise ValueError('input_app.txt has no folding parameters')
    return tuple(int(v) for v in match.groups())


def expected_marker(card, folds, kl_sum=False):
    return g.encode({**g.SETTINGS, **{k: card[k] for k in CARD_KEYS}, 'folds': folds,
                     'kl_sum': kl_sum})


def lattice_other_folds(folds):
    """Folds unsupported by the lattice, close to the request's."""
    return folds if folds not in g.LATTICE_RULES else (2, 4, 2)


def cases(grid, request, mode):
    """(name, grid, request, expected stop or None) for one channel."""
    saved = g.read_marker(grid)
    if mode != 3:
        foreign = expected_marker({**g.SETTINGS, 'running': False}, request_folds(request))
        return [('foreign IDE 18 row', g.with_marker(grid, foreign), request, g.UNEXPECTED),
                ('unchanged', grid, request, None)]
    bare = g.without_marker(grid)
    row = lambda fields: g.with_row(bare, fields)
    result = [('missing row', bare, request, g.MISSING)]
    for field in g.FIELDS:
        values = g.altered(saved, field)
        expected = (g.VERSIONED if field == 'version' else
                    g.INVALID if g.problem(values, current=True) else g.DIFFERENT)
        result.append((f'grid {field}', row(values), request, expected))
    # Repeat the same settings in each historical layout.
    for version in range(1, g.VERSION):
        result.append((f'version {version} row', row(g.encode(g.decode(saved), version=version)),
                       request, g.VERSIONED))
    folds = request_folds(request)
    for k, name in enumerate(('xi', 'y', 'phi')):
        changed = list(folds)
        changed[k] = 2 if folds[k] == 1 else 1
        result.append((f'card fold {name}', grid,
                       base.set_input(request, fold=' '.join(map(str, changed))), g.DIFFERENT))
    # Use a valid restoration setup to isolate the shape range check.
    restored = dict(g.decode(saved), isr_restore=True, pt0=2., project=False, sudakov_remnant=True)
    # A valid label average without ISR restoration, which also needs the
    # remnant, to isolate the label average rules.
    averaged = dict(g.decode(saved), label_average=True, screen=1, sudakov_remnant=True,
                    ordered=False, isr_restore=False, isr_shape=0, isr_control=0)
    # A valid ISR control row (mode 3) to isolate each of its rules.
    controlled = dict(g.decode(saved), isr_control=3, kernel=2, shared=0.0, isr_cover=True,
                      isr_shape=2, isr_restore=True, pt0=2., project=False,
                      sudakov_remnant=True)
    result += [('duplicate row', grid + 'IDE 18 ' + ' '.join(map(str, saved)) + '\n',
                request, g.DUPLICATE),
               ('trailing token', row(saved + [0]), request, g.MALFORMED),
               ('short row', row(saved[:-1]), request, g.MALFORMED),
               ('null field', row(saved[:-1] + [',']), request, g.MALFORMED),
               ('NaN qcut', row(saved[:1] + g.words(float('nan')) + saved[3:]), request, g.INVALID),
               ('kernel 3', row(saved[:15] + [3] + saved[16:]), request, g.INVALID),
               ('screen 3', row(saved[:18] + [3] + saved[19:]), request, g.INVALID),
               ('NaN pt0', row(saved[:19] + g.words(float('nan')) + saved[21:]), request,
                g.INVALID),
               ('negative pt0', row(saved[:19] + g.words(-1.0) + saved[21:]), request, g.INVALID),
               ('project 2', row(saved[:21] + [2] + saved[22:]), request, g.INVALID),
               # fsr_ptmin off, so that only the range check can refuse it.
               ('ordering 3', row(saved[:24] + [3] + saved[25:28] + g.words(0.0) + saved[30:]), request,
                g.INVALID),
               ('NaN shared', row(saved[:25] + g.words(float('nan')) + saved[27:]), request,
                g.INVALID),
               ('negative shared', row(saved[:25] + g.words(-1.0) + saved[27:]), request,
                g.INVALID),
               ('isr_cover 2', row(saved[:30] + [2] + saved[31:]), request, g.INVALID),
               ('isr_restore 2', row(saved[:31] + [2] + saved[32:]), request, g.INVALID),
               ('hf_guard 2', row(saved[:32] + [2] + saved[33:]), request, g.INVALID),
               ('born_scales 2', row(saved[:33] + [2] + saved[34:]), request, g.INVALID),
               ('isr_shape -1', row(g.encode(dict(restored, isr_shape=-1))), request, g.INVALID),
               ('isr_shape 3', row(g.encode(dict(restored, isr_shape=3))), request, g.INVALID),
               ('isr_shape without restoration', row(g.encode(dict(restored, isr_restore=False,
                                                                  isr_shape=1))), request, g.INVALID),
               ('evolution 4', row(saved[:34] + [4] + saved[35:]), request, g.INVALID),
               ('evolution without running', row(g.encode({**g.decode(saved),
                     'evolution': 1, 'ordering': 1, 'running': False})), request, g.INVALID),
               ('evolution without pdf', row(g.encode({**g.decode(saved),
                     'evolution': 2, 'ordering': 1, 'running': True, 'pdf': False})), request, g.INVALID),
               ('isr_restore and project', row(g.encode({**g.decode(saved), 'isr_restore': True,
                                                        'pt0': 2., 'project': True, 'sudakov_remnant': True})),
                request, g.INVALID),
               ('ordered 2', row(saved[:27] + [2] + saved[28:]), request, g.INVALID),
               ('ordered without remnant', row(saved[:16] + [0] + saved[17:27] + [1] + saved[28:]),
                request, g.INVALID),
               ('Inf fsr_ptmin', row(saved[:28] + g.words(float('inf')) + saved[30:]), request, g.INVALID),
               ('negative fsr_ptmin', row(saved[:28] + g.words(-1.0) + saved[30:]), request, g.INVALID),
               ('fsr_ptmin without evolution ordering', row(saved[:24] + [0] + saved[25:28] + g.words(1.0) + saved[30:]),
                request, g.INVALID),
               ('lattice 2', row(saved[:36] + [2] + saved[37:]), request, g.INVALID),
               # A lattice row with an unsupported folding is invalid.
               ('lattice without its folds', row(g.encode({**g.decode(saved), 'lattice': True,
                     'folds': lattice_other_folds(folds)})), request, g.INVALID),
               ('label_average 2', row(saved[:37] + [2] + saved[38:]), request, g.INVALID),
               # The label average needs screen 1, the remnant and no
               # ordered debit; each row breaks one of them alone.
               ('label_average with screen 2', row(g.encode({**averaged, 'screen': 2})),
                request, g.INVALID),
               ('label_average without remnant', row(g.encode({**averaged,
                     'sudakov_remnant': False})), request, g.INVALID),
               ('label_average and ordered', row(g.encode({**averaged, 'ordered': True})),
                request, g.INVALID),
               # Range checks with the needs met, so that only the range refuses.
               ('isr_control 4', row(g.encode({**controlled, 'isr_control': 4})), request,
                g.INVALID),
               ('isr_control -1', row(g.encode({**controlled, 'isr_control': -1})), request,
                g.INVALID),
               ('isr_control with kernel 1', row(g.encode({**controlled, 'kernel': 1})),
                request, g.INVALID),
               ('isr_control and shared', row(g.encode({**controlled, 'shared': 0.25})),
                request, g.INVALID),
               ('isr_control without isr_cover', row(g.encode({**controlled,
                     'isr_cover': False})), request, g.INVALID),
               ('isr_control with isr_shape 1', row(g.encode({**controlled, 'isr_shape': 1})),
                request, g.INVALID),
               ('unchanged', grid, request, None)]
    return result


def verify(channel, events=2, timeout=600, integrate_first=False, keep_going=False):
    channel = channel.resolve()
    card = run_card_settings((channel.parent.parent.parent / 'Source/run_card.inc').read_text())
    kl_sum = fks_kl_sum(channel)
    request = (channel / 'input_app.txt').read_text()
    if 'MINT imode' in request and 'number of events requested' not in request and len(request.splitlines()) < 12:
        raise ValueError('select a step-2 channel with a process label and event count '
                         '(for a split job, use e.g. GF2.0_1 instead of GF2.0)')
    grid = (base.integrate(channel, request, timeout) if integrate_first
            else (channel / 'mint_grids').read_text())
    request = base.set_input(request, imode=2, events=events)
    saved = g.read_marker(grid)
    print(f"deltar_mode={card['mode']} IDE 18={saved}")
    if card['mode'] == 3:
        if saved is None:
            raise ValueError('deltar_mode=3 but no IDE 18 row: integrate with this build '
                             '(or use --integrate)')
        if saved[0] != g.VERSION:
            raise ValueError(f'IDE 18 row of version {saved[0]}, this build writes version '
                             f'{g.VERSION}: integrate with this build (or use --integrate)')
        expected = expected_marker(card, request_folds(request), kl_sum)
        if saved != expected:
            raise ValueError(f'IDE 18 row {g.decode(saved)} differs from the channel settings '
                             f'{g.decode(expected)}')
    elif saved is not None:
        raise ValueError('IDE 18 row without deltar_mode=3')
    failures = []
    for name, trial_grid, trial_request, expected in cases(grid, request, card['mode']):
        trial = run_trial(channel, trial_grid, trial_request, timeout)
        found = [m for m in g.MESSAGES if m in trial.stdout]
        ok = (not trial.returncode and not found) if expected is None else \
            (trial.returncode and found == [expected])
        if ok:
            print(f'{name}: ' + ('generated' if expected is None else f'rejected ({expected})'))
            continue
        message = f'{name}: expected {expected!r}, found {found}\n' + trial.stdout[-2000:]
        if not keep_going:
            raise AssertionError(message)
        print(message)
        failures.append(name)
    if failures:
        raise AssertionError('failed cases: ' + ', '.join(failures))


def run_trial(channel, grid, request, timeout):
    scratch = base.scratch_copy(channel, 'test_grid18_gen_')
    try:
        (scratch / 'mint_grids').write_text(grid)
        (scratch / 'input_app.txt').write_text(request)
        return base.run(scratch, request, timeout)
    finally:
        shutil.rmtree(scratch)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('channel', type=Path, help='step-2 channel, e.g. SubProcesses/P0_x/GF1.0')
    p.add_argument('--events', type=int, default=2, help='events for the accepted run')
    p.add_argument('--timeout', type=float, default=600)
    p.add_argument('--integrate', action='store_true', help='rerun steps 0 and 1 first')
    p.add_argument('--keep-going', action='store_true', help='report every failing case')
    args = p.parse_args()
    verify(args.channel, args.events, args.timeout, args.integrate, args.keep_going)

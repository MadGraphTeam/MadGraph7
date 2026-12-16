#!/usr/bin/env python3
"""Replay a completed small sample from a channel with unchanged grids.

This is a same-width decision replay. Generate independent ledgers for each
width since a cohort can finish with extra unused trials. A scalar replay
also checks that the optional MINT audit had no effect on event contents.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from analyse_histories import records


def verify(channel, width, n):
    channel = channel.resolve()
    lines = (channel / 'input_app.txt').read_text().splitlines()
    if lines[7].split()[0] != '2':
        raise ValueError('use a completed step-2 channel')
    lines[10] = str(width)
    lines[11] = lines[11].split()[0] + ' ' + str(n)
    with tempfile.TemporaryDirectory(dir=channel.parent, prefix='test_history_') as name:
        scratch = Path(name)
        for source in channel.iterdir():
            if source.is_file() and source.name not in ('events.lhe', 'mint_audit.dat'):
                shutil.copyfile(source, scratch / source.name)
        for action in ('record', 'replay'):
            env = dict(os.environ, MG7_MC_DECISIONS=action, MG7_MC_DECISION_FILE='draws.dat',
                       MG7_MINT_AUDIT=str(int(width == 1 and action == 'record')))
            trial = subprocess.run(['../madevent_mintMC'], cwd=scratch, env=env,
                                   input='\n'.join(lines) + '\n', stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, text=True, timeout=240)
            path = scratch / 'events.lhe'
            if trial.returncode or not path.exists():
                raise AssertionError(trial.stdout[-1800:])
            current = list(records(path))
            if len(current) != n:
                raise AssertionError(f'{action}: {len(current)} events, expected {n}')
            if action == 'record':
                reference = current
                path.unlink()
                if width == 1 and len((scratch/'mint_audit.dat').read_text().splitlines()) != n:
                    raise AssertionError('wrong audit record count')
            elif reference != current:
                raise AssertionError(f'width {width}: event mismatch')
        print(f'Width {width}: reproduced {n} complete LHE event records in order')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('channel', type=Path)
    p.add_argument('--events', type=int, default=128)
    p.add_argument('--width', type=int, nargs='+', default=[1, 2])
    args = p.parse_args()
    for width in args.width:
        verify(args.channel, width, args.events)

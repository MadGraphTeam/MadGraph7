#!/usr/bin/env python3
"""Integration check using an exported channel after successful step 2.

Run on a standard, unsplit MCVirtualInS channel with folding. Use a new
temporary sibling directory so the original cards and grids remain intact.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

from sources import edit_fks


def verify(channel):
    channel = channel.resolve()
    params = (channel / 'FKS_params.dat').read_text()
    grid = (channel / 'mint_grids').read_text()
    marker = 'IDE 15\n'
    if grid.count(marker) != 1 or '#mcvirtualins\n.true.' not in params.lower():
        raise ValueError('provide an MCVirtualInS step-2 channel')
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
            value = '.true.' if enabled else '.false.'
            (scratch / 'FKS_params.dat').write_text(edit_fks(params, {'MCVirtualInS': value}))
            (scratch / 'mint_grids').write_text(grid.replace(marker, '') if enabled else grid)
            trial = subprocess.run(['../madevent_mintMC'], cwd=scratch, input=request,
                                   stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                   text=True, timeout=60)
            if not trial.returncode or 'MCVirtualInS differs from mint_grids' not in trial.stdout:
                raise AssertionError(trial.stdout[-1500:])
            print(f'Correctly rejected MCVirtualInS = {value} with the opposite grid mode')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('channel', type=Path)
    verify(p.parse_args().channel)

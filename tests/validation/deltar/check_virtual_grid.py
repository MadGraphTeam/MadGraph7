#!/usr/bin/env python3
"""Integration check using an exported channel after successful step 2.

Run on an unsplit channel with the selected option enabled. Use a new
temporary sibling directory so the original cards and grids remain intact.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from sources import edit_fks

MARKERS = {'MCVirtualInS': '15', 'MCSumVirtualHelicities': '14',
           'MCGroupHistoryRows': '13', 'MCSumHistoryFlows': '12', 'MCHistoryScaleFolds': '11'}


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


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('channel', type=Path)
    p.add_argument('--option', choices=MARKERS, default='MCVirtualInS')
    args = p.parse_args()
    verify(args.channel, args.option)

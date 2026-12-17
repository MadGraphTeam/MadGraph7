#!/usr/bin/env python3
"""Replay archived Born states with a revised angular calculation.

Rebuild in a private copy. Require byte-identical events except the
instrumentation ids, then translate the ids in the new mark file.
"""
import argparse
import gzip
import json
from pathlib import Path
import shutil
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from strip_probe import SUD
import response_probe as replay


def prepare(src, dst):
    replay.copy(src, dst)
    sp = dst / 'SubProcesses'
    shutil.copyfile(src/'SubProcesses/deltar_local.f', sp/'deltar_local.f')
    target = sp/'deltar_first.f90'
    if target.is_symlink():
        raise ValueError('unexpected link for the kernel')
    shutil.copyfile(HERE.parents[4]/'Template/NLO/SubProcesses/deltar_first.f90', target)


def replay_events(work, out, proc):
    src, dst = [x.resolve() / 'procs' / proc for x in (work, out)]
    replay.run(src, dst, prepare=prepare)
    groups = json.loads((dst/'checks.json').read_text())
    base = out/'data'/(proc+'_probe')
    base.parent.mkdir(exist_ok=True)
    source = work/'data'/base.name
    for ext in ('.lhe.gz', '.json'):
        shutil.copyfile(source.with_suffix(ext), base.with_suffix(ext))
    with gzip.open(base.with_suffix('.drp.gz'), 'xt') as file:
        for group in groups:
            ids = dict(zip(group['local'], group['ids'], strict=True))
            path = dst/'SubProcesses'/group['group']/group['name']
            with path.open() as stream:
                for line in stream:
                    if line.startswith('EV '):
                        _, new, tail = line.split(' ', 2)
                        line = 'EV '+ids.pop(new)+' '+tail
                    file.write(line)
            if ids:
                raise ValueError('missing event in replay')
    subprocess.run([sys.executable, '-I', SUD/'parse_probe.py', base, '2'], check=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('out', type=Path)
    p.add_argument('proc', choices=['dy', 'higgs', 'jet', 'top'])
    a = p.parse_args()
    replay_events(a.work, a.out, a.proc)

#!/usr/bin/env python3
"""Raise ordinary and separate-virtual hit bounds together, at fixed grids.

Use an export instrumented by trace_signs.py --proposals. The unit-bound
run must reproduce all events and audits. A fresh run tests whether the
predicted bound sensitivity persists with independent randomness. Include
all attempts to keep the row choice separate from the hit-or-miss step.
"""
from pathlib import Path
import argparse
import re

from analyse import write
from analyse_proposals import BOUNDS, study
from check_row_sampling import channels, generate


def verify(export, reference, raised):
    seeds = set()
    for path in channels(export):
        original = export/'SubProcesses'/path
        base = reference/'SubProcesses'/path
        high = raised/'SubProcesses'/path
        for key in ('events.lhe', 'mint_audit.dat'):
            if (original/key).read_bytes() != (base/key).read_bytes():
                raise ValueError(f'{path}: nominal {key} changed')
        for folder in (base, high):
            log = (folder/'log.txt').read_text()
            seed, = re.findall(r'Ranmar initialization seeds\s+(\d+)\s+(\d+)', log)
            if seed in seeds:
                raise ValueError(f'repeated generator state at {path}')
            seeds.add(seed)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('export', type=Path, help='original generated export')
    parser.add_argument('out', type=Path, help='CSV destination')
    parser.add_argument('--factor', type=int, default=8, choices=[2, 4, 8, 16])
    parser.add_argument('--offset', type=int, default=120)
    parser.add_argument('--jobs', type=int, default=2)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument('--generate', type=Path, metavar='REPLAY', help='instrumented directory containing SubProcesses')
    source.add_argument('--existing', type=Path, nargs=2, metavar=('REFERENCE', 'RAISED'))
    args = parser.parse_args()
    if args.generate:
        jobs = channels(args.export)
        reference = args.out.parent/'unit'
        raised = args.out.parent/f'bound{args.factor}'
        generate(args.generate, reference, jobs, None, args.jobs, factor=1)
        generate(args.generate, raised, jobs, args.offset, args.jobs, factor=args.factor)
    else:
        reference, raised = args.existing
    verify(args.export, reference, raised)
    results = []
    for factor, path in [(1, reference), (args.factor, raised)]:
        rows = study(args.export, None, True, generation=path, factor=factor)
        results.extend(dict(generated_bound=factor, **row) for row in rows)
    if len(results) != 2*len(BOUNDS):
        raise ValueError('incomplete bound scan')
    write(args.out, results)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Extract Δr closure coefficients and replay only the S starting-scale change.

The input is an unweighted mode-1 Δ LHE file, compressed or plain. Original
event order and weights are preserved. Shower the original and the alternative
with the same --seed and --event-seeds. Multiply by keep in the analysis only.
"""
import argparse
import csv
import gzip
import math
from pathlib import Path
import re


DIPOLE = re.compile(r"""(\bscalup_\d+_\d+\s*=\s*['"])([^'"]+)(['"])""",
                    re.IGNORECASE)


def number(value):
    return float(value.lower().replace('d', 'e'))


def lower(value, cap):
    x = number(value)
    return f'{cap:.7E}' if x > cap > 0 else value


def coefficients(event):
    tag, = (line.split() for line in event if line.lstrip().startswith('#aMCatNLO'))
    if 'DR1' not in tag:
        return 1., 0., False
    keep, cap = map(number, tag[tag.index('DR1') + 1:])
    if not 0 <= keep <= 1 or not math.isfinite(cap) or cap < 0:
        raise ValueError(f'invalid DR1 coefficients {keep}, {cap}')
    if cap and tag[1] != '1':
        raise ValueError('only S events may carry a starting ceiling')
    return keep, cap, True


def replay(source, target, table):
    writer = csv.writer(table)
    writer.writerow(('ievt', 'keep', 'cap'))
    event = None
    total = tagged = capped = 0
    for line in source:
        if line.strip().startswith(('<event>', '<event ')):
            event = []
        if event is None:
            target.write(line)
            continue
        event.append(line)
        if line.strip() != '</event>':
            continue
        keep, cap, seen = coefficients(event)
        tagged += int(seen)
        writer.writerow((total, keep, cap))
        total += 1
        if cap > 0:
            capped += 1
            fields = event[1].split()
            fields[3] = lower(fields[3], cap)
            event[1] = ' ' + ' '.join(fields) + '\n'
            for i, row in enumerate(event):
                if 'scalup_' in row.lower():
                    event[i] = DIPOLE.sub(
                        lambda m: m[1] + lower(m[2], cap) + m[3], row)
        target.writelines(event)
        event = None
    if event is not None or not total or not tagged:
        raise ValueError('incomplete file or no mode-1 DR1 coefficients found')
    return total, tagged, capped


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('input', type=Path)
    parser.add_argument('output', help='prefix for .lhe and .weights.csv')
    args = parser.parse_args()
    opener = gzip.open if args.input.suffix == '.gz' else open
    if args.input.resolve() == Path(args.output + '.lhe').resolve():
        parser.error('choose a different output prefix')
    with opener(args.input, 'rt') as source, open(args.output + '.lhe', 'w') as target, \
            open(args.output + '.weights.csv', 'w', newline='') as weights:
        print('events, tagged, capped =', replay(source, target, weights))

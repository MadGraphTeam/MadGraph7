#!/usr/bin/env python3
"""Re-shower the unchanged diagnostic Δ LHE files for a scale comparison.

Pythia's factors multiply the *squared* argument of alpha_s. This is an
output-shower sensitivity study. No changes to the hard process, matching
terms, PDF scale, live trials or LHE starting scales are made.
"""
import argparse
from pathlib import Path
import subprocess


def vary(driver, original, target, label, factor):
    prefix = target / (original.stem + '_' + label)
    command = [driver, '--lhe', original, '--out', prefix,
               '--seed', '30001', '--event-seeds']
    for part in ('TimeShower', 'SpaceShower'):
        command.extend(['--set', f'{part}:renormMultFac = {factor}'])
    with prefix.with_suffix('.log').open('w') as log:
        subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('baseline', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--driver', type=Path, default=Path('shower_deltar'))
    parser.add_argument('--process', choices=['dy', 'higgs', 'top'])
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for proc in ([args.process] if args.process else ['dy', 'higgs', 'top']):
        path = args.baseline / 'observables' / (proc + '_closure.lhe')
        for label, factor in [('half', 0.25), ('twice', 4.)]:
            vary(args.driver.resolve(), path, args.output, label, factor)

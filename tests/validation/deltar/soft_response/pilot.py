#!/usr/bin/env python3
"""Generate a private, unweighted stress test of angular.f. Never use production grids."""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from insertion import instrument
from joint_scan.generate import deform, run, private_edit
from sources import confirmation_cases, edit_fks
import campaign

PROFILES = {
    'angle05': (.05, True, 5881), 'angle025': (.025, True, 5882),
    'angle10': (.1, True, 5883), 'anglefree': (.05, False, 5884),
    'anglenull': (0., True, 5885),
    # The paired generator stores several factors, leaves all owners native
    # by construction and has no single angular parameter.
    'anglepaired': (None, True, 5888),
    'joint05': (.05, True, 5886), 'joint025': (.025, True, 5887),
}


def pilot(name, n=None, *, repeat=False):
    if n is None:
        n = 400000 if name == 'anglepaired' else 200000
    # Direct mode 2 applies exactly the same map factor before the Δr transfer.
    control = confirmation_cases()[1 if name.startswith('joint') else 0]
    return replace(control, name=name, n=n, seed=PROFILES[name][2] + (1000 if repeat else 0),
                   ordinary_factor=2 if name == 'anglepaired' else control.ordinary_factor)


WEAK_LEVELS = (0, 2, 4, 5, 6, 7, 8)


def weak_case(level, n=None):
    if level not in WEAK_LEVELS:
        raise ValueError('unexpected weak level')
    return replace(pilot('anglepaired'), name=f'angleweak{level}', seed=6800+level,
                   n=100000 if n is None else n, ordinary_factor=1)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('action', choices=['prepare', 'generate', 'shower'])
    p.add_argument('name', choices=PROFILES)
    p.add_argument('--jobs', type=int, default=3)
    p.add_argument('--events', type=int, help='default 400k for anglepaired, 200k otherwise')
    p.add_argument('--driver', type=Path)
    p.add_argument('--repeat', action='store_true',
                   help='independent grids, hard events and showers with seed offset 1000')
    p.add_argument('--level', type=int, choices=WEAK_LEVELS,
                   help='fixed-coupling paired test with a first-order control, default 100k')
    a = p.parse_args()
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if a.jobs < 1 or (a.events is not None and a.events < 1):
        p.error('positive counts required')
    os.environ['MG7_MINT_AUDIT'] = '1'
    if a.level is not None and a.name != 'anglepaired':
        p.error('--level is only valid with anglepaired')
    weak = a.level is not None
    if weak and a.repeat:
        p.error('--repeat is for the physical-coupling pilot')
    case = weak_case(a.level, a.events) if weak else pilot(a.name, a.events, repeat=a.repeat)
    root = work / ('top_'+case.name)
    output = root/'Events'/case.name/'events.lhe.gz'
    if a.action == 'prepare':
        if root.exists():
            p.error('export must be fresh')
        commands = dict(campaign.commands('top', root, a.jobs, case.n))
        script = work/f'{root.name}_export.mg7'
        script.write_text('\n'.join(commands['export'])+'\n')
        run(script, script.with_suffix('.log'))
        c, freeze, _ = PROFILES[a.name]
        if weak:
            deform(root, a.level)
        if a.name == 'anglepaired':
            from paired_export import paired_export
            paired_export(root/'SubProcesses', level=a.level)
            (root/'IMPORTANT.txt').write_text(
                'Positive envelope for method comparisons only. Use the angular.weights sidecars.\n'
                'Every view uses native scale and resonance probabilities at the sampled point.\n'
                'This excludes anglefree. Generator history and transfer counters include 5 views.\n'
                + ('Fixed-coupling test. Last view is deliberately first order.\n' if weak else ''))
        else:
            instrument(root/'SubProcesses', cutoff=c, freeze=freeze)
        fks = (root/'Cards/FKS_params.dat').read_text()
        private_edit(root, 'Cards/FKS_params.dat', fks, edit_fks(fks, case.fks()))
        root.with_suffix('.mg7').write_text('\n'.join(case.commands(commands['full']))+'\n')
    elif a.action == 'generate':
        if output.exists():
            p.error('use a fresh private export')
        run(root.with_suffix('.mg7'), root.with_suffix('.log'))
        if not output.is_file():
            raise RuntimeError('missing event output')
    else:
        if not a.driver:
            p.error('--driver must point to shower_deltar')
        if weak:
            os.environ['MG7_JOINT_ALPHA'] = f'{.118*2.**(-a.level):.16f}'
        obs = work/'observables'
        obs.mkdir(exist_ok=True)
        campaign.shower(output, 'top', case.name, 22000+case.seed, obs, a.driver.resolve())


if __name__ == '__main__':
    main()

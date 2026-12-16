#!/usr/bin/env python3
"""Generate independent controls for negative-weight sources and Δr.

Run from the MG7 root. Each launch performs fresh integration. Unlike the
initial campaign, these diagnostic samples always have zero ceiling share.
"""
import argparse
from dataclasses import dataclass
from pathlib import Path
import re
import subprocess

import campaign


@dataclass(frozen=True)
class Case:
    name: str
    seed: int
    mode: int
    n: int = 50000
    fold: bool = False
    spread: bool = False
    kl: bool = False
    damping: bool = False
    virtual_min: float = .005
    surrogate: int = 2
    in_s: bool = False
    hel_sum: bool = False

    def fks(self):
        return {'MinVirtualFraction': str(self.virtual_min),
                'VirtTrickSurrogate': str(self.surrogate),
                'MCVirtualInS': '.true.' if self.in_s else '.false.',
                'MCSumVirtualHelicities': '.true.' if self.hel_sum else '.false.',
                'MCExplicitKLSum': '.true.' if self.kl else '.false.'}

    def commands(self, base, n=None):
        card = [line.replace(' -n full', ' -n ' + self.name) for line in base]
        edits = dict(nevents=n or self.n, iseed=self.seed, deltar_mode=self.mode,
                     deltar_damping=self.damping,
                     folding='2 2 1' if self.fold else '1 1 1')
        for i, line in enumerate(card):
            if line.startswith('set run_card ') and line.split()[2] in edits:
                key = line.split()[2]
                card[i] = f'set run_card {key} {edits[key]}'
        card.insert(-1, f'set run_card born_spreading {self.spread}')
        if self.name in ('kfoldsafe', 'mass0', 'mass', 'sprrepinspect', 'sprrep',
                         'helref', 'helsum'):
            card.insert(-1, 'set run_card nevt_job 5000')
        return card


def cases(proc):
    if proc in ('dy', 'top'):
        yield Case('v100', 4311, 2, 100000 if proc == 'dy' else 50000, virtual_min=1.)
        yield Case('exact', 4321, 2, in_s=True)
    if proc == 'dy':
        yield Case('grid', 4312, 2, surrogate=0)
        yield Case('check0', 4390, 0, 200000)
        yield Case('check', 4391, 2, 200000)
        yield Case('mass0', 4392, 0, 400000)
        yield Case('mass', 4393, 2, 400000)
        yield Case('sprrep', 4305, 2, 150000, spread=True)
        yield Case('sprrepinspect', 4306, 1, 150000, spread=True)
    if proc in ('dy', 'higgs'):
        yield Case('spr0', 4302, 0, spread=True)
        yield Case('sprinspect', 4303, 1, spread=True)
        yield Case('sprsafeinspect', 4304, 1, spread=True, damping=True)
        yield Case('spr', 4301, 2, spread=True)
        yield Case('kl0', 4330, 0, kl=True)
        yield Case('kl', 4331, 2, kl=True)
        yield Case('kfold0', 4333, 0, fold=True, kl=True)
        yield Case('combosafeinspect', 4340, 1, kl=True, spread=True, damping=True)
        yield Case('combosafe', 4341, 2, kl=True, spread=True, damping=True)
    if proc == 'top':
        yield Case('fold0', 4314, 0, fold=True)
        yield Case('foldinspect', 4315, 1, fold=True)
        yield Case('foldsafeinspect', 4316, 1, fold=True, damping=True)
        yield Case('fold', 4313, 2, fold=True)
        yield Case('safeinspect', 4350, 1, damping=True)
        yield Case('safe', 4351, 2, damping=True)
        yield Case('ksafeinspect', 4352, 1, 30000, kl=True, damping=True)
    yield Case('kfoldinspect', 4334, 1, fold=True, kl=True)
    yield Case('kfold', 4332, 2, fold=True, kl=True)
    yield Case('kfoldsafe', 4335, 2, fold=True, kl=True, damping=True)


def helicity_cases(proc):
    """Use a common training seed, with independent exports to retain both grids."""
    n = {'top': 50000, 'jet': 15000}[proc]
    return [Case('helref', 4410, 0, n), Case('helsum', 4410, 0, n, hel_sum=True)]


def edit_fks(text, updates):
    for key, val in updates.items():
        text, count = re.subn(r'(?m)^#' + re.escape(key) + r'\n[^\n]+', f'#{key}\n{val}', text)
        if count != 1:
            raise ValueError('expected one FKS card entry for ' + key)
    return text


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('process', choices=['dy', 'higgs', 'top', 'jet'])
    p.add_argument('work', type=Path)
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--events', type=int)
    p.add_argument('--driver', type=Path, default=Path('shower_deltar'))
    p.add_argument('--cards-only', action='store_true')
    p.add_argument('--helicity', choices=['helref', 'helsum'],
                   help='keep each helicity study in a separate export')
    p.add_argument('--only', nargs='+', help='subset of case names')
    args = p.parse_args()
    proc, work = args.process, args.work.resolve()
    if args.helicity:
        if proc not in ('top', 'jet') or args.only:
            p.error('--helicity requires top or jet and excludes --only')
        selected = [c for c in helicity_cases(proc) if c.name == args.helicity]
    else:
        if proc == 'jet':
            p.error('jet requires --helicity')
        selected = [c for c in cases(proc) if not args.only or c.name in args.only]
    export = proc + '_' + args.helicity if args.helicity else proc
    output = work / export
    if args.only and set(args.only) != {c.name for c in selected}:
        p.error('unknown case name for this process')
    if any(c.isspace() for c in str(work)):
        p.error('MadGraph command paths cannot have spaces')
    if not args.cards_only and (output.exists() or not args.driver.is_file()):
        p.error('use a fresh directory and supply the compiled validation driver')
    obs = work / 'observables'
    obs.mkdir(parents=True, exist_ok=True)
    base = dict(campaign.commands(proc, output, args.jobs, args.events))

    def run(name, commands):
        target = work / ((export if name == 'export' else proc) + '_' + name)
        card = target.with_suffix('.mg7')
        card.write_text('\n'.join(commands) + '\n')
        if not args.cards_only:
            with target.with_suffix('.log').open('w') as log:
                subprocess.run(['python3', 'bin/madgraph', card], stdout=log,
                               stderr=subprocess.STDOUT, check=True)

    run('export', base['export'])
    fks = output / 'Cards/FKS_params.dat'
    original = (Path('Template/NLO/Cards/FKS_params.dat') if args.cards_only else fks).read_text()
    for case in selected:
        card = edit_fks(original, case.fks())
        (work / f'{proc}_{case.name}.fks').write_text(card)
        if not args.cards_only:
            fks.write_text(card)
        run(case.name, case.commands(base['full'], args.events))
        if args.cards_only:
            continue
        path = output / 'Events' / case.name / 'events.lhe.gz'
        campaign.shower(path, proc, case.name, case.seed + 22000, obs, args.driver.resolve())


if __name__ == '__main__':
    main()

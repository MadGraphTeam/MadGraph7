#!/usr/bin/env python3
"""Generate independent controls for negative-weight sources and Δr.

Run from the MG7 root. Each launch performs fresh integration. Unlike the
initial campaign, these diagnostic samples always have zero ceiling share.
"""
import argparse
from dataclasses import dataclass, replace
from pathlib import Path
import os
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
    group_rows: bool = False
    sum_flows: bool = False
    scale_folds: int = 1
    guard: bool = False  # Historical controls predate forced-branch protection.
    profile: int = 0
    s_copies: int = 1
    xi_folds: int = 2
    generation_pt: float = 30.
    generation_radius: float = .7
    start_factor: float = 1.
    ordinary_factor: int = 1

    @property
    def folding(self):
        return f'{self.xi_folds} 2 1' if self.fold else '1 1 1'

    def fks(self):
        return {'MinVirtualFraction': str(self.virtual_min),
                **({'MCOrdinaryEnvelopeFactor': f'{self.ordinary_factor}.0d0'}
                   if self.ordinary_factor != 1 else {}),
                'VirtTrickSurrogate': str(self.surrogate),
                'MCVirtualInS': '.true.' if self.in_s else '.false.',
                'MCSumVirtualHelicities': '.true.' if self.hel_sum else '.false.',
                'MCGroupHistoryRows': '.true.' if self.group_rows else '.false.',
                'MCSumHistoryFlows': '.true.' if self.sum_flows else '.false.',
                'MCHistoryScaleFolds': str(self.scale_folds),
                'MCSFoldCopies': str(self.s_copies),
                'MCExplicitKLSum': '.true.' if self.kl else '.false.'}

    def commands(self, base, n=None):
        card = [line.replace(' -n full', ' -n ' + self.name) for line in base]
        edits = dict(nevents=n or self.n, iseed=self.seed, deltar_mode=self.mode,
                     deltar_damping=self.damping, deltar_guard=self.guard,
                     deltar_profile=self.profile,
                     folding=self.folding)
        if self.generation_pt != 30.:
            edits['ptj'] = self.generation_pt
        if self.generation_radius != .7:
            card.insert(-1, f'set run_card jetradius {self.generation_radius}')
        if self.start_factor != 1.:
            card.insert(-1, f'set run_card shower_scale_factor {self.start_factor}')
        for i, line in enumerate(card):
            if line.startswith('set run_card ') and line.split()[2] in edits:
                key = line.split()[2]
                card[i] = f'set run_card {key} {edits[key]}'
        card.insert(-1, f'set run_card born_spreading {self.spread}')
        if self.name in ('kfoldsafe', 'mass0', 'mass', 'sprrepinspect', 'sprrep',
                         'helref', 'helsum', 'kref', 'row', 'flow', 'rowflow', 'rowflowsafe',
                         'rowflowslice', 'slice', 'ksafeaudit') or self.guard:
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


def history_cases(proc):
    """Common-seed DY null test, then independent top-pair comparisons."""
    if proc == 'dy':
        for name in ('kref', 'row'):
            yield Case(name, 4421, 0, 10000, fold=True, kl=True, group_rows=name == 'row')
        yield Case('slice', 4426, 0, 30000, fold=True, kl=True, scale_folds=2)
    elif proc == 'top':
        for seed, name in enumerate(('kref', 'row', 'flow', 'rowflow', 'rowflowsafe'), 4420):
            transfer = name == 'rowflowsafe'
            yield Case(name, seed, 2 if transfer else 0, fold=True, kl=True,
                       damping=transfer, group_rows=name.startswith('row'), sum_flows='flow' in name)
        yield Case('rowflowslice', 4425, 0, fold=True, kl=True,
                   group_rows=True, sum_flows=True, scale_folds=2)


def pairing_case():
    """Mode 1 for the same damped, folded KL prescription as kfoldsafe."""
    return Case('ksafeaudit', 4427, 1, fold=True, kl=True, damping=True)


def profile_cases(proc):
    """Independent unweighting tests and paired diagnostics with the guard on."""
    opts = dict(fold=True, kl=True, damping=True, guard=True,
                n=10000 if proc == 'jet' else 50000)
    return [Case('guardinspect', 4427, 1, **opts),
            Case('symminspect', 4427, 1, profile=1, **opts),
            Case('guarded', 4430, 2, **opts),
            Case('symmetric', 4431, 2, profile=1, **opts)]


def combined_cases():
    """Hold the profile, folding and KL sum fixed. Change one control at a time."""
    opts = dict(fold=True, kl=True, damping=True, guard=True, profile=1,
                group_rows=True, hel_sum=True)
    return [Case('hidden', 4530, 1, **opts),
            Case('combined', 4531, 1, in_s=True, **opts),
            Case('distributed', 4532, 1, in_s=True, spread=True, **opts),
            Case('combinedrun', 4533, 2, in_s=True, **opts),
            Case('distributedrun', 4534, 2, in_s=True, spread=True, **opts)]


def confirmation_cases(proc='top'):
    """Independent, high-statistics generation of the selected control and transfer."""
    if proc == 'jet':
        return [replace(c, name=name, seed=seed, n=50000, ordinary_factor=4)
                for c in combined_cases()
                for base, name, seed in [('distributed', 'repinspect', 4860),
                                         ('distributedrun', 'repdirect', 4861)]
                if c.name == base]
    if proc != 'top':
        raise ValueError('only top and jet have independent confirmation runs')
    return [replace(c, name=name, seed=seed, n=200000)
            for c in combined_cases()
            for base, name, seed in [('combined', 'repinspect', 4850),
                                     ('combinedrun', 'repdirect', 4851)]
            if c.name == base]


def start_cases():
    """Vary the MG7 starting scale and its matching terms in fresh integrations."""
    ref = confirmation_cases()[0]
    return [ref, replace(ref, name='startdown', seed=4852, start_factor=.5),
            replace(ref, name='startup', seed=4853, start_factor=2.)]


def copy_cases(proc):
    """Test conditional copies and ordinary folding at the same total cost in folds."""
    opts = dict(fold=True, kl=True, damping=True, guard=True, n=10000 if proc == 'jet' else 50000)
    return [Case('scbase', 4630, 0, **opts),
            Case('sc2', 4631, 0, s_copies=2, **opts),
            Case('sc4', 4632, 0, s_copies=4, **opts),
            Case('fold4', 4633, 0, xi_folds=4, **opts),
            Case('fold8', 4634, 0, xi_folds=8, **opts)]


def boundary_cases():
    """Change one generation cut at a time, keeping the output analysis fixed."""
    opts = dict(fold=True, kl=True, damping=True, guard=True, profile=1, n=10000)
    return [Case('cut10', 4732, 1, generation_pt=10., **opts),
            Case('cut20', 4730, 1, generation_pt=20., **opts),
            Case('radius4', 4731, 1, generation_radius=.4, **opts)]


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
    p.add_argument('--higgs-model', type=Path, help='path to a local HC_NLO_X0_UFO-heft')
    p.add_argument('--cards-only', action='store_true')
    group = p.add_mutually_exclusive_group()
    group.add_argument('--profile', choices=[c.name for c in profile_cases('dy')])
    group.add_argument('--combined', choices=[c.name for c in combined_cases()])
    group.add_argument('--confirm', choices=[c.name for c in confirmation_cases()])
    group.add_argument('--start', choices=[c.name for c in start_cases()])
    group.add_argument('--copies', choices=[c.name for c in copy_cases('dy')])
    group.add_argument('--boundary', choices=[c.name for c in boundary_cases()])
    group.add_argument('--helicity', choices=['helref', 'helsum'],
                       help='keep each helicity study in a separate export')
    group.add_argument('--history', choices=sorted({c.name for proc in ('dy', 'top')
                                                   for c in history_cases(proc)} | {pairing_case().name}),
                       help='keep channel events and scalar MINT audit files for this case')
    p.add_argument('--only', nargs='+', help='subset of case names')
    args = p.parse_args()
    proc, work = args.process, args.work.resolve()
    if args.start:
        if proc != 'top':
            p.error('--start requires the top sample')
        selected = [c for c in start_cases() if c.name == args.start]
        os.environ['MG7_MINT_AUDIT'] = '1'
    elif args.confirm:
        if proc not in ('top', 'jet'):
            p.error('--confirm requires top or jet')
        selected = [c for c in confirmation_cases(proc) if c.name == args.confirm]
        os.environ['MG7_MINT_AUDIT'] = '1'
    elif args.boundary:
        if proc != 'jet':
            p.error('--boundary requires the jet sample')
        selected = [c for c in boundary_cases() if c.name == args.boundary]
        os.environ['MG7_MINT_AUDIT'] = '1'
    elif args.copies:
        selected = [c for c in copy_cases(proc) if c.name == args.copies]
        os.environ['MG7_MINT_AUDIT'] = '1'
    elif args.combined:
        selected = [c for c in combined_cases() if c.name == args.combined]
        os.environ['MG7_MINT_AUDIT'] = '1'
    elif args.profile:
        selected = [c for c in profile_cases(proc) if c.name == args.profile]
        os.environ['MG7_MINT_AUDIT'] = '1'
    elif args.helicity:
        if proc not in ('top', 'jet') or args.only:
            p.error('--helicity requires top or jet and excludes --only')
        selected = [c for c in helicity_cases(proc) if c.name == args.helicity]
    elif args.history:
        selected = [c for c in history_cases(proc) if c.name == args.history]
        if args.history == pairing_case().name and proc in ('dy', 'top', 'higgs'):
            selected = [pairing_case()]
        if not selected or args.only:
            p.error('choose a history case for this process without --only')
        os.environ['MG7_MINT_AUDIT'] = '1'
    else:
        if proc == 'jet':
            p.error('jet requires --helicity')
        selected = [c for c in cases(proc) if not args.only or c.name in args.only]
    separate = (args.helicity or args.history or args.profile or args.combined or
                args.copies or args.boundary or args.confirm or args.start)
    export = proc + '_' + separate if separate else proc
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
    if proc == 'higgs' and args.higgs_model:
        base['export'] = [cmd.replace('HC_NLO_X0_UFO-heft', str(args.higgs_model.resolve()))
                          for cmd in base['export']]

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

#!/usr/bin/env python3
"""Independent top comparisons against a fresh, native, mode-1 reference."""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from analyse import write
from analyse_start import compare_cases
from analyse_guarded import compare_transfer, get_run
from analyse_sources import observables
from pilot import PROFILES, pilot
from sources import confirmation_cases


def check_module(export, name):
    """Verify the variant against the injected scalar generator, including the null."""
    source = (export/'SubProcesses'/'fks_singular.f').read_text()
    if name == 'repinspect':
        if 'module angular_test' in source:
            raise ValueError('reference has an angular insertion')
        return
    c, freeze, _ = PROFILES[name]
    expected = ((HERE/'angular.f').read_text().replace('ANGULAR_CUT', str(c)+'d0')
                .replace('ANGULAR_FREEZE', '.true.' if freeze else '.false.')
                .replace('ANGULAR_SHADOW', '.false.'))
    if name in ('angle05', 'angle025'):
        # Originally the scalar constraint was enforced by MG7_MINT_AUDIT.
        # Only step 2 uses the stored factors in mode 1. Also accept those
        # two samples with the equivalent earlier storage optimization.
        source = source.replace('only: imode\n', 'only: imode,native_mc_capacity\n', 1)
        if 'angular pilot requires scalar MINT' not in source:
            source = source.replace('      if (nexternal.ne.5.or.nincoming.ne.2)',
                                    '      if (native_mc_capacity.ne.1)\n'
                                    "     $    error stop 'angular pilot requires scalar MINT'\n"
                                    '      if (nexternal.ne.5.or.nincoming.ne.2)', 1)
        source = source.replace('imode.eq.2.and.freeze', 'freeze')
    if not source.startswith(expected):
        raise ValueError(f'{export}: unexpected angular implementation or parameters')


def analyse(ref, work, out, names, direct=()):
    if not names or any(name.startswith('joint') or name == 'anglepaired' for name in names):
        raise ValueError('supply at least one mode-1 variant')
    if any(name.replace('joint', 'angle') not in names for name in direct):
        raise ValueError('direct sample needs a matching mode-1 sample')
    exports = [(ref, confirmation_cases()[0])] + [(work, pilot(name)) for name in names]
    parameters = dict(repinspect=(0., True), **{k: v[:2] for k, v in PROFILES.items()})
    for root, case in exports:
        check_module(root/('top_'+case.name), case.name)
    results = compare_cases(exports)
    if any(r['n'] != case.n for r, (_, case) in zip(results['samples'], exports, strict=True)):
        raise ValueError('unexpected sample size')
    out.mkdir(parents=True, exist_ok=True)
    for kind, rows in results.items():
        for r in rows:
            c, freeze = parameters[r['run']]
            r.update(c=c, native_owner=int(freeze))
            if kind == 'bins':
                r['change_percent'] = r.pop('scale_percent')
                r['change_error'] = r.pop('scale_error')
        write(out/f'pilot_{kind}.csv', rows)
    if not direct:
        return
    fractions, bins, checks, samples = [], [], [], []
    variables = observables('top')
    for name in direct:
        check_module(work/('top_'+name), name)
        control = name.replace('joint', 'angle')
        if PROFILES[control][:2] != PROFILES[name][:2] or pilot(name).mode != 2:
            raise ValueError('incompatible angular parameters')
        pair = [get_run(work, 'top', pilot(k), variables) for k in (control, name)]
        if any(item[1]['n'] != pilot(name).n for item in pair):
            raise ValueError('unexpected transfer sample size')
        samples.append(pair[1][1])
        compare_transfer(*pair, variables, dict(control=control, direct_run=name),
                         fractions, bins, checks)
    for kind, rows in dict(fractions=fractions, bins=bins, checks=checks, samples=samples).items():
        write(out/f'pilot_transfer_{kind}.csv', rows)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('reference', type=Path, help='work directory containing top_repinspect')
    p.add_argument('work', type=Path, help='pilot work directory')
    p.add_argument('out', type=Path)
    p.add_argument('--names', nargs='+', choices=[n for n in PROFILES if n.startswith('angle')
                                                and n != 'anglepaired'],
                   default=['angle05', 'angle025', 'angle10', 'anglefree'])
    p.add_argument('--direct', nargs='*', choices=['joint05', 'joint025'], default=[])
    a = p.parse_args()
    analyse(a.reference, a.work, a.out, a.names, a.direct)

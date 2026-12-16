#!/usr/bin/env python3
"""Reproduce the unmerged QCD benchmarks on one process at a time.

Run from the MadGraph7 root with DELTAR_PYTHIA8 and PYTHIA8DATA set. Writes
MG command files, run logs and shower inputs under a separate work directory.
Use --cards-only to inspect commands before running. No job submission.
"""
import argparse
import gzip
from pathlib import Path
import shutil
import subprocess

from replay import replay


PROCESSES = {
    'dy': ('e+ e-', 100000, 2001),
    'higgs': ('x0 / t a QNP=1', 100000, 3002),
    'top': ('t t~', 50000, 2200),
    'jet': ('e+ e- j', 10000, 2200),
    'dyfold': ('e+ e-', 50000, 2401),
}


def settings(proc):
    # (run name, generation seed, mode, strength, ceiling share, shower seed)
    if proc == 'dyfold':
        return [('foldref', 2401, 0, 1, 0, 13551),
                ('foldnew', 2402, 2, 1, 0, 13552)]
    cases = [('reference', PROCESSES[proc][2], 0, 1, 0, 13551),
             ('full', 2201, 2, 1, 0, 13552)]
    if proc != 'jet':
        cases += [('inspect', 2202, 1, 1, 1, 30001),
                  ('ceiling', 2203, 2, 1, 1, 13553)]
    if proc == 'dy':
        cases += [('half', 2204, 2, 0.5, 0, 13554),
                  ('softer', 2205, 2, 1, 0, 13555),
                  ('hard', 2206, 2, 1, 0, 13556),
                  ('caponly', 2207, 2, 0, 1, 13557)]
    return cases


def commands(proc, output, jobs, nevents):
    final, default_n, _ = PROCESSES[proc]
    model = 'HC_NLO_X0_UFO-heft' if proc == 'higgs' else 'loop_sm-no_b_mass'
    options = ['set ninja None --no_save', 'set collier None --no_save',
               'set auto_update 0 --no_save', 'set automatic_html_opening False --no_save']
    yield 'export', options + [f'import model {model}', 'define p = p b b~',
                              'define j = p', f'generate p p > {final} [QCD]',
                              f'output {output}']
    for name, seed, mode, r, cap, _ in settings(proc):
        card = ['set run_mode 2 --no_save', f'set nb_core {jobs} --no_save'] + options
        card += [f'launch {output} -n {name}', 'order=NLO', 'fixed_order=OFF',
                 'shower=OFF', 'madspin=OFF', 'reweight=OFF', 'done']
        params = dict(nevents=nevents or default_n, iseed=seed, ebeam1=6500,
                      ebeam2=6500, pdlabel='nn23nlo', parton_shower='PYTHIA8',
                      mcatnlo_delta=True, ickkw=0, reweight_scale=False,
                      reweight_pdf=False, folding='2 2 1' if proc == 'dyfold' else '1 1 1',
                      # This campaign predates the power-suppressed profile.
                      deltar_mode=mode, deltar_strength=r, deltar_cap=cap, deltar_trials=1,
                      deltar_damping=False, deltar_guard=False, deltar_profile=0,
                      deltar_qfactor={'softer': 0.5, 'hard': 2.0}.get(name, 1.0))
        if proc in ('dy', 'dyfold', 'jet'):
            params['mll_sf'] = 60
        if proc == 'jet':
            params['ptj'] = 30
        card.extend(f'set run_card {key} {value}' for key, value in params.items())
        if proc == 'higgs':
            card.extend('set param_card ' + item for item in (
                'frblock 1 1000', 'frblock 2 1', 'frblock 3 1', 'frblock 14 1', 'mass 25 125'))
        yield name, card + ['done']


def shower(source, proc, name, seed, obs, driver):
    paired = name == 'inspect'
    prefix = obs / (proc + '_' + ('closure' if paired else name))
    with gzip.open(source, 'rb') as src, prefix.with_suffix('.lhe').open('wb') as dst:
        shutil.copyfileobj(src, dst)
    prefixes = [prefix]
    if paired:
        capped = obs / (proc + '_replay')
        with prefix.with_suffix('.lhe').open() as src, capped.with_suffix('.lhe').open('w') as dst, \
                capped.with_suffix('.weights.csv').open('w', newline='') as weights:
            replay(src, dst, weights)
        prefixes.append(capped)
    for prefix in prefixes:
        args = [driver, '--lhe', prefix.with_suffix('.lhe'), '--out', prefix, '--seed', str(seed)]
        if paired:
            args.append('--event-seeds')
        with prefix.with_suffix('.log').open('w') as log:
            subprocess.run(args, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('process', choices=PROCESSES)
    parser.add_argument('work', type=Path)
    parser.add_argument('--driver', type=Path, default=Path('shower_deltar'))
    parser.add_argument('--jobs', type=int, default=12)
    parser.add_argument('--events', type=int)
    parser.add_argument('--cards-only', action='store_true')
    args = parser.parse_args()
    proc, work = args.process, args.work.resolve()
    output = work / proc
    obs = work / 'observables'
    obs.mkdir(exist_ok=True, parents=True)
    if not args.cards_only and output.exists():
        parser.error(f'choose a fresh output directory, {output} already exists')
    if not args.cards_only and not args.driver.is_file():
        parser.error('build the validation driver first (README_shower.md)')
    if any(c.isspace() for c in str(work)):
        parser.error('MadGraph command paths cannot have spaces')
    seeds = {name: seed for name, *_, seed in settings(proc)}
    for name, commands_list in commands(proc, output, args.jobs, args.events):
        prefix = work / (proc + '_' + name)
        card = prefix.with_suffix('.mg7')
        card.write_text('\n'.join(commands_list) + '\n')
        if args.cards_only:
            continue
        with prefix.with_suffix('.log').open('w') as log:
            subprocess.run(['python3', 'bin/madgraph', card], stdout=log,
                           stderr=subprocess.STDOUT, check=True)
        if name == 'export':
            if not (output / 'SubProcesses').is_dir():
                raise RuntimeError(f'export failed, see {prefix}.log')
            continue
        source = output / 'Events' / name / 'events.lhe.gz'
        if not source.exists():
            raise RuntimeError(f'generation failed, see {prefix}.log')
        shower(source, proc, name, seeds[name], obs, args.driver.resolve())


if __name__ == '__main__':
    main()

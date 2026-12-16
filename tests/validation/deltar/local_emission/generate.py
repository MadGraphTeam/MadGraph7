#!/usr/bin/env python3
"""Build the four mode-3 benchmarks or their independent Delta controls.

Run from the MadGraph7 root. The optional weak-coupling experiments change
only fresh private exports, and are unsuitable for physics samples.
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import campaign
from sources import Case, edit_fks
from joint_scan.generate import private_edit


def execute(command, card):
    with card.with_suffix('.log').open('w') as log:
        subprocess.run([sys.executable, command, card], check=True,
                       stdout=log, stderr=subprocess.STDOUT)


def fix_coupling(export, level):
    # The MC@NLO-Delta control still needs a Delta that goes to one in
    # the weak limit on its support. This power is NOT a retabulation.
    lam = 2.**-level
    private_edit(export, 'Source/alfas_functions.f', '      ALPHAS=ALPHAS_FROM_GRIDS(Q)',
                 f'      ALPHAS={.118*lam:.16f}d0 ! fixed coupling test')
    private_edit(export, 'SubProcesses/montecarlocounter.f', '      probne = wgt_sudakov',
                 f'''      probne = wgt_sudakov
      if (probne.gt.0d0.and.probne.lt.1d0)
     $   probne=probne**{lam:.9f}d0''')


def cards(args):
    local = args.mode == 3
    case = Case('first' if local else 'delta', args.seed, args.mode,
                n=args.events, fold=True, xi_folds=args.folds, in_s=True,
                hel_sum=True, guard=True, damping=True, kl=args.kl,
                ordinary_factor=args.envelope, start_factor=args.start,
                generation_pt=args.ptj)
    commands = dict(campaign.commands(args.process, args.export, args.jobs, args.events))
    lines = commands['export']
    if args.model:
        lines = ['import model ' + str(args.model.resolve()) if line.startswith('import model ')
                 else line for line in lines]
    run = case.commands(commands['full'], args.events)
    settings = {'nevt_job': args.split}
    if local:
        settings.update(deltar_qcut=args.cut, deltar_ratio=args.ratio,
                        deltar_density=args.density, deltar_kernel=args.kernel,
                        deltar_sudakov_remnant=args.sudakov_remnant,
                        deltar_run_hard=not args.fixed_hard,
                        deltar_running=not args.fixed_scales and args.level is None)
    for key, value in settings.items():
        item = f'set run_card {key} '
        run = [line for line in run if not line.startswith(item)]
        run.insert(-1, item + str(value))
    return case, lines, run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("export", type=Path, help="new directory for this one process and seed")
    p.add_argument("process", choices=('top', 'dy', 'higgs', 'jet'))
    p.add_argument("--mode", choices=(0, 3), default=3, type=int)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--events", type=int, required=True)
    p.add_argument("--jobs", type=int, default=3)
    p.add_argument("--split", type=int, default=2500, help="maximum events per generation job")
    p.add_argument("--folds", type=int, choices=(1, 2, 4, 8, 16, 32), default=2)
    p.add_argument("--envelope", type=int, default=2)
    p.add_argument("--start", type=float, default=1.)
    p.add_argument("--ptj", type=float, default=30.)
    p.add_argument("--cut", type=float, default=1.)
    p.add_argument("--ratio", type=float, default=1.5)
    p.add_argument("--density", type=float, default=1.)
    p.add_argument("--kernel", type=int, choices=(0, 1, 2), default=0,
                   help="0 guided, 1 bounded native, 2 no upper bound on the native counterterm")
    p.add_argument("--sudakov-remnant", action="store_true", help="dress F with first-step survival")
    p.add_argument("--fixed-hard", action="store_true", help="apply running factors only to the hazard")
    p.add_argument("--fixed-scales", action="store_true", help="turn off the first-step scale change")
    p.add_argument("--kl", action="store_true", help="history sum for a separate mode 0 control")
    p.add_argument("--model", type=Path, help="local path to the Higgs EFT model")
    p.add_argument("--level", type=int, choices=range(9),
                   help="test only, fixed alpha_s = 0.118 times 2**(-level)")
    p.add_argument("--prepare-only", action="store_true")
    args = p.parse_args()
    out = args.export = args.export.resolve()
    if not Path('bin/madgraph').is_file():
        p.error('work in the MadGraph7 root')
    if out.exists() or min(args.seed, args.events, args.jobs, args.split, args.envelope) <= 0:
        p.error('use a new export directory and positive counts')
    if args.kl and args.mode != 0:
        p.error('mode 3 implements its own sum over radiation maps')
    if args.model and args.process != 'higgs':
        p.error('--model applies to the Higgs EFT benchmark')
    if args.ptj != 30. and args.process != 'jet':
        p.error('--ptj applies to the jet benchmark')
    if args.mode == 0 and (args.cut, args.ratio, args.density, args.fixed_scales, args.kernel,
                           args.sudakov_remnant, args.fixed_hard) != (1., 1.5, 1., False, 0, False, False):
        p.error('first-emission settings only apply to mode 3')
    os.environ.update(MG7_MINT_AUDIT='1', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    out.parent.mkdir(parents=True, exist_ok=True)
    case, build, run = cards(args)
    path = out.parent / (out.name + '_export.mg7')
    path.write_text('\n'.join(build) + '\n')
    execute('bin/madgraph', path)
    fks = out/'Cards/FKS_params.dat'
    private_edit(out, 'Cards/FKS_params.dat', fks.read_text(), edit_fks(fks.read_text(), case.fks()))
    if args.level is not None:
        fix_coupling(out, args.level)
    card = out.parent / (out.name + '_run.mg7')
    card.write_text('\n'.join(run) + '\n')
    card.with_suffix('.json').write_text(json.dumps(vars(args), default=str, indent=2) + '\n')
    if not args.prepare_only:
        execute('bin/madgraph', card)
        if not (out/'Events'/case.name/'events.lhe.gz').is_file():
            raise RuntimeError(f'no event file, see {card.with_suffix(".log")}')


if __name__ == '__main__':
    main()

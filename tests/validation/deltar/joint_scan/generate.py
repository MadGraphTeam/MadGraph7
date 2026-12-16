#!/usr/bin/env python3
"""Private fixed-coupling stress test of the complete guarded transfer.

Run from the MG7 root. All source edits are local to a fresh process export.
This controlled deformation rescales the exponent of the tabulated Δ and
fixes the hard, auxiliary and output shower couplings to the same value.
It must not be used to make physics event samples.
"""
import argparse
from dataclasses import replace
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import campaign
from sources import confirmation_cases, edit_fks


def case_for(level, count=100000, extension=False):
    if extension:
        if level not in range(6, 9):
            raise ValueError('expected 1/64, 1/128 or 1/256 for the fixed-cut extension')
        return replace(confirmation_cases()[0], name=f'fixed{level}', seed=5850+level, n=count)
    if level not in range(7):
        raise ValueError('expected a power of two from 1 to 1/64')
    return replace(confirmation_cases()[0], name=f'joint{level}', seed=5750+level, n=count)


def change(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f'expected one copy of {old!r}')
    return source.replace(old, new)


def private_edit(root, name, old, new):
    path = root/name
    if path.is_symlink() or not path.resolve().is_relative_to(root.resolve()):
        raise ValueError(f'not a private export file: {path}')
    source = change(path.read_text(), old, new)
    # A fresh file also works when the export used a hard link.
    sibling = path.with_suffix('.joint')
    with sibling.open('x') as f:
        f.write(source)
    sibling.replace(path)


def deform(root, level):
    lam = 2.**(-level)
    alpha = f'{.118*lam:.16f}'
    private_edit(root, 'Source/alfas_functions.f', '      ALPHAS=ALPHAS_FROM_GRIDS(Q)',
                 f'      ALPHAS={alpha}d0 ! fixed coupling stress test')
    private_edit(root, 'SubProcesses/montecarlocounter.f', '      probne = wgt_sudakov',
                 f'''      probne = wgt_sudakov
      if (probne.gt.0d0.and.probne.lt.1d0)
     $   probne=probne**{lam:.9f}d0''')
    private_edit(root, 'SubProcesses/deltar_shower.cc',
                 '    if (!shower) shower.reset(new DeltaRShower(beams[0],beams[1],ncol));',
                 '''    if (!shower) {
      constexpr double alpha = %s;
      shower.reset(new DeltaRShower(beams[0],beams[1],ncol,{
        "SpaceShower:alphaSorder = 0", "TimeShower:alphaSorder = 0",
        "SpaceShower:alphaSvalue force = %s", "TimeShower:alphaSvalue force = %s"}));
      Pythia& py = shower->pythiaObject();
      for (const std::string sh : {"SpaceShower", "TimeShower"})
        if (std::abs(py.parm(sh + ":alphaSvalue") - alpha) > 1.e-12
            || py.mode(sh + ":alphaSorder") != 0)
          throw DeltaRShowerError("Fixed auxiliary coupling readback failed");
      const auto previous = std::cout.precision(15);
      std::cout << "MG7_JOINT alpha = " << alpha << std::endl;
      std::cout.precision(previous);
    }''' % (alpha, alpha, alpha))


def build(work):
    """Use the production validation driver with only the two coupling locks changed."""
    fj = Path('Template/NLO/Source/FJCORE')
    py = Path(os.environ['PYTHIA8'])
    src = (HERE.parent/'shower.cc').read_text()
    src = change(src, 'lock(std::string(sh) + ":alphaSvalue", "0.118", mg);',
                 '''const char *fixed = std::getenv("MG7_JOINT_ALPHA");
    if (!fixed || !(std::atof(fixed)>0. && std::atof(fixed)<=0.118)) return 1;
    lock(std::string(sh) + ":alphaSvalue", fixed, "joint fixed coupling test");''')
    src = change(src, 'lock(std::string(sh) + ":alphaSorder", "1", mg);',
                 'lock(std::string(sh) + ":alphaSorder", "0", "joint fixed coupling test");')
    src = change(src, 'pythia.readString(s.key + " = " + s.value)',
                 '''pythia.readString(s.key +
        (s.key.find(":alphaSvalue") != std::string::npos ? " force = " : " = ") + s.value)''')
    # Local first-emission tests use a second, post-branching instance.
    # PYTHIA's usual lower limit on alphaSvalue applies there as well.
    src = change(src, 'pythiaH->readString(s.key + " = " + s.value)',
                 '''pythiaH->readString(s.key +
        (s.key.find(":alphaSvalue") != std::string::npos ? " force = " : " = ") + s.value)''')
    (work/'fixed.cc').write_text(src)
    subprocess.run(['g++', '-std=c++17', '-O2', '-Wall', '-I'+str(fj), '-I'+str(py/'include'),
                    work/'fixed.cc', fj/'fjcore.cc', '-L'+str(py/'lib'),
                    '-Wl,-rpath,'+str(py/'lib'), '-lpythia8', '-ldl', '-o', work/'shower_fixed'],
                   check=True)


def run(card, log):
    with log.open('w') as out:
        subprocess.run([sys.executable, 'bin/madgraph', card], stdout=out,
                       stderr=subprocess.STDOUT, check=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('action', choices=['build', 'prepare', 'generate', 'shower'])
    p.add_argument('level', type=int, nargs='?', choices=range(9))
    p.add_argument('--extension', action='store_true', help='new seeds, only fixed cuts at weaker couplings')
    p.add_argument('--jobs', type=int, default=4)
    p.add_argument('--events', type=int, default=100000)
    p.add_argument('--trials', type=int, default=8)
    a = p.parse_args()
    work = a.work.resolve()
    work.mkdir(parents=True, exist_ok=True)
    if a.action == 'build':
        build(work)
        return
    if a.level is None or min(a.events, a.trials, a.jobs) < 1:
        p.error('supply a level and positive counts')
    case = case_for(a.level, a.events, a.extension)
    root = work / ('top_'+case.name)
    os.environ['MG7_MINT_AUDIT'] = '1'
    if a.action == 'prepare':
        if root.exists():
            p.error('export must be fresh')
        commands = dict(campaign.commands('top', root, a.jobs, case.n))
        script = work/f'{root.name}_export.mg7'
        script.write_text('\n'.join(commands['export'])+'\n')
        run(script, script.with_suffix('.log'))
        deform(root, a.level)
        path = root/'Cards/FKS_params.dat'
        card = edit_fks(path.read_text(), case.fks())
        private_edit(root, 'Cards/FKS_params.dat', path.read_text(), card)
        settings = '\n'.join(case.commands(commands['full']))+'\n'
        settings = change(settings, 'set run_card deltar_trials 1\n',
                          f'set run_card deltar_trials {a.trials}\n')
        root.with_suffix('.mg7').write_text(settings)
    if a.action == 'generate':
        run(root.with_suffix('.mg7'), root.with_suffix('.log'))
        if not (root/'Events'/case.name/'events.lhe.gz').is_file():
            raise RuntimeError('missing generation output')
    if a.action == 'shower':
        os.environ['MG7_JOINT_ALPHA'] = f'{.118*2.**(-a.level):.16f}'
        obs = work/'observables'
        obs.mkdir(exist_ok=True)
        campaign.shower(root/'Events'/case.name/'events.lhe.gz', 'top', case.name,
                        22000+case.seed, obs, work/'shower_fixed')


if __name__ == '__main__':
    main()

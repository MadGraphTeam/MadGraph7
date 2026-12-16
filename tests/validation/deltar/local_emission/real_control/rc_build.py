#!/usr/bin/env python3
"""Build the independent real-emission reference libraries.

Matrix elements come from a stock MG5_aMC v3.7.0 standalone export (not MG7),
PDFs from MG7's unmodified NNPDFDriver.f with the nn23nlo grid, and the
running coupling from a symbol-renamed copy of MG7's alfas_functions.f.
Everything is written under WORK; nothing in an existing export changes.

  rc_build.py WORK --mg5 MG5_ROOT --mg7 MG7_ROOT --card PARAM_CARD [--proc top dy]

The top card gets DECAY 6 = 0, as the MG7 aMC@NLO launch does for the
coloured final state ("For gauge cancellation, the width of 't' has been set
to zero", see common_run_interface.py). The Z width stays.
"""
import argparse
import re
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
FINAL = {'top': 't t~ j', 'dy': 'e+ e- j'}


def export(work, mg5, proc):
    out = work / f's5_{proc}'
    if out.is_dir():
        return out
    card = work / f's5_{proc}.mg5'
    card.write_text('\n'.join([
        'set auto_update 0 --no_save',
        'set automatic_html_opening False --no_save',
        'import model loop_sm-no_b_mass',
        'define p = p b b~',
        'define j = p',
        f'generate p p > {FINAL[proc]}',
        f'output standalone {out} --prefix=int', '']))
    with (work / f's5_{proc}.log').open('w') as log:
        subprocess.run(['python3', 'bin/mg5_aMC', str(card)], cwd=mg5, stdout=log,
                       stderr=subprocess.STDOUT, check=True)
    return out


def param_card(work, card, proc):
    text = Path(card).read_text()
    if proc == 'top':
        new, n = re.subn(r'(?m)^DECAY\s+6\s+\S+', 'DECAY 6 0.000000e+00', text)
        if n != 1:
            raise ValueError('expected one DECAY 6 line')
        text = new
    out = work / f'param_card_{proc}.dat'
    out.write_text(text)
    return out


def renamed_alphas(work, mg7):
    """MG7 alfas_functions.f with private names, so the MG5 model's own
    ALPHAS cannot be picked up by mistake. Only names change."""
    src = (Path(mg7) / 'Template/NLO/Source/alfas_functions.f').read_text()
    reps = [(r'\bALPHAS_from_grids\b', 'RC7AS_GRIDS'), (r'\balphas_not_timed\b', 'RC7AS_NT'),
            (r'\bALPHAS\b', 'RC7_ALPHAS'), (r'\bNEWTON1\b', 'RC7NEWTON1'),
            (r'\balfaw\b', 'rc7alfaw'), (r'\balfa\b', 'rc7alfa'),
            (r'\bmfrun\b', 'rc7mfrun'), (r'/QMASS/', '/RC7QMASS/')]
    for old, new in reps:
        src = re.sub(old, new, src, flags=re.IGNORECASE)
    src = src.replace("include 'alfas.inc'",
                      '      integer nloop\n      double precision asmz\n'
                      '      common/rc7_ablock/asmz,nloop')
    # the include line is indented in the source; normalise both spellings
    src = re.sub(r"(?im)^\s*include\s+'alfas\.inc'\s*$",
                 '      integer nloop\n      double precision asmz\n'
                 '      common/rc7_ablock/asmz,nloop', src)
    out = work / 'rc7_alfas.f'
    out.write_text(src)
    return out


def build(work, mg5, mg7, card, proc):
    exp = export(work, mg5, proc)
    bdir = work / f'build_{proc}'
    bdir.mkdir(exist_ok=True)
    ff = ['gfortran', '-O2', '-fPIC', '-w', '-ffixed-line-length-132', '-fno-automatic']
    f90 = ['gfortran', '-O2', '-fPIC', '-Wall', '-Wno-unused-dummy-argument']
    objs = []

    def cc(cmd, src, obj):
        subprocess.run(cmd + ['-c', str(src), '-o', str(obj)], check=True, cwd=bdir)
        objs.append(obj)

    for sub in ('MODEL', 'DHELAS'):
        for src in sorted((exp / 'Source' / sub).glob('*.f')):
            if src.name in ('testprog.f',):
                continue
            cc(ff + ['-I', str(exp / 'Source' / sub)], src, bdir / f'{sub}_{src.stem}.o')
    for pdir in sorted((exp / 'SubProcesses').glob('P1_*')):
        cc(ff + ['-I', str(pdir)], pdir / 'matrix.f', bdir / f'{pdir.name}.o')
    cc(ff + ['-I', str(exp / 'SubProcesses')], HERE / 'rc_me_common.f', bdir / 'rc_me_common.o')
    cc(ff, HERE / f'rc_me_{proc}.f', bdir / f'rc_me_{proc}.o')
    cc(ff, renamed_alphas(work, mg7), bdir / 'rc7_alfas.o')
    cc(ff, Path(mg7) / 'Template/Common/Source/PDF/NNPDFDriver.f', bdir / 'nnpdf.o')
    cc(f90, HERE / 'rc_integrand.f90', bdir / 'rc_integrand.o')
    lib = work / f'librc_{proc}.so'
    subprocess.run(['gfortran', '-shared', '-o', str(lib)] + [str(o) for o in objs], check=True)
    pc = param_card(work, card, proc)
    return lib, pc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('--mg5', type=Path, required=True)
    ap.add_argument('--mg7', type=Path, required=True)
    ap.add_argument('--card', type=Path, required=True)
    ap.add_argument('--proc', nargs='+', default=['top', 'dy'], choices=['top', 'dy'])
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    for proc in a.proc:
        lib, pc = build(a.work.resolve(), a.mg5.resolve(), a.mg7.resolve(), a.card, proc)
        print(proc, lib, pc)


if __name__ == '__main__':
    main()

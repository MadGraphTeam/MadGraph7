#!/usr/bin/env python3
"""Build the independent gluon-fusion Higgs real-emission reference library.

Matrix elements come from a stock MG5_aMC v3.7.0 standalone export (not MG7)
of `p p > x0 j / t QNP=1` with a private copy of the HC_NLO_X0_UFO model
(restriction `heft`), PDFs from MG7's unmodified NNPDFDriver.f with the
nn23nlo grid, and the running coupling from a symbol-renamed copy of MG7's
alfas_functions.f. Everything is written under WORK.

  hc_build.py WORK --mg5 MG5_ROOT --mg7 MG7_ROOT --model HC_NLO_X0_UFO_DIR \
              --card PARAM_CARD

PARAM_CARD should be the param card of the MG7 run under test (here
local_radiation/runs/higgs_dr/Cards/param_card.dat). Its aS entry is
irrelevant: alpha_s is set explicitly (0.118 fixed, or MG7's running).
"""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from rc_build import renamed_alphas  # noqa: E402  (same MG7 alpha_s copy as real_control)


def export(work, mg5, model):
    out = work / 's5_higgs'
    if out.is_dir():
        return out
    mdir = work / 'models' / 'HC_NLO_X0_UFO'
    if not mdir.is_dir():
        shutil.copytree(model, mdir, ignore=shutil.ignore_patterns('*.pkl', '*.log', '__pycache__'))
    card = work / 's5_higgs.mg5'
    card.write_text('\n'.join([
        'set auto_update 0 --no_save',
        'set automatic_html_opening False --no_save',
        f'import model {mdir}-heft',
        'define p = p b b~',
        'define j = p',
        'generate p p > x0 j / t QNP=1',
        f'output standalone {out} --prefix=int', '']))
    # run from WORK so nothing is written into the MG5 tree
    with (work / 's5_higgs.log').open('w') as log:
        subprocess.run([sys.executable, str(mg5 / 'bin/mg5_aMC'), str(card)], cwd=work,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    return out


def build(work, mg5, mg7, model, card):
    exp = export(work, mg5, model)
    bdir = work / 'build_higgs'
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
    pdirs = sorted((exp / 'SubProcesses').glob('P1_*'))
    names = [p.name for p in pdirs]
    want = ['P1_gg_x0g_no_t', 'P1_gu_x0u_no_t', 'P1_gux_x0ux_no_t', 'P1_uux_x0g_no_t']
    if names != want:
        raise RuntimeError(f'unexpected subprocess layout {names}, hc_me.f assumes {want}')
    for pdir in pdirs:
        cc(ff + ['-I', str(pdir)], pdir / 'matrix.f', bdir / f'{pdir.name}.o')
    cc(ff + ['-I', str(exp / 'Source' / 'MODEL'), '-I', str(exp / 'SubProcesses')],
       HERE / 'hc_me.f', bdir / 'hc_me.o')
    cc(ff, renamed_alphas(work, mg7), bdir / 'rc7_alfas.o')
    cc(ff, Path(mg7) / 'Template/Common/Source/PDF/NNPDFDriver.f', bdir / 'nnpdf.o')
    cc(f90, HERE / 'hc_integrand.f90', bdir / 'hc_integrand.o')
    lib = work / 'libhc_higgs.so'
    subprocess.run(['gfortran', '-shared', '-o', str(lib)] + [str(o) for o in objs], check=True)
    pc = work / 'param_card_higgs.dat'
    shutil.copyfile(card, pc)
    grid = Path(mg7) / 'Template/NLO/lib/Pdfdata/NNPDF23nlo_as_0119_qed_mem0.grid'
    if not (work / grid.name).is_file():
        shutil.copyfile(grid, work / grid.name)
    ident = exp / 'Cards' / 'ident_card.dat'
    if ident.is_file():
        shutil.copyfile(ident, work / 'ident_card.dat')  # lha_read looks next to the card
    return lib, pc


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('--mg5', type=Path, required=True)
    ap.add_argument('--mg7', type=Path, required=True)
    ap.add_argument('--model', type=Path, required=True, help='HC_NLO_X0_UFO directory (no restriction suffix)')
    ap.add_argument('--card', type=Path, required=True)
    a = ap.parse_args()
    a.work.mkdir(parents=True, exist_ok=True)
    lib, pc = build(a.work.resolve(), a.mg5.resolve(), a.mg7.resolve(), a.model.resolve(), a.card)
    print('higgs', lib, pc)


if __name__ == '__main__':
    main()

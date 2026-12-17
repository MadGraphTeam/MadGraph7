#!/usr/bin/env python3
"""Build the private born-response driver.

Reads (never writes) the fixed-coupling validation driver
local_radiation/build/fixed.cc (MadGraph7/tests/validation/deltar/shower.cc
with the joint_scan coupling locks), injects br_inject.cc and installs
BRHooks / BRFrozenPDF when BR_* environment variables are set. Without any
BR_* variable the binary behaves exactly as the original driver.

usage: build.py [--root ROOT] [--out DIR]
"""
import argparse
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def change(src, old, new, count=1):
    if src.count(old) != count:
        raise SystemExit(f'patch anchor found {src.count(old)} times: {old[:60]!r}')
    return src.replace(old, new)


HOOK = '''  if (ceilingMode != "off") {
    hooks = std::make_shared<CeilingHooks>(ceilingMode == "clamp",
      ceilingFactor, lhe.events, reader.get());
    pythia.setUserHooksPtr(hooks);
  }
'''

NEW = HOOK + '''  // born_response: start-scale law, veto-all recorder, frozen PDF.
  if (const char* x = std::getenv("BR_PT0")) {
    if (pythia.flag("SpaceShower:samePTasMPI") || pythia.parm("SpaceShower:ecmPow") != 0.
        || !pythia.readString(std::string("SpaceShower:pT0Ref = ") + x)
        || pythia.parm("SpaceShower:pT0Ref") != std::atof(x)) {
      std::cerr << "BR_PT0 requires an allowed, fixed SpaceShower scale\\n"; return 1;
    }
    notes.push_back(std::string("BORN_RESPONSE: SpaceShower:pT0Ref=") + x);
  }
  std::shared_ptr<BRHooks> brHooks;
  if (std::getenv("BR_SCALE") || std::getenv("BR_RECORD") || std::getenv("BR_EVT")) {
    if (ceilingMode != "off" || !hGlobalRecoil) { std::cerr << "BR hooks need the default loop\\n"; return 1; }
    brHooks = std::make_shared<BRHooks>(reader.get(), lhe);
    pythia.setUserHooksPtr(brHooks);
    notes.push_back(std::string("BORN_RESPONSE: BR_SCALE=") + brEnvS("BR_SCALE", "keep")
      + " BR_REF=" + brEnvS("BR_REF", "scalup") + (std::getenv("BR_RECORD") ? " recorder on" : ""));
  }
  if (std::getenv("BR_FROZEN") || std::getenv("BR_PSET")) {
    const char* ps = std::getenv("BR_PSET");
    if (!ps || std::string(ps) != pdf) { std::cerr << "BR_PSET must equal --pdf\\n"; return 1; }
    std::string data = std::string(std::getenv("PYTHIA8DATA")) + "/../pdfdata/";
    brPdfA = std::make_shared<BRFrozenPDF>(std::make_shared<LHAGrid1>(2212, ps, data));
    brPdfB = std::make_shared<BRFrozenPDF>(std::make_shared<LHAGrid1>(2212, ps, data));
    brState.frozen = std::getenv("BR_FROZEN") && std::string(std::getenv("BR_FROZEN")) == "1";
    if (std::getenv("BR_FROZEN_MULT")) brState.mult2 = std::pow(std::atof(std::getenv("BR_FROZEN_MULT")), 2);
    if (!pythia.setPDFPtr(brPdfA, brPdfB)) { std::cerr << "setPDFPtr failed\\n"; return 1; }
    notes.push_back(std::string("BORN_RESPONSE: PDF wrapper pSet ") + ps
      + (brState.frozen ? " frozen at mu_F(Born)" : " running at pT^2"));
  }
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', type=Path, default=HERE.parents[5])
    ap.add_argument('--out', type=Path, default=None)
    a = ap.parse_args()
    root = a.root.resolve()
    out = (a.out or root / 'local_radiation/born_response/build').resolve()
    fixed = root / 'local_radiation/build/fixed.cc'
    if not fixed.is_file():
        fixed.parent.mkdir(parents=True, exist_ok=True)
        mg = root / 'MadGraph7'
        joint = mg / 'tests/validation/deltar/joint_scan'
        import sys
        subprocess.run([sys.executable, '-I', '-c',
                        ('import sys;from pathlib import Path;sys.path.insert(0,sys.argv[1]);'
                         'from generate import build;build(Path(sys.argv[2]))'),
                        str(joint), str(fixed.parent)], cwd=mg, check=True)
    src = fixed.read_text()
    inject = (HERE / 'br_inject.cc').read_text()
    src = change(src, 'int main(int argc, char* argv[]) {', inject + 'int main(int argc, char* argv[]) {')
    src = change(src, HOOK, NEW)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'born.cc').write_text(src)
    py = Path(os.environ['PYTHIA8'])
    fj = root / 'MadGraph7/Template/NLO/Source/FJCORE'
    if not (out / 'fjcore.o').exists():
        subprocess.run(['g++', '-O2', '-std=c++17', '-I' + str(fj), '-c', str(fj / 'fjcore.cc'),
                        '-o', str(out / 'fjcore.o')], check=True)
    subprocess.run(['g++', '-O2', '-std=c++17', '-Wall', '-I' + str(fj), '-I' + str(py / 'include'),
                    str(out / 'born.cc'), str(out / 'fjcore.o'), '-L' + str(py / 'lib'),
                    '-Wl,-rpath,' + str(py / 'lib'), '-lpythia8', '-ldl', '-o', str(out / 'born')],
                   check=True)
    print('built', out / 'born')


if __name__ == '__main__':
    main()

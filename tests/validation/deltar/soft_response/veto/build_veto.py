#!/usr/bin/env python3
"""Build a private, test-only derivative of the locked validation shower."""

import argparse
import os
from pathlib import Path
import subprocess

HERE = Path(__file__).resolve().parent
DRIVER = HERE.parents[1] / 'shower.cc'
FJ = HERE.parents[4] / 'Template/NLO/Source/FJCORE'


def replace(src, old, new):
    if src.count(old) != 1:
        raise ValueError(f'expected one copy of {old!r}')
    return src.replace(old, new)


def source(fixed):
    src = DRIVER.read_text()
    src = replace(src, '  double weight = 0.;     // XWGTUP, as written',
                  '  double aqcd = 0.;\n  double weight = 0.;     // XWGTUP, as written')
    src = replace(src, '      ls >> ev.nup >> idprup >> ev.weight >> ev.scalup;',
                  '''      double aqed;
      ls >> ev.nup >> idprup >> ev.weight >> ev.scalup >> aqed >> ev.aqcd;
      if (!ls) throw std::runtime_error("Missing LHE couplings");''')
    if fixed:
        src = replace(src, 'lock(std::string(sh) + ":alphaSvalue", "0.118", mg);',
                      '''const char *fixed = std::getenv("MG7_JOINT_ALPHA");
    if (!fixed || !(std::atof(fixed)>0. && std::atof(fixed)<=0.118)) return 1;
    lock(std::string(sh) + ":alphaSvalue", fixed, "joint fixed coupling test");''')
        src = replace(src, 'lock(std::string(sh) + ":alphaSorder", "1", mg);',
                      'lock(std::string(sh) + ":alphaSorder", "0", "joint fixed coupling test");')
        src = replace(src, 'pythia.readString(s.key + " = " + s.value)',
                      '''pythia.readString(s.key +
        (s.key.find(":alphaSvalue") != std::string::npos ? " force = " : " = ") + s.value)''')
    src = replace(src, '#include "fjcore.hh"', '#include "fjcore.hh"\n#include "angular_veto.h"')
    src = replace(src, '  pythia.setLHAupPtr(reader);', r'''  pythia.setLHAupPtr(reader);
  const char *cut = std::getenv("MG7_ANGULAR_C");
  const char *split = std::getenv("MG7_ANGULAR_SPLIT");
  if (!cut || !split || (std::string(split)!="0" && std::string(split)!="1")
      || !eventSeeds) throw std::runtime_error("Set cut, split and --event-seeds");
  size_t pos = 0;
  double c = std::stod(cut, &pos);
  if (cut[pos] != '\0') throw std::runtime_error("Invalid cut");
  const double alpha = '''+('std::atof(std::getenv("MG7_JOINT_ALPHA"))' if fixed else '0.')+r''';
  const bool forceFirst = std::string(split)=="1";
  using Hook = MG7AngularTest::Hook;
  const char* policy = std::getenv("MG7_ANGULAR_POLICY");
  std::string modeRule = policy ? policy : "continue";
  auto rule = modeRule == "continue" ? Hook::userVeto
            : modeRule == "global" ? Hook::keepGlobal
            : modeRule == "restart" ? Hook::restartOnce
            : throw std::runtime_error("Unknown veto policy");
  const char* frac = std::getenv("MG7_ANGULAR_RATE");
  double rate = frac ? std::stod(frac, &pos) : 1.;
  if (frac && frac[pos] != '\0') throw std::runtime_error("Invalid restart fraction");
  const char* profile = std::getenv("MG7_ANGULAR_SHAPE");
  const std::string shape = profile ? profile : "raw";
  if (shape != "raw" && shape != "soft_running")
    throw std::runtime_error("Invalid restart profile");
  auto hook = std::make_shared<Hook>(out,c,forceFirst,alpha,rule,rate,shape == "soft_running");
  if (!pythia.setUserHooksPtr(hook)) throw std::runtime_error("Hook installation failed");''')
    src = replace(src, '    bool good = pythia.next();', '''    hook->reset(before,lhe.events[before].isorh,seed,lhe.events[before].aqcd);
    bool good = pythia.next();
    if (!good || reader->nRead() != before+1)
      throw std::runtime_error("Each indexed input must produce one event");
    hook->finish();''')
    src = replace(src, '  pythia.stat();', r'''  pythia.stat();
  std::cout << "MG7_ANGULAR mode=" << modeRule << " rate=" << rate
            << " c=" << c << " split=" << forceFirst
            << " fixed_alpha=" << alpha << "\n";''')
    src = replace(src, '  while (reader->nRead() < nShower) {', '''  if (std::abs(pythia.parm("Pythia:versionNumber")-8.318) > 1.e-7 ||
      pythia.flag("PartonLevel:MPI") || pythia.particleData.mayDecay(6)
      || pythia.flag("UncertaintyBands:doVariations") || pythia.flag("Enhancements:doEnhance")
      || pythia.flag("Enhancements:doEnhanceTrial") || !pythia.flag("TimeShower:globalRecoil")
      || pythia.mode("TimeShower:globalRecoilMode") != 2
      || pythia.mode("TimeShower:pTmaxMatch") != 1
      || !pythia.flag("TimeShower:limitPTmaxGlobal"))
    throw std::runtime_error("Angular hook requires locked 8.318 top settings");
  while (reader->nRead() < nShower) {''')
    return src


def build(work, fixed=False):
    py = Path(os.environ['PYTHIA8'])
    work.mkdir(parents=True, exist_ok=True)
    name = 'shower_veto' + ('_fixed' if fixed else '')
    cc = work / (name + '.cc')
    cc.write_text(source(fixed))
    subprocess.run(['g++', '-std=c++17', '-O2', '-Wall', '-I'+str(HERE), '-I'+str(FJ),
                    '-I'+str(py/'include'), cc, FJ/'fjcore.cc', '-L'+str(py/'lib'),
                    '-Wl,-rpath,'+str(py/'lib'), '-lpythia8', '-ldl', '-o', work/name],
                   check=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('--fixed', action='store_true')
    args = parser.parse_args()
    build(args.work.resolve(), args.fixed)

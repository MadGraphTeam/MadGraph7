#!/usr/bin/env python3
"""Match the coupling and the frozen luminosities in a large-logarithm control."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
SUD = HERE.parent / "sudakov"
sys.path[:0] = [str(HERE.parent), str(SUD)]
from sudakov import replay
from patch_probe import once
from survival import sha


def driver(level):
    shower = (SUD / "py_first.cc").read_text()
    # Reuse exactly the PDF wrapper validated on the independent Born events.
    source = (HERE.parent / "born_response/br_inject.cc").read_text()
    frozen = source[source.index("struct BRState "):source.index("static std::shared_ptr<BRFrozenPDF>")]
    start = "using namespace Pythia8;"
    shower = once(shower, start, start + "\n" + frozen, "headers")
    init = "  Pythia pythia(\"\", false);"
    shower = once(shower, init, init + r"""
  brState.frozen = true;
  brState.q2 = 100. * 100.;
  std::string data = std::string(std::getenv("PYTHIA8DATA")) + "/../pdfdata/";
  auto fixedPDF = [&] { return std::make_shared<BRFrozenPDF>(
      std::make_shared<LHAGrid1>(2212, "15", data)); };
  if (!pythia.setPDFPtr(fixedPDF(), fixedPDF())) return 1;
  if (variant != "base") return 1;
  lk.push_back({"SpaceShower:pT0Ref", "0."});""", "PDF")
    shower = once(shower, '{"PDF:pSet", "13"}', '{"PDF:pSet", "15"}', "PDF set")
    alpha = .118 * 2.**-level
    for key in ("SpaceShower:", "TimeShower:"):
        for end, old, new in (("alphaSvalue", "0.118", str(alpha)), ("alphaSorder", "1", "0")):
            anchor = '"' + key + end + '", "'
            shower = once(shower, anchor+old+'"', anchor+new+'"', end)
    shower = once(shower, 'kv.first + " = " + kv.second',
                  'kv.first + (kv.first.find("alphaSvalue") != std::string::npos || '
                  'kv.first == "SpaceShower:pT0Ref" ? '
                  '" force = " : " = ") + kv.second', "coupling")
    check = r"""  for (const std::string prefix : {"TimeShower:", "SpaceShower:"})
    if (std::abs(pythia.settings.parm(prefix+"alphaSvalue") - ALPHA) > 1.e-12 ||
        pythia.settings.mode(prefix+"alphaSorder") != 0) return 1;
  if (pythia.settings.parm("SpaceShower:pT0Ref") != 0. ||
      pythia.settings.word("PDF:pSet") != "15" || !brState.frozen) return 1;
  std::cerr << "Fixed-coupling control ALPHA, frozen PDF 15 at 100 GeV\n";
""".replace("ALPHA", str(alpha))
    target = '  std::cerr << "PY8 pTmin ISR "'
    return once(shower, target, check+target, "validation")


def build(folder, level):
    folder.mkdir(parents=True, exist_ok=True)
    path = folder/"probe.cc"
    exe = folder/"py_first"
    text = driver(level)
    if exe.exists():
        if path.read_text() != text:
            raise ValueError("existing build has different settings")
        return exe
    path.write_text(text)
    py = Path(os.environ["PYTHIA8"])
    subprocess.run(["g++", "-std=c++17", "-O2", "-I"+str(py/"include"), path, "-o", exe,
                    "-L"+str(py/"lib"), "-Wl,-rpath,"+str(py/"lib"), "-lpythia8", "-ldl"],
                   check=True)
    return exe


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("process", choices=["dy", "higgs"])
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--replicas", type=int, default=24)
    a = p.parse_args()
    meta = json.loads((a.root/"data"/(a.process+"_probe.json")).read_text())
    if meta["process"] != a.process or meta["muf"] != 100.:
        raise ValueError("mismatched MG run")
    key = "fixed_"+a.process
    exe = build(a.root/key, meta["level"])
    replay.CASES["ref"] = a.seed-1, "ref", "base"
    replay.replay(a.root, a.process, "probe", exe, {"ref": a.replicas})
    record = dict(seed=a.seed, replicas=a.replicas, binary=sha(exe), source=sha(exe.parent/"probe.cc"))
    (a.root/key/"record.json").write_text(json.dumps(record, indent=2)+"\n")

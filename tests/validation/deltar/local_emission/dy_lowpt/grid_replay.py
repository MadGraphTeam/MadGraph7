#!/usr/bin/env python3
"""Run the same-event-seed continuation with the hard MC grid in both beams.

Keep the shower settings identical, including the coupling. setPDFPtr
overrides the grid used in beam evolution, so the PDF:pSet string in the
ordinary Pythia settings is deliberately not the effective set name.
"""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/"continuation"))
import handoff as hf
from run import DRIVER_SRC, FJ

DRIVER = "889bcd3f83e5604436e3e5ec91d5e9cca3b6abe3fdab0d76263ed40413df6db8"
GRID = "e1ad3115d9bc36f4cdf43268138ab6c2efb9a4803bff376f493c85260181213e"
NNPDF = "569c080439879972784ada0d6e0b040e8a7a93a0cf363cf99fa3bead12abae14"
TAB = "lib/Pdfdata/NNPDF23nlo_as_0119_qed_mem0.grid"


def require(path, digest):
    if hf.sha(path) != digest:
        raise ValueError(f"wrong source or grid {path}")


def instrument(src):
    for a,b in [
        ("  // Verify the locked settings after init.", """  checkNN23(pythia);
  // Verify the locked settings after init."""),
        ("      bool good = checkSetting(*pythiaH,", """      checkNN23(*pythiaH);
      bool good = checkSetting(*pythiaH,"""),
        ("  if (!pythia.init())", "  NN23Beams nnS, nnH;\n  nnS.install(pythia);\n  if (!pythia.init())"),
        ("    if (!pythiaH->init())", "    nnH.install(*pythiaH);\n    if (!pythiaH->init())"),
        ('      << "exit_status = " << status',
         r'''      << "grid_override = nn23nlo_mc\n"
      << "grid_queries = " << nnS.a->queries << " " << nnS.b->queries
      << " " << nnH.a->queries << " " << nnH.b->queries << "\n"
      << "exit_status = " << status''')]:
        if src.count(a)!=1:
            raise ValueError(f"missing or repeated {a}")
        src=src.replace(a,b)
    return '#include "NN23Grid.h"\n'+src


def build(work, out, tag):
    source = (work/"runs"/tag/"Source/PDF/NNPDFDriver.f").resolve()
    require(source,NNPDF)
    require(DRIVER_SRC,DRIVER)
    py = Path(os.environ["PYTHIA8"])
    out.mkdir(parents=True,exist_ok=False)
    driver = out/"shower_grid"
    (out/"grid.cc").write_text(instrument(DRIVER_SRC.read_text()))
    def call(*args):
        subprocess.run(args,check=True,cwd=out)
    call("gfortran","-O3","-std=legacy","-ffixed-line-length-132","-c",source,"-o","grid.o")
    call("gfortran","-O3","-c",HERE/"nn23mc.f90","-o","interface.o")
    call("g++","-O2","-std=c++17","-I"+str(FJ),"-c",FJ/"fjcore.cc","-o","fjcore.o")
    call("g++","-O2","-std=c++17","-I"+str(FJ),"-I"+str(HERE),"-I"+str(py/"include"),
         "grid.cc","interface.o","grid.o","fjcore.o","-L"+str(py/"lib"),"-Wl,-rpath,"+str(py/"lib"),
         "-lpythia8","-lgfortran","-lquadmath","-ldl","-o",driver)
    pins={k.name:hf.sha(k) for k in (driver, DRIVER_SRC, out/"grid.cc", HERE/"NN23Grid.h",
                                     HERE/"nn23mc.f90", source, py/"lib/libpythia8.so")}
    (out/"build.json").write_text(json.dumps(pins,indent=2)+"\n")


def validate(work, tag, root, params, original, mode, meta):
    grid=work/"runs"/tag/TAB
    require(grid,GRID)
    pins=json.loads((root.parent/"bin/build.json").read_text())
    for f in (root.parent/"bin/shower_grid", DRIVER_SRC, HERE/"NN23Grid.h", HERE/"nn23mc.f90",
              Path(os.environ["PYTHIA8"])/"lib/libpythia8.so"):
        require(f,pins[f.name])
    if pins["NNPDFDriver.f"]!=NNPDF or pins["shower.cc"]!=DRIVER:
        raise ValueError("wrong shower or interpolator")
    summary = root.with_suffix(".summary.txt").read_text()
    queries = re.search(r"^grid_queries = (\d+) (\d+) (\d+) (\d+)$",summary,re.M)
    if (not queries or "grid_override = nn23nlo_mc\n" not in summary or
            "exit_status = 0\n" not in summary or "event_seeds = on\n" not in summary):
        raise ValueError("missing beam override or failure")
    q=list(map(int,queries.groups()))
    # No second instance in ordinary Delta. Its last two counters are zero.
    if min(q[:2])<=0 or (mode==3 and min(q[2:])<=0) or (mode==0 and sum(q[2:])!=0):
        raise ValueError(f"PDF queries missing on active beams {q}")
    if hf.check_inputs(summary,"nominal") != hf.check_inputs(original.with_suffix(".summary.txt").read_text(),"nominal"):
        raise ValueError("settings mismatch")
    return dict(tag=tag,variant="mggrid",params=params,mode=mode,pins=pins,grid=GRID,queries=q,
                lhe_hash=meta["input_sha256"],original=hf.sha(original.with_suffix(".csv")),
                altered=hf.sha(root.with_suffix(".csv")),branch=hf.sha(root.with_suffix(".ceiling.csv")),
                summary=hf.sha(root.with_suffix(".summary.txt")))


def verify_join(old,root,n,mode):
    """Only a trailing n_veto=0 diagnostic can be absent in an older file."""
    with old.with_suffix(".ceiling.csv").open() as f,root.with_suffix(".ceiling.csv").open() as g:
        a,b=next(f).rstrip(),next(g).rstrip()
        if b==a:
            return hf.verify(old,root,np.ones(n,dtype=bool),mode)
        if b!=a+",n_veto":
            raise ValueError("unrecognized continuation record")
        with tempfile.TemporaryDirectory(dir=root.parent) as temp:
            common=Path(temp)/"common"
            common.with_suffix(".csv").symlink_to(root.with_suffix(".csv").resolve())
            with common.with_suffix(".ceiling.csv").open("w") as h:
                print(a,file=h)
                for line in g:
                    part,_,v=line.rstrip().rpartition(",")
                    if v!="0":
                        raise ValueError("unexpected veto in common-grid run")
                    print(part,file=h)
            return hf.verify(old,common,np.ones(n,dtype=bool),mode)


def replay(work,out,tag):
    event,old,meta,mode,floor,params,_=hf.inputs(work,tag)
    n=int(meta["summary"]["events_ok"].split()[0])
    driver = out/"bin/shower_grid"
    root = out/tag
    grid=work/"runs"/tag/TAB
    require(grid,GRID)
    if root.with_suffix(".json").exists():
        raise FileExistsError(tag)
    with tempfile.TemporaryDirectory(dir=out) as folder:
        temp=Path(folder)/"events.lhe"
        mask=hf.rewrite(event,temp,old.with_suffix(".lhe_audit.csv"),"identity",floor)
        if len(mask)!=n or mask.any():
            raise ValueError("identity rewrite changed input")
        with root.with_suffix(".log").open("w") as log:
            subprocess.run([driver,"--lhe",temp,"--out",root]+params,check=True,
                           env=dict(os.environ,MG_NN23_GRID=str(grid)),stdout=log,stderr=subprocess.STDOUT)
    record=validate(work,tag,root,params,old,mode,meta)
    verify_join(old,root,n,mode)
    root.with_suffix(".json").write_text(json.dumps(record,indent=2)+"\n")
    print(tag,n,"queries",record["queries"], flush=True)


def checked(work,tag):
    src,old,meta,mode,_,params,_=hf.inputs(work,tag)
    root=work/"dy_deep/external"/tag
    expected=validate(work,tag,root,params,old,mode,meta)
    if json.loads(root.with_suffix(".json").read_text())!=expected:
        raise ValueError("unverified MG grid control")
    return root


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("tags",nargs="+")
    p.add_argument("--build",action="store_true")
    a=p.parse_args()
    w=a.work.resolve()
    dest=w/"dy_deep/external"
    if a.build:
        build(w,dest/"bin",a.tags[0])
    for t in a.tags:
        replay(w,dest,t)

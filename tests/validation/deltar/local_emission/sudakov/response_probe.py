#!/usr/bin/env python3
"""Replay a paired Born probe with simultaneous first-emission controls.

Only a private copy of each imode-2 channel is recompiled. The accepted
events must be identical, including their ordering and starts. The only
permitted difference is the generated DRP id.
"""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import patch_probe as probe
from survival import sha

NAMES = ("benchmark", "evolution", "damped", "unbound", "born_alpha",
         "spectator", "both", "both_unbound", "one", "one_both", "one_both_unbound")

# The factor corrects the Born powers of g_s in M/B. In the spectator
# term keep the real fractions, changing only the factorisation scale.
# The one-loop control is restricted to t > 10 GeV. There are five active
# flavours in this range in the locked shower.
SCALE = """                  if (v.ge.4.and.res(a).gt.10d0) then
                     if (QCDpower(i).ne.QCDpower(is)+2) error stop 'unexpected coupling power'
                     if (v.eq.5.or.v.eq.7.or.v.eq.8.or.v.ge.10)
     $                    fac(a)=fac(a)*(g_strong(is)/g_strong(i))**QCDpower(is)
                     if (v.eq.6.or.v.eq.7.or.v.eq.8.or.v.ge.10)
     $                    fac(a)=fac(a)*spec_ratio(fks_j_d(s),i,j,is)
                     if (v.ge.9) then
                        pt0=merge(probe_pt0(v),0d0,fks_j_d(s).le.nincoming)
                        testmu=hypot(res(a),pt0)
                        testal=0.118d0/(1d0+0.118d0*23d0/(6*pi)*log(testmu/91.1876d0))
                        fac(a)=fac(a)*testal/alphas(testmu)
                     endif
                  endif
"""

SPECTATOR = """      double precision function spec_ratio(beam,ir,jr,ib)
      use weight_lines, only: bjx,parton_pdg,scales2
      implicit none
      include 'run.inc'
      integer,intent(in) :: beam,ir,jr,ib
      integer k,id
      double precision mur,mub,x,fr,fb
      double precision,external :: pdg2pdf
      spec_ratio=1d0
      mur=sqrt(scales2(3,ir))
      mub=sqrt(scales2(3,ib))
      do k=1,2
         if (k.eq.beam.or.mur.eq.mub) cycle
         id=parton_pdg(k,jr,ir)
         if (id.eq.21) id=0
         x=bjx(k,ir)
         fr=pdg2pdf(lpp(k),id,k,x,mur)
         fb=pdg2pdf(lpp(k),id,k,x,mub)
         if (min(fr,fb).gt.0d0) spec_ratio=spec_ratio*fb/fr
      enddo
      end function
"""

# The raw dump would be multi-GB. Evaluate the full competition only on
# accepted rows. At and above 10 GeV, softer marks cannot win.
WRITE = """      na=probe_na(ib)
      allocate(myq(na,max(1,probe_ny)),myk(na,max(1,probe_ny)),before(na,max(1,probe_ny)))
      do v=1,probe_nv
         do l=1,2
            lo=probe_ends(l-1)+1
            hi=probe_ends(l)
            n=hi-lo+1
            probs=0d0
            if (n.gt.0) then
               myq(:,1:n)=probe_q(v,1:na,lo:hi,ib)
               myk(:,1:n)=probe_k(v,1:na,lo:hi,ib)
               where (myq(:,1:n).le.10d0) myk(:,1:n)=0d0
               call compete(myq(:,1:n),myk(:,1:n),before(:,1:n),zero)
               do p=1,n
                  side=merge(1,2,probe_leg(lo+p-1).le.nincoming)
                  do it=1,probe_nt
                     if (probe_t(it).lt.10d0) cycle
                     probs(side,it)=probs(side,it)+sum(before(:,p)*myk(:,p),mask=myq(:,p).gt.probe_t(it))
                     probs(side+2,it)=probs(side+2,it)+sum(myk(:,p),mask=myq(:,p).gt.probe_t(it))
                  enddo
               enddo
            endif
            write(probe_unit,'(a,1x,i0,1x,i0,999(1x,es23.15e3))') 'CP',v,l,probs
         enddo
      enddo
"""


def instrument(orig):
    """Start before the Born-only projection, retaining the signed check."""
    src = probe.patch_local(orig)
    def change(a, b):
        nonlocal src
        src = probe.once(src, a, b, "response controls")
    change(":: probe_nv=3,", f":: probe_nv={len(NAMES)},")
    change("probe_ord(probe_nv)=[0,1,1]", "probe_ord(probe_nv)=[0" + ",1"*(len(NAMES)-1) + "]")
    change("probe_pt0(probe_nv)=[0d0,0d0,2d0]", "probe_pt0(probe_nv)=[0d0,0d0" +
           ",2d0"*(len(NAMES)-2) + "]")
    change("      subroutine local_combine(", SPECTATOR+"      subroutine local_combine(")
    change("      double precision,external :: alphas\n! PROBE locals\n",
           "      double precision testal,testmu\n      double precision,external :: alphas\n! PROBE locals\n")
    anchor = "                     fac(a)=fac(a)*evolution(fks_j_d(s),max(2d0,res(a)),i,j,is,jb)\n                  endif\n               enddo"
    change(anchor, anchor[:-len("               enddo")] + SCALE + "               enddo")
    change("y(lo:hi),fin(lo:hi),deltar_kernel,deltar_run_hard,\n     $                 deltar_screen",
           "y(lo:hi),fin(lo:hi),merge(2,deltar_kernel,v.eq.4.or.v.eq.8.or.v.eq.11),\n"
           "     $                 deltar_run_hard,deltar_screen")
    change("      subroutine probe_write(ib,tag)\n",
           "      subroutine probe_write(ib,tag)\n      use deltar_first, only: compete\n")
    change("      double precision sv(probe_nt),ex(probe_nt)",
           "      integer n,na,side\n      double precision,allocatable :: myq(:,:),myk(:,:),before(:,:)\n"
           "      double precision probs(4,probe_nt),zero")
    i = src.index("      do v=1,probe_nv", src.index("      subroutine probe_write(ib,tag)"))
    j = src.index("      write(probe_unit,'(a)') 'END'", i)
    src = src[:i]+WRITE+src[j:]
    if max(map(len, src.splitlines())) > 132:
        raise ValueError("long line in private Fortran")
    return src


def copy(src, dst):
    if dst.exists() or src.resolve() in dst.resolve().parents:
        raise ValueError("use a new private directory")
    # Skip old observations. Only relative links inside the process are
    # used for writable files. The external library links are read-only.
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns(
        "Events", "HTML", "drprobe_*.dat", "RunWeb", "events.lhe", "madevent_mintMC"))
    sp = dst/"SubProcesses"
    for link in sp.rglob("*"):
        if link.is_symlink() and not link.resolve().is_relative_to(dst.resolve()):
            if link.name == "mpmodule.mod" and link.resolve() == (dst/"lib/mpmodule.mod").resolve():
                # Materialise the external CutTools module as a private file.
                module = link.resolve(strict=True)
                link.unlink()
                shutil.copyfile(module, link)
                continue
            raise ValueError(f"external link in the working tree: {link}")
    old = sp/"deltar_local.f.orig_probe"
    (sp/"deltar_local.f").write_text(instrument(old.read_text()))


def records(path):
    labels = re.findall(r" DRP (\d+-\d+-\d+)", path.read_text())
    events = re.findall(r"<event>.*?</event>", path.read_text(), re.S)
    if not labels or len(labels) != len(events) or len(set(labels)) != len(events):
        raise ValueError(f"missing ids in {path}")
    return labels, [re.sub(r" DRP \d+-\d+-\d+", " DRP id", e) for e in events]


def run(src, dest, off=False, pattern="*", prepare=copy):
    prepare(src, dest)
    sp = dest/"SubProcesses"
    cfg = []
    jobs = sorted((src/"SubProcesses").glob("P*/GF*/events.lhe"))
    env = dict(os.environ, OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1")
    for initial in jobs:
        gp = initial.parent.relative_to(src/"SubProcesses")
        if not gp.match(pattern):
            continue
        gf = sp/gp
        chan = gf.parent
        if not (chan/"madevent_mintMC").is_file():
            with (chan/"recompile.log").open("w") as fp:
                subprocess.run(["make", "-j1", "madevent_mintMC"], cwd=chan, stdout=fp,
                               env=env, stderr=subprocess.STDOUT, check=True)
        card = (gf/"input_app.txt").read_text().splitlines()
        if int(card[7].split()[0]) != 2 or float(card[2].split()[0]) <= 0:
            raise ValueError("needs imode 2 and G active initially")
        if off:
            card[2] = "-1 -0.1"
        with (gf/"cp.log").open("w") as fp:
            subprocess.run(["../madevent_mintMC"], cwd=gf, text=True, input="\n".join(card)+"\n",
                           env=env, stdout=fp, stderr=subprocess.STDOUT, check=True)
        ids, before = records(initial)
        after = gf/"events.lhe"
        now, values = records(after)
        if before != values:
            raise ValueError(f"Born sample changed {gp}: {len(before)} vs {len(values)}")
        raw, = gf.glob("drprobe_*.dat")
        cfg.append(dict(group=str(gp), source=sha(initial), drp=sha(raw),
                        events=sha(after), ids=ids, local=now, name=raw.name, off=off))
        print(gp, len(ids), "matched", flush=True)
    if not cfg:
        raise ValueError("empty channel set")
    (dest/"checks.json").write_text(json.dumps(cfg)+"\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("source", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("--off", action="store_true", help="disable G in a separate replay")
    p.add_argument("--pattern", default="*")
    args = p.parse_args()
    run(args.source, args.dest, args.off, args.pattern)

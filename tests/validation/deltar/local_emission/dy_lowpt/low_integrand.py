#!/usr/bin/env python3
"""Low-recoil fixed-PDF expansion of the actual DY integrand.

This imports the instrumenter used for hard tails but changes the bin edges
and the reference to resolved R *before* projecting. Bin below the first
edge contains S0. C is the raw restored real term, prior to both survival
probabilities. F0 and Y include the screen as evaluated at that coupling.
"""
import argparse
import json
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"integrand"))
import restored_moments as driver
import probe

EDGES=(.5,1.,1.25,2.,3.,5.,10.,30.)


def configure():
    edges="["+",".join(f"{a:g}d0" for a in EDGES)+"]"
    probe.DECLARE=probe.replace(probe.DECLARE,"[10d0,20d0,30d0,50d0,75d0,100d0,150d0,200d0]",edges)
    probe.X=probe.replace(probe.X,"                  drw(irbin,1)=drw(irbin,1)+r(a)",
        """                  if (born(ib).le.0d0.or.res(a).gt.q0) drw(irbin,1)=drw(irbin,1)+r(a)
                  drw(irbin,6)=drw(irbin,6)+projected(a)""")
    probe.Y=probe.replace(probe.Y,"                  drw(irbin,6)=drw(irbin,6)+0.5d0*h(a,p)","")


def run(work,output,k,points,iterations,seed):
    src=work/"runs"/f"dy_w{k}n"
    grid,=(work/"workers").glob("lr_"+src.name+"_mint0_*")
    configure()
    driver.run(src,grid/"real/SubProcesses","dy",output,seed,points,iterations)
    meta = dict(edges=EDGES,driver=driver.sha(Path(__file__)),
                code=driver.sha(output/"copy/SubProcesses/deltar_local.f"))
    (output/"axis.json").write_text(json.dumps(meta,indent=2)+"\n")


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("work",type=Path)
    p.add_argument("output",type=Path)
    p.add_argument("k",type=int)
    p.add_argument("--points",type=int,default=6000)
    p.add_argument("--iterations",type=int,default=3)
    p.add_argument("--seed",type=int,required=True)
    a=p.parse_args()
    run(a.work,a.output,a.k,a.points,a.iterations,a.seed)

#!/usr/bin/env python3
"""Paired bounds on the density dependence of the no-emission probability.

Record the full jump rate, its excess over g, 2g and 4g, and the
production survival on EACH list separately. No signed thinning and no
new event selection. Check the generator output against the reference
Born sample as in response_probe.py.
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import response_probe as rp

WRITE = """      if (deltar_density.ne.1d0.or.deltar_screen.ne.1.or.deltar_kernel.ne.1)
     $     error stop 'density probe needs kernel 1, density 1, screen 1'
      na=probe_na(ib)
      do v=3,4
         do l=1,2
            lo=probe_ends(l-1)+1
            hi=probe_ends(l)
            sums=0d0
            sums(1,:)=1d0
            do p=lo,hi
               total=sum(probe_k(v+2,1:na,p,ib))
               if (total.le.0d0) cycle
! A single site offers mutually exclusive marks with possibly different
! scales. Compute the screen on the WHOLE site before the scale cut.
               if (any(probe_q(v+2,1:na,p,ib).ne.probe_q(v,1:na,p,ib)))
     $              error stop 'density probe changed the scale'
               if (maxval(abs(probe_k(v+2,1:na,p,ib)/max(1d0,total)-probe_k(v,1:na,p,ib))).gt.2d-12)
     $              error stop 'density probe changed the screened rate'
               do it=1,probe_nt
                  if (probe_t(it).gt.300d0) cycle
                  above=sum(probe_k(v+2,1:na,p,ib),mask=probe_q(v+2,1:na,p,ib).gt.probe_t(it))
                  sums(1,it)=sums(1,it)*max(0d0,1d0-above/max(1d0,total))
                  sums(2,it)=sums(2,it)+above
                  do a=1,3
                     sums(a+2,it)=sums(a+2,it)+above*max(0d0,1d0-2d0**(a-1)/total)
                  enddo
               enddo
            enddo
            write(probe_unit,'(a,1x,i0,1x,i0,999(1x,es23.15e3))') 'DS',v-2,l,sums
         enddo
      enddo
"""


def instrument(orig):
    src = rp.probe.patch_local(orig)

    def change(before, after):
        nonlocal src
        src = rp.probe.once(src, before, after, 'density study')

    change(":: probe_nv=3,", ":: probe_nv=6,")
    change("probe_ord(probe_nv)=[0,1,1]", "probe_ord(probe_nv)=[0,1,1,1,1,1]")
    change("probe_pt0(probe_nv)=[0d0,0d0,2d0]", "probe_pt0(probe_nv)=[0d0,0d0,2d0,2d0,2d0,2d0]")
    change("y(lo:hi),fin(lo:hi),deltar_kernel,deltar_run_hard,\n     $                 deltar_screen",
           "y(lo:hi),fin(lo:hi),merge(2,deltar_kernel,v.eq.4.or.v.eq.6),\n"
           "     $                 deltar_run_hard,merge(0,deltar_screen,v.ge.5)")
    change("      double precision sv(probe_nt),ex(probe_nt)",
           "      integer na\n      double precision sums(5,probe_nt),above,total")
    i = src.index("      do a=1,probe_na(ib)", src.index("      subroutine probe_write(ib,tag)"))
    j = src.index("      write(probe_unit,'(a)') 'END'", i)
    src = src[:i]+WRITE+src[j:]
    if max(map(len, src.splitlines())) > 132:
        raise ValueError("overlong fixed-form line")
    return src


def prepare(src, dst):
    rp.copy(src, dst)
    sp = dst/"SubProcesses"
    original = sp/"deltar_local.f.orig_probe"
    (sp/"deltar_local.f").write_text(instrument(original.read_text()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--pattern", default="*")
    a = parser.parse_args()
    rp.run(a.source.resolve(), a.dest.resolve(), pattern=a.pattern, prepare=prepare)

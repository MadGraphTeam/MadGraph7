"""Integrate the generator's actual first-step rate on the resolved domain.

A private build stratifies the regulated radiation cube instead of drawing
Poisson points. Read the kernel immediately *after* the normal split, before
multiplying it by any random survival factor. The resulting weighted sums
probe the exponent, not an event rate or a Monte Carlo estimate of exp(-X).
"""
import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
import probe

# One point in each log rectangle, independent uniform azimuth. Four
# radiating legs fit in the ordinary allocation of 512 sites.
DRAW = """      subroutine local_draw()
      double precision,external :: ran2
      double precision x,y
      integer ix,iy,leg
      do leg=1,size(law)
         if (law(leg)%coefficient.le.0d0) cycle
         do ix=0,11
            do iy=0,9
               nfold=nfold+1
               if (nfold.gt.max_fold) error stop 'resolved probe: insufficient capacity'
               x=law(leg)%xi_min**((ix+ran2())/12d0)
               y=law(leg)%angle_min**((iy+ran2())/10d0)
               sites(1,nfold)=sqrt((x-law(leg)%xi_min)/(1d0-law(leg)%xi_min))
               sites(2,nfold)=sqrt((y-law(leg)%angle_min)/(1d0-law(leg)%angle_min))
               sites(3,nfold)=ran2()
               local_emitter(nfold)=leg
               col(nfold)=ix
               line(nfold)=iy
            enddo
         enddo
      enddo
      ends(1:2)=nfold-naux
      end subroutine"""

LOCALS = """      double precision px1,px2,px,pa,pvol,pg,pfull,pas,prun,pone,pmix,pk2,prho
      double precision penergy,prplus,pref,psum,pden,pmax
      integer pa0,pflav,pmass
"""

# Write one row per tested leg/site/flavour even when it contributes zero.
# The production routine already calculated k, fin, and the total rate
# removed by the intensity cap. Independently reconstruct its inputs and
# verify that the same positive rate, regularisation and cap were used.
REPORT = """               if (f.gt.naux.and.flat.gt.0d0) then
                  if (diagnostic.eq.0) open(newunit=diagnostic,file='limit.dat',status='replace')
                  if (deltar_kernel.ne.1.or.deltar_screen.ne.1.or..not.deltar_running.or.
     $               deltar_run_hard.or.deltar_project.or..not.deltar_pdf)
     $               error stop 'resolved probe: use the anchored, bounded, running rate'
                  px1=1d0-law(leg)%xi_min
                  px2=1d0-law(leg)%angle_min
                  px=law(leg)%xi_min+px1*sites(1,f)**2
                  pa=law(leg)%angle_min+px2*sites(2,f)**2
                  pvol=px*pa/(2d0*px1*px2*sites(1,f)*sites(2,f))
     $                  *log(law(leg)%xi_min)*log(law(leg)%angle_min)/240d0
                  pg=law(leg)%density(sites(:,f))
                  pflav=parton_pdg_uborn(leg,jb,is)
                  pmass=merge(1,0,law(leg)%mass_angle.gt.0d0)
                  penergy=px
                  if (leg.le.nincoming) penergy=1d0-exp(-px*law(leg)%beam_log)
                  psum=0d0
                  pmax=0d0
                  do pa0=lo,hi
                     if (res(pa0).le.q0.or.r(pa0).le.0d0) cycle
                     prho=(res(pa0)/hypot(res(pa0),pt0))**2
                     pone=max(0d0,min(m(pa0),deltar_ratio*r(pa0)))*prho/flat
                     psum=psum+pone*fac(pa0)
                     pmax=max(pmax,res(pa0))
                  enddo
                  if (psum.gt.0d0.and.pg.le.0d0) error stop 'resolved probe: unsupported rate'
                  if (abs(min(psum,pg)-pg*sum(k(lo:hi))).gt.2d-10*max(1d-100,psum))
     $               error stop 'resolved probe: production rate mismatch'
                  if (abs(max(psum-pg,0d0)-shortfall/flat).gt.2d-10*max(1d-100,psum))
     $               error stop 'resolved probe: lost intensity mismatch'
                  pden=1d0
                  if (psum.gt.0d0) pden=min(1d0,pg/psum)
                  do pa0=lo-1,hi
                     if (pa0.lt.lo) then
                        write(diagnostic,'(8(i0,1x),17(es23.15e3,1x))')
     $                   accepted,ib,leg,pflav,pmass,col(f),line(f),0,
     $                   flat,px,pa,pvol,penergy,q0,pg,psum,pmax,(0d0,i=1,8)
                     else
                        if (res(pa0).le.q0.or.r(pa0).le.0d0) cycle
                        prho=(res(pa0)/hypot(res(pa0),pt0))**2
                        prplus=r(pa0)/flat
                        pone=max(0d0,min(m(pa0),deltar_ratio*r(pa0)))*prho/flat
                        pmix=min(prplus*prho,deltar_ratio*pone)
                        pas=pone*ratio(sec(pa0),f)
                        prun=pone*fac(pa0)
                        pfull=k(pa0)*pg
                        pk2=prun*min(1d0,2d0*pden)
                        pref=0d0
                        i=leader(sec(pa0),f)
                        if (i.eq.0) error stop 'resolved probe: no scale owner'
                        pref=ratio(sec(pa0),f)*g_strong(i)**2/(4d0*pi)
                        write(diagnostic,'(8(i0,1x),17(es23.15e3,1x))')
     $                   accepted,ib,leg,pflav,pmass,col(f),line(f),pa0-lo+1,
     $                   flat,px,pa,pvol,penergy,q0,pg,psum,res(pa0),
     $                   prplus,pone,pas,prun,pfull,pk2,fin(pa0)/flat,pref
                        if (abs((prplus-pden*pmix)-fin(pa0)/flat).gt.2d-10*prplus)
     $                     error stop 'resolved probe: real complement mismatch'
                     endif
                  enddo
               endif
"""


def inject(source, sample, profile):
    return probe.instrument(source, sample, profile, draw=DRAW, locals_=LOCALS,
                            report=REPORT, after=True,
                            position="     $              deltar_screen,pt0,deltar_project,shortfall)\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("channel", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--sample", type=int, default=240)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    channel, out = args.channel.resolve(), args.out.resolve()
    if out.is_relative_to(channel.parents[2]) or args.sample < 1:
        parser.error("use an external destination and positive number of Born points")
    probe.run(channel, out, args.sample, args.work, "physical", args.seed, inject=inject)


if __name__ == "__main__":
    main()

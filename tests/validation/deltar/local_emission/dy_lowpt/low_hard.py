#!/usr/bin/env python3
"""Create private, DY-only linear-response probes. Never modify an export in place.

Baseline uses the hard_limit measurement with denser low cut values.
The independent support probe retains the same integrand but replaces
the histograms with separate u/d, s, c, b and resolved/projected components.
"""
import argparse
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent
CUTS = "[0d0,0.5d0,1d0,1.25d0,2d0,3d0,5d0,7d0,10d0,20d0,30d0]"


def edit(s, was, now):
    if s.count(was) != 1:
        raise ValueError("unexpected hard probe " + was)
    return s.replace(was, now)


def support(t):
    # DY has two crossed beam choices. The exported sector ordering is
    # checked against the actual files before constructing the probe.
    t = edit(t, "       bjx,scales2", "       bjx,scales2,nFKS,parton_pdg_uborn")
    t = edit(t, "  integer n\n  double precision, external :: pdg2pdf", """
  integer n,beam,bid
  double precision aux(20),q0,lc,pl,ev,rho,wrow
  double precision, external :: pdg2pdf""")
    lo = t.index("     z=1\n     raw=1d0")
    hi = t.index("  v(6,:,:,:)=")
    t = t[:lo]+"""
     if(nFKS(i)<1.or.nFKS(i)>4) error stop 'missing FKS sector'
     beam=1+mod(nFKS(i)-1,2)
     pl=sign(1d0,momenta_m(3,beam,2,i))*momenta_m(3,5,2,i)
     lc=momenta_m(0,5,2,i)-pl
     if(pl>0) lc=pt**2/(momenta_m(0,5,2,i)+pl)
     ev=hypot(pt,sqrt(momenta_m(0,beam,2,i)/momenta_m(0,3-beam,2,i))*lc)
     rho=ev**2/(ev**2+4d0)
     ht=0d0
     do n=3,4
        e=momenta_m(0,n,1,i)
        pz=momenta_m(3,n,1,i)
        ht=ht+sqrt(max(0d0,(e+pz)*(e-pz)))
     enddo
     mub=max(2d0,ht/2d0)
     mu=sqrt(scales2(3,i))
     sfr=sum(parton_iproc(:niproc(i),i))
     if(sfr==0d0) error stop 'missing flavour fraction'
     do j=1,niproc(i)
        wrow=w*parton_iproc(j,i)/sfr
        if(wrow==0d0) cycle
        bid=abs(parton_pdg_uborn(1,j,i))
        if(bid<1.or.bid>5.or.bid/=abs(parton_pdg_uborn(2,j,i))) error stop 'not DY'
        ch=max(1,bid-1)
        q0=1d0
        if(bid==4) q0=sqrt(2d0)*1.5d0
        if(bid==5) q0=sqrt(2d0)*4.8d0
        z=merge(1,2,ev>q0)
        aux=0d0
        aux(c)=wrow
        if(c==1) then
           aux(9)=wrow*rho
        else
           id1=parton_pdg(1,j,i)
           id2=parton_pdg(2,j,i)
           den=pdg2pdf(1,id1,1,bjx(1,i),mu)*pdg2pdf(1,id2,2,bjx(2,i),mu)
           num=pdg2pdf(1,id1,1,bjx(1,i),mub)*pdg2pdf(1,id2,2,bjx(2,i),mub)
           if(den==0d0) error stop 'invalid luminosity'
           wb=-wrow*num/den
           aux(10)=-wrow*rho
           aux(11)=wb*rho
           aux(12)=wb*(1d0-rho)
           if(c==2) aux(13)=wb*rho
           if(c/=2) aux(14)=wb*rho
           aux(15)=wb+wrow
           aux(19)=wb
           if(c==2) aux(20)=wb
        endif
        do k=1,ncut
           if(pt.lt.cuts(k).and.k.gt.1) exit
           v(:,z,ch,k)=v(:,z,ch,k)+aux
        enddo
     enddo
  enddo
  v(:,:,5,:)=sum(v(:,:,1:4,:),dim=3)
"""+t[hi:]
    return t


def prepare(directory, original, by_flavour):
    if directory.exists() or directory.is_relative_to(original):
        raise ValueError("fresh directory required")
    if by_flavour:
        cards = sorted((original/"SubProcesses").glob("P0_*/fks_info.inc"))
        if len(cards) != 4:
            raise ValueError("expected the four DY Born channels")
        for f in cards:
            for mark, seq in (("I", (5,5,5,5)), ("J", (1,2,1,2))):
                if any(f"DATA FKS_{mark}_D({i}) /{v}/" not in f.read_text()
                       for i, v in enumerate(seq,1)):
                    raise ValueError(f"unexpected chart order in {f}")
    source = directory/"src"
    source.mkdir(parents=True)
    old = HERE.parent/"hard_limit"
    for name in ("make_private.py","run_hl.sh","campaign.sh"):
        shutil.copy2(old/name, source/name)
    t = (old/"hl_probe.f90").read_text()
    t = edit(t, "[0d0,5d0,10d0,20d0,30d0,50d0,75d0,100d0,150d0,200d0,300d0]", CUTS)
    t = edit(t, "11f8.1", "11f8.2")
    if by_flavour:
        t = support(t)
    (source/"hl_probe.f90").write_text(t)
    shutil.copytree(original, directory/"export", symlinks=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("workspace", type=Path)
    p.add_argument("--flavours", action="store_true")
    a = p.parse_args()
    prepare(a.workspace/"dy_deep"/("lh_support" if a.flavours else "lowhard"),
            a.workspace/"runs/dy_d4", a.flavours)

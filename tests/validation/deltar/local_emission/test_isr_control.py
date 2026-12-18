"""Exercise the actual ISR variance controls on overlapping multi-jet windows."""
import ctypes as ct
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest


@pytest.fixture(scope='module')
def evaluate(tmp_path_factory):
    if not shutil.which('gfortran'):
        pytest.skip('requires gfortran')
    d = tmp_path_factory.mktemp('isr_control')
    src = Path(__file__).resolve().parents[4]/'Template/NLO/SubProcesses/fks_singular.f'
    block = src.read_text()
    first = block.index('      pure double precision function isr_control(')
    last = block.index('      end function isr_control', first)
    driver = """      subroutine check_control(n,mode,leg,nb,p,m,col,x,v,c) bind(c)
      use iso_c_binding
      implicit none
      integer(c_int),value :: n,mode,leg,nb
      integer(c_int) col(nb),i
      real(c_double) p(0:3,nb),m(nb),x(9),v(n),c(n),a
      do i=1,n
         a=x(6)+(2d0-x(6))*v(i)**2
         c(i)=isr_control(mode,leg,nb,nb,p,m,col,x(1),x(2),x(3),x(4),x(5),
     $          a,x(6),x(7),v(i),x(8),x(9))
      enddo
      contains
""" + block[first:last] + """      end function isr_control
      end
"""
    (d/'check.f').write_text(driver)
    subprocess.run(['gfortran','-O2','-shared','-fPIC','-fcheck=all','-ffixed-line-length-132',
                    '-o','control.so','check.f'], cwd=d,check=True)
    api = ct.CDLL(str(d/'control.so')).check_control
    arr = np.ctypeslib.ndpointer
    f8 = arr(np.float64,flags='C_CONTIGUOUS')
    api.argtypes = [ct.c_int]*4 + [f8, f8, arr(np.int32,flags='C_CONTIGUOUS'), f8, f8, f8]
    api.restype = None

    def at(v, mode, leg, jets, x):
        # Two beams, final-state legs, FKS emission.
        particle = [(0.,0.,0.,0.,0.,0)]*2 + list(jets) + [(0.,80.,0.,0.,0.,8)]
        p = np.array([i[:4] for i in particle], dtype=np.float64)
        m = np.array([i[4] for i in particle], dtype=np.float64)
        col = np.array([i[5] for i in particle], dtype=np.int32)
        v = np.ascontiguousarray(v, dtype=np.float64)
        out = np.empty_like(v)
        api(len(v), mode, leg, len(p), p, m, col, np.array(x, dtype=np.float64), v, out)
        return out

    return at


def intervals(leg,jets,x):
    """Independent edges in v. Retain overlaps, even between identical jets."""
    sb,sr,xi,mu2,phi,a0,d,q0,cut = x
    veto = []
    for e,px,py,pz,m,col in jets:
        if m or abs(col) not in (3,8) or np.hypot(px,py)<=cut:
            continue
        lam = (e + (3-2*leg)*pz)/np.sqrt(sb)
        roots = np.roots([lam**2,-2*lam*(px*np.cos(phi)+py*np.sin(phi)),px**2+py**2-cut**2])
        if np.any(np.iscomplex(roots)) or len(roots)!=2:
            continue
        lo, hi = max(q0,min(roots)),min(cut,max(roots))
        if lo>=hi:
            continue
        a = 1-np.sqrt(np.maximum(0.,1.-4*np.array([lo,hi])**2/(sr*xi**2)))
        left,right = np.clip(a,a0,d)
        if left<right:
            veto.extend(np.sqrt((np.array([left,right])-a0)/(2.-a0)))
    return veto


@pytest.mark.parametrize('leg',[1,2])
@pytest.mark.parametrize('xi,mu,phi,cut',[
    (0.00001,80.,0.,30.), (0.17,45.,0.1,30.), (0.6,22.,-0.05,30.),
    (0.85,2.,0.25,30.), (0.94,130.,2.7,30.), (0.99,20.,0.3,0.),
    (0.97,3.1,0.,45.)])
@pytest.mark.parametrize('a0,d',[(1.e-6,1.),(2.e-9,0.43)])
def test_angular_mean(evaluate,leg,xi,mu,phi,cut,a0,d):
    sb = 250.**2
    x = (sb,sb/(1-xi),xi,mu**2,phi,a0,d,1.,cut)
    jets = [(50.,40.,0.,30.,0.,3),(52.,46.,4.,-23.,0.,8),
            (36.,30.02,2.,-19.,0.,-3),(84.,60.,10.,8.,4.7,3),(60.,38.,5.,0.,0.,1)]
    end = np.sqrt((d-a0)/(2.-a0))
    edges = np.unique([0.,end,*intervals(leg,jets,x),*np.geomspace(1.e-8,end,18)])
    t,w = np.polynomial.legendre.leggauss(24)
    dv = np.diff(edges)[:,None]/2
    v = (edges[:-1,None]+dv*(1+t)).ravel()
    jac = (dv*w).ravel()*(2*(2-a0)*v)
    assert jac.sum()==pytest.approx(d-a0)
    for mode in (0,1,2,3):
        y = evaluate(v,mode,leg,jets,x)
        assert np.isfinite(y).all()
        assert abs(jac@y)<1.e-9*(1+abs(y)@jac)
        if mode==0:
            assert not np.any(y)
        if mode==1:
            r = x[1]*xi**2/(2*mu**2)
            a = a0+(2-a0)*v**2
            expected = r/(1+r*a)-np.log1p(r*(d-a0)/(1+r*a0))/(d-a0)
            np.testing.assert_allclose(y,expected,rtol=1.e-11,atol=1.e-12)
        # Union of cut windows, irrespective of multiplicity, sign of
        # quark flavour, or order. Massive and colourless legs do not enter.
        z = evaluate(v,mode,leg,[jets[2],jets[2],jets[0],jets[1]],x)
        np.testing.assert_array_equal(y,z)


def test_window_is_active(evaluate):
    x=(40000.,80000.,.5,2500.,0.,1.e-6,1.,1.,30.)
    jets=[(50.,40.,0.,30.,0.,3)]
    edges=intervals(1,jets,x)
    assert len(edges)==2
    v=np.array([edges[0]/2,sum(edges)/2,(edges[1]+.7)/2])
    c=evaluate(v,2,1,jets,x)
    assert c[0]<0 and c[1]>0 and c[2]<0
    # No azimuthal migration when the recoil increases the jet pT.
    assert not np.any(evaluate(v,2,1,jets,(*x[:4],np.pi,*x[5:])))
    assert not np.any(evaluate(v,2,1,[],x))

"""FxFx merging with fxfx_delta: Born weight, first emission, event lines and
collinear counterterms, with simple functions instead of matrix elements."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_momentum_maps import TEMPLATE, fortran_routine


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestFxFxDelta(unittest.TestCase):
    def test_born_weight_and_first_emission(self):
        with tempfile.TemporaryDirectory(prefix='fxfx_delta_') as tmp:
            path = Path(tmp)
            body = fortran_routine(TEMPLATE / 'deltar_local.f', 'fxfx_deposit')
            (path / 'check.f').write_text(DRIVER.replace('!fxfx_deposit', body))
            for command in (['gfortran', '-O0', '-fcheck=all', '-ffixed-line-length-132',
                             str(TEMPLATE / 'deltar_first.f90'), 'check.f', '-o', 'check'],
                            [str(path / 'check')]):
                run = subprocess.run(command, cwd=tmp, capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)


DRIVER = """\
      program test
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      use deltar_first, only: split_real, combine_first
      implicit none
      real(8),parameter :: db=.6d0,dh=.8d0,flat=6.6d0,g=1.7d0
      real(8) z,b,v,raw,vol,weight,nx,r(1),m(1),q(1,2),k(1,2),y(1,2),fin(1),rho
      real(8) w(1,2),w0,h(2)
      integer i,j
      do j=1,2
         z=0d0
         b=0d0
         v=0d0
         do i=1,32
            raw=flat*dble(33-i)/528d0
            vol=dble(i)/528d0
            weight=raw*db
            call fxfx_deposit(j.eq.1,raw,db,flat,vol,weight,z)
            call check(weight,db*merge(flat*vol,raw,j.eq.1))
            b=b+weight
            v=v+raw*db
         enddo
         call check(z,1d0)
         call check(b/z,flat*db)
         call check(b,v)
      enddo
      weight=0d0
      z=0d0
      call fxfx_deposit(.true.,0d0,db,flat,vol,weight,z)
      call fxfx_deposit(.false.,raw,0d0,flat,vol,weight,z)
      call check(z+weight,0d0)
      r=2.3d0*dh
      m=1.2d0*dh
      nx=b-.17d0+r(1)+1.2d0*db-m(1)
      q(1,:)=[12d0,15d0]
      do i=1,2
         call split_real(b,r,m,q(:,i),1d0,30d0,1.5d0,[1.2d0],g,k(:,i),y(:,i),fin,2,.false.,1,2d0,.false.)
         rho=q(1,i)**2/(q(1,i)**2+4d0)
         call check(k(1,i),1.2d0*dh*1.2d0*rho/(db*flat*g))
         call check(fin(1),r(1)-1.5d0*m(1)*rho)
      enddo
      call combine_first(b,nx-fin(1),[0,1,2],q,k,y,w,w0)
      h=.5d0*m(1)*(q(1,:)**2/(q(1,:)**2+4d0))/g
      do i=1,2
         call check(w(1,i),.5d0*(h(i)+k(1,i)*(nx-fin(1)-h(3-i))))
      enddo
      call check(w0+sum(w)+fin(1),nx)
      contains
!fxfx_deposit
      subroutine check(a,b)
      real(8) a,b
      if (.not.(abs(a-b).lt.1d-12)) error stop 'wrong value'
      end subroutine
      end
"""


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestFxFxDeltaSectors(unittest.TestCase):
    @staticmethod
    def compile_fixture(work, name, text):
        work = Path(work)
        (work / (name + '.f')).write_text(text)
        subprocess.run(['gfortran', '-fcheck=all', '-O0', '-fno-fast-math',
                        '-ffixed-line-length-132', name + '.f', '-o', name], cwd=work, check=True)
        return work / name

    def test_sector_of_each_line(self):
        with tempfile.TemporaryDirectory(prefix='fxfx_kl_') as tmp:
            work = Path(tmp)
            (work / 'nexternal.inc').write_text('      integer,parameter :: nexternal=6\n')
            (work / 'nFKSconfigs.inc').write_text(
                '      integer,parameter :: fks_configs=3,fks_integrated=2\n')
            (work / 'mc_histories.inc').write_text(
                '      integer,parameter :: MC_HIST_COUNT=3, MC_HIST_FIRST(2)=[1,3],MC_HIST_LAST(2)=[2,3]\n'
                '      integer,parameter :: MC_HIST_NATIVE(3)=[1,3,2]\n')
            program = '''      module FKSParams
      logical MCExplicitKLSum
      end module
      module weight_lines
      implicit none
      integer icontr
      integer nFKS(10),event_nFKS(10),native_ids(3,10),itype(10),ifold_cnt(10),need_match(6,10)
      logical H_event(10)
      contains
      integer function event_owner(ii)
      integer ii
      event_owner=event_nFKS(ii)
      end function
      end module
      program rows
      use FKSParams
      use weight_lines, only: icontr,nFKS,event_nFKS,native_ids,itype,ifold_cnt,need_match,H_event
      implicit none
      character*20 test
      call get_command_argument(1,test)
      MCExplicitKLSum=.true.
      icontr=10
      nFKS=[1,2,1,1,3,2,2,1,1,3]
      event_nFKS=[1,2,1,1,1,2,2,1,1,1]
      itype=[2,5,13,1,13,1,8,1,9,10]
      H_event=.true.
      H_event(1:2)=.false.
      ifold_cnt=[1,1,1,1,1,1,1,2,2,2]
      native_ids=0
      native_ids(3,:)=[0,0,0,0,2,0,3,0,1,2]
      need_match=1
      need_match(4,1:2)=-1
      need_match(5,3:5)=-1
      need_match(6,6:7)=-1
      select case(test)
      case('kl_owner')
         event_nFKS(5)=2
      case('kl_native')
         nFKS(5)=2
      case('kl_s')
         native_ids(3,2)=3
      case('kl_real')
         itype(4)=8
      case('kl_label')
         need_match(5,5)=1
      case('kl_fold')
         ifold_cnt(5)=2
      case('kl_flag')
         MCExplicitKLSum=.false.
      case('outer_owner')
         event_nFKS(3)=2
      case('s_label')
         need_match(4,2)=1
      case('delta')
         icontr=4
         MCExplicitKLSum=.false.
      end select
      call check_fxfx_delta_rows()
      print *, 'rows passed'
      end
''' + fortran_routine(TEMPLATE / 'fks_singular.f', 'check_fxfx_delta_rows')
            exe = self.compile_fixture(work, 'kl', program)
            for option in ('', 'delta', 'kl_owner', 'kl_native', 'kl_s', 'kl_real',
                           'kl_label', 'kl_fold', 'kl_flag', 'outer_owner', 's_label'):
                run = subprocess.run([str(exe), option], cwd=work, capture_output=True, text=True)
                if option in ('', 'delta'):
                    self.assertEqual(run.returncode, 0, run.stderr)
                else:
                    self.assertNotEqual(run.returncode, 0, option)
                    self.assertIn('fxfx_delta: ', run.stderr)

    def test_collinear_counterterms_are_centred(self):
        with tempfile.TemporaryDirectory(prefix='fxfx_isr_') as tmp:
            src = (TEMPLATE / 'fks_singular.f').read_text()
            start = src.index('      pure double precision function isr_control(')
            stop = src.index('      end function isr_control', start)
            program = '''      program ap
      implicit none
      double precision,parameter :: glx(4)=[0.18343464249564980494d0,0.52553240991632898582d0,
     $      0.79666647741362673959d0,0.96028985649753623168d0]
      double precision,parameter :: glw(4)=[0.36268378337836198297d0,0.31370664587788728734d0,
     $      0.22238103445337447054d0,0.10122853629037625915d0]
      double precision p(0:3,6),m(6),edges(0:3),min_k,max_k,kbar,z,amin,v,span,d,xi,sb,sr,mu2,q0,cut,
     $   a,jac,db,dh,coef,w3,h,c,e,tot,absint,wrongh,wrongcut,lo,hi,w,center,err,
     $   leak,gate
      integer leg,nj,j,half,k,mask,segs,seg,sgn,n,colour(6)
      parameter (sb=1d4,sr=4d4,xi=.75d0,mu2=121d0,q0=1d0,cut=10d0,d=.5d0,amin=2d-8)
      err=0d0
      leak=0d0
      gate=0d0
      n=0
      do nj=0,2
       do leg=1,2
        do mask=1,3
         do sgn=-1,1,2
          p=0d0
          m=0d0
          colour=[3,8,1,3,8,8]
          if(nj.ge.1)p(1,4)=10.5d0
          if(nj.eq.2)p(1,5)=10.35d0
          p(0,:)=p(1,:)
          kbar=0.5d0*sqrt(sr)*xi
          span=2d0-amin
          edges(0)=0d0
          segs=1
          if (nj.ne.0) then
             min_k=max(q0,(p(1,3+nj)-cut)*sqrt(sb)/p(1,3+nj))
             max_k=min(cut,kbar)
             edges(1)=sqrt((1d0-sqrt(1d0-(min_k/kbar)**2)-amin)/span)
             edges(2)=sqrt((1d0-sqrt(1d0-(max_k/kbar)**2)-amin)/span)
             segs=3
          endif
          edges(segs)=sqrt((d-amin)/span)
          tot=0d0
          absint=0d0
          wrongh=0d0
          wrongcut=0d0
          db=0.61d0
          coef=sgn*db*(1d0+0.5d0*leg+nj)
          do seg=1,segs
             lo=edges(seg-1)
             hi=edges(seg)
             h=(hi-lo)/128d0
             do j=1,128
                center=lo+(j-.5d0)*h
                do half=-1,1,2
                   do k=1,4
                      v=center+half*h*.5d0*glx(k)
                      w=.5d0*h*glw(k)
                      a=amin+span*v*v
                      jac=2d0*span*v
                      dh=.1d0+.9d0*(v/edges(segs))**2
                      w3=-coef*jac/d
                      c=isr_control(mask,leg,6,6,p,m,colour,sb,sr,xi,mu2,0d0,a,amin,d,v,q0,cut)
                      e=-w3*d*c*w
                      tot=tot+e
                      absint=absint+abs(e)
                      wrongh=wrongh+e*dh/db
                      if (v.gt.edges(segs)*.35d0) wrongcut=wrongcut+e
                   enddo
                enddo
             enddo
          enddo
          err=max(err,abs(tot))
          leak=max(leak,abs(wrongh))
          gate=max(gate,abs(wrongcut))
          n=n+1
          if(abs(tot).gt.5d-12*max(absint,1d0))error stop 'non-centred angular or recoil term'
          if((nj.gt.0.or.mask.ne.2).and.absint.lt.1d-4)error stop 'inactive control'
         enddo
        enddo
       enddo
      enddo
      if (leak.lt.1d-2.or.gate.lt.1d-2) error stop 'the test functions are not sensitive'
! A coloured, massive pair close to the light jet cut must not
! contribute to the recoil window. Check sensitivity by removing the
! mass veto at the same momenta and colours.
      do nj=0,1
         do leg=1,2
            p=0d0
            m=0d0
            p(1,3:4)=[10.25d0,10.35d0]
            p(0,3:4)=sqrt(173d0**2+p(1,3:4)**2)
            p(1,5)=nj*10.03d0
            p(0,5)=p(1,5)
            v=.07d0
            a=amin+(2d0-amin)*v*v
            colour=[3,8,1,1,8,8]
            c=isr_control(3,leg,6,6,p,m,colour,4d5,16d5,xi,mu2,0d0,a,amin,d,v,q0,cut)
            colour(3:4)=[3,-3]
            e=isr_control(3,leg,6,6,p,m,colour,4d5,16d5,xi,mu2,0d0,a,amin,d,v,q0,cut)
            if (abs(c-e).lt.1d-6) error stop 'insensitive heavy recoil check'
            m(3:4)=173d0
            e=isr_control(3,leg,6,6,p,m,colour,4d5,16d5,xi,mu2,0d0,a,amin,d,v,q0,cut)
            if (c.ne.e) error stop 'massive recoil in light jet window'
         enddo
      enddo
      print *, 'centred cases, residual, H-profile bias, H-cut bias',n,err,leak,gate
      contains
''' + src[start:stop] + '      end function isr_control\n      end\n'
            exe = self.compile_fixture(tmp, 'ap', program)
            run = subprocess.run([str(exe)], cwd=tmp, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn('centred cases', run.stdout)

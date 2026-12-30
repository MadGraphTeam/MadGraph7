"""First emission of MC@NLO-rho: Sudakov factor, real weight and list average.
Start of the shower for the hard remainder."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_momentum_maps import TEMPLATE

PROGRAM = '''
double precision function uniform()
  implicit none
  integer(8), save :: state=12345
  state=mod(48271_8*state,2147483647_8)
  uniform=state/2147483647d0
end function

program check
  use deltar_first
  use deltar_label, only: label_average
  implicit none
  double precision, external :: uniform
  call check_survival()
  call check_split()
  call check_average()
  write(*,'(a)') 'PASS'
contains
  subroutine check_survival()
    ! The mean of prod(1-a) over the lists is exp(-a*integral of g).
    type(proposal) :: g
    double precision :: z(3,64),total,area
    double precision, parameter :: a=.3d0
    integer :: i,n
    integer, parameter :: draws=200000
    g%length=3d0
    g%coefficient=.8d0
    area=g%coefficient*g%length**2/4
    total=0d0
    do i=1,draws
       call g%draw(uniform,z,n)
       total=total+(1-a)**n
    enddo
    if (abs(total/draws-exp(-a*area)).gt.3d-3) error stop 'Sudakov factor from the lists'
  end subroutine

  subroutine check_split()
    ! R = F + a Rbar, target-prob = a (Rbar-M)/(B g).
    double precision, parameter :: born=2d0,g=5d0,pt0=2d0,ratio=2d0
    double precision, parameter :: r(3)=[3d0,1d0,2d0],m(3)=[1d0,.8d0,-1d0],q(3)=[1.5d0,20d0,30d0]
    double precision :: prob(3),target(3),rest(3),omega(3),rbar(3)
    omega=q**2/(q**2+pt0**2)
    rbar=min(r,ratio*max(m,0d0))
    call split_real(born,r,m,q,1d0,100d0,ratio,[1d0,1d0,1d0],g,prob,target,rest,kernel=2,screen=1,pt0=pt0)
    if (any(abs(rest+omega*rbar-r).gt.1d-12)) error stop 'real weight'
    if (any(abs(prob-omega*max(m,0d0)/(born*g)).gt.1d-12)) error stop 'emission probability'
    if (any(abs(target-prob-omega*(rbar-max(m,0d0))/(born*g)).gt.1d-12)) error stop 'finite difference'
    ! The sum of the probabilities is at most one for a small density.
    call split_real(born,r,m,q,1d0,100d0,ratio,[1d0,1d0,1d0],.1d0,prob,target,rest,kernel=2,screen=1,pt0=pt0)
    if (abs(sum(prob)-1d0).gt.1d-12) error stop 'limit of the emission probability'
    ! Below the resolution scale the emission is part of the S event.
    call split_real(born,r,m,q,2d0,100d0,ratio,[1d0,1d0,1d0],g,prob,target,rest,kernel=2,screen=1,pt0=pt0)
    if (rest(1).ne.0d0.or.prob(1).ne.0d0) error stop 'unresolved emission'
  end subroutine

  subroutine check_average()
    ! label_average against the sum over all assignments of the sites.
    integer, parameter :: na=2,n=5,nc=2
    double precision, parameter :: born=1.3d0,nlo=.9d0
    double precision :: q(na,n),k(na,n),y(na,n),sigma(n),cut(nc),f(nc),c(nc)
    double precision :: w(na,n),w0,fin(nc),mean(na,n),mean0,mean_fin(nc)
    double precision :: ql(na,n),kl(na,n),yl(na,n),wl(na,n),wl0,row(nc),v1,v2,credit,half,shared(2)
    type(ordered_debit) :: debit
    integer :: order(n),n1,s,i,assignment,trial,j
    do trial=1,20
       do s=1,n
          do i=1,na
             q(i,s)=100*uniform()
             k(i,s)=.5d0*uniform()
             y(i,s)=k(i,s)*(.2d0+1.5d0*uniform())
          enddo
          sigma(s)=.2d0*(uniform()-.4d0)
       enddo
       k(2,3)=0d0
       q(1,4)=q(1,2)
       cut=[30d0,70d0]*uniform()
       f=[.3d0,-.2d0]
       c=[.15d0,.1d0]
       mean=0d0
       mean0=0d0
       mean_fin=0d0
       do assignment=0,2**n-1
          n1=0
          do s=1,n
             if (btest(assignment,s-1)) then
                n1=n1+1
                order(n1)=s
             endif
          enddo
          i=n1
          do s=1,n
             if (btest(assignment,s-1)) cycle
             i=i+1
             order(i)=s
          enddo
          ql=q(:,order)
          kl=k(:,order)
          yl=y(:,order)
          shared=[sum(sigma(order(:n1))),sum(sigma(order(n1+1:)))]
          half=.5d0*(shared(2)-shared(1))
          call debit%reset(na,n)
          do j=1,nc
             v1=survival_above(cut(j),ql(:,:n1),kl(:,:n1),1)
             v2=survival_above(cut(j),ql(:,n1+1:),kl(:,n1+1:),1)
             half=half+.5d0*f(j)*(v1-v2)
             call debit%restore(ql,n1,cut(j),c(j),v1,v2,credit,half)
             row(j)=.5d0*f(j)*(v1+v2)+credit
          enddo
          call combine_first(born,nlo-sum(row)+.5d0*sum(shared),[0,n1,n],ql,kl,yl,wl,wl0,half,1,debit)
          mean(:,order)=mean(:,order)+wl/2**n
          mean0=mean0+wl0/2**n
          mean_fin=mean_fin+row/2**n
       enddo
       call label_average(born,nlo,q,k,y,sigma,cut,f,c,w,w0,fin)
       if (any(abs(w-mean).gt.1d-12).or.abs(w0-mean0).gt.1d-12.or.any(abs(fin-mean_fin).gt.1d-12)) then
          write(*,*) maxval(abs(w-mean)),w0-mean0,fin-mean_fin
          error stop 'average over the assignments'
       endif
    enddo
  end subroutine
end program
'''

# The block of write_events_lhe with the starting scales of deltar_mode=3
START = '''
program check
  use deltar_first, only: smallest_kt
  implicit none
  double precision, parameter :: pi=acos(-1d0)
  integer, parameter :: n=6
  double precision :: Nf=5,p(0:4,n)=0,first_scale(1)=40,deltar_ceiling(1)=70,deltar_qcut=1,scalup,scalup_a(n,n)
  integer :: ic(7,n)=0,npart=n,icontr_picked=1,iproc_picked=1,iSorH_lhe,first_type(1),kind
  integer :: deltar_shower_start,maxjetflavor=4
  logical :: deltar_dipoles
  ! Two beams, a W and three partons at azimuths near +-pi
  ic(1,:)=[21,2,24,21,1,-5]
  ic(6,:)=[-1,-1,1,1,1,1]
  call set(1,0d0,0d0,6500d0,0d0)
  call set(2,0d0,0d0,-6500d0,0d0)
  call set(3,2d0,0d0,0d0,80d0)
  call set(4,50d0,pi-.1d0,.5d0,0d0)
  call set(5,20d0,-pi+.2d0,.1d0,.3d0)
  call set(6,30d0,0d0,9d0,4.7d0)
  ! Pair of the partons 4 and 5, then the softest one, then no second one
  call expect(smallest_kt(p,ic(1,:),ic(6,:),5),20*sqrt(.4d0**2+.3d0**2))
  call set(6,3d0,0d0,9d0,4.7d0)
  call expect(smallest_kt(p,ic(1,:),ic(6,:),5),3d0)
  call expect(smallest_kt(p,ic(1,:),ic(6,:),4),10d0)
  if (smallest_kt(p(:,:4),ic(1,:4),ic(6,:4),5).ne.huge(1d0)) error stop 'limit without a second parton'
  ic(6,5)=2
  if (smallest_kt(p,ic(1,:),ic(6,:),4).ne.huge(1d0)) error stop 'limit from an intermediate particle'
  ic(6,5)=1
  do deltar_shower_start=0,1
     do kind=0,2
        first_type=kind
        iSorH_lhe=min(kind,1)+1
        deltar_dipoles=.false.
        call start()
        call expect(scalup,merge(merge(3d0,40d0,kind.eq.2.and.deltar_shower_start.eq.1),70d0,kind.gt.0))
        if (scalup_a(1,2).ne.scalup.or.scalup_a(2,1).ne.-1d0) error stop 'starts of the colour lines'
        deltar_dipoles=.true.
        call start()
        if (scalup_a(1,2).ne.min(scalup,25d0)) error stop 'starts of the dipoles'
     enddo
  enddo
  ! Never below the resolution and never above the scale of the FKS pair
  deltar_shower_start=1
  deltar_qcut=4
  call start()
  call expect(scalup,4d0)
  deltar_qcut=1
  first_scale=2
  call start()
  call expect(scalup,2d0)
  ! The larger of maxjetflavor and Nf counts: a massive b quark is not light
  ! with four flavours
  first_scale=40
  Nf=4
  call start()
  call expect(scalup,10d0)
  maxjetflavor=5
  call start()
  call expect(scalup,3d0)
  write(*,'(a)') 'PASS'
contains
  subroutine set(i,pt,phi,y,m)
    integer, intent(in) :: i
    double precision, intent(in) :: pt,phi,y,m
    p(:,i)=[sqrt(pt**2+m**2)*cosh(y),pt*cos(phi),pt*sin(phi),sqrt(pt**2+m**2)*sinh(y),m]
    if (pt.eq.0d0) p(:,i)=[abs(y),0d0,0d0,y,0d0]
  end subroutine
  subroutine expect(value,reference)
    double precision, intent(in) :: value,reference
    if (abs(value/reference-1).gt.1d-12) then
       write(*,*) value,reference
       error stop 'starting scale'
    endif
  end subroutine
  subroutine start()
    scalup_a=-1d0
    scalup_a(1,2)=25d0
BLOCK
  end subroutine
end program
'''


def start_program():
    source = (TEMPLATE / 'write_event.f').read_text()
    block = source.partition('      if (allocated(first_scale)) then\n')[2].partition('\n      endif\n')[0]
    lines = [line for line in block.splitlines() if line[:1] not in 'cC']
    return START.replace('BLOCK', '\n'.join(lines).replace('\n     $', ' &\n     '))


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestFirstEmission(unittest.TestCase):
    def test_first_emission(self):
        self.run_program(PROGRAM)

    def test_shower_start(self):
        """deltar_shower_start = 1 acts on events of the hard remainder with
        at least two light partons, and on nothing else."""
        self.run_program(start_program())

    def run_program(self, program):
        with tempfile.TemporaryDirectory(prefix='mg5_deltar_first_') as tmp:
            (Path(tmp) / 'check.f90').write_text(program)
            for command in (['gfortran', '-O1', '-fcheck=all', '-ffree-line-length-none',
                             str(TEMPLATE / 'deltar_first.f90'), 'check.f90', '-o', 'check'],
                            [str(Path(tmp) / 'check')]):
                run = subprocess.run(command, cwd=tmp, capture_output=True, text=True, timeout=120)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn('PASS', run.stdout)


if __name__ == '__main__':
    unittest.main()

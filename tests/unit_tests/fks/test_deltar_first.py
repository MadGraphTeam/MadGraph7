"""Start of the shower for the hard remainder of MC@NLO-rho."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_momentum_maps import TEMPLATE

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
class TestShowerStart(unittest.TestCase):
    def test_shower_start(self):
        """deltar_shower_start = 1 acts on events of the hard remainder with
        at least two light partons, and on nothing else."""
        self.run_program(start_program())

    def run_program(self, program):
        with tempfile.TemporaryDirectory(prefix='mg5_deltar_start_') as tmp:
            (Path(tmp) / 'check.f90').write_text(program)
            for command in (['gfortran', '-O1', '-fcheck=all', '-ffree-line-length-none',
                             str(TEMPLATE / 'deltar_first.f90'), 'check.f90', '-o', 'check'],
                            [str(Path(tmp) / 'check')]):
                run = subprocess.run(command, cwd=tmp, capture_output=True, text=True, timeout=120)
                self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            self.assertIn('PASS', run.stdout)


if __name__ == '__main__':
    unittest.main()

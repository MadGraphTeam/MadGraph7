"""The second pass with shower masses keeps the map of a light s-channel."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_momentum_maps import TEMPLATE, fortran_routine

MODULES = '''
      module fks_phase_space_data
      logical :: shower_mass_replay=.false.
      end module
      module sampling
      implicit none
      integer,parameter :: nexternal=6,max_branch=5,max_particles=6
      logical :: flat_s_channel(-nexternal:-1)=.false.
      contains
'''
PROGRAM = '''
      end module
      program check
      use fks_phase_space_data
      use sampling
      implicit none
      double precision s(-max_branch:max_particles),m(-nexternal:0)
      double precision cm(-1:1,-nexternal:-1),lower,first,x(99),jac
      double precision sm(-nexternal:nexternal)
      integer cbw(-nexternal:-1),k
      double precision,parameter :: smax=1d4,threshold=4d0*0.33d0**2
      cbw=0
      m=0d0
      cm=0d0
      sm=0d0
      do k=1,9
         x=k/10d0
c The matrix element has massless partons: flat map.
         shower_mass_replay=.false.
         call point(0d0,first)
         if (abs(first-smax*x(2)).gt.1d-9*smax) error stop 'flat map'
c The replay moves the mass by less than the threshold.
         shower_mass_replay=.true.
         call point(threshold,lower)
         if (abs(lower-first).gt.threshold) error stop 'replay moved the invariant mass'
c A new point with a lower limit uses the 1/x map.
         shower_mass_replay=.false.
         call point(threshold,lower)
         if (lower.gt.0.9d0*first) error stop 'ordinary map'
         shower_mass_replay=.true.
         call point(threshold,first)
         if (first.ne.lower) error stop 'replay of the 1/x map'
      enddo
      write(*,'(a)') 'PASS'
      contains
      subroutine point(smin,value)
      double precision,intent(in) :: smin
      double precision,intent(out) :: value
      jac=1d0
      call generate_si(-2,smin,smax,s,cbw,cm,cm,m,m,x,jac,sm)
      value=s(-2)
      end subroutine
      end program
'''


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestShowerMassReplay(unittest.TestCase):
    def test_light_pair_keeps_its_mass(self):
        with tempfile.TemporaryDirectory(prefix='mg5_replay_') as tmp:
            work = Path(tmp)
            source = TEMPLATE / 'genps_fks_sampling.f'
            (work / 'check.f').write_text(
                MODULES + '\n'.join(fortran_routine(source, name) for name in ('generate_si', 'trans_x'))
                + PROGRAM)
            build = subprocess.run(
                ['gfortran', '-O1', '-fcheck=all', '-ffixed-line-length-132', 'check.f', '-o', 'check'],
                cwd=work, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            result = subprocess.run(['./check'], cwd=work, capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('PASS', result.stdout)

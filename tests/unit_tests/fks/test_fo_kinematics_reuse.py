"""Fixed-order cohorts: sigint reuses the real phase-space points of the
prefetch pass (module fo_kinematics_reuse of driver_mintFO.f).

The module is compiled from the template against a stub of the phase-space
point type. An entry may serve only the lane, FKS configuration, channel and
exact bits of x and of the input Jacobian it was generated from: anything
else must miss, so that sigint generates the point itself.
"""

import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_momentum_maps import TEMPLATE

STUB = '''      module fks_phase_space
      implicit none
      type fks_phase_space_point
         double precision :: p(0:3,4)=0d0
         double precision :: weight=0d0
         integer :: sector=0
      end type fks_phase_space_point
      end module fks_phase_space
'''

PROGRAM = '''program check
use fks_phase_space
use fo_kinematics_reuse
implicit none
type(fks_phase_space_point) :: a,b,got,blank
double precision :: x1(99),x2(99),y(99),jac
integer :: lane,k
logical :: hit
x1=0d0
x1(1:4)=[0.1d0,0.2d0,0.3d0,0.4d0]
x2=x1
x2(4)=0.45d0
a%sector=3
a%weight=0.7d0
a%p(0,1)=1.5d0
b%sector=3
b%weight=0.9d0
b%p(0,1)=2.5d0
print '(a,l1)','enabled=',fo_kin_enabled()
call fo_kin_begin()
kin_mode=kin_record
kin_lane=1
call fo_kin_store(3,2,4,x1,0.5d0,0.7d0,a)
call fo_kin_store(5,2,4,x1,0.5d0,0.8d0,b)
kin_lane=2
call fo_kin_store(3,2,4,x2,0.5d0,0.9d0,b)
kin_mode=kin_replay
kin_lane=1
call probe('exact',3,2,4,x1,0.5d0)
y=x1
y(2)=nearest(y(2),1d0)
call probe('x_last_bit',3,2,4,y,0.5d0)
call probe('jac_last_bit',3,2,4,x1,nearest(0.5d0,1d0))
call probe('config',3,1,4,x1,0.5d0)
call probe('fks',4,2,4,x1,0.5d0)
call probe('ndim',3,2,3,x1,0.5d0)
call probe('again',3,2,4,x1,0.5d0)
kin_lane=2
call probe('other_lane_x',3,2,4,x1,0.5d0)
call probe('lane2',3,2,4,x2,0.5d0)
kin_lane=0
call probe('no_lane',3,2,4,x1,0.5d0)
kin_lane=3
call probe('empty_lane',3,2,4,x1,0.5d0)
! A new cohort drops the entries: (5, lane 1) was never used.
call fo_kin_begin()
kin_lane=1
call probe('dropped',3,2,4,x1,0.5d0)
! Grow past the initial 64 entries and 16 lanes.
kin_mode=kin_record
do k=1,200
   lane=1+mod(k-1,40)
   kin_lane=lane
   y=x1
   y(1)=dble(k)
   a%weight=dble(k)
   call fo_kin_store(k,7,4,y,1d0,dble(k)+0.25d0,a)
enddo
kin_mode=kin_replay
do k=1,200
   kin_lane=1+mod(k-1,40)
   y=x1
   y(1)=dble(k)
   jac=1d0
   got=blank
   hit=fo_kin_fetch(k,7,4,y,jac,got)
   if (.not.hit .or. jac.ne.dble(k)+0.25d0 .or. got%weight.ne.dble(k)) then
      print '(a,i0)','grow_failed=',k
   endif
enddo
print '(a)','grow_done'
! Interleaved lanes: an entry of lane 2 with the same key lies inside the
! range of lane 1 and must not be served to it.
call fo_kin_begin()
kin_mode=kin_record
kin_lane=1
call fo_kin_store(10,2,4,x1,0.5d0,1.0d0,a)
kin_lane=2
b%p(0,1)=2.2d0
call fo_kin_store(9,2,4,x1,0.5d0,2.2d0,b)
kin_lane=1
a%p(0,1)=1.1d0
call fo_kin_store(9,2,4,x1,0.5d0,1.1d0,a)
kin_mode=kin_replay
kin_lane=1
call probe('interleaved_lane1',9,2,4,x1,0.5d0)
kin_lane=2
call probe('interleaved_lane2',9,2,4,x1,0.5d0)
call fo_kin_report()
contains
subroutine probe(label,ifks,config,ndim,x,jac_in)
character(len=*), intent(in) :: label
integer, intent(in) :: ifks,config,ndim
double precision, intent(in) :: x(99),jac_in
double precision :: jac
type(fks_phase_space_point) :: point
logical :: hit
jac=jac_in
point=blank
hit=fo_kin_fetch(ifks,config,ndim,x,jac,point)
print '(a,1x,l1,1x,es24.16,1x,es24.16)',label,hit,jac,point%p(0,1)
end subroutine probe
end program check
'''


def reuse_module():
    source = (TEMPLATE / 'driver_mintFO.f').read_text()
    start = source.index('      module fo_kinematics_reuse')
    end = source.index('      end module fo_kinematics_reuse')
    return source[start:end] + '      end module fo_kinematics_reuse\n'


class TestFixedOrderKinematicsReuse(unittest.TestCase):

    def run_check(self, env_value=None):
        compiler = shutil.which('gfortran')
        if compiler is None:
            self.skipTest('gfortran is required')
        with tempfile.TemporaryDirectory() as tmp:
            work = Path(tmp)
            (work / 'stub.f').write_text(STUB)
            (work / 'reuse.f').write_text(reuse_module())
            (work / 'check.f90').write_text(PROGRAM)
            build = subprocess.run(
                [compiler, '-O0', '-fcheck=all', '-ffixed-line-length-132',
                 'stub.f', 'reuse.f', 'check.f90', '-o', 'check'],
                cwd=work, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            env = dict((k, v) for k, v in os.environ.items()
                       if k != 'MG7_FO_KINEMATICS_REUSE')
            if env_value is not None:
                env['MG7_FO_KINEMATICS_REUSE'] = env_value
            result = subprocess.run([str(work / 'check')], cwd=work, env=env,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0,
                             result.stdout + result.stderr)
            return result.stdout

    def test_entries_serve_only_their_exact_inputs(self):
        out = self.run_check()
        probes = {}
        for line in out.splitlines():
            fields = line.split()
            if len(fields) == 4 and fields[1] in ('T', 'F'):
                probes[fields[0]] = (fields[1] == 'T', float(fields[2]),
                                     float(fields[3]))
        # A hit returns the stored point and output Jacobian.
        self.assertEqual(probes['exact'], (True, 0.7, 1.5))
        self.assertEqual(probes['again'], (True, 0.7, 1.5))
        self.assertEqual(probes['lane2'], (True, 0.9, 2.5))
        # Any other input misses and leaves the Jacobian and point alone.
        for label in ('x_last_bit', 'config', 'fks', 'ndim', 'other_lane_x',
                      'no_lane', 'empty_lane', 'dropped'):
            hit, jac, energy = probes[label]
            self.assertFalse(hit, label)
            self.assertEqual(energy, 0.0, label)
            self.assertEqual(jac, 0.5, label)
        hit, jac, _ = probes['jac_last_bit']
        self.assertFalse(hit)
        self.assertNotEqual(jac, 0.5)
        self.assertNotIn('grow_failed', out)
        self.assertIn('grow_done', out)
        self.assertEqual(probes['interleaved_lane1'], (True, 1.1, 1.1))
        self.assertEqual(probes['interleaved_lane2'], (True, 2.2, 2.2))
        # Stored: 3 + 200 + 3. Reused: 3 probes, the 200 grown entries and
        # the 2 interleaved probes. Regenerated: the 9 missing probes.
        # Unused: (5, lane 1) of the first cohort and (10, lane 1) of the
        # last.
        self.assertIn('Fixed-order kinematics reuse: stored=206, '
                      'reused=205, regenerated=9, unused=2', out)

    def test_environment_switch(self):
        self.assertIn('enabled=T', self.run_check())
        self.assertIn('enabled=F', self.run_check('0'))
        self.assertIn('enabled=F', self.run_check('off'))
        self.assertIn('enabled=T', self.run_check('1'))

    def test_sigint_restores_channel_then_point(self):
        """On a hit, fo_real_kinematics reactivates the configuration and
        the channel before the point, as MC@NLO does after its histories."""
        source = (TEMPLATE / 'driver_mintFO.f').read_text()
        start = source.index('      subroutine fo_real_kinematics(')
        body = source[start:source.index('\n      end\n', start)]
        calls = [m.group(1).lower() for m in re.finditer(
            r'(?im)^\s+(?:if \(.*\) )?call (\w+)', body)]
        self.assertLess(calls.index('update_fks_dir_fo'),
                        calls.index('initialize_fks_phase_space'))
        self.assertLess(calls.index('initialize_fks_phase_space'),
                        calls.index('restore_fks_phase_space'))
        self.assertIn('fo_kin_store', calls)


if __name__ == '__main__':
    unittest.main()

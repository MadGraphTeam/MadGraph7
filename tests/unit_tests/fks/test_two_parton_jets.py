"""The jet cut on two partons against FastJet.

passcuts_jets (cuts.f) decides with a formula whether two partons give at
least one jet, and calls FastJet from three partons on.  The formula must
agree with the FJCORE library of the NLO outputs at every point.
"""

import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from madgraph import MG5DIR
from tests.unit_tests.fks.test_momentum_maps import fortran_routine

TEMPLATE = Path(MG5DIR) / 'Template/NLO'

DRIVER = r'''
program check
implicit none
include 'cuts_free.inc'
integer, parameter :: npoint=4000,nkind=9
double precision, parameter :: radii(4)=[.4d0,.7d0,1d0,3.5d0]
double precision, parameter :: algorithms(3)=[1d0,0d0,-1d0],etas(2)=[-1d0,1.5d0]
double precision :: p(0:3,2),q(0:4,5),pjet(0:3,2),radius
integer :: kind,ip,ir,ia,ie,njet,jet(2),wrong,used(2),found(0:1),seed(64),i,first
logical :: answer,near,far
logical, external :: two_partons_have_jet,passcuts_jets
seed=[(37*i,i=1,64)]
call random_seed(put=seed)
ptj=20d0
used=0
found=0
wrong=0
q=0d0
do kind=1,nkind
 do ip=1,npoint
  call point(kind,p)
  do ir=1,4
   do ie=1,2
    radius=radii(ir)
    etaj=etas(ie)
    jetradius=1d-9
    far=two_partons_have_jet(p)
    jetradius=1d9
    near=two_partons_have_jet(p)
    jetradius=radius
    answer=two_partons_have_jet(p)
    if (near.neqv.far) then
     i=merge(1,2,answer.eqv.near)
     used(i)=used(i)+1
    endif
    found(merge(1,0,answer))=found(merge(1,0,answer))+1
    do ia=1,3
     jetalgo=algorithms(ia)
     call amcatnlo_fastjetppgenkt_etamax(p,2,jetradius,ptj,etaj,jetalgo,pjet,njet,jet)
     q(0,1)=1d-3
     if (answer.neqv.(njet.ge.1).or.(passcuts_jets(q,p,2).neqv.answer)) then
      wrong=wrong+1
      if (wrong.le.5) write(*,'(a,2i4,3f6.2,l2,i3,8es24.16)') 'WRONG',kind,ir,etaj,jetalgo,jetradius,answer,njet,p
     endif
    enddo
   enddo
  enddo
 enddo
enddo
write(*,*) 'RESULT',wrong,used,found
contains
 double precision function flat(a,b)
  double precision, intent(in) :: a,b
  call random_number(flat)
  flat=a+(b-a)*flat
 end function
 function parton(ptlow,pthigh,mass) result(v)
  double precision, intent(in) :: ptlow,pthigh,mass
  double precision :: v(0:3),pt,y,angle
  pt=ptlow*(pthigh/ptlow)**flat(0d0,1d0)
  y=flat(-3d0,3d0)
  angle=flat(0d0,6.283185307179586d0)
  v(1)=pt*cos(angle)
  v(2)=pt*sin(angle)
  v(3)=sqrt(pt**2+mass**2)*sinh(y)
  v(0)=sqrt(v(1)**2+v(2)**2+v(3)**2+mass**2)
 end function
 subroutine point(kind,p)
  integer, intent(in) :: kind
  double precision, intent(out) :: p(0:3,2)
  double precision :: x,axis(3)
  p(:,1)=parton(5d0,80d0,0d0)
  p(:,2)=parton(5d0,80d0,0d0)
  select case(kind)
  case(2)   ! close to each other, both near the cut
   p(:,1)=parton(8d0,25d0,0d0)
   do i=1,3
    p(i,2)=p(i,1)*flat(.6d0,1.4d0)
   enddo
   p(0,2)=sqrt(sum(p(1:3,2)**2))
  case(3)   ! exactly collinear
   p(:,2)=flat(0d0,3d0)*p(:,1)
  case(4)
   p(:,2)=0d0
  case(5)
   p(:,1)=0d0
  case(6)   ! along the beam
   p(1:2,2)=0d0
   p(3,2)=flat(-300d0,300d0)
   p(0,2)=abs(p(3,2))
  case(7)   ! massive partons
   p(:,1)=parton(5d0,80d0,4.7d0)
   p(:,2)=parton(5d0,80d0,4.7d0)
  case(8)   ! one soft parton
   p(:,2)=1d-9*p(:,2)
  case(9)   ! back to back
   axis=p(1:3,1)
   x=flat(.5d0,1.5d0)
   p(1:2,2)=-axis(1:2)
   p(3,2)=x*axis(3)
   p(0,2)=sqrt(sum(p(1:3,2)**2))
  end select
 end subroutine
end program
'''


@unittest.skipUnless(shutil.which('gfortran') and shutil.which('g++'),
                     'gfortran and g++ are required')
class TestTwoPartonJets(unittest.TestCase):

    def test_formula_agrees_with_fastjet(self):
        cuts = TEMPLATE / 'SubProcesses/cuts.f'
        with tempfile.TemporaryDirectory(prefix='mg-two-jets-') as name:
            path = Path(name)
            (path / 'nexternal.inc').write_text(
                '      integer nexternal,nincoming\n      parameter (nexternal=5,nincoming=2)\n')
            shutil.copy(TEMPLATE / 'Source/cuts.inc', path)
            (path / 'cuts_free.inc').write_text(
                re.sub('(?m)^[cC]', '!', (TEMPLATE / 'Source/cuts.inc').read_text()).replace('\n     &', ' &\n'))
            (path / 'cuts.f').write_text(''.join(fortran_routine(cuts, routine) for routine in
                                                 ('passcuts_jets', 'two_partons_have_jet')))
            (path / 'unused.f').write_text(
                '      subroutine amcatnlo_fastjetppgenkt_etamax_timed()\n'
                "      error stop 'FastJet was called for two partons'\n      end\n")
            (path / 'driver.f90').write_text(DRIVER)
            for source in ('fjcore.cc', 'fjcore.hh', 'fastjetfortran_madfks_core.cc'):
                shutil.copy(TEMPLATE / 'Source/FJCORE' / source, path)
            fortran = ['gfortran', '-O', '-ffixed-line-length-132', '-ffree-line-length-none']
            jobs = [subprocess.Popen(command, cwd=path, stdout=subprocess.PIPE,
                                     stderr=subprocess.STDOUT, text=True)
                    for command in (['g++', '-std=c++11', '-O1', '-w', '-c', 'fjcore.cc'],
                                    ['g++', '-std=c++11', '-O1', '-w', '-c', 'fastjetfortran_madfks_core.cc'],
                                    fortran + ['-c', 'cuts.f', 'unused.f', 'driver.f90'])]
            for job in jobs:
                output = job.communicate(timeout=300)[0]
                self.assertEqual(job.returncode, 0, output)
            result = subprocess.run(
                ['gfortran', '-o', 'check', 'driver.o', 'cuts.o', 'unused.o', 'fjcore.o',
                 'fastjetfortran_madfks_core.o', '-lc++' if sys.platform == 'darwin' else '-lstdc++'],
                cwd=path, capture_output=True, text=True, timeout=120)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = subprocess.run(['./check'], cwd=path, capture_output=True, text=True, timeout=300)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        numbers = [int(word) for word in result.stdout.split('RESULT')[1].split()]
        self.assertEqual(numbers[0], 0, result.stdout)
        # Merged and separate partons differ at some points, with either outcome,
        # and the points do not all pass or all fail.
        for number in numbers[1:]:
            self.assertGreater(number, 500, result.stdout)


if __name__ == '__main__':
    unittest.main()

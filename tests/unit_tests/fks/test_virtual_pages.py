################################################################################
#
# Copyright (c) 2026 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this
# distribution.
#
################################################################################
"""The virtuals of an MC@NLO cohort are chosen in full SIMD pages
(mint_module, choose_virtual_lanes; dev/notes/nlo_virtual_full_lanes.md),
each draw with the probability of the virtual trick."""

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.unit_tests.fks.mint_fixture import mint_runtime_modules
from tests.unit_tests.fks.test_mint_channels import SUPPORT

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / 'Template/NLO/SubProcesses'

CHECK = """
program check
  use mint_module, only: virtual_page_count,choose_virtual_lanes,draw_virtual_uniforms, &
       virtual_uniform,virtual_page_lanes,virtual_fraction,virtual_lane
  implicit none
  character(20) :: mode
  call random_seed(put=[(12345+i*i,i=1,64)])
  call get_command_argument(1,mode)
  select case(mode)
  case('count')
     call counts()
  case('total')
     call total()
  case('choose')
     call choose()
  case('alone')
     call alone()
  end select
contains
  ! Over every carry in [0,1) the mean count is n*f and the carry stays
  ! uniform: a grid of carries is mapped on itself, shifted
  subroutine counts()
    integer,parameter :: ncarry=20000
    integer,parameter :: ns(7)=[1,5,8,13,16,21,64],widths(3)=[2,4,8]
    double precision,parameter :: fs(6)=[0.005d0,0.12d0,0.37d0,0.5d0,0.93d0,1d0]
    integer :: a,b,c,j,m,low,high,bins(20)
    integer(8) :: total
    double precision :: carry,mean
    do a=1,size(ns)
     do b=1,size(fs)
      do c=1,size(widths)
       total=0
       bins=0
       mean=ns(a)*fs(b)
       low=widths(c)*int(mean/widths(c))
       high=min(ns(a),low+widths(c))
       do j=1,ncarry
          carry=(j-0.5d0)/ncarry
          m=virtual_page_count(ns(a),fs(b),widths(c),carry)
          if (m/=low.and.m/=high) error stop 'Not a full page'
          if (carry<0d0.or.carry>=1d0) error stop 'Carry out of range'
          bins(int(20*carry)+1)=bins(int(20*carry)+1)+1
          total=total+m
       enddo
       if (abs(dble(total)/ncarry-mean)>2d0*widths(c)/ncarry) error stop 'Biased count'
       if (any(abs(bins-ncarry/20)>1)) error stop 'The carry is not uniform any more'
      enddo
     enddo
    enddo
  end subroutine

  ! The number of virtuals follows the number of draws, within a page
  subroutine total()
    integer :: k,n,m
    double precision :: carry,asked,r
    call random_number(carry)
    asked=0d0
    m=0
    do k=1,5000
       call random_number(r)
       n=8+int(9*r)
       asked=asked+0.043d0*n
       m=m+virtual_page_count(n,0.043d0,8,carry)
       if (abs(m-asked)>8d0) error stop 'The rounding accumulates'
       if (mod(m,8)/=0) error stop 'Not full pages'
    enddo
  end subroutine

  ! Each draw of the list is chosen with the probability f, here for a
  ! channel whose draws are not neighbours; the other draws are untouched
  subroutine choose()
    integer,parameter :: cohorts=60000,width=8
    integer,parameter :: lanes(11)=[1,2,4,5,7,8,9,11,14,15,16]
    double precision,parameter :: fs(3)=[0.06d0,0.4d0,1d0]
    integer :: hits(16),k,b,lane,m,n
    double precision :: before(16),x,sigma
    virtual_page_lanes=width
    do b=1,size(fs)
     virtual_fraction(1)=fs(b)
     do n=5,11,6
       hits=0
       do k=1,cohorts
          do lane=1,16
             call draw_virtual_uniforms(lane,1)
             virtual_lane=lane
             before(lane)=virtual_uniform(1)
          enddo
          call choose_virtual_lanes(lanes(:n),1)
          m=0
          do lane=1,16
             virtual_lane=lane
             x=virtual_uniform(1)
             if (any(lanes(:n)==lane)) then
                if (x<=fs(b)) then
                   m=m+1
                   hits(lane)=hits(lane)+1
                endif
             elseif (x/=before(lane)) then
                error stop 'Changed a draw that is no candidate'
             endif
          enddo
          if (mod(m,width)/=0.and.m/=n) error stop 'Not a full page'
       enddo
       sigma=sqrt(cohorts*fs(b)*(1d0-fs(b)))
       if (any(abs(hits(lanes(:n))-cohorts*fs(b))>5d0*sigma)) then
          print *,n,fs(b),hits(lanes(:n))-cohorts*fs(b),sigma
          error stop 'Wrong probability of a draw'
       endif
     enddo
    enddo
  end subroutine

  ! A scalar library: every draw keeps its decision, no number is drawn
  subroutine alone()
    integer :: lane
    double precision :: before(4),next,again
    integer :: seed(64)
    do lane=1,4
       call draw_virtual_uniforms(lane,1)
       virtual_lane=lane
       before(lane)=virtual_uniform(1)
    enddo
    virtual_fraction(1)=0.3d0
    call random_seed(get=seed)
    call random_number(next)
    call random_seed(put=seed)
    call choose_virtual_lanes([1,2,3,4],1)
    call random_number(again)
    if (again/=next) error stop 'Used a random number'
    do lane=1,4
       virtual_lane=lane
       if (virtual_uniform(1)/=before(lane)) error stop 'Changed a decision'
    enddo
  end subroutine
end program
"""


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestVirtualPages(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix='mg7-virtual-pages-')
        work = Path(cls.directory.name)
        (work / 'support.f90').write_text(SUPPORT)
        (work / 'check.f90').write_text(CHECK.replace('  character(20) :: mode\n',
                                                      '  character(20) :: mode\n  integer :: i\n', 1))
        result = subprocess.run(
            ['gfortran', '-O1', '-g', '-fcheck=all', '-ffree-line-length-none', '-o', 'check',
             'support.f90', str(TEMPLATE / 'virtual_surrogate.f90'), *mint_runtime_modules(work),
             str(TEMPLATE / 'mint_module.f90'), 'check.f90'], cwd=work, capture_output=True, text=True)
        if result.returncode:
            cls.directory.cleanup()
            raise AssertionError(result.stdout + result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_case(self, case):
        result = subprocess.run([str(Path(self.directory.name) / 'check'), case],
                                cwd=self.directory.name, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def test_the_count_is_a_number_of_full_pages_with_the_right_mean(self):
        self.run_case('count')

    def test_the_rounding_is_carried_to_the_next_cohort(self):
        self.run_case('total')

    def test_every_candidate_is_chosen_with_the_virtual_fraction(self):
        self.run_case('choose')

    def test_a_scalar_library_leaves_the_decisions_of_the_draws(self):
        self.run_case('alone')


class TestPageOfTheBackends(unittest.TestCase):

    def test_every_simd_backend_has_its_page(self):
        """mmv_lanes knows every CPU backend a MadMatrix library can have."""
        makefile = (ROOT / 'madgraph/iolibs/template_files/madmatrix/madmatrix.mk').read_text()
        backends = re.search(r'SUPPORTED_CPU_BACKENDS = (.*)', makefile).group(1).split()
        source = (ROOT / 'Template/NLO/Source/BornSupport/mc_virtual_madmatrix.f90').read_text()
        body = source[source.index('integer function mmv_lanes()'):source.index('end function mmv_lanes')]
        lanes = {name: int(number)
                 for names, number in re.findall(r'case \((.*?)\)\s+mmv_lanes = (\d+)', body)
                 for name in re.findall(r"'(\w+)'", names)}
        self.assertEqual(sorted(backends), sorted(['scalar', *lanes]))
        self.assertEqual(lanes, {'simd_128': 2, 'simd_256': 4, 'avx512y': 4, 'simd_512': 8})


if __name__ == '__main__':
    unittest.main()

"""Fixed-order histograms with calls of zero weight before the first weight."""
import pathlib
import shutil
import subprocess
import tempfile
import unittest

SUB = pathlib.Path(__file__).resolve().parents[3] / 'Template/NLO/SubProcesses'


@unittest.skipUnless(shutil.which('gfortran'), 'gfortran is required')
class TestBooking(unittest.TestCase):
    def test_leading_empty_draws_survive(self):
        driver = (SUB / 'driver_mintFO.f').read_text()
        start = driver.index('c A grouped real contribution')
        booking = driver[start:driver.index('         call mint(sigint)', start)]
        src = (SUB / 'fks_singular.f').read_text()
        start = src.index('      subroutine initialize_weight_analysis')
        weight = src[start:src.index('\n      end\n', start) + 11]
        with tempfile.TemporaryDirectory() as d:
            root = pathlib.Path(d)
            (root / 'nexternal.inc').touch()
            (root / 'pineappl_common.inc').write_text(
                '      integer appl_amp_split_size,appl_qcdpower(1),appl_qedpower(1)\n'
                '      common /orders_for_test/ appl_amp_split_size,\n'
                '     $     appl_qcdpower,appl_qedpower\n')
            (root / 'test.f').write_text(HEADER + booking + BODY + weight)
            subprocess.run(['gfortran', '-ffixed-line-length-none', '-fcheck=all',
                            'test.f', '-o', 'probe'], cwd=d, check=True)
            for mode in ('plain', 'pineappl'):
                subprocess.run(['./probe', mode], cwd=d, check=True)


HEADER = """
      module mint_module
      logical fixed_order
      end module
      module extra_weights
      integer, parameter :: amp_split_size=1,nsplitorders=2
      integer, parameter :: qcd_pos=1,qed_pos=2
      end module
      program test
      use extra_weights
      use mint_module
      implicit none
      include 'pineappl_common.inc'
      integer count,bookings,j,orders(nsplitorders)
      common /events/ count,bookings
      logical pineappl
      common /for_pineappl/ pineappl
      character*12 arg
      call get_command_argument(1,arg)
      pineappl=arg.eq.'pineappl'
      fixed_order=.true.
      bookings=0
"""

BODY = """
      if(bookings.ne.1) error stop 1
      count=count+2
      call initialize_weight_analysis
      count=count+1
      call initialize_weight_analysis
      if(count.ne.3.or.bookings.ne.1) error stop 2
c A MINT restart explicitly resets everything.
      call initplot
      if(count.ne.0.or.bookings.ne.2) error stop 3
      end
      subroutine initplot
      implicit none
      include 'pineappl_common.inc'
      integer count,bookings
      common /events/ count,bookings
      logical pineappl
      common /for_pineappl/ pineappl
      if(pineappl)then
         if(appl_amp_split_size.ne.1)error stop 4
         if(appl_qcdpower(1).ne.3)error stop 5
         if(appl_qedpower(1).ne.2)error stop 6
      endif
      count=0
      bookings=bookings+1
      end
      subroutine amp_split_pos_to_orders(j,o)
      integer j,o(2)
      o(1)=j+2
      o(2)=j+1
      end
      double precision function ran2()
      error stop 7
      end
"""

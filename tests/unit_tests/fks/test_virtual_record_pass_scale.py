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
"""The record pass of the fixed-order virtual prefetch (driver_mintFO.f) calls
the virtual of each request after the prefetch passes of all the lanes of the
cohort. Each call must see the state of its own lane: g, the Ellis-Sexton
scale, and what the model's UPDATE_AS_PARAM sets from MODEL_SCALE (a running
model's GOTHER and the extra scale of running.py). Without the model's state,
every request of a running model with a dynamic extra scale was recorded at
the last lane's extra scale, and the virtual took none of them."""

import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.unit_tests.fks.test_momentum_maps import TEMPLATE, fortran_routine

INCLUDES = {
    'nexternal.inc': '      integer nexternal,nincoming\n'
                     '      parameter (nexternal=5,nincoming=2)\n',
    'coupl.inc': '      double precision g\n      common /strong/ g\n',
    'genps.inc': '      integer ngraphs\n      parameter (ngraphs=1)\n',
    'born_nhel.inc': '      integer max_bhel\n      parameter (max_bhel=1)\n',
    'orders.inc': '      integer amp_split_size,nsplitorders\n'
                  '      parameter (amp_split_size=1,nsplitorders=1)\n',
    'timing_variables.inc': '      logical timing_sampled\n'
                            '      parameter (timing_sampled=.false.)\n'
                            '      integer timing_virtual\n'
                            '      parameter (timing_virtual=1)\n',
}

MINT = '''      module mint_module
      implicit none
      integer fo_cohort_lane,virtual_lane,virtual_class
      logical virtual_record_pass
      end module mint_module
'''

# Three lanes at three scales, then the integrand of the last lane leaves
# another state before the record pass. The model's UPDATE_AS_PARAM sets the
# extra scale from MODEL_SCALE, as running.py's does (mue_over_ref 2).
CHECK = '''      program check
      use mint_module, only: fo_cohort_lane
      implicit none
      include 'nexternal.inc'
      include 'coupl.inc'
      double precision model_scale
      common /model_scale/ model_scale
      double precision qes2
      common /coupl_es/ qes2
      double precision p(0:3,nexternal-1)
      integer lane
      do lane=1,3
         fo_cohort_lane=lane
         g=1d0+lane
         model_scale=100d0*lane
         qes2=(50d0*lane)**2
         call update_as_param()
         p=lane
         call fo_virtual_request(1,1,p)
      enddo
      g=9d0
      model_scale=999d0
      qes2=7d0
      call update_as_param()
      call fo_virtual_prefetch_dispatch()
      end

      subroutine update_as_param()
      implicit none
      double precision model_scale
      common /model_scale/ model_scale
      double precision mdl_muprime
      common /extra_scale/ mdl_muprime
      mdl_muprime=2d0*model_scale
      end

      subroutine binothlha_amp_frame(p,born_wgt,virt_wgt,
     $     ret_amp_split,ret_saveamp,finite,ret_amp_split_cnt)
      use mint_module, only: virtual_lane,virtual_record_pass
      implicit none
      include 'coupl.inc'
      double precision p(0:3,*),born_wgt,virt_wgt,ret_amp_split(*),
     $     finite(*)
      double complex ret_saveamp(*),ret_amp_split_cnt(*)
      double precision qes2
      common /coupl_es/ qes2
      double precision mdl_muprime
      common /extra_scale/ mdl_muprime
      write(*,'(i2,l2,4f10.3)') virtual_lane,virtual_record_pass,
     $     p(0,1),g,sqrt(qes2),mdl_muprime
      end

      subroutine update_fks_dir_FO(nFKS)
      integer nFKS
      end

      subroutine timing_enter(i)
      integer i
      end

      subroutine timing_leave(i)
      integer i
      end
'''


def fortran_module(path, name):
    """The fixed-form module name of path."""
    source = path.read_text()
    match = re.search(r'^      module %s\b.*?^      end module %s\b[^\n]*\n' % (name, name),
                      source, re.MULTILINE | re.IGNORECASE | re.DOTALL)
    if match is None:
        raise ValueError('Missing Fortran module: ' + name)
    return match.group(0)


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class VirtualRecordPassScaleTest(unittest.TestCase):

    def test_each_request_is_recorded_at_its_own_scale(self):
        driver = TEMPLATE / 'driver_mintFO.f'
        with tempfile.TemporaryDirectory(prefix='mg7_virtual_record_scale_') as tmp:
            work = Path(tmp)
            for name, text in INCLUDES.items():
                (work / name).write_text(text)
            (work / 'check.f').write_text(
                MINT + fortran_module(driver, 'fo_virtual_prefetch') +
                fortran_routine(driver, 'fo_virtual_request') +
                fortran_routine(driver, 'fo_virtual_prefetch_dispatch') + CHECK)
            executable = work / 'check'
            compiled = subprocess.run(
                [shutil.which('gfortran'), '-ffixed-line-length-132', '-I', str(work),
                 '-J', str(work), str(work / 'check.f'), '-o', str(executable)],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            result = subprocess.run([str(executable)], capture_output=True, text=True,
                                    timeout=30)
            self.assertEqual(result.returncode, 0, result.stderr)
        calls = [line.split() for line in result.stdout.splitlines()]
        # lane, record pass, momentum, g, Ellis-Sexton scale, extra scale
        self.assertEqual(calls, [
            [str(lane), 'T', '%.3f' % lane, '%.3f' % (1 + lane), '%.3f' % (50 * lane),
             '%.3f' % (200 * lane)] for lane in (1, 2, 3)])


if __name__ == '__main__':
    unittest.main()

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
"""The virtual prefetch (driver_mintFO.f, driver_mintMC.f) runs its record
pass only where the virtual records its request instead of evaluating it:
not with BinothLHA_user.f ([real=QCD]) or BinothLHA_OLP.f, which would
evaluate theirs twice."""

import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from tests.unit_tests.fks.test_momentum_maps import TEMPLATE, fortran_routine

DRIVER = '''      program check
      implicit none
      logical fo_virtual_prefetch_on,native_virtual_prefetch_on
      external fo_virtual_prefetch_on,native_virtual_prefetch_on
      write(*,'(a,l1,a,l1)') 'FO ',fo_virtual_prefetch_on(),
     $     ' MC ',native_virtual_prefetch_on()
      end

      integer function mg7_fo_real_prefetch_mode()
      mg7_fo_real_prefetch_mode=2
      end
'''


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class VirtualPrefetchableTest(unittest.TestCase):

    def switches(self, binoth):
        """The two switches of the prefetch, linked with the
        virtual_prefetchable of the BinothLHA variant binoth, outside the
        environment variables that turn them off."""
        with tempfile.TemporaryDirectory(prefix='mg7_virtual_prefetchable_') as tmp:
            work = Path(tmp)
            (work / 'driver.f').write_text(DRIVER)
            (work / 'switches.f').write_text(
                fortran_routine(TEMPLATE / 'driver_mintFO.f', 'fo_virtual_prefetch_on') +
                fortran_routine(TEMPLATE / 'driver_mintMC.f', 'native_virtual_prefetch_on') +
                fortran_routine(TEMPLATE / binoth, 'virtual_prefetchable'))
            executable = work / 'check'
            compiled = subprocess.run(
                [shutil.which('gfortran'), '-ffixed-line-length-132',
                 str(work / 'driver.f'), str(work / 'switches.f'), '-o', str(executable)],
                capture_output=True, text=True, timeout=120)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            env = {key: value for key, value in os.environ.items()
                   if key not in ('MG7_FO_VIRTUAL_PREFETCH', 'MG7_MC_VIRTUAL_PREFETCH')}
            result = subprocess.run([str(executable)], capture_output=True, text=True,
                                    timeout=30, env=env)
            self.assertEqual(result.returncode, 0, result.stderr)
            return result.stdout.split()

    def test_on_with_the_cpp_virtual(self):
        self.assertEqual(self.switches('BinothLHA.f'), ['FO', 'T', 'MC', 'T'])

    def test_off_with_a_user_or_olp_virtual(self):
        for binoth in ('BinothLHA_user.f', 'BinothLHA_OLP.f'):
            with self.subTest(binoth=binoth):
                self.assertEqual(self.switches(binoth), ['FO', 'F', 'MC', 'F'])


if __name__ == '__main__':
    unittest.main()

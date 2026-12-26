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
"""The param_card reader of MadMatrix outputs (template_files/madmatrix/read_slha.cc)."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / 'madgraph' / 'iolibs' / 'template_files' / 'madmatrix'

CARD = '''BLOCK MASS #
      5 4.700000e+00 # mb
     23 9.118800e+01 # mz
DECAY  23 2.441404e+00 # wz
'''

DRIVER = r'''
#include "read_slha.h"
#include <cmath>
#include <cstdio>
int main( int, char** argv )
{
  SLHAReader card( argv[1], false );
  const double nan = std::nan( "" );
  // an entry of the card
  if( card.get_block_entry( "mass", 23, nan ) != 91.188 ) return 1;
  // an entry missing from a block of the card: its default, not 0
  if( !std::isnan( card.get_block_entry( "mass", 6, nan ) ) ) return 2;
  if( card.get_block_entry( "mass", 6, 173. ) != 173. ) return 3;
  // a block missing from the card
  if( !std::isnan( card.get_block_entry( "yukawa", 6, nan ) ) ) return 4;
  std::puts( "OK" );
  return 0;
}
'''


@unittest.skipUnless(shutil.which('g++'), 'requires a C++ compiler')
class MadMatrixReadSLHATest(unittest.TestCase):

    def test_missing_entry_of_a_block_gives_the_default(self):
        """The virtual (LoopUmami.h) asks for the masses and widths with a
        NaN default and refuses a card without them; the parameter readers
        pass the model's value. Both need the default back when the block
        is in the card but the entry is not (it gave 0)."""
        with tempfile.TemporaryDirectory(prefix='mg7_read_slha_') as tmp:
            work = Path(tmp)
            (work / 'param_card.dat').write_text(CARD)
            (work / 'driver.cc').write_text(DRIVER)
            executable = work / 'driver'
            command = ['g++', '-std=c++17', '-O0', '-I', str(TEMPLATE),
                       str(work / 'driver.cc'), str(TEMPLATE / 'read_slha.cc'),
                       '-o', str(executable)]
            compiled = subprocess.run(command, capture_output=True, text=True, timeout=120)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            result = subprocess.run([str(executable), str(work / 'param_card.dat')],
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('OK', result.stdout)


if __name__ == '__main__':
    unittest.main()

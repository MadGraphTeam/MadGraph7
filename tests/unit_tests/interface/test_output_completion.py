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
"""Tab completion of the output command, as readline asks for it."""

import os
import shutil
import tempfile
import unittest
from unittest import mock

import madgraph.interface.master_interface as master_interface

pjoin = os.path.join

# the default delimiters of readline: '-', '=' and '/' cut a word
DELIMS = ' \t\n`~!@#$%^&*()-=+[{]}\\|;:\'",<>/?'


class TestOutputCompletion(unittest.TestCase):

    def setUp(self):
        self.path = os.path.realpath(tempfile.mkdtemp(prefix='output_completion_'))
        self.addCleanup(shutil.rmtree, self.path)
        os.makedirs(pjoin(self.path, 'DIRA', 'sub'))
        self.addCleanup(os.chdir, os.getcwd())
        os.chdir(self.path)
        self.cmd = master_interface.MasterCmd()

    def complete(self, line):
        """The lines proposed for a <TAB> at the end of line."""

        begidx = len(line)
        while begidx and line[begidx - 1] not in DELIMS:
            begidx -= 1
        readline = mock.Mock()
        readline.get_line_buffer.return_value = line
        readline.get_begidx.return_value = begidx
        readline.get_endidx.return_value = len(line)
        out = []
        with mock.patch.dict('sys.modules', readline=readline):
            while True:
                word = self.cmd.complete(line[begidx:], len(out))
                if word is None:
                    return out
                out.append(line[:begidx] + word)

    def check(self, line, present=(), absent=()):
        out = [found[len(line):].strip() for found in self.complete(line)]
        for word in present:
            self.assertIn(word, out, line)
        for word in absent:
            self.assertNotIn(word, out, line)

    def test_nlo_standalone_fortran(self):
        """After an NLO generation, the format, --fks and --limits (only valid
        with it) are proposed, and a directory until there is one."""

        self.cmd.change_principal_cmd('aMC@NLO')
        for line, out in [
                ('output stand', ['output standalone_fortran ']),
                ('output D', ['output DIRA/']),
                ('output standalone_fortran --', ['output standalone_fortran --fks ']),
                ('output standalone_fortran --fks --l',
                 ['output standalone_fortran --fks --limits ']),
                ('output standalone_fortran --fks D',
                 ['output standalone_fortran --fks DIRA/']),
                ('output standalone_fortran DIRA/ --',
                 ['output standalone_fortran DIRA/ --fks ']),
                ('output standalone_fortran DIRA/s',
                 ['output standalone_fortran DIRA/sub/']),
                # --fks is an option of standalone_fortran
                ('output DIRA --', [])]:
            self.assertEqual(self.complete(line), out, line)
        self.check('output standalone_fortran ', ['--fks', 'DIRA/', 'auto', '-f'],
                   ['--limits', 'standalone_fortran'])
        self.check('output standalone_fortran --fks DIRA ', ['--limits', '-f'],
                   ['--fks', 'DIRA/', 'auto'])

    def test_lo_standalone_fortran(self):
        """The options are still proposed after a first one, and after the
        directory as it is completed (with its '/')."""

        self.assertIn('output standalone_fortran ', self.complete('output stand'))
        for begin in ['', 'DIRA ', 'DIRA/ ', 'DIRA --prefix=int ', 'DIRA -f ']:
            line = 'output standalone_fortran ' + begin
            self.assertEqual(self.complete(line + '--de'), [line + '--density='])
            self.assertEqual(self.complete(line + '-noc'), [line + '-noclean '])
            self.check(line, ['-f', '--prefix=int', '--density='], ['f', 'sub/'])
        self.assertEqual(self.complete('output standalone_fortran DIRA/s'),
                         ['output standalone_fortran DIRA/sub/'])


if __name__ == '__main__':
    unittest.main()

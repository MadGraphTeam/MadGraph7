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
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""The main programs of fixed-order runs and of event generation and the output
of events compile in the output directory of a process. Nothing is integrated."""

import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import madgraph.interface.master_interface as interface


@unittest.skipUnless(shutil.which('gfortran') and shutil.which('make'),
                     'requires gfortran and make')
class TestCompileDrivers(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        directory = tempfile.TemporaryDirectory(prefix='mg7_drivers_')
        cls.addClassCleanup(directory.cleanup)
        process = Path(directory.name) / 'PROC'
        command = interface.MasterCmd()
        command.no_notification()
        for line in ('set automatic_html_opening False --no_save',
                     'import model loop_sm-no_b_mass', 'generate u d~ > w+ [real=QCD]',
                     'output %s -nojpeg' % process):
            command.exec_cmd(line, precmd=True, printcmd=False)
        # The analysis is chosen at run time. The drivers do not depend on it.
        (process / 'SubProcesses/analyse_opts').touch()
        source = process / 'Source'
        cls.folder = next((process / 'SubProcesses').glob('P0*'))
        cls.make(source, 'extra_weights.o')
        shutil.copy(source / 'extra_weights.mod', process / 'lib')
        cls.make(source / 'BornSupport')

    @staticmethod
    def make(folder, *targets):
        result = subprocess.run(['make', *targets], cwd=folder, text=True,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        if result.returncode:
            raise AssertionError('make %s failed:\n%s' % (' '.join(targets), result.stdout[-3000:]))

    def test_event_file(self):
        for module in self.folder.glob('*.mod'):
            module.unlink()
        for file in self.folder.glob('*.o'):
            file.unlink()
        self.make(self.folder, 'write_event.o')

    def test_fixed_order(self):
        self.make(self.folder, 'driver_mintFO.o')

    def test_event_generation(self):
        self.make(self.folder, 'driver_mintMC.o')


if __name__ == '__main__':
    unittest.main()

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
"""The matrix elements of an NLO output: MadMatrix (mg7) by default, generated
Fortran with 'output mcatnlo_fortran', and generated Fortran, with a warning,
for a process that MadMatrix cannot evaluate, unless --me_exporter=mg7 asks for
MadMatrix (amcatnlo_interface.do_output)."""

import copy
import filecmp
import os
import shutil
import tempfile
import unittest
from unittest import mock

import madgraph.core.base_objects as base_objects
import madgraph.core.helas_objects as helas_objects
import madgraph.interface.master_interface as master_interface
from madgraph import InvalidCmd, MadMatrixRefusal
from madmatrix import output as madmatrix_output

pjoin = os.path.join
NLOExporter = madmatrix_output.ProcessExporterMadMatrixNLOReal


class NLOOutputTestCase(unittest.TestCase):
    """An interface and a directory for its outputs"""

    def setUp(self):
        self.tmpdir = os.path.realpath(tempfile.mkdtemp('', 'TMPNLOExporter', None))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)

    def interface(self, process, low_mem=False):
        # the names of the flavour couplings (FLV_<nb>) as in a new session
        base_objects.FLV_Coupling.nb = 0
        interface = master_interface.MasterCmd()
        interface.no_notification()
        self.addCleanup(self.run_cmd, interface,
                        'set low_mem_multicore_nlo_generation False --no_save')
        for line in ['set automatic_html_opening False --no_save',
                     'set low_mem_multicore_nlo_generation %s --no_save' % low_mem,
                     'import model sm', 'generate ' + process]:
            self.run_cmd(interface, line)
        return interface

    @staticmethod
    def run_cmd(interface, line):
        interface.exec_cmd(line, errorhandling=False, printcmd=False,
                           precmd=True, postcmd=True)

    def path(self, name):
        return pjoin(self.tmpdir, name)

    def exporter(self, name):
        """Who evaluates the matrix elements of an output"""
        subprocesses = pjoin(self.path(name), 'SubProcesses')
        libraries = any(directory.startswith('PMM_')
                        for directory in os.listdir(subprocesses))
        with open(pjoin(subprocesses, 'proc_characteristics')) as stream:
            recorded = 'mg7' if 'me_exporter = mg7' in stream.read() else 'fortran'
        self.assertEqual(libraries, recorded == 'mg7')
        return recorded

    def assertSameOutput(self, first, second):
        """The two directories have the same files, but for what tells when
        and from which commands they were made."""
        def files(name):
            root = self.path(name)
            return sorted(os.path.relpath(pjoin(directory, filename), root)
                          for directory, _, filenames in os.walk(root)
                          for filename in filenames)
        self.assertEqual(files(first), files(second))
        different = filecmp.cmpfiles(self.path(first), self.path(second),
                                     files(first), shallow=False)[1]
        self.assertEqual([name for name in different if os.path.basename(name)
                          not in ('proc_card_mg5.dat', 'index.html',
                                  'amcatnlo.tar.gz')], [])


class TestNLOOutputFormats(NLOOutputTestCase):
    """What the words of an output command select"""

    def setUp(self):
        super().setUp()
        self.cmd = self.interface('u u~ > e+ e- [real=QCD]')

    def madmatrix(self, line):
        """Whether 'output line' writes MadMatrix matrix elements, and the
        format and directory it writes"""
        with mock.patch.object(type(self.cmd), 'write_output', create=True) as write:
            self.run_cmd(self.cmd, 'output %s' % line)
        (_, madmatrix), _ = write.call_args
        path, export_format = self.cmd._done_export
        return madmatrix, export_format, os.path.basename(path)

    def test_formats(self):
        for options, expected in [
                ('%s', (True, 'NLO')),
                ('%s --me_exporter=mg7', (True, 'NLO')),
                ('%s --me_exporter=fortran', (False, 'NLO')),
                ('mcatnlo_fortran %s', (False, 'NLO')),
                ('mcatnlo_fortran %s --me_exporter=fortran', (False, 'NLO')),
                # those of the reweighting and of the counterterm tests
                ('ewsudakovsa %s', (False, 'ewsudsa')),
                ('ewsudakovsa %s --me_exporter=mg7', (True, 'ewsudsa')),
                ('standalone_fortran %s --fks', (False, 'NLO_SA')),
                ('standalone_fortran %s --fks --me_exporter=mg7', (True, 'NLO_SA'))]:
            with self.subTest(options=options):
                self.assertEqual(self.madmatrix(options % self.path('OUT')),
                                 expected + ('OUT',))

    def test_refused_lines(self):
        for line, message in [
                ('mcatnlo_fortran OUT --me_exporter=mg7', 'does not take --me_exporter=mg7'),
                ('mcatnlo_fortran OUT --fks', 'standalone_fortran --fks'),
                ('OUT --me_exporter=auto', '--me_exporter=mg7.*--me_exporter=fortran'),
                ('OUT --me_exporter=mg7 --me_exporter=fortran', 'Only one'),
                ('mg7 OUT', 'output mcatnlo_fortran DIR_NAME'),
                ('madevent OUT', 'output mcatnlo_fortran DIR_NAME')]:
            with self.subTest(line=line):
                self.assertRaisesRegex(InvalidCmd, message, self.madmatrix, line)

    def test_not_an_nlo_process(self):
        """'output mcatnlo_fortran DIR' of an LO process or of a virtual one
        (MadLoop) wrote into a directory called mcatnlo_fortran"""
        for process in ('u u~ > e+ e-', 'u u~ > e+ e- [virt=QCD]'):
            with self.subTest(process=process):
                self.assertRaisesRegex(
                    InvalidCmd, 'only for NLO processes', self.run_cmd,
                    self.interface(process),
                    'output mcatnlo_fortran %s' % self.path('OUT'))

    def test_completion(self):
        def complete(line):
            return self.cmd.complete_output('', line, len(line), len(line))
        self.assertIn('mcatnlo_fortran', complete('output '))
        self.assertNotIn('mcatnlo_fortran', complete('output mcatnlo_fortran '))
        self.assertIn('auto', complete('output mcatnlo_fortran '))
        self.assertNotIn('--fks', complete('output mcatnlo_fortran '))


class TestNLOOutputRefusal(NLOOutputTestCase):
    """A process that MadMatrix cannot evaluate"""

    warning = 'cannot evaluate this process.*generated Fortran.*%s'

    def output(self, interface, line, reason):
        """An output that falls back to Fortran, with one warning"""
        with self.assertLogs('cmdprint', 'WARNING') as logs:
            self.run_cmd(interface, line)
        self.assertEqual(len(logs.output), 1)
        self.assertRegex(logs.output[0], self.warning % reason)

    def test_default_and_fortran_outputs(self):
        interface = self.interface('u u~ > e+ e- [real=QCD]')
        self.run_cmd(interface, 'output %s -nojpeg' % self.path('default'))
        self.run_cmd(interface, 'output mcatnlo_fortran %s -nojpeg' % self.path('fortran'))
        self.assertEqual(self.exporter('default'), 'mg7')
        self.assertEqual(self.exporter('fortran'), 'fortran')

    def test_refused_before_the_directory_is_replaced(self):
        """Polarised Born legs: Fortran, unless --me_exporter=mg7, which keeps
        the directory that exists"""
        for low_mem in (False, True):
            with self.subTest(low_mem=low_mem):
                shutil.rmtree(self.path('OUT'), True)
                interface = self.interface('u d~ > w+{0} [real=QCD]', low_mem)
                self.output(interface, 'output %s -nojpeg' % self.path('OUT'),
                            'polarised Born legs')
                self.assertEqual(self.exporter('OUT'), 'fortran')
                with open(pjoin(self.path('OUT'), 'mine'), 'w') as stream:
                    stream.write('kept')
                self.assertRaisesRegex(
                    InvalidCmd, 'polarised Born legs.*Without --me_exporter=mg7',
                    self.run_cmd, interface,
                    'output %s --me_exporter=mg7 -nojpeg -f' % self.path('OUT'))
                self.assertTrue(os.path.exists(pjoin(self.path('OUT'), 'mine')))
                self.assertEqual(self.exporter('OUT'), 'fortran')

    def test_refused_while_the_output_is_written(self):
        """MadMatrix has written, and changed, its part when the refusal comes:
        the output is the one of 'output mcatnlo_fortran'."""
        written = NLOExporter.generate_born_process

        def refuse(exporter, *args):
            written(exporter, *args)
            raise MadMatrixRefusal('a reason found late.')

        for low_mem in (False, True):
            with self.subTest(low_mem=low_mem):
                interface = self.interface('u u~ > e+ e- [real=QCD]', low_mem)
                with mock.patch.object(NLOExporter, 'generate_born_process', refuse):
                    self.output(interface, 'output %s -nojpeg -f' % self.path('late'),
                                'a reason found late')
                    self.assertRaisesRegex(
                        InvalidCmd, 'a reason found late', self.run_cmd, interface,
                        'output %s --me_exporter=mg7 -nojpeg' % self.path('mg7'))
                self.assertEqual(self.exporter('late'), 'fortran')
                interface = self.interface('u u~ > e+ e- [real=QCD]', low_mem)
                self.run_cmd(interface, 'output mcatnlo_fortran %s -nojpeg -f'
                             % self.path('fortran'))
                self.assertSameOutput('late', 'fortran')
                shutil.rmtree(self.path('mg7'))

    def test_options(self):
        """What the options of the interface exclude"""
        virtual = mock.MagicMock()
        options = {'OLP': 'MadLoop', 'loop_optimized_output': False}
        self.assertRaisesRegex(MadMatrixRefusal, 'loop_optimized_output True',
                               NLOExporter.check_nlo_processes, options, [virtual])
        self.assertRaisesRegex(MadMatrixRefusal, 'OLP .GoSam.',
                               NLOExporter.check_nlo_processes,
                               dict(options, OLP='GoSam'), [])


class TestHighSpins(NLOOutputTestCase):
    """The wavefunctions of MadMatrix have 4 components: a graviton between
    e+ e- and mu+ mu- wrote its 16 components past the end of one. The LO
    outputs of MadMatrix and the NLO one refuse it."""

    def matrix_element(self, spin):
        cmd = self.interface('e+ e- > mu+ mu- / z')
        me = helas_objects.HelasMatrixElement(cmd._curr_amps[0], gen_color=False)
        me = copy.deepcopy(me)
        for wf in me.get_all_wavefunctions():
            if wf.get('pdg_code') == 22:
                wf.get('particle').set('spin', spin)
        return me

    def test_lo_outputs_keep_the_directory(self):
        """The refusal comes before the directory is replaced"""
        cmd = self.interface('e+ e- > mu+ mu- / z')
        photon = cmd._curr_model.get_particle(22)
        self.addCleanup(photon.set, 'spin', photon.get('spin'))
        photon.set('spin', 5)
        mine = pjoin(self.path('OUT'), 'mine')
        os.mkdir(self.path('OUT'))
        open(mine, 'w').close()
        for line in ('output %s', 'output mg7 %s', 'output standalone %s',
                     'output madevent %s --me_exporter=standalone'):
            with self.subTest(line=line):
                self.assertRaisesRegex(
                    MadMatrixRefusal, r'spin 3/2 or 2 \(a\)', self.run_cmd, cmd,
                    (line + ' -f -nojpeg') % self.path('OUT'))
                self.assertTrue(os.path.exists(mine))

    def test_spin_2(self):
        exporters = [madmatrix_output.ProcessExporterMadMatrix,
                     madmatrix_output.ProcessExporterMadMatrixStandalone]
        for exporter in exporters:
            with self.subTest(exporter=exporter.__name__):
                for spin in (4, 5):
                    self.assertRaisesRegex(
                        MadMatrixRefusal, r'spin 3/2 or 2 \(a\)',
                        exporter.__new__(exporter).generate_subprocess_directory,
                        self.matrix_element(spin), None)
        NLOExporter.check_spins(self.matrix_element(3))
        me = mock.Mock(born_me=self.matrix_element(5), virt_matrix_element=None,
                       extra_cnt_me_list=[], real_processes=[], ewsudakov=False)
        self.assertRaisesRegex(MadMatrixRefusal, r'spin 3/2 or 2 \(a\)',
                               NLOExporter.check_nlo_processes,
                               {'OLP': 'MadLoop', 'loop_optimized_output': True}, [me])


if __name__ == '__main__':
    unittest.main()

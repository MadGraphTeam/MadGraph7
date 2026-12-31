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
"""`output standalone` of a one-loop process: the C++ virtual of MadMatrix, or
the Fortran of MadLoop, with a warning, where MadMatrix cannot evaluate it
(loop_interface.LoopInterface.do_output). Nothing is compiled here: the
reduction libraries are stand-ins. The values are compared with MadLoop's in
tests/acceptance_tests/test_cmd_madloop.py (test_standalone_cpp_virtual)."""

import json
import os
import re
import shutil
import tempfile
import unittest
from unittest import mock

import madgraph.interface.loop_interface as loop_interface
import madgraph.interface.master_interface as master_interface
import madgraph.loop.loop_exporters as loop_exporters
import madgraph.interface.launch_ext_program as launch_ext
from madgraph import MadMatrixRefusal
from madmatrix import output as madmatrix_output

pjoin = os.path.join
LoopExporter = loop_exporters.LoopProcessOptimizedExporterFortranSA
StandaloneExporter = madmatrix_output.ProcessExporterMadMatrixLoopStandalone


def link_cuttools(self, targetPath):
    """In place of the compilation of CutTools"""
    open(pjoin(targetPath, 'lib', 'libcts.a'), 'w').close()


class TestLoopStandaloneOutput(unittest.TestCase):

    def setUp(self):
        self.tmpdir = os.path.realpath(tempfile.mkdtemp('', 'TMPLoopSA', None))
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        for target, name, value in (
                (LoopExporter, 'link_CutTools', link_cuttools),
                (LoopExporter, 'link_reduction_libraries', lambda self: ([], [], [])),
                (loop_interface.LoopInterface, 'install_reduction_library',
                 lambda self, force=False: None)):
            patch = mock.patch.object(target, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def interface(self, *processes):
        interface = master_interface.MasterCmd()
        interface.no_notification()
        self.run_cmd(interface, 'set automatic_html_opening False --no_save')
        self.run_cmd(interface, 'import model loop_sm')
        for number, process in enumerate(processes):
            self.run_cmd(interface, ('add process ' if number else 'generate ') + process)
        return interface

    @staticmethod
    def run_cmd(interface, line):
        interface.exec_cmd(line, errorhandling=False, printcmd=False,
                           precmd=True, postcmd=True)

    def read(self, *path):
        with open(pjoin(self.tmpdir, *path)) as stream:
            return stream.read()

    def fortran_reason(self, interface, options=''):
        """Run `output standalone` with the writing of the Fortran output
        replaced. Returns the warning that announces the Fortran, None if the
        output is in C++."""
        out = pjoin(self.tmpdir, 'OUT')
        with mock.patch.object(loop_interface.LoopInterface, 'ML5export') as export, \
                mock.patch.object(loop_interface.LoopInterface, 'ML5finalize'), \
                mock.patch.object(loop_interface.logger, 'warning') as warning, \
                mock.patch.object(LoopExporter, 'copy_template'):
            self.run_cmd(interface, 'output standalone %s %s' % (out, options))
        messages = [str(call[0][0]) for call in warning.call_args_list
                    if 'MadMatrix (C++) cannot' in str(call[0][0])]
        self.assertEqual(len(messages), export.call_count)
        self.assertLessEqual(len(messages), 1)
        return messages[0] if messages else None

    def test_two_processes(self):
        """The files of an output with two processes"""
        interface = self.interface('u u~ > t t~ [virt=QCD]', 'd d~ > e+ e- [virt=QCD]')
        self.run_cmd(interface, 'output standalone %s/OUT' % self.tmpdir)
        subprocesses = pjoin(self.tmpdir, 'OUT', 'SubProcesses')
        p_dirs = sorted(d for d in os.listdir(subprocesses) if d.startswith('P'))
        self.assertEqual(p_dirs, ['P0_ddx_epem', 'P2_uux_ttx', 'PMM_V'])
        self.assertEqual(launch_ext.madmatrix_p_dirs(subprocesses), p_dirs[:2])
        # the type that launch reads
        self.assertEqual(interface.find_output_type(pjoin(self.tmpdir, 'OUT')), 'standalone')
        for p_dir in p_dirs[:2]:
            with self.subTest(directory=p_dir):
                files = os.listdir(pjoin(subprocesses, p_dir))
                for name in ('LoopNumerator.h', 'LoopCouplings.h', 'LoopUmami.cc',
                             'LoopProcess.h', 'check_loop_sa.cc', 'makefile',
                             'madmatrix.mk', 'umami.h', 'nlo_virtual_manifest.json'):
                    self.assertIn(name, files)
                    self.assertTrue(os.path.exists(pjoin(subprocesses, p_dir, name)), name)
                self.assertFalse([f for f in files if f.endswith(('.f', '.f90'))])
                self.assertEqual(
                    os.path.realpath(pjoin(subprocesses, p_dir, 'makefile')),
                    pjoin(subprocesses, 'madmatrix_standalone.mk'))
                json.loads(self.read('OUT', 'SubProcesses', p_dir, 'nlo_virtual_manifest.json'))
        self.assertEqual(os.path.realpath(pjoin(subprocesses, 'PMM_V', 'makefile')),
                         pjoin(subprocesses, 'madmatrix.mk'))
        for name in ('param_card.dat', 'param_card_default.dat', 'MadLoopParams.dat',
                     'MadLoopParams_default.dat', 'proc_card_mg5.dat'):
            self.assertTrue(self.read('OUT', 'Cards', name).strip(), name)
        # the card that the libraries read is the one that the user edits
        self.assertEqual(
            os.path.realpath(pjoin(self.tmpdir, 'OUT', 'lib', 'MadLoop5_resources',
                                   'MadLoopParams.dat')),
            pjoin(self.tmpdir, 'OUT', 'Cards', 'MadLoopParams.dat'))
        self.assertTrue(os.access(pjoin(self.tmpdir, 'OUT', 'bin', 'generate_events'), os.X_OK))
        # the filter files of the processes are in one directory
        prefixes = set()
        for p_dir in p_dirs[:2]:
            prefixes.update(re.findall(r'"([^"]*%s_)"' % p_dir,
                                       self.read('OUT', 'SubProcesses', p_dir, 'LoopNumerator.h') +
                                       self.read('OUT', 'SubProcesses', p_dir, 'LoopUmami.cc')))
        self.assertEqual(prefixes, {p_dir + '_' for p_dir in p_dirs[:2]})

    def test_process_header(self):
        """The PDG codes of the legs in LoopProcess.h"""
        interface = self.interface('u u~ > t t~ [virt=QCD]')
        self.run_cmd(interface, 'output standalone %s/OUT' % self.tmpdir)
        header = self.read('OUT', 'SubProcesses', 'P0_uux_ttx', 'LoopProcess.h')
        self.assertIn('ninitial = 2, nexternal = 4, nflavours = 1;', header)
        self.assertIn('{ { 2, -2, 6, -6 } };', header)

    def test_output_twice(self):
        """A second output of the same processes writes the same files, and
        the matrix elements of the first one are not left to a Fortran one"""
        interface = self.interface('u u~ > t t~ [virt=QCD]')
        self.run_cmd(interface, 'output standalone %s/OUT' % self.tmpdir)
        self.assertFalse(interface._curr_matrix_elements.get_matrix_elements())
        self.run_cmd(interface, 'output standalone %s/OUT2' % self.tmpdir)
        for name in ('LoopNumerator.h', 'LoopCouplings.h', 'LoopProcess.h'):
            self.assertEqual(self.read('OUT', 'SubProcesses', 'P0_uux_ttx', name),
                             self.read('OUT2', 'SubProcesses', 'P0_uux_ttx', name))

    def test_fallback(self):
        """What is written in Fortran, with its reason"""
        interface = self.interface('u u~ > t t~ [virt=QCD]')
        self.assertIsNone(self.fortran_reason(interface))
        self.assertIn('--density', self.fortran_reason(interface, '--density=3 -f'))
        mine = pjoin(self.tmpdir, 'OUT', 'mine')
        os.makedirs(os.path.dirname(mine))
        open(mine, 'w').close()
        self.assertIn('-noclean', self.fortran_reason(interface, '-noclean'))
        self.assertTrue(os.path.exists(mine))
        for option, value in (('loop_optimized_output', False), ('loop_color_flows', True)):
            with mock.patch.dict(interface.options, {option: value}):
                self.assertIn(option, self.fortran_reason(interface, '-f'))
        # a refusal while the directory is written
        with mock.patch.object(StandaloneExporter, 'generate_subprocess_directory',
                               side_effect=MadMatrixRefusal('a reason')):
            self.assertIn('a reason', self.fortran_reason(interface, '-f'))
        interface = self.interface('g g > z z [virt=QCD]')
        self.assertIn('no Born', self.fortran_reason(interface, '-f'))

    def test_other_errors_stop(self):
        """Only a refusal gives the Fortran output: a bug must be seen"""
        interface = self.interface('u u~ > t t~ [virt=QCD]')
        with mock.patch.object(StandaloneExporter, 'generate_subprocess_directory',
                               side_effect=KeyError('bug')):
            self.assertRaises(KeyError, self.fortran_reason, interface)

    def test_fortran_formats(self):
        """standalone_fortran, and no format, never ask MadMatrix"""
        for output in ('output standalone_fortran %s/OUT -f', 'output %s/OUT -f'):
            with self.subTest(output=output):
                interface = self.interface('u u~ > t t~ [virt=QCD]')
                with mock.patch.object(loop_interface.LoopInterface, 'ML5export') as export, \
                        mock.patch.object(loop_interface.LoopInterface, 'ML5finalize'), \
                        mock.patch.object(loop_interface.LoopInterface, 'output_madmatrix') as cpp, \
                        mock.patch.object(LoopExporter, 'copy_template'):
                    self.run_cmd(interface, output % self.tmpdir)
                self.assertTrue(export.called)
                self.assertFalse(cpp.called)

    def test_gpu_is_not_offered(self):
        """The backends of launch: the virtual has CPU ones only"""
        interface = self.interface('u u~ > t t~ [virt=QCD]')
        self.run_cmd(interface, 'output standalone %s/OUT' % self.tmpdir)
        question = launch_ext.AskMadMatrixBuild.__new__(launch_ext.AskMadMatrixBuild)
        question.subproc_dir = pjoin(self.tmpdir, 'OUT', 'SubProcesses')
        question.p_dirs = launch_ext.madmatrix_p_dirs(question.subproc_dir)
        with mock.patch.object(launch_ext.misc, 'which', return_value='/bin/nvcc'):
            allowed = question.get_allowed_backend()
        self.assertFalse({'cuda', 'hip'} & set(allowed))

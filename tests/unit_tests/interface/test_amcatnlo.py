##############################################################################
#
# Copyright (c) 2010 The MadGraph7 Development team and Contributors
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
from __future__ import absolute_import
from cmd import Cmd
""" Basic test of the command interface """

import unittest
import madgraph

import madgraph.interface.master_interface as master_cmd
import madgraph.interface.madgraph_interface  as mg_cmd
import madgraph.interface.extended_cmd as ext_cmd
import madgraph.interface.amcatnlo_interface as mecmd
import madgraph.interface.amcatnlo_run_interface as run_interface
import madgraph.interface.amcatnlo_run_interface as amcatnlo_run
import madgraph.various.misc as misc
import glob
import os
import sys
import re
import shutil
import tempfile
from pathlib import Path
from io import StringIO
import logging

root_path = os.path.split(os.path.dirname(os.path.realpath( __file__ )))[0]
root_path = os.path.dirname(root_path)
# root_path is ./tests
pjoin = os.path.join

class MGerror(Exception): pass

class TestPythia8FxFxPlugin(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.plugins = self.root / 'include' / 'Pythia8Plugins'
        self.plugins.mkdir(parents=True)
        self.reference = self.root / 'MG5JetMatching.h'
        self.reference.write_text('MG5 legacy matching plugin\n')

    def check_plugin(self):
        run_interface.check_pythia8_fxfx_plugin(str(self.root),
                                               str(self.reference))

    def native_plugin(self):
        (self.plugins / 'CombineMatchingInput.h').write_text(
            '#include "Pythia8Plugins/JetMatchingHooks.h"\n')
        (self.plugins / 'JetMatchingHooks.h').write_text(
            'class JetMatchingMadgraph {};\n'
            'bool doFxFx = flag("JetMatching:doFxFx");\n')

    def test_native_fxfx_without_legacy_header(self):
        self.native_plugin()
        self.check_plugin()

    def test_native_header_must_support_fxfx(self):
        self.native_plugin()
        (self.plugins / 'JetMatchingHooks.h').write_text(
            'class JetMatchingMadgraph {};\n')
        with self.assertRaisesRegex(run_interface.aMCatNLOError,
                                    'does not provide'):
            self.check_plugin()

    def test_native_header_must_exist(self):
        self.native_plugin()
        (self.plugins / 'JetMatchingHooks.h').unlink()
        with self.assertRaisesRegex(run_interface.aMCatNLOError, 'missing'):
            self.check_plugin()

    def test_legacy_plugin_matches_reference(self):
        (self.plugins / 'JetMatching.h').write_text(self.reference.read_text())
        self.check_plugin()

    def test_legacy_plugin_accepts_comment_only_changes(self):
        self.reference.write_text('// MadGraph7 input\nint n = 1;\n')
        (self.plugins / 'JetMatching.h').write_text(
            '// MadGraph 5 input\nint n = 1; /* multiplicity */\n')
        self.check_plugin()

    def test_legacy_plugin_mismatch_is_rejected(self):
        (self.plugins / 'JetMatching.h').write_text('Different matching plugin\n')
        with self.assertRaisesRegex(run_interface.aMCatNLOError,
                                    'Incorrect plugin detected'):
            self.check_plugin()

    def test_missing_legacy_plugin_is_rejected(self):
        with self.assertRaisesRegex(run_interface.aMCatNLOError,
                                    'dedicated plugin'):
            self.check_plugin()

    def test_unused_native_header_does_not_bypass_legacy_check(self):
        self.native_plugin()
        (self.plugins / 'CombineMatchingInput.h').write_text(
            '#include "Pythia8Plugins/JetMatching.h"\n')
        (self.plugins / 'JetMatching.h').write_text('Different matching plugin\n')
        with self.assertRaisesRegex(run_interface.aMCatNLOError,
                                    'Incorrect plugin detected'):
            self.check_plugin()


class TestMadEventCmd(unittest.TestCase):
    """ check if the ValidCmd works correctly """
    
        
    def test_v31_syntax_crash(self):
        """Check that process with ambiguous syntax correctly crashes if the flag is not set correctly
        """
        #cmd = mecmd.aMCatNLOInterface()
        #category = set()
        #valid_command = [c for c in dir(cmd) if c.startswith('do_')]

        interface = master_cmd.MasterCmd()
        interface.no_notification()
        interface.do_import('model loop_qcd_qed_sm')
        
        #run_cmd('import model %s' % model)

        stream = StringIO()
        handler_stream = logging.StreamHandler(stream)
        log = logging.getLogger('cmdprint')
        log.setLevel(logging.CRITICAL)

        for handler in log.handlers: 
            log.removeHandler(handler)
        log.addHandler(handler_stream)


        def check_message(line):
            """return False if not warning is raised, return True is a warning is raised"""
            
            stream.seek(0)
            stream.truncate(0)
            myprocdef = interface.extract_process(line)
            try: 
                interface.proc_validity(myprocdef,'aMCatNLO_all')
            except Exception as error:
                if '1804.10017' in str(error):
                    raise MGerror

            text = stream.getvalue()
            if '1804.10017' in text:
                return True
            else:
                return False

        # force the option to not by bypassed
        interface.options['acknowledged_v3.1_syntax'] = False

        # check case where the code crash
        self.assertRaises(MGerror, check_message, "p p > t t~ QED=1 [QED]")
        self.assertRaises(MGerror,check_message, "p p > t t~ QCD=1 [QED QCD]")

        # check case where the code write a warning (critical level)
        self.assertRaises(MGerror, check_message, "p p > t t~ QED=1 [QCD]")
        self.assertRaises(MGerror, check_message, "p p > t t~ QCD=1 QED=0 [QCD]")
        self.assertRaises(MGerror, check_message, "p p > t t~ QED=98 [QCD]")
        self.assertRaises(MGerror, check_message, "p p > t t~ QED=99 QCD=1 [QCD]")
        # check case where the code does not complain
        self.assertFalse(check_message("p p > t t~ QED=0 [QCD]"))
        self.assertFalse(check_message("p p > t t~ / z QCD=0 [QCD]"))
        self.assertFalse(check_message("p p > t t~ QCD=1 QED^2==2 [QCD]"))
        self.assertFalse(check_message("p p > w+ w- QED=99 [QCD]"))
        self.assertFalse(check_message("p p > w+ w- j j $ h QED<=99 [QCD]"))

        # force the option to not  be by bypassed
        interface.options['acknowledged_v3.1_syntax'] = True 
        # and check that no crash/warning is raised anymore
        self.assertFalse(check_message( "p p > t t~ QED=1 [QED]"))
        self.assertFalse(check_message( "p p > t t~ QCD=1 [QED QCD]"))
        self.assertFalse(check_message("p p > t t~ QED=1 [QCD]"))
        self.assertFalse(check_message("p p > t t~ QCD=1 QED=0 [QCD]"))
        self.assertFalse(check_message("p p > t t~ QED=98 [QCD]"))
        self.assertFalse(check_message("p p > t t~ QED=99 QCD=1 [QCD]"))


class record_writes(object):
    """Record, with an audit hook, the paths (made real) opened for writing
    while the context is active, also by the processes forked meanwhile (the
    hook writes to a descriptor they inherit). The paths are read back as a
    list, the value of the context."""

    _fd = None
    _installed = False

    @classmethod
    def install(cls):
        # an audit hook can never be removed: install one, active only in
        # the context
        if not cls._installed:
            sys.addaudithook(cls._hook)
            cls._installed = True

    @classmethod
    def _hook(cls, event, args):
        if event != 'open' or cls._fd is None:
            return
        path, mode, flags = args
        if isinstance(mode, str):
            writing = any(c in mode for c in 'wax+')
        else:
            writing = bool(flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT))
        if writing and isinstance(path, (str, bytes, os.PathLike)):
            path = os.path.abspath(os.fsdecode(path))
            os.write(cls._fd, os.fsencode(path) + b'\n')

    def __init__(self, logfile):
        self.logfile = logfile
        self.paths = []

    def __enter__(self):
        self.install()
        type(self)._fd = os.open(self.logfile,
                                 os.O_WRONLY | os.O_CREAT | os.O_APPEND)
        return self.paths

    def __exit__(self, *exc):
        fd, type(self)._fd = type(self)._fd, None
        os.close(fd)
        with open(self.logfile) as stream:
            self.paths.extend(os.path.realpath(line.rstrip('\n'))
                              for line in stream if line.strip())
        return False


class TestNoFileOutsideOutputDir(unittest.TestCase):
    """Running NLO from the prompt must not write in the directory MG was
    started from: only the output directory belongs to MG."""

    def setUp(self):
        self.old_cwd = os.getcwd()
        self.tmpdir = tempfile.mkdtemp()
        self.startdir = pjoin(self.tmpdir, 'start')
        os.mkdir(self.startdir)
        os.chdir(self.startdir)

    def tearDown(self):
        os.chdir(self.old_cwd)
        shutil.rmtree(self.tmpdir)

    @staticmethod
    def bare_cmd():
        """an aMCatNLOCmd with just what run_exe needs"""
        cmd = amcatnlo_run.aMCatNLOCmd.__new__(amcatnlo_run.aMCatNLOCmd)
        # no RunWeb to remove when the bare instance is deleted
        cmd.stop_for_runweb = True
        cmd.cluster_mode = 2
        return cmd

    def test_missing_executable_names_job_directory(self):
        """The error names the directory where the executable was looked
        for, not the one MG was started from."""

        jobdir = pjoin(self.tmpdir, 'SubProcesses', 'P0_gg_ttx', 'GF1')
        os.makedirs(jobdir)
        self.assertRaisesRegex(amcatnlo_run.aMCatNLOError,
            'Cannot find executable reweight_xsec_events.local in %s$'
                                                     % re.escape(jobdir),
            self.bare_cmd().run_exe, 'reweight_xsec_events.local',
            ['events.lhe', '1'], 'Running reweight', cwd=jobdir)

    def test_reweight_job_files_in_job_directory(self):
        """The files of a reweight job (multicore/cluster) are relative to the
        job directory, so they must be created there."""

        class FakeCluster(object):
            def submit2(self, prog, argument=[], cwd=None, **opts):
                self.submitted = dict(opts, prog=prog, cwd=cwd)

        jobdir = pjoin(self.tmpdir, 'SubProcesses', 'P0_gg_ttx', 'GF1')
        os.makedirs(jobdir)
        open(pjoin(jobdir, 'reweight_xsec_events.local'), 'w').close()
        # complete output of a previous reweighting of this directory
        with open(pjoin(jobdir, 'events.lhe.rwgt'), 'w') as stale:
            stale.write('</LesHouchesEvents>\n')

        cmd = self.bare_cmd()
        cmd.me_dir = self.tmpdir
        libdir = pjoin(self.tmpdir, 'lib')
        os.mkdir(libdir)
        born_library = pjoin(libdir, 'libmc_born_support.so')
        open(born_library, 'w').close()
        # an --me_exporter=mg7 output: the executable links the bridge
        bridge = pjoin(self.tmpdir, 'SubProcesses', 'P0_gg_ttx',
                       'libnlo_real_bridge.so')
        open(bridge, 'w').close()
        cmd.cluster = FakeCluster()
        cmd.get_pdf_input_filename = lambda: ''
        cmd.run_exe('reweight_xsec_events.local', ['events.lhe', '1'],
                    'Running reweight', cwd=jobdir)

        self.assertEqual(os.listdir(self.startdir), [])
        job_files = ['events.lhe.rwgt', 'reweight_xsec_events.output',
                     'scale_pdf_dependence.dat']
        for name in job_files:
            # present (for the transfer to the node) but empty: a job that
            # fails cannot leave the stale events in place
            self.assertEqual(os.path.getsize(pjoin(jobdir, name)), 0, name)
        submitted = cmd.cluster.submitted
        self.assertEqual(submitted['cwd'], jobdir)
        self.assertIn(born_library, submitted['input_files'])
        self.assertIn(os.path.normpath(bridge),
                      [os.path.normpath(path) for path in
                       submitted['input_files']])
        # copied back from the node into cwd, so relative to it
        self.assertEqual(submitted['output_files'], job_files)
        self.assertEqual(submitted['required_output'], job_files)

    def test_switch_interface_leaves_no_file(self):
        """Switching to the NLO interface checks the command dispatch and
        must only write 'additional_command' when a command is missing."""

        interface = master_cmd.MasterCmd()
        interface.no_notification()
        interface.change_principal_cmd('aMC@NLO')
        interface.change_principal_cmd('MadGraph')

        self.assertEqual(os.listdir(self.startdir), [])

    def test_mg7_nlo_output_leaves_no_file(self):
        """An NLO output with --me_exporter=mg7 writes nothing in the
        directory MG runs from. The low-memory mode primes the coupling order
        of the reals with exporters that have no directory (their path is the
        cwd when export_cpp was imported); priming wrote EvaluateDiagrams.inc
        there, once per output."""
        import inspect
        import madgraph.iolibs.export_cpp as export_cpp
        record_writes.install()
        default_path = inspect.signature(
            export_cpp.OneProcessExporterCPP.__init__).parameters['path'].default
        # where a cwd-relative file lands: the cwd now, the cwd of the test
        # runner, and the cwd export_cpp was imported from
        cwds = set(os.path.realpath(path) for path in
                   (self.startdir, self.old_cwd, default_path))
        for low_mem in [True, False]:
            with self.subTest(low_mem=low_mem):
                outdir = pjoin(self.tmpdir, 'out_%s' % low_mem)
                interface = master_cmd.MasterCmd()
                interface.no_notification()
                lines = ['set automatic_html_opening False --no_save',
                         'set low_mem_multicore_nlo_generation %s --no_save' % low_mem,
                         'import model sm',
                         'generate u u~ > e+ e- [real=QCD]',
                         'output %s --me_exporter=mg7 -nojpeg' % outdir]
                with record_writes(pjoin(self.tmpdir, 'writes_%s' % low_mem)) as writes:
                    try:
                        for line in lines:
                            interface.exec_cmd(line, errorhandling=False,
                                               printcmd=False, precmd=True,
                                               postcmd=True)
                    finally:
                        interface.exec_cmd(
                            'set low_mem_multicore_nlo_generation False --no_save',
                            errorhandling=False, printcmd=False)
                # the output was written, and seen by the hook
                self.assertTrue(glob.glob(pjoin(outdir, 'SubProcesses', 'PMM_*')))
                self.assertTrue(any(path.startswith(os.path.realpath(outdir))
                                    for path in writes))
                self.assertEqual(os.listdir(self.startdir), [])
                stray = [path for path in writes
                         if os.path.dirname(path) in cwds]
                self.assertEqual(stray, [])


class TestGenerateInfoWithoutModel(unittest.TestCase):
    """The line of the first generate (_generate_info) goes in
    SubProcesses/procdef_mg5.dat at the output, from which gen_cardhtml-pl
    makes index.html. It must survive the import of the Standard Model which
    the generate does when no model is active yet: in a script or a Python
    session (the prompt imports sm when it starts)."""

    @staticmethod
    def run_cmd(interface, line):
        interface.exec_cmd(line, errorhandling=False, printcmd=False,
                           precmd=True, postcmd=True)

    def test_generate_info_kept_through_model_import(self):
        for process in ['p p > e+ e-', 'p p > e+ e- [QCD]']:
            with self.subTest(process=process):
                interface = master_cmd.MasterCmd()
                interface.no_notification()
                self.assertFalse(interface._curr_model)
                self.run_cmd(interface, 'generate %s' % process)
                self.assertEqual(interface._generate_info, process)

    def test_nlo_output_without_model_import(self):
        tmpdir = tempfile.mkdtemp('', 'TMPProcdefTest', None)
        self.addCleanup(shutil.rmtree, tmpdir, True)
        interface = master_cmd.MasterCmd()
        interface.no_notification()
        self.assertFalse(interface._curr_model)
        for line in ['set automatic_html_opening False --no_save',
                     'generate p p > e+ e- [QCD]',
                     'output %s -nojpeg' % pjoin(tmpdir, 'DY')]:
            self.run_cmd(interface, line)
        with open(pjoin(tmpdir, 'DY', 'SubProcesses', 'procdef_mg5.dat')) as stream:
            self.assertIn('p p > e+ e- [QCD]', stream.read())
        # the page of the process, not the one of the template
        with open(pjoin(tmpdir, 'DY', 'index.html')) as stream:
            self.assertIn('Process Information', stream.read())


class TestLowMemModeOfAddProcess(unittest.TestCase):
    """The serial mode generates the real and virtual amplitudes of a process
    with its borns, the low_mem_multicore_nlo_generation one at the output,
    for all the processes: 'add process' must keep the mode of the processes
    generated before it (a generate starts again)."""

    run_cmd = staticmethod(TestGenerateInfoWithoutModel.run_cmd)

    def test_add_process_in_other_mode(self):
        for low_mem in [False, True]:
            with self.subTest(low_mem=low_mem):
                interface = master_cmd.MasterCmd()
                interface.no_notification()
                set_mode = 'set low_mem_multicore_nlo_generation %s --no_save'
                for line in ['import model sm', set_mode % low_mem,
                             'generate e+ e- > u u~ [real=QCD]',
                             set_mode % (not low_mem)]:
                    self.run_cmd(interface, line)
                self.assertRaises(madgraph.InvalidCmd, self.run_cmd, interface,
                                  'add process e+ e- > d d~ [real=QCD]')
                # nothing was added
                self.assertEqual(len(interface._curr_proc_defs), 1)
                self.assertEqual(
                    len(interface._fks_multi_proc['process_definitions']), 1)

                for line in [set_mode % low_mem,
                             'add process e+ e- > d d~ [real=QCD]']:
                    self.run_cmd(interface, line)
                self.assertEqual(
                    len(interface._fks_multi_proc['process_definitions']), 2)

                for line in [set_mode % (not low_mem),
                             'generate e+ e- > d d~ [real=QCD]',
                             'add process e+ e- > s s~ [real=QCD]']:
                    self.run_cmd(interface, line)
                self.assertEqual(
                    len(interface._fks_multi_proc['process_definitions']), 2)
                self.assertEqual(
                    bool(interface._fks_multi_proc['ncores_for_proc_gen']),
                    not low_mem)


    def test_add_process_without_correction(self):
        """a process without any correction up to NLO is refused by 'add
        process', in both modes (the low_mem_multicore_nlo_generation one
        generates its amplitudes at the output: it checks it in a process of
        its own), so that the next output is not refused"""
        import madgraph.fks.fks_common as fks_common
        for low_mem in [False, True]:
            with self.subTest(low_mem=low_mem):
                interface = master_cmd.MasterCmd()
                interface.no_notification()
                for line in ['import model sm',
                             'set low_mem_multicore_nlo_generation %s --no_save' % low_mem,
                             'generate u u~ > e+ e- [real=QCD]']:
                    self.run_cmd(interface, line)
                self.assertRaises(fks_common.FKSProcessError, self.run_cmd,
                                  interface, 'add process e+ e- > mu+ mu- [real=QCD]')
                self.assertEqual(
                    len(interface._fks_multi_proc['process_definitions']), 1)
                self.run_cmd(interface,
                             'set low_mem_multicore_nlo_generation False --no_save')


class TestMergeProcCharacteristics(unittest.TestCase):
    """What the low_mem_multicore_nlo_generation mode merges of the
    proc_characteristic of the processes which write the directories (each
    from the state of the parent), as the serial mode accumulates it while it
    writes them, in their order"""

    def test_merge(self):
        import madgraph.various.banner as banner_mod
        proc_charac = banner_mod.ProcCharacteristic()
        proc_charac['splitting_types'] = []
        workers = []
        for nexternal, single_color, limitations in [
                (5, True, []), (6, False, ['MLM']), (4, True, ['fix_scale', 'MLM'])]:
            charac = dict(proc_charac)
            charac.update(nexternal=nexternal, ninitial=2, single_color=single_color,
                          limitations=limitations, max_n_matched_jets=nexternal - 4)
            workers.append(charac)
        mecmd.merge_proc_characteristics(proc_charac, workers,
                                         [['QCD'], ['QCD', 'QED'], []])
        self.assertEqual(proc_charac['nexternal'], 6)
        self.assertEqual(proc_charac['max_n_matched_jets'], 2)
        self.assertEqual(proc_charac['ninitial'], 2)
        self.assertEqual(proc_charac['single_color'], False)
        self.assertEqual(proc_charac['limitations'], ['MLM', 'fix_scale'])
        self.assertEqual(sorted(proc_charac['splitting_types']), ['QCD', 'QED'])
        # any other value must be the same in all of them (the serial mode
        # keeps that of the last directory: a merge rule is needed)
        workers[1]['ninitial'] = 1
        self.assertRaises(madgraph.MadGraph5Error,
                          mecmd.merge_proc_characteristics, proc_charac, workers,
                          [[], [], []])


class TestRealBackendCheck(unittest.TestCase):
    """The run-card real-ME backend is checked for fixed order as well as for
    MC@NLO: madevent_mintFO and madevent_mintMC share the bridge."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='mg_real_backend_')
        self.p_dir = pjoin(self.tmpdir, 'SubProcesses', 'P0_uux_ttx')
        os.makedirs(self.p_dir)

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def check(self, backend, exe, nocompile):
        cmd = amcatnlo_run.aMCatNLOCmd.__new__(amcatnlo_run.aMCatNLOCmd)
        cmd.stop_for_runweb = True
        cmd.me_dir = self.tmpdir
        cmd.run_card = {'nlo_real_backend': backend}
        cmd.check_real_backend(
            sorted(os.listdir(pjoin(self.tmpdir, 'SubProcesses'))), exe, nocompile)

    def test_directory_that_loads_the_born_library_of_another_one(self):
        """[LOonly] mg7 output: only one of the directories with the same Born
        has the build fragment, but all of them run on a CPU backend."""
        builder = pjoin(self.tmpdir, 'SubProcesses', 'P0_ddx_ttx')
        os.makedirs(builder)
        Path(builder, 'nlo_real_offload.mk').write_text('')
        Path(builder, 'nlo_real.mk').write_text('NLO_BORN_DIRS := PMM_B1_B\n')
        self.check('scalar', 'madevent_mintFO', False)
        self.check('auto', 'madevent_mintFO', False)
        for backend in ('fortran', 'cuda'):
            self.assertRaisesRegex(amcatnlo_run.aMCatNLOError, 'CPU backend',
                self.check, backend, 'madevent_mintFO', False)

    def test_backend_needs_an_mg7_output(self):
        for exe in ('madevent_mintFO', 'madevent_mintMC'):
            self.check('fortran', exe, False)
            self.assertRaisesRegex(amcatnlo_run.aMCatNLOError,
                'this output has generated Fortran ones: use auto',
                self.check, 'simd_128', exe, False)

    def test_nocompile_needs_the_compiled_backend(self):
        # an --me_exporter=mg7 output is known by its real manifest
        Path(self.p_dir, 'nlo_real_manifest.json').write_text(
            '{"real_matrix_elements": []}')
        Path(self.p_dir, 'nlo_real_backend.inc').write_text(
            'character(*), parameter :: default_backend="scalar"\n')
        for exe in ('madevent_mintFO', 'madevent_mintMC'):
            with self.subTest(exe=exe):
                self.assertRaisesRegex(amcatnlo_run.aMCatNLOError,
                    'no Fortran real matrix elements', self.check, 'fortran',
                    exe, False)
                # nothing compiled yet, or compiling anyway: no constraint
                self.check('simd_128', exe, True)
                Path(self.p_dir, exe).write_text('')
                self.check('simd_128', exe, False)
                self.check('scalar', exe, True)
                self.assertRaisesRegex(amcatnlo_run.aMCatNLOError,
                    'differs from the run card', self.check, 'simd_128',
                    exe, True)

    def test_cluster_jobs_stage_the_real_bridge(self):
        """An integration job of an --me_exporter=mg7 output, run from local
        disk, gets the real-ME bridge its executable links next to it."""
        cmd = amcatnlo_run.aMCatNLOCmd.__new__(amcatnlo_run.aMCatNLOCmd)
        cmd.stop_for_runweb = True
        cmd.me_dir = self.tmpdir
        cmd.options = {}
        cmd.run_card = {}
        cmd.get_pdf_input_filename = lambda: ''
        cmd.cluster = amcatnlo_run.cluster.Cluster(cluster_temp_path=None)
        bridge = pjoin(self.p_dir, 'libnlo_real_bridge.so')
        Path(bridge).write_text('')
        # an MC@NLO (F) and a fixed-order (all) job
        for args, exe in ((['1', 'F', '0', '0'], 'madevent_mintMC'),
                          (['1', 'all', '0', '0'], 'madevent_mintFO')):
            input_files = cmd.getIO_ajob('ajob1', self.p_dir, args)[0]
            self.assertIn(pjoin(self.p_dir, exe), input_files)
            self.assertIn(bridge, input_files)

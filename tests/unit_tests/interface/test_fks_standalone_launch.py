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
"""Launch of an 'output standalone_fortran DIR --fks [--limits]' directory.

Two traps of that launch:
  * after 'generate ... [QCD]' the aMC@NLO interface is in charge; 'launch -f
    DIR' then ran a full aMC@NLO job on a --limits output (which ships
    bin/aMCatNLO and Events/) instead of the FKS standalone check;
  * 'launch DIR' without -f asks for the run_card of a --limits output, and
    the card check of that question needed the aMC@NLO run switches
    (KeyError: 'switch').
"""

import os
import shutil
import tempfile
import unittest
from unittest import mock

from madgraph import MadGraph5Error
import madgraph.interface.amcatnlo_interface as amcatnlo_interface
import madgraph.interface.common_run_interface as common_run_interface
import madgraph.interface.launch_ext_program as launch_ext
import madgraph.interface.madgraph_interface as madgraph_interface
import madgraph.interface.master_interface as master_interface
import madgraph.various.banner as banner_mod
import madgraph.models.check_param_card as param_card_mod

pjoin = os.path.join
root_path = os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.realpath(__file__))))


def make_fks_standalone_dir(path, limits=True):
    """The files that tell an 'output standalone_fortran --fks' directory
    apart (madgraph_interface.find_output_type), with the bin/aMCatNLO and
    Events/ of the aMC@NLO template it is written from, which make it look
    like an aMC@NLO output."""
    for sub in ('Cards', 'SubProcesses', 'bin', 'Events'):
        os.makedirs(pjoin(path, sub))
    open(pjoin(path, 'bin', 'aMCatNLO'), 'w').close()
    open(pjoin(path, 'SubProcesses', 'check_sa_fks_mode'), 'w').close()
    if limits:
        open(pjoin(path, 'SubProcesses', 'check_sa_fks_limits'), 'w').close()
    return path


class RecordingLauncher(object):
    """Stands for a launcher class: records how it was built and run."""

    def __init__(self, calls, name):
        self.calls = calls
        self.name = name

    def __call__(self, *args, **options):
        self.calls.append((self.name, args, options))
        return self

    def run(self):
        self.calls.append((self.name, 'run'))
        if getattr(self, 'fail', False):
            raise MadGraph5Error('check_fks failed')


class LaunchTestCase(unittest.TestCase):
    """A session with the aMC@NLO interface in charge and an FKS standalone
    output, whose launchers are recorded instead of run."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='fks_sa_launch_')
        self.me_dir = make_fks_standalone_dir(pjoin(self.tmpdir, 'FKS'))
        self.cwd = os.getcwd()
        # MG5's error handling may write a 'debug' file in the working dir
        os.chdir(self.tmpdir)

        self.cmd = master_interface.MasterCmd()
        self.cmd.use_rawinput = False
        # what 'generate p p > w+ j [QCD]' leaves in charge
        self.cmd.change_principal_cmd('aMC@NLO')

        self.calls = []
        patches = [
            mock.patch.object(launch_ext, 'FKSSALauncher',
                              RecordingLauncher(self.calls, 'fks_sa')),
            mock.patch.object(launch_ext, 'aMCatNLOLauncher',
                              RecordingLauncher(self.calls, 'amcatnlo'))]
        for patch in patches:
            patch.start()
            self.addCleanup(patch.stop)

    def tearDown(self):
        os.chdir(self.cwd)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def launched(self):
        """name, path and options of the launcher that was built and run"""
        built = [c for c in self.calls if c[1] != 'run']
        self.assertEqual(len(built), 1, self.calls)
        name, args, options = built[0]
        self.assertIn((name, 'run'), self.calls)
        return name, args, options


class TestFKSStandaloneLaunchRouting(LaunchTestCase):
    """'launch' of an FKS standalone output with the aMC@NLO interface in
    charge must run FKSSALauncher, never the aMC@NLO launch."""

    def assert_fks_check(self, line):
        """'launch <line>' runs the FKS check of self.me_dir; its options"""
        self.cmd.do_launch(line)
        name, args, options = self.launched()
        self.assertEqual(name, 'fks_sa')
        self.assertEqual(os.path.realpath(args[1]),
                         os.path.realpath(self.me_dir))
        return options

    def test_force_before_the_directory(self):
        """'launch -f DIR': the option no longer hides the directory."""
        options = self.assert_fks_check('-f %s' % self.me_dir)
        self.assertTrue(options['force'])

    def test_interface_is_given_back(self):
        """The generated NLO process stays with the aMC@NLO interface after
        the check, so that a later 'output' of it still works."""
        self.assert_fks_check('-f %s' % self.me_dir)
        self.assertEqual(self.cmd.current_interface, 'aMC@NLO')

    def test_interface_is_given_back_when_the_check_fails(self):
        launch_ext.FKSSALauncher.fail = True # the stand-in of this test
        self.assertRaises(MadGraph5Error, self.cmd.do_launch,
                          '-f %s' % self.me_dir)
        self.assertEqual(self.cmd.current_interface, 'aMC@NLO')

    def test_option_value_is_not_the_directory(self):
        """A run name that is also a directory (here in the working
        directory) is the value of -n, not the directory to launch."""
        os.mkdir(pjoin(self.tmpdir, 'run_01'))
        for line in ('-n run_01 -f %s', '--name run_01 -f %s',
                     '-fn run_01 %s'):
            with self.subTest(line=line):
                del self.calls[:]
                options = self.assert_fks_check(line % self.me_dir)
                self.assertEqual(options['name'], 'run_01')

    def test_force_after_the_directory(self):
        options = self.assert_fks_check('%s -f' % self.me_dir)
        self.assertTrue(options['force'])

    def test_check_options_reach_the_launcher(self):
        """--points/--energy belong to the FKS check, not to the aMC@NLO
        launch, whose option parser does not know them."""
        options = self.assert_fks_check(
            '-f %s --points=3 --energy=500' % self.me_dir)
        self.assertEqual(options['points'], 3)
        self.assertEqual(options['energy'], 500.)

    def test_bare_launch_uses_the_last_output(self):
        self.cmd._done_export = [self.me_dir, 'standalone_fortran']
        options = self.assert_fks_check('-f')
        self.assertTrue(options['force'])

    def test_amcatnlo_interface_routes_it_itself(self):
        """The aMC@NLO do_launch routes the directory, whatever the master
        interface found on the line."""
        amcatnlo_interface.aMCatNLOInterface.do_launch(
            self.cmd, '-f %s' % self.me_dir)
        name, args, _ = self.launched()
        self.assertEqual(name, 'fks_sa')
        self.assertEqual(os.path.realpath(args[1]),
                         os.path.realpath(self.me_dir))
        self.assertEqual(self.cmd.current_interface, 'aMC@NLO')

    def test_amcatnlo_interface_bare_launch(self):
        self.cmd._done_export = [self.me_dir, 'standalone_fortran']
        amcatnlo_interface.aMCatNLOInterface.do_launch(self.cmd, '-f')
        self.assertEqual(self.launched()[0], 'fks_sa')

    def test_output_without_limits(self):
        shutil.rmtree(self.me_dir)
        make_fks_standalone_dir(self.me_dir, limits=False)
        self.assert_fks_check('-f %s' % self.me_dir)

    def test_amcatnlo_output_keeps_the_amcatnlo_launch(self):
        """An aMC@NLO output (no check_sa_fks_mode) is left to aMC@NLO."""
        os.remove(pjoin(self.me_dir, 'SubProcesses', 'check_sa_fks_mode'))
        self.cmd.do_launch('-f %s' % self.me_dir)
        self.assertEqual(self.launched()[0], 'amcatnlo')
        self.assertEqual(self.cmd.current_interface, 'aMC@NLO')


class TestLaunchKeepsTheSession(LaunchTestCase):
    """'launch' of any output leaves the generated process with its interface,
    and a run mode is not taken for a directory of that name."""

    def setUp(self):
        super().setUp()
        patch = mock.patch.object(launch_ext, 'MELauncher',
                                  RecordingLauncher(self.calls, 'madevent'))
        patch.start()
        self.addCleanup(patch.stop)
        self.nlo_dir = self.make_output('NLO_RUN', 'aMCatNLO')

    def make_output(self, name, executable):
        """a directory that find_output_type takes for an aMC@NLO
        (executable='aMCatNLO') or a madevent ('madevent') output"""
        path = pjoin(self.tmpdir, name)
        for sub in ('Cards', 'SubProcesses', 'bin', 'Events'):
            os.makedirs(pjoin(path, sub))
        open(pjoin(path, 'bin', executable), 'w').close()
        with open(pjoin(path, 'SubProcesses', 'procdef_mg5.dat'), 'w') as fsock:
            fsock.write('# Begin PROCESS\np p > t t~ # process\n')
        return path

    def assert_launched(self, line, launcher, path, run_mode=None):
        del self.calls[:]
        self.cmd.do_launch(line)
        name, args, options = self.launched()
        self.assertEqual(name, launcher)
        self.assertEqual(os.path.realpath(args[0]), os.path.realpath(path))
        if run_mode:
            self.assertEqual(options['run_mode'], run_mode)

    def test_nlo_launch_keeps_the_lo_process(self):
        self.cmd.change_principal_cmd('MadGraph')
        for line in ('-f NLO_RUN', 'NLO_RUN -f'):
            with self.subTest(line=line):
                self.assert_launched(line, 'amcatnlo', self.nlo_dir)
                self.assertEqual(self.cmd.current_interface, 'MadGraph')

    def test_lo_launch_keeps_the_nlo_process(self):
        lo_dir = self.make_output('LO_RUN', 'madevent')
        for line in ('-f LO_RUN', 'LO_RUN -f'):
            with self.subTest(line=line):
                self.assert_launched(line, 'madevent', lo_dir)
                self.assertEqual(self.cmd.current_interface, 'aMC@NLO')

    def test_nlo_output_can_be_launched_again(self):
        """With the interface given back, 'launch' without a directory still
        finds the NLO directory launched last."""
        self.cmd.change_principal_cmd('MadGraph')
        self.assert_launched('-f NLO_RUN', 'amcatnlo', self.nlo_dir)
        for line, mode in (('-f', 'auto'), ('-f -n run_02', 'auto'),
                           ('NLO -f', 'NLO'), ('-f LO', 'LO')):
            with self.subTest(line=line):
                self.assert_launched(line, 'amcatnlo', self.nlo_dir, mode)

    def test_run_mode_is_not_a_directory(self):
        lo_dir = self.make_output('NLO', 'madevent')
        os.mkdir(pjoin(self.tmpdir, 'LO'))
        for mode in ('NLO', 'LO'):
            with self.subTest(mode=mode):
                self.cmd._done_export = [self.nlo_dir, 'NLO']
                self.assert_launched('-f %s' % mode, 'amcatnlo',
                                     self.nlo_dir, mode)
        # named first, it is the directory, as before
        self.assert_launched('NLO -f', 'madevent', lo_dir)
        # also after an option if the last output is not an aMC@NLO one
        self.cmd._done_export = [lo_dir, 'madevent']
        self.assert_launched('-f NLO', 'madevent', lo_dir)


class TestFindLaunchDir(unittest.TestCase):
    """madgraph_interface.find_launch_dir: the directory of a launch line."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='fks_sa_find_')
        self.addCleanup(shutil.rmtree, self.tmpdir, True)
        self.cwd = os.getcwd()
        os.chdir(self.tmpdir)
        self.addCleanup(os.chdir, self.cwd)
        for name in ('PROC', 'run_01'):
            os.mkdir(name)
        self.proc = os.path.realpath('PROC')

    def find(self, line):
        return madgraph_interface.find_launch_dir(
            line.split(), [amcatnlo_interface._launch_parser])

    def test_directory_after_options(self):
        for line in ('PROC', 'PROC -f', '-f PROC', '-f -i PROC NLO',
                     '--points=3 PROC', '--points 3 PROC', '-n run_01 PROC',
                     '--name run_01 PROC', '-fn run_01 PROC',
                     '--name=run_01 PROC', '-nrun_01 PROC'):
            with self.subTest(line=line):
                self.assertEqual(self.find(line), self.proc)

    def test_no_directory(self):
        for line in ('', '-f', 'NLO', '-n run_01', '-f -n run_01 NLO'):
            with self.subTest(line=line):
                self.assertIsNone(self.find(line))


class TestFKSStandaloneCardQuestion(unittest.TestCase):
    """The card question of FKSSALauncher (param_card and, for --limits, the
    run_card) has no aMC@NLO run switches."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='fks_sa_cards_')
        self.me_dir = make_fks_standalone_dir(pjoin(self.tmpdir, 'FKS'))
        cards = pjoin(self.me_dir, 'Cards')
        for name in ('param_card.dat', 'param_card_default.dat'):
            shutil.copy(pjoin(root_path, 'input_files', 'restrict_sm.dat'),
                        pjoin(cards, name))
        # as the FKS standalone output writes it: a built-in PDF, whose
        # alpha_s (0.119) is not the one of the param_card (0.118)
        run_card = banner_mod.RunCardNLO()
        run_card['pdlabel'] = 'nn23nlo'
        run_card.write(pjoin(cards, 'run_card.dat'))
        run_card.write(pjoin(cards, 'run_card_default.dat'))
        self.cwd = os.getcwd()
        os.chdir(self.tmpdir)

        self.cmd = master_interface.MasterCmd()
        self.cmd.use_rawinput = False
        self.cmd.me_dir = self.me_dir

    def tearDown(self):
        os.chdir(self.cwd)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_launcher_asks_for_the_run_card(self):
        launcher = launch_ext.FKSSALauncher(self.cmd, self.me_dir,
                                            options=self.cmd.options)
        self.assertEqual(launcher.cards, ['param_card.dat', 'run_card.dat'])

    def alpha_s(self):
        card = param_card_mod.ParamCard(
            pjoin(self.me_dir, 'Cards', 'param_card.dat'))
        return card['sminputs'].get((3,)).value

    def test_question_closes_without_switch(self):
        """Answering the question of 'launch DIR' (here: 'done' from the
        script) runs check_card_consistency, which used to fail with
        KeyError 'switch', and then the check."""
        launcher = launch_ext.FKSSALauncher(self.cmd, self.me_dir,
                                            options=self.cmd.options)
        self.cmd.inputfile = iter(['done'])
        with mock.patch.object(
                common_run_interface.AskforEditCard, 'check_card_consistency',
                autospec=True,
                side_effect=common_run_interface.AskforEditCard.
                check_card_consistency) as check, \
                mock.patch.object(launcher, 'launch_program') as program:
            launcher.run()
        self.assertTrue(check.called)
        question = check.call_args[0][0]
        self.assertNotIn('switch', question.opt)
        self.assertIsInstance(question.run_card, banner_mod.RunCardNLO)
        self.assertTrue(program.called)

    def test_question_keeps_the_alpha_s_of_launch_f(self):
        """'launch DIR' + 'done' leaves the cards as 'launch -f DIR' does:
        the param_card keeps its alpha_s, so both give the same check."""
        launcher = launch_ext.FKSSALauncher(self.cmd, self.me_dir,
                                            options=self.cmd.options)
        self.cmd.inputfile = iter(['done'])
        with mock.patch.object(launcher, 'launch_program'):
            launcher.run()
        self.assertEqual(self.alpha_s(), 0.118)

    def test_other_questions_take_the_alpha_s_of_the_pdf(self):
        """Control: without that option the question sets the alpha_s of
        the PDF, which is what the FKS check must not get."""
        self.cmd.inputfile = iter(['done'])
        common_run_interface.CommonRunCmd.ask_edit_card_static(
            ['param_card.dat', 'run_card.dat'], mode='fixed', timeout=0,
            ask=self.cmd.ask, force=False)
        self.assertEqual(self.alpha_s(), 0.119)


if __name__ == '__main__':
    unittest.main()

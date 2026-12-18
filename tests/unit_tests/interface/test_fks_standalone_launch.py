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

import madgraph.interface.amcatnlo_interface as amcatnlo_interface
import madgraph.interface.common_run_interface as common_run_interface
import madgraph.interface.launch_ext_program as launch_ext
import madgraph.interface.master_interface as master_interface
import madgraph.various.banner as banner_mod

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


class TestFKSStandaloneLaunchRouting(unittest.TestCase):
    """'launch' of an FKS standalone output with the aMC@NLO interface in
    charge must run FKSSALauncher, never the aMC@NLO launch."""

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
        self.assertEqual(self.cmd.current_interface, 'MadGraph')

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
        run_card = banner_mod.RunCardNLO()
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

    def test_question_closes_without_switch(self):
        """Answering the question (here: 'done' from the script) runs
        check_card_consistency, which used to fail with KeyError 'switch'."""
        self.cmd.inputfile = iter(['done'])
        with mock.patch.object(
                common_run_interface.AskforEditCard, 'check_card_consistency',
                autospec=True,
                side_effect=common_run_interface.AskforEditCard.
                check_card_consistency) as check:
            common_run_interface.CommonRunCmd.ask_edit_card_static(
                ['param_card.dat', 'run_card.dat'], mode='fixed', timeout=0,
                ask=self.cmd.ask, force=False)
        self.assertTrue(check.called)
        question = check.call_args[0][0]
        self.assertNotIn('switch', question.opt)
        self.assertIsInstance(question.run_card, banner_mod.RunCardNLO)


if __name__ == '__main__':
    unittest.main()

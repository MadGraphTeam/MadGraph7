################################################################################
#
# Copyright (c) 2026 The MadGraph5_aMC@NLO Development team and Contributors
#
# This file is a part of the MadGraph5_aMC@NLO project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph5_aMC@NLO license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""`launch` on an mg7 output.

The mg7 branch of :meth:`MadGraphCmd.do_launch` used to shell out to
``bin/generate_events`` and guess, from a hand-written prefix list, which of the
lines following ``launch`` in the user's command file belonged to the run. It
now builds the run interface in process and registers it through
``define_child_cmd_interface``, exactly like a madevent output, so the run reads
MG5's own script and hands back what it does not understand.

The wiring tests here stub the launcher module, so they run without a compiled
madspace; the tests that exercise the real :class:`MG7Cmd` are skipped when
madspace is not installed.
"""

from __future__ import absolute_import

import logging
import multiprocessing
import json
import os
import shutil
import subprocess
import sys
import tempfile
import copy
import types
import unittest
from unittest import mock

import madgraph
import madgraph.interface.extended_cmd as ext_cmd
import madgraph.interface.master_interface as mgcmd
from madgraph.mg7 import bootstrap as mg7_bootstrap
import madgraph.various.banner as bannermod

LAUNCH_MODULE = 'madgraph.mg7.launch'
_MG_ROOT = str(mg7_bootstrap.MG_ROOT)


def make_mg7_dir(root):
    """The minimum that makes find_output_type() answer 'mg7'."""
    os.makedirs(os.path.join(root, 'SubProcesses'))
    os.makedirs(os.path.join(root, 'Cards'))
    with open(os.path.join(root, 'Cards', 'run_card.toml'), 'w') as stream:
        stream.write('[output]\nrun_name = "run"\n')
    return root


class FakeMG7Cmd(ext_cmd.Cmd):
    """Stands in for the real MG7Cmd: records what it was asked to run."""

    def __init__(self, me_dir='.', options=None):
        super(FakeMG7Cmd, self).__init__()
        self.me_dir = me_dir
        # the real MG7Cmd layers these over the output's own configuration;
        # keep the raw argument so the wiring can be checked
        self.raw_options = options
        self.options = options or {}
        self.commands = []
        self.raise_on_run = None

    def do_generate_events(self, line):
        self.commands.append(line)
        if self.raise_on_run is not None:
            raise self.raise_on_run

    def do_quit(self, line):
        self.commands.append('quit')
        return True


class MG7LaunchWiringTest(unittest.TestCase):
    """do_launch's mg7 branch: what it builds and what it hands the child."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.me_dir = make_mg7_dir(os.path.join(self.tmpdir.name, 'PROC'))

        self.cmd = mgcmd.MasterCmd()
        self.cmd.use_rawinput = False
        # MasterCmd reads the checkout's input/mg7_configuration.txt, and
        # crash_on_error decides whether an error inside the run stops MG5:
        # pin the shipped default so a developer's own setting cannot change
        # what these tests see. The tests that need it set it themselves.
        self.cmd.options['crash_on_error'] = False

        # MG5's error handling writes a 'debug' file into the working
        # directory; keep that (and anything else a test provokes) inside the
        # temporary directory instead of the checkout.
        self._saved_cwd = os.getcwd()
        os.chdir(self.tmpdir.name)

        # Stub the launcher module: importing the real one needs madspace.
        self.built = []
        stub = types.ModuleType(LAUNCH_MODULE)

        def MG7Cmd(me_dir='.', options=None):
            child = FakeMG7Cmd(me_dir, options)
            self.built.append(child)
            return child

        stub.MG7Cmd = MG7Cmd
        self.stub = stub
        self._saved_module = sys.modules.get(LAUNCH_MODULE)
        sys.modules[LAUNCH_MODULE] = stub
        # `from pkg import launch` resolves through the parent package's
        # attribute when the real module has already been imported (which
        # MG7CmdTest does), so sys.modules alone is not enough to stub it.
        import madgraph.mg7 as mg7_pkg
        self.mg7_pkg = mg7_pkg
        self._saved_attr = getattr(mg7_pkg, 'launch', None)
        mg7_pkg.launch = stub

        # Never run the real madspace bootstrap from a unit test.
        self.bootstrap_calls = []
        self.bootstrap_jobs = []
        self._saved_ensure = mg7_bootstrap.ensure_madspace

        def fake_ensure(interactive=None, jobs=None):
            self.bootstrap_calls.append(interactive)
            self.bootstrap_jobs.append(jobs)

        mg7_bootstrap.ensure_madspace = fake_ensure

    def tearDown(self):
        mg7_bootstrap.ensure_madspace = self._saved_ensure
        if self._saved_module is None:
            sys.modules.pop(LAUNCH_MODULE, None)
        else:
            sys.modules[LAUNCH_MODULE] = self._saved_module
        if self._saved_attr is None:
            del self.mg7_pkg.launch
        else:
            self.mg7_pkg.launch = self._saved_attr
        os.chdir(self._saved_cwd)
        self.tmpdir.cleanup()

    def launch(self, line, script_lines=()):
        """Run `launch <line>` with ``script_lines`` following it in the file."""
        self.cmd.inputfile = iter(list(script_lines))
        self.cmd.do_launch('%s %s' % (self.me_dir, line) if line else self.me_dir)
        return self.built[-1] if self.built else None

    # -- the bug this change fixes ------------------------------------------
    def test_set_line_is_left_for_the_question_not_scavenged(self):
        """The lines after `launch` must stay in MG5's inputfile.

        The subprocess branch consumed every following line that did not start
        with one of a fixed list of MG5 keywords -- `set` deliberately among the
        consumed ones -- and piped them to the child's stdin. An MG5-level
        `set gauge Feynman` after `launch` was therefore swallowed with no
        message from either side. In process the child shares MG5's inputfile,
        so nothing is consumed up front.
        """
        remaining = ['set nevents 500\n', 'set gauge Feynman\n']
        self.launch('', remaining)
        # the child was handed the *same* iterator, still holding both lines
        child = self.built[-1]
        self.assertIs(child.inputfile, self.cmd.inputfile)
        self.assertEqual([l.strip() for l in child.inputfile],
                         ['set nevents 500', 'set gauge Feynman'])

    def test_child_is_registered_with_mg5(self):
        """define_child_cmd_interface is what gives the child MG5's script."""
        self.launch('')
        child = self.built[-1]
        self.assertIs(child.mother, self.cmd)
        self.assertIs(self.cmd.child, child)

    def test_child_runs_generate_events_then_quits(self):
        child = self.launch('')
        # do_generate_events is handed the arguments, so a bare launch is ''
        self.assertEqual(child.commands, ['', 'quit'])

    def test_me_dir_and_options_are_passed(self):
        child = self.launch('')
        # check_launch normalises the path with realpath
        self.assertEqual(child.me_dir, os.path.realpath(self.me_dir))
        self.assertIs(child.raw_options, self.cmd.options)

    # -- launch options, all of which the subprocess branch dropped ---------
    def test_force_flag_is_forwarded(self):
        child = self.launch('-f')
        self.assertEqual(child.commands[0], '-f')

    def test_run_name_is_forwarded(self):
        child = self.launch('-n myrun')
        self.assertEqual(child.commands[0], '--name=myrun')

    def test_laststep_is_forwarded(self):
        child = self.launch('--laststep=parton')
        self.assertEqual(child.commands[0], '--laststep=parton')

    def test_options_combine(self):
        child = self.launch('-f -n myrun --laststep=parton')
        self.assertEqual(child.commands[0],
                         '-f --name=myrun --laststep=parton')

    def test_interactive_hands_over_the_prompt(self):
        """`launch -i` must give the user the child's own command loop."""
        self.cmd.inputfile = iter([])
        self.cmd.do_launch('%s -i' % self.me_dir)
        child = self.built[-1]
        self.assertIs(self.cmd.child, child)
        # not driven with a canned command: the user drives it
        self.assertEqual(child.commands, [])

    # -- interrupts ---------------------------------------------------------
    def interrupted_launch(self):
        """Stub a child whose run is interrupted by Ctrl-C; return the list
        that records its stop_on_keyboard_stop calls."""
        stopped = []

        def MG7Cmd(me_dir='.', options=None):
            child = FakeMG7Cmd(me_dir, options)
            child.raise_on_run = KeyboardInterrupt()
            child.stop_on_keyboard_stop = lambda: stopped.append(True)
            self.built.append(child)
            return child

        self.stub.MG7Cmd = MG7Cmd
        self.cmd.inputfile = iter([])
        return stopped

    def test_keyboard_interrupt_reaches_the_error_handling(self):
        """Ctrl-C used to be swallowed by `except KeyboardInterrupt: pass`.

        Going through the child's run_cmd means it now reaches the standard
        cmd error handling, exactly as a madevent run does: the child's
        stop_on_keyboard_stop runs (that is where a run cleans up its jobs)
        and the child is still closed. With the default crash_on_error the
        interrupt stops the run, not MG5 -- the same as for madevent.
        """
        stopped = self.interrupted_launch()
        self.cmd.do_launch(self.me_dir)
        self.assertEqual(stopped, [True])
        self.assertEqual(self.built[-1].commands, ['', 'quit'])

    def test_keyboard_interrupt_is_not_reported_as_a_bug(self):
        """Ctrl-C is the user's choice: no bug report and no debug file."""
        self.interrupted_launch()
        with self.assertLogs(level='DEBUG') as logs:
            self.cmd.do_launch(self.me_dir)
        text = '\n'.join(logs.output)
        self.assertNotIn('report this bug', text)
        self.assertFalse(any(r.levelno >= logging.CRITICAL for r in logs.records))
        self.assertFalse(os.path.exists(os.path.join(self.tmpdir.name, 'debug')))

    def test_keyboard_interrupt_moves_back_to_the_start_directory(self):
        """A command interrupted after a chdir must not leave the shell
        there, or the next command resolves relative paths wrongly."""
        start = os.getcwd()
        cmd = FakeMG7Cmd(self.me_dir)
        cmd.stop_on_keyboard_stop = lambda: None
        subdir = os.path.join(self.tmpdir.name, 'sub')
        os.mkdir(subdir)

        def interrupted(line):
            os.chdir(subdir)
            raise KeyboardInterrupt()

        cmd.do_generate_events = interrupted
        with self.assertLogs(level='DEBUG'):
            cmd.onecmd('generate_events')
        self.assertEqual(os.getcwd(), start)

    def test_keyboard_interrupt_with_crash_on_error_stops_mg5(self):
        """With crash_on_error = True the interrupt ends MG5, after the run
        has had its stop_on_keyboard_stop."""
        self.cmd.options['crash_on_error'] = True
        stopped = self.interrupted_launch()
        self.assertRaises(SystemExit, self.cmd.do_launch, self.me_dir)
        self.assertEqual(stopped, [True])

    # -- the environment the subprocess branch used to build ---------------
    def test_environment_is_exported_in_process(self):
        """MADGRAPH_HEPTOOLS_DIR / LHAPDF_DATA_PATH / MADGRAPH_LHAPDF_CONFIG
        used to be put in the subprocess env; in process they have to reach
        os.environ, which is the only channel the tools the run shells out to
        (the madspace build, the real LHAPDF library) can read."""
        saved = {k: os.environ.get(k) for k in
                 ('MADGRAPH_HEPTOOLS_DIR', 'LHAPDF_DATA_PATH',
                  'MADGRAPH_LHAPDF_CONFIG')}
        for key in saved:
            os.environ.pop(key, None)
        try:
            self.cmd.options['heptools_install_dir'] = self.tmpdir.name
            self.cmd.setup_mg7_environment()
            self.assertEqual(os.environ.get('MADGRAPH_HEPTOOLS_DIR'),
                             os.path.abspath(self.tmpdir.name))
        finally:
            for key, value in saved.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value

    def test_bootstrap_is_told_the_interactivity_explicitly(self):
        """The bootstrap must not guess from sys.argv/sys.stdin in process."""
        self.launch('')
        self.assertEqual(self.bootstrap_calls, [False])

        self.bootstrap_calls[:] = []
        self.cmd.use_rawinput = True
        self.cmd.inputfile = iter([])
        self.cmd.do_launch(self.me_dir)
        self.assertEqual(self.bootstrap_calls, [True])

    def test_bootstrap_gets_nb_core_for_the_madspace_build(self):
        """A source build of madspace is only parallel when it is told how many
        jobs it may use, so the launch path must pass MG5's nb_core on."""
        self.cmd.do_set('nb_core 3 --no_save')
        self.launch('')
        self.assertEqual(self.bootstrap_jobs, [3])

        # `set nb_core None` resolves to the machine's core count
        self.bootstrap_jobs[:] = []
        self.cmd.do_set('nb_core None --no_save')
        self.launch('')
        self.assertEqual(self.bootstrap_jobs,
                         [multiprocessing.cpu_count()])


class MG7BootstrapTest(unittest.TestCase):
    """The one-off madspace install that used to be a launch.py import side
    effect."""

    def setUp(self):
        self.saved = (mg7_bootstrap.INSTALL_DIR, mg7_bootstrap.MADSPACE_DIR,
                      subprocess.run)
        self.tmpdir = tempfile.TemporaryDirectory()

    def tearDown(self):
        (mg7_bootstrap.INSTALL_DIR, mg7_bootstrap.MADSPACE_DIR,
         subprocess.run) = self.saved
        sys.path[:] = [p for p in sys.path if self.tmpdir.name not in p]
        self.tmpdir.cleanup()

    def point_at_empty_install(self):
        from pathlib import Path
        root = Path(self.tmpdir.name)
        mg7_bootstrap.MADSPACE_DIR = root / 'madspace'
        mg7_bootstrap.INSTALL_DIR = root / 'madspace' / 'install'
        return root

    def record_runs(self):
        calls = []

        def fake_run(cmd, **opts):
            calls.append((cmd, opts))
            return types.SimpleNamespace(returncode=0)

        subprocess.run = fake_run
        return calls

    @staticmethod
    def quiet():
        """The bootstrap narrates the install on stdout; keep it out of the
        test output."""
        import contextlib
        import io
        return contextlib.redirect_stdout(io.StringIO())

    def test_no_install_when_already_present(self):
        root = self.point_at_empty_install()
        (root / 'madspace' / 'install' / 'madspace').mkdir(parents=True)
        calls = self.record_runs()
        with self.quiet():
            mg7_bootstrap.ensure_madspace(interactive=False)
        self.assertEqual(calls, [])
        self.assertIn(str(mg7_bootstrap.INSTALL_DIR), sys.path)

    def test_non_interactive_install_is_unattended(self):
        self.point_at_empty_install()
        calls = self.record_runs()
        with self.quiet():
            mg7_bootstrap.ensure_madspace(interactive=False)
        self.assertEqual(len(calls), 1)
        cmd, opts = calls[0]
        self.assertIn('--source', cmd)
        self.assertIn('--yes', cmd)
        # must not eat the caller's stdin, which carries the run's script
        self.assertEqual(opts['stdin'], subprocess.DEVNULL)

    def test_jobs_is_forwarded_to_the_installer(self):
        """Without a job count the installer's cmake build falls back to a
        serial make whenever ninja is missing."""
        self.point_at_empty_install()
        calls = self.record_runs()
        with self.quiet():
            mg7_bootstrap.ensure_madspace(interactive=False, jobs=4)
        cmd, _ = calls[0]
        self.assertIn('-j', cmd)
        self.assertEqual(cmd[cmd.index('-j') + 1], '4')

    def test_no_jobs_leaves_the_installer_default(self):
        self.point_at_empty_install()
        calls = self.record_runs()
        with self.quiet():
            mg7_bootstrap.ensure_madspace(interactive=False)
        cmd, _ = calls[0]
        self.assertNotIn('-j', cmd)

    def test_interactive_install_keeps_the_terminal(self):
        self.point_at_empty_install()
        calls = self.record_runs()
        with self.quiet():
            mg7_bootstrap.ensure_madspace(interactive=True)
        cmd, opts = calls[0]
        self.assertNotIn('--yes', cmd)
        self.assertIsNone(opts['stdin'])

    def test_explicit_interactivity_ignores_sys_argv(self):
        """In process, sys.argv is MG5's command line, not the run's: a `-f`
        meant for `mg5_aMC -f` must not be read as this run's force flag."""
        self.point_at_empty_install()
        calls = self.record_runs()
        saved_argv = sys.argv
        sys.argv = ['mg5_aMC', '-f']
        try:
            with self.quiet():
                mg7_bootstrap.ensure_madspace(interactive=True)
        finally:
            sys.argv = saved_argv
        cmd, opts = calls[0]
        self.assertNotIn('--yes', cmd)

    def test_drop_install_path_leaves_no_shadowing_entry(self):
        """The install dir also holds madspace's build dependencies (yaml,
        packaging, pathspec, ...), so leaving it on sys.path would shadow the
        caller's copies for the rest of what is now MG5's own session."""
        root = self.point_at_empty_install()
        (root / 'madspace' / 'install' / 'madspace').mkdir(parents=True)
        calls = self.record_runs()
        mg7_bootstrap.ensure_madspace(interactive=False)
        self.assertIn(str(mg7_bootstrap.INSTALL_DIR), sys.path)
        mg7_bootstrap.drop_install_path()
        self.assertNotIn(str(mg7_bootstrap.INSTALL_DIR), sys.path)
        self.assertEqual(calls, [])

    def test_failure_is_reported(self):
        self.point_at_empty_install()

        def failing_run(cmd, **opts):
            return types.SimpleNamespace(returncode=1)

        subprocess.run = failing_run
        with self.quiet():
            self.assertRaises(RuntimeError,
                              mg7_bootstrap.ensure_madspace, interactive=False)


class MadspaceInstallCommandTest(unittest.TestCase):
    """`install madspace` at the MG5 prompt: it runs madspace/install.py."""

    def setUp(self):
        self.cmd = mgcmd.MasterCmd()

    def installer_args(self, line):
        with mock.patch('subprocess.run') as run:
            run.return_value.returncode = 0
            self.cmd.do_install(line)
        return [str(a) for a in run.call_args[0][0]]

    def test_a_failing_installer_is_an_error(self):
        """A failed madspace/madtrex install.py (e.g. madtrex without
        madspace) is reported at the prompt, not passed over silently."""
        with mock.patch('subprocess.run') as run:
            run.return_value.returncode = 1
            with self.assertRaises(madgraph.InvalidCmd) as ctx:
                self.cmd.do_install('madtrex --yes')
        self.assertIn('install madtrex failed', str(ctx.exception))

    def test_nb_core_is_forwarded_as_the_job_count(self):
        """Without it the installer's cmake build is serial whenever ninja is
        missing, whatever nb_core says."""
        self.cmd.do_set('nb_core 5 --no_save')
        args = self.installer_args('madspace --source -y')
        self.assertIn('install.py', args[1])
        self.assertEqual(args[-2:], ['-j', '5'])

    def test_unset_nb_core_uses_every_core(self):
        self.cmd.do_set('nb_core None --no_save')
        args = self.installer_args('madspace --source -y')
        self.assertEqual(args[-2:], ['-j', str(multiprocessing.cpu_count())])

    def test_an_explicit_job_count_is_left_alone(self):
        self.cmd.do_set('nb_core 5 --no_save')
        for line in ('madspace --source -j 2', 'madspace --source -j2',
                     'madspace --source --jobs=2'):
            args = self.installer_args(line)
            self.assertEqual(len([a for a in args if a.startswith('-j')
                                  or a.startswith('--jobs')]), 1, args)
            self.assertNotIn('5', args)

    def test_pyamplicol_runs_its_own_installer(self):
        self.cmd.do_set('nb_core 3 --no_save')
        args = self.installer_args('pyamplicol --source -y')
        self.assertTrue(args[1].endswith(os.path.join('pyamplicol', 'install.py')))
        self.assertEqual(args[2:], ['--source', '-y', '-j', '3'])

    def test_madtrex_runs_its_own_installer(self):
        """`install madtrex` runs madtrex/install.py (not madspace's), with
        the same job-count forwarding."""
        self.cmd.do_set('nb_core 5 --no_save')
        args = self.installer_args('madtrex --yes --clean')
        self.assertEqual(os.path.basename(os.path.dirname(args[1])), 'madtrex')
        self.assertTrue(args[1].endswith('install.py'))
        self.assertEqual(args[2:], ['--yes', '--clean', '-j', '5'])


@unittest.skipUnless(mg7_bootstrap.madspace_is_installed(),
                     'madspace is not installed')
class MG7CmdTest(unittest.TestCase):
    """The real run interface (needs a compiled madspace to import)."""

    def setUp(self):
        from madgraph.mg7 import launch as mg7_launch
        self.launch = mg7_launch
        self.tmpdir = tempfile.TemporaryDirectory()
        self.me_dir = make_mg7_dir(os.path.join(self.tmpdir.name, 'PROC'))

    def tearDown(self):
        self.tmpdir.cleanup()

    def make_cmd(self):
        return self.launch.MG7Cmd(me_dir=self.me_dir)

    def test_option_parsing(self):
        cmd = self.make_cmd()
        none = {'reweight_card': None, 'reweight_backend': None}
        self.assertEqual(cmd._parse_run_options('-f'),
                         dict(none, force=True, name='', laststep=''))
        self.assertEqual(cmd._parse_run_options('--name=abc')['name'], 'abc')
        self.assertEqual(cmd._parse_run_options('--laststep=parton')['laststep'],
                         'parton')
        self.assertEqual(
            cmd._parse_run_options('-f --name=abc --laststep=parton'),
            dict(none, force=True, name='abc', laststep='parton'))
        # space-separated forms, as typed at the MG7> prompt
        self.assertEqual(cmd._parse_run_options('-n abc'),
                         dict(none, force=False, name='abc', laststep=''))
        opts = cmd._parse_run_options('--reweight=rw.dat --reweight-backend madtrex')
        self.assertEqual((opts['reweight_card'], opts['reweight_backend']),
                         ('rw.dat', 'madtrex'))
        opts = cmd._parse_run_options('--reweight rw.dat --reweight-backend=classic')
        self.assertEqual((opts['reweight_card'], opts['reweight_backend']),
                         ('rw.dat', 'classic'))
        self.assertEqual(cmd._parse_run_options('-s parton')['laststep'],
                         'parton')
        # a bare word is the run name
        self.assertEqual(cmd._parse_run_options('myrun')['name'], 'myrun')

    def test_crash_on_error_is_inherited_from_mg5(self):
        """The options are filtered down to the launcher's tool paths, which
        used to drop crash_on_error: a crash inside an mg7 launch then went
        back to the prompt and MG5 exited 0, even with crash_on_error True."""
        cmd = self.launch.MG7Cmd(me_dir=self.me_dir,
                                 options={'crash_on_error': True})
        self.assertIs(cmd.options['crash_on_error'], True)
        cmd = self.launch.MG7Cmd(me_dir=self.me_dir,
                                 options={'crash_on_error': 'never'})
        self.assertEqual(cmd.options['crash_on_error'], 'never')
        self.assertNotIn('crash_on_error', self.make_cmd().options)

    def test_laststep_parton_switches_every_tool_off(self):
        cmd = self.make_cmd()
        switch = {'shower': 'Pythia8', 'madspin': 'ON', 'reweight': 'OFF'}
        out = cmd._apply_laststep(switch, {'laststep': 'parton'})
        self.assertEqual(out, {'shower': 'OFF', 'madspin': 'OFF',
                               'reweight': 'OFF'})

    def test_laststep_empty_leaves_the_switch_alone(self):
        cmd = self.make_cmd()
        switch = {'shower': 'Pythia8'}
        self.assertEqual(cmd._apply_laststep(switch, {'laststep': ''}), switch)

    def output_format(self, switch, initial='compact_npy'):
        """Run force_lhe_output_if_needed on a run_card asking for `initial`
        and return the format the run ends up with."""
        path = os.path.join(self.me_dir, 'Cards', 'run_card.toml')
        with open(path, 'w') as stream:
            stream.write('[output]\nrun_name = "run"\n'
                         'output_format = "%s"\n' % initial)
        cwd = os.getcwd()
        os.chdir(self.me_dir)
        try:
            self.launch.force_lhe_output_if_needed(switch)
        finally:
            os.chdir(cwd)
        from madgraph.various.banner import RunCardMG7
        return RunCardMG7(path, consistency=False)['output']['output_format']

    def test_post_processing_forces_the_lhe_output(self):
        """the npy formats carry no event record a shower could read"""
        self.assertEqual(self.output_format({'shower': 'Pythia8'}), 'lhe')
        self.assertEqual(self.output_format({'madspin': 'ON'},
                                            initial='lhe_npy'), 'lhe')

    # -- the MADatLO.HwU switch ---------------------------------------------
    class FakeHistograms:
        """Stands in for the madspace EventHistograms of a finished run."""

        JSON = ('[{"name": "jet-pt", "min": 0.0, "max": 100.0, '
                '"bin_count": 2, "bin_values": [0.0, 1.0, 2.0, 0.0], '
                '"bin_errors": [0.0, 0.1, 0.2, 0.0], "weights": []}]')

        def to_json(self, systematics=None):
            return self.JSON

    def hwu_writer(self, write_hwu):
        """A MadgraphProcess reduced to what write_hwu() looks at."""
        from madgraph.various.banner import RunCardMG7
        process = self.launch.MadgraphProcess.__new__(self.launch.MadgraphProcess)
        process.run_card = RunCardMG7()
        process.run_card['histograms.write_hwu'] = write_hwu
        process.run_path = self.me_dir
        process.systematics = None
        return process

    def hwu_path(self):
        return os.path.join(self.me_dir, self.launch.MadgraphProcess.hwu_file_name)

    def test_hwu_is_off_by_default(self):
        """the same numbers are in info.json: the second file is opt-in"""
        self.assertIs(self.launch.MadgraphProcess.__new__(
            self.launch.MadgraphProcess).__class__, self.launch.MadgraphProcess)
        from madgraph.various.banner import RunCardMG7
        self.assertIs(RunCardMG7()['histograms.write_hwu'], False)
        process = self.hwu_writer(False)
        process.write_hwu(self.FakeHistograms())
        self.assertFalse(os.path.exists(self.hwu_path()))

    def test_hwu_is_written_when_asked(self):
        process = self.hwu_writer(True)
        process.write_hwu(self.FakeHistograms())
        with open(self.hwu_path()) as stream:
            text = stream.read()
        self.assertIn('<histogram> 2 "jet-pt', text)
        self.assertTrue(text.startswith('##& xmin & xmax'))

    def test_no_histograms_no_file(self):
        """nothing to write when [histograms] is empty, switch or no switch"""
        process = self.hwu_writer(True)
        process.write_hwu(None)
        self.assertFalse(os.path.exists(self.hwu_path()))

    # -- the Events/<run>/plots switch --------------------------------------
    def plot_maker(self, make_plots):
        from madgraph.various.banner import RunCardMG7
        process = self.launch.MadgraphProcess.__new__(self.launch.MadgraphProcess)
        process.run_card = RunCardMG7()
        process.run_card['histograms.make_plots'] = make_plots
        process.run_path = self.me_dir
        process.systematics = None
        return process

    def plot_dir(self):
        return os.path.join(self.me_dir,
                            self.launch.MadgraphProcess.plot_dir_name)

    def test_plots_are_on_by_default(self):
        from madgraph.various.banner import RunCardMG7
        self.assertIs(RunCardMG7()['histograms.make_plots'], True)

    def test_plots_can_be_switched_off(self):
        process = self.plot_maker(False)
        process.make_plots(self.FakeHistograms())
        self.assertFalse(os.path.exists(self.plot_dir()))

    def test_no_histograms_no_plot_directory(self):
        process = self.plot_maker(True)
        process.make_plots(None)
        self.assertFalse(os.path.exists(self.plot_dir()))

    def test_missing_matplotlib_does_not_fail_the_run(self):
        """the numbers are in info.json: a run without the backend carries on"""
        from madgraph.mg7 import plots
        saved = plots._pyplot

        def no_matplotlib():
            raise plots.BackendMissing("No module named 'matplotlib'")

        plots._pyplot = no_matplotlib
        try:
            process = self.plot_maker(True)
            process.make_plots(self.FakeHistograms())   # must not raise
        finally:
            plots._pyplot = saved
        self.assertFalse(os.path.exists(self.plot_dir()))

    # -- "set histograms ..." in the launch question ------------------------
    def histogram_selector(self, card_text=None):
        """An MG7Selector reduced to what do_set needs, on this output's card."""
        from madgraph.various.banner import RunCardMG7
        path = os.path.join(self.me_dir, 'Cards', 'run_card.toml')
        default_path = os.path.join(self.me_dir, 'Cards',
                                    'run_card_default.toml')
        card = RunCardMG7()
        card.dynamic_sections['histograms'].update({
            'jet_1-pt': {'min': 0., 'max': 500., 'bin_count': 50},
            'sqrt_s': {'min': 0., 'max': 2000., 'bin_count': 50},
        })
        card.write(path)
        card.write(default_path)
        cwd = os.getcwd()
        os.chdir(self.me_dir)
        try:
            selector_class, _ = self.launch.build_selector_cmd()
        finally:
            os.chdir(cwd)
        obj = selector_class.__new__(selector_class)
        obj.run_card = RunCardMG7(path, consistency=False)
        obj.paths = {'run_default': default_path}
        obj.modified_card = set()
        return obj

    def test_mlm_sample_showers_with_pythia8_by_default(self):
        """An MLM merged sample double counts without the matched shower:
        the launch question selects Pythia8 for it when Pythia8 is there.
        Pythia8 also comes first among the showers."""
        from madgraph.various.banner import RunCardMG7
        path = os.path.join(self.me_dir, 'Cards', 'run_card.toml')
        cwd = os.getcwd()
        os.chdir(self.me_dir)
        try:
            selector_class, _ = self.launch.build_selector_cmd()
        finally:
            os.chdir(cwd)

        def selector(card, modules):
            card.write(path)
            obj = selector_class.__new__(selector_class)
            obj.me_dir = self.me_dir
            obj.available_module = set(modules)
            obj.switch = {}
            return obj

        def default_shower(card, modules):
            obj = selector(card, modules)
            obj.set_default_shower()
            return obj.switch['shower']

        card = RunCardMG7()
        self.assertEqual(default_shower(card, {'PY8'}), 'OFF')
        card.set('scale.dynamical_scale_choice', 'mlm')
        card.set('merging.xqcut', 30.)
        self.assertEqual(default_shower(card, {'PY8'}), 'Pythia8')
        self.assertEqual(default_shower(card, {'PY6'}), 'OFF')
        self.assertEqual(default_shower(card, set()), 'Not Avail.')
        self.assertEqual(selector(card, {'PY6', 'PY8'}).get_allowed_shower(),
                         ['Pythia8', 'Pythia6', 'OFF'])

    def test_set_histograms_off_removes_them_all(self):
        obj = self.histogram_selector()
        self.assertTrue(obj.run_card['histograms'])
        obj.do_set('histograms OFF')
        self.assertEqual(dict(obj.run_card['histograms']), {})
        self.assertIn('run', obj.modified_card)

    def test_set_histograms_default_puts_them_back(self):
        obj = self.histogram_selector()
        obj.do_set('histograms off')
        obj.do_set('histograms default')
        self.assertIn('jet_1-pt', obj.run_card['histograms'])

    def test_set_histograms_rejects_anything_else(self):
        """a value that is not OFF/default leaves the section alone"""
        obj = self.histogram_selector()
        before = dict(obj.run_card['histograms'])
        obj.do_set('histograms 42')
        self.assertEqual(dict(obj.run_card['histograms']), before)
        self.assertNotIn('run', obj.modified_card)

    # -- "set <madevent cut name> ..." in the launch question ---------------
    def cut_selector(self):
        """histogram_selector() whose generic editor must not be reached: it
        is what answered "WARNING: invalid set command mmll 200"."""
        obj = self.histogram_selector()
        generic = mock.patch.object(type(obj).__mro__[1], 'do_set')
        self.generic_do_set = generic.start()
        self.addCleanup(generic.stop)
        return obj

    def test_set_madevent_cut_names(self):
        """set mmll/mmllmax/... edit the [cuts] entry from_LO maps them to"""
        obj = self.cut_selector()
        obj.do_set('mmll 200')
        self.assertEqual(dict(obj.run_card['cuts']['lepton-sfos_pair_mass']),
                         {'min': 200.0})
        self.assertIn('run', obj.modified_card)
        obj.do_set('run_card mmllmax 2*100+100')
        self.assertEqual(dict(obj.run_card['cuts']['lepton-sfos_pair_mass']),
                         {'min': 200.0, 'max': 300.0})
        obj.do_set('mmll 0')
        obj.do_set('mmllmax -1')
        self.assertNotIn('lepton-sfos_pair_mass', obj.run_card['cuts'])
        # sqrt_s is also a histogram name: only the cut moves
        obj.do_set('dsqrt_shat 500')
        self.assertEqual(dict(obj.run_card['cuts']['sqrt_s']), {'min': 500.0})
        self.assertEqual(dict(obj.run_card['histograms']['sqrt_s']),
                         {'min': 0., 'max': 2000., 'bin_count': 50})
        self.generic_do_set.assert_not_called()

    def test_set_madevent_gridpack_raises_train_batches(self):
        """set gridpack true (madevent name of save_gridpack) acts like
        set save_gridpack true"""
        obj = self.cut_selector()
        obj.do_set('gridpack true')
        self.assertTrue(obj.run_card['gridpack.save_gridpack'])
        self.assertEqual(obj.run_card['madnis.train_batches'], 10000)
        obj.do_set('gridpack false')
        self.assertEqual(obj.run_card['madnis.train_batches'], 1000)
        self.generic_do_set.assert_not_called()

    def test_set_madevent_cut_name_rejects_non_numbers(self):
        obj = self.cut_selector()
        before = dict(obj.run_card['cuts'])
        obj.do_set('ptj abc')
        self.assertEqual(dict(obj.run_card['cuts']), before)
        self.assertNotIn('run', obj.modified_card)
        self.generic_do_set.assert_not_called()

    def test_set_madevent_scale_and_pdg_names(self):
        """the integer scale/strategy codes, maxjetflavor and the per-pdg
        cuts are translated. The generic editor aborted a launch script on
        the integer codes."""
        obj = self.cut_selector()
        obj.do_set('dynamical_scale_choice 1')
        self.assertEqual(obj.run_card['scale']['dynamical_scale_choice'],
                         'transverse_energy')
        obj.do_set('dynamical_scale_choice 0')     # no equivalent: kept
        self.assertEqual(obj.run_card['scale']['dynamical_scale_choice'],
                         'transverse_energy')
        obj.do_set('sde_strategy 2')
        self.assertEqual(obj.run_card['phasespace']['sde_strategy'], 'denominators')
        obj.do_set('maxjetflavor 5')
        self.assertIn(5, obj.run_card['multiparticles']['jet'])
        obj.do_set('pt_min_pdg {6: 100}')
        self.assertEqual(dict(obj.run_card['cuts']['pdg6-pt']), {'min': 100.0})
        self.assertIn('run', obj.modified_card)
        self.generic_do_set.assert_not_called()

    def test_set_mlm_shortcut_and_jet_radius(self):
        """set mlm madevent turns on MLM merging with madevent's clustering
        options, set mlm mg7 goes back to mg7's; set d is madevent's name
        for merging.jet_radius"""
        obj = self.cut_selector()
        obj.do_set('mlm madevent')
        beam = obj.run_card['beam']
        self.assertEqual(obj.run_card['scale.dynamical_scale_choice'], 'mlm')
        self.assertEqual(beam['scale_scheme'], 'madevent')
        self.assertEqual(beam['clustering_history'], 'madevent')
        self.assertEqual(beam['clustering_diagram_weight'], 'auto')
        self.assertEqual(obj.run_card['merging']['xqcut'], 30.0)
        obj.do_set('mlm mg7')
        self.assertEqual(beam['scale_scheme'], 'clustering_mean')
        self.assertEqual(beam['clustering_measure'], 'fxfx')
        self.assertEqual(beam['clustering_history'], 'madevent')
        self.assertEqual(beam['clustering_diagram_weight'], 'propagator')
        obj.do_set('d 0.7')
        self.assertEqual(obj.run_card['merging.jet_radius'], 0.7)
        self.assertIn('run', obj.modified_card)
        self.generic_do_set.assert_not_called()

    def test_set_mlm_without_a_mode_lists_the_modes(self):
        obj = self.cut_selector()
        beam = dict(obj.run_card['beam'])
        with self.assertLogs('madgraph.stdout', level='WARNING') as logs:
            obj.do_set('mlm')
        self.assertIn("'madevent'", logs.output[0])
        self.assertIn("'mg7'", logs.output[0])
        obj.mother_interface = types.SimpleNamespace(inputfile=iter([]))
        self.assertRaises(madgraph.InvalidCmd, obj.do_set, 'mlm')
        self.assertRaises(madgraph.InvalidCmd, obj.do_set, 'mlm ckkw')
        self.assertEqual(dict(obj.run_card['beam']), beam)
        self.generic_do_set.assert_not_called()

    def test_set_mg7_values_still_reach_the_editor(self):
        obj = self.cut_selector()
        obj.do_set('dynamical_scale_choice transverse_mass')
        obj.do_set('sde_strategy denominators')
        obj.do_set('dynamical_scale_choice HT/4')
        self.assertEqual(self.generic_do_set.call_count, 3)

    def test_per_beam_fixed_fac_scale_is_reported_when_the_question_closes(self):
        obj = self.cut_selector()
        parent = type(obj).__mro__[1]
        with mock.patch.object(parent, 'check_card_consistency'):
            obj.do_set('fixed_fac_scale1 T')
            obj.do_set('fixed_fac_scale2 F')
            with self.assertLogs('madgraph7', level='WARNING') as logs:
                obj.check_card_consistency()
        self.assertEqual(len(logs.output), 1)
        self.assertIn('fixed_fac_scale1 = True and fixed_fac_scale2 = False',
                      logs.output[0])

    def test_set_madevent_cut_name_scan_is_refused_by_name(self):
        obj = self.cut_selector()
        before = dict(obj.run_card['cuts'])
        with self.assertLogs('madgraph.stdout', level='WARNING') as logs:
            obj.do_set('ptj scan:[20, 30]')
        self.assertIn('cannot be scanned', logs.output[0])
        self.assertEqual(dict(obj.run_card['cuts']), before)
        self.generic_do_set.assert_not_called()

    def test_set_lo_param_bugs_are_not_hidden(self):
        """only a bad value is reported as "ignoring set ..."; an error of
        the translation itself is not swallowed"""
        obj = self.cut_selector()
        with mock.patch.object(type(obj.run_card), 'set_lo_param',
                               side_effect=TypeError('bug')):
            self.assertRaises(TypeError, obj.do_set, 'maxjetflavor 4')

    def test_per_beam_state_is_cleared_when_the_check_fails(self):
        obj = self.cut_selector()
        parent = type(obj).__mro__[1]
        obj.do_set('fixed_fac_scale1 T')
        obj.do_set('fixed_fac_scale2 F')
        with mock.patch.object(parent, 'check_card_consistency',
                               side_effect=RuntimeError('card check')):
            with self.assertLogs('madgraph7', level='WARNING') as logs:
                self.assertRaises(RuntimeError, obj.check_card_consistency)
        self.assertIn('fixed_fac_scale1 = True', logs.output[0])
        self.assertEqual(obj.run_card.lo_set_warnings(), [])

    def test_set_madevent_beam_names(self):
        """set ebeam1/ebeam/pdlabel2/lpp, as a madevent launch script writes
        them, edit the per-beam [beam] entries"""
        obj = self.histogram_selector()
        obj.do_set('ebeam 6.8 TeV')
        obj.do_set('ebeam1 7 TeV')
        obj.do_set('pdlabel2 cteq6l1')
        obj.do_set('lpp 1')
        beam = obj.run_card['beam']
        self.assertEqual((beam['ebeam1'], beam['ebeam2']), (7000.0, 6800.0))
        self.assertEqual(beam['pdf2'], 'cteq6l1')
        self.assertNotEqual(beam['pdf1'], 'cteq6l1')
        self.assertFalse(beam['leptonic'])
        self.assertIn('run', obj.modified_card)
        # a value mg7 cannot represent leaves the card alone
        obj.modified_card.clear()
        obj.do_set('pdlabel1 none')
        self.assertNotEqual(obj.run_card['beam']['pdf1'], 'none')
        self.assertNotIn('run', obj.modified_card)

    def test_invalid_set_is_an_error_in_scripted_runs(self):
        """the set commands the mg7 editor rejects stop a launch script"""
        from madgraph import InvalidCmd
        obj = self.cut_selector()
        obj.mother_interface = types.SimpleNamespace(inputfile=iter([]))
        for line in ('pdf NNPDF', 'histograms 42', 'jet-pt.mni 20', 'jet-pt.min abc',
                     'mmll abc', 'ptj scan:[20, 30]', 'iseed xx',
                     'dynamical_scale_choice 99', 'sde_strategy 7', 'pdlabel1 none',
                     'custom_functions.bogus.x 1'):
            self.assertRaises(InvalidCmd, obj.do_set, line)
        self.assertNotIn('run', obj.modified_card)
        self.assertNotIn('jet-pt.mni', obj.run_card['cuts'])
        # madevent's -1/0 scale choices only warn, so ported scripts still run
        with self.assertLogs('madgraph7', level='WARNING'):
            obj.do_set('dynamical_scale_choice -1')
        self.generic_do_set.assert_not_called()

    def test_non_number_cut_bound_only_warns_interactively(self):
        """set jet-pt.min abc is rejected through invalid_set: a warning,
        not an exception, when nobody scripts the question"""
        obj = self.cut_selector()
        before = dict(obj.run_card['cuts']['jet-pt'])
        with self.assertLogs('madgraph.stdout', level='WARNING') as logs:
            obj.do_set('jet-pt.min abc')
        self.assertIn("invalid 'set jet-pt.min abc'", logs.output[0])
        self.assertEqual(dict(obj.run_card['cuts']['jet-pt']), before)
        self.assertNotIn('run', obj.modified_card)

    def test_energy_unit_on_a_dimensionless_entry_is_refused(self):
        """a unit converts an energy cut but stops a script on a dimensionless one"""
        obj = self.cut_selector()
        obj.do_set('jet-pt.min 1 TeV')
        self.assertEqual(obj.run_card['cuts']['jet-pt']['min'], 1000.)
        cuts = copy.deepcopy(obj.run_card['cuts'])
        obj.mother_interface = types.SimpleNamespace(inputfile=iter([]))
        for line in ('jet-eta_abs.max 4 TeV', 'etaj 2 TeV', 'drjj 1 MeV',
                     'iseed 1 GeV', 'nevents 1 TeV'):
            self.assertRaises(madgraph.InvalidCmd, obj.do_set, line)
        self.assertEqual(obj.run_card['cuts'], cuts)
        self.generic_do_set.assert_not_called()

    def test_collider_and_scale_shortcuts_go_through_invalid_set(self):
        """set lhc/fixed_scale/e_cm with a value that is not a number warn
        interactively (nothing raised) and stop a launch script"""
        lines = ('lhc abc', 'lep abc', 'fixed_scale abc', 'e_cm abc', 'e_cm scan:[1,2]')
        obj = self.cut_selector()
        beam = dict(obj.run_card['beam'])
        with self.assertLogs('madgraph.stdout', level='WARNING') as logs:
            for line in lines:
                obj.do_set(line)
        self.assertEqual(len(logs.output), len(lines), logs.output)
        obj.mother_interface = types.SimpleNamespace(inputfile=iter([]))
        for line in lines:
            self.assertRaises(madgraph.InvalidCmd, obj.do_set, line)
        self.assertEqual(dict(obj.run_card['beam']), beam)
        self.assertNotIn('run', obj.modified_card)
        self.generic_do_set.assert_not_called()

    def test_unknown_lhaid_only_warns_in_scripted_runs(self):
        from madgraph.various import banner as banner_mod
        obj = self.histogram_selector()
        obj.mother_interface = types.SimpleNamespace(inputfile=iter([]))
        error = banner_mod.UnknownPDFSet('lhaid = 1: unknown LHAPDF id')
        with mock.patch.object(type(obj.run_card), 'set_lo_beam_param',
                               side_effect=error):
            with self.assertLogs('madgraph7', level='WARNING') as logs:
                obj.do_set('lhaid 1')
        self.assertIn('unknown LHAPDF id', logs.output[0])
        self.assertNotIn('run', obj.modified_card)

    def test_set_custom_function_parameter(self):
        """custom function parameters are not run_card keys: set them anyway"""
        obj = self.cut_selector()
        obj.do_set('custom_functions.cut_parameters.pt_min 30')
        self.assertEqual(obj.run_card.custom_parameters('cut'), {'pt_min': 30.0})
        # the name is matched as the custom function writes it: case kept
        obj.do_set('custom_functions.cut_parameters.etaMax 2.5')
        self.assertEqual(obj.run_card.custom_parameters('cut'),
                         {'pt_min': 30.0, 'etaMax': 2.5})
        self.assertIn('run', obj.modified_card)
        self.generic_do_set.assert_not_called()

    def test_no_post_processing_keeps_the_npy_output(self):
        self.assertEqual(self.output_format({}), 'compact_npy')
        self.assertEqual(self.output_format(None), 'compact_npy')
        self.assertEqual(
            self.output_format({'shower': 'OFF', 'analysis': 'Not Avail.'}),
            'compact_npy')

    def test_run_name_is_written_to_the_run_card(self):
        cmd = self.make_cmd()
        cwd = os.getcwd()
        os.chdir(self.me_dir)
        try:
            cmd._set_run_name('myrun')
            with open(os.path.join('Cards', 'run_card.toml')) as stream:
                self.assertIn('myrun', stream.read())
        finally:
            os.chdir(cwd)

    def test_options_come_from_the_output_dir_not_the_cwd(self):
        """Cards/me5_configuration.txt of the *output* has the last word.

        bin/generate_events chdirs into the output first, so reading the config
        relative to the working directory was right there. In process MG5 has
        not moved when the interface is built, so the directory has to be
        passed explicitly or the output's own configuration is ignored.
        """
        with open(os.path.join(self.me_dir, 'Cards',
                               'me5_configuration.txt'), 'w') as stream:
            stream.write('delphes_path = /somewhere/delphes\n')
        cmd = self.make_cmd()
        self.assertNotEqual(os.getcwd(), self.me_dir)
        self.assertEqual(cmd.options['delphes_path'], '/somewhere/delphes')

    def test_status_file_path_is_absolute(self):
        """The status file must not depend on the working directory.

        ms.StatusFile finishes its write from a C++ destructor, which runs when
        Python collects the process object -- for an interrupted run, that is
        after the launch command has restored the working directory. A relative
        path there throws a filesystem_error out of a destructor, i.e. aborts
        the whole of MG5.
        """
        recorded = []
        ms = self.launch.ms
        saved = ms.StatusFile
        ms.StatusFile = lambda path: recorded.append(path)
        cwd = os.getcwd()
        os.chdir(self.me_dir)
        try:
            process = self.launch.MadgraphProcess.__new__(
                self.launch.MadgraphProcess)
            process.run_card = {
                "run": {},
                "output": {"run_name": "run"},
                "gridpack": {"output_dir": "", "temp_output_dir": ""},
            }
            process.init_event_dir()
        finally:
            os.chdir(cwd)
            ms.StatusFile = saved
        self.assertEqual(len(recorded), 1)
        self.assertTrue(os.path.isabs(recorded[0]), recorded[0])

    # ------------------------------------------------------------------
    # the model of the process (SubProcesses/model.txt)
    # ------------------------------------------------------------------
    def write_model_txt(self, reference, model_hash=''):
        with open(os.path.join(self.me_dir, 'SubProcesses', 'model.txt'),
                  'w') as stream:
            stream.write('%s\n%s\n' % (reference, model_hash))

    def test_get_model_returns_the_model_of_the_process(self):
        """The hook 'update dependent' and the auto-width handler go through.

        Without it the card question could only warn that it had failed to
        update the dependent parameters of the param_card.
        """
        self.write_model_txt(os.path.join(_MG_ROOT, 'models', 'sm'))
        cmd = self.make_cmd()
        model = cmd.get_model()
        self.assertTrue(model)
        self.assertEqual(model.get('name'), 'sm')
        # imported once: the question asks again at every 'update dependent'
        self.assertIs(cmd.get_model(), model)

    def test_get_model_keeps_the_restriction(self):
        """'sm-no_b_mass' is not 'sm': the restriction is part of the model the
        process was generated with, so the reference recorded at output time
        carries it and reloading has to honour it."""
        self.write_model_txt(os.path.join(_MG_ROOT, 'models', 'sm-no_b_mass'))
        model = self.make_cmd().get_model()
        self.assertTrue(model)
        self.assertEqual(model.get('name'), 'sm-no_b_mass')

    def test_get_model_reads_the_process_characteristics(self):
        """The complex-mass scheme is a property of the process, not of the
        card, so it comes from SubProcesses/proc_characteristics -- which is a
        ConfigFile, whose get() is the parameter accessor and takes no
        default."""
        with open(os.path.join(self.me_dir, 'SubProcesses',
                               'proc_characteristics'), 'w') as stream:
            stream.write('complex_mass_scheme = False\nnexternal = 4\n')
        self.write_model_txt(os.path.join(_MG_ROOT, 'models', 'sm'))
        self.assertIs(self.launch._proc_characteristic(
            self.me_dir)['complex_mass_scheme'], False)
        self.assertEqual(self.make_cmd().get_model().get('name'), 'sm')

    def test_get_model_is_none_without_a_recorded_model(self):
        """An output written before SubProcesses/model.txt existed: the caller
        warns, nothing raises."""
        self.assertIsNone(self.make_cmd().get_model())

    def test_update_dependent_uses_the_model(self):
        """End to end: the dependent parameters of the param_card are the ones
        the model computes from the free ones (here M_W from G_F/M_Z/alpha)."""
        from madgraph.interface.common_run_interface import AskforEditCard
        from madgraph.models.check_param_card import ParamCard

        self.write_model_txt(os.path.join(_MG_ROOT, 'models', 'sm'))
        path = os.path.join(self.me_dir, 'Cards', 'param_card.dat')
        shutil.copyfile(os.path.join(_MG_ROOT, 'tests', 'input_files',
                                     'param_card_sm.dat'), path)
        card = ParamCard(path)
        self.assertRaises(KeyError, card['mass'].get, (24,))

        modified = AskforEditCard.update_dependent(
            self.make_cmd(), self.me_dir, card, path, timer=0)

        self.assertTrue(modified)
        self.assertAlmostEqual(ParamCard(path)['mass'].get((24,)).value,
                               80.419, places=2)

    def test_a_slow_model_stays_a_timeout(self):
        """'update dependent' loads the model under an alarm whose handler
        raises a TimeOutError defined inside the caller. Swallowing it would
        report a model that does not import instead of one that is slow (which
        the caller knows how to explain, and how to force)."""
        class TimeOutError(Exception):
            pass

        self.write_model_txt(os.path.join(_MG_ROOT, 'models', 'sm'))
        self.launch._model_cache.clear()
        with mock.patch('madgraph.models.import_ufo.import_model',
                        side_effect=TimeOutError):
            self.assertRaises(TimeOutError, self.launch.load_process_model,
                              self.me_dir)
        # ... and it is not remembered as a model that cannot be imported
        self.assertFalse(self.launch._model_cache)

    def test_a_changed_model_is_reported(self):
        """The hash on the second line is what tells a model that moved on from
        the one the matrix element was written for."""
        self.write_model_txt(os.path.join(_MG_ROOT, 'models', 'sm'),
                             'not-the-hash-of-that-model')
        self.launch._model_hash_warned.clear()
        with mock.patch.object(self.launch.logger, 'warning') as warning:
            self.assertEqual(self.launch.read_stored_model(self.me_dir),
                             os.path.join(_MG_ROOT, 'models', 'sm'))
            self.assertEqual(warning.call_count, 1)
            self.assertIn('has changed', warning.call_args[0][0])
            # only once per directory: this runs on every card question
            self.launch.read_stored_model(self.me_dir)
            self.assertEqual(warning.call_count, 1)

    def test_setup_logging_defers_to_an_existing_handler(self):
        """In process MG5 owns the loggers; adding a second handler would print
        every line twice."""
        import logging
        lg = logging.getLogger('madgraph')
        handler = logging.NullHandler()
        lg.addHandler(handler)
        from madgraph.mg7 import postprocess
        saved = postprocess._TOOL_LOGGING_READY
        postprocess._TOOL_LOGGING_READY = False
        try:
            before = list(lg.handlers)
            self.launch._setup_logging()
            self.assertEqual(list(lg.handlers), before)
        finally:
            postprocess._TOOL_LOGGING_READY = saved
            lg.removeHandler(handler)


if __name__ == '__main__':
    unittest.main()


class TestPostProcessingIsQuiet(unittest.TestCase):
    """MG7RunCmd is an internal adapter, not an interface someone started.

    MadEventCmd.__init__ prints the MADEVENT welcome banner and a run of
    "load configuration from ..." lines, which is right for ./bin/madevent and
    wrong in the middle of a run that has already introduced itself.
    """

    def setUp(self):
        import io

        self.captured = io.StringIO()
        self.handler = logging.StreamHandler(self.captured)
        self.logger = logging.getLogger('madevent.stdout')
        self.saved = self.logger.level
        self.logger.addHandler(self.handler)
        self.logger.setLevel(logging.INFO)

    def tearDown(self):
        self.logger.removeHandler(self.handler)
        self.logger.setLevel(self.saved)

    def test_info_is_dropped_during_setup(self):
        from madgraph.mg7.run_interface import _quiet_setup

        with _quiet_setup():
            self.logger.info('W E L C O M E to')
            self.logger.info('load configuration from somewhere')
        self.assertNotIn('W E L C O M E', self.captured.getvalue())
        self.assertNotIn('load configuration', self.captured.getvalue())

    def test_warnings_still_get_through(self):
        """Quiet is not silent: anything that needs saying still says it."""

        from madgraph.mg7.run_interface import _quiet_setup

        with _quiet_setup():
            self.logger.warning('something worth knowing')
        self.assertIn('something worth knowing', self.captured.getvalue())

    def test_the_level_is_restored_afterwards(self):
        from madgraph.mg7.run_interface import _quiet_setup

        with _quiet_setup():
            pass
        self.logger.info('back to normal')
        self.assertIn('back to normal', self.captured.getvalue())

    def test_it_restores_the_level_after_a_failure(self):
        from madgraph.mg7.run_interface import _quiet_setup

        try:
            with _quiet_setup():
                raise RuntimeError('setup blew up')
        except RuntimeError:
            pass
        self.logger.info('back to normal')
        self.assertIn('back to normal', self.captured.getvalue())


@unittest.skipUnless(mg7_bootstrap.madspace_is_installed(),
                     'madspace is not installed')
class MG7StatusFileTest(unittest.TestCase):
    """info.json is finished by the StatusFile destructor. It must run while
    the run directory exists, and must never abort the process when the
    directory is gone (an 'output' of the same session removed it)."""

    def test_write_into_a_removed_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            run = os.path.join(tmp, 'run_02')
            os.mkdir(run)
            code = (
                "import gc, json, os, shutil, sys\n"
                "from madgraph.mg7.bootstrap import ensure_madspace\n"
                "ensure_madspace(interactive=False)\n"
                "import madspace as ms\n"
                "run = sys.argv[1]\n"
                "status = ms.StatusFile(os.path.join(run, 'info.json'))\n"
                "status.write(json.dumps({'status': 'running'}), True)\n"
                "assert os.path.exists(os.path.join(run, 'info.json'))\n"
                "shutil.rmtree(run)\n"
                "status.write(json.dumps({'step': 2}), True)\n"
                "del status\n"
                "gc.collect()\n"
                "print('survived')\n")
            result = subprocess.run(
                [sys.executable, '-c', code, run], capture_output=True,
                text=True, cwd=os.path.dirname(os.path.dirname(madgraph.__file__)))
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn('survived', result.stdout)

    def test_a_failed_run_releases_its_status_file(self):
        from madgraph.mg7 import driver
        process = mock.Mock(status_file='STATUS', event_generator='GEN',
                            auto_temp_path=False)
        process.survey.side_effect = RuntimeError('survey failed')
        with mock.patch.object(driver, 'compute_auto_widths'), \
                mock.patch.object(driver, 'MadgraphProcess', lambda: process):
            with self.assertRaisesRegex(RuntimeError, 'survey failed'):
                driver.run_single()
        self.assertIsNone(process.status_file)
        self.assertIsNone(process.event_generator)

    def test_release_drops_the_status_file(self):
        from madgraph.mg7 import driver
        process = types.SimpleNamespace(status_file='STATUS', event_generator='GEN',
                                        phasespaces=[], auto_temp_path=False)
        driver._release_channel_generators(process)
        self.assertIsNone(process.status_file)


@unittest.skipUnless(mg7_bootstrap.madspace_is_installed(),
                     'madspace is not installed')
class MG7ReweightingTest(unittest.TestCase):
    """Reweighting runs once per generation, after the systematics, by the
    backend prepare_reweighting() chose."""

    CARD = "change helicity False\nlaunch --rwgt_name=mt\nset MT 175\n"

    def setUp(self):
        from madgraph.mg7 import launch
        self.launch = launch
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        self.me_dir = make_mg7_dir(os.path.join(self.tmpdir.name, 'PROC'))
        os.chdir(self.me_dir)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmpdir.cleanup()

    def write_card(self, text, path=os.path.join('Cards', 'reweight_card.dat')):
        with open(path, 'w') as f:
            f.write(text)
        return path

    def prepare(self, switch, cli=None, f2py=True, madtrex=True):
        from madgraph.various import reweight_backend as rb
        probe = rb.probe_environment

        def fake_probe(me_dir, options=None, **kwargs):
            env = probe(me_dir, options, has_f2py=f2py,
                        madtrex_install_dir=self.tmpdir.name)
            env.madtrex_installed = madtrex
            return env
        with mock.patch.object(rb, 'probe_environment', fake_probe):
            return self.launch.prepare_reweighting(switch, cli, {'mg5_path': '/mg5'})

    def test_off_or_without_launch_does_nothing(self):
        self.assertIsNone(self.prepare({'reweight': 'OFF'}))
        self.assertIsNone(self.prepare({'reweight': 'ON'}))  # no card
        self.write_card("# launch\n")
        self.assertIsNone(self.prepare({'reweight': 'ON'}))

    def test_density_card_needs_no_launch(self):
        import madgraph
        template = os.path.join(madgraph.MG5DIR, 'Template', 'Common', 'Cards',
                                'density_card_default.dat')
        with open(template) as f:
            self.write_card(f.read())
        for value in ('density', 'ON'):
            decision = self.prepare({'reweight': value})
            self.assertEqual((decision.backend, decision.card_kind),
                             ('classic', 'density'))

    def test_auto_prefers_madtrex(self):
        self.write_card(self.CARD)
        decision = self.prepare({'reweight': 'ON'})
        self.assertEqual((decision.backend, decision.card_kind), ('madtrex', 'param'))
        self.assertEqual(self.prepare({'reweight': 'ON'}, madtrex=False).backend, 'classic')

    def test_switch_and_command_line(self):
        self.write_card("change backend madtrex\n" + self.CARD)
        self.assertEqual(self.prepare({'reweight': 'classic'}).backend, 'classic')
        self.assertEqual(self.prepare({'reweight': 'classic'}, cli='madtrex').backend,
                         'madtrex')
        self.assertEqual(self.prepare({'reweight': 'density'}).card_kind, 'density')
        decision = self.prepare({'reweight': 'my_plugin'})
        self.assertEqual((decision.backend, decision.plugin), ('classic', 'my_plugin'))

    def test_impossible_request_fails_before_generating(self):
        from madgraph.various import reweight_backend as rb
        self.write_card(self.CARD)
        with self.assertRaises(rb.ReweightBackendError):
            self.prepare({'reweight': 'madtrex'}, madtrex=False)

    def test_install_reweight_card_keeps_the_old_one(self):
        self.write_card("old\n")
        new = self.write_card(self.CARD, os.path.join(self.tmpdir.name, 'rw.dat'))
        self.launch.install_reweight_card(new)
        with open(os.path.join('Cards', 'reweight_card.dat')) as f:
            self.assertEqual(f.read(), self.CARD)
        with open(os.path.join('Cards', 'reweight_card.dat.bak')) as f:
            self.assertEqual(f.read(), "old\n")

    def test_reweight_option_with_switch_on_reweights_once(self):
        """--reweight=CARD with the reweight switch already on: one run,
        after the systematics, and no 'reweight' among the tools."""
        card = self.write_card(self.CARD, os.path.join(self.tmpdir.name, 'rw.dat'))
        calls = []

        class Process(object):
            gridpack_run_mode = 'regular'
            run_path = 'Events/run_01'

        launch = self.launch
        from madgraph.mg7 import cli, driver

        def fake_run_generation(switch, reweight):
            launch.run_single(switch, reweight)

        def fake_tools(switch, process):
            calls.append(('tools', tuple(launch.selected_tools(switch))))

        def fake_prepare(switch, cli, options):
            calls.append(('prepare', switch.get('reweight'), cli))
            return 'DECISION'
        with mock.patch.object(cli, 'ask_edit_cards', return_value={'reweight': 'ON'}), \
                mock.patch.object(cli, 'prepare_reweighting', fake_prepare), \
                mock.patch.object(cli, 'force_lhe_output_if_needed'), \
                mock.patch.object(cli, 'run_generation', fake_run_generation), \
                mock.patch.object(driver, 'compute_auto_widths'), \
                mock.patch.object(driver, 'MadgraphProcess', lambda: mock.Mock(**{
                    'gridpack_run_mode': 'regular'})), \
                mock.patch.object(driver, 'run_lhe_postprocessing',
                                  lambda p: calls.append(('systematics',))), \
                mock.patch.object(driver, 'run_reweighting',
                                  lambda p, c, decision: calls.append(('reweight', decision))), \
                mock.patch.object(driver, 'run_precision_validation'), \
                mock.patch.object(driver, 'run_selected_tools', fake_tools):
            launch.MG7Cmd(me_dir=self.me_dir).do_generate_events('--reweight=%s' % card)
        self.assertEqual(calls, [('prepare', 'ON', None), ('systematics',),
                                 ('reweight', 'DECISION'), ('tools', ())])
        with open(os.path.join(self.me_dir, 'Cards', 'reweight_card.dat')) as f:
            self.assertEqual(f.read(), self.CARD)

    def test_reweight_option_switches_reweighting_on(self):
        card = self.write_card(self.CARD, os.path.join(self.tmpdir.name, 'rw.dat'))
        seen = []
        launch = self.launch
        from madgraph.mg7 import cli, driver
        with mock.patch.object(cli, 'prepare_reweighting',
                               lambda switch, cli, options: seen.append((switch, cli))), \
                mock.patch.object(cli, 'force_lhe_output_if_needed'), \
                mock.patch.object(cli, 'run_generation'):
            launch.MG7Cmd(me_dir=self.me_dir).do_generate_events(
                '-f --reweight=%s --reweight-backend=classic' % card)
        self.assertEqual(seen, [({'reweight': 'ON'}, 'classic')])

    def run_card(self, output_format='lhe', time_of_flight=-1.0):
        return {'run': {},
                'output': {'output_format': output_format,
                           'time_of_flight': time_of_flight}}

    def test_madtrex_lhe_run_is_generated_as_npy(self):
        """An "lhe" run MadtRex reweights is generated as npy, unless an
        LHE-only step runs before the reweighting."""
        from madgraph.various import reweight_backend as rb
        madtrex, classic = rb.Decision('madtrex', 'param'), rb.Decision('classic', 'param')
        process = mock.Mock(gridpack_run_mode='regular', run_card=self.run_card())
        via_binary = self.launch.lhe_via_binary
        self.assertTrue(via_binary(process, madtrex))
        self.assertFalse(via_binary(process, classic))
        self.assertFalse(via_binary(process, None))
        for card in (self.run_card('lhe_npy'), self.run_card('compact_npy'),
                     self.run_card(time_of_flight=1.0)):
            process.run_card = card
            self.assertFalse(via_binary(process, madtrex), card)
        process.run_card, process.gridpack_run_mode = self.run_card(), 'minimal'
        self.assertFalse(via_binary(process, madtrex))

    def test_validated_lhe_run_is_generated_as_npy(self):
        """An "lhe" run with [run] validation and no reweighting is generated
        as npy too, when MadtRex can run; not with the classic module."""
        from madgraph.various import reweight_backend as rb
        from madgraph.mg7 import driver
        card = self.run_card()
        card['run']['validation'] = 'all64'
        process = mock.Mock(gridpack_run_mode='regular', run_card=card)
        via_binary = self.launch.lhe_via_binary
        with mock.patch.object(driver, 'madtrex_unavailable', return_value=''):
            self.assertTrue(via_binary(process, None))
            self.assertFalse(via_binary(process, rb.Decision('classic', 'param')))
            card['output']['output_format'] = 'lhe_npy'
            self.assertFalse(via_binary(process, None))
            card['output']['output_format'] = 'lhe'
            process.gridpack_run_mode = 'minimal'
            self.assertFalse(via_binary(process, None))
            process.gridpack_run_mode = 'regular'
            card['run']['validation'] = ''
            self.assertFalse(via_binary(process, None))
            card['run']['validation'] = 'd'
        with mock.patch.object(driver, 'madtrex_unavailable',
                               return_value='MadtRex is not installed'):
            self.assertFalse(via_binary(process, None))

    def run_single_as_npy(self, reweighting):
        """run_single() of an "lhe" run MadtRex reweights, with the
        generation, the reweighting (reweighting(process)) and the npy->LHE
        conversion faked; returns (process, calls)."""
        from madgraph.various import reweight_backend as rb
        from madgraph.mg7 import npy_to_lhe
        run_path = os.path.abspath(os.path.join('Events', 'run_01'))
        os.makedirs(run_path)
        calls = []
        process = mock.Mock(gridpack_run_mode='regular', run_card=self.run_card(),
                            run_path=run_path)

        def generate_events(output_format=None):
            calls.append(('generate', output_format))
            process.events_path = os.path.join(run_path, 'events.npy')
            for name in ('events.npy', 'header.lhe'):
                open(os.path.join(run_path, name), 'w').close()
        process.generate_events = generate_events

        def convert(path):
            calls.append(('convert', os.path.basename(path)))
            lhe = os.path.join(run_path, 'events.lhe.gz')
            open(lhe, 'w').close()
            return lhe

        def run_reweighting(p, card, decision):
            calls.append(('reweight', p.events_path))
            reweighting(p)
        launch = self.launch
        from madgraph.mg7 import cli, driver
        with mock.patch.object(driver, 'compute_auto_widths'), \
                mock.patch.object(driver, 'MadgraphProcess', lambda: process), \
                mock.patch.object(driver, 'run_lhe_postprocessing'), \
                mock.patch.object(driver, 'run_reweighting', run_reweighting), \
                mock.patch.object(npy_to_lhe, 'convert', convert):
            launch.run_single(None, rb.Decision('madtrex', 'param'))
        return process, calls

    def test_madtrex_writes_the_requested_lhe(self):
        def reweighting(process):
            with open(os.path.join(process.run_path, 'reweighting.json'), 'w') as f:
                json.dump({'events': process.events_path}, f)
        process, calls = self.run_single_as_npy(reweighting)
        npy = os.path.join(process.run_path, 'events.npy')
        self.assertEqual(calls, [('generate', 'lhe_npy'), ('reweight', npy),
                                 ('convert', 'events.npy')])
        self.assertEqual(sorted(os.listdir(process.run_path)),
                         ['events.lhe.gz', 'reweighting.json'])
        lhe = os.path.join(process.run_path, 'events.lhe.gz')
        self.assertEqual(process.events_path, lhe)
        with open(os.path.join(process.run_path, 'reweighting.json')) as f:
            self.assertEqual(json.load(f)['events'], lhe)

    def test_failed_madtrex_still_writes_the_requested_lhe(self):
        def reweighting(process):
            raise RuntimeError('madtrex failed')
        with self.assertLogs('madevent', 'WARNING') as logs:
            process, calls = self.run_single_as_npy(reweighting)
        self.assertEqual([c[0] for c in calls], ['generate', 'reweight', 'convert'])
        self.assertTrue(any('reweighting failed: madtrex failed' in line
                            for line in logs.output))
        self.assertIn('events.lhe.gz', os.listdir(process.run_path))
        self.assertNotIn('events.npy', os.listdir(process.run_path))

    def test_the_decision_is_logged_and_recorded(self):
        from madgraph.various import reweight_backend as rb
        card = self.write_card("change backend auto\n" + self.CARD)
        run_path = os.path.join('Events', 'run_01')
        os.makedirs(run_path)
        decision = rb.Decision('madtrex', 'param',
                               ['MG7 output', 'madtrex installed',
                                'no classic-only directives in {card}'])

        class Process(object):
            events_path = os.path.join(run_path, 'events.npy')
            run_card = {'output': {'output_format': 'lhe_npy'}}
        Process.run_path = run_path
        seen = {}

        def fake_madtrex(card, events_path, card_kind, process_directory,
                         drop_stored_matrix_elements=False):
            with open(card) as f:
                seen['card'] = f.read()
            seen['kind'] = card_kind
        from madgraph.iolibs.template_files.mg7 import madtrex
        with mock.patch.object(madtrex, 'run_reweighting', fake_madtrex), \
                self.assertLogs('madevent', 'INFO') as logs:
            self.launch.run_reweighting(Process(), card, decision=decision)
        self.assertIn('Reweighting with madtrex (auto: MG7 output, madtrex installed, '
                      'no classic-only directives in reweight_card.dat)', logs.output[0])
        self.assertNotIn('\nchange backend', '\n' + seen['card'])
        self.assertEqual(seen['kind'], 'param')
        with open(os.path.join(run_path, 'reweighting.json')) as f:
            record = json.load(f)
        self.assertEqual((record['backend'], record['source'], record['weight_group']),
                         ('madtrex', 'auto', 'tearex_reweighting'))
        self.assertIn('change backend auto', record['card'])
        # the weights went into the run's own event file
        self.assertEqual(record['events'], Process.events_path)

    def test_madtrex_refreshes_the_tools_copy_of_lhe_events(self):
        import gzip
        from madgraph.various import reweight_backend as rb
        card = self.write_card(self.CARD)
        run_path = os.path.join('Events', 'run_01')
        os.makedirs(run_path)
        events = os.path.join(run_path, 'events.lhe.gz')
        copy = os.path.join(run_path, 'unweighted_events.lhe.gz')
        for path in (events, copy):
            with gzip.open(path, 'wt') as f:
                f.write('before\n')

        class Process(object):
            events_path = events
            run_card = {'output': {'output_format': 'lhe'}}
        Process.run_path = run_path

        def fake_madtrex(card, events_path, card_kind, process_directory,
                         drop_stored_matrix_elements=False):
            with gzip.open(events_path, 'wt') as f:
                f.write('reweighted\n')
        from madgraph.iolibs.template_files.mg7 import madtrex
        with mock.patch.object(madtrex, 'run_reweighting', fake_madtrex):
            self.launch.run_reweighting(Process(), card,
                                        decision=rb.Decision('madtrex', 'param'))
        with gzip.open(copy, 'rt') as f:
            self.assertEqual(f.read(), 'reweighted\n')

    def test_sync_lhe_copy(self):
        import gzip
        from madgraph.mg7.run_interface import sync_lhe_copy
        with gzip.open('a.lhe.gz', 'wt') as f:
            f.write('events\n')
        sync_lhe_copy('a.lhe.gz', 'b.lhe')
        with open('b.lhe') as f:
            self.assertEqual(f.read(), 'events\n')
        sync_lhe_copy('b.lhe', 'c.lhe.gz')
        with gzip.open('c.lhe.gz', 'rt') as f:
            self.assertEqual(f.read(), 'events\n')
        sync_lhe_copy('c.lhe.gz', 'a.lhe.gz')
        self.assertFalse(os.path.exists('a.lhe.gz.tmp'))

    def test_compact_npy_is_refused_for_madtrex(self):
        from madgraph.various import reweight_backend as rb
        card = self.write_card(self.CARD)
        os.makedirs(os.path.join('Events', 'run_01'))

        class Process(object):
            run_path = os.path.join('Events', 'run_01')
            run_card = {'output': {'output_format': 'compact_npy'}}
        with self.assertRaisesRegex(ValueError, 'compact_npy'):
            self.launch.run_reweighting(Process(), card,
                                        decision=rb.Decision('madtrex', 'param'))

    def test_reweighting_is_not_a_post_processing_tool(self):
        self.assertEqual(self.launch.selected_tools({'reweight': 'ON'}), [])

    def test_a_failing_reweighting_does_not_stop_the_run(self):
        """The events are kept and MadSpin/shower/analyses still run; the
        failure is logged with how to reweight again."""
        os.makedirs(os.path.join('Events', 'run_01'))
        launch = self.launch
        from madgraph.mg7 import cli, driver
        process = mock.Mock(gridpack_run_mode='regular',
                            run_path=os.path.abspath(os.path.join('Events', 'run_01')))
        calls = []

        def failing(p, c, decision):
            raise RuntimeError('SPINUP 9 in event 3')
        with mock.patch.object(driver, 'compute_auto_widths'), \
                mock.patch.object(driver, 'MadgraphProcess', lambda: process), \
                mock.patch.object(driver, 'run_lhe_postprocessing'), \
                mock.patch.object(driver, 'run_reweighting', failing), \
                mock.patch.object(driver, 'run_precision_validation'), \
                mock.patch.object(driver, 'run_selected_tools',
                                  lambda switch, p: calls.append('tools')), \
                self.assertLogs('madevent', 'WARNING') as logs:
            launch.run_single({'reweight': 'ON', 'shower': 'Pythia8'}, 'DECISION')
        self.assertEqual(calls, ['tools'])
        text = '\n'.join(logs.output)
        self.assertIn('reweighting failed: SPINUP 9 in event 3', text)
        self.assertIn("'reweight run_01'", text)
        self.assertTrue(os.path.exists(os.path.join('Events', 'run_01',
                                                    'reweighting_crash.log')))

    def test_validation_fptype_of_the_run_card(self):
        """[run] validation: unset ("", "none", missing) is off, a precision
        name is mapped to its FPTYPE, anything else is taken as given."""
        from madgraph.mg7 import driver
        for value, expected in (('', None), ('none', None), ('None', None), (None, None),
                                ('all64', 'd'), (' ALL64 ', 'd'), ('d', 'd'), ('e', 'e'),
                                ('validation', 'validation')):
            self.assertEqual(driver.validation_fptype({'run': {'validation': value}}),
                             expected, value)
        self.assertIsNone(driver.validation_fptype({'run': {}}))

    def test_precision_validation_is_off_by_default(self):
        """Without [run] validation nothing runs: madtrex is not even
        imported (an import would fail on the None entry, and be reported
        with a warning), and nothing is logged."""
        from madgraph.mg7 import driver
        from madgraph.various.banner import RunCardMG7
        process = mock.Mock(run_card=RunCardMG7(), run_path=os.getcwd())
        with mock.patch.dict(sys.modules, {
                'madgraph.iolibs.template_files.mg7.madtrex': None}), \
                mock.patch.object(driver, 'madtrex_unavailable', return_value=''), \
                self.assertNoLogs('madevent'):
            self.assertIsNone(driver.run_precision_validation(process))
        self.assertFalse(os.path.exists('precision_validation_crash.log'))

    def test_the_run_card_only_takes_known_validation_types(self):
        from madgraph.various.banner import RunCardMG7
        card = RunCardMG7()
        for value, expected in (('all64', 'all64'), ('D', 'd'), ('v', 'v'),
                                ('none', 'none'), ('', '')):
            card['run']['validation'] = value
            self.assertEqual(card['run']['validation'], expected, value)
        card['run']['validation'] = 'd'
        with self.assertLogs('madevent', level='WARNING'):
            card['run']['validation'] = 'all46'
        self.assertEqual(card['run']['validation'], 'd')

    def test_precision_validation_without_madtrex_is_one_warning(self):
        """MadtRex missing: one warning saying so, no crash log, None."""
        os.makedirs(os.path.join('Events', 'run_01'))
        from madgraph.mg7 import driver
        run_path = os.path.abspath(os.path.join('Events', 'run_01'))
        process = mock.Mock(run_card={'run': {'validation': 'd'}, 'output': {'output_format': 'lhe'}},
                            run_path=run_path)
        with mock.patch.object(driver, 'madtrex_unavailable',
                               return_value='MadtRex is not installed'), \
                self.assertLogs('madevent', 'WARNING') as logs:
            self.assertIsNone(driver.run_precision_validation(process))
        self.assertEqual(len(logs.output), 1)
        self.assertIn('is skipped: MadtRex is not installed', logs.output[0])
        self.assertFalse(os.path.exists(os.path.join(run_path,
                                                     'precision_validation_crash.log')))

    def write_validation_card(self, value):
        os.makedirs('Cards', exist_ok=True)
        with open(os.path.join('Cards', 'run_card.toml'), 'w') as f:
            f.write('[run]\nvalidation = "%s"\n' % value)

    def test_validation_is_checked_before_the_generation(self):
        """check_precision_validation() warns up front when the validation
        will not run: MadtRex missing, or the cluster mode."""
        from madgraph.mg7 import driver
        self.write_validation_card('all64')
        with mock.patch.object(driver, 'madtrex_unavailable',
                               return_value='MadtRex is not installed'), \
                self.assertLogs('madevent', 'WARNING') as logs:
            driver.check_precision_validation()
        self.assertIn('validation = d will be skipped: MadtRex is not installed',
                      '\n'.join(logs.output))
        with mock.patch.object(driver, 'madtrex_unavailable', return_value=''), \
                self.assertLogs('madevent', 'WARNING') as logs:
            driver.check_precision_validation(cluster=True)
        self.assertIn('cluster mode', '\n'.join(logs.output))
        with mock.patch.object(driver, 'madtrex_unavailable', return_value=''), \
                self.assertNoLogs('madevent'):
            driver.check_precision_validation()
        self.write_validation_card('')
        with mock.patch.object(driver, 'madtrex_unavailable',
                               return_value='MadtRex is not installed'), \
                self.assertNoLogs('madevent'):
            driver.check_precision_validation(cluster=True)

    def test_precision_validation_runs_at_the_run_card_fptype(self):
        from madgraph.mg7 import driver
        madtrex = mock.Mock()
        madtrex.run_precision_validation.return_value = {'digits': {}}
        process = mock.Mock(run_card={'run': {'validation': 'all64'}, 'output': {'output_format': 'lhe_npy'}},
                            events_path='Events/run_01/events.npy')
        with mock.patch.dict(sys.modules, {
                'madgraph.iolibs.template_files.mg7.madtrex': madtrex}), \
                mock.patch('madgraph.iolibs.template_files.mg7.madtrex', madtrex,
                           create=True), \
                mock.patch.object(driver, 'madtrex_unavailable', return_value=''):
            self.assertEqual(driver.run_precision_validation(process), {'digits': {}})
        madtrex.run_precision_validation.assert_called_once_with(
            'd', events_path='Events/run_01/events.npy', process_directory=os.getcwd(),
            max_events=0)

    def test_subsampled_npy_events_are_evenly_spaced(self):
        import numpy as np
        from madgraph.iolibs.template_files.mg7 import madtrex_driver as md
        np.save('events.npy', np.zeros(101, dtype=[('id', 'i8'), ('w', 'f8')]))
        events = np.load('events.npy')
        events['id'] = np.arange(101)
        np.save('events.npy', events)
        os.makedirs('sample')
        path, total = md._subsample_events('events.npy', 5, 'sample')
        self.assertEqual(total, 101)
        self.assertEqual(np.load(path)['id'].tolist(), [0, 25, 50, 75, 100])
        self.assertIsNone(md._subsample_events('events.npy', 101, 'sample'))

    def test_subsampled_lhe_events_keep_the_header(self):
        """A gzipped LHE file is subsampled as read: header and <init> kept
        (an "<event" in a card of the header is not an event), every picked
        <event> block whole, the closing tag kept."""
        import gzip
        from madgraph.iolibs.template_files.mg7 import madtrex_driver as md
        header = ('<LesHouchesEvents version="3.0">\n<header>\n<MG7RunCard>\n'
                  '<event> in a card\n</MG7RunCard>\n</header>\n<init>\n'
                  '2212 2212 1 1 0 0 0 0 3 1\n1.0 0.1 1.0 1\n</init>\n')
        events = ''.join('<event id="%d">\n 2 1 1.0 91 0.007 0.118\n</event>\n' % i
                         for i in range(10))
        with gzip.open('events.lhe.gz', 'wt') as f:
            f.write(header + events + '</LesHouchesEvents>\n')
        os.makedirs('sample')
        path, total = md._subsample_events('events.lhe.gz', 4, 'sample')
        self.assertEqual(total, 10)
        self.assertFalse(os.path.exists('events.lhe'))
        with open(path) as f:
            text = f.read()
        picked = ''.join('<event id="%d">\n 2 1 1.0 91 0.007 0.118\n</event>\n' % i
                         for i in (0, 3, 6, 9))
        self.assertEqual(text, header + picked + '</LesHouchesEvents>\n')
        self.assertIsNone(md._subsample_events('events.lhe.gz', 10, 'sample'))

    def test_validation_events_is_passed_on(self):
        """The FPTYPE:N value of [run] validation checks N events."""
        from madgraph.mg7 import driver
        madtrex = mock.Mock()
        process = mock.Mock(run_card={'run': {'validation': 'd:500'}, 'output': {'output_format': 'lhe'}},
                            events_path='Events/run_01/events.lhe.gz')
        with mock.patch.dict(sys.modules, {
                'madgraph.iolibs.template_files.mg7.madtrex': madtrex}), \
                mock.patch('madgraph.iolibs.template_files.mg7.madtrex', madtrex,
                           create=True), \
                mock.patch.object(driver, 'madtrex_unavailable', return_value=''):
            driver.run_precision_validation(process)
        self.assertEqual(madtrex.run_precision_validation.call_args.kwargs['max_events'], 500)

    def test_precision_validation_skips_compact_npy(self):
        """compact_npy events have no flavor/helicity for MadtRex: skipped
        with a warning, not an error."""
        from madgraph.mg7 import driver
        process = mock.Mock(run_card={'run': {'validation': 'd'}, 'output': {'output_format': 'compact_npy'}})
        with self.assertLogs('madevent', 'WARNING') as logs:
            self.assertIsNone(driver.run_precision_validation(process))
        self.assertIn('compact_npy', '\n'.join(logs.output))

    def test_a_failing_precision_validation_does_not_stop_the_run(self):
        """A failure is reported with a crash log, and None returned."""
        os.makedirs(os.path.join('Events', 'run_01'))
        from madgraph.mg7 import driver
        madtrex = mock.Mock()
        madtrex.run_precision_validation.side_effect = RuntimeError('no such FPTYPE')
        process = mock.Mock(run_card={'run': {'validation': 'd'}, 'output': {'output_format': 'lhe_npy'}},
                            events_path='Events/run_01/events.npy',
                            run_path=os.path.abspath(os.path.join('Events', 'run_01')))
        with mock.patch.dict(sys.modules, {
                'madgraph.iolibs.template_files.mg7.madtrex': madtrex}), \
                mock.patch('madgraph.iolibs.template_files.mg7.madtrex', madtrex,
                           create=True), \
                mock.patch.object(driver, 'madtrex_unavailable', return_value=''), \
                self.assertLogs('madevent', 'WARNING') as logs:
            self.assertIsNone(driver.run_precision_validation(process))
        self.assertIn('precision validation failed: no such FPTYPE', '\n'.join(logs.output))
        self.assertTrue(os.path.exists(os.path.join(
            'Events', 'run_01', 'precision_validation_crash.log')))

    def test_existing_run_finds_the_event_file_and_its_format(self):
        import gzip
        for run, files in (('lhe', ['events.lhe.gz']),
                           ('lhe_npy', ['events.npy', 'header.lhe', 'events.lhe.gz']),
                           ('compact_npy', ['events.npy', 'lhe_completer.json'])):
            os.makedirs(os.path.join('Events', run))
            for name in files:
                open(os.path.join('Events', run, name), 'w').close()
        os.makedirs(os.path.join('Events', 'empty'))
        for run, events in (('lhe', 'events.lhe.gz'), ('lhe_npy', 'events.npy'),
                            ('compact_npy', 'events.npy')):
            existing = self.launch.ExistingRun(run)
            self.assertEqual(existing.run_card['output']['output_format'], run)
            self.assertEqual(os.path.basename(existing.events_path), events)
        self.assertEqual(self.launch.list_runs(), ['compact_npy', 'lhe', 'lhe_npy'])
        with self.assertRaisesRegex(ValueError, 'no event file'):
            self.launch.ExistingRun('empty')
        with self.assertRaisesRegex(ValueError, "no run 'run_09'.*runs: compact_npy"):
            self.launch.ExistingRun('run_09')

    def test_reweight_command_reweights_an_existing_run(self):
        os.makedirs(os.path.join('Events', 'run_01'))
        open(os.path.join('Events', 'run_01', 'events.lhe.gz'), 'w').close()
        card = self.write_card(self.CARD, os.path.join(self.tmpdir.name, 'rw.dat'))
        launch = self.launch
        from madgraph.mg7 import cli, driver
        cmd = launch.MG7Cmd(me_dir=self.me_dir)
        seen = []

        def fake_prepare(switch, cli, options):
            seen.append(('prepare', switch, cli))
            return 'DECISION'

        def fake_run(process, card_path, decision):
            seen.append(('run', os.path.basename(process.run_path),
                         process.run_card['output']['output_format'], decision))
        with mock.patch.object(cli, 'prepare_reweighting', fake_prepare), \
                mock.patch.object(cli, 'run_reweighting', fake_run):
            cmd.do_reweight('run_01 --reweight=%s --reweight-backend=madtrex' % card)
        self.assertEqual(seen, [('prepare', {'reweight': 'ON'}, 'madtrex'),
                                ('run', 'run_01', 'lhe', 'DECISION')])
        with open(os.path.join('Cards', 'reweight_card.dat')) as f:
            self.assertEqual(f.read(), self.CARD)
        with self.assertRaisesRegex(cmd.InvalidCmd, r'give the run to reweight \(run_01\)'):
            cmd.do_reweight('')
        with self.assertRaisesRegex(cmd.InvalidCmd, "no run 'run_02'"):
            cmd.do_reweight('run_02')


class ReweightSwitchTest(unittest.TestCase):
    """The reweight switch of the launch question: an MG7 output offers the
    backends that can run (ON is auto); a madevent output keeps its list."""

    OPTIONS = {'pythia-pgs_path': None, 'pythia8_path': None,
               'madanalysis5_path': None, 'exrootanalysis_path': None,
               'delphes_path': None, 'rivet_path': None, 'mg5_path': '/mg5',
               'f2py_compiler': None}

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory()
        self.mg7 = make_mg7_dir(os.path.join(self.tmpdir.name, 'MG7'))
        self.madevent = os.path.join(self.tmpdir.name, 'ME')
        os.makedirs(os.path.join(self.madevent, 'Cards'))
        os.makedirs(os.path.join(self.madevent, 'bin'))
        open(os.path.join(self.madevent, 'bin', 'madevent'), 'w').close()

    def tearDown(self):
        self.tmpdir.cleanup()

    def question(self, me_dir, f2py, madtrex, card=None):
        from madgraph.interface import madevent_interface as me
        from madgraph.various import reweight_backend as rb
        if card is not None:
            with open(os.path.join(me_dir, 'Cards', 'reweight_card.dat'), 'w') as f:
                f.write(card)
        question = me.AskRun.__new__(me.AskRun)
        question.me_dir = me_dir
        question.mother_interface = mock.Mock(plugin_path=[])
        question.switch = {}
        with mock.patch.object(me.misc, 'has_f2py', return_value=f2py), \
                mock.patch.object(rb, 'madtrex_is_installed', return_value=madtrex):
            question.check_available_module(dict(self.OPTIONS))
            question.set_default_reweight()
        return question

    def test_mg7_with_both_backends(self):
        q = self.question(self.mg7, f2py=True, madtrex=True)
        self.assertEqual(q.get_allowed_reweight(),
                         ['OFF', 'ON', 'classic', 'madtrex', 'density'])
        self.assertEqual(q.switch['reweight'], 'OFF')

    def test_mg7_without_f2py(self):
        q = self.question(self.mg7, f2py=False, madtrex=True)
        self.assertEqual(q.get_allowed_reweight(), ['OFF', 'ON', 'madtrex'])

    def test_mg7_without_madtrex(self):
        q = self.question(self.mg7, f2py=True, madtrex=False)
        self.assertEqual(q.get_allowed_reweight(), ['OFF', 'ON', 'classic', 'density'])

    def test_mg7_with_neither(self):
        q = self.question(self.mg7, f2py=False, madtrex=False)
        self.assertEqual(q.get_allowed_reweight(), [])
        self.assertEqual(q.switch['reweight'], 'Not Avail.')

    def test_madevent_is_unchanged(self):
        for madtrex in (True, False):
            q = self.question(self.madevent, f2py=True, madtrex=madtrex)
            self.assertEqual(q.get_allowed_reweight(), ['OFF', 'ON', 'density'])
        q = self.question(self.madevent, f2py=False, madtrex=True)
        self.assertEqual(q.get_allowed_reweight(), [])

    def test_switch_value_from_the_card(self):
        q = self.question(self.mg7, True, True, card="change backend madtrex\nlaunch\n")
        self.assertEqual(q.switch['reweight'], 'madtrex')
        q = self.question(self.mg7, True, True, card="change backend auto\nlaunch\n")
        self.assertEqual(q.switch['reweight'], 'ON')
        q = self.question(self.mg7, True, True,
                          card="change particle_in_density_matrix 3\nlaunch\n")
        self.assertEqual(q.switch['reweight'], 'density')
        # a backend that cannot run here is just ON
        q = self.question(self.mg7, True, False, card="change backend madtrex\nlaunch\n")
        self.assertEqual(q.switch['reweight'], 'ON')
        # a madevent output does not read the backend line
        q = self.question(self.madevent, True, True, card="change backend classic\nlaunch\n")
        self.assertEqual(q.switch['reweight'], 'ON')

    def test_commented_density_option_is_not_density_mode(self):
        import madgraph
        from madgraph.interface import common_run_interface as common_run
        template = os.path.join(madgraph.MG5DIR, 'madgraph', 'iolibs',
                                'template_files', 'mg7', 'reweight_card_default.dat')
        with open(template) as f:
            default = f.read()
        # the default card documents the option in a comment
        self.assertIn('change particle_in_density_matrix', default)
        self.assertFalse(common_run.is_density_reweight_card(default))
        self.assertFalse(common_run.is_density_reweight_card(
            "launch # change particle_in_density_matrix 3\n"))
        self.assertTrue(common_run.is_density_reweight_card(
            "# comment\n  change  particle_in_density_matrix [6, -6] # tops\nlaunch\n"))

        q = self.question(self.mg7, True, True, card=default)
        self.assertEqual(q.switch['reweight'], 'ON')

        cards = os.path.join(self.mg7, 'Cards')
        with open(os.path.join(cards, 'reweight_card_default.dat'), 'w') as f:
            f.write(default)
        with open(os.path.join(cards, 'density_card_default.dat'), 'w') as f:
            f.write("change particle_in_density_matrix [6, -6]\nlaunch\n")
        edited = default + "\nlaunch\nset MT 175\n"
        path = os.path.join(cards, 'reweight_card.dat')
        with open(path, 'w') as f:
            f.write(edited)
        # ON keeps the user's card, density replaces it
        q.get_cardcmd_for_reweight('ON')
        with open(path) as f:
            self.assertEqual(f.read(), edited)
        q.get_cardcmd_for_reweight('density')
        with open(path) as f:
            self.assertTrue(common_run.is_density_reweight_card(f.read()))

    def test_a_backend_picked_in_the_question_survives_the_card_sync(self):
        q = self.question(self.mg7, True, True, card="launch\nset MT 175\n")
        self.assertEqual(q.switch['reweight'], 'ON')
        for value in ('classic', 'madtrex'):
            q.switch['reweight'] = value
            self.assertEqual(q.switch_value_from_card_reweight(), value)
        # also over the card's own backend line, which only replaces ON
        with open(os.path.join(self.mg7, 'Cards', 'reweight_card.dat'), 'w') as f:
            f.write("change backend classic\nlaunch\n")
        q.switch['reweight'] = 'madtrex'
        self.assertEqual(q.switch_value_from_card_reweight(), 'madtrex')
        q.switch['reweight'] = 'ON'
        self.assertEqual(q.switch_value_from_card_reweight(), 'classic')

    def test_backend_values_enable_the_card(self):
        from madgraph.interface.madevent_interface import AskRunEditCard
        spec = [c for c in AskRunEditCard.switch_cards if c['key'] == 'reweight'][0]
        for value in ('ON', 'classic', 'madtrex', 'density'):
            self.assertTrue(spec['on']({'reweight': value}), value)
        q = self.question(self.mg7, True, True, card="launch\n")
        self.assertEqual(q.get_cardcmd_for_reweight('madtrex'), [])


class TestPostProcessingIsSkippedWhenThereIsNothingToDo(unittest.TestCase):
    """A plain generate/output/launch announced a post-processing step with
    nothing after the colon, and built the run interface to do nothing.

    The guard that was there counted any switch that is not "off", which is a
    different question from whether any driver will run: "Not Avail." is not
    off, and a shower switch set to anything but Pythia8 selects nothing here.
    """

    def tools_for(self, switch):
        """The tool list run_selected_tools builds, without running it."""

        from madgraph.mg7 import launch
        return launch.selected_tools(switch)

    def test_a_not_available_switch_selects_no_tool(self):
        """The case from a real run: Delphes is not installed, so the detector
        switch reads "Not Avail." -- which is not "off"."""

        switch = {'shower': 'OFF', 'detector': 'Not Avail.',
                  'analysis': 'OFF', 'madspin': 'OFF', 'reweight': 'OFF'}
        self.assertEqual(self.tools_for(switch), [])

    def test_everything_off_selects_no_tool(self):
        switch = {'shower': 'OFF', 'detector': 'OFF', 'analysis': 'OFF',
                  'madspin': 'OFF', 'reweight': 'OFF'}
        self.assertEqual(self.tools_for(switch), [])

    def test_exroot_selects_no_tool(self):
        """analysis = ExRoot is the default when ExRootAnalysis is installed,
        but mg7 has no driver for it: it must neither run anything nor force
        the LHE output."""

        switch = {'shower': 'OFF', 'detector': 'OFF', 'analysis': 'ExRoot',
                  'madspin': 'OFF', 'reweight': 'OFF'}
        self.assertEqual(self.tools_for(switch), [])

    def test_a_real_selection_still_selects(self):
        switch = {'shower': 'Pythia8', 'detector': 'Not Avail.',
                  'analysis': 'OFF', 'madspin': 'ON', 'reweight': 'OFF'}
        self.assertEqual(self.tools_for(switch), ['MadSpin', 'Pythia8 shower'])

    def test_run_selected_tools_returns_before_building_anything(self):
        """With no tool selected it must not construct MG7RunCmd -- that is
        what printed the MADEVENT banner and the configuration lines."""

        from madgraph.mg7 import launch

        class _Process(object):
            run_path = '/nonexistent/run_01'

        switch = {'shower': 'OFF', 'detector': 'Not Avail.',
                  'analysis': 'OFF', 'madspin': 'OFF', 'reweight': 'OFF'}
        # _find_event_file would fail on the fake path, and MG7RunCmd would
        # fail harder: returning early means neither is reached
        launch.run_selected_tools(switch, _Process())


class TestPostProcessingResultsStayInMemory(unittest.TestCase):
    """The tool drivers book their runs in a madevent results database, which
    madevent writes to HTML/results.pkl and renders as crossx.html. The mg7
    output has no HTML/ directory: store_result, at the end of every
    post-processing run, logged "ERROR: I/O error (2): No such file or
    directory", and a stale crossx.html was left at the process root.
    """

    def setUp(self):
        import io

        self.path = tempfile.mkdtemp(prefix='mg7_results_')
        os.mkdir(os.path.join(self.path, 'Events'))
        self.captured = io.StringIO()
        self.handler = logging.StreamHandler(self.captured)
        self.logger = logging.getLogger('madgraph.files')
        self.logger.addHandler(self.handler)

    def tearDown(self):
        self.logger.removeHandler(self.handler)
        shutil.rmtree(self.path)

    def test_store_result_bookkeeping_writes_nothing(self):
        import madgraph.various.banner as banner_mod
        from madgraph.mg7.run_interface import MG7RunCmd

        # load_results_db only needs me_dir, process and the model name
        # (__del__ reads the other two); building a real MG7RunCmd needs a
        # whole mg7 output
        cmd = object.__new__(MG7RunCmd)
        cmd.stop_for_runweb = False
        cmd.force_run = True
        cmd.me_dir = self.path
        cmd.process = ['p p > t t~']
        cmd.find_model_name = lambda: 'sm'
        cmd.load_results_db()

        run_card = banner_mod.RunCardMG7()
        run_card['run_tag'] = 'tag_1'
        # what set_run_name, do_decay_events and store_result do with it
        cmd.results.add_run('run_01', run_card)
        cmd.results.add_run('run_01_decayed_1', run_card)
        cmd.results.add_detail('nb_event', 200)
        cmd.results.update('MadSpin Done', 'parton', makehtml=True)
        cmd.results.update('Done', 'pythia', makehtml=False, error=True)
        cmd.results.save()

        self.assertEqual(self.captured.getvalue(), '')
        self.assertEqual(os.listdir(self.path), ['Events'])
        self.assertEqual(cmd.results.current['run_name'], 'run_01_decayed_1')
        self.assertEqual(cmd.results.current['nb_event'], 200)


@unittest.skipUnless(mg7_bootstrap.madspace_is_installed(),
                     'madspace is not installed')
class MG7MeFrameTest(unittest.TestCase):
    """run_card me_frame -> the particle list the matrix element is boosted
    into, and the number of incoming particles the boost starts from."""

    # a collision of two gluons into a Z plus gluons, so that particle 3 is
    # massive (a frame can be asked for it) and the others are not
    MASSES = {21: 0.0, 23: 91.188}

    def resolve(self, me_frame, is_decay, particle_count=4, outgoing=None):
        """``outgoing``, if given, lists the final states of several
        subprocesses of one output (g g > each of them)"""
        from madgraph.mg7 import launch as mg7_launch
        process = object.__new__(mg7_launch.MadgraphProcess)
        process.run_card = {'beam': {'me_frame': me_frame}}
        process.is_decay = is_decay
        incoming = [23] if is_decay else [21, 21]
        if outgoing is None:
            outgoing = [[23] + [21] * (particle_count - len(incoming) - 1)]
        process.subprocess_data = [{'incoming': incoming, 'outgoing': final}
                                   for final in outgoing]
        process.get_mass = lambda pid: self.MASSES[pid]
        process.init_me_frame()
        return process.me_frame, process.incoming_count

    def test_the_default_applies_no_boost(self):
        """[] is the default: the matrix element sees the momenta in the frame
        they are generated in, which is what mg7 did before me_frame existed."""
        self.assertEqual(self.resolve([], False), ([], 2))
        self.assertEqual(self.resolve([], True), ([], 1))

    def test_an_explicit_frame_is_passed_through(self):
        self.assertEqual(self.resolve([1, 2], False), ([1, 2], 2))
        self.assertEqual(self.resolve([3], False), ([3], 2))   # the Z, massive
        self.assertEqual(self.resolve([3, 4], False), ([3, 4], 2))

    def test_a_decay_keeps_what_the_card_asks_for(self):
        """[1] is a decay's equivalent of the partonic centre of mass, but the
        card is never second-guessed: [1, 2] on a decay is the rest frame of
        the decaying particle plus the first decay product, and is left alone."""
        self.assertEqual(self.resolve([1], True), ([1], 1))
        self.assertEqual(self.resolve([1, 2], True), ([1, 2], 1))

    def test_a_massless_particle_has_no_rest_frame(self):
        """Boosting to it divides by its vanishing mass and turns every
        momentum into a NaN, with nothing to say what went wrong."""
        with self.assertRaises(ValueError) as caught:
            self.resolve([4], False)          # leg 4 is a gluon
        self.assertIn('massless', str(caught.exception))
        # two particles whose sum is massive are fine, even if each is massless
        self.assertEqual(self.resolve([2, 4], False), ([2, 4], 2))

    def test_out_of_range_particle_is_rejected_before_the_compile(self):
        """madspace would catch this too, but only once the integrands are
        built -- after every matrix-element library has been compiled."""
        with self.assertRaises(ValueError) as caught:
            self.resolve([5], False, particle_count=4)
        self.assertIn('4 external particles', str(caught.exception))
        with self.assertRaises(ValueError):
            self.resolve([0], False)

    def test_mixed_multiplicities_check_every_subprocess(self):
        """An output can mix multiplicities (MLM merging). Every subprocess is
        checked against its own particles, whichever comes first: the bigger
        one first used to pass the range check, and the massless check then
        indexed past the end of the smaller one (a bare IndexError)."""
        mixed = [[23, 21, 21], [23, 21]]      # g g > z g g and g g > z g
        for outgoing in (mixed, mixed[::-1]):
            for me_frame in ([5], [3, 5]):
                with self.assertRaises(ValueError) as caught:
                    self.resolve(me_frame, False, outgoing=outgoing)
                message = str(caught.exception)
                self.assertIn('me_frame particle 5 out of range', message)
                self.assertIn('21 21 > 23 21 has 4 external particles',
                              message)
                self.assertIn('mixes subprocesses with 4, 5', message)
            # a particle every subprocess has is fine
            self.assertEqual(self.resolve([3], False, outgoing=outgoing),
                             ([3], 2))
            self.assertEqual(self.resolve([3, 4], False, outgoing=outgoing),
                             ([3, 4], 2))

    def test_the_massless_check_covers_every_subprocess(self):
        """Particle 4 is a Z in g g > z z g but a gluon in g g > z g."""
        with self.assertRaises(ValueError) as caught:
            self.resolve([4], False, outgoing=[[23, 23, 21], [23, 21]])
        self.assertIn('massless (pdg [21])', str(caught.exception))
        self.assertEqual(
            self.resolve([4], False, outgoing=[[23, 23, 21], [23, 23]]),
            ([4], 2))


@unittest.skipUnless(mg7_bootstrap.madspace_is_installed(),
                     'madspace is not installed')
class TestForceLHEOutput(unittest.TestCase):
    """The events are written as npy by default; the run_card is switched to
    the LHE format only when something that reads LHE will run."""

    def setUp(self):
        import madgraph
        from madgraph.mg7 import launch
        from madgraph.various.banner import RunCardMG7
        self.launch = launch
        self.tmpdir = tempfile.TemporaryDirectory()
        self.cwd = os.getcwd()
        os.chdir(self.tmpdir.name)
        os.mkdir('Cards')
        template = os.path.join(madgraph.MG5DIR, 'madgraph', 'iolibs',
                                'template_files', 'mg7', 'run_card.toml')
        self.assertTrue(os.path.isfile(template), template)
        card = RunCardMG7()
        card.write(self.card, template=template)

    def tearDown(self):
        os.chdir(self.cwd)
        self.tmpdir.cleanup()

    card = os.path.join('Cards', 'run_card.toml')

    def output_format(self):
        import tomllib
        with open(self.card, 'rb') as f:
            return tomllib.load(f)['output']['output_format']

    def edit(self, old, new):
        with open(self.card) as f:
            text = f.read()
        self.assertIn(old, text)
        with open(self.card, 'w') as f:
            f.write(text.replace(old, new, 1))

    def test_default_is_npy(self):
        self.assertEqual(self.output_format(), 'lhe_npy')

    def test_nothing_to_do_keeps_npy(self):
        self.launch.force_lhe_output_if_needed({})
        self.launch.force_lhe_output_if_needed(
            {'shower': 'OFF', 'detector': 'Not Avail.', 'analysis': 'ExRoot',
             'madspin': 'OFF', 'reweight': 'OFF'})
        self.assertEqual(self.output_format(), 'lhe_npy')

    def test_tool_forces_lhe(self):
        self.launch.force_lhe_output_if_needed({'shower': 'Pythia8'})
        self.assertEqual(self.output_format(), 'lhe')

    def test_time_of_flight_forces_lhe(self):
        self.edit('time_of_flight = -1.0', 'time_of_flight = 0.5')
        self.launch.force_lhe_output_if_needed({})
        self.assertEqual(self.output_format(), 'lhe')

    def test_scan_card_survives(self):
        """A scan value is not a valid RunCardMG7 entry: the card is edited
        as text, and only on its output_format line."""
        self.edit('ebeam1 = 6500.0', 'ebeam1 = "scan:[6500, 7000]"')
        self.launch.force_lhe_output_if_needed({})
        self.launch.force_lhe_output_if_needed({'madspin': 'ON'})
        self.assertEqual(self.output_format(), 'lhe')
        with open(self.card) as f:
            self.assertIn('ebeam1 = "scan:[6500, 7000]"', f.read())

    def test_missing_output_format_line(self):
        with open(self.card, 'w') as f:
            f.write('[run]\nseed = 3\n')
        self.launch.force_lhe_output_if_needed({'madspin': 'ON'})
        self.assertEqual(self.output_format(), 'lhe')

    def test_reweighting_forces_lhe_for_the_classic_module_only(self):
        from madgraph.various import reweight_backend as rb
        madtrex = rb.Decision('madtrex', 'param')
        self.launch.force_lhe_output_if_needed({'reweight': 'ON'}, madtrex)
        self.assertEqual(self.output_format(), 'lhe_npy')
        # without a decision (no card, no launch) nothing is reweighted
        self.launch.force_lhe_output_if_needed({'reweight': 'ON'}, None)
        self.assertEqual(self.output_format(), 'lhe_npy')
        self.launch.force_lhe_output_if_needed({'reweight': 'ON'},
                                               rb.Decision('classic', 'classic'))
        self.assertEqual(self.output_format(), 'lhe')


@unittest.skipUnless(mg7_bootstrap.madspace_is_installed(),
                     'madspace is not installed')
class TestNpyToLHE(unittest.TestCase):
    """npy_to_lhe rebuilds the LHE file of an npy run from the header.lhe
    written next to the events (the compact_npy completion is covered by comparing a
    real run against its output_format = "lhe" twin, which needs a process)."""

    def setUp(self):
        import numpy as np
        from madgraph.mg7 import npy_to_lhe
        self.np = np
        self.npy_to_lhe = npy_to_lhe
        self.ms = npy_to_lhe._madspace()
        self.tmpdir = tempfile.TemporaryDirectory()
        self.run = os.path.join(self.tmpdir.name, 'Events', 'run_01')
        os.makedirs(self.run)

    def tearDown(self):
        self.tmpdir.cleanup()

    def write_lhe_npy(self):
        """Two e+ e- > mu+ mu- events in the lhe_npy layout, the second one
        padded with an empty particle slot."""
        fields = [('process_id', '<i4'), ('weight', '<f8'), ('scale', '<f8'),
                  ('alpha_qed', '<f8'), ('alpha_qcd', '<f8'),
                  ('rwgt_1', '<f8'), ('rwgt_2', '<f8')]
        names = ('pdg_id', 'status_code', 'mother1', 'mother2', 'color',
                 'anti_color', 'px', 'py', 'pz', 'energy', 'mass', 'lifetime',
                 'spin')
        for i in range(5):
            fields += [('part%d_%s' % (i + 1, n), '<i4' if j < 6 else '<f8')
                       for j, n in enumerate(names)]
        events = self.np.zeros(2, dtype=fields)
        rows = [(-11, -1, 0, 0, 0, 0, 0., 0., 500., 500.),
                (11, -1, 0, 0, 0, 0, 0., 0., -500., 500.),
                (-13, 1, 1, 2, 0, 0, 100., 0., 489.9, 500.),
                (13, 1, 1, 2, 0, 0, -100., 0., -489.9, 500.)]
        for n in range(2):
            events['weight'][n] = 0.5
            events['scale'][n] = 1000.
            events['rwgt_1'][n] = 0.4 + n
            events['rwgt_2'][n] = 0.6
            for i, row in enumerate(rows):
                for name, value in zip(names, row):
                    events['part%d_%s' % (i + 1, name)][n] = value
        self.np.save(os.path.join(self.run, 'events.npy'), events)

    def save_meta(self):
        """The header.lhe an npy run writes next to its events."""
        ms = self.ms
        meta = ms.LHEMeta(
            beam1_pdg_id=-11, beam2_pdg_id=11, beam1_energy=500.,
            beam2_energy=500., beam1_pdf_id=-1, beam2_pdf_id=-1,
            weight_mode=4, processes=[ms.LHEProcess(0.5, 0.01, 0.5, 1)],
            headers=[ms.LHEHeader(name="MG7Seed", content="7"),
                     ms.LHEHeader(name="initrwgt",
                                  content='<weight id="1">a</weight>')])
        writer = ms.LHEFileWriter(os.path.join(self.run, 'header.lhe'), meta)
        del writer

    def test_lhe_npy_round_trip(self):
        from madgraph.various import lhe_parser
        self.write_lhe_npy()
        self.save_meta()
        output = self.npy_to_lhe.convert('run_01', me_dir=self.tmpdir.name)
        self.assertEqual(output, os.path.join(self.run, 'events.lhe.gz'))
        lhe = lhe_parser.EventFile(output)
        self.assertIn('<MG7Seed>', lhe.banner)
        self.assertIn('<initrwgt>', lhe.banner)
        events = list(lhe)
        self.assertEqual(len(events), 2)
        self.assertEqual([p.pid for p in events[0]], [-11, 11, -13, 13])
        self.assertEqual([p.status for p in events[1]], [-1, -1, 1, 1])
        self.assertAlmostEqual(events[0][2].px, 100.)
        self.assertAlmostEqual(events[1].wgt, 0.5)
        self.assertEqual(events[1].parse_reweight(), {'1': 1.4, '2': 0.6})

    def test_default_picks_unconverted_run(self):
        self.write_lhe_npy()
        self.save_meta()
        self.npy_to_lhe.main(['--no-gzip'], me_dir=self.tmpdir.name)
        self.assertTrue(os.path.exists(os.path.join(self.run, 'events.lhe')))
        with self.assertRaises(SystemExit):
            # nothing left to convert
            self.npy_to_lhe.main([], me_dir=self.tmpdir.name)

    def test_run_without_saved_header(self):
        self.write_lhe_npy()
        self.assertFalse(self.npy_to_lhe.can_convert(self.run))
        with self.assertRaises(FileNotFoundError):
            self.npy_to_lhe.convert(self.run)

    def test_compact_scalup_is_the_larger_factorisation_scale(self):
        """The compact_npy completion writes SCALUP as the direct LHE output
        does: max(mu_F1, mu_F2), mu_R for a beam without a PDF."""
        both = self.np.zeros(2, dtype=[('ren_scale', '<f8'), ('fact_scale1', '<f8'),
                                       ('fact_scale2', '<f8')])
        both['ren_scale'] = [30., 30.]
        both['fact_scale1'] = [80., 50.]
        both['fact_scale2'] = [70., 90.]
        self.assertEqual(list(self.npy_to_lhe._scalup(both)), [80., 90.])
        beam1 = self.np.zeros(1, dtype=[('ren_scale', '<f8'), ('fact_scale1', '<f8')])
        beam1['ren_scale'], beam1['fact_scale1'] = 30., 80.
        self.assertEqual(list(self.npy_to_lhe._scalup(beam1)), [80.])
        # e+ e-, or a run that dropped the systematics inputs
        none = self.np.zeros(1, dtype=[('ren_scale', '<f8')])
        none['ren_scale'] = 30.
        self.assertEqual(list(self.npy_to_lhe._scalup(none)), [30.])


@unittest.skipUnless(mg7_bootstrap.madspace_is_installed(),
                     'madspace is not installed')
class TestHistogramSwitches(unittest.TestCase):
    """[run] weighted_histograms / postprocessing_histograms."""

    def test_defaults(self):
        from madgraph.various.banner import RunCardMG7
        card = RunCardMG7()
        self.assertIs(card['histograms.weighted_histograms'], False)
        self.assertIs(card['histograms.postprocessing_histograms'], True)

    def test_mean_ignores_under_and_overflow(self):
        """Both histogram kinds carry the under/overflow bins first and last;
        they have no position and must not shift the in-range bins."""
        from madgraph.mg7 import launch
        mean = launch.MadgraphProcess._histogram_mean
        # bins [0,10) and [10,20) with weights 1 and 3, plus 100 in overflow
        self.assertAlmostEqual(mean(0., 20., [5., 1., 3., 100.]), 12.5)
        self.assertIsNone(mean(0., 20., [5., 0., 0., 100.]))

    def test_postprocessing_off_builds_no_event_histograms(self):
        from madgraph.mg7 import launch
        from madgraph.various.banner import RunCardMG7
        process = launch.MadgraphProcess.__new__(launch.MadgraphProcess)
        process.run_card = RunCardMG7()
        process.run_card['histograms.postprocessing_histograms'] = False
        process.hist_data = [launch.HistItem(None, 0., 1., 10, 'weight', True)]
        self.assertIsNone(process.build_event_histograms())
        self.assertIsNone(process.event_histograms)


@unittest.skipUnless(mg7_bootstrap.madspace_is_installed(),
                     'madspace is not installed')
class MG7ObservablePidsTest(unittest.TestCase):
    """Which pdg ids a cut or histogram observable is built with.

    Group selections work on clean_pids' unsigned representatives, but a
    same-flavour opposite-sign pair needs the signed pdg ids of the actual
    flavours, consistent over every flavour a subprocess groups together."""

    def setUp(self):
        from madgraph.mg7 import launch as mg7_launch
        self.launch = mg7_launch

    @staticmethod
    def meta(outgoing, options):
        return {
            'incoming': [81, -81],
            'outgoing': outgoing,
            'flavors': [{'index': i, 'options': [option], 'mirror': False}
                        for i, option in enumerate(options)],
        }

    @staticmethod
    def kwargs(observable, groups=([11, -11, 13, -13],)):
        return {'observable': observable, 'select_pids': list(groups),
                'name': 'lepton-%s' % observable}

    def test_unsigned_observables_keep_the_representatives(self):
        meta = self.meta([-82, 82, 21, 21], [[2, -2, -11, 11, 21, 21]])
        self.assertEqual(
            self.launch.observable_pids(meta, self.kwargs('pair_mass')),
            [1, 1, 11, 11, 21, 21])

    def test_sfos_gets_the_signed_flavours(self):
        meta = self.meta([-82, 82, 21, 21], [[2, -2, -11, 11, 21, 21],
                                             [4, -4, -13, 13, 21, 21]])
        self.assertEqual(
            self.launch.observable_pids(meta, self.kwargs('sfos_pair_mass')),
            [2, -2, -11, 11, 21, 21])

    def test_a_merged_b_quark_is_selected_as_a_bottom(self):
        # sm-no_b_mass merges the b with the light quarks
        meta = self.meta([-82, 83, 81, -81], [[2, -1, -11, 12, 5, -5],
                                              [4, -3, -11, 12, 5, -5]])
        bottom = self.kwargs('pt', ([5, -5],))
        self.assertEqual(self.launch.observable_pids(meta, bottom, strict=True),
                         [1, 1, 11, 12, 5, 5])

    def test_a_merged_subprocess_takes_the_flavours_of_its_members(self):
        member = self.meta([-82, 82, 81, -81], [[2, -2, -11, 11, 1, -1],
                                                 [2, -2, -13, 13, 3, -3]])
        merged = {'incoming': [81, -81], 'outgoing': [-82, 82, 81, -81],
                  'subprocesses': [0],
                  'flavors': [{'subprocess': 0, 'flavor': 0},
                              {'subprocess': 0, 'flavor': 1}]}
        jets = self.kwargs('pt', ([1, -1, 3, -3, 21],))
        self.assertEqual(
            self.launch.observable_pids(merged, jets, [member], strict=True),
            [1, 1, 11, 11, 1, 1])

    def test_flavours_in_different_groups_refuse_a_cut_only(self):
        meta = self.meta([-82, 82, 21], [[2, -2, -11, 11, 21],
                                         [2, -2, -13, 13, 21]])
        electrons = self.kwargs('pt', ([11, -11],))
        with self.assertRaises(ValueError) as error:
            self.launch.observable_pids(meta, electrons, strict=True)
        self.assertIn('apply_flavor_grouping', str(error.exception))
        # a histogram keeps the representatives
        self.assertEqual(self.launch.observable_pids(meta, electrons),
                         [1, 1, 11, 11, 21])

    def test_sfos_refuses_flavours_that_pair_differently(self):
        # e+ e- mu+ mu- and e+ mu- mu+ e-: the same momenta, different pairs
        meta = self.meta([-82, 82, -82, 82], [[2, -2, -11, 11, -13, 13],
                                              [2, -2, -11, 13, -13, 11]])
        with self.assertRaises(ValueError) as error:
            self.launch.observable_pids(meta, self.kwargs('sfos_pair_mass'))
        self.assertIn('apply_flavor_grouping', str(error.exception))


@unittest.skipUnless(mg7_bootstrap.madspace_is_installed(),
                     'madspace is not installed')
class MG7CkkwlMergingCutTest(unittest.TestCase):
    """The CKKW-L merging cut (ktdurham / ptlund) built per subprocess: its
    merging legs, flavours and beams, as madevent's setcuts.f picks them."""

    def setUp(self):
        from madgraph.mg7 import launch as mg7_launch
        import madspace as ms
        self.launch = mg7_launch
        self.ms = ms

    def run_card(self, **merging):
        card = bannermod.RunCardMG7()
        for key, value in merging.items():
            card.set('merging.' + key, value)
        return card

    def process(self, card, leptonic=False):
        process = types.SimpleNamespace(is_decay=False, run_card=card,
                                        leptonic=leptonic)
        self.launch.MadgraphProcess.init_merging_cut(process)
        return process

    @staticmethod
    def meta(incoming, outgoing, options, on_shell=()):
        # p p > z j j, z > e+ e- when on_shell = [1]
        return {
            'incoming': incoming,
            'outgoing': outgoing,
            'flavors': [{'index': 0, 'options': [list(o) for o in options],
                         'mirror': False}],
            'channels': [{
                'vertices': [['i1', 'i0', 'p0'], ['o0', 'o1', 'p1'],
                             ['o2', 'o3', 'p2'], ['p0', 'p2', 'p1']],
                'on_shell_propagators': list(on_shell),
                'diagrams': [{'diagram': 1,
                              'permutation': list(range(len(incoming) + len(outgoing)))}],
            }],
        }

    def build(self, process, meta):
        subprocess = types.SimpleNamespace(
            meta=meta, unmerged_meta=None, process=process,
            flavor_pids=lambda: [meta['flavors'][0]['options'][0]])
        subprocess.merging_leg_mask = types.MethodType(
            self.launch.MadgraphSubprocess.merging_leg_mask, subprocess)
        return self.launch.MadgraphSubprocess.build_merging_cut(subprocess)

    def build_amplicol(self, process, meta):
        from madgraph.mg7.subprocess_amplicol import AmplicolSubprocess
        subprocess = object.__new__(AmplicolSubprocess)
        subprocess.meta, subprocess.unmerged_meta = meta, None
        subprocess.process = process
        return subprocess.build_merging_cut()

    def test_amplicol_ptlund_ignores_non_merging_flavours(self):
        """e and mu grouped as one [amplicol] flavour: the leptons are no
        merging legs, so the ptlund cut does not depend on them"""
        process = self.process(self.run_card(ptlund=20.0))
        meta = self.meta([81, -81], [-82, 82, 81, -81],
                         [[2, -2, -11, 11, 1, -1], [2, -2, -13, 13, 1, -1]])
        cut = self.build_amplicol(process, meta)
        self.assertEqual(cut.scale.merging_leg_indices(), [4, 5])
        # a different merging-leg flavour changes the splittings
        meta = self.meta([81, -81], [-82, 82, 81, -81],
                         [[2, -2, -11, 11, 1, -1], [2, -2, -11, 11, 4, -4]])
        with self.assertRaises(RuntimeError):
            self.build_amplicol(process, meta)

    def test_no_merging_cut_without_ktdurham_or_ptlund(self):
        self.assertIsNone(self.process(self.run_card()).merging_cut)

    def test_ktdurham_merging_legs_skip_leptons_and_decay_products(self):
        process = self.process(self.run_card(ktdurham=30.0))
        measure, value, pdgs = process.merging_cut
        self.assertEqual(measure, self.ms.MergingScale.Measure.kt_durham)
        self.assertEqual(value, 30.0)
        self.assertIn(21, pdgs)
        options = [[2, -2, -11, 11, 21, 21]]
        cut = self.build(process, self.meta([81, -81], [-82, 82, 21, 21], options))
        self.assertEqual(cut.min, 30.0)
        self.assertEqual(cut.scale.merging_leg_indices(), [4, 5])
        self.assertTrue(cut.scale.bounds_pt())
        # the jets of p p > z, z > j j are decay products: nothing to merge
        cut = self.build(process, self.meta(
            [81, -81], [21, 21, -82, 82], [[2, -2, 21, 21, -11, 11]], on_shell=[1]))
        self.assertIsNone(cut)

    def test_merging_pdgs_restricts_the_legs(self):
        process = self.process(self.run_card(ptlund=20.0, merging_pdgs=[21]))
        self.assertEqual(process.merging_cut[0],
                         self.ms.MergingScale.Measure.pt_lund)
        cut = self.build(process, self.meta(
            [21, 21], [21, 21, 81, -81], [[21, 21, 21, 21, 1, -1]]))
        self.assertEqual(cut.scale.merging_leg_indices(), [2, 3])
        self.assertFalse(cut.scale.bounds_pt())

    def test_flavours_treated_differently_are_refused(self):
        process = self.process(self.run_card(ktdurham=30.0, merging_pdgs=[21, 1, 2]))
        meta = self.meta([21, 21], [21, 21, 81, -81],
                         [[21, 21, 21, 21, 1, -1], [21, 21, 21, 21, 3, -3]])
        with self.assertRaises(ValueError) as error:
            self.build(process, meta)
        self.assertIn('apply_flavor_grouping', str(error.exception))

    def test_a_lepton_collider_has_no_beam_pt_term(self):
        process = self.process(self.run_card(ktdurham=10.0), leptonic=True)
        cut = self.build(process, self.meta(
            [-11, 11], [21, 21, 81, -81], [[-11, 11, 21, 21, 1, -1]]))
        self.assertFalse(cut.scale.bounds_pt())

    def test_ckkwl_scale_has_no_alpha_s_or_pdf_ladder(self):
        card = bannermod.RunCardMG7()
        card.set('scale.dynamical_scale_choice', 'mlm')
        self.assertTrue(self.launch.mlm_pdf_ladder(card, True))
        card.set('scale.dynamical_scale_choice', 'ckkwl')
        self.assertFalse(self.launch.mlm_pdf_ladder(card, True))

    def test_ckkwl_scale_clusters_over_all_diagrams(self):
        card = bannermod.RunCardMG7()
        card.set('beam.clustering_history', 'diagram')
        card.set('scale.dynamical_scale_choice', 'mlm')
        self.assertEqual(self.launch.mlm_clustering_history(card), 'diagram')
        card.set('scale.dynamical_scale_choice', 'ckkwl')
        self.assertEqual(self.launch.mlm_clustering_history(card), 'all_diagrams')

    def test_the_history_diagram_weight(self):
        """The propagators by default (set mlm mg7), for every matrix element;
        auto (set mlm madevent): |A_i|^2 where the matrix element has
        single-diagram weights (madmatrix), the propagators otherwise
        ([amplicol]), which cannot be asked for |A_i|^2."""
        card = bannermod.RunCardMG7()
        weight = self.launch.mlm_diagram_weight
        self.assertEqual(card['beam']['clustering_diagram_weight'], 'propagator')
        self.assertEqual(weight(card), 'propagator')
        self.assertEqual(weight(card, amplitudes=False), 'propagator')
        card.set('beam.clustering_diagram_weight', 'auto')
        self.assertEqual(weight(card), 'amplitude')
        self.assertEqual(weight(card, amplitudes=False), 'propagator')
        card.set('beam.clustering_diagram_weight', 'amplitude')
        self.assertEqual(weight(card), 'amplitude')
        with self.assertRaises(RuntimeError):
            weight(card, amplitudes=False)
        # a card without the key gets the card default
        self.assertEqual(weight({'beam': {}}), 'propagator')


@unittest.skipUnless(mg7_bootstrap.madspace_is_installed(),
                     'madspace is not installed')
class MG7MLMLineConflictTest(unittest.TestCase):
    """A subprocess whose diagrams put a gluon and a colour singlet on the
    same line, which the MLM history over every diagram cannot tell apart:
    warned about, and clustered along one diagram unless the card chose a
    history (MadgraphSubprocess.check_mlm_line_conflicts)."""

    # u d > u d g with the t-channel line (legs d(2) d(4), or u(1) u(3) g(5))
    # a gluon in one diagram and a Z in another
    CONFLICTS = [(0b01010, 21, 23), (0b10101, 21, 23)]

    def setUp(self):
        from madgraph.mg7 import launch as mg7_launch
        self.launch = mg7_launch

    def subprocess(self, card, conflicts, amplicol=False):
        if amplicol:
            from madgraph.mg7.subprocess_amplicol import AmplicolSubprocess
            subprocess = object.__new__(AmplicolSubprocess)
        else:
            subprocess = object.__new__(self.launch.MadgraphSubprocess)
        subprocess.meta = {'incoming': [2, 1], 'outgoing': [2, 1, 21]}
        subprocess.process = types.SimpleNamespace(
            run_card=card, mlm_clustering=True)
        subprocess.mlm_history = self.launch.mlm_clustering_history(card)
        built = []

        def build_mlm_clustering(options):
            built.append(subprocess.mlm_history)
            return types.SimpleNamespace(line_conflicts=[])
        subprocess.build_mlm_clustering = build_mlm_clustering
        clustering = types.SimpleNamespace(line_conflicts=conflicts)
        return subprocess, clustering, built

    @staticmethod
    def card(**beam):
        card = bannermod.RunCardMG7()
        card.set('scale.dynamical_scale_choice', 'mlm')
        for key, value in beam.items():
            card.set('beam.' + key, value, user=True)
        return card

    def check(self, card, conflicts, amplicol=False, ckkwl=False):
        subprocess, clustering, built = self.subprocess(card, conflicts, amplicol)
        with self.assertLogs('madgraph7', level='WARNING') as logs:
            logging.getLogger('madgraph7').warning('sentinel')
            result = subprocess.check_mlm_line_conflicts(clustering, {}, ckkwl)
        warnings = [r.getMessage() for r in logs.records
                    if r.getMessage() != 'sentinel']
        return subprocess, result is clustering, built, warnings

    def test_no_conflict_changes_nothing(self):
        subprocess, kept, built, warnings = self.check(self.card(), [])
        self.assertTrue(kept)
        self.assertEqual(built, [])
        self.assertEqual(warnings, [])
        self.assertEqual(subprocess.mlm_history, 'madevent')

    def test_default_history_falls_back_to_the_diagram(self):
        subprocess, kept, built, warnings = self.check(self.card(), self.CONFLICTS)
        self.assertFalse(kept)
        self.assertEqual(built, ['diagram'])
        self.assertEqual(subprocess.mlm_history, 'diagram')
        self.assertEqual(len(warnings), 1)
        self.assertIn('u d > u d g', warnings[0])
        # the t-channel line once, from the side with fewer legs
        self.assertIn('g/z joining d(2) d(4)', warnings[0])
        self.assertNotIn('u(1)', warnings[0])
        self.assertIn('clustered along one diagram', warnings[0])
        # the card's clustering_diagram_weight: no second evaluation
        self.assertIn('drawn from its propagators', warnings[0])

    def test_the_fallback_follows_the_diagram_weight(self):
        # madevent's |A_i|^2 (set from a madevent run_card, not by the user)
        card = self.card()
        card.set('beam.clustering_diagram_weight', 'auto')
        subprocess, kept, built, warnings = self.check(card, self.CONFLICTS)
        self.assertEqual(built, ['diagram'])
        self.assertIn('|A_i|^2', warnings[0])
        self.assertTrue(subprocess.mlm_amplitude_history())

    def test_a_history_set_in_the_card_is_kept(self):
        for history in ('all_diagrams', 'madevent'):
            subprocess, kept, built, warnings = self.check(
                self.card(clustering_history=history), self.CONFLICTS)
            self.assertTrue(kept)
            self.assertEqual(built, [])
            self.assertEqual(subprocess.mlm_history, history)
            self.assertEqual(len(warnings), 1)
            self.assertIn('Kept as the run card asks', warnings[0])

    def test_the_diagram_history_needs_no_warning(self):
        subprocess, kept, built, warnings = self.check(
            self.card(clustering_history='diagram'), self.CONFLICTS)
        self.assertTrue(kept)
        self.assertEqual(warnings, [])

    def test_amplicol_falls_back_with_the_propagator_draw(self):
        # [amplicol] has no |A_i|^2: its per-diagram history draws a planar
        # diagram of the event's colour flow from the propagators
        card = self.card()
        card.set('beam.clustering_diagram_weight', 'auto')
        subprocess, kept, built, warnings = self.check(
            card, self.CONFLICTS, amplicol=True)
        self.assertFalse(kept)
        self.assertEqual(built, ['diagram'])
        self.assertEqual(subprocess.mlm_history, 'diagram')
        self.assertIn('drawn from its propagators', warnings[0])

    def test_ckkwl_only_warns(self):
        card = self.card()
        card.set('scale.dynamical_scale_choice', 'ckkwl')
        subprocess, kept, built, warnings = self.check(
            card, self.CONFLICTS, ckkwl=True)
        self.assertTrue(kept)
        self.assertEqual(built, [])
        self.assertIn('ckkwl', warnings[0])

    def test_the_competing_lines_are_grouped_per_line(self):
        from madgraph.mg7.common import describe_line_conflicts
        # q q > h q q: g, a, z and w on the line between the two first quarks
        conflicts = [(0b00101, 22, 21), (0b00101, 21, 23), (0b00101, 21, -24),
                     (0b11010, 21, 24), (0b01001, 21, 23)]
        self.assertEqual(
            describe_line_conflicts(conflicts, [81, -81, 81, -81, 25], limit=1),
            'a/g/z/w joining q(1) q(3); and 1 more line(s)')

    def test_a_permuted_diagram_keeps_its_own_propagators(self):
        """g q > e+ ve g q: diagram 3 is diagram 0's channel with the outgoing
        g and q swapped, so the line the channel calls a gluon (p0) is a
        quark in it. It gets a topology of its own; diagrams agreeing with
        the channel stay on the channel's."""
        card = bannermod.RunCardMG7()
        vertices = [['i0', 'o2', 'p0'], ['o3', 'p0', 'p1'],
                    ['o0', 'o1', 'p2'], ['i1', 'p1', 'p2']]
        channel = {
            'propagators': [21, 81, 24], 'vertices': vertices,
            'on_shell_propagators': [],
            'diagrams': [
                {'diagram': 0, 'permutation': [0, 1, 2, 3, 4, 5],
                 'propagator_pdgs': [21, 81, 24]},
                {'diagram': 3, 'permutation': [0, 1, 2, 3, 5, 4],
                 'propagator_pdgs': [81, 81, 24]},
                {'diagram': 5, 'permutation': [0, 1, 2, 3, 5, 4],
                 'propagator_pdgs': [81, 81, 24]},
            ],
        }
        subprocess = object.__new__(self.launch.MadgraphSubprocess)
        subprocess.meta = {'channels': [channel]}
        subprocess.unmerged_meta = None
        subprocess.incoming_masses = [0.0, 0.0]
        subprocess.outgoing_masses = [0.0] * 4
        subprocess.process = types.SimpleNamespace(
            run_card=card, get_mass=lambda pid: 80.4 if pid == 24 else 0.0,
            get_width=lambda pid: 2.0 if pid == 24 else 0.0)
        topologies, permutations, diagrams = subprocess.mlm_topologies()
        self.assertEqual(diagrams, [[0], [3, 5]])
        self.assertEqual(permutations, [[[0, 1, 2, 3, 4, 5]],
                                        [[0, 1, 2, 3, 5, 4]] * 2])
        self.assertEqual(len(topologies), 2)
        channel['diagrams'][1]['propagator_pdgs'] = [21, 81, 24]
        channel['diagrams'][2]['propagator_pdgs'] = [21, 81, 24]
        topologies, permutations, diagrams = subprocess.mlm_topologies()
        self.assertEqual(diagrams, [[0, 3, 5]])

    def test_the_card_default_is_not_explicit(self):
        card = bannermod.RunCardMG7()
        self.assertFalse(self.launch.mlm_clustering_history_is_explicit(card))
        card.set('beam.clustering_history', 'all_diagrams', user=True)
        self.assertTrue(self.launch.mlm_clustering_history_is_explicit(card))
        # as read back from a written card, and not from one without it
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'run_card.toml')
            card.write(path)
            self.assertTrue(self.launch.mlm_clustering_history_is_explicit(
                bannermod.RunCardMG7(path)))
            bannermod.RunCardMG7().write(path)
            self.assertFalse(self.launch.mlm_clustering_history_is_explicit(
                bannermod.RunCardMG7(path)))

    def test_set_mlm_mg7_is_not_an_explicit_history(self):
        """"set mlm mg7" goes back to the card's defaults: its history is the
        default one, so the line-conflict fallback still applies, also after
        "set mlm madevent" or a history set by hand; "set mlm madevent"
        chooses madevent's history."""
        explicit = self.launch.mlm_clustering_history_is_explicit
        default = bannermod.RunCardMG7()['beam']['clustering_history']
        self.assertEqual(
            bannermod.RunCardMG7._MLM_MG7['beam.clustering_history'], default)
        for before in (None, 'madevent', 'all_diagrams'):
            card = bannermod.RunCardMG7()
            if before == 'madevent':
                card.set_lo_param('mlm', 'madevent')
                self.assertTrue(explicit(card))
            elif before is not None:
                card.set('beam.clustering_history', before, user=True)
            card.set_lo_param('mlm', 'mg7')
            self.assertEqual(card['beam']['clustering_history'], default)
            self.assertEqual(card['scale']['dynamical_scale_choice'], 'mlm')
            self.assertFalse(explicit(card), before)
            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, 'run_card.toml')
                card.write(path)
                reread = bannermod.RunCardMG7(path)
                self.assertFalse(explicit(reread), before)
                self.assertEqual(reread['beam']['clustering_history'], default)
                self.assertEqual(reread['scale']['dynamical_scale_choice'], 'mlm')


@unittest.skipUnless(mg7_bootstrap.madspace_is_installed(),
                     'madspace is not installed')
class MG7DecayProductsTest(unittest.TestCase):
    """Which particles cuts.cut_decays = false leaves uncut: those an
    on-shell (decay-chain) propagator decays into, as MadEvent's check_decay."""

    def setUp(self):
        from madgraph.mg7 import launch as mg7_launch
        self.launch = mg7_launch

    @staticmethod
    def meta(vertices, on_shell, permutation=(0, 1, 2, 3, 4)):
        # p p > z j, z > e+ e-: outgoing e+ e- j
        return {
            'incoming': [21, 81],
            'outgoing': [-82, 82, 81],
            'channels': [{
                'propagators': [81, 23],
                'vertices': vertices,
                'on_shell_propagators': on_shell,
                'diagrams': [{'diagram': 1, 'permutation': list(permutation)}],
            }],
        }

    def test_the_decay_chain_products(self):
        meta = self.meta([['i1', 'i0', 'p0'], ['o0', 'o1', 'p1'],
                          ['p0', 'o2', 'p1']], [1])
        self.assertEqual(self.launch.decay_products(meta), {0, 1})

    def test_no_decay_chain(self):
        meta = self.meta([['i1', 'i0', 'p0'], ['o0', 'o1', 'p1'],
                          ['p0', 'o2', 'p1']], [])
        self.assertEqual(self.launch.decay_products(meta), set())

    def test_a_propagator_built_from_the_beams(self):
        # p1 = i0 + i1 - o2: it decays to everything but o2
        meta = self.meta([['i0', 'i1', 'p0'], ['p0', 'o2', 'p1'],
                          ['o0', 'o1', 'p1']], [1])
        self.assertEqual(self.launch.decay_products(meta), {0, 1})

    def test_read_through_the_permutation(self):
        # event[i] = topology[permutation[i]]: the topology's o0, o1 sit at
        # event outgoing positions 1 and 2
        meta = self.meta([['i1', 'i0', 'p0'], ['o0', 'o1', 'p1'],
                          ['p0', 'o2', 'p1']], [1], permutation=(0, 1, 4, 2, 3))
        self.assertEqual(self.launch.decay_products(meta), {1, 2})


@unittest.skipUnless(mg7_bootstrap.madspace_is_installed(),
                     'madspace is not installed')
class MG7AutoPtjMjjCutNamesTest(unittest.TestCase):
    """The cuts auto_ptj_mjj writes must be ones madspace can build.

    apply_auto_ptj_mjj names a cut after the observable it wants, and
    parse_observable turns that name straight into an ms.Observable option.
    Nothing else checks the two agree, so renaming an observable in madspace
    (m_inv became pair_mass) left the launcher asking for a cut that no longer
    existed, and every merged run with xqcut > 0 died building its cuts --
    before reaching the clustering the cut exists for.

    The two methods are called unbound, on a stand-in carrying just the run
    card: building a real MadgraphProcess needs a process directory, which
    would put this test out of reach of a unit run.
    """

    OUTGOING_PDGS = [21, 21, 25, 1, -1]

    def setUp(self):
        from madgraph.mg7 import launch as mg7_launch
        self.launch = mg7_launch

    def make_process(self, cuts, xqcut=20.0, auto=True):
        return types.SimpleNamespace(is_decay=False, run_card={
            'scale': {'dynamical_scale_choice': 'mlm'},
            'merging': {'xqcut': xqcut, 'auto_ptj_mjj': auto},
            'multiparticles': {'jet': [21, 1, 2, -1, -2],
                               'lepton': [11, 13, -11, -13]},
            'cuts': dict(cuts),
        })

    def apply(self, cuts, **kwargs):
        process = self.make_process(cuts, **kwargs)
        out = {key: dict(values) for key, values in cuts.items()}
        self.launch.MadgraphProcess.apply_auto_ptj_mjj(process, out)
        return process, out

    def test_every_cut_it_writes_builds_an_observable(self):
        import madspace as ms

        process, cuts = self.apply({'jet-pt': {'min': 10.0},
                                    'jet-delta_r': {'min': 0.4}})
        for key in cuts:
            kwargs = self.launch.MadgraphProcess.parse_observable(
                process, key, 'pt')
            # raises TypeError if the observable name is not one madspace knows
            ms.Observable(self.OUTGOING_PDGS, **kwargs)

    def test_it_tightens_the_jet_pt_and_pair_mass_to_xqcut(self):
        _, cuts = self.apply({'jet-pt': {'min': 10.0}}, xqcut=20.0)
        self.assertEqual(cuts['jet-pt']['min'], 20.0)
        self.assertEqual(cuts['jet-pair_mass']['min'], 20.0)

    def test_it_drops_the_jet_cone_cuts(self):
        """A dR cut would carve a hole out of the region the shower fills."""
        _, cuts = self.apply({'jet-delta_r': {'min': 0.4},
                              'jet-lepton-delta_r': {'min': 0.4}})
        self.assertEqual(cuts['jet-delta_r']['min'], 0.0)
        self.assertEqual(cuts['jet-lepton-delta_r']['min'], 0.0)

    def test_with_the_option_off_it_only_zeroes_cuts_above_xqcut(self):
        _, cuts = self.apply({'jet-pt': {'min': 50.0}}, xqcut=20.0, auto=False)
        self.assertEqual(cuts['jet-pt']['min'], 0.0)
        self.assertNotIn('jet-pair_mass', cuts)
        _, cuts = self.apply({'jet-pt': {'min': 10.0}}, xqcut=20.0, auto=False)
        self.assertEqual(cuts['jet-pt']['min'], 10.0)

    def test_it_leaves_an_unmerged_run_alone(self):
        for kwargs in ({'xqcut': 0.0}, {}):
            process = self.make_process({'jet-pt': {'min': 10.0}}, **kwargs)
            if not kwargs:
                process.run_card['scale']['dynamical_scale_choice'] = \
                    'transverse_mass'
            cuts = {'jet-pt': {'min': 10.0}, 'jet-delta_r': {'min': 0.4}}
            self.launch.MadgraphProcess.apply_auto_ptj_mjj(process, cuts)
            self.assertEqual(cuts, {'jet-pt': {'min': 10.0},
                                    'jet-delta_r': {'min': 0.4}})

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
"""The launch of an aMC@NLO process directory, up to the computation itself."""

import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest import mock

from madgraph.interface import amcatnlo_run_interface, common_run_interface
from madgraph.interface import extended_cmd
from madgraph.madevent import gen_crossxhtml
from madgraph.various.banner import RunCardNLO


class NLODirectoryTestCase(unittest.TestCase):
    """The skeleton of a process directory, in self.root"""

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix='mg7_nlo_launch_')
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        for name in ('Cards', 'Events', 'HTML'):
            (self.root / name).mkdir()
        RunCardNLO().write(str(self.root / 'Cards/run_card.dat'))
        for name in ('param_card.dat', 'FO_analyse_card.dat'):
            (self.root / 'Cards' / name).touch()


class TestLaunchWithRunName(NLODirectoryTestCase):
    """'launch LO -n NAME', with the name of an existing run or not"""

    def setUp(self):
        super().setUp()
        gen_crossxhtml.AllResults('loop_sm', ['e+ e- > u u~'], str(self.root)).save()
        patch = mock.patch.object(common_run_interface, 'citation', None)
        patch.start()
        self.addCleanup(patch.stop)

    def session(self):
        """a new session in the directory, whose runs only write one file"""

        command = object.__new__(amcatnlo_run_interface.aMCatNLOCmd)
        command.stop_for_runweb = True
        command.me_dir = str(self.root)
        command.force = False
        command.cluster_mode = 0
        command.run_name = ''
        command.to_store = []
        command.allow_notification_center = False
        command.options = {'automatic_html_opening': False}
        command.proc_characteristics = {'splitting_types': ['QCD'],
                                        'colored_decay': False}
        command.load_results_db()

        switch = dict.fromkeys(('shower', 'madspin', 'reweight', 'madanalysis'), 'OFF')
        switch.update(order='LO', fixed_order='ON')
        command.ask = lambda *args, **opts: (
            switch, mock.Mock(**{'get_cardcmd.return_value': []}))

        def run(cross):
            def run_generate_events(*args):
                rundir = self.root / 'Events' / command.run_name
                rundir.mkdir()
                (rundir / ('cross_%s' % cross)).touch()
                command.results.add_detail('cross', cross)
                command.store_result()
            return run_generate_events

        def launch(line, cross):
            with mock.patch.object(command, 'run_generate_events', run(cross)):
                command.do_launch(line)
            return command.results

        return launch

    def check(self, results, expected):
        """the runs {name: cross-section} of the results and of Events/"""

        self.assertEqual({name: [tag['cross'] for tag in results[name]]
                          for name in results.order},
                         {name: [cross] for name, cross in expected.items()})
        self.assertEqual({run.name: os.listdir(run)
                          for run in (self.root / 'Events').iterdir()},
                         {name: ['cross_%s' % cross]
                          for name, cross in expected.items()})

    def test_same_run_name_again(self):
        """the new run replaces the old one, in Events/ and in the results"""

        self.check(self.session()('LO -n w -f', 1.), {'w': 1.})
        launch = self.session()
        self.check(launch('LO -n w -f', 2.), {'w': 2.})
        # and in the same session
        self.check(launch('LO -n w -f', 3.), {'w': 3.})
        self.check(launch('LO -n v -f', 4.), {'w': 3., 'v': 4.})

    def test_launch_without_name_in_the_same_session(self):
        """each run has its own entry: a launch without a name does not write
        on the run launched before it"""

        launch = self.session()
        self.check(launch('LO -n w -f', 1.), {'w': 1.})
        self.check(launch('LO -f', 2.), {'w': 1., 'run_01_LO': 2.})
        self.check(launch('LO -f', 3.),
                   {'w': 1., 'run_01_LO': 2., 'run_02_LO': 3.})

    def test_run_name_missing_in_the_results(self):
        """a directory in Events/ that the results do not know"""

        (self.root / 'Events' / 'w').mkdir()
        (self.root / 'Events' / 'w' / 'old').touch()
        self.check(self.session()('LO -n w -f', 1.), {'w': 1.})


class TestMadAnalysisSwitch(NLODirectoryTestCase):
    """The madanalysis entry of the launch menu"""

    def setUp(self):
        super().setUp()
        # the same modules on every machine, and no menu on the screen
        for patch in (
                mock.patch.object(amcatnlo_run_interface.misc, 'has_f2py', return_value=False),
                mock.patch.object(amcatnlo_run_interface.misc, 'which', return_value='/bin/bc'),
                mock.patch.object(extended_cmd.ControlSwitch, 'create_question', return_value='')):
            patch.start()
            self.addCleanup(patch.stop)

    def selector(self, ma5=True, entries={}):
        """the menu, with `entries` in input/default_switch.txt"""

        mother = SimpleNamespace(
            me_dir=str(self.root), last_mode='',
            proc_characteristics={'ninitial': 2, 'splitting_types': ['QCD'],
                                  'colored_decay': False},
            options=dict.fromkeys(('f2py_compiler', 'pythia8_path', 'herwig7_path',
                                   'thepeg_path', 'hepmc_path')))
        mother.options['madanalysis5_path'] = str(self.root) if ma5 else None
        with mock.patch.object(extended_cmd.ControlSwitch, 'read_user_default_switch',
                               return_value=('default_switch.txt', entries)):
            return amcatnlo_run_interface.AskRunNLO('', mother_interface=mother)

    def test_hadron_is_on(self):
        """HADRON, the value of the LO menu, is an alias of ON"""

        selector = self.selector()
        self.assertEqual(selector.answer['madanalysis'], 'OFF')
        for value in ('HADRON', 'hadron', 'ON'):
            with self.subTest(value=value):
                self.assertIn(selector.check_value_madanalysis(value), ('ON', True))
                answer = self.selector(entries={'madanalysis': value}).answer
                self.assertEqual(answer['madanalysis'], 'ON')
        selector.default('madanalysis=HADRON')
        self.assertEqual(selector.answer['madanalysis'], 'ON')
        self.assertFalse(selector.check_value_madanalysis('parton'))

    def test_hadron_without_madanalysis(self):
        """refused if MadAnalysis5 is not installed"""

        self.assertFalse(self.selector(ma5=False).check_value_madanalysis('HADRON'))

################################################################################
#
# Copyright (c) 2009 The MadGraph7 Development team and Contributors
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
"""Test the contributor-of-the-day data written by bin/create_release.py.

The release writes input/authors.md, one line per contributor with the date of
the first commit, and the start-up banner thanks whoever's anniversary it is.
Bots and AI agents used to be thanked too, and one person committing under
several names was thanked on several days, most of them wrong.  The git log is
faked here, so nothing depends on the history of the checkout.
"""

from __future__ import absolute_import
import importlib.util
import os
import shutil
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parents[3]
CREATE_RELEASE = ROOT / 'bin' / 'create_release.py'


def load_create_release():
    spec = importlib.util.spec_from_file_location('create_release',
                                                  CREATE_RELEASE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def fake_log(*commits):
    """`git log --pretty=format:%an|%at` for (author, 'YYYY-MM-DD') pairs."""

    lines = []
    for author, day in commits:
        stamp = datetime.strptime(day, '%Y-%m-%d').replace(
            hour=12, tzinfo=timezone.utc).timestamp()
        lines.append('%s|%d' % (author, stamp))
    return '\n'.join(lines)


@unittest.skipUnless(CREATE_RELEASE.exists(),
                     'bin/create_release.py is not shipped in a release')
class TestFirstContributions(unittest.TestCase):

    def setUp(self):
        self.release = load_create_release()

    def first(self, *commits):
        with mock.patch.object(self.release.subprocess, 'check_output',
                               return_value=fake_log(*commits)):
            return self.release.get_first_contributions('.')

    def test_bots_and_ai_agents_are_not_contributors(self):
        found = self.first(('copilot-swe-agent[bot]', '2026-04-12'),
                           ('pre-commit-ci[bot]', '2025-11-03'),
                           ('Copilot', '2026-04-10'),
                           ('Claude', '2026-10-22'),
                           ('Codex', '2026-07-28'),
                           ('Valentin Durupt', '2025-05-02'))
        self.assertEqual(found, {'valentindurupt': '2025-05-02'})

    def test_placeholder_identities_are_not_contributors(self):
        found = self.first(('CHANGE_ME', '2026-10-17'), ('tmp', '2026-08-17'),
                           ('Theo Heimel', '2022-01-01'))
        self.assertEqual(found, {'theoheimel': '2022-01-01'})

    def test_a_person_under_several_names_gets_the_earliest_date(self):
        found = self.first(('Jooorgen', '2026-11-12'),
                           ('Jørgen Teig', '2023-09-28'),
                           ('Jorgen T', '2023-07-13'),
                           ('Zenny', '2026-01-14'),
                           ('Zenny Wettersten', '2023-03-29'),
                           ('zeniheisser', '2022-09-27'),
                           ('vdurupt', '2025-02-14'),
                           ('Valentin Durupt', '2025-05-02'))
        self.assertEqual(found, {'jorgenteig': '2023-07-13',
                                 'zennywettersten': '2022-09-27',
                                 'valentindurupt': '2025-02-14'})

    def test_an_address_given_as_the_name_is_not_lost(self):
        """It used to sanitise to '', which was aliased to oliviermattelaer."""

        found = self.first(('ioannis.tsinikos@tum.de', '2019-12-10'),
                           ('partois@login.nikhef.nl', '2012-10-16'),
                           ('Pierre Artoisenet', '2013-01-01'),
                           ('Olivier Mattelaer', '2009-09-28'))
        self.assertEqual(found, {'ioannistsinikos': '2019-12-10',
                                 'pierreartoisenet': '2012-10-16',
                                 'oliviermattelaer': '2009-09-28'})

    def test_ti5714vi_is_timea_vitos(self):
        found = self.first(('ti5714vi', '2023-08-23'),
                           ('Timea Vitos timea.vitos@thep.lu.se', '2021-11-19'))
        self.assertEqual(found, {'timeavitos': '2021-11-19'})

    def test_frantisek_massaro_is_daniele_massaro(self):
        found = self.first(('Frantisek Massaro', '2024-01-01'),
                           ('Daniele Massaro', '2024-07-04'))
        self.assertEqual(found, {'danielemassaro': '2024-01-01'})

    def test_mg_user_is_marco_zaro(self):
        found = self.first(('mg_user', '2009-01-01'),
                           ('Marco Zaro', '2011-04-15'),
                           ('Olivier Mattelaer', '2009-09-28'))
        self.assertEqual(found, {'marcozaro': '2009-01-01',
                                 'oliviermattelaer': '2009-09-28'})

    def test_sanitize_keeps_letters_nfkd_cannot_split(self):
        sanitize = self.release.sanitize_author
        self.assertEqual(sanitize('Jørgen Teig'), 'jorgenteig')
        self.assertEqual(sanitize('Sébastien Brochet'), 'sebastienbrochet')
        self.assertEqual(sanitize('František Stloukal'), 'frantisekstloukal')
        self.assertEqual(sanitize('Olivier Mattelaer '
                                  '(olivier.mattelaer@uclouvain.be)'),
                         'oliviermattelaer')
        self.assertEqual(sanitize('Marco Zaro marco.zaro@gmail.com'),
                         'marcozaro')

    def test_no_alias_points_at_an_excluded_identity(self):
        for source, target in self.release.ALIAS.items():
            self.assertNotIn(target, self.release.NOT_CONTRIBUTORS, source)


class TestContributorOfTheDayBanner(unittest.TestCase):
    """The block the start-up banner gets on someone's anniversary."""

    def setUp(self):
        import madgraph
        import madgraph.interface.madgraph_interface as madgraph_interface
        import madgraph.various.misc as misc

        self.misc = misc
        self.cmd = madgraph_interface.CmdExtended
        self.saved_banner = self.cmd.intro_banner
        self.mg5dir = tempfile.mkdtemp()
        os.mkdir(os.path.join(self.mg5dir, 'input'))
        with open(os.path.join(self.mg5dir, 'input', 'authors.md'), 'w') as f:
            f.write('valentindurupt 2025-02-14\n'
                    'oliviermattelaer 2009-09-28\n'
                    'zennywettersten 2022-09-27\n')
        patcher = mock.patch.object(madgraph, 'MG5DIR', self.mg5dir)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.cmd.intro_banner = self.saved_banner
        shutil.rmtree(self.mg5dir)

    def block(self, date):
        self.cmd.intro_banner = ''
        egg = self.misc.EasterEgg.__new__(self.misc.EasterEgg)
        with mock.patch.object(self.misc, 'MADEVENT', False):
            egg.post_banner(date)
        return self.cmd.intro_banner

    def test_the_contributor_of_the_day_is_named(self):
        text = self.block((14, 2))
        self.assertIn('CONTRIBUTOR OF THE DAY', text)
        self.assertIn('valentindurupt (first contribution in 2025)', text)
        self.assertNotIn('zennywettersten', text)

    def test_nobody_on_another_day(self):
        self.assertEqual(self.block((15, 2)), '')

    def test_every_line_has_the_banner_width(self):
        """fit_banner_width centres each line on its own length, so one
        column too many shows as a ragged right edge."""

        for line in self.block((14, 2)).strip('\n').split('\n'):
            self.assertEqual(len(line), 60, repr(line))


if __name__ == '__main__':
    unittest.main()

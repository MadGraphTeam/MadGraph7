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
"""Layout of the table of results in crossx.html"""

import os
import shutil
import tempfile
import unittest
from html.parser import HTMLParser

import madgraph.madevent.gen_crossxhtml as gen_crossxhtml
import madgraph.various.banner as banner

pjoin = os.path.join


class TableParser(HTMLParser):
    """rows of (text, rowspan, colspan) of all the cells of the page"""

    def __init__(self, text):
        super().__init__()
        self.rows, self.links, self.in_cell = [], [], False
        self.feed(text)

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == 'tr':
            self.rows.append([])
        elif tag in ('td', 'th'):
            self.rows[-1].append(['', int(attrs.get('rowspan', 1)),
                                  int(attrs.get('colspan', 1))])
            self.in_cell = True
        elif tag == 'a' and 'href' in attrs:
            self.links.append(attrs['href'])

    def handle_endtag(self, tag):
        if tag in ('td', 'th', 'tr'):
            self.in_cell = False

    def handle_data(self, data):
        if self.in_cell:
            self.rows[-1][-1][0] += data


class TestCrossxHTML(unittest.TestCase):

    def setUp(self):
        self.path = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.path)
        os.mkdir(pjoin(self.path, 'Events'))
        os.mkdir(pjoin(self.path, 'HTML'))
        self.results = gen_crossxhtml.AllResultsNLO('sm', 'p p > e+ ve [QCD]', self.path)

    def add_run(self, name, with_banner=True, nb_event=0):
        run_card = banner.RunCardNLO()
        run_card['run_tag'] = 'tag_1'
        os.mkdir(pjoin(self.path, 'Events', name))
        if with_banner:
            open(pjoin(self.path, 'Events', name, '%s_tag_1_banner.txt' % name), 'w').close()
        run = gen_crossxhtml.RunResults(name, run_card, 'p p > e+ ve [QCD]', self.path)
        self.results[name] = run
        self.results.order.append(name)
        run[0]['run_mode'] = 'aMC@NLO'
        if nb_event:
            run[0].parton.append('lhe')
            run[0].update(nb_event=nb_event, cross=10880., error=40.)
            os.mkdir(pjoin(self.path, 'HTML', name))
            open(pjoin(self.path, 'HTML', name, 'results.html'), 'w').close()

    def test_crossx_table_with_runs_without_events(self):
        """A run which stopped before producing events must not shift the
        lines of the runs which follow."""

        self.add_run('run_01')
        self.add_run('run_02', nb_event=200)
        self.add_run('run_03', with_banner=False)
        self.add_run('run_04', nb_event=300)
        self.results.output()
        with open(pjoin(self.path, 'crossx.html')) as fsock:
            page = TableParser(fsock.read())

        header = [row for row in page.rows if row and row[0][0] == 'Run'][0]
        runs = {row[0][0]: row for row in page.rows
                if row and row[0][0].startswith('run_')}
        self.assertEqual(sorted(runs), ['run_01', 'run_02', 'run_03', 'run_04'])
        # rowspan=0 means up to the end of the table
        for name, row in runs.items():
            self.assertEqual([cell[1] for cell in row], [1] * len(row), name)
        for name in ('run_01', 'run_02', 'run_04'):
            self.assertEqual(len(runs[name]), len(header), name)
        self.assertIn('banner only', [cell[0].strip() for cell in runs['run_01']])
        self.assertIn('300', [cell[0].strip() for cell in runs['run_04']])

        # no link to a page which does not exist
        self.assertIn('./HTML/run_02/results.html', page.links)
        self.assertNotIn('./HTML/run_01/results.html', page.links)

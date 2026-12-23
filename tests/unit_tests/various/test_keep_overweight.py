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
"""The run card setting keep_overweight: card, event file header, job
directories and the step that collects the events. The factors themselves are
tested in fks/test_mint_channels.py, their use in test_collect_events.py."""

import io
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import madgraph.interface.amcatnlo_run_interface as run_interface
import madgraph.various.banner as bannermod
from madgraph import MG5DIR

TEMPLATE = Path(MG5DIR) / 'Template/NLO'


class TestKeepOverweightCard(unittest.TestCase):

    def assertNotCompiled(self, card):
        """The executable, which is bound to the grids, must not depend on it."""
        output = io.StringIO()
        card.write_include_file(None, output_file=output)
        self.assertIn('event_norm', output.getvalue())
        self.assertNotIn('overweight', output.getvalue())

    def test_off_by_default_and_visible(self):
        card = bannermod.RunCardNLO()
        self.assertIs(card['keep_overweight'], False)
        self.assertNotCompiled(card)
        # A card written before the setting existed.
        self.assertIs(bannermod.RunCardNLO('100 = nevents\n', consistency=False)['keep_overweight'], False)
        output = io.StringIO()
        card.write(output, template=str(TEMPLATE / 'Cards/run_card.dat'))
        lines = [line for line in output.getvalue().splitlines() if '= keep_overweight' in line]
        self.assertEqual([line.split()[:3] for line in lines], [['False', '=', 'keep_overweight']])

    def test_round_trip(self):
        card = bannermod.RunCardNLO()
        card['keep_overweight'] = True
        for norm in ('average', 'sum', 'unity', 'bias'):
            card['event_norm'] = norm
            output = io.StringIO()
            card.write(output, template=str(TEMPLATE / 'Cards/run_card.dat'))
            again = bannermod.RunCardNLO(output.getvalue(), consistency=False)
            self.assertIs(again['keep_overweight'], True)
            self.assertEqual(again['event_norm'], norm)
            self.assertNotCompiled(again)


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestEventFileHeader(unittest.TestCase):

    def test_weight_strategy(self):
        """Programs read the size of the weight with strategy -4 only."""
        source = (TEMPLATE / 'SubProcesses/driver_mintMC.f').read_text()
        start = source.index("      if (event_norm(1:5).eq.'unity'.or.event_norm(1:3).eq.'sum') then\n")
        block = source[start:source.index('      end\n', start)]
        self.assertLess(source.index('call read_keep_overweight(input_unit)'), start)
        program = ('''      program check
      implicit none
      integer IDWTUP,NPRUP,nevents,i
      double precision XMAXUP(2),event_weight
      character*7 event_norm,names(4)
      logical keep_overweight
      data names/'average','sum','unity','bias'/
      do i=1,8
      event_norm=names(1+mod(i-1,4))
      keep_overweight=i.gt.4
      NPRUP=2
      nevents=10
      XMAXUP=5d0
      event_weight=50d0
''' + block + '''      write(*,*) IDWTUP,XMAXUP,event_weight
      enddo
      end
''')
        with tempfile.TemporaryDirectory() as directory:
            Path(directory, 'check.f').write_text(program)
            subprocess.run(['gfortran', 'check.f', '-o', 'check'], cwd=directory, check=True)
            output = subprocess.run(['./check'], cwd=directory, check=True, stdout=subprocess.PIPE).stdout
        rows = [list(map(float, line.split())) for line in output.decode().splitlines()]
        self.assertEqual(rows[:4], [[-4, 50, 50, 50], [-3, .5, .5, 5], [-3, 1, 1, 1], [-4, -1, -1, 50]])
        self.assertEqual(rows[4:], [[-4, -1, -1, 50], [-4, -1, -1, 5], [-4, -1, -1, 1], [-4, -1, -1, 50]])


class TestKeepOverweightRun(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.process = self.root / 'SubProcesses/P0_gg_ttx'

    def command(self, keep):
        def write_input_file(job, fixed_order):
            pass
        return SimpleNamespace(me_dir=str(self.root), run_card={'keep_overweight': keep},
                               write_input_file=write_input_file)

    def generate(self, name, keep, factors=(1., 3.), events=None):
        path = self.process / name
        path.mkdir(parents=True, exist_ok=True)
        events = len(factors) if events is None else events
        (path / 'events.lhe').write_text(
            '<LesHouchesEvents version="3.0">\n<init>\n 1\n</init>\n'
            + ' <event>\n  5     66 0.20000000E+01 0.91187600E+02 0.75E-02 0.118E+00\n </event>\n' * events
            + '</LesHouchesEvents>\n')
        if keep:
            (path / 'overweight.dat').write_text(''.join('2 %26.17E\n' % c for c in factors))
        with open(self.root / 'SubProcesses/nevents_unweighted', 'a') as f:
            f.write('P0_gg_ttx/%s/events.lhe     %d   0.1E+01   0.5E+00\n' % (name, events))
        return path / 'events.lhe'

    def test_the_setting_is_the_last_line_of_an_event_job(self):
        job = {'mint_mode': 2, 'dirname': str(self.root), 'accuracy': .1, 'channel': '1', 'run_mode': 'all',
               'p_label': 0, 'nevents': 5, 'vecsize': 1}
        numbers = {'nevents': 5, 'xseca': 2., 'erra': .1, 'xsect': 1., 'errt': .1, 'p_label': 0}
        texts = []
        for keep in (False, True):
            command = SimpleNamespace(
                run_card={'keep_overweight': keep, 'folding': [1, 1, 1]}, native_mint_widths=lambda width: (1, 1),
                cross_sect_dict={**numbers, 'p_labels': [0], 0: numbers})
            run_interface.aMCatNLOCmd.write_input_file(command, job, False)
            texts.append((self.root / 'input_app.txt').read_text())
        self.assertTrue(texts[1].startswith(texts[0]))
        self.assertNotIn('overweight', texts[0])
        self.assertEqual(texts[1][len(texts[0]):].split()[0], 'keep_overweight')
        self.assertEqual(texts[1].count('\n'), texts[0].count('\n') + 1)
        job['mint_mode'] = 1
        run_interface.aMCatNLOCmd.write_input_file(command, job, False)
        self.assertNotIn('overweight', (self.root / 'input_app.txt').read_text())

    def restore(self, keep, reweightonly=False):
        command = self.command(keep)
        run_interface.aMCatNLOCmd.restore_overweights(command, {'reweightonly': reweightonly})
        return command.overweight_message

    def test_weights_and_message(self):
        files = [self.generate('GF1_1', True), self.generate('GF1_2', True, (1., 1., 1., 1.))]
        with open(self.root / 'SubProcesses/nevents_unweighted', 'a') as f:
            f.write('P0_gg_ttx/GF2/events.lhe     0   0.0E+00   0.0E+00\n')
        message = self.restore(True)
        self.assertIn('1 of 6 events lie above the bound', message)
        self.assertIn('largest factor 3)', message)
        # The mean factor of the two jobs is 8/6.
        self.assertIn('0.15000000E+01 0.91187600E+02', files[0].read_text())
        self.assertIn('0.45000000E+01 0.91187600E+02', files[0].read_text())
        self.assertEqual(files[1].read_text().count('0.15000000E+01 0.9'), 4)
        text = files[0].read_bytes()
        with self.assertLogs(level='INFO') as log:
            self.assertEqual(self.restore(True, reweightonly=True), message)
        self.assertIn(message, log.output[0])
        self.assertEqual(files[0].read_bytes(), text)

    def test_without_the_setting_nothing_is_read_or_written(self):
        path = self.generate('GF1', False)
        before = path.stat().st_mtime_ns, path.read_bytes(), sorted(path.parent.iterdir())
        self.assertEqual(self.restore(False), '')
        self.assertEqual((path.stat().st_mtime_ns, path.read_bytes(), sorted(path.parent.iterdir())), before)

    def test_card_and_events_must_agree(self):
        """No silent fallback when the card was changed after the generation."""
        self.generate('GF1', True)
        for name, other in ((None, False), ('GF2', True), ('GF3', False)):
            if name:
                self.generate(name, False)
            with self.assertRaisesRegex(run_interface.aMCatNLOError, 'Generate the events again'):
                self.restore(other)

    def test_new_jobs_do_not_keep_old_events_and_factors(self):
        """A job that stops before it opens its files must not leave the
        events of an earlier generation, whose weights are already scaled."""
        grids = 'grid.MC_integer', 'mint_grids', 'res_1'
        for split, name in ((0, 'GF1'), (1, 'GF1_1')):
            old = self.generate(name, True)
            for grid in grids:
                (old.parent / grid).write_text('')
            self.restore(True)
            shutil.copy(old, old.parent / 'events.lhe.rwgt')
            made = {'events.lhe', 'events.lhe.rwgt', 'overweight.dat', 'overweight.done'}
            self.assertEqual({path.name for path in old.parent.iterdir()}, made.union(grids))
            job = {'split': split, 'p_dir': 'P0_gg_ttx', 'run_mode': 'all', 'channel': '1', 'mint_mode': 1}
            prepare = run_interface.aMCatNLOCmd.prepare_directories
            prepare(self.command(True), [job], 'aMC@NLO', fixed_order=False)
            self.assertEqual({path.name for path in old.parent.iterdir()}, made.union(grids))
            job['mint_mode'] = 2
            prepare(self.command(False), [job], 'aMC@NLO', fixed_order=False)
            self.assertEqual({path.name for path in old.parent.iterdir()}, set(grids))
            (self.root / 'SubProcesses/nevents_unweighted').unlink()


if __name__ == '__main__':
    unittest.main()

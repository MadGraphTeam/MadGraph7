"""Tiled folding of the S events and the run_card's negweight_reduction
(fold_tiling.f90, mcatnlo_shower.negweight_settings)."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / 'Template/NLO/SubProcesses'


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestFoldTiling(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='mg5_fold_tiling_')
        cls.addClassCleanup(cls.tmp.cleanup)
        cls.work = Path(cls.tmp.name)
        cls.executable = cls.work / 'check_fold_tiling'
        result = subprocess.run(
            [shutil.which('gfortran'), '-O2', '-fcheck=all', str(TEMPLATE / 'fold_tiling.f90'),
             str(ROOT / 'tests/input_files/check_fold_tiling.f90'), '-o', str(cls.executable)],
            cwd=cls.work, capture_output=True, text=True)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    def run_mode(self, mode):
        result = subprocess.run([str(self.executable), mode], cwd=self.work,
                                capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('PASS ' + mode, result.stdout)
        return result.stdout

    def test_standard_grouping_is_the_standard_folding_and_any_grouping_is_unbiased(self):
        self.run_mode('cells')

    def test_fit_finds_a_grouping_without_negative_folded_events(self):
        out = self.run_mode('fit')
        # The learned grouping pairs every negative tile with a positive one
        # (so does the standard folding (2,1,1)); (1,2,1) and (1,1,2) pair
        # negative tiles, and a (1,2,1) run uses the learned grouping.
        self.assertIn('  2 folds:', out)
        self.assertIn('using the learned partition', out)

    def test_records_round_trip_for_the_run_folding(self):
        self.run_mode('records')

    def test_automatic_folding_takes_as_many_folds_as_still_help(self):
        out = self.run_mode('decide')
        self.assertIn('automatic folding chooses 2 2 1 (  4 folds)', out)


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestProbeRows(unittest.TestCase):
    def test_probe_rows_regrow_after_parked_native_stores(self):
        # vector_size > 1: the fold-tiling probes run after the MINT0 cohorts
        # have parked their weight-line stores (max_iproc 0); the
        # Born-spreading rows must regrow with the first contribution.
        with tempfile.TemporaryDirectory(prefix='mg5_probe_rows_') as tmp:
            executable = Path(tmp) / 'check_probe_rows'
            result = subprocess.run(
                [shutil.which('gfortran'), '-O0', '-fcheck=all', '-ffixed-line-length-none',
                 str(TEMPLATE / 'mc_context_memory.f90'), str(TEMPLATE / 'weight_lines.f'),
                 str(ROOT / 'tests/input_files/check_weight_lines_probe_rows.f90'),
                 '-o', str(executable)], cwd=tmp, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = subprocess.run([str(executable)], cwd=tmp, capture_output=True,
                                    text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('PASS probe rows', result.stdout)


class TestNegweightSettings(unittest.TestCase):
    """The run_card's negweight_reduction (and #BornSpreading,
    #FoldTilingProbes of FKS_params.dat)."""

    CARD = ROOT / 'Template/NLO/Cards/FKS_params.dat'

    def settings(self, card_text=None, subprocess_dirs=(), **run_card):
        from madgraph.interface.amcatnlo_run_interface import negweight_settings
        import madgraph.various.banner as banner
        card = banner.RunCardNLO()
        for name, value in run_card.items():
            card.set(name, value, user=True)
        if card_text is None:
            return negweight_settings(str(self.CARD), card, subprocess_dirs)
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'FKS_params.dat'
            path.write_text(card_text)
            return negweight_settings(str(path), card, subprocess_dirs)

    def summary(self, s):
        return (s['reduction'], s['born_spreading'], s['folding'], s['fold_auto_max'],
                s['fold_tiling'])

    def test_switch_values(self):
        # 1 (default): Born spreading alone.
        self.assertEqual(self.summary(self.settings()), (1, True, [1, 1, 1], 0, False))
        # auto (or -1): Born spreading and up to 64 tiled folds per job.
        auto = ('auto', True, 'auto', 64, True)
        self.assertEqual(self.summary(self.settings(negweight_reduction='auto')), auto)
        self.assertEqual(self.summary(self.settings(negweight_reduction='-1')), auto)
        self.assertEqual(self.summary(self.settings(negweight_reduction='AUTO')), auto)
        self.assertEqual(self.summary(self.settings(negweight_reduction='0')),
                         (0, False, [1, 1, 1], 0, False))
        self.assertEqual(self.summary(self.settings(negweight_reduction='1')),
                         (1, True, [1, 1, 1], 0, False))
        # n: exactly n folds, always tiled.
        for n, layout in ((2, [1, 2, 1]), (4, [2, 2, 1]), (8, [2, 2, 2]), (16, [4, 2, 2]),
                          (32, [4, 4, 2]), (64, [4, 4, 4])):
            with self.subTest(n=n):
                self.assertEqual(self.summary(self.settings(negweight_reduction=str(n))),
                                 (n, True, layout, 0, True))
        self.assertEqual(self.settings()['warnings'], [])

    def test_other_values_are_rejected(self):
        from madgraph.various.mcatnlo_shower import read_negweight_reduction
        import madgraph.various.banner as banner
        for value in ('3', '128', '-2', '4.0', 'yes', ''):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, 'negweight_reduction'):
                    read_negweight_reduction(value)
        # The run card allows exactly the values the resolver reads.
        from madgraph.various.mcatnlo_shower import FOLD_LAYOUTS
        self.assertEqual(set(banner.RunCardNLO().allowed_value['negweight_reduction']),
                         {'auto', '-1', '0', '1'} | {str(n) for n in FOLD_LAYOUTS if n > 1})
        # The run_card keeps its value (with a warning), the resolver refuses.
        card = banner.RunCardNLO()
        card.set('negweight_reduction', '3', user=True)
        self.assertEqual(card['negweight_reduction'], '1')
        from madgraph.interface.amcatnlo_run_interface import negweight_card_error
        self.assertIn('negweight_reduction', negweight_card_error(
            str(self.CARD), {'negweight_reduction': '12'}))

    def test_where_folding_cannot_run(self):
        dressed = {'lpp1': 3, 'lpp2': -3, 'pdlabel': 'emela'}
        # The default and auto adapt: no Born spreading for dressed leptons,
        # and no folding.
        s = self.settings(**dressed)
        self.assertEqual(self.summary(s), (1, False, [1, 1, 1], 0, False))
        self.assertEqual(s['no_spreading'], 'dressed-lepton beams')
        s = self.settings(negweight_reduction='auto', **dressed)
        self.assertEqual(self.summary(s), ('auto', False, [1, 1, 1], 0, False))
        self.assertEqual(s['no_folding'], 'dressed-lepton beams')
        s = self.settings('#FKSSectorLearning\n.true.\n', negweight_reduction='auto')
        self.assertEqual(self.summary(s), ('auto', True, [1, 1, 1], 0, False))
        self.assertEqual(s['no_folding'], 'FKSSectorLearning')
        # A number of folds that cannot be honoured is an error.
        for n in ('2', '8'):
            with self.assertRaisesRegex(ValueError, 'dressed-lepton'):
                self.settings(negweight_reduction=n, **dressed)
        self.assertEqual(self.summary(self.settings(negweight_reduction='0', **dressed)),
                         (0, False, [1, 1, 1], 0, False))
        # Any vector_size folds: the probes run after the last cohort of
        # step 0, through the scalar integrand.
        self.assertEqual(self.summary(self.settings(negweight_reduction='auto', vector_size=4)),
                         ('auto', True, 'auto', 64, True))
        self.assertEqual(self.summary(self.settings(negweight_reduction='8', vector_size=4)),
                         (8, True, [2, 2, 2], 0, True))
        with self.assertRaisesRegex(ValueError, 'FKSSectorLearning'):
            self.settings('#FKSSectorLearning\n.true.\n', negweight_reduction='4')
        self.assertEqual(self.summary(self.settings('#FKSSectorLearning\n.true.\n',
                                                    negweight_reduction='1')),
                         (1, True, [1, 1, 1], 0, False))

    def include_settings(self, card, fks_params):
        """The negative-weight settings of the run_card.inc that card writes
        into the Source directory of a process with this FKS_params.dat."""
        import re
        with tempfile.TemporaryDirectory() as temporary:
            me_dir = Path(temporary)
            for d in ('Cards', 'Source', 'SubProcesses/P0_test'):
                (me_dir / d).mkdir(parents=True)
            (me_dir / 'SubProcesses' / 'subproc.mg').write_text('P0_test\n')
            (me_dir / 'Cards' / 'FKS_params.dat').write_text(fks_params)
            shutil.copy(ROOT / 'Template/NLO/Source/run.inc', me_dir / 'Source' / 'run.inc')
            card.write_include_file(str(me_dir / 'Source'))
            text = (me_dir / 'Source' / 'run_card.inc').read_text()
        return tuple(re.search(r'%s\s*=\s*(\S+)' % name, text).group(1)
                     for name in ('BORN_SPREADING', 'FOLD_AUTO_MAX', 'FOLD_TILING_ON'))

    def test_include_of_a_card_without_path(self):
        # A card loaded from a banner has no path: the include file still
        # carries the settings of the process it is written for.
        import madgraph.various.banner as banner
        card = banner.RunCardNLO()
        self.assertEqual(self.include_settings(card, '#BornSpreading\n.false.\n'),
                         ('.FALSE.', '0', '.FALSE.'))
        card.set('negweight_reduction', '0', user=True)
        self.assertEqual(self.include_settings(card, '#BornSpreading\n.true.\n'),
                         ('.TRUE.', '0', '.FALSE.'))
        card.set('negweight_reduction', 'auto', user=True)
        self.assertEqual(self.include_settings(card, '#BornSpreading\nauto\n'),
                         ('.TRUE.', '64', '.TRUE.'))
        # Settings that only MC@NLO refuses (before it compiles) do not stop
        # the other modes: the include then has standard MC@NLO.
        card.set('negweight_reduction', '8', user=True)
        self.assertEqual(self.include_settings(card, '#FKSSectorLearning\n.true.\n'),
                         ('.FALSE.', '0', '.FALSE.'))

    def test_loonly_processes_do_not_fold(self):
        with tempfile.TemporaryDirectory() as temporary:
            lo = Path(temporary) / 'P0_lo'
            lo.mkdir()
            (lo / 'parton_lum_0.f').write_text('')
            s = self.settings(subprocess_dirs=[str(lo)], negweight_reduction='auto')
            self.assertEqual((s['folding'], s['fold_auto_max'], s['no_folding']),
                             ([1, 1, 1], 0, 'only [LOonly] subprocesses'))
            # An explicit number is not an error there, it has nothing to fold.
            s = self.settings(subprocess_dirs=[str(lo)], negweight_reduction='8')
            self.assertEqual((s['folding'], s['fold_tiling']), ([1, 1, 1], False))

    def test_fks_params_entries(self):
        # #BornSpreading overrides the switch; #FoldTilingProbes is checked.
        s = self.settings('#BornSpreading\n.false.\n', negweight_reduction='8')
        self.assertEqual(self.summary(s), (8, False, [2, 2, 2], 0, True))
        s = self.settings('#BornSpreading\nT\n', negweight_reduction='0')
        self.assertEqual(self.summary(s), (0, True, [1, 1, 1], 0, False))
        with self.assertRaisesRegex(ValueError, 'dressed-lepton'):
            self.settings('#BornSpreading\n.true.\n', lpp1=3, lpp2=-3, pdlabel='emela')
        self.assertEqual(self.settings('#FoldTilingProbes\n50\n')['fold_probes'], 50)
        for text in ('#BornSpreading\nmaybe\n', '#FoldTilingProbes\n-1\n',
                     '#FoldTilingProbes\n2e2\n'):
            with self.subTest(text=text):
                with self.assertRaisesRegex(ValueError, 'Cards/FKS_params.dat'):
                    self.settings(text)

    def test_older_run_cards(self):
        # Their born_spreading says nothing (False was main's default, True
        # this branch's earlier one): it is ignored.
        for spread in (False, True):
            s = self.settings(folding=[1, 1, 1], born_spreading=spread)
            self.assertEqual((self.summary(s), s['warnings']), ((1, True, [1, 1, 1], 0, False), []))
        # A folding other than 1, 1, 1 gives the number of folds ...
        s = self.settings(folding=[2, 2, 1], born_spreading=False)
        self.assertEqual(self.summary(s), (4, True, [2, 2, 1], 0, True))
        self.assertEqual(len(s['warnings']), 1)
        self.assertEqual(self.summary(self.settings(folding=[8, 1, 1])),
                         (8, True, [2, 2, 2], 0, True))
        with self.assertRaisesRegex(ValueError, 'folding = 8, 8, 2'):
            self.settings(folding=[8, 8, 2])
        # ... unless the card sets negweight_reduction, which wins, 1 too.
        for value, expected in (('8', (8, True, [2, 2, 2], 0, True)),
                                ('1', (1, True, [1, 1, 1], 0, False)),
                                ('auto', ('auto', True, 'auto', 64, True))):
            with self.subTest(value=value):
                s = self.settings(folding=[2, 2, 1], negweight_reduction=value)
                self.assertEqual(self.summary(s), expected)
                self.assertIn('ignored', s['warnings'][0])

    def test_older_run_card_files_are_migrated(self):
        # Checking a card moves an older folding into negweight_reduction and
        # drops it, so that the card written back means the same.
        import madgraph.various.banner as banner
        card = banner.RunCardNLO(' 2, 2, 1 = folding\n False = born_spreading\n',
                                 consistency=False)
        card.migrate_negweight_folding()
        self.assertEqual((card['negweight_reduction'], card['folding']), ('4', [1, 1, 1]))
        self.assertIn('negweight_reduction', card.user_set)
        self.assertNotIn('folding', card.user_set)
        self.assertEqual(self.summary(self.settings(**{'negweight_reduction': '4'})),
                         (4, True, [2, 2, 1], 0, True))
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / 'run_card.dat'
            card.write(str(path))
            text = path.read_text()
        self.assertRegex(text, r'(?m)^\s*4\s*=\s*negweight_reduction\b')
        self.assertNotRegex(text, r'(?m)=\s*folding\b')
        # The card sets negweight_reduction: the folding is dropped.
        card = banner.RunCardNLO(' 2, 2, 1 = folding\n 0 = negweight_reduction\n',
                                 consistency=False)
        card.migrate_negweight_folding()
        self.assertEqual((card['negweight_reduction'], card['folding']), ('0', [1, 1, 1]))
        card = banner.RunCardNLO(' 8, 8, 2 = folding\n', consistency=False)
        with self.assertRaisesRegex(banner.InvalidRunCard, '128 folds'):
            card.migrate_negweight_folding()

    def test_born_spreading_entry_read_as_the_fortran_does(self):
        # FKSParamReader reads it into a character variable (quotes are
        # dropped) and takes any value starting with auto as auto.
        for text, value in (("'auto'", 'auto'), ('automatic', 'auto'), ('"T"', True),
                            ('.FALSE.', False), ("1*'auto'", 'auto')):
            with self.subTest(text=text):
                self.assertEqual(self.settings('#BornSpreading\n%s\n' % text,
                                               negweight_reduction='1')['born_spreading'],
                                 value != False)

    def test_summary_line(self):
        from madgraph.various.mcatnlo_shower import negweight_summary
        self.assertIn('Born spreading on, no folding.', negweight_summary(self.settings()))
        self.assertIn('as many folds as each job still gains from (up to 64)',
                      negweight_summary(self.settings(negweight_reduction='auto')))
        self.assertIn('tiled folding of the S events, 8 folds',
                      negweight_summary(self.settings(negweight_reduction='8')))
        for value in ('1', 'auto'):
            self.assertIn('Born spreading off (not available with dressed-lepton beams), '
                          'no folding.', negweight_summary(self.settings(
                              negweight_reduction=value, lpp1=3, lpp2=-3, pdlabel='emela')))
        self.assertIn('no folding (not available with FKSSectorLearning)', negweight_summary(
            self.settings('#FKSSectorLearning\n.true.\n', negweight_reduction='auto')))
        self.assertIn('Born spreading off, no folding',
                      negweight_summary(self.settings(negweight_reduction='0')))

    def test_include_carries_the_settings_of_its_process(self):
        # RunCardNLO resolves them from the process the include file is
        # written for, however the card was loaded.
        import madgraph.various.banner as banner
        with tempfile.TemporaryDirectory() as temporary:
            me_dir = Path(temporary)
            (me_dir / 'Cards').mkdir()
            (me_dir / 'SubProcesses' / 'P0_test').mkdir(parents=True)
            (me_dir / 'SubProcesses' / 'subproc.mg').write_text('P0_test\n')
            shutil.copy(self.CARD, me_dir / 'Cards' / 'FKS_params.dat')
            card = banner.RunCardNLO()
            self.assertEqual(card['fold_auto_max'], 0)
            card.update_negweight_carriers(str(me_dir))
            self.assertEqual((card['born_spreading_on'], card['fold_auto_max'],
                              card['fold_tiling_on']), (True, 0, False))
            card.set('negweight_reduction', 'auto', user=True)
            card.update_negweight_carriers(str(me_dir))
            self.assertEqual((card['born_spreading_on'], card['fold_auto_max'],
                              card['fold_tiling_on']), (True, 64, True))
            card.set('negweight_reduction', '8', user=True)
            card.update_negweight_carriers(str(me_dir))
            self.assertEqual((card['born_spreading_on'], card['fold_auto_max'],
                              card['fold_tiling_on']), (True, 0, True))
            card.set('negweight_reduction', '0', user=True)
            card.update_negweight_carriers(str(me_dir))
            self.assertEqual((card['born_spreading_on'], card['fold_auto_max'],
                              card['fold_tiling_on']), (False, 0, False))
            # Not a process: the defaults of FKS_params.dat.
            card.set('negweight_reduction', 'auto', user=True)
            card.update_negweight_carriers(str(me_dir / 'Cards'))
            self.assertEqual((card['born_spreading_on'], card['fold_auto_max'],
                              card['fold_tiling_on']), (True, 64, True))
            # Without a process, dressed-lepton beams still get no Born spreading.
            dressed = banner.RunCardNLO()
            for name, value in (('lpp1', 3), ('lpp2', -3), ('pdlabel', 'emela')):
                dressed.set(name, value, user=True)
            dressed.update_negweight_carriers()
            self.assertEqual((dressed['born_spreading_on'], dressed['fold_auto_max']),
                             (False, 0))


class TestFoldingWithSectorLearning(unittest.TestCase):
    def test_folding_is_rejected_with_sector_learning(self):
        from madgraph.interface.amcatnlo_run_interface import (negweight_card_error,
                                                               sector_learning_card_error)
        with tempfile.TemporaryDirectory() as temporary:
            card = Path(temporary) / 'FKS_params.dat'
            card.write_text('#FKSSectorLearning\n.true.\n')
            for check in (negweight_card_error, sector_learning_card_error):
                with self.subTest(check=check.__name__):
                    self.assertIn('FKSSectorLearning', check(
                        str(card), {'vector_size': 1, 'negweight_reduction': '4'}))
                    self.assertIsNone(check(str(card), {'vector_size': 1,
                                                        'negweight_reduction': 'auto'}))


class TestFoldStrings(unittest.TestCase):
    """The folding of step 1 and event generation, per job."""

    def command(self, me_dir, reduction='auto'):
        from madgraph.interface.amcatnlo_run_interface import aMCatNLOCmd
        import madgraph.various.banner as banner
        (me_dir / 'Cards').mkdir(parents=True, exist_ok=True)
        (me_dir / 'SubProcesses').mkdir(exist_ok=True)
        (me_dir / 'SubProcesses' / 'subproc.mg').write_text('P0_test\n')
        (me_dir / 'SubProcesses' / 'P0_test').mkdir(exist_ok=True)
        (me_dir / 'Cards' / 'FKS_params.dat').write_text('#BornSpreading\nauto\n')
        command = object.__new__(aMCatNLOCmd)
        command.stop_for_runweb = True
        command.me_dir = str(me_dir)
        command.run_card = banner.RunCardNLO()
        command.run_card.set('negweight_reduction', reduction, user=True)
        return command

    def test_fold_strings(self):
        from madgraph.interface.amcatnlo_run_interface import aMCatNLOError
        with tempfile.TemporaryDirectory() as temporary:
            me_dir = Path(temporary)
            command = self.command(me_dir, '4')
            grid = me_dir / 'SubProcesses' / 'P0_test' / 'GF1'
            grid.mkdir()
            job = {'dirname': str(grid), 'split': 0}
            self.assertEqual(command.mint_fold_string(job), '2 2 1')
            command = self.command(me_dir, '1')
            self.assertEqual(command.mint_fold_string(job), '1 1 1')
            command = self.command(me_dir, 'auto')
            # Without a choice from step 0 (e.g. no S events): unfolded.
            self.assertEqual(command.mint_fold_string(job), '1 1 1')
            (grid / 'fold_choice.dat').write_text(' 2 2 2\n')
            self.assertEqual(command.mint_fold_string(job), '2 2 2')
            # A split generation job uses the choice of its channel.
            split = {'dirname': str(grid) + '_3', 'split': 3}
            self.assertEqual(command.mint_fold_string(split), '2 2 2')
            (grid / 'fold_choice.dat').write_text('2 x\n')
            with self.assertRaises(aMCatNLOError):
                command.mint_fold_string(job)

    def test_folded_runs_are_cited(self):
        # The launch cites before the settings reach the run_card: it
        # resolves them itself.
        import madgraph.interface.common_run_interface as common_run

        class Citations(object):
            def __init__(self):
                self.keys = []

            def cite(self, key, why):
                self.keys.append(key)

        saved = common_run.citation
        try:
            with tempfile.TemporaryDirectory() as temporary:
                for value, cited in (('1', False), ('8', True), ('auto', True)):
                    with self.subTest(value=value):
                        command = self.command(Path(temporary), value)
                        command.proc_characteristics = {'loop_induced': False}
                        common_run.citation = Citations()
                        command.cite_nlo_run_options('aMC@NLO')
                        self.assertEqual('Frederix:2020trv' in common_run.citation.keys, cited)
        finally:
            common_run.citation = saved

    def test_nocompile_needs_the_compiled_settings(self):
        from madgraph.interface.amcatnlo_run_interface import aMCatNLOError
        with tempfile.TemporaryDirectory() as temporary:
            me_dir = Path(temporary)
            command = self.command(me_dir)
            (me_dir / 'Source').mkdir()
            include = me_dir / 'Source' / 'run_card.inc'
            include.write_text('      BORN_SPREADING = .TRUE.\n      FOLD_AUTO_MAX = 64\n'
                               '      FOLD_TILING_ON = .TRUE.\n')
            command.check_negweight_nocompile()          # default auto
            command.run_card.set('negweight_reduction', '8', user=True)
            with self.assertRaises(aMCatNLOError):
                command.check_negweight_nocompile()
            include.write_text('      BORN_SPREADING = .TRUE.\n')   # compiled before them
            command.run_card.set('negweight_reduction', 'auto', user=True)
            with self.assertRaises(aMCatNLOError):
                command.check_negweight_nocompile()


if __name__ == '__main__':
    unittest.main()

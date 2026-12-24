"""Run-card settings of MC@NLO-rho and of the options around MC@NLO-Delta."""

import io
import itertools
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import madgraph.interface.amcatnlo_run_interface as run_interface
import madgraph.interface.common_run_interface as common_run
import madgraph.various.banner as bannermod
from madgraph import MG5DIR, InvalidCmd

NLO = Path(MG5DIR, 'Template', 'NLO')
# The card with the block of the settings of MC@NLO-rho
TEMPLATE = (NLO/'Cards/run_card.dat').read_text().replace(
    '$deltar\n', bannermod.deltar_block.template_on)
InvalidRunCard = bannermod.InvalidRunCard

# name: (type in run.inc, default, another value)
WEIGHT_TRANSFER = {
    'deltar_strength': ('double precision', 1., .5),
    'deltar_cap': ('double precision', 0., .25),
    'deltar_qfactor': ('double precision', 1., 2.),
    'deltar_trials': ('integer', 1, 3),
    'deltar_damping': ('logical', True, False),
    'deltar_profile': ('integer', 0, 1),
    'deltar_guard': ('logical', True, False)}
RHO = {
    'deltar_qcut': ('double precision', 1., 2.5),
    'deltar_ratio': ('double precision', 1.5, 1.),
    'deltar_density': ('double precision', 1., 4.),
    'deltar_running': ('logical', True, False),
    'deltar_kernel': ('integer', 1, 2),
    'deltar_sudakov_remnant': ('logical', True, False),
    'deltar_run_hard': ('logical', False, True),
    'deltar_screen': ('integer', 1, 2),
    'deltar_pt0': ('double precision', 0., 3.5),
    'deltar_project': ('logical', False, True),
    'deltar_dipoles': ('logical', True, False),
    'deltar_pdf': ('logical', True, False),
    'deltar_ordering': ('integer', 0, 1),
    'deltar_shared': ('double precision', 0., .75),
    'deltar_ordered': ('logical', False, True),
    'deltar_fsr_ptmin': ('double precision', 0., 5.),
    'deltar_isr_cover': ('logical', False, True),
    'deltar_isr_restore': ('logical', False, True),
    'deltar_hf_guard': ('logical', False, True),
    'deltar_born_scales': ('logical', False, True),
    'deltar_evolution': ('integer', 0, 3),
    'deltar_shower_pdf': ('integer', 0, 2),
    'deltar_isr_shape': ('integer', 0, 2),
    'deltar_lattice': ('logical', False, True),
    'deltar_label_average': ('logical', False, True),
    'deltar_isr_control': ('integer', 0, 3),
    'deltar_shower_start': ('integer', 1, 0)}
SELECTION = {'deltar_outer_ptj': ('double precision', 0., 50.),
             'deltar_outer_sample': ('integer', 0, 4)}
SETTINGS = {'deltar_mode': ('integer', 0, 3), **WEIGHT_TRANSFER, **RHO, **SELECTION}
LATTICES = ([4, 4, 2], [4, 4, 4], [8, 4, 4], [8, 8, 4])
# The settings recommended for MC@NLO-rho
RECOMMENDED = dict(deltar_kernel=2, deltar_ordering=2, deltar_dipoles=False, deltar_pt0=2.,
                   deltar_isr_cover=True, deltar_isr_restore=True, deltar_isr_shape=2,
                   deltar_isr_control=3, deltar_hf_guard=True, deltar_evolution=3,
                   deltar_lattice=True, deltar_label_average=True, folding=[4, 4, 2])


def make_card(mode=3, **changes):
    card = bannermod.RunCardNLO()
    card.user_set.update(card)
    card.update(mcatnlo_delta=True, parton_shower='PYTHIA8', reweight_scale=[False],
                reweight_pdf=[False], deltar_mode=mode)
    card.update(changes)
    return card


def written(card):
    text = io.StringIO()
    card.write(text)
    return text.getvalue()


def reread(card):
    return bannermod.RunCardNLO(written(card), consistency=False)


def include_values(card):
    """The settings as the Fortran code reads them."""
    text = io.StringIO()
    card.write_include_file(None, output_file=text)
    values = {}
    for line in text.getvalue().splitlines():
        name, _, value = (part.strip().lower() for part in line.partition('='))
        if name in SETTINGS or name in ('fxfx_delta', 'delta_scalar_h', 'ptj'):
            values[name] = fortran_value(value)
    return values


def fortran_value(text):
    if text in ('.true.', '.false.'):
        return text == '.true.'
    return float(text.replace('d', 'e')) if 'd' in text else int(text)


def process(**changes):
    charac = bannermod.ProcCharacteristic()
    charac.update(perturbation_order=['QCD'], splitting_types=['QCD'],
                  ew_sudakov=False, loop_induced=False)
    charac.update(changes)
    return charac


class TestSettings(unittest.TestCase):

    def refused(self, card, message):
        with self.assertRaisesRegex(InvalidRunCard, message):
            card.check_validity()

    def test_defaults(self):
        """The card, run.inc, setrun.f and the template agree."""
        card = bannermod.RunCardNLO()
        card.check_validity()
        code = [line for line in (NLO/'Source/run.inc').read_text().splitlines()
                if line[:1] not in 'cC']
        setrun = (NLO/'Source/setrun.f').read_text().partition("include 'run_card.inc'")[0]
        for name, (kind, default, _) in SETTINGS.items():
            with self.subTest(name=name):
                self.assertEqual((card[name], type(card[name])), (default, type(default)))
                self.assertEqual(sum(line.split() == kind.split() + [name] for line in code), 1)
                self.assertEqual(
                    sum(line.split() == ['common', '/c_%s/' % name, name] for line in code), 1)
                value, = re.findall(r'(?m)^ +%s=(\S+)$' % name, setrun)
                self.assertEqual(fortran_value(value), default)
                self.assertEqual(len(re.findall(r'(?m)^ *%%\(%s\)s = %s ' % (name, name),
                                                TEMPLATE)), 1)
        for mode in ('NLO', 'LO', 'aMC@NLO'):
            card.check_deltar_run(mode, process(perturbation_order=['QED']))

    def test_template_comments(self):
        """read_lhef_header_full recognises these words in any line."""
        words = ('mcatnlo_delta', 'parton_shower', 'event_norm', '= nevents', '</header>',
                 'montecarlomasses')
        for line in TEMPLATE.splitlines():
            code = re.match(r' *%\((\w+)\)s *= *\w+(.*)', line)
            comment = code.group(2) if code else line
            self.assertFalse([w for w in words if w in comment.lower()], line)

    def test_block(self):
        """The settings of deltar_mode are in the card if they are used or
        after 'update deltar'. A card without any new setting is read
        without a message."""
        card = bannermod.RunCardNLO()
        default = written(card)
        names = lambda text: set(re.findall(r'(?m)^[^#!\n]*= *(deltar_\w+)', text))
        self.assertEqual(names(default), {'deltar_mode'})
        self.assertIn('type "update deltar"', default)
        card.display_block.append('deltar')
        settings = set(bannermod.deltar_block.on_fields) | {'deltar_mode'}
        self.assertEqual(settings, set(SETTINGS) | set(card.DELTAR_BUFFERS))
        for text in (written(card), written(make_card(3)), written(reread(make_card(3)))):
            self.assertEqual(names(text), settings)
            self.assertNotIn('update deltar', text)
        with tempfile.TemporaryDirectory() as path:
            # As after 'set deltar_ratio 2' in a process directory
            user, template = Path(path, 'run_card.dat'), Path(path, 'run_card_default.dat')
            template.write_text(default)
            user.write_text(default)
            card = bannermod.RunCardNLO(str(user))
            card.set('deltar_ratio', 2., user=True)
            card.write(str(user), str(template))
            self.assertEqual(names(user.read_text()), settings)
            self.assertNotIn('update deltar', user.read_text())
            self.assertEqual(bannermod.RunCardNLO(str(user))['deltar_ratio'], 2.)
            old = '\n'.join(line for line in default.splitlines() if not re.search(
                'deltar|delta_scalar_h|keep_overweight', line))
            user.write_text(old)
            with mock.patch.object(bannermod.logger, 'log') as log:
                card = bannermod.RunCardNLO(str(user))
                card.write_include_file(None, output_file=io.StringIO())
            self.assertFalse([call.args for call in log.call_args_list
                              if call.args[0] >= 20 and re.search('deltar|delta_scalar_h|keep_over',
                                                                  str(call.args))])

    def test_recommended_settings(self):
        """Other values are accepted with one warning."""
        self.assertEqual({name: value for name, value in RECOMMENDED.items() if name != 'folding'},
                         dict(bannermod.RunCardNLO.DELTAR_RECOMMENDED.items() -
                              dict(bannermod.RunCardNLO.DELTAR_MODE3_SETTINGS).items()))
        card = make_card(**RECOMMENDED)
        with mock.patch.object(bannermod.logger, 'warning') as warning:
            for evolution in (3, 1):    # for pdfcode = 0 and 1
                card['deltar_evolution'] = evolution
                card.check_deltar_run('aMC@NLO', process())
            warning.assert_not_called()
            card['deltar_evolution'] = 2
            card.check_deltar_run('aMC@NLO', process())
            make_card(0).check_deltar_run('aMC@NLO', process())
        warning.assert_called_once()
        self.assertRegex(warning.call_args.args[0], 'deltar_evolution = 3. See')

    def test_scan(self):
        """The points of a scan are checked one by one."""
        card = make_card(**RECOMMENDED)
        card.allow_scan = True
        card.set('deltar_ratio', 'scan:[1.2,1.5]', user=True)
        card.check_deltar_run('aMC@NLO', process())
        with self.assertRaisesRegex(InvalidRunCard, r'NLO\+PS'):
            card.check_deltar_run('NLO', process())
        text = re.sub(r'(?m)^.*= deltar_ratio\b', ' scan:[1.2,0.5] = deltar_ratio',
                      written(make_card(**RECOMMENDED)))
        with mock.patch.object(bannermod.RunCard, 'allow_scan', True):
            card = bannermod.RunCardNLO(text)
        self.assertIn('deltar_ratio', card.scan_set)
        card.set('deltar_ratio', 0.5, user=True)
        self.refused(card, 'deltar_ratio')

    def test_values_reach_the_code(self):
        for name, (_, _, value) in SETTINGS.items():
            card = make_card(0, **{name: value})
            for source in (card, reread(card)):
                self.assertEqual((source[name], type(source[name])), (value, type(value)))
                if name not in SELECTION and name != 'deltar_mode':
                    self.assertEqual(include_values(source)[name], value, name)
        for folding in LATTICES:
            card = make_card(**dict(RECOMMENDED, folding=folding))
            card.check_validity()
            again = reread(card)
            again.check_validity()
            self.assertEqual(include_values(again), include_values(card))

    def test_invalid_values(self):
        inf, nan = float('inf'), float('nan')
        numbers = {'deltar_strength': (-.1, 1.1), 'deltar_cap': (-.1, 1.5),
                   'deltar_qfactor': (0., -1., inf, nan), 'deltar_trials': (0, -2),
                   'deltar_qcut': (0., -1., inf, nan), 'deltar_ratio': (.99, inf, nan),
                   'deltar_density': (.5, inf, nan), 'deltar_pt0': (-1e-12, inf, nan, True),
                   'deltar_shared': (-.1, inf, nan, 'x'),
                   'deltar_fsr_ptmin': (-.1, inf, nan, None),
                   'deltar_outer_ptj': (-1., inf, nan)}
        for name, (kind, _, _) in RHO.items():
            if kind == 'logical':
                numbers[name] = (1, 'T', None)
        for name in bannermod.RunCardNLO.DELTAR_STRICT_CHOICES:
            numbers[name] = (-1, 9) + ((True, 1., '1') if name != 'deltar_mode' else ())
        for (name, values), mode in itertools.product(numbers.items(), range(4)):
            for value in values:
                with self.subTest(name=name, value=value, mode=mode):
                    card = make_card(mode)
                    dict.__setitem__(card, name, value)
                    self.refused(card, name)

    def test_unknown_choice(self):
        """It is refused and does not leave the previous choice in place."""
        editor = common_run.AskforEditCard
        fake = type('Editor', (), {name: getattr(editor, name) for name in (
            'setR', 'invalid_set', '_scripted', 'mg7_save_gridpack', 'run_card_param_set')})()
        fake.run_card = make_card()
        for name in bannermod.RunCardNLO.DELTAR_STRICT_CHOICES:
            with self.subTest(name=name):
                text, count = re.subn(r'(?m)^ *\S+ *= %s\b' % name, ' 9 = ' + name,
                                      written(make_card()))
                self.assertEqual(count, 1)
                with self.assertRaisesRegex(InvalidRunCard, name):
                    bannermod.RunCardNLO(text, consistency=False)
                card = make_card()
                before = card[name]
                with self.assertRaisesRegex(InvalidRunCard, name):
                    card.set(name, '9', user=True)
                self.assertEqual(card[name], before)
                with self.assertLogs(common_run.logger, level='WARNING'):
                    fake.setR(name, '9')
                self.assertEqual(fake.run_card[name], before)

    def test_requirements(self):
        changes = [('mcatnlo_delta', False, 'mcatnlo_delta'),
                   ('parton_shower', 'HERWIG7', '(?i)pythia8'), ('ickkw', 3, 'ickkw'),
                   ('lpp2', -1, 'proton'), ('nb_proton1', 82, 'ions'),
                   ('reweight_scale', [True], 'reweight_scale'),
                   ('reweight_pdf', [True], 'reweight_pdf'),
                   ('dynamical_scale_choice', [-1, 3], 'dynamical_scale_choice'),
                   ('lhaid', [331700, 331900], 'lhaid'),
                   ('store_rwgt_info', True, 'store_rwgt_info'),
                   ('systematics_program', 'systematics', 'systematics_program'),
                   ('event_norm', 'bias', 'bias'), ('flavour_bias', [5, 100], 'bias')]
        for mode, (name, value, message) in itertools.product((1, 2, 3), changes):
            with self.subTest(mode=mode, name=name):
                card = make_card(mode)
                dict.__setitem__(card, name, value)
                if name == 'dynamical_scale_choice':
                    card['reweight_scale'] = [False, False]
                if name == 'lhaid':
                    card['reweight_pdf'] = [False, False]
                self.refused(card, message)

    def test_run_mode_and_process(self):
        for mode in (1, 2, 3):
            card = make_card(mode)
            for run in ('aMC@NLO', 'noshower'):
                card.check_deltar_run(run, process())
            for run in ('NLO', 'LO', 'aMC@LO', 'noshowerLO'):
                with self.assertRaisesRegex(InvalidRunCard, r'NLO\+PS'):
                    card.check_deltar_run(run, process())
            for change in (dict(perturbation_order=['QED']), dict(perturbation_order=['QED', 'QCD']),
                           dict(splitting_types=['QCD', 'QED']), dict(ew_sudakov=True),
                           dict(loop_induced=True)):
                with self.assertRaisesRegex(InvalidRunCard, r'\[QCD\]'):
                    card.check_deltar_run('aMC@NLO', process(**change))
        fake = type('Run', (), dict(InvalidCmd=InvalidCmd,
                                    check_deltar_mode=run_interface.aMCatNLOCmd.check_deltar_mode))()
        fake.proc_characteristics = process()
        with tempfile.TemporaryDirectory() as fake.me_dir:
            cards = Path(fake.me_dir, 'Cards')
            cards.mkdir()
            template = (NLO/'Cards/FKS_params.dat').read_text()
            def check(name, value, changes, mode='aMC@NLO'):
                text, count = re.subn(r'(?m)^#%s\n.*$' % name, '#%s\n%s' % (name, value), template)
                self.assertEqual(count, 1)
                (cards / 'FKS_params.dat').write_text(text)
                fake.run_card = make_card(**changes)
                fake.check_deltar_mode(mode)
            merged = dict(TestMerging.settings, mode=0, folding=[2, 2, 1])
            for changes in ({}, merged):
                needed = 'MCSumVirtualHelicities' if changes else 'MCVirtualInS'
                with self.assertRaisesRegex(InvalidCmd, needed + '.*FKS_params.dat'):
                    check('MCSFoldCopies', 1, changes)
                template = template.replace('#%s\n.false.' % needed, '#%s\n.true.' % needed)
                check('MCSFoldCopies', 1, changes)
                for name, value in (('MCSFoldCopies', 2), ('MCVirtualInS', '.false.'),
                                    ('FKSExplicitSum', 'F'), ('MCSubtractionAtFixedFlow', '.false.')):
                    with self.assertRaisesRegex(InvalidCmd, name + '.*FKS_params.dat'):
                        check(name, value, changes)
            with self.assertRaisesRegex(InvalidCmd, r'NLO\+PS'):
                check('MCSFoldCopies', 1, {}, 'NLO')
        fake.run_card = bannermod.RunCardNLO()
        fake.check_deltar_mode('NLO')

    def test_conditions_between_settings(self):
        make_card(**RECOMMENDED).check_validity()
        # Settings outside the recommended ones, with what they need
        valid = {'deltar_ordered': dict(deltar_label_average=False),
                 'deltar_fsr_ptmin': {}, 'deltar_shower_pdf': {}}
        others = {'deltar_sudakov_remnant': False, 'deltar_ordering': 0, 'deltar_evolution': 1,
                  'deltar_run_hard': True, 'deltar_isr_restore': False, 'folding': [4, 2, 1],
                  'deltar_screen': 2, 'deltar_ordered': True, 'deltar_kernel': 1,
                  'deltar_shared': .5, 'deltar_isr_cover': False, 'deltar_isr_shape': 1,
                  'ickkw': 3, 'fxfx_delta': True}
        for name, inactive, needed, allowed in bannermod.RunCardNLO.DELTAR_MODE3_NEEDS:
            with self.subTest(name=name, needed=needed):
                self.assertEqual(bannermod.RunCardNLO()[name], inactive)
                settings = dict(RECOMMENDED, **valid.get(name, {}))
                settings.setdefault(name, RHO[name][2])
                make_card(**settings).check_validity()
                self.assertNotIn(others[needed], allowed)
                card = make_card(**dict(settings, **{needed: others[needed]}))
                self.refused(card, '' if needed in ('ickkw', 'fxfx_delta') else needed)
                if needed not in ('ickkw', 'fxfx_delta'):
                    make_card(2, **{name: settings[name]}).check_validity()
        for change in (dict(deltar_pt0=0., deltar_evolution=0), dict(deltar_project=True)):
            self.refused(make_card(**dict(RECOMMENDED, **change)), 'deltar_isr_restore')
        for change in (dict(deltar_running=False), dict(deltar_pdf=False), dict(deltar_ordering=0)):
            self.refused(make_card(deltar_evolution=3, **{'deltar_ordering': 1, **change}),
                         'deltar_evolution')
        self.refused(make_card(deltar_evolution=1, deltar_ordering=1), 'deltar_pt0')
        self.refused(make_card(vector_size=2), 'vector_size')
        self.refused(make_card(folding=[8, 8, 8]), 'folding')
        self.refused(make_card(born_spreading=True), 'born_spreading')
        self.refused(make_card(2, deltar_damping=False, deltar_profile=1), 'deltar_damping')
        for name, (_, _, value) in WEIGHT_TRANSFER.items():
            self.refused(make_card(3, **{name: value}), name)

    def test_unused_settings(self):
        with self.assertLogs(bannermod.logger, level='WARNING') as logs:
            make_card(2, deltar_qcut=2.).check_validity()
        self.assertIn('deltar_qcut', logs.output[0])

    def test_delta_scalar_h(self):
        card = make_card(0, delta_scalar_h=True)
        card.check_validity()
        self.assertIs(include_values(reread(card))['delta_scalar_h'], True)
        for change in (dict(mcatnlo_delta=False), dict(ickkw=3), dict(deltar_mode=2),
                       dict(deltar_mode=3)):
            self.refused(make_card(**{'mode': 0, 'delta_scalar_h': True, **change})
                         if 'deltar_mode' not in change
                         else make_card(change['deltar_mode'], delta_scalar_h=True),
                         'delta_scalar_h')

    def test_outer_samples(self):
        for sample in range(6):
            card = make_card(ptj=30., deltar_outer_ptj=50., deltar_outer_sample=sample)
            card.check_validity()
            values = include_values(card)
            self.assertEqual((values['deltar_outer_ptj'], values['deltar_outer_sample']),
                             (50., sample))
        for cut, sample in ((0., 1), (29., 0), (30., 2), (30., 5)):
            self.refused(make_card(ptj=30., deltar_outer_ptj=cut, deltar_outer_sample=sample),
                         'deltar_outer')
        for mode in range(3):
            self.refused(make_card(mode, deltar_outer_ptj=50.), 'deltar_outer')

    def test_pythia8_for_the_first_emission(self):
        """DELTAR_PYTHIA8 is by default the installation of the shower."""
        def variable(old=None, path=None, nocompile=False, before=None, **changes):
            card = make_card(**changes)
            cmd = SimpleNamespace(run_card=card, options={'pythia8_path': path})
            with mock.patch.dict(os.environ), \
                    mock.patch.object(run_interface.aMCatNLOCmd, 'deltar_pythia8', before):
                os.environ.pop('DELTAR_PYTHIA8', None)
                if old or before:
                    os.environ['DELTAR_PYTHIA8'] = old or before
                run_interface.aMCatNLOCmd.set_deltar_pythia8(cmd, {'nocompile': nocompile})
                return os.environ.get('DELTAR_PYTHIA8')
        with tempfile.TemporaryDirectory() as path:
            plugins = Path(path, 'include', 'Pythia8Plugins')
            plugins.mkdir(parents=True)
            for changes in (dict(mode=1), dict(mode=2), dict(mode=3, deltar_evolution=3)):
                with self.assertRaisesRegex(run_interface.aMCatNLOError, 'pythia8_path'):
                    variable(path=path, **changes)
                self.assertIsNone(variable(path=path, nocompile=True, **changes))
                self.assertEqual(variable('other', path, **changes), 'other')
            (plugins / 'DeltaREvolution.h').touch()
            for changes in (dict(mode=1), dict(mode=2), dict(mode=3, deltar_evolution=1)):
                self.assertEqual(variable(path=path, **changes), path)
                # pythia8_path of an earlier run of the same session
                self.assertEqual(variable(path=path, before='earlier', **changes), path)
                self.assertEqual(variable('other', path, before='earlier', **changes), 'other')
            for changes in (dict(mode=0), dict(mode=3)):
                self.assertIsNone(variable(path=path, **changes))


class TestMerging(unittest.TestCase):

    settings = dict(ickkw=3, fxfx_delta=True, maxjetflavor=5, pdlabel='nn23nlo', ptj=10.,
                    jetalgo=1., jetradius=1., ebeam1=6500., ebeam2=6500., vector_size=1,
                    systematics_program='none', store_rwgt_info=False)

    def cards(self):
        yield make_card(0, folding=[2, 2, 1], **self.settings)
        for folding in LATTICES:
            yield make_card(3, **dict(RECOMMENDED, folding=folding, **self.settings))

    def test_fxfx_delta(self):
        for card in self.cards():
            for name in self.settings:
                card.set(name, card[name], user=True)
            card.check_validity()
            card.check_deltar_run('noshower', process())
            self.assertIs(include_values(card)['fxfx_delta'], True)
            again = reread(card)
            again.check_validity()
            self.assertIs(again['fxfx_delta'], True)
            for start in (0, 1):
                card['deltar_shower_start'] = start
                card.check_validity()
            with self.assertRaises(InvalidRunCard):
                card.check_deltar_run('NLO', process())
            for name, value in (('ickkw', 0), ('vector_size', 2), ('maxjetflavor', 4),
                                ('folding', [1, 1, 1]), ('mcatnlo_delta', False),
                                ('store_rwgt_info', True), ('deltar_mode', 1), ('ptj', 11.),
                                ('jetradius', .7), ('ebeam1', 7000.)):
                with self.subTest(mode=card['deltar_mode'], name=name):
                    before, card[name] = card[name], value
                    with self.assertRaises(InvalidRunCard):
                        card.check_deltar()
                    card[name] = before
        # card is now one of MC@NLO-rho
        for value in range(4):
            card['deltar_evolution'] = value
            if value in (1, 3):
                card.check_validity()
            else:
                self.assertRaisesRegex(InvalidRunCard, 'deltar_evolution', card.check_validity)
        card.update(ptj=5., deltar_outer_ptj=10.)
        for sample in range(6):
            card['deltar_outer_sample'] = sample
            if sample in (0, 4, 5):
                card.check_validity()
            else:
                self.assertRaisesRegex(InvalidRunCard, 'deltar_outer', card.check_validity)

    def test_shower_card(self):
        """Qcut and njmax have no default with fxfx_delta: the same values
        are needed for all multiplicities."""
        for card, jets in itertools.product(self.cards(), (0, 1, 2)):
            for qcut, njmax in ((-1., -1), (30., -1), (-1., 2), (30., 2)):
                with self.subTest(mode=card['deltar_mode'], jets=jets, qcut=qcut, njmax=njmax):
                    editor = mock.Mock(run_card=card, allow_arg=['run', 'shower'], has_shower=False,
                                       shower_card=dict(qcut=qcut, njmax=njmax), writting_card=False,
                                       cards=['shower_cards'])
                    editor.param_card.get_value.return_value = 0
                    editor.mother_interface.proc_characteristics = process(max_n_matched_jets=jets + 1)
                    check = lambda: common_run.AskforEditCard.check_card_consistency(editor)
                    if -1 in (qcut, njmax):
                        self.assertRaisesRegex(InvalidRunCard, 'Qcut and njmax', check)
                    else:
                        check()
                    editor.do_set.assert_not_called()
        card['fxfx_delta'], editor.shower_card['njmax'] = False, -1
        check()
        editor.do_set.assert_called_once_with('shower_card njmax 3')

    def test_delta_needs_the_switch(self):
        with self.assertRaisesRegex(InvalidRunCard, 'fxfx_delta'):
            make_card(0, ickkw=3).check_validity()


class TestBuffers(unittest.TestCase):

    def card(self, **changes):
        card = make_card(deltar_outer_sample=4)
        settings = dict(ptj='auto', deltar_outer_ptj='auto', deltar_reference_ptj=20.,
                        deltar_outer_buffer=10., deltar_inner_buffer=5.)
        settings.update(changes)
        for name, value in settings.items():
            card.set(name, value, user=True)
        return card

    def test_cuts(self):
        for sample in (4, 5):
            card = reread(self.card(deltar_outer_sample=sample))
            explicit = make_card(ptj=5., deltar_outer_ptj=10., deltar_outer_sample=sample)
            self.assertEqual(include_values(card), include_values(explicit))
            self.assertEqual((card['ptj'], card['deltar_outer_ptj']), (5., 10.))
            card['deltar_inner_buffer'] = 6.
            with self.assertRaisesRegex(InvalidRunCard, 'ptj does not agree'):
                card.check_validity()
        self.card(deltar_reference_ptj=10.1, deltar_outer_buffer=5., ptj=.1,
                  deltar_outer_ptj=5.1).check_validity()

    def test_errors(self):
        invalid = [dict(deltar_outer_sample=n) for n in range(4)]
        invalid += [dict(deltar_mode=n) for n in range(3)]
        invalid += [dict(ickkw=3), dict(fxfx_delta=True), dict(deltar_outer_buffer=21.),
                    dict(deltar_inner_buffer=10.), dict(ptj=10.), dict(deltar_outer_ptj=0.),
                    dict.fromkeys(bannermod.RunCardNLO.DELTAR_BUFFERS, 0.)]
        invalid += [{name: value} for name in bannermod.RunCardNLO.DELTAR_BUFFERS
                    for value in (0., -1., float('inf'), float('nan'), 1.e-30)]
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(InvalidRunCard):
                self.card(**changes).check_validity()

    def test_card_of_the_run(self):
        """The resulting cuts are written to the card that goes into the
        event files."""
        command = run_interface.aMCatNLOCmd
        launch = type('Run', (), dict(prepare_deltar_buffers=command.prepare_deltar_buffers,
                                      InvalidCmd=InvalidCmd))()
        with tempfile.TemporaryDirectory() as folder:
            launch.me_dir = folder
            path = Path(folder, 'Cards', 'run_card.dat')
            path.parent.mkdir()
            for replacement in (r'  auto = \1 ! keep this', ''):
                text = re.sub(r'(?m)^ *\S+\s*=\s*(ptj|deltar_outer_ptj)\b.*$', replacement,
                              written(self.card()))
                path.write_text(text)
                launch.banner = bannermod.Banner()
                launch.banner.add(str(path))
                launch.run_card = launch.banner.charge_card('run_card')
                with self.assertRaisesRegex(InvalidCmd, 'nocompile'):
                    launch.prepare_deltar_buffers({'nocompile': True})
                self.assertEqual(path.read_text(), text)
                launch.prepare_deltar_buffers({})
                stored = path.read_text()
                self.assertEqual(launch.banner['mgruncard'], stored)
                self.assertIn(' 5.0 = ptj', stored)
                self.assertIn(' 10.0 = deltar_outer_ptj', stored)
                self.assertEqual(stored.count('! keep this'), 2*bool(replacement))
            launch.banner.add_text('run_card', stored + '\n 5 = deltar_inner_buffer\n')
            with self.assertRaisesRegex(InvalidCmd, 'twice'):
                launch.prepare_deltar_buffers({})

    def test_checkpoint(self):
        """Only the resulting cuts must agree with the integration."""
        command = run_interface.aMCatNLOCmd
        launch = type('Run', (), dict(
            native_mint_widths=command.native_mint_widths, get_randinit_seed=lambda self: 42,
            bind_native_mint_checkpoint=command.bind_native_mint_checkpoint))()
        with tempfile.TemporaryDirectory() as folder:
            launch.me_dir = folder
            grid = Path(folder, 'SubProcesses/P0/GF1.0')
            cards = Path(folder, 'Cards')
            grid.mkdir(parents=True)
            cards.mkdir()
            for path in (grid.parent/'madevent_mintMC', grid/'mint_grids', grid/'grid.MC_integer',
                         cards/'param_card.dat', cards/'MadLoopParams.dat', cards/'FKS_params.dat'):
                path.touch()
            job = dict(p_dir='P0', dirname=str(grid), channel='1.0', vecsize=1)
            launch.run_card = make_card(ptj=5., deltar_outer_ptj=10., deltar_outer_sample=4)
            launch.run_card.check_validity()
            launch.bind_native_mint_checkpoint([job])
            for changes in ({}, dict(deltar_reference_ptj=30., deltar_outer_buffer=20.)):
                launch.run_card = self.card(**changes)
                launch.run_card.check_validity()
                launch.bind_native_mint_checkpoint([job], verify=True)
            for changes in (dict(deltar_inner_buffer=6.), dict(deltar_outer_sample=5)):
                launch.run_card = self.card(**changes)
                launch.run_card.check_validity()
                with self.assertRaisesRegex(run_interface.aMCatNLOError, 'checkpoint differs'):
                    launch.bind_native_mint_checkpoint([job], verify=True)


if __name__ == '__main__':
    unittest.main()

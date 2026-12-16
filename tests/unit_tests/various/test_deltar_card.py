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
"""Run card settings and validation of MC@NLO-Delta-r (deltar_*)."""

import io
import math
import os
import re
import unittest

import madgraph.various.banner as bannermod
from madgraph import MG5DIR

pjoin = os.path.join

RUN_INC = pjoin(MG5DIR, 'Template', 'NLO', 'Source', 'run.inc')
RUN_CARD = pjoin(MG5DIR, 'Template', 'NLO', 'Cards', 'run_card.dat')
SETRUN = pjoin(MG5DIR, 'Template', 'NLO', 'Source', 'setrun.f')

# name -> (Fortran type in run.inc, default in the card)
SETTINGS = {'deltar_mode': ('integer', 0),
            'deltar_strength': ('double precision', 1.0),
            'deltar_cap': ('double precision', 0.0),
            'deltar_qfactor': ('double precision', 1.0),
            'deltar_trials': ('integer', 1),
            'deltar_damping': ('logical', True),
            'deltar_profile': ('integer', 0),
            'deltar_guard': ('logical', True),
            'deltar_qcut': ('double precision', 1.0),
            'deltar_ratio': ('double precision', 1.5),
            'deltar_density': ('double precision', 1.0),
            'deltar_running': ('logical', True)}

# read by the forward-trial modes 1 and 2 only, with a non-default value
FORWARD = {'deltar_strength': 0.5, 'deltar_cap': 0.25,
           'deltar_qfactor': 2.0, 'deltar_trials': 3,
           'deltar_damping': False, 'deltar_profile': 1,
           'deltar_guard': False}
# read by deltar_mode = 3 only, with a valid non-default value
MODE3 = {'deltar_qcut': 2.5, 'deltar_ratio': 1.0, 'deltar_density': 4.0,
         'deltar_running': False}
# substrings that the banner readers of the Fortran code react to
BANNER_KEYS = ('mcatnlo_delta', 'MCatNLO_DELTA', 'parton_shower',
               'event_norm', '= nevents', '</header>', 'montecarlomasses',
               'MonteCarloMasses', '<event', '</event', '<scales', 'muR=',
               'muF=', 'PDF=', 'dyn=', 'npLO', 'npNLO', 'iproc="',
               '<clustering', '<weight', '<rwgt>', '<initrwgt>',
               '</LesHouchesEvents>')


def enabled_card(mode=2):
    """An NLO run card satisfying every card-level requirement."""
    card = bannermod.RunCardNLO()
    card.user_set.update(card)
    card['mcatnlo_delta'] = True
    card['parton_shower'] = 'PYTHIA8'
    card['reweight_scale'] = [False]
    card['reweight_pdf'] = [False]
    card['deltar_mode'] = mode
    return card


class ProcCharac(dict):
    """The keys of a ProcCharacteristic that check_deltar_run reads."""

    def __init__(self, **opts):
        super(ProcCharac, self).__init__(perturbation_order=['QCD'],
                                         splitting_types=['QCD'],
                                         ew_sudakov=False, loop_induced=False)
        self.update(opts)


class TestDeltarRunCard(unittest.TestCase):

    def test_defaults_are_vanilla(self):
        card = bannermod.RunCardNLO()
        for name, (_, default) in SETTINGS.items():
            self.assertEqual(card[name], default)
            self.assertIs(type(card[name]), type(default))
        # the default card needs nothing new and stays valid for every mode
        card.check_validity()
        for mode in ('NLO', 'LO', 'aMC@LO', 'aMC@NLO', 'noshower'):
            card.check_deltar_run(mode, ProcCharac(perturbation_order=['QED']))

    def test_include_uses_exact_names(self):
        card = enabled_card()
        card['deltar_strength'] = 0.5
        card['deltar_cap'] = 0.25
        card['deltar_trials'] = 3
        card['deltar_damping'] = False
        card['deltar_guard'] = False
        include = io.StringIO()
        card.write_include_file(None, output_file=include)
        lines = dict(l.split('=', 1) for l in include.getvalue().split('\n')
                     if '=' in l)
        lines = dict((k.strip(), v.strip()) for k, v in lines.items())
        self.assertEqual(lines['deltar_mode'], '2')
        self.assertEqual(lines['deltar_trials'], '3')
        self.assertEqual(lines['deltar_damping'].lower(), '.false.')
        self.assertEqual(lines['deltar_guard'].lower(), '.false.')
        self.assertEqual(lines['deltar_profile'], '0')
        self.assertEqual(float(lines['deltar_strength'].lower()
                               .replace('d', 'e')), 0.5)
        self.assertEqual(float(lines['deltar_cap'].lower()
                               .replace('d', 'e')), 0.25)
        for name in ('deltar_strength', 'deltar_cap', 'deltar_qfactor'):
            # Fortran double precision literal
            self.assertRegex(lines[name], r'^[0-9.]+d[+-]?[0-9]+$')

    def test_run_inc_declarations(self):
        """Each setting is declared with its exact name and type, in a
        common block of its own."""
        text = open(RUN_INC).read()
        code = '\n'.join(l for l in text.split('\n')
                         if l and l[0] not in 'cC!*')
        for name, (ftype, _) in SETTINGS.items():
            decl = re.findall(r'^\s+%s\s+%s\s*$' % (ftype, name), code,
                              re.M | re.I)
            self.assertEqual(len(decl), 1, name)
            common = re.findall(r'^\s+common\s*/\s*(\w+)\s*/\s*(.*)$', code,
                                re.M | re.I)
            blocks = [(blk, members) for blk, members in common
                      if re.search(r'\b%s\b' % name, members)]
            self.assertEqual(len(blocks), 1, name)
            self.assertEqual(blocks[0][1].strip().lower(), name)
        # no other declaration of these names in run.inc
        self.assertEqual(len(re.findall(r'\bdeltar_\w+', code)),
                         2 * len(SETTINGS))

    def test_template_lines_safe_for_banner_parser(self):
        """handling_lhe_events.f reads the Delta switch (and other
        settings) from any banner line containing their names: the new
        lines and their continuation comments must not contain them."""
        lines = [l for l in open(RUN_CARD) if 'deltar' in l or
                 (l.lstrip().startswith('!') and 'MC@NLO-Delta-r' in l)]
        for name in SETTINGS:
            self.assertTrue(any('= %s' % name in l for l in lines), name)
        template = list(open(RUN_CARD))
        start = [i for i, l in enumerate(template)
                 if '= deltar_mode' in l][0]
        stop = [i for i, l in enumerate(template)
                if '= deltar_running' in l][0]
        block = template[start:stop + 1]
        while stop + 1 < len(template) and \
                template[stop + 1].lstrip().startswith('!'):
            stop += 1
            block.append(template[stop])
        self.assertGreater(len(block), 18)
        for line in block:
            for key in BANNER_KEYS:
                self.assertNotIn(key, line)
        # the written card (template and values) is safe as well
        output = io.StringIO()
        card = enabled_card(3)
        card.update(MODE3)
        card.write(output)
        for line in output.getvalue().split('\n'):
            if 'deltar' in line or 'MC@NLO-Delta-r' in line:
                for key in BANNER_KEYS:
                    self.assertNotIn(key, line)

    def test_setrun_defaults(self):
        """setrun.f gives each setting its card default before including
        run_card.inc, so an older run_card.inc runs as vanilla."""
        text = open(SETRUN).read()
        head = text[:text.index("include 'run_card.inc'")]
        code = '\n'.join(l for l in head.split('\n')
                         if l and l[0] not in 'cC!*')
        for name, (ftype, default) in SETTINGS.items():
            found = re.findall(r'^\s+%s\s*=\s*(\S+)\s*$' % name, code,
                               re.M | re.I)
            self.assertEqual(len(found), 1, name)
            value = found[0].lower()
            if ftype == 'logical':
                self.assertEqual(value, '.true.' if default else '.false.',
                                 name)
            elif ftype == 'integer':
                self.assertEqual(int(value), default, name)
            else:
                self.assertIn('d', value, name)
                self.assertEqual(float(value.replace('d', 'e')), default,
                                 name)

    def test_write_and_reread(self):
        card = enabled_card()
        card['deltar_strength'] = 0.5
        card['deltar_cap'] = 0.5
        card['deltar_trials'] = 4
        card['deltar_guard'] = False
        card['deltar_profile'] = 1
        output = io.StringIO()
        card.write(output)
        text = output.getvalue()
        for name in SETTINGS:
            self.assertRegex(text, r'\n\s*\S+\s*=\s*%s\b' % name)
        card2 = bannermod.RunCardNLO(text, consistency=False)
        for name in SETTINGS:
            self.assertEqual(card2[name], card[name])
        card2.check_validity()

    def test_write_and_reread_mode3(self):
        card = enabled_card(3)
        card.update(MODE3)
        output = io.StringIO()
        card.write(output)
        card2 = bannermod.RunCardNLO(output.getvalue(), consistency=False)
        for name in SETTINGS:
            self.assertEqual(card2[name], card[name], name)
            self.assertIs(type(card2[name]), type(SETTINGS[name][1]), name)
        card2.check_validity()
        include = io.StringIO()
        card2.write_include_file(None, output_file=include)
        lines = dict((k.strip(), v.strip()) for k, v in
                     (l.split('=', 1) for l in
                      include.getvalue().split('\n') if '=' in l))
        self.assertEqual(lines['deltar_mode'], '3')
        self.assertEqual(lines['deltar_running'].lower(), '.false.')
        for name in ('deltar_qcut', 'deltar_ratio', 'deltar_density'):
            self.assertRegex(lines[name], r'^[0-9.]+d[+-]?[0-9]+$')
            self.assertEqual(float(lines[name].replace('d', 'e')),
                             MODE3[name])

    def test_legacy_card_without_settings(self):
        """A card written before the settings existed reads as vanilla."""
        output = io.StringIO()
        bannermod.RunCardNLO().write(output)
        text = '\n'.join(l for l in output.getvalue().split('\n')
                         if 'deltar' not in l)
        card = bannermod.RunCardNLO(text)
        self.assertEqual(card['deltar_mode'], 0)
        card.check_validity()

    def test_card_written_before_mode3(self):
        """A mode 2 card without the mode 3 lines takes their defaults."""
        card = enabled_card(2)
        card['deltar_strength'] = 0.5
        output = io.StringIO()
        card.write(output)
        text = '\n'.join(l for l in output.getvalue().split('\n')
                         if not any('= %s' % name in l for name in MODE3))
        card2 = bannermod.RunCardNLO(text, consistency=False)
        for name in MODE3:
            self.assertEqual(card2[name], SETTINGS[name][1], name)
        self.assertEqual(card2['deltar_mode'], 2)
        self.assertEqual(card2['deltar_strength'], 0.5)
        card2.check_validity()

    def test_ranges(self):
        card = enabled_card()
        card['deltar_damping'] = False
        card['deltar_profile'] = 1
        with self.assertRaisesRegex(bannermod.InvalidRunCard, 'deltar_damping'):
            card.check_validity()
        card = enabled_card()
        card.check_validity()
        for name, bad in (('deltar_strength', -0.1),
                          ('deltar_strength', 1.1),
                          ('deltar_cap', -0.1), ('deltar_cap', 1.5),
                          ('deltar_qfactor', 0.0), ('deltar_qfactor', -0.1),
                          ('deltar_qfactor', float('inf')), ('deltar_qfactor', float('nan')),
                          ('deltar_trials', 0), ('deltar_trials', -2),
                          ('deltar_profile', 2), ('deltar_profile', -1),
                          ('deltar_mode', 4), ('deltar_mode', -1),
                          ('deltar_qcut', 0.0), ('deltar_qcut', -1.0),
                          ('deltar_qcut', float('inf')),
                          ('deltar_qcut', float('nan')),
                          ('deltar_ratio', 0.99), ('deltar_ratio', 0.0),
                          ('deltar_ratio', -1.5),
                          ('deltar_ratio', float('inf')),
                          ('deltar_ratio', float('nan')),
                          ('deltar_density', 0.5), ('deltar_density', 0.0),
                          ('deltar_density', float('inf')),
                          ('deltar_density', float('-inf')),
                          ('deltar_density', float('nan')),
                          ('deltar_running', 1), ('deltar_running', 'T')):
            for mode in (0, 1, 2, 3):
                with self.subTest(name=name, bad=bad, mode=mode):
                    card = enabled_card(mode)
                    dict.__setitem__(card, name, bad)
                    with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                name):
                        card.check_validity()
        for strength in (0.0, 0.5, 1.0):
            for cap in (0.0, 0.3, 1.0):
                card = enabled_card()
                card['deltar_strength'] = strength
                card['deltar_cap'] = cap
                card['deltar_trials'] = 7
                card.check_validity()
        # the bounds themselves are valid in every mode
        for mode in (0, 1, 2, 3):
            for qcut in (1e-6, 1.0, 30.0):
                for ratio in (1.0, 1.5, 10.0):
                    for density in (1.0, 2.0, 100.0):
                        card = enabled_card(mode)
                        card['deltar_qcut'] = qcut
                        card['deltar_ratio'] = ratio
                        card['deltar_density'] = density
                        card['deltar_running'] = False
                        card.check_validity()

    def test_requirements(self):
        changes = [
            ('mcatnlo_delta', False, 'mcatnlo_delta'),
            ('parton_shower', 'HERWIG7', '(?i)pythia8'),
            ('ickkw', 3, 'ickkw'),
            ('lpp1', -1, 'proton'),
            ('lpp2', -1, 'proton'),
            ('nb_proton1', 82, 'ions'),
            ('nb_neutron2', 126, 'ions'),
            ('reweight_scale', [True], 'reweight_scale'),
            ('reweight_pdf', [True], 'reweight_pdf'),
            ('dynamical_scale_choice', [-1, 3], 'dynamical_scale_choice'),
            ('lhaid', [331700, 331900], 'lhaid'),
            ('store_rwgt_info', True, 'store_rwgt_info'),
            ('systematics_program', 'systematics', 'systematics_program'),
            ('event_norm', 'bias', 'bias'),
            ('flavour_bias', [5, 100], 'bias'),
        ]
        for mode in (1, 2, 3):
            for name, value, message in changes:
                with self.subTest(mode=mode, name=name):
                    card = enabled_card(mode)
                    dict.__setitem__(card, name, value)
                    if name == 'dynamical_scale_choice':
                        dict.__setitem__(card, 'reweight_scale',
                                         [False, False])
                    if name == 'lhaid':
                        dict.__setitem__(card, 'reweight_pdf',
                                         [False, False])
                    with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                message):
                        card.check_validity()
                    # the same card is fine with the method switched off
                    if name not in ('parton_shower', 'lpp1', 'lpp2',
                                    'nb_proton1', 'nb_neutron2') or \
                            not card['mcatnlo_delta']:
                        dict.__setitem__(card, 'deltar_mode', 0)
                        try:
                            card.check_validity()
                        except bannermod.InvalidRunCard as error:
                            self.assertNotIn('deltar', str(error))

    def test_no_other_requirements(self):
        """vector_size, folding, born_spreading (but in mode 3), scales and
        cuts are free."""
        for mode in (1, 2, 3):
            card = enabled_card(mode)
            card['vector_size'] = 64
            card['folding'] = [2, 4, 8]
            card['born_spreading'] = mode != 3
            card['fixed_ren_scale'] = True
            card['shower_scale_factor'] = 0.5
            card['dynamical_scale_choice'] = [3]
            card['ptj'] = 20.0
            card.check_validity()

    def test_mode3_refuses_born_spreading(self):
        card = enabled_card(3)
        card['born_spreading'] = True
        with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                    r'deltar_mode = 3.*born_spreading'):
            card.check_validity()
        with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                    'born_spreading'):
            card.check_deltar_run('aMC@NLO', ProcCharac())
        card['born_spreading'] = False
        card.check_validity()
        # the other modes keep accepting it
        for mode in (0, 1, 2):
            card = enabled_card(mode)
            card['born_spreading'] = True
            card.check_validity()

    def test_mode3_refuses_forward_settings(self):
        """Mode 3 is another prescription and is never mixed with the
        settings of modes 1 and 2, one by one or together."""
        self.assertEqual(
            set(dict(bannermod.RunCardNLO.DELTAR_FORWARD_SETTINGS)),
            set(FORWARD))
        for name, value in FORWARD.items():
            with self.subTest(name=name):
                card = enabled_card(3)
                card[name] = value
                if name == 'deltar_profile':
                    card['deltar_damping'] = True
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            r'deltar_mode = 3.*%s' % name):
                    card.check_validity()
                # the same value is fine in mode 2 and ignored in mode 0
                for mode in (0, 2):
                    dict.__setitem__(card, 'deltar_mode', mode)
                    card.check_validity()
        card = enabled_card(3)
        card.update(FORWARD)
        with self.assertRaises(bannermod.InvalidRunCard) as error:
            card.check_validity()
        for name in FORWARD:
            self.assertIn(name, str(error.exception))
        # values equal to the defaults but written differently are fine
        card = enabled_card(3)
        card['deltar_strength'] = 1
        card['deltar_cap'] = 0
        card['deltar_qfactor'] = '1.0'
        card.check_validity()

    def test_mode3_settings_ignored_elsewhere(self):
        """Modes 0, 1 and 2 accept (and ignore) valid mode 3 settings;
        modes 1 and 2 say so in a warning."""
        logger = bannermod.logger
        for mode in (0, 1, 2):
            card = enabled_card(mode)
            card.update(MODE3)
            with self.subTest(mode=mode):
                if mode == 0:
                    card.check_validity()
                    continue
                with self.assertLogs(logger, level='WARNING') as logs:
                    card.check_validity()
                text = '\n'.join(logs.output)
                for name in MODE3:
                    self.assertIn(name, text)
        card = enabled_card(3)
        card.update(MODE3)
        card.check_validity()

    def test_mode3_defaults(self):
        """The documented defaults, valid for mode 3 without any other
        change, and in particular without a Pythia8 hook or backend."""
        card = enabled_card(3)
        self.assertEqual(dict(bannermod.RunCardNLO.DELTAR_MODE3_SETTINGS),
                         dict((name, SETTINGS[name][1]) for name in MODE3))
        for name in MODE3:
            self.assertEqual(card[name], SETTINGS[name][1])
        saved = dict((k, os.environ.pop(k)) for k in list(os.environ)
                     if k.startswith('DELTAR') or k.startswith('MG7_DELTAR'))
        try:
            card.check_validity()
            card.check_deltar_run('aMC@NLO', ProcCharac())
            card.check_deltar_run('noshower')
        finally:
            os.environ.update(saved)
        self.assertTrue(math.isfinite(card['deltar_qcut']))

    def test_run_mode(self):
        for deltar_mode in (1, 2, 3):
            card = enabled_card(deltar_mode)
            for mode in ('aMC@NLO', 'noshower'):
                card.check_deltar_run(mode, ProcCharac())
                card.check_deltar_run(mode)
            for mode in ('NLO', 'LO', 'aMC@LO', 'noshowerLO'):
                with self.subTest(deltar_mode=deltar_mode, mode=mode):
                    with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                'NLO\\+PS'):
                        card.check_deltar_run(mode, ProcCharac())
            # the card-level requirements are checked again at run time
            dict.__setitem__(card, 'ickkw', 3)
            with self.assertRaisesRegex(bannermod.InvalidRunCard, 'ickkw'):
                card.check_deltar_run('aMC@NLO', ProcCharac())

    def test_pure_qcd(self):
        for deltar_mode in (2, 3):
            self.check_pure_qcd(enabled_card(deltar_mode))

    def check_pure_qcd(self, card):
        for charac in (ProcCharac(perturbation_order=['QED']),
                       ProcCharac(perturbation_order=['QED', 'QCD']),
                       ProcCharac(splitting_types=['QCD', 'QED']),
                       ProcCharac(ew_sudakov=True),
                       ProcCharac(loop_induced=True)):
            with self.subTest(charac=charac):
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            'pure NLO QCD'):
                    card.check_deltar_run('aMC@NLO', charac)
        card.check_deltar_run('aMC@NLO', ProcCharac(splitting_types=[]))

    def test_proc_characteristic_object(self):
        """check_deltar_run reads a real ProcCharacteristic."""
        charac = bannermod.ProcCharacteristic()
        charac['perturbation_order'] = ['QCD']
        charac['splitting_types'] = ['QCD']
        enabled_card().check_deltar_run('aMC@NLO', charac)
        charac['perturbation_order'] = ['QED']
        with self.assertRaises(bannermod.InvalidRunCard):
            enabled_card().check_deltar_run('aMC@NLO', charac)


class TestDeltarInterfaceHook(unittest.TestCase):

    def test_hook(self):
        import madgraph.interface.amcatnlo_run_interface as run_interface

        class Fake(object):
            InvalidCmd = run_interface.aMCatNLOCmd.InvalidCmd
            check_deltar_mode = run_interface.aMCatNLOCmd.check_deltar_mode

        fake = Fake()
        fake.proc_characteristics = ProcCharac()
        fake.run_card = enabled_card(3)
        fake.check_deltar_mode('aMC@NLO')
        with self.assertRaises(Fake.InvalidCmd):
            fake.check_deltar_mode('NLO')
        fake.run_card = enabled_card()
        fake.check_deltar_mode('aMC@NLO')
        with self.assertRaises(Fake.InvalidCmd):
            fake.check_deltar_mode('NLO')
        fake.proc_characteristics = ProcCharac(perturbation_order=['QED'])
        with self.assertRaises(Fake.InvalidCmd):
            fake.check_deltar_mode('aMC@NLO')
        # vanilla cards are never refused
        fake.run_card = bannermod.RunCardNLO()
        fake.check_deltar_mode('NLO')


if __name__ == '__main__':
    unittest.main()

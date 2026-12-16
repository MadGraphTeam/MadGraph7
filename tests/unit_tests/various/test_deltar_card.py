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
import os
import re
import unittest

import madgraph.various.banner as bannermod
from madgraph import MG5DIR

pjoin = os.path.join

RUN_INC = pjoin(MG5DIR, 'Template', 'NLO', 'Source', 'run.inc')
RUN_CARD = pjoin(MG5DIR, 'Template', 'NLO', 'Cards', 'run_card.dat')

# name -> (Fortran type in run.inc, default in the card)
SETTINGS = {'deltar_mode': ('integer', 0),
            'deltar_strength': ('double precision', 1.0),
            'deltar_cap': ('double precision', 0.0),
            'deltar_qfactor': ('double precision', 1.0),
            'deltar_trials': ('integer', 1),
            'deltar_damping': ('logical', True),
            'deltar_profile': ('integer', 0),
            'deltar_guard': ('logical', True)}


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
        """handling_lhe_events.f reads the Delta switch from any banner
        line containing its name: the new lines must not contain it."""
        lines = [l for l in open(RUN_CARD) if 'deltar' in l or
                 (l.lstrip().startswith('!') and 'MC@NLO-Delta-r' in l)]
        for name in SETTINGS:
            self.assertTrue(any('= %s' % name in l for l in lines), name)
        start = [i for i, l in enumerate(open(RUN_CARD))
                 if '= deltar_mode' in l][0]
        block = list(open(RUN_CARD))[start:start + 18]
        for line in block:
            self.assertNotIn('mcatnlo_delta', line)
            self.assertNotIn('MCatNLO_DELTA', line)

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

    def test_legacy_card_without_settings(self):
        """A card written before the settings existed reads as vanilla."""
        output = io.StringIO()
        bannermod.RunCardNLO().write(output)
        text = '\n'.join(l for l in output.getvalue().split('\n')
                         if 'deltar' not in l)
        card = bannermod.RunCardNLO(text)
        self.assertEqual(card['deltar_mode'], 0)
        card.check_validity()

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
                          ('deltar_mode', 3), ('deltar_mode', -1)):
            for mode in (0, 1, 2):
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
        for mode in (1, 2):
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
        """vector_size, folding, born_spreading, scales and cuts are free."""
        card = enabled_card()
        card['vector_size'] = 64
        card['folding'] = [2, 4, 8]
        card['born_spreading'] = True
        card['fixed_ren_scale'] = True
        card['shower_scale_factor'] = 0.5
        card['dynamical_scale_choice'] = [3]
        card['ptj'] = 20.0
        card.check_validity()

    def test_run_mode(self):
        for deltar_mode in (1, 2):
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
        card = enabled_card()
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

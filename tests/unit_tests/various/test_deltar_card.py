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
import itertools
import math
import os
import re
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import madgraph.interface.amcatnlo_run_interface as run_interface
import madgraph.various.banner as bannermod
from madgraph import MG5DIR, InvalidCmd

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
            'deltar_running': ('logical', True),
            'deltar_kernel': ('integer', 1),
            'deltar_sudakov_remnant': ('logical', True),
            'deltar_run_hard': ('logical', False),
            'deltar_screen': ('integer', 1),
            'deltar_pt0': ('double precision', 0.0),
            'deltar_project': ('logical', False),
            'deltar_dipoles': ('logical', True),
            'deltar_pdf': ('logical', True),
            'deltar_ordering': ('integer', 0),
            'deltar_shared': ('double precision', 0.0),
            'deltar_ordered': ('logical', False),
            'deltar_fsr_ptmin': ('double precision', 0.0),
            'deltar_isr_cover': ('logical', False),
            'deltar_isr_restore': ('logical', False),
            'deltar_hf_guard': ('logical', False),
            'deltar_born_scales': ('logical', False),
            'deltar_evolution': ('integer', 0),
            'deltar_shower_pdf': ('integer', 0),
            'deltar_isr_shape': ('integer', 0),
            'deltar_lattice': ('logical', False),
            'deltar_label_average': ('logical', False),
            'deltar_isr_control': ('integer', 0),
            'deltar_outer_ptj': ('double precision', 0.0),
            'deltar_outer_sample': ('integer', 0)}

# read by the forward-trial modes 1 and 2 only, with a non-default value
FORWARD = {'deltar_strength': 0.5, 'deltar_cap': 0.25,
           'deltar_qfactor': 2.0, 'deltar_trials': 3,
           'deltar_damping': False, 'deltar_profile': 1,
           'deltar_guard': False}
# Read by deltar_mode = 3 only. Each non-default value is valid
# individually. See mode3_card for a consistent combination.
MODE3 = {'deltar_qcut': 2.5, 'deltar_ratio': 1.0, 'deltar_density': 4.0,
         'deltar_running': False, 'deltar_kernel': 2,
         'deltar_sudakov_remnant': False, 'deltar_run_hard': True,
         'deltar_screen': 2, 'deltar_pt0': 3.5, 'deltar_project': True,
         'deltar_dipoles': False, 'deltar_pdf': False,
         'deltar_ordering': 1, 'deltar_shared': 0.75,
         'deltar_ordered': True, 'deltar_fsr_ptmin': 5.0,
         'deltar_isr_cover': True, 'deltar_isr_restore': True,
         'deltar_hf_guard': True, 'deltar_born_scales': True, 'deltar_evolution': 3,
         'deltar_shower_pdf': 2,
         'deltar_isr_shape': 2, 'deltar_lattice': True, 'deltar_label_average': True,
         'deltar_isr_control': 3}
# With the evolution selector in one word of the version 11 grid marker
MODE3_V12 = ('deltar_shower_pdf',)
MODE3_V11 = ('deltar_isr_control',)
MODE3_V10 = ('deltar_label_average',)
MODE3_V9 = ('deltar_lattice',)
MODE3_V8 = ('deltar_isr_shape',)
MODE3_V7 = ('deltar_evolution',)
MODE3_V6 = ('deltar_isr_restore', 'deltar_hf_guard', 'deltar_born_scales')
# the settings added for the next variant of deltar_mode = 3. Their
# defaults are the benchmarked mode 3 (anchored kernel, survival on the
# explicit real complement, hard difference at fixed scales); the earlier
# experimental mode 3 is only selected explicitly, by MODE3_EARLIER
MODE3_NEXT = ('deltar_kernel', 'deltar_sudakov_remnant', 'deltar_run_hard')
MODE3_BENCHMARK = {'deltar_kernel': 1, 'deltar_sudakov_remnant': True,
                   'deltar_run_hard': False}
MODE3_EARLIER = {'deltar_kernel': 0, 'deltar_sudakov_remnant': False,
                 'deltar_run_hard': True}
# choices refused, rather than kept at their previous value, when a card
# with a value outside the allowed ones is read or edited; with such values
STRICT = {'deltar_mode': (4, 5, -1, 10),
          'deltar_kernel': (3, -1, 7),
          'deltar_screen': (3, -1),
          'deltar_ordering': (3, -1), 'deltar_evolution': (4, -1),
          'deltar_shower_pdf': (3, -1),
          'deltar_isr_shape': (3, -1), 'deltar_isr_control': (4, -1, 9),
          'deltar_outer_sample': (-1, 6)}
# the settings added afterwards for the Eq. 49 controls of deltar_mode = 3
MODE3_EQ49 = ('deltar_screen', 'deltar_pt0', 'deltar_project',
              'deltar_dipoles', 'deltar_pdf', 'deltar_ordering')
# their valid values
EQ49_VALUES = {'deltar_screen': (0, 1, 2),
               'deltar_pt0': (0.0, 1e-6, 0.5, 3.0, 50.0),
               'deltar_project': (False, True),
               'deltar_dipoles': (False, True),
               'deltar_pdf': (False, True),
               'deltar_ordering': (0, 1, 2)}
# the settings added after the version 3 grid marker (IDE 18): sharing
# of the subtracted real integral with the other list, ordered debit of
# the hard complement, FSR resolution of massive final colour triplets.
# All are off by default
MODE3_V4 = ('deltar_shared', 'deltar_ordered', 'deltar_fsr_ptmin')
# their valid values (the first is the default)
V4_VALUES = {'deltar_shared': (0.0, 1e-9, 0.5, 1.0, 40.0),
             'deltar_ordered': (False, True),
             'deltar_fsr_ptmin': (0.0, 1e-6, 0.5, 5.0, 200.0)}
# the requirements of mode 3 alone: setting -> (value that is off,
# required setting, required value)
MODE3_NEEDS = {'deltar_ordered': (False, 'deltar_sudakov_remnant', (True,)),
               'deltar_fsr_ptmin': (0.0, 'deltar_ordering', (1, 2)),
               'deltar_isr_shape': (0, 'deltar_isr_restore', (True,)),
               'deltar_lattice': (False, 'folding', ([4, 4, 2], [4, 4, 4], [8, 4, 4], [8, 8, 4]))}
# deltar_label_average has several requirements (one DELTAR_MODE3_NEEDS
# entry each), all needed together: (required setting, required value)
LABEL_AVERAGE_NEEDS = (('deltar_screen', (1,)), ('deltar_sudakov_remnant', (True,)),
                       ('deltar_ordered', (False,)))
# so has a nonzero deltar_isr_control (an integration variance control, not
# an IR profile): the unbounded anchored kernel, no sharing, the covered ISR
# angular range and the rapidity-aware restored shape (which in turn needs
# deltar_isr_restore, the implicit restore guard)
ISR_CONTROL_NEEDS = (('deltar_kernel', (2,)), ('deltar_shared', (0.0,)),
                     ('deltar_isr_cover', (True,)), ('deltar_isr_shape', (2,)))
# settings with several DELTAR_MODE3_NEEDS entries
MULTI_NEEDS = ('deltar_label_average', 'deltar_isr_control', 'deltar_shower_pdf')
# the ISR control values and a valid mode 3 card meeting their needs
ISR_CONTROLS = (0, 1, 2, 3)
ISR_CONTROL_SETUP = dict(deltar_kernel=2, deltar_shared=0.0, deltar_isr_cover=True,
                         deltar_isr_shape=2, deltar_isr_restore=True, deltar_pt0=3.5,
                         deltar_project=False, deltar_sudakov_remnant=True)
# a valid mode 3 card with the label average and every setting it
# allows away from its default: any folding (here the lattice), sharing,
# ISR restoration with a shape, and the other MODE3 values that do not
# conflict with screen 1, the survival and no ordered debit
LABEL_AVERAGE_ODD = dict(MODE3, deltar_screen=1, deltar_sudakov_remnant=True,
                         deltar_ordered=False, deltar_project=False,
                         deltar_running=True, deltar_pdf=True, deltar_shower_pdf=0,
                         deltar_isr_control=0, folding=[4, 4, 2])
# The original lattice, its nested extensions and unsupported tuples.
LATTICE_FOLDING = [4, 4, 2]
LATTICE_RULES = (LATTICE_FOLDING, [4, 4, 4], [8, 4, 4], [8, 8, 4])
OTHER_FOLDINGS = ([1, 1, 1], [4, 2, 1], [2, 4, 2], [4, 4, 1], [8, 4, 2],
                  [2, 4, 4], [4, 8, 4], [8, 8, 8])
# substrings that the banner readers of the Fortran code react to
BANNER_KEYS = ('mcatnlo_delta', 'MCatNLO_DELTA', 'parton_shower',
               'event_norm', '= nevents', '</header>', 'montecarlomasses',
               'MonteCarloMasses', '<event', '</event', '<scales', 'muR=',
               'muF=', 'PDF=', 'dyn=', 'npLO', 'npNLO', 'iproc="',
               '<clustering', '<weight', '<rwgt>', '<initrwgt>',
               '</LesHouchesEvents>')
# substrings that the Fortran copy of run_card.dat into the banner
# (handling_lhe_events.f) matches case-insensitively and then overwrites
BANNER_KEYS_ANY_CASE = ('iseed', 'nevents')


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


def mode3_card(**changes):
    """Apply MODE3 except for switches requiring a surviving complement."""
    card = enabled_card(3)
    card.update(MODE3)
    card['deltar_ordered'] = False
    card['deltar_isr_restore'] = False
    card['deltar_evolution'] = 0
    card['deltar_shower_pdf'] = 0
    card['deltar_isr_shape'] = 0
    card['deltar_lattice'] = False
    card['deltar_label_average'] = False
    card['deltar_isr_control'] = 0
    card.update(changes)
    return card


def include_lines(card):
    """name -> value of the include file of card."""
    include = io.StringIO()
    card.write_include_file(None, output_file=include)
    return dict((k.strip(), v.strip()) for k, v in
                (l.split('=', 1) for l in include.getvalue().split('\n')
                 if '=' in l))


def fortran_value(ftype, literal):
    """The Python value of an include-file literal of type ftype."""
    literal = literal.lower()
    if ftype == 'logical':
        assert literal in ('.true.', '.false.'), literal
        return literal == '.true.'
    if ftype == 'integer':
        return int(literal)
    assert re.match(r'^[0-9.]+d[+-]?[0-9]+$', literal), literal
    return float(literal.replace('d', 'e'))


class _no_op(object):
    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class ProcCharac(dict):
    """The keys of a ProcCharacteristic that check_deltar_run reads."""

    def __init__(self, **opts):
        super(ProcCharac, self).__init__(perturbation_order=['QCD'],
                                         splitting_types=['QCD'],
                                         ew_sudakov=False, loop_induced=False)
        self.update(opts)


class TestDeltarRunCard(unittest.TestCase):

    def test_outer_cut_samples(self):
        for sample in range(6):
            card = mode3_card(ptj=30., deltar_outer_ptj=50., deltar_outer_sample=sample)
            card.check_validity()
            lines = include_lines(card)
            self.assertEqual(fortran_value('double precision', lines['deltar_outer_ptj']), 50.)
            self.assertEqual(fortran_value('integer', lines['deltar_outer_sample']), sample)
        for threshold, selected in [(0., 1), (29., 0), (30., 2), (30., 5), (float('inf'), 0), (float('nan'), 3)]:
            card = mode3_card(ptj=30., deltar_outer_ptj=threshold, deltar_outer_sample=selected)
            with self.assertRaisesRegex(bannermod.InvalidRunCard, 'deltar_outer'):
                card.check_deltar()
        for mode in (0, 1, 2):
            card = enabled_card(mode)
            card['deltar_outer_ptj'] = 50.
            with self.assertRaisesRegex(bannermod.InvalidRunCard, 'deltar_outer'):
                card.check_deltar()
        card = mode3_card(ickkw=3, fxfx_delta=True, deltar_outer_ptj=50., deltar_outer_sample=1)
        with self.assertRaisesRegex(bannermod.InvalidRunCard, 'deltar_outer'):
            card.check_deltar()

    def test_fxfx_delta_opt_in(self):
        for mode, folds in [(0, [2, 2, 1])] + [(3, f) for f in LATTICE_RULES]:
            c = bannermod.RunCardNLO()
            self.assertFalse(c['fxfx_delta'])
            opts = dict(ickkw=3, fxfx_delta=True, mcatnlo_delta=True, deltar_mode=mode,
                        maxjetflavor=5, pdlabel='nn23nlo', ptj=10., jetalgo=1., jetradius=1.,
                        ebeam1=6500., ebeam2=6500., parton_shower='PYTHIA8',
                        vector_size=1, nlo_gen_vector_size=1, systematics_program='none',
                        reweight_scale=[False], reweight_pdf=[False], store_rwgt_info=False,
                        folding=folds)
            if mode:
                opts.update(deltar_ratio=1.5, deltar_kernel=2, deltar_screen=1,
                            deltar_qcut=1., deltar_pt0=2., deltar_dipoles=False,
                            deltar_pdf=True, deltar_ordering=2, deltar_shared=0.,
                            deltar_isr_cover=True, deltar_isr_restore=True,
                            deltar_hf_guard=True, deltar_evolution=3, deltar_isr_shape=2,
                            deltar_running=True, deltar_lattice=True,
                            deltar_label_average=True, deltar_isr_control=3)
            for name, value in opts.items():
                c.set(name, value, user=True)
            c.check_validity()
            c.check_deltar_run('noshower', ProcCharac())
            self.assertTrue(fortran_value('logical', include_lines(c)['fxfx_delta']))
            text = io.StringIO()
            c.write(text)
            restored = bannermod.RunCardNLO(text.getvalue(), consistency=False)
            self.assertTrue(restored['fxfx_delta'])
            self.assertEqual(restored['folding'], folds)
            restored.check_validity()
            if mode:
                for selector in (0, 2):
                    restored['deltar_evolution'] = selector
                    with self.assertRaisesRegex(bannermod.InvalidRunCard, 'deltar_evolution'):
                        restored.check_validity()
                for selector in (3, 1):
                    restored.set('deltar_evolution', selector, user=True)
                    restored.check_validity()
                    stream = io.StringIO()
                    restored.write(stream)
                    check = bannermod.RunCardNLO(stream.getvalue(), consistency=False)
                    self.assertEqual(check['deltar_evolution'], selector)
                    check.check_validity()
                restored['ptj'] = 5.
                restored['deltar_outer_ptj'] = 10.
                for sample in (0, 4, 5):
                    restored['deltar_outer_sample'] = sample
                    restored.check_validity()
                    self.assertEqual(fortran_value('integer', include_lines(restored)['deltar_outer_sample']), sample)
                for sample in (1, 2, 3):
                    restored['deltar_outer_sample'] = sample
                    with self.assertRaisesRegex(bannermod.InvalidRunCard, 'Merged deltar_outer_ptj'):
                        restored.check_validity()
                restored['deltar_outer_sample'] = 4
            with self.assertRaises(bannermod.InvalidRunCard):
                restored.check_deltar_run('NLO', ProcCharac())
            for name, value in (('ickkw', 0), ('vector_size', 2), ('maxjetflavor', 4),
                                ('folding', [1, 1, 1]), ('mcatnlo_delta', False),
                                ('store_rwgt_info', True), ('deltar_mode', 1)):
                old = c[name]
                c[name] = value
                with self.assertRaises(bannermod.InvalidRunCard):
                    c.check_deltar()
                c[name] = old

    def test_delta_scalar_h(self):
        card = enabled_card(0)
        self.assertIs(card['delta_scalar_h'], False)
        for scalar in (False, True):
            card['delta_scalar_h'] = scalar
            card.check_validity()
            text = io.StringIO()
            card.write(text)
            restored = bannermod.RunCardNLO(text.getvalue(), consistency=False)
            self.assertIs(restored['delta_scalar_h'], scalar)
            self.assertIs(fortran_value('logical', include_lines(restored)['delta_scalar_h']), scalar)
        old = '\n'.join(line for line in text.getvalue().splitlines()
                        if '= delta_scalar_h' not in line)
        self.assertIs(bannermod.RunCardNLO(old, consistency=False)['delta_scalar_h'], False)
        for name, value in [('mcatnlo_delta', False), ('ickkw', 3),
                            ('deltar_mode', 1), ('deltar_mode', 2), ('deltar_mode', 3)]:
            with self.subTest(name=name, value=value):
                card = enabled_card(0)
                card['delta_scalar_h'] = True
                card[name] = value
                with self.assertRaisesRegex(bannermod.InvalidRunCard, 'delta_scalar_h'):
                    card.check_validity()
        card = enabled_card(0)
        card['delta_scalar_h'] = True
        card['parton_shower'] = 'HERWIG7'
        with self.assertRaisesRegex(bannermod.InvalidRunCard, 'Pythia8'):
            card.check_validity()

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
                if '= %s' % list(SETTINGS)[-1] in l][0]
        block = template[start:stop + 1]
        while stop + 1 < len(template) and \
                template[stop + 1].lstrip().startswith('!'):
            stop += 1
            block.append(template[stop])
        self.assertGreater(len(block), 50)
        # the settings come in the order of SETTINGS
        order = [re.search(r'=\s*(deltar_\w+)', l).group(1) for l in block
                 if re.match(r'\s*%\(\w+\)s\s*=', l)]
        self.assertEqual(order, list(SETTINGS))
        # every setting sits in the block, once
        for name in SETTINGS:
            self.assertEqual(sum(1 for l in block if
                                 re.search(r'=\s*%s\s*(!|$)' % name, l)),
                             1, name)
        for line in block:
            for key in BANNER_KEYS:
                self.assertNotIn(key, line)
            for key in BANNER_KEYS_ANY_CASE:
                self.assertNotIn(key, line.lower())
            # the card is a Python %-template: no stray % in the comments
            self.assertNotIn('%', re.sub(r'%\(\w+\)s', '', line), line)
            self.assertFalse(line.lstrip().startswith('#'), line)
            # an assignment names no other setting, so that a reader
            # matching a name anywhere in a line finds its own line only
            match = re.match(r'\s*%\((\w+)\)s\s*=\s*(\w+)\s*(!|$)', line)
            if match:
                self.assertEqual(match.group(1), match.group(2))
                others = [name for name in SETTINGS
                          if name != match.group(1) and name in line]
                self.assertEqual(others, [], line)
            else:
                self.assertTrue(line.lstrip().startswith('!'), line)
        # the written card (template and values) is safe as well
        output = io.StringIO()
        card = mode3_card()
        card.write(output)
        for line in output.getvalue().split('\n'):
            if 'deltar' in line or 'MC@NLO-Delta-r' in line:
                for key in BANNER_KEYS:
                    self.assertNotIn(key, line)

    def test_names_not_prefixes(self):
        """No setting name is a prefix of another, so that the
        substring and prefix matches of the readers (and of the tests
        here) never confuse two settings, e.g. deltar_run_hard and
        deltar_running."""
        names = list(SETTINGS)
        for a in names:
            for b in names:
                if a != b:
                    self.assertFalse(b.startswith(a), (a, b))
        # the Fortran declaration, common block, default and include line
        # of each stay within the fixed-form columns
        for path in (RUN_INC, SETRUN):
            for line in open(path):
                if re.search(r'\bdeltar_\w+', line):
                    self.assertLessEqual(len(line.rstrip('\n')), 72, line)
        include = io.StringIO()
        card = mode3_card()
        card.write_include_file(None, output_file=include)
        for line in include.getvalue().split('\n'):
            if 'deltar' in line:
                self.assertLessEqual(len(line.rstrip()) + 6, 72, line)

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
        card = mode3_card()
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
        self.assertEqual(lines['deltar_kernel'], '2')
        self.assertEqual(lines['deltar_sudakov_remnant'].lower(), '.false.')
        self.assertEqual(lines['deltar_run_hard'].lower(), '.true.')
        self.assertEqual(lines['deltar_screen'], '2')
        self.assertEqual(lines['deltar_project'].lower(), '.true.')
        self.assertEqual(lines['deltar_dipoles'].lower(), '.false.')
        self.assertEqual(lines['deltar_pdf'].lower(), '.false.')
        self.assertEqual(lines['deltar_ordering'], '1')
        self.assertEqual(lines['deltar_ordered'].lower(), '.false.')
        for name in ('deltar_qcut', 'deltar_ratio', 'deltar_density',
                     'deltar_pt0', 'deltar_shared', 'deltar_fsr_ptmin'):
            self.assertRegex(lines[name], r'^[0-9.]+d[+-]?[0-9]+$')
            self.assertEqual(float(lines[name].replace('d', 'e')),
                             MODE3[name])

    def test_include_defaults(self):
        """The include file of the default card gives the defaults of
        setrun.f, with the exact names."""
        include = io.StringIO()
        bannermod.RunCardNLO().write_include_file(None, output_file=include)
        lines = dict((k.strip(), v.strip()) for k, v in
                     (l.split('=', 1) for l in
                      include.getvalue().split('\n') if '=' in l))
        self.assertEqual(lines['deltar_mode'], '0')
        self.assertEqual(lines['deltar_kernel'], '1')
        self.assertEqual(lines['deltar_sudakov_remnant'].lower(), '.true.')
        self.assertEqual(lines['deltar_run_hard'].lower(), '.false.')
        self.assertEqual(lines['deltar_screen'], '1')
        self.assertRegex(lines['deltar_pt0'], r'^[0-9.]+d[+-]?[0-9]+$')
        self.assertEqual(float(lines['deltar_pt0'].replace('d', 'e')), 0.0)
        self.assertEqual(lines['deltar_project'].lower(), '.false.')
        self.assertEqual(lines['deltar_dipoles'].lower(), '.true.')
        self.assertEqual(lines['deltar_pdf'].lower(), '.true.')
        self.assertEqual(lines['deltar_ordering'], '0')
        for name in SETTINGS:
            self.assertEqual(len([l for l in include.getvalue().split('\n')
                                  if l.split('=')[0].strip() == name]), 1,
                             name)

    def test_kernel_values_read_back(self):
        """Each kernel, and each logical value of the two switches, is
        read back from a written card as the right type."""
        for kernel, remnant, run_hard in itertools.product(
                (0, 1, 2), (False, True), (False, True)):
            with self.subTest(kernel=kernel, remnant=remnant,
                              run_hard=run_hard):
                card = enabled_card(3)
                card['deltar_kernel'] = kernel
                card['deltar_sudakov_remnant'] = remnant
                card['deltar_run_hard'] = run_hard
                output = io.StringIO()
                card.write(output)
                card2 = bannermod.RunCardNLO(output.getvalue(),
                                             consistency=False)
                self.assertIs(type(card2['deltar_kernel']), int)
                self.assertEqual(card2['deltar_kernel'], kernel)
                self.assertIs(card2['deltar_sudakov_remnant'], remnant)
                self.assertIs(card2['deltar_run_hard'], run_hard)
                card2.check_validity()
        # a card value outside 0, 1, 2 is refused: keeping the previous
        # kernel would silently run another variant
        # (test_invalid_choices_refused)
        output = io.StringIO()
        enabled_card(3).write(output)
        text, count = re.subn(r'\n\s*1\s*= deltar_kernel',
                              '\n 3 = deltar_kernel', output.getvalue())
        self.assertEqual(count, 1)
        with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                    'deltar_kernel'):
            bannermod.RunCardNLO(text, consistency=False)

    def test_eq49_values_read_back(self):
        """Each value of the Eq. 49 controls is read back from a written
        card with the right type, and written to the include file as the
        Fortran literal of its declared type."""
        names = list(MODE3_EQ49)
        for values in itertools.product(*(EQ49_VALUES[n] for n in names)):
            setting = dict(zip(names, values))
            with self.subTest(**setting):
                card = enabled_card(3)
                card.update(setting)
                output = io.StringIO()
                card.write(output)
                card2 = bannermod.RunCardNLO(output.getvalue(),
                                             consistency=False)
                for name in names:
                    self.assertEqual(card2[name], setting[name], name)
                    self.assertIs(type(card2[name]),
                                  type(SETTINGS[name][1]), name)
                card2.check_validity()
                include = io.StringIO()
                card2.write_include_file(None, output_file=include)
                lines = dict((k.strip(), v.strip()) for k, v in
                             (l.split('=', 1) for l in
                              include.getvalue().split('\n') if '=' in l))
                for name in names:
                    ftype = SETTINGS[name][0]
                    value = lines[name].lower()
                    if ftype == 'logical':
                        self.assertEqual(value, '.true.' if setting[name]
                                         else '.false.', name)
                    elif ftype == 'integer':
                        self.assertEqual(value, str(setting[name]), name)
                    else:
                        self.assertRegex(value, r'^[0-9.]+d[+-]?[0-9]+$')
                        self.assertEqual(float(value.replace('d', 'e')),
                                         setting[name], name)
        # integers and Fortran-style logicals in the card are taken
        output = io.StringIO()
        enabled_card(3).write(output)
        text = output.getvalue()
        for old, new in ((r'\S+\s*= deltar_pt0\b', ' 2 = deltar_pt0'),
                         (r'\S+\s*= deltar_project\b',
                          ' .true. = deltar_project'),
                         (r'\S+\s*= deltar_pdf\b', ' F = deltar_pdf')):
            text, count = re.subn(old, new, text)
            self.assertEqual(count, 1, new)
        card = bannermod.RunCardNLO(text, consistency=False)
        self.assertIs(type(card['deltar_pt0']), float)
        self.assertEqual(card['deltar_pt0'], 2.0)
        self.assertIs(card['deltar_project'], True)
        self.assertIs(card['deltar_pdf'], False)
        card.check_validity()
        # a card value outside the allowed integers is refused, as for
        # deltar_kernel (test_invalid_choices_refused)
        for name, bad in (('deltar_screen', 3), ('deltar_screen', -1),
                          ('deltar_ordering', 3), ('deltar_ordering', -1)):
            with self.subTest(name=name, bad=bad):
                output = io.StringIO()
                enabled_card(3).write(output)
                text, count = re.subn(r'\n\s*\S+\s*= %s\b' % name,
                                      '\n %s = %s' % (bad, name),
                                      output.getvalue())
                self.assertEqual(count, 1)
                with self.assertRaisesRegex(bannermod.InvalidRunCard, name):
                    bannermod.RunCardNLO(text, consistency=False)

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

    def test_mode3_card_written_before_next_variant(self):
        """A mode 3 card without the deltar_kernel, deltar_sudakov_remnant
        and deltar_run_hard lines takes their defaults, the benchmarked
        mode 3 (anchored kernel, survival on the explicit real complement,
        hard difference at fixed scales), in the card and in the include
        file. The earlier experimental mode 3 is selected only explicitly
        (test_mode3_earlier_variant_explicit). Its other mode 3 settings
        are kept."""
        card = enabled_card(3)
        card.update(dict((name, MODE3[name]) for name in MODE3
                         if name not in MODE3_NEXT + MODE3_V6 + MODE3_V7 + MODE3_V8 + MODE3_V9 + MODE3_V10
                         + MODE3_V11 + MODE3_V12))
        output = io.StringIO()
        card.write(output)
        text = '\n'.join(l for l in output.getvalue().split('\n')
                         if not any(re.search(r'=\s*%s\b' % name, l)
                                    for name in MODE3_NEXT))
        for name in MODE3_NEXT:
            self.assertNotIn('= %s' % name, text)
        card2 = bannermod.RunCardNLO(text, consistency=False)
        for name, value in MODE3_BENCHMARK.items():
            self.assertEqual(card2[name], value, name)
            self.assertIs(type(card2[name]), type(value), name)
        for name in MODE3:
            if name not in MODE3_NEXT + MODE3_V6 + MODE3_V7 + MODE3_V8 + MODE3_V9 + MODE3_V10 \
                    + MODE3_V11 + MODE3_V12:
                self.assertEqual(card2[name], MODE3[name], name)
        self.assertEqual(card2['deltar_mode'], 3)
        card2.check_validity()
        card2.check_deltar_run('aMC@NLO', ProcCharac())
        include = io.StringIO()
        card2.write_include_file(None, output_file=include)
        lines = dict((k.strip(), v.strip()) for k, v in
                     (l.split('=', 1) for l in
                      include.getvalue().split('\n') if '=' in l))
        self.assertEqual(lines['deltar_kernel'], '1')
        self.assertEqual(lines['deltar_sudakov_remnant'].lower(), '.true.')
        self.assertEqual(lines['deltar_run_hard'].lower(), '.false.')

    def test_mode3_earlier_variant_explicit(self):
        """The earlier experimental mode 3 (deltar_kernel = 0,
        deltar_sudakov_remnant = False, deltar_run_hard = True) stays
        selectable: a fully specified card, such as the template wrote
        before the defaults changed, keeps it through reading, validation,
        rewriting and the include file. A fully specified card of the
        benchmarked mode 3 is unchanged as well, and every combination of
        the three reads back as written (test_kernel_values_read_back)."""
        self.assertEqual(dict(bannermod.RunCardNLO.DELTAR_MODE3_EARLIER),
                         MODE3_EARLIER)
        defaults = dict(bannermod.RunCardNLO.DELTAR_MODE3_SETTINGS)
        for name in MODE3_NEXT:
            self.assertEqual(defaults[name], MODE3_BENCHMARK[name], name)
            self.assertNotEqual(MODE3_EARLIER[name], MODE3_BENCHMARK[name],
                                name)
        literal = {'deltar_kernel': ('0', '1'),
                   'deltar_sudakov_remnant': ('False', 'True'),
                   'deltar_run_hard': ('True', 'False')}
        for variant, setting in (('earlier', MODE3_EARLIER),
                                 ('benchmark', MODE3_BENCHMARK)):
            output = io.StringIO()
            enabled_card(3).write(output)
            text = output.getvalue()
            for name in MODE3_NEXT:
                value = literal[name][variant == 'benchmark']
                text, count = re.subn(r'\n\s*\S+\s*= %s\b' % name,
                                      '\n %s = %s' % (value, name), text)
                self.assertEqual(count, 1, name)
            for consistency in (False, True):
                with self.subTest(variant=variant, consistency=consistency):
                    card = bannermod.RunCardNLO(text, consistency=consistency)
                    for name, value in setting.items():
                        self.assertEqual(card[name], value, name)
                        self.assertIs(type(card[name]), type(value), name)
                    card.check_validity()
                    card.check_deltar_run('aMC@NLO', ProcCharac())
                    include = io.StringIO()
                    card.write_include_file(None, output_file=include)
                    lines = dict((k.strip(), v.strip()) for k, v in
                                 (l.split('=', 1) for l in
                                  include.getvalue().split('\n') if '=' in l))
                    self.assertEqual(lines['deltar_kernel'],
                                     str(setting['deltar_kernel']))
                    for name in ('deltar_sudakov_remnant', 'deltar_run_hard'):
                        self.assertEqual(lines[name].lower(), '.true.'
                                         if setting[name] else '.false.')
                    # and writing the card again keeps the selection
                    output = io.StringIO()
                    card.write(output)
                    card2 = bannermod.RunCardNLO(output.getvalue(),
                                                 consistency=False)
                    for name in SETTINGS:
                        self.assertEqual(card2[name], card[name], name)
        # modes 1 and 2 ignore the earlier values like any other value of
        # a mode 3 setting: the card stays valid and the warning names them
        for mode in (1, 2):
            card = enabled_card(mode)
            card.update(MODE3_EARLIER)
            with self.assertLogs(bannermod.logger, level='WARNING') as logs:
                card.check_validity()
            text = '\n'.join(logs.output)
            for name in MODE3_NEXT:
                self.assertIn(name, text)

    def test_invalid_choices_refused(self):
        """An out-of-range strict choice is refused when a card is read,
        or a value is set or assigned, whatever the previous value. The
        generic handling of settings with allowed values would keep the
        previous value with a warning, i.e. silently run another
        prescription or variant: a mode 3 card with a mistyped mode as the
        vanilla reference, a mistyped kernel as the default one."""
        self.assertEqual(set(bannermod.RunCardNLO.DELTAR_STRICT_CHOICES),
                         set(STRICT))
        allowed = bannermod.RunCardNLO().allowed_value
        for name, bads in STRICT.items():
            for bad in bads:
                self.assertNotIn(bad, allowed[name], name)
        for name, bads in STRICT.items():
            for previous, bad in itertools.product(allowed[name], bads):
                with self.subTest(name=name, previous=previous, bad=bad):
                    card = enabled_card(3)
                    card[name] = previous
                    self.assertEqual(card[name], previous)
                    output = io.StringIO()
                    card.write(output)
                    text, count = re.subn(r'\n\s*\S+\s*= %s\b' % name,
                                          '\n %s = %s' % (bad, name),
                                          output.getvalue())
                    self.assertEqual(count, 1)
                    for consistency in (False, True, 'warning'):
                        with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                    name):
                            bannermod.RunCardNLO(text,
                                                 consistency=consistency)
                    with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                name):
                        card.set(name, bad, user=True)
                    with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                name):
                        card.set(name, str(bad), user=True,
                                 raiseerror=False)
                    with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                name):
                        card[name] = bad
                    self.assertEqual(card[name], previous)
                    self.assertIs(type(card[name]), int)
        # values that are not integers were already refused, and allowed
        # values written as other numerals are taken
        for name in STRICT:
            for spelling in ('1.5', 'x', 'True', '.true.'):
                with self.subTest(name=name, spelling=spelling):
                    output = io.StringIO()
                    enabled_card(3).write(output)
                    text, count = re.subn(r'\n\s*\S+\s*= %s\b' % name,
                                          '\n %s = %s' % (spelling, name),
                                          output.getvalue())
                    self.assertEqual(count, 1)
                    with self.assertRaises(InvalidCmd):
                        bannermod.RunCardNLO(text, consistency=False)
            value = max(allowed[name])
            for spelling in ('%d' % value, '%d.0' % value, '%dd0' % value):
                output = io.StringIO()
                enabled_card(3).write(output)
                text = re.sub(r'\n\s*\S+\s*= %s\b' % name,
                              '\n %s = %s' % (spelling, name),
                              output.getvalue())
                card = bannermod.RunCardNLO(text, consistency=False)
                self.assertEqual(card[name], value)
                self.assertIs(type(card[name]), int)

    def test_invalid_choices_interactive(self):
        """The set command of the card editor still only warns on such a
        value interactively, and stops a scripted run, keeping the previous
        value in both cases."""
        import madgraph.interface.common_run_interface as run_interface
        editor = run_interface.AskforEditCard

        class Fake(object):
            setR = editor.setR
            invalid_set = editor.invalid_set
            _scripted = editor._scripted
            mg7_save_gridpack = editor.mg7_save_gridpack
            run_card_param_set = editor.run_card_param_set

        class Mother(object):
            inputfile = 'commands'

        for name, bads in STRICT.items():
            for bad in bads:
                with self.subTest(name=name, bad=bad):
                    fake = Fake()
                    fake.run_card = enabled_card(3)
                    previous = fake.run_card[name]
                    with self.assertLogs(run_interface.logger,
                                         level='WARNING') as logs:
                        fake.setR(name, str(bad))
                    self.assertIn(name, '\n'.join(logs.output))
                    self.assertEqual(fake.run_card[name], previous)
                    fake.mother_interface = Mother()
                    with self.assertRaisesRegex(InvalidCmd, name):
                        fake.setR(name, str(bad))
                    self.assertEqual(fake.run_card[name], previous)
        fake = Fake()
        fake.run_card = enabled_card(3)
        fake.setR('deltar_kernel', '0')
        self.assertEqual(fake.run_card['deltar_kernel'], 0)

    def test_mode3_card_written_before_eq49(self):
        """A mode 3 card without the lines of the Eq. 49 controls takes
        their defaults (present screen, no infrared regulator, resolved
        complement, native dipole caps, running PDF ratios, beam pT and
        mass-aware Durham ordering) and keeps its other mode 3 settings,
        those of the previous variant included."""
        # such a card predates the MODE3_V4 settings as well
        missing = MODE3_EQ49 + MODE3_V4 + MODE3_V6 + MODE3_V7 + MODE3_V8 + MODE3_V9 + MODE3_V10 \
            + MODE3_V11 + MODE3_V12
        card = enabled_card(3)
        card.update(dict((name, MODE3[name]) for name in MODE3
                         if name not in missing))
        output = io.StringIO()
        card.write(output)
        text = '\n'.join(l for l in output.getvalue().split('\n')
                         if not any(re.search(r'=\s*%s\b' % name, l)
                                    for name in missing))
        for name in missing:
            self.assertNotIn('= %s' % name, text)
        card2 = bannermod.RunCardNLO(text, consistency=False)
        for name in missing:
            self.assertEqual(card2[name], SETTINGS[name][1], name)
            self.assertIs(type(card2[name]), type(SETTINGS[name][1]), name)
        for name in MODE3:
            if name not in missing:
                self.assertEqual(card2[name], MODE3[name], name)
        self.assertEqual(card2['deltar_mode'], 3)
        card2.check_validity()
        card2.check_deltar_run('aMC@NLO', ProcCharac())
        # the include file then gives the defaults of setrun.f
        include = io.StringIO()
        card2.write_include_file(None, output_file=include)
        lines = dict((k.strip(), v.strip()) for k, v in
                     (l.split('=', 1) for l in
                      include.getvalue().split('\n') if '=' in l))
        self.assertEqual(lines['deltar_screen'], '1')
        self.assertEqual(float(lines['deltar_pt0'].replace('d', 'e')), 0.0)
        self.assertEqual(lines['deltar_project'].lower(), '.false.')
        self.assertEqual(lines['deltar_dipoles'].lower(), '.true.')
        self.assertEqual(lines['deltar_pdf'].lower(), '.true.')
        self.assertEqual(lines['deltar_ordering'], '0')
        # and a mode 2 card of that time stays silent about mode 3
        card = enabled_card(2)
        card['deltar_strength'] = 0.5
        output = io.StringIO()
        card.write(output)
        text = '\n'.join(l for l in output.getvalue().split('\n')
                         if not any(re.search(r'=\s*%s\b' % name, l)
                                    for name in missing))
        card2 = bannermod.RunCardNLO(text, consistency=False)
        with self.assertNoLogs(bannermod.logger, level='WARNING') \
                if hasattr(self, 'assertNoLogs') else _no_op():
            card2.check_validity()

    def test_eq49_any_combination(self):
        """The Eq. 49 controls are not constrained against each other
        nor against the earlier mode 3 settings: deltar_project is
        accepted without a regulator and deltar_pdf without a running
        coupling, where they have no effect."""
        for screen, pt0, project, dipoles, pdf, ordering, running, \
                kernel in itertools.product(
                    EQ49_VALUES['deltar_screen'], (0.0, 0.5, 3.0),
                    (False, True), (False, True), (False, True),
                    EQ49_VALUES['deltar_ordering'], (False, True),
                    (0, 1, 2)):
            card = enabled_card(3)
            card['deltar_screen'] = screen
            card['deltar_pt0'] = pt0
            card['deltar_project'] = project
            card['deltar_dipoles'] = dipoles
            card['deltar_pdf'] = pdf
            card['deltar_ordering'] = ordering
            card['deltar_running'] = running
            card['deltar_kernel'] = kernel
            with self.subTest(screen=screen, pt0=pt0, project=project,
                              dipoles=dipoles, pdf=pdf, ordering=ordering,
                              running=running, kernel=kernel):
                card.check_validity()
                card.check_deltar_run('aMC@NLO', ProcCharac())
                card.check_deltar_run('noshower')

    def test_mode3_any_combination(self):
        """The mode 3 settings are not constrained against each other:
        every kernel with every switch, coupling choice and ratio."""
        for kernel, remnant, run_hard, running, ratio, density in \
                itertools.product((0, 1, 2), (False, True), (False, True),
                                  (False, True), (1.0, 1.5, 10.0),
                                  (1.0, 3.0)):
            card = enabled_card(3)
            card['deltar_kernel'] = kernel
            card['deltar_sudakov_remnant'] = remnant
            card['deltar_run_hard'] = run_hard
            card['deltar_running'] = running
            card['deltar_ratio'] = ratio
            card['deltar_density'] = density
            card['deltar_qcut'] = 5.0
            with self.subTest(kernel=kernel, remnant=remnant,
                              run_hard=run_hard, running=running,
                              ratio=ratio, density=density):
                card.check_validity()
                card.check_deltar_run('aMC@NLO', ProcCharac())
                card.check_deltar_run('noshower')

    def test_mode3_next_keeps_existing_controls(self):
        """The new settings change none of the requirements of mode 3:
        forward-trial settings, born_spreading, run mode and process are
        refused as before, whatever the kernel and switches."""
        for kernel, remnant, run_hard in itertools.product(
                (0, 1, 2), (False, True), (False, True)):
            def card3():
                card = enabled_card(3)
                card['deltar_kernel'] = kernel
                card['deltar_sudakov_remnant'] = remnant
                card['deltar_run_hard'] = run_hard
                return card
            with self.subTest(kernel=kernel, remnant=remnant,
                              run_hard=run_hard):
                card = card3()
                card['deltar_strength'] = 0.5
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            r'deltar_mode = 3.*'
                                            r'deltar_strength'):
                    card.check_validity()
                card = card3()
                card['born_spreading'] = True
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            'born_spreading'):
                    card.check_validity()
                card = card3()
                dict.__setitem__(card, 'ickkw', 3)
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            'ickkw'):
                    card.check_validity()
                card = card3()
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            'NLO\\+PS'):
                    card.check_deltar_run('NLO', ProcCharac())
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            'pure NLO QCD'):
                    card.check_deltar_run(
                        'aMC@NLO', ProcCharac(perturbation_order=['QED']))
                # deltar_ratio keeps its domain with every kernel
                card = card3()
                dict.__setitem__(card, 'deltar_ratio', 0.5)
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            'deltar_ratio'):
                    card.check_validity()

    def test_eq49_keeps_existing_controls(self):
        """The Eq. 49 controls change none of the requirements of mode
        3 either, whatever their values."""
        for screen, pt0, project, dipoles, pdf, ordering in \
                itertools.product((0, 2), (0.0, 3.0), (False, True),
                                  (False, True), (False, True), (0, 1)):
            setting = dict(deltar_screen=screen, deltar_pt0=pt0,
                           deltar_project=project, deltar_dipoles=dipoles,
                           deltar_pdf=pdf, deltar_ordering=ordering)

            def card3():
                card = enabled_card(3)
                card.update(setting)
                return card
            with self.subTest(**setting):
                card = card3()
                card['deltar_trials'] = 3
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            r'deltar_mode = 3.*'
                                            r'deltar_trials'):
                    card.check_validity()
                card = card3()
                card['born_spreading'] = True
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            'born_spreading'):
                    card.check_validity()
                card = card3()
                card['mcatnlo_delta'] = False
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            'mcatnlo_delta'):
                    card.check_validity()
                card = card3()
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            'NLO\\+PS'):
                    card.check_deltar_run('NLO', ProcCharac())
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            'pure NLO QCD'):
                    card.check_deltar_run(
                        'aMC@NLO', ProcCharac(perturbation_order=['QED']))
                for name, bad in (('deltar_qcut', 0.0),
                                  ('deltar_kernel', 3)):
                    card = card3()
                    dict.__setitem__(card, name, bad)
                    with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                name):
                        card.check_validity()

    def test_legacy_modes_ignore_next_settings(self):
        """Modes 0, 1 and 2 are unchanged by the new settings (those of
        the previous variant, the Eq. 49 controls and MODE3_V4): the
        default card stays vanilla, modes 1 and 2 accept any valid value
        and name each changed one in their warning, and an invalid value
        is refused in every mode like the other mode 3 settings."""
        logger = bannermod.logger
        for name in MODE3_NEXT + MODE3_EQ49 + MODE3_V4 + MODE3_V6 + MODE3_V7 + MODE3_V8 + MODE3_V9 + MODE3_V10 + MODE3_V12:
            for mode in (1, 2):
                with self.subTest(name=name, mode=mode):
                    card = enabled_card(mode)
                    card[name] = MODE3[name]
                    with self.assertLogs(logger, level='WARNING') as logs:
                        card.check_validity()
                    text = '\n'.join(logs.output)
                    self.assertIn(name, text)
                    for other in MODE3:
                        if other != name:
                            self.assertNotIn(other, text)
            card = enabled_card(0)
            card[name] = MODE3[name]
            card.check_validity()
            for mode in ('NLO', 'LO', 'aMC@NLO'):
                card.check_deltar_run(mode, ProcCharac(
                    perturbation_order=['QED']))
        # a mode 2 card with the forward settings and its defaults for
        # mode 3 warns of nothing
        card = enabled_card(2)
        card['deltar_strength'] = 0.5
        card['deltar_trials'] = 3
        with self.assertNoLogs(logger, level='WARNING') \
                if hasattr(self, 'assertNoLogs') else _no_op():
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
                          ('deltar_running', 1), ('deltar_running', 'T'),
                          ('deltar_kernel', 3), ('deltar_kernel', -1),
                          ('deltar_kernel', 1.5), ('deltar_kernel', 1.0),
                          ('deltar_kernel', True), ('deltar_kernel', '1'),
                          ('deltar_sudakov_remnant', 1),
                          ('deltar_sudakov_remnant', 'T'),
                          ('deltar_sudakov_remnant', None),
                          ('deltar_run_hard', 0), ('deltar_run_hard', 'F'),
                          ('deltar_run_hard', None),
                          ('deltar_screen', 3), ('deltar_screen', -1),
                          ('deltar_screen', 1.0), ('deltar_screen', 0.5),
                          ('deltar_screen', True), ('deltar_screen', False),
                          ('deltar_screen', '1'), ('deltar_screen', None),
                          ('deltar_pt0', -0.1), ('deltar_pt0', -1e-12),
                          ('deltar_pt0', float('inf')),
                          ('deltar_pt0', float('-inf')),
                          ('deltar_pt0', float('nan')),
                          ('deltar_pt0', True), ('deltar_pt0', None),
                          ('deltar_pt0', 'x'),
                          ('deltar_project', 1), ('deltar_project', 'T'),
                          ('deltar_project', None),
                          ('deltar_dipoles', 0), ('deltar_dipoles', 'F'),
                          ('deltar_dipoles', None),
                          ('deltar_pdf', 1), ('deltar_pdf', 'T'),
                          ('deltar_pdf', None),
                          ('deltar_ordering', 3), ('deltar_ordering', -1),
                          ('deltar_ordering', 1.0), ('deltar_ordering', 0.0),
                          ('deltar_ordering', True),
                          ('deltar_ordering', False),
                          ('deltar_ordering', '0'),
                          ('deltar_ordering', None),
                          ('deltar_shared', -0.1), ('deltar_shared', -1e-12),
                          ('deltar_shared', float('inf')),
                          ('deltar_shared', float('-inf')),
                          ('deltar_shared', float('nan')),
                          ('deltar_shared', True), ('deltar_shared', None),
                          ('deltar_shared', 'x'),
                          ('deltar_ordered', 1), ('deltar_ordered', 'T'),
                          ('deltar_ordered', None),
                          ('deltar_isr_cover', 1), ('deltar_isr_cover', 'T'),
                          ('deltar_isr_cover', None),
                          ('deltar_isr_restore', 1), ('deltar_isr_restore', 'T'),
                          ('deltar_born_scales', 1), ('deltar_born_scales', 'F'),
                          ('deltar_evolution', True), ('deltar_evolution', 2.0),
                          ('deltar_evolution', '1'), ('deltar_evolution', None),
                          ('deltar_shower_pdf', True), ('deltar_shower_pdf', 2.0),
                          ('deltar_shower_pdf', '1'), ('deltar_shower_pdf', None),
                          ('deltar_isr_shape', 3), ('deltar_isr_shape', -1),
                          ('deltar_isr_shape', True), ('deltar_isr_shape', False),
                          ('deltar_isr_shape', 1.0), ('deltar_isr_shape', '1'),
                          ('deltar_isr_shape', None),
                          ('deltar_hf_guard', 0), ('deltar_hf_guard', 'T'),
                          ('deltar_lattice', 1), ('deltar_lattice', 0),
                          ('deltar_lattice', 'T'), ('deltar_lattice', None),
                          ('deltar_isr_control', 4), ('deltar_isr_control', -1),
                          ('deltar_isr_control', True), ('deltar_isr_control', False),
                          ('deltar_isr_control', 1.0), ('deltar_isr_control', '1'),
                          ('deltar_isr_control', None),
                          ('deltar_fsr_ptmin', -0.1),
                          ('deltar_fsr_ptmin', -1e-12),
                          ('deltar_fsr_ptmin', float('inf')),
                          ('deltar_fsr_ptmin', float('-inf')),
                          ('deltar_fsr_ptmin', float('nan')),
                          ('deltar_fsr_ptmin', True),
                          ('deltar_fsr_ptmin', None),
                          ('deltar_fsr_ptmin', 'x')):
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
        # and those of the Eq. 49 controls
        for mode in (0, 1, 2, 3):
            for pt0 in (0.0, 1e-9, 1.0, 1e3):
                for screen in EQ49_VALUES['deltar_screen']:
                    for ordering in EQ49_VALUES['deltar_ordering']:
                        with self.subTest(mode=mode, pt0=pt0, screen=screen,
                                          ordering=ordering):
                            card = enabled_card(mode)
                            card['deltar_pt0'] = pt0
                            card['deltar_screen'] = screen
                            card['deltar_ordering'] = ordering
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
        # In mode 3 the ordered debit fails the first dependency check.
        card = enabled_card(3)
        card.update(MODE3)
        with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                    'deltar_ordered.*deltar_sudakov_remnant'):
            card.check_validity()
        mode3_card().check_validity()
        mode3_card(deltar_ordered=True,
                   deltar_sudakov_remnant=True).check_validity()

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


    def test_resolved_isr_card(self):
        """The new floor is opt-in and older cards keep the fixed cutoff."""
        key = 'deltar_isr_cover'
        card = enabled_card(3)
        self.assertIs(card[key], False)
        card[key] = True
        output = io.StringIO()
        card.write(output)
        current = output.getvalue()
        old = '\n'.join(line for line in current.splitlines() if '= ' + key not in line)
        for source, expected in ((current, True), (old, False)):
            parsed = bannermod.RunCardNLO(source, consistency=False)
            parsed.check_validity()
            self.assertIs(parsed[key], expected)
            self.assertIs(fortran_value("logical", include_lines(parsed)[key]), expected)

    def test_shower_inputs(self):
        for choice in range(4):
            for order in (0, 1, 2):
                for running in (False, True):
                    for pdf in (False, True):
                        card = enabled_card(3)
                        card.update(deltar_evolution=choice, deltar_ordering=order,
                                    deltar_pdf=pdf, deltar_running=running,
                                    deltar_pt0=2.)
                        if choice and (not order or not running or (choice & 2 and not pdf)):
                            with self.assertRaisesRegex(bannermod.InvalidRunCard, 'deltar_evolution'):
                                card.check_validity()
                        else:
                            card.check_validity()
                            self.assertEqual(int(include_lines(card)['deltar_evolution']), choice)
            out = io.StringIO()
            card.write(out)
            before = '\n'.join(l for l in out.getvalue().splitlines()
                               if '= deltar_evolution' not in l)
            for raw, expected in ((before, 0), (out.getvalue(), choice)):
                parsed = bannermod.RunCardNLO(raw, consistency=False)
                parsed.check_validity()
                self.assertEqual(parsed['deltar_evolution'], expected)
            if choice:
                card['lpp2'] = -1
                with self.assertRaisesRegex(bannermod.InvalidRunCard, 'proton beams'):
                    card.check_validity()

    def test_shower_pdf(self):
        """The density ratio of the shower in the first emission needs the
        shower PDFs, a hard part without the running factor and an unmerged
        sample. A card without the line keeps the evolved hard ratio."""
        key = 'deltar_shower_pdf'
        self.assertEqual(enabled_card(3).allowed_value[key], [0, 1, 2])
        valid = dict(deltar_evolution=3, deltar_ordering=2, deltar_running=True,
                     deltar_pdf=True, deltar_run_hard=False, deltar_pt0=2.)
        for choice in (0, 1, 2):
            card = enabled_card(3)
            card.update(valid, **{key: choice})
            for evolution in (3, 2):
                card['deltar_evolution'] = evolution
                card.check_validity()
                card.check_deltar_run('aMC@NLO', ProcCharac())
            output = io.StringIO()
            card.write(output)
            current = output.getvalue()
            old = '\n'.join(l for l in current.splitlines() if '= ' + key not in l)
            for source, expected in ((current, choice), (old, 0)):
                parsed = bannermod.RunCardNLO(source, consistency=False)
                parsed.check_validity()
                self.assertIs(type(parsed[key]), int)
                self.assertEqual(parsed[key], expected)
                self.assertEqual(include_lines(parsed)[key], str(expected))
            for name, value in (('deltar_evolution', 0), ('deltar_evolution', 1),
                                ('deltar_run_hard', True), ('ickkw', 3),
                                ('fxfx_delta', True)):
                with self.subTest(choice=choice, name=name, value=value):
                    wrong = enabled_card(3)
                    wrong.update(valid, **{key: choice, name: value})
                    if choice:
                        with self.assertRaises(bannermod.InvalidRunCard):
                            wrong.check_validity()
                    if choice and name.startswith('deltar'):
                        with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                    key + '.*' + name):
                            wrong.check_validity()

    def test_isr_shape_needs_restoration(self):
        """Only mode 3 requires a restored weight for either profile."""
        key = 'deltar_isr_shape'
        self.assertEqual(enabled_card(3).allowed_value[key], [0, 1, 2])
        for shape in (1, 2):
            card = enabled_card(3)
            card[key] = shape
            message = r'deltar_isr_shape.*deltar_isr_restore'
            with self.assertRaisesRegex(bannermod.InvalidRunCard, message):
                card.check_validity()
            with self.assertRaisesRegex(bannermod.InvalidRunCard, message):
                card.check_deltar_run('aMC@NLO', ProcCharac())
        # The profile is inactive when the floor reaches the regulator.
        # The card must still accept it, with or without ordered debit.
        for shape, floor, order, ordered in itertools.product(
                (0, 1, 2), (1., 2., 3.), (0, 1, 2), (False, True)):
            with self.subTest(shape=shape, floor=floor, order=order, ordered=ordered):
                card = enabled_card(3)
                card.update(deltar_isr_shape=shape, deltar_isr_restore=True,
                            deltar_qcut=floor, deltar_pt0=2., deltar_running=False,
                            deltar_ordering=order, deltar_ordered=ordered)
                card.check_validity()
                card.check_deltar_run('aMC@NLO', ProcCharac())
                self.assertEqual(include_lines(card)[key], str(shape))

    def test_isr_shape_round_trip(self):
        """Cards written before the shape selector keep the restored weight."""
        key = 'deltar_isr_shape'
        for shape in (0, 1, 2):
            card = enabled_card(3)
            card.update(deltar_isr_shape=shape, deltar_isr_restore=True,
                        deltar_pt0=2., deltar_ordering=2, deltar_evolution=3)
            output = io.StringIO()
            card.write(output)
            current = output.getvalue()
            old = '\n'.join(line for line in current.splitlines()
                            if '= ' + key not in line)
            for source, expected in ((current, shape), (old, 0)):
                parsed = bannermod.RunCardNLO(source, consistency=False)
                parsed.check_validity()
                self.assertIs(type(parsed[key]), int)
                self.assertEqual(parsed[key], expected)
                self.assertEqual(include_lines(parsed)[key], str(expected))
                self.assertIs(parsed['deltar_isr_restore'], True)
                self.assertEqual(parsed['deltar_evolution'], 3)

    def test_resolution_and_scale_controls(self):
        card = enabled_card(3)
        card['deltar_pt0'] = 2.
        for name in MODE3_V6:
            self.assertIs(card[name], False)
            card[name] = True
        card.check_validity()
        output = io.StringIO()
        card.write(output)
        old = '\n'.join(line for line in output.getvalue().splitlines()
                        if not any('= ' + name in line for name in MODE3_V6))
        for source, expected in ((output.getvalue(), True), (old, False)):
            parsed = bannermod.RunCardNLO(source, consistency=False)
            parsed.check_validity()
            lines = include_lines(parsed)
            for name in MODE3_V6:
                self.assertIs(parsed[name], expected)
                self.assertIs(fortran_value('logical', lines[name]), expected)
        for mode in range(4):
            for pt0 in (0., 2.):
                for project in (True, False):
                    for survive in (True, False):
                        card = enabled_card(mode)
                        card.update(deltar_pt0=pt0, deltar_project=project,
                                    deltar_sudakov_remnant=survive, deltar_isr_restore=True)
                        if mode == 3 and (not pt0 or project or not survive):
                            with self.assertRaisesRegex(bannermod.InvalidRunCard, 'deltar_isr_restore'):
                                card.check_validity()
                        else:
                            card.check_validity()

    def test_lattice_default_off(self):
        """deltar_lattice is off in the card, the include file and setrun.f,
        and a card written before it reads as off (the Cartesian folds)."""
        self.assertIn(('deltar_lattice', False),
                      bannermod.RunCardNLO.DELTAR_MODE3_SETTINGS)
        for mode in (0, 1, 2, 3):
            card = enabled_card(mode)
            self.assertIs(card['deltar_lattice'], False)
            self.assertEqual(include_lines(card)['deltar_lattice'].lower(), '.false.')
            card.check_validity()
        card = enabled_card(3)
        card.update(deltar_lattice=True, folding=LATTICE_FOLDING)
        output = io.StringIO()
        card.write(output)
        current = output.getvalue()
        old = '\n'.join(l for l in current.splitlines() if '= deltar_lattice' not in l)
        self.assertNotEqual(old, current)
        for source, expected in ((current, True), (old, False)):
            for consistency in (False, True):
                parsed = bannermod.RunCardNLO(source, consistency=consistency)
                self.assertIs(parsed['deltar_lattice'], expected)
                self.assertEqual(parsed['folding'], LATTICE_FOLDING)
                self.assertIs(fortran_value('logical', include_lines(parsed)['deltar_lattice']),
                              expected)
                parsed.check_validity()
                parsed.check_deltar_run('aMC@NLO', ProcCharac())

    def test_lattice_rule_roundtrip(self):
        self.assertEqual(bannermod.RunCardNLO.DELTAR_LATTICE_FOLDS, LATTICE_RULES)
        for folds in LATTICE_RULES:
            with self.subTest(folds=folds):
                card = mode3_card(deltar_lattice=True, folding=folds)
                card.check_validity()
                card.check_deltar_run('aMC@NLO', ProcCharac())
                text = io.StringIO()
                card.write(text)
                again = bannermod.RunCardNLO(text.getvalue(), consistency=False)
                again.check_validity()
                self.assertTrue(again['deltar_lattice'])
                self.assertEqual(again['folding'], folds)

    def test_lattice_needs_its_folding(self):
        """In mode 3, deltar_lattice needs a supported rule. Any other
        folding is refused by check_validity and at run time, naming both.
        The lattice keeps every other requirement of mode 3, and modes 0, 1
        and 2 ignore it (1 and 2 with a warning naming it)."""
        message = r'deltar_mode = 3.*deltar_lattice.*folding'
        for folding in OTHER_FOLDINGS:
            with self.subTest(folding=folding):
                card = enabled_card(3)
                card.update(deltar_lattice=True, folding=folding)
                with self.assertRaisesRegex(bannermod.InvalidRunCard, message):
                    card.check_validity()
                with self.assertRaisesRegex(bannermod.InvalidRunCard, 'folding'):
                    card.check_deltar_run('aMC@NLO', ProcCharac())
                card['deltar_lattice'] = False
                if folding == [8, 8, 8]:
                    for check in (card.check_validity, lambda: card.check_deltar_run('noshower')):
                        with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                    r'folding = 8 8 8.*radiation lists'):
                            check()
                else:
                    card.check_validity()
                for mode in (0, 1, 2):
                    card = enabled_card(mode)
                    card.update(deltar_lattice=True, folding=folding)
                    if mode == 0:
                        card.check_validity()
                        continue
                    with self.assertLogs(bannermod.logger, level='WARNING') as logs:
                        card.check_validity()
                    self.assertIn('deltar_lattice', '\n'.join(logs.output))
        card = mode3_card(deltar_lattice=True, folding=LATTICE_FOLDING)
        card.check_validity()
        card.check_deltar_run('aMC@NLO', ProcCharac())
        card.check_deltar_run('noshower')
        self.assertEqual(include_lines(card)['deltar_lattice'].lower(), '.true.')
        for name, bad, message in (('born_spreading', True, 'born_spreading'),
                                   ('deltar_trials', 3, 'deltar_trials'),
                                   ('mcatnlo_delta', False, 'mcatnlo_delta')):
            with self.subTest(name=name):
                card = mode3_card(deltar_lattice=True, folding=LATTICE_FOLDING)
                dict.__setitem__(card, name, bad)
                with self.assertRaisesRegex(bannermod.InvalidRunCard, message):
                    card.check_validity()
        with self.assertRaisesRegex(bannermod.InvalidRunCard, 'NLO\\+PS'):
            mode3_card(deltar_lattice=True, folding=LATTICE_FOLDING).check_deltar_run(
                'NLO', ProcCharac())

    def test_label_average_default_off(self):
        """deltar_label_average is off in the card, the include file and
        setrun.f, and a card written before it reads as off (the drawn
        assignment of the pooled sites)."""
        self.assertIn(('deltar_label_average', False),
                      bannermod.RunCardNLO.DELTAR_MODE3_SETTINGS)
        with open(SETRUN) as f:
            self.assertIn('deltar_label_average=.false.', f.read())
        for mode in (0, 1, 2, 3):
            card = enabled_card(mode)
            self.assertIs(card['deltar_label_average'], False)
            self.assertEqual(include_lines(card)['deltar_label_average'].lower(), '.false.')
            card.check_validity()
        card = enabled_card(3)
        card.update(LABEL_AVERAGE_ODD)
        output = io.StringIO()
        card.write(output)
        current = output.getvalue()
        old = '\n'.join(l for l in current.splitlines()
                        if '= deltar_label_average' not in l)
        self.assertNotEqual(old, current)
        for source, expected in ((current, True), (old, False)):
            for consistency in (False, True):
                parsed = bannermod.RunCardNLO(source, consistency=consistency)
                self.assertIs(parsed['deltar_label_average'], expected)
                self.assertIs(parsed['deltar_lattice'], True)
                self.assertIs(fortran_value(
                    'logical', include_lines(parsed)['deltar_label_average']), expected)
                parsed.check_validity()
                parsed.check_deltar_run('aMC@NLO', ProcCharac())

    def test_label_average_needs(self):
        """In mode 3, deltar_label_average = True needs deltar_screen = 1,
        deltar_sudakov_remnant = True and deltar_ordered = False, each
        refused by check_validity and at run time naming both settings.
        It accepts any folding (the lattice included), any sharing and
        deltar_isr_restore True or False. Modes 0, 1 and 2 ignore it and
        its requirements (1 and 2 with a warning naming it)."""
        message = r'deltar_mode = 3.*deltar_label_average.*%s'
        for screen, remnant, ordered in itertools.product((0, 1, 2), (False, True),
                                                          (False, True)):
            setting = dict(deltar_label_average=True, deltar_screen=screen,
                           deltar_sudakov_remnant=remnant, deltar_ordered=ordered)
            with self.subTest(**setting):
                card = enabled_card(3)
                card.update(setting)
                if ordered and not remnant:
                    # the ordered debit's own requirement comes first
                    with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                'deltar_ordered.*deltar_sudakov_remnant'):
                        card.check_validity()
                elif screen != 1 or ordered:
                    needed = 'deltar_screen' if screen != 1 else 'deltar_ordered'
                    with self.assertRaisesRegex(bannermod.InvalidRunCard, message % needed):
                        card.check_validity()
                    with self.assertRaisesRegex(bannermod.InvalidRunCard, needed):
                        card.check_deltar_run('aMC@NLO', ProcCharac())
                elif not remnant:
                    with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                message % 'deltar_sudakov_remnant'):
                        card.check_validity()
                else:
                    card.check_validity()
                    card.check_deltar_run('aMC@NLO', ProcCharac())
                    card.check_deltar_run('noshower')
                # switching it off is always enough
                card = enabled_card(3)
                card.update(setting, deltar_label_average=False)
                if not (ordered and not remnant):
                    card.check_validity()
                for mode in (0, 1, 2):
                    card = enabled_card(mode)
                    card.update(setting)
                    if mode == 0:
                        card.check_validity()
                        continue
                    with self.assertLogs(bannermod.logger, level='WARNING') as logs:
                        card.check_validity()
                    self.assertIn('deltar_label_average', '\n'.join(logs.output))
        # any folding (with or without the lattice), sharing and restoration
        for folding, lattice, shared, restore in itertools.product(
                LATTICE_RULES + OTHER_FOLDINGS, (False, True), (0.0, 0.75),
                (False, True)):
            if folding == [8, 8, 8] or (lattice and folding not in LATTICE_RULES):
                continue
            setting = dict(deltar_label_average=True, folding=folding,
                           deltar_lattice=lattice, deltar_shared=shared,
                           deltar_isr_restore=restore, deltar_pt0=3.5 if restore else 0.0,
                           deltar_isr_shape=2 if restore else 0)
            with self.subTest(**setting):
                card = enabled_card(3)
                card.update(setting)
                card.check_validity()
                card.check_deltar_run('aMC@NLO', ProcCharac())
                self.assertEqual(include_lines(card)['deltar_label_average'].lower(),
                                 '.true.')
        # the other requirements of mode 3 still apply
        for name, bad, message in (('born_spreading', True, 'born_spreading'),
                                   ('deltar_trials', 3, 'deltar_trials'),
                                   ('mcatnlo_delta', False, 'mcatnlo_delta')):
            with self.subTest(name=name):
                card = enabled_card(3)
                card.update(LABEL_AVERAGE_ODD)
                dict.__setitem__(card, name, bad)
                with self.assertRaisesRegex(bannermod.InvalidRunCard, message):
                    card.check_validity()

    def test_label_average_non_default_combination_round_trip(self):
        """A mode 3 card with the label average and every compatible
        setting away from its default (the lattice, sharing, ISR
        restoration with a shape, evolution) keeps everything through
        writing, reading, the include file and writing again."""
        card = enabled_card(3)
        card.update(LABEL_AVERAGE_ODD)
        for name in SETTINGS:
            if name not in ('deltar_mode', 'deltar_screen', 'deltar_sudakov_remnant',
                            'deltar_ordered', 'deltar_project', 'deltar_running',
                            'deltar_pdf', 'deltar_isr_control', 'deltar_outer_ptj',
                            'deltar_outer_sample', 'deltar_shower_pdf') and name not in FORWARD:
                self.assertNotEqual(card[name], SETTINGS[name][1], name)
        card.check_validity()
        card.check_deltar_run('aMC@NLO', ProcCharac())
        output = io.StringIO()
        card.write(output)
        for consistency in (False, True):
            card2 = bannermod.RunCardNLO(output.getvalue(), consistency=consistency)
            for name in SETTINGS:
                self.assertEqual(card2[name], card[name], name)
                self.assertIs(type(card2[name]), type(SETTINGS[name][1]), name)
            self.assertEqual(card2['folding'], LATTICE_FOLDING)
            card2.check_validity()
            card2.check_deltar_run('aMC@NLO', ProcCharac())
            lines = include_lines(card2)
            for name, (ftype, _) in SETTINGS.items():
                self.assertEqual(fortran_value(ftype, lines[name]), card[name], name)
            again = io.StringIO()
            card2.write(again)
            deltar = lambda text: [l for l in text.splitlines() if '= deltar_' in l]
            self.assertEqual(deltar(again.getvalue()), deltar(output.getvalue()))
            self.assertEqual(len(deltar(output.getvalue())),
                             len(SETTINGS) + len(card.DELTAR_BUFFERS))

    def test_isr_control_default_off(self):
        """deltar_isr_control is 0 in the card, the include file and
        setrun.f, in every mode, a card written before it reads as 0, and
        the template documents it as a mode 3 variance control."""
        self.assertIn(('deltar_isr_control', 0),
                      bannermod.RunCardNLO.DELTAR_MODE3_SETTINGS)
        self.assertEqual(bannermod.RunCardNLO.DELTAR_ISR_CONTROLS, ISR_CONTROLS)
        self.assertIn('deltar_isr_control', bannermod.RunCardNLO.DELTAR_STRICT_CHOICES)
        with open(SETRUN) as f:
            self.assertEqual(len(re.findall(r'(?m)^\s+deltar_isr_control=0\s*$', f.read())), 1)
        with open(RUN_CARD) as f:
            template = f.read()
        self.assertIn('%(deltar_isr_control)s = deltar_isr_control ! mode 3 only', template)
        control_help = template.split('%(deltar_isr_control)s', 1)[1].split('#***', 1)[0]
        for phrase in ('unchanged mean', '1 angular', '2 recoil', '3 both',
                       'The IR profile stays fixed'):
            self.assertIn(phrase, ' '.join(control_help.split()))
        for mode in (0, 1, 2, 3):
            card = enabled_card(mode)
            self.assertEqual(card['deltar_isr_control'], 0)
            self.assertIs(type(card['deltar_isr_control']), int)
            self.assertEqual(include_lines(card)['deltar_isr_control'], '0')
            card.check_validity()
        for control in ISR_CONTROLS[1:]:
            card = enabled_card(3)
            card.update(ISR_CONTROL_SETUP, deltar_isr_control=control)
            output = io.StringIO()
            card.write(output)
            current = output.getvalue()
            old = '\n'.join(l for l in current.splitlines()
                            if '= deltar_isr_control' not in l)
            self.assertNotEqual(old, current)
            for source, expected in ((current, control), (old, 0)):
                for consistency in (False, True):
                    parsed = bannermod.RunCardNLO(source, consistency=consistency)
                    self.assertEqual(parsed['deltar_isr_control'], expected)
                    self.assertEqual(include_lines(parsed)['deltar_isr_control'],
                                     str(expected))
                    for name, value in ISR_CONTROL_SETUP.items():
                        self.assertEqual(parsed[name], value, name)
                    parsed.check_validity()
                    parsed.check_deltar_run('aMC@NLO', ProcCharac())

    def test_isr_control_needs(self):
        """Every ISR control with every combination of its requirements
        (deltar_kernel = 2, deltar_shared = 0, deltar_isr_cover = True,
        deltar_isr_shape = 2) and of deltar_isr_restore: in mode 3 a nonzero
        control needs all four, refused by check_validity and at run time
        naming the first missing one, and deltar_isr_shape = 2 still needs
        the restoration (its own rule, checked first). The control off
        accepts any of them. Modes 0, 1 and 2 ignore the control and its
        requirements (1 and 2 with a warning naming it)."""
        message = r'deltar_mode = 3.*deltar_isr_control = %d needs %s'
        names = [name for name, _ in ISR_CONTROL_NEEDS]
        for control, kernel, shared, cover, shape, restore in itertools.product(
                ISR_CONTROLS, (0, 1, 2), (0.0, 0.75), (False, True), (0, 1, 2),
                (False, True)):
            setting = dict(ISR_CONTROL_SETUP, deltar_isr_control=control,
                           deltar_kernel=kernel, deltar_shared=shared,
                           deltar_isr_cover=cover, deltar_isr_shape=shape,
                           deltar_isr_restore=restore)
            broken = [name for name, value in ISR_CONTROL_NEEDS
                      if setting[name] not in value]
            with self.subTest(**setting):
                card = enabled_card(3)
                card.update(setting)
                if shape and not restore:
                    with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                'deltar_isr_shape.*deltar_isr_restore'):
                        card.check_validity()
                elif control and broken:
                    with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                message % (control, broken[0])):
                        card.check_validity()
                    with self.assertRaisesRegex(bannermod.InvalidRunCard, broken[0]):
                        card.check_deltar_run('aMC@NLO', ProcCharac())
                    # meeting the requirements (with the restoration that
                    # deltar_isr_shape = 2 needs), or switching it off, is enough
                    for fix in (dict(((n, v[0]) for n, v in ISR_CONTROL_NEEDS),
                                     deltar_isr_restore=True),
                                {'deltar_isr_control': 0}):
                        card = enabled_card(3)
                        card.update(setting, **fix)
                        card.check_validity()
                else:
                    self.assertTrue(control == 0 or not broken)
                    card.check_validity()
                    card.check_deltar_run('aMC@NLO', ProcCharac())
                    card.check_deltar_run('noshower')
                    self.assertEqual(include_lines(card)['deltar_isr_control'], str(control))
                for mode in (0, 1, 2):
                    card = enabled_card(mode)
                    card.update(setting)
                    if mode == 0:
                        card.check_validity()
                        continue
                    with self.assertLogs(bannermod.logger, level='WARNING') as logs:
                        card.check_validity()
                    if control:
                        self.assertIn('deltar_isr_control', '\n'.join(logs.output))
        self.assertEqual(names, ['deltar_kernel', 'deltar_shared', 'deltar_isr_cover',
                                 'deltar_isr_shape'])
        # the other requirements of mode 3 still apply with the control on
        for name, bad, text in (('born_spreading', True, 'born_spreading'),
                                ('deltar_trials', 3, 'deltar_trials'),
                                ('deltar_pt0', 0.0, 'deltar_isr_restore'),
                                ('deltar_project', True, 'deltar_isr_restore'),
                                ('deltar_sudakov_remnant', False,
                                 'deltar_label_average|deltar_isr_restore')):
            with self.subTest(name=name):
                card = enabled_card(3)
                card.update(ISR_CONTROL_SETUP, deltar_isr_control=3,
                            deltar_label_average=True)
                dict.__setitem__(card, name, bad)
                with self.assertRaisesRegex(bannermod.InvalidRunCard, text):
                    card.check_validity()

    def test_isr_control_with_label_average_and_lattice_round_trip(self):
        """Each ISR control with and without the label average, on the 4 4 2
        folding with and without the lattice, survives writing, reading
        (with and without consistency), the include file and writing again,
        keeping every other setting."""
        for control, average, lattice in itertools.product(
                ISR_CONTROLS, (False, True), (False, True)):
            setting = dict(ISR_CONTROL_SETUP, deltar_isr_control=control,
                           deltar_label_average=average, deltar_lattice=lattice,
                           deltar_screen=1, deltar_ordered=False, folding=LATTICE_FOLDING)
            with self.subTest(control=control, average=average, lattice=lattice):
                card = enabled_card(3)
                card.update(setting)
                card.check_validity()
                card.check_deltar_run('aMC@NLO', ProcCharac())
                output = io.StringIO()
                card.write(output)
                for consistency in (False, True):
                    card2 = bannermod.RunCardNLO(output.getvalue(), consistency=consistency)
                    for name in SETTINGS:
                        self.assertEqual(card2[name], card[name], name)
                        self.assertIs(type(card2[name]), type(SETTINGS[name][1]), name)
                    self.assertEqual(card2['folding'], LATTICE_FOLDING)
                    card2.check_validity()
                    lines = include_lines(card2)
                    for name, (ftype, _) in SETTINGS.items():
                        self.assertEqual(fortran_value(ftype, lines[name]), card[name], name)
                    again = io.StringIO()
                    card2.write(again)
                    deltar = lambda text: [l for l in text.splitlines() if '= deltar_' in l]
                    self.assertEqual(deltar(again.getvalue()), deltar(output.getvalue()))

    def test_v4_defaults_off(self):
        """deltar_shared, deltar_ordered and deltar_fsr_ptmin are mode 3
        settings, off by default in the card, the include file and
        setrun.f, so that the default mode 3 is unchanged."""
        defaults = dict(bannermod.RunCardNLO.DELTAR_MODE3_SETTINGS)
        for name in MODE3_V4:
            self.assertIn(name, defaults)
            self.assertEqual(defaults[name], V4_VALUES[name][0], name)
            self.assertEqual(SETTINGS[name][1], V4_VALUES[name][0], name)
        needs = bannermod.RunCardNLO.DELTAR_MODE3_NEEDS
        self.assertEqual(
            dict((name, (inactive, needed, value)) for name, inactive,
                 needed, value in needs if name not in MULTI_NEEDS),
            MODE3_NEEDS)
        self.assertEqual(tuple((needed, value) for name, inactive, needed, value in needs
                               if name == 'deltar_isr_control'),
                         ISR_CONTROL_NEEDS)
        self.assertTrue(all(inactive == 0 for name, inactive, _, _ in needs
                            if name == 'deltar_isr_control'))
        self.assertEqual(tuple((needed, value) for name, inactive, needed, value in needs
                               if name == 'deltar_label_average'),
                         LABEL_AVERAGE_NEEDS)
        self.assertTrue(all(inactive is False for name, inactive, _, _ in needs
                            if name == 'deltar_label_average'))
        for mode in (0, 1, 2, 3):
            card = enabled_card(mode)
            lines = include_lines(card)
            for name in MODE3_V4:
                self.assertEqual(fortran_value(SETTINGS[name][0],
                                               lines[name]),
                                 SETTINGS[name][1], name)
            card.check_validity()
        # No dependency in MODE3_NEEDS is active at the defaults.
        for needed, value in ((n, v[0]) for _, n, v in MODE3_NEEDS.values()):
            card = enabled_card(3)
            card[needed] = ((not value) if isinstance(value, bool) else
                            OTHER_FOLDINGS[1] if isinstance(value, list) else 0)
            card.check_validity()
            card.check_deltar_run('aMC@NLO', ProcCharac())
        for needed, value in LABEL_AVERAGE_NEEDS:
            card = enabled_card(3)
            card[needed] = 0 if needed == 'deltar_screen' else not value[0]
            card.check_validity()
            card.check_deltar_run('aMC@NLO', ProcCharac())
        for needed, broken in (('deltar_kernel', 0), ('deltar_shared', 0.75),
                               ('deltar_isr_cover', False), ('deltar_isr_shape', 0)):
            card = enabled_card(3)
            card[needed] = broken
            card.check_validity()
            card.check_deltar_run('aMC@NLO', ProcCharac())

    def test_v4_values_read_back(self):
        """Each value of the MODE3_V4 settings is read back from a
        written card with the right type and written to the include file
        as the Fortran literal of its declared type."""
        names = list(MODE3_V4)
        for values in itertools.product(*(V4_VALUES[n] for n in names)):
            setting = dict(zip(names, values))
            with self.subTest(**setting):
                card = enabled_card(3)
                card['deltar_ordering'] = 1
                card.update(setting)
                output = io.StringIO()
                card.write(output)
                card2 = bannermod.RunCardNLO(output.getvalue(),
                                             consistency=False)
                for name in names:
                    self.assertEqual(card2[name], setting[name], name)
                    self.assertIs(type(card2[name]),
                                  type(SETTINGS[name][1]), name)
                card2.check_validity()
                lines = include_lines(card2)
                for name in names:
                    self.assertEqual(fortran_value(SETTINGS[name][0],
                                                   lines[name]),
                                     setting[name], name)
        # integers and Fortran-style logicals in the card are taken
        output = io.StringIO()
        enabled_card(3).write(output)
        text = output.getvalue()
        for old, new in ((r'\S+\s*= deltar_shared\b', ' 2 = deltar_shared'),
                         (r'\S+\s*= deltar_ordered\b',
                          ' .true. = deltar_ordered'),
                         (r'\S+\s*= deltar_fsr_ptmin\b',
                          ' 3d0 = deltar_fsr_ptmin'),
                         (r'\S+\s*= deltar_ordering\b',
                          ' 1 = deltar_ordering')):
            text, count = re.subn(old, new, text)
            self.assertEqual(count, 1, new)
        card = bannermod.RunCardNLO(text, consistency=False)
        self.assertIs(type(card['deltar_shared']), float)
        self.assertEqual(card['deltar_shared'], 2.0)
        self.assertIs(card['deltar_ordered'], True)
        self.assertIs(type(card['deltar_fsr_ptmin']), float)
        self.assertEqual(card['deltar_fsr_ptmin'], 3.0)
        card.check_validity()

    def test_mode3_v4_needs(self):
        """In mode 3, deltar_ordered needs deltar_sudakov_remnant = True
        and a positive deltar_fsr_ptmin needs deltar_ordering = 1 or 2; at
        their off values both are free, and deltar_shared is never
        constrained. A violation is refused by check_validity and again
        at run time, and names both settings. Modes 0, 1 and 2 accept
        every combination (modes 1 and 2 warn that they ignore them)."""
        logger = bannermod.logger
        for shared, ordered, fsr, remnant, ordering, kernel in \
                itertools.product((0.0, 0.5, 40.0), (False, True),
                                  (0.0, 1e-6, 5.0), (False, True), (0, 1, 2),
                                  (0, 1, 2)):
            setting = dict(deltar_shared=shared, deltar_ordered=ordered,
                           deltar_fsr_ptmin=fsr,
                           deltar_sudakov_remnant=remnant,
                           deltar_ordering=ordering, deltar_kernel=kernel)
            broken = [name for name, (off, needed, value) in
                      MODE3_NEEDS.items()
                      if setting.get(name, off) != off and setting[needed] not in value]
            with self.subTest(**setting):
                card = enabled_card(3)
                card.update(setting)
                if not broken:
                    card.check_validity()
                    card.check_deltar_run('aMC@NLO', ProcCharac())
                    card.check_deltar_run('noshower')
                else:
                    name = broken[0]
                    needed = MODE3_NEEDS[name][1]
                    with self.assertRaisesRegex(
                            bannermod.InvalidRunCard,
                            r'deltar_mode = 3.*%s.*%s' % (name, needed)):
                        card.check_validity()
                    with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                                needed):
                        card.check_deltar_run('aMC@NLO', ProcCharac())
                    # fixing the requirement, or switching the setting
                    # off, is enough
                    for fix in ([(MODE3_NEEDS[n][1], MODE3_NEEDS[n][2][0]) for n in broken],
                                [(n, MODE3_NEEDS[n][0]) for n in broken]):
                        card = enabled_card(3)
                        card.update(setting)
                        card.update(dict(fix))
                        card.check_validity()
                # outside mode 3 neither requirement applies
                for mode in (0, 1, 2):
                    card = enabled_card(mode)
                    card.update(setting)
                    changed = [n for n, d in
                               bannermod.RunCardNLO.DELTAR_MODE3_SETTINGS
                               if card[n] != d]
                    if mode == 0 or not changed:
                        card.check_validity()
                    else:
                        with self.assertLogs(logger,
                                             level='WARNING') as logs:
                            card.check_validity()
                        text = '\n'.join(logs.output)
                        for name in changed:
                            self.assertIn(name, text)
                    if mode:
                        card.check_deltar_run('aMC@NLO', ProcCharac())
                    else:
                        card.check_deltar_run('NLO', ProcCharac(
                            perturbation_order=['QED']))

    def test_v4_non_default_combination_round_trip(self):
        """A mode 3 card with every setting away from its default (all
        three MODE3_V4 settings on, the other MODE3 values with the
        survival kept) keeps everything through writing, reading, the
        include file and writing again, and keeps the other requirements
        of mode 3."""
        # deltar_ordered excludes the label average (see
        # test_label_average_non_default_combination_round_trip) and
        # deltar_run_hard excludes deltar_shower_pdf (see test_shower_pdf)
        setting = dict(MODE3, deltar_sudakov_remnant=True, deltar_isr_restore=False,
                       deltar_isr_shape=0, deltar_running=True, deltar_pdf=True,
                       folding=LATTICE_FOLDING, deltar_label_average=False,
                       deltar_isr_control=0, deltar_shower_pdf=0)
        card = enabled_card(3)
        card.update(setting)
        card.check_validity()
        output = io.StringIO()
        card.write(output)
        for consistency in (False, True):
            card2 = bannermod.RunCardNLO(output.getvalue(),
                                         consistency=consistency)
            for name in SETTINGS:
                self.assertEqual(card2[name], card[name], name)
                self.assertIs(type(card2[name]), type(SETTINGS[name][1]),
                              name)
            card2.check_validity()
            card2.check_deltar_run('aMC@NLO', ProcCharac())
            lines = include_lines(card2)
            for name, (ftype, _) in SETTINGS.items():
                self.assertEqual(fortran_value(ftype, lines[name]),
                                 card[name], name)
                self.assertEqual(
                    len([l for l in lines if l == name]), 1, name)
        # the requirements of mode 3 are unchanged by them
        for name, bad, message in (
                ('deltar_trials', 3, r'deltar_mode = 3.*deltar_trials'),
                ('born_spreading', True, 'born_spreading'),
                ('mcatnlo_delta', False, 'mcatnlo_delta'),
                ('deltar_qcut', 0.0, 'deltar_qcut')):
            with self.subTest(name=name):
                card = enabled_card(3)
                card.update(setting)
                dict.__setitem__(card, name, bad)
                with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                            message):
                    card.check_validity()
        card = enabled_card(3)
        card.update(setting)
        with self.assertRaisesRegex(bannermod.InvalidRunCard, 'NLO\\+PS'):
            card.check_deltar_run('NLO', ProcCharac())
        with self.assertRaisesRegex(bannermod.InvalidRunCard,
                                    'pure NLO QCD'):
            card.check_deltar_run('aMC@NLO',
                                  ProcCharac(perturbation_order=['QED']))

    def test_v3_marker_card_without_v4_lines(self):
        """A card of the version 3 grid marker (every setting up to
        deltar_ordering, none of MODE3_V4) reads with the MODE3_V4
        settings off and keeps its own values, for the default and for
        non-default mode 3 cards, including those that would break
        MODE3_NEEDS if the new settings were on (no survival, beam pT
        ordering), and for mode 0 and 2 cards, which stay silent."""
        v3 = dict((name, MODE3[name]) for name in MODE3
                  if name not in MODE3_V4 + MODE3_V6 + MODE3_V7 + MODE3_V8 + MODE3_V9 + MODE3_V10
                  + MODE3_V11 + MODE3_V12)
        cases = [('default', 3, {}), ('mode3', 3, v3),
                 ('mode3 beam pT', 3, dict(v3, deltar_ordering=0)),
                 ('mode3 survival', 3, dict(v3, deltar_sudakov_remnant=True)),
                 ('mode0', 0, {}), ('mode2', 2, {'deltar_strength': 0.5})]
        for label, mode, setting in cases:
            with self.subTest(label):
                card = enabled_card(mode)
                card.update(setting)
                output = io.StringIO()
                card.write(output)
                text = '\n'.join(
                    l for l in output.getvalue().split('\n')
                    if not any(re.search(r'=\s*%s\b' % name, l)
                               for name in MODE3_V4))
                for name in MODE3_V4:
                    self.assertNotIn('= %s' % name, text)
                self.assertIn('= deltar_ordering', text)
                for consistency in (False, True):
                    card2 = bannermod.RunCardNLO(text,
                                                 consistency=consistency)
                    for name in MODE3_V4:
                        self.assertEqual(card2[name], SETTINGS[name][1],
                                         name)
                        self.assertIs(type(card2[name]),
                                      type(SETTINGS[name][1]), name)
                    for name in SETTINGS:
                        if name not in MODE3_V4:
                            self.assertEqual(card2[name], card[name], name)
                    with self.assertNoLogs(logger=bannermod.logger,
                                           level='WARNING') \
                            if hasattr(self, 'assertNoLogs') else _no_op():
                        card2.check_validity()
                    if mode:
                        card2.check_deltar_run('aMC@NLO', ProcCharac())
                    lines = include_lines(card2)
                    for name in MODE3_V4:
                        self.assertEqual(fortran_value(SETTINGS[name][0],
                                                       lines[name]),
                                         SETTINGS[name][1], name)
                    # and a v3 card written again carries the new lines
                    output = io.StringIO()
                    card2.write(output)
                    for name in MODE3_V4:
                        self.assertRegex(output.getvalue(),
                                         r'\n\s*\S+\s*=\s*%s\b' % name)


class TestDeltarBuffers(unittest.TestCase):

    def buffered(self, **changes):
        card = mode3_card(deltar_outer_sample=4)
        settings = dict(ptj='auto', deltar_outer_ptj='auto', deltar_reference_ptj=20.,
                        deltar_outer_buffer=10., deltar_inner_buffer=5.)
        settings.update(changes)
        for name, value in settings.items():
            card.set(name, value, user=True)
        return card

    def test_effective_cuts(self):
        for sample, nf in itertools.product((4, 5), (4, 5)):
            card = self.buffered(deltar_outer_sample=sample, maxjetflavor=nf)
            output = io.StringIO()
            card.write(output)
            replay = bannermod.RunCardNLO(output.getvalue())
            absolute = mode3_card(ptj=5., deltar_outer_ptj=10.,
                                  deltar_outer_sample=sample, maxjetflavor=nf)
            self.assertEqual((replay['ptj'], replay['deltar_outer_ptj']), (5., 10.))
            self.assertEqual(include_lines(replay), include_lines(absolute))
            for name in card.DELTAR_BUFFERS:
                self.assertEqual(absolute[name], 0.)
                self.assertNotIn(name, include_lines(replay))
            replay['deltar_inner_buffer'] = 6.
            with self.assertRaisesRegex(bannermod.InvalidRunCard, 'Explicit ptj'):
                include_lines(replay)
        # Card decimals must agree with equivalent explicit values.
        card = self.buffered(deltar_reference_ptj=10.1, deltar_outer_buffer=5.,
                             ptj=0.1, deltar_outer_ptj=5.1)
        card.check_validity()

    def test_buffer_errors(self):
        invalid = [dict(deltar_outer_sample=n) for n in range(4)]
        invalid += [dict(deltar_mode=n) for n in (0, 1, 2)]
        invalid += [dict(ickkw=3), dict(fxfx_delta=True), dict(ickkw=3, fxfx_delta=True),
                    dict(deltar_outer_buffer=21.), dict(deltar_inner_buffer=10.),
                    dict(ptj=10.), dict(deltar_outer_ptj=0.), dict(ptj=float('nan'))]
        for name in bannermod.RunCardNLO.DELTAR_BUFFERS:
            for value in (0., -1., float('inf'), float('nan'), 1.e-30):
                invalid.append({name: value})
        for changes in invalid:
            with self.subTest(changes=changes), self.assertRaises(bannermod.InvalidRunCard):
                self.buffered(**changes).check_validity()
        with self.assertRaises(bannermod.InvalidRunCard):
            self.buffered(deltar_reference_ptj=0., deltar_outer_buffer=0.,
                          deltar_inner_buffer=0.).check_validity()
        with self.assertRaises(bannermod.InvalidRunCard):
            self.buffered().check_deltar_run('NLO', ProcCharac())

    def test_native_card_and_banner(self):
        from madgraph.interface.amcatnlo_run_interface import aMCatNLOCmd
        from pathlib import Path
        import tempfile

        class Launch:
            prepare_deltar_buffers = aMCatNLOCmd.prepare_deltar_buffers
            InvalidCmd = aMCatNLOCmd.InvalidCmd

        launch = Launch()
        output = io.StringIO()
        self.buffered().write(output)
        with tempfile.TemporaryDirectory() as temp:
            launch.me_dir = temp
            path = Path(temp, 'Cards', 'run_card.dat')
            path.parent.mkdir()
            # The include writer consults the process default card for
            # missing entries. Neither cut may be overwritten by it.
            mode3_card(ptj=30.).write(str(path.with_name('run_card_default.dat')))
            for replacement in ('  auto = \\1 ! keep comment', ''):
                text = re.sub(r'(?m)^ *\S+\s*=\s*(ptj|deltar_outer_ptj)\b.*$',
                              replacement, output.getvalue())
                path.write_text(text)
                card = bannermod.RunCardNLO(str(path))
                self.assertEqual(float(include_lines(card)['ptj'].replace('d', 'e')), 5.)
                launch.banner = bannermod.Banner()
                launch.banner.add(str(path))
                launch.run_card = launch.banner.charge_card('run_card')
                with self.assertRaisesRegex(Launch.InvalidCmd, 'nocompile'):
                    launch.prepare_deltar_buffers({'nocompile': True})
                self.assertEqual(path.read_text(), text)
                launch.prepare_deltar_buffers({})
                stored = path.read_text()
                self.assertEqual(launch.banner['mgruncard'], stored)
                for name, value in [('ptj', 5.), ('deltar_outer_ptj', 10.)]:
                    self.assertIn(' %s = %s' % (value, name), stored)
                if replacement:
                    self.assertEqual(stored.count('! keep comment'), 2)
                replay = launch.banner.charge_card('run_card')
                self.assertEqual(include_lines(replay), include_lines(card))
                launch.prepare_deltar_buffers({})
                self.assertEqual(path.read_text(), stored)

            launch.banner.add_text('run_card', stored + '\n 5 = deltar_inner_buffer\n')
            with self.assertRaisesRegex(Launch.InvalidCmd, 'Duplicate'):
                launch.prepare_deltar_buffers({})

    def test_native_checkpoint(self):
        from madgraph.interface.amcatnlo_run_interface import aMCatNLOCmd, aMCatNLOError
        from pathlib import Path
        import tempfile

        class Launch:
            native_mint_widths = aMCatNLOCmd.native_mint_widths
            bind_native_mint_checkpoint = aMCatNLOCmd.bind_native_mint_checkpoint
            def get_randinit_seed(self):
                return 42

        launch = Launch()
        with tempfile.TemporaryDirectory() as temp:
            launch.me_dir = temp
            grid = Path(temp, 'SubProcesses/P0/GF1.0')
            grid.mkdir(parents=True)
            cards = Path(temp, 'Cards')
            cards.mkdir()
            for path in (grid.parent/'madevent_mintMC', grid/'mint_grids',
                         grid/'grid.MC_integer', cards/'param_card.dat',
                         cards/'MadLoopParams.dat', cards/'FKS_params.dat'):
                path.touch()
            job = dict(p_dir='P0', dirname=str(grid), channel='1.0', vecsize=1)
            launch.run_card = mode3_card(ptj=5., deltar_outer_ptj=10., deltar_outer_sample=4)
            launch.run_card.check_validity()
            launch.bind_native_mint_checkpoint([job])
            binding = job['native_mc_checkpoint']['binding']['run_card']
            self.assertFalse(set(launch.run_card.DELTAR_BUFFERS).intersection(binding))
            for changes in ({}, dict(deltar_reference_ptj=30., deltar_outer_buffer=20.)):
                launch.run_card = self.buffered(**changes)
                launch.run_card.check_validity()
                launch.bind_native_mint_checkpoint([job], verify=True)
            for changes in (dict(deltar_inner_buffer=6.),
                            dict(deltar_outer_buffer=9., deltar_inner_buffer=6.),
                            dict(deltar_outer_sample=5)):
                launch.run_card = self.buffered(**changes)
                launch.run_card.check_validity()
                with self.assertRaisesRegex(aMCatNLOError, 'checkpoint differs'):
                    launch.bind_native_mint_checkpoint([job], verify=True)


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


def make_card(mode=3, **changes):
    card = bannermod.RunCardNLO()
    card.update(mcatnlo_delta=True, parton_shower='PYTHIA8', deltar_mode=mode)
    card.update(changes)
    return card


class TestPythia8OfTheFirstEmission(unittest.TestCase):
    def test_pythia8_for_the_first_emission(self):
        """DELTAR_PYTHIA8 is by default the installation of the shower."""
        def variable(old=None, path=None, nocompile=False, **changes):
            card = make_card(**changes)
            cmd = SimpleNamespace(run_card=card, options={'pythia8_path': path})
            with mock.patch.dict(os.environ):
                os.environ.pop('DELTAR_PYTHIA8', None)
                if old:
                    os.environ['DELTAR_PYTHIA8'] = old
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
            for changes in (dict(mode=0), dict(mode=3)):
                self.assertIsNone(variable(path=path, **changes))

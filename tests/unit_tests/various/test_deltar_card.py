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
import unittest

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
            'deltar_ordering': ('integer', 0)}

# read by the forward-trial modes 1 and 2 only, with a non-default value
FORWARD = {'deltar_strength': 0.5, 'deltar_cap': 0.25,
           'deltar_qfactor': 2.0, 'deltar_trials': 3,
           'deltar_damping': False, 'deltar_profile': 1,
           'deltar_guard': False}
# read by deltar_mode = 3 only, with a valid non-default value
MODE3 = {'deltar_qcut': 2.5, 'deltar_ratio': 1.0, 'deltar_density': 4.0,
         'deltar_running': False, 'deltar_kernel': 2,
         'deltar_sudakov_remnant': False, 'deltar_run_hard': True,
         'deltar_screen': 2, 'deltar_pt0': 3.5, 'deltar_project': True,
         'deltar_dipoles': False, 'deltar_pdf': False,
         'deltar_ordering': 1}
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
          'deltar_ordering': (2, -1)}
# the settings added afterwards for the Eq. 49 controls of deltar_mode = 3
MODE3_EQ49 = ('deltar_screen', 'deltar_pt0', 'deltar_project',
              'deltar_dipoles', 'deltar_pdf', 'deltar_ordering')
# their valid values
EQ49_VALUES = {'deltar_screen': (0, 1, 2),
               'deltar_pt0': (0.0, 1e-6, 0.5, 3.0, 50.0),
               'deltar_project': (False, True),
               'deltar_dipoles': (False, True),
               'deltar_pdf': (False, True),
               'deltar_ordering': (0, 1)}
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
        card = enabled_card(3)
        card.update(MODE3)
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
        card = enabled_card(3)
        card.update(MODE3)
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
        self.assertEqual(lines['deltar_kernel'], '2')
        self.assertEqual(lines['deltar_sudakov_remnant'].lower(), '.false.')
        self.assertEqual(lines['deltar_run_hard'].lower(), '.true.')
        self.assertEqual(lines['deltar_screen'], '2')
        self.assertEqual(lines['deltar_project'].lower(), '.true.')
        self.assertEqual(lines['deltar_dipoles'].lower(), '.false.')
        self.assertEqual(lines['deltar_pdf'].lower(), '.false.')
        self.assertEqual(lines['deltar_ordering'], '1')
        for name in ('deltar_qcut', 'deltar_ratio', 'deltar_density',
                     'deltar_pt0'):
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
                          ('deltar_ordering', 2), ('deltar_ordering', -1)):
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
                         if name not in MODE3_NEXT))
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
            if name not in MODE3_NEXT:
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
        """A value outside the allowed ones of deltar_mode, deltar_kernel,
        deltar_screen or deltar_ordering is refused when a card is read,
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
        card = enabled_card(3)
        card.update(dict((name, MODE3[name]) for name in MODE3
                         if name not in MODE3_EQ49))
        output = io.StringIO()
        card.write(output)
        text = '\n'.join(l for l in output.getvalue().split('\n')
                         if not any(re.search(r'=\s*%s\b' % name, l)
                                    for name in MODE3_EQ49))
        for name in MODE3_EQ49:
            self.assertNotIn('= %s' % name, text)
        card2 = bannermod.RunCardNLO(text, consistency=False)
        for name in MODE3_EQ49:
            self.assertEqual(card2[name], SETTINGS[name][1], name)
            self.assertIs(type(card2[name]), type(SETTINGS[name][1]), name)
        for name in MODE3:
            if name not in MODE3_EQ49:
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
                                    for name in MODE3_EQ49))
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
        the previous variant and the Eq. 49 controls): the
        default card stays vanilla, modes 1 and 2 accept any valid value
        and name each changed one in their warning, and an invalid value
        is refused in every mode like the other mode 3 settings."""
        logger = bannermod.logger
        for name in MODE3_NEXT + MODE3_EQ49:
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
                          ('deltar_ordering', 2), ('deltar_ordering', -1),
                          ('deltar_ordering', 1.0), ('deltar_ordering', 0.0),
                          ('deltar_ordering', True),
                          ('deltar_ordering', False),
                          ('deltar_ordering', '0'),
                          ('deltar_ordering', None)):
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

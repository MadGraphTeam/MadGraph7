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
"""Option ignore_six_quark_processes with flavor grouping.

The multiparticle label of the option holds flavors (u d s c) while the legs of
a grouped process hold the merged particle (81): the option has to remove the
same physical processes with and without grouping, and never be ignored
silently.
"""

from __future__ import absolute_import

import collections
import itertools
import os
import sys

root_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0]
sys.path.append(os.path.join(root_path, os.path.pardir, os.path.pardir))

import tests.unit_tests as unittest

import madgraph.core.base_objects as base_objects
import madgraph.core.diagram_generation as diagram_generation
import madgraph.interface.master_interface as MGCmd

from madgraph import InvalidCmd


def is_ignored(legs, ignored, model):
    return diagram_generation.MultiProcess.is_ignored_six_quark_process(
        base_objects.Process({'legs': legs, 'model': model}), ignored)


def generate(line, grouping, label=None, model='sm'):
    interface = MGCmd.MasterCmd()
    for cmd in ['set apply_flavor_grouping %s' % grouping,
                'import model %s' % model,
                'define quarks = u d s c u~ d~ s~ c~',
                'define ud = u d u~ d~',
                'define bottoms = b b~']:
        interface.exec_cmd(cmd, printcmd=False, precmd=True)
    if label:
        interface.exec_cmd('set ignore_six_quark_processes %s' % label,
                           printcmd=False, precmd=True)
    interface.exec_cmd('generate %s' % line, printcmd=False, precmd=True,
                       errorhandling=False)
    return interface


def physical_processes(interface):
    """The flavor-conserving processes generated, as sorted (initial, final)
    pdg codes: merged legs expanded, recorded crossings included."""
    merged = interface._curr_model.get('merged_particles')
    amps = interface._curr_amps
    processes = [amp.get('process') for amp in amps] + \
                [proc for _, proc in interface._recorded_crossings(amps)]
    found = set()
    for process in processes:
        legs = process.get('legs')
        flavors = []
        for leg in legs:
            pdg = leg.get('id')
            if abs(pdg) in merged:
                sign = 1 if pdg > 0 else -1
                members = leg.get('flavor') or merged[abs(pdg)]
                flavors.append([sign * abs(f) for f in members])
            else:
                flavors.append([pdg])
        nini = process.get_ninitial()
        for pdgs in itertools.product(*flavors):
            number = collections.Counter()
            for i, pdg in enumerate(pdgs):
                if abs(pdg) <= 6:
                    number[abs(pdg)] += (1 if pdg > 0 else -1) * \
                                        (-1 if i < nini else 1)
            if not any(number.values()):
                found.add((tuple(sorted(pdgs[:nini])),
                           tuple(sorted(pdgs[nini:]))))
    return found


def names(amplitudes):
    """The processes of the amplitudes, recorded crossings included, those of
    decay chains without their decays."""
    out = []
    for amp in amplitudes:
        if isinstance(amp, diagram_generation.DecayChainAmplitude):
            out.extend(names(amp.get('amplitudes')))
        else:
            out.extend(proc.base_string() for proc in [amp.get('process')] +
                       [record[0] for record in amp.get('crossed_processes')])
    return sorted(out)


def nb_light_quarks(process):
    return sum(abs(pdg) <= 4 for pdg in process[0] + process[1])


class IgnoreSixQuarkGenerationTest(unittest.TestCase):
    """Through the interface, as a user does."""

    def test_same_processes_with_and_without_grouping(self):
        line = 'p p > j j j j'
        everything = physical_processes(generate(line, True))
        expected = set(p for p in everything if nb_light_quarks(p) < 6)
        # the test needs processes of both kinds
        self.assertTrue(expected)
        self.assertLess(len(expected), len(everything))

        grouped = generate(line, True, 'quarks')
        self.assertTrue(grouped._curr_model.get('merged_particles'))
        self.assertEqual(physical_processes(grouped), expected)

        ungrouped = generate(line, False, 'quarks')
        self.assertFalse(ungrouped._curr_model.get('merged_particles'))
        self.assertEqual(physical_processes(ungrouped), expected)

    def test_partial_label_is_refused(self):
        """u u~ > u u~ u u~ to ignore, u u~ > u u~ s s~ to keep"""
        try:
            generate('p p > j j j j', True, 'ud')
        except InvalidCmd as error:
            message = str(error)
        else:
            self.fail('a label with some flavors of a group was accepted')
        self.assertIn('ignore_six_quark_processes', message)
        self.assertIn('apply_flavor_grouping False', message)
        self.assertIn('Q Q > Q Q Q Q', message)

    def test_partial_label_without_effect(self):
        """At most five quarks in the label: nothing to refuse."""
        for line in ['u u~ > u u~ s s~', 'p p > j j']:
            self.assertEqual(physical_processes(generate(line, True, 'ud')),
                             physical_processes(generate(line, False)))

    def test_partial_label_all_kept(self):
        """The beams of p p > w+ b b~ b b~ can not be b quarks: no process has
        six of them, although _quark holds the b."""
        line = 'p p > w+ b b~ b b~'
        expected = names(generate(line, True, model='sm-no_b_mass')._curr_amps)
        self.assertTrue(expected)
        labelled = generate(line, True, 'bottoms', model='sm-no_b_mass')
        self.assertTrue(labelled._curr_model.get('merged_particles'))
        self.assertEqual(names(labelled._curr_amps), expected)

    def test_partial_label_all_ignored(self):
        """j can only be a u~: six u quarks in the only combination."""
        line = 'u u~ > u u~ u j'
        self.assertTrue(generate(line, True)._curr_amps)
        for grouping in [True, False]:
            self.assertRaises(diagram_generation.NoDiagramException,
                              generate, line, grouping, 'ud')

    def test_label_changed_after_generate(self):
        """An output that generates the decay chains again uses the label of
        the generation, not the current one."""
        line = 'u u~ > z j j u u~, z > e+ e-'
        change = 'set ignore_six_quark_processes %s'
        everything = generate(line, True)
        filtered = generate(line, True, 'quarks')
        expected = [names(everything._curr_amps), names(filtered._curr_amps)]
        self.assertLess(len(expected[1]), len(expected[0]))
        for interface, label, processes in [
                (everything, 'quarks', expected[0]),
                (filtered, 'False', expected[1])]:
            interface.exec_cmd(change % label, printcmd=False, precmd=True)
            self.assertEqual(names(interface._regenerate_decay_chains()),
                             processes)


class IgnoreSixQuarkCountTest(unittest.TestCase):
    """The count itself, on legs."""

    @classmethod
    def setUpClass(cls):
        interface = MGCmd.MasterCmd()
        for cmd in ['set apply_flavor_grouping True', 'import model sm']:
            interface.exec_cmd(cmd, printcmd=False, precmd=True)
        cls.model = interface._curr_model
        cls.quark = [pdg for pdg, members
                     in cls.model.get('merged_particles').items()
                     if 1 in members][0]

    def legs(self, *legs):
        """legs: pdg code, or (pdg code, flavor restriction)"""
        out = base_objects.LegList()
        for i, leg in enumerate(legs):
            pdg, flavor = leg if isinstance(leg, tuple) else (leg, [])
            out.append(base_objects.Leg({'id': pdg, 'state': i > 1,
                                         'flavor': flavor}))
        return out

    def test_merged_legs(self):
        q = self.quark
        six = self.legs(q, -q, q, -q, q, -q)
        four = self.legs(21, 21, q, -q, q, -q)
        self.assertTrue(is_ignored(six, [2, 1, 3, 4], self.model))
        self.assertFalse(is_ignored(four, [2, 1, 3, 4], self.model))
        # the merged code itself in the label
        self.assertTrue(is_ignored(six, [q], self.model))
        # flavors of another kind
        self.assertFalse(is_ignored(six, [5], self.model))

    def test_flavor_restriction(self):
        """A restricted leg counts for its own flavors only; the initial-state
        ones are stored with the opposite sign."""
        q = self.quark
        u, ux, s, sx = (q, [2]), (-q, [-2]), (q, [3]), (-q, [-3])
        legs = [(q, [-2]), (-q, [2]), u, ux]
        self.assertTrue(is_ignored(self.legs(*(legs + [u, ux])), [1, 2],
                                   self.model))
        self.assertFalse(is_ignored(self.legs(*(legs + [s, sx])), [1, 2],
                                    self.model))
        self.assertRaises(InvalidCmd, is_ignored,
                          self.legs(*(legs + [q, -q])), [1, 2], self.model)


if __name__ == '__main__':
    unittest.main()

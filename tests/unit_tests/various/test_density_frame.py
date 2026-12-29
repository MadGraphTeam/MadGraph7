##############################################################################
#
# Copyright (c) 2010 The MadGraph Development team and Contributors
#
# This file is a part of the MadGraph 5 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph license which should accompany this
# distribution.
#
# For more information, please visit: http://madgraph.phys.ucl.ac.be
#
################################################################################
"""Tests of madgraph/various/density_frame.py: the density options of the
reweight_card turned into the frame of the fixed-order NLO density matrix
(density_frame.dat, read by density_rw_frame_fks.inc).

The Fortran side is validated against the LO density reweighting event by
event; these tests cover the card parsing, the checks of the options against
the output and the NLO subtraction, and the launch-time setup.
"""

from __future__ import absolute_import
import json
import os
import shutil
import tempfile
import unittest

import madgraph.various.density_frame as density_frame
from madgraph.various.density_frame import DensityFrameError

pjoin = os.path.join

# p p > t t~ --density=3,4, as export_fks writes density_basis.json
TT_BASIS = {'legs': [3, 4], 'pdg': [6, -6],
            'combinations': [[-1, 1], [-1, -1], [1, 1], [1, -1]]}
# QCD: the gluon and the massless quarks radiate
QCD_RADIATING = set([21, 1, 2, 3, 4, 5])


def frame_lines(content):
    """{key: rest of the line} of a density_frame.dat (SELECT by number)"""
    out = {}
    for line in content.split('\n'):
        tokens = line.split()
        if not tokens or tokens[0].startswith('#'):
            continue
        key = tokens[0] if tokens[0] != 'SELECT' else 'SELECT%s' % tokens[1]
        out[key] = ' '.join(tokens[1:] if tokens[0] != 'SELECT'
                            else tokens[2:])
    return out


class TestDensityFrameOptions(unittest.TestCase):
    """build_frame: the frame of the reweight_card, or a clear refusal"""

    def build(self, **options):
        opts = {'particle_in_density_matrix': '[6, -6]'}
        opts.update(options)
        return density_frame.build_frame(opts, TT_BASIS, QCD_RADIATING)

    def test_default_card_is_the_lab_frame(self):
        """the default density card: lab frame, LO combination order"""
        content, basis, normalise = self.build(
            boost_choice='[0]', helicity_direction='[0]',
            axis_referential='[0]', order_helicities='[0]',
            symmetrise_initial_state='False', matrix_normalisation='True')
        lines = frame_lines(content)
        self.assertEqual(lines['ACTIVE'], 'T')
        self.assertEqual(lines['SYMMETRISE'], 'F')
        self.assertEqual(lines['SELECT1'], '2 6 -6 0 0')
        self.assertEqual(lines['SELECT2'], '0 0 0')
        self.assertEqual(lines['SELECT3'], '0 0 0')
        self.assertEqual(lines['AXIS'], '0')
        # the reweight module's order: first leg slowest, +1 before -1
        self.assertEqual(lines['COMBOS'], '4 2 1 1 1 -1 -1 1 -1 -1')
        self.assertEqual(basis['legs'], [3, 4])
        self.assertEqual(basis['combinations'],
                         [[1, 1], [1, -1], [-1, 1], [-1, -1]])
        self.assertTrue(normalise)

    def test_reordered_legs_and_frame(self):
        """antitop first, boost to the t t~ system, top direction"""
        content, basis, _ = self.build(
            particle_in_density_matrix='[-6, 6]',
            boost_choice='[6, -6]', helicity_direction='[6]',
            order_helicities='[-1, -1, -1, 1, 1, -1, 1, 1]',
            symmetrise_initial_state='True')
        lines = frame_lines(content)
        self.assertEqual(lines['SELECT1'], '2 -6 6 0 0')
        self.assertEqual(lines['SELECT2'], '2 6 -6 0 0')
        self.assertEqual(lines['SELECT3'], '1 6 0 0')
        self.assertEqual(lines['SYMMETRISE'], 'T')
        self.assertEqual(lines['COMBOS'], '4 2 -1 -1 -1 1 1 -1 1 1')
        self.assertEqual(basis['legs'], [4, 3])
        self.assertEqual(basis['pdg'], [-6, 6])

    def test_observable_and_ranks(self):
        """an observable is passed as its code, ranks with it"""
        content, _, _ = self.build(boost_choice='[6] pt',
                                   helicity_direction='[6, -6] [1, 0] pt')
        lines = frame_lines(content)
        code = density_frame.OBSERVABLE_CODES['pt']
        self.assertEqual(lines['SELECT2'], '1 6 %d 0' % code)
        self.assertEqual(lines['SELECT3'], '2 6 -6 %d 2 1 0' % code)

    def test_basis_order_of_each_leg(self):
        """order_helicities with the basis of each leg (two legs)"""
        content, _, _ = self.build(order_helicities='[-1, 1, 1, -1]')
        self.assertEqual(frame_lines(content)['COMBOS'],
                         '4 2 -1 1 -1 -1 1 1 1 -1')

    def test_refusals(self):
        """options the fixed-order NLO run cannot use stop the launch"""
        bad = [
            # radiating partons: not infrared safe
            {'boost_choice': '[21]'},
            {'boost_choice': '[6, 21]'},
            {'helicity_direction': '[2]'},
            {'axis_referential': '[2]'},
            {'axis_referential': '[21]'},
            # other legs than those of the output
            {'particle_in_density_matrix': '[6, 6]'},
            {'particle_in_density_matrix': '[6]'},
            {'particle_in_density_matrix': '[0]'},
            # every combination, each once
            {'order_helicities': '[1, 1, 1, 1, -1, -1, -1, -1]'},
            {'order_helicities': '[1, 1, 1, -1]'},
            # observables and ranks
            {'boost_choice': '[6] E'},
            {'boost_choice': '[6] [0]'},
            {'helicity_direction': '[6, -6] [0] pt'},
            {'axis_referential': '[6, -6]'},
        ]
        for options in bad:
            self.assertRaises(DensityFrameError, self.build, **options)

    def test_massive_quark_may_frame(self):
        """a massive b (not radiating) is allowed in a frame"""
        radiating = density_frame.radiating_pdgs('/no/such/card', ['QCD'])
        self.assertIn(5, radiating)
        self.assertIn(21, radiating)
        self.assertNotIn(22, radiating)
        radiating = density_frame.radiating_pdgs('/no/such/card',
                                                 ['QCD', 'QED'])
        self.assertTrue(set([22, 11, 13, 15]) <= radiating)
        content, _, _ = density_frame.build_frame(
            {'particle_in_density_matrix': '[6, -6]',
             'boost_choice': '[5, -5]'}, TT_BASIS, set([21, 1, 2, 3, 4]))
        self.assertEqual(frame_lines(content)['SELECT2'], '2 5 -5 0 0')


class TestDensityFrameCard(unittest.TestCase):
    """read_reweight_card and setup_density_frame on a mock output"""

    def setUp(self):
        self.me_dir = tempfile.mkdtemp(prefix='density_frame_')
        os.makedirs(pjoin(self.me_dir, 'Cards'))
        for pdir in ['P0_gg_ttx', 'P0_uux_ttx']:
            os.makedirs(pjoin(self.me_dir, 'SubProcesses', pdir))
            open(pjoin(self.me_dir, 'SubProcesses', pdir,
                       'density_info.inc'), 'w').close()
        with open(pjoin(self.me_dir, 'SubProcesses', 'density_basis.json'),
                  'w') as stream:
            json.dump(TT_BASIS, stream)

    def tearDown(self):
        shutil.rmtree(self.me_dir)

    def write_card(self, name, lines):
        with open(pjoin(self.me_dir, 'Cards', name), 'w') as stream:
            stream.write('\n'.join(lines + ['launch']) + '\n')

    def frame_file(self, pdir='P0_gg_ttx'):
        return open(pjoin(self.me_dir, 'SubProcesses', pdir,
                          'density_frame.dat')).read()

    def test_read_card(self):
        """the last 'change' wins; no particle_in_density_matrix: no density"""
        self.write_card('reweight_card.dat', [
            'change mode LO',
            'change boost_choice [6]',
            'change particle_in_density_matrix [6, -6] # comment',
            'change boost_choice [6, -6]'])
        options = density_frame.read_reweight_card(
            pjoin(self.me_dir, 'Cards', 'reweight_card.dat'))
        self.assertEqual(options['boost_choice'], '[6, -6]')
        self.assertEqual(options['particle_in_density_matrix'], '[6, -6]')
        self.assertNotIn('mode', options)
        self.write_card('reweight_card.dat', ['change mode LO'])
        self.assertIsNone(density_frame.read_reweight_card(
            pjoin(self.me_dir, 'Cards', 'reweight_card.dat')))
        self.assertIsNone(density_frame.read_reweight_card('/no/such/card'))

    def test_hidden_card_of_a_fixed_order_launch(self):
        """a fixed-order launch hides the card as .reweight_card.dat"""
        self.write_card('.reweight_card.dat', [
            'change particle_in_density_matrix [6, -6]',
            'change boost_choice [6, -6]'])
        basis = density_frame.setup_density_frame(
            self.me_dir, {'density_weights': True}, {})
        self.assertEqual(basis['frame']['source'], 'Cards/.reweight_card.dat')
        for pdir in ['P0_gg_ttx', 'P0_uux_ttx']:
            lines = frame_lines(self.frame_file(pdir))
            self.assertEqual(lines['ACTIVE'], 'T')
            self.assertEqual(lines['SELECT2'], '2 6 -6 0 0')
        written = json.load(open(pjoin(self.me_dir, 'SubProcesses',
                                       'density_basis.json')))
        self.assertEqual(written['combinations'],
                         [[1, 1], [1, -1], [-1, 1], [-1, -1]])
        # the output's basis is kept, so a later launch starts from it
        kept = json.load(open(pjoin(self.me_dir, 'SubProcesses',
                                    'density_basis_output.json')))
        self.assertEqual(kept, TT_BASIS)

    def test_inactive(self):
        """density_weights off, or no density options: me_frame"""
        self.write_card('reweight_card.dat', [
            'change particle_in_density_matrix [6, -6]'])
        density_frame.setup_density_frame(self.me_dir,
                                          {'density_weights': False}, {})
        self.assertEqual(frame_lines(self.frame_file())['ACTIVE'], 'F')
        self.write_card('reweight_card.dat', ['change mode LO'])
        basis = density_frame.setup_density_frame(
            self.me_dir, {'density_weights': True}, {})
        self.assertEqual(frame_lines(self.frame_file())['ACTIVE'], 'F')
        self.assertEqual(basis, TT_BASIS)

    def test_density_nrk_conflict(self):
        """density_nrk and the card both set the frame: refused"""
        self.write_card('reweight_card.dat', [
            'change particle_in_density_matrix [6, -6]'])
        self.assertRaises(DensityFrameError,
                          density_frame.setup_density_frame, self.me_dir,
                          {'density_weights': True, 'density_nrk': True}, {})

    def test_no_density_output(self):
        """an output without --density: nothing done"""
        os.remove(pjoin(self.me_dir, 'SubProcesses', 'density_basis.json'))
        self.assertIsNone(density_frame.setup_density_frame(
            self.me_dir, {'density_weights': True}, {}))


if __name__ == '__main__':
    unittest.main()

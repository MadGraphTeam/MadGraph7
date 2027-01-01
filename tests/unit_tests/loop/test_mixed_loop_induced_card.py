################################################################################
#
# Copyright (c) 2009 The MadGraph7 Development team and Contributors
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
"""The MadLoop card of a standalone output with loop-induced and ordinary virtuals.

For a loop-induced output, LoopProcessExporterFortranSA.finalize writes
MLReductionLib = 7|6|1 and switches COLLIER's UV and IR pole computation off.
Loop-induced poles vanish, so skipping them only saves time. The card is
written once for the whole output, though: every subprocess reads it, and the
OLP library links all subprocesses to one /MADLOOP/ common block.

An output can hold both kinds of virtual, e.g.

    set nlo_flavor_grouping True
    import model loop_sm
    generate p p > e+ e- j [virt=QCD]
    output standalone_fortran

where g g > e+ e- g is loop-induced. Finalize used to apply the loop-induced
card to that whole output, so q q~ > e+ e- g, reduced by COLLIER with its
poles off, returned 2eps = 0 and only the counterterm part of 1eps (-4.17
instead of -27.34 in units of born*alpha_s/(2 pi)). The loop-induced card is
now written only when every virtual is loop-induced. A mixed output gets the
card of an ordinary one.
"""

import os
import shutil
import sys
import tempfile
from unittest import mock

root_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0]
sys.path.append(os.path.join(root_path, os.path.pardir, os.path.pardir))

import tests.unit_tests as unittest

import madgraph.core.base_objects as base_objects
import madgraph.core.helas_objects as helas_objects
import madgraph.iolibs.export_v4 as export_v4
import madgraph.loop.loop_exporters as loop_exporters
import madgraph.various.banner as banner_mod
from madgraph import MG5DIR

pjoin = os.path.join


class MixedLoopInducedCard(unittest.TestCase):
    """finalize keeps the COLLIER poles unless every virtual is loop-induced."""

    def setUp(self):
        self.dir_path = tempfile.mkdtemp(prefix='mixed_loop_induced_card_')
        self.addCleanup(shutil.rmtree, self.dir_path, ignore_errors=True)
        os.mkdir(pjoin(self.dir_path, 'Cards'))
        shutil.copy(pjoin(MG5DIR, 'Template', 'loop_material', 'StandAlone',
                          'Cards', 'MadLoopParams.dat'),
                    pjoin(self.dir_path, 'Cards', 'MadLoopParams.dat'))

    @staticmethod
    def virtual(has_born):
        """A matrix element that get_context reads as a virtual of this kind."""
        matrix_element = helas_objects.HelasMatrixElement()
        matrix_element.set('processes', base_objects.ProcessList(
            [base_objects.Process({'has_born': has_born})]))
        return matrix_element

    def finalized_cards(self, kinds, ninjars=False):
        """Export virtuals of the given kinds (True: with a Born), finalize the
        output and return its two MadLoop cards."""
        exporter = loop_exporters.LoopProcessOptimizedExporterFortranSA(
            self.dir_path, {'loop_dir': pjoin(MG5DIR, 'Template',
                                              'loop_material')})
        exporter.cmd_options = {}
        exporter.tir_available_dict['ninjars'] = ninjars
        for has_born in kinds:
            exporter.get_context(self.virtual(has_born))
        # Only the MadLoop card part of finalize is tested.
        with mock.patch.object(export_v4.ProcessExporterFortranSA,
                               'finalize'), \
             mock.patch.object(loop_exporters.ninjars_install,
                               'default_reduction_library',
                               return_value=[8]):
            loop_exporters.LoopProcessExporterFortranSA.finalize(
                exporter, None, '', {}, ['nojpeg'])
        return [banner_mod.MadLoopParam(pjoin(self.dir_path, 'Cards', name))
                for name in ('MadLoopParams.dat', 'MadLoopParams_default.dat')]

    def assertCards(self, cards, reduction, poles):
        for card in cards:
            self.assertEqual(card['MLReductionLib'], reduction)
            self.assertEqual(card['COLLIERComputeUVpoles'], poles)
            self.assertEqual(card['COLLIERComputeIRpoles'], poles)

    def test_mixed_loop_induced_output_keeps_collier_poles(self):
        """The ordinary virtuals of a mixed output need their poles."""
        for kinds in ([True, False], [False, True], [False, True, False]):
            with self.subTest(kinds=kinds):
                self.assertCards(self.finalized_cards(kinds), '6|7|1', True)

    def test_loop_induced_only_output_skips_collier_poles(self):
        """An output with only loop-induced virtuals keeps its speed-ups."""
        self.assertCards(self.finalized_cards([False, False]), '7|6|1', False)

    def test_ordinary_output_keeps_collier_poles(self):
        self.assertCards(self.finalized_cards([True, True]), '6|7|1', True)

    def test_mixed_output_prefers_ninjars_like_an_ordinary_one(self):
        """With a usable NinjaRS, a mixed output gets the ordinary 8|6|7|1."""
        self.assertCards(self.finalized_cards([True], ninjars=True),
                         '8|6|7|1', True)
        self.assertCards(self.finalized_cards([False, True], ninjars=True),
                         '8|6|7|1', True)
        self.assertCards(self.finalized_cards([False], ninjars=True),
                         '7|6|1', False)


if __name__ == '__main__':
    unittest.main()

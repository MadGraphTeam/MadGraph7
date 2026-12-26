################################################################################
#
# Copyright (c) 2010 The MadGraph7 Development team and Contributors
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
from __future__ import absolute_import
from madgraph import core

import copy
import re
import os
import re

import aloha
from madgraph import MG5DIR, MadGraph5Error

import madgraph.core.base_objects as base_objects
import madgraph.core.color_algebra as color
import madgraph.core.diagram_generation as diagram_generation
import madgraph.core.helas_objects as helas_objects
import madgraph.iolibs.export_v4 as export_v4
import madgraph.iolibs.file_writers as writers
import madgraph.iolibs.helas_call_writers as helas_call_writers
import madgraph.various.misc as misc

import tests.unit_tests as unittest
import tests.unit_tests.core.test_helas_objects as test_helas_objects
import tests.unit_tests.iolibs.test_file_writers as test_file_writers
import tests.parallel_tests.test_aloha as test_aloha


#===============================================================================
# HelasModelTestSetup
#===============================================================================
class LoopCutFlavorTest(unittest.TestCase):
    """An open fermion loop is seeded by its physical external fermion."""

    def test_initial_cut_flavor_comes_from_external_fermion(self):
        from unittest.mock import Mock

        def object_with(**values):
            result = Mock()
            result.get.side_effect = values.__getitem__
            return result

        cut = object_with(spin=2, is_loop=True, number=0, mothers=[])
        external = object_with(spin=2, is_loop=False, number=1, mothers=[],
                               number_external=1, state='incoming')
        coupling = base_objects.FLV_Coupling()
        coupling.set('flavors', {(1, 1, 0): 'GC_D', (2, 2, 0): 'GC_U'})
        coupling.set('name', 'FLV_TEST')
        wavefunction = object_with(mothers=[cut, external], spin=3,
                                   number=5, coupling=[coupling])
        wavefunction.get_aloha_info.return_value = (['FFV1'], ['L2'], 3)
        amplitude = object_with(wavefunctions=[wavefunction], coupling=[coupling])

        optimized = helas_call_writers.FortranUFOHelasCallWriterOptimized(
            base_objects.Model())
        source, leg, outgoing = optimized._loop_flavor_source(wavefunction)
        self.assertIn('W(1', source)
        self.assertIn('FLV_INDEX', source)
        self.assertEqual((leg, outgoing), (1, 3))
        default = helas_call_writers.FortranUFOHelasCallWriter(base_objects.Model())
        resolved = default._resolve_nonoptimized_loop_couplings(amplitude)
        self.assertIn('FLAVOR(1)', resolved[0][0])
        self.assertIn('MP_GET_FLV_COUPLING_VALUE', resolved[0][1])

        # Once propagated, the loop fermion's flavour is authoritative (it
        # need not equal the external species after a charged-current vertex).
        propagated = object_with(spin=2, is_loop=True, number=7,
                                 mothers=[external])
        wavefunction.get.side_effect = dict(mothers=[propagated, external]).__getitem__
        self.assertEqual(optimized._loop_flavor_source(wavefunction),
                         ('LOOP_FLAVOR(7)', 2, 3))

    def test_forbidden_loop_flavor_does_not_exclude_external_flavor(self):
        """The u->s internal transition is vetoed, while s->u is allowed."""
        from unittest.mock import Mock, patch
        from madgraph.loop.loop_exporters import LoopProcessExporterFortranSA

        def object_with(**values):
            result = Mock()
            result.get.side_effect = values.__getitem__
            return result

        boson = object_with(spin=3, is_loop=True, pdg_code=24)
        external = object_with(spin=2, is_loop=False, number=2, mothers=[],
                               number_external=2, state='outgoing', pdg_code=-81)
        coupling = base_objects.FLV_Coupling()
        coupling.set('flavors', {(3, 2, 0): 'GC_US', (2, 3, 0): 'GC_SU'})
        coupling.set('name', 'FLV_TEST')
        wavefunction = object_with(mothers=[boson, external], spin=2,
                                   pdg_code=81, number=5, coupling=[coupling])
        wavefunction.get_aloha_info.return_value = (['FFV1'], ['L3'], 1)
        amplitude = object_with(wavefunctions=[wavefunction], coupling=[coupling])
        writer = helas_call_writers.FortranUFOHelasCallWriter(base_objects.Model())
        writer.forbidden_loop_flavors = {81: (3,)}
        dp, mp = writer._resolve_nonoptimized_loop_couplings(amplitude)[0]
        self.assertIn('MERGE(', dp)
        self.assertIn('GET_FLV_PARTNER(FLV_TEST,FLAVOR(2),.TRUE.).NE.3', dp)
        self.assertNotIn('FLAVOR(2).NE.3', dp)
        self.assertIn('CMPLX(0D0,KIND=16)', mp)

        optimized = helas_call_writers.FortranUFOHelasCallWriterOptimized(base_objects.Model())
        optimized.forbidden_loop_flavors = {81: (3,)}
        # Exercise the optimized call substitution and the real MP conversion.
        values = dict(mothers=[boson, external], spin=2, pdg_code=81,
                      number=5, coupling=[coupling], is_loop=True)
        wavefunction.get.side_effect = values.__getitem__
        with patch.object(helas_call_writers.FortranUFOHelasCallWriter,
                'get_wavefunction_call', return_value='CALL FOO(FLV_TEST)'):
            call = optimized.get_wavefunction_call(wavefunction)
        self.assertIn('MERGE(GET_FLV_COUPLING_VALUE(', call)
        self.assertIn('.TRUE.).NE.3', call)
        mp_calls = [call]
        LoopProcessExporterFortranSA.turn_to_mp_calls(None, mp_calls)
        self.assertIn('MP_GET_FLV_COUPLING_VALUE', mp_calls[0])
        self.assertIn('CMPLX(0D0,KIND=16)', mp_calls[0])

        # Scalar diagonal vertices have the same restriction on their internal
        # fermion even though no FLV lookup is needed for the coupling.
        wavefunction.get.side_effect = dict(mothers=[boson, external], spin=2,
            pdg_code=81, number=5, coupling=['GC_DIAG']).__getitem__
        amplitude.get.side_effect = dict(wavefunctions=[wavefunction],
                                         coupling=['GC_DIAG']).__getitem__
        dp, mp = writer._resolve_nonoptimized_loop_couplings(amplitude)[0]
        self.assertIn('FLAVOR(2).NE.3', dp)
        self.assertIn('MP__GC_DIAG', mp)

        # Writer instances may be reused for a later unrestricted process.
        model = base_objects.Model({'merged_particles': {81: [1, 2, 3, 4]}})
        process = base_objects.Process({'model': model, 'forbidden_particles': [3]})
        matrix = object_with(processes=[process])
        LoopProcessExporterFortranSA.set_virtual_flavor_writer_state(writer, {}, matrix)
        self.assertEqual(writer.forbidden_loop_flavors, {81: (3,)})
        LoopProcessExporterFortranSA.reset_virtual_flavor_writer_state(writer)
        self.assertEqual(writer.forbidden_loop_flavors, {})
        process.set('forbidden_particles', [])
        LoopProcessExporterFortranSA.set_virtual_flavor_writer_state(writer, {}, matrix)
        self.assertNotIn('MERGE(', writer._resolve_nonoptimized_loop_couplings(amplitude)[0][0])

    def test_shared_open_cut_uses_each_closing_fermion(self):
        """Shared boson-first prefixes must follow distinct closing flavours."""
        from unittest.mock import Mock, patch
        from madgraph.loop import loop_helas_objects

        def wf(number, spin=2, mothers=(), loop=True, coupling=('GC',),
               outgoing=2, loop_leg=1, external=1):
            values = dict(number=number, spin=spin, mothers=list(mothers),
                          is_loop=loop, pdg_code=81 if spin == 2 else 21,
                          coupling=list(coupling), number_external=external,
                          state='incoming')
            result = Mock()
            result.get.side_effect = values.__getitem__
            result.get_aloha_info.return_value = (
                ['FFV1'], ['L%d' % loop_leg] if loop else [], outgoing)
            result.get_loop_mother.return_value = next(
                (m for m in mothers if m.get('is_loop')), None)
            return result

        charged = base_objects.FLV_Coupling()
        charged.set('name', 'FLV_CC')
        charged.set('flavors', {(1, 2, 0): 'GC_12', (2, 3, 0): 'GC_23'})
        neutral = base_objects.FLV_Coupling()
        neutral.set('name', 'FLV_Z')
        neutral.set('flavors', {(1, 1, 0): 'GC_D', (2, 2, 0): 'GC_U'})
        cut = wf(-1)
        boson = wf(1, spin=3, loop=False)
        external = wf(2, loop=False, external=2)
        # This attached tree inherits a misleading number_external=1.
        attached = wf(5, mothers=(external, boson), loop=False,
                      coupling=(charged,), outgoing=1)
        prefix = wf(3, mothers=(cut, boson), coupling=(neutral,))
        middle = wf(4, spin=3, mothers=(prefix, external), outgoing=3)
        final1 = wf(5, mothers=(middle, external), loop_leg=3)
        penultimate = wf(6, mothers=(middle, attached), loop_leg=3)
        final2 = wf(7, mothers=(penultimate, boson), coupling=(charged,),
                    outgoing=1, loop_leg=2)

        def lamp(final, number):
            result = Mock()
            amplitude = Mock()
            amplitude.get.return_value = number
            chain = ([cut, prefix, middle, final] if number == 1 else
                     [cut, prefix, middle, penultimate, final])
            values = dict(wavefunctions=chain,
                          coupling=[c for w in chain[1:] for c in w.get('coupling')], loop_group_id=number,
                          loopsymmetryfactor=1, multiplier=1,
                          amplitudes=[amplitude])
            result.get.side_effect = values.__getitem__
            result.get_starting_loop_wavefunction.return_value = cut
            result.get_final_loop_wavefunction.return_value = final
            result.get_analytic_info.return_value = 2
            result.get_lcut_size.return_value = 4
            return result

        lamps = [lamp(final1, 1), lamp(final2, 2)]
        model = base_objects.Model({'merged_particles': {81: [1, 2, 3, 4]}})
        default = helas_call_writers.FortranUFOHelasCallWriter(model)
        first = default._resolve_nonoptimized_loop_couplings(lamps[0])[0]
        second = default._resolve_nonoptimized_loop_couplings(lamps[1])[0]
        self.assertIn('FLAVOR(2)', first[0])
        self.assertIn('GET_FLV_PARTNER(FLV_CC,FLAVOR(2),.TRUE.)', second[0])
        self.assertNotIn('FLAVOR(1)', second[0])
        self.assertIn('MP_GET_FLV_COUPLING_VALUE', second[1])

        diagrams = []
        for number, loopamp in enumerate(lamps):
            diagram = Mock()
            # The second diagram owns no copy of its shared prefix.
            diagram.get.side_effect = dict(number=number,
                loop_wavefunctions=[prefix, middle, final1] if number == 0
                                   else [penultimate, final2]).__getitem__
            diagram.get_loop_amplitudes.return_value = [loopamp]
            diagrams.append(diagram)
        matrix = Mock(spec=loop_helas_objects.LoopHelasMatrixElement)
        process = Mock()
        process.get.return_value = True
        matrix.get.side_effect = dict(processes=[process]).__getitem__
        matrix.get_loop_diagrams.return_value = diagrams
        optimized = helas_call_writers.FortranUFOHelasCallWriterOptimized(model)
        with patch.object(optimized, '_flavor_mask_prefix', return_value=''), \
             patch.object(optimized, 'get_wavefunction_call',
                          side_effect=lambda w: 'STEP%d' % w.get('number')):
            calls, unused = optimized.get_coef_construction_calls(matrix)
        first_seed = calls.index('LOOP_FLAVOR(-1)=W(2)%%FLV_INDEX')
        second_seed = calls.index('LOOP_FLAVOR(-1)='
            'GET_FLV_PARTNER(FLV_CC,W(5)%%FLV_INDEX,.TRUE.)')
        self.assertEqual(calls[first_seed + 1:first_seed + 4],
                         ['STEP3', 'STEP4', 'STEP5'])
        self.assertEqual(calls[second_seed + 1:second_seed + 5],
                         ['STEP3', 'STEP4', 'STEP6', 'STEP7'])
        self.assertIn('CREATE_LOOP_COEFS', calls[first_seed + 4])
        self.assertIn('CREATE_LOOP_COEFS', calls[second_seed + 5])
        # Each seeded chain covers its diagram's own wavefunctions, so they
        # are built once, by the rebuild: a repeated terminal producer
        # would disable the MP and DP terminal updaters.
        self.assertEqual([call for call in calls if call.startswith('STEP')],
                         ['STEP3', 'STEP4', 'STEP5',
                          'STEP3', 'STEP4', 'STEP6', 'STEP7'])

        # Without a seed, the merged cut's slot holds what an earlier
        # amplitude left there, and FLV_Z of the prefix reads it: refused.
        unseeded = lambda lamp, *args: (None if lamp is lamps[1]
                                        else 'W(2)%%FLV_INDEX')
        with patch.object(optimized, '_flavor_mask_prefix', return_value=''), \
             patch.object(optimized, '_open_loop_flavor_seed',
                          side_effect=unseeded), \
             patch.object(optimized, 'get_wavefunction_call',
                          side_effect=lambda w: 'STEP%d' % w.get('number')):
            self.assertRaisesRegex(
                MadGraph5Error, 'Loop wavefunction 3 reads the flavour of the '
                'merged L-cut -1', optimized.get_coef_construction_calls,
                matrix)
        # An amplitude without a seed keeps the diagram's own construction.
        with patch.object(optimized, '_flavor_mask_prefix', return_value=''), \
             patch.object(optimized, '_open_loop_flavor_seed',
                          side_effect=unseeded), \
             patch.object(optimized, '_check_loop_cut_flavor_is_set'), \
             patch.object(optimized, 'get_wavefunction_call',
                          side_effect=lambda w: 'STEP%d' % w.get('number')):
            calls, unused = optimized.get_coef_construction_calls(matrix)
        self.assertEqual([call for call in calls if call.startswith('STEP')],
                         ['STEP3', 'STEP4', 'STEP5', 'STEP6', 'STEP7'])

    def test_seeded_chain_redoes_only_what_its_seed_changes(self):
        """WL and LOOP_FLAVOR are COMMON arrays: a seeded chain redoes a loop
        wavefunction only where its cut flavour changes the value left in its
        slot, and assigns the seed only when an emitted line reads it."""
        from unittest.mock import Mock

        def loop_wf(number, mother=None):
            values = dict(number=number, is_loop=True,
                          mothers=[] if mother is None else [mother])
            result = Mock()
            result.get.side_effect = values.__getitem__
            result.get_loop_mother.return_value = mother
            return result

        def call(number, mother, setup, coupling='GC_5'):
            return ('LOOP_FLAVOR(%d)=%s\n'
                    'CALL V(PL(0,%d),W(1),%s,PL(0,%d),COEFS)\n'
                    'CALL UPDATE_WL_1_1(WL(1,0,1,%d),4,COEFS,4,4,'
                    'WL(1,0,1,%d))' % (number, setup, mother, coupling,
                                       number, mother, number))

        cut = loop_wf(0)
        # The gluon vertex passes the cut flavour on without reading it; the
        # Z vertex reads it through its merged coupling.
        gluon, odd = loop_wf(1, cut), None
        z = loop_wf(2, gluon)
        # A boson-first prefix takes its flavour from an external fermion.
        boson = loop_wf(3, cut)
        closing = loop_wf(4, boson)
        # A call reading another loop slot than its mother's is redone.
        odd = loop_wf(5, gluon)
        calls = {
            1: call(1, 0, 'LOOP_FLAVOR(0)'),
            2: call(2, 1, 'LOOP_FLAVOR(1)', 'GET_FLV_COUPLING_VALUE(FLV_Z,'
                    'LOOP_FLAVOR(1),LOOP_FLAVOR(1))'),
            3: call(3, 0, '0'),
            4: call(4, 3, 'W(2)%%FLV_INDEX'),
            5: call(5, 1, 'LOOP_FLAVOR(2)')}
        text = lambda lwf: calls[lwf.get('number')]
        setup = lambda lwf: text(lwf).split('\n')[0]
        seed = lambda value: 'LOOP_FLAVOR(0)=%s' % value

        state = helas_call_writers.LoopWavefunctionState(text)
        self.assertEqual(state.rebuild(0, 'S1', [gluon, z], text),
                         [seed('S1'), calls[1], calls[2]])
        self.assertEqual(state.rebuild(0, 'S1', [gluon, z], text), [])
        # Another seed: the gluon vertex keeps its polynomial and only takes
        # the new flavour, for the Z vertex that reads it.
        self.assertEqual(state.rebuild(0, 'S2', [gluon, z], text),
                         [seed('S2'), setup(gluon), calls[2]])
        # A chain that reads no flavour needs neither the seed nor a redo.
        self.assertEqual(state.rebuild(0, 'S1', [gluon], text), [])
        self.assertEqual(state.rebuild(0, 'S2', [gluon, z], text), [])
        self.assertEqual(state.rebuild(0, 'S1', [boson, closing], text),
                         [calls[3], calls[4]])
        self.assertEqual(state.rebuild(0, 'S2', [boson, closing], text), [])
        # An unknown call is always redone, after what it reads.
        self.assertEqual(state.rebuild(0, 'S2', [gluon, odd], text),
                         [calls[5]])
        self.assertEqual(state.rebuild(0, 'S2', [gluon, odd], text),
                         [calls[5]])
        # A chain not hanging from the cut is redone from the seed.
        self.assertEqual(state.rebuild(0, 'S1', [z], text),
                         [seed('S1'), calls[2]])

        # A diagram's own construction runs with whatever seed is left.
        state = helas_call_writers.LoopWavefunctionState(text)
        state.record(gluon)
        state.record(z)
        self.assertEqual(state.rebuild(0, 'S1', [gluon, z], text),
                         [seed('S1'), setup(gluon), calls[2]])
        state.record(gluon)
        self.assertEqual(state.rebuild(0, 'S1', [gluon, z], text), [])

    def test_every_loop_wavefunction_read_is_emitted_first(self):
        """A seeded rebuild skips only what earlier lines really computed:
        a diagram whose own wavefunctions are all rebuilt records them as
        it emits them, and its terminal updaters stay."""
        from unittest.mock import Mock, patch
        from madgraph.loop import loop_helas_objects

        def wf(number, mothers=(), loop=True, spin=2):
            values = dict(number=number, mothers=list(mothers), is_loop=loop,
                          spin=spin, pdg_code=81 if spin == 2 else 21)
            result = Mock()
            result.get.side_effect = values.__getitem__
            result.get_loop_mother.return_value = next(
                (m for m in mothers if m.get('is_loop')), None)
            return result

        # Two diagrams hang from one merged-quark cut.  The first chain reads
        # the cut flavour at once; the second is boson first, as in
        # z > q q~ g, and takes its flavour from an external fermion.
        cut = wf(0)
        ext5, ext2 = wf(5, loop=False), wf(2, loop=False)
        a = wf(1, (cut, ext5))
        b = wf(2, (a, ext5), spin=3)
        g = wf(3, (cut, ext2), spin=3)
        c = wf(4, (g, ext2))
        update = ('CALL %%(proc_prefix)sUPDATE_WL_%d_%d(WL(1,0,1,%d),4,COEFS,'
                  '4,4,WL(1,0,1,%d))')
        calls = {
            1: 'LOOP_FLAVOR(1)=LOOP_FLAVOR(0)\n'
               'CALL FFV2L2_1(PL(0,0),W(1),GET_FLV_COUPLING_VALUE(FLV_3,'
               'LOOP_FLAVOR(0),LOOP_FLAVOR(0)),ZERO,ZERO,PL(0,1),COEFS)\n' +
               update % (0, 1, 0, 1),
            2: 'LOOP_FLAVOR(2)=0\n'
               'CALL FFV1L2P0_3(PL(0,1),W(3),GC_5,ZERO,ZERO,PL(0,2),COEFS)\n' +
               update % (1, 0, 1, 2),
            3: 'LOOP_FLAVOR(3)=0\n'
               'CALL FFV1L1P0_3(PL(0,0),W(2),GC_5,ZERO,ZERO,PL(0,3),COEFS)\n' +
               update % (0, 0, 0, 3),
            4: 'LOOP_FLAVOR(4)=W(2)%%FLV_INDEX\n'
               'CALL FFV1L3_2(PL(0,3),W(2),GC_5,ZERO,ZERO,PL(0,4),COEFS)\n' +
               update % (0, 1, 3, 4)}
        seeds = {2: 'W(5)%%FLV_INDEX', 4: 'W(2)%%FLV_INDEX'}

        def lamp(final, number):
            result = Mock()
            amplitude = Mock()
            amplitude.get.return_value = number
            values = dict(loop_group_id=number, loopsymmetryfactor=1,
                          multiplier=1, amplitudes=[amplitude])
            result.get.side_effect = values.__getitem__
            result.get_starting_loop_wavefunction.return_value = cut
            result.get_final_loop_wavefunction.return_value = final
            result.get_analytic_info.return_value = 1
            result.get_lcut_size.return_value = 4
            return result

        diagrams = []
        for number, (final, own) in enumerate(((b, [a, b]), (c, [g, c])), 1):
            diagram = Mock()
            diagram.get.side_effect = dict(
                number=number, loop_wavefunctions=own).__getitem__
            diagram.get_loop_amplitudes.return_value = [lamp(final, number)]
            diagrams.append(diagram)
        matrix = Mock(spec=loop_helas_objects.LoopHelasMatrixElement)
        process = Mock()
        process.get.return_value = True
        matrix.get.side_effect = dict(processes=[process]).__getitem__
        matrix.get_loop_diagrams.return_value = diagrams

        model = base_objects.Model({'merged_particles': {81: [1, 2, 3, 4]}})
        writer = helas_call_writers.FortranUFOHelasCallWriterOptimized(model)
        terminal = {2: dict(loop_mother_rank=1, vertex_rank=0,
                            loop_mother_number=1, lcut_size=4, in_size=4,
                            out_size=4, out=2),
                    4: dict(loop_mother_rank=0, vertex_rank=1,
                            loop_mother_number=3, lcut_size=4, in_size=4,
                            out_size=4, out=4)}
        with patch.object(writer, '_flavor_mask_prefix', return_value=''), \
             patch.object(writer, '_open_loop_flavor_seed',
                          side_effect=lambda lamp, *args: seeds[
                              lamp.get_final_loop_wavefunction().get('number')]), \
             patch.object(writer, 'get_wavefunction_call',
                          side_effect=lambda w: calls[w.get('number')]):
            lines = '\n'.join(writer.get_coef_construction_calls(
                matrix, terminal_wavefunctions=terminal)[0]).split('\n')

        written = {0}
        for line in lines:
            for read in re.findall(r'(?:UPDATE_WL_\d_\d|TERMINAL_WL_\d_\d|'
                                   r'CREATE_LOOP_COEFS)\(WL\(1,0,1,(\d+)\)', line):
                self.assertIn(int(read), written, line)
            written.update(int(out) for out in
                           re.findall(r',WL\(1,0,1,(\d+)\)[,)]', line))
        # Each wavefunction is built once, its terminal producer included.
        for number in (1, 2, 3, 4):
            self.assertEqual(sum(bool(re.search(
                r',WL\(1,0,1,%d\)[,)]' % number, line)) for line in lines), 1)
        self.assertEqual(sum('TERMINAL_WL_' in line for line in lines), 2)
        self.assertEqual(lines.count('LOOP_FLAVOR(0)=W(5)%%FLV_INDEX'), 1)

    def test_update_carries_the_guard_of_its_vertex(self):
        """Both statements of an optimized loop wavefunction run for the
        rows of its guard, and a reader's rows lie within its writer's."""
        from unittest.mock import patch

        writer = helas_call_writers.FortranUFOHelasCallWriter(
            base_objects.Model())
        writer.use_flavor_mask = True
        writer.me_n_flavors = 3
        writer.use_direct_flavor_mask = True
        writer.direct_flavor_index = 'ACTIVE_VIRTUAL_FLAVOR_INDEX'
        parent = helas_call_writers.FortranUFOHelasCallWriter.__mro__[1]
        two_rows = {'number': 4, 'flavor_mask': 0b101}
        all_rows = {'number': 5, 'flavor_mask': 0b111}
        unmasked = {'number': 6}
        guard = writer._flavor_mask_prefix(two_rows, 'wf')
        self.assertTrue(guard.startswith('IF ((ACTIVE_VIRTUAL_FLAVOR_INDEX'))
        with patch.object(parent, 'get_wavefunction_call',
                          return_value='CALL V(COEFS)\n'
                                       'CALL UPDATE_WL_1_1(WL(1,0,1,3))'):
            self.assertEqual(writer.get_wavefunction_call(two_rows),
                             guard + 'CALL V(COEFS)\n' +
                             guard + 'CALL UPDATE_WL_1_1(WL(1,0,1,3))')
            self.assertEqual(writer.get_wavefunction_call(all_rows),
                             'CALL V(COEFS)\nCALL UPDATE_WL_1_1(WL(1,0,1,3))')

        within = writer._flavor_rows_within
        self.assertTrue(within(two_rows, all_rows))
        self.assertTrue(within(two_rows, unmasked))
        self.assertTrue(within(all_rows, unmasked))
        self.assertFalse(within(all_rows, two_rows))
        self.assertFalse(within(unmasked, two_rows))
        self.assertFalse(within({'flavor_mask': 0b010}, two_rows))
        # Only the active rows of a trimmed virtual count.
        writer.me_active_flavor_mask = 0b101
        self.assertTrue(within(all_rows, two_rows))
        writer.use_flavor_mask = False
        self.assertTrue(within(unmasked, {'flavor_mask': 0b010}))

    @staticmethod
    def chain_wavefunction(number, spin, pdg, mothers=(), loop=True,
                           coupling=(), tags=(), outgoing=0):
        from unittest.mock import Mock
        values = dict(number=number, spin=spin, pdg_code=pdg,
                      mothers=list(mothers), is_loop=loop,
                      coupling=list(coupling), state='outgoing',
                      number_external=number)
        result = Mock()
        result.get.side_effect = values.__getitem__
        result.get_aloha_info.return_value = (['FFV2'], list(tags), outgoing)
        result.get_loop_mother.return_value = next(
            (mother for mother in mothers if mother.get('is_loop')), None)
        return result

    def test_cut_outside_the_merged_particles_has_flavor_index_one(self):
        """K19: a top loop starting at an external Z.

        In the grouped z > q q~ [virt=QED] with q = d u b, the top cut of a
        top-W loop meets the external Z first, so no external fermion fixes
        its flavour there.  The top is not merged: its index is 1 in the
        W t q coupling of the next vertex.  Reading the cut's LOOP_FLAVOR
        slot took the seed an earlier diagram left there instead, 0 for the
        b row, and the loop was lost.
        """
        from unittest.mock import Mock, patch

        wf = self.chain_wavefunction
        wtq = base_objects.FLV_Coupling()
        wtq.set('name', 'FLV_6')
        wtq.set('flavors', {(1, 3, 0): 'GC_124'})
        # MadLoop's cuts and their loop lines carry negative PDG codes.
        cut = wf(0, 2, -6)
        z_boson = wf(1, 3, 23, loop=False)
        quark = wf(2, 2, 81, loop=False)
        top = wf(16, 2, -6, mothers=(cut, z_boson), coupling=('GC_69', 'GC_76'),
                 tags=('L1',), outgoing=2)
        w_boson = wf(17, 3, 24, mothers=(top, quark), coupling=(wtq,),
                     tags=('L1',), outgoing=3)
        amplitude = Mock()
        amplitude.get.side_effect = dict(
            wavefunctions=[cut, top, w_boson],
            coupling=['GC_69', 'GC_76', wtq]).__getitem__
        amplitude.get_starting_loop_wavefunction.return_value = cut
        amplitude.get_final_loop_wavefunction.return_value = w_boson
        grouped = base_objects.Model({'merged_particles': {81: [1, 2, 5]}})

        optimized = helas_call_writers.FortranUFOHelasCallWriterOptimized(
            grouped)
        self.assertEqual(optimized._loop_flavor_source(top), ('1', 1, 2))
        self.assertEqual(optimized._loop_flavor_source(w_boson),
                         ('LOOP_FLAVOR(16)', 1, 3))
        parent = helas_call_writers.FortranUFOHelasCallWriter
        with patch.object(parent, 'get_wavefunction_call',
                          return_value='CALL FFV2(PL(0,0),FLV_6,COEFS)'):
            self.assertTrue(optimized.get_wavefunction_call(top).startswith(
                'LOOP_FLAVOR(16)=1\n'))
            self.assertIn('GET_FLV_COUPLING_VALUE(FLV_6,LOOP_FLAVOR(16),'
                          'GET_FLV_PARTNER(FLV_6,LOOP_FLAVOR(16),.FALSE.))',
                          optimized.get_wavefunction_call(w_boson))
        # Nothing to check: no seed, and no merged cut.
        optimized._check_loop_cut_flavor_is_set(amplitude)

        default = helas_call_writers.FortranUFOHelasCallWriter(grouped)
        resolved = default._resolve_nonoptimized_loop_couplings(amplitude)
        self.assertEqual([dp for dp, mp in resolved], [
            'GC_69', 'GC_76',
            'GET_FLV_COUPLING_VALUE(FLV_6,1,GET_FLV_PARTNER(FLV_6,1,.FALSE.))'])
        self.assertEqual(resolved[2][1],
            'MP_GET_FLV_COUPLING_VALUE(FLV_6,1,GET_FLV_PARTNER(FLV_6,1,.FALSE.))')

        # A merged cut keeps its slot, which its amplitude seeds; a model
        # without merged particles keeps the code it always had.
        merged_cut = wf(0, 2, -81)
        merged_top = wf(16, 2, -81, mothers=(merged_cut, z_boson),
                        tags=('L1',), outgoing=2)
        self.assertEqual(optimized._loop_flavor_source(merged_top),
                         ('LOOP_FLAVOR(0)', 1, 2))
        ungrouped = helas_call_writers.FortranUFOHelasCallWriterOptimized(
            base_objects.Model())
        self.assertEqual(ungrouped._loop_flavor_source(top),
                         ('LOOP_FLAVOR(0)', 1, 2))

    def test_loop_numerator_cut_outside_the_merged_particles(self):
        """The C++ loop numerator has the same rule (K19): its flavours count
        from 0, and only a merged cut takes the flavour LF0 of its closings."""
        from types import SimpleNamespace
        from madmatrix import loop_numerator

        wf = self.chain_wavefunction
        z_boson, quark = wf(1, 3, 23, loop=False), wf(2, 2, 81, loop=False)
        wtq = SimpleNamespace(get=dict(name='FLV_6').get)

        def flavours(cut_pdg, model):
            cut = wf(0, 2, cut_pdg)
            first = wf(16, 2, cut_pdg, mothers=(cut, z_boson))
            boson = wf(17, 3, 24, mothers=(first, quark))
            writer = object.__new__(loop_numerator.LoopNumeratorWriter)
            writer.model = model
            writer.flv_index = {'FLV_6': 3}.get
            writer.nodes = {
                16: SimpleNamespace(number=16, wf=first, loop_leg=1, outgoing=2,
                                    spin=2, flavour_couplings=[]),
                17: SimpleNamespace(number=17, wf=boson, loop_leg=1, outgoing=3,
                                    spin=3, flavour_couplings=[wtq])}
            return [writer.node_flavours(writer.nodes[n]) for n in (16, 17)]

        grouped = base_objects.Model({'merged_particles': {81: [1, 2, 5]}})
        top = 'loop::flv_splat( 0 )'
        self.assertEqual(flavours(-6, grouped), [
            (top, top, top, False),
            (top, 'partner1( 3, %s )' % top, '-1', False)])
        for cut_pdg, model in ((-81, grouped), (-6, base_objects.Model())):
            self.assertEqual(flavours(cut_pdg, model), [
                ('LF0', 'LF0', 'LF0', True),
                ('LF0', 'partner1( 3, LF0 )', '-1', True)])

    def test_unseeded_merged_cut_flavor_is_never_read(self):
        """A merged cut whose closing segment sets no seed keeps what an
        earlier amplitude left in its slot: a loop wavefunction carrying its
        flavour into a merged coupling or a forbidden-flavour condition is
        refused."""
        from unittest.mock import Mock, patch

        wf = self.chain_wavefunction
        flv = base_objects.FLV_Coupling()
        flv.set('name', 'FLV_W')
        flv.set('flavors', {(1, 2, 0): 'GC_12'})
        grouped = base_objects.Model({'merged_particles': {81: [1, 2, 5]}})
        writer = helas_call_writers.FortranUFOHelasCallWriterOptimized(grouped)
        gluon = wf(1, 3, 21, loop=False)
        quark = wf(2, 2, 81, loop=False)

        def amplitude(cut_pdg, first_mothers, first_coupling=('GC_11',)):
            cut = wf(0, 2, cut_pdg)
            first = wf(3, 2, cut_pdg, mothers=[cut if m is None else m
                                               for m in first_mothers],
                       coupling=first_coupling, tags=('L1',), outgoing=2)
            boson = wf(4, 3, 24, mothers=(first, quark), coupling=(flv,),
                       tags=('L1',), outgoing=3)
            result = Mock()
            result.get_starting_loop_wavefunction.return_value = cut
            result.get_final_loop_wavefunction.return_value = boson
            return result

        # The cut's flavour flows through a gluon vertex into FLV_W.
        self.assertRaisesRegex(
            MadGraph5Error, 'Loop wavefunction 4 reads the flavour of the '
            'merged L-cut 0 \\(particle -81\\)',
            writer._check_loop_cut_flavor_is_set,
            amplitude(-81, (None, gluon)))
        # Read at once by a merged coupling of the first vertex.
        self.assertRaisesRegex(
            MadGraph5Error, 'Loop wavefunction 3 reads',
            writer._check_loop_cut_flavor_is_set,
            amplitude(-81, (None, gluon), (flv,)))
        # An external fermion at the first vertex fixes the flavour, and a
        # cut that is not merged has a known one.
        writer._check_loop_cut_flavor_is_set(amplitude(-81, (None, quark)))
        writer._check_loop_cut_flavor_is_set(amplitude(-6, (None, gluon)))
        # A forbidden-flavour condition reads it too.
        writer.forbidden_loop_flavors = {81: (5,)}
        chain = amplitude(-81, (None, gluon))
        chain.get_final_loop_wavefunction.return_value = \
            chain.get_final_loop_wavefunction().get('mothers')[0]
        self.assertRaisesRegex(
            MadGraph5Error, 'Loop wavefunction 3 reads',
            writer._check_loop_cut_flavor_is_set, chain)
        # The default output applies the same rule: there the condition
        # would otherwise be dropped without a word.
        default = helas_call_writers.FortranUFOHelasCallWriter(grouped)
        default.forbidden_loop_flavors = {81: (5,)}
        chain.get.side_effect = dict(
            wavefunctions=[chain.get_starting_loop_wavefunction(),
                           chain.get_final_loop_wavefunction()],
            coupling=['GC_11']).__getitem__
        with patch.object(default, '_open_loop_flavor_seed',
                          return_value=None):
            self.assertRaisesRegex(
                MadGraph5Error, 'Loop wavefunction 3 reads',
                default._resolve_nonoptimized_loop_couplings, chain)
        # Without merged particles there is nothing to check.
        helas_call_writers.FortranUFOHelasCallWriterOptimized(
            base_objects.Model())._check_loop_cut_flavor_is_set(
                amplitude(-81, (None, gluon)))


class HelasModelTestSetup(unittest.TestCase):
    """Test class for the HelasModel object"""

    mymodel = helas_call_writers.HelasCallWriter()
    mybasemodel = base_objects.Model()

    def setUp(self):

        # Set up model

        mypartlist = base_objects.ParticleList()
        myinterlist = base_objects.InteractionList()

        # A gluon
        mypartlist.append(base_objects.Particle({'name':'g',
                      'antiname':'g',
                      'spin':3,
                      'color':8,
                      'mass':'zero',
                      'width':'zero',
                      'texname':'g',
                      'antitexname':'g',
                      'line':'curly',
                      'charge':0.,
                      'pdg_code':21,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':True}))

        g = mypartlist[len(mypartlist) - 1]

        # A quark U and its antiparticle
        mypartlist.append(base_objects.Particle({'name':'u',
                      'antiname':'u~',
                      'spin':2,
                      'color':3,
                      'mass':'mu',
                      'width':'zero',
                      'texname':'u',
                      'antitexname':'\bar u',
                      'line':'straight',
                      'charge':2. / 3.,
                      'pdg_code':2,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':False}))
        u = mypartlist[len(mypartlist) - 1]
        antiu = copy.copy(u)
        antiu.set('is_part', False)

        # A quark D and its antiparticle
        mypartlist.append(base_objects.Particle({'name':'d',
                      'antiname':'d~',
                      'spin':2,
                      'color':3,
                      'mass':'mu',
                      'width':'zero',
                      'texname':'d',
                      'antitexname':'\bar d',
                      'line':'straight',
                      'charge':-1. / 3.,
                      'pdg_code':1,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':False}))
        d = mypartlist[len(mypartlist) - 1]
        antid = copy.copy(d)
        antid.set('is_part', False)

        # A electron and positron
        mypartlist.append(base_objects.Particle({'name':'e+',
                      'antiname':'e-',
                      'spin':2,
                      'color':1,
                      'mass':'me',
                      'width':'zero',
                      'texname':'e^+',
                      'antitexname':'e^-',
                      'line':'straight',
                      'charge':-1.,
                      'pdg_code':11,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':False}))
        eminus = mypartlist[len(mypartlist) - 1]
        eplus = copy.copy(eminus)
        eplus.set('is_part', False)

        # A photon
        mypartlist.append(base_objects.Particle({'name':'a',
                      'antiname':'a',
                      'spin':3,
                      'color':1,
                      'mass':'zero',
                      'width':'zero',
                      'texname':r'\gamma',
                      'antitexname':r'\gamma',
                      'line':'wavy',
                      'charge':0.,
                      'pdg_code':22,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':True}))
        a = mypartlist[len(mypartlist) - 1]

        # A T particle
        mypartlist.append(base_objects.Particle({'name':'T1',
                      'antiname':'T1',
                      'spin':5,
                      'color':1,
                      'mass':'zero',
                      'width':'zero',
                      'texname':'T',
                      'antitexname':'T',
                      'line':'double',
                      'charge':0.,
                      'pdg_code':8000002,
                      'propagating':False,
                      'is_part':True,
                      'self_antipart':True}))
        T1 = mypartlist[len(mypartlist) - 1]

        # A U squark and its antiparticle
        mypartlist.append(base_objects.Particle({'name':'su',
                      'antiname':'su~',
                      'spin':1,
                      'color':3,
                      'mass':'Musq2',
                      'width':'Wusq2',
                      'texname':'\tilde u',
                      'antitexname':'\bar {\tilde u}',
                      'line':'dashed',
                      'charge':2. / 3.,
                      'pdg_code':1000002,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':False}))
        su = mypartlist[len(mypartlist) - 1]
        antisu = copy.copy(su)
        antisu.set('is_part', False)

        # A E slepton and its antiparticle
        mypartlist.append(base_objects.Particle({'name':'sl2-',
                      'antiname':'sl2+',
                      'spin':1,
                      'color':1,
                      'mass':'Msl2',
                      'width':'Wsl2',
                      'texname':'\tilde e^-',
                      'antitexname':'\tilde e^+',
                      'line':'dashed',
                      'charge':1.,
                      'pdg_code':1000011,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':False}))
        seminus = mypartlist[len(mypartlist) - 1]
        seplus = copy.copy(seminus)
        seplus.set('is_part', False)

        # A neutralino
        mypartlist.append(base_objects.Particle({'name':'n1',
                      'antiname':'n1',
                      'spin':2,
                      'color':1,
                      'mass':'Mneu1',
                      'width':'Wneu1',
                      'texname':r'\chi_0^1',
                      'antitexname':r'\chi_0^1',
                      'line':'straight',
                      'charge':0.,
                      'pdg_code':1000022,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':True}))
        n1 = mypartlist[len(mypartlist) - 1]

        # W+ and W-
        mypartlist.append(base_objects.Particle({'name':'W+',
                      'antiname':'W-',
                      'spin':3,
                      'color':1,
                      'mass':'wmas',
                      'width':'wwid',
                      'texname':'W^+',
                      'antitexname':'W^-',
                      'line':'wavy',
                      'charge':1.,
                      'pdg_code':24,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':False}))
        wplus = mypartlist[len(mypartlist) - 1]
        wminus = copy.copy(u)
        wminus.set('is_part', False)

        # Z
        mypartlist.append(base_objects.Particle({'name':'Z',
                      'antiname':'Z',
                      'spin':3,
                      'color':1,
                      'mass':'zmas',
                      'width':'zwid',
                      'texname':'Z',
                      'antitexname':'Z',
                      'line':'wavy',
                      'charge':1.,
                      'pdg_code':23,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':True}))
        z = mypartlist[len(mypartlist) - 1]

        # Gluon and photon couplings to quarks
        myinterlist.append(base_objects.Interaction({
                      'id': 3,
                      'particles': base_objects.ParticleList(\
                                            [u, \
                                             antiu, \
                                             g]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'GG'},
                      'orders':{'QCD':1}}))

        myinterlist.append(base_objects.Interaction({
                      'id': 4,
                      'particles': base_objects.ParticleList(\
                                            [d, \
                                             antid, \
                                             a]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'MGVX15'},
                      'orders':{'QED':1}}))

        myinterlist.append(base_objects.Interaction({
                      'id': 10,
                      'particles': base_objects.ParticleList(\
                                            [d, \
                                             antid, \
                                             g]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'GG'},
                      'orders':{'QCD':1}}))

        myinterlist.append(base_objects.Interaction({
                      'id': 11,
                      'particles': base_objects.ParticleList(\
                                            [u, \
                                             antiu, \
                                             a]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'MGVX15'},
                      'orders':{'QED':1}}))

        # Tgg coupling
        myinterlist.append(base_objects.Interaction({
                      'id': 5,
                      'particles': base_objects.ParticleList(\
                                            [g, \
                                             g, \
                                             T1]),
                      'color': [],
                      'lorentz':['A'],
                      'couplings':{(0, 0):'MGVX2'},
                      'orders':{'QCD':1}}))


        # ggg coupling
        myinterlist.append(base_objects.Interaction({
                      'id': 15,
                      'particles': base_objects.ParticleList(\
                                            [g, \
                                             g, \
                                             g]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'MGVX1'},
                      'orders':{'QCD':1}}))

        # Coupling of e to gamma
        myinterlist.append(base_objects.Interaction({
                      'id': 7,
                      'particles': base_objects.ParticleList(\
                                            [eminus, \
                                             eplus, \
                                             a]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'MGVX12'},
                      'orders':{'QED':1}}))

        # Gluon coupling to su
        myinterlist.append(base_objects.Interaction({
                      'id': 105,
                      'particles': base_objects.ParticleList(\
                                            [g, \
                                             su, \
                                             antisu]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'MGVX74'},
                      'orders':{'QCD':1}}))

        # Coupling of n1 to u and su
        myinterlist.append(base_objects.Interaction({
                      'id': 101,
                      'particles': base_objects.ParticleList(\
                                            [n1, \
                                             u, \
                                             antisu]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'MGVX570'},
                      'orders':{'QED':1}}))

        myinterlist.append(base_objects.Interaction({
                      'id': 102,
                      'particles': base_objects.ParticleList(\
                                            [antiu, \
                                             n1, \
                                             su]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'MGVX575'},
                      'orders':{'QED':1}}))

        # Coupling of n1 to e and se
        myinterlist.append(base_objects.Interaction({
                      'id': 103,
                      'particles': base_objects.ParticleList(\
                                            [n1, \
                                             eminus, \
                                             seplus]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'MGVX350'},
                      'orders':{'QED':1}}))

        myinterlist.append(base_objects.Interaction({
                      'id': 104,
                      'particles': base_objects.ParticleList(\
                                            [eplus, \
                                             n1, \
                                             seminus]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'MGVX494'},
                      'orders':{'QED':1}}))

        # Coupling of n1 to z
        myinterlist.append(base_objects.Interaction({
                      'id': 106,
                      'particles': base_objects.ParticleList(\
                                            [n1, \
                                             n1,
                                             z]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'GZN11'},
                      'orders':{'QED':1}}))

        # g-gamma-su-subar coupling
        myinterlist.append(base_objects.Interaction({
                      'id': 100,
                      'particles': base_objects.ParticleList(\
                                            [a,
                                             g,
                                             su,
                                             antisu]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'MGVX89'},
                      'orders':{'QED':1, 'QCD':1}}))

        # w+w-w+w- coupling
        myinterlist.append(base_objects.Interaction({
                      'id': 8,
                      'particles': base_objects.ParticleList(\
                                            [wplus,
                                             wminus,
                                             wplus,
                                             wminus]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'MGVX6'},
                      'orders':{'QED':2}}))

        # w+w-zz coupling
        myinterlist.append(base_objects.Interaction({
                      'id': 9,
                      'particles': base_objects.ParticleList(\
                                            [wplus,
                                             wminus,
                                             z,
                                             z]),
                      'color': [],
                      'lorentz':[''],
                      'couplings':{(0, 0):'MGVX8'},
                      'orders':{'QED':2}}))


        self.mybasemodel.set('particles', mypartlist)
        self.mybasemodel.set('interactions', myinterlist)
        self.mybasemodel.set('name', 'sm')
        self.mymodel.set('model', self.mybasemodel)

#===============================================================================
# HelasModelTest
#===============================================================================
class HelasModelTest(HelasModelTestSetup):
    """Test class for the HelasModel object"""

    def test_setget_helas_model_correct(self):
        """Test correct HelasModel object get and set"""

        self.assertEqual(self.mymodel.get_model_name(), 'sm')

    def test_setget_helas_model_error(self):
        """Test error raising in HelasModel object get and set"""

        mymodel = helas_call_writers.HelasCallWriter()
        not_a_string = 1.

        # General
        self.assertRaises(AssertionError,
                          mymodel.get,
                          not_a_string)
        self.assertRaises(helas_call_writers.HelasCallWriter.PhysicsObjectError,
                          mymodel.get,
                          'wrong_key')
        self.assertRaises(AssertionError,
                          mymodel.set,
                          not_a_string, None)
        self.assertRaises(helas_call_writers.HelasCallWriter.PhysicsObjectError,
                          mymodel.set,
                          'wrong_subclass', None)
        # add_wavefunction and add_amplitude
        self.assertRaises(AssertionError,
                          mymodel.add_wavefunction,
                          'wrong_subclass', None)
        self.assertRaises(AssertionError,
                          mymodel.add_wavefunction,
                          (1, 2), "not_a_function")
        self.assertRaises(AssertionError,
                          mymodel.add_amplitude,
                          'wrong_subclass', None)
        self.assertRaises(AssertionError,
                          mymodel.add_amplitude,
                          (1, 2), "not_a_function")


#===============================================================================
# FortranHelasCallWriterTest
#===============================================================================
class FortranHelasCallWriterTest(HelasModelTestSetup):
    """Test class for the FortranHelasCallWriterTest object"""

    def test_generate_wavefunctions_and_amplitudes(self):
        """Test automatic generation of wavefunction and amplitude calls"""

        goal = [ \
            'CALL IXXXXX(P(0,4),me,NHEL(4),+1, FLAVOR(4),W(4))',
            'CALL OXXXXX(P(0,5),me,NHEL(5),-1, FLAVOR(5),W(5))',
            'CALL VXXXXX(P(0,3),zero,NHEL(3),-1,W(3))',
            'CALL FVOXXX(W(5),W(3),MGVX12,me,zero,W(4))',
            'CALL FVIXXX(W(4),W(3),MGVX12,me,zero,W(5))',
            'CALL JIOXXX(W(4),W(5),MGVX12,zero,zero,W(3))',
            'CALL IOVXXX(W(4),W(5),W(3),MGVX12,AMP(1))',
            'CALL VXXXXX(P(0,4),zero,NHEL(4),-1,W(4))',
            'CALL VXXXXX(P(0,5),zero,NHEL(5),-1,W(5))',
            'CALL TXXXXX(P(0,3),zero,NHEL(3),-1,W(3))',
            'CALL JVTAXX(W(5),W(3),MGVX2,zero,zero,W(4))',
            'CALL JVTAXX(W(4),W(3),MGVX2,zero,zero,W(5))',
            'CALL UVVAXX(W(4),W(5),MGVX2,zero,zero,W(3))',
            'CALL VVTAXX(W(4),W(5),W(3),MGVX2,zero,AMP(2))',
            'CALL VXXXXX(P(0,4),zero,NHEL(4),-1*IC(4),W(1,4))',
            'CALL VXXXXX(P(0,5),zero,NHEL(5),-1*IC(5),W(1,5))',
            'CALL SXXXXX(P(0,3),-1*IC(3),W(1,3))',
            'CALL SXXXXX(P(0,4),-1*IC(4),W(1,4))',
            'CALL JVSSXX(W(1,5),W(1,3),W(1,4),MGVX89,zero,zero,W(1,4))',
            'CALL JVSSXX(W(1,4),W(1,3),W(1,4),MGVX89,zero,zero,W(1,5))',
            'CALL HVVSXX(W(1,5),W(1,4),W(1,4),MGVX89,Musq2,Wusq2,W(1,3))',
            'CALL HVVSXX(W(1,5),W(1,4),W(1,3),MGVX89,Musq2,Wusq2,W(1,4))',
            'CALL VVSSXX(W(1,5),W(1,4),W(1,3),W(1,4),MGVX89,AMP(1))']

        myleglist = base_objects.LegList()

        myleglist.append(base_objects.Leg({'id':11,
                                           'number': 4,
                                           'state':False}))
        myleglist.append(base_objects.Leg({'id':-11,
                                           'number': 5,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':22,
                                           'number': 3,
                                         'state':False}))

        wfs = helas_objects.HelasWavefunctionList(\
            [ helas_objects.HelasWavefunction(leg, 7,
                                              self.mybasemodel) \
              for leg in myleglist ])

        fortran_model = helas_call_writers.FortranHelasCallWriter()

        goal_counter = 0

        for wf in wfs:
            self.assertEqual(fortran_model.get_wavefunction_call(wf),
                             goal[goal_counter])
            goal_counter = goal_counter + 1

        for wf in wfs:
            mothers = copy.copy(wfs)
            mothers.remove(wf)
            wf.set('mothers', mothers)
            if not wf.get('self_antipart'):
                wf.flip_part_antipart()
            self.assertEqual(fortran_model.get_wavefunction_call(wf),
                             goal[goal_counter])
            if not wf.get('self_antipart'):
                wf.flip_part_antipart()
            goal_counter = goal_counter + 1

        amplitude = helas_objects.HelasAmplitude({\
            'mothers': wfs,
            'number': 1})
        amplitude.set('interaction_id', 7, self.mybasemodel)

        self.assertEqual(fortran_model.get_amplitude_call(amplitude),
                         goal[goal_counter])
        goal_counter = goal_counter + 1

        myleglist = base_objects.LegList()

        myleglist.append(base_objects.Leg({'id':21,
                                           'number': 4,
                                           'state':False}))
        myleglist.append(base_objects.Leg({'id':21,
                                           'number': 5,
                                           'state':False}))
        myleglist.append(base_objects.Leg({'id': 8000002,
                                           'number': 3,
                                           'state':False}))

        wfs = helas_objects.HelasWavefunctionList(\
            [ helas_objects.HelasWavefunction(leg, 5,
                                              self.mybasemodel) \
              for leg in myleglist ])

        fortran_model = helas_call_writers.FortranHelasCallWriter()

        for wf in wfs:
            self.assertEqual(fortran_model.get_wavefunction_call(wf),
                             goal[goal_counter])
            goal_counter = goal_counter + 1

        for wf in wfs:
            mothers = copy.copy(wfs)
            mothers.remove(wf)
            wf.set('mothers', mothers)
            self.assertEqual(fortran_model.get_wavefunction_call(wf),
                             goal[goal_counter])
            goal_counter = goal_counter + 1

        amplitude = helas_objects.HelasAmplitude({\
            'mothers': wfs,
            'number': 2})
        amplitude.set('interaction_id', 5, self.mybasemodel)
        self.assertEqual(fortran_model.get_amplitude_call(amplitude),
                         goal[goal_counter])
        goal_counter = goal_counter + 1






    def test_w_and_z_amplitudes(self):
        """Test wavefunction and amplitude calls for W and Z"""

        goal = [ \
            'CALL JWWWXX(W(1,2),W(1,3),W(1,4),MGVX6,wmas,wwid,W(1,1))',
            'CALL JWWWXX(W(1,1),W(1,3),W(1,4),MGVX6,wmas,wwid,W(1,2))',
            'CALL JWWWXX(W(1,1),W(1,2),W(1,4),MGVX6,wmas,wwid,W(1,3))',
            'CALL JWWWXX(W(1,1),W(1,2),W(1,3),MGVX6,wmas,wwid,W(1,4))',
            '# Amplitude(s) for diagram number 1',
            'CALL WWWWXX(W(1,1),W(1,2),W(1,3),W(1,4),MGVX6,AMP(1))',
            'CALL JW3WXX(W(1,2),W(1,3),W(1,4),MGVX8,wmas,wwid,W(1,1))',
            'CALL JW3WXX(W(1,1),W(1,3),W(1,4),MGVX8,wmas,wwid,W(1,2))',
            'CALL JW3WXX(W(1,1),W(1,2),W(1,4),MGVX8,zmas,zwid,W(1,3))',
            'CALL JW3WXX(W(1,1),W(1,2),W(1,3),MGVX8,zmas,zwid,W(1,4))',
            '# Amplitude(s) for diagram number 1',
            'CALL W3W3XX(W(1,1),W(1,2),W(1,3),W(1,4),MGVX8,AMP(1))']

        goal_counter = 0

        myleglist = base_objects.LegList()

        myleglist.append(base_objects.Leg({'id':24,
                                           'number': 1,
                                           'state':False}))
        myleglist.append(base_objects.Leg({'id':-24,
                                           'number': 2,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id': 24,
                                           'number': 3,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id':-24,
                                           'number': 4,
                                         'state':False}))

        wfs = helas_objects.HelasWavefunctionList(\
            [ helas_objects.HelasWavefunction(leg, 8,
                                              self.mybasemodel) \
              for leg in myleglist ])

        fortran_model = helas_call_writers.FortranHelasCallWriter()

        for wf in wfs:
            mothers = copy.copy(wfs)
            mothers.remove(wf)
            wf.set('mothers', mothers)
            # Not yet implemented special wavefunctions for W/Z
            #self.assertEqual(fortran_model.get_wavefunction_call(wf),
            #                 goal[goal_counter])
            goal_counter = goal_counter + 1

        amplitude = helas_objects.HelasAmplitude({\
            'mothers': wfs,
            'number': 1})
        amplitude.set('interaction_id', 8, self.mybasemodel)
        # Not yet implemented special wavefunctions for W/Z
        #self.assertEqual(fortran_model.get_amplitude_call(amplitude),
        #                 goal[goal_counter])
        goal_counter = goal_counter + 1

        myleglist = base_objects.LegList()

        myleglist.append(base_objects.Leg({'id':24,
                                           'number': 1,
                                           'state':False}))
        myleglist.append(base_objects.Leg({'id':-24,
                                           'number': 2,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id': 23,
                                           'number': 3,
                                         'state':False}))
        myleglist.append(base_objects.Leg({'id': 23,
                                           'number': 4,
                                         'state':False}))

        wfs = helas_objects.HelasWavefunctionList(\
            [ helas_objects.HelasWavefunction(leg, 9,
                                              self.mybasemodel) \
              for leg in myleglist ])

        fortran_model = helas_call_writers.FortranHelasCallWriter()

        for wf in wfs:
            mothers = copy.copy(wfs)
            mothers.remove(wf)
            wf.set('mothers', mothers)
            # Not yet implemented special wavefunctions for W/Z
            # self.assertEqual(fortran_model.get_wavefunction_call(wf),
            #                 goal[goal_counter])
            goal_counter = goal_counter + 1


        amplitude = helas_objects.HelasAmplitude({\
            'mothers': wfs,
            'number': 1})
        amplitude.set('interaction_id', 9, self.mybasemodel)
        # Not yet implemented special wavefunctions for W/Z
        #self.assertEqual(fortran_model.get_amplitude_call(amplitude),
        #                 goal[goal_counter])
        goal_counter = goal_counter + 1


class UFOHELASCallWriterTest(unittest.TestCase):
    """Test class for the FortranHelasCallWriterTest object"""

    mybasemodel = base_objects.Model()


    def setUp(self):
        # Set up model

        mypartlist = base_objects.ParticleList()
        myinterlist = base_objects.InteractionList()

        # A photon
        mypartlist.append(base_objects.Particle({'name':'a',
                      'antiname':'a',
                      'spin':3,
                      'color':1,
                      'mass':'zero',
                      'width':'zero',
                      'texname':r'\gamma',
                      'antitexname':r'\gamma',
                      'line':'wavy',
                      'charge':0.,
                      'pdg_code':22,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':True}))
        a = mypartlist[len(mypartlist) - 1]

        # W+ and W-
        mypartlist.append(base_objects.Particle({'name':'w+',
                      'antiname':'w-',
                      'spin':3,
                      'color':1,
                      'mass':'wmas',
                      'width':'wwid',
                      'texname':'W^+',
                      'antitexname':'W^-',
                      'line':'wavy',
                      'charge':1.,
                      'pdg_code':24,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':False}))
        wplus = mypartlist[len(mypartlist) - 1]
        wminus = copy.copy(wplus)
        wminus.set('is_part', False)

        # Z
        mypartlist.append(base_objects.Particle({'name':'z',
                      'antiname':'z',
                      'spin':3,
                      'color':1,
                      'mass':'zmas',
                      'width':'zwid',
                      'texname':'Z',
                      'antitexname':'Z',
                      'line':'wavy',
                      'charge':1.,
                      'pdg_code':23,
                      'propagating':True,
                      'is_part':True,
                      'self_antipart':True}))
        z = mypartlist[len(mypartlist) - 1]

        # a-a-w+w- 4-vertex
        myinterlist.append(base_objects.Interaction({
                      'id': 1,
                      'particles': base_objects.ParticleList(\
                                            [a, \
                                             a,
                                             wminus,
                                             wplus]),
                      'color': [],
                      'lorentz':['VVVV1'],
                      'couplings':{(0, 0):'GC_51'},
                      'orders':{'QED':2}}))

        # w+w-z vertex
        myinterlist.append(base_objects.Interaction({
                      'id': 2,
                      'particles': base_objects.ParticleList(\
                                            [wminus,
                                             wplus,
                                             z]),
                      'color': [],
                      'lorentz':['VVV1'],
                      'couplings':{(0, 0):'GC_12'},
                      'orders':{'QED':1}}))

        self.mybasemodel.set('particles', mypartlist)
        self.mybasemodel.set('interactions', myinterlist)
        self.mybasemodel.set('name', 'sm')
        
        
        #import madgraph.interface.cmd_interface as cmd
        #CMD = cmd.MadGraphCmdShell()
        #CMD._curr_model = self.mybasemodel
        #CMD._curr_fortran_model = helas_call_writers.FortranUFOHelasCallWriter 
        #CMD.do_generate('a w- > w- a z')
        #CMD.do_export('matrix_v4 /tmp/')
        
        
        
        leg1 = base_objects.Leg({'id':22,'state':False})
        leg2 = base_objects.Leg({'id':24,'state':False})
        leg3 = base_objects.Leg({'id':22,'state':True})
        leg4 = base_objects.Leg({'id':24,'state':True})
        leg5 = base_objects.Leg({'id':23,'state':True}) 

        legList1 = base_objects.LegList([leg1, leg2, leg3, leg4, leg5])
        
        myproc = base_objects.Process({'legs':legList1,
                                       'model':self.mybasemodel})
        
        myamplitude = diagram_generation.Amplitude({'process': myproc})
        
        self.mymatrixelement = helas_objects.HelasMatrixElement(myamplitude)
        
    def test_UFO_fortran_helas_call_writer(self):
        """Test automatic generation of UFO helas calls in Fortran"""
        
        fortran_model = helas_call_writers.FortranUFOHelasCallWriter(\
            self.mybasemodel)
        
        result = fortran_model.get_matrix_element_calls(self.mymatrixelement)
        solution =['CALL VXXXXX(P(0,1),zero,NHEL(1),-1,W(1))',
                   'CALL VXXXXX(P(0,2),wmas,NHEL(2),-1,W(2))',
                   'CALL VXXXXX(P(0,3),zero,NHEL(3),+1,W(3))',
                   'CALL VXXXXX(P(0,4),wmas,NHEL(4),+1,W(4))',
                   'CALL VXXXXX(P(0,5),zmas,NHEL(5),+1,W(5))',
                   'CALL VVVV1_4(W(1),W(3),W(2),GC_51,wmas,wwid,W(6))',
                   '# Amplitude(s) for diagram number 1',
                   'CALL VVV1_0(W(6),W(4),W(5),GC_12,AMP(1))',
                   'CALL VVVV1_3(W(1),W(3),W(4),GC_51,wmas,wwid,W(6))',
                   '# Amplitude(s) for diagram number 2',
                   'CALL VVV1_0(W(2),W(6),W(5),GC_12,AMP(2))']

        
        for i, line in enumerate(solution):
            self.assertEqual(line, result[i])


    def get_tchannel_calls(self, matrix_element, export_format,
                           output_options=None, options=None):
        """helas calls written by the standalone exporter"""

        # the exporter monkey-patches the HelasCallWriter: restore it
        self.addCleanup(setattr, helas_call_writers.HelasCallWriter,
                        'customize_argument_for_all_other_helas_object',
                        helas_call_writers.HelasCallWriter.__dict__[
                            'customize_argument_for_all_other_helas_object'])
        exporter = export_v4.ProcessExporterFortranSA('',
                        {'export_format': export_format,
                         'output_options': output_options or {}},
                        format=export_format)
        fortran_model = helas_call_writers.FortranUFOHelasCallWriter(\
            self.mybasemodel, options=options or {})
        replace_dict = exporter.write_matrix_element_v4(None,
                        matrix_element, fortran_model, write=False)
        return replace_dict['helas_calls'].split('\n'), fortran_model

    def test_UFO_fortran_tchannel_width_standalone_rw(self):
        """Test that the t-channel width is flagged as set to zero, using the
        fk_ tagging of madevent, for the reweighting and MadSpin outputs
        (standalone_rw, standalone_msP/msF, standalone with
        --zerowidth_tchannel=True) but not for standalone. The call itself
        keeps the width: the ALOHA propagator drops it at runtime for a
        spacelike momentum (aloha.t_channel_width, set at output from the
        zerowidth_tchannel option or the --zerowidth_tchannel output option),
        which also holds for every crossing of the matrix element, where a
        t-channel propagator can be an s-channel one."""

        solution =['CALL VXXXXX(P(0,1),zero,NHEL(1),-1,W(1))',
                   'CALL VXXXXX(P(0,2),wmas,NHEL(2),-1,W(2))',
                   'CALL VXXXXX(P(0,3),zero,NHEL(3),+1,W(3))',
                   'CALL VXXXXX(P(0,4),wmas,NHEL(4),+1,W(4))',
                   'CALL VXXXXX(P(0,5),zmas,NHEL(5),+1,W(5))',
                   'CALL VVVV1_4(W(1),W(3),W(2),GC_51,wmas,wwid,W(6))',
                   '# Amplitude(s) for diagram number 1',
                   'CALL VVV1_0(W(6),W(4),W(5),GC_12,AMP(1))',
                   'CALL VVVV1_3(W(1),W(3),W(4),GC_51,wmas,wwid,W(6))',
                   '# Amplitude(s) for diagram number 2',
                   'CALL VVV1_0(W(2),W(6),W(5),GC_12,AMP(2))']
        # (format, output options, writer options): t-channel W width zeroed?
        for export_format, output_options, options, zero in [
                ('standalone_fortran', None, None, False),
                ('standalone_fortran', {'zerowidth_tchannel': 'True'}, None, True),
                ('standalone_rw', None, None, True),
                ('standalone_rw', {'zerowidth_tchannel': 'False'}, None, False),
                ('standalone_rw', None, {'zerowidth_tchannel': False}, False),
                ('standalone_msP', None, None, True),
                ('standalone_msF', None, None, True)]:
            result, fortran_model = self.get_tchannel_calls(self.mymatrixelement,
                                    export_format, output_options, options)
            # the crossing machinery (standalone) threads the NSF flags of
            # the external calls through IC
            result = [re.sub(r'\*IC\(\d+\)', '', call) for call in result]
            self.assertEqual(solution, result)
            self.assertEqual(fortran_model.width_tchannel_set_tozero, zero)
            exporter = export_v4.ProcessExporterFortranSA('',
                        {'export_format': export_format,
                         'output_options': output_options or {}},
                        format=export_format)
            self.assertEqual(exporter.zero_tchannel_width(),
                             zero or options is not None)

    def test_UFO_fortran_tchannel_width_decay(self):
        """No width is set to zero in a decay (is_t_channel assumes two initial
        particles), also when the output mixes it with 2 > n processes"""

        legs = base_objects.LegList([base_objects.Leg({'id':23, 'state':False}),
                                     base_objects.Leg({'id':24, 'state':True}),
                                     base_objects.Leg({'id':-24, 'state':True}),
                                     base_objects.Leg({'id':22, 'state':True}),
                                     base_objects.Leg({'id':22, 'state':True})])
        decay = helas_objects.HelasMatrixElement(diagram_generation.Amplitude(
                base_objects.Process({'legs':legs, 'model':self.mybasemodel})))

        result, fortran_model = self.get_tchannel_calls(decay, 'standalone_rw')
        propagators = [call for call in result if 'wmas,' in call and 'XXXXX' not in call]
        self.assertTrue(propagators)
        for call in propagators:
            self.assertIn('wmas,wwid,', call)
        self.assertFalse(fortran_model.width_tchannel_set_tozero)
        self.assertTrue(fortran_model.options['zerowidth_tchannel'])

        
    def test_UFO_CPP_helas_call_writer(self):
        """Test automatic generation of UFO helas calls in C++"""
        
        cpp_model = helas_call_writers.CPPUFOHelasCallWriter(\
            self.mybasemodel)
        
        result = cpp_model.get_matrix_element_calls(self.mymatrixelement)
        solution =['vxxxxx(p[perm[0]],mME[0],hel[0],-1,w[0]);',
                   'vxxxxx(p[perm[1]],mME[1],hel[1],-1,w[1]);',
                   'vxxxxx(p[perm[2]],mME[2],hel[2],+1,w[2]);',
                   'vxxxxx(p[perm[3]],mME[3],hel[3],+1,w[3]);',
                   'vxxxxx(p[perm[4]],mME[4],hel[4],+1,w[4]);',
                   'VVVV1_4(w[0],w[2],w[1],pars.GC_51,pars.wmas,pars.wwid,w[5]);',
                   '# Amplitude(s) for diagram number 1',
                   'VVV1_0(w[5],w[3],w[4],pars.GC_12,amp[0]);',
                   'VVVV1_3(w[0],w[2],w[3],pars.GC_51,pars.wmas,pars.wwid,w[5]);',
                   '# Amplitude(s) for diagram number 2',
                   'VVV1_0(w[1],w[5],w[4],pars.GC_12,amp[1]);']
        
        for i, line in enumerate(solution):
            self.assertEqual(line, result[i])

    def test_UFO_fortran_flavor_mask_prefix_uses_index_bits(self):
        """Flavor-mask guard should check wf/amp index bits."""

        fortran_model = helas_call_writers.FortranUFOHelasCallWriter(
            self.mybasemodel)
        fortran_model.use_flavor_mask = True
        fortran_model.me_n_flavors = 3

        self.assertEqual(
            fortran_model._flavor_mask_prefix(
                {'number': 70, 'flavor_mask': 1}, 'wf'),
            'IF (IAND(CURRENT_WF_MASK(2), ISHFT(1_8, 5)) .NE. 0) ')
        self.assertEqual(
            fortran_model._flavor_mask_prefix(
                {'number': 130, 'flavor_mask': 1}, 'amp'),
            'IF (IAND(CURRENT_AMP_MASK(3), ISHFT(1_8, 1)) .NE. 0) ')
        self.assertEqual(
            fortran_model._flavor_mask_prefix(
                {'number': 1, 'flavor_mask': 7}, 'wf'),
            '')
        fortran_model.me_n_flavors = 4
        fortran_model.me_active_flavor_mask = 7
        self.assertEqual(
            fortran_model._flavor_mask_prefix(
                {'number': 2, 'flavor_mask': 7}, 'amp'),
            '')
        self.assertEqual(
            fortran_model._flavor_mask_prefix(
                {'number': 9, 'flavor_mask': 3, 'guard_amp_number': 130}, 'wf'),
            'IF (IAND(CURRENT_AMP_MASK(3), ISHFT(1_8, 1)) .NE. 0) ')

    def test_UFO_fortran_direct_flavor_mask_uses_row_bits(self):
        """Loop guards test virtual-row bits without amplitude-number maps."""

        fortran_model = helas_call_writers.FortranUFOHelasCallWriter(
            self.mybasemodel)
        fortran_model.use_flavor_mask = True
        fortran_model.use_direct_flavor_mask = True
        fortran_model.me_n_flavors = 70
        mask = ((1 << 0) | (1 << 63) | (1 << 64) | (1 << 69))

        self.assertEqual(
            fortran_model._flavor_mask_prefix(
                {'number': 5, 'flavor_mask': mask}, 'amp'),
            'IF ((ACTIVE_VIRTUAL_FLAVOR_INDEX.GE.1.AND.'
            'ACTIVE_VIRTUAL_FLAVOR_INDEX.LE.64.AND.'
            'BTEST(-9223372036854775807_8,'
            'ACTIVE_VIRTUAL_FLAVOR_INDEX-1)).OR.'
            '(ACTIVE_VIRTUAL_FLAVOR_INDEX.GE.65.AND.'
            'ACTIVE_VIRTUAL_FLAVOR_INDEX.LE.70.AND.BTEST(33_8,'
            'ACTIVE_VIRTUAL_FLAVOR_INDEX-65))) ')

        fortran_model.me_n_flavors = 64
        self.assertEqual(
            fortran_model._flavor_mask_prefix(
                {'number': 5, 'flavor_mask': 1 << 63}, 'amp'),
            'IF ((ACTIVE_VIRTUAL_FLAVOR_INDEX.GE.1.AND.'
            'ACTIVE_VIRTUAL_FLAVOR_INDEX.LE.64.AND.'
            'BTEST((-9223372036854775807_8-1_8),'
            'ACTIVE_VIRTUAL_FLAVOR_INDEX-1))) ')

    def test_UFO_cpp_flavor_mask_prefix_uses_index_bits(self):
        """C++ flavor-mask guard should check wf/amp index bits."""

        cpp_model = helas_call_writers.CPPUFOHelasCallWriter(self.mybasemodel)
        cpp_model.use_flavor_mask = True
        cpp_model.me_n_flavors = 3

        self.assertEqual(
            cpp_model._flavor_mask_prefix(
                {'number': 70, 'flavor_mask': 1}, 'wf'),
            'if ((current_wf_mask[1] & (1ULL << 5)) != 0ULL) ')
        self.assertEqual(
            cpp_model._flavor_mask_prefix(
                {'number': 130, 'flavor_mask': 1}, 'amp'),
            'if ((current_amp_mask[2] & (1ULL << 1)) != 0ULL) ')
        self.assertEqual(
            cpp_model._flavor_mask_prefix(
                {'number': 1, 'flavor_mask': 7}, 'wf'),
            '')
        cpp_model.me_n_flavors = 4
        cpp_model.me_active_flavor_mask = 7
        self.assertEqual(
            cpp_model._flavor_mask_prefix(
                {'number': 2, 'flavor_mask': 7}, 'amp'),
            '')
        self.assertEqual(
            cpp_model._flavor_mask_prefix(
                {'number': 9, 'flavor_mask': 3, 'guard_amp_number': 130}, 'wf'),
            'if ((current_amp_mask[2] & (1ULL << 1)) != 0ULL) ')


    def test_UFO_Python_helas_call_writer(self):
        """Test automatic generation of UFO helas calls in Python"""
        
        cpp_model = helas_call_writers.PythonUFOHelasCallWriter(\
            self.mybasemodel)
        
        result = cpp_model.get_matrix_element_calls(self.mymatrixelement)
        solution =['w[0] = vxxxxx(p[0],zero,hel[0],-1)',
                   'w[1] = vxxxxx(p[1],wmas,hel[1],-1)',
                   'w[2] = vxxxxx(p[2],zero,hel[2],+1)',
                   'w[3] = vxxxxx(p[3],wmas,hel[3],+1)',
                   'w[4] = vxxxxx(p[4],zmas,hel[4],+1)',
                   'w[5]= VVVV1_4(w[0],w[2],w[1],GC_51,wmas,wwid)',
                   '# Amplitude(s) for diagram number 1',
                   'amp[0]= VVV1_0(w[5],w[3],w[4],GC_12)',
                   'w[5]= VVVV1_3(w[0],w[2],w[3],GC_51,wmas,wwid)',
                   '# Amplitude(s) for diagram number 2',
                   'amp[1]= VVV1_0(w[1],w[5],w[4],GC_12)']
        
        
        for i, line in enumerate(solution):
            self.assertEqual(line, result[i])

    @test_aloha.set_global(unitary=3)
    def test_UFO_Python_helas_call_writer_fd(self):
        """Test automatic generation of UFO helas calls in Python in FD gauge"""

        python_model = helas_call_writers.PythonUFOHelasCallWriter(
            self.mybasemodel)

        result = python_model.get_matrix_element_calls(self.mymatrixelement)
        solution = ['w[0] = vfdxxxx(p[0],zero,hel[0],-1)',
                    'w[1] = vfdxxxx(p[1],wmas,hel[1],-1)',
                    'w[2] = vfdxxxx(p[2],zero,hel[2],+1)',
                    'w[3] = vfdxxxx(p[3],wmas,hel[3],+1)',
                    'w[4] = vfdxxxx(p[4],zmas,hel[4],+1)']

        self.assertEqual(solution, result[:5])
        

class UFOHELASCALLWriterComplexMass(unittest.TestCase):
    """testing the writing in case of complex mass scheme"""

    @test_aloha.set_global(cms=True) 
    def setUp(self):
        """load the model"""

        import madgraph.interface.master_interface as interface
        cmd = interface.MasterCmd()
        cmd.do_import('model sm')
        
        self.mybasemodel = cmd._curr_model
        self.mybasemodel.change_mass_to_complex_scheme()

        leg1 = base_objects.Leg({'id':22,'state':False})
        leg2 = base_objects.Leg({'id':24,'state':False})
        leg3 = base_objects.Leg({'id':22,'state':True})
        leg4 = base_objects.Leg({'id':24,'state':True})
        leg5 = base_objects.Leg({'id':23,'state':True}) 

        legList1 = base_objects.LegList([leg1, leg2, leg3, leg4, leg5])
        
        myproc = base_objects.Process({'legs':legList1,
                                       'model':self.mybasemodel})
        
        myamplitude = diagram_generation.Amplitude({'process': myproc})
        
        self.mymatrixelement = helas_objects.HelasMatrixElement(myamplitude)

    @test_aloha.set_global(cms=True)        
    def test_UFO_fortran_helas_call_writer(self):
        """Test automatic generation of UFO helas calls in Fortran"""
        
        fortran_model = helas_call_writers.FortranUFOHelasCallWriter(\
            self.mybasemodel)
        
        result = fortran_model.get_matrix_element_calls(self.mymatrixelement)
        solution = """CALL VXXXXX(P(0,1),ZERO,NHEL(1),-1,W(1))
CALL VXXXXX(P(0,2),mdl_MW,NHEL(2),-1,W(2))
CALL VXXXXX(P(0,3),ZERO,NHEL(3),+1,W(3))
CALL VXXXXX(P(0,4),mdl_MW,NHEL(4),+1,W(4))
CALL VXXXXX(P(0,5),mdl_MZ,NHEL(5),+1,W(5))
CALL VVV1_3(W(1),W(2),GC_4,DCMPLX(CMASS_mdl_MW),W(6))
CALL VVV1_2(W(3),W(4),GC_4,DCMPLX(CMASS_mdl_MW),W(7))
# Amplitude(s) for diagram number 1
CALL VVV1_0(W(6),W(7),W(5),GC_53,AMP(1))
CALL VVV1_1(W(4),W(5),GC_53,DCMPLX(CMASS_mdl_MW),W(8))
# Amplitude(s) for diagram number 2
CALL VVV1_0(W(3),W(6),W(8),GC_4,AMP(2))
# Amplitude(s) for diagram number 3
CALL VVVV5_0(W(3),W(6),W(4),W(5),GC_57,AMP(3))
CALL VVV1_2(W(1),W(4),GC_4,DCMPLX(CMASS_mdl_MW),W(6))
CALL VVV1_3(W(3),W(2),GC_4,DCMPLX(CMASS_mdl_MW),W(9))
# Amplitude(s) for diagram number 4
CALL VVV1_0(W(9),W(6),W(5),GC_53,AMP(4))
CALL VVV1_2(W(2),W(5),GC_53,DCMPLX(CMASS_mdl_MW),W(10))
# Amplitude(s) for diagram number 5
CALL VVV1_0(W(3),W(10),W(6),GC_4,AMP(5))
# Amplitude(s) for diagram number 6
CALL VVVV5_0(W(3),W(2),W(6),W(5),GC_57,AMP(6))
# Amplitude(s) for diagram number 7
CALL VVV1_0(W(1),W(9),W(8),GC_4,AMP(7))
# Amplitude(s) for diagram number 8
CALL VVV1_0(W(1),W(10),W(7),GC_4,AMP(8))
CALL VVVV2_4(W(1),W(3),W(2),GC_5,DCMPLX(CMASS_mdl_MW),W(10))
# Amplitude(s) for diagram number 9
CALL VVV1_0(W(10),W(4),W(5),GC_53,AMP(9))
CALL VVVV5_3(W(1),W(2),W(5),GC_57,DCMPLX(CMASS_mdl_MW),W(10))
# Amplitude(s) for diagram number 10
CALL VVV1_0(W(3),W(10),W(4),GC_4,AMP(10))
CALL VVVV2_3(W(1),W(3),W(4),GC_5,DCMPLX(CMASS_mdl_MW),W(10))
# Amplitude(s) for diagram number 11
CALL VVV1_0(W(2),W(10),W(5),GC_53,AMP(11))
CALL VVVV5_2(W(1),W(4),W(5),GC_57,DCMPLX(CMASS_mdl_MW),W(10))
# Amplitude(s) for diagram number 12
CALL VVV1_0(W(3),W(2),W(10),GC_4,AMP(12))"""

        self.assertEqual(solution.split('\n'), result)

    @test_aloha.set_global(cms=True)   
    def test_UFO_CPP_helas_call_writer(self):
        """Test automatic generation of UFO helas calls in C++"""
        
        cpp_model = helas_call_writers.CPPUFOHelasCallWriter(\
            self.mybasemodel)
        
        result = cpp_model.get_matrix_element_calls(self.mymatrixelement)
        
        solution = """vxxxxx(p[perm[0]],mME[0],hel[0],-1,w[0]);
vxxxxx(p[perm[1]],mME[1],hel[1],-1,w[1]);
vxxxxx(p[perm[2]],mME[2],hel[2],+1,w[2]);
vxxxxx(p[perm[3]],mME[3],hel[3],+1,w[3]);
vxxxxx(p[perm[4]],mME[4],hel[4],+1,w[4]);
VVV1_3(w[0],w[1],pars.GC_4,pars.CMASS_mdl_MW,w[5]);
VVV1_2(w[2],w[3],pars.GC_4,pars.CMASS_mdl_MW,w[6]);
# Amplitude(s) for diagram number 1
VVV1_0(w[5],w[6],w[4],pars.GC_53,amp[0]);
VVV1_1(w[3],w[4],pars.GC_53,pars.CMASS_mdl_MW,w[7]);
# Amplitude(s) for diagram number 2
VVV1_0(w[2],w[5],w[7],pars.GC_4,amp[1]);
# Amplitude(s) for diagram number 3
VVVV5_0(w[2],w[5],w[3],w[4],pars.GC_57,amp[2]);
VVV1_2(w[0],w[3],pars.GC_4,pars.CMASS_mdl_MW,w[5]);
VVV1_3(w[2],w[1],pars.GC_4,pars.CMASS_mdl_MW,w[8]);
# Amplitude(s) for diagram number 4
VVV1_0(w[8],w[5],w[4],pars.GC_53,amp[3]);
VVV1_2(w[1],w[4],pars.GC_53,pars.CMASS_mdl_MW,w[9]);
# Amplitude(s) for diagram number 5
VVV1_0(w[2],w[9],w[5],pars.GC_4,amp[4]);
# Amplitude(s) for diagram number 6
VVVV5_0(w[2],w[1],w[5],w[4],pars.GC_57,amp[5]);
# Amplitude(s) for diagram number 7
VVV1_0(w[0],w[8],w[7],pars.GC_4,amp[6]);
# Amplitude(s) for diagram number 8
VVV1_0(w[0],w[9],w[6],pars.GC_4,amp[7]);
VVVV2_4(w[0],w[2],w[1],pars.GC_5,pars.CMASS_mdl_MW,w[9]);
# Amplitude(s) for diagram number 9
VVV1_0(w[9],w[3],w[4],pars.GC_53,amp[8]);
VVVV5_3(w[0],w[1],w[4],pars.GC_57,pars.CMASS_mdl_MW,w[9]);
# Amplitude(s) for diagram number 10
VVV1_0(w[2],w[9],w[3],pars.GC_4,amp[9]);
VVVV2_3(w[0],w[2],w[3],pars.GC_5,pars.CMASS_mdl_MW,w[9]);
# Amplitude(s) for diagram number 11
VVV1_0(w[1],w[9],w[4],pars.GC_53,amp[10]);
VVVV5_2(w[0],w[3],w[4],pars.GC_57,pars.CMASS_mdl_MW,w[9]);
# Amplitude(s) for diagram number 12
VVV1_0(w[2],w[1],w[9],pars.GC_4,amp[11]);"""

        self.assertEqual(solution.split('\n'), result)
        
    @test_aloha.set_global(cms=True) 
    def test_UFO_Python_helas_call_writer(self):
        """Test automatic generation of UFO helas calls in Python"""
        
        cpp_model = helas_call_writers.PythonUFOHelasCallWriter(\
            self.mybasemodel)
        
        result = cpp_model.get_matrix_element_calls(self.mymatrixelement)
        solution = """w[0] = vxxxxx(p[0],ZERO,hel[0],-1)
w[1] = vxxxxx(p[1],mdl_MW,hel[1],-1)
w[2] = vxxxxx(p[2],ZERO,hel[2],+1)
w[3] = vxxxxx(p[3],mdl_MW,hel[3],+1)
w[4] = vxxxxx(p[4],mdl_MZ,hel[4],+1)
w[5]= VVV1_3(w[0],w[1],GC_4,CMASS_mdl_MW)
w[6]= VVV1_2(w[2],w[3],GC_4,CMASS_mdl_MW)
# Amplitude(s) for diagram number 1
amp[0]= VVV1_0(w[5],w[6],w[4],GC_53)
w[7]= VVV1_1(w[3],w[4],GC_53,CMASS_mdl_MW)
# Amplitude(s) for diagram number 2
amp[1]= VVV1_0(w[2],w[5],w[7],GC_4)
# Amplitude(s) for diagram number 3
amp[2]= VVVV5_0(w[2],w[5],w[3],w[4],GC_57)
w[5]= VVV1_2(w[0],w[3],GC_4,CMASS_mdl_MW)
w[8]= VVV1_3(w[2],w[1],GC_4,CMASS_mdl_MW)
# Amplitude(s) for diagram number 4
amp[3]= VVV1_0(w[8],w[5],w[4],GC_53)
w[9]= VVV1_2(w[1],w[4],GC_53,CMASS_mdl_MW)
# Amplitude(s) for diagram number 5
amp[4]= VVV1_0(w[2],w[9],w[5],GC_4)
# Amplitude(s) for diagram number 6
amp[5]= VVVV5_0(w[2],w[1],w[5],w[4],GC_57)
# Amplitude(s) for diagram number 7
amp[6]= VVV1_0(w[0],w[8],w[7],GC_4)
# Amplitude(s) for diagram number 8
amp[7]= VVV1_0(w[0],w[9],w[6],GC_4)
w[9]= VVVV2_4(w[0],w[2],w[1],GC_5,CMASS_mdl_MW)
# Amplitude(s) for diagram number 9
amp[8]= VVV1_0(w[9],w[3],w[4],GC_53)
w[9]= VVVV5_3(w[0],w[1],w[4],GC_57,CMASS_mdl_MW)
# Amplitude(s) for diagram number 10
amp[9]= VVV1_0(w[2],w[9],w[3],GC_4)
w[9]= VVVV2_3(w[0],w[2],w[3],GC_5,CMASS_mdl_MW)
# Amplitude(s) for diagram number 11
amp[10]= VVV1_0(w[1],w[9],w[4],GC_53)
w[9]= VVVV5_2(w[0],w[3],w[4],GC_57,CMASS_mdl_MW)
# Amplitude(s) for diagram number 12
amp[11]= VVV1_0(w[2],w[1],w[9],GC_4)"""
        
        self.assertEqual(solution.split('\n'), result)        


#===============================================================================
# AxialGaugeReferenceTest
#===============================================================================
class AxialGaugeReferenceTest(unittest.TestCase):
    """--axial_gauge: the reference leg of every massless external vector
    and of every massive external fermion, and the vxxxxxr, ixxxxxr and
    oxxxxxr calls written with it"""

    cmd = None

    def setUp(self):
        if AxialGaugeReferenceTest.cmd is None:
            from madgraph.interface.master_interface import MasterCmd
            AxialGaugeReferenceTest.cmd = MasterCmd()
            AxialGaugeReferenceTest.cmd.exec_cmd('import model sm')
        self.model = self.cmd._curr_model

    def matrix_element(self, process):
        self.cmd.exec_cmd('generate %s' % process)
        return helas_objects.HelasMatrixElement(self.cmd._curr_amps[0])

    def madmatrix_external(self, writer, wf):
        """The call of a madmatrix external, without what follows it on a
        SIMD page with several flavours: MADMATRIX_FLV_LANES of the same
        object and leg (cpp_hel_amps_h.inc), checked here."""
        line = writer.get_external(wf, wf).strip()
        call, lanes = line.split(' MADMATRIX_FLV_LANES', 1)
        number = wf.get('number_external') - 1
        self.assertEqual(lanes, '( aloha_obj[%d], %d );' % (number, number))
        return call

    def test_reference_initial_gluon(self):
        """g g > g g g: one beam gluon for all, the other one for it"""

        me = self.matrix_element('g g > g g g')
        self.assertEqual(helas_call_writers.get_axial_gauge_refs(me),
                         {1: 2, 2: 1, 3: 1, 4: 1, 5: 1})

    def test_reference_coloured_leg(self):
        """e+ e- > u u~ g g: the gluons take the u quark, not a beam lepton
        (which they do not couple to, and which gives no vanishing amplitude)"""

        me = self.matrix_element('e+ e- > u u~ g g')
        self.assertEqual(helas_call_writers.get_axial_gauge_refs(me),
                         {5: 3, 6: 3})

    def test_no_reference_for_massive_vectors(self):
        """u u~ > w+ w-: no massless vector, nothing to gauge"""

        me = self.matrix_element('u u~ > w+ w-')
        self.assertTrue(me.get('diagrams'))
        self.assertEqual(helas_call_writers.get_axial_gauge_refs(me), {})

    def test_fortran_vxxxxxr_call(self):
        """the reference momentum is passed after nsv"""

        me = self.matrix_element('g g > g g')
        writer = helas_call_writers.FortranUFOHelasCallWriter(self.model)
        writer.axial_gauge = True
        writer.axial_gauge_refs = helas_call_writers.get_axial_gauge_refs(me)
        calls = writer.get_matrix_element_calls(me)
        self.assertEqual(calls[:4],
            ['CALL VXXXXXR(P(0,1),ZERO,NHEL(1),-1,P(0,2),W(1))',
             'CALL VXXXXXR(P(0,2),ZERO,NHEL(2),-1,P(0,1),W(2))',
             'CALL VXXXXXR(P(0,3),ZERO,NHEL(3),+1,P(0,1),W(3))',
             'CALL VXXXXXR(P(0,4),ZERO,NHEL(4),+1,P(0,1),W(4))'])

    def test_madmatrix_vxxxxxr_call(self):
        """madmatrix: the 0-based particle number of the reference comes last"""

        from madmatrix import model_handling
        me = self.matrix_element('g g > g g')
        writer = model_handling.MadMatrixUFOHelasCallWriter(self.model)
        writer.axial_gauge = True
        writer.axial_gauge_refs = helas_call_writers.get_axial_gauge_refs(me)
        externals = sorted([wf for wf in me.get_all_wavefunctions()
                            if not wf.get('mothers')],
                           key=lambda wf: wf.get('number_external'))
        self.assertEqual(
            self.madmatrix_external(writer, externals[0]),
            'vxxxxxr<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[0], -1, '
            'cFlavors[iflavor][0], aloha_obj[0], 0, 1 );')
        self.assertEqual(
            self.madmatrix_external(writer, externals[2]),
            'vxxxxxr<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[2], +1, '
            'cFlavors[iflavor][2], aloha_obj[2], 2, 0 );')

    def test_massive_vector_keeps_vxxxxx(self):
        """Only a vector that got a reference is written as VXXXXXR: the W of
        u u~ > w+ w- g has none (the shift needs p^2 = 0), while it shares the
        cached call template of the gluon, which has one"""

        me = self.matrix_element('u u~ > w+ w- g')
        refs = helas_call_writers.get_axial_gauge_refs(me)
        self.assertEqual(refs, {5: 1})
        writer = helas_call_writers.FortranUFOHelasCallWriter(self.model)
        writer.axial_gauge = True
        writer.axial_gauge_refs = refs
        externals = [line for line in writer.get_matrix_element_calls(me)
                     if line.split('(')[0].endswith(('VXXXXX', 'VXXXXXR'))]
        self.assertEqual(externals,
            ['CALL VXXXXX(P(0,3),mdl_MW,NHEL(3),+1,W(3))',
             'CALL VXXXXX(P(0,4),mdl_MW,NHEL(4),+1,W(4))',
             'CALL VXXXXXR(P(0,5),ZERO,NHEL(5),+1,P(0,1),W(5))'])

    def test_madmatrix_massive_vector_keeps_vxxxxx(self):
        """madmatrix: the W of u u~ > w+ w- g has no reference, the gluon has"""

        from madmatrix import model_handling
        me = self.matrix_element('u u~ > w+ w- g')
        writer = model_handling.MadMatrixUFOHelasCallWriter(self.model)
        writer.axial_gauge = True
        writer.axial_gauge_refs = helas_call_writers.get_axial_gauge_refs(me)
        externals = sorted([wf for wf in me.get_all_wavefunctions()
                            if not wf.get('mothers')],
                           key=lambda wf: wf.get('number_external'))
        lines = [self.madmatrix_external(writer, wf) for wf in externals[2:]]
        self.assertTrue(lines[0].startswith('vxxxxx<'), lines[0])
        self.assertTrue(lines[1].startswith('vxxxxx<'), lines[1])
        self.assertTrue(lines[2].startswith('vxxxxxr<'), lines[2])
        self.assertTrue(lines[2].endswith('aloha_obj[4], 4, 0 );'), lines[2])

    def test_reference_massive_fermions(self):
        """g g > t t~ g: the top quarks are quantised along the reference of
        the gluons (the first beam gluon); the gluons keep their references"""

        me = self.matrix_element('g g > t t~ g')
        refs = helas_call_writers.get_axial_gauge_refs(me)
        self.assertEqual(refs, {1: 2, 2: 1, 3: 1, 4: 1, 5: 1})
        self.assertEqual(helas_call_writers.get_spin_reference_legs(me, refs),
                         [3, 4])
        # without them: the references of the vectors alone, as for massless
        # quarks
        refs = helas_call_writers.get_axial_gauge_refs(me,
                                                       massive_fermions=False)
        self.assertEqual(refs, {1: 2, 2: 1, 5: 1})
        self.assertEqual(helas_call_writers.get_spin_reference_legs(me, refs),
                         [])

    def test_reference_massive_fermions_massless_quark(self):
        """u u~ > t t~ g g: the reference of the gluons is a massless quark,
        which the top quarks share. An initial quark comes before an initial
        gluon, so that every gluon shares it (u g > t t~ u g, g u > t t~ u g)"""

        cases = (('u u~ > t t~ g g', {5: 1, 6: 1, 3: 1, 4: 1}),
                 ('u g > t t~ u g', {2: 1, 6: 1, 3: 1, 4: 1}),
                 ('g u > t t~ u g', {1: 2, 6: 2, 3: 2, 4: 2}),
                 ('u g > u g g', {2: 1, 4: 1, 5: 1}))
        for process, expected in cases:
            me = self.matrix_element(process)
            self.assertEqual(helas_call_writers.get_axial_gauge_refs(me),
                             expected, process)

    def test_reference_massive_fermions_single_vector(self):
        """With a single massless vector no reference is shared by two of
        them, and the spin axis does not pay for the costlier wavefunctions
        (u u~ > t t~ g: 1.20 against 1.19 us): the top quarks keep the
        helicity basis"""

        for process, expected in (('u u~ > t t~ g', {5: 1}),
                                  ('u g > t t~ u', {2: 1})):
            me = self.matrix_element(process)
            self.assertEqual(helas_call_writers.get_axial_gauge_refs(me),
                             expected, process)

    def test_reference_massive_fermions_single_gluon(self):
        """e+ e- > t t~ g: no massless coloured leg but the gluon, which
        keeps the beam reference it has without the top quarks (never the
        momentum of a top quark: another gauge, which a fixed top width
        breaks), and the top quarks keep the helicity basis. With two gluons
        they reference each other: no reference is shared by two vectors,
        and the top quarks keep the helicity basis as well (no further
        vanishing amplitude, measured)"""

        me = self.matrix_element('e+ e- > t t~ g')
        self.assertEqual(helas_call_writers.get_axial_gauge_refs(me), {5: 1})
        me = self.matrix_element('e+ e- > t t~ g g')
        self.assertEqual(helas_call_writers.get_axial_gauge_refs(me),
                         {5: 6, 6: 5})

    def test_reference_massive_fermions_photon(self):
        """a a > t t~ g and g g > t t~ a: the vectors keep the references
        they have without the top quarks, which follow the gluons first"""

        for process in ('a a > t t~ g', 'g g > t t~ a'):
            me = self.matrix_element(process)
            self.assertEqual(helas_call_writers.get_axial_gauge_refs(me),
                             {1: 2, 2: 1, 5: 1, 3: 1, 4: 1}, process)
            self.assertEqual(helas_call_writers.get_axial_gauge_refs(me,
                       massive_fermions=False), {1: 2, 2: 1, 5: 1}, process)

    def test_two_vectors_to_two_massive_fermions(self):
        """g g > t t~ and a a > t t~ keep the helicity basis, which has its
        own vanishing helicity configurations there (and as many as any
        other spin axis): the two beam vectors reference each other"""

        for process in ('g g > t t~', 'a a > t t~'):
            me = self.matrix_element(process)
            self.assertEqual(helas_call_writers.get_axial_gauge_refs(me),
                             {1: 2, 2: 1})

    def test_reference_massive_fermions_no_vector(self):
        """u u~ > t t~, e+ e- > t t~, u u~ > ta+ ta-: no vector to gauge,
        and the fermions keep the helicity basis as well"""

        for process in ('u u~ > t t~', 'e+ e- > t t~', 'u u~ > ta+ ta-'):
            me = self.matrix_element(process)
            self.assertEqual(helas_call_writers.get_axial_gauge_refs(me), {},
                             process)

    def test_no_spin_reference_for_a_helicity_that_matters(self):
        """The two states of IXXXXXR/OXXXXXR are not helicity states. A
        polarised process keeps the helicity basis for all its fermions, and
        so does an initial-state fermion (beam polarisation)"""

        me = self.matrix_element('g g > t t~{L}')
        self.assertEqual(helas_call_writers.get_axial_gauge_refs(me),
                         {1: 2, 2: 1})
        me = self.matrix_element('g g > t t~ z{0}')
        self.assertEqual(helas_call_writers.get_axial_gauge_refs(me),
                         {1: 2, 2: 1})
        # t g > t g g: only the final-state top quark
        me = self.matrix_element('t g > t g g')
        refs = helas_call_writers.get_axial_gauge_refs(me)
        self.assertEqual(refs, {2: 4, 4: 2, 5: 2, 3: 2})
        self.assertEqual(helas_call_writers.get_spin_reference_legs(me, refs),
                         [3])

    def test_fortran_ixxxxxr_call(self):
        """the reference momentum is passed after the flavor; a massless
        fermion, which shares the cached call template, keeps IXXXXX"""

        me = self.matrix_element('u u~ > t t~ g g')
        writer = helas_call_writers.FortranUFOHelasCallWriter(self.model)
        writer.axial_gauge = True
        writer.axial_gauge_refs = helas_call_writers.get_axial_gauge_refs(me)
        calls = writer.get_matrix_element_calls(me)
        self.assertEqual(calls[:6],
            ['CALL IXXXXX(P(0,1),ZERO,NHEL(1),+1, FLAVOR(1),W(1))',
             'CALL OXXXXX(P(0,2),ZERO,NHEL(2),-1, FLAVOR(2),W(2))',
             'CALL OXXXXXR(P(0,3),mdl_MT,NHEL(3),+1, FLAVOR(3),P(0,1),W(3))',
             'CALL IXXXXXR(P(0,4),mdl_MT,NHEL(4),-1, FLAVOR(4),P(0,1),W(4))',
             'CALL VXXXXXR(P(0,5),ZERO,NHEL(5),+1,P(0,1),W(5))',
             'CALL VXXXXXR(P(0,6),ZERO,NHEL(6),+1,P(0,1),W(6))'])
        # the gluons keep the references they have without the top quarks
        me = self.matrix_element('g g > t t~ g')
        writer.axial_gauge_refs = helas_call_writers.get_axial_gauge_refs(me)
        calls = writer.get_matrix_element_calls(me)
        self.assertEqual(calls[:5],
            ['CALL VXXXXXR(P(0,1),ZERO,NHEL(1),-1,P(0,2),W(1))',
             'CALL VXXXXXR(P(0,2),ZERO,NHEL(2),-1,P(0,1),W(2))',
             'CALL OXXXXXR(P(0,3),mdl_MT,NHEL(3),+1, FLAVOR(3),P(0,1),W(3))',
             'CALL IXXXXXR(P(0,4),mdl_MT,NHEL(4),-1, FLAVOR(4),P(0,1),W(4))',
             'CALL VXXXXXR(P(0,5),ZERO,NHEL(5),+1,P(0,1),W(5))'])
        # and nothing changes without the references of the fermions
        writer.axial_gauge_refs = helas_call_writers.get_axial_gauge_refs(me,
                                                       massive_fermions=False)
        calls = writer.get_matrix_element_calls(me)
        self.assertEqual(calls[:5],
            ['CALL VXXXXXR(P(0,1),ZERO,NHEL(1),-1,P(0,2),W(1))',
             'CALL VXXXXXR(P(0,2),ZERO,NHEL(2),-1,P(0,1),W(2))',
             'CALL OXXXXX(P(0,3),mdl_MT,NHEL(3),+1, FLAVOR(3),W(3))',
             'CALL IXXXXX(P(0,4),mdl_MT,NHEL(4),-1, FLAVOR(4),W(4))',
             'CALL VXXXXXR(P(0,5),ZERO,NHEL(5),+1,P(0,1),W(5))'])

    def test_fortran_v4_writer_reference_calls(self):
        """the old-style Fortran writer writes the same calls: R appended to
        the routine, the reference momentum before the output, and the plain
        call for a leg without a reference (the cached call template is
        shared by the massless and the massive quarks)"""

        me = self.matrix_element('u u~ > t t~ g g')
        externals = sorted([wf for wf in me.get_all_wavefunctions()
                            if not wf.get('mothers')],
                           key=lambda wf: wf.get('number_external'))
        writer = helas_call_writers.FortranHelasCallWriter(self.model)
        writer.axial_gauge = True
        writer.axial_gauge_refs = helas_call_writers.get_axial_gauge_refs(me)
        self.assertEqual([writer.get_wavefunction_call(wf) for wf in externals],
            ['CALL IXXXXX(P(0,1),ZERO,NHEL(1),+1, FLAVOR(1),W(1))',
             'CALL OXXXXX(P(0,2),ZERO,NHEL(2),-1, FLAVOR(2),W(2))',
             'CALL OXXXXXR(P(0,3),mdl_MT,NHEL(3),+1, FLAVOR(3),P(0,1),W(3))',
             'CALL IXXXXXR(P(0,4),mdl_MT,NHEL(4),-1, FLAVOR(4),P(0,1),W(4))',
             'CALL VXXXXXR(P(0,5),ZERO,NHEL(5),+1,P(0,1),W(5))',
             'CALL VXXXXXR(P(0,6),ZERO,NHEL(6),+1,P(0,1),W(6))'])
        writer = helas_call_writers.FortranHelasCallWriter(self.model)
        self.assertEqual([writer.get_wavefunction_call(wf) for wf in externals][2:],
            ['CALL OXXXXX(P(0,3),mdl_MT,NHEL(3),+1, FLAVOR(3),W(3))',
             'CALL IXXXXX(P(0,4),mdl_MT,NHEL(4),-1, FLAVOR(4),W(4))',
             'CALL VXXXXX(P(0,5),ZERO,NHEL(5),+1,W(5))',
             'CALL VXXXXX(P(0,6),ZERO,NHEL(6),+1,W(6))'])

    def test_python_reference_calls(self):
        """the Python writer of check gauge / brs: the reference leg after
        nsv / nsf when axial_gauge is set (references computed per matrix
        element), the momentum-replaced BRS leg left as it is"""

        me = self.matrix_element('u u~ > t t~ g g')
        writer = helas_call_writers.PythonUFOHelasCallWriter(self.model)
        writer.axial_gauge = True
        calls = writer.get_matrix_element_calls(me)
        self.assertEqual(calls[:6],
            ['w[0] = ixxxxx(p[0],ZERO,hel[0],+1, flavor[0] if flavor is not None else -1)',
             'w[1] = oxxxxx(p[1],ZERO,hel[1],-1, flavor[1] if flavor is not None else -1)',
             'w[2] = oxxxxxr(p[2],mdl_MT,hel[2],+1, flavor[2] if flavor is not None else -1,p[0])',
             'w[3] = ixxxxxr(p[3],mdl_MT,hel[3],-1, flavor[3] if flavor is not None else -1,p[0])',
             'w[4] = vxxxxxr(p[4],ZERO,hel[4],+1,p[0])',
             'w[5] = vxxxxxr(p[5],ZERO,hel[5],+1,p[0])'])
        calls = writer.get_matrix_element_calls(me, gauge_check=True)
        self.assertEqual(calls[0], 'w[4] = vxxxxx(p[4],ZERO, 4,+1)')
        self.assertIn('w[5] = vxxxxxr(p[5],ZERO,hel[5],+1,p[0])', calls)
        # (the BRS call consumed the replaced leg of me: a new one)
        me = self.matrix_element('u u~ > t t~ g g')
        writer = helas_call_writers.PythonUFOHelasCallWriter(self.model)
        self.assertNotIn('xxxxxr(', ' '.join(writer.get_matrix_element_calls(me)))

    def test_madmatrix_ixxxxxr_call(self):
        """madmatrix: the 0-based particle number of the reference comes
        last, after the one of the leg"""

        from madmatrix import model_handling
        me = self.matrix_element('u u~ > t t~ g g')
        writer = model_handling.MadMatrixUFOHelasCallWriter(self.model)
        writer.axial_gauge = True
        writer.axial_gauge_refs = helas_call_writers.get_axial_gauge_refs(me)
        externals = sorted([wf for wf in me.get_all_wavefunctions()
                            if not wf.get('mothers')],
                           key=lambda wf: wf.get('number_external'))
        lines = [self.madmatrix_external(writer, wf) for wf in externals]
        self.assertEqual(lines[0],
            'ixxxxx<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[0], +1, '
            'cFlavors[iflavor][0], aloha_obj[0], 0 );')
        self.assertEqual(lines[2],
            'oxxxxxr<M_ACCESS, W_ACCESS>( momenta, cIPD[0], hel_sv[2], +1, '
            'cFlavors[iflavor][2], aloha_obj[2], 2, 0 );')
        self.assertEqual(lines[3],
            'ixxxxxr<M_ACCESS, W_ACCESS>( momenta, cIPD[0], hel_sv[3], -1, '
            'cFlavors[iflavor][3], aloha_obj[3], 3, 0 );')
        self.assertEqual(lines[4],
            'vxxxxxr<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[4], +1, '
            'cFlavors[iflavor][4], aloha_obj[4], 4, 0 );')

    def test_output_options(self):
        """--axial_gauge=True gives the references of the vectors and of the
        massive fermions; --fermion_reference=False and --density keep the
        fermions in the helicity basis"""

        me = self.matrix_element('g g > t t~ g')
        refs = helas_call_writers.get_output_axial_gauge_refs
        both = {1: 2, 2: 1, 3: 1, 4: 1, 5: 1}
        vectors = {1: 2, 2: 1, 5: 1}
        self.assertEqual(refs(me, None), {})
        self.assertEqual(refs(me, {}), {})
        self.assertEqual(refs(me, {'fermion_reference': 'True'}), {})
        self.assertEqual(refs(me, {'axial_gauge': 'True'}), both)
        self.assertEqual(refs(me, {'axial_gauge': True,
                                   'fermion_reference': 'True'}), both)
        self.assertEqual(refs(me, {'axial_gauge': 'True',
                                   'fermion_reference': 'False'}), vectors)
        self.assertEqual(refs(me, {'axial_gauge': 'True',
                                   'fermion_reference': False}), vectors)
        self.assertEqual(refs(me, {'axial_gauge': 'True', 'density': '3'}),
                         vectors)
        self.assertEqual(refs(me, {'axial_gauge': 'False'}), {})

    def test_unknown_helicity_in_the_event_file(self):
        """The state of a fermion with a spin reference is not a helicity
        state: madevent (get_helicities) and mg7 (the "unknown_helicity"
        legs of the subprocess) report it as 9 in the event file"""

        import types
        import madgraph.iolibs.export_v4 as export_v4
        import madgraph.iolibs.export_mg7 as export_mg7

        class Exporter(object):
            get_unknown_helicity_lines = \
                     export_v4.ProcessExporterFortran.get_unknown_helicity_lines

        me = self.matrix_element('g g > t t~ g')
        cases = [({'axial_gauge': 'True'}, [3, 4]),
                 ({'axial_gauge': 'True', 'fermion_reference': 'False'}, []),
                 ({'axial_gauge': 'True', 'density': '3'}, []),
                 ({}, [])]
        for options, legs in cases:
            exporter = Exporter()
            exporter.cmd_options = options
            exporter.opt = {'axial_gauge': 'axial_gauge' in options,
                            'output_options': options}
            self.assertEqual(exporter.get_unknown_helicity_lines(me),
                             ['   nhel(%d) = 9' % leg for leg in legs])
            mg7 = types.SimpleNamespace(matrix_element=me,
                 helas_call_writer=types.SimpleNamespace(cmd_options=options))
            self.assertEqual(
                export_mg7.OneProcessExporterMG7.get_unknown_helicity_legs(mg7),
                [leg - 1 for leg in legs])
        # no massive fermion with a reference: nothing to hide
        me = self.matrix_element('g g > g g g')
        exporter = Exporter()
        exporter.cmd_options = {'axial_gauge': 'True'}
        exporter.opt = {'axial_gauge': True}
        self.assertEqual(exporter.get_unknown_helicity_lines(me), [])

    def test_axial_gauge_requested(self):
        """the output option, and its refusal in the FD gauge (no vxxxxxr in
        the five-component HELAS library)"""

        requested = helas_call_writers.axial_gauge_requested
        self.assertFalse(requested(None))
        self.assertFalse(requested({'axial_gauge': 'False'}))
        self.assertTrue(requested({'axial_gauge': 'True'}))
        self.assertTrue(requested({'axial_gauge': True}))
        old = aloha.unitary_gauge
        try:
            aloha.unitary_gauge = 3
            # silent when asked per matrix element, and it warns every time it
            # is asked to -- once per output, not once per session
            with self.assertNoLogs('madgraph.helas_call_writers', 'WARNING'):
                self.assertFalse(requested({'axial_gauge': 'True'}))
            for _ in range(2):
                with self.assertLogs('madgraph.helas_call_writers', 'WARNING'):
                    self.assertFalse(requested({'axial_gauge': 'True'}, warn=True))
        finally:
            aloha.unitary_gauge = old


class CombineNameHashTest(unittest.TestCase):
    """The name of a long combined ALOHA routine is a hash of the names of
    the combined Lorentz structures: the call site (an amplitude, with the
    '%(tags)s' placeholder still to be filled) and ALOHA (which writes the
    routine) must hash the same string."""

    def test_long_amplitude_name_matches_the_routine(self):
        from aloha.aloha_writers import combine_name

        others = ['FFVV%d' % i for i in (110, 1110, 111, 114, 115, 131, 132, 141, 142, 193, 194)]
        # name written by ALOHA for the amplitude routine
        written = combine_name('FFVV1010', others, 0, [])
        self.assertTrue(written.startswith('ALOHA_'))
        # name of the call, the tags being known only when the call is written
        call = combine_name('FFVV1010', others, 0, [], unknown_tag=True)
        self.assertIn('%(tags)s', call)
        self.assertEqual(call % {'tags': '', 'propa': ''}, written)

    def test_short_amplitude_name_is_not_hashed(self):
        from aloha.aloha_writers import combine_name

        others = ['FFV2']
        written = combine_name('FFV1', others, 0, [])
        call = combine_name('FFV1', others, 0, [], unknown_tag=True)
        self.assertEqual(call % {'tags': '', 'propa': ''}, written)
        self.assertNotIn('ALOHA_', written)

    def test_long_wavefunction_name_matches_the_routine(self):
        from aloha.aloha_writers import combine_name

        others = ['FFVV%d' % i for i in (110, 1110, 111, 114, 115, 131, 132, 141, 142, 193, 194)]
        written = combine_name('FFVV1010', others, 3, [])
        call = combine_name('FFVV1010', others, 3, [], unknown_tag=True)
        self.assertEqual(call % {'tags': '', 'propa': ''}, written)


class FDPropagatorComplexMassTest(unittest.TestCase):
    """The FD gauge propagator projects the off-shell wavefunction with the
    5-momentum q = (q^mu, -i m): js2 contracts it with +i m, the value of
    -q(4). The routines used to write the conjugate of q(4), which is the same
    for a real mass and is not analytic in a complex one, so FD and unitary
    disagreed in the complex-mass scheme (2e-5 for b b > h b b QCD=0 with the
    width of the external h set to zero, see dev/notes/auto-fd-gauge.md). Outside
    the complex-mass scheme the routines are written as before."""

    @classmethod
    def setUpClass(cls):
        import madgraph.models.import_ufo as import_ufo
        cls.model = import_ufo.import_model('sm', options={'apply_flavor_grouping': False})

    def routine(self, language, complex_mass):
        """the FD gauge Z propagator routine FFV2_3 as *language* writes it"""
        import aloha.create_aloha as create_aloha
        saved = (aloha.complex_mass, aloha.unitary_gauge, aloha.loop_mode)
        aloha.complex_mass, aloha.unitary_gauge = complex_mass, 3
        try:
            aloha_model = create_aloha.AbstractALOHAModel.from_model(
                self.model, explicit_combine=True)
            aloha_model.add_Lorentz_object(self.model.get('lorentz'))
            aloha_model.compute_subset([(('FFV2',), [], 3)])
            text = dict(aloha_model)[('FFV2', 3)].write(
                output_dir=None, mode='no_include', language=language)
        finally:
            aloha.complex_mass, aloha.unitary_gauge, aloha.loop_mode = saved
        return text if isinstance(text, str) else '\n'.join(text)

    def test_fortran(self):
        text = self.routine('Fortran', complex_mass=True)
        self.assertIn('FDQ(4) = -CI*M3', text)
        self.assertIn('+FDQ(4)*V3%W(5))/FDNQ', text)
        self.assertNotIn('CONJG', text)
        # real mass: unchanged (the conjugate is the same number there)
        self.assertIn('-DCONJG(FDQ(4))*V3%W(5))/FDNQ',
                      self.routine('Fortran', complex_mass=False))

    def test_madmatrix(self):
        from madmatrix import model_handling
        text = self.routine(model_handling.MadMatrixALOHAWriter, complex_mass=True)
        # M3 is a cxtype: -i*M3 = ( Im M3, -Re M3 )
        self.assertIn('cxmake( M3.imag() + fptype_sv{ 0 }, -M3.real() + fptype_sv{ 0 } )',
                      text)
        self.assertIn('+ FDQ[4] * wV3[4] ) / FDNQ', text)
        self.assertNotIn('cxconj', text)
        text = self.routine(model_handling.MadMatrixALOHAWriter, complex_mass=False)
        self.assertIn('cxmake( fptype_sv{ 0 }, -M3 + fptype_sv{ 0 } )', text)
        self.assertIn('- cxconj( FDQ[4] ) * wV3[4] ) / FDNQ', text)

    def test_python_template(self):
        """wavefunctions.multiply_propagator_factor (the Python routines and
        `check`) is analytic in the mass: with m complex it is the continuation
        of the real-mass projection, not a function of conj(m)."""
        import aloha.template_files.wavefunctions as wavefunctions
        win = wavefunctions.WaveFunction(size=7)
        win.momenta = [500., 120., -80., 300.]
        win[2:7] = [0.3 + 0.1j, -0.2j, 0.7, 0.1 - 0.4j, 0.25 + 0.5j]

        def project(m):
            return list(wavefunctions.multiply_propagator_factor(win, m)[2:7])

        # an analytic function of m: the derivative along the real and the
        # imaginary axis agree (Cauchy-Riemann), d/d(Im m) = i d/d(Re m)
        m, h = 80.4 - 1.0j, 1e-4
        along_re = [(a - b) / (2 * h) for a, b in zip(project(m + h), project(m - h))]
        along_im = [(a - b) / (2 * h) for a, b in zip(project(m + 1j * h), project(m - 1j * h))]
        for d_re, d_im in zip(along_re, along_im):
            self.assertAlmostEqual(abs(d_im - 1j * d_re), 0., delta=1e-6 * (1 + abs(d_re)))


class ComplexMassCustomPropagatorTest(unittest.TestCase):
    """Complex-mass scheme: the mass argument is complex and carries the width,
    and there is no width argument. Every writer used to refuse any custom
    propagator denominator there, including the axial gauge q^2 (then (P.PBar) P^2) of a
    massless vector (check gauge). Now a propagator is written as it is unless
    its numerator or denominator uses the width, which is still refused."""

    @classmethod
    def setUpClass(cls):
        import madgraph.models.import_ufo as import_ufo
        cls.model = import_ufo.import_model('sm', options={'apply_flavor_grouping': False})

    def routine(self, request, language, gauge):
        import aloha.create_aloha as create_aloha
        saved = (aloha.complex_mass, aloha.unitary_gauge, aloha.loop_mode)
        aloha.complex_mass, aloha.unitary_gauge = True, gauge
        try:
            aloha_model = create_aloha.AbstractALOHAModel.from_model(
                self.model, explicit_combine=True)
            aloha_model.add_Lorentz_object(self.model.get('lorentz'))
            aloha_model.compute_subset([request])
            name = (request[0][0] + ''.join(request[1]), request[2])
            text = dict(aloha_model)[name].write(
                output_dir=None, mode='no_include', language=language)
        finally:
            aloha.complex_mass, aloha.unitary_gauge, aloha.loop_mode = saved
        return text if isinstance(text, str) else '\n'.join(text)

    def languages(self):
        from madmatrix import model_handling
        return ['Fortran', 'CPP', 'Python', model_handling.MadMatrixALOHAWriter]

    def test_axial_gauge_denominator_is_written(self):
        """the photon propagator of the axial gauge, [-g + q n' + n' q]/q^2:
        the denominator is the single TMP q^2. madmatrix evaluates that q^2
        from the momenta in denominator precision (dP3) and narrows it before
        the division, as the TMPs are at vertex precision"""
        from madmatrix import model_handling
        for language in self.languages():
            text = self.routine((('FFV1',), ['P0'], 3), language, 2)
            if language is model_handling.MadMatrixALOHAWriter:
                self.assertRegex(text, r'denom = .*/ static_cast<cxtype_amp_sv>\( \(\( '
                                 r'dP3\[0\] \* dP3\[0\] - dP3\[1\] \* dP3\[1\] - '
                                 r'dP3\[2\] \* dP3\[2\] - dP3\[3\] \* dP3\[3\] \)\) \);',
                                 str(language))
            else:
                self.assertRegex(text, r'denom = .*/ ?\( ?d?TMP\d+ ?\)', str(language))

    def test_width_in_the_propagator_is_refused(self):
        """1W, (-g + q q / (M^2 - i M W)): the width is in the numerator and in
        the denominator"""
        for language in self.languages():
            with self.assertRaisesRegex(Exception, 'uses the width', msg=str(language)):
                self.routine((('FFV2',), ['P1W'], 3), language, True)

    def test_dollar_propagator(self):
        """The $ exclusion (P1D) keeps the width inside its FCT definitions,
        (M -+ BWCUTOFF*W)**2, which the numerator and denominator checks do
        not see. In the complex-mass scheme the routine used to lose both W
        and BWCUTOFF from its arguments, although every call site passes
        BWCUTOFF: an uninitialised W3 (and the arguments shifted by one) in
        Fortran, no compilation in C++. Now BWCUTOFF stays an argument and
        the window uses the real pole mass and the width of the complex mass,
        M**2 = MR**2 - i MR W, which reproduce the fixed-width window."""
        from madmatrix import model_handling
        from aloha.aloha_writers import ALOHAWriterForFortranQP
        expected = {
            'Fortran': ['FFV2P1D_3(F1, F2, COUP, M3, BWCUTOFF,V3)',
                        'MR3 = SQRT(REAL(M3**2))', 'W3 = -AIMAG(M3**2)/MR3',
                        'FCT0 = ((MR3-W3*BWCUTOFF))**(2d0)'],
            # quadruple precision (MadLoop, aMC@NLO): the generic REAL/AIMAG
            # keep the kind of the complex*32 M3 -- DIMAG does not compile
            # there and DBLE would truncate the pole mass to double
            ALOHAWriterForFortranQP: ['complex*32 M3', 'real*16 MR3',
                        'MR3 = SQRT(REAL(M3**2))', 'W3 = -AIMAG(M3**2)/MR3',
                        'FCT0 = ((MR3-W3*BWCUTOFF))**(2q0)'],
            'CPP': ['std::complex<double> M3, double BWCUTOFF,ALOHAOBJ',
                    'MR3 = sqrt(real(M3*M3));', 'W3 = -imag(M3*M3)/MR3;',
                    'FCT0 = pow((MR3-W3*BWCUTOFF),2.);'],
            model_handling.MadMatrixALOHAWriter: [
                    'const fptype & BWCUTOFF',
                    'const fptype MR3 = sqrt( ( M3 * M3 ).real() );',
                    'const fptype W3 = -( M3 * M3 ).imag() / MR3;',
                    'FCT0 = cxpow( ( MR3 - W3 * BWCUTOFF ), two );']}
        for language, lines in expected.items():
            text = self.routine((('FFV2',), ['P1D'], 3), language, True)
            for line in lines:
                self.assertIn(line, text, str(language))
            # the FCTs use the real pole mass, never the complex M3
            fcts = [l for l in text.splitlines() if re.search(r'FCT[01] =', l)]
            self.assertEqual(len(fcts), 2, str(language))
            for fct in fcts:
                self.assertNotRegex(fct, r'\bM3\b', str(language))

    def test_width_in_the_numerator_only_is_refused(self):
        """the numerator is checked too, not only a custom denominator"""
        from aloha.aloha_writers import WriteALOHA

        class Stub(object):
            outgoing = 3
            tag = ['P1X']
            class routine(object):
                denominator = None
                expr = '( TMP0 * M3 * W3 )'
        with self.assertRaisesRegex(Exception, 'uses the width'):
            WriteALOHA.check_complex_mass_propagator(Stub())
        Stub.routine.expr = '( TMP0 * M3 * OM3 )'
        WriteALOHA.check_complex_mass_propagator(Stub())    # no width: fine


class PartonShowerGaugePropagatorTest(unittest.TestCase):
    """`set gauge axial`: the propagator of a massless vector is that of the
    parton-shower gauge (Hagiwara:2020tbx),
        [-g + (n q + q n)/(n.q)] / q^2,  n = (sgn(q0), -vec q/|vec q|),
    with n light-like for any q: the gauge direction of the FD gauge
    (define_gauge_dir), including its (sgn(q0), 0, 0, -sgn(q0)) at vec q = 0.
    The off-shell currents of the two gauges are then the same, component by
    component (it used n = (q0, -vec q), light-like on shell only)."""

    @classmethod
    def setUpClass(cls):
        import madgraph.models.import_ufo as import_ufo
        cls.model = import_ufo.import_model('sm', options={'apply_flavor_grouping': False})

    def python_routines(self, request, gauge):
        """{name: function} of the Python ALOHA routines of *request*"""
        import aloha.create_aloha as create_aloha
        saved = (aloha.complex_mass, aloha.unitary_gauge, aloha.loop_mode)
        aloha.complex_mass, aloha.unitary_gauge = False, gauge
        try:
            aloha_model = create_aloha.AbstractALOHAModel.from_model(
                self.model, explicit_combine=True)
            aloha_model.add_Lorentz_object(self.model.get('lorentz'))
            aloha_model.compute_subset(list(request))
            namespace = {}
            for routine in dict(aloha_model).values():
                exec(routine.write(output_dir=None, mode='mg5', language='Python'),
                     namespace)
        finally:
            aloha.complex_mass, aloha.unitary_gauge, aloha.loop_mode = saved
        return namespace

    def test_same_current_as_the_fd_gauge(self):
        """The currents of a gluon and of a photon in the axial and FD gauges,
        for a generic momentum, an s-channel one at rest (vec q = 0) and a
        t-channel one with q0 = 0, every helicity"""
        import aloha.template_files.wavefunctions as wf
        request = [(('VVV1',), ['P0'], 1), (('FFV1',), ['P0'], 3)]
        axial = self.python_routines(request, 2)
        fd = self.python_routines(request, 3)
        pa, pb = [500., 0., 0., 500.], [500., 0., 0., -500.]
        p3 = [500., 300., 0., 400.]                      # pa - p3: q0 = 0
        p4 = [400., -100., 200., (400.**2 - 100.**2 - 200.**2)**0.5]
        configurations = [(pa, -1, pb, -1), (pa, -1, p3, +1), (p3, +1, p4, +1)]
        for k1, s1, k2, s2 in configurations:
            nonzero = set()
            for h1 in (-1, 1):
                for h2 in (-1, 1):
                    # gluon current of two gluons, photon current of a pair
                    currents = [('VVV1P0_1', wf.vxxxxx(k1, 0., h1, s1),
                                 wf.vxxxxx(k2, 0., h2, s2))]
                    if s1 == s2 == -1:     # f f~ > a*
                        currents.append(('FFV1P0_3', wf.ixxxxx(k1, 0., h1, +1),
                                         wf.oxxxxx(k2, 0., h2, -1)))
                    else:                  # f > f a*
                        currents.append(('FFV1P0_3', wf.ixxxxx(k1, 0., h1, -s1),
                                         wf.oxxxxx(k2, 0., h2, s2)))
                    for name, w1, w2 in currents:
                        a = axial[name](w1, w2, 1., 0., 0.)
                        f = fd[name](w1, w2, 1., 0., 0.)
                        scale = max(abs(a.W[i]) for i in range(4))
                        if scale == 0.:
                            # helicity conservation of the massless fermions
                            self.assertEqual([f.W[i] for i in range(4)], [0.] * 4)
                            continue
                        nonzero.add(name)
                        for i in range(4):
                            self.assertAlmostEqual(a.W[i] / scale, f.W[i] / scale,
                                                   places=12, msg='%s %s' % (name, i))
            self.assertEqual(nonzero, set(['VVV1P0_1', 'FFV1P0_3']))

    def test_reference_vector_in_every_writer(self):
        """Every writer builds n/(n.q) (PSN) from the outgoing momentum and
        divides by q^2 only (no P.PBar)"""
        import aloha.create_aloha as create_aloha
        from madmatrix import model_handling
        expected = {'Fortran': 'PSN3(3) = -PSN3(0)',
                    'CPP': 'PSN3[3] = -PSN3[0];',
                    'Python': 'PSN3[3] = -PSN3[0]',
                    model_handling.MadMatrixALOHAWriter: '-P3[3] / psnQsafe, -PSN3[0] );'}
        saved = (aloha.complex_mass, aloha.unitary_gauge, aloha.loop_mode)
        aloha.complex_mass, aloha.unitary_gauge = False, 2
        try:
            aloha_model = create_aloha.AbstractALOHAModel.from_model(
                self.model, explicit_combine=True)
            aloha_model.add_Lorentz_object(self.model.get('lorentz'))
            aloha_model.compute_subset([(('FFV1',), ['P0'], 3)])
            routine = dict(aloha_model)[('FFV1P0', 3)]
            for language, line in expected.items():
                text = routine.write(output_dir=None, mode='no_include',
                                     language=language)
                text = text if isinstance(text, str) else '\n'.join(text)
                self.assertIn(line, text, str(language))
                self.assertNotIn('PB3', text, str(language))
        finally:
            aloha.complex_mass, aloha.unitary_gauge, aloha.loop_mode = saved


class TestZeroWidthPdgs(unittest.TestCase):
    """output standalone_fortran --zerowidth_decay=: the HelasCallWriter writes the listed
    propagators with a zero width, and the standalone exporter decides per
    matrix element which of the listed particles apply."""

    class _WF(object):
        def __init__(self, pdg, width, t_channel=False):
            self.data = {'pdg_code': pdg, 'width': width}
            self.t_channel = t_channel
        def get(self, key):
            return self.data[key]
        def get_call_key(self):
            return 'key'
        def is_t_channel(self):
            return self.t_channel

    CALL = 'CALL FFV1_1(W(1,3),W(1,1),GC_11,MDL_MT,MDL_WT,W(1,5))'

    def _writer(self, zero):
        writer = helas_call_writers.HelasCallWriter()
        writer.zerowidth_pdgs = frozenset(zero)
        writer['wavefunctions']['key'] = lambda wf: self.CALL
        return writer

    def test_listed_propagator_gets_zero_width(self):
        call = self._writer([6]).get_wavefunction_call(self._WF(-6, 'MDL_WT'))
        self.assertEqual(call, 'CALL FFV1_1(W(1,3),W(1,1),GC_11,MDL_MT, ZERO,W(1,5))')

    def test_other_propagators_are_untouched(self):
        for zero in ([], [24]):
            self.assertEqual(self._writer(zero).get_wavefunction_call(
                self._WF(6, 'MDL_WT')), self.CALL)

    def test_the_mass_is_never_touched(self):
        """Only the width argument: a width name that is a prefix of the mass
        name (or equal to nothing in the call) must not hit the mass."""
        writer = self._writer([6])
        writer['wavefunctions']['key'] = lambda wf: \
            'CALL FFV1_1(W(1,3),W(1,1),GC_11,MDL_WT2,MDL_WT,W(1,5))'
        self.assertEqual(writer.get_wavefunction_call(self._WF(6, 'MDL_WT')),
                         'CALL FFV1_1(W(1,3),W(1,1),GC_11,MDL_WT2, ZERO,W(1,5))')

    class _Leg(dict):
        pass

    class _Proc(object):
        def __init__(self, ids, ninitial):
            self.legs = []
            for i, pid in enumerate(ids):
                leg = TestZeroWidthPdgs._Leg(id=pid, state=i >= ninitial)
                self.legs.append(leg)
            self.ninitial = ninitial
        def get(self, key):
            return self.legs
        def get_ninitial(self):
            return self.ninitial

    class _ME(object):
        def __init__(self, *procs):
            self.procs = list(procs)
        def get(self, key):
            return self.procs

    def _active(self, option, *procs):
        class Exporter(object):
            get_zerowidth_pdgs = export_v4.ProcessExporterFortranSA.get_zerowidth_pdgs
        exporter = Exporter()
        exporter.cmd_options = {} if option is None else {'zerowidth_decay': option}
        return exporter.get_zerowidth_pdgs(self._ME(*procs))

    def test_production_uses_the_listed_final_state_particles(self):
        ttz = self._Proc([-11, 11, 6, -6, 23], 2)
        self.assertEqual(self._active('6,24', ttz), frozenset([6]))
        self.assertEqual(self._active('6,23', ttz), frozenset([6, 23]))

    def test_a_decay_uses_its_decaying_particle_only(self):
        """The W of t > e+ ve b keeps its width even when 24 is listed; the
        top of t > w+ b g is zeroed."""
        self.assertEqual(self._active('6,24', self._Proc([6, -11, 12, 5], 1)),
                         frozenset([6]))
        self.assertEqual(self._active('24', self._Proc([6, -11, 12, 5], 1)),
                         frozenset())
        self.assertEqual(self._active('6,24', self._Proc([-24, 11, -12], 1)),
                         frozenset([24]))

    def test_true_takes_every_external_particle(self):
        """True: the decaying particle of a decay (never the W it
        propagates), every final-state particle of a production."""
        for option in (True, 'True', 'true'):
            self.assertEqual(self._active(option, self._Proc([6, -11, 12, 5], 1)),
                             frozenset([6]))
            self.assertEqual(self._active(option, self._Proc([6, 24, 5, 21], 1)),
                             frozenset([6]))
            self.assertEqual(self._active(option,
                                          self._Proc([-11, 11, 6, -6, 23], 2)),
                             frozenset([6, 23]))
        for option in (False, 'False'):
            self.assertEqual(self._active(option, self._Proc([6, 24, 5, 21], 1)),
                             frozenset())

    def test_no_option_no_zero(self):
        self.assertEqual(self._active(None, self._Proc([6, 24, 5, 21], 1)),
                         frozenset())
        self.assertEqual(self._active('', self._Proc([6, 24, 5, 21], 1)),
                         frozenset())

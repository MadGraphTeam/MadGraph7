# Copyright (C) 2020-2026 CERN and UCLouvain.
# Licensed under the GNU Lesser General Public License (version 3 or later).
"""The hand-written three-gluon vertices of the C++ matrix elements
(madmatrix/gluon_vertices.py, backend/common/GluonKernels.h): for which models
they are used, which diagrams --gluon_tensor removes and puts back, and the calls
the recycler writes. |M|^2 is compared by the acceptance test
test_madmatrix_gluon_tensor_vs_diagrams."""

import copy
import os
import re
import tempfile
import unittest
from unittest import mock

import aloha
from madgraph.core import base_objects, diagram_generation, helas_objects
from madgraph.models import import_ufo
from madmatrix import gluon_vertices, model_handling


def matrix_element(model, ids, **orders):
    legs = base_objects.LegList([base_objects.Leg({'id': pdg, 'state': i > 1})
                                 for i, pdg in enumerate(ids)])
    amplitude = diagram_generation.Amplitude(
        base_objects.Process(dict(orders, legs=legs, model=model)))
    return helas_objects.HelasMatrixElement(amplitude)


class TestQCDGluonVertices(unittest.TestCase):
    """Only a model whose gluon vertices are those of QCD gets the routines."""

    @classmethod
    def setUpClass(cls):
        cls.model = import_ufo.import_model('sm')
        cls.found = gluon_vertices.qcd_gluon_vertices(cls.model)

    def modified(self, cubic=None, quartic=None, structure=None):
        """The vertices found in the model with its three-gluon and four-gluon
        interactions, or the Lorentz structure of a name, changed."""
        model = base_objects.Model()
        for key in ('particles', 'lorentz', 'parameters', 'couplings',
                    'interactions', 'running_elements'):
            if key in self.model:
                dict.__setitem__(model, key, self.model.get(key))
        interactions = base_objects.InteractionList()
        for interaction in self.model.get('interactions'):
            change = {self.found.cubic: cubic, self.found.quartic: quartic}.get(
                interaction.get('id'))
            if change:
                interaction = copy.deepcopy(interaction)
                change(interaction)
            interactions.append(interaction)
        dict.__setitem__(model, 'interactions', interactions)
        if structure:
            lorentz = copy.deepcopy(self.model.get('lorentz'))
            for one in lorentz:
                if one.name == structure[0]:
                    one.structure = structure[1]
            dict.__setitem__(model, 'lorentz', lorentz)
        return gluon_vertices.qcd_gluon_vertices(model)

    def test_standard_model(self):
        self.assertEqual(self.found.gluon, 21)
        self.assertEqual((self.found.coup3, self.found.coup4), ('GC_10', 'GC_12'))
        self.assertEqual(self.found.lorentz, 'VVV1')
        self.assertEqual(self.modified(), self.found)

    def test_loop_model(self):
        """The R2 and UV vertices of a loop model are not another vertex."""
        found = gluon_vertices.qcd_gluon_vertices(import_ufo.import_model('loop_sm'))
        self.assertIsNotNone(found)
        self.assertIsNotNone(found.quartic)

    def test_another_cubic_vertex(self):
        """Not QCD: no hand-written routine at all."""
        def two_couplings(interaction):
            interaction.set('couplings', {(0, 0): 'GC_10', (0, 1): 'GC_11'})
            interaction.set('lorentz', ['VVV1', 'VVV2'])
        self.assertIsNone(self.modified(cubic=two_couplings))

        structure = next(one.structure for one in self.model.get('lorentz')
                         if one.name == 'VVV1')
        for other in (structure + ' + P(1,2)*P(2,3)*P(3,1)',
                      structure.replace('P(3,1)', '2*P(3,1)', 1),
                      '-' + structure,
                      structure.replace('P(3,1)', 'P(3,2)', 1)):
            with self.subTest(structure=other):
                self.assertIsNone(self.modified(structure=('VVV1', other)))

    def test_another_quartic_vertex(self):
        """The three-gluon vertex is still that of QCD, the four-gluon one has
        to stay a diagram of its own."""
        def one_coupling(interaction):
            couplings = dict(interaction.get('couplings'))
            couplings[sorted(couplings)[0]] = 'GC_13'
            interaction.set('couplings', couplings)

        def exchanged(interaction):
            lorentz = list(interaction.get('lorentz'))
            interaction.set('lorentz', [lorentz[1], lorentz[0], lorentz[2]])

        def orders(interaction):
            interaction.set('orders', {'QCD': 2, 'NP': 1})

        for change in (one_coupling, exchanged, orders):
            with self.subTest(change=change.__name__):
                found = self.modified(quartic=change)
                self.assertEqual(found.cubic, self.found.cubic)
                self.assertIsNone(found.quartic)
                self.assertIsNone(found.coup4)
        name = next(one.name for one in self.model.get('lorentz')
                    if one.name == 'VVVV1')
        self.assertIsNone(self.modified(structure=(
            name, 'Metric(1,4)*Metric(2,3) + Metric(1,3)*Metric(2,4)')).quartic)

    def test_lorentz_terms(self):
        terms = gluon_vertices.lorentz_terms
        self.assertEqual(terms('P(1,2)*Metric(3,2) - P(2,1)'),
                         {(('Metric', 2, 3), ('P', 1, 2)): 1, (('P', 2, 1),): -1})
        for text in ('', '2*P(1,2)', 'P(1,2)*(Metric(1,2) - Metric(1,3))',
                     'P(1,2)/2', 'Epsilon(1,2,3,-1)*P(-1,1)', 'P(1,2) + P(1,2)'):
            with self.subTest(text=text):
                self.assertIsNone(terms(text))


class TestGluonTensor(unittest.TestCase):
    """The diagrams --gluon_tensor removes, and what it leaves behind."""

    @classmethod
    def setUpClass(cls):
        cls.model = import_ufo.import_model('sm')
        cls.vertices = gluon_vertices.qcd_gluon_vertices(cls.model)

    @staticmethod
    def state(element):
        return [(id(diagram), [id(wf) for wf in diagram.get('wavefunctions')],
                 [(id(amp), amp.get('number')) for amp in diagram.get('amplitudes')])
                for diagram in element.get('diagrams')]

    def test_remove_and_restore(self):
        for ids, before, after in (((21, 21, 21, 21), 6, 3),
                                   ((21, 21, 21, 21, 21), 45, 15),
                                   ((21, 21, 21, 21, 21, 21), 510, 105),
                                   ((21, 21, 6, -6, 21, 21), 159, 105),
                                   ((21, 6, 21, 6), 3, 3)):
            with self.subTest(process=ids):
                element = matrix_element(self.model, ids)
                numbers = [(amp, amp.get('number'))
                           for amp in element.get_all_amplitudes()]
                state = self.state(element)
                self.assertEqual(len(numbers), before)
                tensor = gluon_vertices.GluonTensor(element, self.vertices)
                self.assertIsNone(tensor.missing_terms())
                tensor.remove()
                self.assertEqual([amp.get('number') for amp in
                                  element.get_all_amplitudes()],
                                 list(range(1, after + 1)))
                self.assertEqual(len(element.get('diagrams')), len(state))
                made = set()
                for diagram in element.get('diagrams'):
                    made.update(wf.get('number') for wf in
                                diagram.get('wavefunctions'))
                    for amp in diagram.get('amplitudes'):
                        self.assertNotEqual(amp.get('interaction_id'),
                                            self.vertices.quartic)
                        for wf in amp.get('mothers'):
                            self.assertIn(wf.get('number'), made)
                tensor.restore()
                for amp, number in numbers:     # the exporter does this part
                    amp.set('number', number)
                self.assertEqual(self.state(element), state)
                self.assertEqual(element.removed_diagrams, frozenset())

    def test_incomplete_diagrams(self):
        """A process that keeps some of its diagrams only (a required or a
        forbidden propagator, a user filter) is left alone: a cubic diagram
        would bring four-gluon ones that are not there, or the other way."""
        element = matrix_element(self.model, (21, 21, 21, 21, 21))
        cubic = [i for i, diagram in enumerate(element.get('diagrams'))
                 if len(diagram.get('amplitudes')) == 1]
        for removed in (cubic[0], 3):
            with self.subTest(removed=removed):
                diagrams = helas_objects.HelasDiagramList(
                    diagram for i, diagram in enumerate(element.get('diagrams'))
                    if i != removed)
                partial = helas_objects.HelasMatrixElement()
                dict.__setitem__(partial, 'diagrams', diagrams)
                self.assertIn('not all those of QCD', gluon_vertices.GluonTensor(
                    partial, self.vertices).missing_terms())

    def test_gluon_count(self):
        """A pair of quarks counts as one gluon, of any flavour."""
        for ids, count in (((21, 21, 21, 21, 21), 5), ((21, 21, 6, -6, 21), 4),
                           ((2, -2, 21, 21, 21, 21), 5), ((21, 2, 2, 23, 21), 3),
                           ((2, -2, 6, -6, 21, 21, 21), 5)):
            process = base_objects.Process({'model': self.model, 'legs':
                base_objects.LegList([base_objects.Leg({'id': pdg, 'state': i > 1})
                                      for i, pdg in enumerate(ids)])})
            self.assertEqual(gluon_vertices.gluon_count(process, self.vertices), count)


class TestGluonExport(unittest.TestCase):
    """What the exporter writes, without a compiler."""

    @classmethod
    def setUpClass(cls):
        cls.model = import_ufo.import_model('sm')

    def export(self, ids, element=None, nlo_born_data=None, **options):
        """{file: text} of the P directory of a process, plain code."""
        element = element or matrix_element(self.model, ids)
        writer = model_handling.MadMatrixUFOHelasCallWriter(self.model)
        writer.cmd_options = options
        exporter = model_handling.OneProcessExporterMadMatrix(
            element, writer, nlo_born_data=nlo_born_data)
        with tempfile.TemporaryDirectory(prefix='madmatrix-gluon-') as path:
            exporter.path = path
            exporter.generate_process_files()
            files = {}
            for name in os.listdir(path):
                if name.endswith(('.inc', '.h', '.cc')):
                    with open(os.path.join(path, name)) as stream:
                        files[name] = stream.read()
        return files

    def test_on_by_default(self):
        """The four-gluon diagrams are only written with --gluon_tensor=False,
        where the plain code has the ALOHA routines; 'auto' starts at five
        gluons."""
        five, four = (21, 21, 21, 21, 21), (21, 21, 21, 21)
        plain = self.export(five, gluon_tensor='False')
        self.assertNotIn('gluon_', plain['EvaluateDiagrams.inc'])
        self.assertEqual(plain['EvaluateDiagrams.inc'].count('VVVV'), 30)
        tensor = self.export(five)['EvaluateDiagrams.inc']
        self.assertEqual(self.export(five, gluon_tensor='True')
                         ['EvaluateDiagrams.inc'], tensor)
        self.assertNotIn('VVV', tensor)
        self.assertEqual(tensor.count('gluon_vertex1<'), 15)
        self.assertEqual(self.export(five, gluon_tensor='auto')
                         ['EvaluateDiagrams.inc'], tensor)
        self.assertIn('VVVV', self.export(four, gluon_tensor='auto')
                      ['EvaluateDiagrams.inc'])
        self.assertNotIn('VVVV', self.export(four)['EvaluateDiagrams.inc'])

    def test_no_four_gluon_diagram(self):
        """A process without a four-gluon diagram is written as with
        --gluon_tensor=False: there is nothing to replace."""
        ids = (21, 21, 6, -6)
        self.assertEqual(self.export(ids), self.export(ids, gluon_tensor='False'))

    def test_nlo_born_keeps_its_diagrams(self):
        """The single-diagram weights of an NLO Born are those of the
        integration channels: it has its four-gluon diagrams, with or without
        the option, and says nothing about it."""
        ids = (21, 21, 21, 21)
        plain = self.export(ids, gluon_tensor='False')['EvaluateDiagrams.inc']
        for options in ({}, {'gluon_tensor': 'True'}):
            with mock.patch.object(model_handling.logger, 'warning') as warning:
                born = self.export(ids, nlo_born_data='', **options)
            warning.assert_not_called()
            self.assertEqual(born['EvaluateDiagrams.inc'], plain)

    def test_complex_mass_scheme(self):
        """The ALOHA calls have no width in the complex-mass scheme: the
        routines make the same calls as with one."""
        ids = (21, 21, 21, 21, 21)
        real = self.export(ids, gluon_tensor='True')['EvaluateDiagrams.inc']
        with mock.patch.object(aloha, 'complex_mass', True):
            plain = self.export(ids, gluon_tensor='False')['EvaluateDiagrams.inc']
            complex_mass = self.export(ids, gluon_tensor='True')['EvaluateDiagrams.inc']
        self.assertRegex(plain, r'VVV1P0_1<[^(]*\([^,]*,[^,]*,[^,]*, 1\.0, 0\., aloha_obj')
        self.assertEqual(complex_mass, real)

    def test_exported_twice(self):
        """The matrix element is as it was after an export: another one of the
        same object, with all the diagrams, writes what it always wrote."""
        ids = (21, 21, 6, -6, 21)
        before = self.export(ids, gluon_tensor='False')
        element = matrix_element(self.model, ids)
        self.export(ids, element)
        self.assertEqual(self.export(ids, element, gluon_tensor='False'), before)

    def test_split_orders(self):
        """A squared-order constraint that leaves one amplitude order: the
        removed diagrams have no orders to read."""
        ids = (21, 21, 21, 21)
        element = matrix_element(self.model, ids, split_orders=['QCD'],
                                 squared_orders={'QCD': 4},
                                 sqorders_types={'QCD': '=='})
        self.assertEqual(element.get_split_orders_mapping()[0], [(4,)])
        for name in ('EvaluateDiagrams.inc', 'ColorFlows.inc'):
            self.assertEqual(self.export(ids, element, gluon_tensor='True')[name],
                             self.export(ids, gluon_tensor='True')[name])

    def test_four_gluon_channel(self):
        """The diagrams stay when one of those with a four-gluon vertex is an
        integration channel: it would have no amplitude left."""
        ids = (21, 21, 21, 21, 21)
        limit = base_objects.Vertex.max_tpropa
        try:
            # what max_t_for_channel does: every diagram becomes a channel
            base_objects.Vertex.max_tpropa = 0
            plain = self.export(ids)
            with self.assertLogs(model_handling.logger, 'WARNING') as logs:
                tensor = self.export(ids, gluon_tensor='True')
        finally:
            base_objects.Vertex.max_tpropa = limit
        self.assertIn('integration channel', logs.output[0])
        self.assertEqual(tensor, plain)

    def test_interrupted_export(self):
        """An export that stops half way (Ctrl-C, disk full) leaves the matrix
        element as it was: the session can write it again."""
        ids = (21, 21, 6, -6, 21)
        before = self.export(ids)
        cls = model_handling.OneProcessExporterMadMatrix
        for method in ('edit_colordata', 'edit_colorflows', 'write_process_h_file'):
            with self.subTest(method=method):
                element = matrix_element(self.model, ids)
                with mock.patch.object(cls, method, side_effect=KeyboardInterrupt):
                    with self.assertRaises(KeyboardInterrupt):
                        self.export(ids, element, gluon_tensor='True')
                self.assertEqual(element.removed_diagrams, frozenset())
                self.assertEqual(self.export(ids, element), before)

    def test_tensor_slots(self):
        """A tensor is read only after the current it goes with was made, in
        the slot that current has at that point."""
        text = self.export((21, 21, 21, 21, 21, 21), gluon_tensor='True')[
            'EvaluateDiagrams.inc']
        size = int(re.search(r'cxtype_amp_sv x_sv\[(\d+)\]\[6\];', text).group(1))
        held, reads = {}, 0
        for line in text.split('\n'):
            match = re.match(r'\s*gluon_(current1|vertex1)<.*?>\( (.*) \);', line)
            if not match:
                continue
            args = match.group(2).split(', ')
            nlegs = 2 if match.group(1) == 'current1' else 3
            for wf, x in zip(args[0:2 * nlegs:2], args[1:2 * nlegs:2]):
                external = int(re.search(r'\d+', wf).group(0)) < 6
                self.assertEqual(x == 'nullptr', external, line)
                if not external:
                    self.assertEqual(held[x], wf, line)
                    reads += 1
            if nlegs == 2:
                self.assertRegex(args[-1], r'^x_sv\[\d+\]$')
                self.assertLess(int(re.search(r'\d+', args[-1]).group(0)), size)
                held = dict((x, wf) for x, wf in held.items() if wf != args[-2])
                held[args[-1]] = args[-2]
        self.assertGreater(reads, 105)

    def test_number_of_wavefunctions(self):
        """nwf of ProcessData.h is the number of slots the calls use, not that
        of the wavefunctions: they size an array of every page."""
        for ids in ((21, 21, 21, 21, 21), (21, 21, 6, -6, 21, 21)):
            files = self.export(ids)
            used = 1 + max(int(i) for i in re.findall(
                r'aloha_obj\[(\d+)\]', files['EvaluateDiagrams.inc']))
            self.assertIn('constexpr int nwf = %d;' % used, files['ProcessData.h'])

    def test_amplitude_numbers(self):
        """The amplitudes of one matrix element are numbered in their order."""
        element = matrix_element(self.model, (21, 21, 21, 21, 21, 21))
        exporter = model_handling.OneProcessExporterMadMatrix(
            element, model_handling.MadMatrixUFOHelasCallWriter(self.model))
        self.assertEqual([amp.get('number') for amp in element.get_all_amplitudes()],
                         list(range(1, 511)))
        self.assertEqual(len(exporter.amplitudes.get_all_amplitudes()), 510)


class TestCutDiagramCalls(unittest.TestCase):
    """The plain code of a big process, cut into functions."""

    @staticmethod
    def calls(ndiagrams):
        calls = ['preamble(); // of a crossing']
        for i in range(ndiagrams):
            calls += ['\n      // *** DIAGRAM %d OF %d ***' % (i + 1, ndiagrams),
                      'if( ( 0x1ULL >> iflavor ) & 0x1ULL ) {',
                      'FFV1_0<A>( aloha_obj[1], &amp_fp[0] );', '}']
        return calls + ['\n      // *** COLOR FLOWS FROM THE SHARED SUB-EXPRESSIONS ***'] \
            + ['jamp_sv[%d] += jampTmp_sv[0] - jampTmp_sv[1];' % i for i in range(4000)]

    def test_small_process_is_one_piece(self):
        cut = model_handling.OneProcessExporterMadMatrix.cut_diagram_calls
        calls = self.calls(5000)
        self.assertIs(cut(calls), calls)

    def test_pieces(self):
        cut = model_handling.OneProcessExporterMadMatrix.cut_diagram_calls
        calls = self.calls(5001)
        out = cut(calls)
        marks = ('      MG_DIAGRAMS_OPEN', '      MG_DIAGRAMS_CLOSE')
        self.assertEqual([call for call in out if call not in marks], calls)
        self.assertEqual(out[0], calls[0])      # what every piece reads
        inside, depth, namp = False, 0, []
        for call in out[1:]:
            if call in marks:
                self.assertEqual(inside, call == marks[1])
                self.assertEqual(depth, 0)      # no cut in a flavour guard
                inside = not inside
                namp += [0] if inside else []
                continue
            if 'COLOR FLOWS' not in call:
                self.assertTrue(inside, call)
            depth += call.count('{') - call.count('}')
            if inside:
                namp[-1] += call.count('&amp_fp[0]')
        self.assertFalse(inside)
        self.assertEqual(sum(namp), 5001)
        self.assertEqual(max(namp), 500)
        self.assertEqual(namp.count(0), 2)      # the color flows


class TestRecycledGluonCalls(unittest.TestCase):
    """The copies the recycler writes of the tagged three-gluon calls."""

    # g g > g g: one current per channel, and the amplitude that closes on it
    CALLS = ['vxxxxx<M_ACCESS, W_ACCESS>( momenta, 0., cHel[ihel][%d], %s, '
             'cFlavors[iflavor][%d], aloha_obj[%d], %d );' % (i, s, i, i, i)
             for i, s in enumerate(('-1', '-1', '+1', '+1'))]

    @classmethod
    def recipe(cls, tag, sign='1.0'):
        calls = list(cls.CALLS)
        for i, (a, b, c, d) in enumerate(((0, 1, 2, 3), (0, 2, 1, 3))):
            calls += [
                'VVV1P0_1<W_ACCESS, CD_ACCESS>( aloha_obj[%d], aloha_obj[%d], '
                'COUPs[0], %s, 0., 0., aloha_obj[4] ); //HRGLUON %s' % (a, b, sign, tag),
                'VVV1_0<W_ACCESS, A_ACCESS, CD_ACCESS>( aloha_obj[%d], aloha_obj[%d], '
                'aloha_obj[4], COUPs[0], 1.0, &amp_fp[0] ); //HRGLUON %s //HRAMP %d 3,3,3'
                % (c, d, tag, i + 1),
                '//HRFOLD %d' % (i + 1),
                'ampAll_sv[( ${row} * nParity + iParity ) * 2 + %d] = amp_sv[0];' % i,
                '//HRENDFOLD']
        return {'calls': calls, 'tables': True, 'gauge': 'U', 'max_stmts': 0,
                'chunk': '0', 'explicit': False, 'dialect': {}, 'crossing_preamble': '',
                'gluon_tensor': tag != '-',
                'post': {'mode': 'rows', 'ntmp': 0, 'namp': 2, 'lines': []},
                'helicities': [[a, b, c, d] for a in (-1, 1) for b in (-1, 1)
                               for c in (-1, 1) for d in (-1, 1)]}

    def recycled(self, *args, **options):
        exporter = model_handling.OneProcessExporterMadMatrix
        with tempfile.TemporaryDirectory(prefix='madmatrix-gluon-') as path:
            rows = exporter.write_recycled_recipe(
                path, self.recipe(*args, **options), range(1, 17), [])
            self.assertEqual(rows, 16)
            with open(os.path.join(path, 'HelRecycling.inc')) as stream:
                header = stream.read()
            with open(os.path.join(path, 'HelRecyclingCalls.inc')) as stream:
                return header, stream.read()

    def test_shared_kinematics(self):
        """The kinematics of a vertex are computed once for the helicity copies
        of its call, currents and amplitudes alike."""
        header, calls = self.recycled('-')
        self.assertNotIn('VVV1', calls)
        self.assertNotIn('MADMATRIX_HR_NX', header)
        self.assertNotIn('x_sv', calls)
        self.assertEqual(calls.count('gluon_current<'), 8)
        self.assertEqual(calls.count('gluon_kin<CD_ACCESS, true, false>'), 2)
        self.assertEqual(calls.count('gluon_kin<CD_ACCESS, false, false>'), 2)
        self.assertEqual(calls.count('{'), calls.count('}'))
        amplitudes = calls.count('gluon_vertex<') + sum(
            int(n) for n in re.findall(r'hrM, (\d+), hrF', calls))
        self.assertEqual(amplitudes, 32)

    def test_tensors(self):
        """With the four-gluon coupling in the tag, every current that an
        amplitude reads has a tensor in a slot of its own."""
        header, calls = self.recycled('COUPs[1]')
        self.assertIn('#define MADMATRIX_HR_NX 8 ', header)
        made = re.findall(r'gluon_current<W_ACCESS, false, false, true>\(.*'
                          r'(aloha_obj\[\d+\]), x_sv\[(\d+)\] \);', calls)
        self.assertEqual(sorted(int(x) for _, x in made), list(range(8)))
        slots = dict(made)
        self.assertEqual(calls.count('gluon_kin<CD_ACCESS, true, false>'), 2)
        self.assertEqual(calls.count('gluon_kin<CD_ACCESS, false, true>'), 2)
        tables = re.findall(r'hrM\[\] = \{ (.*?) \};[\s\S]*?hrX\[\] = \{ (.*?) \};',
                            calls)
        read = 0
        for members, xs in tables:
            members = re.findall(r'\{ (\d+),', members)
            self.assertEqual([slots['aloha_obj[%s]' % slot] for slot in members],
                             re.findall(r'(\d+)u', xs))
            read += len(members)
        self.assertEqual(read, 32)      # every amplitude is in a table

    def test_negative_coefficient(self):
        """The vertex is antisymmetric: a coefficient -1 exchanges two legs."""
        first = re.compile(r'gluon_current<.*?>\( _gk, (aloha_obj\[\d+\]), \w+, '
                           r'(aloha_obj\[\d+\])')
        plus = first.findall(self.recycled('COUPs[1]')[1])
        minus = first.findall(self.recycled('COUPs[1]', sign='-1.0')[1])
        self.assertEqual(len(plus), 8)
        self.assertEqual([(b, a) for a, b in plus], minus)


if __name__ == '__main__':
    unittest.main()

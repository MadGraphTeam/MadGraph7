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
"""Tests of madgraph/various/me_journal.py, the reader and replay of the ME
journal of an mg7 NLO output (dev/notes/nlo_mg7_fortran_free_phase3e.md,
"Item 3").

Pure Python on synthetic data: the journal format, the mapping of process
identities, the comparison rule and its counters, and the text of the
generated replay program. Building and running the replay needs a Fortran
output and gfortran, which these tests do not use.
"""

from __future__ import absolute_import

import array
import collections
import decimal
import json
import math
import os
import shutil
import struct
import tempfile
import unittest

import madgraph.various.me_journal as me_journal


def hexd(value):
    return struct.pack('>d', value).hex().upper()


def leg(pdg, final, tagged=False):
    return [pdg, final, [], tagged, None]


CONSTRAINTS = [[0, [], [], [['QCD', 2], ['QED', 4]], [], [], ['QCD', 'QED'],
                [], [], [], [], False], []]


def identity(*legs):
    return [CONSTRAINTS, list(legs)]


#: d d~ > e- e+ g and its incoming swap.
DDX = identity(leg(1, False), leg(-1, False), leg(11, True), leg(-11, True), leg(21, True))
DXD = identity(leg(-1, False), leg(1, False), leg(11, True), leg(-11, True), leg(21, True))

MANIFEST = {
    'version': 3, 'library_model': 'loop_sm', 'process_id': 'P0_QQx_emep',
    'nexternal': 5, 'split_order_names': ['QCD', 'QED'],
    'global_squared_orders': [[0, 4], [2, 4]],
    'real_matrix_elements': [{'id': 1, 'local_flavours': [[1, -1, 11, -11, 21],
                                                          [3, -3, 11, -11, 21]],
                              'local_squared_orders': [[2, 4]]}],
    'fks_rows': [{'fks_row': 1, 'topology': 1, 'real_me_id': 1, 'fortran_flavour_index': 1,
                  'madmatrix_flavour_index': 0, 'pdgs': [1, -1, 11, -11, 21],
                  'local_to_global': [2], 'identity': DDX}]}

#: A massless 2 -> 3 point that conserves momentum exactly in binary64.
POINT = [120., 0., 0., 120., 120., 0., 0., -120.,
         60., 60., 0., 0., 100., -60., 80., 0., 80., 0., -80., 0.]


#: The running constants of a journal (PARAM records), with a constant that
#: is not one of them.
RUNNING_PARAMETERS = [('umami:running_flavours', 5.), ('umami:running_g0:dim64f', 1.25),
                      ('umami:running_g0:runtoy', 1.0625), ('umami:other', 3.)]

#: A request with g_s at the extra scale and one without.
RUNNING_REQUESTS = [
    'REQ 1 kind=real row=1 real=1 flav=0 g=%s e=%s ge=%s p=%s'
    % (hexd(1.2), hexd(0.3), hexd(1.1), ','.join(hexd(x) for x in POINT)),
    'RES 1 local=%s' % hexd(2.5e-3),
    'REQ 2 kind=real row=1 real=1 flav=0 g=%s e=%s p=%s'
    % (hexd(1.2), hexd(0.3), ','.join(hexd(x) for x in POINT)),
    'RES 2 local=%s' % hexd(2.5e-3)]


def journal_lines(requests=None, tail='', manifest=MANIFEST, parameters=()):
    """A journal as a list of lines with their end of line; parameters
    are (name, value) of PARAM records."""
    lines = ['MG7 ME journal 1',
             'META exporter=mg7 period=1 pid=7 cwd=/tmp future=yes',
             'META MANIFEST-FILE=nlo_real_manifest.json']
    lines += ['MANIFEST ' + line for line in json.dumps(manifest, indent=2).split('\n')]
    lines += ['META CARD-FILE=../../Cards/param_card.dat',
              'CARD BLOCK MASS', 'CARD    23 9.118800e+01 # MZ', 'CARD ']
    lines += ['PARAM %s %s' % (name, hexd(value)) for name, value in parameters]
    if requests is None:
        requests = [
            'REQ 1 kind=real row=1 real=1 flav=0 g=%s e=%s mur=%s p=%s'
            % (hexd(1.2), hexd(0.3), hexd(91.188), ','.join(hexd(x) for x in POINT)),
            'RES 1 local=%s' % hexd(2.5e-3),
            'TIMING 1 future record',
            'REQ 2 kind=born row=1 g=%s' % hexd(1.2),
            'REQ 3 kind=real row=1 real=1 flav=0 g=%s e=%s unknown=1 p=%s'
            % (hexd(1.1), hexd(0.3), ','.join(hexd(x) for x in POINT)),
            'RES 3 local=%s w=%s,%s extra=1' % (hexd(-1.5), hexd(1.), hexd(2.))]
    return [line + '\n' for line in lines + requests] + ([tail] if tail else [])


class TestNumbers(unittest.TestCase):
    """The binary64 hexadecimal encoding of the journal."""

    def test_decode(self):
        self.assertEqual(me_journal.decode_real('3FF0000000000000'), 1.0)
        self.assertEqual(me_journal.decode_real('C000000000000000'), -2.0)
        self.assertEqual(me_journal.decode_real('0000000000000001'), 5e-324)
        self.assertEqual(me_journal.decode_real('3fb999999999999a'), 0.1)
        self.assertTrue(math.isnan(me_journal.decode_real('7FF8000000000000')))
        self.assertRaises(ValueError, me_journal.decode_real, '3FF00000')

    def test_round_trip(self):
        for value in (0.1, -1e-300, 2.0 ** -1074, 1.7976931348623157e308, 91.188):
            text = me_journal.encode_real(value)
            self.assertEqual(len(text), 16)
            self.assertEqual(me_journal.decode_real(text), value)

    def test_lists(self):
        values = me_journal.decode_reals('3FF0000000000000,4000000000000000,BFF0000000000000')
        self.assertEqual(list(values), [1.0, 2.0, -1.0])
        self.assertRaises(ValueError, me_journal.decode_reals, '3FF0000000000000,40')
        self.assertRaises(ValueError, me_journal.decode_reals, '')
        # the right number of digits and commas, but a comma out of place
        self.assertRaises(ValueError, me_journal.decode_reals, '3FF000000000000,03FF0000000000000')
        self.assertRaises(ValueError, me_journal.decode_reals, '3FF0000000000000,')


class TestJournalReading(unittest.TestCase):
    """Header, manifest, card and REQ/RES pairs."""

    def test_records(self):
        journal = me_journal.read_journal(journal_lines(), path='j.txt')
        self.assertEqual(journal.version, 1)
        self.assertEqual(journal.meta['pid'], '7')
        self.assertEqual(journal.meta['future'], 'yes')
        self.assertEqual(journal.manifest, MANIFEST)
        self.assertEqual(journal.card, 'BLOCK MASS\n   23 9.118800e+01 # MZ\n\n')
        self.assertEqual([request.id for request in journal.requests], [1, 3])
        first, second = journal.requests
        self.assertEqual((first.row, first.real, first.flav), (1, 1, 0))
        self.assertEqual((first.g, first.e, first.mur), (1.2, 0.3, 91.188))
        self.assertEqual(list(first.momenta), POINT)
        self.assertEqual(first.legs()[4], (80., 0., -80., 0.))
        self.assertEqual(list(first.local), [2.5e-3])
        self.assertIsNone(second.mur)
        self.assertEqual(list(second.weights), [1., 2.])
        self.assertIs(second.journal, journal)
        # unknown record types and kinds are counted, not fatal
        self.assertEqual(journal.skipped['record TIMING'], 1)
        self.assertEqual(journal.skipped['kind born'], 1)

    def test_incomplete_last_line(self):
        tail = 'REQ 4 kind=real row=1 real=1 flav=0 g=3FF33333'
        journal = me_journal.read_journal(journal_lines(tail=tail))
        self.assertEqual(len(journal.requests), 2)
        self.assertEqual(journal.skipped['incomplete last line'], 1)
        # a complete request whose result is missing is dropped too
        lines = journal_lines()[:-1]
        journal = me_journal.read_journal(lines)
        self.assertEqual([request.id for request in journal.requests], [1])
        self.assertEqual(journal.skipped['request without result'], 1)

    def test_max_requests(self):
        journal = me_journal.read_journal(journal_lines(), max_requests=1)
        self.assertEqual(len(journal.requests), 1)

    def test_refusals(self):
        # g_s at the extra scale, without the running constants
        lines = journal_lines(requests=RUNNING_REQUESTS)
        with self.assertRaises(me_journal.JournalError) as context:
            me_journal.read_journal(lines)
        self.assertIn('no running constants', str(context.exception))
        self.assertRaises(me_journal.JournalError, me_journal.read_journal,
                          ['MG7 ME journal 2\n'])
        self.assertRaises(me_journal.JournalError, me_journal.read_journal,
                          ['something else\n'])

    def test_running_constants(self):
        journal = me_journal.read_journal(journal_lines(
            requests=RUNNING_REQUESTS, parameters=RUNNING_PARAMETERS + RUNNING_PARAMETERS[:1]))
        self.assertEqual(journal.running, (5, collections.OrderedDict(
            [('dim64f', 1.25), ('runtoy', 1.0625)])))
        self.assertEqual(journal.parameters['umami:other'], 3.)
        first, second = journal.requests
        self.assertEqual((first.ge, first.mur), (1.1, None))
        self.assertIsNone(second.ge)
        # no running constants: a journal of a model without running parameters
        self.assertIsNone(me_journal.read_journal(journal_lines()).running)

    def test_running_refusals(self):
        def read(parameters, requests=RUNNING_REQUESTS):
            return me_journal.read_journal(journal_lines(requests=requests,
                                                         parameters=parameters))
        flavours, dim64f = RUNNING_PARAMETERS[:2]
        # two values of one constant
        self.assertRaises(me_journal.JournalError, read,
                          [flavours, dim64f, (dim64f[0], 1.5)])
        # no flavour number, or not one of 0 to 6
        for constants in ([dim64f], [(flavours[0], 7.), dim64f], [(flavours[0], 4.5), dim64f]):
            with self.assertRaises(me_journal.JournalError) as context:
                read(constants)
            self.assertIn('flavour number', str(context.exception))
        # a block name that is not one
        self.assertRaises(me_journal.JournalError, read,
                          [flavours, ('umami:running_g0:dim64f(1)', 1.)])
        lines = journal_lines(requests=RUNNING_REQUESTS, parameters=[flavours])
        lines.insert(-2, 'PARAM umami:running_flavours\n')
        self.assertRaises(me_journal.JournalError, me_journal.read_journal, lines)

    def test_request_identity_and_orders(self):
        journal = me_journal.read_journal(journal_lines())
        request = journal.requests[0]
        self.assertEqual(journal.request_identity(request), me_journal.freeze(DDX))
        self.assertEqual(journal.local_orders(request), [{'QCD': 2, 'QED': 4}])
        self.assertEqual(me_journal.mg7_values(request, ['QED', 'QCD']), {(4, 2): 2.5e-3})
        self.assertEqual(me_journal.mg7_values(request, ['QCD', 'QED', 'QNP']),
                         {(2, 4, 0): 2.5e-3})
        self.assertRaises(me_journal.ReplayError, me_journal.mg7_values, request, ['QCD'])
        # only the orders the run keeps (NLO_ORDERS)
        self.assertEqual(me_journal.mg7_values(request, ['QED', 'QCD'], (4, 99)), {(4, 2): 2.5e-3})
        self.assertEqual(me_journal.mg7_values(request, ['QED', 'QCD'], (2, 99)), {})
        self.assertEqual(me_journal.kept_reference({(4, 2): 1., (6, 0): 2.}, (4, 99)), {(4, 2): 1.})
        # another flavour of the real than the row's own takes its PDGs
        request.flav = 1
        legs = journal.request_identity(request)[1]
        self.assertEqual([state[0] for state in legs], [3, -3, 11, -11, 21])


class TestMapping(unittest.TestCase):
    """Process identities of the journal against the reference sectors."""

    def test_exact(self):
        self.assertEqual(me_journal.match_identity(DDX, DDX), [0, 1, 2, 3, 4])

    def test_incoming_swap(self):
        self.assertEqual(me_journal.match_identity(DDX, DXD), [1, 0, 2, 3, 4])

    def test_final_permutation(self):
        permuted = identity(leg(1, False), leg(-1, False), leg(21, True), leg(-11, True),
                            leg(11, True))
        self.assertEqual(me_journal.match_identity(DDX, permuted), [0, 1, 4, 3, 2])

    def test_identical_particles(self):
        """Identical legs keep their order: one consistent assignment."""
        request = identity(leg(21, False), leg(21, False), leg(1, True), leg(-1, True),
                           leg(21, True))
        candidate = identity(leg(21, False), leg(21, False), leg(21, True), leg(1, True),
                             leg(-1, True))
        self.assertEqual(me_journal.match_identity(request, candidate), [0, 1, 4, 2, 3])

    def test_no_match(self):
        # a final state cannot take an incoming leg
        crossed = identity(leg(1, False), leg(21, False), leg(11, True), leg(-11, True),
                           leg(1, True))
        self.assertIsNone(me_journal.match_identity(DDX, crossed))
        # another flavour, a tag or another constraint is another process
        self.assertIsNone(me_journal.match_identity(DDX, identity(
            leg(2, False), leg(-2, False), leg(11, True), leg(-11, True), leg(21, True))))
        self.assertIsNone(me_journal.match_identity(DDX, identity(
            leg(1, False), leg(-1, False), leg(11, True), leg(-11, True), leg(21, True, True))))
        other = [[0, [], [], [['QCD', 2], ['QED', 6]]] + CONSTRAINTS[0][4:], []]
        self.assertIsNone(me_journal.match_identity(DDX, [other, DDX[1]]))

    def reference(self):
        """Two P directories: the swapped one first, so that an exact match
        must win over an earlier permuted one; d and s grouped in sector 2."""
        sectors = [
            me_journal.ReferenceSector('P0_QxQ', 1, 1, [DXD]),
            me_journal.ReferenceSector('P0_QQx', 1, 2, [identity(
                leg(3, False), leg(-3, False), leg(11, True), leg(-11, True), leg(21, True))]),
            me_journal.ReferenceSector('P0_QQx', 2, 1, [identity(
                leg(3, False), leg(-3, False), leg(11, True), leg(-11, True), leg(21, True)),
                DDX])]
        return me_journal.Reference('/ref', sectors, {'P0_QxQ': ['QCD', 'QED'],
                                                      'P0_QQx': ['QCD', 'QED']})

    def test_map_identity(self):
        reference = self.reference()
        mapping = me_journal.map_identity(DDX, reference)
        self.assertEqual((mapping.pdir, mapping.sector, mapping.real), ('P0_QQx', 2, 1))
        self.assertTrue(mapping.exact)
        self.assertFalse(mapping.representative)
        # without the exact process, the incoming swap is found
        reference.sectors.pop()
        mapping = me_journal.map_identity(DDX, reference)
        self.assertEqual((mapping.pdir, mapping.sector, mapping.perm),
                         ('P0_QxQ', 1, [1, 0, 2, 3, 4]))
        self.assertFalse(mapping.exact)
        reference.sectors.pop(0)
        self.assertIsNone(me_journal.map_identity(DDX, reference))

    def test_map_requests(self):
        journal = me_journal.read_journal(journal_lines(), path='j.txt')
        reference = self.reference()
        reference.sectors.pop()
        groups, unmapped, rows = me_journal.map_requests([journal], reference)
        self.assertEqual(unmapped, [])
        (pdir, card, running), entries = list(groups.items())[0]
        self.assertEqual(pdir, 'P0_QxQ')
        self.assertEqual(card, me_journal.card_key(journal.card))
        self.assertIsNone(running)
        self.assertEqual([request.id for request, _ in entries], [1, 3])
        self.assertEqual(list(rows), [('j.txt', 1, 0)])
        momenta = me_journal.permute_momenta(entries[0][0].momenta, entries[0][1].perm)
        self.assertEqual(list(momenta[:8]), POINT[4:8] + POINT[:4])
        self.assertEqual(list(momenta[8:]), POINT[8:])
        reference.sectors.pop(0)
        groups, unmapped, _ = me_journal.map_requests([journal], reference)
        self.assertEqual(len(unmapped), 2)
        self.assertFalse(groups)

    def test_map_requests_running(self):
        """Journals with other running constants go through other runs."""
        reference = self.reference()
        journals = [me_journal.read_journal(journal_lines(
            requests=RUNNING_REQUESTS, parameters=parameters), path=path)
            for path, parameters in (
                ('a.txt', RUNNING_PARAMETERS), ('b.txt', RUNNING_PARAMETERS[1:2] + [
                    ('umami:running_flavours', 4.)]), ('c.txt', RUNNING_PARAMETERS[::-1]))]
        groups, unmapped, _ = me_journal.map_requests(journals, reference)
        self.assertEqual(unmapped, [])
        keys = list(groups)
        self.assertEqual(len(keys), 2)
        self.assertEqual(keys[0][2], (5, (('dim64f', 1.25), ('runtoy', 1.0625))))
        self.assertEqual(keys[1][2], (4, (('dim64f', 1.25),)))
        # the order of the PARAM records does not matter
        self.assertEqual([request.journal.path for request, _ in groups[keys[0]]],
                         ['a.txt', 'a.txt', 'c.txt', 'c.txt'])

    def test_nincoming(self):
        self.assertEqual(me_journal.nincoming(me_journal.freeze(DDX)), 2)


class TestComparison(unittest.TestCase):
    """The pass rule, the counters and the quadruple-precision verdicts."""

    def test_rule(self):
        compare = me_journal.compare
        self.assertEqual(compare({(2, 4): 1.0}, {(2, 4): 1.0}), (True, 0., 1.0))
        passed, relative, scale = compare({(2, 4): 1.0 + 5e-13}, {(2, 4): 1.0})
        self.assertTrue(passed)
        self.assertAlmostEqual(relative, 5e-13, delta=1e-16)
        passed, relative, _ = compare({(2, 4): 1.0 + 3e-12}, {(2, 4): 1.0})
        self.assertFalse(passed)
        self.assertAlmostEqual(relative, 3e-12, delta=1e-16)
        # tolerance relative to the largest reference component of the request
        self.assertTrue(compare({(2, 4): 1.0, (4, 2): 1e-3 + 5e-13},
                                {(2, 4): 1.0, (4, 2): 1e-3})[0])
        # a component on one side only: a mismatch unless below the bound
        self.assertTrue(compare({(2, 4): 1.0, (4, 2): 1e-13}, {(2, 4): 1.0})[0])
        passed, relative, _ = compare({(2, 4): 1.0}, {(2, 4): 1.0, (4, 2): 1e-6})
        self.assertFalse(passed)
        self.assertAlmostEqual(relative, 1e-6)
        # the absolute floor, and a reference that is zero: the relative
        # difference is the part beyond the floor, so what passes is 0
        self.assertEqual(compare({(2, 4): 1e-31}, {}), (True, 0., 0.))
        self.assertEqual(compare({(2, 4): 1e-35}, {}), (True, 0., 0.))
        self.assertEqual(compare({(6, 4): 1e-31}, {(6, 4): 2e-31}), (True, 0., 2e-31))
        self.assertEqual(compare({(2, 4): 1e-20}, {})[:2], (False, float('inf')))
        passed, relative, _ = compare({(6, 4): 1e-31}, {(6, 4): 2e-31}, floor=0.)
        self.assertFalse(passed)
        self.assertAlmostEqual(relative, 0.5)
        self.assertFalse(compare({(2, 4): 1.0}, {(2, 4): 1.0}, tolerance=-1)[0])
        # passed is exactly relative <= tolerance
        for a, b in ((1.0 + 3e-12, 1.0), (1e-25, 1.1e-25), (1e-31, 3e-31), (5., 5.)):
            passed, relative, _ = compare({(2, 4): a}, {(2, 4): b})
            self.assertEqual(passed, relative <= me_journal.DEFAULT_TOLERANCE, (a, b))

    def test_not_a_number(self):
        nan = float('nan')
        self.assertEqual(me_journal.compare({(2, 4): nan},
                                            {me_journal.NAN_KEY: nan})[:2], (True, 0.))
        self.assertEqual(me_journal.compare({(2, 4): nan}, {(2, 4): 1.})[:2],
                         (False, float('inf')))
        self.assertEqual(me_journal.compare({(2, 4): 1.}, {me_journal.NAN_KEY: nan})[:2],
                         (False, float('inf')))

    def test_tally(self):
        tally = me_journal.Tally('row 1', worst=2)
        made = []

        def record(name):
            def make():
                made.append(name)
                return {'name': name}
            return make

        for relative, name in ((0., 'a'), (2e-12, 'b'), (5e-8, 'c'), (2e-4, 'd'),
                               (5e-10, 'e'), (3e-2, 'f')):
            tally.add(relative, relative <= 1e-12, record(name))
        tally.add(0., True, None, nan=True)
        tally.add(0., True, None, floored=True)
        self.assertEqual(tally.requests, 8)
        self.assertEqual(tally.failed, 5)
        self.assertEqual(tally.nan, 1)
        self.assertEqual(tally.floored, 1)
        self.assertEqual(tally.worst_relative, 3e-2)
        self.assertEqual(tally.above, [5, 3, 2, 2, 1])
        self.assertEqual([item['name'] for item in tally.worst], ['f', 'd'])
        # the records of requests that are not kept are never made
        self.assertNotIn('e', made)
        summary = tally.as_dict()
        self.assertEqual(summary['floored'], 1)
        self.assertEqual(list(summary['above'].items()),
                         [('1e-12', 5), ('1e-09', 3), ('1e-07', 2), ('1e-05', 2),
                          ('0.001', 1)])

    def test_quad(self):
        D = decimal.Decimal
        quad = {(2, 4): D('1.0000000000000000000000000000001')}
        self.assertLess(me_journal.quad_distance({(2, 4): 1.0}, quad), 1e-30)
        self.assertAlmostEqual(me_journal.quad_distance({(2, 4): 1.0 + 2 ** -40}, quad),
                               2 ** -40, delta=1e-25)
        self.assertEqual(me_journal.quad_distance({(2, 4): float('nan')}, quad),
                         float('inf'))
        verdict = me_journal.quad_verdict
        self.assertEqual(verdict(1e-14, 1e-9), me_journal.VERDICT_FORTRAN_OFF)
        self.assertEqual(verdict(5e-9, 1e-9), me_journal.VERDICT_CONDITIONING)
        self.assertEqual(verdict(5e-8, 1e-9), me_journal.VERDICT_MG7_OFF)
        self.assertEqual(verdict(5e-8, 1e-9, inconsistency=1e-9),
                         me_journal.VERDICT_CONDITIONING)
        self.assertEqual(verdict(5e-6, 1e-15, inconsistency=1e-15),
                         me_journal.VERDICT_MG7_OFF)
        # a Fortran double that is not a number explains nothing
        inf = float('inf')
        self.assertEqual(verdict(0.9, inf, 0.), me_journal.VERDICT_MG7_OFF)
        self.assertEqual(verdict(1e-14, inf), me_journal.VERDICT_FORTRAN_OFF)
        self.assertEqual(verdict(5e-8, inf, inconsistency=1e-9),
                         me_journal.VERDICT_CONDITIONING)

    def test_input_inconsistency(self):
        self.assertEqual(me_journal.input_inconsistency(array.array('d', POINT)), 0.)
        shifted = list(POINT)
        shifted[17] += 1e-9   # p_x of the gluon: momentum no longer conserved
        value = me_journal.input_inconsistency(shifted)
        # (|dp_x| E_max + |p_g^2|) / min 2 p_i.p_j, here 2 p_3.p_5 = 9600
        expected = (1e-9 * 120 + (1e-9) ** 2) / 9600.
        self.assertAlmostEqual(value / expected, 1., places=6)

    def test_input_inconsistency_massive(self):
        # g g > t t~, back-to-back tops: an ordinary point, momentum
        # conserved exactly, the tops on their mass shell up to rounding
        mt = 173.
        pz = math.sqrt(500. ** 2 - mt ** 2)
        point = [500., 0., 0., 500., 500., 0., 0., -500.,
                 500., 0., 0., pz, 500., 0., 0., -pz]
        identity = [CONSTRAINTS, [leg(21, False), leg(21, False), leg(6, True), leg(-6, True)]]
        masses = me_journal.leg_masses(identity, {6: mt, 5: 4.7})
        self.assertEqual(masses, [0., 0., mt, mt])
        kappa = me_journal.input_inconsistency(point, 2, masses)
        self.assertLess(kappa, 1e-15)
        # a mass the replay does not know is bounded by rounding, it does
        # not count m^2 as an inconsistency (which would be 0.24 here)
        unknown = me_journal.input_inconsistency(point, 2)
        self.assertLess(unknown, 1e-13)
        # so a 50 % (or a 1e-10) mg7 error with Fortran equal to quad is
        # not explained
        for value in (kappa, unknown):
            for error in (0.5, 1e-10):
                self.assertEqual(me_journal.quad_verdict(error, 1e-16, value),
                                 me_journal.VERDICT_MG7_OFF)
        # a leg off its known shell beyond rounding still counts
        shifted = list(point)
        shifted[11] *= 1 + 1e-14
        shifted[15] *= 1 + 1e-14
        self.assertGreater(me_journal.input_inconsistency(shifted, 2, masses), 1e-13)

    def test_card_masses(self):
        card = ('BLOCK SMINPUTS # comment\n  1 1.325070e+02 # aEWM1\n'
                'Block mass\n  6 1.730000e+02 # MT\n  -5 4.7d0 # MB\n'
                '  25 1.250000e+02 # MH\n# 24 8.0e1 commented out\n'
                'DECAY 6 1.491500e+00 # WT\n  1 2.0e0\n'
                'BLOCK YUKAWA\n  6 1.730000e+02 # ymt\n')
        self.assertEqual(me_journal.card_masses(card), {6: 173., 5: 4.7, 25: 125.})


class TestReplaySource(unittest.TestCase):
    """The generated replay program and the parsing of its output."""

    def test_dispatch(self):
        source = me_journal.generate_replay_source({1: 1, 3: 1, 5: 2, 2: 1, 8: 3})
        self.assertNotIn('{{DISPATCH}}', source)
        lines = source.split('\n')
        index = lines.index('        CASE (1, 2, 3)')
        self.assertEqual(lines[index + 1], '          CALL SMATRIX1_AMP(P,RET,ANS)')
        index = lines.index('        CASE (5)')
        self.assertEqual(lines[index + 1], '          CALL SMATRIX2_AMP(P,RET,ANS)')
        index = lines.index('        CASE (8)')
        self.assertEqual(lines[index + 1], '          CALL SMATRIX3_AMP(P,RET,ANS)')
        self.assertIn('        SELECT CASE (SECTOR)', lines)
        self.assertIn('        CASE DEFAULT', lines)
        for text in ('CALL SETPARA(', 'CALL UPDATE_AS_PARAM()', 'GAL(1) = DCMPLX(EIN,0D0)',
                     'NFKSPROCESS = SECTOR', 'MU_R = MURIN', 'MODULE MC_BORN_TYPES',
                     'SUBROUTINE MC_CAPTURE_MODEL_STATE', 'FUNCTION HEX_TO_REAL',
                     'CALL AMP_SPLIT_POS_TO_ORDERS(POS, ORD)'):
            self.assertIn(text, source)
        # nothing that -freal-8-real-16 would not promote, no bit casts
        code = '\n'.join(line for line in lines if line[:1] not in ('C', 'c', '!')).upper()
        for text in ('TRANSFER', 'REAL(8)', 'REAL*8', 'KIND=8', 'COMPLEX(8)'):
            self.assertNotIn(text, code)
        # fixed form within the reference's 132 columns
        for line in lines:
            self.assertLessEqual(len(line), 132, line)
            if line and line[0] not in 'Cc!':
                self.assertTrue(line.startswith('      ') or line.startswith('     $'), line)

    def test_block_scales(self):
        source = me_journal.generate_replay_source({1: 1}, ['dim64f', 'runtoy'])
        self.assertNotIn('{{BLOCK_SCALES}}', source)
        lines = source.split('\n')
        index = lines.index('      BLOCK_SCALE(1) = MDL__DIM64F__SCALE')
        self.assertEqual(lines[index + 1], '      BLOCK_SCALE(2) = MDL__RUNTOY__SCALE')
        self.assertEqual(lines[index - 1], "      INCLUDE 'input.inc'")
        for text in ('FUNCTION ALPHAS(Q)', 'SUBROUTINE REPLAY_SET_RUNNING(NFLAV)',
                     'MAXJETFLAVOR = NFLAV', 'MUE_OVER_REF = EXTRA_RATIO',
                     'FIXED_EXTRA_SCALE = .FALSE.',
                     'IF (Q.EQ.EXTRA_SCALE .OR. NBLOCK.EQ.0) RETURN',
                     'MODEL_SCALE = EXTRA_SCALE/EXTRA_RATIO',
                     'IF (AT_CARD) CALL REPLAY_RUNNING_CARD(.FALSE.)',
                     'CALL REPLAY_EXTRA_SCALE_FIXED(AT_CARD)'):
            self.assertIn(text, source)
        # the first call of the C_RUNNING_<k> (UPDATE_AS_PARAM at a fixed
        # extra scale) is made before the requests, between saving and
        # restoring the card values
        order = ['CALL REPLAY_RUNNING_CARD(.TRUE.)', 'CALL REPLAY_EXTRA_SCALE_FIXED(.TRUE.)',
                 'CALL UPDATE_AS_PARAM()', 'CALL REPLAY_RUNNING_CARD(.FALSE.)',
                 'DO IREQ = 1, NREQ']
        positions = [source.index(text) for text in order]
        self.assertEqual(positions, sorted(positions))
        # without running parameters the subroutines only include files
        source = me_journal.generate_replay_source({1: 1})
        self.assertNotIn('{{BLOCK_SCALES}}', source)
        self.assertNotIn('{{RUNNING_CARD}}', source)
        self.assertNotIn('BLOCK_SCALE(1)', source)
        self.assertNotIn('CARD_VALUE', source)

    def test_running_card(self):
        source = me_journal.generate_replay_source({1: 1}, ['runtoy'],
                                                   running=['MDL_CZE', 'MDL_CQQ13'])
        self.assertNotIn('{{RUNNING_CARD}}', source)
        lines = source.split('\n')
        index = lines.index('      DOUBLE PRECISION CARD_VALUE(2)')
        self.assertEqual(lines[index - 2:index + 11], [
            "      INCLUDE 'input.inc'", "      INCLUDE 'coupl.inc'",
            '      DOUBLE PRECISION CARD_VALUE(2)', '      SAVE CARD_VALUE',
            '      IF (SAVE_VALUES) THEN',
            '        CARD_VALUE(1) = MDL_CZE', '        CARD_VALUE(2) = MDL_CQQ13',
            '      ELSE',
            '        MDL_CZE = CARD_VALUE(1)', '        MDL_CQQ13 = CARD_VALUE(2)',
            '      ENDIF', '      END', ''])

    def test_running_parameter_names(self):
        tmp = tempfile.mkdtemp()
        try:
            with open(os.path.join(tmp, 'couplings.f'), 'w') as stream:
                stream.write('      SUBROUTINE C_RUNNING_1(GMU)\n'
                             '        C0(1) = MDL_CQQ83\n'
                             '      MDL_CQQ83 = COUT(1)\n'
                             '      mdl_cqq13 = COUT(2)\n      END\n'
                             '      SUBROUTINE MP_C_RUNNING_1(GMU)\n'
                             '      MP__MDL_CQQ83 = COUT(1)\n      END\n'
                             '      SUBROUTINE C_RUNNING_2(GMU)\n'
                             '      MDL_CZE = COUT(1)\n      END\n')
            self.assertEqual(me_journal.running_parameter_names(tmp),
                             ['MDL_CQQ83', 'MDL_CQQ13', 'MDL_CZE'])
        finally:
            shutil.rmtree(tmp)

    def test_replay_input(self):
        journal = me_journal.read_journal(journal_lines(
            requests=RUNNING_REQUESTS, parameters=RUNNING_PARAMETERS))
        mapping = me_journal.Mapping('P0_QQx', 3, 1, [1, 0, 2, 3, 4], False, False)
        entries = [(request, mapping) for request in journal.requests]
        text = me_journal.replay_input(entries, True,
                                       me_journal.running_key(journal.running))
        lines = text.split('\n')
        self.assertEqual(lines[:3], ['2 1 5 2', hexd(1.25), hexd(1.0625)])
        first, second = lines[3].split(), lines[4].split()
        self.assertEqual(first[:3], ['3', '0', '1'])
        self.assertEqual(first[3:7], [hexd(1.2), hexd(0.3), hexd(0.), hexd(1.1)])
        # the momenta in the leg order of the reference
        self.assertEqual(first[7:11], [hexd(x) for x in POINT[4:8]])
        self.assertEqual(second[:3], ['3', '0', '0'])
        self.assertEqual(second[6], hexd(0.))
        self.assertEqual(lines[5:], [''])
        # the fixed-form read of the program: I8,1X,I1,1X,I1, then 1X,A16
        self.assertEqual(lines[3][:12], '       3 0 1')
        self.assertEqual(len(lines[3]), 12 + 17 * (4 + len(POINT)))
        # without running constants: no blocks, no flavours
        self.assertEqual(me_journal.replay_input(entries[1:]).split('\n')[0], '1 0 0 0')
        # ge = 0: the model set no extra scale, the parameters keep their card values
        entries[0][0].ge = 0.
        self.assertEqual(me_journal.replay_input(entries, True, me_journal.running_key(
            journal.running)).split('\n')[3].split()[:3], ['3', '0', '2'])

    def test_long_dispatch(self):
        sectors = dict((sector, 1) for sector in range(1, 31))
        text = me_journal.sector_dispatch(sectors)
        lines = text.split('\n')
        self.assertTrue(lines[0].startswith('        CASE (1, 2,'))
        self.assertTrue(lines[0].endswith(','))
        self.assertTrue(lines[1].startswith('     $    13, '))
        self.assertTrue(lines[2].endswith('30)'))
        self.assertEqual(lines[3], '          CALL SMATRIX1_AMP(P,RET,ANS)')

    def test_make_printer(self):
        names = ('FC', 'FFLAGS', 'openmp')
        text = me_journal.make_printer(names)
        self.assertIn('\n\t@:\n', text)
        self.assertIn('$(info @@FFLAGS@@$(FFLAGS))', text)
        output = '@@FC@@gfortran\nnoise\n@@FFLAGS@@-O2 -ffixed-line-length-132 -I ../MODEL\n'
        self.assertEqual(me_journal.parse_make_print(output, names),
                         {'FC': 'gfortran', 'FFLAGS': '-O2 -ffixed-line-length-132 -I ../MODEL',
                          'openmp': ''})

    def test_parse_output(self):
        text = ['R 1 1 0\n', '2 2 4 1.250000000000000000000000000000000000E-0003\n',
                'R 2 0 1\n', 'R 3 2 0\n', '1 0 4 -2.5E+0001\n', '2 2 4 1.0E+0000\n']
        results = me_journal.parse_replay_output(text)
        self.assertEqual(results[0], {(2, 4): 1.25e-3})
        self.assertTrue(math.isnan(results[1][me_journal.NAN_KEY]))
        self.assertEqual(results[2], {(0, 4): -25., (2, 4): 1.})
        exact = me_journal.parse_replay_output(text[:2], exact=True)
        self.assertEqual(exact[0][(2, 4)], decimal.Decimal('1.25E-3'))
        self.assertRaises(me_journal.ReplayError, me_journal.parse_replay_output, ['x\n'])


class TestReferenceFiles(unittest.TestCase):
    """What the replay reads from the reference output."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='me_journal_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def write(self, name, text):
        path = os.path.join(self.tmp, name)
        with open(path, 'w') as stream:
            stream.write(text)
        return path

    def test_digest(self):
        path = self.write('matrix_1.f', 'C one\n')
        missing = os.path.join(self.tmp, 'none.f')
        first = me_journal._digest([path, missing], ['card'])
        self.assertEqual(first, me_journal._digest([path, missing], ['card']))
        self.assertNotEqual(first, me_journal._digest([path, missing], ['other card']))
        self.write('matrix_1.f', 'C two\n')
        self.assertNotEqual(first, me_journal._digest([path, missing], ['card']))
        os.makedirs(os.path.join(self.tmp, 'MODEL'))
        self.write(os.path.join('MODEL', 'couplings.f'), '')
        self.write(os.path.join('MODEL', 'couplings.o'), '')
        self.assertEqual([os.path.basename(name) for name in
                          me_journal._tree_files(os.path.join(self.tmp, 'MODEL'))],
                         ['couplings.f'])

    def test_order_names(self):
        path = self.write('orders.inc', "      CHARACTER*3 ORDERNAMES(NSPLITORDERS)\n"
                                        "      DATA ORDERNAMES / 'QCD', 'QED' /\n")
        self.assertEqual(me_journal.read_order_names(path), ['QCD', 'QED'])

    def test_load_reference(self):
        pdir = os.path.join(self.tmp, 'SubProcesses', 'P0_QQx')
        os.makedirs(pdir)
        with open(os.path.join(pdir, 'born_support.json'), 'w') as stream:
            json.dump({'sectors': [{'sector': 1, 'real': 2, 'processes': [DDX]}]}, stream)
        with open(os.path.join(pdir, 'orders.inc'), 'w') as stream:
            stream.write("      DATA ORDERNAMES / 'QED', 'QCD' /\n"
                         "      DATA BORN_ORDERS / 2, 198 /\n"
                         "      DATA NLO_ORDERS / 2, 200 /\n")
        os.makedirs(os.path.join(self.tmp, 'SubProcesses', 'P0_other'))
        reference = me_journal.load_reference(self.tmp)
        self.assertEqual(reference.order_names, {'P0_QQx': ['QED', 'QCD']})
        self.assertEqual(reference.nlo_orders, {'P0_QQx': (2, 200)})
        self.assertEqual(reference.pdir_sectors('P0_QQx'), {1: 2})
        self.assertEqual(reference.sectors[0].processes, [me_journal.freeze(DDX)])
        self.assertRaises(me_journal.ReplayError, me_journal.load_reference,
                          os.path.join(self.tmp, 'SubProcesses'))

    def test_param_card_inc(self):
        ident = self.write('ident_card.dat', 'c  comment\nmass 23 mdl_MZ\n\n'
                                             'decay 23 mdl_WZ\nloop 1 MU_R\n')
        card = ('BLOCK MASS\n  23 9.1187654321e+01 # MZ\n'
                'DECAY 23 2.441404e+00 # WZ\n')
        text = me_journal.write_param_card_inc(card, ident, os.path.join(self.tmp, 'none'),
                                               None, need_mp=True)
        values = {}
        for line in text.split('\n'):
            if line:
                self.assertTrue(line.startswith('      '), line)
                name, value = line.split(' = ')
                values[name.strip()] = value
        # every digit of the card, where treatcards keeps 7
        self.assertEqual(float(values['mdl_MZ'].replace('d', 'e')), 91.187654321)
        self.assertEqual(values['mp__mdl_MZ'], '91.187654321_16')
        self.assertEqual(float(values['mdl_WZ'].replace('d', 'e')), 2.441404)
        # a missing loop block takes the reference scale
        self.assertEqual(float(values['MU_R'].replace('d', 'e')), 91.188)
        self.assertEqual(len(values), 6)
        # the entries the NLO run compiles differently from the card
        text = me_journal.write_param_card_inc(card, ident, os.path.join(self.tmp, 'none'),
                                               None, need_mp=False,
                                               overrides={('decay', (23,)): 0.})
        values = dict(line.strip().split(' = ') for line in text.split('\n') if line)
        self.assertEqual(float(values['mdl_WZ'].replace('d', 'e')), 0.)
        self.assertEqual(float(values['mdl_MZ'].replace('d', 'e')), 91.187654321)

    def test_nlo_card_overrides(self):
        """The widths an NLO run sets to zero: those of the coloured Born
        particles (the top of g g > t t~), from the reference's UFO model."""
        from madgraph.various import banner
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))))
        internal = os.path.join(self.tmp, 'bin', 'internal')
        os.makedirs(internal)
        os.symlink(os.path.join(root, 'models', 'loop_sm'), os.path.join(internal, 'ufomodel'))
        pdir = os.path.join(self.tmp, 'SubProcesses', 'P0_gg_ttx')
        os.makedirs(pdir)
        with open(os.path.join(self.tmp, 'SubProcesses', 'subproc.mg'), 'w') as stream:
            stream.write('P0_gg_ttx\n')
        with open(os.path.join(pdir, 'born_support.json'), 'w') as stream:
            json.dump({'born_pdgs': [[21, 21, 6, -6]]}, stream)
        banner.ProcCharacteristic().write(
            os.path.join(self.tmp, 'SubProcesses', 'proc_characteristics'))
        card = ('BLOCK MASS\n  6 1.730000e+02 # MT\n 23 9.118800e+01 # MZ\n'
                'DECAY 6 1.491500e+00 # WT\nDECAY 23 2.441404e+00 # WZ\n'
                'DECAY 24 2.047600e+00 # WW\n')
        import sys
        path = list(sys.path)
        self.assertEqual(me_journal.nlo_card_overrides(self.tmp, card),
                         {('decay', (6,)): 0.})
        self.assertEqual(sys.path, path)
        # a reference without its UFO model cannot say
        shutil.rmtree(os.path.join(self.tmp, 'bin'))
        self.assertRaises(me_journal.ReplayError, me_journal.nlo_card_overrides,
                          self.tmp, card + '\n')


if __name__ == '__main__':
    unittest.main()

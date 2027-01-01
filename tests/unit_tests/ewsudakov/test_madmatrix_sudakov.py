################################################################################
#
# Copyright (c) 2026 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this
# distribution.
#
################################################################################
"""The EW Sudakov amplitudes of the MadMatrix NLO Born libraries
(madmatrix/nlo_ewsudakov.py, backend/common/EWSudakov.h and
dev/notes/nlo_madmatrix_ewsudakov_phase3f.md): their tables, and their values
against exact relations with the Born of the same library."""

from __future__ import absolute_import

import fractions
import json
import os
import shutil
import subprocess
import sys
import tempfile
import types
import unittest
from pathlib import Path

from madmatrix import nlo_ewsudakov


class TestTables(unittest.TestCase):
    """The pieces of EWSudakovData.h"""

    def test_order_pairs(self):
        """The products of two amplitude orders that make a squared order"""
        orders = [(2, 0), (0, 2)]
        pairs = nlo_ewsudakov.order_pairs
        self.assertEqual(pairs(orders, orders, (4, 0)), [(0, 0)])
        self.assertEqual(pairs(orders, orders, (2, 2)), [(0, 1), (1, 0)])
        self.assertEqual(pairs(orders, [(0, 2)], (2, 2)), [(0, 0)])
        self.assertEqual(pairs(orders, orders, (6, 0)), [])
        self.assertEqual(pairs(orders, orders, None), [])

    def test_colour_entry(self):
        """A colour factor is a constant expression, not a rounded decimal"""
        entry = nlo_ewsudakov.colour_entry
        self.assertEqual(entry(fractions.Fraction(-1, 3)), '-1. / 3.')
        self.assertEqual(entry(fractions.Fraction(9)), '9.')
        self.assertEqual(entry(1), '1.')

    def test_reshuffling(self):
        """The legs whose mass changes, and both of two final legs if one does"""
        masses = {24: 'mdl_MW', 23: 'mdl_MZ', 22: 'ZERO', 1: 'ZERO', 2: 'ZERO',
                  5: 'mdl_MB', 6: 'mdl_MT', 25: 'mdl_MH', -251: 'mdl_MW'}

        class Model(object):
            def get_particle(self, pdg):
                return {'mass': masses.get(pdg, masses.get(-pdg))}

        def moves(legs, old, new):
            return nlo_ewsudakov.reshuffling(dict(legs=legs, pdgs=[old, new]), Model())
        self.assertEqual(moves([1, 2], [2, -2], [1, -1]), [])
        self.assertEqual(moves([3], [23], [22]), [(3, 'mdl_MZ', 'ZERO')])
        self.assertEqual(moves([1, 3], [1, 24], [2, 23]), [(3, 'mdl_MW', 'mdl_MZ')])
        self.assertEqual(moves([3, 4], [24, -251], [23, 25]),
                         [(3, 'mdl_MW', 'mdl_MZ'), (4, 'mdl_MW', 'mdl_MH')])
        self.assertEqual(moves([3, 4], [6, -251], [5, -251]),
                         [(3, 'mdl_MT', 'mdl_MB'), (4, 'mdl_MW', 'mdl_MW')])

    def test_shifted_parameters(self):
        """The top Yukawa moves with the mass, but for the complex-mass scheme, where
        it is computed from it; another parameter that is no input is left for the
        library to refuse"""
        def names(model, *inputs):
            externals = [types.SimpleNamespace(name=name) for name in inputs]
            return nlo_ewsudakov.shifted_parameters(
                {'name': model, 'parameters': {('external',): externals}})
        both = names('loop_qcd_qed_sm_Gmu_forSudakov', 'mdl_MT', 'mdl_ymt')
        self.assertEqual(both[0], ('mdl_Gf', 1))
        self.assertEqual([name for name, component in both if component == 4], ['mdl_MT', 'mdl_ymt'])
        derived = names('loop_qcd_qed_sm_aMZ_forSudakov', 'mdl_MT')
        self.assertEqual(derived[0], ('aEWM1', 1))
        self.assertEqual(derived[1:], [entry for entry in both[1:] if entry[0] != 'mdl_ymt'])


# The blocks of a library at some points of a 2 > 2 process with final masses mass:
# keys are those of umami.h. argv: header, card, name of the final mass or 0, libraries
# (the scalar one, the SIMD ones, the dual-number one whose name ends in _dual.so)
EVALUATE = r'''
import ctypes, json, math, random, re, sys
from ctypes import byref, c_double, c_int, c_size_t, c_void_p
header, card, mass_name = sys.argv[1:4]
keys, text = {}, re.sub(r'//.*', '', re.sub(r'/\*.*?\*/', '', open(header).read(), flags=re.S))
for body in re.findall(r'enum\s*\w*\s*\{(.*?)\}', text, re.S):
    value = -1
    for item in filter(None, map(str.strip, body.split(','))):
        name, _, given = item.partition('=')
        value = int(given, 0) if given.strip() else value + 1
        keys[name.strip()] = value


class Library(object):
    def __init__(self, path):
        self.lib, self.handle = ctypes.CDLL(path), c_void_p()
        assert self.lib.umami_initialize(byref(self.handle), card.encode()) == 0
        self.nhel = self.meta('HELICITY_COUNT')

    def meta(self, name, size=1):
        values = (c_int * size)()
        assert self.lib.umami_get_meta(keys['UMAMI_META_' + name], values) == 0, name
        return list(values) if size > 1 else values[0]

    def parameter(self, name, value=None):
        real, imag = c_double(value or 0.), c_double()
        if value is None:
            assert self.lib.umami_get_parameter(self.handle, name.encode(), byref(real), byref(imag)) == 0
            return real.value
        assert self.lib.umami_set_parameter(self.handle, name.encode(), real, imag) == 0

    def __call__(self, points, stride, offset, **sizes):
        """{output: [values at each point]}, of arrays of stride points read from offset"""
        n, hole = len(points), 1e300
        momenta = [hole] * (16 * stride)
        for e, p in enumerate(points):
            for i in range(4):
                for k in range(4):
                    momenta[offset + e + stride * (i + 4 * k)] = p[i][k]
        inputs = [('MOMENTA', (c_double * len(momenta))(*momenta)),
                  ('ALPHA_S', (c_double * stride)(*[0.118] * stride)),
                  ('FLAVOR_INDEX', (c_int * stride)())]
        outputs = [(name, (c_double * (size * stride))(*[hole] * (size * stride))) for name, size in sizes.items()]
        pointers = lambda arrays: (c_void_p * len(arrays))(*[ctypes.cast(a, c_void_p).value for _, a in arrays])
        numbers = lambda kind, arrays: (c_int * len(arrays))(*[keys['UMAMI_%s_%s' % (kind, name)] for name, _ in arrays])
        code = self.lib.umami_matrix_element(
            self.handle, c_size_t(n), c_size_t(stride), c_size_t(offset), c_size_t(len(inputs)), numbers('IN', inputs),
            pointers(inputs), c_size_t(len(outputs)), numbers('OUT', outputs), pointers(outputs))
        assert code == 0, code
        result = {}
        for name, array in outputs:
            outside = [array[e + stride * i] for i in range(sizes[name]) for e in range(stride)
                       if not offset <= e < offset + n]
            assert all(value == hole for value in outside), name
            result[name] = [[array[offset + e + stride * i] for i in range(sizes[name])] for e in range(n)]
        return result


plain = Library(sys.argv[4])
norders, nint = plain.meta('SQUARED_ORDER_COUNT'), plain.meta('EW_SUDAKOV_INTERFERENCE_COUNT')
mass = plain.parameter(mass_name) if mass_name != '0' else 0.
rng, points = random.Random(5), []
for _ in range(11):
    energy = 400. * (1 + rng.random())
    momentum = math.sqrt(energy**2 - mass**2)
    z, phi = rng.uniform(-0.9, 0.9), rng.uniform(0, 6.28)
    r = math.sqrt(1 - z * z)
    k = [momentum * r * math.cos(phi), momentum * r * math.sin(phi), momentum * z]
    points.append([[energy, 0, 0, energy], [energy, 0, 0, -energy], [energy] + k, [energy] + [-x for x in k]])
sizes = dict(SQUARED_ORDERS=norders, EW_SUDAKOV_DIAGONAL=plain.nhel, EW_SUDAKOV_LO2=plain.nhel,
             EW_SUDAKOV_INTERFERENCE=2 * plain.nhel * nint)
report = plain(points, 11, 0, **sizes)
libraries = sys.argv[5:]
report['simd'] = [Library(path)(points, 11, 0, **sizes) for path in libraries if not path.endswith('_dual.so')]
report['single'] = [plain([p], 1, 0, **sizes)['EW_SUDAKOV_INTERFERENCE'][0] for p in points]
report['strided'] = plain(points[2:5], 9, 4, **sizes)['EW_SUDAKOV_INTERFERENCE']
report['powers'] = plain.meta('SQUARED_ORDER_POWERS', 2 * norders)
report['interferences'] = plain.meta('EW_SUDAKOV_INTERFERENCES', 6 * nint)
report['helicities'] = plain.meta('HELICITIES', 4 * plain.nhel)
if libraries and libraries[-1].endswith('_dual.so'):
    dual = Library(libraries[-1])
    assert dual.lib.umami_set_parameter_derivative(dual.handle, mass_name.encode(), c_double(1.)) == 0
    report['derivative'] = dual(points, 11, 0, EW_SUDAKOV_DERIVATIVE=dual.nhel)['EW_SUDAKOV_DERIVATIVE']
    step, shifted = 1e-3 * mass, []
    for factor in (1, -1, 2, -2):
        plain.parameter(mass_name, mass + factor * step)
        shifted.append(plain(points, 11, 0, EW_SUDAKOV_DIAGONAL=plain.nhel)['EW_SUDAKOV_DIAGONAL'])
    report['difference'] = [[(8 * (a - b) - (c - d)) / (12 * step) for a, b, c, d in zip(*rows)]
                            for rows in zip(*shifted)]
print(json.dumps(report))
'''


@unittest.skipUnless(shutil.which('g++') and shutil.which('make'), 'requires a C++ compiler')
class TestLibrary(unittest.TestCase):
    """The blocks of a library, for processes of the sm"""

    @classmethod
    def setUpClass(cls):
        cls.directory = Path(tempfile.mkdtemp(prefix='madmatrix_sudakov_'))
        cls.addClassCleanup(shutil.rmtree, str(cls.directory), True)

    def blocks(self, name, process, mass, more=False):
        """What EVALUATE reports of the Born library of process: the scalar one and, with
        more, those of the vector units of this machine and that of the derivatives"""
        from madgraph.interface.master_interface import MasterCmd
        root = self.directory / name
        interface = MasterCmd()
        cwd = os.getcwd()
        try:
            for command in ('set automatic_html_opening False --no_save',
                            'set low_mem_multicore_nlo_generation False --no_save',
                            'import model sm', 'generate %s --ewsudakov' % process,
                            'output %s --me_exporter=mg7 -nojpeg' % root):
                interface.exec_cmd(command, errorhandling=False, printcmd=False, precmd=True, postcmd=True)
        finally:
            os.chdir(cwd)
        library = root / 'SubProcesses' / 'PMM_B1_B'
        builds = [['BACKEND=scalar', 'FPTYPE=d']]
        if more:
            # FPTYPE=f has four lanes or more on every machine
            builds += [['BACKEND=auto', 'FPTYPE=d'], ['BACKEND=auto', 'FPTYPE=f'],
                       ['BACKEND=scalar', 'FPTYPE=d', 'DUAL=1']]
        paths = []
        for settings in builds:
            built = subprocess.run(['make', '-j4', 'lib', 'USEBUILDDIR=1'] + settings,
                                   cwd=library, capture_output=True, text=True)
            self.assertEqual(built.returncode, 0, built.stdout[-2000:] + built.stderr[-4000:])
            paths.extend(path for path in (root / 'lib').glob('libmadmatrix_*_PMM_B1_B_*.so') if path not in paths)
        run = subprocess.run([sys.executable, '-c', EVALUATE, str(library / 'umami.h'),
                              str(root / 'Cards' / 'param_card.dat'), mass] + [str(path) for path in paths],
                             capture_output=True, text=True)
        self.assertEqual(run.returncode, 0, run.stderr)
        return json.loads(run.stdout)

    def assert_close(self, values, reference, tolerance):
        """Differences relative to the largest entry at the point"""
        self.assertEqual(len(values), len(reference))
        for row, expected in zip(values, reference):
            self.assertEqual(len(row), len(expected))
            scale = max(abs(x) for x in expected)
            self.assertGreater(scale, 0.)
            for x, y in zip(row, expected):
                self.assertLessEqual(abs(x - y), tolerance * scale)

    def order(self, report, powers):
        """The squared matrix element of the order (QCD, QED), at each point"""
        norders = len(report['powers']) // 2
        orders = [(report['powers'][i], report['powers'][i + norders]) for i in range(norders)]
        return [[row[orders.index(powers)]] for row in report['SQUARED_ORDERS']]

    def test_top_pair(self):
        """u u~ > t t~ at order QCD^4. The first partner is d d~ > t t~, which has the same
        amplitude: its interference is the squared Born, row by row."""
        report = self.blocks('tt', 'u u~ > t t~ QED^2=0 QCD^2=4 [LOonly=QCD]', 'mdl_MT', True)
        nhel, diagonal = 16, report['EW_SUDAKOV_DIAGONAL']
        self.assert_close([[sum(row)] for row in diagonal], self.order(report, (4, 0)), 1e-12)
        self.assertEqual(report['EW_SUDAKOV_LO2'], [[0.] * nhel] * len(diagonal))
        # type (4: two charged exchanges), base, legs and their new PDG codes
        self.assertEqual(report['interferences'], [4, 0, 1, 1, 2, -1, 4, 0, 3, 5, 4, -5])
        interference = report['EW_SUDAKOV_INTERFERENCE']
        self.assert_close([row[:nhel] for row in interference], diagonal, 1e-12)
        # the imaginary parts follow the real ones of all the interferences
        for row, squares in zip(interference, diagonal):
            self.assertLess(max(abs(x) for x in row[2 * nhel:3 * nhel]), 1e-12 * max(squares))
        # u u~ > b b~ after the reshuffling of the momenta: a positive interference where
        # the massless quarks have opposite helicities, as the bottoms
        helicities = [report['helicities'][4 * i:4 * i + 4] for i in range(nhel)]
        for row, squares in zip(interference, diagonal):
            for h, (a, b, c, d) in enumerate(helicities):
                if a == b:
                    self.assertEqual((squares[h], row[nhel + h]), (0., 0.))
                elif c != d:
                    self.assertGreater(row[nhel + h], 0.)
        # one point at a time, and a batch inside longer arrays
        self.assertEqual(report['single'], interference)
        self.assertEqual(report['strided'], interference[2:5])
        # every lane of the vector units
        double, single = report['simd']
        for name in ('EW_SUDAKOV_DIAGONAL', 'EW_SUDAKOV_INTERFERENCE'):
            self.assert_close(double[name], report[name], 1e-12)
            self.assert_close(single[name], report[name], 1e-4)
        # the derivative by the top mass, at fixed momenta
        self.assert_close(report['derivative'], report['difference'], 1e-7)

    def test_two_orders(self):
        """u u~ > d d~ has an LO2, the interference of its gluon and W exchanges"""
        report = self.blocks('dd', 'u u~ > d d~ [LOonly=QCD QED]', '0')
        for name, powers in (('EW_SUDAKOV_DIAGONAL', (4, 0)), ('EW_SUDAKOV_LO2', (2, 2))):
            self.assert_close([[sum(row)] for row in report[name]], self.order(report, powers), 1e-12)


if __name__ == '__main__':
    unittest.main()

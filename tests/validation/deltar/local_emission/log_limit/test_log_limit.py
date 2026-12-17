"""Regression checks for the local first-emission log integration."""
from contextlib import contextmanager
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np


HERE = Path(__file__).resolve().parent


def module(name):
    spec = importlib.util.spec_from_file_location(name, HERE/(name+'.py'))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


check = module('analyse')
inject = module('probe')


def cells():
    return np.asarray([(i, j) for i in range(8) for j in range(8-i)]).T


@contextmanager
def fake(change=None):
    """A qg Born system with an exactly known logarithmic density."""
    rows = []
    for point in (1, 2):
        for flavour, born in [(1, 1.), (2, 2.)]:
            for leg, pdg, colour in [(1, 2, 4/3), (2, 21, 3.)]:
                for w in range(4):
                    for i, j in cells().T:
                        x = math.exp(-check.AX[w]-check.STEP*(i+.5))
                        y = math.exp(-2*(check.AY[w]+check.STEP*(j+.5)))
                        jac = x*y/(2*math.sqrt((1-1.e-6)*(x-1.e-6)*(1-5.e-7)*(y-5.e-7)))
                        coeff = 2*colour/math.pi/jac
                        expected = coeff*check.ALPHA
                        rows.append([point, flavour, leg, pdg, w+1, i, j, born, x, y,
                                     jac, coeff*.4, 5., 5., *([expected]*6), 0., 0., 0.])
    data = np.asarray(rows)
    if change:
        change(data)
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)/"control_both"
        d.mkdir()
        np.savetxt(d/"limit.dat", data)
        raw = hashlib.sha256((d/"limit.dat").read_bytes()).hexdigest()
        (d/"source.json").write_text(json.dumps(dict(raw=raw, sample=2, profile='both')))
        yield d


class TestLogarithm(unittest.TestCase):
    def test_one_loop(self):
        z, wt = np.polynomial.legendre.leggauss(60)
        s = (z+1)/2
        for r in (0., .1, .5, .9):
            self.assertAlmostEqual(check.one_loop(r), np.dot(wt, s/(1-r*s)), places=12)
        for r in (-1., 1., 1.1):
            with self.assertRaises(ValueError):
                check.one_loop(r)

    def test_wedge_area(self):
        i, j = cells()
        for n in check.SIZES:
            ref = .5*(n*check.STEP)**2
            test = check.integrate_wedge(np.ones((len(i), 1)), i, j, n)
            self.assertAlmostEqual(test[0, 0], ref, places=14)
            self.assertAlmostEqual(test[1, 0], ref*check.one_loop(.5), places=12)
        with self.assertRaisesRegex(ValueError, 'incomplete'):
            check.integrate_wedge(np.ones((len(i)-1, 1)), i[1:], j[1:], 6)

    def test_tents(self):
        # A varying density catches a permutation of exact cell weights.
        i, j = cells()
        z, wt = np.polynomial.legendre.leggauss(30)
        for n in check.SIZES:
            vals = 4+i**2-3*j
            test = check.integrate_wedge(vals[:, None], i, j, n)
            ref = 0.
            for left, density in zip(i+j, vals):
                for start in (left, left+1):
                    if start < n:
                        s = start+(z+1)/2
                        h = np.minimum(s-left, left+2-s)
                        ref += density*np.dot(wt/2, h/(1-.5*s/n))
            self.assertAlmostEqual(test[1, 0], ref*check.STEP**2, places=10)

    def test_common_exponent(self):
        with fake() as path:
            rows = check.analyse(path)
        self.assertEqual(len(rows), 4*4*3)
        for row in rows:
            self.assertAlmostEqual(row['capped'], 1.)
            self.assertAlmostEqual(row['dressed'], 1.)
            self.assertAlmostEqual(row['survival'], row['survival_ref'])
            if row['emitter'] == 'all':
                ref = check.ALPHA*(4/3+3.)/math.pi*row['width']**2
                self.assertAlmostEqual(row['exponent_ref'], ref)
                self.assertAlmostEqual(row['survival'], math.exp(-ref))

    def test_half_colour_charge_in_actual_hazard(self):
        def half(d):
            for col in ('capped', 'free'):
                d[d[:, 3] == 21, check.COLS.index(col)] *= .5
        with fake(half) as path:
            rows = check.analyse(path)
        for row in rows:
            if row['emitter'] == 'all':
                self.assertAlmostEqual(row['capped'], (4/3+1.5)/(4/3+3))
                self.assertGreater(row['survival'], row['survival_ref'])

    def test_flavour_average_precedes_born_average(self):
        def scale(d):
            for col in ('capped', 'free'):
                d[d[:, 1] == 2, check.COLS.index(col)] *= .5
        with fake(scale) as path:
            rows = check.analyse(path)
        for row in rows:
            self.assertAlmostEqual(row['capped'], 2/3)
            self.assertAlmostEqual(row['survival'], (row['survival_ref']+2*math.sqrt(row['survival_ref']))/3)

    def test_detect_bad_data(self):
        for name, message in [('pdg', 'charge'), ('window', 'window'),
                              ('jac', 'change of variables'), ('ix', 'cell'),
                              ('born', 'weight'), ('x', 'chart'), ('combined', 'reproduce'),
                              ('capped', 'screen'), ('proposal', 'Casimir'), ('missing', 'support')]:
            def corrupt(d):
                d[0, check.COLS.index(name)] = -42.
            with self.subTest(column=name), fake(corrupt) as path, self.assertRaisesRegex(ValueError, message):
                check.analyse(path)
        with fake() as path, self.assertRaisesRegex(ValueError, "checksum"):
            (path/"limit.dat").write_bytes(b'')
            check.analyse(path)

    def test_real_source(self):
        src = (HERE.parents[4]/'Template/NLO/SubProcesses/deltar_local.f').read_text()
        for mode in ('both', 'soft', 'coll'):
            text = inject.instrument(src, 10, mode)
            self.assertEqual(text.count('LOG_LIMIT_COMPLETE'), 1)
            self.assertEqual(text.count('call split_real('), 3)
            self.assertNotIn('call law(leg)%draw', text)
            self.assertIn('accepted.ge.10', text)
        with self.assertRaises(ValueError):
            inject.instrument(src.replace('local_emitter(max_fold)', 'x(max_fold)'), 10, 'both')


if __name__ == '__main__':
    unittest.main()

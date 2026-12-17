"""Regression tests for the reference matching curve near the grid edge."""
import importlib.util
import itertools
import math
from pathlib import Path
import shutil
import unittest


spec = importlib.util.spec_from_file_location("dr3_table", Path(__file__).with_name("table.py"))
table = importlib.util.module_from_spec(spec)
spec.loader.exec_module(table)


@unittest.skipUnless(shutil.which("gfortran"), "Fortran compiler unavailable")
class Table(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        series = table.sample(list(table.points()))
        cls.data = {k: {r[4]: r[-1] for r in v} for k, v in
                    itertools.groupby(series, lambda r: tuple(r[:4]))}

    def test_bounds(self):
        self.assertEqual(len(self.data), 8)
        for key, data in self.data.items():
            self.assertEqual(data[key[-1]], 1.)
            values = list(data.values())
            self.assertTrue(all(0. <= p <= 1. for p in values))
            self.assertTrue(all(x <= y+1.e-14 for x, y in zip(values, values[1:])))

    def test_below_grid(self):
        for data in self.data.values():
            for q, actual in data.items():
                if q > 1.01:
                    continue
                u = max(0., q-.5)**4
                v = (1.01-q)**4
                expected = data[1.01]*u/(u+v)
                self.assertTrue(math.isclose(actual, expected, abs_tol=1.e-14))

    def test_reference_scale(self):
        light = self.data[2, "II", 91.188, 45.]
        gluon = self.data[21, "II", 125., 62.5]
        self.assertAlmostEqual(light[1.01], .11807, places=5)
        self.assertAlmostEqual(gluon[1.01], .058207, places=6)
        self.assertEqual(self.data[5, "II", 91.188, 45.][2.], 0.)
        self.assertEqual(self.data[6, "FF", 450., 150.][1.01], 0.)

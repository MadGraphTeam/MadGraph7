#!/usr/bin/env python3
"""Data-free checks of the weak-response package: python3 test_weak_response.py"""
import csv
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import weak_response as wr  # noqa: E402
import weak_trace  # noqa: E402


class Observer(unittest.TestCase):
    def test_patches_apply_once(self):
        text = weak_trace.weak_observer()
        for _, new in weak_trace.WEAK_PATCHES:
            self.assertEqual(text.count(new), 1)
        self.assertIn("file='weak_borns.dat'", text)
        self.assertIn("file='weak_pairs.dat'", text)
        # The shared observer is extended, never replaced: all its writes remain.
        for name in ('sign_trace.dat', 'sign_borns.dat', 'sign_pairs.dat'):
            self.assertEqual(text.count(f"file='{name}'"), weak_trace.base_observer().count(f"file='{name}'"))


def marks_file(path, block, R, rows=(0, 1), variants=(0, 1)):
    with path.open('w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['row', 'variant', 'lambda', 'forced', 'R', 'g0', 'sum_g', 'sum_g2',
                    'n_marked', 'n_retry', 'n_empty', 'pt0'])
        for r in rows:
            for v in variants:
                w.writerow([r, v, 1. if v else 0., 0, R, .1, .1*R, .01*R, R, 0, 0, 5.])


class Marks(unittest.TestCase):
    def test_disjoint_blocks_combine(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            marks_file(d/'marks_b0_0.csv', 0, 32)
            marks_file(d/'marks_b1_0.csv', 1, 64, variants=(1,))
            m, rows = wr.read_marks(sorted(d.glob('marks_b*')), 3)
            self.assertEqual(m[1]['R'], 96)
            self.assertEqual(m[0]['R'], 32)
            np.testing.assert_allclose(m[1]['mean'][:2], .1)
            np.testing.assert_allclose(m[1]['noise'][:2], 0., atol=1e-18)

    def test_overlapping_blocks_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            marks_file(d/'marks_b0_0.csv', 0, 32)
            marks_file(d/'marks_b1_0.csv', 1, 64, variants=(1,))   # seeds 64..127
            marks_file(d/'marks_b2_0.csv', 2, 32, variants=(1,))   # seeds 64..95
            with self.assertRaises(ValueError):
                wr.read_marks(sorted(d.glob('marks_b*')), 2)


class Fit(unittest.TestCase):
    def test_gls_recovers_quadratic_and_influence(self):
        rng = np.random.default_rng(1)
        lams = [2.**-k for k in range(3, 9)]
        A, B, n = -0.5, 0.3, 20000
        u = rng.normal(size=(n, 1))
        X = (A*np.array(lams) + B*np.array(lams)**2)*(1 + u) + 1e-3*rng.normal(size=(n, len(lams)))
        D = np.array([[l, l*l] for l in lams])
        beta, cov, chi2, _, M = wr.gls(X, D)
        self.assertLess(abs(beta[0] - A), 5*np.sqrt(cov[0, 0]))
        np.testing.assert_allclose((X @ M[0]).mean(), beta[0])
        np.testing.assert_allclose((X @ M[0]).std(ddof=1)/np.sqrt(n), np.sqrt(cov[0, 0]), rtol=1e-6)
        b3 = wr.gls(X, np.array([[1, l, l*l] for l in lams]))[0]
        self.assertLess(abs(b3[0]), 1e-3)


if __name__ == '__main__':
    unittest.main()

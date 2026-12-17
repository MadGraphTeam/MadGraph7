"""Reference matrix checks for fits to disjoint, signed spectra."""
import importlib.util
from pathlib import Path
import unittest

import numpy as np

spec = importlib.util.spec_from_file_location(
    'weak_shapes', Path(__file__).with_name('weak_shapes.py'))
analysis = importlib.util.module_from_spec(spec)
spec.loader.exec_module(analysis)


class DifferentialSpectrum(unittest.TestCase):
    def setUp(self):
        self.j, self.dj = 14., .3
        # Columns are disjoint bins, rows are LHE records. The zero rows
        # are kept because the total event count is fixed before binning.
        self.raw = self.j*np.array([
            [1., 0., 0.], [-1., 0., 0.], [0., 0., 0.],
            [0., 0., 1.], [0., 1., 0.], [0., 0., 0.],
            [0., 1., 0.], [0., 0., -1.], [-1., 0., 0.],
            [0., 0., -1.], [0., 1., 0.], [0., 0., 0.]])
        self.meta = dict(n=len(self.raw), J=self.j, dJ=self.dj, level=2)
        self.edges = [30, 50, 100]
        self.data = []
        for i, low in enumerate(self.edges):
            cumulative = self.raw[:, i:].sum(axis=1)
            self.data.append(dict(pt=low, resolved=np.count_nonzero(cumulative),
                                  pb=cumulative.mean(), mint_pb=0.,
                                  se_pb=np.hypot(cumulative.std(ddof=1)/len(cumulative)**.5,
                                                 cumulative.mean()*self.dj/self.j)))

    def test_exact_multinomial(self):
        level, value, cov, _, n = analysis.spectrum(self.data[::-1], self.meta, self.edges, 3)
        self.assertEqual(level, .25)
        np.testing.assert_array_equal(n, [3, 3, 3])
        avg = self.raw.mean(axis=0)
        direct = np.cov(self.raw.T)/len(self.raw) + (self.dj/self.j)**2*np.outer(avg, avg)
        np.testing.assert_allclose(value, avg/level**3)
        np.testing.assert_allclose(cov, direct/level**6)

    def test_guards(self):
        bad = self.data[0]
        for data in (self.data[1:], self.data+[bad],
                     [dict(bad, resolved=1)]+self.data[1:],
                     [dict(bad, se_pb=1)]+self.data[1:]):
            with self.assertRaises(ValueError):
                analysis.spectrum(data, self.meta, self.edges, 3)

    def test_fit_and_adjacent_cuts(self):
        d = analysis.difference(2)
        self.assertEqual((d@np.diag([1., 4.])@d.T)[0, 1], -4.)
        tree = np.array([1., 4.])
        slope = np.array([.2, -.1])
        shifts = np.array([.15, -.2])
        err = np.array([[1., -.5], [-.5, 2.]])
        alt = tree + np.array([.7, 1.1])
        data = [(x, alt+x*slope, err, shifts, np.array([20, 15]))
                for x in [.25, .125, .0625, .03125]]
        tree_cov = np.eye(2)*.5
        info, bins, cov = analysis.fit(data, tree, tree_cov, 1)
        self.assertAlmostEqual(info['fit_chi2'], 0.)
        self.assertEqual(info['fit_dof'], 4)
        for i, b in enumerate(bins):
            self.assertAlmostEqual(b['intercept_pb'], alt[i])
            self.assertAlmostEqual(b['slope_pb'], slope[i])
            self.assertAlmostEqual(b['mint_change_pb'], shifts[i])
        # For a common covariance at every coupling, GLS factorizes.
        x = np.array([r[0] for r in data])
        expected = err*(x@x)/(len(x)*(x@x)-x.sum()**2)
        np.testing.assert_allclose(cov, expected)
        for key, change in [('test_chi2', 0), ('mint_test_chi2', shifts)]:
            diff = alt-tree+change
            self.assertAlmostEqual(info[key], diff@np.linalg.inv(expected+tree_cov)@diff)
        with self.assertRaises(ValueError):
            analysis.fit(data+data[:1], tree, tree_cov, 1)
        with self.assertRaises(ValueError):
            analysis.fit(data[:3], tree, tree_cov, 2)

    def test_linear_versus_curved(self):
        a = np.array([3., 2.])
        y = lambda x: a+np.array([x+200*x*x, -x-180*x*x])
        pts = [(x, y(x), np.eye(2)*.001, np.zeros(2), np.full(2, 200))
               for x in [.25, .125, .0625, .03125]]
        truth = np.eye(2)*.001
        bad, _, _ = analysis.fit(pts, a, truth, 1)
        good, _, _ = analysis.fit(pts, a, truth, 2)
        self.assertGreater(bad["fit_chi2"], 100)
        self.assertGreater(bad["test_chi2"], 100)
        self.assertLess(good["fit_chi2"], 1.e-18)
        self.assertLess(good["test_chi2"], 1.e-18)


if __name__ == '__main__':
    unittest.main()

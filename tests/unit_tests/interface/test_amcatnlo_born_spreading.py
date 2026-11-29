"""MINT step-0 accuracy of (N)LO+PS jobs that learn Born-spreading tables."""

import unittest

from madgraph.interface.amcatnlo_run_interface import aMCatNLOCmd


class TestMint0Accuracy(unittest.TestCase):
    def accuracy(self, req_acc, run_mode='all', **card):
        command = object.__new__(aMCatNLOCmd)
        command.stop_for_runweb = True
        command.run_card = dict(card)
        return command.mint0_accuracy(req_acc, run_mode)

    def test_default_without_born_spreading(self):
        for card in ({}, {'born_spreading': False, 'nevents': 10**7}):
            with self.subTest(card=card):
                self.assertEqual(self.accuracy(-1, **card), 0.03)

    def test_small_samples_keep_the_default(self):
        for nevents in (0, 20000, 100000):
            with self.subTest(nevents=nevents):
                self.assertEqual(self.accuracy(-1, born_spreading=True, nevents=nevents), 0.03)

    def test_large_samples_learn_from_more_points(self):
        self.assertAlmostEqual(self.accuracy(-1, born_spreading=True, nevents=10**6),
                               0.03 * 0.1 ** 0.5)
        # req_acc sets the step-1 accuracy, and so the sample size, directly.
        self.assertAlmostEqual(self.accuracy(1e-3, born_spreading=True, nevents=100),
                               0.03 * 0.1 ** 0.5)
        self.assertEqual(self.accuracy(-1, born_spreading=True, nevents=10**9), 0.003)

    def test_born_only_runs_do_not_spread(self):
        self.assertEqual(self.accuracy(-1, 'born', born_spreading=True, nevents=10**7), 0.03)


if __name__ == '__main__':
    unittest.main()

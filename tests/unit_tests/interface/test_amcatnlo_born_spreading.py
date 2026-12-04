"""MINT step-0 accuracy and outputs of (N)LO+PS jobs that learn Born-spreading tables."""

import os
import tempfile
import unittest

from madgraph.interface.amcatnlo_run_interface import aMCatNLOCmd


class TestBornSpreadingJobOutputs(unittest.TestCase):
    def required(self, loonly, spreading=True, fold_auto_max=0):
        with tempfile.TemporaryDirectory() as me_dir:
            p_dir = os.path.join(me_dir, 'SubProcesses', 'P0_test')
            os.makedirs(p_dir)
            if loonly:
                open(os.path.join(p_dir, 'parton_lum_0.f'), 'w').close()
            command = object.__new__(aMCatNLOCmd)
            command.stop_for_runweb = True
            command.me_dir = me_dir
            command.options = {'run_mode': 2, 'cluster_temp_path': None}
            # The settings that the run interface resolved (negweight_settings).
            command.run_card = {'born_spreading_on': spreading,
                                'fold_auto_max': fold_auto_max}
            command.get_pdf_input_filename = lambda: ''
            # Step 0 of the NLO+PS channel 1 (GF1), unsplit.
            return command.getIO_ajob('ajob1', p_dir, ['1', 'F', '0', '0'])[2]

    def test_step0_requires_the_table_it_writes(self):
        self.assertIn('GF1/born_spreading.dat', self.required(loonly=False))
        self.assertNotIn('GF1/born_spreading.dat', self.required(loonly=False, spreading=False))

    def test_step0_returns_the_folding_it_chooses(self):
        self.assertIn('GF1/fold_choice.dat', self.required(loonly=False, fold_auto_max=64))
        self.assertNotIn('GF1/fold_choice.dat', self.required(loonly=False, fold_auto_max=0))
        self.assertNotIn('GF1/fold_choice.dat', self.required(loonly=True, fold_auto_max=64))

    def test_loonly_step0_writes_no_table(self):
        # [LOonly] subprocesses integrate the Born alone, without spreading.
        required = self.required(loonly=True)
        self.assertIn('GF1/log_MINT0.txt', required)
        self.assertNotIn('GF1/born_spreading.dat', required)


class TestMint0Accuracy(unittest.TestCase):
    def accuracy(self, step1_acc, run_mode='all', **card):
        # step1_acc: the req_acc that run() passes on; card: the run_card.
        command = object.__new__(aMCatNLOCmd)
        command.stop_for_runweb = True
        card = dict(card)
        if 'born_spreading' in card:          # as the run interface resolved it
            card['born_spreading_on'] = card.pop('born_spreading')
        command.run_card = card
        return command.mint0_accuracy(step1_acc, run_mode)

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

    def test_automatic_req_acc_beyond_1e6_events_follows_the_events(self):
        # run() sets req_acc=0.001 for step 1 when the run_card asks for an
        # automatic accuracy (-1) with more than 1e6 events.
        self.assertEqual(self.accuracy(1e-3, born_spreading=True, req_acc=-1,
                                       nevents=10**7), 0.003)
        self.assertAlmostEqual(self.accuracy(1e-3, born_spreading=True, req_acc=-1,
                                             nevents=2 * 10**6), 0.03 * 0.05 ** 0.5)
        # An explicit req_acc in the run_card still sets the sample size.
        self.assertAlmostEqual(self.accuracy(1e-3, born_spreading=True, req_acc=1e-3,
                                             nevents=10**7), 0.03 * 0.1 ** 0.5)

    def test_born_only_runs_do_not_spread(self):
        self.assertEqual(self.accuracy(-1, 'born', born_spreading=True, nevents=10**7), 0.03)


if __name__ == '__main__':
    unittest.main()

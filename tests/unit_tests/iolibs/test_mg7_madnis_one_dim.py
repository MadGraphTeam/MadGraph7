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
"""MadNIS and a one-dimensional phase space.

A 2 -> 1 subprocess (the 0-jet `p p > z` of a merged `p p > z + jets` run)
samples a single random number. Once MadNIS was switched on for any other
subprocess, train_madnis built a normalizing flow for every subprocess, and a
one-dimensional flow has no coupling block: the run died in
Flow.initialize_from_vegas with "IndexError: vector".
"""
from __future__ import absolute_import
import collections
import logging
import types
import unittest
from unittest import mock

from madgraph.mg7 import bootstrap as mg7_bootstrap

# Importing launch without a compiled madspace starts the madspace build, and
# test_manager imports every unit test module while collecting: check first.
launch = None
if mg7_bootstrap.madspace_is_installed():
    try:
        import madgraph.mg7.launch as launch
    except Exception as error:
        launch = None
        import_error = error

MADNIS_AUTO = {
    key: 'auto' for key in [
        'flow_layers', 'flow_hidden_dim', 'discrete_hidden_dim',
        'cwnet_hidden_dim', 'lr', 'fixed_cwnet_fraction',
        'batch_size_per_channel', 'buffered_steps_fraction',
    ]
}


def run_card(enable):
    madnis = collections.defaultdict(int, MADNIS_AUTO)
    madnis.update(enable=enable, train_batches=1000)
    return {
        'madnis': madnis,
        'generation': {'events': 10000, 'cpu_batch_size': 1, 'gpu_batch_size': 1},
        'gridpack': {'save_gridpack': False},
        'run': {'verbosity': 'log'},
    }


def subprocess_stub(subproc_id, n_out, card, cls=None):
    cls = cls or launch.MadgraphSubprocess
    stub = types.SimpleNamespace(
        subproc_id=subproc_id,
        meta={'outgoing': [None] * n_out},
        process=types.SimpleNamespace(run_card=card),
        madnis_supported=True,
    )
    stub.set_madnis_auto_settings = types.MethodType(
        launch.MadgraphSubprocess.set_madnis_auto_settings, stub)
    stub.auto_buffered_steps_fraction = types.MethodType(
        cls.auto_buffered_steps_fraction, stub)
    stub.madnis_cost_estimate = types.MethodType(
        launch.MadgraphSubprocess.madnis_cost_estimate, stub)
    return stub


def survey_estimate(events, weight_spread=73., train_channels=3,
                    train_threads=18, sample_seconds=0.7e-6):
    """A p p > t t~ j j-like survey: 410 VEGAS samples per event, 0.7 us
    per sample on an 18-thread CPU."""
    from madgraph.mg7.subprocess_madmatrix import SurveyEstimate
    return SurveyEstimate(
        weight_spread=weight_spread, sample_seconds=sample_seconds,
        events=events, train_channels=train_channels,
        train_threads=train_threads)


@unittest.skipIf(launch is None, 'madspace not available')
class TestMadnisBufferedStepsFraction(unittest.TestCase):

    def test_auto_buffers_a_madmatrix_subprocess(self):
        subproc = subprocess_stub(0, 3, run_card(True))
        subproc.set_madnis_auto_settings(100., 5)
        self.assertEqual(subproc.madnis_settings['buffered_steps_fraction'], 0.8)

    def test_auto_does_not_buffer_an_amplicol_subprocess(self):
        from madgraph.mg7.subprocess_amplicol import AmplicolSubprocess
        subproc = subprocess_stub(0, 3, run_card(True), AmplicolSubprocess)
        subproc.set_madnis_auto_settings(100., 5)
        self.assertEqual(subproc.madnis_settings['buffered_steps_fraction'], 0.0)

    def test_an_explicit_fraction_wins(self):
        from madgraph.mg7.subprocess_amplicol import AmplicolSubprocess
        card = run_card(True)
        card['madnis']['buffered_steps_fraction'] = 0.5
        subproc = subprocess_stub(0, 3, card, AmplicolSubprocess)
        subproc.set_madnis_auto_settings(100., 5)
        self.assertEqual(subproc.madnis_settings['buffered_steps_fraction'], 0.5)


@unittest.skipIf(launch is None, 'madspace not available')
class TestMadnisOneDimension(unittest.TestCase):

    def test_auto_keeps_madnis_off(self):
        subproc = subprocess_stub(0, 1, run_card('auto'))
        subproc.set_madnis_auto_settings(100., 1)
        self.assertFalse(subproc.madnis_settings['enable'])
        self.assertFalse(subproc.madnis_supported)

    def test_explicit_enable_is_refused_with_a_warning(self):
        subproc = subprocess_stub(0, 1, run_card(True))
        with self.assertLogs('madgraph7', logging.WARNING) as logs:
            subproc.set_madnis_auto_settings(100., 1)
        self.assertFalse(subproc.madnis_settings['enable'])
        self.assertIn('random dimension', logs.output[0])

    def test_explicit_enable_kept_for_two_dimensions(self):
        subproc = subprocess_stub(0, 2, run_card(True))
        subproc.set_madnis_auto_settings(100., 2)
        self.assertTrue(subproc.madnis_settings['enable'])
        self.assertTrue(subproc.madnis_supported)

    def test_training_skips_the_one_dimensional_subprocess(self):
        """p p > z / p p > z j j: only z j j gets a flow, z keeps its VEGAS
        channels and the event generators of the survey."""
        card = run_card(True)
        z = subprocess_stub(0, 1, card)
        zjj = subprocess_stub(1, 3, card)
        z.set_madnis_auto_settings(1., 1)
        zjj.set_madnis_auto_settings(1., 7)

        survey_generator = object()
        z_channel = types.SimpleNamespace(event_generator=survey_generator)
        zjj_channel = types.SimpleNamespace(event_generator=mock.Mock(**{
            'expected_abs_integral.return_value': 5.,
            'expected_efficiency.return_value': 0.1}))
        z_ps = types.SimpleNamespace(channels=[z_channel])
        zjj_ps = types.SimpleNamespace(channels=[zjj_channel])
        trained_ps = types.SimpleNamespace(
            channels=['a', 'b'], cwnet=None)
        z.build_madnis = mock.Mock(side_effect=AssertionError('no flow for z'))
        zjj.build_madnis = mock.Mock(return_value=trained_ps)
        zjj.build_integrands = mock.Mock(return_value=[])

        process = types.SimpleNamespace(
            run_card=card, subprocesses=[z, zjj], phasespaces=[z_ps, zjj_ps],
            contexts=[mock.Mock()], devices=[None], pool_sizes=[1],
            status_file=None, run_seed=1,
            build_event_generator=mock.Mock(return_value='generator'))
        from madgraph.mg7 import madgraph_process
        with mock.patch.object(madgraph_process, 'ms') as ms:
            ms.MultiMadnisTraining.return_value.active_channels.return_value = [[1]]
            launch.MadgraphProcess.train_madnis(process)
            self.assertEqual(
                len(ms.TrainingArgs.call_args_list), 1,
                'only z j j is trained')

        zjj.build_madnis.assert_called_once_with(zjj_ps)
        self.assertEqual(process.phasespaces, [z_ps, trained_ps])
        self.assertIs(z_channel.event_generator, survey_generator)
        # the survey plans the first batch of the trained channel
        self.assertIsNone(zjj_channel.event_generator)
        self.assertEqual(zjj_channel.expected, (5., 0.1))
        self.assertEqual(trained_ps.channels, ['b'])
        process.build_event_generator.assert_called_once_with([z_ps, trained_ps])
        self.assertTrue(process.madnis_trained)


@unittest.skipIf(launch is None, 'madspace not available')
class TestMadnisAutoCost(unittest.TestCase):
    """enable = "auto" trains a subprocess only when the training time is
    below the generation time it saves: p p > t t~ j j at 10k events trained
    for 6 min to save 3 s."""

    def subprocess(self, n_out=4, events=10000, enable='auto', gridpack=False):
        card = run_card(enable)
        card['madnis']['batch_size_offset'] = 512
        card['generation']['events'] = events
        card['gridpack']['save_gridpack'] = gridpack
        return subprocess_stub(0, n_out, card)

    def test_few_events_do_not_pay_for_training(self):
        subproc = self.subprocess()
        subproc.set_madnis_auto_settings(10., 7, survey_estimate(10000))
        self.assertFalse(subproc.madnis_settings['enable'])
        training, saved = subproc.madnis_estimate
        self.assertGreater(training, 5 * saved)

    def test_many_events_pay_for_training(self):
        subproc = self.subprocess(events=5000000)
        subproc.set_madnis_auto_settings(10., 7, survey_estimate(5000000))
        self.assertTrue(subproc.madnis_settings['enable'])
        training, saved = subproc.madnis_estimate
        self.assertGreater(saved, training)

    def test_a_wider_spread_trains_with_fewer_events(self):
        subproc = self.subprocess(events=20000)
        subproc.set_madnis_auto_settings(10., 7, survey_estimate(20000))
        self.assertFalse(subproc.madnis_settings['enable'])
        subproc.set_madnis_auto_settings(
            10., 7, survey_estimate(20000, weight_spread=2000.))
        self.assertTrue(subproc.madnis_settings['enable'])

    def test_more_channels_cost_more_training(self):
        subproc = self.subprocess()
        subproc.set_madnis_auto_settings(10., 7, survey_estimate(10000))
        few = subproc.madnis_estimate[0]
        subproc.set_madnis_auto_settings(
            10., 7, survey_estimate(10000, train_channels=30))
        self.assertGreater(subproc.madnis_estimate[0], few)

    def test_a_gridpack_always_trains(self):
        subproc = self.subprocess(gridpack=True)
        subproc.set_madnis_auto_settings(10., 7, survey_estimate(10000))
        self.assertTrue(subproc.madnis_settings['enable'])

    def test_two_outgoing_particles_never_train(self):
        subproc = self.subprocess(n_out=2, events=10**9)
        subproc.set_madnis_auto_settings(10., 2, survey_estimate(10**9))
        self.assertFalse(subproc.madnis_settings['enable'])

    def test_no_survey_estimate_does_not_train(self):
        subproc = self.subprocess(events=5000000)
        subproc.set_madnis_auto_settings(10., 7)
        self.assertFalse(subproc.madnis_settings['enable'])

    def test_an_empty_subprocess_does_not_train(self):
        subproc = self.subprocess(events=5000000)
        subproc.set_madnis_auto_settings(
            0., 7, survey_estimate(0., weight_spread=0.))
        self.assertFalse(subproc.madnis_settings['enable'])

    def test_training_cost_follows_the_threads(self):
        """The survey time per point and the training time both scale with
        the threads, so the decision does not depend on them."""
        subproc = self.subprocess(events=1000000)
        subproc.set_madnis_auto_settings(10., 7, survey_estimate(1000000))
        many = subproc.madnis_estimate
        # one thread: every time is 18 times longer
        subproc.set_madnis_auto_settings(10., 7, survey_estimate(
            1000000, train_threads=1, sample_seconds=18 * 0.7e-6))
        one = subproc.madnis_estimate
        self.assertAlmostEqual(one[0] / many[0], 18.)
        self.assertAlmostEqual(one[1] / many[1], 18.)

    def test_gpu_training_follows_the_survey_time(self):
        """On a GPU (no CPU threads) the training time per sample is a
        multiple of the survey time per point: a 100 times faster survey
        gives a 100 times cheaper training, and the same decision."""
        cpu = self.subprocess(events=5000000)
        cpu.set_madnis_auto_settings(10., 7, survey_estimate(
            5000000, train_threads=0))
        gpu = self.subprocess(events=5000000)
        gpu.set_madnis_auto_settings(10., 7, survey_estimate(
            5000000, train_threads=0, sample_seconds=0.7e-8))
        self.assertAlmostEqual(cpu.madnis_estimate[0] / gpu.madnis_estimate[0], 100.)
        self.assertEqual(cpu.madnis_settings['enable'], gpu.madnis_settings['enable'])

    def test_one_dimension_gets_no_estimate(self):
        """A phase space a flow can not train is neither trained nor counted
        in the reported estimates."""
        subproc = self.subprocess(events=10**9)
        subproc.set_madnis_auto_settings(10., 1, survey_estimate(10**9))
        self.assertFalse(subproc.madnis_settings['enable'])
        self.assertIsNone(subproc.madnis_estimate)

    def test_explicit_enable_skips_the_estimate(self):
        subproc = self.subprocess(enable=True)
        subproc.set_madnis_auto_settings(10., 7, survey_estimate(10000))
        self.assertTrue(subproc.madnis_settings['enable'])
        self.assertIsNone(subproc.madnis_estimate)
        subproc = self.subprocess(events=5000000, enable=False)
        subproc.set_madnis_auto_settings(10., 7, survey_estimate(5000000))
        self.assertFalse(subproc.madnis_settings['enable'])



@unittest.skipIf(launch is None, 'madspace not available')
class TestMadnisAutoChannels(unittest.TestCase):

    def stub(self, n_out, enable, gridpack):
        card = run_card(enable)
        card['gridpack']['save_gridpack'] = gridpack
        stub = subprocess_stub(0, n_out, card)
        stub.vegas_guaranteed = types.MethodType(
            launch.MadgraphSubprocess.vegas_guaranteed, stub)
        return stub

    def test_auto_counts_as_vegas_for_the_channel_reduction(self):
        """Auto usually keeps VEGAS, so the electroweak channel reduction
        (meant for MadNIS) is only applied when auto is sure to train."""
        self.assertTrue(self.stub(4, 'auto', False).vegas_guaranteed())
        self.assertFalse(self.stub(4, 'auto', True).vegas_guaranteed())
        self.assertTrue(self.stub(2, 'auto', True).vegas_guaranteed())
        self.assertFalse(self.stub(4, True, False).vegas_guaranteed())
        self.assertTrue(self.stub(4, False, True).vegas_guaranteed())

    def test_amplicol_trains_every_channel(self):
        from madgraph.mg7.subprocess_amplicol import AmplicolSubprocess
        stub = types.SimpleNamespace()
        self.assertIsNone(
            AmplicolSubprocess.kept_channels(stub, object(), [1., 0., 0., 0.]))


if __name__ == '__main__':
    unittest.main()

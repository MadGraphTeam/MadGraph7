"""Weights of the MC@NLO events above the upper bound of the event generation."""

import os
import random
import shutil
import tempfile
import unittest
from unittest import mock

import madgraph.interface.amcatnlo_run_interface as run_interface
import madgraph.various.mcatnlo_weights as mcatnlo_weights

HEADER = '''<LesHouchesEvents version="3.0">
<header>
<!-- a header can mention <event> -->
</header>
<init>
 11 -11 0.25000000E+03 0.25000000E+03 0 0 0 0 -4 1
 0.10E+02 0.10E-01 0.20E+02 100
</init>
'''
EVENT = '''  <event>
  2    100 %s 0.91188000E+02 0.75467711E-02 0.11800000E+00
        1  1    0    0  501    0  0.0E+00  0.0E+00  0.1E+01  0.1E+01  0.0E+00 0.0E+00 0.9E+01
       -1  1    0    0    0  501  0.0E+00  0.0E+00 -0.1E+01  0.1E+01  0.0E+00 0.0E+00 0.9E+01
#aMCatNLO 1  4  3  3  2 0.1E+03 0.1E+03  0  0  0 0.0E+00 0.0E+00 0.0E+00 0.0E+00 0.0E+00
  </event>
'''


class TestEventWeights(unittest.TestCase):

    def setUp(self):
        self.root = tempfile.mkdtemp(prefix='mcatnlo_weights_')
        self.addCleanup(shutil.rmtree, self.root)

    def write(self, name, events, weight=20.):
        """events: (stream, sign, |f|/bound)"""
        directory = os.path.join(self.root, 'P0_epem_uux', name)
        os.makedirs(directory)
        path = os.path.join(directory, 'events.lhe')
        with open(path, 'w') as lhe, \
             open(os.path.join(directory, mcatnlo_weights.WEIGHT_FILE), 'w') as weights:
            lhe.write(HEADER)
            for stream, sign, ratio in events:
                lhe.write(EVENT % mcatnlo_weights.format_weight(sign*weight).decode())
                weights.write('%i %.15E %.15E\n' % (stream, ratio, weight))
            lhe.write('</LesHouchesEvents>\n')
        return path

    def read(self, path):
        with open(path) as stream:
            events = stream.read().split('</init>')[1].split('<event>')[1:]
        return [float(event.split()[2]) for event in events]

    def assertWeights(self, path, expected):
        weights = self.read(path)
        self.assertEqual(len(weights), len(expected))
        for weight, value in zip(weights, expected):
            self.assertAlmostEqual(weight, value, delta=1e-6*abs(value))

    def test_format(self):
        """the 14 characters of the Fortran e14.8"""
        for value, text in ((20., b'0.20000000E+02'), (-20., b'-.20000000E+02'),
                            (0., b'0.00000000E+00'), (1., b'0.10000000E+01'),
                            (-1.23456789e-5, b'-.12345679E-04'),
                            (0.999999999999, b'0.10000000E+01')):
            self.assertEqual(mcatnlo_weights.format_weight(value), text)

    def test_factor_of_the_bounds(self):
        """read from the log file of a channel; no line without a limit"""
        path = os.path.join(self.root, 'log_MINT1.txt')
        for text, factor in (('', 1.),
                             (' Upper bound raised by a factor  2.500E+00\n'
                              ' Upper bound of the virtual raised by a factor  1.370E+02\n', 137.)):
            with open(path, 'w') as stream:
                stream.write(text)
            self.assertEqual(mcatnlo_weights.bound_factor(path), factor)

    def test_warning_for_a_slow_event_generation(self):
        command = object.__new__(run_interface.aMCatNLOCmd)
        command.stop_for_runweb = True
        command.run_card = {'max_overweight_truncation': 0.01}
        command.me_dir = self.root
        jobs = []
        for channel, factor in enumerate((3., 5310., 200., 40.)):
            path = os.path.join(self.root, 'SubProcesses', 'P0_gg_ttx', 'GF%i' % channel)
            os.makedirs(path)
            with open(os.path.join(path, 'log_MINT1.txt'), 'w') as stream:
                stream.write(' Upper bound raised by a factor  %.3E\n' % factor)
            jobs.append({'dirname': path})
        with mock.patch.object(run_interface.logger, 'warning') as warning:
            command.check_bound_factors([jobs[0], jobs[3]])
            warning.assert_not_called()
            command.check_bound_factors(jobs)
        message = warning.call_args[0][0]
        self.assertIn('2 of the 4 channels', message)
        self.assertIn('5.31e+03 (P0_gg_ttx/GF1)', message)

    def test_streams_channels_and_split_jobs(self):
        """each stream of a channel keeps its absolute sum, over all its jobs"""
        first = self.write('GF1_1', [(2, 1, 1.), (2, -1, 5.), (1, 1, 3.)])
        second = self.write('GF1_2', [(2, 1, 1.), (2, 1, 1.), (1, -1, 1.)])
        other = self.write('GF2', [(2, 1, 1.), (2, 1, 1.)])
        report = mcatnlo_weights.set_event_weights([first, second, other])
        self.assertTrue(report.applied)
        # stream 2 of GF1: the mean of (1, 5, 1, 1) is 2; stream 1: that of (3, 1)
        self.assertWeights(first, [10., -50., 30.])
        self.assertWeights(second, [10., 10., -10.])
        self.assertWeights(other, [20., 20.])
        self.assertAlmostEqual(report.above, 2/8.)
        self.assertAlmostEqual(report.largest, 5.)
        # above the bound: 40 of 50 and 20 of 30, in 160
        self.assertAlmostEqual(report.lost, 60/160.)
        self.assertAlmostEqual(report.heaviest, 50/160.)
        self.assertAlmostEqual(report.efficiency, 8*400./(3*100 + 2500 + 900 + 100 + 2*400))
        # sum of the equal weights 80 (6 positive, 2 negative), of the true ones 40
        self.assertAlmostEqual(report.bias, 1.)

    def test_only_the_weights_change_and_they_can_be_set_back(self):
        path = self.write('GF1', [(2, 1, 1.), (2, -1, 3.), (2, 1, 1.)])
        with open(path) as stream:
            original = stream.read()
        for _ in range(2):
            # twice: the second time from a file that has its true weights
            mcatnlo_weights.set_event_weights([path])
            self.assertWeights(path, [12., -36., 12.])
        with open(path) as stream:
            changed = stream.read()
        self.assertEqual([line for line in changed.split('\n') if ' 100 ' not in line],
                         [line for line in original.split('\n') if ' 100 ' not in line])
        report = mcatnlo_weights.set_event_weights([path], equal_weights=True)
        self.assertFalse(report.applied)
        with open(path) as stream:
            self.assertEqual(stream.read(), original)

    def test_equal_weights(self):
        path = self.write('GF1', [(2, 1, 1.)]*98 + [(2, 1, 2.)]*2)
        report = mcatnlo_weights.set_event_weights([path], equal_weights=True)
        self.assertFalse(report.applied)
        self.assertAlmostEqual(report.lost, 2./102)
        self.assertIn('Estimated bias', report.summary())
        self.assertWeights(path, [20.]*100)

    def test_a_large_share_above_the_bound(self):
        """as with a narrow peak: there is no limit"""
        path = self.write('GF1', [(2, 1, 1.)]*9 + [(2, 1, 91.)])
        report = mcatnlo_weights.set_event_weights([path])
        self.assertTrue(report.applied)
        self.assertAlmostEqual(report.lost, 0.9)
        self.assertWeights(path, [2.]*9 + [182.])

    def test_nothing_above_the_bound(self):
        path = self.write('GF1', [(2, 1, 1.), (1, -1, 1.)])
        report = mcatnlo_weights.set_event_weights([path])
        self.assertFalse(report.applied)
        self.assertEqual(report.summary(), 'Events above the upper bound: none')
        self.assertWeights(path, [20., -20.])

    def test_inconsistent_files_leave_the_events_alone(self):
        good = self.write('GF1', [(2, 1, 1.), (2, 1, 3.)])
        for name, content in (('GF2', '2 1.0 20.0\n'), ('GF3', '2 0.5 20.\n2 1.0 20.\n'),
                              ('GF4', '2 1.0\n2 1.0\n'), ('GF5', '2 NaN 20.\n2 1.0 20.\n'),
                              ('GF6', None)):
            bad = self.write(name, [(2, 1, 1.), (2, 1, 3.)])
            weights = os.path.join(os.path.dirname(bad), mcatnlo_weights.WEIGHT_FILE)
            if content is None:
                os.remove(weights)
            else:
                with open(weights, 'w') as stream:
                    stream.write(content)
            self.assertRaises(mcatnlo_weights.EventWeightError,
                              mcatnlo_weights.set_event_weights, [good, bad])
            self.assertWeights(good, [20., 20.])

    def test_sum_of_the_events_is_unbiased(self):
        """hit-or-miss with a bound that the function exceeds in a negative region"""
        rng = random.Random(1)
        # (probability, sign, |f|/bound): <|f|> = 0.9*0.5 + 0.1*4, <f> = 0.05
        true = (0.9*0.5 - 0.1*4.)/(0.9*0.5 + 0.1*4.)
        events = []
        while len(events) < 40000:
            sign, ratio = (1, 0.5) if rng.random() < 0.9 else (-1, 4.)
            if rng.random() < ratio:
                events.append((2, sign, max(1., ratio)))
        path = self.write('GF1', events, weight=1.)
        equal = sum(self.read(path))/len(events)
        self.assertGreater(equal, true + 0.5)
        mcatnlo_weights.set_event_weights([path])
        weights = self.read(path)
        self.assertAlmostEqual(sum(map(abs, weights))/len(events), 1., places=5)
        self.assertAlmostEqual(sum(weights)/len(events), true, delta=0.02)

################################################################################
#
# Copyright (c) 2012 The MadGraph7 Development team and Contributors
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
"""Test the collection/shuffling of events from several LHE files."""

from __future__ import absolute_import
import collections
import gzip
import json
import math
import os
import random
import resource
import shutil
import subprocess
import tempfile
import threading
import time
import traceback
import unittest
from pathlib import Path
from unittest import mock

import madgraph.various.collect_events as collect_events

pjoin = os.path.join


def event_multiset(text):
    """The multiset of <event> bodies found in an LHE text."""
    return collections.Counter(chunk.split('</event>')[0]
                               for chunk in text.split('<event>')[1:])


class TestCollectEvents(unittest.TestCase):
    """Check that events are collected verbatim and without leaking
    file descriptors."""

    nb_files = 40
    nb_events = 25
    tight_limit = 128

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='collect_events_test_')
        self.inputs = []
        for idx in range(self.nb_files):
            path = pjoin(self.tmpdir, 'in%03d.lhe' % idx)
            events = ''.join(
                '<event>\n 5 %d 0.1 91.2 0.0078 0.118\n body %d %d\n</event>\n'
                % (idx, idx, iev) for iev in range(self.nb_events))
            with open(path, 'w') as fsock:
                fsock.write('<LesHouchesEvents version="3.0">\n'
                            '<header>\n<MGVersion>3.7.3</MGVersion>\n'
                            '<MGRunCard>\n  0 = iseed\n</MGRunCard>\n</header>\n'
                            '<init>\n 2212 2212 6.5e3 6.5e3\n</init>\n'
                            + events + '</LesHouchesEvents>\n')
            self.inputs.append(path)

        self.banner = pjoin(self.tmpdir, 'banner.txt')
        with open(self.banner, 'w') as fsock:
            fsock.write('<LesHouchesEvents version="3.0">\n'
                        '<header>\n<MGVersion>3.7.3</MGVersion>\n'
                        '<MGRunCard>\n  0 = iseed\n</MGRunCard>\n'
                        '<slha>BLOCK MASS</slha>\n</header>\n'
                        '</LesHouchesEvents>\n')

        self.expected = collections.Counter()
        for path in self.inputs:
            with open(path) as fsock:
                self.expected.update(event_multiset(fsock.read()))

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def collect(self, output, workers=1, mode='memory', seed=42):
        collect_events.collect_events(
            output=pjoin(self.tmpdir, output),
            header_template=self.banner,
            template_header_keep_tags=['MGVersion', 'MGRunCard', 'slha'],
            input_files=self.inputs,
            seed=seed,
            subset=None,
            workers=workers,
            mode=mode,
            prefer_pigz=False,
            gzip_level=6,
            verbose=False)
        path = pjoin(self.tmpdir, output)
        if output.endswith('.gz'):
            with gzip.open(path, 'rt') as fsock:
                return fsock.read()
        with open(path) as fsock:
            return fsock.read()

    def test_events_are_conserved(self):
        """no event is lost or duplicated, whatever the writing strategy"""
        for name, kwargs in [('single.lhe', {'workers': 1}),
                             ('threaded.lhe', {'workers': 18}),
                             ('zipped.lhe.gz', {'workers': 18}),
                             ('external.lhe', {'mode': 'external'})]:
            text = self.collect(name, **kwargs)
            self.assertEqual(event_multiset(text), self.expected)
            self.assertIn('<init>', text)
            self.assertIn('<MGVersion>', text)
            self.assertTrue(text.rstrip().endswith('</LesHouchesEvents>'))

    def test_worker_count_does_not_change_output(self):
        """the shuffle is set by the seed only, not by the thread count"""
        self.assertEqual(self.collect('w1.lhe', workers=1),
                         self.collect('w18.lhe', workers=18))

    def test_low_file_descriptor_limit(self):
        """many workers over many files must not exhaust RLIMIT_NOFILE.

        macOS defaults to a soft limit of 256, which a per-worker cache of
        open input files exceeds as soon as the machine has enough cores.
        The check runs in a forked child with both the soft and the hard
        limit lowered, so the writer has to stay within budget rather than
        raise the soft limit out of the way. Lowering the hard limit is
        irreversible, hence the fork.
        """
        if not hasattr(os, 'fork'):
            raise unittest.SkipTest('no fork available on this platform')
        hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
        if hard != resource.RLIM_INFINITY and hard < self.tight_limit:
            raise unittest.SkipTest('inherited hard limit is already below %d'
                                    % self.tight_limit)

        pid = os.fork()
        if pid == 0:
            status = 1
            try:
                resource.setrlimit(
                    resource.RLIMIT_NOFILE, (self.tight_limit, self.tight_limit))
                text = self.collect('tight.lhe', workers=18)
                status = 0 if event_multiset(text) == self.expected else 2
            except BaseException:
                traceback.print_exc()
            finally:
                os._exit(status)

        status = os.waitpid(pid, 0)[1]
        self.assertTrue(os.WIFEXITED(status),
                        'event writer died on a low descriptor limit')
        self.assertEqual(os.WEXITSTATUS(status), 0,
                         'event writer failed on a low descriptor limit')

    def test_pool_respects_its_cap(self):
        """concurrent readers must not push the pool past max_open.

        Evicting only unpinned entries is not enough on its own: if every
        pooled entry is pinned by a concurrent read, opening anyway would
        make the cap advisory and let the pool grow with the worker count.
        """
        cap, nb_readers = 4, 32
        pool = collect_events.FDPool(self.inputs, max_open=cap)
        peak = [0]
        peak_lock = threading.Lock()
        original = collect_events._pread_exact

        def slow_pread(fd, offset, size):
            time.sleep(0.02)          # hold the pin long enough to overlap
            with peak_lock:
                peak[0] = max(peak[0], len(pool._open))
            return original(fd, offset, size)

        start = threading.Barrier(nb_readers)

        def reader(idx):
            start.wait()
            pool.read(idx % len(self.inputs), 0, 32)

        collect_events._pread_exact = slow_pread
        try:
            threads = [threading.Thread(target=reader, args=(i,))
                       for i in range(nb_readers)]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=60)
                self.assertFalse(thread.is_alive(), 'FDPool deadlocked')
        finally:
            collect_events._pread_exact = original
            pool.close()

        self.assertLessEqual(peak[0], cap)

    def test_external_merge_is_bounded(self):
        """many shuffle runs must not exhaust the descriptor limit.

        The final k-way merge opens every run it is handed, so a run
        capacity of 5 records (200 runs for this input) overruns a limit of
        128 on exactly the large jobs this path exists for.
        """
        if not hasattr(os, 'fork'):
            raise unittest.SkipTest('no fork available on this platform')
        hard = resource.getrlimit(resource.RLIMIT_NOFILE)[1]
        if hard != resource.RLIM_INFINITY and hard < self.tight_limit:
            raise unittest.SkipTest('inherited hard limit is already below %d'
                                    % self.tight_limit)

        pid = os.fork()
        if pid == 0:
            status = 1
            try:
                resource.setrlimit(
                    resource.RLIMIT_NOFILE, (self.tight_limit, self.tight_limit))
                collect_events.collect_events(
                    output=pjoin(self.tmpdir, 'runs.lhe'),
                    header_template=self.banner,
                    template_header_keep_tags=['MGVersion'],
                    input_files=self.inputs, seed=42, subset=None, workers=1,
                    mode='external', external_run_capacity=5,
                    prefer_pigz=False, gzip_level=6, verbose=False)
                with open(pjoin(self.tmpdir, 'runs.lhe')) as fsock:
                    same = event_multiset(fsock.read()) == self.expected
                status = 0 if same else 2
            except BaseException:
                traceback.print_exc()
            finally:
                os._exit(status)

        status = os.waitpid(pid, 0)[1]
        self.assertTrue(os.WIFEXITED(status),
                        'external merge died on a low descriptor limit')
        self.assertEqual(os.WEXITSTATUS(status), 0,
                         'external merge failed on a low descriptor limit')

    def test_merge_fan_in_does_not_change_output(self):
        """merging runs in several passes keeps the shuffled order"""
        outputs = []
        original = collect_events._reduce_run_paths
        try:
            for fan_in in (4, 8, 10 ** 6):
                collect_events._reduce_run_paths = (
                    lambda paths, tmp, fan_in=None, verbose=False, _f=fan_in:
                    original(paths, tmp, fan_in=_f, verbose=False))
                collect_events.collect_events(
                    output=pjoin(self.tmpdir, 'fan%d.lhe' % fan_in),
                    header_template=self.banner,
                    template_header_keep_tags=['MGVersion'],
                    input_files=self.inputs, seed=7, subset=None, workers=1,
                    mode='external', external_run_capacity=20,
                    prefer_pigz=False, gzip_level=6, verbose=False)
                with open(pjoin(self.tmpdir, 'fan%d.lhe' % fan_in)) as fsock:
                    outputs.append(fsock.read())
        finally:
            collect_events._reduce_run_paths = original

        for text in outputs[1:]:
            self.assertEqual(text, outputs[0])
        self.assertEqual(event_multiset(outputs[0]), self.expected)

    def test_short_read_is_reported(self):
        """a truncated read must fail loudly, not write a partial event"""
        path = pjoin(self.tmpdir, 'in000.lhe')
        size = os.path.getsize(path)
        pool = collect_events.FDPool([path], max_open=2)
        try:
            self.assertRaises(RuntimeError, pool.read, 0, size - 4, size + 64)
        finally:
            pool.close()


class TestFDReaderSelection(unittest.TestCase):
    """The reader strategy must follow the descriptor budget, and all three
    strategies must return the same bytes."""

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='collect_events_reader_')
        self.paths = []
        for idx in range(12):
            path = pjoin(self.tmpdir, 'f%02d.bin' % idx)
            with open(path, 'wb') as fsock:
                fsock.write(('payload-%02d-' % idx).encode() * 64)
            self.paths.append(path)

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_direct_reader_when_everything_fits(self):
        """no bookkeeping at all when the budget covers the input set"""
        reader = collect_events.open_fd_reader(self.paths, capacity=len(self.paths))
        with reader:
            self.assertIsInstance(reader, collect_events.DirectFDReader)

    def test_bounded_reader_when_it_does_not_fit(self):
        """a tight budget falls back to an LRU, thread-safe only if shared"""
        reader = collect_events.open_fd_reader(self.paths, capacity=4,
                                               threadsafe=False)
        with reader:
            self.assertIsInstance(reader, collect_events.LRUFDReader)
        reader = collect_events.open_fd_reader(self.paths, capacity=4,
                                               threadsafe=True)
        with reader:
            self.assertIsInstance(reader, collect_events.FDPool)

    def test_all_readers_agree(self):
        """the three strategies are interchangeable"""
        expected = []
        for path in self.paths:
            with open(path, 'rb') as fsock:
                expected.append(fsock.read())

        readers = [collect_events.DirectFDReader(self.paths),
                   collect_events.LRUFDReader(self.paths, 3),
                   collect_events.FDPool(self.paths, max_open=3)]
        for reader in readers:
            with reader:
                for idx, blob in enumerate(expected):
                    # read back to front, so the LRU actually has to evict
                    self.assertEqual(reader.read(idx, 7, len(blob)), blob[7:])
                for idx in reversed(range(len(expected))):
                    self.assertEqual(reader.read(idx, 0, 5), expected[idx][:5])

    def test_budget_is_sized_from_the_request(self):
        """a small job must not push the soft limit around"""
        soft_before = resource.getrlimit(resource.RLIMIT_NOFILE)[0]
        collect_events.fd_budget(4)
        self.assertEqual(resource.getrlimit(resource.RLIMIT_NOFILE)[0],
                         soft_before)

    def test_external_plan_prefers_a_single_merge_pass(self):
        """with room to spare, nothing is capped back to a fixed size"""
        fan_in, capacity = collect_events.plan_external_fds(1000, 20)
        self.assertGreaterEqual(fan_in, 20)
        self.assertEqual(capacity, 1000)

    def test_external_plan_shares_a_tight_budget(self):
        """when it does not fit, both sides stay within the budget"""
        budget = collect_events.fd_budget(1020)
        fan_in, capacity = collect_events.plan_external_fds(10 ** 6, 500)
        self.assertLessEqual(fan_in + capacity, max(budget, 10 ** 6))
        self.assertGreaterEqual(fan_in, collect_events.FD_MERGE_MIN_FAN_IN)
        self.assertGreaterEqual(capacity, 1)


class TestRestoreOverweights(unittest.TestCase):
    """keep_overweight: events above the bound of the generator get their true
    weight, and the sum of |weight| of each stream of a channel stays the same."""

    def setUp(self):
        self.tmpdir = tempfile.TemporaryDirectory(prefix='overweight_test_')
        self.addCleanup(self.tmpdir.cleanup)
        self.root = Path(self.tmpdir.name)

    def job(self, name, events):
        """The directory of one job. events: (stream, factor, weight)."""
        path = self.root / name
        path.mkdir(parents=True)
        lhe = path / 'events.lhe'
        lhe.write_text(
            '<LesHouchesEvents version="3.0">\n<header>\n</header>\n<init>\n 2212 2212 6.5e3 6.5e3\n</init>\n'
            + ''.join('  <event>\n  5     66 %s 0.91187600E+02 0.75467711E-02 0.11800000E+00\n'
                      '       21 -1    0    0  501  502  0.12345678901234567E+02 body %d\n'
                      '#aMCatNLO 1  5  3 0.12345678E+03\n  </event>\n'
                      % (collect_events._fortran_e14_8(weight).decode(), i)
                      for i, (_, _, weight) in enumerate(events))
            + '</LesHouchesEvents>\n')
        (path / 'overweight.dat').write_text(''.join('%d %26.17E\n' % event[:2] for event in events))
        return lhe

    @staticmethod
    def weights(path):
        return [float(event.split('\n')[1].split()[2]) for event in path.read_text().split('<event>')[1:]]

    def sample(self):
        """Two split jobs of one channel with two streams, and another channel."""
        jobs = {'P0_gg_ttx/GF1_1': [(2, 1., 2.), (2, 3., -2.), (1, 1., 2.)],
                'P0_gg_ttx/GF1_2': [(1, 2., 2.), (2, 1., 2.), (2, 1., -2.), (2, 1.5, 2.)],
                'P0_gg_ttx/GF2': [(3, 1., -2.), (3, 1.25, 2.)],
                'P0_uux_ttx/GF1_1': [(2, 1., 2.), (2, 1., 2.)]}
        return jobs, {name: self.job(name, events) for name, events in jobs.items()}

    def test_factors_are_divided_by_the_mean_of_their_stream(self):
        jobs, files = self.sample()
        before = {name: path.read_text() for name, path in files.items()}
        summary = collect_events.restore_overweights(list(files.values()))
        rest, virtual, born = 5 / 7.5, 2 / 3., 2 / 2.25
        expected = {'P0_gg_ttx/GF1_1': [2 * rest, -6 * rest, 2 * virtual],
                    'P0_gg_ttx/GF1_2': [4 * virtual, 2 * rest, -2 * rest, 3 * rest],
                    'P0_gg_ttx/GF2': [-2 * born, 2.5 * born],
                    'P0_uux_ttx/GF1_1': [2., 2.]}
        for name, path in files.items():
            for got, value in zip(self.weights(path), expected[name], strict=True):
                self.assertAlmostEqual(got, value, delta=1e-7 * abs(value))
            # Only the weight changes.
            old = [line.split() for line in before[name].splitlines()]
            new = [line.split() for line in path.read_text().splitlines()]
            changed = [(a, b) for a, b in zip(old, new, strict=True) if a != b]
            self.assertTrue(all(a[:2] + a[3:] == b[:2] + b[3:] for a, b in changed))
            self.assertEqual(len(path.read_text()), len(before[name]))
        # Without an event above the bound the file stays the same file.
        self.assertEqual(files['P0_uux_ttx/GF1_1'].read_text(), before['P0_uux_ttx/GF1_1'])
        self.assertFalse((self.root / 'P0_uux_ttx/GF1_1/overweight.done').exists())
        self.assertEqual((summary.events, summary.above, summary.largest), (11, 4, 3.))
        restored = rest * (4. + 1.) + virtual * 2. + born * .5
        self.assertAlmostEqual(summary.share, restored / 22.)
        self.assertIn('4 of 11 events lie above the bound', str(summary))

    def test_sum_of_the_weights_and_the_restored_shares(self):
        """A generator that cuts the highest part of the density at its bound."""
        rng = random.Random(7)
        events = []
        while len(events) < 20000:
            x = rng.random()
            f = 3. if x > .9 else .5
            if rng.random() < f:
                events.append((2, max(1., f), math.copysign(2.5, x - .3)))
        half = [self.job('P0/GF1_%d' % (i + 1), events[i::2]) for i in range(2)]
        collect_events.restore_overweights(half)
        weights = self.weights(half[0]) + self.weights(half[1])
        self.assertAlmostEqual(sum(map(abs, weights)) / (2.5 * len(events)), 1., delta=1e-7)
        # .3 of .75 of the integrand lies above x = .9, but .1 of .55 of the events.
        above = sum(w for w in weights if w > 2.5) / sum(map(abs, weights))
        self.assertAlmostEqual(above, .4, delta=.015)

    def test_a_second_call_changes_nothing(self):
        _, files = self.sample()
        first = collect_events.restore_overweights(list(files.values()))
        text = {name: path.read_bytes() for name, path in files.items()}
        second = collect_events.restore_overweights(list(files.values())[::-1])
        self.assertEqual({name: path.read_bytes() for name, path in files.items()}, text)
        self.assertEqual((second.events, second.above, second.largest), (first.events, first.above, first.largest))
        self.assertAlmostEqual(second.share, first.share, delta=1e-7)

    def test_an_interrupted_call_can_be_repeated(self):
        jobs, files = self.sample()
        real, reference = os.replace, self.root / 'reference'
        shutil.copytree(self.root / 'P0_gg_ttx', reference / 'P0_gg_ttx')
        paths = [path for name, path in files.items() if 'gg' in name]
        collect_events.restore_overweights([reference / path.relative_to(self.root) for path in paths])
        # Each of the 2 replacements of the 3 files can be the last one.
        for stop in range(6):
            calls = []

            def replace(source, target):
                calls.append(target)
                if len(calls) > stop:
                    raise KeyboardInterrupt
                real(source, target)

            for name in jobs:
                shutil.rmtree(self.root / name)
            jobs, files = self.sample()
            with mock.patch.object(collect_events.os, 'replace', replace):
                self.assertRaises(KeyboardInterrupt, collect_events.restore_overweights, paths)
            collect_events.restore_overweights(paths)
            for path in paths:
                self.assertEqual(path.read_bytes(), (reference / path.relative_to(self.root)).read_bytes())

    def test_new_events_are_not_taken_for_finished_ones(self):
        path = self.job('P0/GF1', [(2, 1., 2.), (2, 3., 2.)])
        fresh = path.read_bytes()
        collect_events.restore_overweights([path])
        scaled = path.read_bytes()
        self.assertNotEqual(fresh, scaled)
        path.write_bytes(fresh)
        collect_events.restore_overweights([path])
        self.assertEqual(path.read_bytes(), scaled)

    def test_an_unreadable_note_is_refused(self):
        path = self.job('P0/GF1', [(2, 1., 2.), (2, 3., 2.)])
        before = path.read_bytes()
        for note in ('', '{"size": 1', '[]', '{"size": 1}'):
            path.with_name('overweight.done').write_text(note)
            with self.assertRaisesRegex(RuntimeError, 'Generate the events again'):
                collect_events.restore_overweights([path])
            self.assertEqual(path.read_bytes(), before)

    @unittest.skipUnless(os.path.isdir('/proc/self/fd'), 'requires the names of open files')
    def test_the_note_is_on_disk_before_a_file_is_replaced(self):
        path = self.job('P0/GF1', [(2, 1., 2.), (2, 3., 2.)])
        real, steps = (os.fsync, os.replace), []

        def fsync(handle):
            steps.append(('fsync', Path(os.readlink('/proc/self/fd/%d' % handle)).name))
            real[0](handle)

        def replace(source, target):
            steps.append(('replace', Path(target).name))
            real[1](source, target)

        with mock.patch.object(collect_events.os, 'fsync', fsync), mock.patch.object(collect_events.os, 'replace', replace):
            collect_events.restore_overweights([path])
        self.assertEqual(steps, [('fsync', 'events.lhe.scaled'), ('fsync', 'overweight.done.new'),
                                 ('replace', 'overweight.done'), ('replace', 'events.lhe')])

    def test_job_folders_can_be_links(self):
        """The channel is the name of the folder and not that of its target."""
        events = {'store/job_1': [(2, 1., 2.), (2, 3., 2.)], 'store/job_2': [(2, 1., 2.), (2, 1., 2.)],
                  'store/other': [(2, 1., 2.), (2, 1., 2.)]}
        files = {name: self.job(name, rows) for name, rows in events.items()}
        channels = self.root / 'P0'
        channels.mkdir()
        for name, target in (('GF7.0_1', 'job_1'), ('GF7.0_2', 'other'), ('GF8.0', 'job_2')):
            (channels / name).symlink_to(self.root / 'store' / target)
        collect_events.restore_overweights([channels / name / 'events.lhe' for name in ('GF7.0_1', 'GF7.0_2', 'GF8.0')])
        for name, expected in (('store/job_1', [4 / 3., 4.]), ('store/other', [4 / 3.] * 2), ('store/job_2', [2.] * 2)):
            for got, value in zip(self.weights(files[name]), expected, strict=True):
                self.assertAlmostEqual(got, value, delta=1e-7 * value)

    def test_a_channel_cannot_change_its_jobs_afterwards(self):
        _, files = self.sample()
        files = list(files.values())
        collect_events.restore_overweights(files[:2])
        with self.assertRaisesRegex(RuntimeError, 'other jobs of the same channel'):
            collect_events.restore_overweights(files[:1])

    def test_planted_errors_are_refused(self):
        def change(edit):
            def apply(path):
                path.write_text(edit(path.read_text()))
            return apply

        def lines(edit):
            return change(lambda text: ''.join(edit(text.splitlines(True))))

        factors, events = 'overweight.dat', 'events.lhe'
        cases = [
            (factors, lines(lambda x: x[:-1]), 'more events than'),
            (factors, lines(lambda x: x + x[-1:]), 'has 4 events but overweight.dat has 5'),
            (factors, change(lambda x: x.replace('3.0', '0.9')), 'invalid stream or factor'),
            (factors, change(lambda x: x.replace('3.00000000000000000E+00', '%23s' % 'Infinity')), 'invalid stream or factor'),
            (factors, change(lambda x: x.replace('3.00000000000000000E+00', '%23s' % 'NaN')), 'invalid stream or factor'),
            (factors, change(lambda x: '4' + x[1:]), 'invalid stream or factor'),
            (factors, change(lambda x: x[:-20]), 'incomplete line'),
            (events, change(lambda x: x.replace('  5     66 ', '  5 ', 1)), 'cannot read the weight'),
            (events, lines(lambda x: x[:-2]), 'without a closing'),
        ]
        sample = [(2, 1., 2.), (2, 3., -2.), (1, 1., 2.), (2, 1., 2.)]
        for i, (name, damage, message) in enumerate(cases):
            with self.subTest(case=i):
                path = self.job('P0/GF%d' % (i + 1), sample)
                damage(path.with_name(name))
                before = path.read_bytes()
                with self.assertRaisesRegex((RuntimeError, ValueError), message):
                    collect_events.restore_overweights([path])
                self.assertEqual(path.read_bytes(), before)
                self.assertFalse(path.with_name('overweight.done').exists())
        path = self.job('P0/GF20', sample)
        self.assertRaisesRegex(RuntimeError, 'listed twice', collect_events.restore_overweights, [path, path])
        path.with_name(factors).unlink()
        self.assertRaises(FileNotFoundError, collect_events.restore_overweights, [path])

    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_weights_have_the_format_of_the_event_file(self):
        rng = random.Random(3)
        values = [rng.choice([-1, 1]) * rng.uniform(1, 10) * 10.**rng.randint(-60, 60) for _ in range(500)]
        values += [0., 1., -1., .1, 9.99999994e2, 9.99999996e2, 1.23456785e-1, -99999999.5]
        (self.root / 'values').write_text(''.join('%r\n' % value for value in values))
        (self.root / 'write.f').write_text(
            '      double precision x\n      open(9,file="values")\n 1    read(9,*,end=2) x\n'
            '      write(*,"(1x,e14.8)") x\n      goto 1\n 2    end\n')
        subprocess.run(['gfortran', 'write.f', '-o', 'write'], cwd=self.root, check=True)
        written = subprocess.run(['./write'], cwd=self.root, check=True, stdout=subprocess.PIPE).stdout.split()
        self.assertEqual([collect_events._fortran_e14_8(value) for value in values], written)
        self.assertRaises(RuntimeError, collect_events._fortran_e14_8, 1e150)

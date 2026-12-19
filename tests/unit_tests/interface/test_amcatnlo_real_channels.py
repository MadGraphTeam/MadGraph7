"""Fixed-order real-channel scheduling, input and restart compatibility."""

import copy
import io
import os
import pickle
import tempfile
import unittest
from unittest import mock

from madgraph.interface import amcatnlo_run_interface as amcatnlo
from madgraph.various import banner


class TestRealChannelJobs(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.command = object.__new__(amcatnlo.aMCatNLOCmd)
        self.command.stop_for_runweb = True
        self.command.me_dir = self.directory.name
        self.command.run_card = banner.RunCardNLO()
        self.command.run_card['real_channels_x0'] = 0.1
        self.subprocess = os.path.join(self.directory.name, 'SubProcesses', 'P0_test')
        os.makedirs(self.subprocess)

    def write_channels(self, born, hard=None):
        with open(os.path.join(self.subprocess, 'channels.txt'), 'w') as stream:
            stream.write(' '.join(born))
        if hard is not None:
            with open(os.path.join(self.subprocess, 'channels_hard.txt'), 'w') as stream:
                stream.write(' '.join(hard))

    def create_jobs(self, run_mode='all', mode='NLO', fixed_order=True):
        return self.command.create_jobs_to_run({'only_generation': False}, ['P0_test'],
                                              -1, run_mode, -1, mode, fixed_order)[0]

    def write_compiled_setting(self, value, p_dir='P0_test', exe='madevent_mintFO'):
        for filename in ('real_channels_x0.dat', exe + '.real_channels_x0.dat'):
            with open(os.path.join(self.directory.name, 'SubProcesses', p_dir, filename),
                      'w') as stream:
                stream.write('%s\n' % value)

    def test_run_card_default_and_fortran_value(self):
        card = banner.RunCardNLO()
        self.assertEqual(card['real_channels_x0'], -1.0)
        self.assertIn('real_channels_x0', card.hidden_param)
        self.assertNotIn('real_channels', card)
        card.read('0.15 = real_channels_x0\n', consistency=False)
        output = io.StringIO()
        card.write_include_file(None, output_file=output)
        assignment = next(line for line in output.getvalue().splitlines()
                          if 'real_channels_x0 =' in line)
        self.assertAlmostEqual(float(assignment.split('=')[1].replace('d', 'e')), 0.15)

    def test_partition_balanced_channel_jobs(self):
        born = ['%d.1' % i for i in range(1, 24)]
        hard = [str(i) for i in range(1, 42)]
        self.write_channels(born, hard)
        jobs = self.create_jobs()
        self.assertEqual([job['channel'] for job in jobs], ['1', '2', '3', '4', '5'])
        self.assertEqual([job['nchans'] for job in jobs], [12, 11, 14, 14, 13])
        for kind, expected in ((0, born), (1, hard)):
            actual = [config for job in jobs if job['channel_type'] == kind
                      for config in job['configs'].split()]
            self.assertEqual(actual, expected)
        self.assertTrue(all(job['real_channels_x0'] == 0.1 for job in jobs))

    def test_empty_channel_pool(self):
        self.write_channels([], ['1', '2'])
        jobs = self.create_jobs()
        self.assertEqual(len(jobs), 1)
        self.assertEqual(jobs[0]['channel_type'], 1)
        self.assertEqual(jobs[0]['configs'], '1 2')

    def test_disabled_keeps_legacy_grouping_and_ignores_hard_file(self):
        born = ['%d.0' % i for i in range(1, 42)]
        self.write_channels(born, ['1', '2'])
        for value in (-1.0, 0.0, 1.0, 2.0):
            self.command.run_card['real_channels_x0'] = value
            jobs = self.create_jobs()
            self.assertEqual([job['nchans'] for job in jobs], [14, 14, 13])
            self.assertEqual(' '.join(job['configs'] for job in jobs), ' '.join(born))
            self.assertTrue(all(job['channel_type'] == 0 for job in jobs))
            self.assertTrue(all(job['real_channels_x0'] == -1 for job in jobs))

    def test_contribution_modes_without_real_do_not_need_hard_list(self):
        self.write_channels(['1.0'])
        for mode in ('born', 'bovi', 'bosk', 'virt', 'viSA'):
            jobs = self.create_jobs(run_mode=mode)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0]['channel_type'], 0)
        with self.assertRaisesRegex(amcatnlo.aMCatNLOError, 'Missing hard real-emission'):
            self.create_jobs()

    def test_enabled_ignored_for_matching_lo_and_merging(self):
        # the default run_card of a process can enable them: switched off
        # for this run, not refused
        for mode in ('LO', 'aMC@LO', 'noshowerLO', 'aMC@NLO', 'noshower'):
            self.command.run_card['real_channels_x0'] = 0.1
            self.assertEqual(self.command.check_real_channels_mode(mode), -1.0)
            self.assertEqual(self.command.run_card['real_channels_x0'], -1.0)
        for ickkw in (3,):
            self.command.run_card['real_channels_x0'] = 0.1
            self.command.run_card['ickkw'] = ickkw
            self.assertEqual(self.command.check_real_channels_mode('NLO'), -1.0)
        self.command.run_card['ickkw'] = 0
        self.command.run_card['real_channels_x0'] = 0.1
        self.assertEqual(self.command.check_real_channels_mode('NLO'), 0.1)
        self.command.run_card['real_channels_x0'] = 1.0
        self.assertEqual(self.command.check_real_channels_mode('aMC@NLO'), -1.0)

    def test_fixed_order_input_declares_kind_before_channels(self):
        self.write_channels(['1.0'], ['1'])
        jobs = self.create_jobs()
        for job in jobs:
            job['dirname'] = self.subprocess
            self.command.write_input_file(job, fixed_order=True)
            with open(os.path.join(self.subprocess, 'input_app.txt')) as stream:
                text = stream.read()
            if job['channel_type'] == 1:
                self.assertIn('CHANNEL_TYPE = 1\n', text)
                self.assertLess(text.index('\nCHANNEL_TYPE'), text.index('\nCHANNEL ='))
            else:
                self.assertNotIn('CHANNEL_TYPE', text)
        del jobs[0]['channel_type']
        self.command.write_input_file(jobs[0], fixed_order=True)
        with open(os.path.join(self.subprocess, 'input_app.txt')) as stream:
            self.assertNotIn('CHANNEL_TYPE', stream.read())

    def test_nocompile_rejects_setting_changes(self):
        for previous, requested in ((-1., .1), (.1, -1.), (.1, .2), (.2, .1)):
            self.write_compiled_setting('%sd0' % previous)
            self.command.run_card['real_channels_x0'] = requested
            with self.assertRaisesRegex(self.command.InvalidCmd, 'without --nocompile'):
                self.command.check_real_channels_nocompile(['P0_test'])

    def test_nocompile_accepts_unchanged_or_equivalent_disabled_settings(self):
        for previous, requested in (('1.0D-1', .1), ('2d-1', .2),
                                    ('-1d0', 0.), ('0d0', 1.), ('1d0', 2.)):
            self.write_compiled_setting(previous)
            self.command.run_card['real_channels_x0'] = requested
            self.command.check_real_channels_nocompile(['P0_test'])

    def test_nocompile_legacy_process_is_disabled(self):
        self.command.run_card['real_channels_x0'] = -1.
        self.command.check_real_channels_nocompile(['P0_test'])
        self.command.run_card['real_channels_x0'] = .1
        with self.assertRaisesRegex(self.command.InvalidCmd, 'without --nocompile'):
            self.command.check_real_channels_nocompile(['P0_test'])

    def test_nocompile_uses_each_compiled_marker_not_rewritten_include(self):
        source = os.path.join(self.directory.name, 'Source')
        os.makedirs(source)
        with open(os.path.join(source, 'run_card.inc'), 'w') as stream:
            stream.write('      real_channels_x0 = 0.1d0\n')
        self.command.run_card['real_channels_x0'] = .1
        self.write_compiled_setting('1.00000000000000006E-001')
        self.command.check_real_channels_nocompile(['P0_test'])
        second_subprocess = os.path.join(self.directory.name, 'SubProcesses', 'P1_test')
        os.makedirs(second_subprocess)
        self.write_compiled_setting('2.00000000000000011E-001', p_dir='P1_test')
        with self.assertRaisesRegex(self.command.InvalidCmd, 'P1_test'):
            self.command.check_real_channels_nocompile(['P0_test', 'P1_test'])
        with open(os.path.join(self.subprocess, 'real_channels_x0.dat'), 'w') as stream:
            stream.write('compilation incomplete\n')
        with self.assertRaisesRegex(self.command.InvalidCmd, 'without --nocompile'):
            self.command.check_real_channels_nocompile(['P0_test'])

    def test_nocompile_checks_selected_executable_after_switching_modes(self):
        self.write_compiled_setting('0.1', exe='madevent_mintFO')
        self.write_compiled_setting('-1', exe='madevent_mintMC')
        self.command.run_card['real_channels_x0'] = -1.
        self.command.check_real_channels_nocompile(['P0_test'], 'madevent_mintMC')
        with self.assertRaisesRegex(self.command.InvalidCmd, 'without --nocompile'):
            self.command.check_real_channels_nocompile(['P0_test'], 'madevent_mintFO')
        self.command.run_card['real_channels_x0'] = .1
        with self.assertRaisesRegex(self.command.InvalidCmd, 'without --nocompile'):
            self.command.check_real_channels_nocompile(['P0_test'], 'madevent_mintFO')

    def test_nocompile_rejects_unreadable_or_nonfinite_markers(self):
        self.command.run_card['real_channels_x0'] = -1.
        for value in ('NaN', 'Inf', '-Inf', 'compilation incomplete'):
            self.write_compiled_setting(value)
            with self.assertRaisesRegex(self.command.InvalidCmd, 'Cannot determine'):
                self.command.check_real_channels_nocompile(['P0_test'])
        marker = os.path.join(self.subprocess, 'real_channels_x0.dat')
        os.remove(marker)
        os.makedirs(marker)
        with self.assertRaisesRegex(self.command.InvalidCmd, 'Cannot determine'):
            self.command.check_real_channels_nocompile(['P0_test'])

    def test_compile_finishes_executable_before_publishing_marker(self):
        marker = os.path.join(self.subprocess, 'real_channels_x0.dat')
        with open(os.path.join(self.subprocess, 'real_channels.inc'), 'w'):
            pass
        completed = []

        def compile(targets, **kwargs):
            completed.extend(targets)
            with open(marker) as stream:
                self.assertEqual(stream.read(), 'compilation incomplete\n')

        def call(args, **kwargs):
            self.assertEqual(args, ['./gensym', 'NLO'])
            self.assertEqual(completed, ['gensym', 'madevent_mintFO'])
            with open(marker, 'w') as stream:
                stream.write('0.1\n')
            return 0

        with mock.patch.object(amcatnlo.misc, 'compile', side_effect=compile), \
                mock.patch.object(amcatnlo.misc, 'call', side_effect=call):
            amcatnlo.compile_dir(self.directory.name, 'P0_test', 'NLO',
                                {'reweightonly': False}, [], 'madevent_mintFO', 0)
        self.command.check_real_channels_nocompile(['P0_test'])

    def test_failed_rebuild_invalidates_markers(self):
        self.write_compiled_setting('0.1')
        with open(os.path.join(self.subprocess, 'real_channels.inc'), 'w'):
            pass
        with mock.patch.object(amcatnlo.misc, 'compile',
                               side_effect=amcatnlo.MadGraph5Error('build failed')), \
                mock.patch.object(amcatnlo.misc, 'call') as call:
            with self.assertRaisesRegex(amcatnlo.aMCatNLOError, 'build failed'):
                amcatnlo.compile_dir(self.directory.name, 'P0_test', 'NLO',
                                    {'reweightonly': False}, [], 'madevent_mintFO', 0)
            call.assert_not_called()
        with self.assertRaisesRegex(self.command.InvalidCmd, 'Cannot determine'):
            self.command.check_real_channels_nocompile(['P0_test'])

    def test_crashed_test_executable_is_not_reported_as_passed(self):
        with open(os.path.join(self.directory.name, 'test_MC_input.txt'), 'w'):
            pass
        with mock.patch.object(amcatnlo.misc, 'compile'), \
                mock.patch.object(amcatnlo.misc, 'call', return_value=2):
            with self.assertRaisesRegex(amcatnlo.aMCatNLOError,
                                        'test_MC stopped with exit status 2 in P0_test'):
                amcatnlo.compile_dir(self.directory.name, 'P0_test', 'NLO',
                                    {'reweightonly': False}, ['test_MC'],
                                    'madevent_mintFO', 0)

    def test_reweight_only_preserves_compiled_markers(self):
        self.write_compiled_setting('0.1')
        with mock.patch.object(amcatnlo.misc, 'compile') as compile, \
                mock.patch.object(amcatnlo.misc, 'call') as call:
            amcatnlo.compile_dir(self.directory.name, 'P0_test', 'NLO',
                                {'reweightonly': True}, [], 'madevent_mintFO', 0)
            compile.assert_not_called()
            call.assert_not_called()
        self.command.check_real_channels_nocompile(['P0_test'])

    def test_legacy_rebuild_does_not_create_incomplete_markers(self):
        with mock.patch.object(amcatnlo.misc, 'compile'), \
                mock.patch.object(amcatnlo.misc, 'call'):
            amcatnlo.compile_dir(self.directory.name, 'P0_test', 'NLO',
                                {'reweightonly': False}, [], 'madevent_mintFO', 0)
        self.command.run_card['real_channels_x0'] = -1.
        self.command.check_real_channels_nocompile(['P0_test'])

    def test_disabled_mc_jobs_use_legacy_input(self):
        self.command.run_card['real_channels_x0'] = -1.0
        self.write_channels(['1.0', '2.0'], ['1'])
        jobs = self.create_jobs(mode='aMC@NLO', fixed_order=False)
        self.assertEqual([job['channel'] for job in jobs], ['1.0', '2.0'])
        jobs[0]['dirname'] = self.subprocess
        self.command.write_input_file(jobs[0], fixed_order=False)
        with open(os.path.join(self.subprocess, 'input_app.txt')) as stream:
            self.assertNotIn('CHANNEL_TYPE', stream.read())

    def test_restart_accepts_equivalent_disabled_settings(self):
        for old in (None, -1.0, 0.0, 1.0, 2.0):
            job = {} if old is None else {'real_channels_x0': old}
            self.command.check_real_channels_restart([job], -1.0)
            self.assertEqual(job['real_channels_x0'], -1.0)
            self.assertEqual(job['channel_type'], 0)
        for saved, current in (({}, 0.1), ({'real_channels_x0': 0.1}, -1.0),
                               ({'real_channels_x0': 0.1}, 0.2)):
            with self.assertRaisesRegex(amcatnlo.aMCatNLOError, 'Cannot restart'):
                self.command.check_real_channels_restart([saved], current)
        with self.assertRaisesRegex(amcatnlo.aMCatNLOError, 'metadata'):
            self.command.check_real_channels_restart([{'channel_type': 1}], -1.0)

    def test_restart_validates_before_collecting_or_combining(self):
        job = {'dirname': '/old/location/SubProcesses/P0_test/all_G1',
               'channel_type': 1, 'real_channels_x0': 0.2}
        status = os.path.join(self.directory.name, 'SubProcesses', 'job_status.pkl')
        with open(status, 'wb') as stream:
            pickle.dump([job], stream)
        with mock.patch.object(self.command, 'collect_the_results') as collect:
            with self.assertRaisesRegex(amcatnlo.aMCatNLOError, 'Cannot restart'):
                self.command.create_jobs_to_run({'only_generation': True}, ['P0_test'],
                                                -1, 'all', -1, 'NLO')
            collect.assert_not_called()
        self.command.run_card['real_channels_x0'] = 0.2
        with mock.patch.object(self.command, 'collect_the_results',
                               side_effect=lambda options, acc, run, collect, *args:
                               (run, collect)) as collect:
            run, collected, step = self.command.create_jobs_to_run(
                {'only_generation': True}, ['P0_test'], -1, 'all', -1, 'NLO')
            collect.assert_called_once()
        self.assertEqual(run[0]['dirname'], os.path.join(self.subprocess, 'all_G1'))
        self.assertEqual(run[0]['channel_type'], 1)
        self.assertEqual(collected[0]['real_channels_x0'], 0.2)

    def test_split_and_recombine_preserve_channel_kind(self):
        self.write_channels(['1.0'], ['1'])
        jobs = self.create_jobs()
        self.command.options = {'run_mode': 2, 'nb_core': 2}
        for job in jobs:
            job.update(dirname=os.path.join(self.subprocess, 'all_G' + job['channel']),
                       result=1.0, resultABS=1.0, error=0.1, errorABS=0.1,
                       niters=10, npoints=10000, niters_done=1, npoints_done=1000,
                       time_spend=10, combined=1)
        split, collected = self.command.split_jobs_fixed_order(jobs, copy.copy(jobs))
        self.assertEqual(len(split), 4)
        self.assertEqual(len(collected), 4)
        self.assertEqual([job['channel_type'] for job in split], [0, 0, 1, 1])
        with mock.patch.object(self.command, 'combine_split_order_grids') as grids:
            merged = self.command.combine_split_order_run(split)
        self.assertEqual(grids.call_count, 2)
        self.assertEqual([job['channel_type'] for job in merged], [0, 1])
        self.assertTrue(all(job['real_channels_x0'] == 0.1 for job in merged))
        self.assertTrue(all(job['split'] == 0 for job in merged))

    def setup_results(self):
        self.write_channels(['1.0'], ['1'])
        jobs = self.command.create_jobs_to_run({'only_generation': False}, ['P0_test'],
                                               .01, 'all', -1, 'NLO')[0]
        self.command.cross_sect_dict = dict(xsect=100., xseca=125., errt=10., erra=5.)
        for job, result, error in zip(jobs, [80., 20.], [8., .5]):
            job.update(dirname=os.path.join(self.subprocess, 'all_G' + job['channel']),
                       result=result, resultABS=1.25 * result, error=error,
                       errorABS=1., niters_done=2, npoints_done=1000, time_spend=1.)
        return jobs

    def test_refine_once_then_produce_all_groups(self):
        self.command.options = {'run_mode': 1, 'cluster_size': 100}
        jobs = self.setup_results()
        self.assertEqual([j['fo_stream'] for j in jobs], [1, 2])
        self.assertTrue(all(j['fo_phase'] == 'setup' and j['split'] == 0 for j in jobs))
        plan = self.command.plan_fixed_order(.01, 0, jobs)
        # 2000 * 8 * (8 + .5) = 136000 projected points.
        # 15% buys five iterations of 4080 points, enough for two replicas.
        work, collect = self.command.split_jobs_fixed_order(plan, jobs)
        self.command.assign_fo_streams(work, 2)
        self.assertEqual(len(work), 2)
        self.assertEqual([j['fo_stream'] for j in work], [3, 4])
        self.assertTrue(all(j['fo_phase'] == 'refine' and j['niters'] == 5
                            and j['npoints'] == 2040 and j['wgt_mult'] == .5
                            and j['fo_min_points'] == 2000 for j in work))
        self.assertEqual(collect, [jobs[1]] + work)
        for j in work:
            j.update(result=40., resultABS=50., error=1., niters_done=5, npoints_done=2040)
        with mock.patch.object(self.command, 'combine_split_order_grids') as merge:
            combined = self.command.combine_split_order_run(collect)
            merge.assert_called_once_with(work)
            prod = self.command.plan_fixed_order(.01, 1, combined)
            fresh, collect = self.command.split_jobs_fixed_order(prod, collect)
            self.assertEqual(fresh, collect)
            self.assertEqual({j['channel_type'] for j in fresh}, {0, 1})
            self.assertTrue(all(j['fo_phase'] == 'production' and j['niters'] == 1
                                and j['npoints'] >= 1000 for j in fresh))
            self.command.combine_split_order_run(fresh)
            merge.assert_called_once()

    def test_splitting_and_streams_are_independent_of_timing_and_order(self):
        jobs = self.setup_results()
        def schedule(options):
            self.command.options = options
            plan = self.command.plan_fixed_order(.005, 0, jobs)
            work, _ = self.command.split_jobs_fixed_order(plan, jobs)
            self.command.assign_fo_streams(work, 2)
            return [(j['channel'], j['split'], j['fo_stream'], j['niters'],
                     j['npoints'], j['wgt_mult']) for j in work]

        local = schedule({'run_mode': 2, 'nb_core': 4})
        self.assertEqual(len(local), 4)
        jobs.reverse()
        jobs[0]['time_spend'], jobs[1]['time_spend'] = 1.e9, 0.
        self.assertEqual(local, schedule({'run_mode': 1, 'cluster_size': 4}))
        self.assertEqual(len(schedule({'run_mode': 0})), 1)
        self.command.assign_fo_streams(jobs, 0)
        self.assertEqual([j['fo_stream'] for j in jobs], [2, 1])

    def test_small_pilot_skips_refinement_and_never_selects_on_production_error(self):
        self.command.options = {'run_mode': 2, 'nb_core': 4}
        jobs = self.setup_results()
        self.command.cross_sect_dict['errt'] = .01
        prod = self.command.plan_fixed_order(.1, 0, jobs)
        self.assertEqual(len(prod), 2)
        self.assertTrue(all(j['fo_phase'] == 'production' for j in prod))
        self.assertEqual(self.command.plan_fixed_order(.1, 1, prod), [])
        self.command.cross_sect_dict['errt'] = 10.
        self.assertEqual(self.command.plan_fixed_order(.01, 1, prod), [])
        prod[1]['error'] = .001
        self.assertEqual(self.command.plan_fixed_order(.01, 1, prod), [])
        self.command.cross_sect_dict['xsect'] = 0.
        self.assertEqual(self.command.plan_fixed_order(.01, 1, prod), [])

    def test_rounding_at_hypercube_boundaries(self):
        points = self.command.fo_cube_points
        self.assertEqual(points(161361, 10), 3 * 3**10)
        self.assertEqual(points(53, 3), 54)
        for dim in (1, 3, 10, 30):
            for target in (2, 15, 16, 17, 1000, 30629, 161361, 10**8):
                size = points(target, dim)
                self.assertGreaterEqual(size, target)
                self.assertEqual(points(size, dim), size)

    def test_equal_variance_gets_equal_points_and_replicas(self):
        self.command.options = {'run_mode': 2, 'nb_core': 4}
        jobs = self.setup_results()
        for j in jobs:
            j.update(fo_points=1000, fo_ndim=3, fo_effective=1000,
                     error=4., fo_peak=12., fo_peak_residual=3., fo_m2=10.)
        # A saved checkpoint may still contain the old scheduling counters.
        jobs[0].update(fo_passes=1000, fo_born_calls=10000, fo_real_calls=1000,
                       fo_virtual_calls=150)
        plan = self.command.plan_fixed_order(.01, 0, jobs)
        # For both groups V = 1000 * 4**2. Include the 10% margin.
        self.assertEqual([j['npoints'] for j in plan], [35200, 35200])
        work, _ = self.command.split_jobs_fixed_order(plan, jobs)
        self.assertEqual([j['channel_type'] for j in work], [0]*8 + [1]*8)
        self.assertTrue(all(j['npoints'] == j['fo_min_points'] for j in work))
        group = work[:2]
        group[0].update(result=6., fo_unstable=0, fo_checked=1)
        group[1].update(result=4., fo_unstable=1, fo_checked=1)
        combined = self.command.combine_split_order_jobs(group)
        self.assertAlmostEqual(combined['fo_replica_error'], 2.)
        self.assertEqual(combined['fo_peak'], 12.)
        self.assertEqual(combined['fo_m2'], 20.)
        report = self.command.fixed_order_diagnostics([combined], .01)
        self.assertIn('45.00%', report)
        self.assertIn('excluded contributions 1', report)
        self.assertIn('Numerical failures can bias', report)
        self.assertIn('precision was not reached', report)

    def test_job_submission_uses_total_points_and_preserves_stream_order(self):
        jobs = self.setup_results()
        jobs[0].update(npoints=4000, niters=1)
        jobs[1].update(npoints=1000, niters=5)
        before = copy.deepcopy(jobs)
        with mock.patch.object(self.command, 'update_status'), \
                mock.patch.object(self.command, 'wait_for_complete'), \
                mock.patch.object(self.command, 'run_exe') as run:
            self.command.run_all_jobs(jobs, 1)
        self.assertEqual([call.args[1][0] for call in run.call_args_list],
                         [jobs[1]['channel'], jobs[0]['channel']])
        self.assertEqual(jobs, before)

    def test_statistics_formats_keep_numerical_diagnostics(self):
        legacy = 'FO_STATS 4 200 50 60 4 1 3 170 12 9 20 2 1 0'
        current = 'FO_STATS_V2 4 200 3 170 12 9 20 2 1 0'
        for record in (legacy, current):
            fields = self.command.read_fo_stats(io.StringIO(record))
            self.assertEqual(len(fields), len(amcatnlo.FO_STATS))
            self.assertEqual(fields, current.split()[1:])
        # A truncated old record cannot masquerade as a complete new one.
        short = self.command.read_fo_stats(io.StringIO(legacy.rsplit(' ', 4)[0]))
        self.assertLess(len(short), len(amcatnlo.FO_STATS))

    def test_restart_partial_batch_keeps_finished_results_and_streams(self):
        self.command.options = {'run_mode': 2, 'nb_core': 4}
        jobs = self.setup_results()
        root = os.path.join(self.directory.name, 'SubProcesses')
        os.makedirs(os.path.join(self.directory.name, 'Cards'))
        for path in ('Cards/param_card.dat', 'SubProcesses/P0_test/madevent_mintFO',
                     'SubProcesses/randinit'):
            with open(os.path.join(self.directory.name, path), 'w') as stream:
                stream.write('r=77')
        for job in jobs:
            os.makedirs(job['dirname'])
            with open(os.path.join(job['dirname'], 'res_0.dat'), 'w') as f:
                f.write('previous run')
        self.command.start_fo_batch('NLO', 0, jobs, jobs.copy())
        with open(os.path.join(self.directory.name, 'Cards/param_card.dat'), 'a') as f:
            f.write('   # reformatted comment')
        # Treating the cards fills system entries; --nocompile skips that.
        dict.__setitem__(self.command.run_card, 'lhapdfsetname', ['derived'])
        dict.__setitem__(self.command.run_card, 'frame_id', 0)
        for job in jobs:
            self.assertFalse(os.path.exists(os.path.join(job['dirname'], 'res_0.dat')))
        for name in ('log_MINT0.txt', 'results.dat', 'mint_grids', 'grid.MC_integer'):
            with open(os.path.join(jobs[0]['dirname'], name), 'w') as f:
                f.write('done')
        with open(os.path.join(jobs[0]['dirname'], 'res_0.dat'), 'w') as f:
            f.write('1 .1 1 .1 2 100 1.0\nFO_STATS_V2 4 200 0 170 0 0 0 2 1 0\n')
        with mock.patch.object(self.command, 'prepare_directories') as prepare:
            active, collect, step, missing = self.command.resume_fo_batch('NLO')
            prepare.assert_called_once_with([jobs[1]], 'NLO')
            self.assertEqual((step, missing), (0, jobs[1:]))
            self.assertIs(active[0], collect[0])
            self.command.append_the_results(active[:1], 0)
            self.assertEqual(collect[0]['fo_rescued'], 1)
            self.assertEqual(collect[0]['fo_effective'], 170)
            self.command.options['nb_core'] = 2
            with self.assertRaisesRegex(amcatnlo.aMCatNLOError, 'seed 77'):
                self.command.resume_fo_batch('NLO')
            self.command.options['nb_core'] = 4
            self.command.resume_fo_batch('NLO')
            self.command.run_card['req_acc_fo'] = 0.5
            with self.assertRaisesRegex(amcatnlo.aMCatNLOError, 'same cards'):
                self.command.resume_fo_batch('NLO')
        with mock.patch.object(pickle, 'dump', side_effect=OSError('interrupted')):
            with self.assertRaises(OSError):
                self.command.write_job_checkpoint('fo_pending.pkl', [])
        with open(os.path.join(root, 'fo_pending.pkl'), 'rb') as f:
            self.assertEqual(pickle.load(f)[2], jobs)

    def test_restart_generates_fresh_points_even_if_precision_was_met(self):
        self.command.options = {'run_mode': 0}
        jobs = self.setup_results()
        self.command.cross_sect_dict['errt'] = .01
        for job in jobs:
            job.update(fo_phase='production', fo_min_points=1000)
        automatic = self.command.update_jobs_to_run(.01, -1, jobs)
        self.assertEqual([j['fo_phase'] for j in automatic], ['production'] * 2)
        self.command.run_card['npoints_fo'] = 2500
        self.command.run_card['niters_fo'] = 3
        manual = self.command.update_jobs_to_run(-1, -1, jobs)
        self.assertEqual(len(manual), 2)
        for job in manual:
            self.assertEqual(job['fo_phase'], 'manual')
            self.assertEqual((job['npoints'], job['niters']), (2500, 3))
            self.assertNotIn('fo_min_points', job)
        self.assertEqual(self.command.update_jobs_to_run(-1, 3, manual), [])

    def test_fortran_point_counter_can_force_extra_replicas(self):
        self.command.options = {'run_mode': 0}
        jobs = self.setup_results()
        jobs[0].update(npoints=amcatnlo.__maxint__, fo_phase='production')
        work, _ = self.command.split_jobs_fixed_order(jobs[:1], jobs)
        self.assertEqual(len(work), 2)
        self.assertTrue(all(j['npoints'] < amcatnlo.__maxint__ for j in work))

    def test_whole_cube_rounding_cannot_overflow_fortran_counter(self):
        self.command.options = {'run_mode': 0}
        jobs = self.setup_results()
        jobs[0].update(npoints=amcatnlo.__maxint__-1, fo_phase='production', fo_ndim=10)
        work, _ = self.command.split_jobs_fixed_order(jobs[:1], jobs)
        self.assertEqual(len(work), 2)
        self.assertTrue(all(j['npoints'] < amcatnlo.__maxint__ for j in work))
        self.assertGreaterEqual(sum(j['npoints'] for j in work), jobs[0]['npoints'])

    def test_mixed_grid_group_rejected_before_files_are_read(self):
        common = dict(p_dir='P0_test', channel='1', configs='1', real_channels_x0=0.1)
        jobs = [dict(common, channel_type=0), dict(common, channel_type=1)]
        with self.assertRaisesRegex(amcatnlo.aMCatNLOError, 'Cannot combine'):
            self.command.combine_split_order_grids(jobs)
        with self.assertRaisesRegex(amcatnlo.aMCatNLOError, 'Cannot combine'):
            self.command.combine_split_order_jobs(jobs)

    def test_split_grids_pool_sampling_moments_without_split_normalization(self):
        for legacy, unvisited in ((False, False), (True, False), (False, True)):
            with self.subTest(legacy=legacy, unvisited=unvisited):
                jobs = []
                for split, moment, calls in ((1, 4., 100), (2, 16., 300)):
                    if unvisited:
                        calls = 0
                    directory = os.path.join(self.subprocess, 'all_G1_%s' % split)
                    os.makedirs(directory, exist_ok=True)
                    fields = '1000 4 500'
                    if not (legacy and split == 1):
                        fields += ' %s %s' % (moment, calls)
                    with open(os.path.join(directory, 'mint_grids'), 'w') as stream:
                        stream.write('SUM 0.5\nQSM 0.1\nSPE %s\n' % fields)
                    with open(os.path.join(directory, 'grid.MC_integer'), 'w') as stream:
                        stream.write('AVE 1.0\n')
                    jobs.append(dict(p_dir='P0_test', channel='1', configs='1 2',
                                     channel_type=1, real_channels_x0=.1,
                                     dirname=directory, wgt_mult=.5))
                os.makedirs(os.path.join(self.subprocess, 'all_G1'), exist_ok=True)
                self.command.combine_split_order_grids(jobs)
                with open(os.path.join(self.subprocess, 'all_G1', 'mint_grids')) as stream:
                    rows = [line.split() for line in stream]
                self.assertEqual(float(rows[0][1]), 1.)
                self.assertEqual(list(map(int, rows[2][1:4])), [1000, 8, 500])
                if legacy:
                    self.assertEqual(len(rows[2]), 4)
                else:
                    self.assertEqual(float(rows[2][4]), 10. if unvisited else 13.)
                    self.assertEqual(int(rows[2][5]), 0 if unvisited else 400)

    def test_tiny_imprecise_job_does_not_require_relative_accuracy(self):
        self.command.cross_sect_dict = dict(xsect=1000., xseca=1000.,
                                            errt=10., erra=10.)
        tiny = dict(resultABS=1.e-6, errorABS=1.e-6, error=1.e-6, fo_phase='production')
        # The total requires more precision, but this 100%-uncertain job's
        # absolute error is negligible in the existing global error budget.
        self.assertEqual(self.command.update_jobs_to_run(.001, 1, [tiny]), [])

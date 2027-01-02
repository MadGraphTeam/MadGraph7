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
"""The steering of the cluster mode: how the work is split and which batch
system is used. Running it is covered by the acceptance test."""
from __future__ import absolute_import
import json
import os
import shutil
import sys
import tempfile
import types
import unittest
from unittest import mock

from madgraph.mg7 import bootstrap as mg7_bootstrap
from madgraph.various.banner import RunCardMG7

pjoin = os.path.join

# Importing launch without a compiled madspace starts the madspace build, and
# test_manager imports every unit test module while collecting: check first.
cluster_run = None
if mg7_bootstrap.madspace_is_installed():
    try:
        import madgraph.iolibs.template_files.mg7.cluster_run as cluster_run
    except Exception as error:
        cluster_run = None
        import_error = error


def card(**settings):
    run_card = RunCardMG7()
    for key, value in settings.items():
        run_card.set(key.replace('__', '.'), value, user=True)
    return run_card


@unittest.skipIf(cluster_run is None, 'madspace not available')
class TestSplitting(unittest.TestCase):

    def test_events_are_split_evenly(self):
        self.assertEqual(cluster_run.split_events(100000, 100000), [100000])
        self.assertEqual(cluster_run.split_events(250000, 100000),
                         [83334, 83333, 83333])
        self.assertEqual(cluster_run.split_events(5, 100000), [5])
        for total, per_job in ((1, 1), (10, 3), (1000003, 1000)):
            jobs = cluster_run.split_events(total, per_job)
            self.assertEqual(sum(jobs), total)
            self.assertLessEqual(max(jobs), per_job)
            self.assertLessEqual(max(jobs) - min(jobs), 1)

    def test_subprocesses_are_split_in_order(self):
        self.assertEqual(cluster_run.split_subprocesses(5, 2),
                         [[0, 1], [2, 3], [4]])
        self.assertEqual(cluster_run.split_subprocesses(3, 1), [[0], [1], [2]])
        self.assertEqual(cluster_run.split_subprocesses(3, 10), [[0, 1, 2]])

    def test_seeds_are_reproducible_and_distinct(self):
        seeds = {cluster_run.derived_seed(42, pass_, i)
                 for pass_ in ('train', 'deploy') for i in range(50)}
        self.assertEqual(len(seeds), 100)
        self.assertEqual(cluster_run.derived_seed(42, 'train', 3),
                         cluster_run.derived_seed(42, 'train', 3))
        self.assertNotEqual(cluster_run.derived_seed(42, 'train', 3),
                            cluster_run.derived_seed(43, 'train', 3))
        self.assertLess(max(seeds), 2 ** 63)


@unittest.skipIf(cluster_run is None, 'madspace not available')
class TestMakeCluster(unittest.TestCase):

    def test_options_of_the_pass(self):
        cluster, name = cluster_run.make_cluster(
            card(cluster__type='slurm'), {}, 'gpu', '04:00:00', '--gres=gpu:1')
        self.assertEqual(name, 'slurm')
        self.assertEqual(cluster.cluster_queue, 'gpu')
        self.assertEqual(cluster.options['cluster_walltime'], '04:00:00')
        self.assertEqual(cluster.extra_submit_args(), ['--gres=gpu:1'])
        self.assertEqual(cluster.nb_retry, 1)

    def test_auto_takes_the_configuration(self):
        options = {'cluster_type': 'pbs', 'cluster_queue': 'short',
                   'cluster_walltime': '1:00'}
        cluster, name = cluster_run.make_cluster(card(), options, '', '', '')
        self.assertEqual(name, 'pbs')
        self.assertEqual(cluster.cluster_queue, 'short')
        self.assertEqual(cluster.options['cluster_walltime'], '1:00')
        # what the run card names wins
        cluster, _ = cluster_run.make_cluster(card(), options, 'long', '', '')
        self.assertEqual(cluster.cluster_queue, 'long')

    def test_auto_without_a_configured_batch_system(self):
        for options in ({}, {'cluster_type': None}, {'cluster_type': 'None'}):
            with self.assertRaisesRegex(cluster_run.ClusterRunError, 'batch system'):
                cluster_run.make_cluster(card(), options, '', '', '')

    def test_local_parallel(self):
        cluster, name = cluster_run.make_cluster(
            card(cluster__type='local_parallel', cluster__parallel_jobs=3), {}, '', '', '')
        self.assertEqual(name, 'local_parallel')
        self.assertEqual(cluster.nb_core, 3)
        # by default the cores this process may use, not those of the machine
        with mock.patch.object(cluster_run.misc, 'available_cores', return_value=5):
            cluster, _ = cluster_run.make_cluster(
                card(cluster__type='local_parallel'), {}, '', '', '')
        self.assertEqual(cluster.nb_core, 5)

    def test_the_whole_configuration_is_passed(self):
        options = {'cluster_type': 'condor', 'cluster_queue': 'short',
                   'cluster_local_path': '/cvmfs/madgraph', 'enforce_shared_disk': True}
        cluster, _ = cluster_run.make_cluster(card(), options, 'long', '', '')
        self.assertEqual(cluster.options['cluster_local_path'], '/cvmfs/madgraph')
        self.assertTrue(cluster.options['enforce_shared_disk'])
        self.assertEqual(cluster.cluster_queue, 'long')

    def test_unknown_batch_system(self):
        with mock.patch.object(cluster_run, 'plugin_path', return_value=[]):
            with self.assertRaisesRegex(cluster_run.ClusterRunError,
                                        "'nothing'.*new_cluster"):
                cluster_run.make_cluster(card(cluster__type='nothing'), {}, '', '', '')

    def test_plugin_batch_system(self):
        """A batch system added by a plugin of a MG5aMC_PLUGIN directory on the
        PYTHONPATH, as for madevent; the run card takes its name."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        plugin = os.path.join(tmp.name, 'MG5aMC_PLUGIN', 'site_batch')
        os.makedirs(plugin)
        open(os.path.join(tmp.name, 'MG5aMC_PLUGIN', '__init__.py'), 'w').close()
        with open(os.path.join(plugin, '__init__.py'), 'w') as f:
            f.write('from madgraph.various import cluster\n'
                    'class SiteCluster(cluster.Cluster):\n'
                    '    name = "site"\n'
                    'new_cluster = {"site": SiteCluster}\n'
                    'minimal_mg5amcnlo_version = (3, 0, 0)\n'
                    'maximal_mg5amcnlo_version = (1000, 0, 0)\n')
        sys.path.insert(0, tmp.name)
        self.addCleanup(sys.path.remove, tmp.name)
        for name in ('MG5aMC_PLUGIN', 'MG5aMC_PLUGIN.site_batch'):
            self.addCleanup(sys.modules.pop, name, None)
        with mock.patch.dict(os.environ, {'PYTHONPATH': tmp.name}):
            cluster, name = cluster_run.make_cluster(
                card(cluster__type='site'), {'cluster_local_path': '/cvmfs'},
                'gpu', '', '')
        self.assertEqual(name, 'site')
        self.assertEqual(type(cluster).__name__, 'SiteCluster')
        self.assertEqual(cluster.cluster_queue, 'gpu')
        self.assertEqual(cluster.options['cluster_local_path'], '/cvmfs')


@unittest.skipIf(cluster_run is None, 'madspace not available')
class TestUnfinishedRun(unittest.TestCase):

    def setUp(self):
        self.cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.cwd)
        os.makedirs('Cards')
        for name in ('run_card.toml', 'param_card.dat'):
            with open(os.path.join('Cards', name), 'w') as f:
                f.write('# %s\n' % name)
        run_card = card()
        self.run = cluster_run.ClusterRun(
            types.SimpleNamespace(run_card=run_card), {})

    def make_run(self, number, stage, digest=None):
        path = os.path.join('Events', 'run_%02d' % number, 'cluster')
        os.makedirs(path)
        with open(os.path.join(path, 'state.json'), 'w') as f:
            json.dump({'hash': digest or cluster_run.card_hash(), 'stage': stage}, f)
        return os.path.dirname(path)

    def test_nothing_to_continue(self):
        self.assertIsNone(self.run.find_unfinished_run(cluster_run.card_hash()))

    def test_unfinished_run_with_the_same_cards(self):
        self.make_run(1, 'done')
        unfinished = self.make_run(2, 'deploy')
        self.assertEqual(self.run.find_unfinished_run(cluster_run.card_hash()),
                         unfinished)

    def test_only_the_newest_run_is_continued(self):
        self.make_run(1, 'train')
        self.make_run(2, 'done')
        self.assertIsNone(self.run.find_unfinished_run(cluster_run.card_hash()))

    def test_runs_sorted_by_number(self):
        self.make_run(99, 'done')
        unfinished = self.make_run(100, 'deploy')
        self.assertEqual(self.run.find_unfinished_run(cluster_run.card_hash()),
                         unfinished)

    def test_changed_cards(self):
        self.make_run(1, 'train', digest='other')
        self.assertIsNone(self.run.find_unfinished_run(cluster_run.card_hash()))
        with open(os.path.join('Cards', 'run_card.toml'), 'a') as f:
            f.write('# edited\n')
        self.make_run(2, 'train')
        self.assertIsNotNone(self.run.find_unfinished_run(cluster_run.card_hash()))
        with open(os.path.join('Cards', 'run_card.toml'), 'a') as f:
            f.write('# edited again\n')
        self.assertIsNone(self.run.find_unfinished_run(cluster_run.card_hash()))


@unittest.skipIf(cluster_run is None, 'madspace not available')
class TestCleanTrainingData(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def make_run(self, keep):
        run = cluster_run.ClusterRun(types.SimpleNamespace(
            run_card=card(cluster__keep_job_files=keep)), {})
        run.cluster_path = self.tmp.name
        run.state = {'train_jobs': [{'index': 0}, {'index': 1}]}
        for index in (0, 1):
            job_dir = run.job_dir('train', index)
            os.makedirs(os.path.join(job_dir, 'gridpack', 'data'))
            for name in ('log', 'info.json', 'done', 'gridpack/data/globals.tar',
                         'gridpack/data/channels.json', 'gridpack/data/fixed_alphas.info'):
                with open(os.path.join(job_dir, name), 'w') as f:
                    f.write('x')
        return run

    def files(self, run):
        return sorted(os.path.relpath(os.path.join(root, name), run.job_dir('train', 0))
                      for root, _, names in os.walk(run.job_dir('train', 0))
                      for name in names)

    def test_gridpacks_dropped_logs_and_info_kept(self):
        run = self.make_run(False)
        run.clean_training_data()
        self.assertEqual(self.files(run), ['done', 'info.json', 'log'])

    def test_keep_job_files(self):
        run = self.make_run(True)
        run.clean_training_data()
        self.assertIn('gridpack/data/globals.tar', self.files(run))


@unittest.skipIf(cluster_run is None, 'madspace not available')
class TestCleanDeployData(unittest.TestCase):

    def test_events_dropped_logs_and_info_kept(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        for keep, expected in ((True, ['done', 'events.lhe.gz', 'info.json', 'log',
                                       'weights.npy']),
                               (False, ['done', 'info.json', 'log'])):
            run = cluster_run.ClusterRun(types.SimpleNamespace(
                run_card=card(cluster__keep_job_files=keep)), {})
            run.cluster_path = os.path.join(tmp.name, str(keep))
            run.state = {'deploy_jobs': [{'index': 0}]}
            job_dir = run.job_dir('deploy', 0)
            os.makedirs(job_dir)
            for name in ('log', 'info.json', 'done', 'events.lhe.gz', 'weights.npy'):
                with open(os.path.join(job_dir, name), 'w') as f:
                    f.write('x')
            run.clean_deploy_data()
            self.assertEqual(sorted(os.listdir(job_dir)), expected)


@unittest.skipIf(cluster_run is None, 'madspace not available')
class TestEarlierJobs(unittest.TestCase):

    def test_recorded_jobs_cancelled_on_rerun(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        removed = []

        class FakeCluster:
            submitted_ids = []

            def remove(self):
                removed.append(list(self.submitted_ids))

        run = cluster_run.ClusterRun(types.SimpleNamespace(run_card=card()), {})
        run.cluster_type = 'slurm'
        run.state_path = os.path.join(tmp.name, 'state.json')
        run.state = {'stage': 'deploy'}
        fake = FakeCluster()
        fake.submitted_ids = [12, '13']
        run.record_job_ids('deploy', fake)
        fake.submitted_ids = ['13', '14']
        run.record_job_ids('deploy', fake)
        with open(run.state_path) as f:
            self.assertEqual(json.load(f)['job_ids'], {'deploy': ['12', '13', '14']})

        # a rerun reads the state the killed steering process left
        rerun = cluster_run.ClusterRun(types.SimpleNamespace(run_card=card()), {})
        rerun.state_path = run.state_path
        with open(run.state_path) as f:
            rerun.state = json.load(f)
        rerun.cluster_objects = {'deploy': (FakeCluster(), 'slurm')}
        rerun.cancel_earlier_jobs('train')
        self.assertEqual(removed, [])
        rerun.cancel_earlier_jobs('deploy')
        self.assertEqual(removed, [['12', '13', '14']])
        with open(run.state_path) as f:
            self.assertEqual(json.load(f)['job_ids'], {})


    def test_failed_submission(self):
        """Jobs submitted before a submission fails are recorded one by one
        and removed."""
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        removed = []

        class FailingCluster:
            submitted_ids = []

            def get_jobs_identifier(self, path):
                return 'id'

            def submit2(self, *args, **opts):
                if len(self.submitted_ids) == 2:
                    raise RuntimeError('sbatch failed')
                self.submitted_ids.append(100 + len(self.submitted_ids))

            def remove(self):
                removed.append(list(self.submitted_ids))

        run = cluster_run.ClusterRun(types.SimpleNamespace(run_card=card()), {})
        run.cluster_type = 'slurm'
        run.run_path = tmp.name
        run.state_path = os.path.join(tmp.name, 'state.json')
        run.state = {'stage': 'train'}
        run.cluster_objects = {'train': (FailingCluster(), 'slurm')}
        jobs = []
        for i in range(4):
            job_dir = os.path.join(tmp.name, 'job_%d' % i)
            os.makedirs(job_dir)
            jobs.append((job_dir, [], [], '/bin/true'))
        with self.assertRaisesRegex(RuntimeError, 'sbatch'):
            run.run_jobs('train', jobs)
        self.assertEqual(removed, [[100, 101]])
        with open(run.state_path) as f:
            self.assertEqual(json.load(f)['job_ids'], {'train': ['100', '101']})


class TestJobsIdentifier(unittest.TestCase):

    def test_fixed_identifier(self):
        from madgraph.various import cluster
        slurm = cluster.SLURMCluster(cluster_queue='q')
        derived = slurm.get_jobs_identifier('/tmp/a/SubProcesses/P1')
        self.assertNotEqual(derived, 'run7')
        slurm.jobs_identifier = 'run7'
        self.assertEqual(slurm.get_jobs_identifier('/tmp/a/SubProcesses/P1'), 'run7')
        self.assertEqual(slurm.get_jobs_identifier('/tmp/b', 'prog'), 'run7')
        self.assertIsNone(cluster.SLURMCluster(cluster_queue='q').jobs_identifier)


@unittest.skipIf(cluster_run is None, 'madspace not available')
class TestPassOverrides(unittest.TestCase):

    def setUp(self):
        self.cwd = os.getcwd()
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        os.chdir(self.tmp.name)
        self.addCleanup(os.chdir, self.cwd)
        os.makedirs('Cards')
        run_card = card(run__device=['cpu'], run__cpu_thread_pool_size=-1)
        run_card.dynamic_sections['cluster_train'] = {
            'run': {'device': ['cuda:0'], 'gpu_thread_pool_size': 4}}
        run_card.dynamic_sections['cluster_deploy'] = {
            'run': {'cpu_thread_pool_size': 6}}
        run_card.write(os.path.join('Cards', 'run_card.toml'))
        self.run = cluster_run.ClusterRun(types.SimpleNamespace(
            run_card=RunCardMG7(os.path.join('Cards', 'run_card.toml'))), {})
        self.run.cluster_objects = {
            'train': (types.SimpleNamespace(nb_core=2), 'local_parallel')}

    def test_devices(self):
        self.assertEqual(self.run.devices, {'train': ['cuda:0'], 'deploy': ['cpu']})

    def test_threads(self):
        # an override is taken as it is, -1 shares the cores among the jobs
        self.assertEqual(self.run.thread_count('deploy', 'local_parallel'), 6)
        for cores, threads in ((7, 3), (1, 1)):
            with mock.patch.object(cluster_run.misc, 'available_cores',
                                   return_value=cores):
                self.assertEqual(
                    self.run.thread_count('train', 'local_parallel'), threads)

    def test_train_card(self):
        self.run.cluster_type = 'slurm'
        self.run.backends = {'train': ['cuda'], 'deploy': ['cpp512y']}
        os.makedirs('job')
        self.run.write_train_card({'selection': [0], 'seed': 1}, 'job')
        job_card = RunCardMG7(os.path.join('job', 'run_card.toml'))
        self.assertEqual(job_card['run']['device'], ['cuda:0'])
        self.assertEqual(job_card['run']['gpu_thread_pool_size'], 4)
        self.assertEqual(job_card['run']['cpu_thread_pool_size'], -1)
        self.assertFalse(job_card['cluster']['enable'])

    def merged_shell_card(self, mode):
        """The card of the shell of the merged gridpack, for a run card asking
        for a gridpack with sources and without madspace."""
        run_card = RunCardMG7(os.path.join('Cards', 'run_card.toml'))
        run_card.set('gridpack.include_source', True, user=True)
        run_card.set('gridpack.include_madspace', False, user=True)
        run_card.set('cluster.mode', mode, user=True)
        run_card.write(os.path.join('Cards', 'run_card.toml'))
        self.run.section = run_card['cluster']
        self.run.cluster_path = 'cluster'
        self.run.state = {'train_jobs': []}
        self.run.backends = {'deploy': ['cpp512y']}
        self.run.process.custom_function_paths = []
        self.run.process.subprocess_data = []
        shell = mock.Mock()

        def merge_data(inputs, output):
            os.makedirs(output)
            cluster_run.write_json(os.path.join(output, 'lhe_meta.json'), {'headers': [
                {'name': 'MG7RunCard', 'content': 'seed of job 0'},
                {'name': 'MG5ProcCard', 'content': 'generate p p > t t~'}]})

        with mock.patch.object(cluster_run.merge_gridpacks, 'merge_gridpack_data',
                               merge_data), \
                mock.patch.object(cluster_run.launch.MadgraphProcess,
                                  'write_gridpack_shell', shell):
            self.run.merge()
        return shell.call_args[0][1]

    def test_merged_gridpack_runs_the_generation_jobs(self):
        shell_card = self.merged_shell_card('full')
        self.assertFalse(shell_card['gridpack']['include_source'])
        self.assertTrue(shell_card['gridpack']['include_madspace'])
        self.assertEqual(shell_card['run']['cpu_thread_pool_size'], 6)
        # the LHE header has the run card of the run, not of a training job
        headers = cluster_run.read_json(
            os.path.join('cluster', 'gridpack', 'data', 'lhe_meta.json'))['headers']
        with open(os.path.join('Cards', 'run_card.toml')) as f:
            self.assertEqual(headers[0]['content'], f.read())
        self.assertEqual(headers[1]['content'], 'generate p p > t t~')
        # the result of gridpack_only is the gridpack the card asks for
        shell_card = self.merged_shell_card('gridpack_only')
        self.assertTrue(shell_card['gridpack']['include_source'])
        self.assertFalse(shell_card['gridpack']['include_madspace'])


@unittest.skipIf(cluster_run is None, 'madspace not available')
class TestSupported(unittest.TestCase):

    def test_post_processing_tools_are_refused(self):
        cluster_run.check_supported({}, None)
        cluster_run.check_supported({'shower': 'OFF', 'madspin': 'OFF'}, None)
        with self.assertRaisesRegex(cluster_run.ClusterRunError, 'Pythia8'):
            cluster_run.check_supported({'shower': 'Pythia8'}, None)

    def test_reweighting_is_refused(self):
        with self.assertRaisesRegex(cluster_run.ClusterRunError, 'reweight'):
            cluster_run.check_supported({}, object())

    def test_madspin_runs_in_the_jobs_when_the_gridpack_carries_it(self):
        """The merged gridpack decays the events of each generation job when
        it carries MadSpin ([gridpack] include_madspin)."""
        path = tempfile.mkdtemp(prefix='cluster_madspin_')
        cwd = os.getcwd()
        try:
            os.chdir(path)
            os.makedirs('Cards')
            switch = {'madspin': 'ON'}
            # no madspin card: nothing to carry, refused as before
            with self.assertRaisesRegex(cluster_run.ClusterRunError, 'MadSpin'):
                cluster_run.check_supported(switch, None, card())
            with open(pjoin('Cards', 'madspin_card.dat'), 'w') as f:
                f.write('decay t > w+ b\n')
            cluster_run.check_supported(switch, None, card())
            cluster_run.check_supported(
                switch, None, card(gridpack__include_madspin=True))
            with self.assertRaisesRegex(cluster_run.ClusterRunError, 'MadSpin'):
                cluster_run.check_supported(
                    switch, None, card(gridpack__include_madspin=False))
            # the other tools still are
            with self.assertRaisesRegex(cluster_run.ClusterRunError, 'Pythia8'):
                cluster_run.check_supported(
                    dict(switch, shower='Pythia8'), None, card())
        finally:
            os.chdir(cwd)
            shutil.rmtree(path, ignore_errors=True)


@unittest.skipIf(cluster_run is None, 'madspace not available')
class TestDeployOutputFormat(unittest.TestCase):
    """A merged gridpack that carries MadSpin decays the events of each
    generation job, and MadSpin reads LHE: the jobs write LHE whatever
    output_format the card asks for, rather than all failing."""

    def deployed_format(self, madspin):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        run = cluster_run.ClusterRun(types.SimpleNamespace(
            run_card=card(output__output_format='lhe_npy')), {})
        run.cluster_path = tmp.name
        run.cluster_type = 'local_parallel'
        run.state = {'deploy_jobs': [{'index': 0, 'seed': 7, 'events': 10}]}
        gridpack = os.path.join(tmp.name, 'gridpack')
        os.makedirs(os.path.join(gridpack, 'bin'))
        if madspin:
            os.makedirs(os.path.join(gridpack, 'madspin', 'ms_dir'))
        submitted = []

        def run_jobs(pass_, jobs):
            for job_dir, arguments, _, _ in jobs:
                submitted.append(arguments)
                open(os.path.join(job_dir, 'done'), 'w').close()

        with mock.patch.object(run, 'thread_count', return_value=1), \
                mock.patch.object(run, 'cancel_earlier_jobs'), \
                mock.patch.object(run, 'run_jobs', side_effect=run_jobs):
            run.deploy(gridpack)
        arguments = submitted[0]
        return arguments[arguments.index('--output_format') + 1]

    def test_the_card_format_without_madspin(self):
        self.assertEqual(self.deployed_format(False), 'lhe_npy')

    def test_lhe_with_madspin(self):
        self.assertEqual(self.deployed_format(True), 'lhe')

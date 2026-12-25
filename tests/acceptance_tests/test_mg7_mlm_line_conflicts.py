"""The MLM clustering of a sample whose diagrams join the same legs by a gluon
and by an electroweak boson (p p > j j QED<=2): the history over all diagrams,
which the default history ("madevent") keeps whenever it calls as many
merging jets as the picked diagram, cannot tell those lines apart, so the
affected subprocesses are warned about and clustered along one diagram per
event, exactly as clustering_history = diagram does
(MadgraphSubprocess.check_mlm_line_conflicts).

Run with test_manager.py test_mg7_mlm_line_conflicts -pA -t0. Requires
source-built MadSpace; uses the run card's default PDF.
"""

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import madgraph.interface.master_interface as MGCmd
from madgraph import MG5DIR
from madgraph.various.banner import RunCardMG7

_EVENTS = 200
_FALLBACK = 'clustered along one diagram per event instead'


class MG7MLMLineConflictTest(unittest.TestCase):
    def missing_dependency(self, reason):
        if os.environ.get('MG7_MLM_REQUIRE_DEPS') == '1':
            self.fail(reason)
        self.skipTest(reason)

    def setUp(self):
        from madgraph.mg7 import bootstrap
        if not bootstrap.madspace_is_installed():
            self.missing_dependency('source-built madspace unavailable')
        self.path = Path(tempfile.mkdtemp(prefix='mg7_mlm_conflicts_'))
        if not os.environ.get('MG7_MLM_KEEP_OUTPUT'):
            self.addCleanup(shutil.rmtree, str(self.path))

    def launch(self, run_dir, name, history=None):
        """Run the sample with the card's clustering_history left alone
        (history None) or set; returns (info.json, launch log)."""
        settings = {
            'run.seed': 445, 'run.cpu_mode': 'scalar', 'run.madspace_cpu_mode': 'scalar',
            'run.precision': 'all64', 'run.cpu_thread_pool_size': 1,
            'run.combine_thread_pool_size': 1, 'output.output_format': 'compact_npy',
            'output.run_name': name,
            'histograms.weighted_histograms': False,
            'histograms.postprocessing_histograms': False,
            'histograms.make_plots': False,
            'scale.dynamical_scale_choice': 'mlm', 'merging.xqcut': 30.,
            'generation.events': _EVENTS, 'generation.cpu_batch_size': 256,
            'generation.survey_min_iters': 1, 'generation.survey_max_iters': 1,
            'vegas.start_batch_size': 256, 'vegas.max_batch_size': 256,
            'madnis.enable': False, 'systematics.enable': False,
        }
        if history is not None:
            settings['beam.clustering_history'] = history
        card_path = run_dir / 'Cards/run_card.toml'
        card = RunCardMG7(str(card_path))
        for key, value in settings.items():
            card.set(key, value, user=True)
        card.write(str(card_path))
        log = run_dir / ('launch_%s.log' % name)
        env = dict(os.environ)
        env['PYTHONPATH'] = MG5DIR + os.pathsep + env.get('PYTHONPATH', '')
        command = [sys.executable, '-c',
                   'from madgraph.mg7.launch import main; main()', '-f']
        with log.open('w') as stream:
            result = subprocess.run(command, cwd=run_dir, env=env, stdout=stream,
                                    stderr=subprocess.STDOUT, timeout=900)
        text = log.read_text(errors='replace')
        self.assertEqual(result.returncode, 0, text[-6000:])
        infos = sorted((run_dir / 'Events').glob(name + '_*/info.json'))
        self.assertTrue(infos, text[-6000:])
        info = json.loads(infos[-1].read_text())
        self.assertEqual(info['status'], 'done', text[-6000:])
        return info, text

    def test_the_fallback_is_the_diagram_history(self):
        run_dir = self.path / 'jj'
        mg = MGCmd.MasterCmd()
        mg.no_notification()
        mg.exec_cmd('set automatic_html_opening False --no_save')
        mg.exec_cmd('generate p p > j j QED<=2')
        mg.exec_cmd('output mg7 %s -f' % run_dir)

        default, default_log = self.launch(run_dir, 'default')
        self.assertIn(_FALLBACK, default_log)
        self.assertIn('g/', default_log)
        diagram, diagram_log = self.launch(run_dir, 'diagram', 'diagram')
        self.assertNotIn('MLM clustering of', diagram_log)
        # the card's default value, written in the card: kept, with the warning
        kept, kept_log = self.launch(run_dir, 'madevent', 'madevent')
        self.assertNotIn(_FALLBACK, kept_log)
        self.assertIn('Kept as the run card asks', kept_log)

        # Per subprocess, the same seed and the same clustering give the very
        # same numbers: the four-quark subprocesses, which have a W, Z or
        # photon next to the gluon, are clustered as under "diagram", the
        # others (no electroweak diagram at QED<=2) as under the default
        # "madevent".
        with (run_dir / 'SubProcesses/subprocesses.json').open() as stream:
            metadata = json.load(stream)
        conflicting = {index for index, meta in enumerate(metadata)
                       if 21 not in meta['incoming'] + meta['outgoing']}
        self.assertTrue(0 < len(conflicting) < len(metadata))

        def per_subprocess(info):
            sums = {}
            for channel in info['channels']:
                index = channel['subprocess']
                sums[index] = sums.get(index, 0.) + channel['mean']
            return sums

        default, diagram, kept = (per_subprocess(info)
                                  for info in (default, diagram, kept))
        self.assertEqual(set(default), set(range(len(metadata))))
        for index in default:
            reference = diagram if index in conflicting else kept
            self.assertEqual(default[index], reference[index], index)
        self.assertTrue(any(default[i] != kept[i] for i in conflicting))

if __name__ == '__main__':
    unittest.main()

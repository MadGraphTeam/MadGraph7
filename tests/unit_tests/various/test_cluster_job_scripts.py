"""The job scripts unpack MadLoop5_resources.tar.gz, the archive that a job
gets in cluster mode or with a cluster_temp_path, before they start the
integrator."""
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[3]
AJOB = ROOT / 'Template/NLO/SubProcesses/ajob_template'
DMTCP = ROOT / 'Template/Common/bin/internal/dmtcp_condor_driver.sh'

# What the P directory of an output with a virtual holds when a run starts
RESOURCES = {'fortran': ('HelConfigs.dat', 'ColorNumFactors.dat', 'MadLoopParams.dat'),
             'mg7': ('MadLoopParams.dat',)}

INTEGRATOR = """#!/usr/bin/env bash
cat ../MadLoop5_resources/MadLoopParams.dat > ran.txt
"""
# Stand-ins for the programs that the scripts call
TOOLS = {'sleep': '', 'dmtcp_coordinator': '', 'dmtcp_command': '',
         'dmtcp_launch': 'shift; "$@"', 'script': 'shift; eval "$1"'}


@unittest.skipUnless(shutil.which('bash'), 'requires bash')
class TestClusterJobScripts(unittest.TestCase):

    def setUp(self):
        directory = tempfile.TemporaryDirectory(prefix='mg7-job-scripts-')
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name)
        self.pdir = self.path / 'P0_gg_ttx'
        (self.pdir / 'GF1').mkdir(parents=True)
        (self.pdir / 'GF1/input_app.txt').write_text('')
        self.write_program(self.pdir / 'madevent_mintMC', INTEGRATOR)
        (self.path / 'tools').mkdir()
        for name, body in TOOLS.items():
            self.write_program(self.path / 'tools' / name, '#!/usr/bin/env bash\n%s\n' % body)
        # As write_ajob.f: the channels replace the tag
        header, body = AJOB.read_text().split('TAGTAGTAGTAGTAGTAGTAG')
        self.write_program(self.pdir / 'ajob1', header + body)

    @staticmethod
    def write_program(path, text):
        path.write_text(text)
        path.chmod(0o755)

    def pack(self, exporter):
        """The archive as getIO_ajob makes it: the job has only the archive"""
        with tempfile.TemporaryDirectory(dir=self.path) as work:
            resources = Path(work) / 'MadLoop5_resources'
            resources.mkdir()
            for name in RESOURCES[exporter]:
                (resources / name).write_text(name)
            with tarfile.open(self.pdir / 'MadLoop5_resources.tar.gz', 'w:gz',
                              dereference=True) as archive:
                archive.add(resources, arcname='MadLoop5_resources')

    def run_script(self, *command):
        env = dict(os.environ, PATH='%s%s%s' % (self.path / 'tools', os.pathsep, os.environ['PATH']),
                   DMTCP_PATH=str(self.path / 'dmtcp'), CONDOR_ID='1')
        env.pop('SHARED_DIR', None)
        return subprocess.run([str(word) for word in command], cwd=self.pdir, env=env,
                              capture_output=True, text=True)

    def test_the_integrator_starts_for_both_exporters(self):
        for exporter in RESOURCES:
            with self.subTest(exporter=exporter):
                shutil.rmtree(self.pdir / 'MadLoop5_resources', ignore_errors=True)
                for name in ('ran.txt', 'log_MINT0.txt'):
                    (self.pdir / 'GF1' / name).unlink(missing_ok=True)
                self.pack(exporter)
                result = self.run_script('./ajob1', '1', 'F', '0', '0')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                self.assertTrue((self.pdir / 'GF1/log_MINT0.txt').exists(), 'the integrator did not run')
                self.assertEqual((self.pdir / 'GF1/ran.txt').read_text(), 'MadLoopParams.dat')

    def test_a_broken_archive_is_an_error(self):
        """With a message and an exit status, not a job that ends well"""
        (self.pdir / 'MadLoop5_resources.tar.gz').write_text('not an archive')
        result = self.run_script('./ajob1', '1', 'F', '0', '0')
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Cannot untar', result.stderr)
        self.assertIn('Cannot untar', (self.pdir / 'log.txt').read_text())
        self.assertFalse((self.pdir / 'GF1/ran.txt').exists())

    def test_the_checkpointing_driver_starts_the_job_for_both_exporters(self):
        self.write_program(self.path / 'job', '#!/usr/bin/env bash\ntouch %s\n' % (self.path / 'started'))
        for exporter in RESOURCES:
            with self.subTest(exporter=exporter):
                shutil.rmtree(self.pdir / 'MadLoop5_resources', ignore_errors=True)
                (self.path / 'started').unlink(missing_ok=True)
                self.pack(exporter)
                result = self.run_script('bash', DMTCP, self.path / 'job')
                self.assertTrue((self.path / 'started').exists(), result.stdout + result.stderr)


if __name__ == '__main__':
    unittest.main()

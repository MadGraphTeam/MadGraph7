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
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""NLO jobs of an --me_exporter=mg7 output in a directory of their own on the
node (Cluster.submit2 with cluster_temp_path, Condor): the files that go with
them, and what a job makes of them. Such an output has no Fortran matrix
elements: the libraries of the reals, of the Born and of the virtual go to the
node, with the card that the Fortran was compiled with."""

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import madgraph.interface.amcatnlo_run_interface as run_interface
import madgraph.various.banner as banner
import madgraph.various.cluster as cluster
from madgraph import MG5DIR
from madmatrix import output as madmatrix_output

pjoin = os.path.join
AJOB_TEMPLATE = pjoin(MG5DIR, 'Template', 'NLO', 'SubProcesses', 'ajob_template')

# A MadMatrix library of the fixture. It prints itself, its common library and
# the card that it reads.
LIBRARY = r'''#include "umami.h"
#include <cstdio>
#include <dlfcn.h>
#include <fstream>
#include <iostream>
#include <string>
extern "C" {
const char* common_path();
UmamiStatus umami_get_meta(UmamiMetaKey key, void* value) {
  switch(key) {
    case UMAMI_META_ABI_MAJOR_VERSION: *static_cast<int*>(value)=UMAMI_MAJOR_VERSION; break;
    case UMAMI_META_ABI_MINOR_VERSION: *static_cast<int*>(value)=UMAMI_MINOR_VERSION; break;
    case UMAMI_META_PROCESS_FINGERPRINT: *static_cast<const char**>(value)="fixture"; break;
    case UMAMI_META_COUPLING_NAMES: *static_cast<const char**>(value)="QCD,QED"; break;
    case UMAMI_META_SQUARED_ORDER_POWERS:
      static_cast<int*>(value)[0]=4; static_cast<int*>(value)[1]=2; break;
    case UMAMI_META_PARTICLE_COUNT: *static_cast<int*>(value)=4; break;
    case UMAMI_META_SQUARED_ORDER_COUNT: *static_cast<int*>(value)=1; break;
    default: return UMAMI_ERROR_UNSUPPORTED_META;
  }
  return UMAMI_SUCCESS;
}
UmamiStatus umami_initialize(UmamiHandle* handle, const char* card) {
  std::ifstream stream(card);
  std::string content;
  if (!std::getline(stream, content)) return UMAMI_ERROR;
  Dl_info info{};
  dladdr(reinterpret_cast<const void*>(&umami_initialize), &info);
  std::cout << "LIBRARY " << info.dli_fname << "\nCOMMON " << common_path()
            << "\nCARD " << card << "\nCONTENT " << content << std::endl;
  *handle=reinterpret_cast<void*>(1); return UMAMI_SUCCESS;
}
UmamiStatus umami_get_parameter(UmamiHandle, const char*, double*, double*) {
  return UMAMI_ERROR_UNKNOWN_PARAMETER;
}
UmamiStatus umami_free(UmamiHandle) { return UMAMI_SUCCESS; }
UmamiStatus umami_matrix_element(UmamiHandle, size_t, size_t, size_t, size_t,
  const UmamiInputKey*, const void* const*, size_t, const UmamiOutputKey*,
  void* const*) { return UMAMI_SUCCESS; }
}
'''

COMMON = r'''#include <dlfcn.h>
extern "C" const char* common_path() {
  static Dl_info info{};
  dladdr(reinterpret_cast<const void*>(&common_path), &info);
  return info.dli_fname;
}
'''

# In place of madevent_mint*: it starts the bridge as nlo_real_offload.f90 does
EXECUTABLE = r'''#include "nlo_real_bridge.h"
#include <cstdlib>
#include <iostream>
int main() {
  const char* card = std::getenv("MG7_NLO_REAL_PARAM_CARD");
  const char* directory = std::getenv("MG7_NLO_REAL_LIBRARY_DIR");
  void* context = nullptr;
  if (mg7_nlo_real_initialize(&context, card && *card ? card : "auto",
                              directory && *directory ? directory : "auto", "scalar"))
    std::cout << "FALLBACK " << mg7_nlo_real_last_error(nullptr) << std::endl;
}
'''


class LocalNode(cluster.Cluster):
    """Cluster.submit2 as the schedulers use it, run at once on this machine"""
    name = 'local node'
    job_id = 'TEST_JOB_ID'

    def submit(self, prog, argument=[], cwd=None, stdout=None, stderr=None,
               log=None, required_output=[], nb_submit=0):
        # submit2 does not wait for the chmod of its script
        self.result = subprocess.run(
            ['bash', prog] + argument, cwd=cwd, capture_output=True, text=True,
            env=dict(os.environ, TEST_JOB_ID='1'))
        return 1


class JobDirectoryFixture(unittest.TestCase):
    """An NLO output with one P directory, without its executables"""

    backends = ('scalar', 'simd_128')

    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        # the real path: the loader reports its libraries with it
        self.root = Path(os.path.realpath(temp.name))
        self.me_dir = self.root / 'output'
        self.lib = self.me_dir / 'lib'
        self.p_dir = self.me_dir / 'SubProcesses' / 'P0_fixture'
        for path in (self.lib, self.p_dir, self.me_dir / 'Cards',
                     self.me_dir / 'Source' / 'BornSupport'):
            path.mkdir(parents=True)
        (self.me_dir / 'Cards' / 'param_card.dat').write_text('not the card compiled\n')
        self.card = self.me_dir / 'Source' / 'param_card_compiled.dat'
        self.card.write_text('card of the output\n')
        (self.me_dir / 'SubProcesses' / 'randinit').write_text('r=1\n')
        for name in ('symfact.dat', 'iproc.dat', 'initial_states_map.dat',
                     'configs_and_props_info.dat', 'leshouche_info.dat',
                     'FKS_params.dat', 'madevent_mintMC', 'madevent_mintFO'):
            (self.p_dir / name).write_text('')
        for name in ('GF1.0', 'all_G1'):
            (self.p_dir / name).mkdir()
            (self.p_dir / name / 'input_app.txt').write_text('')
        environment = {name: value for name, value in os.environ.items()
                       if not name.startswith('MG7_NLO_REAL_')}
        patch = mock.patch.dict(os.environ, environment, clear=True)
        patch.start()
        self.addCleanup(patch.stop)
        self.cmd = run_interface.aMCatNLOCmd.__new__(run_interface.aMCatNLOCmd)
        self.cmd.stop_for_runweb = True
        self.cmd.me_dir = str(self.me_dir)
        self.cmd.cluster_mode = 1
        self.cmd.options = {'run_mode': 1, 'cluster_temp_path': None}
        self.cmd.run_card = banner.RunCardNLO()
        self.cmd.get_pdf_input_filename = lambda: ''
        self.cmd.cluster = LocalNode(cluster_temp_path=None)

    def make_mg7(self, backend='scalar', processes=('PMM_B1_R1', 'PMM_B1_R2'),
                 born=(), virtual=()):
        """The files that an mg7 output adds, empty; processes, born and virtual
        are the libraries of P0_fixture"""
        self.write_lists(processes, born, virtual)
        (self.p_dir / 'libnlo_real_bridge.so').write_text('')
        self.select_backend(backend)
        (self.p_dir / 'nlo_real_manifest.json').write_text(json.dumps({
            'library_model': 'sm', 'real_matrix_elements': [
                {'library_process_id': process} for process in processes]}))
        # the last one belongs to another P directory
        for name in ('common_sm', 'sm_PMM_B1_R1', 'sm_PMM_B1_R2',
                     'sm_PMM_B1_R11', 'sm_PMM_B2_R1'):
            for library in self.backends:
                (self.lib / ('libmadmatrix_%s_%s_d.so' % (name, library))).write_text('')

    def write_lists(self, processes, born=(), virtual=()):
        (self.p_dir / 'nlo_real.mk').write_text(
            'NLO_REAL_DIRS := %s\nNLO_BORN_DIRS := %s\nNLO_VIRTUAL_DIRS := %s\n' % (
                ' '.join([*processes, *born, *virtual]), ' '.join(born), ' '.join(virtual)))

    def select_backend(self, backend):
        (self.p_dir / 'nlo_real_backend.inc').write_text(
            'character(len=*), parameter :: default_backend = "%s"\n' % backend)

    # The jobs, as run_all_jobs asks for them: (arguments, channel directory)
    jobs = {'MC@NLO': (['1.0', 'F', '0', '0'], 'GF1.0'),
            'fixed order': (['1', 'all', '0', '0'], 'all_G1')}

    def job_files(self, mode='MC@NLO'):
        files = self.cmd.getIO_ajob('ajob1', str(self.p_dir),
                                    list(self.jobs[mode][0]))[0]
        self.assertEqual(len(files), len(set(files)))
        return files

    def mg7_files(self, *args):
        """The files which only an mg7 output has, and the card"""
        return sorted(os.path.relpath(path, self.me_dir) for path in self.job_files(*args)
                      if re.search('madmatrix|nlo_real|card', os.path.basename(path)))


class TestJobFiles(JobDirectoryFixture):
    """The list of files that go to the node"""

    bridge = 'SubProcesses/P0_fixture/libnlo_real_bridge.so'

    def test_fortran_output_takes_nothing_more(self):
        for mode in self.jobs:
            with self.subTest(mode=mode):
                self.assertEqual(self.mg7_files(mode), [])

    def test_only_the_libraries_of_the_p_directory_and_backend(self):
        self.make_mg7()
        for mode in self.jobs:
            with self.subTest(mode=mode):
                self.assertEqual(self.mg7_files(mode), [
                    'Source/param_card_compiled.dat', self.bridge,
                    'lib/libmadmatrix_common_sm_scalar_d.so',
                    'lib/libmadmatrix_sm_PMM_B1_R1_scalar_d.so',
                    'lib/libmadmatrix_sm_PMM_B1_R2_scalar_d.so'])

    def test_backend_is_the_compiled_one(self):
        """With --nocompile the run card can ask for another backend"""
        self.make_mg7('simd_128', processes=['PMM_B1_R1'])
        self.cmd.run_card['nlo_real_backend'] = 'scalar'
        self.assertEqual(self.mg7_files(), [
            'Source/param_card_compiled.dat', self.bridge,
            'lib/libmadmatrix_common_sm_simd_128_d.so',
            'lib/libmadmatrix_sm_PMM_B1_R1_simd_128_d.so'])

    def test_born_and_virtual_libraries(self):
        """With their derivatives, their rescue and what the virtuals share.
        They run on the CPU when the reals run on a GPU."""
        self.make_mg7('cuda', processes=['PMM_B1_R1'], born=['PMM_B1_B', 'PMM_B1_C1'],
                      virtual=['PMM_B1_V'])
        (self.me_dir / 'Source' / 'BornSupport' / 'mc_born_madmatrix_build.inc').write_text(
            "  character(len=*), parameter :: mmb_default_backend = 'simd_128'\n")
        names = ['libmadmatrix_%s_d.so' % name for name in (
            'common_sm_cuda', 'sm_PMM_B1_R1_cuda')]
        names += ['libmadmatrix_%s.so' % name for name in (
            'common_sm_simd_128_d', 'common_sm_simd_128_d_dual',
            'sm_PMM_B1_B_simd_128_d', 'sm_PMM_B1_B_simd_128_d_dual', 'sm_PMM_B1_C1_simd_128_d',
            'sm_PMM_B1_V_simd_128_d', 'sm_PMM_B1_V_simd_128_d_rescue',
            'sm_PMM_V_simd_128_d', 'sm_PMM_V_simd_128_d_rescue')]
        others = ['libmadmatrix_sm_%s_d.so' % name for name in (
            'PMM_B2_B_simd_128', 'PMM_B1_B_scalar', 'PMM_B2_V_simd_128')]
        for name in names + others:
            (self.lib / name).write_text('')
        expected = sorted(['Source/param_card_compiled.dat', self.bridge] +
                          ['lib/' + name for name in names])
        for mode in self.jobs:
            with self.subTest(mode=mode):
                self.assertEqual(self.mg7_files(mode), expected)
        # without real emission: no bridge, and no manifest of the reals
        (self.p_dir / 'nlo_real_manifest.json').rename(self.p_dir / 'nlo_born_manifest.json')
        (self.p_dir / 'libnlo_real_bridge.so').unlink()
        self.write_lists([], ['PMM_B1_B', 'PMM_B1_C1'], ['PMM_B1_V'])
        self.assertEqual(self.mg7_files(), [
            path for path in expected if 'cuda' not in path and path != self.bridge])

    def test_missing_file_stops_a_job_with_its_own_directory(self):
        """It has nothing to replace them"""
        self.make_mg7()
        node = LocalNode(cluster_temp_path='/node')
        condor = cluster.CondorCluster(cluster_temp_path=None)
        shared = [LocalNode(cluster_temp_path=None), cluster.CondorCluster(
            cluster_temp_path=None, enforce_shared_disk=True)]
        for path in (self.lib / 'libmadmatrix_sm_PMM_B1_R2_scalar_d.so',
                     self.lib / 'libmadmatrix_common_sm_scalar_d.so', self.card):
            hidden = path.with_name('hidden')
            path.rename(hidden)
            for self.cmd.cluster in (node, condor):
                with self.subTest(path=path.name, cluster=self.cmd.cluster.name):
                    self.assertRaisesRegex(run_interface.aMCatNLOError,
                                           'are missing', self.job_files)
            for self.cmd.cluster in shared:
                self.job_files()
            hidden.rename(path)
        for self.cmd.cluster in (node, condor):
            self.job_files()

    def test_two_cards_with_the_same_name(self):
        """GoSam takes the card of the output: another card of that name
        would replace it on the node"""
        self.make_mg7()
        (self.me_dir / 'OLP_virtuals').mkdir()
        (self.me_dir / 'OLP_virtuals' / 'gosam.rc').write_text('')
        self.cmd.cluster = LocalNode(cluster_temp_path='/node')
        self.job_files()
        other = self.root / 'param_card.dat'
        card = self.me_dir / 'Cards' / 'param_card.dat'
        with mock.patch.dict(os.environ, {'MG7_NLO_REAL_PARAM_CARD': str(other)}):
            shutil.copy(card, other)
            self.job_files()
            other.write_text('card of the user\n')
            self.assertRaisesRegex(run_interface.aMCatNLOError, 'same name',
                                   self.job_files)
            self.cmd.cluster = LocalNode(cluster_temp_path=None)
            self.job_files()

    def test_library_tag(self):
        self.make_mg7(processes=['PMM_B1_R1'])
        for path in self.lib.glob('libmadmatrix_*'):
            path.rename(self.lib / path.name.replace(
                'libmadmatrix_common', 'libmadmatrix_common_tag').replace(
                    'libmadmatrix_sm', 'libmadmatrix_tag_sm'))
        self.assertEqual(self.mg7_files(), [
            'Source/param_card_compiled.dat', self.bridge,
            'lib/libmadmatrix_common_tag_sm_scalar_d.so',
            'lib/libmadmatrix_tag_sm_PMM_B1_R1_scalar_d.so'])

    def test_locations_of_the_user(self):
        """The two variables say what to take; relative to the channel"""
        self.make_mg7(processes=['PMM_B1_R1'])
        custom = self.me_dir / 'custom'
        shutil.copytree(self.lib, custom)
        expected = ['custom/libmadmatrix_common_sm_scalar_d.so',
                    'custom/libmadmatrix_sm_PMM_B1_R1_scalar_d.so',
                    'custom/my_card.dat', self.bridge]
        expected.sort()
        for directory in ('../../../custom', str(custom)):
            with self.subTest(directory=directory), mock.patch.dict(os.environ, {
                    'MG7_NLO_REAL_LIBRARY_DIR': directory,
                    'MG7_NLO_REAL_PARAM_CARD': directory + '/my_card.dat'}):
                self.assertEqual(self.mg7_files(), expected)

    def test_reweight_job_takes_the_bridge(self):
        """reweight_xsec_events is linked to it too, but evaluates no real"""
        submitted = {}
        class FakeCluster(object):
            def submit2(self, prog, argument=[], **opts):
                submitted.update(opts)
        self.cmd.cluster = FakeCluster()
        channel = self.p_dir / 'GF1.0'
        (channel / 'reweight_xsec_events.local').write_text('')
        for mg7 in (False, True):
            if mg7:
                self.make_mg7()
            self.cmd.run_exe('reweight_xsec_events.local', ['events.lhe', '1'],
                             'reweight', cwd=str(channel))
            self.assertEqual(
                [os.path.relpath(path, self.me_dir) for path in submitted['input_files']
                 if re.search('madmatrix|nlo_real|card', path)],
                [self.bridge] if mg7 else [])

    def test_ajob_template_lines_fit_write_ajob(self):
        """write_ajob.f copies the template line by line in 120 characters"""
        with open(AJOB_TEMPLATE) as stream:
            for line in stream:
                self.assertLessEqual(len(line.rstrip('\n')), 120, line)


@unittest.skipUnless(shutil.which('g++') and shutil.which('make'),
                     'requires C++ and make')
class TestJobOnNode(JobDirectoryFixture):
    """ajob_template on the node, with the bridge and libraries that print what
    they load"""

    @classmethod
    def setUpClass(cls):
        """Compile once: the P directory of an mg7 output and its lib"""
        temp = tempfile.TemporaryDirectory()
        cls.addClassCleanup(temp.cleanup)
        cls.built = Path(temp.name)
        p_dir = cls.built / 'SubProcesses' / 'P0_fixture'
        lib = cls.built / 'lib'
        for path in (p_dir, lib):
            path.mkdir(parents=True)
        exporter = object.__new__(madmatrix_output.ProcessExporterMadMatrixNLOReal)
        manifest = {'library_model': 'sm', 'nexternal': 4,
                    'split_order_names': ['QCD', 'QED'],
                    'real_matrix_elements': [{
                        'library_process_id': 'PMM_B1_R1',
                        'process_fingerprint': 'fixture',
                        'local_squared_orders': [[4, 2]],
                        'local_flavours': [[1, -1, 21, 21]],
                        'running': None,
                        'backend_capabilities': {'cuda': True}}]}
        exporter._write_bridge_config(manifest, str(p_dir))
        shutil.copy2(pjoin(MG5DIR, 'madgraph', 'iolibs', 'template_files', 'madmatrix',
                           'madmatrix_nlo.mk'), p_dir.parent)
        (p_dir / 'nlo_real_manifest.json').write_text(json.dumps(manifest))
        darwin = os.uname().sysname == 'Darwin'
        origin = '@loader_path' if darwin else '$ORIGIN'

        def run(*command):
            result = subprocess.run(command, cwd=str(p_dir), text=True,
                                    capture_output=True)
            if result.returncode:
                raise AssertionError(result.stdout + result.stderr)

        def library(name, source, *link):
            (p_dir / 'source.cc').write_text(source)
            run('g++', '-std=c++17', '-shared', '-fPIC', '-I.', 'source.cc',
                '-o', str(lib / name), *link,
                *(['-Wl,-install_name,@rpath/' + name] if darwin else []))
        library('libmadmatrix_common_sm_scalar_d.so', COMMON)
        # as madmatrix.mk: the common library is next to the process library
        library('libmadmatrix_sm_PMM_B1_R1_scalar_d.so', LIBRARY,
                '-L' + str(lib), '-lmadmatrix_common_sm_scalar_d',
                '-Wl,-rpath,' + origin)
        run('make', '-f', 'nlo_real.mk', 'bridge', 'CXX=g++')
        # as nlo_real_offload.mk: the bridge is next to the executable
        (p_dir / 'main.cc').write_text(EXECUTABLE)
        run('g++', '-std=c++17', '-I.', 'main.cc', '-o', 'madevent_mintMC',
            '-L.', '-lnlo_real_bridge', '-Wl,-rpath,' + origin)

    def setUp(self):
        super().setUp()
        shutil.copytree(self.built / 'lib', self.lib, dirs_exist_ok=True)
        source = self.built / 'SubProcesses' / 'P0_fixture'
        for name in ('libnlo_real_bridge.so', 'nlo_real_manifest.json', 'nlo_real.mk'):
            shutil.copy2(source / name, self.p_dir)
        for name in ('madevent_mintMC', 'madevent_mintFO'):
            shutil.copy2(source / 'madevent_mintMC', self.p_dir / name)
        self.select_backend('scalar')
        # as export_fks.py: this link is in every P directory
        (self.p_dir / 'param_card.dat').symlink_to('../../Cards/param_card.dat')
        # as write_ajob.f
        with open(AJOB_TEMPLATE) as stream:
            text = re.sub(r'^TAGTAG.*$', 'for i in $channel ; do', stream.read(),
                          flags=re.M)
        (self.p_dir / 'ajob1').write_text(text)
        (self.p_dir / 'ajob1').chmod(0o755)

    def check_log(self, log, directory, common=None, card=None, content=None):
        """The job evaluates the library of directory. On Linux the loader
        reports a relative path as such: it is relative to the channel"""
        self.assertEqual(log.get('FALLBACK'), None)
        self.assertEqual(
            [os.path.realpath(self.p_dir / 'GF1.0' / log[key])
             for key in ('LIBRARY', 'COMMON', 'CARD')],
            [str(directory / 'libmadmatrix_sm_PMM_B1_R1_scalar_d.so'),
             str(directory / 'libmadmatrix_common_sm_scalar_d.so'),
             str(card or directory / 'param_card_compiled.dat')])
        self.assertEqual(log['CONTENT'], content or 'card of the output')

    @staticmethod
    def read_log(path):
        return dict(line.split(' ', 1) for line in Path(path).read_text().splitlines()
                    if line.split(' ')[0].isupper())

    def submit(self, mode):
        """Run the job of mode with cluster_temp_path; its log"""
        node = self.root / 'node'
        node.mkdir(exist_ok=True)
        self.cmd.cluster = LocalNode(cluster_temp_path=str(node))
        arguments, channel = self.jobs[mode]
        self.cmd.run_exe('ajob1', list(arguments), 'run', cwd=str(self.p_dir))
        # nothing stays on the node
        self.assertEqual(os.listdir(node), [])
        path = self.p_dir / channel / 'log_MINT0.txt'
        self.assertTrue(path.exists(), self.cmd.cluster.result)
        log = self.read_log(path)
        self.assertNotEqual(log, {}, path.read_text())
        return log

    def test_job_with_cluster_temp_path(self):
        for mode in self.jobs:
            with self.subTest(mode=mode):
                self.check_log(self.submit(mode), self.root / 'node' / 'run1')

    def test_locations_of_the_user(self):
        """Files of the user, relative to the channel or not, are used from
        the node"""
        custom = self.root / 'custom'
        self.lib.rename(custom)
        self.lib.mkdir()
        (custom / 'my_card.dat').write_text('card of the user\n')
        node = self.root / 'node' / 'run1'
        for directory in ('../../../../custom', str(custom)):
            with self.subTest(directory=directory), mock.patch.dict(os.environ, {
                    'MG7_NLO_REAL_LIBRARY_DIR': directory,
                    'MG7_NLO_REAL_PARAM_CARD': directory + '/my_card.dat'}):
                self.check_log(self.submit('MC@NLO'), node,
                               card=node / 'my_card.dat', content='card of the user')

    def test_job_with_shared_disk(self):
        """Without cluster_temp_path nothing is copied: the job uses the files
        of the output, or those of the user"""
        self.cmd.cluster = LocalNode(cluster_temp_path=None)
        arguments, channel = self.jobs['MC@NLO']
        self.cmd.run_exe('ajob1', list(arguments), 'run', cwd=str(self.p_dir))
        log = self.read_log(self.p_dir / channel / 'log_MINT0.txt')
        self.check_log(log, self.lib, card=self.card)
        self.lib.rename(self.me_dir / 'custom')
        with mock.patch.dict(os.environ,
                             {'MG7_NLO_REAL_LIBRARY_DIR': '../../../custom'}):
            self.cmd.run_exe('ajob1', list(arguments), 'run', cwd=str(self.p_dir))
        log = self.read_log(self.p_dir / channel / 'log_MINT0.txt')
        self.check_log(log, self.me_dir / 'custom', card=self.card)
        # the libraries next to ajob1, as on a node: the locations of the user
        # are still the ones used
        user_card = self.root / 'param_card.dat'
        user_card.write_text('card of the user\n')
        for path in (self.me_dir / 'custom').iterdir():
            shutil.copy2(path, self.p_dir)
        for directory, expected in (('..', self.p_dir),
                                    ('../../../custom', self.me_dir / 'custom')):
            with self.subTest(directory=directory), mock.patch.dict(os.environ, {
                    'MG7_NLO_REAL_LIBRARY_DIR': directory,
                    'MG7_NLO_REAL_PARAM_CARD': str(user_card)}):
                self.cmd.run_exe('ajob1', list(arguments), 'run', cwd=str(self.p_dir))
                log = self.read_log(self.p_dir / channel / 'log_MINT0.txt')
                self.check_log(log, expected, card=user_card, content='card of the user')

    def test_file_lost_on_the_way_to_the_node(self):
        """The job stops"""
        get_files = self.cmd.getIO_ajob
        for lost in ('libmadmatrix_common', 'libmadmatrix_sm', 'param_card'):
            def without(*args):
                files, *others = get_files(*args)
                return [path for path in files if lost not in path], *others
            with self.subTest(lost=lost), \
                    mock.patch.object(self.cmd, 'getIO_ajob', without):
                node = self.root / 'node'
                node.mkdir(exist_ok=True)
                self.cmd.cluster = LocalNode(cluster_temp_path=str(node))
                self.cmd.run_exe('ajob1', list(self.jobs['MC@NLO'][0]), 'run',
                                 cwd=str(self.p_dir))
                self.assertIn('were not copied', self.cmd.cluster.result.stderr)
                self.assertFalse((self.p_dir / 'GF1.0' / 'log_MINT0.txt').exists())
                self.assertIn('were not copied',
                              (self.p_dir / 'GF1.0' / 'log.txt').read_text())

    def test_condor_job(self):
        """Condor transfers the files in every run, without cluster_temp_path.
        The submit file is not given to Condor: its list of files is copied
        here, with the original output out of reach."""
        submitted = []
        class CondorSubmit(object):
            def __init__(self, *args, **opts):
                pass
            def communicate(self, text):
                submitted.append(text.decode())
                return b'1 job(s) submitted to cluster 12.', b''
        self.cmd.cluster = cluster.CondorCluster(cluster_temp_path=None)
        for number, mode in enumerate(self.jobs):
            with self.subTest(mode=mode):
                arguments, channel = self.jobs[mode]
                # a failed submission is tried again, without a pause here
                with mock.patch.object(cluster.subprocess, 'Popen', CondorSubmit), \
                        mock.patch.object(cluster.misc.time, 'sleep'):
                    self.cmd.run_exe('ajob1', list(arguments), 'run', cwd=str(self.p_dir))
                text = submitted[-1]
                self.assertIn('getenv=True', text)
                names = re.search(r'transfer_input_files = (.*)', text).group(1).split(',')
                node = self.root / ('condor%d' % number)
                node.mkdir()
                for name in names + [str(self.p_dir / 'ajob1')]:
                    if os.path.isdir(name):
                        shutil.copytree(name, node / os.path.basename(name))
                    else:
                        shutil.copy2(name, node)
                hidden = self.root / 'hidden'
                self.me_dir.rename(hidden)
                try:
                    subprocess.run(['bash', './ajob1'] + arguments, cwd=str(node),
                                   check=True, capture_output=True)
                finally:
                    hidden.rename(self.me_dir)
                self.check_log(self.read_log(node / channel / 'log_MINT0.txt'), node)


if __name__ == '__main__':
    unittest.main()

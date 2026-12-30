################################################################################
#
# Copyright (c) 2009 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this
# distribution.
#
################################################################################
"""How an NLO output is compiled (dev/notes/nlo_madmatrix_compile_time.md):
SubProcesses/build.mk spreads one pool of jobs over the libraries of Source, the
P* directories and, with --me_exporter=mg7, the MadMatrix libraries
(madmatrix_nlo.mk), each of them once.

The makefiles are those of an output. The directories that they build are
stand-ins, which log each make.
"""

import json
import os
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from madgraph import MG5DIR
from madgraph.interface import amcatnlo_run_interface as run_interface
from madmatrix import output as madmatrix_output

pjoin = os.path.join
TEMPLATE = pjoin(MG5DIR, 'Template', 'NLO', 'SubProcesses')

# A MadMatrix directory: what is made there, for which options. A library takes
# some time, so that what does not wait for it comes before it in the log.
LIBRARY = '''.PHONY: library commonlib unrecycled_objects cleanall
library commonlib unrecycled_objects cleanall:
\t@case $@ in commonlib|unrecycled_objects) sleep 0.1;; esac
\t@echo "$@ $(notdir $(CURDIR)) $(BACKEND) $(FPTYPE)$(if $(DUAL), dual)$(if $(MADMATRIX_COMMONLIB_EXTERNAL),, own)" >> ../make.log
'''
# A P* directory and Source
PROGRAMS = '''.PHONY: test_soft_col_limits check_poles gensym madevent_mintFO wrong
test_soft_col_limits check_poles gensym madevent_mintFO:
\t@echo "$@ $(notdir $(CURDIR))$(if $(NLO_LIBRARIES_EXTERNAL),, own)" >> ../make.log
wrong:
\t@echo "a Fortran error" >&2; exit 1
'''
SOURCE = '''all:
\t@sleep 0.3; echo "source" >> ../SubProcesses/make.log
'''


def real(process_id, cuda=True):
    return {'library_process_id': process_id,
            'process_fingerprint': 'fixture',
            'local_squared_orders': [[4, 2]],
            'local_flavours': [[1, -1, 21, 21]],
            'running': None,
            'backend_capabilities': {'cuda': cuda}}


class BuildRules(unittest.TestCase):
    """An output with a P* directory for each of directories: the libraries it
    lists, (reals, those a GPU evaluates, Borns, virtuals, Borns with EW Sudakov
    amplitudes)"""

    def setUp(self):
        self.root = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, self.root)
        self.subprocesses = pjoin(self.root, 'SubProcesses')
        os.makedirs(pjoin(self.root, 'Source'))
        os.makedirs(self.subprocesses)
        self.write('Source/make_opts', 'NLO_REAL_RUNTIME_BACKEND ?= avx2\n')
        self.write('Source/makefile', SOURCE)
        shutil.copy(pjoin(TEMPLATE, 'build.mk'), self.subprocesses)
        shutil.copy(pjoin(madmatrix_output.ProcessExporterMadMatrixNLOReal.madmatrix_templates,
                          'madmatrix_nlo.mk'), self.subprocesses)
        self.exporter = object.__new__(madmatrix_output.ProcessExporterMadMatrixNLOReal)
        self.exporter.dir_path = self.root

    def write(self, name, text):
        with open(pjoin(self.root, name), 'w') as stream:
            stream.write(text)

    def write_output(self, directories):
        for name, (reals, gpu, borns, virtuals, sudakovs) in directories.items():
            path = self.write_programs(name)
            manifest = {'library_model': 'fixture', 'nexternal': 4,
                        'split_order_names': ['QCD', 'QED'],
                        'real_matrix_elements': [real(real_, real_ in gpu) for real_ in reals]}
            self.exporter._write_real_manifest(manifest, path)
            self.exporter._write_bridge_config(manifest, path, borns, sudakovs, virtuals)
            self.exporter._write_nlo_build_fragment(manifest, path)
            for library in reals + borns + virtuals + ['PMM_V'] * bool(virtuals):
                os.makedirs(pjoin(self.subprocesses, library), exist_ok=True)
                self.write('SubProcesses/%s/makefile' % library, LIBRARY)
        self.exporter._write_library_lists()

    def write_programs(self, name, virtual=True, lo_only=False):
        path = pjoin(self.subprocesses, name)
        os.makedirs(path)
        self.write('SubProcesses/%s/makefile' % name, PROGRAMS)
        self.write('SubProcesses/%s/nexternal.inc' % name, '')
        if virtual:
            os.makedirs(pjoin(path, 'MadLoop5_resources'))
        if lo_only:
            self.write('SubProcesses/%s/parton_lum_0.f' % name, '')
        return path

    def make(self, *arguments, **options):
        """The log of make, which must succeed unless fails=True"""
        log = pjoin(self.subprocesses, 'make.log')
        if os.path.exists(log):
            os.remove(log)
        built = subprocess.run(['make', '--no-print-directory', '-j8'] + list(arguments),
                               cwd=options.get('cwd', self.subprocesses),
                               capture_output=True, text=True)
        self.assertEqual(built.returncode != 0, options.get('fails', False),
                         built.stdout + built.stderr)
        self.output = built.stdout + built.stderr
        if not os.path.exists(log):
            return []
        with open(log) as stream:
            return stream.read().splitlines()


class TestLibraries(BuildRules):
    """The MadMatrix libraries"""

    # P0_b shares the Born and a real of P0_a
    TWO = {'P0_a': (['PMM_B1_R1', 'PMM_B1_R2'], ['PMM_B1_R2'], ['PMM_B1_B'], ['PMM_B1_V'], []),
           'P0_b': (['PMM_B1_R1', 'PMM_B2_R1'], ['PMM_B2_R1'], ['PMM_B1_B'], ['PMM_B2_V'], [])}

    def test_each_library_is_built_once(self):
        """The common library (src/) first and once: when each directory built
        it, they raced on the same objects. Then each library once, although two
        P* directories list it, without a common library of its own."""
        self.write_output(self.TWO)
        log = self.make('-f', 'build.mk', 'libraries')
        commons = [line for line in log if line.startswith('commonlib')]
        self.assertEqual(commons, ['commonlib PMM_B1_R1 avx2 d own', 'commonlib PMM_B1_B avx2 d own',
                                   'commonlib PMM_B1_V avx2 d own'])
        self.assertEqual(log[0], commons[0])
        self.assertEqual(sorted(line for line in log if line.startswith('library')),
                         ['library %s avx2 d' % name for name in
                          ('PMM_B1_B', 'PMM_B1_R1', 'PMM_B1_R2', 'PMM_B1_V', 'PMM_B2_R1',
                           'PMM_B2_V', 'PMM_V')])

    def test_what_the_virtuals_share_comes_first(self):
        """The library of a virtual is linked with PMM_V and its own objects"""
        self.write_output(self.TWO)
        log = self.make('-f', 'build.mk', 'virtual_libraries')
        for name in ('PMM_B1_V', 'PMM_B2_V'):
            library = log.index('library %s avx2 d' % name)
            self.assertLess(log.index('library PMM_V avx2 d'), library)
            self.assertLess(log.index('unrecycled_objects %s avx2 d' % name), library)
        self.assertFalse([line for line in log if '_R' in line and 'commonlib' not in line])

    def test_objects_that_do_not_depend_on_recycling(self):
        self.write_output(self.TWO)
        log = self.make('-f', 'build.mk', 'library_objects')
        self.assertEqual(sorted(line for line in log if 'commonlib' not in line),
                         ['unrecycled_objects %s avx2 d' % name for name in
                          ('PMM_B1_B', 'PMM_B1_R1', 'PMM_B1_R2', 'PMM_B2_R1')])
        # a GPU build of the reals is always the plain code
        log = self.make('-f', 'build.mk', 'library_objects', 'NLO_REAL_RUNTIME_BACKEND=cuda',
                        'NLO_BORN_RUNTIME_BACKEND=avx2')
        self.assertEqual([line for line in log if 'commonlib' not in line],
                         ['unrecycled_objects PMM_B1_B avx2 d'])

    def test_gpu_reals_and_cpu_borns(self):
        """With a GPU backend the reals that it evaluates are built for it, and
        the Borns and virtuals for the CPU backend of NLO_BORN_RUNTIME_BACKEND
        (auto without it), the virtual in double precision"""
        self.write_output(self.TWO)
        for options, born in ((['NLO_BORN_RUNTIME_BACKEND=avx512y'], 'avx512y'), ([], 'auto')):
            with self.subTest(born=born):
                log = self.make('-f', 'build.mk', 'libraries', 'NLO_REAL_RUNTIME_BACKEND=cuda',
                                'NLO_REAL_FPTYPE=m', *options)
                self.assertEqual(log[0], 'commonlib PMM_B1_R2 cuda m own')
                self.assertEqual(sorted(line for line in log if line.startswith('library')), sorted(
                    ['library %s cuda m' % name for name in ('PMM_B1_R2', 'PMM_B2_R1')] +
                    ['library PMM_B1_B %s m' % born] +
                    ['library %s %s d' % (name, born) for name in ('PMM_B1_V', 'PMM_B2_V', 'PMM_V')]))

    def test_mixed_precision_reals(self):
        """FPTYPE=v: each real also in FP64, for the events past the xi gate
        (not on a GPU), and the Borns in FP64"""
        self.write_output(self.TWO)
        log = self.make('-f', 'build.mk', 'libraries', 'NLO_REAL_FPTYPE=v')
        self.assertEqual([line for line in log if line.startswith('commonlib')],
                         ['commonlib PMM_B1_R1 avx2 v own', 'commonlib PMM_B1_R1 avx2 d own',
                          'commonlib PMM_B1_B avx2 d own', 'commonlib PMM_B1_V avx2 d own'])
        reals = ('PMM_B1_R1', 'PMM_B1_R2', 'PMM_B2_R1')
        self.assertEqual(sorted(line for line in log if line.startswith('library')), sorted(
            ['library %s avx2 %s' % (name, fptype) for name in reals for fptype in 'vd'] +
            ['library %s avx2 d' % name for name in ('PMM_B1_B', 'PMM_B1_V', 'PMM_B2_V', 'PMM_V')]))
        log = self.make('-f', 'build.mk', 'libraries', 'NLO_REAL_FPTYPE=v',
                        'NLO_REAL_RUNTIME_BACKEND=cuda', 'NLO_BORN_RUNTIME_BACKEND=avx2')
        self.assertFalse([line for line in log if 'cuda d' in line])

    def test_derivatives_of_a_later_directory(self):
        """Only a Born with EW Sudakov amplitudes needs the common library with
        derivatives (DUAL=1). It was missing when another process came first."""
        self.write_output({'P0_a': (['PMM_B1_R1'], [], ['PMM_B1_B'], [], []),
                           'P0_c': ([], [], ['PMM_B3_B'], [], ['PMM_B3_B'])})
        log = self.make('-f', 'build.mk', 'libraries')
        self.assertEqual([line for line in log if 'dual' in line],
                         ['commonlib PMM_B3_B avx2 d dual own', 'library PMM_B3_B avx2 d dual'])
        self.assertLess(log.index('library PMM_B3_B avx2 d'), log.index('library PMM_B3_B avx2 d dual'))

    def test_one_directory_by_hand(self):
        """A make in a P* directory builds the libraries that it opens, and
        nothing when build.mk does it"""
        self.write_output(self.TWO)
        path = pjoin(self.subprocesses, 'P0_b')
        log = self.make('-f', 'nlo_real_offload.mk', 'nlo_libraries', cwd=path)
        self.assertEqual(sorted(line for line in log if line.startswith('library')),
                         ['library %s scalar d' % name for name in
                          ('PMM_B1_B', 'PMM_B1_R1', 'PMM_B2_R1', 'PMM_B2_V', 'PMM_V')])
        self.assertEqual(self.make('-f', 'nlo_real_offload.mk', 'nlo_libraries',
                                   'NLO_LIBRARIES_EXTERNAL=1', cwd=path), [])

    def test_clean(self):
        self.write_output(self.TWO)
        log = self.make('-f', 'nlo_real.mk', 'clean', cwd=pjoin(self.subprocesses, 'P0_b'))
        # with the precision of the virtual, the only one its makefile takes
        self.assertEqual(sorted(line.split(' ', 1)[1] for line in log),
                         ['%s scalar d own' % name for name in
                          ('PMM_B1_B', 'PMM_B1_R1', 'PMM_B2_R1', 'PMM_B2_V', 'PMM_V')])


class TestIdenticalReals(BuildRules):

    def test_one_library_for_the_same_matrix_element(self):
        """Reals of two P* directories with the same files share the library of
        the first one: the bridges and the build name it, and the other is gone.
        A directory that differs in one character stays."""
        self.write_output({
            'P0_a': (['PMM_B1_R1', 'PMM_B1_R2'], ['PMM_B1_R1'], ['PMM_B1_B'], [], []),
            'P0_b': (['PMM_B2_R1', 'PMM_B2_R10'], ['PMM_B2_R1'], ['PMM_B2_B'], [], [])})
        for name, text in (('PMM_B1_R1', 'x'), ('PMM_B1_R2', 'y'), ('PMM_B2_R1', 'x'),
                           ('PMM_B2_R10', 'z')):
            self.write('SubProcesses/%s/CPPProcess.cc' % name, text)
        self.assertEqual(self.exporter._share_identical_reals(), {'PMM_B2_R1': 'PMM_B1_R1'})
        self.exporter._write_library_lists()
        self.assertFalse(os.path.exists(pjoin(self.subprocesses, 'PMM_B2_R1')))
        self.assertTrue(os.path.exists(pjoin(self.subprocesses, 'PMM_B2_R10')))
        path = pjoin(self.subprocesses, 'P0_b')
        with open(pjoin(path, 'nlo_real_manifest.json')) as stream:
            self.assertEqual([entry['library_process_id'] for entry in
                              json.load(stream)['real_matrix_elements']], ['PMM_B1_R1', 'PMM_B2_R10'])
        with open(pjoin(path, 'nlo_real_bridge_config.h')) as stream:
            config = stream.read()
        self.assertIn('"PMM_B1_R1"', config)
        self.assertNotIn('"PMM_B2_R1"', config)
        self.assertEqual(self.exporter.read_library_lists(path), {
            'NLO_REAL_DIRS': ['PMM_B1_R1', 'PMM_B2_R10', 'PMM_B2_B'], 'NLO_REAL_GPU_DIRS': ['PMM_B1_R1'],
            'NLO_BORN_DIRS': ['PMM_B2_B'], 'NLO_VIRTUAL_DIRS': [], 'NLO_SUDAKOV_DIRS': []})
        log = self.make('-f', 'build.mk', 'libraries')
        self.assertEqual(sorted(line.split()[1] for line in log if line.startswith('library')),
                         ['PMM_B1_B', 'PMM_B1_R1', 'PMM_B1_R2', 'PMM_B2_B', 'PMM_B2_R10'])
        # nothing left to share
        self.assertEqual(self.exporter._share_identical_reals(), {})


class TestExecutables(BuildRules):
    """The programs of the P* directories, also in a Fortran output"""

    def test_after_the_libraries_of_source(self):
        self.write_programs('P0_a')
        self.write_programs('P1_b')
        log = self.make('-f', 'build.mk', 'executables', 'EXECUTABLES=gensym madevent_mintFO')
        self.assertEqual(log[0], 'source')
        self.assertEqual(sorted(log[1:]), ['gensym P0_a', 'gensym P1_b', 'madevent_mintFO P0_a',
                                           'madevent_mintFO P1_b'])
        log = self.make('-f', 'build.mk', 'executables', 'EXECUTABLES=gensym', 'P_DIRS=P1_b')
        self.assertEqual(log, ['source', 'gensym P1_b'])

    def test_no_check_of_the_poles_without_a_virtual(self):
        self.write_programs('P0_loop')
        self.write_programs('P0_lo', lo_only=True)
        self.write_programs('P0_none', virtual=False)
        log = self.make('-f', 'build.mk', 'executables', 'EXECUTABLES=test_soft_col_limits check_poles')
        self.assertEqual([line for line in log if 'check_poles' in line], ['check_poles P0_loop'])
        self.assertEqual(len([line for line in log if 'test_soft' in line]), 3)
        for name in ('P0_loop', 'P0_lo', 'P0_none'):
            self.assertEqual(run_interface.has_poles_check(pjoin(self.subprocesses, name)),
                             name == 'P0_loop')

    def test_everything_at_once(self):
        self.write_output(TestLibraries.TWO)
        log = self.make('-f', 'build.mk', 'EXECUTABLES=gensym')
        self.assertEqual(len([line for line in log if line.startswith('library')]), 7)
        # neither the programs nor the libraries wait for the others
        self.assertLess(log.index('commonlib PMM_B1_R1 avx2 d own'), log.index('source'))
        self.assertEqual(sorted(line for line in log if 'gensym' in line), ['gensym P0_a', 'gensym P0_b'])

    def test_an_error_stops_the_build(self):
        self.write_programs('P0_a')
        self.make('-f', 'build.mk', 'executables', 'EXECUTABLES=wrong', fails=True)
        self.assertIn('a Fortran error', self.output)


class TestLaunch(BuildRules):
    """compile_output of the run interface: the probes of helicity recycling
    with everything that does not depend on them, then the libraries"""

    def launch(self, recycling, probes=None, error=None):
        """The makes of a launch, with the filters of probes to measure"""
        calls = []

        def compile(arguments, cwd, nb_core):
            calls.append([argument for argument in arguments if '=' not in argument])
            self.assertEqual((cwd, nb_core), (self.subprocesses, 8))
            self.assertIn('P_DIRS=P0_a P0_b', arguments)
            self.assertIn('EXECUTABLES=gensym', arguments)
            self.assertEqual('PROBE_DIRS=PMM_B1_R1' in arguments, 'probes' in arguments)
            if error:
                raise run_interface.MadGraph5Error(error)

        def update(me_dir, run_card, build_probes, **options):
            if probes:
                build_probes('tree', probes)

        class Command(run_interface.aMCatNLOCmd):
            __init__ = __del__ = lambda self: None
            nlo_real_backend = lambda self: 'avx2'

        command = Command()
        command.me_dir, command.nb_core, command.options = self.root, 8, {}
        command.run_card = dict.fromkeys(run_interface.HEL_RECYCLING_FLAGS, recycling)
        with mock.patch.object(run_interface.misc, 'compile', compile), \
                mock.patch.object(run_interface, 'update_hel_recycling', side_effect=update) as updated:
            try:
                command.compile_output(['P0_a', 'P0_b'], ['gensym'])
            finally:
                self.updated = updated.called
        return [call[3:] for call in calls]

    def test_probes_with_the_rest_of_the_output(self):
        os.makedirs(pjoin(self.subprocesses, 'PMM_B1_R1'))
        self.assertEqual(self.launch(True, ['PMM_B1_R1']), [
            ['probes', 'virtual_libraries', 'executables', 'library_objects'], ['libraries']])

    def test_known_filters_or_no_recycling(self):
        """One make. Recycling that was on is still switched off."""
        os.makedirs(pjoin(self.subprocesses, 'PMM_B1_R1'))
        for recycling in (True, False):
            self.assertEqual(self.launch(recycling), [['all']])
            self.assertTrue(self.updated)

    def test_fortran_output(self):
        self.assertEqual(self.launch(False), [['all']])
        self.assertFalse(self.updated)

    def test_an_error_of_the_fortran_is_not_taken_for_one_of_the_probes(self):
        os.makedirs(pjoin(self.subprocesses, 'PMM_B1_R1'))
        with self.assertRaisesRegex(run_interface.aMCatNLOError, 'a Fortran error'):
            self.launch(True, ['PMM_B1_R1'], error='a Fortran error')


if __name__ == '__main__':
    unittest.main()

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
"""Unit tests for madmatrix writers and process metadata."""

from __future__ import absolute_import

import re
import os
import shutil
import tempfile

import tests.unit_tests as unittest


class TestRunningHelasParameters(unittest.TestCase):
    """Custom propagators get running inputs independently of vertex couplings."""

    @classmethod
    def setUpClass(cls):
        import madgraph.models.import_ufo as import_ufo
        from tests.input_files.running_helas_model import create_model
        cls.directory = tempfile.mkdtemp(prefix='running_helas_')
        cls.model = import_ufo.import_model(
            create_model(os.path.join(cls.directory, 'running_ufo')),
            options={'apply_flavor_grouping': False})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory)

    def converter(self, tags):
        from madmatrix.model_handling import MadMatrixUFOModelConverter
        return MadMatrixUFOModelConverter(
            self.model, self.directory,
            wanted_lorentz=[(('FFV2', 'FFV4'), tags, 3)],
            wanted_couplings=['GC_1'])

    def test_parameter_buffer_and_dependency_closure(self):
        from madmatrix.model_handling import model_parameter_name
        self.assertEqual(model_parameter_name('mdl_running'), 'mdl_running')
        converter = self.converter(['PZrun'])
        self.assertEqual(list(converter.coups_dep),
                         ['HP_G', 'HP_aS', 'HP_mdl_running_complex', 'HP_mdl_running_real'])
        self.assertIn('mdl_running_base', converter.used_dependent_parameters())
        self.assertIn('mdl_running_real', converter.used_dependent_parameters())
        self.assertNotIn('mdl_running_unused', converter.used_dependent_parameters())
        # A process without a custom propagator has no additional buffer slots.
        self.assertEqual(self.converter([]).coups_dep, {})

    def test_combined_routine_arguments(self):
        from aloha.create_aloha import AbstractALOHAModel
        from madmatrix.model_handling import MadMatrixALOHAWriter
        converter = self.converter(['PZrun'])
        aloha_model = AbstractALOHAModel.from_model(self.model, explicit_combine=True)
        aloha_model.compute_subset([(('FFV2', 'FFV4'), ['PZrun'], 3)])
        text = '\n'.join(routine.write(output_dir=None, mode='no_include',
                        language=converter.aloha_writer)[1]
                         for routine in aloha_model.values())
        self.assertIn('const cxtype_sv & running_complex', text)
        self.assertIn('const fptype_sv & running_real', text)
        self.assertIn('const fptype_sv & aS', text)
        self.assertIn('const fptype_sv & G', text)
        self.assertIn('constexpr fptype_amp PI = M_PI;', text)
        self.assertNotIn('Parameters::mdl_PI', text)
        self.assertNotIn('Parameters::mdl_running', text)
        self.assertNotIn('Parameters::current->mdl_running', text)
        # Model-specific configuration must not leak into later exports.
        self.assertEqual(MadMatrixALOHAWriter.dependent_params, ())
        self.assertEqual(MadMatrixALOHAWriter.propagator_parameters, {})

    def test_squared_pole_custom_denominator(self):
        """A width-corrected propagator (SMEFTsim T1, W1, Z1) has the squared
        pole (P^2 - M^2 + i M W)^2, an FCT, as denominator. It is expanded at
        denominator precision and cast down: coupling and division at vertex
        precision, as in madmatrix::denom."""
        from aloha.create_aloha import AbstractALOHAModel
        from madmatrix.model_handling import MadMatrixALOHAWriter
        aloha_model = AbstractALOHAModel.from_model(self.model, explicit_combine=True)
        aloha_model.compute_subset([(('FFV2',), ['PZsq'], 3)])
        text = '\n'.join(routine.write(output_dir=None, mode='no_include',
                        language=MadMatrixALOHAWriter)[1]
                         for routine in aloha_model.values())
        found = re.search(
            r'const cxtype_amp_sv denom = static_cast<fptype_amp>\( Ccoeff \) \* COUP'
            r' / static_cast<cxtype_amp_sv>\( (.*) \);', text)
        self.assertTrue(found)
        denominator = found.group(1)
        for piece in ('cxpow(', 'dP3[0] * dP3[0]', 'dM3', 'dW3'):
            self.assertIn(piece, denominator)
        self.assertIsNone(re.search(r'\b(?:FCT\d+|TMP\d+|cI|M3|W3)\b', denominator))

    def test_fixed_vertex_coupling_with_running_propagator(self):
        import copy
        from madgraph.core import base_objects, diagram_generation, helas_objects
        from madmatrix.model_handling import MadMatrixUFOHelasCallWriter
        process = base_objects.Process({'model': self.model,
            'legs': base_objects.LegList([
                base_objects.Leg({'id': pdg, 'state': i > 1})
                for i, pdg in enumerate([-11, 11, -13, 13])])})
        matrix_element = helas_objects.HelasMatrixElement(
            diagram_generation.Amplitude(process))
        writer = MadMatrixUFOHelasCallWriter(self.model)
        wavefunctions = [wf for wf in matrix_element.get_all_wavefunctions()
                         if wf.get('mothers') and wf.get('particle').get('pdg_code') == 23]
        self.assertTrue(wavefunctions)
        # Populate the call cache with an ordinary propagator first, as in
        # SMEFTsim where h and its propagator-correction particle share a key.
        ordinary = copy.copy(wavefunctions[0])
        ordinary['particle'] = copy.copy(ordinary.get('particle'))
        ordinary['particle']['propagator'] = ''
        self.assertEqual(ordinary.get_call_key(), wavefunctions[0].get_call_key())
        self.assertNotIn('idcoup_HP_', writer.get_wavefunction_call(ordinary))
        calls = [writer.get_wavefunction_call(wf) for wf in wavefunctions]
        self.assertTrue(calls)
        for call in calls:
            self.assertIn('<W_ACCESS, CI_ACCESS>', call)
            self.assertIn('CD_ACCESS::kernelAccessConst', call)
            self.assertIn('idcoup_HP_mdl_running_complex', call)
            self.assertIn('cxreal( CD_ACCESS::kernelAccessConst', call)
            self.assertIn('idcoup_HP_mdl_running_real', call)

    def test_running_flavour_coupling_accepts_explicit_parameter_reads(self):
        from madgraph.core.base_objects import FLV_Coupling
        from madmatrix.model_handling import MadMatrixUFOHelasCallWriter
        writer = MadMatrixUFOHelasCallWriter(self.model)
        coupling = next(coup.name for key, couplings in self.model['couplings'].items()
                        if 'aS' in key for coup in couplings)
        writer.flv_couplings_map['FLV_TEST'] = FLV_Coupling('FLV_TEST', {(1, 1, 0): coupling})
        call = ('FFV1<W_ACCESS, CI_ACCESS>(m_pars->FLV_TEST, '
                'CD_ACCESS::kernelAccessConst(COUPs['
                'Parameters_dependentCouplings::idcoup_HP_mdl_running_real]), out);')
        formatted = writer.format_coupling(call)
        self.assertIn('<W_ACCESS, CDPF_ACCESS>', formatted)
        self.assertIn('flvCOUPs_dep[0]', formatted)
        self.assertIn('CD_ACCESS::kernelAccessConst', formatted)
        with self.assertRaisesRegex(Exception, 'mixing a running flavored coupling'):
            writer.format_coupling(call.replace('out);', 'COUPs[0], out);'))

    def test_direct_alphas_without_an_indirect_dependency(self):
        from madmatrix.model_handling import MadMatrixUFOModelConverter
        converter = MadMatrixUFOModelConverter(self.model, self.directory,
                         wanted_lorentz=[(('FFV2',), ['PZrun'], 3)],
                         wanted_couplings=['GC_1'])
        # Isolate the direct aS/G case from the indirect running_real chain.
        converter.coups_dep = {name: value for name, value in converter.coups_dep.items()
                              if name in ('HP_aS', 'HP_G')}
        converter.generate_parameters_class_files()
        definitions = converter.default_replace_dict['dcoupsetdpar']
        self.assertIn('const fptype_coup aS = G * G / 4. / M_PI;', definitions)

    def test_complex_parameter_names_are_matched_as_identifiers(self):
        converter = self.converter(['PZrun'])
        converter.generate_parameters_class_files()
        definitions = converter.default_replace_dict
        self.assertIn('(cxtype_coup)mdl_running ', definitions['dcoupsetdpar'])
        self.assertIn('const cxtype_coup HP_mdl_running_complex = mdl_running_complex;',
                      definitions['dcoupsetdcoup'])
        self.assertNotIn('HP_(cxtype', definitions['dcoupsetdcoup'])


class TestDependentCouplingArithmetic(unittest.TestCase):
    """An alpha_s-dependent coupling can mix G, double constants and parameters,
    integers and complex numbers in any way: Parameters.h compiles for every
    FPTYPE and gives the value of the expression. complex/(2.*parameter) did
    not compile with FPTYPE=v, the default. Compiled with the optimisation flags
    of madmatrix.mk: with gcc -O3 -ffast-math the square root of an expression of
    G did not return for some values of G."""

    # as written by the UFO converter; the names are also the Python ones below
    expressions = [
        'mdl_complexi*G',
        '-G',
        '(mdl_MT*mdl_complexi*G)/(1.*mdl_MT)',
        '-(mdl_cw*mdl_ee*mdl_complexi*G)/(2.*mdl_sw)',
        'mdl_complexi/G',
        'G/(2.*mdl_complexi)',
        '2.*mdl_complexi*G + 3.',
        '3. - mdl_complexi*G/2.',
        '1. + mdl_complexi*G - mdl_MT/mdl_MZ',
        '(G + mdl_complexi)/(G - mdl_complexi*mdl_sw)',
        'G/1000 + mdl_complexi*2',
        'std::complex<double>(1.,2.)*G/(3.*mdl_MZ)',
        'G/(std::complex<double>(3.,1.)*mdl_MT) + mdl_complexi',
        'mdl_complexi*((G)*(G))/sqrt((G)*(G) + 1.)',
        'mdl_complexi*G/pow((G)*(G) + 1.,0.5)',
        'mdl_complexi*aS*mdl_MT/(mdl_MZ + 4.)',
    ]

    probe = '''#include "Parameters.h"
#include <cstdio>
using namespace madmatrix;
int main()
{
  const double params[] = { %(params)s, 0. };
#ifdef MADMATRIX_SIMD
  constexpr int nlane = neppV;
  fptype_v g;
  for( int i = 0; i < nlane; i++ ) g[i] = %(g)r * ( 1 + i );
  const auto lane = []( const fptype_v& x, int i ) { return (double)x[i]; };
#else
  constexpr int nlane = 1;
  const fptype g = %(g)r;
  const auto lane = []( const fptype& x, int ) { return (double)x; };
#endif
  // many values of G first: whether an iteration converges depends on the value
  volatile double sink = 0;
  for( int k = 0; k < 400; k++ )
  {
    const auto scan = Parameters_dependentCouplings::computeDependentCouplings_fromG( g * (fptype)( 0.5 + k * 0.0031 ), params );
%(sinks)s
  }
  const auto out = Parameters_dependentCouplings::computeDependentCouplings_fromG( g, params );
  for( int i = 0; i < nlane; i++ )
  {
%(prints)s
  }
}
'''

    def setUp(self):
        if not shutil.which('g++'):
            self.skipTest('requires a C++ compiler')

    def variants(self):
        """(name, backend, flags) that this machine can compile and run"""
        import platform
        found = [('scalar', 'cpu', [])]
        machine = platform.machine().lower()
        if machine in ('arm64', 'aarch64'):
            found.append(('neon', 'simd', []))
        elif machine in ('x86_64', 'amd64') and os.path.exists('/proc/cpuinfo'):
            with open('/proc/cpuinfo') as stream:
                features = stream.read()
            if 'sse4_2' in features:
                found.append(('sse4', 'simd', ['-march=nehalem']))
            if 'avx2' in features:
                found.append(('avx2', 'simd', ['-march=haswell']))
        return found

    def test_mixed_expressions(self):
        import cmath
        import math
        import subprocess
        import madgraph.models.import_ufo as import_ufo
        from concurrent.futures import ThreadPoolExecutor
        from madgraph import MG5DIR
        from madgraph.core import base_objects
        from madmatrix.model_handling import MadMatrixUFOModelConverter
        directory = tempfile.mkdtemp(prefix='coupling_arithmetic_')
        self.addCleanup(shutil.rmtree, directory)
        # no wanted_couplings: keep every parameter of the model, since the
        # expressions put below use some that GC_11 alone does not need
        converter = MadMatrixUFOModelConverter(import_ufo.import_model('sm'),
                        directory, wanted_lorentz=[], wanted_couplings=[])
        names = ['GC_T%d' % i for i in range(len(self.expressions))]
        converter.coups_dep = dict(
            (name, base_objects.ModelVariable(name, '%s = %s;' % (name, expr), 'complex', ('aS',)))
            for name, expr in zip(names, self.expressions))
        header = converter.generate_parameters_class_files()[0]
        with open(os.path.join(directory, 'Parameters.h'), 'w') as stream:
            stream.write(header)

        values = {'mdl_MT': 173., 'mdl_MZ': 91.188, 'mdl_ee': 0.3079, 'mdl_cw': 0.8815, 'mdl_sw': 0.4722}
        slots = dict((int(i), name) for name, i in
                     re.findall(r'(\w+) = bsmIndepParamPtr\[(\d+)\];', header))
        self.assertEqual(set(slots.values()), set(values))
        strong = 1.2177
        prints = ['    printf( "%%.17g %%.17g\\n", lane( cxreal( out.%s ), i ), lane( cximag( out.%s ), i ) );'
                  % (name, name) for name in names]
        source = os.path.join(directory, 'probe.cc')
        with open(source, 'w') as stream:
            stream.write(self.probe % {'g': strong, 'prints': '\n'.join(prints),
                'sinks': '\n'.join('    sink = sink + lane( cxreal( scan.%s ), 0 ) + lane( cximag( scan.%s ), 0 );'
                                   % (name, name) for name in names),
                'params': ', '.join(repr(values[slots[i]]) for i in range(len(slots)))})

        def expected(lane):
            g = strong * (1 + lane)
            scope = dict(values, G=g, aS=g * g / 4. / math.pi,
                         mdl_complexi=1j, sqrt=cmath.sqrt, pow=pow, complex=complex)
            return [complex(eval(expr.replace('std::complex<double>', 'complex'), scope))
                    for expr in self.expressions]

        templates = os.path.join(MG5DIR, 'madgraph', 'iolibs', 'template_files', 'madmatrix')
        precisions = {'d': ['-DMADMATRIX_FPTYPE_DOUBLE', '-DMADMATRIX_FPTYPE2_DOUBLE'],
                      'm': ['-DMADMATRIX_FPTYPE_DOUBLE', '-DMADMATRIX_FPTYPE2_FLOAT'],
                      'f': ['-DMADMATRIX_FPTYPE_FLOAT', '-DMADMATRIX_FPTYPE2_FLOAT'],
                      'v': ['-DMADMATRIX_FPTYPE_FLOAT', '-DMADMATRIX_FPTYPE2_FLOAT',
                            '-DMADMATRIX_FPTYPE_MOMENTA_DOUBLE']}

        def run(case):
            (name, backend, flags), fptype = case
            executable = os.path.join(directory, '%s_%s' % (name, fptype))
            built = subprocess.run(['g++', '-std=c++20', '-O3', '-ffast-math'] + flags + precisions[fptype] +
                ['-I' + path for path in (directory, os.path.join(templates, 'backend', backend),
                                          os.path.join(templates, 'backend', 'common'), templates)] +
                [source, '-o', executable], capture_output=True, text=True)
            if built.returncode:
                return built.stderr, None
            try:
                return '', subprocess.run([executable], capture_output=True, text=True, timeout=20).stdout
            except subprocess.TimeoutExpired:
                return 'the couplings are not computed within 20 s', None

        cases = [(variant, fptype) for variant in self.variants() for fptype in precisions]
        with ThreadPoolExecutor(2) as pool:
            results = list(pool.map(run, cases))
        for ((name, _, _), fptype), (errors, output) in zip(cases, results):
            with self.subTest(backend=name, fptype=fptype):
                self.assertEqual(errors, '')
                lines = output.splitlines()
                self.assertTrue(lines)
                self.assertEqual(len(lines) % len(names), 0)
                tolerance = 1e-6 if fptype in 'fv' else 1e-13
                for i, line in enumerate(lines):
                    lane, index = divmod(i, len(names))
                    target = expected(lane)[index]
                    self.assertLess(abs(complex(*map(float, line.split())) - target),
                                    tolerance * abs(target), self.expressions[index])


class TestIndependentParameters(unittest.TestCase):
    """Only the aS-independent parameters that a process can need are written.
    A model with EW loops has hundreds of counterterm parameters among them;
    some models compute them with UFO functions that the generated C++ does
    not define."""

    @classmethod
    def setUpClass(cls):
        import madgraph.models.import_ufo as import_ufo
        root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__)))))
        cls.model = import_ufo.import_model(
            os.path.join(root, 'tests', 'input_files', 'LoopSMEWTest'),
            options={'apply_flavor_grouping': False})
        cls.directory = tempfile.mkdtemp(prefix='independent_parameters_')
        cls.couplings = sorted({
            coupling for interaction in cls.model['interactions']
            if interaction.get('type') == 'base'
            for coupling in interaction.get('couplings').values()})

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.directory)

    def converter(self, couplings):
        from madmatrix.model_handling import MadMatrixUFOModelConverter
        return MadMatrixUFOModelConverter(self.model, self.directory,
                                          wanted_couplings=couplings)

    def test_counterterm_parameters_are_dropped(self):
        everything = {p.name: p for p in self.converter([]).params_indep}
        converter = self.converter(self.couplings)
        kept = {p.name for p in converter.params_indep}
        loop_only = {name for name in everything if '_UV_' in name}
        self.assertGreater(len(loop_only), 100)
        self.assertFalse(loop_only & kept)
        text = ''.join(converter.generate_parameters_class_files())
        for name in loop_only:
            self.assertNotRegex(text, r'\b%s\b' % re.escape(name))

    def test_needed_parameters_are_kept(self):
        converter = self.converter(self.couplings)
        kept = {p.name: p for p in converter.params_indep}
        # what is set and read by name
        self.assertLessEqual(set(converter.params_ext_names), set(kept))
        names = {p.name for p in self.converter([]).params_indep}
        # masses and widths, of every particle
        for particle in self.model['particles']:
            for name in (particle.get('mass'), particle.get('width')):
                self.assertTrue(name in kept or name not in names, name)
        # everything that a kept parameter or coupling is computed from
        for value in list(kept.values()) + converter.coups_indep:
            for name in re.findall(r'[A-Za-z_]\w*', value.expr):
                self.assertTrue(name in kept or name not in names, name)


class TestMadMatrixProcessData(unittest.TestCase):
    """Each P* directory has one ME, possibly shared by a mirror process."""

    @staticmethod
    def exporters():
        from madgraph.iolibs import export_mg7
        from madmatrix import model_handling
        return (export_mg7.OneProcessExporterMG7,
                model_handling.OneProcessExporterMadMatrix,
                model_handling.OneProcessExporterMadMatrixStandalone)

    @staticmethod
    def matrix_element(model, ids=(81, 21, 81, 21)):
        from madgraph.core import base_objects, diagram_generation, helas_objects
        legs = base_objects.LegList([
            base_objects.Leg({'id': pdg, 'state': i > 1})
            for i, pdg in enumerate(ids)])
        amplitude = diagram_generation.Amplitude(
            base_objects.Process({'legs': legs, 'model': model}))
        return helas_objects.HelasMatrixElement(amplitude)

    def test_rejects_multiple_matrix_elements(self):
        """Reject real grouped MEs before CPP can renumber their HELAS objects."""
        from madgraph import MadGraph5Error
        from madgraph.core import helas_objects
        from madgraph.models import import_ufo
        from madmatrix import model_handling

        model = import_ufo.import_model('sm')
        elements = helas_objects.HelasMatrixElementList([
            self.matrix_element(model),
            self.matrix_element(model, (21, 21, 6, -6))])
        objects = [obj for me in elements
                   for obj in me.get_all_wavefunctions() + me.get_all_amplitudes()]
        numbers = [obj.get('number') for obj in objects]
        multi = helas_objects.HelasMultiProcess({'matrix_elements': elements})
        for exporter in self.exporters():
            for grouped in (elements, multi):
                with self.subTest(exporter=exporter.__name__,
                                  grouped=type(grouped).__name__):
                    with self.assertRaisesRegex(
                            MadGraph5Error,
                            'exactly one HelasMatrixElement.*separate directories'):
                        exporter(grouped,
                            model_handling.MadMatrixUFOHelasCallWriter(model))
                    self.assertEqual([obj.get('number') for obj in objects], numbers)

    def test_rejects_empty_matrix_element_containers(self):
        from madgraph import MadGraph5Error
        from madgraph.core import helas_objects

        for exporter in self.exporters():
            for empty in (helas_objects.HelasMatrixElementList(),
                          helas_objects.HelasMultiProcess()):
                with self.subTest(exporter=exporter.__name__,
                                  container=type(empty).__name__):
                    with self.assertRaisesRegex(MadGraph5Error,
                                                'exactly one HelasMatrixElement'):
                        exporter(empty, None)

    def test_accepts_single_matrix_element_containers(self):
        """Singleton containers retain the same ME and its mirror metadata."""
        from madgraph.core import helas_objects
        from madgraph.models import import_ufo
        from madmatrix import model_handling

        model = import_ufo.import_model('sm')
        for exporter in self.exporters():
            for mirror in (False, True):
                for container in ('direct', 'list', 'multi'):
                    with self.subTest(exporter=exporter.__name__,
                                      mirror=mirror, container=container):
                        me = self.matrix_element(model)
                        me.set('has_mirror_process', mirror)
                        argument = me
                        if container != 'direct':
                            argument = helas_objects.HelasMatrixElementList([me])
                        if container == 'multi':
                            argument = helas_objects.HelasMultiProcess(
                                {'matrix_elements': argument})
                        process = exporter(argument,
                            model_handling.MadMatrixUFOHelasCallWriter(model))
                        self.assertIs(process.matrix_element, me)
                        self.assertEqual(len(process.matrix_elements), 1)
                        self.assertIs(process.matrix_elements[0], me)
                        self.assertEqual(process.nprocesses, 2 if mirror else 1)

    def test_processdata_single_denominator(self):
        """Mirroring doubles nproc, but both processes use the same denominator."""
        from madgraph.models import import_ufo
        from madmatrix import model_handling

        model = import_ufo.import_model('sm')
        for exporter in (model_handling.OneProcessExporterMadMatrix,
                         model_handling.OneProcessExporterMadMatrixStandalone):
            for mirror in (False, True):
                with self.subTest(exporter=exporter.__name__, mirror=mirror):
                    # q g > q g also exercises merged flavors within one ME.
                    me = self.matrix_element(model)
                    me.set('has_mirror_process', mirror)
                    process = exporter(me,
                        model_handling.MadMatrixUFOHelasCallWriter(model))
                    with tempfile.TemporaryDirectory(prefix='madmatrix-process-') as tmp:
                        process.path = tmp
                        process.generate_process_files()
                        with open(os.path.join(tmp, 'ProcessData.h')) as stream:
                            data = stream.read()
                    self.assertIn('constexpr int nproc = %d;' % (2 if mirror else 1), data)
                    self.assertIn('constexpr int helcolDenominators[1] = { %d };'
                                  % me.get_denominator_factor(), data)


class TestExactConstants(unittest.TestCase):
    """The constants of a Lorentz structure are written exactly in every
    precision (dev/notes/nlo_madmatrix_virtual_phase3d.md, plan changes 14 and
    16): a rational that a double does not hold as two doubles, any other
    constant with every digit."""

    def setUp(self):
        from madmatrix import model_handling
        self.split = model_handling.double_double
        self.format = object.__new__(model_handling.MadMatrixALOHAWriter).change_number_format

    def test_double_double(self):
        """hi + lo holds the rational to 1e-32, and hi is the double that the
        compiler would fold the quotient to."""
        from fractions import Fraction
        hi, lo = self.split(Fraction(93, 17))
        self.assertEqual(hi, 93. / 17.)
        self.assertNotEqual(lo, 0.)
        self.assertLess(abs(Fraction(hi) + Fraction(lo) - Fraction(93, 17)),
                        Fraction(1, 10 ** 32))
        self.assertEqual(self.split(Fraction(3, 8)), (0.375, 0.))

    def test_rational_constants(self):
        """A rational of small denominator keeps its old text when a double
        holds it, and becomes fpconstant( hi, lo ) otherwise (93./17. is folded
        in double, which caps FPTYPE=dd at 1e-17)."""
        from fractions import Fraction
        for number, text in ((1, 'one'), (-2, '-two'), (3, '3.'), (0.5, 'half'),
                             (-0.25, '-quarter'), (3 / 8, '3./8.'), (-5 / 2, '-5./2.')):
            self.assertEqual(self.format(number), text)
        for n, m in ((93, 17), (-1, 3), (14, 89), (1, 10)):
            self.assertEqual(self.format(n / m), 'fpconstant( %r, %r )' % self.split(Fraction(n, m)))
        self.assertEqual(self.format(complex(0, 14 / 17)),
                         '( fpconstant( %r, %r ) * cI )' % self.split(Fraction(14, 17)))

    def test_other_constants_keep_every_digit(self):
        """A constant that is no rational of small denominator is written with
        every digit of its double, as the Fortran writer does (it had nine
        decimals)."""
        import math
        for number in (math.sqrt(0.5), -math.pi / 3, 1.2345678912345e-5):
            self.assertEqual(float(self.format(number)), number)

    def test_helas_square_root_of_one_half(self):
        """vxxxxx takes sqrt( 1/2 ) in the amplitude type, not in double."""
        from madgraph import MG5DIR
        for name in ('helas.h', 'helas_fd.h'):
            with open(os.path.join(MG5DIR, 'aloha', 'template_files', 'madmatrix', name)) as stream:
                text = stream.read()
            self.assertNotIn('fpsqrt( 0.5 )', text)
            self.assertIn('fpsqrt( fptype_amp( 0.5 ) )', text)


class TestMomentaInDenomPrecision(unittest.TestCase):
    """The TMPs that only involve momenta are computed from the momenta in
    denominator precision (double for FPTYPE=v), and a custom propagator
    denominator made of them is evaluated from those double versions."""

    def setUp(self):
        from madmatrix import model_handling
        # the helpers only need the two sets filled by define_expression
        self.writer = object.__new__(model_handling.MadMatrixALOHAWriter)
        self.writer.dp_needed = set()
        self.writer.pure_momentum_tmps = set()

    def test_momenta_only_expression(self):
        """p^2 and p.q are rewritten on dP, the constants on their d version,
        and the legs they need are recorded."""
        writer = self.writer
        self.assertEqual(
            writer.momenta_in_denom_precision(
                '( P1[0] * P1[0] - P1[1] * P1[1] - P1[2] * P1[2] - P1[3] * P1[3] )'),
            '( dP1[0] * dP1[0] - dP1[1] * dP1[1] - dP1[2] * dP1[2] - dP1[3] * dP1[3] )')
        self.assertEqual(writer.dp_needed, set([1]))
        self.assertEqual(
            writer.momenta_in_denom_precision('two * ( P2[0] * P3[0] + 0.5 * P2[1] * P3[1] )'),
            'twod * ( dP2[0] * dP3[0] + 0.5 * dP2[1] * dP3[1] )')
        self.assertEqual(writer.dp_needed, set([1, 2, 3]))

    def test_not_momenta_only(self):
        """A wavefunction, cI, a mass or no momentum at all: left alone, and no
        dP array is asked for."""
        writer = self.writer
        for expr in ('( wV3[0] * P1[0] - wV3[1] * P1[1] )',
                     '( P1[0] * P1[0] - cI * P1[3] )',
                     '( P1[0] * P1[0] - M1 * M1 )',
                     '( one + two )',
                     '( dP1[0] * dP1[0] )'):
            self.assertIsNone(writer.momenta_in_denom_precision(expr), expr)
        self.assertEqual(writer.dp_needed, set())

    def test_loop_mode_untouched(self):
        """Loop mode has complex momenta: nothing is rewritten."""
        import aloha
        old = aloha.loop_mode
        aloha.loop_mode = True
        try:
            self.assertIsNone(self.writer.momenta_in_denom_precision('( P1[0] * P1[0] )'))
        finally:
            aloha.loop_mode = old

    def test_denominator_momentum_tmps(self):
        """Only the TMPs of a custom denominator made of momenta-only TMPs are
        selected; a numerator-only momenta TMP, a denominator involving anything
        else, a standard propagator or an amplitude routine select nothing."""
        import types
        writer = self.writer
        writer.write_obj = lambda obj: obj          # contracted holds C++ text here
        writer.offshell = 1
        writer.tag = []
        contracted = {'TMP9': '( P1[0] * P1[0] - P1[1] * P1[1] )',
                      'TMP10': '( P1[0] * P1[0] + P1[1] * P1[1] )',
                      'TMP13': '( P1[0] * P2[0] - P1[1] * P2[1] )',   # numerator only
                      'TMP6': '( wV3[0] * wV2[0] - wV3[1] * wV2[1] )'}

        def select(denominator, offshell=1, tag=()):
            writer.routine = types.SimpleNamespace(denominator=denominator,
                                                   contracted=contracted)
            writer.offshell = offshell
            writer.tag = list(tag)
            return writer.denominator_momentum_tmps()

        self.assertEqual(select('(TMP9 * TMP10)'), set(['TMP9', 'TMP10']))
        self.assertEqual(select('(TMP9 * TMP6)'), set())          # a wavefunction TMP
        self.assertEqual(select('(TMP9 - M1 * M1)'), set())       # a mass
        self.assertEqual(select('(TMP9 * TMP99)'), set())         # unknown TMP
        self.assertEqual(select(None), set())                     # standard propagator
        self.assertEqual(select('1'), set())
        self.assertEqual(select('(TMP9 * TMP10)', offshell=0), set())
        self.assertEqual(select('(TMP9 * TMP10)', tag=['L']), set())

    def test_custom_denominator(self):
        """A custom denominator made of momenta only TMPs (the q^2 of the axial
        gauge propagator, or a product of such TMPs) uses the double TMPs; a
        denominator with anything else keeps the amplitude precision ones."""
        writer = self.writer
        writer.pure_momentum_tmps = set(['TMP9', 'TMP10'])
        self.assertEqual(writer.denominator_in_denom_precision('(TMP9 * TMP10)'),
                         '(dTMP9 * dTMP10)')
        self.assertEqual(writer.denominator_in_denom_precision('(half * TMP9 * TMP10)'),
                         '(halfd * dTMP9 * dTMP10)')
        for denominator in ('(TMP9 * TMP11)',              # TMP11 is not momenta only
                            '(TMP9 - M1 * M1)',            # a mass
                            '(TMP9 + cI * M1 * W1)',       # a width
                            '1'):                          # no TMP at all
            self.assertEqual(writer.denominator_in_denom_precision(denominator),
                             denominator)


class TestExternalWavefunctionCalls(unittest.TestCase):
    """The external wavefunctions are built with the generic HELAS routines,
    never with the z-axis-optimised ones.

    ipzxxx/imzxxx/ixzxxx (and their o counterparts) assume px == py == 0 and
    E == +-pz for the two incoming legs. That only holds in a frame where the
    beams run along z, and the matrix element is called on momenta boosted into
    whatever frame the run card's me_frame selects -- the rest frame of a single
    final-state particle, say, where the incoming partons point nowhere in
    particular. Using them would silently give the wrong amplitude there.
    """

    # the z-optimised variants defined in HelAmps_<model>.h
    OPTIMISED = ('ipzxxx', 'imzxxx', 'ixzxxx', 'opzxxx', 'omzxxx', 'oxzxxx')

    def external_calls(self, ids):
        """The HELAS calls madmatrix writes for the external wavefunctions of
        the process with the given (flavour grouped) particle ids."""
        import madgraph.core.base_objects as base_objects
        import madgraph.core.diagram_generation as diagram_generation
        import madgraph.core.helas_objects as helas_objects
        import madgraph.models.import_ufo as import_ufo
        from madmatrix import model_handling

        model = import_ufo.import_model('sm')
        legs = base_objects.LegList(
            [base_objects.Leg({'id': pdg, 'state': i > 1})
             for i, pdg in enumerate(ids)])
        amplitude = diagram_generation.Amplitude(
            base_objects.Process({'legs': legs, 'model': model}))
        self.assertTrue(amplitude.get('diagrams'), ids)
        matrix_element = helas_objects.HelasMatrixElement(amplitude)
        writer = model_handling.MadMatrixUFOHelasCallWriter(model)
        return [writer.get_wavefunction_call(wf)
                for wf in matrix_element.get_all_wavefunctions()
                if not wf.get('mothers')]

    def test_massless_fermions_use_the_generic_routine(self):
        """A massless quark in the initial state is exactly the case the base
        GPUFOHelasCallWriter optimises away; madmatrix must not."""
        # 81/-81 are the flavour-grouped light quarks, the mg7 model groups them
        calls = self.external_calls([81, -81, 23, 21])   # q q~ > z g
        self.assertEqual(len(calls), 4)
        self.assertTrue(calls[0].startswith('ixxxxx<'), calls[0])
        self.assertTrue(calls[1].startswith('oxxxxx<'), calls[1])
        for call in calls:
            for name in self.OPTIMISED:
                self.assertNotIn(name, call)

    def test_no_optimised_call_anywhere(self):
        for ids in ([81, -81, 21, 21],      # q q~ > g g
                    [21, 21, 21, 21],       # g g > g g
                    [81, -81, 23, 21]):     # q q~ > z g
            for call in self.external_calls(ids):
                for name in self.OPTIMISED:
                    self.assertNotIn(name, call, ids)

    def test_helicity_is_per_lane(self):
        """The external wavefunctions take the helicity of each SIMD lane/GPU
        thread (hel_sv, built in calculate_jamps), not one helicity for all
        events, so that events with different helicities run in lock-step."""
        calls = self.external_calls([81, -81, 23, 21])   # q q~ > z g
        for ipar, call in enumerate(calls):
            self.assertIn('hel_sv[%d]' % ipar, call)
            self.assertNotIn('cHel[', call)
            
class TestPropagatorDenominators(unittest.TestCase):
    """The propagator factor 'denom' of an off-shell routine.

    A standard propagator calls madmatrix::denom, which computes only
    P^2 - Re(m^2) in denominator precision (double for FPTYPE=v) and divides
    at vertex precision; the coupling goes in with it. A routine assembled
    from several Lorentz structures has one coupling per term, in the
    numerator, so madmatrix::denom gets none. In the complex mass scheme the
    mass is complex and carries the width. A custom denominator (axial gauge)
    is still divided in denominator precision, on the momenta-only TMPs.
    Outside the complex mass scheme the default (aloha.t_channel_width False)
    keeps the width on the timelike lanes only: madmatrix::denom_timelike.
    """

    @classmethod
    def setUpClass(cls):
        import madgraph.models.import_ufo as import_ufo
        cls.model = import_ufo.import_model('sm', options={'apply_flavor_grouping': False})

    def routines(self, request, complex_mass=False, gauge=True,
                 t_channel_width=True):
        """{routine name: C++ definition} of the ALOHA routines of *request*
        (the compute_subset format: Lorentz names, tags, off-shell leg) as
        madmatrix writes them; *gauge* is aloha.unitary_gauge (2 is axial).
        *t_channel_width* is aloha.t_channel_width: True keeps the width of
        every propagator (madmatrix::denom), the default False only on the
        timelike lanes (madmatrix::denom_timelike)."""
        import aloha
        import aloha.create_aloha as create_aloha
        from madmatrix import model_handling
        saved = (aloha.complex_mass, aloha.unitary_gauge, aloha.loop_mode,
                 aloha.t_channel_width)
        aloha.complex_mass, aloha.unitary_gauge = complex_mass, gauge
        aloha.t_channel_width = t_channel_width
        try:
            # explicit_combine as in write_aloha_routines outside of the FD gauge
            aloha_model = create_aloha.AbstractALOHAModel.from_model(
                self.model, explicit_combine=True)
            aloha_model.add_Lorentz_object(self.model.get('lorentz'))
            aloha_model.compute_subset(list(request))
            text = '\n'.join(
                routine.write(output_dir=None, mode='no_include',
                              language=model_handling.MadMatrixALOHAWriter)[1]
                for routine in dict(aloha_model).values())
        finally:
            (aloha.complex_mass, aloha.unitary_gauge, aloha.loop_mode,
             aloha.t_channel_width) = saved
        # a definition runs from its name, at the start of a line, to the next one
        parts = re.split(r'\n  ([A-Za-z0-9_]+)\(', text)
        return dict(zip(parts[1::2], parts[2::2]))

    def test_standard_propagator(self):
        """The coupling, the mass and the width go to madmatrix::denom, and the
        wavefunction is denom times the numerator: no cId, nothing declared in
        denominator precision and cast down afterwards."""
        routines = self.routines([(('FFV2',), [], 3),         # Z
                                  (('FFV1',), ['P0'], 3)])    # photon
        for name in ('FFV2_3', 'FFV1P0_3'):
            body = routines[name]
            self.assertIn('const cxtype_amp_sv denom = '
                          'madmatrix::denom( Ccoeff, COUP, dP3, dM3, dW3 );', body, name)
            self.assertIn('wV3[0] = denom * ', body, name)
            for old in ('cxtype_denom_sv denom', 'cId',
                        'static_cast<cxtype_amp_sv>(denom)'):
                self.assertNotIn(old, body, name)

    def test_spacelike_width_dropped(self):
        """By default (aloha.t_channel_width False) the width of a propagator
        is kept on the timelike lanes only, as the Fortran routines do event by
        event: madmatrix::denom_timelike, with the coupling or without it."""
        routines = self.routines([(('FFV2',), [], 3), (('FFV2', 'FFV4'), [], 3)],
                                 t_channel_width=False)
        self.assertIn('const cxtype_amp_sv denom = madmatrix::denom_timelike'
                      '( Ccoeff, COUP, dP3, dM3, dW3 );', routines['FFV2_3'])
        self.assertIn('const cxtype_amp_sv denom = madmatrix::denom_timelike'
                      '( dP3, dM3, dW3 );', routines['FFV2_4_3'])
        for body in routines.values():
            self.assertNotIn('madmatrix::denom(', body)

    def test_assembled_routine(self):
        """The Z coupling to fermions is assembled from FFV2 and FFV4: the two
        couplings multiply their own terms, and madmatrix::denom only gets the
        momentum, the mass and the width."""
        routines = self.routines([(('FFV2', 'FFV4'), [], 3),
                                  (('FFV2', 'FFV4'), [], 1)])
        body = routines['FFV2_4_3']
        self.assertIn('const cxtype_amp_sv denom = madmatrix::denom( dP3, dM3, dW3 );', body)
        self.assertIn('Ccoeff1 * static_cast<cxtype_amp_sv>( COUP1 )', body)
        self.assertIn('Ccoeff2 * static_cast<cxtype_amp_sv>( COUP2 )', body)
        self.assertIn('const cxtype_amp_sv denom = madmatrix::denom( dP1, dM1, dW1 );',
                      routines['FFV2_4_1'])
        # the two structures alone keep their coupling in the propagator
        self.assertIn('madmatrix::denom( Ccoeff, COUP, dP3, dM3, dW3 )', routines['FFV2_3'])

    def test_complex_mass_scheme(self):
        """The mass is a cxtype that carries the width: madmatrix::denom gets it
        and no width, with the coupling or without it."""
        routines = self.routines([(('FFV2',), [], 3), (('FFV2', 'FFV4'), [], 3)],
                                 complex_mass=True)
        body = routines['FFV2_3']
        self.assertIn('const cxtype & M3', body)
        self.assertIn('const cxtype_amp_sv denom = '
                      'madmatrix::denom( Ccoeff, COUP, dP3, M3 );', body)
        self.assertIn('const cxtype_amp_sv denom = madmatrix::denom( dP3, M3 );',
                      routines['FFV2_4_3'])
        for name in ('FFV2_3', 'FFV2_4_3'):
            self.assertNotIn('W3', routines[name], name)
        # 1/M^2 of the unitary propagator is complex too (a cxtype has no
        # comparison with a double, and does not fit in a fptype_amp)
        self.assertIn('const cxtype_amp OM3 = ( M3.real() != 0. || M3.imag() != 0. ? '
                      'static_cast<cxtype_amp>( cxtype( 1. ) / ( M3 * M3 ) ) : cxtype_amp( 0. ) );',
                      body)
        self.assertNotIn('fptype_amp OM3', body)

    def test_axial_gauge_custom_denominator(self):
        """In axial gauge a massless vector has the custom propagator
        [-g + q n' + n' q] / q^2, n' = n/(n.q) (1PS): its denominator q^2 does
        not go through madmatrix::denom. It is a TMP built from the double
        momenta, cast down: coupling and division at vertex precision. n' is built lane by
        lane from the momentum, before any use."""
        routines = self.routines([(('VVV1',), ['P0'], 1), (('FFV1',), ['P0'], 3)],
                                 gauge=2)
        for name, leg in (('VVV1P0_1', 1), ('FFV1P0_3', 3)):
            body = routines[name]
            self.assertNotIn('madmatrix::denom', body, name)
            found = re.search(
                r'const cxtype_amp_sv denom = static_cast<fptype_amp>\( Ccoeff \) \* COUP'
                r' / fpamp_of_mom\( (dTMP\d+) \);', body)
            self.assertTrue(found, name)
            for tmp in found.groups():
                self.assertIn('const fptype_denom_sv %s = ' % tmp, body, name)
            # the reference vector: declared, built with fpternary (no branch
            # on a SIMD vector), then used
            declared = body.index('fptype_amp_sv PSN%d[4];' % leg)
            self.assertIn('PSN%d[3] = fpternary( psnQ > 0.f, -P%d[3] / psnQsafe, -PSN%d[0] );'
                          % (leg, leg, leg), body, name)
            self.assertLess(declared, body.index('* PSN%d[' % leg), name)
            self.assertNotIn('PBar', body, name)

    def test_polarised_propagator_denominator(self):
        """The polarised propagators of a massive vector ('w+{0}', 'w+{T}',
        'w+{A}', ...: the P1L, P1T, P1A, ... forms of aloha/create_aloha.py)
        carry a custom denominator with the pole q^2 - M^2 + i M Gamma. It is
        written by write_obj like every other expression (cI, one), not by
        str(), which printed the Python literal '(-0+1j)' and did not
        compile. Like the standard pole, it is evaluated in denominator
        precision, from the momenta, dM and dW, and cast down before the
        division."""
        routines = self.routines([(('FFV2',), ['P1L'], 3),
                                  (('FFV2',), ['P1T'], 3),
                                  (('FFV2',), ['P1A'], 3)])
        for name in ('FFV2P1L_3', 'FFV2P1T_3', 'FFV2P1A_3'):
            body = routines[name]
            self.assertNotIn('1j', body, name)
            self.assertNotIn('madmatrix::denom', body, name)
            found = re.search(
                r'const cxtype_amp_sv denom = static_cast<fptype_amp>\( Ccoeff \) \* COUP'
                r' / static_cast<cxtype_amp_sv>\( (.*) \);', body)
            self.assertTrue(found, name)
            denominator = found.group(1)
            for piece in ('cxsmpl<fptype_denom>(0., 1.)', 'dP3[0]', 'dM3', 'dW3'):
                self.assertIn(piece, denominator, name)
            self.assertIsNone(re.search(r'\b(?:TMP\d+|M3|W3)\b', denominator), name)

    def test_unitary_polarised_momentum_tmps(self):
        """Unitary gauge: the momenta-only temporaries of a polarised
        propagator ({A} reads q^2-M^2) come from the FP64 momenta."""
        body = self.routines([(('FFV2',), ['P1A'], 3)])['FFV2P1A_3']
        found = re.search(r'const fptype_denom_sv (dTMP\d+) = \( dP3\[0\] \* dP3\[0\]', body)
        self.assertTrue(found)
        self.assertIn('= fpamp_of_mom( %s );' % found.group(1), body)

    def test_fd_polarised_propagator(self):
        """FD gauge: a polarised propagator ('w+{0}' decayed further) is the
        ordinary FD routine -- massless-type numerator, standard pole -- whose
        final FD projector is replaced by the projection on the requested
        piece (aloha_writers.FD_POLARIZED_PROPAGATORS), for the vector routine
        and for its Goldstone companion alike. The unpolarised routine keeps
        the full projector."""
        routines = self.routines([(('FFV2',), [], 3),
                                  (('FFV2',), ['P1L'], 3), (('FFS3',), ['P1L'], 3),
                                  (('FFV2',), ['P1T'], 3), (('FFV2',), ['P1TR'], 3),
                                  (('FFV2',), ['P1TL'], 3), (('FFV2',), ['P1A'], 3),
                                  (('FFV2',), ['P1S'], 3), (('FFV2',), ['P1LS'], 3)],
                                 gauge=3)
        self.assertIn('FDJS1', routines['FFV2_3'])
        expected = {'FFV2P1L_3': ['wV3[4] = FDI * FDC;'],
                    'FFS3P1L_3': ['wS3[4] = FDI * FDC;'],
                    'FFV2P1T_3': ['wV3[1] = FDT1;'],
                    'FFV2P1TR_3': ['wV3[1] = ( FDT1 + FDI * FDX1 )'],
                    'FFV2P1TL_3': ['wV3[1] = ( FDT1 - FDI * FDX1 )'],
                    'FFV2P1A_3': ['const fptype_sv FDA = ', '* FDA ) * FDNW'],
                    'FFV2P1S_3': ['const cxtype_sv FDS = ', '-M3 * W3'],
                    'FFV2P1LS_3': ['* FDC + ( FDN[0] * FDNW ) * FDS',
                                   'wV3[4] = FDI * FDC;']}
        for name, pieces in expected.items():
            body = routines[name]
            # the ordinary FD wavefunction: standard pole, full gauge direction
            self.assertIn('madmatrix::denom(', body, name)
            self.assertIn('define_gauge_dir( FDQ, FDN );', body, name)
            self.assertNotIn('FDJS', body, name)
            self.assertNotIn('EPS', body, name)
            for piece in pieces:
                self.assertIn(piece, body, name)
            # a line at rest gets its helicity axis pinned to +z, lane by lane,
            # before the gauge direction is built
            pin = body.index('FDQ[3] = cxmake( fpternary(')
            self.assertLess(pin, body.index('define_gauge_dir( FDQ, FDN );'), name)
            self.assertIn('FDQ[0].real() * 0 + 1e-15f', body, name)
        # only the temporaries a piece reads are written
        for name in ('FFV2P1T_3', 'FFV2P1TR_3', 'FFV2P1TL_3'):
            self.assertNotIn('FDNW', routines[name], name)
        # M^2-q^2 from the FP64 momenta and mass: FP32 cancels near the pole
        for name in ('FFV2P1A_3', 'FFV2P1S_3', 'FFV2P1LS_3'):
            self.assertIn('FDM2Q2 = fpamp_of_mom( dM3 * dM3 - ( dP3[0] * dP3[0]', routines[name], name)
            self.assertNotIn('FDQ2', routines[name], name)
        for name in ('FFV2P1T_3', 'FFV2P1A_3', 'FFV2P1S_3'):
            self.assertNotIn('FDI', routines[name], name)
        # the unpolarised routine keeps its axis as it is
        self.assertNotIn('fpternary', routines['FFV2_3'])

    def test_fd_unitary_only_propagator_refused(self):
        """{G}, {H}, {Q}, {W} are pieces of the unitary-gauge numerator: in the
        FD gauge ALOHA refuses them rather than projecting the unitary
        numerator on the FD gauge (what it did before, the Fortran standalone
        then crashing), whatever path the routine is asked from."""
        import aloha
        for tag in ('P1G', 'P1H', 'P1Q', 'P1W'):
            self.assertRaises(aloha.ALOHAERROR,
                              lambda: self.routines([(('FFV2',), [tag], 3)], gauge=3))

class TestConjugateOfExternalParameter(unittest.TestCase):
    """External parameters are declared as real numbers, also those of
    type='complex' in the UFO model, and the conj of cxsmpl takes no real."""

    @staticmethod
    def converter(running=(), wanted_couplings=()):
        """The converter of a model with a complex-typed external mdl_y, which
        the terms of running evolve (running.py)"""
        from madgraph.core import base_objects
        from madmatrix.model_handling import MadMatrixUFOModelConverter
        variable = base_objects.ModelVariable
        # as the import of a model writes it
        dependence = ('y',) if running else ()
        external = base_objects.ParamCardVariable('mdl_y', 0.1, 'YUK', [1, 1])
        external.type = 'complex'
        model = base_objects.Model()
        model.set('name', 'conj_external')
        model.set('parameters', {
            ('external',): [external],
            dependence: [variable('mdl_conjg__y', ' complexconjugate(mdl_y) ', 'complex'),
                         variable('mdl_z', 'complex(1,2)*mdl_y', 'complex'),
                         variable('mdl_conjg__z', ' complexconjugate(mdl_z) ', 'complex')]})
        model.set('couplings', {
            dependence: [variable('GC_1', 'complexconjugate(mdl_y)*complexconjugate(mdl_z)',
                                  'complex')]})
        if running:
            model['running_elements'] = list(running)
        return MadMatrixUFOModelConverter(model, '.', wanted_couplings=list(wanted_couplings))

    def test_conj_only_of_complex_parameters(self):
        converter = self.converter()
        self.assertIn('double mdl_y;', converter.write_parameters(converter.params_indep))
        lines = converter.write_set_parameters(converter.params_indep)
        self.assertIn('mdl_conjg__y = mdl_y;', lines)
        self.assertIn('mdl_conjg__z = conj( mdl_z );', lines)
        self.assertIn('GC_1 = mdl_y * conj( mdl_z );',
                      converter.write_set_parameters(converter.coups_indep))

    def test_conj_of_running_parameter(self):
        """What depends on a parameter that runs is written per event"""
        from types import SimpleNamespace

        class RunObject(SimpleNamespace):
            def __str__(self):
                return self.name

        y, g_s = RunObject(name='y', lhablock='YUK'), RunObject(name='aS', lhablock=None)
        running = [SimpleNamespace(value='-1.', run_objects=[[y, y, g_s]])]
        converter = self.converter(running)
        self.assertIn('mdl_conjg__y', [p.name for p in converter.params_dep])
        lines = converter.write_dependent_assignments(converter.params_dep)
        self.assertIn('mdl_conjg__y = mdl_y;', lines)
        self.assertIn('mdl_conjg__z = conj( mdl_z );', lines)
        converter = self.converter(running, ['GC_1'])
        lines = converter.write_dependent_assignments(list(converter.coups_dep.values()))
        self.assertIn('GC_1 = mdl_y * conj( mdl_z );', lines)


class TestCustomPropagatorParameters(unittest.TestCase):
    """A custom propagator reads its extra model parameters as routine
    arguments, so they are runtime parameters like masses and widths."""

    def test_parameters_by_propagator(self):
        from types import SimpleNamespace
        from madmatrix.model_handling import custom_propagator_parameters
        denominator = "(P('mu', id) * P('mu', id) - Mass(id) * Mass(id) + complex(0,1) * Mass(id) * Width(id))**2"
        model = SimpleNamespace(
            all_parameters=[SimpleNamespace(name=name) for name in ('MZ', 'WZ', 'dWZ', 'dWW', 'cHl3')],
            all_propagators=[
                SimpleNamespace(name='V1', numerator='- Metric(1, 2)', denominator=denominator),
                SimpleNamespace(name='Z1', numerator='- Metric(1, 2) * complex(0,1) * Mass(id) * dWZ',
                                denominator=denominator),
                SimpleNamespace(name='X1', numerator='dWW * cHl3 * Identity(1, 2)', denominator=denominator)])
        self.assertEqual(custom_propagator_parameters(model), {'Z1': ['dWZ'], 'X1': ['cHl3', 'dWW']})

    def test_model_without_propagators(self):
        from types import SimpleNamespace
        from madmatrix.model_handling import custom_propagator_parameters
        model = SimpleNamespace(all_parameters=[SimpleNamespace(name='MZ')])
        self.assertEqual(custom_propagator_parameters(model), {})


class TestNoHardcodedParameters(unittest.TestCase):
    """Model parameters are always read at runtime (#226): no template brings
    back the hardcoded-parameter build or its device-side parameter pointer."""

    def test_templates(self):
        import os
        from madgraph import MG5DIR
        removed = ('MADMATRIX_HARDCODE_PARAM', 'HRDCOD', 'Parameters::current', '%(hardcoded')
        for root in ('madgraph/iolibs/template_files/madmatrix', 'aloha/template_files/madmatrix'):
            for dirpath, _, filenames in os.walk(os.path.join(MG5DIR, root)):
                for filename in filenames:
                    path = os.path.join(dirpath, filename)
                    with open(path, errors='replace') as template:
                        text = template.read()
                    for token in removed:
                        if token == 'HRDCOD' and filename == 'madmatrix.mk':
                            continue # Rejects HRDCOD=1 with an actionable error.
                        self.assertNotIn(token, text, path)

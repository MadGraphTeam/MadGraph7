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
"""Phase-04 contracts for MadMatrix NLO real-amplitude offloading.

The expected failures are the red tests for Phase 04.01.  They intentionally
describe interfaces which do not exist at the Phase-04.00 reference checkpoint.
Remove each ``expectedFailure`` only when its complete contract is implemented.
"""

from __future__ import absolute_import

import json
import ctypes
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from madgraph import MG5DIR
from madgraph.core import base_objects
from madgraph.fks import fks_common
from madgraph.interface import amcatnlo_run_interface
from madgraph.iolibs import export_fks
from madgraph.various import banner
from madmatrix import output as madmatrix_output


MANIFEST_TOP_LEVEL_KEYS = {
    'version',
    'library_model',
    'process_id',
    'nexternal',
    'split_order_names',
    'global_squared_orders',
    'real_matrix_elements',
    'fks_rows',
}

MANIFEST_REAL_ME_KEYS = {
    'id',
    'library_process_id',
    'local_flavours',
    'local_squared_orders',
    'running',
    'backend_capabilities',
    'process_fingerprint',
    'diagram_count',
    'channel_diagrams',
}

MANIFEST_FKS_ROW_KEYS = {
    'fks_row',
    'topology',
    'real_me_id',
    'fortran_flavour_index',
    'madmatrix_flavour_index',
    'pdgs',
    'local_to_global',
    'identity',
}


class TestNLORealOffloadContract(unittest.TestCase):
    """Freeze the Python, generated-adapter, and UMAMI extension contracts."""

    def test_phase00_reference_fixtures_are_complete(self):
        """The committed baseline identifies all selected points and rows."""

        input_dir = os.path.join(MG5DIR, 'tests', 'input_files')
        with open(os.path.join(
                input_dir, 'nlo_real_amplitudes_oracle.json')) as stream:
            amplitudes = json.load(stream)
        metadata = amplitudes['metadata']
        self.assertEqual(metadata['phase'], '04.00')
        self.assertEqual(metadata['point_count'], 16)
        self.assertEqual(
            metadata['source_commit'],
            'bd512c29939ca0fd6f92e73453ba965b5745d005')
        for case in amplitudes['cases'].values():
            self.assertEqual(len(case['points']), metadata['point_count'])
            self.assertEqual(
                case['selected_rows'],
                list(range(1, len(case['selected_rows']) + 1)))
            self.assertEqual(
                len(case['records']),
                len(case['points']) * len(case['selected_rows']))
            self.assertEqual(
                len(set((record['point'], record['fks_row'])
                        for record in case['records'])),
                len(case['records']))

        with open(os.path.join(
                input_dir, 'nlo_real_workflow_reference.json')) as stream:
            workflow = json.load(stream)
        self.assertEqual(workflow['metadata']['phase'], '04.00')
        self.assertEqual(workflow['metadata']['source_commit'],
                         metadata['source_commit'])
        self.assertEqual(workflow['fixed_order']['executable'],
                         'madevent_mintFO')
        self.assertEqual(workflow['mint_event_path']['executable'],
                         'madevent_mintMC')
        self.assertEqual(
            workflow['mint_event_path']['input']['vector_size'], 1)
        for key in ('fixed_order', 'mint_event_path'):
            result = workflow[key]['result']
            self.assertTrue(math.isfinite(result['cross_section']))
            self.assertTrue(math.isfinite(result['uncertainty']))
            self.assertNotEqual(result['cross_section'], 0.)

    @staticmethod
    def _umami_headers():
        return [
            os.path.join(
                MG5DIR, 'madgraph', 'iolibs', 'template_files', 'madmatrix',
                'umami.h'),
            os.path.join(
                MG5DIR, 'madspace', 'include', 'madspace', 'umami.h'),
            os.path.join(
                MG5DIR, 'madgraph', 'iolibs', 'template_files', 'mg7', 'api.h'),
        ]

    def test_generated_and_public_umami_headers_are_synchronized(self):
        """MadSpace and generated process libraries must use one ABI."""

        generated, public, native = self._umami_headers()
        with open(generated, 'rb') as stream:
            generated_text = stream.read()
        with open(public, 'rb') as stream:
            public_text = stream.read()
        self.assertEqual(generated_text, public_text)
        with open(native, 'rb') as stream:
            self.assertEqual(stream.read(), public_text)

    def test_nlo_full_order_tables_leave_lo_selection_unchanged(self):
        from madmatrix.model_handling import OneProcessExporterMadMatrix
        table = dict(sqsoindex=[[0, 1], [1, 2]],
                     names=['QCD=4', 'QCD=2 QED=2', 'QED=4'],
                     chosen=[False, True, False])
        lo = object.__new__(OneProcessExporterMadMatrix)
        nlo = object.__new__(OneProcessExporterMadMatrix)
        for exporter, full_block in ((lo, False), (nlo, True)):
            exporter.matrix_elements = [object()]
            exporter.nlo_real_order_blocks = full_block
        with patch('madgraph.iolibs.export_v4.split_order_tables', return_value=table):
            self.assertIn('{ false, true, false }', lo.get_sqso_table_lines())
            self.assertIn('{ true, true, true }', nlo.get_sqso_table_lines())
            self.assertEqual(table['chosen'], [False, True, False])
            self.assertIn('{ false, true, false }', lo.get_sqso_table_lines())

    @unittest.skipUnless(shutil.which('g++'), 'requires a C++ compiler')
    def test_fortran_provider_reports_real_extensions_unsupported(self):
        stub = r"""
#pragma once
#include <vector>
struct Parameters {
  double aS = 0.118;
  bool setParameterByName(const char*, double, double) { return false; }
  bool getParameterByName(const char*, double*, double*) { return false; }
};
struct CPPProcess {
  static constexpr int nexternal=2, ndiagrams=1, ncomb=1;
  Parameters params;
  std::vector<double*> momenta;
  std::vector<double> masses{0.,0.};
  explicit CPPProcess(const char*) {}
  std::vector<double*>& getMomenta() { return momenta; }
  const std::vector<double>& getMasses() { return masses; }
  Parameters& getParameters() { return params; }
  void refreshMasses() {}
  double sigmaKin(int) { return 1.; }
  const double* getAmp2() { static const double a[1]={1.}; return a; }
};
"""
        check = r"""
#include "api.h"
int main() {
  int value=0, count=0;
  const bool* supported=nullptr;
  if(umami_get_meta(UMAMI_META_ABI_MAJOR_VERSION,&value)!=UMAMI_SUCCESS || value!=UMAMI_MAJOR_VERSION) return 1;
  if(umami_get_meta(UMAMI_META_ABI_MINOR_VERSION,&value)!=UMAMI_SUCCESS || value!=UMAMI_MINOR_VERSION) return 2;
  if(umami_supported_inputs(&supported,&count)!=UMAMI_SUCCESS || count!=UMAMI_INPUT_KEY_COUNT) return 3;
  if(supported[UMAMI_IN_G_EW] || supported[UMAMI_IN_G_STRONG]) return 4;
  if(umami_supported_outputs(&supported,&count)!=UMAMI_SUCCESS || count!=UMAMI_OUTPUT_KEY_COUNT || supported[UMAMI_OUT_SQUARED_ORDERS]) return 5;
  double p[8]={}, output=0.;
  const void* inputs[]={p}; void* outputs[]={&output};
  UmamiInputKey input=UMAMI_IN_MOMENTA; UmamiOutputKey key=UMAMI_OUT_SQUARED_ORDERS;
  if(umami_matrix_element(nullptr,0,0,0,1,&input,inputs,1,&key,outputs)!=UMAMI_ERROR_UNSUPPORTED_OUTPUT) return 6;
  input=UMAMI_IN_G_EW;
  if(umami_matrix_element(nullptr,0,0,0,1,&input,inputs,0,nullptr,nullptr)!=UMAMI_ERROR_UNSUPPORTED_INPUT) return 7;
  return 0;
}
"""
        with tempfile.TemporaryDirectory(prefix='nlo-fortran-abi-') as work:
            work = Path(work)
            template = Path(MG5DIR) / 'madgraph/iolibs/template_files/mg7'
            (work / 'CPPProcess.h').write_text(stub)
            (work / 'check.cc').write_text(check)
            shutil.copyfile(template / 'api.h', work / 'api.h')
            shutil.copyfile(template / 'api.cpp', work / 'api.cpp')
            subprocess.check_call([shutil.which('g++'), '-std=c++20',
                str(work / 'api.cpp'), str(work / 'check.cc'), '-o', str(work / 'check')])
            subprocess.check_call([str(work / 'check')])

    def test_lo_and_nlo_real_exporters_are_factory_selected(self):
        """LO and NLO own distinct lifecycles without duplicating selection."""

        registry = madmatrix_output.MADMATRIX_EXPORTER_REGISTRY
        lo_exporter = registry['lo']
        nlo_exporter = registry['nlo_real']
        self.assertIs(lo_exporter,
                      madmatrix_output.ProcessExporterMadMatrix)
        self.assertIs(nlo_exporter,
                      madmatrix_output.ProcessExporterMadMatrixNLOReal)
        self.assertIsNot(lo_exporter, nlo_exporter)
        self.assertIs(
            madmatrix_output.MadMatrixExporterFactory.get_exporter_class('lo'),
            lo_exporter)
        self.assertIs(
            madmatrix_output.MadMatrixExporterFactory.get_exporter_class(
                'nlo_real'),
            nlo_exporter)

    def test_zero_widths_are_those_of_the_compiled_card(self):
        """u u~ > z e+ e- t t~: without the mixed expansion treatcards keeps
        the width of the Z (zero_nlo_widths), and so must the libraries."""
        particles = {2: ('ZERO', 3), 23: ('mdl_WZ', 1), 11: ('ZERO', 1),
                     6: ('mdl_WT', 3)}

        class Model(object):
            @staticmethod
            def get_particle(pdg):
                width, color = particles[abs(pdg)]
                return {'width': width, 'color': color}

        legs = [{'id': pdg} for pdg in (2, -2, 23, -11, 11, 6, -6)]
        matrix_element = {'processes': [{'model': Model(),
                                         'legs_with_decays': legs}]}
        for options, expected in (({}, {'mdl_WZ', 'mdl_WT'}),
                                  ({'nlo_mixed_expansion': True},
                                   {'mdl_WZ', 'mdl_WT'}),
                                  ({'nlo_mixed_expansion': False}, {'mdl_WT'})):
            exporter = object.__new__(
                madmatrix_output.ProcessExporterMadMatrixNLOReal)
            exporter.opt, writer = options, type('Writer', (), {})()
            exporter.use_flavor_mask = False
            with patch.object(exporter, 'check_spins', create=True), \
                    patch.object(exporter, 'check_split_orders', create=True), \
                    patch.object(exporter, 'oneprocessclass', create=True):
                exporter._configure_nlo_process_exporter(matrix_element, writer)
            self.assertEqual(writer.zero_width_parameters, expected, options)

    def test_nlo_real_manifest_schema_is_versioned(self):
        """The generated row/ME/order map has a stable first-version schema."""

        self.assertEqual(madmatrix_output.NLO_REAL_MANIFEST_VERSION, 4)
        self.assertEqual(
            set(madmatrix_output.NLO_REAL_MANIFEST_TOP_LEVEL_KEYS),
            MANIFEST_TOP_LEVEL_KEYS)
        self.assertEqual(
            set(madmatrix_output.NLO_REAL_MANIFEST_REAL_ME_KEYS),
            MANIFEST_REAL_ME_KEYS)
        self.assertEqual(
            set(madmatrix_output.NLO_REAL_MANIFEST_FKS_ROW_KEYS),
            MANIFEST_FKS_ROW_KEYS)

    def test_nlo_real_manifest_rows_match_library_flavours(self):
        """Output refuses a physical row whose flavour row in the real library
        has other PDGs, an index out of range or no real at all."""

        def manifest(**row_changes):
            row = {'fks_row': 3, 'real_me_id': 1, 'fortran_flavour_index': 2,
                   'madmatrix_flavour_index': 1, 'pdgs': [2, -2, 11, -11, 21]}
            row.update(row_changes)
            return {'process_id': 'P0_QQx_emep', 'fks_rows': [row],
                    'real_matrix_elements': [{
                        'id': 1, 'library_process_id': 'PMM_B1_R1',
                        'local_flavours': [[1, -1, 11, -11, 21],
                                           [2, -2, 11, -11, 21]]}]}

        check = madmatrix_output.ProcessExporterMadMatrixNLOReal.\
            check_manifest_rows
        check(manifest())
        for changes in ({'pdgs': [1, -1, 11, -11, 21]},
                        {'madmatrix_flavour_index': 2,
                         'fortran_flavour_index': 3},
                        {'fortran_flavour_index': 1},
                        {'real_me_id': 2}):
            with self.subTest(**changes):
                self.assertRaises(RuntimeError, check, manifest(**changes))

    def test_output_refuses_reals_that_follow_the_event_scales(self):
        """A real ME is evaluated with the parameters that running.py evolves
        to the extra scale of each event (real_running_blocks), and refused
        at output when it follows the scales of the event in a way the
        MadMatrix matrix elements do not: through MU_R or mu', or with a
        form of running they do not evaluate (x3, a parameter running with
        G**3)."""
        from types import SimpleNamespace
        from madgraph import MadMatrixRefusal
        import madgraph.models.import_ufo as import_ufo
        model = import_ufo.import_model(os.path.join(
            MG5DIR, 'tests', 'input_files', 'SMEFTatNLO_running-4f'))
        process = SimpleNamespace(get={'model': model, 'split_orders': []}.get,
                                  base_string=lambda: 'u u~ > t t~ g')

        def blocks(couplings, masses=()):
            matrix_element = SimpleNamespace(
                get=lambda key: [process],
                get_used_couplings=lambda: [[coupling] for coupling in couplings],
                get_all_wavefunctions=lambda: [{'mass': mass, 'width': 'ZERO'}
                                               for mass in masses])
            return madmatrix_output.ProcessExporterMadMatrixNLOReal.\
                real_running_blocks(matrix_element, 'PMM_B1_R1')

        # GC_31 = i (cQq11 + cQq13) / Lambda^2, GC_11 the strong coupling
        self.assertEqual([block.scale_block for block in blocks(['GC_11', 'GC_31'])],
                         ['dim64f'] * 2)
        self.assertEqual(blocks(['GC_11']), [])
        mu_r = model['couplings'][('aS', 'MU_R')][0].name
        for couplings, masses, reason in ((['GC_11', '-' + mu_r], (), mu_r),
                                          (['GC_31'], ['mdl_muprime__exp__2'],
                                           'mdl_muprime__exp__2')):
            with self.subTest(reason=reason):
                self.assertRaisesRegex(
                    MadMatrixRefusal, 'NLO real PMM_B1_R1 depends on the scales of the '
                    'event through %s, ' % reason,
                    blocks, couplings, masses)
        elements = model['running_elements']
        ufo = dict((p.name, p) for element in elements
                   for objects in element.run_objects for p in objects)
        g = SimpleNamespace(name='G')
        try:
            model['running_elements'] = [SimpleNamespace(value='1.', run_objects=[
                [ufo['cQq11'], ufo['cQq13'], g, g, g]])]
            model.cache_scale_dependent_parameters = None
            self.assertRaisesRegex(
                MadMatrixRefusal, 'NLO real PMM_B1_R1: running.py evolves .* which '
                'MadMatrix does not evaluate',
                blocks, ['GC_31'])
        finally:
            model['running_elements'] = elements
            model.cache_scale_dependent_parameters = None

    def test_umami_declares_direct_g_and_squared_order_output(self):
        """The ABI extension appends all keys required by the NLO adapter."""

        required = (
            'UMAMI_META_ABI_MAJOR_VERSION',
            'UMAMI_META_ABI_MINOR_VERSION',
            'UMAMI_META_PROCESS_FINGERPRINT',
            'UMAMI_META_SQUARED_ORDER_COUNT',
            'UMAMI_IN_G_STRONG',
            'UMAMI_OUT_SQUARED_ORDERS',
        )
        for path in self._umami_headers():
            with open(path) as stream:
                header = stream.read()
            self.assertRegex(
                header, r'#define\s+UMAMI_MINOR_VERSION\s+6\b')
            for symbol in required:
                self.assertIn(symbol, header)

    @unittest.skipUnless(shutil.which('gcc'), 'requires a C11 compiler')
    def test_umami_extensions_preserve_upstream_numeric_keys(self):
        """Appended NLO keys must never alias released minor-version3 keys."""
        source = '''#include "umami.h"
_Static_assert(UMAMI_IN_PARTICLE_COUNT==9,"upstream inputs");
_Static_assert(UMAMI_IN_BEAM_INDEX==14,"upstream inputs");
_Static_assert(UMAMI_IN_RANDOM_FLAVOR==15,"released flavour input");
_Static_assert(UMAMI_IN_PARTON_DENSITIES==16,"released PDF input");
_Static_assert(UMAMI_IN_G_STRONG==17,"NLO input");
_Static_assert(UMAMI_OUT_CUT==6,"upstream outputs");
_Static_assert(UMAMI_OUT_MATRIX_ELEMENT_RATIO==12,"upstream outputs");
_Static_assert(UMAMI_OUT_FLAVOR_INDEX==13,"released flavour output");
_Static_assert(UMAMI_OUT_SQUARED_ORDERS==14,"NLO output");
_Static_assert(UMAMI_IN_G_EW==18,"optional EW coupling");
_Static_assert(UMAMI_META_SQUARED_ORDER_POWERS==10,"coupling powers");
_Static_assert(UMAMI_MINOR_VERSION==6,"additive ABI");
_Static_assert(UMAMI_META_SQUARED_ORDER_SELECTED==17,"released 1.5 metadata");
_Static_assert(UMAMI_META_EW_SUDAKOV_INTERFERENCE_COUNT==18,"madspace-fks metadata");
_Static_assert(UMAMI_IN_SPIN_LEGS==19,"madspace-fks inputs");
_Static_assert(UMAMI_IN_SPIN_VECTORS==20,"madspace-fks inputs");
_Static_assert(UMAMI_OUT_COLOR_CORRELATED==15,"madspace-fks outputs");
_Static_assert(UMAMI_OUT_SPIN_CORRELATED==16,"madspace-fks outputs");
_Static_assert(UMAMI_OUT_LOOP==17,"madspace-fks outputs");
_Static_assert(UMAMI_OUT_EW_SUDAKOV_DIAGONAL==18,"madspace-fks outputs");
_Static_assert(UMAMI_OUT_EW_SUDAKOV_LO2==19,"madspace-fks outputs");
_Static_assert(UMAMI_OUT_EW_SUDAKOV_DERIVATIVES==20,"madspace-fks outputs");
_Static_assert(UMAMI_OUT_EW_SUDAKOV_INTERFERENCE==21,"madspace-fks outputs");
_Static_assert(UMAMI_OUT_COLOR_FLOW_WEIGHTS==22,"madspace-fks outputs");
_Static_assert(UMAMI_META_AMPLITUDE_ORDER_COUNT==19,"1.6 draft Born metadata");
_Static_assert(UMAMI_META_COLOR_LINK_COUNT==23,"1.6 draft Born metadata");
_Static_assert(UMAMI_META_COLOR_BASIS==27,"1.6 draft Born metadata");
_Static_assert(UMAMI_META_EW_SUDAKOV_INTERFERENCES==28,"1.6 draft Sudakov metadata");
_Static_assert(UMAMI_META_PARAMETER_DERIVATIVES==29,"1.6 draft derivative metadata");
_Static_assert(UMAMI_IN_G_STRONG_EXTRA_SCALE==21,"running.py extra scale");
_Static_assert(UMAMI_IN_EXTRA_SCALE==22,"running.py extra scale itself");
_Static_assert(UMAMI_INPUT_KEY_COUNT==23,"1.6 draft inputs");
_Static_assert(UMAMI_OUT_HELICITY_MATRIX_ELEMENTS==23,"1.6 draft Born outputs");
_Static_assert(UMAMI_OUT_HELICITY_FLIP==24,"1.6 draft Born outputs");
_Static_assert(UMAMI_OUT_COLOR_AMPLITUDES==25,"1.6 draft Born outputs");
_Static_assert(UMAMI_OUT_MATRIX_ELEMENT_DERIVATIVE==26,"1.6 draft derivative outputs");
_Static_assert(UMAMI_OUT_SQUARED_ORDERS_DERIVATIVE==27,"1.6 draft derivative outputs");
_Static_assert(UMAMI_OUT_EW_SUDAKOV_DERIVATIVE==28,"1.6 draft Sudakov outputs");
_Static_assert(UMAMI_OUT_LOOP_ACCURACY==29,"1.6 draft loop outputs");
_Static_assert(UMAMI_OUT_LOOP_RETURN_CODE==30,"1.6 draft loop outputs");
_Static_assert(UMAMI_OUTPUT_KEY_COUNT==31,"1.6 draft outputs");
'''
        for path in self._umami_headers():
            compiled = subprocess.run(['gcc', '-std=c11', '-x', 'c',
                '-I'+os.path.dirname(path), '-fsyntax-only', '-'],
                input=source.replace('"umami.h"', json.dumps(os.path.basename(path))),
                text=True, capture_output=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)

    @unittest.skipUnless(shutil.which('gcc'), 'requires a C11 compiler')
    def test_fortran_born_loader_uses_the_umami_enumerators(self):
        """The NLO Born loader of libmc_born_support (mc_born_madmatrix.f90)
        and that of the C++ virtual (mc_virtual_madmatrix.f90) repeat the
        UMAMI enumerators they use: each must be the header's."""
        for name, key in (('mc_born_madmatrix.f90', 'out_helicity_flip'),
                          ('mc_virtual_madmatrix.f90', 'out_loop_return_code')):
            with self.subTest(loader=name):
                self._check_loader_enumerators(name, key)

    def _check_loader_enumerators(self, filename, expected):
        path = os.path.join(MG5DIR, 'Template', 'NLO', 'Source', 'BornSupport',
                            filename)
        with open(path) as stream:
            source = re.sub(r'&\s*\n\s*', ' ', stream.read())
        names = {'umami_success': 'UMAMI_SUCCESS',
                 'umami_major': 'UMAMI_MAJOR_VERSION',
                 'umami_minor': 'UMAMI_MINOR_VERSION', 'rtld_now': 'RTLD_NOW'}
        values = {}
        for statement in re.findall(
                r'integer\(c_int\),\s*parameter\s*::([^\n]*)', source):
            for name, value in re.findall(r'(\w+)\s*=\s*(\d+)', statement):
                values[name] = int(value)
        self.assertIn(expected, values)
        asserts = []
        for name, value in sorted(values.items()):
            prefix = name.split('_', 1)[0]
            symbol = names.get(name) or (
                'UMAMI_' + name.upper() if prefix in ('meta', 'in', 'out')
                else None)
            self.assertIsNotNone(symbol, 'unknown constant %s' % name)
            asserts.append('_Static_assert(%s==%d,"%s");' % (symbol, value, name))
        program = '#include <dlfcn.h>\n#include "umami.h"\n' + '\n'.join(asserts)
        for header in self._umami_headers()[:2]:
            compiled = subprocess.run(['gcc', '-std=c11', '-x', 'c',
                '-I'+os.path.dirname(header), '-fsyntax-only', '-'],
                input=program, text=True, capture_output=True)
            self.assertEqual(compiled.returncode, 0, compiled.stderr)

    @unittest.skipUnless(shutil.which('g++'), 'requires a C++ compiler')
    def test_backend_capabilities_do_not_alias_flavour_switch_keys(self):
        """Compile the actual capability functions against the merged header."""
        templates = os.path.join(MG5DIR, 'madgraph', 'iolibs', 'template_files',
                          'madmatrix', 'backend')
        header = self._umami_headers()[0]
        for backend in ('cpu', 'simd', 'gpu'):
            with open(os.path.join(templates, backend, 'umami.cc')) as stream:
                source = stream.read()
            start = source.index('  UmamiStatus umami_supported_inputs(')
            end = source.index('  UmamiStatus umami_initialize(', start)
            functions = source[start:end]
            for orders, ew in ((1, True), (3, True), (1, False)):
                with self.subTest(backend=backend, orders=orders, ew=ew), \
                        tempfile.TemporaryDirectory() as directory:
                    probe = '''#include "umami.h"
#include <array>
struct UmamiOrders { static constexpr bool ewResolved = EW; };
struct ProcessData { static constexpr int nsqampso = ORDERS; };
FUNCTIONS
int main() {
  bool const *inputs, *outputs; int ni, no;
  if(umami_supported_inputs(&inputs,&ni)!=UMAMI_SUCCESS ||
     umami_supported_outputs(&outputs,&no)!=UMAMI_SUCCESS) return 1;
  if(ni!=UMAMI_INPUT_KEY_COUNT || no!=UMAMI_OUTPUT_KEY_COUNT) return 2;
  if(inputs[UMAMI_IN_RANDOM_FLAVOR] || inputs[UMAMI_IN_PARTON_DENSITIES] ||
     outputs[UMAMI_OUT_FLAVOR_INDEX]) return 3;
  if(!inputs[UMAMI_IN_G_STRONG]) return 4;
  if(inputs[UMAMI_IN_G_EW] != EXPECT_EW) return 5;
  if(outputs[UMAMI_OUT_SQUARED_ORDERS] != EXPECT_ORDERS) return 6;
  if(outputs[UMAMI_OUT_GPU_STREAM] != GPU) return 7;
}
'''.replace('FUNCTIONS', functions).replace('ORDERS;', str(orders)+';')
                    probe = probe.replace('= EW;', '= '+str(ew).lower()+';')
                    gpu = backend == 'gpu'
                    probe = probe.replace('EXPECT_EW', str(ew and (not gpu or orders == 1)).lower())
                    probe = probe.replace('EXPECT_ORDERS', str(not gpu or orders == 1).lower())
                    probe = probe.replace('!= GPU)', '!= '+str(gpu).lower()+')')
                    path = os.path.join(directory, 'capabilities.cc')
                    with open(path, 'w') as stream:
                        stream.write(probe)
                    executable = os.path.join(directory, 'capabilities')
                    compiled = subprocess.run([
                        'g++', '-std=c++17', '-I'+os.path.dirname(header),
                        path, '-o', executable], capture_output=True, text=True)
                    self.assertEqual(compiled.returncode, 0, compiled.stderr)
                    result = subprocess.run([executable], capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout+result.stderr)

    def test_generated_nlo_bridge_has_the_frozen_c_abi(self):
        """Fortran calls one exception-safe, dynamically loaded C adapter."""

        path = os.path.join(
            MG5DIR, 'madgraph', 'iolibs', 'template_files', 'madmatrix',
            'nlo_real_bridge.h')
        self.assertTrue(os.path.isfile(path), path)
        with open(path) as stream:
            header = ' '.join(stream.read().split())

        prototypes = (
            r'int\s+mg7_nlo_real_initialize\s*\(\s*void\s*\*\*\s*context\s*,'
            r'\s*const\s+char\s*\*\s*param_card\s*,'
            r'\s*const\s+char\s*\*\s*library_dir\s*,'
            r'\s*const\s+char\s*\*\s*backend\s*\)',
            r'int\s+mg7_nlo_real_evaluate\s*\(\s*void\s*\*\s*context\s*,'
            r'\s*int\s+real_me_id\s*,\s*size_t\s+event_count\s*,'
            r'\s*const\s+double\s*\*\s*momenta\s*,'
            r'\s*const\s+double\s*\*\s*g_strong\s*,'
            r'\s*const\s+int32_t\s*\*\s*flavour\s*,'
            r'\s*double\s*\*\s*squared_orders\s*\)',
            r'int\s+mg7_nlo_real_finalize\s*\(\s*void\s*\*\*\s*context'
            r'\s*\)',
            r'const\s+char\s*\*\s*mg7_nlo_real_last_error\s*\('
            r'\s*void\s*\*\s*context\s*\)',
        )
        for prototype in prototypes:
            self.assertRegex(header, prototype)

    # The UMAMI library of the real ME of a bridge fixture (fixture_directory):
    # squared-order powers QCD 4 and QED 2, in a model whose e is 3. Its
    # umami_matrix_element follows.
    FIXTURE_LIBRARY = '''#include "umami.h"
#include <string>
extern "C" {
UmamiStatus umami_get_parameter(UmamiHandle, const char* name, double* real,
                                double* imag) {
  if (std::string(name) != "umami:ew_reference") return UMAMI_ERROR_UNKNOWN_PARAMETER;
  *real=3.; if (imag) *imag=0.; return UMAMI_SUCCESS;
}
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
UmamiStatus umami_initialize(UmamiHandle* handle, const char*) {
  *handle=reinterpret_cast<void*>(1); return UMAMI_SUCCESS;
}
UmamiStatus umami_free(UmamiHandle) { return UMAMI_SUCCESS; }
'''

    @staticmethod
    def fixture_directory(root, matrix_element, running=None, flavours=((1, -1, 21, 21),)):
        """The P directory of an output with one real ME, PMM_B1_R1, whose
        couplings use the parameters that running.py evolves of the blocks
        of running, its manifest entry (None: an ordinary real): its bridge
        configuration and build fragment, and fixture.cc, the source of its
        library: FIXTURE_LIBRARY with matrix_element."""
        exporter = object.__new__(madmatrix_output.ProcessExporterMadMatrixNLOReal)
        manifest = {'library_model': 'fixture_plus_model', 'nexternal': 4,
                    'split_order_names': ['QCD', 'QED'],
                    'real_matrix_elements': [{
                        'library_process_id': 'PMM_B1_R1',
                        'process_fingerprint': 'fixture',
                        'local_squared_orders': [[4, 2]],
                        'local_flavours': [list(row) for row in flavours],
                        'running': running,
                        'backend_capabilities': {'cuda': not running}}]}
        directory = os.path.join(root, 'SubProcesses', 'P0_fixture')
        os.makedirs(directory)
        exporter._write_bridge_config(manifest, directory)
        exporter._write_nlo_build_fragment(manifest, directory)
        shutil.copy(os.path.join(exporter.madmatrix_templates, 'madmatrix_nlo.mk'),
                    os.path.join(root, 'SubProcesses'))
        process = os.path.join(root, 'SubProcesses', 'PMM_B1_R1')
        os.makedirs(process)
        with open(os.path.join(process, 'makefile'), 'w') as stream:
            stream.write('.PHONY: all commonlib\nall commonlib:\n\t@:\n')
        with open(os.path.join(directory, 'fixture.cc'), 'w') as stream:
            stream.write(TestNLORealOffloadContract.FIXTURE_LIBRARY + matrix_element + '}\n')
        return directory

    def build_bridge(self, directory, fptype, tag, name, value=0):
        """Build the real library of a fixture_directory, with FIXTURE_VALUE
        value, and the bridge for fptype and tag. Returns the make command of
        the bridge and a ctypes handle on a copy of it named name."""
        library = os.path.join(directory,
            'libmadmatrix%s_fixture_plus_model_PMM_B1_R1_scalar_%s.so' % (tag, fptype))
        subprocess.run(['g++', '-std=c++17', '-shared', '-fPIC', '-I.',
                        '-DFIXTURE_VALUE=%d' % value, 'fixture.cc', '-o', library],
                       cwd=directory, check=True, capture_output=True)
        command = ['make', '-f', 'nlo_real_offload.mk', 'nlo_real_bridge',
                   'CXX=g++', 'NLO_REAL_FPTYPE='+fptype,
                   'NLO_REAL_LIBTAG='+tag]
        built = subprocess.run(command, cwd=directory, text=True,
                               capture_output=True)
        self.assertEqual(built.returncode, 0, built.stdout+built.stderr)
        saved = os.path.join(directory, name)
        shutil.copy2(os.path.join(directory, 'libnlo_real_bridge.so'), saved)
        if sys.platform == 'darwin':
            # dyld returns an already loaded image with the same
            # install name (@rpath/libnlo_real_bridge.so) instead of
            # this copy; give each copy its own name and re-sign it.
            # (no longer than the original name: it must fit the header)
            subprocess.run(['install_name_tool', '-id', '@rpath/' + name, saved],
                           check=True, capture_output=True)
            subprocess.run(['codesign', '-f', '-s', '-', saved],
                           check=True, capture_output=True)
        bridge = ctypes.CDLL(saved)
        double_p = ctypes.POINTER(ctypes.c_double)
        bridge.mg7_nlo_real_initialize.argtypes = [
            ctypes.POINTER(ctypes.c_void_p), ctypes.c_char_p,
            ctypes.c_char_p, ctypes.c_char_p]
        bridge.mg7_nlo_real_evaluate.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, double_p, double_p,
            ctypes.POINTER(ctypes.c_int32), double_p]
        bridge.mg7_nlo_real_evaluate_ew.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, double_p, double_p,
            double_p, ctypes.c_double, ctypes.POINTER(ctypes.c_int32), double_p]
        bridge.mg7_nlo_real_set_running.argtypes = [
            ctypes.c_void_p, ctypes.c_double, ctypes.c_int, double_p]
        bridge.mg7_nlo_real_last_error.argtypes = [ctypes.c_void_p]
        bridge.mg7_nlo_real_last_error.restype = ctypes.c_char_p
        bridge.mg7_nlo_real_finalize.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
        return command, bridge

    @unittest.skipUnless(shutil.which('g++') and shutil.which('make'),
                         'requires C++ and make')
    def test_bridge_rebuild_binds_model_precision_and_library_tag(self):
        """Changing build identity must load the newly selected actual DSO."""
        with tempfile.TemporaryDirectory() as root:
            directory = self.fixture_directory(root, '''
UmamiStatus umami_matrix_element(UmamiHandle, size_t, size_t, size_t,
  size_t n_inputs, const UmamiInputKey* keys, const void* const* inputs, size_t,
  const UmamiOutputKey*, void* const* outputs) {
  if (n_inputs==4 && (keys[1]!=UMAMI_IN_G_STRONG || keys[3]!=UMAMI_IN_G_EW ||
      *static_cast<const double*>(inputs[1])!=1. || *static_cast<const double*>(inputs[3])!=1.))
    return UMAMI_ERROR;
  *static_cast<double*>(outputs[0])=FIXTURE_VALUE; return UMAMI_SUCCESS;
}
''')
            for iteration, (fptype, tag, value) in enumerate((
                    ('d', '_a', 1), ('m', '_b', 2), ('d', '_a', 1))):
                command, bridge = self.build_bridge(
                    directory, fptype, tag, 'bridge%d.so' % iteration, value)
                bridge_path = os.path.join(directory, 'libnlo_real_bridge.so')
                context = ctypes.c_void_p()
                self.assertEqual(bridge.mg7_nlo_real_initialize(
                    ctypes.byref(context), b'unused', directory.encode(), b'scalar'), 0)
                try:
                    momenta = (ctypes.c_double * 16)()
                    coupling = (ctypes.c_double * 1)(1.)
                    flavour = (ctypes.c_int32 * 1)(0)
                    result = (ctypes.c_double * 1)()
                    self.assertEqual(bridge.mg7_nlo_real_evaluate(
                        context, 1, 1, momenta, coupling, flavour, result), 0)
                    self.assertEqual(result[0], value)
                    coupling[0] = 2.
                    self.assertEqual(bridge.mg7_nlo_real_evaluate_ew(
                        context, 1, 1, momenta, coupling, None, 3., flavour, result), 0)
                    self.assertEqual(result[0], value * 2.**4 * 3.**2)
                    # e must be the e of the model (3 in the fixture), which
                    # the diagram weights could not otherwise follow
                    self.assertNotEqual(bridge.mg7_nlo_real_evaluate_ew(
                        context, 1, 1, momenta, coupling, None, 2.5, flavour, result), 0)
                finally:
                    self.assertEqual(bridge.mg7_nlo_real_finalize(ctypes.byref(context)), 0)
                previous = os.stat(bridge_path).st_mtime_ns
                subprocess.run(command, cwd=directory, check=True,
                               capture_output=True)
                self.assertEqual(os.stat(bridge_path).st_mtime_ns, previous)

    @unittest.skipUnless(shutil.which('make'), 'requires make')
    def test_identity_change_relinks_bridge_not_older_than_header(self):
        """A new build identity relinks the bridge whatever the timestamps.

        make 3.81 (/usr/bin/make on macOS) compares mtimes to the whole
        second, so an identity header written in the second the bridge was
        linked is not newer than the bridge. A bridge moved into the future
        reproduces that tie every time."""
        with tempfile.TemporaryDirectory() as root:
            directory = self.fixture_directory(root, '')
            bridge = os.path.join(directory, 'libnlo_real_bridge.so')
            # This "compiler" links the identity it was built with.
            link = 'CXX=cp nlo_real_build_identity.h libnlo_real_bridge.so; true'

            def build(command):
                built = subprocess.run(command + [link], cwd=directory,
                                       text=True, capture_output=True)
                self.assertEqual(built.returncode, 0, built.stdout+built.stderr)
                with open(bridge) as stream:
                    return stream.read()

            def not_older_than_header():
                future = time.time() + 30
                os.utime(bridge, (future, future))

            for fptype, tag in (('d', '_a'), ('m', '_b'), ('d', '_a')):
                identity = build([
                    'make', '-f', 'nlo_real_offload.mk', 'nlo_real_bridge',
                    'NLO_REAL_FPTYPE='+fptype, 'NLO_REAL_LIBTAG='+tag])
                self.assertIn('MG7_NLO_REAL_FPTYPE "%s"' % fptype, identity)
                self.assertIn('MG7_NLO_REAL_LIBTAG "%s"' % tag, identity)
                not_older_than_header()
            # A serial build of the bridge alone, through nlo_real.mk.
            identity = build(['make', '-j1', '-f', 'nlo_real.mk', 'FPTYPE=f',
                              'LIBTAG=_c', 'bridge'])
            self.assertIn('MG7_NLO_REAL_FPTYPE "f"', identity)
            self.assertIn('MG7_NLO_REAL_LIBTAG "_c"', identity)

    @unittest.skipUnless(shutil.which('g++') and shutil.which('make'),
                         'requires C++ and make')
    def test_bridge_mixed_order_diagram_weights_use_physical_g(self):
        """A library with several amplitude orders gives no diagram weights
        with UMAMI_IN_G_EW (umami.cc). The bridge then evaluates it at the
        e of the model, and at the physical G too: its diagrams have
        different coupling orders, so weights at unit G give the QCD
        diagrams the wrong share of the multi-channel. Here diagram 1 goes
        as G**2 and diagram 2 does not depend on G."""
        with tempfile.TemporaryDirectory() as root:
            directory = self.fixture_directory(root, '')
            library = TestNLORealOffloadContract.FIXTURE_LIBRARY.replace(
                '    default: return UMAMI_ERROR_UNSUPPORTED_META;',
                '    case UMAMI_META_DIAGRAM_COUNT: *static_cast<int*>(value)=2; break;\n'
                '    default: return UMAMI_ERROR_UNSUPPORTED_META;')
            self.assertNotEqual(library, TestNLORealOffloadContract.FIXTURE_LIBRARY)
            with open(os.path.join(directory, 'fixture.cc'), 'w') as stream:
                stream.write(library + '''
UmamiStatus umami_matrix_element(UmamiHandle, size_t, size_t, size_t,
  size_t n_inputs, const UmamiInputKey* keys, const void* const* inputs,
  size_t n_outputs, const UmamiOutputKey*, void* const* outputs) {
  const bool with_e = keys[n_inputs-1] == UMAMI_IN_G_EW;
  if (with_e && n_outputs == 2) return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
  const double g = *static_cast<const double*>(inputs[1]);
  const double e = with_e ? 1. : 3.;
  *static_cast<double*>(outputs[0]) = g*g*g*g*e*e;
  if (n_outputs == 2) {
    static_cast<double*>(outputs[1])[0] = g*g;
    static_cast<double*>(outputs[1])[1] = 1.;
  }
  return UMAMI_SUCCESS;
}
}
''')
            _, bridge = self.build_bridge(directory, 'd', '_m', 'mixed.so')
            double_p = ctypes.POINTER(ctypes.c_double)
            bridge.mg7_nlo_real_evaluate_ew_diagrams.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, double_p, double_p,
                double_p, ctypes.c_double, ctypes.POINTER(ctypes.c_int32), double_p,
                double_p]
            context = ctypes.c_void_p()
            self.assertEqual(bridge.mg7_nlo_real_initialize(
                ctypes.byref(context), b'unused', directory.encode(), b'scalar'), 0)
            try:
                momenta = (ctypes.c_double * 16)()
                g = (ctypes.c_double * 1)(2.)
                flavour = (ctypes.c_int32 * 1)(0)
                result = (ctypes.c_double * 1)()
                weights = (ctypes.c_double * 2)()
                self.assertEqual(bridge.mg7_nlo_real_evaluate_ew_diagrams(
                    context, 1, 1, momenta, g, None, 3., flavour, result, weights),
                    0, bridge.mg7_nlo_real_last_error(context))
                self.assertEqual(list(weights), [4., 1.])
                self.assertEqual(result[0], 2.**4 * 3.**2)
                # without diagram weights, unit couplings and rescaling
                self.assertEqual(bridge.mg7_nlo_real_evaluate_ew(
                    context, 1, 1, momenta, g, None, 3., flavour, result), 0)
                self.assertEqual(result[0], 2.**4 * 3.**2)
            finally:
                self.assertEqual(bridge.mg7_nlo_real_finalize(ctypes.byref(context)), 0)

    @unittest.skipUnless(shutil.which('g++') and shutil.which('make'),
                         'requires C++ and make')
    def test_bridge_sends_hard_partons_to_the_fp64_library(self):
        """FPTYPE=v: the events past the xi gate go to the FP64 library, with
        their own momenta, coupling and flavour, and come back in place. The
        lepton of leg 2 is past the gate in all of them and does not count."""
        with tempfile.TemporaryDirectory() as root:
            directory = self.fixture_directory(root, '', flavours=((1, -1, -11, 21), (2, -2, -11, 21)))
            library = TestNLORealOffloadContract.FIXTURE_LIBRARY.replace(
                '    default: return UMAMI_ERROR_UNSUPPORTED_META;',
                '    case UMAMI_META_DIAGRAM_COUNT: *static_cast<int*>(value)=2; break;\n'
                '    default: return UMAMI_ERROR_UNSUPPORTED_META;')
            with open(os.path.join(directory, 'fixture.cc'), 'w') as stream:
                stream.write(library + '''
UmamiStatus umami_matrix_element(UmamiHandle, size_t count, size_t, size_t,
  size_t n_inputs, const UmamiInputKey* keys, const void* const* inputs,
  size_t n_outputs, const UmamiOutputKey*, void* const* outputs) {
  if (keys[n_inputs-1] == UMAMI_IN_G_EW) return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
  if (n_outputs != 2) return UMAMI_ERROR;
  for (size_t i = 0; i < count; ++i) {
    static_cast<double*>(outputs[0])[i] = 100 * FIXTURE_VALUE + count;
    static_cast<double*>(outputs[1])[i] = static_cast<const double*>(inputs[0])[3*count+i];
    static_cast<double*>(outputs[1])[count+i] =
      static_cast<const double*>(inputs[1])[i] + 10*static_cast<const unsigned int*>(inputs[2])[i];
  }
  return UMAMI_SUCCESS;
}
}
''')
            fp64 = 'libmadmatrix_v_fixture_plus_model_PMM_B1_R1_scalar_d.so'
            _, bridge = self.build_bridge(directory, 'v', '_v', 'hard.so', value=1)
            double_p = ctypes.POINTER(ctypes.c_double)
            bridge.mg7_nlo_real_evaluate_ew_diagrams.argtypes = [
                ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, double_p, double_p,
                double_p, ctypes.c_double, ctypes.POINTER(ctypes.c_int32), double_p,
                double_p]
            context = ctypes.c_void_p()
            arguments = (ctypes.byref(context), b'unused', directory.encode(), b'scalar')
            self.assertNotEqual(bridge.mg7_nlo_real_initialize(*arguments), 0)
            self.assertIn(fp64, bridge.mg7_nlo_real_last_error(None).decode())
            subprocess.run(['g++', '-std=c++17', '-shared', '-fPIC', '-I.', '-DFIXTURE_VALUE=2',
                            'fixture.cc', '-o', fp64], cwd=directory, check=True, capture_output=True)
            context.value = None
            self.assertEqual(bridge.mg7_nlo_real_initialize(*arguments), 0)
            try:
                def evaluate(gluon_energies):
                    count = len(gluon_energies)
                    # [component][leg][event]: beams along z, lepton and gluon along x
                    energies = [[1.] * count, [1.] * count, [1.] * count, gluon_energies]
                    nothing = [0.] * count
                    rows = energies + [nothing, nothing, energies[2], gluon_energies] + \
                        [nothing] * 4 + [[1.] * count, [-1.] * count, nothing, nothing]
                    momenta = (ctypes.c_double * (16 * count))(*[x for row in rows for x in row])
                    g = (ctypes.c_double * count)(*[1. + event for event in range(count)])
                    flavour = (ctypes.c_int32 * count)(*[event % 2 for event in range(count)])
                    result = (ctypes.c_double * count)()
                    weights = (ctypes.c_double * (2 * count))()
                    self.assertEqual(bridge.mg7_nlo_real_evaluate_ew_diagrams(
                        context, 1, count, momenta, g, None, 3., flavour, result, weights),
                        0, bridge.mg7_nlo_real_last_error(context))
                    self.assertEqual(list(weights), gluon_energies + [
                        1. + event + 10 * (event % 2) for event in range(count)])
                    return list(result)

                self.assertEqual(evaluate([0.5, 0.995, 0.98, 0.999, 0.1]),
                                 [103., 202., 103., 202., 103.])
                self.assertEqual(evaluate([0.5, 0.98]), [102., 102.])
                self.assertEqual(evaluate([0.995, 1.]), [202., 202.])
            finally:
                self.assertEqual(bridge.mg7_nlo_real_finalize(ctypes.byref(context)), 0)

    @unittest.skipUnless(shutil.which('g++') and shutil.which('make'),
                         'requires C++ and make')
    def test_bridge_gives_running_real_physical_g_and_extra_scale(self):
        """A real ME whose couplings use parameters that running.py evolves
        gets the constants of their evolution first, then the physical G
        and the strong coupling at the extra scale of each event: only e
        is rescaled. Events for which the model set no extra scale (0) get
        no such input, the param card values; a call does not mix them
        with others."""
        with tempfile.TemporaryDirectory() as root:
            directory = self.fixture_directory(root, '''
static double flavours = -1, g0 = -1;
UmamiStatus umami_set_parameter(UmamiHandle, const char* name, double real, double) {
  if (std::string(name) == "umami:running_flavours") flavours = real;
  else if (std::string(name) == "umami:running_g0:dim64f") g0 = real;
  else return UMAMI_ERROR_UNKNOWN_PARAMETER;
  return UMAMI_SUCCESS;
}
UmamiStatus umami_matrix_element(UmamiHandle, size_t, size_t, size_t,
  size_t n_inputs, const UmamiInputKey* keys, const void* const* inputs, size_t,
  const UmamiOutputKey*, void* const* outputs) {
  const bool extra = n_inputs == 5;
  if ((n_inputs!=5 && n_inputs!=4) || keys[1]!=UMAMI_IN_G_STRONG ||
      (extra && keys[3]!=UMAMI_IN_G_STRONG_EXTRA_SCALE) ||
      keys[n_inputs-1]!=UMAMI_IN_G_EW || *static_cast<const double*>(inputs[n_inputs-1])!=1.)
    return UMAMI_ERROR;
  *static_cast<double*>(outputs[0]) = 1000*flavours + 100*g0 +
    10*(*static_cast<const double*>(inputs[1])) + (extra ? *static_cast<const double*>(inputs[3]) : 0.);
  return UMAMI_SUCCESS;
}
''', running=[{'block': 'dim64f', 'scale': 'mdl__dim64f__scale'}])
            _, bridge = self.build_bridge(directory, 'd', '_a', 'running.so')
            context = ctypes.c_void_p()
            self.assertEqual(bridge.mg7_nlo_real_initialize(
                ctypes.byref(context), b'unused', directory.encode(), b'scalar'), 0)
            try:
                momenta = (ctypes.c_double * 16)()
                g = (ctypes.c_double * 1)(2.)
                g_extra = (ctypes.c_double * 1)(0.25)
                g0 = (ctypes.c_double * 1)(0.5)
                flavour = (ctypes.c_int32 * 1)(0)
                result = (ctypes.c_double * 1)()

                def refused(status, message):
                    self.assertNotEqual(status, 0)
                    self.assertIn(message, bridge.mg7_nlo_real_last_error(context).decode())

                refused(bridge.mg7_nlo_real_evaluate_ew(
                    context, 1, 1, momenta, g, g_extra, 3., flavour, result),
                    'the running constants of real ME 1 are not set')
                # g0 for each block of nlo_real_bridge_config.h, here one
                refused(bridge.mg7_nlo_real_set_running(context, 5., 2, g0),
                        'invalid NLO real running constants')
                self.assertEqual(bridge.mg7_nlo_real_set_running(context, 5., 1, g0), 0)
                refused(bridge.mg7_nlo_real_evaluate_ew(
                    context, 1, 1, momenta, g, None, 3., flavour, result),
                    'real ME 1 needs the strong coupling at the extra scale')
                self.assertEqual(bridge.mg7_nlo_real_evaluate_ew(
                    context, 1, 1, momenta, g, g_extra, 3., flavour, result), 0)
                self.assertEqual(result[0], (5000 + 50 + 20 + 0.25) * 3.**2)
                # no extra scale set: no UMAMI_IN_G_STRONG_EXTRA_SCALE
                unset = (ctypes.c_double * 1)(0.)
                self.assertEqual(bridge.mg7_nlo_real_evaluate_ew(
                    context, 1, 1, momenta, g, unset, 3., flavour, result), 0)
                self.assertEqual(result[0], (5000 + 50 + 20) * 3.**2)
                two_momenta = (ctypes.c_double * 32)()
                two_g = (ctypes.c_double * 2)(2., 2.)
                mixed = (ctypes.c_double * 2)(0.25, 0.)
                two_flavours = (ctypes.c_int32 * 2)(0, 0)
                two_results = (ctypes.c_double * 2)()
                refused(bridge.mg7_nlo_real_evaluate_ew(
                    context, 1, 2, two_momenta, two_g, mixed, 3., two_flavours, two_results),
                    'real ME 1: the model set the extra scale of running.py for some '
                    'events of the call only')
            finally:
                self.assertEqual(bridge.mg7_nlo_real_finalize(ctypes.byref(context)), 0)

    def test_run_card_selects_nlo_real_backend(self):
        """The real-ME backend is a run-card setting (design section 4.1)
        with the auto default (the best CPU backend); unknown backends are
        rejected."""
        run_card = banner.RunCardNLO()
        self.assertEqual(run_card['nlo_real_backend'], 'auto')
        for backend in ('fortran', 'scalar', 'avx512y', 'cuda'):
            run_card['nlo_real_backend'] = backend
            self.assertEqual(run_card['nlo_real_backend'], backend)
        with self.assertRaises(Exception):
            run_card.set('nlo_real_backend', 'no_such_backend',
                         raiseerror=True)

    def written_run_card(self, me_exporter, default='', **opt):
        """The text and the content of the run card of an NLO output, with
        default as input/default_run_card_nlo.dat."""
        with tempfile.TemporaryDirectory() as root:
            os.mkdir(os.path.join(root, 'Cards'))
            default_card = os.path.join(root, 'default_run_card_nlo.dat')
            with open(default_card, 'w') as stream:
                stream.write(default)
            characteristic = banner.ProcCharacteristic()
            characteristic['me_exporter'] = me_exporter
            process = base_objects.Process({
                'model': base_objects.Model(),
                'legs': fks_common.FKSLegList(
                    [fks_common.FKSLeg({'id': pdg, 'state': pdg in (6, -6)})
                     for pdg in (21, 21, 6, -6)])})
            exporter = Mock(opt=opt, dir_path=root,
                            proc_characteristic=characteristic)
            with patch.object(banner.RunCardNLO, 'default_run_card', default_card):
                export_fks.ProcessExporterFortranFKS.create_run_card(
                    exporter, [process], [])
            path = os.path.join(root, 'Cards', 'run_card.dat')
            with open(path) as stream:
                text = stream.read()
            with open(os.path.join(root, 'Cards', 'run_card_default.dat')) as stream:
                self.assertEqual(stream.read(), text)
            return text, banner.RunCardNLO(path)

    def test_run_card_of_the_outputs(self):
        """vector_size and nlo_real_backend are shown for a MadMatrix output
        only, and helicity recycling, on by default, for none."""
        keys = ('vector_size', 'nlo_real_backend')
        for me_exporter, shown in (('mg7', 1), ('fortran', 0)):
            text, card = self.written_run_card(me_exporter)
            for key in keys:
                self.assertEqual(len(re.findall(r'= %s\b' % key, text)), shown, key)
            self.assertNotIn('hidden', text)
            self.assertNotIn('hel_recycling', text)
            self.assertTrue(card['hel_recycling_real'] and card['hel_recycling_born'])
            self.assertFalse(card.user_set.intersection(
                ('hel_recycling_real', 'hel_recycling_born')))
            self.assertEqual([card[key] for key in keys], [0, 'auto'])
        # the user's default card, then --vector_size of the output command
        default = ' scalar = nlo_real_backend\n 4 = vector_size\n'
        text, card = self.written_run_card('mg7', default)
        self.assertEqual([card[key] for key in keys], [4, 'scalar'])
        self.assertEqual(text.count('= nlo_real_backend'), 1)
        # a Fortran output does not take the backend of the default card: its
        # launch refuses it
        _, card = self.written_run_card('fortran', default)
        self.assertEqual([card[key] for key in keys], [4, 'auto'])
        for me_exporter in ('mg7', 'fortran'):
            _, card = self.written_run_card(me_exporter, default,
                                            nlo_real_vector_size='32')
            self.assertEqual(card['vector_size'], 32)
        for value in ('many', 'auto', True):
            with self.assertRaisesRegex(banner.InvalidCmd, 'integer'):
                self.written_run_card('mg7', nlo_real_vector_size=value)

    def test_automatic_vector_size(self):
        """vector_size = 0, also from a card without the entry: 16 with the
        MadMatrix matrix elements, 1 with the Fortran ones. A value of the user
        is taken as it is."""
        command = amcatnlo_run_interface.aMCatNLOCmd.__new__(
            amcatnlo_run_interface.aMCatNLOCmd)
        old_card = banner.RunCardNLO(
            os.path.join(MG5DIR, 'tests', 'input_files', 'run_card_nlo.dat'))
        self.assertNotIn('vector_size', old_card.user_set)
        for card in (banner.RunCardNLO(), old_card):
            command.run_card = card
            command.proc_characteristics = {'me_exporter': 'mg7'}
            self.assertEqual(command.native_mint_widths(), (16, 8))
            card['nlo_real_backend'] = 'cuda'
            self.assertEqual(command.native_mint_widths(), (16, 16))
            card['nlo_real_backend'] = 'auto'
            card['nlo_gen_vector_size'] = 32
            self.assertEqual(command.native_mint_widths(), (16, 16))
            command.proc_characteristics = {'me_exporter': 'fortran'}
            self.assertEqual(command.native_mint_widths(), (1, 1))
            for me_exporter in ('mg7', 'fortran'):
                command.proc_characteristics = {'me_exporter': me_exporter}
                for size in (1, 20):
                    card['vector_size'] = size
                    self.assertEqual(command.native_mint_widths(), (size, size))
            card['vector_size'] = -1
            with self.assertRaisesRegex(
                    amcatnlo_run_interface.aMCatNLOError, 'vector_size'):
                command.native_mint_widths()

    def test_nlo_real_backend_has_no_runtime_override(self):
        """The generated wrapper takes the backend only from the compiled
        run-card value, never from the environment of the job."""

        path = os.path.join(MG5DIR, 'madmatrix', 'output.py')
        with open(path) as stream:
            source = stream.read()
        self.assertNotIn('MG7_NLO_REAL_BACKEND', source)
        self.assertIn("include 'nlo_real_backend.inc'", source)
        self.assertIn('backend = default_backend', source)

    def test_fks_standalone_launch_uses_run_card_backend(self):
        """'launch' of an 'output standalone_fortran --fks' made with
        --me_exporter=mg7 compiles the run-card backend, like aMC@NLO."""

        from madgraph.interface import launch_ext_program

        root = tempfile.mkdtemp(prefix='nlo-fkssa-backend-')
        try:
            for path in ('Cards', 'Source', 'SubProcesses/P0_test'):
                os.makedirs(os.path.join(root, path))
            make_opts = os.path.join(root, 'Source', 'make_opts')
            with open(make_opts, 'w') as stream:
                stream.write('DEFAULT_F_COMPILER=gfortran\n'
                             '#end_of_make_opts_variables\n\n'
                             'FC=$(DEFAULT_F_COMPILER)\nlibext=a\n')
            launcher = launch_ext_program.FKSSALauncher

            # Ordinary FKS standalone output: nothing is written.
            launcher._set_nlo_real_backend(root)
            with open(make_opts) as stream:
                self.assertNotIn('NLO_REAL_RUNTIME_BACKEND', stream.read())

            open(os.path.join(root, 'SubProcesses', 'P0_test',
                              'nlo_real_offload.mk'), 'w').close()
            run_card = banner.RunCardNLO()
            run_card.set('nlo_real_backend', 'avx512y', user=True)
            run_card.write(os.path.join(root, 'Cards', 'run_card.dat'))
            launcher._set_nlo_real_backend(root)
            with open(make_opts) as stream:
                content = stream.read()
            self.assertIn('NLO_REAL_RUNTIME_BACKEND=avx512y', content)
            # the Born libraries take the real backend on a CPU
            self.assertIn('NLO_BORN_RUNTIME_BACKEND=avx512y', content)
            self.assertIn('FC=$(DEFAULT_F_COMPILER)', content)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_gpu_backends_refuse_running_reals_at_launch(self):
        """aMC@NLO (check_real_backend) and the FKS standalone launch
        (_set_nlo_real_backend) refuse a GPU backend for real MEs with
        several squared orders or with parameters that running.py evolves,
        with the reason of each (gpu_refusal)."""
        from madgraph import MadGraph5Error
        from madgraph.interface import launch_ext_program

        root = tempfile.mkdtemp(prefix='nlo-running-gpu-')
        try:
            p_dir = os.path.join(root, 'SubProcesses', 'P0_uux_ttx')
            os.makedirs(p_dir)
            os.makedirs(os.path.join(root, 'Cards'))
            open(os.path.join(p_dir, 'nlo_real_offload.mk'), 'w').close()
            gpu = {'cuda': False, 'hip': False}
            with open(os.path.join(p_dir, 'nlo_real_manifest.json'), 'w') as stream:
                json.dump({'real_matrix_elements': [
                    {'id': 1, 'running': None, 'backend_capabilities': gpu},
                    {'id': 2, 'running': [{'block': 'dim64f',
                                           'scale': 'mdl__dim64f__scale'}],
                     'backend_capabilities': gpu},
                    {'id': 3, 'running': None,
                     'backend_capabilities': {'cuda': True, 'hip': True}}]}, stream)
            command = amcatnlo_run_interface.aMCatNLOCmd.__new__(
                amcatnlo_run_interface.aMCatNLOCmd)
            command.stop_for_runweb = True
            command.me_dir = root
            for backend in ('cuda', 'hip'):
                refusal = (
                    'nlo_real_backend = {0}: the real matrix elements 1 of '
                    'P0_uux_ttx have several squared orders, which the {0} '
                    'kernels do not return; the real matrix elements 2 of '
                    'P0_uux_ttx use parameters that running.py evolves, which '
                    'the {0} kernels do not evaluate. Choose a CPU backend.'
                ).format(backend)
                command.run_card = {'nlo_real_backend': backend}
                with self.assertRaises(amcatnlo_run_interface.aMCatNLOError) as error:
                    command.check_real_backend(['P0_uux_ttx'], 'madevent_mintFO', False)
                self.assertEqual(str(error.exception), refusal)
                run_card = banner.RunCardNLO()
                run_card.set('nlo_real_backend', backend, user=True)
                run_card.write(os.path.join(root, 'Cards', 'run_card.dat'))
                with self.assertRaises(MadGraph5Error) as error:
                    launch_ext_program.FKSSALauncher._set_nlo_real_backend(root)
                self.assertEqual(str(error.exception), refusal)
            command.run_card = {'nlo_real_backend': 'simd_128'}
            command.check_real_backend(['P0_uux_ttx'], 'madevent_mintFO', False)
        finally:
            shutil.rmtree(root, ignore_errors=True)

    def test_nlo_event_jobs_honor_run_card_vector_size(self):
        """The run layer must not force event-generation jobs to one lane."""

        root = tempfile.mkdtemp(prefix='nlo-vector-size-')
        try:
            channels_path = os.path.join(
                root, 'SubProcesses', 'P0_test', 'channels.txt')
            os.makedirs(os.path.dirname(channels_path))
            with open(channels_path, 'w') as stream:
                stream.write('1\n')
            command = amcatnlo_run_interface.aMCatNLOCmd.__new__(
                amcatnlo_run_interface.aMCatNLOCmd)
            command.me_dir = root
            command.stop_for_runweb = True
            command.force_run = False
            command.run_card = banner.RunCardNLO()
            command.run_card['npoints_FO_grid'] = 8
            command.run_card['niters_FO_grid'] = 1
            command.run_card['vector_size'] = 7
            jobs, _, _ = command.create_jobs_to_run(
                {'only_generation': False}, ['P0_test'], -1, 'all', 1,
                'aMC@NLO', fixed_order=False)
            self.assertEqual(len(jobs), 1)
            self.assertEqual(jobs[0]['vecsize'], 7)
        finally:
            shutil.rmtree(root)

    def test_fixed_order_jobs_pass_vector_size(self):
        """madevent_mintFO reads its cohort width from VECTOR_SIZE (Phase 3b)."""

        with tempfile.TemporaryDirectory() as root:
            command = amcatnlo_run_interface.aMCatNLOCmd.__new__(
                amcatnlo_run_interface.aMCatNLOCmd)
            command.run_card = banner.RunCardNLO()
            job = {'dirname': root, 'npoints': 8, 'niters': 1, 'accuracy': 0,
                   'nchans': 1, 'configs': '1', 'split': 0, 'wgt_mult': 1.0,
                   'run_mode': 'all', 'mint_mode': 0}

            def keys():
                with open(os.path.join(root, 'input_app.txt')) as stream:
                    return dict(line.split('=', 1) for line in stream.read().split('\n')
                                if '=' in line)

            command.run_card['vector_size'] = 1
            command.write_input_file(job, fixed_order=True)
            self.assertNotIn('VECTOR_SIZE ', keys())
            command.run_card['vector_size'] = 7
            command.write_input_file(job, fixed_order=True)
            self.assertEqual(int(keys()['VECTOR_SIZE ']), 7)
            command.run_card['vector_size'] = 0
            command.proc_characteristics = {'me_exporter': 'mg7'}
            command.write_input_file(job, fixed_order=True)
            self.assertEqual(int(keys()['VECTOR_SIZE ']), 16)

    def test_native_checkpoint_detects_changed_grids_and_preserves_legacy_scalar(self):
        error = amcatnlo_run_interface.aMCatNLOError
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / 'SubProcesses/P0'
            grid = pdir / 'GF1.0'
            grid.mkdir(parents=True)
            cards = root / 'Cards'
            cards.mkdir()
            for p in [pdir/'madevent_mintMC', grid/'mint_grids', grid/'grid.MC_integer',
                      cards/'param_card.dat', cards/'MadLoopParams.dat', cards/'FKS_params.dat']:
                p.write_text(p.name)
            seed = root / 'SubProcesses/randinit'
            seed.write_text('r=42')
            command = amcatnlo_run_interface.aMCatNLOCmd.__new__(amcatnlo_run_interface.aMCatNLOCmd)
            command.me_dir = str(root)
            command.stop_for_runweb = True
            command.force_run = False
            command.run_card = banner.RunCardNLO()
            command.proc_characteristics = {'me_exporter': 'fortran'}
            job = dict(p_dir='P0', dirname=str(grid), channel='1.0', vecsize=1)
            command.bind_native_mint_checkpoint([job], verify=True)
            self.assertNotIn('native_mc_checkpoint', job)
            command.bind_native_mint_checkpoint([job])
            command.bind_native_mint_checkpoint([job], verify=True)
            self.assertEqual(job.pop('native_mc_checkpoint')['binding']['integration_width'], 1)
            command.run_card['vector_size'] = 3
            job['vecsize'] = 3
            with self.assertRaisesRegex(error, 'lack a compatible'):
                command.bind_native_mint_checkpoint([job], verify=True)
            command.bind_native_mint_checkpoint([job])
            command.run_card['vector_size'] = 0
            with self.assertRaisesRegex(error, 'set vector_size = 3'):
                command.bind_native_mint_checkpoint([job], verify=True)
            command.run_card['vector_size'] = 3
            seed.write_text('r=43')
            command.run_card['nevents'] = 200
            command.bind_native_mint_checkpoint([job], verify=True)
            self.assertEqual(job['native_mc_checkpoint']['integration_seed'], 42)
            cut = command.run_card['ptj']
            command.run_card['ptj'] = cut + 1
            with self.assertRaisesRegex(error, 'checkpoint differs'):
                command.bind_native_mint_checkpoint([job], verify=True)
            command.run_card['ptj'] = cut
            command.run_card['nlo_gen_vector_size'] = 2
            with self.assertRaisesRegex(error, 'checkpoint differs'):
                command.bind_native_mint_checkpoint([job], verify=True)
            command.run_card['nlo_gen_vector_size'] = 3
            (grid/'mint_grids').write_text('different grid')
            with self.assertRaisesRegex(error, 'checkpoint differs'):
                command.bind_native_mint_checkpoint([job], verify=True)

            # the card the MadMatrix libraries read (treatcards)
            compiled = root / 'Source' / 'param_card_compiled.dat'
            compiled.parent.mkdir()
            compiled.write_text('compiled card')
            command.bind_native_mint_checkpoint([job])
            command.bind_native_mint_checkpoint([job], verify=True)
            compiled.write_text('another compiled card')
            with self.assertRaisesRegex(error, 'checkpoint differs'):
                command.bind_native_mint_checkpoint([job], verify=True)

            (pdir/'nlo_real_backend.inc').write_text('scalar')
            command.run_card['nlo_real_backend'] = 'scalar'
            custom = grid/'custom'
            custom.mkdir()
            library = custom/'libmadmatrix_sm_PMM_B1_R1_scalar_d.so'
            library.write_bytes(b'A')
            (custom/'my_card.dat').write_text('first model')
            with patch.dict(os.environ, {'MG7_NLO_REAL_LIBRARY_DIR':'custom',
                                         'MG7_NLO_REAL_PARAM_CARD':'custom/my_card.dat'}):
                command.bind_native_mint_checkpoint([job])
                command.bind_native_mint_checkpoint([job], verify=True)
                library.write_bytes(b'B')
                with self.assertRaisesRegex(error, 'checkpoint differs'):
                    command.bind_native_mint_checkpoint([job], verify=True)
                library.write_bytes(b'A')
                (custom/'my_card.dat').write_text('different model')
                with self.assertRaisesRegex(error, 'checkpoint differs'):
                    command.bind_native_mint_checkpoint([job], verify=True)

    def test_only_generation_reuses_the_program_of_the_grids(self):
        """'launch -o' must not compile: run_card.inc contains the seed, so for
        new events the program would differ from the one that made the grids.
        Compiling also completes the run card, and the grids must be accepted
        without that."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pdir = root / 'SubProcesses/P0'
            grid = pdir / 'GF1.0'
            grid.mkdir(parents=True)
            cards = root / 'Cards'
            cards.mkdir()
            (root / 'Events').mkdir()
            for p in [pdir/'madevent_mintMC', grid/'mint_grids', grid/'grid.MC_integer',
                      cards/'param_card.dat', cards/'MadLoopParams.dat', cards/'FKS_params.dat']:
                p.write_text(p.name)
            # the card that the program was compiled with: a fixed-order run may
            # have compiled another one since, which the libraries would read
            (root / 'Source').mkdir()
            compiled_card = root / 'Source/param_card_compiled.dat'
            compiled_card.write_text('card of the grids')
            (pdir / 'madevent_mintMC.param_card.dat').write_text('card of the grids')
            (root / 'SubProcesses/randinit').write_text('r=42')
            (root / 'SubProcesses/subproc.mg').write_text('P0\n')
            command = amcatnlo_run_interface.aMCatNLOCmd.__new__(amcatnlo_run_interface.aMCatNLOCmd)
            command.me_dir = str(root)
            command.stop_for_runweb = True
            command.force_run = False
            command.run_name, command.run_tag = 'run_01', 'tag_1'
            command.banner = Mock()
            command.update_status = Mock()
            command.get_characteristics = Mock()
            command.proc_characteristics = {'me_exporter': 'fortran', 'has_loops': False, 'has_fsr': False}
            command.do_treatcards = Mock(side_effect=AssertionError('nothing may be compiled'))
            command.get_lhapdf_pdfsetsdir = Mock(return_value='pdfsets')
            command.copy_lhapdf_set = Mock()

            # the integration, with a run card as it is after compiling
            command.run_card = banner.RunCardNLO()
            command.run_card.check_validity()
            command.run_card['lhapdfsetname'] = ['NNPDF40_nlo_as_01180']
            command.run_card['me_frame_ninitial'] = 2
            job = dict(p_dir='P0', dirname=str(grid), channel='1.0', vecsize=1)
            command.bind_native_mint_checkpoint([job])

            for nocompile in (False, True):
                command.run_card = banner.RunCardNLO()
                command.run_card['iseed'] = 43
                compiled_card.write_text('card of a fixed-order run')
                command.compile('aMC@NLO', {'nocompile': nocompile, 'only_generation': True})
                command.bind_native_mint_checkpoint([job], verify=True)
                # the program still needs to find its PDF set
                command.copy_lhapdf_set.assert_called_once_with(command.run_card['lhaid'], 'pdfsets')
                command.copy_lhapdf_set.reset_mock()

            # a scale that was set by hand is still compared
            command.run_card = banner.RunCardNLO()
            command.run_card['muf1_over_ref'] = 2.0
            command.compile('aMC@NLO', {'nocompile': False, 'only_generation': True})
            with self.assertRaisesRegex(amcatnlo_run_interface.aMCatNLOError, 'checkpoint differs'):
                command.bind_native_mint_checkpoint([job], verify=True)

            # the automatic vector_size is not for a GPU
            (pdir / 'mc_native_cohort.f90').write_text('')
            command.check_real_backend = Mock()
            command.proc_characteristics['me_exporter'] = 'mg7'
            for backend, size, lines in (('auto', 0, 0), ('cuda', 0, 1), ('cuda', 4096, 0)):
                command.run_card = banner.RunCardNLO()
                command.run_card['nlo_real_backend'] = backend
                command.run_card['vector_size'] = size
                with patch.object(amcatnlo_run_interface.logger, 'warning') as warning:
                    command.compile('aMC@NLO', {'nocompile': False, 'only_generation': True})
                self.assertEqual(warning.call_count, lines)

    def test_native_checkpoint_detects_changed_user_fortran(self):
        """The program is not compiled again by 'launch -o': changed cuts must
        be refused and not ignored."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            subproc = root / 'SubProcesses'
            grid = subproc / 'P0/GF1.0'
            grid.mkdir(parents=True)
            (root / 'Cards').mkdir()
            custom = root / 'my_cuts.f'
            sources = [custom] + [subproc / name for name in ('cuts.f', 'setscales.f', 'dummy_fct.f')]
            for p in sources + [subproc/'P0/madevent_mintMC', grid/'mint_grids', grid/'grid.MC_integer',
                                root/'Cards/param_card.dat', root/'Cards/MadLoopParams.dat',
                                root/'Cards/FKS_params.dat']:
                p.write_text(p.name)
            (subproc / 'randinit').write_text('r=42')
            command = amcatnlo_run_interface.aMCatNLOCmd.__new__(amcatnlo_run_interface.aMCatNLOCmd)
            command.me_dir = str(root)
            command.stop_for_runweb = True
            command.force_run = False
            command.run_card = banner.RunCardNLO()
            command.run_card['custom_fcts'] = [str(custom)]
            command.proc_characteristics = {'me_exporter': 'fortran'}
            job = dict(p_dir='P0', dirname=str(grid), channel='1.0', vecsize=1)
            command.bind_native_mint_checkpoint([job])
            for path in sources:
                path.write_text('another cut')
                with self.assertRaisesRegex(amcatnlo_run_interface.aMCatNLOError, 'checkpoint differs'):
                    command.bind_native_mint_checkpoint([job], verify=True)
                path.write_text(path.name)
                command.bind_native_mint_checkpoint([job], verify=True)

    def test_reused_program_finds_a_shared_pdf_set(self):
        """The search path of LHAPDF is only in the environment: a new session
        that does not compile has to set it."""
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / 'mirror/SETA').mkdir(parents=True)
            (root / 'data').mkdir()
            command = amcatnlo_run_interface.aMCatNLOCmd.__new__(amcatnlo_run_interface.aMCatNLOCmd)
            command.me_dir = str(root)
            command.stop_for_runweb = True
            command.force_run = False
            command.options = {'cvmfs_lhapdf_path': str(root/'mirror'), 'run_mode': 2,
                               'eMELA': 'eMELA-config'}
            command.lhapdf_pdfsets = {1: {'filename': 'SETA'}}
            command.get_lhapdf_pdfsetsdir = Mock(return_value=str(root/'data'))
            command.run_card = banner.RunCardNLO()
            command.run_card['pdlabel'] = 'lhapdf'
            command.run_card['lhaid'] = [1]
            clean = {k: v for k, v in os.environ.items()
                     if k not in ('LHAPATH', 'CLUSTER_LHAPATH', 'LHAPDF_DATA_PATH')}
            with patch.dict(os.environ, clean, clear=True):
                command.set_pdf_environment()
                self.assertIn(str(root/'mirror'), os.environ['LHAPATH'].split(':'))
                self.assertEqual(os.environ['CLUSTER_LHAPATH'], os.environ['LHAPATH'])

            command.run_card['lpp1'], command.run_card['lpp2'] = -3, 3
            command.run_card['pdlabel'] = 'emela'
            process = Mock()
            process.stdout.read.return_value = b'/emela/data\n'
            with patch.dict(os.environ, dict(clean, LHAPDF_DATA_PATH='/other'), clear=True), \
                 patch.object(amcatnlo_run_interface.subprocess, 'Popen', return_value=process):
                command.set_pdf_environment()
                command.set_pdf_environment()
                self.assertEqual(os.environ['LHAPDF_DATA_PATH'], '/emela/data:/other')

    def test_nlo_generation_width_keeps_integration_batch_and_gpu_default(self):
        """Only MC generation uses the capped CPU width in native input."""

        root = tempfile.mkdtemp(prefix='nlo-generation-width-')
        try:
            command = amcatnlo_run_interface.aMCatNLOCmd.__new__(
                amcatnlo_run_interface.aMCatNLOCmd)
            command.run_card = banner.RunCardNLO()
            command.proc_characteristics = {'me_exporter': 'mg7'}
            command.stop_for_runweb = True
            command.force_run = False
            command.cross_sect_dict = {
                'nevents': 1, 'xseca': 1., 'erra': .1,
                'xsect': 1., 'errt': .1, 'p_labels': ['P0'],
                'P0': {'p_label': 'P0', 'xseca': 1., 'erra': .1,
                       'xsect': 1., 'errt': .1},
            }
            job = {'dirname': root, 'mint_mode': 1, 'accuracy': .1,
                   'channel': '1.0', 'run_mode': 'all', 'vecsize': 256,
                   'p_label': 'P0', 'nevents': 1}

            def native_width():
                with open(os.path.join(root, 'input_app.txt')) as stream:
                    return int(next(line for line in stream
                                    if '! vector size' in line).split()[0])

            command.write_input_file(job, fixed_order=False)
            self.assertEqual(native_width(), 256)
            job['mint_mode'] = 0
            command.write_input_file(job, fixed_order=False)
            self.assertEqual(native_width(), 256)
            job['mint_mode'] = 2
            command.write_input_file(job, fixed_order=False)
            self.assertEqual(native_width(), 8)
            self.assertEqual(job['vecsize'], 256)

            # One real-ME SIMD page: FPTYPE=v has 16 lanes on simd_512.
            command.run_card['nlo_real_backend'] = 'simd_512'
            for fptype, width in (('d', 8), ('v', 16)):
                with patch.dict(os.environ, {'NLO_REAL_FPTYPE': fptype}):
                    command.write_input_file(job, fixed_order=False)
                self.assertEqual(native_width(), width)

            command.run_card['nlo_real_backend'] = 'cuda'
            command.write_input_file(job, fixed_order=False)
            self.assertEqual(native_width(), 256)
            command.run_card['nlo_real_backend'] = 'hip'
            command.write_input_file(job, fixed_order=False)
            self.assertEqual(native_width(), 256)

            command.run_card.set('nlo_gen_vector_size', 4, user=True)
            command.write_input_file(job, fixed_order=False)
            self.assertEqual(native_width(), 4)
            card_path = os.path.join(root, 'run_card.dat')
            command.run_card.write(card_path)
            self.assertEqual(
                banner.RunCardNLO(card_path)['nlo_gen_vector_size'], 4)

            command.run_card.set('nlo_gen_vector_size', -1, user=True)
            with self.assertRaisesRegex(
                    amcatnlo_run_interface.aMCatNLOError,
                    'nlo_gen_vector_size'):
                command.write_input_file(job, fixed_order=False)
            with self.assertRaisesRegex(
                    amcatnlo_run_interface.aMCatNLOError,
                    'nlo_gen_vector_size'):
                command.create_jobs_to_run(
                    {'only_generation': False}, [], -1, 'all', 1,
                    'aMC@NLO', fixed_order=False)
        finally:
            shutil.rmtree(root)


if __name__ == '__main__':
    unittest.main()

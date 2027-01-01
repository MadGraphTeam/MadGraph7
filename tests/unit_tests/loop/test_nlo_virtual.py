"""The directory of the C++ virtual in an mg7 NLO output (madmatrix/nlo_virtual.py). Its library is
checked against MadLoop's virtual by tests/input_files/loop_virtual_harness.py, which writes its
kernel and rescue with the same functions."""

import os
import re
import shutil
import tempfile
import unittest
from unittest import mock

from madmatrix import nlo_virtual

pjoin = os.path.join


class FakeWriter(object):
    def __init__(self, ncouplings):
        self.coupling_names = ['GC_%d' % n for n in range(ncouplings)]


KERNEL = """struct LoopNumerator_PMM_B1_V
{
  static constexpr int ncouplings = 3;
  static constexpr int flv_coupling[2][2] = { { 0, -1 }, { 2, 1 } };
};
"""


class TestNloVirtual(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def test_numerator_header(self):
        """The kernel after its includes, in namespace madmatrix; its flavour table reads the second
        block of couplings (shifted by the number of couplings, -1 kept) under QP_FLAVOUR_MACRO"""
        text = nlo_virtual.numerator_header(KERNEL, FakeWriter(3), ['HelAmps_m.h', 'LoopHelAmps_m.h'])
        self.assertTrue(text.startswith('#include "HelAmps_m.h"\n#include "LoopHelAmps_m.h"\n\nnamespace madmatrix\n{\n'))
        self.assertTrue(text.endswith('};\n}\n'))
        self.assertIn('#ifdef MADMATRIX_LOOP_QP_FLAVOUR_COUPLINGS\n#define MADMATRIX_LOOP_QP_FLAVOUR_TABLE 1\n'
                      '  static constexpr int flv_coupling[2][2] = { { 3, -1 }, { 5, 4 } };\n#else\n'
                      '  static constexpr int flv_coupling[2][2] = { { 0, -1 }, { 2, 1 } };\n#endif', text)
        # without a flavour table there is nothing to shift
        plain = nlo_virtual.numerator_header('struct K\n{\n};\n', FakeWriter(3), [])
        self.assertNotIn('MADMATRIX_LOOP_QP', plain)

    def test_entry_points(self):
        """The UMAMI entry point and the rescue name the kernel; the rescue is a double-double build
        that reads the second flavour table"""
        umami = nlo_virtual.umami_main('P0_x', 'LoopNumerator_PMM_B1_V', '', 'abc')
        self.assertIn('MADMATRIX_LOOP_UMAMI_ENTRY_POINTS( madmatrix::LoopNumerator_PMM_B1_V, "", '
                      'MADMATRIX_LOOP_RESCUE_LIBRARY, "abc" )', umami)
        self.assertIn('#define MADMATRIX_LOOP_RESCUE_LIBRARY "none"', umami)
        rescue = nlo_virtual.rescue_main('P0_x', 'LoopNumerator_PMM_B1_V')
        self.assertIn('#define MADMATRIX_LOOP_QP_FLAVOUR_COUPLINGS 1\n#include "LoopNumerator.h"', rescue)
        self.assertIn('MADMATRIX_LOOP_RESCUE_ENTRY_POINTS( madmatrix::LoopNumerator_PMM_B1_V )', rescue)

    def write_libraries(self, *names):
        lib = pjoin(self.tmp, 'lib')
        os.makedirs(lib, exist_ok=True)
        for name in names:
            open(pjoin(lib, name), 'w').close()
        return lib

    def test_double_link_words(self):
        """CutTools and COLLIER are linked statically (their state is global), MadLoop's own Fortran
        and IREGI are left out, the other libraries are linked as MadLoop links them, with the run
        paths of the directories outside the output"""
        output = pjoin(self.tmp, 'out')
        heptools = self.write_libraries('libcollier.a')
        words = ['-L%s/lib/' % output, '-lcts', '-ldhelas', '-lmodel', '-liregi', '-L%s' % heptools, '-lninja',
                 '-L%s' % heptools, '-lcollier']
        os.makedirs(pjoin(output, 'lib'))
        open(pjoin(output, 'lib', 'libcts.a'), 'w').close()
        out = nlo_virtual.double_link_words(words, output)
        self.assertEqual(out, ['-L%s/lib' % output, pjoin(output, 'lib', 'libcts.a'), '-L' + heptools, '-lninja',
                               '-L' + heptools, pjoin(heptools, 'libcollier.a'), '-Wl,-rpath,' + heptools])
        # no static CutTools: refused
        os.remove(pjoin(output, 'lib', 'libcts.a'))
        self.assertRaises(nlo_virtual.NloVirtualError, nlo_virtual.double_link_words, words, output)

    def test_relative_words(self):
        """The paths into the output are relative to the directory the build runs in"""
        output = pjoin(self.tmp, 'out')
        dirpath = pjoin(output, 'SubProcesses', 'PMM_B1_V')
        words = ['-L%s/lib' % output, '%s/lib/libcts.a' % output, '-I%s/inc' % output, '-L/elsewhere', '-lninja',
                 '-Wl,-rpath,/elsewhere']
        self.assertEqual(nlo_virtual.relative_words(words, output, dirpath),
                         ['-L../../lib', '../../lib/libcts.a', '-I../../inc', '-L/elsewhere', '-lninja',
                          '-Wl,-rpath,/elsewhere'])

    def test_build_fragment(self):
        """LoopBuild.mk: the macros, shims and link words of the library and of its rescue, which
        takes only the libraries with a rescue (COLLIER has none)"""
        output = pjoin(self.tmp, 'out')
        dirpath = pjoin(output, 'SubProcesses', nlo_virtual.COMMON_DIRECTORY)
        libraries = [(['-DMADMATRIX_LOOP_NINJA'], [], None),
                     (['-DMADMATRIX_LOOP_COLLIER'], [('LoopCollier.f90', '/h/include')], None),
                     (['-DMADMATRIX_LOOP_CUTTOOLS'], [('LoopCutTools.f90', None)], ['%s/lib/libcts.a' % output])]
        self.assertTrue(nlo_virtual.has_rescue(libraries))
        self.assertFalse(nlo_virtual.has_rescue(libraries[:2]))
        text = nlo_virtual.build_fragment(libraries, ['-L/h', '-lninja'], 'gfortran-14', output, dirpath)
        lines = text.splitlines()
        self.assertIn('FC = gfortran-14', lines)
        self.assertIn('LOOP_DEFINES = -DMADMATRIX_LOOP_NINJA -DMADMATRIX_LOOP_COLLIER -DMADMATRIX_LOOP_CUTTOOLS', lines)
        self.assertIn('LOOP_SHIMS = LoopCollier.f90 LoopCutTools.f90', lines)
        self.assertIn('LOOP_LINK = -L/h -lninja', lines)
        self.assertIn('LOOP_RESCUE = 1', lines)
        self.assertIn('LOOP_RESCUE_DEFINES = -DMADMATRIX_LOOP_CUTTOOLS', lines)
        self.assertIn('LOOP_RESCUE_SHIMS = LoopCutTools.f90', lines)
        self.assertIn('LOOP_RESCUE_LINK = ../../lib/libcts.a', lines)
        self.assertIn('LOOP_SHIM_INCLUDE_LoopCollier = -I/h/include', lines)
        self.assertIn('LOOP_SHIM_INCLUDE_LoopCutTools = ', lines)

    def test_export_lists(self):
        """The library exports its UMAMI functions and the madmatrix_loop_* ones, the rescue its four
        entry points, in ld64's and GNU ld's forms"""
        nlo_virtual.write_export_lists(self.tmp, True)
        with open(pjoin(self.tmp, 'LoopExports.txt')) as stream:
            self.assertEqual(stream.read().split(), ['_' + s for s in nlo_virtual.LIBRARY_ENTRY_POINTS])
        with open(pjoin(self.tmp, 'LoopRescueExports.map')) as stream:
            self.assertEqual(stream.read(), '{\n  global: %s;\n  local: *;\n};\n'
                             % '; '.join(nlo_virtual.RESCUE_ENTRY_POINTS))
        os.remove(pjoin(self.tmp, 'LoopRescueExports.txt'))
        nlo_virtual.write_export_lists(self.tmp, False)
        self.assertFalse(os.path.exists(pjoin(self.tmp, 'LoopRescueExports.txt')))

    def test_madloop_link_words(self):
        """The words of LINKLIBS in SubProcesses/makefile_loop, $(LIBDIR) the output's lib
        directory; a relative library directory is refused"""
        makefile = pjoin(self.tmp, 'makefile_loop')
        with open(makefile, 'w') as stream:
            stream.write('LIBDIR = ../../../lib/\nLINKLIBS =  -L$(LIBDIR) -lcts -L/h/lib/ -lninja\nall: x\n')
        self.assertEqual(nlo_virtual.madloop_link_words(makefile, '/o/lib/'),
                         ['-L/o/lib/', '-lcts', '-L/h/lib/', '-lninja'])
        with open(makefile, 'w') as stream:
            stream.write('LINKLIBS = -L$(LIBDIR) -lcts -Lh/lib -lninja\n')
        self.assertRaises(nlo_virtual.NloVirtualError, nlo_virtual.madloop_link_words, makefile, '/o/lib/')

    def test_loop_libraries_quad(self):
        """The quadruple precisions follow the loop exporter's quad_precision_libraries: CutTools
        (1) always, with the rescue's copy of its static library"""
        output = pjoin(self.tmp, 'out')
        os.makedirs(pjoin(output, 'lib'))
        open(pjoin(output, 'lib', 'libcts.a'), 'w').close()
        words = ['-L%s/lib/' % output, '-lcts']
        self.assertEqual(nlo_virtual.loop_libraries(words, output, {1}, 'gfortran'),
                         [(['-DMADMATRIX_LOOP_CUTTOOLS'], [('LoopCutTools.f90', None)],
                           [pjoin(output, 'lib', 'libcts.a')])])

    def test_quad_precision_libraries(self):
        """The numbers in MLReductionLib of LOOPLIBS_QPAVAILABLE in loop_matrix.f"""
        from madgraph.loop import loop_exporters
        class Exporter(object):
            quad_precision_libraries = \
                loop_exporters.LoopProcessOptimizedExporterFortranSA.quad_precision_libraries
            def __init__(self, support):
                self.support = support
            def quad_precision_support(self):
                return self.support
        none = dict.fromkeys(['ninja_supports_quad_prec', 'ninjars_supports_quad_prec',
                              'tirust_supports_quad_prec'], False)
        self.assertEqual(Exporter(none).quad_precision_libraries(), {1})
        self.assertEqual(Exporter(dict(none, ninja_supports_quad_prec=True,
                                       tirust_supports_quad_prec=True)).quad_precision_libraries(), {1, 6, 9})
        self.assertEqual(Exporter(dict(none, ninjars_supports_quad_prec=True)).quad_precision_libraries(), {1, 8})

    def test_massive_vector_loop_line(self):
        """A loop routine with a massive vector line out reads OM, 1/M^2 of its propagator's P P / M^2,
        0 for a massless one, which its momenta define, real or complex as the mass is: the W of
        single top (u b > d t $$ w+ w- [QCD], FFV2L1_3), and any W or Z loop line, were refused"""
        import madgraph.models.import_ufo as import_ufo
        model = import_ufo.import_model('loop_sm', prefix=True)
        for complex_mass, line in (
                (False, 'const fptype OM3 = ( M3 == 0 ) ? fptype( 0 ) : fptype( 1 ) / ( M3 * M3 );'),
                (True, 'const cxtype OM3 = ( cxreal( M3 ) == 0 && cximag( M3 ) == 0 ) ? cxmake( fptype( 0 ), fptype( 0 ) ) '
                       ': fptype( 1 ) / ( M3 * M3 );')):
            with self.subTest(complex_mass=complex_mass):
                text, names = nlo_virtual.write_loop_helamps(model, [(('FFV2',), ('L1',), 3)], complex_mass)
                self.assertIn('FFV2L1_3', ' '.join(names))
                self.assertIn(line, text)
                self.assertEqual(text.count('const fptype OM3') + text.count('const cxtype OM3'), 1)

    def test_shared_routines(self):
        """The routines that the kernels of an output call are compiled once for all of them: extern
        templates in the header, each defined by one unit. A header for a kernel alone has none"""
        import madgraph.models.import_ufo as import_ufo
        from madmatrix import loop_aloha
        calls = nlo_virtual.updater_calls(
            'FFV1L1_2<W_ACCESS>( PL0, W[1], P, B0 );\n  FFV1L1_2_UPDATE<1, 4>( WL0, B0, PL1, 0., WL1 );\n'
            'FFV1L1_2_TERMINAL<2>( WL1, B0, PL2, 0., T2 );\nFFV1L1_2_TERMINAL<2>( WL3, B0, PL4, 0., T4 );\n'
            'loop::add_coefs<35>( LOOPCOEFS, T2, CST[0] );\nVVV1L2P0_1_UPDATE<0, 4>( WL0, B0, PL1, 0., WL1 );\n')
        self.assertEqual(calls, ['FFV1L1_2_TERMINAL<2>', 'FFV1L1_2_UPDATE<1, 4>', 'VVV1L2P0_1_UPDATE<0, 4>'])
        model = import_ufo.import_model('loop_sm', prefix=True)
        wanted = [(('FFV1',), ('L1',), 2), (('VVV1',), ('L2', 'P0'), 1)]
        plain, _ = nlo_virtual.write_loop_helamps(model, wanted, False)
        self.assertNotIn('extern template', plain)
        self.assertNotIn('inline void\n  FFV1L1_2', plain)
        text, names = nlo_virtual.write_loop_helamps(model, wanted, False, calls)
        self.assertEqual(sorted(names), ['FFV1L1_2', 'VVV1L2P0_1'])
        declared = [line.strip()[len('extern '):] for line in text.splitlines() if 'extern template' in line]
        self.assertEqual(sorted(line.split('(')[0] for line in declared), sorted(
            'template void ' + name for name in calls + ['%s<KernelAccessWavefunctions<false>>' % n for n in names]))
        # what a unit defines, whatever the number of units
        for size in (1, 2, 10):
            with mock.patch.object(loop_aloha, 'INSTANTIATIONS_PER_UNIT', size):
                units = loop_aloha.routine_units(text, 'loop_sm')
            together = units.pop('LoopRoutines.cc')
            self.assertEqual(sorted(units), sorted('LoopRoutines_%d.cc' % (n + 1) for n in range(-(-5 // size))))
            self.assertEqual([line for line in together.splitlines() if line.startswith('#')],
                             ['#include "%s"' % name for name in sorted(units)])
            defined = [line.strip() for unit in units.values() for line in unit.splitlines()
                       if line.strip().startswith('template ')]
            self.assertEqual(sorted(defined), sorted(declared))

    def test_updater_sums(self):
        """The updaters of the loop routines compute the products and partial sums that several
        coefficients have in common once (loop_aloha.shared_sums): the same sums as written out, for a
        massless and a massive line, a real and a complex mass, with half the operations or less for a
        fermion line"""
        import madgraph.models.import_ufo as import_ufo
        from madmatrix import loop_aloha
        model = import_ufo.import_model('loop_sm', prefix=True)
        wanted = [(('FFV1',), ('L1',), 2), (('FFV1',), ('L2',), 1), (('FFV1',), ('L3',), 1), (('FFV1',), ('L3',), 2),
                  (('FFV1',), ('L1', 'P0'), 3), (('FFV1',), ('L2', 'P0'), 3), (('VVV1',), ('L2', 'P0'), 1),
                  (('VVVV1',), ('L2', 'P0'), 1), (('FFV2',), ('L1',), 2), (('FFV2',), ('L1',), 3),
                  (('FFV2', 'FFV3'), ('L2',), 1), (('FFV4',), ('L1',), 2), (('FFV4',), ('L2',), 1),
                  (('FFS1',), ('L1',), 2), (('FFS1',), ('L3',), 2), (('GHGHG',), ('L2',), 1)]
        costs = {}

        def check(writer, outputs, target):
            shared = writer.shared_sums(outputs, lambda m, j: 'out[%d, %d]' % (m, j))
            self.assertIsNotNone(shared, writer.name)
            kind = 'terminal' if any(a.startswith('a0') for terms in outputs.values() for a, _ in terms) else 'update'
            costs[writer.name, kind] = (4 * sum(len(terms) for terms in outputs.values()), shared[0])
            for values in writer.coefficient_values():
                a = {name: loop_aloha.VertexValues(name, set())['wV1']
                     for name in ('a', 'a0', 'a1', 'a2', 'a3')}
                names = dict(a, B=values.coefficients, P=values['P%d' % writer.outgoing], out=dict.fromkeys(outputs, 0),
                             M=values['M%d' % writer.outgoing], massive=True, cxmake=complex, fptype=float,
                             times_i=lambda z: 1j * z)
                for line in shared[1] + shared[2]:
                    line = re.sub(r'^\s*(const \w+ )?', '', line).replace('loop::', '').rstrip(';')
                    if line[0] not in '{}' and not line.startswith(('massive =', 'if( massive )')):
                        exec(line, names)
                for key, terms in outputs.items():
                    parts = [eval(component, names) * values.coefficients[index] for component, index in terms]
                    self.assertLess(abs(names['out'][key] - sum(parts)), 1e-12 * sum(map(abs, parts)),
                                    (writer.name, kind, key))
            return vertex_sums(writer, outputs, target)
        vertex_sums = loop_aloha.MadMatrixALOHALoopWriter.vertex_sums
        with mock.patch.object(loop_aloha.MadMatrixALOHALoopWriter, 'vertex_sums', check):
            for complex_mass in (False, True):
                costs.clear()
                text, _ = nlo_virtual.write_loop_helamps(model, wanted, complex_mass)
                self.assertGreaterEqual(len(costs), 2 * len(wanted))
                for name, expected in (('FFV1L2_1', (192, 96)), ('FFV1L1_2', (192, 96)), ('FFV1L3_1', (320, 104)),
                                       ('FFV1L1P0_3', (64, 48))):
                    self.assertEqual(costs[name, 'update'], expected)
                self.assertIn('const bool massive = %s;' % ('cxreal( M ) != 0 || cximag( M ) != 0' if complex_mass
                                                            else 'M != 0'), text)

    def test_undefined_routines(self):
        header = 'inline void FFV1_0( const int a ) {}\nvoid VVV1P0_1(int b);\n'
        self.assertEqual(nlo_virtual.undefined_routines(header, ['FFV1_0', 'VVV1P0_1', 'R2_GG_1_0']), ['R2_GG_1_0'])

    MANIFEST = {'library_process_id': 'PMM_B1_V', 'library_model': 'loop_sm',
                'fingerprint': '8d1f1e2dd877cd14', 'split_order_names': ['QCD', 'QED'],
                'filter_prefix': '', 'flavour_count': 3}

    def test_bridge_include(self):
        """nlo_virtual.inc names the library for virtual_madmatrix.f, in fixed form"""
        text = nlo_virtual.bridge_include(self.MANIFEST, 2)
        self.assertIn("      PARAMETER (NLO_VIRTUAL_LIBRARY=\n     $ 'PMM_B1_V')", text)
        self.assertIn("      PARAMETER (NLO_VIRTUAL_SPLIT_ORDERS=\n     $ 'QCD,QED')", text)
        self.assertIn("      PARAMETER (NLO_VIRTUAL_FILTER_PREFIX=\n     $ '')", text)
        self.assertIn('      PARAMETER (NLO_VIRTUAL_NFLAVOURS=3)', text)
        self.assertIn('      PARAMETER (NLO_VIRTUAL_NSQSO_BORN=2)', text)
        self.assertTrue(all(len(line) <= 72 for line in text.splitlines()))
        self.assertRaises(nlo_virtual.NloVirtualError, nlo_virtual.bridge_include,
                          dict(self.MANIFEST, library_model="it's"), 1)

    def test_bridge_fragment_in_the_makefile(self):
        """The makefile of an mg7 output includes nlo_virtual.mk after LIBDIR. The fragment
        links the bridge in place of MadLoop and keeps the makefile's default goal
        (make 3.81 included)"""
        template = pjoin(os.path.dirname(nlo_virtual.__file__), os.pardir, 'Template', 'NLO',
                         'SubProcesses', 'makefile_fks_dir')
        with open(template) as stream:
            text = stream.read()
        makefile = pjoin(self.tmp, 'makefile_fks_dir')
        with open(makefile, 'w') as stream:
            stream.write(text)
        nlo_virtual.include_bridge_fragments(makefile)
        with open(makefile) as stream:
            self.assertIn('LIBDIR = $(abspath ../../lib/)/\n# the C++ virtual (madmatrix/nlo_virtual.py)\n'
                          '-include nlo_virtual.mk\n', stream.read())
        make = shutil.which('make')
        if not make:
            return
        with open(pjoin(self.tmp, 'nlo_virtual.mk'), 'w') as stream:
            stream.write(nlo_virtual.bridge_fragment(self.MANIFEST))
        with open(pjoin(self.tmp, 'makefile'), 'w') as stream:
            stream.write('LIBDIR = lib/\nlibmadloop = libMadLoop.a\n-include nlo_virtual.mk\n'
                         'first:\n\t@echo goal $(libmadloop) [$(libcuttools)]\n')
        import subprocess
        def run(*args):
            return subprocess.run([make, '-s'] + list(args), cwd=self.tmp, capture_output=True, text=True)
        self.assertEqual(run().stdout.strip(), 'goal virtual_madmatrix.o nlo_virtual_running.o []')


if __name__ == '__main__':
    unittest.main()

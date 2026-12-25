"""The directory of the C++ virtual in an mg7 NLO output (madmatrix/nlo_virtual.py). Its library is
checked against MadLoop's virtual by tests/input_files/loop_virtual_harness.py, which writes its
kernel and rescue with the same functions."""

import os
import shutil
import tempfile
import unittest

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
        vdir = pjoin(output, 'SubProcesses', 'P0_x', 'V0_x')
        heptools = self.write_libraries('libcollier.a')
        words = ['-L%s/lib/' % output, '-lcts', '-ldhelas', '-lmodel', '-liregi', '-L%s' % heptools, '-lninja',
                 '-L%s' % heptools, '-lcollier']
        os.makedirs(pjoin(output, 'lib'))
        open(pjoin(output, 'lib', 'libcts.a'), 'w').close()
        out = nlo_virtual.double_link_words(words, output, vdir)
        self.assertEqual(out, ['-L%s/lib' % output, pjoin(output, 'lib', 'libcts.a'), '-L' + heptools, '-lninja',
                               '-L' + heptools, pjoin(heptools, 'libcollier.a'), '-Wl,-rpath,' + heptools])
        # no static CutTools: refused
        os.remove(pjoin(output, 'lib', 'libcts.a'))
        self.assertRaises(nlo_virtual.NloVirtualError, nlo_virtual.double_link_words, words, output, vdir)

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
        dirpath = pjoin(output, 'SubProcesses', 'PMM_B1_V')
        libraries = [(['-DMADMATRIX_LOOP_NINJA'], [], None),
                     (['-DMADMATRIX_LOOP_COLLIER'], [('LoopCollier.f90', '/h/include')], None),
                     (['-DMADMATRIX_LOOP_CUTTOOLS'], [('LoopCutTools.f90', None)], ['%s/lib/libcts.a' % output])]
        self.assertTrue(nlo_virtual.has_rescue(libraries))
        self.assertFalse(nlo_virtual.has_rescue(libraries[:2]))
        text = nlo_virtual.build_fragment('P0_x', 'V0_x', libraries, ['-L/h', '-lninja'], 'gfortran-14', output, dirpath)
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
        """The words of LINKLIBS in MadLoop's makefile, $(LIBDIR) the output's lib directory"""
        with open(pjoin(self.tmp, 'makefile'), 'w') as stream:
            stream.write('LIBDIR = ../../../lib/\nLINKLIBS =  -L$(LIBDIR) -lcts -L/h/lib/ -lninja\nall: x\n')
        self.assertEqual(nlo_virtual.madloop_link_words(self.tmp, '/o/lib/'),
                         ['-L/o/lib/', '-lcts', '-L/h/lib/', '-lninja'])

    def test_undefined_routines(self):
        header = 'inline void FFV1_0( const int a ) {}\nvoid VVV1P0_1(int b);\n'
        self.assertEqual(nlo_virtual.undefined_routines(header, ['FFV1_0', 'VVV1P0_1', 'R2_GG_1_0']), ['R2_GG_1_0'])


if __name__ == '__main__':
    unittest.main()

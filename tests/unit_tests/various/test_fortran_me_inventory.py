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
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""Tests of madgraph/various/fortran_me_inventory.py and gate G7.

G7 (dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md, Phase 3e): an
``output --me_exporter=mg7`` NLO output holds no generated Fortran
matrix-element code and calls none at run time. TestGateG7 lists the call
edges into such code that the output still has, each with the phase that
removes it, and fails on an edge that is not listed as on a listed edge that
is gone. dev/notes/nlo_mg7_fortran_free_phase3e.md has the inventory of the
validation processes and how to read it.
"""

from __future__ import absolute_import

import glob
import os
import re
import shutil
import tarfile
import tempfile
import unittest

import madgraph.interface.master_interface as master_cmd
import madgraph.various.fortran_me_inventory as inventory


def write(path, text):
    directory = os.path.dirname(path)
    if not os.path.isdir(directory):
        os.makedirs(directory)
    with open(path, 'w') as stream:
        stream.write(text)


def fixed(*lines):
    """Fixed-form source: a line that starts with '&' continues the previous
    statement (column 6), one that starts with 'c ' is a comment, any other
    is a statement from column 7."""
    result = []
    for line in lines:
        if line.startswith('&'):
            result.append('     ' + line)
        elif line[:2] in ('c ', 'C ', '* '):
            result.append(line)
        else:
            result.append('      ' + line)
    return '\n'.join(result) + '\n'


class TestFortranReading(unittest.TestCase):
    """The units of a file and the names they reference."""

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='fortran_inventory_')
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def units(self, name, text):
        path = os.path.join(self.tmp, name)
        write(path, text)
        units, interfaces = inventory.parse_units(path)
        return dict((unit.name, unit) for unit in units), interfaces

    def test_fixed_form_references(self):
        """CALL statements, function references and routines passed as
        arguments, but nothing from comments or strings; continuation lines
        and included declarations."""
        write(os.path.join(self.tmp, 'momenta.inc'),
              fixed('double precision p(0:3)', 'common/to_momenta/p'))
        units, _ = self.units('main.f', fixed(
            'program main',
            "include 'momenta.inc'",
            'double precision dot, x',
            'external fcn',
            'c call commented(1)',
            'x = dot(p, p) + p(1)',
            'call integrate(fcn,',
            '& x) ! call trailing(2)',
            "write(*,*) 'call quoted(3)'",
            'end',
            'double precision function dot(a, b)',
            'double precision a(0:3), b(0:3)',
            'dot = a(0)*b(0)',
            'end'))
        main = units['main']
        self.assertEqual(main.kind, 'program')
        self.assertEqual([name for name, _ in main.calls], ['integrate'])
        self.assertIn('dot', [name for name, _ in main.functions])
        self.assertIn('fcn', [name for name, _ in main.arguments])
        self.assertIn('fcn', main.externals)
        self.assertIn('p', main.arrays)
        self.assertEqual(units['dot'].kind, 'function')
        self.assertEqual(units['dot'].dummies, set(['a', 'b']))
        self.assertEqual(units['dot'].symbol(), 'dot_')

    def test_free_form_scopes(self):
        """Module procedures, internal procedures, module variables, typed
        declarations with kind selectors, interface blocks and ENTRY."""
        units, interfaces = self.units('kinematics.f90', '\n'.join([
            'module kinematics',
            '  implicit none',
            '  real(kind(1d0)) :: table(10)',
            '  interface',
            '    subroutine c_side(x) bind(c)',
            '      real(kind(1d0)) :: x',
            '    end subroutine',
            '  end interface',
            'contains',
            '  subroutine fill(n)',
            '    integer, intent(in) :: n',
            '    table(n) = helper(n)',
            '    call c_side(table(n))',
            '  contains',
            '    real(kind(1d0)) function helper(k)',
            '      integer :: k',
            '      helper = k',
            '    end function',
            '  end subroutine fill',
            'end module kinematics',
            'subroutine legacy(x)',
            '  use kinematics',
            '  real(kind(1d0)) :: x, arg',
            '  x = table(1) + exp(arg)',
            '  return',
            '  entry legacy_alias(x)',
            '  call fill(2)',
            'end subroutine',
        ]) + '\n')
        self.assertEqual(interfaces, set(['c_side']))
        self.assertNotIn('c_side', units)
        fill, helper, legacy = units['fill'], units['helper'], units['legacy']
        self.assertEqual(fill.symbol(), '__kinematics_MOD_fill')
        self.assertIs(helper.container, fill)
        self.assertIs(fill.contained['helper'], helper)
        self.assertEqual(legacy.symbol(), 'legacy_')
        self.assertEqual(legacy.uses, set(['kinematics']))
        self.assertIn('arg', legacy.declared)
        self.assertIs(units['legacy_alias'].parent, legacy)

        inv = inventory.Inventory.__new__(inventory.Inventory)
        inv.modules = {'kinematics': units['kinematics']}
        # table is an array of the module legacy uses: not a function,
        # even when a function of that name exists elsewhere
        elsewhere = inventory.Unit('function', 'table', 'other.f', 1)
        found = inv.callees(legacy, {'table': [elsewhere], 'fill': [fill]},
                            set(['table']))
        self.assertEqual([(name, how) for name, _, how, _ in found],
                         [('fill', 'call')])
        # an internal procedure resolves inside its host
        found = inv.callees(fill, {}, set())
        self.assertEqual([(name, how, hits) for name, _, how, hits in found],
                         [('helper', 'function', [helper])])


class TestClassification(unittest.TestCase):

    def test_kinds(self):
        expected = {
            'SubProcesses/P0_uux_emep/matrix_1.f': 'real',
            'SubProcesses/P0_uux_emep/born.f': 'born',
            'SubProcesses/P0_uux_emep/born_hel.f': 'born',
            'SubProcesses/P0_uux_emep/b_sf_001.f': 'born_colour',
            'SubProcesses/P0_uux_emep/sborn_sf.f': 'born_colour',
            'SubProcesses/P0_uux_emep/born_support.f': 'born_glue',
            'SubProcesses/P0_uux_emep/born_facades.f': 'born_glue',
            'Source/BornSupport/p1/matrix.f': 'born',
            'Source/BornSupport/p1/adapter.f': 'born_glue',
            'Source/BornSupport/p1/helicity_sampler.f': 'born_glue',
            'Source/BornSupport/c1/metadata.f': 'born_glue',
            'Source/BornSupport/deps/helas_FFV1_0.f': 'born',
            'Source/BornSupport/mc_born_support.f90': 'born_glue',
            'Source/BornSupport/mc_born_madmatrix.f90': 'born_glue',
            'SubProcesses/P0_uux_emep/born_cnt_1.f': 'extra_cnt',
            'SubProcesses/P0_uux_emep/extra_cnt_wrapper.f': 'extra_cnt',
            'SubProcesses/P0_uux_emep/ewsudakov_wrapper.f': 'ew_sudakov',
            'SubProcesses/P0_uux_emep/ewsudakov_me_1.f': 'ew_sudakov',
            'SubProcesses/P0_uux_emep/ewsudakov_functions.f': 'driver',
            # a MadLoop file is virtual whatever its name, but for the
            # reduction calls and MadLoop's machinery
            'SubProcesses/P0_uux_emep/V0_uux_emep/born_matrix.f': 'virtual',
            'SubProcesses/P0_uux_emep/V0_uux_emep/matrix_1.f': 'virtual',
            'SubProcesses/P0_uux_emep/V0_uux_emep/loop_matrix.f': 'virtual',
            'SubProcesses/P0_uux_emep/V0_uux_emep/mp_compute_loop_coefs.f':
                'virtual',
            'SubProcesses/P0_uux_emep/V0_uux_emep/loop_CT_calls_1.f':
                'virtual_glue',
            'SubProcesses/P0_uux_emep/V0_uux_emep/COLLIER_interface.f':
                'virtual_glue',
            'SubProcesses/P0_uux_emep/V0_uux_emep/MadLoopCommons.f':
                'virtual_glue',
            'Source/DHELAS/FFV1_0.f': 'helas',
            'Source/DHELAS/aloha_functions.f': 'helas_functions',
            'Source/MODEL/couplings.f': 'model',
            'SubProcesses/P0_uux_emep/fks_singular.f': 'driver',
            'SubProcesses/P0_uux_emep/real_me_chooser.f': 'driver',
            'SubProcesses/P0_uux_emep/nlo_real_offload.f90': 'driver',
            'Source/kin_functions.f': 'driver',
        }
        for path, kind in expected.items():
            self.assertEqual(inventory.classify(path), kind, path)
        self.assertEqual(
            inventory.generic_path('SubProcesses/P0_a/V0_b/loop_matrix.f'),
            'SubProcesses/P*/V*/loop_matrix.f')

    def test_export_lists(self):
        tmp = tempfile.mkdtemp(prefix='fortran_inventory_')
        self.addCleanup(shutil.rmtree, tmp, True)
        write(os.path.join(tmp, 'exports.map'),
              '{\n  global: __mc_born_support_MOD_*; '
              '__mc_born_types_MOD_*;\n  local: *;\n};\n')
        write(os.path.join(tmp, 'exports.list'),
              '___mc_born_support_MOD_*\n___mc_born_types_MOD_*\n')
        expected = ['__mc_born_support_MOD_*', '__mc_born_types_MOD_*']
        for name in ('exports.map', 'exports.list'):
            self.assertEqual(
                inventory.export_patterns(os.path.join(tmp, name)), expected)


class TestInventoryOfATree(unittest.TestCase):
    """The inventory of a small output tree: the link line make gives, the
    linker's resolution order and the scope of a shared library."""

    MAKEFILE = '\n'.join([
        'include ../analyse_opts',
        'LIBDIR = ../../lib/',
        'OBJECTS = driver_mintFO.o chooser.o matrix_1.o born.o helpers.o',
        'ifdef madloop',
        'NLOLIBS = -lMadLoop',
        'endif',
        'madevent_mintFO: $(OBJECTS)',
        '\t$(FC) -o madevent_mintFO $(FO_ANALYSE) $(OBJECTS) -L$(LIBDIR) '
        '$(NLOLIBS) -ldhelas -lgeneric -lmc_born_support -lnlo_real_bridge',
        '']) + '\n'

    def setUp(self):
        self.output = tempfile.mkdtemp(prefix='fortran_inventory_')
        self.addCleanup(shutil.rmtree, self.output, True)
        out = self.output
        pdir = os.path.join(out, 'SubProcesses', 'P0_test')
        write(os.path.join(pdir, 'fks_info.inc'), '')
        write(os.path.join(pdir, 'makefile'), self.MAKEFILE)
        write(os.path.join(pdir, 'driver_mintFO.f'), fixed(
            'program driver',
            'double precision dot, p(0:3), x',
            'call smatrix_real(p, x)',
            'x = dot(p, p)',
            'call born_evaluate(p, x)',
            'call sloopmatrix(p, x)',
            'call analysis_end',
            'end'))
        write(os.path.join(pdir, 'chooser.f'), fixed(
            'subroutine smatrix_real(p, ans)',
            'double precision p(0:3), ans',
            'call smatrix1(p, ans)',
            'end'))
        write(os.path.join(pdir, 'matrix_1.f'), fixed(
            'subroutine smatrix1(p, ans)',
            'double precision p(0:3), ans',
            'call ffv1_0(p, ans)',
            'end'))
        write(os.path.join(pdir, 'born.f'), fixed(
            'subroutine sborn(p, ans)',
            'double precision p(0:3), ans',
            'ans = 1d0',
            'end'))
        write(os.path.join(pdir, 'helpers.f'), fixed(
            'double precision function dot(a, b)',
            'double precision a(0:3), b(0:3)',
            'dot = a(0)*b(0)',
            'end'))
        vdir = os.path.join(pdir, 'V0_test')
        write(os.path.join(vdir, 'loop_matrix.f'), fixed(
            'subroutine sloopmatrix(p, ans)',
            'double precision p(0:3), ans',
            'ans = 0d0',
            'end'))
        # a standalone check program: in no library
        write(os.path.join(vdir, 'check_sa.f'), fixed(
            'program check',
            'end',
            'double precision function dot(a, b)',
            'double precision a(0:3), b(0:3)',
            'dot = 0d0',
            'end'))
        write(os.path.join(out, 'FixedOrderAnalysis', 'analysis_dummy.f'),
              fixed('subroutine analysis_end', 'end'))
        for name in ('dbook', 'open_output_files_dummy', 'HwU_dummy'):
            write(os.path.join(out, 'FixedOrderAnalysis', name + '.f'),
                  fixed('subroutine %s_unused' % name.lower(), 'end'))
        write(os.path.join(out, 'Source', 'kin_functions.f'), fixed(
            'double precision function dot(a, b)',
            'double precision a(0:3), b(0:3)',
            'dot = -1d0',
            'end'))
        write(os.path.join(out, 'Source', 'DHELAS', 'FFV1_0.f'), fixed(
            'subroutine ffv1_0(p, ans)',
            'double precision p(0:3), ans',
            'end'))
        support = os.path.join(out, 'Source', 'BornSupport')
        write(os.path.join(support, 'exports.map'),
              '{\n  global: __mc_born_support_MOD_*;\n  local: *;\n};\n')
        write(os.path.join(support, 'mc_born_support.f90'), '\n'.join([
            'module mc_born_support',
            'contains',
            '  subroutine born_evaluate(p, ans)',
            '    double precision :: p(0:3), ans',
            '    call mcb_provider_1(p, ans)',
            '  end subroutine',
            'end module']) + '\n')
        write(os.path.join(support, 'p1', 'adapter.f'), fixed(
            'subroutine mcb_provider_1(p, ans)',
            'double precision p(0:3), ans',
            'call sborn(p, ans)',
            'end'))
        # the provider's own copy of the Born, which the library does not
        # export: the executable cannot reach it, and the library reaches
        # it, not born.f
        write(os.path.join(support, 'p1', 'matrix.f'), fixed(
            'subroutine sborn(p, ans)',
            'double precision p(0:3), ans',
            'ans = 2d0',
            'end'))
        os.makedirs(os.path.join(out, 'lib'))

    def test_link_line_and_resolution(self):
        self.assertEqual(inventory.launch_make_variables(self.output),
                         ['madloop=true'])
        result = inventory.inventory(self.output)
        self.assertEqual(result['link_lines'], {'P0_test': None})
        self.assertEqual(result['unresolved_objects'], [])
        self.assertEqual(result['unknown_libraries'], [])
        self.assertEqual(
            inventory.gated_signatures(result),
            {('smatrix_real', 'SubProcesses/P*/chooser.f', 'real'):
             ['madevent_mintFO'],
             # the Fortran provider's adapter calls its copy of the Born
             ('mcb_provider_1', 'Source/BornSupport/p1/adapter.f', 'born'):
             ['madevent_mintFO'],
             ('driver', 'SubProcesses/P*/driver_mintFO.f', 'virtual'):
             ['madevent_mintFO']})
        self.assertEqual(result['reached'], {
            'real': ['SubProcesses/P0_test/matrix_1.f'],
            'helas': ['Source/DHELAS/FFV1_0.f'],
            'born_glue': ['Source/BornSupport/mc_born_support.f90',
                          'Source/BornSupport/p1/adapter.f'],
            'born': ['Source/BornSupport/p1/matrix.f'],
            'virtual': ['SubProcesses/P0_test/V0_test/loop_matrix.f']})
        # dot resolves to the object, before the library and never to the
        # check program
        inv = inventory.Inventory(self.output)
        edges, _ = inv.reach('P0_test', 'madevent_mintFO')
        dots = set(callee.path for _, name, _, _, callee, _ in edges
                   if name == 'dot')
        self.assertEqual(dots, set([os.path.join(
            self.output, 'SubProcesses', 'P0_test', 'helpers.f')]))

    def test_without_make(self):
        """Without a link line every file is followed: the entries can only
        grow."""
        linked = inventory.gated_signatures(inventory.inventory(self.output))
        pooled = inventory.inventory(self.output, make='false')
        self.assertTrue(pooled['link_lines']['P0_test'])
        self.assertTrue(set(linked) <= set(
            inventory.gated_signatures(pooled)))


class TestGateG7(unittest.TestCase):
    """Gate G7 on a grouped ``p p > e+ e- [QCD]`` output of
    ``--me_exporter=mg7``: its run-time executables call generated Fortran
    matrix elements only through the edges of ALLOWED.

    An edge is (calling routine, its file with the P and MadLoop directories
    written P* and V*, kind of the code called). The owner says which piece
    of dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md removes the
    edge. When a piece lands, remove its edges: the test fails on an edge
    that is gone as on a new one.
    """

    # The Born, its linked forms and its extra counterterms are evaluated by
    # the MadMatrix NLO Born libraries, through glue that is no matrix
    # element (Phase 3e, "The Born part": born_facades.f and the adapters of
    # libmc_born_support). The virtual is the C++ one, through MadLoop's
    # entry points in virtual_madmatrix.f (Phase 3d, the bridge); the output
    # has no MadLoop file (test_no_fortran_virtual_files).
    ALLOWED = {}

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='gate_g7_')
        cls.output = os.path.join(cls.tmp, 'DY')
        interface = master_cmd.MasterCmd()
        interface.no_notification()
        interface.options['nlo_flavor_grouping'] = True
        for line in ['set low_mem_multicore_nlo_generation False --no_save',
                     'set automatic_html_opening False --no_save',
                     'generate p p > e+ e- [QCD]',
                     'output %s --me_exporter=mg7 -nojpeg' % cls.output]:
            interface.exec_cmd(line, errorhandling=False, printcmd=False,
                               precmd=True, postcmd=True)
        cls.result = inventory.inventory(cls.output)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def describe(self, signatures):
        lines = []
        for signature in sorted(signatures):
            examples = [entry for entry in self.result['entries']
                        if entry['run'] and
                        inventory.entry_signature(entry) == signature]
            lines.append('%s (%s) -> %s' % signature)
            for entry in examples[:1]:
                lines.append('    %s:%d calls %s (%s), e.g. %s' % (
                    entry['caller_file'], entry['line'], entry['callee'],
                    entry['callee_file'],
                    ' > '.join(entry['chain'] + [entry['callee']])))
        return '\n'.join(lines)

    def test_link_lines(self):
        """make gives the link line of every P directory, and every library
        on it is known: the edges below are those of the executables."""
        self.assertTrue(self.result['link_lines'])
        self.assertEqual(dict((pdir, error) for pdir, error in
                              self.result['link_lines'].items() if error),
                         {})
        self.assertEqual(self.result['unknown_libraries'], [])

    def test_no_new_fortran_matrix_element_entry(self):
        observed = inventory.gated_signatures(self.result)
        new = set(observed) - set(self.ALLOWED)
        self.assertFalse(new, 'New run-time calls into generated Fortran '
                         'matrix elements in an --me_exporter=mg7 output '
                         '(gate G7):\n' + self.describe(new))

    def test_no_fortran_real_files(self):
        """Phase 3e item 2b: no Fortran real matrix element, in the output
        or its archive, nor any rule or script that builds one. The EW
        Sudakov wrapper of a process without Sudakov terms is gone too."""
        self.assertEqual(glob.glob(os.path.join(
            self.output, 'SubProcesses', 'P*', 'matrix_[0-9]*.f')), [])
        archive = os.path.join(self.output, 'amcatnlo.tar.gz')
        self.assertTrue(os.path.exists(archive))
        with tarfile.open(archive) as tar:
            self.assertEqual([name for name in tar.getnames()
                              if re.search(r'/matrix_[0-9]+\.f$', name)], [])
        self.assertFalse(os.path.exists(os.path.join(
            self.output, 'Utilities', 'build_openmp_benchmark.sh')))
        with open(os.path.join(self.output, 'SubProcesses',
                               'makefile_fks_dir')) as stream:
            makefile = stream.read()
        self.assertNotIn('matrix_*', makefile.split('ifeq ($(openmp),true)')[1]
                         .split('endif')[0])
        self.assertNotIn('REAL_ME_OBJS', makefile)
        self.assertEqual(sorted(path for path, kind in self.result['files'].items()
                                if kind in ('real', 'ew_sudakov')), [])

    def test_no_fortran_born_files(self):
        """Phase 3e, the Born part: no Fortran Born, linked Born or extra
        counterterm, in the P directories or in the providers of the native
        Born library, which only adapt the MadMatrix Born libraries."""
        found = []
        for pattern in ('born.f', 'born_hel.f', 'sborn_sf.f', 'b_sf_*.f',
                        'born_cnt_*.f', 'extra_cnt_wrapper.f'):
            found += glob.glob(os.path.join(self.output, 'SubProcesses', 'P*',
                                            pattern))
        support = os.path.join(self.output, 'Source', 'BornSupport')
        found += glob.glob(os.path.join(support, 'p*', 'matrix.f'))
        found += glob.glob(os.path.join(support, 'deps'))
        self.assertEqual(found, [])
        self.assertTrue(glob.glob(os.path.join(
            self.output, 'SubProcesses', 'P*', 'born_facades.f')))
        self.assertEqual(sorted(path for path, kind in self.result['files'].items()
                                if kind in ('born', 'born_colour', 'extra_cnt')), [])

    def test_no_fortran_virtual_files(self):
        """Phase 3d, G7: no MadLoop virtual (V directory), quadruple-precision
        model or Fortran ALOHA routine, in the output or its archive. A P
        directory with a virtual keeps MadLoop5_resources, where the C++
        virtual reads MadLoopParams.dat and writes its filters."""
        self.assertEqual(glob.glob(os.path.join(
            self.output, 'SubProcesses', 'P*', 'V*')), [])
        self.assertEqual(glob.glob(os.path.join(
            self.output, 'Source', 'DHELAS', '*_[0-9].f')), [])
        self.assertEqual(glob.glob(os.path.join(
            self.output, 'Source', 'MODEL', 'mp_*.f')), [])
        virtuals = glob.glob(os.path.join(
            self.output, 'SubProcesses', 'P*', 'nlo_virtual_manifest.json'))
        self.assertTrue(virtuals)
        for manifest in virtuals:
            self.assertTrue(os.path.exists(os.path.join(
                os.path.dirname(manifest), 'MadLoop5_resources',
                'MadLoopParams.dat')))
        with tarfile.open(os.path.join(self.output, 'amcatnlo.tar.gz')) as tar:
            self.assertEqual([name for name in tar.getnames()
                              if re.search(r'SubProcesses/P[^/]*/V[^/]*/', name)], [])
        # G7 over the files: none of a matrix-element kind is left
        self.assertEqual(sorted(path for path, kind in self.result['files'].items()
                                if kind in inventory.ME_KINDS), [])

    def test_allowed_entries_are_current(self):
        observed = inventory.gated_signatures(self.result)
        gone = set(self.ALLOWED) - set(observed)
        self.assertFalse(gone, 'These calls are gone: remove them from '
                         'TestGateG7.ALLOWED:\n' + '\n'.join(
                             '%s (%s) -> %s: %s' % (key + (self.ALLOWED[key],))
                             for key in sorted(gone)))


if __name__ == '__main__':
    unittest.main()

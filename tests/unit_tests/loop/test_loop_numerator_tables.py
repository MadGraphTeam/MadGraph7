################################################################################
#
# Copyright (c) 2026 The MadGraph5_aMC@NLO Development team and Contributors
#
# This file is a part of the MadGraph5_aMC@NLO project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph5_aMC@NLO license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""The tables that the C++ virtual reads besides the loop coefficients
(madmatrix/loop_numerator.py, dev/notes/nlo_madmatrix_virtual_phase3d.md, step
4), where they are computed in Python from what MadLoop computes in Fortran or
in its exporter: the identical-particle correction of each flavour row
(BROKEN_SYM) and the loop groups with a Higgs effective vertex (CutTools' rank
allowance)."""

import fractions
import itertools
import os
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import Mock

import madgraph.core.base_objects as base_objects
import madgraph.iolibs.export_v4 as export_v4
import madgraph.loop.loop_exporters as loop_exporters
from madmatrix import loop_numerator


def process(initial, final):
    """A process with these PDG codes, as the exporters read its legs"""
    legs = base_objects.LegList(
        [base_objects.Leg({'id': pdg, 'number': i + 1, 'state': False})
         for i, pdg in enumerate(initial)] +
        [base_objects.Leg({'id': pdg, 'number': len(initial) + i + 1, 'state': True})
         for i, pdg in enumerate(final)])
    return base_objects.Process({'legs': legs})


# The data of BROKEN_SYM, from the process (export_v4's _get_broken_symmetry_data)
# or written out: two merged quarks with two leptons, three merged quarks and two
# merged antiquarks, and two components of decay blocks of two legs each
PROCESSES = (((81, -81), (11, -11, 81, 81)), ((81, 81), (81, 81, 81, -81, -81)))
DECAY_BLOCKS = {'ncomponents': 2, 'nentries': 4, 'component_starts': [1, 3], 'component_ends': [2, 4],
                'component_old_factors': [2, 2], 'pid_list': [24, 24, 21, 21],
                'block_starts': [3, 5, 7, 8], 'block_lengths': [2, 2, 1, 1]}


class TestBrokenSymmetryFactor(unittest.TestCase):
    """broken_symmetry_factor, which writes the BROKEN_SYM of every flavour row
    into the C++ virtual's tables, against MadLoop's BROKEN_SYM itself
    (fortran_matrix_broken_sym_fct.inc), compiled, on every row of flavour
    indices 1 to 3"""

    def cases(self):
        for initial, final in PROCESSES:
            data = export_v4.ProcessExporterFortran._get_broken_symmetry_data(
                process(initial, final), len(initial))
            yield len(initial) + len(final), data
        yield 8, DECAY_BLOCKS

    def fortran(self, nexternal, data, rows):
        """BROKEN_SYM of each row, from the Fortran template"""
        compiler = shutil.which(os.environ.get('FC', 'gfortran'))
        if compiler is None:
            self.skipTest('no Fortran compiler')
        function = export_v4.ProcessExporterFortran._make_broken_sym_fortran_function(
            'BROKEN_SYM', data, nexternal_decl=nexternal)
        program = '\n'.join([
            '      PROGRAM BROKEN_SYM_TEST',
            '      INTEGER NEXTERNAL',
            '      PARAMETER (NEXTERNAL=%d)' % nexternal,
            '      INTEGER FLAV(NEXTERNAL), BROKEN_SYM, I, IOS',
            '      DO',
            '        READ(*,*,IOSTAT=IOS) (FLAV(I),I=1,NEXTERNAL)',
            '        IF (IOS.NE.0) EXIT',
            '        WRITE(*,*) BROKEN_SYM(FLAV)',
            '      ENDDO',
            '      END', ''])
        directory = tempfile.mkdtemp(prefix='broken_sym_')
        self.addCleanup(shutil.rmtree, directory, True)
        with open(os.path.join(directory, 'test.f'), 'w') as stream:
            stream.write(program + function + '\n')
        subprocess.run([compiler, '-ffixed-line-length-132', 'test.f', '-o', 'test'], cwd=directory,
                       check=True, capture_output=True)
        result = subprocess.run([os.path.join(directory, 'test')], cwd=directory, check=True,
                                capture_output=True, text=True,
                                input=''.join(' '.join(str(f) for f in row) + '\n' for row in rows))
        return [int(line) for line in result.stdout.split()]

    def test_rows_against_fortran(self):
        for nexternal, data in self.cases():
            rows = [list(row) for row in itertools.product((1, 2, 3), repeat=nexternal)]
            expected = self.fortran(nexternal, data, rows)
            self.assertEqual(len(expected), len(rows))
            self.assertEqual([loop_numerator.broken_symmetry_factor(data, row) for row in rows], expected)
            # the corrections cover each identical-particle factor: 1 for equal flavours,
            # the factor itself for flavours that all differ
            self.assertEqual(min(expected), 1)
            factor = 1
            for old in data['component_old_factors']:
                factor *= old
            self.assertEqual(max(expected), factor)

    def test_values(self):
        """Two merged quarks: the correction undoes their 1/2 when their
        flavours differ; three of them and two antiquarks: 3! 2! over the
        factorials of the equal flavours"""
        data = export_v4.ProcessExporterFortran._get_broken_symmetry_data(process(*PROCESSES[0]), 2)
        self.assertEqual(data['component_old_factors'], [2])
        self.assertEqual(loop_numerator.broken_symmetry_factor(data, [1, 1, 1, 1, 2, 2]), 1)
        self.assertEqual(loop_numerator.broken_symmetry_factor(data, [1, 1, 1, 1, 1, 2]), 2)
        data = export_v4.ProcessExporterFortran._get_broken_symmetry_data(process(*PROCESSES[1]), 2)
        self.assertEqual(data['component_old_factors'], [12])
        for row, factor in (([1, 2, 1, 1, 1, 2, 2], 1), ([1, 2, 1, 1, 2, 1, 2], 6), ([1, 1, 1, 2, 3, 1, 2], 12)):
            self.assertEqual(loop_numerator.broken_symmetry_factor(data, row), factor)


class TestDriverTables(unittest.TestCase):
    """set_driver_tables against the MadLoop output of the same process: the
    C++ virtual multiplies by BROKEN_SYM wherever loop_matrix.f does, single
    rows included (LoopProcessExporterFortranSA.virtual_broken_sym_data)"""

    def test_single_row_of_merged_quarks(self):
        """Grouped u d > u d [virt=QCD] has one row, [2, 1, 2, 1], and IDEN 72
        (that of _quark _quark > _quark _quark): MadLoop multiplies by
        BROKEN_SYM = 2, so the C++ tables must too, or every finite part and
        pole is half of MadLoop's"""
        from madgraph.interface.master_interface import MasterCmd
        output = tempfile.mkdtemp(prefix='loop_tables_')
        self.addCleanup(shutil.rmtree, output, True)
        cmd = MasterCmd()
        for line in ('set automatic_html_opening False', 'set nlo_flavor_grouping True',
                     'import model loop_sm', 'generate u d > u d [virt=QCD]',
                     'output standalone_fortran %s -f' % os.path.join(output, 'ud')):
            cmd.exec_cmd(line, errorhandling=False)
        mes = cmd._curr_matrix_elements.get_matrix_elements()
        self.assertEqual(len(mes), 1)
        writer = loop_numerator.LoopNumeratorWriter(mes[0], 'ud')
        self.assertEqual(writer.flavour_rows, [[2, 1, 2, 1]])
        self.assertEqual(writer.iden, 72)
        self.assertEqual(writer.broken_sym, [2])
        # loop_matrix.f divides by IDEN and multiplies by BROKEN_SYM
        subprocesses = os.path.join(output, 'ud', 'SubProcesses')
        [pdir] = [d for d in os.listdir(subprocesses) if d.startswith('P')]
        with open(os.path.join(subprocesses, pdir, 'loop_matrix.f')) as stream:
            self.assertIn('BROKEN_SYM(FLAVOR))', stream.read())

    def test_rule_without_merged_particles(self):
        """One row without merged particles: no BROKEN_SYM, on both sides"""
        me = Mock()
        me.get.return_value = [process((2, 2), (2, 2))]
        me.get_nexternal_ninitial.return_value = (4, 2)
        model = Mock()
        model.get.return_value = {}
        me.get.return_value[0].set('model', model)
        self.assertIsNone(loop_exporters.LoopProcessExporterFortranSA.virtual_broken_sym_data(me, 1))
        self.assertIsNotNone(loop_exporters.LoopProcessExporterFortranSA.virtual_broken_sym_data(me, 2))


class TestHEFTVertex(unittest.TestCase):
    """loop_group_has_HEFT_vertex: whether a loop of a group has a vertex of
    massless vectors and massive scalars only, at least one of each, for which
    CutTools allows one more rank. MadLoop's TIR_interface.f and the C++
    virtual's tables (group_heft) both take it from there."""

    @staticmethod
    def wavefunction(spin, mass, mothers=(), loop_mother=None):
        wf = Mock()
        wf.get = {'spin': spin, 'mass': mass, 'mothers': list(mothers)}.get
        wf.get_loop_mother.return_value = loop_mother
        return wf

    def amplitude(self, *vertices):
        """A loop amplitude whose loop wavefunctions have these mothers, the
        last one the final loop wavefunction"""
        loop = None
        for mothers in vertices:
            loop = self.wavefunction(3, 'ZERO', mothers=mothers, loop_mother=loop)
        amplitude = Mock()
        amplitude.get_final_loop_wavefunction.return_value = loop
        return amplitude

    def test_vertices(self):
        wf = self.wavefunction
        gluon, higgs, top = wf(3, 'ZERO'), wf(1, 'MH'), wf(2, 'MT')
        ghost = wf(1, 'ZERO')
        heft = (gluon, higgs)
        self.assertTrue(loop_exporters.loop_group_has_HEFT_vertex([self.amplitude(heft)]))
        # anywhere along the loop, and in any amplitude of the group
        self.assertTrue(loop_exporters.loop_group_has_HEFT_vertex([self.amplitude((gluon, gluon), heft, (gluon, top))]))
        self.assertTrue(loop_exporters.loop_group_has_HEFT_vertex(
            [self.amplitude((gluon, top)), self.amplitude((gluon,), heft)]))
        # a massless scalar (the gluon ghost), a fermion or a scalar alone is none
        for mothers in ((gluon, ghost), (gluon, top, higgs), (higgs,), (gluon,), (gluon, gluon)):
            self.assertFalse(loop_exporters.loop_group_has_HEFT_vertex([self.amplitude(mothers)]), mothers)
        self.assertFalse(loop_exporters.loop_group_has_HEFT_vertex([]))



class TestLoopGroupReductions(unittest.TestCase):
    """loop_helas_objects.loop_group_reductions (K49): the reduction calls of
    a loop group, one per set of rows whose loops attach the same
    wavefunctions, each with the first amplitude kept for those rows. MadLoop
    (get_loop_group_reduction_calls) and the C++ tables (LoopNumeratorWriter.
    group_reduction) both take their calls from it."""

    class Amplitude(dict):
        """A loop amplitude as the partition reads it"""

        def __init__(self, name, mothers, mask=None, pairing=None):
            super().__init__()
            self.name = name
            if mask is not None:
                self['flavor_mask'] = mask
            wavefunctions = []
            for number in mothers:
                wf = Mock()
                wf.get.return_value = number
                wavefunctions.append(wf)
            self['mothers'] = wavefunctions
            self['pairing'] = list(pairing or [1] * len(mothers))

    def calls(self, amplitudes, n_flavors):
        import madgraph.loop.loop_helas_objects as loop_helas_objects
        return [(lamp.name, rows) for lamp, rows in
                loop_helas_objects.loop_group_reductions(amplitudes, n_flavors)]

    def test_one_mask_one_call(self):
        """Amplitudes of the same rows, or no flavour rows: the reference's call"""
        A = self.Amplitude
        self.assertEqual(self.calls([A('a', (1, 2), 0b11), A('b', (3, 4), 0b11)], 2), [('a', None)])
        self.assertEqual(self.calls([A('a', (1, 2)), A('b', (3, 4))], 2), [('a', None)])
        self.assertEqual(self.calls([A('a', (1, 2), 0b01), A('b', (3, 4), 0b10)], 0), [('a', None)])

    def test_rows_with_other_wavefunctions(self):
        """The CKM case: the W attached by another wavefunction for the other
        rows gives a second call; rows already covered are not reduced again"""
        A = self.Amplitude
        self.assertEqual(self.calls([A('ud', (5, 7), 0b0011), A('us', (6, 7), 0b1100),
                                     A('ud2', (5, 7), 0b0011)], 4),
                         [('ud', 0b0011), ('us', 0b1100)])
        # a later amplitude of lower rank covers only the rows still open
        self.assertEqual(self.calls([A('a', (5, 7), 0b0011), A('b', (6, 7), 0b0111)], 4),
                         [('a', 0b0011), ('b', 0b0100)])

    def test_same_wavefunctions_share_a_call(self):
        """Loops attaching the same wavefunctions (and pairing) share one
        call for the union of their rows, even when not adjacent"""
        A = self.Amplitude
        self.assertEqual(self.calls([A('a', (5, 7), 0b0001), A('b', (6, 7), 0b0010),
                                     A('c', (5, 7), 0b0100)], 3),
                         [('a', 0b0101), ('b', 0b0010)])
        # the same mothers with another pairing are other momenta
        self.assertEqual(self.calls([A('a', (5, 6, 7), 0b01, pairing=[2, 1]),
                                     A('b', (5, 6, 7), 0b10, pairing=[1, 2])], 2),
                         [('a', 0b01), ('b', 0b10)])

    def test_amplitude_without_mask(self):
        """An amplitude without a mask is kept for every row: it takes the
        rows the earlier calls leave"""
        A = self.Amplitude
        self.assertEqual(self.calls([A('a', (5, 7), 0b001), A('b', (6, 7))], 3),
                         [('a', 0b001), ('b', 0b110)])


    def test_ckm_calls_are_madloop_calls(self):
        """The grouped q qx > w+ g of loop_sm-ckm (q = u c, qx = d~ s~): the
        C++ tables have MadLoop's reduction calls, guard, wavefunctions and
        rank for rank, and the header is written (before K49's port it
        stopped with 'loop amplitude ... reads loop wavefunction ... on rows
        it skips')"""
        from madgraph.interface.master_interface import MasterCmd
        output = tempfile.mkdtemp(prefix='loop_tables_')
        self.addCleanup(shutil.rmtree, output, True)
        cmd = MasterCmd()
        for line in ('set automatic_html_opening False', 'set nlo_flavor_grouping True',
                     'import model loop_sm-ckm', 'define q = u c', 'define qx = d~ s~',
                     'generate q qx > w+ g [virt=QCD]',
                     'output standalone_fortran %s -f' % os.path.join(output, 'wg')):
            cmd.exec_cmd(line, errorhandling=False)
        [me] = cmd._curr_matrix_elements.get_matrix_elements()
        writer = loop_numerator.LoopNumeratorWriter(me, 'wg')
        header = writer.write()
        self.assertIn('group_reduction', header)
        # the Born of the call (born_matrix.f's colour sum): one colour flow, one squared order
        self.assertIn('static void born_sum( const cxtype_sv* AMP, const fptype hel_mult, fptype_sv* ANSB )', header)
        self.assertIn('static constexpr bool chosen_sqso_born[nsqsoborn] = { true };', header)
        self.assertIn('static constexpr int nbornorders = 1, nbornflows = 1;', header)
        self.assertIn('static constexpr int born_squared[nbornorders][nbornorders] = { { 1 } };', header)
        # the loop's squared orders and their powers, for the bridge's metadata (GETORDPOWFROMINDEX_ML5)
        self.assertIn('static constexpr int nsplitorders = %d;' % len(writer.split_orders), header)
        self.assertIn('static constexpr int sqso_powers[nsqso][%d] = { %s };' % (
            max(1, len(writer.split_orders)), ', '.join('{ %s }' % ', '.join(str(p) for p in (list(so) or [0]))
                                                        for so in writer.sqso)), header)
        every = (1 << writer.n_mask) - 1
        ours = [(r['group'], every if r['mask'] is None else r['mask'], tuple(r['mothers']), r['rank'])
                for r in writer.reductions]
        subprocesses = os.path.join(output, 'wg', 'SubProcesses')
        [pdir] = [d for d in os.listdir(subprocesses) if d.startswith('P')]
        text = ''
        for name in sorted(os.listdir(os.path.join(subprocesses, pdir))):
            if name.startswith('loop_CT_calls'):
                with open(os.path.join(subprocesses, pdir, name)) as stream:
                    text += re.sub(r'\n     \$ ?', '', stream.read())
        madloop = []
        for line in text.split('\n'):
            call = re.search(r'CALL ML5_0_LOOP_(\d+)(?:_(\d+))?\((.*)\)\s*$', line)
            if not call:
                continue
            guard = re.search(r'BTEST\((\d+)_8', line)
            lines = int(call.group(1))
            arguments = call.group(3).split(',')
            mothers = arguments[lines if call.group(2) else 0:arguments.index(next(
                a for a in arguments if a.startswith('DCMPLX')))]
            madloop.append((int(arguments[-1]), int(guard.group(1)) if guard else every,
                            tuple(int(m) for m in mothers), int(arguments[-3])))
        self.assertEqual(ours, madloop)
        # the W is attached by two wavefunctions: some groups have two calls
        self.assertGreater(len(writer.reductions), writer.ngroups)


class TestKernelSize(unittest.TestCase):
    """The kernel of a virtual with many Born amplitudes (g g > t t~ g: 18 of
    them and 6 colour flows): its colour sums are MadLoop's, and its size does
    not grow like loops x Born amplitudes, which made g g > t t~ g g (19422
    loop-type amplitudes, 159 Born ones) a header of 142 MB that no compiler
    finished"""

    @classmethod
    def setUpClass(cls):
        from madgraph.interface.master_interface import MasterCmd
        output = tempfile.mkdtemp(prefix='loop_size_')
        cls.addClassCleanup(shutil.rmtree, output, True)
        cmd = MasterCmd()
        for line in ('set automatic_html_opening False', 'import model loop_sm',
                     'generate g g > t t~ g [virt=QCD]',
                     'output standalone_fortran %s -f' % os.path.join(output, 'ttg')):
            cmd.exec_cmd(line, errorhandling=False)
        [cls.me] = cmd._curr_matrix_elements.get_matrix_elements()
        cls.writer = loop_numerator.LoopNumeratorWriter(cls.me, 'ttg')
        cls.header = cls.writer.write()

    def functions(self):
        """{name: lines of the body} of the functions of the kernel"""
        found, name = {}, None
        for line in self.header.split('\n'):
            start = re.match(r'  static .*?(\w+)\(', line)
            if start and ';' not in line:
                name = start.group(1)
                found[name] = []
            elif line == '  }':
                name = None
            elif name:
                found[name].append(line)
        return found

    def test_colour_sums(self):
        """The sums and factors of ColourSums are, Born amplitude by Born
        amplitude, the colour numbers CF(I, J) that MadLoop reads from its
        ColorNumFactors.dat and ColorDenomFactors.dat (get_color_matrix)"""
        F = fractions.Fraction
        exporter = loop_exporters.LoopProcessOptimizedExporterFortranSA.__new__(
            loop_exporters.LoopProcessOptimizedExporterFortranSA)
        numerators, denominators = exporter.get_color_matrix(self.me)
        colours = self.writer.colours
        nborn = self.me.get_number_of_born_amplitudes()
        self.assertEqual((nborn, colours.nflows), (18, 6))
        self.assertEqual(len(numerators), len(colours.terms))
        born = [[] for _ in range(nborn)]
        for flow, amplitudes in enumerate(self.me.get_born_color_amplitudes()):
            for coefficient, number in amplitudes:
                born[number - 1].append((flow,) + loop_numerator.colour_coefficient(coefficient))
        compared = 0
        for terms, nums, dens in zip(colours.terms, numerators, denominators):
            for j in range(nborn):
                real, imaginary = F(0), F(0)
                for _, index, factor in terms:
                    _, times_i, integers = colours.sums[index]
                    # factor * integers * conj( d ), times i or not
                    re_, im_ = (sum(factor * integers[b] * d[k] for b, *d in born[j]) for k in (0, 1))
                    real, imaginary = ((real + im_, imaginary + re_) if times_i else (real + re_, imaginary - im_))
                # get_color_matrix: a negative denominator marks an imaginary number
                value = F(int(nums[j]), abs(int(dens[j])))
                self.assertEqual((real, imaginary), (0, value) if dens[j] < 0 else (value, 0))
                compared += bool(value)
        self.assertGreater(compared, 1000)

    def test_size_does_not_grow_with_loops_times_born(self):
        """The Born amplitudes are read once per colour flow, and a loop or a
        counterterm amplitude takes its colour from one sum: one line per
        loop amplitude, one entry of a table per counterterm"""
        writer, functions = self.writer, self.functions()
        nborn, nloops = writer.nborn, len(writer.closings)
        self.assertGreater(nloops * nborn, 5000)
        reads = [name for name, lines in functions.items() if not name.startswith('tree_')
                 for line in lines for _ in re.findall(r'\bAMP\[', line)]
        self.assertEqual(set(reads), {'born_flows'})
        self.assertLessEqual(len(reads), nborn * writer.colours.nflows)
        # the sums are shared by the loop-type amplitudes
        self.assertLess(5 * len(writer.colours.sums), nloops + writer.nctamps)
        closings = [line for line in self.header.split('\n') if 'loop::add_coefs<' in line]
        self.assertEqual(len(closings), nloops)
        for line in closings:
            self.assertEqual(line.count('CST['), 1, line)
            self.assertLess(len(line), 250, line)
        self.assertLess(len(functions['counterterm_sum']), 20)
        self.assertLess(len(functions['born_sum']), 30)
        # the whole header, in bytes per loop wavefunction, loop amplitude, call of the tree part and
        # counterterm: 146 here, 178 for g g > t t~; 581 here with a colour number per Born amplitude
        items = len(writer.nodes) + nloops + len(writer.tree_calls) + writer.nctamps
        self.assertLess(len(self.header) / items, 250)

    def test_functions_are_bounded(self):
        """No function of the kernel grows with the process: a compiler takes
        more than linear time and memory in the size of one"""
        writer, functions = self.writer, self.functions()
        self.assertGreater(len(writer.functions), 3)
        self.assertGreater(len(writer.nodes), 4 * writer.function_vertices)
        for name, lines in functions.items():
            vertices = sum(line.lstrip().startswith('// loop wavefunction') for line in lines)
            calls = sum('loop_part_' in line for line in lines)
            self.assertLessEqual(vertices, writer.function_vertices, name)
            if name == 'loop_coefficients':
                self.assertLessEqual(vertices + calls, max(writer.function_vertices, len(writer.roots)))
            elif name.startswith('loop_part_'):
                self.assertLessEqual(vertices + calls, 2 * writer.function_vertices, name)
        # every loop wavefunction and every loop amplitude is written once
        self.assertEqual(sum(line.lstrip().startswith('// loop wavefunction')
                             for line in self.header.split('\n')), len(writer.nodes))
        self.assertEqual(sorted(int(n) for n in re.findall(r'// loop amplitude (\d+),', self.header)),
                         sorted(c['color_id'] for c in writer.closings))


if __name__ == '__main__':
    unittest.main()

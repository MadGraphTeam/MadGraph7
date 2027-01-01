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
"""The parameters that running.py evolves with the strong coupling, in the
MadMatrix libraries: the blocks of them a process needs (running_blocks in
madmatrix/model_handling.py), and their evaluation at the extra scale of each
event (UMAMI_IN_G_STRONG_EXTRA_SCALE, backend/common/RunningEvolution.h), on the
four-quark operators of SMEFTatNLO_running-4f."""

import cmath
import ctypes
import glob
import math
import os
import re
import shutil
import subprocess
import tempfile
from decimal import Decimal, localcontext
from types import SimpleNamespace

import tests.unit_tests as unittest

from madgraph import MG5DIR, InvalidCmd
from madgraph.interface import master_interface
import madgraph.models.import_ufo as import_ufo
from madmatrix import model_handling

MODEL = os.path.join(MG5DIR, 'tests', 'input_files', 'SMEFTatNLO_running-4f')

UMAMI_SUCCESS, UMAMI_ERROR, UMAMI_ERROR_UNSUPPORTED_INPUT = 0, 1, 3
UMAMI_ERROR_UNKNOWN_PARAMETER = 8
UMAMI_IN_MOMENTA, UMAMI_IN_G_STRONG, UMAMI_IN_G_STRONG_EXTRA_SCALE = 0, 17, 21
UMAMI_OUT_MATRIX_ELEMENT = 0


def entries(block, matrix):
    """The entries of M1 or M2 of a RunningBlock that are not zero, by (row,
    column) parameter."""
    names = block.parameters
    return dict(((names[row], names[column]), value)
                for row, values in enumerate(getattr(block, matrix))
                for column, value in enumerate(values) if value)


class TestRunningBlocks(unittest.TestCase):
    """running_blocks and process_running_blocks, on the running elements of
    the model and on elements made up for the forms MadMatrix does and does
    not evaluate."""

    @classmethod
    def setUpClass(cls):
        cls.model = import_ufo.import_model(MODEL)
        cls.elements = cls.model['running_elements']
        cls.ufo = dict((p.name, p) for element in cls.elements
                       for objects in element.run_objects for p in objects)

    def tearDown(self):
        self.set_elements(self.elements)

    def set_elements(self, elements):
        self.model['running_elements'] = elements
        self.model.cache_scale_dependent_parameters = None

    def made_up(self, *forms):
        """Running elements of (value, names), G an object without param card
        entry, MT one in block MASS and vev one in none."""
        made = {'G': SimpleNamespace(name='G'), 'vev': SimpleNamespace(name='vev'),
                'MT': SimpleNamespace(name='MT', lhablock='MASS', lhacode=[6])}
        self.set_elements([SimpleNamespace(value=value, run_objects=[
            [made[name] if name in made else self.ufo[name] for name in names]])
            for value, names in forms])

    def test_model_blocks(self):
        # GC_31 = i (cQq11 + cQq13) / Lambda^2: the blocks of both
        blocks = model_handling.running_blocks(self.model, ['GC_31'])
        self.assertEqual(sorted(len(block.parameters) for block in blocks), [2, 17])
        self.assertEqual(sorted(name for block in blocks for name in block.parameters),
                         sorted('mdl_' + name for name in self.ufo if name != 'aS'))
        self.assertEqual([block.scale_block for block in blocks], ['dim64f'] * 2)
        self.assertFalse(any(entries(block, 'm1') for block in blocks))
        m2 = dict(item for block in blocks for item in entries(block, 'm2').items())
        self.assertEqual(len(m2), len(self.elements))
        # RGE_12 = [cQQ1, cQQ8, aS], RGE_21 = [cQQ8, cQQ1, aS]: 4 pi times their values
        self.assertAlmostEqual(m2[('mdl_cQQ1', 'mdl_cQQ8')], -8. / 3, delta=1e-14)
        self.assertAlmostEqual(m2[('mdl_cQQ8', 'mdl_cQQ1')], 44. / 3, delta=1e-14)
        self.assertEqual(model_handling.running_blocks(self.model, ['GC_11']), [])

    def test_forms(self):
        self.made_up(('2.', ['cQq11', 'cQq13', 'G']),
                     ('3.', ['cQq13', 'cQq13', 'G', 'G']),
                     ('MT/vev', ['cQq13', 'cQq11', 'aS']))
        block, = model_handling.running_blocks(self.model, ['GC_31'])
        self.assertEqual(sorted(block.parameters), ['mdl_cQq11', 'mdl_cQq13'])
        self.assertEqual(block.scale_block, 'dim64f')
        self.assertEqual(entries(block, 'm1'),
                         {('mdl_cQq11', 'mdl_cQq13'): 2. * 16 * math.pi ** 2})
        expression = '%r * (MT/vev)' % (4 * math.pi)
        self.assertEqual(entries(block, 'm2'),
                         {('mdl_cQq13', 'mdl_cQq13'): 3. * 16 * math.pi ** 2,
                          ('mdl_cQq13', 'mdl_cQq11'): expression})
        self.assertEqual(model_handling.running_matrix_entry(self.model, expression),
                         '%r*(parameters.mdl_MT/parameters.mdl_vev)' % (4 * math.pi))
        self.assertRaisesRegex(InvalidCmd, 'event scale', model_handling.running_matrix_entry,
                               self.model, '2. * (G)')

    def test_parameters_of_the_terms(self):
        """The constants that a term depends on are written, with what they are
        computed from, although the process needs them for nothing else."""
        def written(value):
            self.made_up((value, ['cQq13', 'cQq11', 'aS']))
            tmp = tempfile.mkdtemp(prefix='mmrunningterms')
            self.addCleanup(shutil.rmtree, tmp)
            converter = model_handling.MadMatrixUFOModelConverter(self.model, tmp, [], ['GC_31'])
            return dict((param.name, param.expr) for param in converter.params_indep)
        self.assertNotIn('mdl_vev', written('1.'))
        with_term = written('MT/vev')
        self.assertIn('mdl_vev', with_term)
        for name in re.findall(r'mdl_\w+', with_term['mdl_vev']):
            self.assertIn(name, with_term)
        # a term that MadMatrix does not evaluate stops only what evolves it
        self.made_up(('MT/vev', ['cQq11', 'cQq13', 'cQq83', 'aS']))
        self.assertEqual(model_handling.running_term_parameters(self.model, ['GC_31']), [])

    def test_refused_forms(self):
        for names in (['cQq11', 'cQq13', 'cQq83', 'aS'],  # three parameters
                      ['cQq11', 'cQq13'],  # no strong coupling
                      ['cQq11', 'cQq13', 'G', 'G', 'G'],
                      ['cQq11', 'MT', 'aS'],  # from the scales of two blocks
                      ['cQq11', 'vev', 'aS']):  # not in the param card
            self.made_up(('1.', names))
            self.assertRaisesRegex(InvalidCmd, 'MadMatrix', model_handling.running_blocks,
                                   self.model, ['GC_31'])
        # two terms of one entry, which the Fortran output refuses as well
        self.made_up(('1.', ['cQq11', 'cQq13', 'aS']), ('2.', ['cQq11', 'cQq13', 'G', 'G']))
        self.assertRaisesRegex(InvalidCmd, 'two terms', model_handling.running_blocks,
                               self.model, ['GC_31'])
        # but not the same entry of the other matrix
        self.made_up(('1.', ['cQq11', 'cQq13', 'aS']), ('2.', ['cQq11', 'cQq13', 'G']))
        self.assertEqual(len(model_handling.running_blocks(self.model, ['GC_31'])), 1)

    def test_model_library_without_evolution(self):
        """The model library of an output that does not evolve the parameters
        of running.py (an mg7 output, which madspace evaluates at the param
        card values) is written whatever their terms: only the libraries that
        evolve them refuse the terms MadMatrix does not evaluate."""
        from madmatrix import output
        self.assertEqual([exporter.evolves_running for exporter in (
            output.ProcessExporterMadMatrix, output.ProcessExporterMadMatrixNLOReal,
            output.ProcessExporterMadMatrixStandalone)], [False, True, True])
        self.made_up(('1.', ['cQq11', 'MT', 'aS']))  # from the scales of two blocks
        tmp = tempfile.mkdtemp(prefix='mmrunningblocks')
        self.addCleanup(shutil.rmtree, tmp)
        builder = model_handling.MadMatrixUFOModelConverter(self.model, tmp, [], ['GC_31'])
        builder.evolves_running = False
        self.assertNotIn('nrunning', ''.join(builder.generate_parameters_class_files()))
        builder.evolves_running = True
        self.assertRaisesRegex(InvalidCmd, 'scales', builder.generate_parameters_class_files)

    def test_process_refusals(self):
        process = SimpleNamespace(get={'model': self.model, 'split_orders': [],
                                       'amplitudes': []}.get,
                                  base_string=lambda: 'u u~ > t t~',
                                  nice_string=lambda **options: 'u u~ > t t~')

        def matrix_element(couplings, masses=()):
            return SimpleNamespace(
                get=lambda key: [process],
                get_used_couplings=lambda: [[coupling] for coupling in couplings],
                get_all_wavefunctions=lambda: [{'mass': mass, 'width': 'ZERO'} for mass in masses])
        mu_r = self.model['couplings'][('aS', 'MU_R')][0].name
        self.assertEqual(len(model_handling.process_running_blocks(matrix_element(['GC_31']))), 2)
        # what does not depend on the parameters running.py evolves is not checked
        self.assertEqual(model_handling.process_running_blocks(matrix_element([mu_r])), [])
        for refused in (matrix_element(['GC_31', '-' + mu_r]),
                        matrix_element(['GC_31'], ['mdl_MU_R__exp__2'])):
            self.assertRaisesRegex(InvalidCmd, 'scale', model_handling.process_running_blocks, refused)
        # an amplitude that vanishes at the param card values need not at the extra
        # scale, where a library that evolves them takes them
        refusal = model_handling.OneProcessExporterMadMatrix.hel_recycling_refusal
        for evolves in (True, False):
            exporter = lambda coupling: SimpleNamespace(
                matrix_elements=[matrix_element([coupling])], evolves_running=evolves,
                hel_recycling_max_stmts=lambda: 0)
            self.assertEqual(refusal(exporter('GC_31')),
                             'parameters that running.py evolves' if evolves else None)
            self.assertIsNone(refusal(exporter(mu_r)))
        # their evolution is in plain doubles, without the derivatives of
        # --derivatives=True (fpmodel); nothing is written in either case
        write = model_handling.OneProcessExporterMadMatrix.edit_runningblocks
        exporter = lambda coupling: SimpleNamespace(
            matrix_elements=[matrix_element([coupling])], fpmodel='fpmodel')
        self.assertRaisesRegex(InvalidCmd, 'derivatives', write, exporter('GC_31'))
        self.assertIsNone(write(exporter(mu_r)))


class TestRunningLibrary(unittest.TestCase):
    """u u~ > t t~ with the four-quark operators, whose coefficients running.py
    evolves, and g g > t t~ without them, in a standalone library of the model
    (running), in one of its mg7 output (mg7) and in one of the model without
    running.py (plain): scalar backend."""

    g = 1.2
    g0 = 1.17
    flavours = 5.

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='mmrunning')
        command = master_interface.MasterCmd()
        command.exec_cmd('set automatic_html_opening False --no_save',
                         errorhandling=False, printcmd=False, precmd=True)
        cls.libraries, cls.cards = {}, {}
        for name, output_format in (('running', 'standalone'), ('mg7', 'mg7'), ('plain', 'standalone')):
            output = os.path.join(cls.tmp, name)
            command.exec_cmd('import model %s' % MODEL, errorhandling=False, printcmd=False, precmd=True)
            if name == 'running':
                cls.elements = list(command._curr_model['running_elements'])
                # a term that depends on a constant (vev) nothing else needs here,
                # with the same value: RunningBlocks.h reads it from Parameters
                term = SimpleNamespace(value='(%s) * vev / vev' % cls.elements[0].value,
                                       run_objects=cls.elements[0].run_objects)
                command._curr_model['running_elements'] = [term] + cls.elements[1:]
            elif name == 'plain':
                command._curr_model['running_elements'] = []
            for line in ('generate u u~ > t t~ QED=0 NP^2<=2', 'add process g g > t t~ QED=0 NP=0',
                         'output %s %s --hel_recycling=False' % (output_format, output)):
                command.exec_cmd(line, errorhandling=False, printcmd=False, precmd=True)
            build = subprocess.run(['make', '-j4', 'PGOAL=lib', 'BACKEND=scalar', 'FPTYPE=d', 'LIBTAG=_' + name],
                                   cwd=os.path.join(output, 'SubProcesses'), capture_output=True, text=True)
            assert build.returncode == 0, build.stdout + build.stderr
            cls.cards[name] = os.path.join(output, 'Cards', 'param_card.dat').encode()
            for process in ('uux_ttx', 'gg_ttx'):
                path, = glob.glob(os.path.join(output, 'lib', 'libmadmatrix_%s_*_%s_scalar_d.so' % (name, process)))
                cls.libraries[name, process] = cls.load(path)

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    @staticmethod
    def load(path):
        library = ctypes.CDLL(path, mode=ctypes.RTLD_LOCAL)
        handle, double = ctypes.c_void_p, ctypes.c_double
        library.umami_initialize.argtypes = [ctypes.POINTER(handle), ctypes.c_char_p]
        library.umami_free.argtypes = [handle]
        library.umami_set_parameter.argtypes = [handle, ctypes.c_char_p, double, double]
        library.umami_get_parameter.argtypes = [handle, ctypes.c_char_p, ctypes.POINTER(double),
                                                ctypes.POINTER(double)]
        library.umami_matrix_element.argtypes = [
            handle, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(handle), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(handle)]
        for function in (library.umami_supported_inputs, library.umami_required_inputs):
            function.argtypes = [ctypes.POINTER(ctypes.POINTER(ctypes.c_bool)), ctypes.POINTER(ctypes.c_int)]
        return library

    def instance(self, name, process='uux_ttx', constants=False):
        """An instance of a library, with the constants of the evolution if asked."""
        library = self.libraries[name, process]
        handle = ctypes.c_void_p()
        self.assertEqual(library.umami_initialize(ctypes.byref(handle), self.cards[name]), UMAMI_SUCCESS)
        self.addCleanup(library.umami_free, handle)
        if constants:
            self.assertEqual(self.set(library, handle, 'umami:running_flavours', self.flavours), UMAMI_SUCCESS)
            self.assertEqual(self.set(library, handle, 'umami:running_g0:dim64f', self.g0), UMAMI_SUCCESS)
        return library, handle

    @staticmethod
    def set(library, handle, name, value):
        return library.umami_set_parameter(handle, name.encode(), value, 0.)

    @staticmethod
    def get(library, handle, name):
        real, imag = ctypes.c_double(), ctypes.c_double()
        status = library.umami_get_parameter(handle, name.encode(), ctypes.byref(real), ctypes.byref(imag))
        return status, real.value

    @staticmethod
    def flags(function):
        data, count = ctypes.POINTER(ctypes.c_bool)(), ctypes.c_int()
        function(ctypes.byref(data), ctypes.byref(count))
        return [data[i] for i in range(count.value)]

    def events(self, library, handle):
        """2 > 2 momenta of the top pair at 1 TeV."""
        status, mt = self.get(library, handle, 'mdl_MT')
        self.assertEqual(status, UMAMI_SUCCESS)
        energy = 500.
        p = math.sqrt(energy ** 2 - mt ** 2)
        return [[[energy, 0., 0., energy], [energy, 0., 0., -energy],
                 [energy, p * math.sqrt(1 - c * c), 0., p * c], [energy, -p * math.sqrt(1 - c * c), 0., -p * c]]
                for c in (-0.7, 0.1, 0.55)]

    def matrix_elements(self, library, handle, events, g_extra=None):
        """(status, |M|^2 of the events), with g_extra per event if given."""
        count = len(events)
        momenta = (ctypes.c_double * (16 * count))()
        for event, legs in enumerate(events):
            for leg, momentum in enumerate(legs):
                for mu, value in enumerate(momentum):
                    momenta[(len(legs) * mu + leg) * count + event] = value
        keys = [UMAMI_IN_MOMENTA, UMAMI_IN_G_STRONG]
        inputs = [momenta, (ctypes.c_double * count)(*[self.g] * count)]
        if g_extra is not None:
            keys.append(UMAMI_IN_G_STRONG_EXTRA_SCALE)
            inputs.append((ctypes.c_double * count)(*g_extra))
        out = (ctypes.c_double * count)()
        status = library.umami_matrix_element(
            handle, count, count, 0, len(keys), (ctypes.c_int * len(keys))(*keys),
            (ctypes.c_void_p * len(inputs))(*[ctypes.cast(i, ctypes.c_void_p) for i in inputs]),
            1, (ctypes.c_int * 1)(UMAMI_OUT_MATRIX_ELEMENT),
            (ctypes.c_void_p * 1)(ctypes.cast(out, ctypes.c_void_p)))
        return status, list(out)

    def assertClose(self, values, references, tolerance):
        self.assertEqual(len(values), len(references))
        for value, reference in zip(values, references):
            self.assertLess(abs(value - reference), tolerance * abs(reference), (values, references))

    def evolved(self, card, g):
        """The coefficients where the strong coupling is g, from their values
        `card` where it is g0: exp( M2 r2 ) card in 40 digits, M2 read off
        running.py (4 pi times the value of an element [X, Y, aS] in row X,
        column Y), with r2 = log( g0/g ) / beta0 in double precision, as the
        libraries take it."""
        r2 = math.log(self.g0 / g) / (11. - 2. / 3. * self.flavours)
        with localcontext() as context:
            context.prec = 40
            matrix = {}
            for element in self.elements:
                for objects in element.run_objects:
                    row, column, coupling = [p.name for p in objects]
                    self.assertEqual(coupling, 'aS')
                    value = 4 * math.pi * eval(element.value, {'cmath': cmath})
                    matrix[row, column] = Decimal(value) * Decimal(r2)
            total = dict((name, Decimal(value)) for name, value in card.items())
            term = dict(total)
            for k in range(1, 100):
                product = dict.fromkeys(term, Decimal(0))
                for (row, column), value in matrix.items():
                    product[row] += value * term[column]
                term = dict((name, value / k) for name, value in product.items())
                for name in total:
                    total[name] += term[name]
                if max(abs(value) for value in term.values()) < Decimal('1e-35'):
                    break
            return dict((name, float(value)) for name, value in total.items())

    def test_inputs(self):
        for name, running in (('running', True), ('plain', False)):
            library = self.libraries[name, 'uux_ttx']
            supported = self.flags(library.umami_supported_inputs)
            required = self.flags(library.umami_required_inputs)
            # UMAMI_IN_EXTRA_SCALE, the last key, only for the C++ virtual (LoopUmami.h)
            self.assertEqual(len(supported), UMAMI_IN_G_STRONG_EXTRA_SCALE + 2)
            self.assertFalse(supported[UMAMI_IN_G_STRONG_EXTRA_SCALE + 1])
            self.assertEqual(supported[UMAMI_IN_G_STRONG_EXTRA_SCALE], running)
            # optional: without it, the param card values
            self.assertEqual([i for i, flag in enumerate(required) if flag], [UMAMI_IN_MOMENTA])

    def test_optional_input_and_constants(self):
        library, handle = self.instance('running')
        events = self.events(library, handle)
        g_extra = [self.g0] * len(events)
        # without the extra scale, the param card values, which need no constants
        status, values = self.matrix_elements(library, handle, events)
        self.assertEqual(status, UMAMI_SUCCESS)
        plain, plain_handle = self.instance('plain')
        status, references = self.matrix_elements(plain, plain_handle, events)
        self.assertEqual(status, UMAMI_SUCCESS)
        self.assertClose(values, references, 1e-14)
        self.assertEqual(self.matrix_elements(library, handle, events, g_extra)[0], UMAMI_ERROR)
        self.assertEqual(self.get(library, handle, 'umami:running_flavours')[0], UMAMI_ERROR)
        self.assertEqual(self.set(library, handle, 'umami:running_flavours', self.flavours), UMAMI_SUCCESS)
        self.assertEqual(self.matrix_elements(library, handle, events, g_extra)[0], UMAMI_ERROR)
        self.assertEqual(self.set(library, handle, 'umami:running_g0:dim64f', self.g0), UMAMI_SUCCESS)
        self.assertEqual(self.matrix_elements(library, handle, events, g_extra)[0], UMAMI_SUCCESS)
        self.assertEqual(self.get(library, handle, 'umami:running_flavours'), (UMAMI_SUCCESS, self.flavours))
        self.assertEqual(self.get(library, handle, 'umami:running_g0:dim64f'), (UMAMI_SUCCESS, self.g0))
        for name, value in (('umami:running_flavours', 4.5), ('umami:running_flavours', 7.),
                            ('umami:running_g0:dim64f', 0.)):
            self.assertEqual(self.set(library, handle, name, value), UMAMI_ERROR)
        self.assertEqual(self.set(library, handle, 'umami:running_g0:mass', self.g0), UMAMI_ERROR_UNKNOWN_PARAMETER)
        self.assertEqual(self.matrix_elements(library, handle, events, [self.g0, 0., self.g0])[0], UMAMI_ERROR)
        # an evolution whose exponent may overflow
        self.assertEqual(self.matrix_elements(library, handle, events, [self.g0, 1e-300, self.g0])[0], UMAMI_ERROR)
        # a library whose couplings do not use them
        for process in ('uux_ttx', 'gg_ttx'):
            library, handle = self.instance('plain', process)
            self.assertEqual(self.matrix_elements(library, handle, events, g_extra)[0], UMAMI_ERROR_UNSUPPORTED_INPUT)
            self.assertEqual(self.set(library, handle, 'umami:running_flavours', self.flavours),
                             UMAMI_ERROR_UNKNOWN_PARAMETER)
            self.assertEqual(self.get(library, handle, 'umami:running_flavours')[0], UMAMI_ERROR_UNKNOWN_PARAMETER)
        library, handle = self.instance('running', 'gg_ttx')
        self.assertEqual(self.matrix_elements(library, handle, events, g_extra)[0], UMAMI_ERROR_UNSUPPORTED_INPUT)

    def test_reference_scale(self):
        """At g0, the param card values."""
        running, handle = self.instance('running', constants=True)
        events = self.events(running, handle)
        status, values = self.matrix_elements(running, handle, events, [self.g0] * len(events))
        self.assertEqual(status, UMAMI_SUCCESS)
        plain, plain_handle = self.instance('plain')
        status, references = self.matrix_elements(plain, plain_handle, events)
        self.assertEqual(status, UMAMI_SUCCESS)
        self.assertClose(values, references, 1e-14)

    def test_evolution(self):
        """The events of a call each at their own scale, as the plain library
        with the coefficients evolved to it by a 40-digit reference."""
        running, handle = self.instance('running', constants=True)
        events = self.events(running, handle)
        card = {}
        for element in self.elements:
            for objects in element.run_objects:
                for name in [p.name for p in objects][:2]:
                    status, card[name] = self.get(running, handle, 'mdl_' + name)
                    self.assertEqual(status, UMAMI_SUCCESS)
        self.assertEqual(len(card), 19)
        self.assertTrue(any(card.values()))
        g_extra = [1.05, 1.3, 1.05]
        status, values = self.matrix_elements(running, handle, events, g_extra)
        self.assertEqual(status, UMAMI_SUCCESS)
        references = []
        for event, g in zip(events, g_extra):
            plain, plain_handle = self.instance('plain')
            for name, value in self.evolved(card, g).items():
                self.assertEqual(self.set(plain, plain_handle, 'mdl_' + name, value), UMAMI_SUCCESS)
            status, reference = self.matrix_elements(plain, plain_handle, [event])
            self.assertEqual(status, UMAMI_SUCCESS)
            references += reference
        self.assertClose(values, references, 1e-12)
        plain, plain_handle = self.instance('plain')
        status, unevolved = self.matrix_elements(plain, plain_handle, events)
        self.assertEqual(status, UMAMI_SUCCESS)
        self.assertGreater(min(abs(value / reference - 1) for value, reference in zip(values, unevolved)), 1e-3)

    def test_mg7_output_keeps_card_values(self):
        """The libraries of an mg7 output, which madspace evaluates without the
        extra scale, keep the parameters at their param card values."""
        subprocesses = os.path.join(self.tmp, 'mg7', 'SubProcesses')
        self.assertFalse(glob.glob(os.path.join(subprocesses, 'P*', 'RunningBlocks.h')))
        required = self.flags(self.libraries['mg7', 'uux_ttx'].umami_required_inputs)
        self.assertEqual([i for i, flag in enumerate(required) if flag], [UMAMI_IN_MOMENTA])
        results = []
        for name in ('mg7', 'plain'):
            library, handle = self.instance(name)
            status, values = self.matrix_elements(library, handle, self.events(library, handle))
            self.assertEqual(status, UMAMI_SUCCESS)
            results.append(values)
        self.assertClose(*results, 1e-14)

    def test_check_sa_keeps_card_values(self):
        """check_sa.exe evaluates the standalone library at the param card values."""
        values = []
        for name in ('running', 'plain'):
            directory = os.path.join(self.tmp, name, 'SubProcesses', 'P1_uux_ttx')
            build = subprocess.run(['make', '-j4', 'BACKEND=scalar', 'FPTYPE=d'], cwd=directory,
                                   capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stdout + build.stderr)
            run = subprocess.run(['./check_sa.exe', 'matrix'], cwd=directory, capture_output=True, text=True)
            self.assertEqual(run.returncode, 0, run.stdout + run.stderr)
            values.append(float(re.search(r'Matrix element = (\S+)', run.stdout).group(1)))
        self.assertClose(values[:1], values[1:], 1e-14)

    def test_process_without_running_parameters(self):
        """g g > t t~ uses none of them: the same |M|^2 with or without running.py,
        and no input of the extra scale (test_optional_input_and_constants)."""
        subprocesses = os.path.join(self.tmp, 'running', 'SubProcesses')
        self.assertTrue(os.path.exists(os.path.join(subprocesses, 'P1_uux_ttx', 'RunningBlocks.h')))
        self.assertFalse(os.path.exists(os.path.join(subprocesses, 'P2_gg_ttx', 'RunningBlocks.h')))
        results = []
        for name in ('running', 'plain'):
            library, handle = self.instance(name, 'gg_ttx')
            status, values = self.matrix_elements(library, handle, self.events(library, handle))
            self.assertEqual(status, UMAMI_SUCCESS)
            results.append(values)
        self.assertClose(*results, 1e-14)


if __name__ == '__main__':
    unittest.main()

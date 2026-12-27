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
"""Helicity recycling in the MadMatrix libraries of an NLO output made with
--me_exporter=mg7 (madmatrix/nlo_hel_recycling.py): the run-card entries, the
libraries each of them writes at launch, and the recycled code of a real and of
a Born, output by output, against the plain one."""

from __future__ import absolute_import

import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import madgraph.interface.amcatnlo_run_interface as run_interface
import madgraph.various.banner as banner
from madmatrix import hel_recycling_filter
from madmatrix import nlo_hel_recycling
from madmatrix import output as madmatrix_output

REAL, BORN = 'hel_recycling_real', 'hel_recycling_born'


class Output(object):
    """The part of an NLO output that the launch pass reads: library
    directories with the recipe of a recycled build, the plain code of a new
    output, and a param_card"""

    NAMES = ('PMM_B1_B', 'PMM_B1_C1', 'PMM_B1_R1', 'PMM_B1_R2', 'PMM_B2_R10')

    def __init__(self, root, names=NAMES):
        self.root = Path(root)
        for name in names:
            path = self.root / 'SubProcesses' / name
            path.mkdir(parents=True)
            (path / hel_recycling_filter.RECIPE).write_text('{"helicities": [1, 2, 3, 4]}')
            hel_recycling_filter.write_state(str(path), {
                'cards': None, 'recycled': False, 'output': {'recycled': False}})
        # no recipe: a C++ virtual, and a matrix element that is never recycled
        for name in ('PMM_B1_V', 'PMM_B2_R11'):
            (self.root / 'SubProcesses' / name).mkdir()
        (self.root / 'Source').mkdir()
        (self.root / 'Cards').mkdir()
        self.card = self.root / 'Source' / 'param_card_compiled.dat'
        self.card.write_text('Block mass\n 6 173.\n')

    def recycled(self):
        """The directories that have a recycled build, as their state says"""
        states = {path.parent.name: json.loads(path.read_text()) for path in
                  self.root.glob('SubProcesses/PMM_*/' + hel_recycling_filter.STATE)}
        return sorted(name for name, state in states.items() if state['recycled'])

    def update(self, real, born, **options):
        """nlo_hel_recycling.update with a probe that finds the same filter for
        every library; (libraries to build again, libraries measured)"""
        measured = []

        def measure(pdirs, cards):
            measured.extend(os.path.basename(pdir) for pdir in pdirs)
            return dict.fromkeys(pdirs, ([1, 2], [[1, 3]]))

        def write(pdir, recipe, good, zeros):
            return None if good is None else len(good)

        with mock.patch.object(hel_recycling_filter.ProbeTree, 'measure_all',
                               side_effect=measure), \
                mock.patch.object(hel_recycling_filter.ProbeTree, 'available',
                                  return_value=True), \
                mock.patch.object(hel_recycling_filter, 'write_build', side_effect=write):
            changed = nlo_hel_recycling.update(
                str(self.root), {REAL: real, BORN: born}, str(self.card),
                log=mock.Mock(), **options)
        return sorted(map(os.path.basename, changed)), sorted(measured)


class TestLaunchPass(unittest.TestCase):
    """Which libraries are written again, for each setting of the two entries"""

    BORNS = ['PMM_B1_B', 'PMM_B1_C1']
    REALS = ['PMM_B1_R1', 'PMM_B1_R2', 'PMM_B2_R10']

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)

    def output(self, name='output', **options):
        return Output(os.path.join(self.temporary.name, name), **options)

    def test_each_entry_has_its_own_libraries(self):
        for real in (False, True):
            for born in (False, True):
                expected = sorted((self.REALS if real else []) + (self.BORNS if born else []))
                output = self.output('%s_%s' % (real, born))
                with self.subTest(real=real, born=born):
                    self.assertEqual(output.update(real, born), (expected, expected))
                    self.assertEqual(output.recycled(), expected)
                    self.assertEqual(run_interface.built_hel_recycling(str(output.root)),
                                     {REAL: real, BORN: born})

    def test_a_change_of_the_entries_takes_effect(self):
        output = self.output()
        self.assertEqual(output.update(True, True)[0], sorted(self.BORNS + self.REALS))
        # nothing to do for the same launch again
        self.assertEqual(output.update(True, True), ([], []))
        self.assertEqual(output.update(False, True), (self.REALS, []))
        self.assertEqual(output.recycled(), self.BORNS)
        self.assertEqual(output.update(True, False)[0], sorted(self.BORNS + self.REALS))
        self.assertEqual(output.recycled(), self.REALS)
        self.assertEqual(output.update(False, False), (self.REALS, []))
        self.assertEqual(output.update(False, False), ([], []))

    def test_the_library_keeps_its_name(self):
        """The bridges of the NLO executables look for one name"""
        output = self.output()
        build = output.root / 'SubProcesses' / 'PMM_B1_R1' / 'build.scalar_d'
        build.mkdir()
        output.update(True, True)
        self.assertEqual(list(output.root.glob('SubProcesses/PMM_*/' + hel_recycling_filter.TAG_MK)), [])
        # and the objects of the other build are not linked into it
        self.assertFalse(build.exists())

    def test_libraries_that_cannot_be_recycled(self):
        output = self.output()
        self.assertEqual([nlo_hel_recycling.not_recyclable(str(output.root), flag)
                          for flag in (REAL, BORN)], [1, 0])

    def test_the_frame_is_part_of_the_filter(self):
        output = self.output()
        output.update(True, False)
        self.assertEqual(output.update(True, False, generic_frame=True)[1], self.REALS)
        self.assertEqual(output.update(True, False, generic_frame=True)[1], [])
        self.assertEqual(output.update(True, False)[1], self.REALS)

    def test_a_filter_that_cannot_be_measured(self):
        """The plain code is built, with a warning, and the entry is still the
        one of the run card for --nocompile"""
        output, log = self.output(names=['PMM_B1_R1']), mock.Mock()
        with mock.patch.object(hel_recycling_filter.ProbeTree, 'measure_all',
                               side_effect=lambda pdirs, cards:
                               dict.fromkeys(pdirs, RuntimeError('no compiler'))), \
                mock.patch.object(hel_recycling_filter.ProbeTree, 'available',
                                  return_value=True):
            nlo_hel_recycling.update(str(output.root), {REAL: True, BORN: True},
                                     str(output.card), log=log)
        log.warning.assert_called_once()
        self.assertEqual(output.recycled(), [])
        self.assertEqual(run_interface.built_hel_recycling(str(output.root)), {REAL: True})


class TestRunCardEntries(unittest.TestCase):
    """hel_recycling_real and hel_recycling_born, and what a launch does"""

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.root = os.path.join(self.temporary.name, 'output')

    def card(self, **values):
        card = banner.RunCardNLO()
        for name, value in values.items():
            card.set(name, value, user=True)
        return card

    def written(self, card):
        path = os.path.join(self.temporary.name, 'run_card.dat')
        card.write(path)
        return Path(path).read_text(), banner.RunCardNLO(path)

    def test_hidden_entries(self):
        text, _ = self.written(self.card())
        self.assertNotIn('hel_recycling', text)
        # update hel_recycling, in the question that edits the cards
        card = self.card()
        self.assertIn('hel_recycling', [block.name for block in card.blocks])
        card.display_block.append('hel_recycling')
        text, read = self.written(card)
        for name in (REAL, BORN):
            self.assertRegex(text, r'(?m)^\s*%s\s*=\s*%s\b' % (card[name], name))
            self.assertEqual(read[name], card[name])
        # an entry that the user sets is written, and read back
        for name, other in ((REAL, BORN), (BORN, REAL)):
            card = self.card(**{name: not card[name]})
            _, read = self.written(card)
            self.assertEqual((read[name], read[other]), (card[name], card[other]))

    def launch(self, card, gpu_reals=False):
        """The arguments that update_hel_recycling gives nlo_hel_recycling.update"""
        with mock.patch.object(nlo_hel_recycling, 'update') as update:
            run_interface.update_hel_recycling(self.root, card, gpu_reals)
        if not update.called:
            return None
        return dict(update.call_args[1], flags=update.call_args[0][1],
                    card=update.call_args[0][2])

    def test_launch(self):
        output = Output(self.root)
        self.assertIsNone(self.launch(self.card(**{REAL: False, BORN: False})))
        call = self.launch(self.card(**{REAL: True, BORN: False}))
        self.assertEqual(call['flags'], {REAL: True, BORN: False})
        self.assertEqual(call['card'], str(output.card))
        self.assertFalse(call['generic_frame'])
        # a GPU has no recycled code
        call = self.launch(self.card(**{REAL: True, BORN: True}), gpu_reals=True)
        self.assertEqual(call['flags'], {REAL: False, BORN: True})
        # back to the plain code
        output.update(True, True)
        call = self.launch(self.card(**{REAL: False, BORN: False}))
        self.assertEqual(call['flags'], {REAL: False, BORN: False})

    def test_frame_of_the_matrix_elements(self):
        Output(self.root)
        for frame, generic in (([1, 2], False), ([3], True), ([3, 4], True)):
            card = self.card(**{REAL: True, BORN: True, 'me_frame': frame})
            self.assertEqual(self.launch(card)['generic_frame'], generic, frame)

    def test_output_without_libraries(self):
        """--me_exporter=fortran: said to the user who asks for recycling"""
        os.makedirs(os.path.join(self.root, 'SubProcesses'))
        with self.assertLogs(run_interface.logger, 'WARNING') as logs:
            self.assertIsNone(self.launch(self.card(**{REAL: True})))
        self.assertIn('--me_exporter=mg7', logs.output[0])
        # an mg7 output of mixed orders: no library has a recipe
        os.makedirs(os.path.join(self.root, 'SubProcesses', 'PMM_B1_R1'))
        with self.assertLogs(run_interface.logger, 'WARNING') as logs:
            self.assertIsNone(self.launch(self.card(**{REAL: True})))
        self.assertIn('several amplitude orders', logs.output[0])
        with mock.patch.object(run_interface.logger, 'warning') as warning:
            self.assertIsNone(self.launch(self.card()))
        warning.assert_not_called()

    def test_without_madgraph(self):
        """An output that finds no MadGraph7 keeps its libraries, but does not
        keep a recycled one when the run card asks for the plain code"""
        output = Output(self.root)
        with mock.patch.dict(sys.modules, {'madmatrix.nlo_hel_recycling': None}), \
                mock.patch.object(sys.modules['madmatrix'], 'nlo_hel_recycling', create=True):
            del sys.modules['madmatrix'].nlo_hel_recycling
            card = self.card(**{REAL: True, BORN: False})
            with self.assertLogs(run_interface.logger, 'WARNING') as logs:
                run_interface.update_hel_recycling(self.root, card, False)
            self.assertIn('mg5_path', logs.output[0])
            output.update(False, True)
            with self.assertRaisesRegex(run_interface.aMCatNLOError, BORN):
                run_interface.update_hel_recycling(self.root, card, False)

    def test_nocompile_refuses_the_other_setting(self):
        output = Output(self.root)
        command = mock.Mock(me_dir=self.root, run_card=self.card(**{REAL: True, BORN: False}))
        command.nlo_real_backend.return_value = 'simd_128'
        check = lambda: run_interface.aMCatNLOCmd.check_hel_recycling_nocompile(command)
        for real, born, refused in ((True, False, None), (False, False, REAL), (True, True, BORN)):
            output.update(real, born)
            if refused:
                with self.assertRaisesRegex(run_interface.aMCatNLOError, refused):
                    check()
            else:
                check()
        # the reals of a GPU run are plain whatever the entry
        output.update(False, False)
        command.nlo_real_backend.return_value = 'cuda'
        check()

    def test_generation_options(self):
        """Every NLO matrix element gets the recipe of a recycled build, but
        those that cannot use one"""
        exporter = madmatrix_output.ProcessExporterMadMatrixNLOReal.__new__(
            madmatrix_output.ProcessExporterMadMatrixNLOReal)
        model = lambda *spins: mock.Mock(**{'get_all_spin.return_value': set(spins)})
        for options, unit, tree_model, expected in (
                ({}, False, model(1, 2, 3), 'auto'),
                ({}, False, None, 'auto'),
                ({'hel_recycling': 'False'}, False, model(1, 2, 3), 'False'),
                ({}, True, model(1, 2, 3), False),      # EW Sudakov amplitudes
                ({}, False, model(1, 2, 3, 5), False)):  # a graviton
            exporter.opt = {'output_options': options}
            exporter._nlo_tree_model = tree_model
            self.assertEqual(
                exporter.nlo_output_options(library_unit=unit)['hel_recycling'], expected)
            self.assertNotIn('hel_recycling', {} if options else exporter.opt['output_options'])


# Every output that the NLO asks a library for, in a program of its own: a
# library that was loaded is never unloaded. Prints them by event.
EVALUATE = r'''
import ctypes, json, math, random, sys
from ctypes import POINTER, byref, c_double, c_int, c_size_t, c_void_p
library, card, frame, nevents = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
lib, handle = ctypes.CDLL(library), c_void_p()
assert lib.umami_initialize(byref(handle), card.encode()) == 0


def meta(key):
    value = c_int()
    return value.value if lib.umami_get_meta(key, byref(value)) == 0 else 0


KEYS = json.loads(sys.argv[5])
npar, ndiagrams, nhel, ncolor, norders = [meta(KEYS['UMAMI_META_' + name]) for name in (
    'PARTICLE_COUNT', 'DIAGRAM_COUNT', 'HELICITY_COUNT', 'COLOR_COUNT', 'SQUARED_ORDER_COUNT')]
nlinks, nspin, namp = [meta(KEYS['UMAMI_META_' + name]) for name in (
    'COLOR_LINK_COUNT', 'SPIN_LEG_COUNT', 'AMPLITUDE_ORDER_COUNT')]
rng, mass = random.Random(5), 173.


def boost(p, beta):
    b2 = sum(b * b for b in beta)
    gamma = 1 / math.sqrt(1 - b2)
    bp = sum(b * k for b, k in zip(beta, p[1:]))
    factor = (gamma - 1) / b2 * bp + gamma * p[0] if b2 else 0.
    return [gamma * (p[0] + bp)] + [k + factor * b for b, k in zip(beta, p[1:])]


def direction():
    z, phi = rng.uniform(-0.95, 0.95), rng.uniform(0, 2 * math.pi)
    r = math.sqrt(1 - z * z)
    return [r * math.cos(phi), r * math.sin(phi), z]


def point():
    """g g > t t~ (g) in the partonic c.m., or in a frame boosted along the
    beams (z) or anywhere (generic)"""
    energy = rng.uniform(400., 2000.)
    beams = [[energy / 2, 0, 0, energy / 2], [energy / 2, 0, 0, -energy / 2]]
    k, m2 = [0., 0., 0., 0.], energy**2
    if npar == 5:
        w = rng.uniform(0.02, 0.9) * (energy**2 - 4 * mass**2) / (2 * energy)
        k = [w] + [w * x for x in direction()]
        m2 = energy**2 - 2 * energy * w
    e = math.sqrt(m2) / 2
    p = math.sqrt(e * e - mass**2)
    d = direction()
    top = [[e] + [s * p * x for x in d] for s in (1, -1)]
    top = [boost(q, [-x / (energy - k[0]) for x in k[1:]]) for q in top]
    legs = beams + top + ([k] if npar == 5 else [])
    if frame == 'z':
        beta = [0, 0, rng.uniform(-0.9, 0.9)]
        legs = [boost(q, beta) for q in legs]
    elif frame == 'generic':
        beta = [0.7 * x for x in direction()]
        legs = [boost(q, beta) for q in legs]
    return legs


points = [point() for _ in range(nevents)]
momenta = (c_double * (4 * npar * nevents))(
    *[points[e][p][m] for m in range(4) for p in range(npar) for e in range(nevents)])
one, flavor = (c_double * nevents)(*[1.] * nevents), (c_int * nevents)()
inputs = [('MOMENTA', momenta), ('G_STRONG', one), ('FLAVOR_INDEX', flavor), ('G_EW', one)]
sizes = [('SQUARED_ORDERS', norders), ('DIAGRAM_AMP2', ndiagrams)]
if npar == 4:
    sizes += [('HELICITY_MATRIX_ELEMENTS', nhel * namp), ('COLOR_FLOW_WEIGHTS', ncolor),
              ('COLOR_CORRELATED', nlinks * norders), ('HELICITY_FLIP', 2 * nspin * norders),
              ('COLOR_AMPLITUDES', 2 * nhel * namp * ncolor)]
assert all(size for _, size in sizes), sizes
outputs = [(name, (c_double * (size * nevents))()) for name, size in sizes]
pointers = lambda arrays: (c_void_p * len(arrays))(*[ctypes.cast(a, c_void_p).value for _, a in arrays])
keys = lambda arrays, kind: (c_int * len(arrays))(*[KEYS['UMAMI_%s_%s' % (kind, name)] for name, _ in arrays])
status = lib.umami_matrix_element(
    handle, c_size_t(nevents), c_size_t(nevents), c_size_t(0), c_size_t(len(inputs)), keys(inputs, 'IN'),
    pointers(inputs), c_size_t(len(outputs)), keys(outputs, 'OUT'), pointers(outputs))
assert status == 0, status
ctypes.CDLL(None).fflush(None)  # what the library printed, before the report
print('\nREPORT' + json.dumps(dict((name, list(values)) for name, values in outputs)))
'''


def umami_keys(header):
    """The enumerators of umami.h, by name"""
    text = re.sub(r'/\*.*?\*/|//[^\n]*', '', Path(header).read_text(), flags=re.S)
    keys = {}
    for body in re.findall(r'enum[^{;]*\{(.*?)\}', text, re.S):
        value = -1
        for entry in filter(None, map(str.strip, body.split(','))):
            name, _, number = map(str.strip, entry.partition('='))
            value = int(number, 0) if number else value + 1
            keys[name] = value
    return keys


@unittest.skipUnless(shutil.which('g++') and shutil.which('make'), 'requires a C++ compiler')
class TestRecycledLibraries(unittest.TestCase):
    """g g > t t~ and its real emission g g > t t~ g: generated, built with and
    without recycling, and evaluated"""

    @classmethod
    def setUpClass(cls):
        from madgraph.interface.master_interface import MasterCmd
        cls.temporary = tempfile.TemporaryDirectory()
        cls.path = Path(cls.temporary.name).resolve() / 'output'
        try:
            interface = MasterCmd()
            for command in ('set automatic_html_opening False --no_save',
                            'import model loop_sm-no_b_mass',
                            'generate g g > t t~ [real=QCD]',
                            'output %s --me_exporter=mg7 -nojpeg' % cls.path):
                interface.exec_cmd(command, errorhandling=False, printcmd=False,
                                   precmd=True, postcmd=True)
            cls.keys = umami_keys(cls.path / 'SubProcesses' / 'PMM_B1_B' / 'umami.h')
        except BaseException:
            cls.temporary.cleanup()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def build(self, flags, **options):
        """Write and build the two libraries for flags; the log of the update"""
        log = mock.Mock()
        nlo_hel_recycling.update(str(self.path), flags, str(self.path / 'Cards' / 'param_card.dat'),
                                 log=log, **options)
        log.warning.assert_not_called()
        for name in ('PMM_B1_B', 'PMM_B1_R1'):
            directory = self.path / 'SubProcesses' / name
            built = subprocess.run(
                ['make', '-j4', 'USEBUILDDIR=1', 'BACKEND=scalar', 'FPTYPE=d', 'NLO_REAL_STRICT=1'],
                cwd=str(directory), stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            self.assertEqual(built.returncode, 0, built.stdout.decode(errors='replace')[-3000:])

    def evaluate(self, name, frame, nevents=48):
        """The outputs of library name and what it prints"""
        library, = self.path.glob('lib/libmadmatrix_*_%s_scalar_d.so' % name)
        run = subprocess.run(
            [sys.executable, '-c', EVALUATE, str(library), str(self.path / 'Cards' / 'param_card.dat'),
             frame, str(nevents), json.dumps(self.keys)],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        text = run.stdout.decode(errors='replace')
        self.assertEqual(run.returncode, 0, text)
        text, _, report = text.rpartition('REPORT')
        return json.loads(report), text

    def assert_same(self, expected, actual, nevents=48):
        """Each entry of each output to 1e-11 of the largest one of the event"""
        self.assertEqual(sorted(expected), sorted(actual))
        for name, values in expected.items():
            for event in range(nevents):
                plain, other = values[event::nevents], actual[name][event::nevents]
                scale = max(map(abs, plain))
                self.assertGreater(scale, 0, name)
                difference = max(abs(a - b) for a, b in zip(plain, other))
                self.assertLess(difference, 1e-11 * scale, '%s, event %d' % (name, event))

    def test_recycled_against_plain(self):
        """Squared orders, helicities, colour flows, diagram weights, colour
        links, spin correlations and colour amplitudes, in the c.m. and boosted
        along the beams. In a frame of other beams (me_frame) the filter of the
        default frame is refused at run time, and its own one is used."""
        libraries = ('PMM_B1_B', 'PMM_B1_R1')
        states = lambda: [hel_recycling_filter.read_state(str(self.path / 'SubProcesses' / name))
                          for name in libraries]
        files = lambda: [(self.path / 'SubProcesses' / name / 'HelRecycling.inc').exists()
                         for name in libraries]
        warning = 'computed WITHOUT recycling'
        # the output itself: the plain code
        self.assertEqual([state['cards'] for state in states()], [None, None])
        self.assertEqual(files(), [False, False])
        self.build({REAL: False, BORN: False})
        self.assertEqual(files(), [False, False])
        plain = {(name, frame): self.evaluate(name, frame)[0]
                 for name in libraries for frame in ('cm', 'z', 'generic')}

        self.build({REAL: True, BORN: True})
        self.assertEqual(files(), [True, True])
        # every helicity of the Born, not only one of each parity pair
        self.assertEqual(len(states()[0]['good_hels']), 16)
        beam_zeros = [len(state['zero_perhel']) for state in states()]
        for name in libraries:
            for frame in ('cm', 'z', 'generic'):
                with self.subTest(name=name, frame=frame):
                    values, text = self.evaluate(name, frame)
                    self.assert_same(plain[name, frame], values)
                    self.assertEqual(warning in text, frame == 'generic', text)

        self.build({REAL: True, BORN: True}, generic_frame=True)
        for zeros, state in zip(beam_zeros, states()):
            self.assertLess(len(state['zero_perhel']), zeros)
        for name in libraries:
            with self.subTest(name=name, frame='generic, measured there'):
                values, text = self.evaluate(name, 'generic')
                self.assert_same(plain[name, 'generic'], values)
                self.assertNotIn(warning, text)

        self.build({REAL: False, BORN: True})
        self.assertEqual(files(), [True, False])
        self.assertEqual(self.evaluate('PMM_B1_R1', 'cm')[0], plain['PMM_B1_R1', 'cm'])


if __name__ == '__main__':
    unittest.main()

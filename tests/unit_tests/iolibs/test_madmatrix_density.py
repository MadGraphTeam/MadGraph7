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
"""The python side of madmatrix.density (no library is built here: see
test_madmatrix_density_matches_fortran in tests/acceptance_tests/test_cmd.py)."""

import json
import os
import shutil
import tempfile

from unittest import skipIf

import tests.unit_tests as unittest

import madgraph.core.base_objects as base_objects
import madgraph.iolibs.export_v4 as export_v4
import madmatrix.density as density

# importing madmatrix.density works without numpy (most CI runners have none);
# loading and evaluating a library does not
needs_numpy = skipIf(density.np is None, 'madmatrix.density needs numpy')


class _Sub(object):
    """The process core (ids, ninitial), its legs of an id in decays ({id: [ids
    of the products of a leg, ...]}) decayed, legs being (id, polarization) or
    an id. crossed: {row: base leg in each slot}"""

    nmaxflavor = 5

    def __init__(self, index, core, ninitial, decays={}, crossed={}):
        self.index, self.path = index, 'P%i' % index
        self.leg_exchanges = export_v4.ProcessExporterFortranSA.\
            get_leg_exchanges(self.process(core, ninitial, decays), crossed,
                              signed=False)

    @staticmethod
    def process(core, ninitial, decays={}):
        legs = [leg if isinstance(leg, tuple) else (leg, []) for leg in core]
        return base_objects.Process({
            'legs': base_objects.LegList([
                base_objects.Leg({'id': pdg, 'polarization': pol,
                                  'number': i + 1, 'state': i >= ninitial})
                for i, (pdg, pol) in enumerate(legs)]),
            'decay_chains': base_objects.ProcessList([
                _Sub.process([pdg] + products, 1)
                for pdg, chains in decays.items() for products in chains])})


def _library(table):
    """A MadDensityLibrary whose process table is `table` ({pdgs: (sub,
    flavor)}), without any library behind it."""
    lib = density.MadDensityLibrary.__new__(density.MadDensityLibrary)
    lib._by_pdgs = dict(table)
    lib._dispatch_cache = {}
    return lib


@needs_numpy
class TestMadMatrixDensityDispatch(unittest.TestCase):

    def setUp(self):
        # q q' > z q q', the quarks merged as 81: one leg ordering per flavor;
        # q q~ > z q q~ is its crossing 1
        self.sub = _Sub(0, [81, 81, 23, 81, 81], 2, crossed={1: (0, 4, 2, 3, 1)})
        self.lib = _library({(1, 2, 23, 1, 2): (self.sub, 0),
                             (2, 2, 23, 2, 2): (self.sub, 1)})

    def test_crossed_process_reaches_its_base(self):
        """A crossed process is the library of its base at an extended flavor
        index, found from its pdg codes in its own leg order, the swap of two
        legs of one merged pdg repaired as for the base."""
        lib = _library({(2, 2, 23, 2, 2): (self.sub, 1),
                        (1, -2, 23, 1, -2): (self.sub, 7)})
        self.assertEqual(lib.dispatch((1, -2, 23, 1, -2)), (self.sub, 7, None))
        self.assertEqual(lib.dispatch((1, -2, 23, -2, 1)), (self.sub, 7, [0, 1, 2, 4, 3]))

    def test_tabulated_order(self):
        self.assertEqual(self.lib.dispatch([1, 2, 23, 1, 2]), (self.sub, 0, None))
        self.assertEqual(self.lib.dispatch([2, 2, 23, 2, 2]), (self.sub, 1, None))

    def test_repair_swaps_within_blocks(self):
        """`d u > z d u` tabulated as `u d > z u d`: both blocks swapped."""
        sub, iflavor, perm = self.lib.dispatch([2, 1, 23, 2, 1])
        self.assertEqual((sub, iflavor), (self.sub, 0))
        self.assertEqual(perm, [1, 0, 2, 4, 3])
        # the permuted legs are the tabulated ones
        self.assertEqual([[2, 1, 23, 2, 1][i] for i in perm], [1, 2, 23, 1, 2])

    def test_repair_keeps_frozen_legs(self):
        """A leg whose helicity is open in the density cannot move."""
        self.assertRaises(density.MadDensityError, self.lib.dispatch,
                          [2, 1, 23, 2, 1], (4, 5))
        # moving the initial state only is fine with the final legs frozen
        sub, iflavor, perm = self.lib.dispatch([2, 1, 23, 1, 2], (4, 5))
        self.assertEqual(perm, [1, 0, 2, 3, 4])

    def test_never_across_initial_final(self):
        lib = _library({(1, 21, 23, 1): (_Sub(0, [81, 21, 23, 81], 2), 0)})
        self.assertRaises(density.MadDensityError, lib.dispatch, [21, 1, 23, 1])

    def test_unknown_process(self):
        self.assertRaises(density.MadDensityError, self.lib.dispatch, [3, 3, 23, 3, 3])

    def test_legs_of_the_core_and_of_a_decay(self):
        """h > z q q~, z > q q~ q q~ (the decay comes first): the momenta of
        the core quarks are not given to those of the decay, although the
        flavors tabulated first have the same quarks"""
        sub = _Sub(0, [25, 23, 81, -81], 1, {23: [[81, -81, 81, -81]]})
        lib = _library({(25, 1, -1, 1, -1, 2, -2): (sub, 0),
                        (25, 1, -1, 2, -2, 1, -1): (sub, 1)})
        self.assertEqual(lib.dispatch([25, 2, -2, 1, -1, 1, -1]),
                         (sub, 1, [0, 3, 4, 1, 2, 5, 6]))
        self.assertEqual(lib.dispatch([25, 2, -1, 1, -2, 1, -1]),
                         (sub, 1, [0, 3, 2, 1, 4, 5, 6]))
        # not a process of the table
        self.assertRaises(density.MadDensityError, lib.dispatch,
                          [25, 1, -1, 1, -2, 2, -1])

    def test_equal_decays_move_together(self):
        """z z, z > q q~: a z with its two quarks, or nothing"""
        sub = _Sub(0, [-11, 11, 23, 23], 2, {23: [[81, -81], [81, -81]]})
        lib = _library({(-11, 11, 1, -1, 2, -2): (sub, 0)})
        self.assertEqual(lib.dispatch([-11, 11, 2, -2, 1, -1]),
                         (sub, 0, [0, 1, 4, 5, 2, 3]))
        # z > u d~, z > d u~
        self.assertRaises(density.MadDensityError, lib.dispatch,
                          [-11, 11, 2, -1, 1, -2])
        # the first z has an open helicity
        self.assertRaises(density.MadDensityError, lib.dispatch,
                          [-11, 11, 2, -2, 1, -1], (3,))

    def test_polarized_legs(self):
        """e+ e- > q{L} q~ q{R} q~: only the q~ are exchanged"""
        sub = _Sub(0, [-11, 11, (81, [-1]), -81, (81, [1]), -81], 2)
        lib = _library({(-11, 11, 1, -1, 2, -2): (sub, 0),
                        (-11, 11, 2, -2, 1, -1): (sub, 1)})
        self.assertEqual(lib.dispatch([-11, 11, 2, -1, 1, -2]),
                         (sub, 1, [0, 1, 2, 5, 4, 3]))

    def test_other_order_of_the_particles(self):
        """u~ u > z u u~ when the process is written with u u~: the caller can
        have the order of another process of the output"""
        sub = _Sub(0, [81, -81, 23, 81, -81], 2)
        lib = _library({(2, -2, 23, 2, -2): (sub, 0)})
        self.assertEqual(lib.dispatch([-2, 2, 23, 2, -2]), (sub, 0, [1, 0, 2, 3, 4]))

    def test_output_without_exchanges(self):
        """a table written before leg_exchanges: only the listed orders"""
        self.sub.leg_exchanges = {}
        self.assertEqual(self.lib.dispatch([1, 2, 23, 1, 2]), (self.sub, 0, None))
        self.assertRaisesRegex(density.MadDensityError, 'write the output again',
                               self.lib.dispatch, [2, 1, 23, 2, 1])


@needs_numpy
class TestMadMatrixDensitySpinReference(unittest.TestCase):
    """The massive fermions of an output --axial_gauge=True (spin_reference
    in madmatrix_processes.json) are not in a helicity state: no density
    matrix may be asked for them, while summing over their states is fine."""

    def subprocess(self, legs):
        sub = density._Subprocess.__new__(density._Subprocess)
        sub.path = 'P1_gg_ttxgg'
        sub.spin_reference = frozenset(legs)
        return sub

    def test_open_spin_reference_leg_is_refused(self):
        sub = self.subprocess([3, 4])
        for pos in ([3], [4], [3, 4], [4, 5]):
            hel = density._Helicities(pos, [1, -1] * len(pos))
            self.assertRaises(density.MadDensityError, sub.check_open_legs, hel)

    def test_other_open_legs(self):
        hel = density._Helicities([5, 6], [1, 1, -1, -1])
        self.subprocess([3, 4]).check_open_legs(hel)
        # a table written before spin_reference: nothing to refuse
        self.subprocess([]).check_open_legs(density._Helicities([3], [1, -1]))


@needs_numpy
class TestMadMatrixDensityFiles(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix='mmdensity')
        os.makedirs(os.path.join(self.tmp, 'lib'))
        os.makedirs(os.path.join(self.tmp, 'SubProcesses'))

    def tearDown(self):
        shutil.rmtree(self.tmp)

    def touch(self, name):
        open(os.path.join(self.tmp, 'lib', name), 'w').close()

    def test_make_variables(self):
        self.assertEqual(density.make_variables(),
                         ['PGOAL=lib', 'BACKEND=scalar', 'FPTYPE=m', 'DENSITY=1'])
        self.assertEqual(density.build_command(4, 'simd_128', '_ms2d'),
                         ['make', '-j4', 'PGOAL=lib', 'BACKEND=simd_128', 'FPTYPE=m',
                          'DENSITY=1', 'LIBTAG=_ms2d'])

    def test_find_libtag(self):
        self.assertRaises(density.MadDensityError, density.find_libtag, self.tmp)
        self.touch('libmadmatrix_common_ms1p_scalar.so')
        self.touch('libmadmatrix_common_ms1p_simd_128.so')
        self.assertEqual(density.find_libtag(self.tmp), '_ms1p')
        self.assertEqual(density.find_libtag(self.tmp, 'simd_128'), '_ms1p')
        self.touch('libmadmatrix_common_scalar.so')
        self.assertRaises(density.MadDensityError, density.find_libtag, self.tmp)

    def test_find_libtag_model_fptype(self):
        """An output whose process table names the common library (with the
        model and FPTYPE): the tag is read off that name."""
        with open(os.path.join(self.tmp, 'SubProcesses', density.PROCESSES_FILE), 'w') as f:
            json.dump({'common_library': 'libmadmatrix_common{libtag}_sm_{backend}_{fptype}.so',
                       'subprocesses': []}, f)
        self.assertRaises(density.MadDensityError, density.find_libtag, self.tmp)
        self.touch('libmadmatrix_common_ms1p_sm_scalar_m.so')
        self.touch('libmadmatrix_common_ms1p_sm_scalar_d.so')
        self.assertEqual(density.find_libtag(self.tmp), '_ms1p')
        self.assertEqual(density.common_library_path(self.tmp, '_ms1p'),
                         os.path.join(self.tmp, 'lib', 'libmadmatrix_common_ms1p_sm_scalar_m.so'))
        self.touch('libmadmatrix_common_sm_scalar_m.so')
        self.assertRaises(density.MadDensityError, density.find_libtag, self.tmp)

    def test_is_output(self):
        self.assertFalse(density.is_output(self.tmp))
        with open(os.path.join(self.tmp, 'SubProcesses', density.PROCESSES_FILE), 'w') as f:
            json.dump({'subprocesses': []}, f)
        self.assertTrue(density.is_output(self.tmp))

    def test_offshell_any_backend(self):
        """Every backend evaluates a '*' leg at the invariant mass of its
        momentum (per SIMD lane, per GPU thread): a SIMD build of such a
        process is not refused, it only has to exist."""
        with open(os.path.join(self.tmp, 'SubProcesses', density.PROCESSES_FILE), 'w') as f:
            json.dump({'subprocesses': [{'path': 'P1_t_bLxN', 'legs': [6, 5, -82, 83],
                                         'ninitial': 1, 'offshell': [1], 'processes': [],
                                         'library': 'libmadmatrix{libtag}_P1_t_bLxN_{backend}.so',
                                         'flavors': [[[6, 5, -11, 12]]]}]}, f)
        try:
            density.MadDensityLibrary(self.tmp, 'simd_128', '_none%d' % os.getpid())
        except density.MadDensityError as error:
            # refused for the missing build, not for the backend
            self.assertIn('missing', str(error))
        else:
            self.fail('no library was built, yet it loaded')

    def _write_table(self, scale_dependence):
        with open(os.path.join(self.tmp, 'SubProcesses', density.PROCESSES_FILE), 'w') as f:
            json.dump({'subprocesses': [{'path': 'P1_gg_ttx', 'legs': [21, 21, 6, -6],
                                         'ninitial': 2, 'offshell': [], 'processes': [],
                                         'scale_dependence': scale_dependence,
                                         'library': 'libmadmatrix{libtag}_P1_gg_ttx_{backend}.so',
                                         'flavors': [[[21, 21, 6, -6]]]}]}, f)

    def test_scale_dependence_is_refused(self):
        """Couplings depending on MU_R: madmatrix keeps the card's MU_R where
        the Fortran output takes the event scale, so the output is refused
        rather than evaluated at the wrong scale."""
        self._write_table(['UVGC_1_1'])
        self.assertEqual(density.scale_dependence(self.tmp), {'P1_gg_ttx': ['UVGC_1_1']})
        try:
            density.MadDensityLibrary(self.tmp, 'scalar', '_none%d' % os.getpid())
        except density.MadDensityError as error:
            self.assertIn('renormalisation scale', str(error))
            self.assertIn('UVGC_1_1', str(error))
        else:
            self.fail('a MU_R-dependent output was loaded')

    def test_alpha_s_only_is_not_refused(self):
        self._write_table([])
        self.assertEqual(density.scale_dependence(self.tmp), {})
        try:
            density.MadDensityLibrary(self.tmp, 'scalar', '_none%d' % os.getpid())
        except density.MadDensityError as error:
            # refused for the missing build only
            self.assertIn('missing', str(error))

    def test_crossings_without_their_ids_are_refused(self):
        """An output folding crossings (--use_crossing) lists their extended
        flavor ids (crossed_flavors); one written before it did cannot reach
        them and is refused rather than silently missing them."""
        with open(os.path.join(self.tmp, 'SubProcesses', density.PROCESSES_FILE), 'w') as f:
            json.dump({'subprocesses': [{'path': 'P1_QQx_ttx', 'legs': [81, -81, 6, -6],
                                         'ninitial': 2, 'offshell': [], 'processes': [],
                                         'crossed': [[-81, 81, 6, -6]],
                                         'library': 'libmadmatrix{libtag}_P1_QQx_ttx_{backend}.so',
                                         'flavors': [[[2, -2, 6, -6]]]}]}, f)
        self.assertRaisesRegex(density.MadDensityError, 'flavor ids',
                               density.MadDensityLibrary, self.tmp, 'scalar', '')

    def test_same_name_twice_is_refused(self):
        """Two libraries of one name: the loader would hand back the first."""
        other = tempfile.mkdtemp(prefix='mmdensity')
        try:
            name = 'libmadmatrix_common_clash%d_scalar.so' % os.getpid()
            density._loaded[name] = os.path.realpath(os.path.join(other, name))
            self.assertRaisesRegex(density.MadDensityError, 'LIBTAG',
                                   density._load, os.path.join(self.tmp, 'lib', name))
        finally:
            density._loaded.pop(name, None)
            shutil.rmtree(other)


class TestScaleDependenceExport(unittest.TestCase):
    """ProcessExporterMadMatrixStandalone.scale_dependence: what of a matrix
    element depends on MU_R beyond alpha_s, from the dependency keys the model
    files its couplings and parameters under."""

    class _Var(object):
        def __init__(self, name):
            self.name = name

    class _Model(dict):
        def __init__(self, running=()):
            V = TestScaleDependenceExport._Var
            dict.__init__(self, couplings={('aS',): [V('GC_11')],
                                           ('aS', 'MU_R'): [V('GC_R')]},
                          parameters={('aS',): [V('mdl_G')],
                                      ('MU_R',): [V('MT_R')]},
                          running_elements=list(running))

    class _ME(object):
        def __init__(self, model, couplings, masses=()):
            self.model, self.couplings, self.masses = model, couplings, masses

        def get(self, key):
            assert key == 'processes'
            return [{'model': self.model}]

        def get_used_couplings(self):
            return [[c] for c in self.couplings]

        def get_all_wavefunctions(self):
            return [{'mass': m, 'width': 'ZERO'} for m in self.masses]

    def scale_dependence(self, *args, **opts):
        import madmatrix.output as output
        return output.ProcessExporterMadMatrixStandalone.scale_dependence(
            self._ME(*args, **opts))

    def test_alpha_s_only(self):
        self.assertEqual(self.scale_dependence(self._Model(), ['GC_11', '-GC_11'], ['MT']), [])

    def test_mu_r_coupling(self):
        self.assertEqual(self.scale_dependence(self._Model(), ['GC_11', '-GC_R']), ['GC_R'])

    def test_mu_r_mass(self):
        self.assertEqual(self.scale_dependence(self._Model(), ['GC_11'], ['MT_R']), ['MT_R'])

    def test_running_model(self):
        self.assertEqual(self.scale_dependence(self._Model(running=['x']), ['GC_11']),
                         ['running elements of the model'])

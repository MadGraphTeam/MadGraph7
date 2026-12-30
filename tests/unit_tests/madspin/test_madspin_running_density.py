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
"""The parameters that running.py evolves, in the density libraries MadSpin
evaluates its production with (madmatrix.density, backend/common/Density.cc),
and how MadSpin sets their evolution up from the banner of the events
(MadSpinInterface.extra_scale_running).

The libraries are those of the toy model tests/input_files/loop_sm_runningZe:
e+ e- > mu+ mu-, whose Z e+ e- couplings use cZe (block RUNTOY, which evolves
as cZe(g) = exp( -2 log( g0/g ) / beta0 ) cZe(Q)), and mu+ mu- > ta+ ta-, which
uses none of them, with the leptons not grouped; and the same e+ e- > mu+ mu-
with them grouped into one flavour-merged lepton, whose Z couplings mix the
running electron coupling with the fixed muon and tau ones
(model_handling.flavor_member_copies)."""

import ctypes
import glob
import math
import os
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
from unittest import mock, skipIf

import tests.unit_tests as unittest

from madgraph import MG5DIR
from madgraph.interface import master_interface
import madgraph.models.check_param_card as check_param_card
import madgraph.models.model_reader as model_reader
import madgraph.various.banner as banner_mod
import madmatrix.density as density
import MadSpin.interface_madspin as interface_madspin

MODEL = os.path.join(MG5DIR, 'tests', 'input_files', 'loop_sm_runningZe')

UMAMI_IN_MOMENTA, UMAMI_IN_ALPHA_S, UMAMI_IN_G_STRONG_EXTRA_SCALE = 0, 1, 21
UMAMI_OUT_MATRIX_ELEMENT = 0

EE, MUMU = [-11, 11, -13, 13], [-13, 13, -15, 15]
ALPHAS, NF, G0, G = 0.118, 5, 1.2, 1.0

MI = interface_madspin.MadSpinInterface
PARAM_CARD = ['BLOCK SMINPUTS', '    3 1.180000e-01', 'BLOCK MASS', '    4 1.500000e+00',
              '    5 4.700000e+00', '   23 9.118800e+01', 'BLOCK RUNTOY Q= 1.000000e+03',
              '    1 1.000000e+00']
# alpha_s of an e+ e- run of PARAM_CARD: two-loop running from the param card
RUN_ALPHAS = model_reader.Alphas_Runner(0.118, 2, 91.188, 1.5, 4.7)


def point(cos_theta, energy=250.):
    """A 2 > 2 massless point in the centre-of-mass frame."""
    sin_theta = math.sqrt(1 - cos_theta ** 2)
    return [(energy, 0., 0., energy), (energy, 0., 0., -energy),
            (energy, energy * sin_theta, 0., energy * cos_theta),
            (energy, -energy * sin_theta, 0., -energy * cos_theta)]


def g_strong(alphas):
    return math.sqrt(4 * math.pi * alphas)


def make_banner(run_card, **settings):
    """A banner of run_card with settings and PARAM_CARD."""
    banner = banner_mod.Banner()
    banner['mg7runcard' if isinstance(run_card, banner_mod.RunCardMG7) else 'mgruncard'] = ''
    for name, value in settings.items():
        run_card.set(name, value, user=True)
    banner.run_card = run_card
    banner.param_card = check_param_card.ParamCard(PARAM_CARD)
    return banner


def nlo_banner(**settings):
    """The banner of an e+ e- NLO run, maxjetflavor at its hidden default."""
    return make_banner(banner_mod.RunCardNLO(), lpp1=0, lpp2=0, **settings)


def madspin(banner, nflav=5):
    """A MadSpin interface with only what sets up a production library:
    the banner of the events and a model of nflav light quarks."""
    cmd = MI.__new__(MI)
    cmd.banner = banner
    cmd.mg5cmd = SimpleNamespace(options={'lhapdf': 'lhapdf-config'})
    cmd.model = SimpleNamespace(get_nflav=lambda: nflav)
    return cmd


@skipIf(density.np is None, 'madmatrix.density needs numpy')
class TestRunningDensityLibrary(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='msrunning')
        cls.output = os.path.join(cls.tmp, 'ee_mumu')
        command = master_interface.MasterCmd()
        for line in ('set automatic_html_opening False --no_save',
                     'set apply_flavor_grouping False --no_save',
                     'import model %s' % MODEL,
                     'generate e+ e- > mu+ mu-',
                     'add process mu+ mu- > ta+ ta-',
                     'output standalone %s --noeps=True' % cls.output):
            command.exec_cmd(line, errorhandling=False, printcmd=False, precmd=True)
        cls.libtag = '_msrunning%d' % os.getpid()
        # and a double precision umami library: the density libraries sum the
        # colours in double precision, mixed precision in single
        for command in (density.build_command(4, libtag=cls.libtag),
                        ['make', '-j4', 'PGOAL=lib', 'BACKEND=scalar', 'FPTYPE=d', 'LIBTAG=_umami']):
            build = subprocess.run(command, cwd=os.path.join(cls.output, 'SubProcesses'),
                                   capture_output=True, text=True)
            assert build.returncode == 0, build.stdout + build.stderr
        path, = glob.glob(os.path.join(cls.output, 'lib', 'libmadmatrix_umami_*_P1_epem_mupmum_scalar_d.so'))
        cls.umami = ctypes.CDLL(path, mode=ctypes.RTLD_LOCAL)
        cls.card = os.path.join(cls.output, 'Cards', 'param_card.dat')
        cls.grouped = os.path.join(cls.tmp, 'ee_mumu_grouped')
        command = master_interface.MasterCmd()
        for line in ('set automatic_html_opening False --no_save',
                     'set apply_flavor_grouping True --no_save',
                     'import model %s' % MODEL,
                     'generate e+ e- > mu+ mu-',
                     'output standalone %s --noeps=True' % cls.grouped):
            command.exec_cmd(line, errorhandling=False, printcmd=False, precmd=True)
        build = subprocess.run(density.build_command(4, libtag=cls.libtag + 'g'),
                               cwd=os.path.join(cls.grouped, 'SubProcesses'),
                               capture_output=True, text=True)
        assert build.returncode == 0, build.stdout + build.stderr

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp)

    def library(self, constants=True):
        """The libraries of the output, initialised, with the constants of the
        evolution if asked."""
        library = density.MadDensityLibrary(self.output, libtag=self.libtag)
        library.initialise(self.card)
        if constants:
            library.set_running(NF, {'runtoy': G0})
        return library

    def umami_matrix_element(self, momenta, g_extra):
        """|M|^2 of e+ e- > mu+ mu- through umami_matrix_element, with
        UMAMI_IN_G_STRONG_EXTRA_SCALE."""
        lib = self.umami
        handle = ctypes.c_void_p
        lib.umami_initialize.argtypes = [ctypes.POINTER(handle), ctypes.c_char_p]
        lib.umami_set_parameter.argtypes = [handle, ctypes.c_char_p, ctypes.c_double, ctypes.c_double]
        lib.umami_free.argtypes = [handle]
        lib.umami_matrix_element.argtypes = [
            handle, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t, ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(handle), ctypes.c_size_t,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(handle)]
        instance = handle()
        self.assertEqual(lib.umami_initialize(ctypes.byref(instance), self.card.encode()), 0)
        self.addCleanup(lib.umami_free, instance)
        for name, value in (('umami:running_flavours', NF), ('umami:running_g0:runtoy', G0)):
            self.assertEqual(lib.umami_set_parameter(instance, name.encode(), value, 0.), 0)
        p = (ctypes.c_double * 16)()
        for leg, momentum in enumerate(momenta):
            for mu, value in enumerate(momentum):
                p[4 * mu + leg] = value
        alphas, g = (ctypes.c_double * 1)(ALPHAS), (ctypes.c_double * 1)(g_extra)
        keys = (ctypes.c_int * 3)(UMAMI_IN_MOMENTA, UMAMI_IN_ALPHA_S, UMAMI_IN_G_STRONG_EXTRA_SCALE)
        inputs = (handle * 3)(*[ctypes.cast(x, handle) for x in (p, alphas, g)])
        out = (ctypes.c_double * 1)()
        status = lib.umami_matrix_element(instance, 1, 1, 0, 3, keys, inputs, 1,
                                          (ctypes.c_int * 1)(UMAMI_OUT_MATRIX_ELEMENT),
                                          (handle * 1)(ctypes.cast(out, handle)))
        self.assertEqual(status, 0)
        return out[0]

    def assertClose(self, value, reference, tolerance=1e-14):
        self.assertLessEqual(abs(value - reference), tolerance * abs(reference),
                             (value, reference))

    def test_scale_blocks(self):
        library = self.library(constants=False)
        self.assertEqual(library.scale_blocks, ['runtoy'])
        self.assertEqual(library.dispatch(EE)[0].scale_blocks, ('runtoy',))
        sub = library.dispatch(MUMU)[0]
        self.assertEqual(sub.scale_blocks, ())
        names = ctypes.POINTER(ctypes.c_char_p)()
        self.assertEqual(sub.lib.madmatrix_running_blocks(ctypes.byref(names)), 0)
        self.assertFalse(names)

    def test_reference_scale(self):
        """Without g_extra, the param card values, whether the constants are
        set or not; at g0, the same."""
        for cos_theta in (-0.6, 0.3):
            p = point(cos_theta)
            card = self.library(constants=False).matrix_element(EE, p, ALPHAS)
            library = self.library()
            self.assertEqual(library.matrix_element(EE, p, ALPHAS), card)
            self.assertClose(library.matrix_element(EE, p, ALPHAS, G0), card)
            rho = library.density(EE, p, [3], [1, -1], ALPHAS)
            rho0 = library.density(EE, p, [3], [1, -1], ALPHAS, G0)
            for z, z0 in zip(rho, rho0):
                self.assertLessEqual(abs(z0 - z), 1e-14 * abs(card))

    def test_evolution(self):
        """At g, umami_matrix_element at the extra scale; the param card values
        with cZe evolved to g; not the param card values."""
        library = self.library()
        cze = math.exp(-2 * math.log(G0 / G) / (11 - 2. / 3 * NF))
        plain = self.library(constants=False)
        sub = plain.dispatch(EE)[0]
        self.assertEqual(sub.lib.umami_set_parameter(sub.handle, b'mdl_cZe', cze, 0.), 0)
        for cos_theta in (-0.6, 0.3):
            p = point(cos_theta)
            evolved = library.matrix_element(EE, p, ALPHAS, G)
            self.assertClose(evolved, self.umami_matrix_element(p, G))
            self.assertClose(evolved, plain.matrix_element(EE, p, ALPHAS), 1e-13)
            self.assertGreater(abs(evolved / library.matrix_element(EE, p, ALPHAS) - 1), 1e-3)
            # the trace of the density over the open leg
            rho = library.density(EE, p, [3], [1, -1], ALPHAS, G)
            self.assertClose((rho[0] + rho[2]).real, evolved)

    def test_batch(self):
        """Each point of a batch at its own extra scale, as one by one, up to
        the rounding of the vectorised code."""
        library = self.library()
        points = [point(c) for c in (-0.6, 0.3, 0.8)]
        g_extra = [G, G0, 1.4]
        batch = library.density_batch([EE] * 3, points, [3], [1, -1], [ALPHAS] * 3, g_extra)
        for p, g, rho in zip(points, g_extra, batch):
            single = library.density(EE, p, [3], [1, -1], ALPHAS, g)
            self.assertEqual(len(rho), len(single))
            trace = (single[0] + single[2]).real
            for z, z0 in zip(rho, single):
                self.assertLessEqual(abs(z - z0), 1e-14 * trace)

    def test_refusals(self):
        p = point(0.3)
        self.assertRaisesRegex(density.MadDensityError, 'initialise',
                               density.MadDensityLibrary(self.output, libtag=self.libtag).set_running,
                               NF, {'runtoy': G0})
        library = self.library(constants=False)
        self.assertRaisesRegex(density.MadDensityError, 'runtoy', library.set_running, NF, {})
        # the constants of the evolution are not set
        self.assertRaisesRegex(density.MadDensityError, r'status 4',
                               library.matrix_element, EE, p, ALPHAS, G)
        self.assertRaisesRegex(density.MadDensityError, r'status 4',
                               library.density, EE, p, [3], [1, -1], ALPHAS, G)
        self.assertRaisesRegex(density.MadDensityError, 'refused', library.set_running, 7, {'runtoy': G0})
        library.set_running(NF, {'runtoy': G0})
        for g in (0., -1.):
            self.assertRaisesRegex(density.MadDensityError, r'status 4',
                                   library.matrix_element, EE, p, ALPHAS, g)

    def test_process_that_does_not_run(self):
        """MadDensityLibrary does not hand g_extra to a library whose couplings
        do not run, which would refuse it; a batch of both processes evolves
        only the one that runs."""
        library = self.library()
        p = point(0.3)
        me = library.matrix_element(MUMU, p, ALPHAS)
        self.assertGreater(me, 0.)
        self.assertEqual(library.matrix_element(MUMU, p, ALPHAS, G), me)
        self.assertEqual(list(library.density(MUMU, p, [3], [1, -1], ALPHAS, G)),
                         list(library.density(MUMU, p, [3], [1, -1], ALPHAS)))
        batch = library.density_batch([EE, MUMU], [p, p], [3], [1, -1], [ALPHAS] * 2, [G, G])
        self.assertEqual(list(batch[0]), list(library.density(EE, p, [3], [1, -1], ALPHAS, G)))
        self.assertEqual(list(batch[1]), list(library.density(MUMU, p, [3], [1, -1], ALPHAS)))
        sub, flavor, perm = library.dispatch(MUMU)
        momenta = library._pack(p, perm)
        g, index, out = ctypes.c_double(G), ctypes.c_uint(flavor), ctypes.c_double()
        self.assertEqual(sub.c_matrix_element(sub.handle, 1, momenta.buffer_info()[0],
                                              sub.alphas_address, ctypes.addressof(g),
                                              ctypes.addressof(index), ctypes.addressof(out)), 5)

    def test_grouped_leptons(self):
        """With the leptons grouped, the Z couplings of the merged lepton run
        for the electron only: the same |M|^2 as without grouping, at the param
        card values and evolved."""
        grouped = density.MadDensityLibrary(self.grouped, libtag=self.libtag + 'g')
        grouped.initialise(os.path.join(self.grouped, 'Cards', 'param_card.dat'))
        grouped.set_running(NF, {'runtoy': G0})
        self.assertEqual(grouped.scale_blocks, ['runtoy'])
        plain = self.library()
        for cos_theta in (-0.6, 0.3):
            p = point(cos_theta)
            for g in (None, G0, G):
                self.assertClose(grouped.matrix_element(EE, p, ALPHAS, g),
                                 plain.matrix_element(EE, p, ALPHAS, g))

    def test_madspin_production(self):
        """MadSpin evaluates both processes of a production library of which
        one runs, the strong coupling of each event at the extra scale."""
        library = self.library(constants=False)
        cmd = madspin(nlo_banner(fixed_extra_scale=False))
        cmd._set_f2py_running(library, 'prod')
        call = cmd._matrix_element_call(library)
        p = point(0.3)
        evolved = call(EE, p, 0.1, 0.)
        self.assertEqual(evolved, library.matrix_element(EE, p, 0.1, g_strong(0.1)))
        self.assertGreater(abs(evolved / library.matrix_element(EE, p, 0.1) - 1), 1e-3)
        self.assertEqual(call(MUMU, p, 0.1, 0.), library.matrix_element(MUMU, p, 0.1))


class TestMadSpinExtraScale(unittest.TestCase):
    """What MadSpin gives a production library whose couplings use the
    parameters that running.py evolves, from the banner of the events."""

    def test_mg7_run_card(self):
        """mg7 keeps the param card values: no evolution."""
        self.assertIsNone(MI.extra_scale_running(
            make_banner(banner_mod.RunCardMG7()), ['runtoy'], 'lhapdf-config', 5))

    def test_fixed_extra_scale(self):
        _, g0, g_extra = MI.extra_scale_running(
            nlo_banner(fixed_extra_scale=True, mue_ref_fixed=500.), ['runtoy', 'other'],
            'lhapdf-config', 5)
        # g0 at the Q= of the block, 91.188 GeV for a block without one
        self.assertEqual(g0, {'runtoy': g_strong(RUN_ALPHAS(1000.)),
                              'other': g_strong(RUN_ALPHAS(91.188))})
        self.assertEqual([g_extra(a) for a in (0.1, 0.12)], [g_strong(RUN_ALPHAS(500.))] * 2)

    def test_event_scale(self):
        """The extra scale is mu_R: the strong coupling of the event."""
        _, g0, g_extra = MI.extra_scale_running(
            nlo_banner(fixed_extra_scale=False), ['runtoy'], 'lhapdf-config', 5)
        self.assertEqual(g0, {'runtoy': g_strong(RUN_ALPHAS(1000.))})
        self.assertEqual(g_extra(0.1), g_strong(0.1))
        # a madevent run card: the same
        lo = make_banner(banner_mod.RunCardLO(), lpp1=0, lpp2=0)
        self.assertFalse(lo.run_card['fixed_extra_scale'])
        _, _, g_extra = MI.extra_scale_running(lo, ['runtoy'], 'lhapdf-config', 5)
        self.assertEqual(g_extra(0.1), g_strong(0.1))

    def test_flavours(self):
        """nf is maxjetflavor, which an NLO run raises to the light quarks of
        the model (setcuts.f): its run card hides maxjetflavor, at 4."""
        nlo = nlo_banner(fixed_extra_scale=True)
        self.assertEqual(nlo.run_card['maxjetflavor'], 4)
        for model_nf, nf in ((5, 5), (3, 4)):
            self.assertEqual(MI.extra_scale_running(nlo, ['runtoy'], 'lhapdf-config',
                                                    model_nf)[0], nf)
        lo = make_banner(banner_mod.RunCardLO(), lpp1=0, lpp2=0, maxjetflavor=4)
        self.assertEqual(MI.extra_scale_running(lo, ['runtoy'], 'lhapdf-config', 5)[0], 4)

    def test_alphas_of_the_run(self):
        """alpha_s as the Fortran of the run has it: the LHAPDF set's for
        pdlabel lhapdf, the two-loop running from the param card for a
        built-in set (whose alpha_s(MZ) update_dependent wrote there)."""
        def run_alphas(**pdf):
            return interface_madspin.run_alphas(
                make_banner(banner_mod.RunCardNLO(), lpp1=1, lpp2=1, **pdf), 'lhapdf-config')
        with mock.patch.object(interface_madspin.misc, 'import_python_lhapdf') as lhapdf:
            alphas = run_alphas(pdlabel='nn23nlo')
            lhapdf.assert_not_called()
            self.assertEqual(alphas(500.), RUN_ALPHAS(500.))
            alphas = run_alphas(pdlabel='lhapdf', lhaid=303400)
            lhapdf.return_value.mkPDF.assert_called_once_with(303400)
            self.assertIs(alphas, lhapdf.return_value.mkPDF.return_value.alphasQ)

    def test_other_dynamical_scale_is_refused(self):
        """mue_over_ref * mu_R: the events do not carry mu_R."""
        self.assertRaisesRegex(MI.InvalidCmd, 'mue_over_ref',
                               MI.extra_scale_running,
                               nlo_banner(fixed_extra_scale=False, mue_over_ref=2.),
                               ['runtoy'], 'lhapdf-config', 5)
        # unused with a fixed extra scale
        self.assertIsNotNone(MI.extra_scale_running(
            nlo_banner(fixed_extra_scale=True, mue_over_ref=2.), ['runtoy'], 'lhapdf-config', 5))

    def test_production_library_set_up(self):
        """The production library gets the constants, and every |M|^2 and
        density it evaluates the strong coupling at the extra scale of the
        event; a decay library or one whose couplings do not run, none."""
        calls = []

        class Library(density.MadDensityLibrary):
            def __init__(self, blocks):
                self.subprocesses = [SimpleNamespace(scale_blocks=blocks)]

            def set_running(self, nf, g0):
                calls.append((nf, g0))

            def matrix_element(self, pdgs, momenta, alphas, g_extra=None):
                return g_extra

        cmd = madspin(nlo_banner(fixed_extra_scale=False))
        production, decay, other = Library(('runtoy',)), Library(('runtoy',)), Library(())
        for library, prod_or_decay in ((production, 'prod'), (decay, 'decay'), (other, 'prod')):
            cmd._set_f2py_running(library, prod_or_decay)
        self.assertEqual(calls, [(5, {'runtoy': g_strong(RUN_ALPHAS(1000.))})])
        self.assertEqual(cmd._matrix_element_call(production)(EE, point(0.3), 0.1, 0.),
                         g_strong(0.1))
        for library in (decay, other):
            self.assertIsNone(cmd._matrix_element_call(library)(EE, point(0.3), 0.1, 0.))


if __name__ == '__main__':
    unittest.main()

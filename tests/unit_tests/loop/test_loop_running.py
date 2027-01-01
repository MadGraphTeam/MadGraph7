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
"""The parameters that running.py evolves in the couplings of the C++ virtual
(madmatrix/loop_couplings.py, backend/common/LoopModelValues.cc): those of the
toy model tests/input_files/loop_sm_runningZe, whose cZe evolves as
    cZe(mu') = cZe(Q) (g/g0)**(2/beta0),
are those of each event, at the extra scale of the event, in double and in
the double-double of the rescue, and at their card values without one; and the
Fortran bridge (madmatrix/nlo_virtual.py) gives the library the constants of
the evolution and GOTHER."""

import os
import shutil
import subprocess
import tempfile
import unittest

import madgraph
import madgraph.models.import_ufo as import_ufo
from madmatrix import loop_couplings, model_handling, nlo_virtual

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir))
TEMPLATE = os.path.join(ROOT, 'madgraph', 'iolibs', 'template_files', 'madmatrix')
MODEL_PATH = os.path.join(madgraph.MG5DIR, 'tests', 'input_files', 'loop_sm_runningZe')
COUPLING = 'GC_21_cZe'  # -(cw*cZe*ee*complex(0,1))/(2.*sw), linear in cZe

DRIVER = '''#include "LoopModelValues.h"
#include <complex>
#include <cstdio>
int main()
{
  using madmatrix::loop::ModelValues;
  const double external[] = { %(external)s };
  const ModelValues values( external );
  std::printf( "running %%d %%d %%s\\n", ModelValues::nrunning(), ModelValues::nrunningScales(), ModelValues::runningScaleBlock( 0 ) );
  const double constants[] = { 5., %(g0)r }, g = %(g)r, as = g * g / ( 4 * M_PI ), mu = 200.;
  double evolved[1] = { 0. }, p[1];
  // not in the printf that reads the result: the order of its arguments is up to the compiler
  bool ok = values.evolve( constants, g, evolved );
  std::printf( "evolve %%d %%.17g\\n", int( ok ), evolved[0] );
  double untouched = -1.;
  ok = values.evolve( constants, 0., &untouched );
  std::printf( "evolve0 %%d %%.17g\\n", int( ok ), untouched );
  std::complex<double> card[1], at[1];
  values.event( g, as, mu, mu, card, p );
  values.event( g, as, mu, mu, at, p, evolved );
  std::printf( "card %%.17g %%.17g\\n", card[0].real(), card[0].imag() );
  std::printf( "evolved %%.17g %%.17g\\n", at[0].real(), at[0].imag() );
  double quad[4], qp[2];
  values.eventQuad( g, as, mu, mu, quad, qp, evolved );
  std::printf( "quad %%.17g %%.17g %%.17g %%.17g\\n", quad[0], quad[1], quad[2], quad[3] );
  return 0;
}
'''


class TestLoopRunning(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = import_ufo.import_model(MODEL_PATH, prefix=True)
        cls.running = model_handling.running_blocks(cls.model, set([COUPLING]))

    def write(self):
        return loop_couplings.write_loop_couplings(self.model, 'test', [COUPLING], [],
                                                   running=self.running)

    def test_running_parameters_are_of_the_event(self):
        """cZe is an input of each event, its card value without one, and the coupling that reads it
        is computed for each event; its block evolves from the scale of RUNTOY"""
        self.assertEqual([(b.parameters, b.scale_block) for b in self.running], [(['mdl_cZe'], 'runtoy')])
        text, externals, _ = self.write()
        self.assertIn('mdl_cZe', externals)
        self.assertIn('static constexpr int nrunning = 1, nrunning_scale = 1, nrunning_block = 1, nrunning_entry = 1;', text)
        self.assertIn('running_scale_blocks[1] = { "runtoy" };', text)
        independent, event = text.split('static void event(')
        self.assertIn('const R mdl_cZe = running ? R( running[0] ) : m.mdl_cZe;', event)
        self.assertIn('couplings[0] = toComplex( %s );' % COUPLING, event)
        self.assertNotIn('m.%s = ' % COUPLING, independent)

    def test_without_running(self):
        """A virtual without them has none, and its couplings are those of the card"""
        text, _, _ = loop_couplings.write_loop_couplings(self.model, 'test', [COUPLING], [])
        self.assertIn('nrunning = 0,', text)
        self.assertIn('couplings[0] = toComplex( m.%s );' % COUPLING, text)

    def test_masses_that_run_are_refused(self):
        """A mass or width that depends on them is refused at output, not when the library starts"""
        with self.assertRaisesRegex(loop_couplings.LoopCouplingsError, 'mdl_cZe'):
            loop_couplings.write_loop_couplings(self.model, 'test', [COUPLING], ['mdl_cZe'],
                                                running=self.running)

    @unittest.skipUnless(shutil.which('g++'), 'requires a C++ compiler')
    def test_evolution_and_couplings(self):
        """ModelValues evolves cZe to g' as the closed form of its RGE, the coupling follows it in
        double and in double-double, and g' = 0 evolves nothing"""
        text, externals, _ = self.write()
        values = dict((p.name, p.value) for p in self.model['parameters'][('external',)])
        g0, g = 1.2177, 1.08
        source = DRIVER % {'external': ', '.join(repr(float(values[name])) for name in externals),
                           'g0': g0, 'g': g}
        with tempfile.TemporaryDirectory(prefix='mg7_loop_running_') as tmp:
            with open(os.path.join(tmp, 'LoopCouplings.h'), 'w') as stream:
                stream.write(text)
            with open(os.path.join(tmp, 'driver.cc'), 'w') as stream:
                stream.write(source)
            executable = os.path.join(tmp, 'driver')
            compiled = subprocess.run(
                ['g++', '-std=c++20', '-O1', '-ffp-contract=off', '-fno-fast-math',
                 '-DMADMATRIX_LOOP_MODEL_DOUBLEDOUBLE', '-I', tmp, '-I', TEMPLATE,
                 '-I', os.path.join(TEMPLATE, 'backend', 'common'),
                 os.path.join(tmp, 'driver.cc'),
                 os.path.join(TEMPLATE, 'backend', 'common', 'LoopModelValues.cc'), '-o', executable],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(compiled.returncode, 0, compiled.stderr[-4000:])
            result = subprocess.run([executable], capture_output=True, text=True, timeout=60)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = dict((l.split()[0], l.split()[1:]) for l in result.stdout.split('\n') if l)
        self.assertEqual(lines['running'], ['1', '1', 'runtoy'])
        ok, evolved = lines['evolve']
        card = values['mdl_cZe']
        expected = card * (g / g0) ** (2 / (11 - 2 / 3 * 5))
        self.assertEqual(ok, '1')
        self.assertLess(abs(float(evolved) / expected - 1), 1e-14)
        self.assertEqual(lines['evolve0'], ['0', '-1'])
        at_card = complex(*map(float, lines['card']))
        at_evolved = complex(*map(float, lines['evolved']))
        self.assertNotEqual(at_card, 0)
        self.assertLess(abs(at_evolved / at_card - float(evolved) / card), 1e-14)
        hi_re, lo_re, hi_im, lo_im = map(float, lines['quad'])
        self.assertLess(abs(complex(hi_re + lo_re, hi_im + lo_im) - at_evolved), 1e-15 * abs(at_evolved))


class TestBridgeRunning(unittest.TestCase):
    """The Fortran of the virtual's running in a P directory (nlo_virtual.py)"""

    MANIFEST = {'library_process_id': 'PMM_B1_V', 'library_model': 'loop_sm_runningZe',
                'fingerprint': 'f', 'split_order_names': ['QCD', 'QED'], 'filter_prefix': '',
                'flavour_count': 1}

    def test_running_constants_and_gother(self):
        manifest = dict(self.MANIFEST, running=[{'block': 'runtoy', 'scale': 'mdl__runtoy__scale'}])
        source = nlo_virtual.running_source(manifest)
        self.assertIn('      G0(1)=SQRT(4.0D0*PI*ALPHAS(MDL__RUNTOY__SCALE))', source)
        self.assertIn('      FLAVOURS=MAXJETFLAVOR', source)
        self.assertIn('      USE COUPLINGS, ONLY: GOTHER', source)
        self.assertIn('      MG7_NLO_VIRTUAL_EXTRA_SCALE_G=GOTHER', source)
        include = nlo_virtual.bridge_include(manifest, 1)
        self.assertIn("     $ 'runtoy')", include)
        self.assertIn('      PARAMETER (NLO_VIRTUAL_NRUNNING_SCALES=1)', include)
        self.assertIn('nlo_virtual_running.o: nlo_virtual_running.f | couplmod',
                      nlo_virtual.bridge_fragment(manifest))

    def test_without_running(self):
        manifest = dict(self.MANIFEST, running=None)
        source = nlo_virtual.running_source(manifest)
        self.assertNotIn('GOTHER', source)
        self.assertIn('      MG7_NLO_VIRTUAL_EXTRA_SCALE_G=0D0', source)
        self.assertIn('      MG7_NLO_VIRTUAL_EXTRA_SCALE=0D0', source)
        self.assertIn('      PARAMETER (NLO_VIRTUAL_NRUNNING_SCALES=0)', nlo_virtual.bridge_include(manifest, 1))
        self.assertIn('nlo_virtual_running.o: nlo_virtual_running.f\n', nlo_virtual.bridge_fragment(manifest))

    def test_extra_scale(self):
        """The couplings of a virtual that read the extra scale of running.py (SMEFTatNLO_running's
        UV counterterms) take the model's value that UPDATE_AS_PARAM sets for each event"""
        manifest = dict(self.MANIFEST, running=None, extra_scale='mdl_muprime')
        source = nlo_virtual.running_source(manifest)
        function = source.split('FUNCTION MG7_NLO_VIRTUAL_EXTRA_SCALE()')[1]
        self.assertIn("      INCLUDE '../../Source/MODEL/input.inc'", function)
        self.assertIn('      MG7_NLO_VIRTUAL_EXTRA_SCALE=MDL_MUPRIME', function)

    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_sources_compile(self):
        """The running source of a virtual without running compiles, and virtual_madmatrix.f with
        it, against stubs of mc_virtual_madmatrix; and that of a virtual that reads the extra scale"""
        self.compile_sources(dict(self.MANIFEST, running=None))
        self.compile_sources(dict(self.MANIFEST, running=None, extra_scale='mdl_muprime'))

    def compile_sources(self, manifest):
        with tempfile.TemporaryDirectory(prefix='mg7_virtual_running_') as top:
            # a P directory, for the model's input.inc at ../../Source/MODEL
            tmp = os.path.join(top, 'SubProcesses', 'P0_test')
            os.makedirs(tmp)
            os.makedirs(os.path.join(top, 'Source', 'MODEL'))
            with open(os.path.join(top, 'Source', 'MODEL', 'input.inc'), 'w') as stream:
                stream.write('      DOUBLE PRECISION MDL_MUPRIME\n      COMMON/PARAMS_R/MDL_MUPRIME\n')
            with open(os.path.join(tmp, 'nlo_virtual.inc'), 'w') as stream:
                stream.write(nlo_virtual.bridge_include(manifest, 1))
            with open(os.path.join(tmp, 'nlo_virtual_running.f'), 'w') as stream:
                stream.write(nlo_virtual.running_source(manifest))
            with open(os.path.join(tmp, 'coupl.inc'), 'w') as stream:
                stream.write('      DOUBLE PRECISION G, MU_R\n      COMMON/STRONG/G, MU_R\n')
            with open(os.path.join(tmp, 'stub.f90'), 'w') as stream:
                stream.write(STUB)
            shutil.copy(os.path.join(ROOT, 'Template', 'NLO', 'SubProcesses', 'virtual_madmatrix.f'), tmp)
            for source in ('stub.f90', 'nlo_virtual_running.f', 'virtual_madmatrix.f'):
                compiled = subprocess.run(['gfortran', '-c', source], cwd=tmp, capture_output=True,
                                          text=True, timeout=120)
                self.assertEqual(compiled.returncode, 0, source + ': ' + compiled.stderr[-3000:])


# the interface of mc_virtual_madmatrix that virtual_madmatrix.f uses
STUB = '''module mc_virtual_madmatrix
  implicit none
contains
  subroutine mmv_load(a, b, c, d, n, e)
    character(len=*), intent(in) :: a, b, c, d, e
    integer, intent(in) :: n
  end subroutine
  subroutine mmv_set_running(flavours, g0, blocks)
    real(8), intent(in) :: flavours, g0(*)
    character(len=*), intent(in) :: blocks
  end subroutine
  subroutine mmv_evaluate(p, hel, flavour, g, gx, mux, mu_r, prec_asked, ans, prec_found, ret_code)
    real(8), intent(in) :: p(0:3,*), g, gx, mux, mu_r, prec_asked
    integer, intent(in) :: hel, flavour
    real(8), intent(out) :: ans(0:3,0:*), prec_found(0:*)
    integer, intent(out) :: ret_code
  end subroutine
  subroutine mmv_record(p, hel, flavour, g, gx, mux, mu_r, prec_asked)
    real(8), intent(in) :: p(0:3,*), g, gx, mux, mu_r, prec_asked
    integer, intent(in) :: hel, flavour
  end subroutine
  integer function mmv_answer_dimension()
    mmv_answer_dimension = 1
  end function
  integer function mmv_lanes()
    mmv_lanes = 1
  end function
  integer function mmv_nsqso()
    mmv_nsqso = 1
  end function
  integer function mmv_power(i, j)
    integer, intent(in) :: i, j
    mmv_power = 0
  end function
  integer function mmv_code_library()
    mmv_code_library = 0
  end function
  subroutine mmv_option(name, on)
    character(len=*), intent(in) :: name
    logical, intent(in) :: on
  end subroutine
end module
'''


if __name__ == '__main__':
    unittest.main()

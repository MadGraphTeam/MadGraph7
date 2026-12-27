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
"""The functions of the loop models' expressions in the C++ virtual
(backend/common/LoopModel.h, written by madmatrix/loop_couplings.py), in
double and in the double-double of its rescue: Python's conditional
expressions and the elementary functions of cmath, against cmath, and the
refusal at output of a function that LoopModel.h does not have."""

import cmath
import os
import shutil
import subprocess
import tempfile
import unittest

import madgraph.models.import_ufo as import_ufo
from madmatrix import loop_couplings

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir))
TEMPLATE = os.path.join(ROOT, 'madgraph', 'iolibs', 'template_files', 'madmatrix')

# the variables of the expressions: real (R) or complex (Cx<R>)
VARIABLES = {'x': 0.3, 'y': -1.7, 'beta': 1.1, 'MB': 0.0, 'MT': 173.0,
             'z': complex(0.3, 0.4), 'w': complex(-2.5, -0.7)}
EXPRESSIONS = [
    # conditional expressions (loop_MSSM-full, DM_pion): a double-double condition, and branches
    # of different types
    'x if MB else y', 'x if MT else y', 'x if MB == 0 else z', 'z if MT > 100 else y',
    'x if z else y', '(MT if MB else y) * 2',
    # the elementary functions of a real argument (a 2HDM's atan(tan(beta)))
    'cmath.tan(x)', 'cmath.atan(x)', 'cmath.asin(x)', 'cmath.acos(x)', 'cmath.sinh(x)',
    'cmath.cosh(x)', 'cmath.tanh(x)', 'cmath.sinh(y)', 'cmath.tanh(y)', 'cmath.log10(MT)',
    'cmath.atan(cmath.tan(beta))', 'cmath.phase(y)',
    # and of a complex one
    'cmath.sin(z)', 'cmath.cos(z)', 'cmath.tan(z)', 'cmath.asin(z)', 'cmath.acos(z)',
    'cmath.atan(z)', 'cmath.sinh(z)', 'cmath.cosh(z)', 'cmath.tanh(z)', 'cmath.log10(z)',
    'cmath.asin(w)', 'cmath.acos(w)', 'cmath.atan(w)', 'cmath.phase(w)',
    # the square root of a negative real, imaginary as MadLoop's sqrt(dcmplx(x)) (loop_MSSM's
    # gluino-stop-top counterterms), and of a complex
    'cmath.sqrt(y)', 'cmath.sqrt(y) * MT', 'cmath.sqrt(z)', 'cmath.sqrt(w)', 'cmath.sqrt(MB)',
    # complexconjugate and arg of a real or a complex (conjg(DCMPLX(x)), arg(DCMPLX(x)))
    'complexconjugate(MT)', 'complexconjugate(MT) / MT', 'complexconjugate(z)', 'arg(y)', 'arg(z)',
    # a complex compared with a real (Fortran's .EQ. and .NE.)
    'x if z == 0 else y', 'x if z != 0 else y', 'x if 0 == w else y', 'x if 0 != w else y',
    # a fractional power of a vanishing mass (exp(y log 0) is NaN in double-double)
    'MB**1.5', 'MB**0.25', 'MB**0.5', 'MT**1.5',
]

# outside the real domain of the function, as MadLoop's Fortran gives them (gfortran, double and
# quadruple precision): NaN for a real argument, where cmath gives a complex value; only
# cmath.sqrt takes the complex root (sqrt(dcmplx(x))), as the expressions above check
OUTSIDE_THE_DOMAIN = ['y**0.5', 'y**1.5', 'y**0.25', 'cmath.log(y)', 'cmath.log10(y)',
                      'cmath.asin(beta)', 'cmath.acos(beta)']

# identities of the double-double functions, whose residuals are those of its precision
IDENTITIES = '''
  const dd a( 0.3 ), b( -1.7 ), small( 1e-3 ), big( 3.2 );
  check( "asin(sin a) - a", asin( sin( a ) ) - a );
  check( "acos(cos a) - a", acos( cos( a ) ) - a );
  check( "atan(tan a) - a", atan( tan( a ) ) - a );
  check( "atan(tan b) - b - pi", atan( tan( b ) ) - b - pi<dd>() );
  check( "cosh^2 - sinh^2 - 1 (small)", cosh( small ) * cosh( small ) - sinh( small ) * sinh( small ) - dd( 1. ) );
  check( "cosh^2 - sinh^2 - 1 (big)", ( cosh( big ) * cosh( big ) - sinh( big ) * sinh( big ) - dd( 1. ) ) / ( cosh( big ) * cosh( big ) ) );
  check( "sinh(small) series", ( sinh( small ) - ( exp( small ) - exp( -small ) ) / dd( 2. ) ) / sinh( small ) * dd( 1e-3 ) );
  check( "tanh - sinh/cosh", tanh( b ) - sinh( b ) / cosh( b ) );
  check( "cbrt(b)^3 - b", cbrt( b ) * cbrt( b ) * cbrt( b ) - b );
  check( "log10(1000) - 3", log10( dd( 1000. ) ) - dd( 3. ) );
  check( "tan(a) cot(a) - 1", tan( a ) * cot( a ) - dd( 1. ) );
'''

# in the namespace of LoopModel.h, as LoopCouplings.h
DRIVER = '''#include "LoopModel.h"
#include <cstdio>
namespace madmatrix
{
namespace loop
{
namespace model
{

void print( const Cx<double>& v ) { std::printf( "%%.17g %%.17g\\n", v.re, v.im ); }
void print( const Cx<dd>& v ) { std::printf( "%%.17g %%.17g\\n", v.re.hi() + v.re.lo(), v.im.hi() + v.im.lo() ); }
int failures = 0;
void check( const char* name, const dd& residual )
{
  if( !( std::fabs( residual.hi() ) < 1e-29 ) )
  {
    std::printf( "IDENTITY %%s %%.3g\\n", name, residual.hi() );
    failures++;
  }
}

template<class R>
void evaluate()
{
%(variables)s
%(expressions)s
}

int run()
{
  evaluate<double>();
  evaluate<dd>();
%(identities)s
  return failures;
}
}
}
}

int main() { return madmatrix::loop::model::run(); }
'''


def declaration(name, value):
    if isinstance(value, complex):
        return '  [[maybe_unused]] const Cx<R> %s( R( %r ), R( %r ) );' % (name, value.real, value.imag)
    return '  [[maybe_unused]] const R %s = R( %r );' % (name, value)


@unittest.skipUnless(shutil.which('g++'), 'requires a C++ compiler')
class TestLoopModelFunctions(unittest.TestCase):

    def test_expressions_in_double_and_double_double(self):
        """Each expression, written as LoopCouplings.h writes it, gives cmath's value in double
        and in double-double, and the double-double functions keep its precision"""
        lines = ['  print( toComplex( %s ) );' % loop_couplings.cpp(e) for e in EXPRESSIONS]
        source = DRIVER % {
            'variables': '\n'.join(declaration(n, v) for n, v in VARIABLES.items()),
            'expressions': '\n'.join(lines),
            'identities': IDENTITIES}
        with tempfile.TemporaryDirectory(prefix='mg7_loop_model_') as tmp:
            with open(os.path.join(tmp, 'driver.cc'), 'w') as stream:
                stream.write(source)
            executable = os.path.join(tmp, 'driver')
            compiled = subprocess.run(
                ['g++', '-std=c++20', '-O1', '-ffp-contract=off',
                 '-DMADMATRIX_LOOP_MODEL_DOUBLEDOUBLE', '-I', TEMPLATE,
                 '-I', os.path.join(TEMPLATE, 'backend', 'common'),
                 os.path.join(tmp, 'driver.cc'), '-o', executable],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(compiled.returncode, 0, compiled.stderr[-4000:])
            result = subprocess.run([executable], capture_output=True, text=True, timeout=60)
        output = result.stdout.split('\n')
        self.assertEqual([l for l in output if l.startswith('IDENTITY')], [])
        self.assertEqual(result.returncode, 0, result.stdout)
        values = [complex(*map(float, l.split())) for l in output if l and not l.startswith('IDENTITY')]
        self.assertEqual(len(values), 2 * len(EXPRESSIONS))
        namespace = dict(VARIABLES, cmath=cmath, complexconjugate=lambda v: complex(v).conjugate(),
                         arg=lambda v: cmath.phase(complex(v)))
        for precision, start in (('double', 0), ('double-double', len(EXPRESSIONS))):
            for expression, value in zip(EXPRESSIONS, values[start:]):
                expected = complex(eval(expression, namespace))
                with self.subTest(expression=expression, precision=precision):
                    self.assertLess(abs(value - expected), 1e-14 * max(1., abs(expected)),
                                    '%s != %s' % (value, expected))

    def test_outside_the_real_domain_as_madloop(self):
        """A real argument outside the real domain of a function gives NaN, as in MadLoop's Fortran
        (double and quadruple precision), in double and double-double"""
        lines = ['  print( toComplex( %s ) );' % loop_couplings.cpp(e) for e in OUTSIDE_THE_DOMAIN]
        source = DRIVER % {
            'variables': '\n'.join(declaration(n, v) for n, v in VARIABLES.items()),
            'expressions': '\n'.join(lines), 'identities': ''}
        with tempfile.TemporaryDirectory(prefix='mg7_loop_model_') as tmp:
            with open(os.path.join(tmp, 'driver.cc'), 'w') as stream:
                stream.write(source)
            executable = os.path.join(tmp, 'driver')
            compiled = subprocess.run(
                ['g++', '-std=c++20', '-O1', '-ffp-contract=off',
                 '-DMADMATRIX_LOOP_MODEL_DOUBLEDOUBLE', '-I', TEMPLATE,
                 '-I', os.path.join(TEMPLATE, 'backend', 'common'),
                 os.path.join(tmp, 'driver.cc'), '-o', executable],
                capture_output=True, text=True, timeout=300)
            self.assertEqual(compiled.returncode, 0, compiled.stderr[-4000:])
            result = subprocess.run([executable], capture_output=True, text=True, timeout=60)
        values = [l.split() for l in result.stdout.split('\n') if l]
        self.assertEqual(len(values), 2 * len(OUTSIDE_THE_DOMAIN))
        for index, value in enumerate(values):
            with self.subTest(expression=OUTSIDE_THE_DOMAIN[index % len(OUTSIDE_THE_DOMAIN)],
                              precision='double' if index < len(OUTSIDE_THE_DOMAIN) else 'double-double'):
                self.assertTrue(any(v.lower() in ('nan', '-nan') for v in value), value)

    def test_unsupported_function_is_refused(self):
        """An expression of the virtual that calls a function of no LoopModel.h is refused when the
        output writes it (the output then points to --me_exporter=fortran), not when it compiles"""
        model = import_ufo.import_model('loop_sm', prefix=True)
        coupling = next(c for cs in model['couplings'].values() for c in cs)
        old = coupling.expr
        try:
            coupling.expr = 'sign(MT, %s)' % old
            with self.assertRaisesRegex(loop_couplings.LoopCouplingsError, 'sign'):
                loop_couplings.write_loop_couplings(model, 'test', [coupling.name], [])
        finally:
            coupling.expr = old
        loop_couplings.write_loop_couplings(model, 'test', [coupling.name], [])


if __name__ == '__main__':
    unittest.main()

"""Forward-mode derivatives of a madmatrix output (output --derivatives=True, make DUAL=1).

See dev/notes/madmatrix_dual_numbers.md.
"""
from fractions import Fraction
from pathlib import Path
from unittest import mock
import cmath
import json
import math
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import unittest

import madgraph.iolibs.export_cpp as export_cpp
import madmatrix.output as output

TEMPLATES = Path(__file__).resolve().parents[3] / 'madgraph/iolibs/template_files/madmatrix'


def cpu_backends():
    """(name, include directory, compiler flags) of the backends this machine runs"""
    backends = [('scalar', 'cpu', ['-DMADMATRIX_NOARMNEON'])]
    machine = platform.machine().lower()
    if machine in ('x86_64', 'amd64'):
        info = Path('/proc/cpuinfo')
        features = info.read_text() if info.exists() else ''
        backends = [('scalar', 'cpu', ['-march=x86-64'])]
        for feature, name, flags in (
                ('sse4_2', 'simd_128', ['-march=nehalem']),
                ('avx2', 'simd_256', ['-march=haswell']),
                ('avx512f', 'simd_512', ['-march=skylake-avx512', '-mprefer-vector-width=512',
                                         '-DMADMATRIX_PVW512'])):
            if feature in features:
                backends.append((name, 'simd', flags))
    elif machine in ('arm64', 'aarch64'):
        backends.append(('simd_128', 'simd', ['-march=armv8-a+simd']))
    return backends


PRECISIONS = [('d', ['MADMATRIX_FPTYPE_DOUBLE', 'MADMATRIX_FPTYPE2_DOUBLE'], 1e-13),
              ('m', ['MADMATRIX_FPTYPE_DOUBLE', 'MADMATRIX_FPTYPE2_FLOAT'], 1e-13),
              ('f', ['MADMATRIX_FPTYPE_FLOAT', 'MADMATRIX_FPTYPE2_FLOAT'], 3e-5),
              ('v', ['MADMATRIX_FPTYPE_FLOAT', 'MADMATRIX_FPTYPE2_FLOAT',
                     'MADMATRIX_FPTYPE_MOMENTA_DOUBLE'], 3e-5)]


class Rational(object):
    """A complex number with exact components: the reference of the complex arithmetic"""

    def __init__(self, re, im=0):
        self.re, self.im = Fraction(re), Fraction(im)

    def __add__(self, other):
        return Rational(self.re + other.re, self.im + other.im)

    def __sub__(self, other):
        return Rational(self.re - other.re, self.im - other.im)

    def __mul__(self, other):
        return Rational(self.re * other.re - self.im * other.im,
                        self.re * other.im + self.im * other.re)

    def __truediv__(self, other):
        norm = other.re**2 + other.im**2
        return self * Rational(other.re / norm, -other.im / norm)


@unittest.skipUnless(shutil.which('g++'), 'requires a C++ compiler')
class TestDualArithmetic(unittest.TestCase):
    """The operators and functions of the dual numbers, on the types of the backends"""

    # name, C++ (T: the function under test takes a Dual), analytic continuation, arguments
    functions = [
        ('sqrt', 'sqrt( x )', cmath.sqrt, (0.3, 7.)),
        ('exp', 'exp( x )', cmath.exp, (-1.2, 0.7)),
        ('log', 'log( x )', cmath.log, (0.3, 7.)),
        ('sin', 'sin( x )', cmath.sin, (-1.2, 0.7)),
        ('cos', 'cos( x )', cmath.cos, (-1.2, 0.7)),
        ('tan', 'tan( x )', cmath.tan, (-1.2, 0.7)),
        ('asin', 'asin( x )', cmath.asin, (-0.4, 0.7)),
        ('acos', 'acos( x )', cmath.acos, (-0.4, 0.7)),
        ('atan', 'atan( x )', cmath.atan, (-0.4, 2.7)),
        ('sinh', 'sinh( x )', cmath.sinh, (-1.2, 0.7)),
        ('cosh', 'cosh( x )', cmath.cosh, (-1.2, 0.7)),
        ('tanh', 'tanh( x )', cmath.tanh, (-1.2, 0.7)),
        ('abs', 'std::abs( x )', lambda z: z if z.real > 0 else -z, (-1.2, 0.7)),
        ('pow3', 'pow( x, 3 )', lambda z: z**3, (-1.2, 0.7)),
        ('pow-1.5', 'pow( x, -1.5 )', lambda z: cmath.exp(-1.5 * cmath.log(z)), (0.3, 7.)),
        ('powx', 'pow( x, x )', lambda z: cmath.exp(z * cmath.log(z)), (0.3, 1.7)),
        ('2pow', 'pow( 2., x )', lambda z: cmath.exp(z * math.log(2)), (-1.2, 0.7)),
        ('rational', '( 2 * x - 1 ) / ( 3. - x * x ) + x / 7 - 5 / x',
         lambda z: (2 * z - 1) / (3. - z * z) + z / 7 - 5 / z, (0.3, 0.7)),
    ]

    def compile(self, directory, name, text, backend, include, flags, defines, run=True):
        source = Path(directory) / (name + '.cc')
        source.write_text(text)
        program = Path(directory) / '_'.join([name, backend])
        result = subprocess.run(
            ['g++', '-std=c++20', '-O2', '-ffast-math', '-DMADMATRIX_DUAL', *flags,
             *['-D' + define for define in defines], '-I' + str(TEMPLATES / 'backend' / include),
             '-I' + str(TEMPLATES / 'backend/common'), '-I' + str(TEMPLATES),
             str(source), '-o', str(program)], capture_output=True, text=True, timeout=120)
        self.assertEqual(result.returncode, 0, result.stderr)
        return program

    def test_functions_against_complex_step(self):
        lines = '\n'.join('    { const D y = D( %s ); std::cout << y.val() << " " << y.tan() << "\\n"; }'
                          % code for _, code, _, _ in self.functions)
        text = '''#include "Arithmetics/MadMatrixDual.h"
#include <iomanip>
using namespace madmatrix;
int main() {
  typedef Dual<double> D;
  double v, t;
  std::cout << std::setprecision( 17 );
  while( std::cin >> v >> t ) {
    const D x( v, t );
%s
  }
  // A constant has no derivative, also where the slope is infinite; a number that varies does
  volatile double input = 0;
  const double zero = input;
  std::cout << sqrt( D( zero ) ).tan() << " " << pow( D( zero ), 0.5 ).tan() << " "
            << sqrt( D( zero, 1. ) ).tan() << "\\n";
}
''' % lines
        rng = random.Random(5)
        fractions = [rng.random() for _ in range(10)]
        with tempfile.TemporaryDirectory() as directory:
            program = self.compile(directory, 'functions', text, 'scalar', 'cpu', [], [])
            cases = [(index, low + fraction * (high - low), 1. + fraction)
                     for index, (_, _, _, (low, high)) in enumerate(self.functions) for fraction in fractions]
            result = subprocess.run([str(program)], input=''.join('%r %r\n' % case[1:] for case in cases),
                                    capture_output=True, text=True, check=True).stdout.splitlines()
            # every line of input is given to every function: keep the one it is meant for
            for number, (index, x, slope) in enumerate(cases):
                name, _, reference, _ = self.functions[index]
                value, derivative = map(float, result[number * len(self.functions) + index].split())
                # f'(x) = Im f(x + ih) / h, exact to rounding: no difference is taken
                expected = reference(complex(x, 1e-100)).imag / 1e-100 * slope
                self.assertAlmostEqual(value, reference(complex(x)).real, delta=1e-13 * max(1, abs(value)), msg=name)
                self.assertAlmostEqual(derivative, expected, delta=1e-13 * max(1, abs(expected)), msg=name)
            constant, constant_pow, varying = [float(x) for x in result[-1].split()]
            self.assertEqual((constant, constant_pow), (0., 0.))
            self.assertFalse(math.isfinite(varying))

    def test_vectors_written_lane_by_lane(self):
        """A vector built one lane at a time and then used whole, and a buffer of numbers written
        as a vector: gcc may drop the first writes when it takes the two for different objects"""
        text = '''#include "MadMatrixConfig.h"
#include "MadMatrixVectors.h"
#include <iostream>
using namespace madmatrix;
inline fptype_sv mask( const int* id ) {
  fptype_sv keep{};
  for( int k = 0; k < neppV; ++k ) keep[k] = id[k] != -1 ? 1 : 0;
  return keep;
}
inline cxtype_sv select( const int* id, const cxtype_sv& x ) {
  fptype_sv re{}, im{};
  for( int k = 0; k < neppV; ++k ) {
    if( id[k] == -1 ) continue;
    re[k] = cxreal( x )[k];
    im[k] = cximag( x )[k];
  }
  return cxmake( re, im );
}
__attribute__(( noinline )) void run_mask( fptype_sv& out, const int* id, const fptype_sv& x ) {
  const fptype_sv keep = mask( id );
  out = keep * x;
}
__attribute__(( noinline )) void run_select( fptype_sv* out, const int* id, const cxtype_sv& x ) {
  const cxtype_sv y = select( id, x );
  out[0] = cxreal( y );
  out[1] = cximag( y );
}
__attribute__(( noinline )) fptype run_buffer( fptype* buffer, const fptype_sv& x ) {
  for( int k = 0; k < neppV; ++k ) buffer[k] = fptype( 7, 7 );
  reinterpret_cast<fptype_sv&>( buffer[0] ) = x;
  fptype sum = 0;
  for( int k = 0; k < neppV; ++k ) sum += buffer[k];
  return sum;
}
int main() {
  fptype_sv x, out[3];
  alignas( 128 ) fptype buffer[neppV];
  int id[neppV];
  for( int k = 0; k < neppV; ++k ) { x[k] = fptype( k + 1, 10 * k + 10 ); id[k] = k ? k : -1; }
  run_mask( out[0], id, x );
  run_select( out + 1, id, cxmake( x, x ) );
  int wrong = 0;
  for( const fptype_sv& y: out )
    for( int k = 0; k < neppV; ++k )
      wrong += (double)y[k].val() != ( k ? k + 1 : 0 ) || (double)y[k].tan() != ( k ? 10 * k + 10 : 0 );
  const fptype sum = run_buffer( buffer, x );
  wrong += (double)sum.val() != neppV * ( neppV + 1 ) / 2 || (double)sum.tan() != 5 * neppV * ( neppV + 1 );
  std::cout << neppV << " " << wrong << "\\n";
}
'''
        with tempfile.TemporaryDirectory() as directory:
            for backend, include, flags in cpu_backends():
                if include != 'simd':
                    continue
                for precision, defines, _ in PRECISIONS:
                    with self.subTest(backend=backend, precision=precision):
                        program = self.compile(directory, 'lanes_' + precision, text,
                                               backend, include, flags, defines)
                        lanes, wrong = subprocess.run([str(program)], capture_output=True, text=True,
                                                      check=True).stdout.split()
                        self.assertGreater(int(lanes), 1)
                        self.assertEqual(wrong, '0')

    def test_complex_arithmetic_of_the_backends(self):
        """A propagator-like expression mixing every type the generated code mixes, against exact
        rational arithmetic, each SIMD lane with its own numbers. A second expression has the value
        zero and a derivative, by a coupling and by numbers of the event that are zero."""
        text = '''#include "MadMatrixConfig.h"
#ifdef MADMATRIX_HAS_VECTORS_H
#include "MadMatrixVectors.h"
#else
#include "MadMatrixCxtypes.h"
#endif
#include <iomanip>
#include <iostream>
using namespace madmatrix;
int main() {
  double mass[2], width[2], coupling[4], in[6][16];
  for( double* x: { mass, width } ) std::cin >> x[0] >> x[1];
  for( double& x: coupling ) std::cin >> x;
  for( auto& row: in ) for( double& x: row ) std::cin >> x;
  const fptype M( mass[0], mass[1] ), W( width[0], width[1] );
  cxsmpl<fptype> G;
  G = Dual<double>( coupling[0], coupling[1] ); // a real coupling, computed in double precision
  G += cxsmpl<fptype>( 0., fptype( coupling[2], coupling[3] ) );
  const cxsmpl<fptype> I( 0., 1. ), noG( fptype( 0., coupling[1] ), 0. );
#ifdef MADMATRIX_SIMD
  constexpr int lanes = neppV;
  fptype_sv a, b, c, d, p, q, z;
  const auto fill = [&]( fptype_sv& x, const double* v, double one = 1 ) { for( int k = 0; k < lanes; ++k ) x[k] = fptype( one * v[k], v[k] / 3 ); };
#else
  constexpr int lanes = 1;
  fptype a, b, c, d, p, q, z;
  const auto fill = [&]( fptype& x, const double* v, double one = 1 ) { x = fptype( one * v[0], v[0] / 3 ); };
#endif
  fill( a, in[0] ); fill( b, in[1] ); fill( c, in[2] ); fill( d, in[3] ); fill( p, in[4] ); fill( q, in[5] );
  volatile double none = 0; // read at run time, as a card is: clang folds a slope at a literal 0 to 0
  fill( z, in[0], none );
  const cxtype_sv f = cxmake( a, b ), g = cxmake( c, d );
  const cxtype_sv denominator = G / ( p * p - q * q - M * ( M - I * W ) );
  const cxtype_sv result = denominator * ( f * g - 2. * cxconj( g ) * p ) + f / g - I * q * f;
  const fptype_sv modulus = cxreal( result ) * cxreal( result ) + cximag( result ) * cximag( result );
  const cxtype_sv zero = noG * f * g + cxmake( z, z ) / g - z * f + z * z;
  const fptype_sv root = fpsqrt( z ), noroot = fpsqrt( a * 0. - a * 0. );
  std::cout << std::setprecision( 17 );
  for( int k = 0; k < lanes; ++k ) {
#ifdef MADMATRIX_SIMD
    const auto r = cxreal( result )[k], i = cximag( result )[k], m = modulus[k];
    const auto zr = cxreal( zero )[k], zi = cximag( zero )[k], s = root[k], s0 = noroot[k];
#else
    const auto r = cxreal( result ), i = cximag( result ), m = modulus;
    const auto zr = cxreal( zero ), zi = cximag( zero ), s = root, s0 = noroot;
#endif
    for( const auto& x: { r, i, m, zr, zi, s, s0 } ) std::cout << (double)x.val() << " " << (double)x.tan() << " ";
    std::cout << "\\n";
  }
}
'''

        def reference(eps, mass, width, coupling, row):
            number = lambda pair: Rational(Fraction(pair[0]) + eps * Fraction(pair[1]))
            i, two = Rational(0, 1), Rational(2)
            mass, width, slope_of_zero = number(mass), number(width), Fraction(coupling[1])
            coupling = number(coupling[:2]) + i * number(coupling[2:])
            a, b, c, d, p, q = [Rational(Fraction(x) * (1 + eps / 3)) for x in row]
            f, g = a + i * b, c + i * d
            result = coupling / (p * p - q * q - mass * (mass - i * width)) * (f * g - two * (c - i * d) * p) \
                + f / g - i * q * f
            z = Rational(eps * Fraction(row[0]) / 3)
            zero = Rational(eps * slope_of_zero) * f * g + (z + i * z) / g - z * f + z * z
            return result.re, result.im, result.re**2 + result.im**2, zero.re, zero.im

        rng = random.Random(11)
        # exactly representable in single precision: the reference takes the same inputs
        draw = lambda n, scale: [rng.randint(-1024, 1024) / 1024. * scale + 0.25 * scale for _ in range(n)]
        mass, width, coupling = [91., 1.5], [2.5, 0.25], draw(4, 2.)
        rows = [draw(16, 1.) for _ in range(4)] + [draw(16, 256.) for _ in range(2)]
        inputs = ' '.join(repr(x) for part in [mass, width, coupling] + rows for x in part)
        step = Fraction(1, 10**20)
        with tempfile.TemporaryDirectory() as directory:
            for backend, include, flags in cpu_backends():
                for precision, defines, tolerance in PRECISIONS:
                    with self.subTest(backend=backend, precision=precision):
                        program = self.compile(directory, 'arithmetic_' + precision, text,
                                               backend, include, flags, defines)
                        lines = subprocess.run([str(program)], input=inputs, capture_output=True,
                                               text=True, check=True).stdout.splitlines()
                        if include == 'simd':
                            self.assertGreaterEqual(len(lines), 2)
                        for lane, line in enumerate(lines):
                            observed = [float(x) for x in line.split()]
                            row = [values[lane] for values in rows]
                            args = (mass, width, coupling, row)
                            value = reference(0, *args)
                            above, below = reference(step, *args), reference(-step, *args)
                            size = max(1., *[abs(float(x)) for x in value])
                            for k in range(5):
                                slope = float((above[k] - below[k]) / (2 * step))
                                self.assertLess(abs(observed[2 * k] - float(value[k])), tolerance * size, (lane, k))
                                self.assertLess(abs(observed[2 * k + 1] - slope),
                                                tolerance * max(size, abs(slope)), (lane, k))
                            self.assertEqual(observed[6:10:2], [0., 0.])
                            # the slope of a square root is infinite at 0, but a constant has none
                            self.assertEqual(observed[10::2], [0., 0.])
                            self.assertFalse(math.isfinite(observed[11]))
                            self.assertEqual(observed[13], 0.)


@unittest.skipUnless(shutil.which('make'), 'requires make')
class TestDualBuildOptions(unittest.TestCase):
    """What madmatrix.mk does of DUAL"""

    def make(self, settings, headers=True):
        exporter = object.__new__(output.ProcessExporterMadMatrix)
        with mock.patch.object(export_cpp.ProcessExporterCPP, 'get_makefile_replace_dict',
                               return_value={'model': 'test'}), \
             mock.patch.object(exporter.oneprocessclass, 'blas_available_flags', return_value=''):
            replace = exporter.get_makefile_replace_dict(None)
        with tempfile.TemporaryDirectory() as directory:
            process = Path(directory) / 'SubProcesses/P1_test'
            process.mkdir(parents=True)
            if headers:
                arithmetics = Path(directory) / 'src/Arithmetics'
                arithmetics.mkdir(parents=True)
                (arithmetics / 'MadMatrixDual.h').write_text('')
            (process / 'makefile').write_text(
                (TEMPLATES / 'madmatrix.mk').read_text() % replace
                + '\n.PHONY: probe\nprobe:\n\t@echo "PROBE|$(TAG)|$(CXXFLAGS)|$(BUILDDIR)"\n')
            return subprocess.run(
                ['make', '--no-print-directory', '-s', 'USEBUILDDIR=1', 'CXX=true', 'probe'] + settings,
                cwd=process, capture_output=True, text=True, timeout=30)

    def test_library_of_its_own(self):
        probe = {}
        for setting in ('', 'DUAL=0', 'DUAL=1'):
            result = self.make(['BACKEND=scalar', 'FPTYPE=d'] + ([setting] if setting else []))
            self.assertEqual(result.returncode, 0, result.stderr)
            probe[setting] = [line for line in result.stdout.splitlines() if line.startswith('PROBE')][0].split('|')
        self.assertEqual(probe[''], probe['DUAL=0'])
        self.assertNotIn('dual', probe[''][1])
        self.assertNotIn('MADMATRIX_DUAL', probe[''][2])
        self.assertIn('_dual', probe['DUAL=1'][1])
        self.assertIn('-DMADMATRIX_DUAL', probe['DUAL=1'][2])

    def test_refusals(self):
        for settings, headers, message in (
                (['BACKEND=scalar', 'DUAL=2'], True, "Invalid DUAL='2'"),
                (['BACKEND=cuda', 'DUAL=1'], True, 'CPU backends only'),
                (['BACKEND=scalar', 'FPTYPE=dd', 'DUAL=1'], True, 'not supported with FPTYPE=dd'),
                (['BACKEND=scalar', 'FPTYPE=d', 'DENSITY=1', 'DUAL=1'], True, 'not supported with DENSITY=1'),
                (['BACKEND=scalar', 'FPTYPE=d', 'DUAL=1'], False, '--derivatives=True')):
            with self.subTest(settings=settings):
                result = self.make(settings, headers)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stderr)


# Run in a program of its own: ctypes never unloads a library
EVALUATE = r'''
import ctypes, glob, json, math, random, sys
from ctypes import POINTER, byref, c_double, c_int, c_size_t, c_void_p
directory, backend = sys.argv[1:]


class Library(object):
    def __init__(self, tag):
        path, = glob.glob(directory + '/lib/libmadmatrix_*_P1_*_%s.so' % tag)
        self.lib = ctypes.CDLL(path)
        self.handle = c_void_p()
        assert self.lib.umami_initialize(byref(self.handle), (directory + '/Cards/param_card.dat').encode()) == 0
        self.nhel, self.norders = self.meta(3), self.meta(9)

    def meta(self, key):
        value = c_int()
        assert self.lib.umami_get_meta(key, byref(value)) == 0
        return value.value

    def get(self, name):
        real, imag = c_double(), c_double()
        assert self.lib.umami_get_parameter(self.handle, name.encode(), byref(real), byref(imag)) == 0, name
        return real.value

    def set(self, name, value):
        assert self.lib.umami_set_parameter(self.handle, name.encode(), c_double(value), c_double(0)) == 0, name

    def seed(self, name, derivative):
        return self.lib.umami_set_parameter_derivative(self.handle, name.encode(), c_double(derivative))

    def __call__(self, points, helicity=None, derivative=False, status=False, flavors=None, orders_out=True):
        n = len(points)
        momenta = (c_double * (16 * n))(*[points[e][p][k] for k in range(4) for p in range(4) for e in range(n)])
        keys, inputs = [0, 1], [momenta, (c_double * n)(*[0.118] * n)]
        if helicity is not None:
            keys.append(6)
            inputs.append((c_int * n)(*[helicity] * n))
        if flavors is not None:
            keys.append(2)
            inputs.append((c_int * n)(*flavors))
        me, orders = (c_double * n)(), (c_double * (n * self.norders))()
        dme, dorders = (c_double * n)(), (c_double * (n * self.norders))()
        pointers = lambda arrays: (c_void_p * len(arrays))(*[ctypes.cast(a, c_void_p).value for a in arrays])
        # UMAMI_OUT_MATRIX_ELEMENT, UMAMI_OUT_SQUARED_ORDERS and their derivatives
        outputs = [(0, me)] + ([(14, orders)] if orders_out else []) + ([(26, dme), (27, dorders)] if derivative else [])
        code = self.lib.umami_matrix_element(
            self.handle, c_size_t(n), c_size_t(n), c_size_t(0), c_size_t(len(keys)), (c_int * len(keys))(*keys), pointers(inputs),
            c_size_t(len(outputs)), (c_int * len(outputs))(*[key for key, _ in outputs]), pointers([array for _, array in outputs]))
        if status:
            return code
        assert code == 0, code
        return list(me) + list(orders), list(dme) + list(dorders)


def points(mass, n):
    rng, result = random.Random(3), []
    for _ in range(n):
        energy = 250. * (1 + rng.random())
        momentum = math.sqrt(energy**2 - mass**2)
        z, phi = rng.uniform(-0.9, 0.9), rng.uniform(0, 6.28)
        r = math.sqrt(1 - z * z)
        k = [momentum * r * math.cos(phi), momentum * r * math.sin(phi), momentum * z]
        result.append([[energy, 0, 0, energy], [energy, 0, 0, -energy], [energy] + k, [energy] + [-x for x in k]])
    return result


dual, plain = Library(backend + '_d_dual'), Library(backend + '_d')
momenta = points(plain.get('mdl_MT'), 5)
report = {'norders': plain.norders, 'npoints': len(momenta), 'nhel': plain.nhel, 'cases': {}}

inputs = dict((name, dual.get(name)) for name in ('aEWM1', 'mdl_Gf', 'mdl_MZ', 'mdl_MT', 'mdl_WZ', 'mdl_WW'))
directions = dict((name, {name: value}) for name, value in inputs.items())
directions['combined'] = dict((name, value * factor) for (name, value), factor
                              in zip(sorted(inputs.items()), (0.3, -0.7, 1.1, 0.4, -0.9, 0.6)))
# M_W and sin(theta_W) follow from alpha, G_F and M_Z: this direction only scales e^2 and G_F
directions['scaling'] = {'mdl_Gf': inputs['mdl_Gf'], 'aEWM1': -inputs['aEWM1']}


def difference(direction, function, step=4e-3):
    """8th-order central difference"""
    total = None
    for k, weight in ((1, 4 / 5.), (2, -1 / 5.), (3, 4 / 105.), (4, -1 / 280.)):
        for sign in (1, -1):
            for name, slope in direction.items():
                plain.set(name, inputs[name] + sign * k * step * slope)
            term = [sign * weight * x / step for x in function()]
            total = term if total is None else [a + b for a, b in zip(total, term)]
    for name in direction:
        plain.set(name, inputs[name])
    return total


for name, direction in sorted(directions.items()):
    for parameter in inputs:
        assert dual.seed(parameter, direction.get(parameter, 0.)) == 0
    value, derivative = dual(momenta, derivative=True)
    helicities = [dual(momenta, h, derivative=True) for h in range(plain.nhel)]
    report['cases'][name] = {
        'value': value, 'derivative': derivative, 'plain': plain(momenta)[0],
        'difference': None if name == 'scaling' else difference(direction, lambda: plain(momenta)[0]),
        'helicity': [h[1][:len(momenta)] for h in helicities],
        'helicity_difference': None if name != 'combined' else
            [difference(direction, lambda: plain(momenta, h)[0][:len(momenta)]) for h in range(plain.nhel)]}

# a flavour that does not exist is refused where the derivatives by squared order are asked for,
# whether or not the squared orders are
report['flavors'] = [dual(momenta[:3], derivative=True, status=True, flavors=flavors, orders_out=orders_out)
                     for flavors in ([0, 0, 0], [0, 999, 0]) for orders_out in (True, False)]
report['unknown'] = [dual.seed(name, 1.) for name in ('no_such_parameter', 'mdl_MW', 'aS')]
# An external mass that is zero has no derivative: the wavefunctions of a massless particle are others
dual.set('mdl_MT', 0.)
dual.seed('mdl_MT', 1.)
report['massless'] = dual(points(0., 2), derivative=True, status=True)
dual.seed('mdl_MT', 0.)
report['massless_constant'] = dual(points(0., 2), derivative=True, status=True)
print('REPORT' + json.dumps(report))
'''


@unittest.skipUnless(shutil.which('g++') and shutil.which('make'), 'requires a C++ compiler')
class TestDualOutput(unittest.TestCase):
    """b b~ > t t~ with its interference of split orders, generated, built and evaluated"""

    @classmethod
    def setUpClass(cls):
        from madgraph.interface.master_interface import MasterCmd
        cls.temporary = tempfile.TemporaryDirectory()
        cls.root = Path(cls.temporary.name)
        try:
            interface = MasterCmd()
            for command in ('set automatic_html_opening False --no_save',
                            'import model sm-no_b_mass',
                            'generate b b~ > t t~ QCD^2<=4 QED^2<=4',
                            'output standalone %s' % (cls.root / 'plain'),
                            'output standalone %s --derivatives=True' % (cls.root / 'dual')):
                interface.exec_cmd(command, errorhandling=False, printcmd=False,
                                   precmd=True, postcmd=True)
        except BaseException:
            cls.temporary.cleanup()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.temporary.cleanup()

    def test_default_output_has_no_trace(self):
        """Without the option the generated code does not know about derivatives"""
        plain, dual = self.root / 'plain', self.root / 'dual'
        for name in ('MadMatrixDual.h', 'MadMatrixDualSIMD.h'):
            self.assertFalse((plain / 'src/Arithmetics' / name).exists())
            self.assertTrue((dual / 'src/Arithmetics' / name).exists())
        process, = (plain / 'SubProcesses').glob('P1_*')
        generated = sorted((plain / 'src').glob('*.h')) + sorted((plain / 'src').glob('*.cc')) \
            + sorted(process.glob('*.h')) + sorted(process.glob('*.cc')) + sorted(process.glob('*.inc'))
        self.assertIn('Parameters.cc', [path.name for path in generated])
        differ = []
        for path in generated:
            text = path.read_text()
            self.assertNotIn('erivativeByName', text, path)
            self.assertNotIn('fpmodel', text, path)
            if text != (dual / path.relative_to(plain)).read_text():
                differ.append(path.name)
        # and with it only the code of the model parameters changes, not the diagrams
        self.assertIn('Parameters.h', differ)
        self.assertNotIn('EvaluateDiagrams.inc', differ)

    def test_derivatives(self):
        process, = (self.root / 'dual/SubProcesses').glob('P1_*')
        backend = [name for name, _, _ in cpu_backends()][-1]
        for dual in ('0', '1'):
            built = subprocess.run(['make', 'lib', '-j4', 'BACKEND=' + backend, 'FPTYPE=d', 'DUAL=' + dual],
                                   cwd=process, capture_output=True, text=True, timeout=600)
            self.assertEqual(built.returncode, 0, built.stdout[-2000:] + built.stderr[-4000:])
        result = subprocess.run([sys.executable, '-c', EVALUATE, str(self.root / 'dual'), backend],
                                capture_output=True, text=True, timeout=300)
        self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])
        report = json.loads(result.stdout.split('REPORT')[1])
        npoints, norders = report['npoints'], report['norders']
        self.assertEqual(norders, 3)

        for name, case in report['cases'].items():
            total = case['value'][:npoints]
            for index, (value, plain) in enumerate(zip(case['value'], case['plain'])):
                self.assertLess(abs(value - plain), 1e-12 * total[index % npoints], (name, index))
            if case['difference'] is None:
                continue
            # the summed matrix element, then its squared orders
            if name == 'mdl_WW': # the W is only exchanged in the t channel, without a width
                self.assertEqual(set(case['derivative']) | set(case['difference']), {0.})
            else:
                self.assertGreater(max(map(abs, case['difference'][:npoints])), 1e-9 * max(total), name)
            for index, (derivative, reference) in enumerate(zip(case['derivative'], case['difference'])):
                self.assertLess(abs(derivative - reference), 1e-10 * total[index % npoints], (name, index))
            for point in range(npoints):
                self.assertAlmostEqual(sum(h[point] for h in case['helicity']) / total[point],
                                       case['derivative'][point] / total[point], delta=1e-12, msg=name)

        combined = report['cases']['combined']
        for helicity in range(report['nhel']):
            for point in range(npoints):
                self.assertLess(abs(combined['helicity'][helicity][point]
                                    - combined['helicity_difference'][helicity][point]),
                                1e-10 * combined['value'][point], (helicity, point))

        # |M|^2 of order QED^2=2n is a pure power n of G_F along the scaling direction
        scaling, powers = report['cases']['scaling'], []
        for order in range(norders):
            part = slice(npoints * (order + 1), npoints * (order + 2))
            for value, derivative, total in zip(scaling['value'][part], scaling['derivative'][part],
                                                scaling['value'][:npoints]):
                self.assertGreater(abs(value), 1e-6 * total)
                self.assertAlmostEqual(derivative / value, round(derivative / value), delta=1e-9)
            powers.append(round(derivative / value))
        self.assertEqual(sorted(powers), [0, 1, 2])

        self.assertEqual(report['flavors'], [0, 0, 1, 1]) # UMAMI_ERROR
        # UMAMI_ERROR_UNKNOWN_PARAMETER for what is no input of the param_card
        self.assertEqual(report['unknown'], [8, 8, 8])
        self.assertEqual((report['massless'], report['massless_constant']), (1, 0))


# |M|^2 of e+ e- > a > mu+ mu- and its derivatives along each input, and alpha(G_F)
EVALUATE_COMPLEX_MASS = EVALUATE.split('def points(')[0] + r'''
dual, plain = Library(backend + '_d_dual'), Library(backend + '_d')
event = [[250., 0., 0., 250.], [250., 0., 0., -250.], [250., 200., 0., 150.], [250., -200., 0., -150.]]
names = ('mdl_Gf', 'mdl_MW', 'mdl_WW', 'mdl_MZ', 'mdl_WZ')
report = {'inputs': dict((name, plain.get(name)) for name in names), 'derivatives': {}}
for library in (plain, dual):
    real, imag = c_double(), c_double()
    assert library.lib.umami_get_parameter(library.handle, b'mdl_aEW', byref(real), byref(imag)) == 0
    report.setdefault('alpha', []).append((real.value, imag.value))
    report.setdefault('value', []).append(library([event])[0][0])
for name in names:
    assert dual.seed(name, 1.) == 0
    report['derivatives'][name] = dual([event], derivative=True)[1][0]
    assert dual.seed(name, 0.) == 0
print('REPORT' + json.dumps(report))
'''

# What makes a G_F scheme of the sm model: alpha is then a modulus of complex masses
# squared in the complex-mass scheme, and the inverse of alpha a parameter that follows from it
GF_SCHEME = """
MW.nature, MW.value, MW.lhablock, MW.lhacode = 'external', 80.419, 'MASS', [24]
aEW.value = ('cmath.sqrt(2)*Gf/cmath.pi*abs(MW**2*(1 - MW**2/MZ**2))'
             '*(re(MW**2) + complex(0,1)*im(MW**2))/MW**2')
aEWM1.nature, aEWM1.value = 'internal', '1/aEW'
del aEWM1.lhablock, aEWM1.lhacode
all_parameters.append(all_parameters.pop(all_parameters.index(aEWM1)))
"""


@unittest.skipUnless(shutil.which('g++') and shutil.which('make'), 'requires a C++ compiler')
class TestComplexMassParameters(unittest.TestCase):
    """The complex-mass scheme of a model that takes re, im and abs of complex parameters"""

    def test_alpha_from_complex_masses(self):
        """As loop_qcd_qed_sm_Gmu does, which did not compile. The process has no other
        parameter than alpha: its value and its derivatives are known."""
        import aloha
        from madgraph.interface.master_interface import MasterCmd
        with mock.patch.object(aloha, 'complex_mass', aloha.complex_mass), \
             tempfile.TemporaryDirectory() as directory:
            root, model = Path(directory), Path(directory) / 'sm_gf'
            shutil.copytree(TEMPLATES.parents[3] / 'models/sm', model,
                            ignore=shutil.ignore_patterns('*.pkl', '*.log', '__pycache__'))
            with (model / 'parameters.py').open('a') as stream:
                stream.write(GF_SCHEME)
            card = model / 'restrict_default.dat'
            card.write_text(card.read_text().replace('Block MASS', 'Block MASS\n   24 80.419 # MW'))
            interface = MasterCmd()
            for command in ('set automatic_html_opening False --no_save',
                            'set complex_mass_scheme True --no_save',
                            'import model %s' % model,
                            'generate e+ e- > mu+ mu- / z h',
                            'output standalone %s --derivatives=True' % (root / 'output')):
                interface.exec_cmd(command, errorhandling=False, printcmd=False,
                                   precmd=True, postcmd=True)
            process, = (root / 'output/SubProcesses').glob('P1_*')
            backend = [name for name, _, _ in cpu_backends()][-1]
            for dual in ('0', '1'):
                built = subprocess.run(['make', 'lib', '-j4', 'BACKEND=' + backend, 'FPTYPE=d', 'DUAL=' + dual],
                                       cwd=process, capture_output=True, text=True, timeout=600)
                self.assertEqual(built.returncode, 0, built.stdout[-2000:] + built.stderr[-4000:])
            result = subprocess.run([sys.executable, '-c', EVALUATE_COMPLEX_MASS, str(root / 'output'), backend],
                                    capture_output=True, text=True, timeout=300)
            self.assertEqual(result.returncode, 0, result.stdout[-2000:] + result.stderr[-4000:])
        report = json.loads(result.stdout.split('REPORT')[1])
        gf, mw, ww, mz, wz = [report['inputs']['mdl_' + name] for name in ('Gf', 'MW', 'WW', 'MZ', 'WZ')]
        self.assertGreater(min(ww, wz), 1.)
        w2, z2 = complex(mw**2, -mw * ww), complex(mz**2, -mz * wz)
        square = w2 * (1 - w2 / z2)
        alpha = math.sqrt(2) * gf * abs(square) / math.pi
        # massless fermions, at cos(theta) = 0.6
        value = (4 * math.pi * alpha)**2 * (1 + 0.6**2)
        # d ln|square| = Re( d square / square ), by the complex mass squared that moves
        by_w2, by_z2 = (1 - 2 * w2 / z2) / square, (w2 / z2)**2 / square
        slopes = {'mdl_Gf': 1 / gf, 'mdl_MW': (by_w2 * complex(2 * mw, -ww)).real, 'mdl_WW': (by_w2 * -1j * mw).real,
                  'mdl_MZ': (by_z2 * complex(2 * mz, -wz)).real, 'mdl_WZ': (by_z2 * -1j * mz).real}
        for (real, imag), observed in zip(report['alpha'], report['value']):
            self.assertAlmostEqual(real / alpha, 1., delta=1e-13)
            self.assertAlmostEqual(imag / alpha, 0., delta=1e-13)
            self.assertAlmostEqual(observed / value, 1., delta=1e-12)
        for name, slope in slopes.items():
            scale = report['inputs'][name]
            self.assertAlmostEqual(report['derivatives'][name] / value * scale, 2 * slope * scale, delta=1e-12, msg=name)


# The outputs of an NLO Born library at one point of d d~ > t t~: keys are those of umami.h
EVALUATE_BORN = r'''
import ctypes, json, re, sys
from ctypes import byref, c_double, c_int, c_size_t, c_void_p
library, header, card = sys.argv[1:]
keys, text = {}, re.sub(r'//.*', '', re.sub(r'/\*.*?\*/', '', open(header).read(), flags=re.S))
for body in re.findall(r'enum\s*\w*\s*\{(.*?)\}', text, re.S):
    value = -1
    for item in filter(None, map(str.strip, body.split(','))):
        name, _, given = item.partition('=')
        value = int(given, 0) if given.strip() else value + 1
        keys[name.strip()] = value
lib, handle, nlinks = ctypes.CDLL(library), c_void_p(), c_int()
assert lib.umami_initialize(byref(handle), card.encode()) == 0
assert lib.umami_get_meta(keys['UMAMI_META_COLOR_LINK_COUNT'], byref(nlinks)) == 0
pointers = lambda arrays: (c_void_p * len(arrays))(*[ctypes.cast(a, c_void_p).value for a in arrays])
p = [[250., 0., 0., 250.], [250., 0., 0., -250.], [250., 0., 180.63360984, 0.], [250., 0., -180.63360984, 0.]]
inputs = [(c_double * 16)(*[p[i][k] for k in range(4) for i in range(4)]), (c_double * 1)(0.118), (c_int * 1)(0)]
names = ('UMAMI_IN_MOMENTA', 'UMAMI_IN_ALPHA_S', 'UMAMI_IN_FLAVOR_INDEX')


def call(*outputs):
    arrays = [(c_double * (nlinks.value if name == 'UMAMI_OUT_COLOR_CORRELATED' else 1))() for name in outputs]
    code = lib.umami_matrix_element(
        handle, c_size_t(1), c_size_t(1), c_size_t(0), c_size_t(3), (c_int * 3)(*[keys[n] for n in names]), pointers(inputs),
        c_size_t(len(outputs)), (c_int * len(outputs))(*[keys[name] for name in outputs]), pointers(arrays))
    return [code] + [list(array) for array in arrays]


value, links, derivative = 'UMAMI_OUT_MATRIX_ELEMENT', 'UMAMI_OUT_COLOR_CORRELATED', 'UMAMI_OUT_MATRIX_ELEMENT_DERIVATIVE'
report = {'unsupported': keys['UMAMI_ERROR_UNSUPPORTED_OUTPUT'], 'values': call(value, links)}
if hasattr(lib, 'umami_set_parameter_derivative'):
    assert lib.umami_set_parameter_derivative(handle, b'mdl_MT', c_double(1.)) == 0
    report['alone'], _, (report['derivative'],) = call(value, derivative)
    report['with_links'] = call(value, links, derivative)[0]
print(json.dumps(report))
'''


class TestDualBorn(unittest.TestCase):
    """The Born library of an mg7 NLO output, with its outputs of the NLO (NloBorn.cc)"""

    def test_born_library(self):
        """It builds with DUAL=1. Its colour correlations are values only: a derivative
        asked for together with them is refused, one of the matrix element is given."""
        from madgraph.interface.master_interface import MasterCmd
        make = shutil.which('make')
        if not make or not shutil.which('g++'):
            self.skipTest('needs make and g++')
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / 'nlo'
            interface = MasterCmd()
            for command in ('set automatic_html_opening False --no_save',
                            'set low_mem_multicore_nlo_generation False --no_save',
                            'import model sm', 'generate d d~ > t t~ [real=QCD]',
                            'output %s --me_exporter=mg7 --derivatives=True -nojpeg' % root):
                interface.exec_cmd(command, errorhandling=False, printcmd=False,
                                   precmd=True, postcmd=True)
            process = root / 'SubProcesses' / 'PMM_B1_B'
            reports = []
            for tag, settings in (('scalar_d', []), ('scalar_d_dual', ['DUAL=1'])):
                built = subprocess.run([make, '-j2', 'lib', 'USEBUILDDIR=1', 'BACKEND=scalar', 'FPTYPE=d'] + settings,
                                       cwd=process, capture_output=True, text=True)
                self.assertEqual(built.returncode, 0, built.stdout[-2000:] + built.stderr[-4000:])
                library, = (root / 'lib').glob('libmadmatrix_*_PMM_B1_B_%s.so' % tag)
                run = subprocess.run([sys.executable, '-c', EVALUATE_BORN, str(library), str(process / 'umami.h'),
                                      str(root / 'Cards' / 'param_card.dat')], capture_output=True, text=True)
                self.assertEqual(run.returncode, 0, run.stderr)
                reports.append(json.loads(run.stdout))
        plain, dual = reports
        for (code, (value,), links) in (plain['values'], dual['values']):
            self.assertEqual(code, 0)
            self.assertAlmostEqual(value / plain['values'][1][0], 1., delta=1e-12)
            self.assertTrue(links)
            for link, reference in zip(links, plain['values'][2]):
                self.assertLess(abs(link - reference), 1e-12 * value)
        self.assertEqual((dual['alone'], dual['with_links']), (0, dual['unsupported']))
        self.assertNotEqual(dual['derivative'], 0.)


if __name__ == '__main__':
    unittest.main()

"""The C++ loop-vertex routines and polynomial kernels against MadLoop's Fortran
ones, routine by routine, on random inputs.

Step 1 of Phase 3d (dev/notes/nlo_madmatrix_virtual_phase3d.md, "Order of
work"). For a list of loop routines of a model, the harness writes
  - the Fortran routines of MadLoop (ALOHAWriterForFortranLoop) and the
    polynomial routines of its polynomial.f (FortranPolynomialRoutines), with
    C-callable wrappers;
  - the C++ routines (madmatrix/loop_aloha.py) in the src directory of a
    MadMatrix output of the same model, next to LoopPolynomial.h;
  - a C++ driver that feeds both the same random inputs, lane by lane, and
    reports the largest relative difference of each check, or times them.

Used by tests/acceptance_tests/test_madmatrix_loop_kernels.py; run as
    python -m tests.input_files.loop_kernel_harness DIR [--time]
for the timing of the routines (step 1 measures the cost of the polynomial
updates against MadLoop's, with the Fortran built as MadLoop builds it and at
-O3 -march=native).
"""

import glob
import os
import platform
import re
import shutil
import subprocess
import sys

pjoin = os.path.join

# The loop routines of the virtuals profiled in Step 0, p p > t t~ j and
# p p > e+ e- j j [QCD] with the loop_sm model (the flavour variants of the
# grouped virtuals, FFV1L1M_2, ..., have the same bodies)
STEP0_LOOP_ROUTINES = [
    (('FFV1',), ('L1',), 2), (('FFV1',), ('L2',), 1), (('FFV1',), ('L3',), 1), (('FFV1',), ('L3',), 2),
    (('FFV1',), ('L1', 'P0'), 3), (('FFV1',), ('L2', 'P0'), 3),
    (('GHGHG',), ('L1',), 2), (('GHGHG',), ('L2',), 1),
    (('VVV1',), ('L2', 'P0'), 1),
    (('VVVV1',), ('L2', 'P0'), 1), (('VVVV3',), ('L2', 'P0'), 1), (('VVVV4',), ('L2', 'P0'), 1),
    (('FFV2',), ('L1',), 2), (('FFV2',), ('L2',), 1), (('FFV3',), ('L1',), 2), (('FFV3',), ('L2',), 1),
    (('FFV5',), ('L1',), 2), (('FFV5',), ('L2',), 1),
    (('FFV2', 'FFV3'), ('L1',), 2), (('FFV2', 'FFV3'), ('L2',), 1),
    (('FFV2', 'FFV4'), ('L1',), 2), (('FFV2', 'FFV4'), ('L2',), 1),
    (('FFV2', 'FFV5'), ('L1',), 2), (('FFV2', 'FFV5'), ('L2',), 1),
    (('FFV2', 'FFV3', 'FFV5'), ('L1',), 2), (('FFV2', 'FFV3', 'FFV5'), ('L2',), 1),
]

MAXLWFSIZE = 4


def ncoef(rank):
    return sum((3 + r) * (2 + r) * (1 + r) // 6 for r in range(rank + 1))


def loop_routines(model, wanted):
    """The abstract loop routines (explicit combination, as MadMatrix
    computes its tree routines) of the wanted (lorentz, tags, outgoing)"""
    import aloha.create_aloha as create_aloha
    aloha_model = create_aloha.AbstractALOHAModel(model.get('name'), explicit_combine=True)
    aloha_model.add_Lorentz_object(model.get('lorentz'))
    aloha_model.compute_subset(wanted)
    return [routine for routine in dict(aloha_model).values()
            if any(tag.startswith('L') for tag in routine.tag)]


def routine_name(routine):
    from aloha.aloha_writers import get_routine_name
    return get_routine_name(abstract=routine)


#===============================================================================
# Fortran side
#===============================================================================

ALOHA_OBJECT = """module ALOHA_OBJECT
  ! the type(aloha) of aloha_functions.f, without the flavour couplings
  TYPE ALOHA
     SEQUENCE
     double complex :: W(4)
     double precision :: P(0:3)
     integer :: flv_index
  END TYPE ALOHA
end module ALOHA_OBJECT
"""


def write_fortran(directory, routines, max_rank, vertex_max_rank):
    """MadLoop's routines and C-callable wrappers in directory/fortran; the
    shape of each routine: {name: (rank, ncoup, nwf)}"""
    import aloha
    import madgraph.iolibs.file_writers as writers
    import madgraph.various.q_polynomial as q_polynomial
    fdir = pjoin(directory, 'fortran')
    os.makedirs(fdir, exist_ok=True)
    with open(pjoin(fdir, 'aloha_object.f90'), 'w') as stream:
        stream.write(ALOHA_OBJECT)
    with open(pjoin(fdir, 'coef_specs.inc'), 'w') as stream:
        stream.write('      INTEGER MAXLWFSIZE\n      PARAMETER (MAXLWFSIZE=%d)\n'
                     '      INTEGER VERTEXMAXCOEFS\n      PARAMETER (VERTEXMAXCOEFS=%d)\n'
                     % (MAXLWFSIZE, ncoef(vertex_max_rank)))
    with open(pjoin(fdir, 'loop_max_coefs.inc'), 'w') as stream:
        stream.write('      INTEGER LOOPMAXCOEFS\n      PARAMETER (LOOPMAXCOEFS=%d)\n' % ncoef(max_rank))
    saved = aloha.loop_mode
    shapes = {}
    try:
        for routine in routines:
            aloha.loop_mode = True
            name = routine_name(routine)
            routine.write(fdir, 'Fortran', combine=False)
            # the arguments of the Fortran routine, from its header
            with open(pjoin(fdir, name + '.f')) as stream:
                text = stream.read()
            header = re.search(r'SUBROUTINE\s+%s\s*\(([^)]*)\)' % name, re.sub(r'\n     \$', '', text))
            args = [a.strip() for a in header.group(1).split(',')]
            wfs = [a for a in args[1:] if re.match(r'^[FVSTR]\d+$', a)]
            coups = [a for a in args if a.startswith('COUP')]
            shapes[name] = (routine.expr.get_max_rank(), len(coups), len(wfs), args)
    finally:
        aloha.loop_mode = saved
    # polynomial.f, as loop_exporters writes it for a double-precision output
    poly = q_polynomial.FortranPolynomialRoutines(max_rank, updater_max_rank=vertex_max_rank)
    parts = [poly.write_polynomial_constant_module(), poly.write_polynomial_evaluator(),
             poly.write_add_coefs(), poly.write_wl_merger()]
    for ra in range(max_rank + 1):
        for rb in range(vertex_max_rank + 1):
            if ra + rb > max_rank:
                continue
            if ra == rb == 1 or ra == 0 or rb == 0:
                parts.append(poly.write_expanded_wl_updater(ra, rb))
            else:
                parts.append(poly.write_compact_wl_updater(ra, rb, loop_over_vertex_coefs_first=ra >= rb))
    writers.FortranWriter(pjoin(fdir, 'polynomial.f')).writelines('\n\n'.join(parts))
    with open(pjoin(fdir, 'wrappers.f90'), 'w') as stream:
        stream.write(fortran_wrappers(shapes, max_rank, vertex_max_rank))
    return shapes


def fortran_wrappers(shapes, max_rank, vertex_max_rank):
    out = []
    for name, (rank, ncoup, nwf, args) in sorted(shapes.items()):
        wf_names = [a for a in args[1:] if re.match(r'^[FVSTR]\d+$', a)]
        lines = ['subroutine c_%s(pin, tw, tp, coups, mw, pout, coeff) bind(C, name="f_%s")' % (name, name.lower()),
                 '  use iso_c_binding',
                 '  use ALOHA_OBJECT',
                 '  implicit none',
                 "  include 'coef_specs.inc'",
                 '  complex(c_double_complex), intent(in) :: pin(0:3), tw(4,*), coups(*)',
                 '  real(c_double), intent(in) :: tp(0:3,*), mw(2)',
                 '  complex(c_double_complex), intent(out) :: pout(0:3)',
                 '  complex(c_double_complex), intent(out) :: coeff(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)']
        lines += ['  type(aloha) :: %s' % w for w in wf_names]
        for i, w in enumerate(wf_names):
            lines += ['  %s%%W = tw(:,%d)' % (w, i + 1), '  %s%%P = tp(:,%d)' % (w, i + 1),
                      '  %s%%flv_index = 0' % w]
        call = ['pin'] + wf_names + ['coups(%d)' % (i + 1) for i in range(ncoup)] + ['mw(1)', 'mw(2)', 'pout', 'coeff']
        lines.append('  call %s(%s)' % (name, ', '.join(call)))
        lines.append('end subroutine')
        out.append('\n'.join(lines))
    # the updaters, by rank
    lines = ['subroutine c_update_wl(ra, rb, a, lcut, b, nin, nout, w) bind(C, name="f_update_wl")',
             '  use iso_c_binding', '  implicit none', "  include 'coef_specs.inc'", "  include 'loop_max_coefs.inc'",
             '  integer(c_int), intent(in) :: ra, rb, lcut, nin, nout',
             '  complex(c_double_complex), intent(in) :: a(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)',
             '  complex(c_double_complex), intent(in) :: b(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)',
             '  complex(c_double_complex), intent(out) :: w(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE)']
    first = True
    for ra in range(max_rank + 1):
        for rb in range(vertex_max_rank + 1):
            if ra + rb > max_rank:
                continue
            lines.append('  %s (ra == %d .and. rb == %d) then' % ('if' if first else 'else if', ra, rb))
            lines.append('    call UPDATE_WL_%d_%d(a, lcut, b, nin, nout, w)' % (ra, rb))
            first = False
    lines += ['  else', '    stop 1', '  end if', 'end subroutine']
    out.append('\n'.join(lines))
    out.append('\n'.join([
        'subroutine c_merge_wl(wl, r, lcut, const, coefs) bind(C, name="f_merge_wl")',
        '  use iso_c_binding', '  implicit none', "  include 'coef_specs.inc'", "  include 'loop_max_coefs.inc'",
        '  integer(c_int), intent(in) :: r, lcut',
        '  complex(c_double_complex), intent(in) :: wl(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE), const',
        '  complex(c_double_complex), intent(inout) :: coefs(0:LOOPMAXCOEFS-1)',
        '  call MERGE_WL(wl, r, lcut, const, coefs)',
        'end subroutine',
        'subroutine c_eval_poly(c, r, q, val) bind(C, name="f_eval_poly")',
        '  use iso_c_binding', '  implicit none', "  include 'loop_max_coefs.inc'",
        '  integer(c_int), intent(in) :: r',
        '  complex(c_double_complex), intent(in) :: c(0:LOOPMAXCOEFS-1), q(0:3)',
        '  complex(c_double_complex), intent(out) :: val',
        '  call EVAL_POLY(c, r, q, val)',
        'end subroutine',
        'subroutine c_tables(comb, torank) bind(C, name="f_tables")',
        '  use iso_c_binding', '  use POLYNOMIAL_CONSTANTS', '  implicit none',
        '  integer(c_int), intent(out) :: comb(0:LOOPMAXCOEFS-1,0:VERTEXMAXCOEFS-1), torank(0:LOOPMAXCOEFS-1)',
        '  comb = COMB_COEF_POS(:,0:VERTEXMAXCOEFS-1)', '  torank = COEFTORANK_MAP',
        'end subroutine']))
    return '\n\n'.join(out) + '\n'


#===============================================================================
# C++ side
#===============================================================================

def write_cpp(directory, routines, madmatrix_output, model_name):
    """The MadMatrix sources (from a MadMatrix output of the model) and
    LoopHelAmps_<model>.h in directory/cpp"""
    from madmatrix import loop_aloha
    cdir = pjoin(directory, 'cpp')
    if os.path.isdir(cdir):
        shutil.rmtree(cdir)
    shutil.copytree(pjoin(madmatrix_output, 'src'), pjoin(cdir, 'src'))
    shutil.copytree(pjoin(madmatrix_output, 'backend'), pjoin(cdir, 'backend'))
    text, shapes = loop_aloha.write_loop_helamps_header(routines, model_name)
    with open(pjoin(cdir, 'src', 'LoopHelAmps_%s.h' % model_name), 'w') as stream:
        stream.write(text)
    return shapes


DRIVER_HEAD = r"""// Generated by tests/input_files/loop_kernel_harness.py
#include "LoopHelAmps_%(model)s.h"
#include "MemoryAccessWavefunctions.h"

#include <chrono>
#include <complex>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

using namespace madmatrix;
typedef std::complex<double> cplx;

extern "C"
{
%(externs)s
  void f_update_wl( const int* ra, const int* rb, const cplx* a, const int* lcut, const cplx* b, const int* nin, const int* nout, cplx* w );
  void f_merge_wl( const cplx* wl, const int* r, const int* lcut, const cplx* c, cplx* coefs );
  void f_eval_poly( const cplx* c, const int* r, const cplx* q, cplx* val );
  void f_tables( int* comb, int* torank );
}

constexpr int MAXLWF = %(maxlwf)d, LOOPMAX = %(loopmax)d, VERTMAX = %(vertmax)d, MAXRANK = %(maxrank)d;

#ifdef MADMATRIX_SIMD
constexpr int NL = neppV;
inline cplx lane( const cxtype_sv& c, int l ) { return cplx( c.real()[l], c.imag()[l] ); }
inline double lane( const fptype_sv& f, int l ) { return f[l]; }
inline cxtype_sv make_cx( const cplx* v )
{
  fptype_sv r{}, i{};
  for( int l = 0; l < NL; l++ ) { r[l] = v[l].real(); i[l] = v[l].imag(); }
  return cxtype_sv( r, i );
}
inline fptype_sv make_fp( const double* v )
{
  fptype_sv r{};
  for( int l = 0; l < NL; l++ ) r[l] = v[l];
  return r;
}
#else
constexpr int NL = 1;
inline cplx lane( const cxtype_sv& c, int ) { return cplx( c.real(), c.imag() ); }
inline double lane( const fptype_sv& f, int ) { return f; }
inline cxtype_sv make_cx( const cplx* v ) { return cxmake( v[0].real(), v[0].imag() ); }
inline fptype_sv make_fp( const double* v ) { return v[0]; }
#endif

static std::mt19937_64 rng( 20261222 );
static std::uniform_real_distribution<double> uni( -1., 1. );
inline cplx rcx() { return cplx( uni( rng ), uni( rng ) ); }

// Fortran WL(MAXLWFSIZE,0:LOOPMAXCOEFS-1,MAXLWFSIZE) and COEFS(MAXLWFSIZE,0:VERTEXMAXCOEFS-1,MAXLWFSIZE)
inline int fwl( int j, int l, int i ) { return j + MAXLWF * ( l + LOOPMAX * i ); }
inline int fco( int j, int m, int k ) { return j + MAXLWF * ( m + VERTMAX * k ); }

struct Worst
{
  double err = 0;
  void add( const cplx& a, const cplx& b, double scale )
  {
    const double e = std::abs( a - b ) / ( scale > 0 ? scale : 1. );
    if( e > err ) err = e;
  }
};

static int failures = 0;
static void report( const char* what, const std::string& name, double err, double tolerance )
{
  const bool ok = err <= tolerance;
  if( !ok ) failures++;
  std::printf( "%%s %%-28s %%-12s %%.3e\n", ok ? "OK  " : "FAIL", name.c_str(), what, err );
}

// The vertex inputs of one routine, NL lanes
struct VertexInput
{
  cplx pin[NL][4];
  cplx tw[NL][4][4];
  double tp[NL][4][4];
  cplx coup[NL][4];
  double mw[NL][2];
  void fill()
  {
    for( int l = 0; l < NL; l++ )
    {
      for( int j = 0; j < 4; j++ ) pin[l][j] = cplx( 2 * uni( rng ), 0. );
      for( int w = 0; w < 4; w++ )
        for( int j = 0; j < 4; j++ )
        {
          tw[l][w][j] = rcx();
          tp[l][w][j] = 2 * uni( rng );
        }
      for( int c = 0; c < 4; c++ ) coup[l][c] = rcx();
      mw[l][0] = 1 + uni( rng );
      mw[l][1] = 0.1 * ( 1 + uni( rng ) );
    }
  }
};

// The C++ objects of the vertex inputs
struct VertexObjects
{
  fptype_sv pin[4], pout[4];
  fptype_momenta_sv tp[4][4];
  cxtype_amp_sv tw[4][4];
  cxtype_sv coup[4];
  ALOHAOBJ obj[4];
  fptype m, w;
  VertexObjects( const VertexInput& in )
  {
    for( int j = 0; j < 4; j++ )
    {
      double v[NL];
      for( int l = 0; l < NL; l++ ) v[l] = in.pin[l][j].real();
      pin[j] = make_fp( v );
    }
    for( int n = 0; n < 4; n++ )
    {
      for( int j = 0; j < 4; j++ )
      {
        double v[NL];
        cplx c[NL];
        for( int l = 0; l < NL; l++ ) { v[l] = in.tp[l][n][j]; c[l] = in.tw[l][n][j]; }
        tp[n][j] = make_fp( v );
        tw[n][j] = make_cx( c );
      }
      obj[n] = ALOHAOBJ( tp[n], tw[n] );
    }
    for( int c = 0; c < 4; c++ )
    {
      cplx v[NL];
      for( int l = 0; l < NL; l++ ) v[l] = in.coup[l][c];
      coup[c] = make_cx( v );
    }
    // the masses are scalars in the C++ routines: lane 0's
    m = in.mw[0][0];
    w = in.mw[0][1];
  }
};

// A random loop wavefunction of rank R, in both layouts
template<int R, int LCUT, int IN>
struct LoopWf
{
  cxtype_sv c[LCUT * loop::ncoef( R ) * IN];
  std::vector<cplx> f[NL];
  void fill()
  {
    for( int l = 0; l < NL; l++ ) f[l].assign( MAXLWF * LOOPMAX * MAXLWF, cplx( 0 ) );
    for( int i = 0; i < LCUT; i++ )
      for( int m = 0; m < loop::ncoef( R ); m++ )
        for( int k = 0; k < IN; k++ )
        {
          cplx v[NL];
          for( int l = 0; l < NL; l++ ) v[l] = f[l][fwl( k, m, i )] = rcx();
          c[( i * loop::ncoef( R ) + m ) * IN + k] = make_cx( v );
        }
  }
};

double timer_now()
{
  return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count();
}
"""


def write_driver(directory, cpp_shapes, fortran_shapes, model_name, max_rank, vertex_max_rank):
    """The driver of the checks and timings, in directory/cpp/driver.cc"""
    externs = []
    for name in sorted(fortran_shapes):
        externs.append('  void f_%s( const cplx* pin, const cplx* tw, const double* tp, const cplx* coups, '
                       'const double* mw, cplx* pout, cplx* coeff );' % name.lower())
    out = [DRIVER_HEAD % {'model': model_name, 'externs': '\n'.join(externs), 'maxlwf': MAXLWFSIZE,
                          'loopmax': ncoef(max_rank), 'vertmax': ncoef(vertex_max_rank), 'maxrank': max_rank}]
    tests, timings = [], []
    for name in sorted(cpp_shapes):
        rank, nin, nout, nonzero = cpp_shapes[name]
        frank, ncoup, nwf, args = fortran_shapes[name]
        assert frank == rank, name
        out.append(routine_tests(name, rank, nin, nout, nonzero, ncoup, nwf, max_rank))
        tests.append('  test_%s();' % name)
        timings.append('  time_%s( repeat );' % name)
    out.append(TABLE_TEST % {'maxrank': max_rank, 'vertmaxrank': vertex_max_rank,
                             'products': '\n'.join(
                                 '  check_product<%d, %d>();' % (ra, rb)
                                 for ra in range(max_rank + 1) for rb in range(vertex_max_rank + 1)
                                 if ra + rb <= max_rank),
                             'evals': '\n'.join('  check_eval<%d>();' % r for r in range(max_rank + 1))})
    out.append(MAIN % {'tests': '\n'.join(tests), 'timings': '\n'.join(timings)})
    with open(pjoin(directory, 'cpp', 'driver.cc'), 'w') as stream:
        stream.write('\n'.join(out))


def routine_tests(name, rank, nin, nout, nonzero, ncoup, nwf, max_rank):
    """The checks of one routine: the coefficients, the sparse updater and
    the terminal update against MadLoop's routines, for every rank of the
    incoming loop wavefunction that the maximal rank allows"""
    nb = ncoef(rank)
    call_args = ['vo.pin'] + ['vo.obj[%d]' % i for i in range(nwf)] + \
                ['vo.coup[%d]' % i for i in range(ncoup)] + ['vo.m', 'vo.w', 'vo.pout', 'B']
    zero_mask = ', '.join('1' if (k, m, j) in nonzero else '0'
                          for k in range(nin) for m in range(nb) for j in range(nout))
    lines = ['//--- %s' % name,
             'static void vertex_%s( VertexInput& in, cxtype_sv* B, std::vector<cplx>* fB, fptype_sv* P )' % name,
             '{',
             '  VertexObjects vo( in );',
             '  %s<HostAccessWavefunctions>( %s );' % (name, ', '.join(call_args)),
             '  for( int l = 0; l < NL; l++ )',
             '  {',
             '    // Fortran: the masses of lane 0, as in the C++ call',
             '    in.mw[l][0] = in.mw[0][0];',
             '    in.mw[l][1] = in.mw[0][1];',
             '    cplx pout[4];',
             '    fB[l].assign( MAXLWF * VERTMAX * MAXLWF, cplx( 0 ) );',
             '    f_%s( in.pin[l], &in.tw[l][0][0], &in.tp[l][0][0], in.coup[l], in.mw[l], pout, fB[l].data() );'
             % name.lower(),
             '    for( int j = 0; j < 4; j++ ) P[j] = vo.pout[j];',
             '    for( int j = 0; j < 4; j++ )',
             '      if( std::abs( pout[j] - cplx( lane( vo.pout[j], l ), 0. ) ) > 1e-15 * ( 1 + std::abs( pout[j] ) ) )',
             '      {',
             '        std::printf( "FAIL %s outgoing momentum\\n" );' % name,
             '        failures++;',
             '      }',
             '  }',
             '}',
             '']
    test_lines = ['static void test_%s()' % name,
             '{',
             '  constexpr int NIN = %d, NB = %d, NOUT = %d;' % (nin, nb, nout),
             '  static const int nonzero[NIN * NB * NOUT] = { %s };' % zero_mask,
             '  Worst coef, zeros;',
             '  for( int trial = 0; trial < 20; trial++ )',
             '  {',
             '    VertexInput in;',
             '    in.fill();',
             '    cxtype_sv B[NIN * NB * NOUT];',
             '    std::vector<cplx> fB[NL];',
             '    fptype_sv P[4]; // the momentum of the line out, for the updaters',
             '    vertex_%s( in, B, fB, P );' % name,
             '    for( int l = 0; l < NL; l++ )',
             '    {',
             '      double scale = 0;',
             '      for( int n = 0; n < MAXLWF * VERTMAX * MAXLWF; n++ ) scale = std::max( scale, std::abs( fB[l][n] ) );',
             '      for( int k = 0; k < NIN; k++ )',
             '        for( int m = 0; m < NB; m++ )',
             '          for( int j = 0; j < NOUT; j++ )',
             '          {',
             '            const int n = ( k * NB + m ) * NOUT + j;',
             '            coef.add( lane( B[n], l ), fB[l][fco( j, m, k )], scale );',
             '            if( !nonzero[n] ) zeros.add( fB[l][fco( j, m, k )], cplx( 0 ), 1. );',
             '          }',
             '    }',
             '  }',
             '  report( "coefficients", "%s", coef.err, 1e-14 );' % name,
             '  report( "zeros", "%s", zeros.err, 0. );' % name]
    for ra in range(0, max_rank - rank + 1):
        test_lines.append('  check_update_%s<%d>();' % (name, ra))
    test_lines += ['}', '']
    # the update and terminal checks, per rank
    lines += ['template<int RA>',
              'static void check_update_%s()' % name,
              '{',
              '  constexpr int NIN = %d, NB = %d, NOUT = %d, LCUT = NOUT, RB = %d;' % (nin, nb, nout, rank),
              '  constexpr int NW = loop::ncoef( RA + RB );',
              '  Worst sparse, dense, terminal, terminal_dense, trace;',
              '  for( int trial = 0; trial < 10; trial++ )',
              '  {',
              '    VertexInput in;',
              '    in.fill();',
              '    cxtype_sv B[NIN * NB * NOUT];',
              '    std::vector<cplx> fB[NL];',
              '    fptype_sv P[4]; // the momentum of the line out, for the updaters',
              '    vertex_%s( in, B, fB, P );' % name,
              '    LoopWf<RA, LCUT, NIN> A;',
              '    A.fill();',
              '    cxtype_sv W[LCUT * NW * NOUT], Wd[LCUT * NW * NOUT], T[NW], Td[NW], Tw[NW];',
              '    %s_UPDATE<RA, LCUT>( A.c, B, P, fptype( in.mw[0][0] ), W );' % name,
              '    loop::update_wl<RA, RB, LCUT, NIN, NOUT>( A.c, B, Wd );',
              '    %s_TERMINAL<RA>( A.c, B, P, fptype( in.mw[0][0] ), T );' % name,
              '    loop::terminal_wl<RA, RB, LCUT, NIN>( A.c, B, Td );',
              '    loop::trace_wl<RA + RB, LCUT>( W, Tw );',
              '    for( int l = 0; l < NL; l++ )',
              '    {',
              '      std::vector<cplx> fW( MAXLWF * LOOPMAX * MAXLWF );',
              '      const int ra = RA, rb = RB, lcut = LCUT, nin = NIN, nout = NOUT;',
              '      f_update_wl( &ra, &rb, A.f[l].data(), &lcut, fB[l].data(), &nin, &nout, fW.data() );',
              '      double scale = 0, tscale = 0;',
              '      for( auto& v: fW ) scale = std::max( scale, std::abs( v ) );',
              '      std::vector<cplx> ftrace( NW, cplx( 0 ) );',
              '      for( int p = 0; p < NW; p++ )',
              '      {',
              '        for( int i = 0; i < LCUT; i++ ) ftrace[p] += fW[fwl( i, p, i )];',
              '        tscale = std::max( tscale, std::abs( ftrace[p] ) );',
              '      }',
              '      for( int i = 0; i < LCUT; i++ )',
              '        for( int p = 0; p < NW; p++ )',
              '          for( int j = 0; j < NOUT; j++ )',
              '          {',
              '            sparse.add( lane( W[( i * NW + p ) * NOUT + j], l ), fW[fwl( j, p, i )], scale );',
              '            dense.add( lane( Wd[( i * NW + p ) * NOUT + j], l ), fW[fwl( j, p, i )], scale );',
              '          }',
              '      for( int p = 0; p < NW; p++ )',
              '      {',
              '        terminal.add( lane( T[p], l ), ftrace[p], tscale );',
              '        terminal_dense.add( lane( Td[p], l ), ftrace[p], tscale );',
              '        trace.add( lane( Tw[p], l ), ftrace[p], tscale );',
              '      }',
              '    }',
              '  }',
              '  const std::string label = std::string( "%s" ) + " RA=" + std::to_string( RA );' % name,
              '  report( "update", label, sparse.err, 1e-14 );',
              '  report( "update_wl", label, dense.err, 1e-14 );',
              '  report( "terminal", label, terminal.err, 1e-14 );',
              '  report( "terminal_wl", label, terminal_dense.err, 1e-14 );',
              '  report( "trace_wl", label, trace.err, 1e-14 );',
              '}',
              '']
    # the timing: vertex + update, C++ against Fortran, per event
    lines += ['template<int RA>',
              'static void time_update_%s( int repeat )' % name,
              '{',
              '  constexpr int NIN = %d, NB = %d, NOUT = %d, LCUT = NOUT, RB = %d;' % (nin, nb, nout, rank),
              '  constexpr int NW = loop::ncoef( RA + RB );',
              '  VertexInput in;',
              '  in.fill();',
              '  VertexObjects vo( in );',
              '  LoopWf<RA, LCUT, NIN> A;',
              '  A.fill();',
              '  cxtype_sv B[NIN * NB * NOUT], W[LCUT * NW * NOUT];',
              '  std::vector<cplx> fB( MAXLWF * VERTMAX * MAXLWF ), fW( MAXLWF * LOOPMAX * MAXLWF );',
              '  cplx pout[4];',
              '  const int ra = RA, rb = RB, lcut = LCUT, nin = NIN, nout = NOUT;',
              '  double sink = 0;',
              '  double t0 = timer_now();',
              '  for( int n = 0; n < repeat; n++ )',
              '  {',
              '    f_%s( in.pin[0], &in.tw[0][0][0], &in.tp[0][0][0], in.coup[0], in.mw[0], pout, fB.data() );'
              % name.lower(),
              '    f_update_wl( &ra, &rb, A.f[0].data(), &lcut, fB.data(), &nin, &nout, fW.data() );',
              '    sink += fW[n % 7].real();',
              '  }',
              '  const double tf = ( timer_now() - t0 ) / repeat;',
              '  t0 = timer_now();',
              '  for( int n = 0; n < repeat; n++ )',
              '  {',
              '    %s<HostAccessWavefunctions>( %s );' % (name, ', '.join(call_args)),
              '    %s_UPDATE<RA, LCUT>( A.c, B, vo.pout, vo.m, W );' % name,
              '    sink += lane( W[n % 7], 0 ).real();',
              '    asm volatile( "" ::: "memory" ); // the inputs may have changed: no hoisting',
              '  }',
              '  const double tc = ( timer_now() - t0 ) / repeat / NL;',
              '  t0 = timer_now();',
              '  for( int n = 0; n < repeat; n++ )',
              '  {',
              '    %s<HostAccessWavefunctions>( %s );' % (name, ', '.join(call_args)),
              '    loop::update_wl<RA, RB, LCUT, NIN, NOUT>( A.c, B, W );',
              '    sink += lane( W[n % 7], 0 ).real();',
              '    asm volatile( "" ::: "memory" );',
              '  }',
              '  const double td = ( timer_now() - t0 ) / repeat / NL;',
              '  std::printf( "TIME %%-28s RA=%%d fortran %%9.1f ns  cpp %%9.1f ns/event  ratio %%5.2f  dense %%9.1f ns/event  ratio %%5.2f  (%%g)\\n", "%s", RA, 1e9 * tf, 1e9 * tc, tf / tc, 1e9 * td, tf / td, sink * 1e-300 );' % name,
              '}',
              '',
              'static void time_%s( int repeat )' % name,
              '{']
    for ra in range(0, min(max_rank - rank, 3) + 1):
        lines.append('  time_update_%s<%d>( repeat );' % (name, ra))
    lines += ['}', '']
    return '\n'.join(lines + test_lines)


TABLE_TEST = r"""//--- monomial tables and polynomial routines
template<int RA, int RB>
static void check_product()
{
  static int comb[LOOPMAX * VERTMAX], torank[LOOPMAX];
  f_tables( comb, torank );
  int bad = 0;
  for( int l = 0; l < loop::ncoef( RA ); l++ )
    for( int m = 0; m < loop::ncoef( RB ); m++ )
      if( loop::product<RA, RB>.pos[l][m] != comb[l + LOOPMAX * m] ) bad++;
  for( int l = 0; l < loop::ncoef( RA ); l++ )
    if( loop::monomials<RA>.rank[l] != torank[l] ) bad++;
  report( "table", "product " + std::to_string( RA ) + "x" + std::to_string( RB ), bad, 0 );
}

template<int R>
static void check_eval()
{
  Worst eval, merge, inverted;
  for( int trial = 0; trial < 10; trial++ )
  {
    cxtype_sv c[loop::ncoef( R )], q[4];
    std::vector<cplx> fc[NL];
    for( int l = 0; l < NL; l++ ) fc[l].assign( LOOPMAX, cplx( 0 ) );
    for( int n = 0; n < loop::ncoef( R ); n++ )
    {
      cplx v[NL];
      for( int l = 0; l < NL; l++ ) v[l] = fc[l][n] = rcx();
      c[n] = make_cx( v );
    }
    cplx fq[NL][4];
    for( int j = 0; j < 4; j++ )
    {
      cplx v[NL];
      for( int l = 0; l < NL; l++ ) v[l] = fq[l][j] = rcx();
      q[j] = make_cx( v );
    }
    const cxtype_sv value = loop::eval_poly<R>( c, q );
    cxtype_sv minus[4];
    for( int j = 0; j < 4; j++ ) minus[j] = -q[j];
    cxtype_sv cinv[loop::ncoef( R )];
    for( int n = 0; n < loop::ncoef( R ); n++ ) cinv[n] = c[n];
    loop::invert_momenta<R>( cinv );
    const cxtype_sv value_inv = loop::eval_poly<R>( cinv, minus );
    for( int l = 0; l < NL; l++ )
    {
      cplx fvalue;
      const int r = R;
      f_eval_poly( fc[l].data(), &r, fq[l], &fvalue );
      eval.add( lane( value, l ), fvalue, std::abs( fvalue ) + 1e-300 );
      inverted.add( lane( value_inv, l ), fvalue, std::abs( fvalue ) + 1e-300 );
    }
    // MERGE_WL against trace_wl and add_coefs
    LoopWf<R, MAXLWF, MAXLWF> wl;
    wl.fill();
    cplx fconst[NL];
    for( int l = 0; l < NL; l++ ) fconst[l] = rcx();
    const cxtype_sv cconst = make_cx( fconst );
    cxtype_sv t[loop::ncoef( R )], coefs[loop::ncoef( R )];
    for( int n = 0; n < loop::ncoef( R ); n++ ) coefs[n] = cxzero_sv();
    loop::trace_wl<R, MAXLWF>( wl.c, t );
    loop::add_coefs<loop::ncoef( R )>( coefs, t, cconst );
    for( int l = 0; l < NL; l++ )
    {
      std::vector<cplx> fcoefs( LOOPMAX, cplx( 0 ) );
      const int r = R, lcut = MAXLWF;
      f_merge_wl( wl.f[l].data(), &r, &lcut, &fconst[l], fcoefs.data() );
      double scale = 0;
      for( auto& v: fcoefs ) scale = std::max( scale, std::abs( v ) );
      for( int n = 0; n < loop::ncoef( R ); n++ ) merge.add( lane( coefs[n], l ), fcoefs[n], scale );
    }
  }
  report( "eval_poly", "rank " + std::to_string( R ), eval.err, 1e-13 );
  report( "invert", "rank " + std::to_string( R ), inverted.err, 1e-13 );
  report( "merge", "rank " + std::to_string( R ), merge.err, 1e-14 );
}

static void test_tables()
{
%(products)s
%(evals)s
}
"""

MAIN = r"""
int main( int argc, char** argv )
{
  const std::string mode = argc > 1 ? argv[1] : "check";
  if( mode == "time" )
  {
    const int repeat = argc > 2 ? std::atoi( argv[2] ) : 200000;
%(timings)s
    return 0;
  }
  test_tables();
%(tests)s
  std::printf( "%%s: %%d failure(s), %%d lane(s)\n", failures ? "FAILED" : "PASSED", failures, NL );
  return failures ? 1 : 0;
}
"""


#===============================================================================
# Build and run
#===============================================================================

# MadLoop's flags in an NLO output (Template/NLO/Source/make_opts without
# OpenMP; polynomial.f at -O3, Template/NLO/SubProcesses/makefile_loop.inc)
FORTRAN_MADLOOP_FLAGS = ['-O', '-ffixed-line-length-132']
FORTRAN_POLYNOMIAL_FLAGS = ['-O3', '-ffixed-line-length-132']
FORTRAN_NATIVE_FLAGS = ['-O3', '-march=native', '-ffixed-line-length-132']


def gfortran_runtime(fc):
    """The link flags of gfortran's runtime library"""
    for name in ('libgfortran.dylib', 'libgfortran.so', 'libgfortran.a'):
        path = subprocess.run([fc, '-print-file-name=%s' % name], capture_output=True,
                              text=True).stdout.strip()
        if os.path.isabs(path) and os.path.exists(path):
            return ['-L%s' % os.path.dirname(path), '-lgfortran']
    return ['-lgfortran']


def run(command, cwd):
    result = subprocess.run(command, cwd=cwd, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError('%s failed in %s:\n%s\n%s' % (' '.join(command), cwd, result.stdout[-4000:],
                                                          result.stderr[-4000:]))
    return result.stdout


def build(directory, backend='cpu', fortran='madloop', cxxflags=('-O3', '-ffast-math'), exe='driver'):
    """Compile the Fortran routines, the wrappers and the driver; fortran is
    'madloop' (MadLoop's flags: -O for the routines, -O3 for polynomial.f)
    or 'native' (-O3 -march=native for all)"""
    fc = os.environ.get('FC', 'gfortran')
    cxx = os.environ.get('CXX', 'c++')
    fdir = pjoin(directory, 'fortran')
    odir = pjoin(fdir, 'obj_%s' % fortran)
    os.makedirs(odir, exist_ok=True)
    routine_flags = FORTRAN_NATIVE_FLAGS if fortran == 'native' else FORTRAN_MADLOOP_FLAGS
    poly_flags = FORTRAN_NATIVE_FLAGS if fortran == 'native' else FORTRAN_POLYNOMIAL_FLAGS
    objects = []
    def compile_f(source, flags):
        obj = pjoin(odir, os.path.splitext(os.path.basename(source))[0] + '.o')
        run([fc] + list(flags) + ['-I', fdir, '-J', odir, '-c', source, '-o', obj], fdir)
        objects.append(obj)
    compile_f(pjoin(fdir, 'aloha_object.f90'), routine_flags)
    compile_f(pjoin(fdir, 'polynomial.f'), poly_flags)
    for source in sorted(glob.glob(pjoin(fdir, '*.f'))):
        if os.path.basename(source) != 'polynomial.f':
            compile_f(source, routine_flags)
    compile_f(pjoin(fdir, 'wrappers.f90'), [f for f in routine_flags if f != '-ffixed-line-length-132'])
    cdir = pjoin(directory, 'cpp')
    includes = ['-I', pjoin(cdir, 'src'), '-I', pjoin(cdir, 'backend', backend), '-I', pjoin(cdir, 'backend', 'common')]
    arch = []
    if backend == 'simd':
        arch = ['-march=native'] if platform.machine() not in ('arm64', 'aarch64') else []
    executable = pjoin(directory, exe)
    run([cxx, '-std=c++20'] + list(cxxflags) + arch + includes +
        [pjoin(cdir, 'driver.cc')] + objects + gfortran_runtime(fc) + ['-o', executable], cdir)
    return executable


def generate(directory, model_name='loop_sm', wanted=None, max_rank=5, vertex_max_rank=1, madmatrix_output=None):
    """Write the harness for the wanted loop routines of a model; the
    MadMatrix output of the model gives the C++ sources (a tree process of
    the model is generated when none is given)"""
    from madgraph.models import import_ufo
    wanted = STEP0_LOOP_ROUTINES if wanted is None else wanted
    os.makedirs(directory, exist_ok=True)
    if madmatrix_output is None:
        madmatrix_output = pjoin(directory, 'madmatrix_output')
        if not os.path.isdir(madmatrix_output):
            from madgraph.interface.master_interface import MasterCmd
            cmd = MasterCmd()
            cmd.exec_cmd('import model %s' % model_name, errorhandling=False)
            cmd.exec_cmd('generate u u~ > t t~', errorhandling=False)
            cmd.exec_cmd('output standalone %s -f' % madmatrix_output, errorhandling=False)
    # after the output, which empties ALOHA's kernel
    model = import_ufo.import_model(model_name)
    routines = loop_routines(model, wanted)
    fortran_shapes = write_fortran(directory, routines, max_rank, vertex_max_rank)
    cpp_shapes = write_cpp(directory, routines, madmatrix_output, model_name)
    write_driver(directory, cpp_shapes, fortran_shapes, model_name, max_rank, vertex_max_rank)
    return sorted(cpp_shapes)


def check_and_time(directory, backends=('cpu', 'simd'), repeat=100000):
    """Build every combination of Fortran flags (MadLoop's, native), C++
    backend and fast-math, check each binary and time it: one call on one
    node, since only ratios measured in one job compare"""
    failed = False
    for backend in backends:
        for fortran in ('madloop', 'native'):
            for cxxflags in (('-O3', '-ffast-math'), ('-O3', '-fno-fast-math')):
                exe = build(directory, backend, fortran, cxxflags,
                            exe='driver_%s_%s_%s' % (backend, fortran, cxxflags[1].lstrip('-')))
                print('== C++ %s %s, Fortran %s' % (backend, ' '.join(cxxflags), fortran), flush=True)
                result = subprocess.run([exe], cwd=directory, capture_output=True, text=True)
                print(result.stdout.splitlines()[-1] if result.stdout else result.stderr[-2000:], flush=True)
                failed = failed or bool(result.returncode)
                print(run([exe, 'time', str(repeat)], directory), flush=True)
    return not failed


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('directory')
    parser.add_argument('--time', action='store_true', help='also time the routines, every build combination')
    parser.add_argument('--repeat', type=int, default=100000)
    parser.add_argument('--backend', default='cpu', choices=('cpu', 'simd'))
    parser.add_argument('--skip-generate', action='store_true',
                        help='the directory holds a generated harness (built elsewhere, as on a cluster node)')
    options = parser.parse_args()
    if not options.skip_generate:
        generate(options.directory)
    if not options.time:
        print(run([build(options.directory, options.backend)], options.directory))
    else:
        sys.exit(0 if check_and_time(options.directory, repeat=options.repeat) else 1)

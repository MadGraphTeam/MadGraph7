// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Created originally by: A. Valassi (Jul 2020) for the MadGraph7 CUDACPP plugin.
// Further modified by: S. Hageboeck, O. Mattelaer, S. Roiser, J. Teig, A. Valassi (2020-2024).
// Integrated with the MadGraph7 project in Feb 2026.

#ifndef MADMATRIXCONFIG_H
#define MADMATRIXCONFIG_H 1

#include <sstream>
#include <string>

// This build ships MadMatrixVectors.h (the SIMD vector types). The headers every backend
// shares (CPPProcess.h, Parameters.h, HelAmps_<model>.h) include it on this macro, not on
// whether some MadMatrixVectors.h happens to be reachable on the include path.
#define MADMATRIX_HAS_VECTORS_H 1

// simd backend: always built with a plain host compiler, never nvcc/hipcc, so the
// GPU-backend selection macro (see gpu/MadMatrixConfig.h) is deliberately never
// defined here - single-file, all-backend headers rely on that to pick branches.

// Choose floating point precision (for everything but color algebra #537)
// If set from outside with e.g. -DMADMATRIX_FPTYPE_FLOAT, nothing happens (#167)
#if not defined MADMATRIX_FPTYPE_DOUBLE and not defined MADMATRIX_FPTYPE_FLOAT
#define MADMATRIX_FPTYPE_DOUBLE 1 // default
//#define MADMATRIX_FPTYPE_FLOAT 1 // 2x faster
#endif

// Choose floating point precision (for color algebra alone #537)
#if not defined MADMATRIX_FPTYPE2_DOUBLE and not defined MADMATRIX_FPTYPE2_FLOAT
#define MADMATRIX_FPTYPE2_DOUBLE 1 // default
//#define MADMATRIX_FPTYPE2_FLOAT 1 // 2x faster
#endif

// DUAL=1: values with a derivative (Arithmetics/MadMatrixDual.h), in any precision but double-double
#if defined MADMATRIX_DUAL and defined MADMATRIX_DOUBLEDOUBLE
#error DUAL=1 is not supported with FPTYPE=dd
#endif

// Choose whether to inline all HelAmps functions (can gain ~4x, issue #229)
// By default off; set from outside with -DMADMATRIX_INLINE_HELAMPS
//#define MADMATRIX_INLINE_HELAMPS 1

// Complex type in C++: cxsmpl by default, or std::complex (CHOOSE ONLY ONE)
//#define MADMATRIX_CPPCXTYPE_STDCOMPLEX 1 // ~8% slower on float, same on double
#ifdef MADMATRIX_DOUBLEDOUBLE
#include "Arithmetics/CompleXDW/XDW.h" // FPTYPE=dd: DW<double> reals, cxdd complexes (Arithmetics/MadMatrixDouble.h)
#else
#define MADMATRIX_CPPCXTYPE_CXSMPL 1 // default
#endif
#ifdef MADMATRIX_DUAL
#include "Arithmetics/MadMatrixDual.h"
#endif

// SANITY CHECKS
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE_FLOAT
#error You must CHOOSE (ONE AND) ONLY ONE of MADMATRIX_FPTYPE_DOUBLE or MADMATRIX_FPTYPE_FLOAT
#endif
#if defined MADMATRIX_FPTYPE2_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
#error You must CHOOSE (ONE AND) ONLY ONE of MADMATRIX_FPTYPE2_DOUBLE or MADMATRIX_FPTYPE2_FLOAT
#endif
#if defined MADMATRIX_FPTYPE2_DOUBLE and defined MADMATRIX_FPTYPE_FLOAT
#error You cannot use double precision for color algebra and single precision elsewhere
#endif
#if defined MADMATRIX_CPPCXTYPE_STDCOMPLEX and defined MADMATRIX_CPPCXTYPE_CXSMPL
#error You must CHOOSE (ONE AND) ONLY ONE of MADMATRIX_CPPCXTYPE_STDCOMPLEX or MADMATRIX_CPPCXTYPE_CXSMPL for C++
#endif

// NB: namespace madmatrix includes types which are defined in exactly the same way for CPU and GPU builds (see #318 and #725)
namespace madmatrix
{
  // Model parameters: fpmodel (double, with a derivative if DUAL=1)
#ifdef MADMATRIX_DUAL
  typedef Dual<double> fpmodel;
#else
  typedef double fpmodel;
#endif

  // Floating point type (for everything but color algebra #537): fptype
#if defined MADMATRIX_DUAL and defined MADMATRIX_FPTYPE_DOUBLE
  typedef Dual<double> fptype; // double precision and its derivative (16 bytes)
#elif defined MADMATRIX_DUAL
  typedef Dual<float> fptype; // single precision and its derivative (8 bytes)
#elif defined MADMATRIX_DOUBLEDOUBLE
  typedef DW<double> fptype; // double-double (16 bytes)
#elif defined MADMATRIX_FPTYPE_DOUBLE
  typedef double fptype; // double precision (8 bytes, fp64)
#elif defined MADMATRIX_FPTYPE_FLOAT
  typedef float fptype;  // single precision (4 bytes, fp32)
#endif

  // Floating point type (for color algebra alone #537): fptype2
#if defined MADMATRIX_DUAL and defined MADMATRIX_FPTYPE2_DOUBLE
  typedef Dual<double> fptype2; // double precision and its derivative (16 bytes)
#elif defined MADMATRIX_DUAL
  typedef Dual<float> fptype2; // single precision and its derivative (8 bytes)
#elif defined MADMATRIX_DOUBLEDOUBLE
  typedef DW<double> fptype2; // double-double (16 bytes)
#elif defined MADMATRIX_FPTYPE2_DOUBLE
  typedef double fptype2; // double precision (8 bytes, fp64)
#elif defined MADMATRIX_FPTYPE2_FLOAT
  typedef float fptype2; // single precision (4 bytes, fp32)
#endif

  // --- Mixed-precision stage types (3 independent precisions) ---
  // fptype       (== fptype_amp): wavefunctions, helicity amplitudes, ME, vertex
  //                               and polarization computation (MADMATRIX_FPTYPE_*)
  // fptype_momenta (== fptype_denom): momenta storage and in-vertex denominators
  //                               (MADMATRIX_FPTYPE_MOMENTA_*, default fptype)
  // fptype2      (== fptype_colour): color algebra alone (MADMATRIX_FPTYPE2_*)

#if defined MADMATRIX_DUAL and ( defined MADMATRIX_FPTYPE_MOMENTA_DOUBLE or defined MADMATRIX_FPTYPE_DOUBLE )
  typedef double fptype_momenta; // the derivative is taken at fixed momenta
#elif defined MADMATRIX_DUAL
  typedef float fptype_momenta;
#elif defined MADMATRIX_FPTYPE_MOMENTA_DOUBLE
  typedef double fptype_momenta;
#elif defined MADMATRIX_FPTYPE_MOMENTA_FLOAT
  typedef float fptype_momenta;
#else
  typedef fptype fptype_momenta;
#endif
#ifdef MADMATRIX_DUAL
  typedef Dual<fptype_momenta> fptype_denom; // the momenta have no derivative, the masses and widths do
#else
  typedef fptype_momenta fptype_denom; // denominator precision == momenta precision
#endif
  typedef fptype fptype_amp;           // amplitudes/wavefunctions == fptype
  typedef fptype2 fptype_colour;       // color algebra == fptype2

  // Valid precision ordering: colour <= amp <= momenta (4=fp32, 8=fp64)
  static_assert( sizeof( fptype_colour ) <= sizeof( fptype_amp ), "colour precision must not exceed amp precision" );
#ifdef MADMATRIX_DUAL
  static_assert( sizeof( fptype_amp ) <= 2 * sizeof( fptype_momenta ), "amp precision must not exceed momenta precision" );
#else
  static_assert( sizeof( fptype_amp ) <= sizeof( fptype_momenta ), "amp precision must not exceed momenta precision" );
#endif

  // Maximum number of threads per block
  const int ntpbMAX = 1024; // NB: 512 is ok, but 1024 does fail with "too many resources requested for launch"

  // Alignment requirement for using reinterpret_cast with SIMD vectorized code
#if defined MADMATRIX_DOUBLEDOUBLE or defined MADMATRIX_DUAL
  constexpr int cppAlign = 128; // 512-bit of 16-byte double-double (or of doubles with a derivative)
#else
  constexpr int cppAlign = 64; // 64-byte i.e. 512-bit
#endif

  // Retrieve the compiler that was used to build this module
  inline std::string
  getCompiler()
  {
    std::stringstream out;
    // ICX version
#if defined __INTEL_COMPILER
#error "icc is no longer supported: please use icx"
#elif defined __INTEL_LLVM_COMPILER // alternative: __INTEL_CLANG_COMPILER
    out << "icx " << __INTEL_LLVM_COMPILER;
    out << " (";
#endif
    // CLANG version (either as CXX or inside ICX)
#if defined __clang__
#if defined __clang_major__ && defined __clang_minor__ && defined __clang_patchlevel__
#ifdef __APPLE__
    out << "Apple clang " << __clang_major__ << "." << __clang_minor__ << "." << __clang_patchlevel__;
#else
    out << "clang " << __clang_major__ << "." << __clang_minor__ << "." << __clang_patchlevel__;
#endif
#else
    out << "clang UNKNOWKN";
#endif
#else
    // GCC version
#if defined __GNUC__ && defined __GNUC_MINOR__ && defined __GNUC_PATCHLEVEL__
    out << "gcc " << __GNUC__ << "." << __GNUC_MINOR__ << "." << __GNUC_PATCHLEVEL__;
#else
    out << "gcc UNKNOWKN";
#endif
#endif
#if defined __INTEL_LLVM_COMPILER
    out << ")";
#endif
    return out.str();
  }
}

// Expose typedefs outside the namespace
using madmatrix::fptype;
using madmatrix::fptype2;
using madmatrix::fptype_momenta;
using madmatrix::fptype_denom;
using madmatrix::fptype_amp;
using madmatrix::fptype_colour;

// C++ SIMD vectorization width (this will be used to set neppV)
#if defined __AVX512VL__ && defined MADMATRIX_PVW512 // "512z" AVX512 512-bit: 8 (DOUBLE) or 16 (FLOAT)
#ifdef MADMATRIX_FPTYPE_DOUBLE
#define MADMATRIX_SIMD 8
#else
#define MADMATRIX_SIMD 16
#endif
#elif defined __AVX512VL__ // "512y" AVX512 256-bit: 4 (DOUBLE) or 8 (FLOAT) [gcc default]
#ifdef MADMATRIX_FPTYPE_DOUBLE
#define MADMATRIX_SIMD 4
#else
#define MADMATRIX_SIMD 8
#endif
#elif defined __AVX2__ // "avx2" 256-bit: 4 (DOUBLE) or 8 (FLOAT) [clang default]
#ifdef MADMATRIX_FPTYPE_DOUBLE
#define MADMATRIX_SIMD 4
#else
#define MADMATRIX_SIMD 8
#endif
#elif defined __SSE4_2__ // "sse4" SSE4.2 128-bit: 2 (DOUBLE) or 4 (FLOAT) [Power9 default]
#ifdef MADMATRIX_FPTYPE_DOUBLE
#define MADMATRIX_SIMD 2
#else
#define MADMATRIX_SIMD 4
#endif
#elif defined __ARM_NEON // ARM NEON 128-bit: 2 (DOUBLE) or 4 (FLOAT) [ARM default]
#ifdef MADMATRIX_FPTYPE_DOUBLE
#define MADMATRIX_SIMD 2
#else
#define MADMATRIX_SIMD 4
#endif
#else
#error The simd backend needs SSE4.2, AVX2, AVX512 or NEON: use BACKEND=scalar
#endif

// macro for computing denom twice to fill rest of SIMD lane for rest
#if defined MADMATRIX_FPTYPE_FLOAT and defined MADMATRIX_FPTYPE_MOMENTA_DOUBLE
#define MADMATRIX_SIMD_DENOM64 1
#endif

// No-op debug macros (nsight-based debugging is CUDA-only, unused here)
#define mgDebugDeclare() /*noop*/
#define mgDebugInitialise() /*noop*/
#define mgDebug( code, text ) /*noop*/
#define mgDebugFinalise() /*noop*/

// Define empty CUDA/HIP declaration specifiers for C++
#define __global__
#define __host__
#define __device__

// For SANITY CHECKS: check that neppR, neppM, neppV... are powers of two
inline constexpr bool
ispoweroftwo( int n )
{
  return ( n > 0 ) && !( n & ( n - 1 ) );
}

#if __cplusplus < 202002L
#error Unsupported C++ standard: please build with -std=c++20 or later
#endif

// Compiler version support (#96)
#if defined __clang__
#if( __clang_major__ < 11 )
#error Unsupported clang version: please use clang >= 11
#endif
#elif defined __GNUC__
#if( __GNUC__ < 9 ) || ( __GNUC__ == 9 && __GNUC_MINOR__ < 3 )
#error Unsupported gcc version: please gcc >= 9.3
#endif
#endif

#endif // MADMATRIXCONFIG_H

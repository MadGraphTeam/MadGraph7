// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Created originally by: A. Valassi (Nov 2020) for the MadGraph7 CUDACPP plugin.
// Further modified by: S. Roiser, A. Valassi, Z. Wettersten (2020-2024).
// Integrated with the MadGraph7 project in Feb 2026.

#ifndef MADMATRIXVECTORS_H
#define MADMATRIXVECTORS_H 1

#include "MadMatrixCxtypes.h"
#include "MadMatrixFptypes.h"
#ifdef MADMATRIX_DOUBLEDOUBLE
#include "Arithmetics/MadMatrixDoubleSIMD.h"
#endif
#ifdef MADMATRIX_DUAL
#include "Arithmetics/MadMatrixDualSIMD.h"
#endif

#include <cassert>
#include <iostream>
#include <type_traits>

//==========================================================================

//------------------------------
// Vector types - C++
//------------------------------

#ifdef __clang__
// If set: return a pair of (fptype&, fptype&) by non-const reference in cxtype_v::operator[]
// This is forbidden in clang ("non-const reference cannot bind to vector element")
// See also https://stackoverflow.com/questions/26554829
//#define MADMATRIX_HAS_CPPCXTYPEV_BRK 1 // clang test (compilation fails also on clang 12.0, issue #182)
#undef MADMATRIX_HAS_CPPCXTYPEV_BRK // clang default
#elif defined __INTEL_COMPILER
//#define MADMATRIX_HAS_CPPCXTYPEV_BRK 1 // icc default?
#undef MADMATRIX_HAS_CPPCXTYPEV_BRK // icc test
#else
#define MADMATRIX_HAS_CPPCXTYPEV_BRK 1 // gcc default
//#undef MADMATRIX_HAS_CPPCXTYPEV_BRK // gcc test (very slightly slower? issue #172)
#endif

namespace madmatrix
{

  const int neppV = MADMATRIX_SIMD;

  // SANITY CHECK: cppAlign must be a multiple of neppV * sizeof(fptype)
  static_assert( madmatrix::cppAlign % ( neppV * sizeof( fptype ) ) == 0 );

  // SANITY CHECK: check that neppV is a power of two
  static_assert( ispoweroftwo( neppV ), "neppV is not a power of 2" );

  // --- Type definition (using vector compiler extensions: need -march=...)
  // For gcc: https://gcc.gnu.org/onlinedocs/gcc/Vector-Extensions.html
  // For clang: https://clang.llvm.org/docs/LanguageExtensions.html#vectors-and-extended-vectors
#ifdef MADMATRIX_DOUBLEDOUBLE
  typedef dd_v fptype_v;
#elif defined MADMATRIX_DUAL
  typedef DualLanes<fptype::value_type, neppV> fptype_v;
#elif defined __clang__
  typedef fptype fptype_v __attribute__( ( ext_vector_type( neppV ) ) ); // RRRR
#else
  typedef fptype fptype_v __attribute__( ( vector_size( neppV * sizeof(fptype) ), aligned( neppV * sizeof(fptype) ) ) ); // RRRR
#endif

  // Mixed fptypes #537: float for color algebra and double elsewhere
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
  const int neppV2 = MADMATRIX_SIMD * 2;
  static_assert( madmatrix::cppAlign % ( neppV2 * sizeof( fptype2 ) ) == 0 );
  static_assert( ispoweroftwo( neppV2 ), "neppV2 is not a power of 2" );
#if defined MADMATRIX_DUAL
  typedef DualLanes<fptype2::value_type, neppV2> fptype2_v;
#elif defined __clang__
  typedef fptype2 fptype2_v __attribute__( ( ext_vector_type( neppV2 ) ) ); // RRRRRRRR
#else
  typedef fptype2 fptype2_v __attribute__( ( vector_size( neppV2 * sizeof( fptype2 ) ), aligned( neppV2 * sizeof( fptype2 ) ) ) ); // RRRRRRRR
#endif
#else
  typedef fptype_v fptype2_v;
#endif

  // FP64 vector with the FP32 lane count (FPTYPE=v): one native type, so the compiler keeps it in registers.
#ifdef MADMATRIX_SIMD_DENOM64
  constexpr int neppVD = neppV / 2;
  static_assert( neppV % 2 == 0, "neppV must be even for SIMD denom64" );
#ifdef __clang__
  typedef fptype_momenta fptype_momenta_nv __attribute__( ( ext_vector_type( neppV ), aligned( neppVD * sizeof( fptype_momenta ) ) ) );
#else
  typedef fptype_momenta fptype_momenta_nv __attribute__( ( vector_size( neppV * sizeof( fptype_momenta ) ), aligned( neppVD * sizeof( fptype_momenta ) ) ) );
#endif
  static_assert( sizeof( fptype_momenta_nv ) == neppV * sizeof( fptype_momenta ), "fptype_momenta_nv must hold one FP64 value per FP32 lane" );
  // Broadcast in one native register, then copy it into both halves: a broadcast straight into
  // the double-width type goes through one scalar store per lane (store-forwarding stalls).
#ifdef __clang__
  typedef fptype_momenta fptype_denom_hv __attribute__( ( ext_vector_type( neppVD ) ) );
#else
  typedef fptype_momenta fptype_denom_hv __attribute__( ( vector_size( neppVD * sizeof( fptype_momenta ) ) ) );
#endif
  inline fptype_momenta_nv fpdenom_bcast( fptype_momenta s )
  {
    const fptype_denom_hv half = fptype_denom_hv{} + s;
    fptype_momenta_nv out;
    __builtin_memcpy( &out, &half, sizeof( half ) );
    __builtin_memcpy( reinterpret_cast<char*>( &out ) + sizeof( half ), &half, sizeof( half ) );
    return out;
  }
#ifndef MADMATRIX_DUAL
  typedef fptype_momenta_nv fptype_denom_sv;
  inline fptype_v fpdenom_narrow( const fptype_denom_sv& p ) { return __builtin_convertvector( p, fptype_v ); }
  inline fptype_denom_sv fpdenom_widen( const fptype_v& f ) { return __builtin_convertvector( f, fptype_denom_sv ); }
#else // the momenta have no derivative, the denominators do
  typedef Dual<dualnum::native_t<fptype_momenta, neppV>> fptype_denom_sv;
  inline fptype_denom_sv fpdenom_bcast( const fptype_denom& s ) { return fptype_denom_sv( fpdenom_bcast( s.val() ), fpdenom_bcast( s.tan() ) ); }
#endif
#endif

  // --- Type definition (using vector compiler extensions: need -march=...)
#ifdef MADMATRIX_DOUBLEDOUBLE
  typedef cxdd_v cxtype_v;
#elif defined MADMATRIX_DUAL
  typedef cxDual<dualnum::native_t<fptype::value_type, neppV>> cxtype_v;
#else
  class cxtype_v // no need for "class alignas(2*sizeof(fptype_v)) cxtype_v"
  {
  public:
    // Array initialization: zero-out as "{0}" (C and C++) or as "{}" (C++ only)
    // See https://en.cppreference.com/w/c/language/array_initialization#Notes
    cxtype_v()
      : m_real{ 0 }, m_imag{ 0 } {} // RRRR=0000 IIII=0000
    cxtype_v( const cxtype_v& ) = default;
    cxtype_v( cxtype_v&& ) = default;
    cxtype_v( const fptype_v& r, const fptype_v& i )
      : m_real( r ), m_imag( i ) {}
    cxtype_v( const fptype_v& r )
      : m_real( r ), m_imag{ 0 } {} // IIII=0000
    cxtype_v( const fptype& r )
      : m_real( fptype_v{} + r ), m_imag{ 0 } {} // IIII=0000
    template<typename FP2>
    cxtype_v( const madmatrix::cxsmpl<FP2>& c ) // broadcast a scalar complex (amp precision)
      : m_real( fptype_v{} + fptype( c.real() ) ), m_imag( fptype_v{} + fptype( c.imag() ) ) {}
#ifdef MADMATRIX_CPPCXTYPE_STDCOMPLEX
    template<typename FP2>
    cxtype_v( const std::complex<FP2>& c )
      : m_real( fptype_v{} + fptype( c.real() ) ), m_imag( fptype_v{} + fptype( c.imag() ) ) {}
#endif
    cxtype_v& operator=( const cxtype_v& ) = default;
    cxtype_v& operator=( cxtype_v&& ) = default;
    cxtype_v& operator+=( const cxtype_v& c )
    {
      m_real += c.real();
      m_imag += c.imag();
      return *this;
    }
    cxtype_v& operator-=( const cxtype_v& c )
    {
      m_real -= c.real();
      m_imag -= c.imag();
      return *this;
    }
#ifdef MADMATRIX_HAS_CPPCXTYPEV_BRK
    // NB: THIS IS THE FUNDAMENTAL DIFFERENCE BETWEEN MADMATRIX_HAS_CPPCXTYPEV_BRK DEFINED AND NOT DEFINED
    // NB: the alternative "clang" implementation is simpler: it simply does not have any bracket operator[]
    //cxtype_ref operator[]( size_t i ) const { return cxtype_ref( m_real[i], m_imag[i] ); } // gcc14.2 build fails #1004
    cxtype_ref operator[]( size_t i ) { return cxtype_ref( m_real[i], m_imag[i] ); }
    cxtype operator[]( size_t i ) const { return cxtype( m_real[i], m_imag[i] ); }
#endif
    const fptype_v& real() const
    {
      return m_real;
    }
    const fptype_v& imag() const { return m_imag; }
  private:
    fptype_v m_real, m_imag; // RRRRIIII
  };
#endif

#if defined MADMATRIX_SIMD_DENOM64 and defined MADMATRIX_DUAL
  typedef cxDual<dualnum::native_t<fptype_momenta, neppV>> cxtype_denom_sv;
#elif defined MADMATRIX_SIMD_DENOM64
  // complex type to hold 2x the SIMD lane, operators work on both halves (autovector) narrow to cxtype
  class cxtype_denom_sv
  {
  public:
    cxtype_denom_sv() {}
    cxtype_denom_sv( const fptype_denom_sv& r, const fptype_denom_sv& i ) : m_real( r ), m_imag( i ) {}
    cxtype_denom_sv( fptype_momenta r, fptype_momenta i ) : m_real( fpdenom_bcast( r ) ), m_imag( fpdenom_bcast( i ) ) {}          // cId( 0., 1. )
    explicit cxtype_denom_sv( const cxtype_v& c ) : m_real( fpdenom_widen( c.real() ) ), m_imag( fpdenom_widen( c.imag() ) ) {} // COUP (FP32 complex)
    template<typename FP2>
    cxtype_denom_sv( const madmatrix::cxsmpl<FP2>& c ) : m_real( fpdenom_bcast( c.real() ) ), m_imag( fpdenom_bcast( c.imag() ) ) {} // scalar complex
#ifdef MADMATRIX_CPPCXTYPE_STDCOMPLEX
    template<typename FP2>
    cxtype_denom_sv( const std::complex<FP2>& c ) : m_real( fpdenom_bcast( c.real() ) ), m_imag( fpdenom_bcast( c.imag() ) ) {}
#endif
    const fptype_denom_sv& real() const { return m_real; }
    const fptype_denom_sv& imag() const { return m_imag; }
    explicit operator cxtype_v() const { return cxtype_v( fpdenom_narrow( m_real ), fpdenom_narrow( m_imag ) ); }
  private:
    fptype_denom_sv m_real, m_imag;
  };
  inline cxtype_denom_sv operator+( const cxtype_denom_sv& a ) { return a; }
  inline cxtype_denom_sv operator-( const cxtype_denom_sv& a ) { return { -a.real(), -a.imag() }; }
  inline cxtype_denom_sv operator+( const cxtype_denom_sv& a, const cxtype_denom_sv& b ) { return { a.real() + b.real(), a.imag() + b.imag() }; }
  inline cxtype_denom_sv operator-( const cxtype_denom_sv& a, const cxtype_denom_sv& b ) { return { a.real() - b.real(), a.imag() - b.imag() }; }
  inline cxtype_denom_sv operator+( const fptype_denom_sv& a, const cxtype_denom_sv& b ) { return { a + b.real(), b.imag() }; }
  inline cxtype_denom_sv operator+( const cxtype_denom_sv& a, const fptype_denom_sv& b ) { return { a.real() + b, a.imag() }; }
  inline cxtype_denom_sv operator-( const fptype_denom_sv& a, const cxtype_denom_sv& b ) { return { a - b.real(), -b.imag() }; }
  inline cxtype_denom_sv operator-( const cxtype_denom_sv& a, const fptype_denom_sv& b ) { return { a.real() - b, a.imag() }; }
  inline cxtype_denom_sv operator*( const cxtype_denom_sv& a, const fptype_denom_sv& b ) { return { a.real() * b, a.imag() * b }; }
  inline cxtype_denom_sv operator*( const fptype_denom_sv& a, const cxtype_denom_sv& b ) { return b * a; }
  inline cxtype_denom_sv operator*( const cxtype_denom_sv& a, const cxtype_denom_sv& b )
  {
    return { a.real() * b.real() - a.imag() * b.imag(), a.real() * b.imag() + a.imag() * b.real() };
  }
  inline cxtype_denom_sv operator/( const cxtype_denom_sv& a, const cxtype_denom_sv& b )
  {
    const fptype_denom_sv n = b.real() * b.real() + b.imag() * b.imag();
    const fptype_denom_sv rn = fpdenom_bcast( 1. ) / n;
    return { ( a.real() * b.real() + a.imag() * b.imag() ) * rn, ( a.imag() * b.real() - a.real() * b.imag() ) * rn };
  }
  inline cxtype_denom_sv operator/( const cxtype_denom_sv& a, const fptype_denom_sv& b )
  {
    const fptype_denom_sv rb = fpdenom_bcast( 1. ) / b;
    return { a.real() * rb, a.imag() * rb };
  }
  // Scalar operands (M, W, Ccoeff): gcc vector types do not convert implicitly from a scalar.
  inline cxtype_denom_sv operator+( fptype_momenta a, const cxtype_denom_sv& b ) { return fpdenom_bcast( a ) + b; }
  inline cxtype_denom_sv operator+( const cxtype_denom_sv& a, fptype_momenta b ) { return a + fpdenom_bcast( b ); }
  inline cxtype_denom_sv operator-( fptype_momenta a, const cxtype_denom_sv& b ) { return fpdenom_bcast( a ) - b; }
  inline cxtype_denom_sv operator-( const cxtype_denom_sv& a, fptype_momenta b ) { return a - fpdenom_bcast( b ); }
  inline cxtype_denom_sv operator*( fptype_momenta a, const cxtype_denom_sv& b ) { return fpdenom_bcast( a ) * b; }
  inline cxtype_denom_sv operator*( const cxtype_denom_sv& a, fptype_momenta b ) { return a * fpdenom_bcast( b ); }
  inline cxtype_denom_sv operator/( const cxtype_denom_sv& a, fptype_momenta b ) { return a / fpdenom_bcast( b ); }
  inline cxtype_denom_sv operator/( const fptype_denom_sv& a, const cxtype_denom_sv& b )
  {
    const fptype_denom_sv n = b.real() * b.real() + b.imag() * b.imag();
    const fptype_denom_sv rn = fpdenom_bcast( 1. ) / n;
    return { a * b.real() * rn, -a * b.imag() * rn };
  }
  inline cxtype_denom_sv operator/( fptype_momenta a, const cxtype_denom_sv& b ) { return fpdenom_bcast( a ) / b; }
#endif

  // --- Type definition (using vector compiler extensions: need -march=...)
#ifdef __clang__ // https://clang.llvm.org/docs/LanguageExtensions.html#vectors-and-extended-vectors
  typedef unsigned int uint_v __attribute__( ( ext_vector_type( neppV ) ) );
#if defined MADMATRIX_FPTYPE_DOUBLE
  typedef long int bool_v __attribute__( ( ext_vector_type( neppV ) ) ); // bbbb
#elif defined MADMATRIX_FPTYPE_FLOAT
  typedef int bool_v __attribute__( ( ext_vector_type( neppV ) ) );                         // bbbb
#endif
#else // gcc
  typedef unsigned int uint_v __attribute__( ( vector_size( neppV * sizeof( unsigned int ) ), aligned( neppV * sizeof( unsigned int ) ) ) );
#if defined MADMATRIX_FPTYPE_DOUBLE
  typedef long int bool_v __attribute__( ( vector_size( neppV * sizeof( long int ) ), aligned( neppV * sizeof( long int ) ) ) ); // bbbb
#elif defined MADMATRIX_FPTYPE_FLOAT
  typedef int bool_v __attribute__( ( vector_size( neppV * sizeof( int ) ), aligned( neppV * sizeof( int ) ) ) ); // bbbb
#endif
#endif

}

//--------------------------------------------------------------------------

//==========================================================================

namespace madmatrix
{

  // Printout to stream for user defined types

#ifndef MADMATRIX_CPPCXTYPE_CXSMPL // operator<< for cxsmpl has already been defined!
  inline std::ostream&
  operator<<( std::ostream& out, const cxtype& c )
  {
    out << "[" << cxreal( c ) << "," << cximag( c ) << "]";
    //out << cxreal(c) << "+i" << cximag(c);
    return out;
  }
#endif

  inline std::ostream&
  operator<<( std::ostream& out, const fptype_v& v )
  {
    out << "{ " << v[0];
    for( int i = 1; i < neppV; i++ ) out << ", " << v[i];
    out << " }";
    return out;
  }

#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
  inline std::ostream&
  operator<<( std::ostream& out, const fptype2_v& v )
  {
    out << "{ " << v[0];
    for( int i = 1; i < neppV2; i++ ) out << ", " << v[i];
    out << " }";
    return out;
  }
#endif

#if not defined MADMATRIX_DOUBLEDOUBLE and not defined MADMATRIX_DUAL
  inline std::ostream&
  operator<<( std::ostream& out, const cxtype_v& v )
  {
#ifdef MADMATRIX_HAS_CPPCXTYPEV_BRK
    out << "{ " << v[0];
    for( int i = 1; i < neppV; i++ ) out << ", " << v[i];
#else
    out << "{ " << cxmake( v.real()[0], v.imag()[0] );
    for( int i = 1; i < neppV; i++ ) out << ", " << cxmake( v.real()[i], v.imag()[i] );
#endif
    out << " }";
    return out;
  }
#endif

  inline std::ostream&
  operator<<( std::ostream& out, const uint_v& v )
  {
    out << "{ " << v[0];
    for( int i = 1; i < neppV; i++ ) out << ", " << v[i];
    out << " }";
    return out;
  }

  //--------------------------------------------------------------------------

#if not defined MADMATRIX_DOUBLEDOUBLE and not defined MADMATRIX_DUAL
  // Functions and operators for fptype_v

  inline fptype_v
  fpsqrt( const volatile fptype_v& v ) // volatile fixes #736
  {
    const fptype_v w = v;
    const bool_v positive = w > 0;
    const fptype_v safe = positive ? w : fptype_v{} + 1; // fast-math sqrt may be x*rsqrt(x), 0*inf at x == 0
    fptype_v out = {}; // avoid warning 'out' may be used uninitialized: see #594
    for( int i = 0; i < neppV; i++ ) out[i] = fpsqrt( safe[i] );
    return positive ? out : fptype_v{}; // 0 in lanes with v <= 0 or NaN
  }

  inline fptype_v
  fpsqrt( const fptype_v& v )
  {
    // See https://stackoverflow.com/questions/18921049/gcc-vector-extensions-sqrt
    fptype_v out = {}; // avoid warning 'out' may be used uninitialized: see #594
    for( int i = 0; i < neppV; i++ ) out[i] = fpsqrt( v[i] );
    return out;
  }

  inline bool_v
  fpsignbit( const fptype_v& v )
  {
    return v < 0; // -0.0 not negative, no 0/0 in helas at pp == 0. Scalar std::signbit differs without -ffast-math.
  }

  //--------------------------------------------------------------------------

  // Functions and operators for cxtype_v


  /*
  inline cxtype_v
  cxvmake( const cxtype c )
  {
    cxtype_v out;
    for ( int i=0; i<neppV; i++ ) out[i] = c;
    return out;
  }
  */

  inline cxtype_v
  cxmake( const fptype_v& r, const fptype_v& i )
  {
    return cxtype_v( r, i );
  }

  inline cxtype_v
  cxmake( const fptype_v& r, const fptype& i )
  {
    //return cxtype_v( r, fptype_v{i} ); // THIS WAS A BUG! #339
    return cxtype_v( r, fptype_v{} + i ); // IIII=0000+i=iiii
  }

  inline cxtype_v
  cxmake( const fptype& r, const fptype_v& i )
  {
    //return cxtype_v( fptype_v{r}, i ); // THIS WAS A BUG! #339
    return cxtype_v( fptype_v{} + r, i ); // IIII=0000+r=rrrr
  }

  inline const fptype_v&
  cxreal( const cxtype_v& c )
  {
    return c.real(); // returns by reference
  }

  inline const fptype_v&
  cximag( const cxtype_v& c )
  {
    return c.imag(); // returns by reference
  }

  inline const cxtype_v
  cxconj( const cxtype_v& c )
  {
    return cxtype_v( c.real(), -c.imag() );
  }

  inline cxtype_v
  operator+( const cxtype_v& a, const cxtype_v& b )
  {
    return cxtype_v( a.real() + b.real(), a.imag() + b.imag() );
  }

  inline cxtype_v
  operator+( const fptype_v& a, const cxtype_v& b )
  {
    return cxtype_v( a + b.real(), b.imag() );
  }

  inline cxtype_v
  operator+( const cxtype_v& a, const fptype_v& b )
  {
    return cxtype_v( a.real() + b, a.imag() );
  }

  inline cxtype_v
  operator+( const cxtype& a, const cxtype_v& b )
  {
    return cxtype_v( a.real() + b.real(), a.imag() + b.imag() );
  }

  inline cxtype_v
  operator+( const cxtype_v& a, const cxtype& b )
  {
    return cxtype_v( a.real() + b.real(), a.imag() + b.imag() );
  }

  inline cxtype_v
  operator+( const fptype& a, const cxtype_v& b )
  {
    return cxtype_v( a + b.real(), b.imag() );
  }

  inline cxtype_v
  operator+( const cxtype_v& a, const fptype& b )
  {
    return cxtype_v( a.real() + b, a.imag() );
  }

  inline const cxtype_v&
  operator+( const cxtype_v& a )
  {
    return a;
  }

  inline cxtype_v
  operator-( const cxtype_v& a, const cxtype_v& b )
  {
    return cxtype_v( a.real() - b.real(), a.imag() - b.imag() );
  }

  inline cxtype_v
  operator-( const fptype& a, const cxtype_v& b )
  {
    return cxtype_v( a - b.real(), -b.imag() );
  }

  inline cxtype_v
  operator-( const cxtype_v& a )
  {
    return 0 - a;
  }

  inline cxtype_v
  operator-( const cxtype_v& a, const fptype& b )
  {
    return cxtype_v( a.real() - b, a.imag() );
  }

  inline cxtype_v
  operator-( const fptype_v& a, const cxtype_v& b )
  {
    return cxtype_v( a - b.real(), -b.imag() );
  }

  inline cxtype_v
  operator-( const cxtype_v& a, const fptype_v& b )
  {
    return cxtype_v( a.real() - b, a.imag() );
  }

  inline cxtype_v
  operator-( const fptype_v& a, const cxtype& b )
  {
    return cxtype_v( a - b.real(), fptype_v{} - b.imag() ); // IIII=0000-b.imag()
  }

  inline cxtype_v
  operator-( const cxtype& a, const cxtype_v& b )
  {
    return cxtype_v( a.real() - b.real(), a.imag() - b.imag() );
  }

  inline cxtype_v
  operator-( const cxtype_v& a, const cxtype& b )
  {
    return cxtype_v( a.real() - b.real(), a.imag() - b.imag() );
  }

  inline cxtype_v
  operator*( const cxtype_v& a, const cxtype_v& b )
  {
    return cxtype_v( a.real() * b.real() - a.imag() * b.imag(), a.imag() * b.real() + a.real() * b.imag() );
  }

  inline cxtype_v
  operator*( const cxtype& a, const cxtype_v& b )
  {
    return cxtype_v( a.real() * b.real() - a.imag() * b.imag(), a.imag() * b.real() + a.real() * b.imag() );
  }

  inline cxtype_v
  operator*( const cxtype_v& a, const cxtype& b )
  {
    return cxtype_v( a.real() * b.real() - a.imag() * b.imag(), a.imag() * b.real() + a.real() * b.imag() );
  }

  inline cxtype_v
  operator*( const fptype& a, const cxtype_v& b )
  {
    return cxtype_v( a * b.real(), a * b.imag() );
  }

  inline cxtype_v
  operator*( const cxtype_v& a, const fptype& b )
  {
    return cxtype_v( a.real() * b, a.imag() * b );
  }

  inline cxtype_v
  operator*( const fptype_v& a, const cxtype_v& b )
  {
    return cxtype_v( a * b.real(), a * b.imag() );
  }

  inline cxtype_v
  operator*( const cxtype_v& a, const fptype_v& b )
  {
    return cxtype_v( a.real() * b, a.imag() * b );
  }

  inline cxtype_v
  operator*( const fptype_v& a, const cxtype& b )
  {
    return cxtype_v( a * b.real(), a * b.imag() );
  }

  inline cxtype_v
  operator*( const cxtype& a, const fptype_v& b )
  {
    return cxtype_v( a.real() * b, a.imag() * b );
  }

  inline cxtype_v
  operator/( const cxtype_v& a, const cxtype_v& b )
  {
    fptype_v bnorm = b.real() * b.real() + b.imag() * b.imag();
    const fptype_v rnorm = fptype( 1 ) / bnorm;
    return cxtype_v( ( a.real() * b.real() + a.imag() * b.imag() ) * rnorm,
                     ( a.imag() * b.real() - a.real() * b.imag() ) * rnorm );
  }

  inline cxtype_v
  operator/( const cxtype& a, const cxtype_v& b )
  {
    fptype_v bnorm = b.real() * b.real() + b.imag() * b.imag();
    const fptype_v rnorm = fptype( 1 ) / bnorm;
    return cxtype_v( ( cxreal( a ) * b.real() + cximag( a ) * b.imag() ) * rnorm,
                     ( cximag( a ) * b.real() - cxreal( a ) * b.imag() ) * rnorm );
  }

  inline cxtype_v
  operator/( const fptype& a, const cxtype_v& b )
  {
    fptype_v bnorm = b.real() * b.real() + b.imag() * b.imag();
    const fptype_v rnorm = fptype( 1 ) / bnorm;
    return cxtype_v( ( a * b.real() ) * rnorm, ( -a * b.imag() ) * rnorm );
  }

  inline cxtype_v
  operator/( const cxtype_v& a, const fptype_v& b )
  {
    return cxtype_v( a.real() / b, a.imag() / b );
  }

  inline cxtype_v
  operator/( const cxtype_v& a, const fptype& b )
  {
    return cxtype_v( a.real() / b, a.imag() / b );
  }

  inline cxtype_v
  operator/( const cxtype_v& a, const cxtype& b )
  {
    const fptype bnorm = b.real() * b.real() + b.imag() * b.imag();
    const fptype rnorm = fptype( 1 ) / bnorm;
    return cxtype_v( ( a.real() * b.real() + a.imag() * b.imag() ) * rnorm,
                     ( a.imag() * b.real() - a.real() * b.imag() ) * rnorm );
  }

  //--------------------------------------------------------------------------

  // Functions and operators for bool_v (ternary and masks)
  // Masks are comparison results (0 or -1): gcc selects on mask != 0, clang on the sign bit.


  inline fptype_v
  fpternary( const bool_v& mask, const fptype_v& a, const fptype_v& b )
  {
    return mask ? a : b;
  }

  inline fptype_v
  fpternary( const bool_v& mask, const fptype_v& a, const fptype& b )
  {
    return mask ? a : ( fptype_v{} + b );
  }

  inline fptype_v
  fpternary( const bool_v& mask, const fptype& a, const fptype_v& b )
  {
    return mask ? ( fptype_v{} + a ) : b;
  }

  inline fptype_v
  fpternary( const bool_v& mask, const fptype& a, const fptype& b )
  {
    return mask ? ( fptype_v{} + a ) : ( fptype_v{} + b );
  }

  inline cxtype_v
  cxternary( const bool_v& mask, const cxtype_v& a, const cxtype_v& b )
  {
    return cxtype_v( fpternary( mask, a.real(), b.real() ), fpternary( mask, a.imag(), b.imag() ) );
  }

  inline cxtype_v
  cxternary( const bool_v& mask, const cxtype_v& a, const cxtype& b )
  {
    return cxtype_v( fpternary( mask, a.real(), b.real() ), fpternary( mask, a.imag(), b.imag() ) );
  }

  inline cxtype_v
  cxternary( const bool_v& mask, const cxtype& a, const cxtype_v& b )
  {
    return cxtype_v( fpternary( mask, a.real(), b.real() ), fpternary( mask, a.imag(), b.imag() ) );
  }

  inline cxtype_v
  cxternary( const bool_v& mask, const cxtype& a, const cxtype& b )
  {
    return cxtype_v( fpternary( mask, a.real(), b.real() ), fpternary( mask, a.imag(), b.imag() ) );
  }
#endif

  /*
  inline bool
  maskor( const bool_v& mask )
  {
    bool out = false;
    for ( int i=0; i<neppV; i++ ) out = out || mask[i];
    return out;
  }
  */

  inline bool
  maskand( const bool_v& mask )
  {
    bool out = true;
    for( int i = 0; i < neppV; i++ ) out = out && mask[i];
    return out;
  }


  //--------------------------------------------------------------------------

  // Functions and operators for fptype_v (min/max)


  inline fptype_v
  fpmax( const fptype_v& a, const fptype_v& b )
  {
    return fpternary( ( b < a ), a, b );
  }

  inline fptype_v
  fpmax( const fptype_v& a, const fptype& b )
  {
    return fpternary( ( b < a ), a, b );
  }

  /*
  inline fptype_v
  fpmax( const fptype& a, const fptype_v& b )
  {
    return fpternary( ( b < a ), a, b );
  }
  */

  inline fptype_v
  fpmin( const fptype_v& a, const fptype_v& b )
  {
    return fpternary( ( a < b ), a, b );
  }

  /*
  inline fptype_v
  fpmin( const fptype_v& a, const fptype& b )
  {
    return fpternary( ( a < b ), a, b );
  }

  inline fptype_v
  fpmin( const fptype& a, const fptype_v& b )
  {
    return fpternary( ( a < b ), a, b );
  }
  */

  //--------------------------------------------------------------------------

  // Vector wrapper over RRRRIIII floating point vectors (cxtype_v_ref)
  // The cxtype_v_ref class (a non-const reference to two fptype_v variables) was originally designed for MemoryAccessCouplings.
  class cxtype_v_ref
  {
  public:
    cxtype_v_ref() = delete;
    cxtype_v_ref( const cxtype_v_ref& ) = delete;
    cxtype_v_ref( cxtype_v_ref&& ) = default; // copy refs
    cxtype_v_ref( fptype_v& r, fptype_v& i )
      : m_preal( &r ), m_pimag( &i ) {} // copy refs
    cxtype_v_ref& operator=( const cxtype_v_ref& ) = delete;
    cxtype_v_ref& operator=( cxtype_v_ref&& c ) = delete;
    cxtype_v_ref& operator=( const cxtype_v& c )
    {
      *m_preal = cxreal( c );
      *m_pimag = cximag( c );
      return *this;
    } // copy values
    __host__ __device__ operator cxtype_v() const { return cxmake( *m_preal, *m_pimag ); }
  private:
    fptype_v *m_preal, *m_pimag; // RRRRIIII
  };


  //--------------------------------------------------------------------------

  // Functions and operators for fptype2_v

#if defined MADMATRIX_DUAL and defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT

  template<typename V>
  inline fptype2_v
  fpvmerge( const Dual<V>& v1, const Dual<V>& v2 )
  {
    return Dual<fptype2_v::V>( dualnum::merge<fptype2_v::V>( v1.val(), v2.val() ), dualnum::merge<fptype2_v::V>( v1.tan(), v2.tan() ) );
  }

  template<int First>
  inline fptype_v
  fpvsplit( const Dual<fptype2_v::V>& v )
  {
    return Dual<fptype_v::V>( dualnum::split<fptype_v::V, First>( v.val() ), dualnum::split<fptype_v::V, First>( v.tan() ) );
  }
  inline fptype_v fpvsplit0( const fptype2_v& v ) { return fpvsplit<0>( v ); }
  inline fptype_v fpvsplit1( const fptype2_v& v ) { return fpvsplit<neppV>( v ); }

#elif defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT

  inline fptype2_v
  fpvmerge( const fptype_v& v1, const fptype_v& v2 )
  {
    // This code is not very efficient! It makes mixed precision FFV/color not faster than double on C++ (#537).
    // I considered various alternatives, including
    // - in gcc12 and clang, __builtin_shufflevector (works with different vector lengths, BUT the same fptype...)
    // - casting vector(4)double to vector(4)float and then assigning via reinterpret_cast... but how to do the cast?
    // Probably the best solution is intrinsics?
    // - see https://stackoverflow.com/questions/5139363
    // - see https://stackoverflow.com/questions/54518744
    /*
    fptype2_v out;
    for( int ieppV = 0; ieppV < neppV; ieppV++ )
    {
      out[ieppV] = v1[ieppV];
      out[ieppV+neppV] = v2[ieppV];
    }
    return out;
    */
#if MADMATRIX_SIMD == 2
    fptype2_v out =
      { (fptype2)v1[0], (fptype2)v1[1], (fptype2)v2[0], (fptype2)v2[1] };
#elif MADMATRIX_SIMD == 4
    fptype2_v out =
      { (fptype2)v1[0], (fptype2)v1[1], (fptype2)v1[2], (fptype2)v1[3], (fptype2)v2[0], (fptype2)v2[1], (fptype2)v2[2], (fptype2)v2[3] };
#elif MADMATRIX_SIMD == 8
    fptype2_v out =
      { (fptype2)v1[0], (fptype2)v1[1], (fptype2)v1[2], (fptype2)v1[3], (fptype2)v1[4], (fptype2)v1[5], (fptype2)v1[6], (fptype2)v1[7], (fptype2)v2[0], (fptype2)v2[1], (fptype2)v2[2], (fptype2)v2[3], (fptype2)v2[4], (fptype2)v2[5], (fptype2)v2[6], (fptype2)v2[7] };
#endif
    return out;
  }

  inline fptype_v
  fpvsplit0( const fptype2_v& v )
  {
    /*
    fptype_v out = {}; // see #594
    for( int ieppV = 0; ieppV < neppV; ieppV++ )
    {
      out[ieppV] = v[ieppV];
    }
    */
#if MADMATRIX_SIMD == 2
    fptype_v out =
      { (fptype)v[0], (fptype)v[1] };
#elif MADMATRIX_SIMD == 4
    fptype_v out =
      { (fptype)v[0], (fptype)v[1], (fptype)v[2], (fptype)v[3] };
#elif MADMATRIX_SIMD == 8
    fptype_v out =
      { (fptype)v[0], (fptype)v[1], (fptype)v[2], (fptype)v[3], (fptype)v[4], (fptype)v[5], (fptype)v[6], (fptype)v[7] };
#endif
    return out;
  }

  inline fptype_v
  fpvsplit1( const fptype2_v& v )
  {
    /*
    fptype_v out = {}; // see #594
    for( int ieppV = 0; ieppV < neppV; ieppV++ )
    {
      out[ieppV] = v[ieppV+neppV];
    }
    */
#if MADMATRIX_SIMD == 2
    fptype_v out =
      { (fptype)v[2], (fptype)v[3] };
#elif MADMATRIX_SIMD == 4
    fptype_v out =
      { (fptype)v[4], (fptype)v[5], (fptype)v[6], (fptype)v[7] };
#elif MADMATRIX_SIMD == 8
    fptype_v out =
      { (fptype)v[8], (fptype)v[9], (fptype)v[10], (fptype)v[11], (fptype)v[12], (fptype)v[13], (fptype)v[14], (fptype)v[15] };
#endif
    return out;
  }


#endif // #if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT


  //==========================================================================

  //==========================================================================

  // Scalar-or-vector types: vector in this backend.
  // 3 mixed-precision stages: _amp (== fptype), _momenta (== _denom), _colour (== fptype2).
  typedef bool_v bool_sv;
  typedef fptype_v fptype_sv;
  typedef fptype2_v fptype2_sv;
  typedef uint_v uint_sv;
  typedef cxtype_v cxtype_sv;
  typedef cxtype_v_ref cxtype_sv_ref;
  typedef fptype_v fptype_amp_v;              typedef fptype_v fptype_amp_sv;
  typedef cxtype_v cxtype_amp_v;              typedef cxtype_v cxtype_amp_sv;
  typedef fptype2_v fptype_colour_v;          typedef fptype2_v fptype_colour_sv;
  typedef cxtype_v cxtype_colour_v;           typedef cxtype_v cxtype_colour_sv;
#if defined MADMATRIX_DUAL
  // Momenta: native vectors, without a derivative. Denominators: with the derivative of the masses and widths.
#ifdef MADMATRIX_SIMD_DENOM64
  typedef fptype_momenta_nv fptype_momenta_v;   typedef fptype_momenta_nv fptype_momenta_sv;
  typedef fptype_denom_sv fptype_denom_v;
#else
  typedef fptype_v::V fptype_momenta_v;         typedef fptype_v::V fptype_momenta_sv;
  typedef Dual<fptype_v::V> fptype_denom_v;     typedef Dual<fptype_v::V> fptype_denom_sv;
  typedef cxtype_v cxtype_denom_sv;
#endif
  typedef cxtype_denom_sv cxtype_momenta_v;     typedef cxtype_denom_sv cxtype_momenta_sv;
  typedef cxtype_denom_sv cxtype_denom_v;
#elif defined MADMATRIX_SIMD_DENOM64
  // FPTYPE=v: momenta computed 2x to fill for rest
  typedef fptype_denom_sv fptype_momenta_v;     typedef fptype_denom_sv fptype_momenta_sv;
  typedef fptype_denom_sv fptype_denom_v;
  typedef cxtype_denom_sv cxtype_momenta_v;     typedef cxtype_denom_sv cxtype_momenta_sv;
  typedef cxtype_denom_sv cxtype_denom_v;       // cxtype_denom_sv is the class defined above
#else
  // Other SIMD modes: momenta/denom == amp width.
  typedef fptype_v fptype_momenta_v;          typedef fptype_v fptype_momenta_sv;
  typedef fptype_v fptype_denom_v;            typedef fptype_v fptype_denom_sv;
  typedef cxtype_v cxtype_momenta_v;          typedef cxtype_v cxtype_momenta_sv;
  typedef cxtype_v cxtype_denom_v;            typedef cxtype_v cxtype_denom_sv;
#endif

  // narrowing/casting operators for unification
#if defined MADMATRIX_DUAL
  inline fptype_amp_sv fpamp_of_mom( const fptype_momenta_sv& p ) { return dualnum::to<fptype_v::V>( p ); }
  inline fptype_amp_sv fpamp_of_mom( const fptype_denom_sv& p ) { return Dual<fptype_v::V>( p ); }
#elif defined MADMATRIX_SIMD_DENOM64
  inline fptype_amp_sv fpamp_of_mom( const fptype_momenta_sv& p ) { return fpdenom_narrow( p ); } 
#else
  inline __host__ __device__ fptype_amp_sv fpamp_of_mom( const fptype_momenta_sv& p ) { return static_cast<fptype_amp_sv>( p ); } 
#endif
#ifndef MADMATRIX_SIMD_DENOM64
  inline fptype_denom_sv fpdenom_bcast( fptype_denom s ) { return fptype_denom_sv{} + s; }
#endif
  template<typename T>
  inline __host__ __device__ fptype_amp fpamp_scalar( const T& x ) { return static_cast<fptype_amp>( x ); }

  // Scalar-or-vector zeros: vector in this backend.
  // Template version for multi-precision (explicit template parameter required)
  inline cxtype_v cxzero_sv() { return cxtype_v(); } // RRRR=0000 IIII=0000
  template<typename CX>
  inline CX cxzero_sv() { return CX{}; }

  //==========================================================================


  // Functions and operators for cxtype_sv (and multi-precision variant)
  template<typename CX>
  inline __host__ __device__ auto
  cxabs2( const CX& c ) -> decltype( cxreal( c ) * cxreal( c ) + cximag( c ) * cximag( c ) )
  {
    return cxreal( c ) * cxreal( c ) + cximag( c ) * cximag( c );
  }

  // ALOHA raises the denominator of a custom propagator to an integer power (the
  // squared Breit-Wigner of the SMEFTsim width corrections, for instance). There
  // is no std::pow overload for cxtype_v, so expand the power by repeated
  // multiplication: the exponent comes from the UFO propagator and is a small
  // positive integer.
  template<class T>
  inline __host__ __device__ T
  cxpow( const T& base, const fptype n )
  {
    const int k = (int)(double)n;
    assert( (fptype)k == n && k >= 1 ); // only positive integer powers are supported
    T out = base;
    for( int i = 1; i < k; i++ ) out = out * base;
    return out;
  }

  // Heaviside step of the $-excluded propagator (ALOHA 'P1D' tag): valtrue
  // where cond >= 0 (outside the on-shell window), valfalse inside it. Same
  // Theta(0) = 1 convention as the Fortran THETA_FUNCTIONR. Only the real part
  // of cond is physical.
  template<class CX>
  inline __host__ __device__ CX
  theta_functionr( const CX& cond, const fptype valtrue, const fptype valfalse )
  {
    return ( cxreal( cond ) >= 0 ) ? CX( valtrue, 0 ) : CX( valfalse, 0 );
  }

  // SIMD version of theta_functionr: a lane-by-lane select
  inline cxtype_v
  theta_functionr( const cxtype_v& cond, const fptype valtrue, const fptype valfalse )
  {
    const fptype_v zero = {};
    return cxternary( cond.real() >= zero, cxmake( valtrue, 0 ), cxmake( valfalse, 0 ) );
  }

  //==========================================================================

} // end namespace madmatrix

#endif // MADMATRIXVECTORS_H

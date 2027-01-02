// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Created originally by: F.Stloukal (Dec 2026) for the MadGraph7 MadMatrix.
// Further modified by: F.Stloukal

#ifndef MADMATRIXDOUBLE_H
#define MADMATRIXDOUBLE_H 1

// FPTYPE=dd helpers over CompleXDW: fptype* is DW<double>, cxtype* is cxdd (XDW<double>).

#include "CompleXDW/XDW.h"

#include <cfloat>
#include <concepts>
#include <iostream>
#include <limits>

// Unqualified calls of the GPU kernels, found by ADL.
XDW_CUDA_CALLABLE XDW_INLINE DW<double>
fabs( const DW<double>& x )
{
  return abs( x );
}

XDW_CUDA_CALLABLE XDW_INLINE DW<double>
copysign( const DW<double>& x, const DW<double>& y )
{
  return signbit( x ) == signbit( y ) ? x : -x;
}

// amp2 of umami: one rounding of the double-double ratio, not of rounded numerator and denominator.
XDW_CUDA_CALLABLE XDW_INLINE double
channel_amp2( const DW<double>& numerator, const DW<double>& denominator )
{
  return static_cast<double>( numerator / ( denominator + DBL_MIN ) );
}

#if defined __CUDACC__ || defined __HIPCC__
// No 128-bit atomic: hi by a double atomic, whose returned old value gives the exact
// rounding error of that add (two_sum), carried into lo with x.lo. lo is not renormalized:
// it grows to ~n ulp(hi) over n adds. No consistent old value to return.
__device__ inline void
atomicAdd( DW<double>* p, const DW<double>& x )
{
  const double old = atomicAdd( &p->hi(), x.hi() );
  atomicAdd( &p->lo(), x.lo() + XDW_ARTH::two_sum( old, x.hi() ).error );
}
#endif

namespace std
{
  XDW_CUDA_CALLABLE XDW_INLINE DW<double>
  abs( const DW<double>& x )
  {
    return ::abs( x );
  }

  XDW_CUDA_CALLABLE XDW_INLINE DW<double>
  copysign( const DW<double>& x, const DW<double>& y )
  {
    return ::copysign( x, y );
  }

  // Double-double as in the QD library: 106 significand bits, epsilon 2^-104.
  template<>
  class numeric_limits<DW<double>> : public numeric_limits<double>
  {
  public:
    static constexpr int digits = 106;
    static constexpr int digits10 = 31;
    static constexpr int max_digits10 = 33;
    XDW_CUDA_CALLABLE static constexpr DW<double> min() noexcept { return DW<double>( numeric_limits<double>::min(), 0. ); }
    XDW_CUDA_CALLABLE static constexpr DW<double> max() noexcept { return DW<double>( numeric_limits<double>::max(), 0. ); }
    XDW_CUDA_CALLABLE static constexpr DW<double> lowest() noexcept { return -max(); }
    XDW_CUDA_CALLABLE static constexpr DW<double> epsilon() noexcept { return DW<double>( 0x1p-104, 0. ); }
    XDW_CUDA_CALLABLE static constexpr DW<double> infinity() noexcept { return DW<double>( numeric_limits<double>::infinity(), 0. ); }
    XDW_CUDA_CALLABLE static constexpr DW<double> quiet_NaN() noexcept { return DW<double>( numeric_limits<double>::quiet_NaN(), 0. ); }
  };
}

namespace madmatrix
{
  // XDW<double> with the real()/imag() members the generated code calls, as on cxsmpl.
  class cxdd : public XDW<double>
  {
  public:
    using XDW<double>::XDW;
    constexpr cxdd() = default;
    XDW_CUDA_CALLABLE constexpr cxdd( const XDW<double>& z ) : XDW<double>( z ) {}
    XDW_CUDA_CALLABLE constexpr DW<double> real() const { return ::real( *this ); }
    XDW_CUDA_CALLABLE constexpr DW<double> imag() const { return ::imag( *this ); }
  };
}

// cxdd mixes with plain numbers as the XDW it is.
template<>
struct XDW_ARTH::detail::dw_kind<madmatrix::cxdd> : XDW_ARTH::detail::dw_kind<XDW<double>>
{
};

namespace madmatrix
{
  // Lazy sums of products (XDW_NORM_MODE=U) with a cxdd addend: CompleXDW's own overloads
  // deduce V from both sides and would drop to eager products.
  template<int N>
  XDW_CUDA_CALLABLE XDW_INLINE cxdd
  operator+( ProductSum<XDW<double>, N>&& s, const cxdd& z ) { return s.plus( z ); }

  template<int N>
  XDW_CUDA_CALLABLE XDW_INLINE cxdd
  operator+( const cxdd& z, ProductSum<XDW<double>, N>&& s ) { return s.plus( z ); }

  template<int N>
  XDW_CUDA_CALLABLE XDW_INLINE cxdd
  operator-( ProductSum<XDW<double>, N>&& s, const cxdd& z ) { return s.plus( -z ); }

  template<int N>
  XDW_CUDA_CALLABLE XDW_INLINE cxdd
  operator-( const cxdd& z, ProductSum<XDW<double>, N>&& s ) { return s.negated().plus( z ); }

  template<int N>
  XDW_CUDA_CALLABLE XDW_INLINE cxdd&
  operator+=( cxdd& z, ProductSum<XDW<double>, N>&& s ) { return z = s.plus( z ); }

  template<int N>
  XDW_CUDA_CALLABLE XDW_INLINE cxdd&
  operator-=( cxdd& z, ProductSum<XDW<double>, N>&& s ) { return z = s.negated().plus( z ); }

  // A lazy product is a ProductSum deriving from DW/XDW: these constrained templates
  // outrank the generic ones of MadMatrixFptypes.h and MadMatrixCxtypes.h for it.
  template<typename FP>
  concept DoubleDoubleReal = std::derived_from<FP, DW<double>>;

  template<typename CX>
  concept DoubleDoubleComplex = std::derived_from<CX, XDW<double>>;

  XDW_CUDA_CALLABLE XDW_INLINE cxdd
  cxmake( const DW<double>& r, const DW<double>& i )
  {
    return cxdd( r, i );
  }

  XDW_CUDA_CALLABLE XDW_INLINE const cxdd&
  cxmake( const cxdd& c )
  {
    return c;
  }

  XDW_CUDA_CALLABLE XDW_INLINE DW<double>
  cxreal( const XDW<double>& c )
  {
    return real( c );
  }

  XDW_CUDA_CALLABLE XDW_INLINE DW<double>
  cximag( const XDW<double>& c )
  {
    return imag( c );
  }

  XDW_CUDA_CALLABLE XDW_INLINE cxdd
  cxconj( const XDW<double>& c )
  {
    return conj( c );
  }

  template<DoubleDoubleComplex CX>
  XDW_CUDA_CALLABLE XDW_INLINE DW<double>
  cxabs2( const CX& c )
  {
    return norm( static_cast<const XDW<double>&>( c ) );
  }

  XDW_CUDA_CALLABLE XDW_INLINE DW<double>
  fpternary( const bool& mask, const DW<double>& a, const DW<double>& b )
  {
    return mask ? a : b;
  }

  template<DoubleDoubleReal FP>
  XDW_CUDA_CALLABLE XDW_INLINE DW<double>
  fpternary( const bool& mask, const FP& a, const FP& b )
  {
    return mask ? DW<double>( a ) : DW<double>( b );
  }

  XDW_CUDA_CALLABLE XDW_INLINE cxdd
  cxternary( const bool& mask, const cxdd& a, const cxdd& b )
  {
    return mask ? a : b;
  }

  template<DoubleDoubleComplex CX>
  XDW_CUDA_CALLABLE XDW_INLINE cxdd
  cxternary( const bool& mask, const CX& a, const CX& b )
  {
    return mask ? cxdd( a ) : cxdd( b );
  }

  template<DoubleDoubleReal FP>
  XDW_CUDA_CALLABLE XDW_INLINE DW<double>
  fpmax( const FP& a, const FP& b )
  {
    return max( DW<double>( a ), DW<double>( b ) );
  }

  template<DoubleDoubleReal FP>
  XDW_CUDA_CALLABLE XDW_INLINE DW<double>
  fpmin( const FP& a, const FP& b )
  {
    return min( DW<double>( a ), DW<double>( b ) );
  }

  template<DoubleDoubleReal FP>
  XDW_CUDA_CALLABLE XDW_INLINE DW<double>
  fpsqrt( FP x )
  {
    return sqrt( DW<double>( x ) );
  }

  template<DoubleDoubleReal FP>
  XDW_CUDA_CALLABLE XDW_INLINE bool
  fpsignbit( FP x )
  {
    return signbit( DW<double>( x ) );
  }

  inline std::ostream&
  operator<<( std::ostream& out, const DW<double>& x )
  {
    return out << static_cast<double>( x );
  }

  inline std::ostream&
  operator<<( std::ostream& out, const XDW<double>& c )
  {
    return out << "(" << cxreal( c ) << ", " << cximag( c ) << ")";
  }
}

#endif // MADMATRIXDOUBLE_H

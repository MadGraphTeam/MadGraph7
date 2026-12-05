// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Created originally by: F.Stloukal (Dec 2026) for the MadGraph7 MadMatrix.
// Further modified by: F.Stloukal

#ifndef MADMATRIXDOUBLESIMD_H
#define MADMATRIXDOUBLESIMD_H 1

// FPTYPE=dd SIMD: lanes stored as scalar DW<double> (buffer layout), arithmetic in DW/XDW of double vectors.

#include "MadMatrixDouble.h"

#include <concepts>
#include <cstring>
#include <iostream>
#include <type_traits>
#include <utility>

namespace madmatrix
{
  constexpr int neppVdd = MADMATRIX_SIMD;

#ifdef __clang__
  typedef double ddhalf_v __attribute__( ( ext_vector_type( neppVdd ) ) );
  typedef double ddpair_v __attribute__( ( ext_vector_type( 2 * neppVdd ) ) );
  typedef long int ddmask_v __attribute__( ( ext_vector_type( neppVdd ) ) );
#else
  typedef double ddhalf_v __attribute__( ( vector_size( neppVdd * sizeof( double ) ) ) );
  typedef double ddpair_v __attribute__( ( vector_size( 2 * neppVdd * sizeof( double ) ) ) );
  typedef long int ddmask_v __attribute__( ( vector_size( neppVdd * sizeof( long int ) ) ) );
#endif

  // Arithmetic forms: hi vector and lo vector.
  typedef DW<ddhalf_v> ddsoa_v;
  typedef XDW<ddhalf_v> cxddsoa_v;

  namespace ddsimd
  {
#if __has_builtin( __builtin_shufflevector )
    template<std::size_t... I>
    XDW_INLINE ddhalf_v evens( const ddpair_v& z, std::index_sequence<I...> ) { return __builtin_shufflevector( z, z, ( 2 * I )... ); }

    template<std::size_t... I>
    XDW_INLINE ddhalf_v odds( const ddpair_v& z, std::index_sequence<I...> ) { return __builtin_shufflevector( z, z, ( 2 * I + 1 )... ); }

    template<std::size_t... I>
    XDW_INLINE ddpair_v zip( const ddhalf_v& h, const ddhalf_v& l, std::index_sequence<I...> )
    {
      return __builtin_shufflevector( h, l, ( I % 2 ? neppVdd + I / 2 : I / 2 )... );
    }
#else // gcc < 12
    template<std::size_t... I>
    XDW_INLINE ddhalf_v evens( const ddpair_v& z, std::index_sequence<I...> ) { return ddhalf_v{ z[2 * I]... }; }

    template<std::size_t... I>
    XDW_INLINE ddhalf_v odds( const ddpair_v& z, std::index_sequence<I...> ) { return ddhalf_v{ z[2 * I + 1]... }; }

    template<std::size_t... I>
    XDW_INLINE ddpair_v zip( const ddhalf_v& h, const ddhalf_v& l, std::index_sequence<I...> )
    {
      return ddpair_v{ ( I % 2 ? l[I / 2] : h[I / 2] )... };
    }
#endif
  }

  class dd_v
  {
  public:
    dd_v() = default;
    dd_v( const dd_v& ) = default;
    dd_v( dd_v&& ) = default;
    dd_v& operator=( const dd_v& ) = default;
    dd_v& operator=( dd_v&& ) = default;
    // Kernels mark some temporaries volatile (#736).
    dd_v( const volatile dd_v& x )
    {
      const volatile double* in = reinterpret_cast<const volatile double*>( x.m_lane );
      double* out = reinterpret_cast<double*>( m_lane );
      for( int i = 0; i < 2 * neppVdd; i++ ) out[i] = in[i];
    }
    template<typename... L>
      requires( sizeof...( L ) <= neppVdd && sizeof...( L ) > 1 && ( std::is_convertible_v<L, DW<double>> && ... ) )
    dd_v( const L&... lanes ) : m_lane{ DW<double>( lanes )... } {}
    dd_v( const ddsoa_v& x )
    {
      const ddpair_v z = ddsimd::zip( x.hi(), x.lo(), std::make_index_sequence<2 * neppVdd>{} );
      std::memcpy( m_lane, &z, sizeof( z ) );
    }
    dd_v( const DW<double>& x )
    {
      for( auto& lane : m_lane ) lane = x;
    }
    template<typename U>
      requires std::is_arithmetic_v<U>
    dd_v( U x ) : dd_v( DW<double>( x ) ) {}
    operator ddsoa_v() const
    {
      ddpair_v z;
      std::memcpy( &z, m_lane, sizeof( z ) );
      return ddsoa_v( ddsimd::evens( z, std::make_index_sequence<neppVdd>{} ), ddsimd::odds( z, std::make_index_sequence<neppVdd>{} ) );
    }
    DW<double>& operator[]( int i ) { return m_lane[i]; }
    const DW<double>& operator[]( int i ) const { return m_lane[i]; }
    template<typename U>
    dd_v& operator+=( U&& y );
    template<typename U>
    dd_v& operator-=( U&& y );
    template<typename U>
    dd_v& operator*=( U&& y );
    template<typename U>
    dd_v& operator/=( U&& y );
  private:
    DW<double> m_lane[neppVdd];
  };

  class cxdd_v
  {
  public:
    cxdd_v() : m_z( ddhalf_v{}, ddhalf_v{}, ddhalf_v{}, ddhalf_v{} ) {}
    cxdd_v( const cxddsoa_v& z ) : m_z( z ) {}
    cxdd_v( const dd_v& r, const dd_v& i ) : m_z( ddsoa_v( r ), ddsoa_v( i ) ) {}
    cxdd_v( const dd_v& r ) : m_z( ddsoa_v( r ) ) {}
    cxdd_v( const ddsoa_v& r ) : m_z( r ) {}
    cxdd_v( const DW<double>& r ) : m_z( ddsoa_v( r ) ) {}
    cxdd_v( const XDW<double>& c ) : m_z( c ) {}
    template<typename U>
      requires std::is_arithmetic_v<U>
    cxdd_v( U r ) : m_z( ddsoa_v( r ) ) {}
    operator const cxddsoa_v&() const { return m_z; }
    dd_v real() const { return ::real( m_z ); }
    dd_v imag() const { return ::imag( m_z ); }
    template<typename U>
    cxdd_v& operator+=( U&& y );
    template<typename U>
    cxdd_v& operator-=( U&& y );
    template<typename U>
    cxdd_v& operator*=( U&& y );
    template<typename U>
    cxdd_v& operator/=( U&& y );
  private:
    cxddsoa_v m_z;
  };

  namespace ddsimd
  {
    template<typename D>
    concept Lanes = std::same_as<D, dd_v> || std::same_as<D, cxdd_v>;

    template<typename D>
    concept SoA = XDW_ARTH::detail::DWKind<D> && XDW_ARTH::XDWVector<typename XDW_ARTH::detail::dw_kind<D>::base>;

    template<typename D>
    concept Scalar = std::derived_from<D, DW<double>> || std::derived_from<D, XDW<double>>;

    template<typename D>
    concept ProductSumRvalue = SoA<std::remove_cvref_t<D>> && !std::is_lvalue_reference_v<D>
                               && !std::same_as<std::remove_cvref_t<D>, ddsoa_v> && !std::same_as<std::remove_cvref_t<D>, cxddsoa_v>;

    // Pairs left to these operators: any lane type, or a SoA vector next to a scalar DW/XDW
    // (a lazy product kept lazy, a scalar splat as CompleXDW would for an XDW).
    template<typename A, typename B>
    concept Mix = Lanes<std::remove_cvref_t<A>> || Lanes<std::remove_cvref_t<B>>
                  || ( SoA<std::remove_cvref_t<A>> && Scalar<std::remove_cvref_t<B>> && ( ProductSumRvalue<A> || !XDW_ARTH::detail::MixedXDW<std::remove_cvref_t<A>, std::remove_cvref_t<B>> ) )
                  || ( Scalar<std::remove_cvref_t<A>> && SoA<std::remove_cvref_t<B>> && ( ProductSumRvalue<B> || !XDW_ARTH::detail::MixedXDW<std::remove_cvref_t<A>, std::remove_cvref_t<B>> ) );

    // Lane types and scalars to their SoA form; SoA values (lazy products kept) and plain numbers as they are.
    template<typename X>
    XDW_INLINE decltype( auto ) lift( X&& x )
    {
      using D = std::remove_cvref_t<X>;
      if constexpr( std::same_as<D, dd_v> )
        return ddsoa_v( dd_v( x ) );
      else if constexpr( std::same_as<D, cxdd_v> )
        return static_cast<const cxddsoa_v&>( x );
      else if constexpr( std::derived_from<D, DW<double>> )
        return ddsoa_v( static_cast<const DW<double>&>( x ) );
      else if constexpr( std::derived_from<D, XDW<double>> )
        return cxddsoa_v( static_cast<const XDW<double>&>( x ) );
      else
        return std::forward<X>( x );
    }
  }

  template<typename A, typename B>
    requires ddsimd::Mix<A, B>
  XDW_INLINE auto operator+( A&& a, B&& b ) { return ddsimd::lift( std::forward<A>( a ) ) + ddsimd::lift( std::forward<B>( b ) ); }

  template<typename A, typename B>
    requires ddsimd::Mix<A, B>
  XDW_INLINE auto operator-( A&& a, B&& b ) { return ddsimd::lift( std::forward<A>( a ) ) - ddsimd::lift( std::forward<B>( b ) ); }

  template<typename A, typename B>
    requires ddsimd::Mix<A, B>
  XDW_INLINE auto operator*( A&& a, B&& b ) { return ddsimd::lift( std::forward<A>( a ) ) * ddsimd::lift( std::forward<B>( b ) ); }

  template<typename A, typename B>
    requires ddsimd::Mix<A, B>
  XDW_INLINE auto operator/( A&& a, B&& b ) { return ddsimd::lift( std::forward<A>( a ) ) / ddsimd::lift( std::forward<B>( b ) ); }

  template<typename A, typename B>
    requires ddsimd::Mix<A, B>
  XDW_INLINE auto operator<( A&& a, B&& b ) { return ddsoa_v( ddsimd::lift( a ) ) < ddsoa_v( ddsimd::lift( b ) ); }

  template<typename A, typename B>
    requires ddsimd::Mix<A, B>
  XDW_INLINE auto operator<=( A&& a, B&& b ) { return ddsoa_v( ddsimd::lift( a ) ) <= ddsoa_v( ddsimd::lift( b ) ); }

  template<typename A, typename B>
    requires ddsimd::Mix<A, B>
  XDW_INLINE auto operator>( A&& a, B&& b ) { return ddsoa_v( ddsimd::lift( a ) ) > ddsoa_v( ddsimd::lift( b ) ); }

  template<typename A, typename B>
    requires ddsimd::Mix<A, B>
  XDW_INLINE auto operator>=( A&& a, B&& b ) { return ddsoa_v( ddsimd::lift( a ) ) >= ddsoa_v( ddsimd::lift( b ) ); }

  template<typename A, typename B>
    requires ddsimd::Mix<A, B>
  XDW_INLINE auto operator==( A&& a, B&& b ) { return ddsoa_v( ddsimd::lift( a ) ) == ddsoa_v( ddsimd::lift( b ) ); }

  template<typename A, typename B>
    requires ddsimd::Mix<A, B>
  XDW_INLINE auto operator!=( A&& a, B&& b ) { return ddsoa_v( ddsimd::lift( a ) ) != ddsoa_v( ddsimd::lift( b ) ); }

  XDW_INLINE dd_v operator+( const dd_v& a ) { return a; }
  XDW_INLINE dd_v operator-( const dd_v& a ) { return -ddsoa_v( a ); }
  XDW_INLINE cxdd_v operator+( const cxdd_v& a ) { return a; }
  XDW_INLINE cxdd_v operator-( const cxdd_v& a ) { return -static_cast<const cxddsoa_v&>( a ); }

  template<typename U>
  XDW_INLINE dd_v& dd_v::operator+=( U&& y ) { return *this = *this + std::forward<U>( y ); }
  template<typename U>
  XDW_INLINE dd_v& dd_v::operator-=( U&& y ) { return *this = *this - std::forward<U>( y ); }
  template<typename U>
  XDW_INLINE dd_v& dd_v::operator*=( U&& y ) { return *this = *this * std::forward<U>( y ); }
  template<typename U>
  XDW_INLINE dd_v& dd_v::operator/=( U&& y ) { return *this = *this / std::forward<U>( y ); }
  template<typename U>
  XDW_INLINE cxdd_v& cxdd_v::operator+=( U&& y ) { return *this = *this + std::forward<U>( y ); }
  template<typename U>
  XDW_INLINE cxdd_v& cxdd_v::operator-=( U&& y ) { return *this = *this - std::forward<U>( y ); }
  template<typename U>
  XDW_INLINE cxdd_v& cxdd_v::operator*=( U&& y ) { return *this = *this * std::forward<U>( y ); }
  template<typename U>
  XDW_INLINE cxdd_v& cxdd_v::operator/=( U&& y ) { return *this = *this / std::forward<U>( y ); }

  template<typename R, typename I>
    requires( std::is_constructible_v<ddsoa_v, R> && std::is_constructible_v<ddsoa_v, I>
              && ( ddsimd::Lanes<std::remove_cvref_t<R>> || ddsimd::Lanes<std::remove_cvref_t<I>>
                   || ddsimd::SoA<std::remove_cvref_t<R>> || ddsimd::SoA<std::remove_cvref_t<I>> ) )
  XDW_INLINE cxdd_v cxmake( const R& r, const I& i ) { return cxddsoa_v( ddsoa_v( ddsimd::lift( r ) ), ddsoa_v( ddsimd::lift( i ) ) ); }

  XDW_INLINE dd_v cxreal( const cxdd_v& c ) { return c.real(); }
  XDW_INLINE dd_v cximag( const cxdd_v& c ) { return c.imag(); }
  XDW_INLINE dd_v cxreal( const cxddsoa_v& c ) { return real( c ); }
  XDW_INLINE dd_v cximag( const cxddsoa_v& c ) { return imag( c ); }
  XDW_INLINE cxdd_v cxconj( const cxdd_v& c ) { return conj( static_cast<const cxddsoa_v&>( c ) ); }
  XDW_INLINE dd_v cxabs2( const cxdd_v& c ) { return norm( static_cast<const cxddsoa_v&>( c ) ); }

  // Constrained, so preferred to the generic scalar templates.
  template<typename X>
    requires( std::same_as<X, dd_v> || ddsimd::SoA<X> )
  XDW_INLINE dd_v fpsqrt( X v ) { return sqrt( ddsoa_v( ddsimd::lift( v ) ) ); }
  template<typename X>
    requires( std::same_as<X, dd_v> || ddsimd::SoA<X> )
  XDW_INLINE ddmask_v fpsignbit( X v ) { return signbit( ddsoa_v( ddsimd::lift( v ) ) ); }

  template<typename A, typename B>
    requires( std::is_constructible_v<ddsoa_v, A> && std::is_constructible_v<ddsoa_v, B> )
  XDW_INLINE dd_v fpternary( const ddmask_v& mask, const A& a, const B& b ) { return select( mask, ddsoa_v( a ), ddsoa_v( b ) ); }

  template<typename A, typename B>
    requires( std::is_constructible_v<cxdd_v, A> && std::is_constructible_v<cxdd_v, B> )
  XDW_INLINE cxdd_v cxternary( const ddmask_v& mask, const A& a, const B& b )
  {
    return select( mask, static_cast<const cxddsoa_v&>( cxdd_v( a ) ), static_cast<const cxddsoa_v&>( cxdd_v( b ) ) );
  }

  // Literal bound (fpmax(x, 0)): neither fptype_v nor fptype overload is closer.
  template<typename U>
    requires std::is_arithmetic_v<U>
  XDW_INLINE dd_v fpmax( const dd_v& a, U b ) { return fpternary( b < a, a, DW<double>( b ) ); }

  inline std::ostream& operator<<( std::ostream& out, const cxdd_v& c )
  {
    const cxddsoa_v& z = c;
    out << "{ " << z.lane( 0 );
    for( int i = 1; i < neppVdd; i++ ) out << ", " << z.lane( i );
    return out << " }";
  }
}

#endif // MADMATRIXDOUBLESIMD_H

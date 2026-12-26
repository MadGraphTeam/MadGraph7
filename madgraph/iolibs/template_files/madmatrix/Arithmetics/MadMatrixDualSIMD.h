// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Created (Dec 2026) for the MadGraph7 MadMatrix.

#ifndef MADMATRIXDUALSIMD_H
#define MADMATRIXDUALSIMD_H 1

// DUAL=1 on SIMD vectors, organised as the double-double vectors of MadMatrixDoubleSIMD.h:
//   DualLanes<S, N>  storage: N scalar Dual<S> one after the other, the layout of the buffers
//   Dual<V>          arithmetic (MadMatrixDual.h): a native vector of values, one of derivatives
//   cxDual<V>        a complex number of two Dual<V>
// The operators take any mix of these with scalar Duals, native vectors (momenta: no
// derivative) and plain numbers, and return the arithmetic form.

#include "MadMatrixDual.h"

#include <type_traits>
#include <utility>

namespace madmatrix
{
  template<typename S, int N>
  class DualLanes;

  template<typename V>
  class cxDual;

  namespace dualnum
  {
    // A native vector of N numbers S (gcc and clang vector extensions)
    template<typename S, int N>
    struct native
    {
#ifdef __clang__
      typedef S type __attribute__( ( ext_vector_type( N ) ) );
#else
      typedef S type __attribute__( ( vector_size( N * sizeof( S ) ) ) );
#endif
    };
    template<typename S, int N>
    using native_t = typename native<S, N>::type;

    template<typename V>
    using lane_t = std::remove_cvref_t<decltype( std::declval<V&>()[0] )>;
    template<typename V>
    constexpr int nlane = sizeof( V ) / sizeof( lane_t<V> );

    template<typename S, int N>
    struct arithmetic_form<DualLanes<S, N>>
    {
      typedef Dual<native_t<S, N>> type;
    };

    // Elements First, First + Step, ... of the concatenation of a and b
    template<typename R, int First, int Step, typename V, std::size_t... I>
    DUAL_INLINE R
    pick( const V& a, const V& b, std::index_sequence<I...> )
    {
#if __has_builtin( __builtin_shufflevector )
      return __builtin_shufflevector( a, b, ( First + Step * (int)I )... );
#else // gcc < 12
      constexpr int n = nlane<V>;
      return R{ ( First + Step * (int)I < n ? a[( First + Step * (int)I ) % n] : b[( First + Step * (int)I ) % n] )... };
#endif
    }

    // One half (0 or 1) of a[0], b[0], a[1], b[1], ... Halves, since gcc works element by
    // element on a vector wider than the registers.
    template<int Half, typename V, std::size_t... I>
    DUAL_INLINE V
    zip( const V& a, const V& b, std::index_sequence<I...> )
    {
      constexpr int n = nlane<V>;
#if __has_builtin( __builtin_shufflevector )
      return __builtin_shufflevector( a, b, ( ( Half * n + (int)I ) / 2 + ( ( Half * n + (int)I ) % 2 ) * n )... );
#else // gcc < 12
      return V{ ( ( Half * n + I ) % 2 ? b[( Half * n + I ) / 2] : a[( Half * n + I ) / 2] )... };
#endif
    }

    // The two pages of FPTYPE=m, in double, side by side in one vector of twice the lanes, in float
    template<typename V2, typename V>
    DUAL_INLINE V2
    merge( const V& a, const V& b )
    {
      typedef native_t<lane_t<V2>, nlane<V>> H;
      return pick<V2, 0, 1>( to<H>( a ), to<H>( b ), std::make_index_sequence<nlane<V2>>{} );
    }
    template<typename V, int First, typename V2>
    DUAL_INLINE V
    split( const V2& a )
    {
      typedef native_t<lane_t<V2>, nlane<V>> H;
      return to<V>( pick<H, First, 1>( a, a, std::make_index_sequence<nlane<V>>{} ) );
    }

    // Reals: vectors (any form), and every operand. Complex: vectors, and scalars.
    template<typename X>
    concept RealVector = Vector<typename traits<arithmetic_t<X>>::value>;

    template<typename X>
    struct cxtraits
    {
      static constexpr bool vector = false;
      static constexpr bool scalar = false;
    };
    template<typename V>
    struct cxtraits<cxDual<V>>
    {
      static constexpr bool vector = true;
      static constexpr bool scalar = false;
    };
    template<typename T>
    struct cxtraits<cxsmpl<T>>
    {
      static constexpr bool vector = false;
      static constexpr bool scalar = true;
    };
    template<typename X>
    concept CxVector = cxtraits<std::remove_cvref_t<X>>::vector;
    template<typename X>
    concept CxScalar = cxtraits<std::remove_cvref_t<X>>::scalar;
    template<typename X>
    concept Cx = CxVector<X> || CxScalar<X>;
    template<typename X>
    concept CxOperand = Cx<X> || Operand<X>;

    template<typename A, typename B>
    concept CxPair = CxOperand<A> && CxOperand<B> && ( Cx<A> || Cx<B> )
                     && ( CxVector<A> || CxVector<B> || RealVector<A> || RealVector<B> );

    template<typename X>
    DUAL_INLINE decltype( auto )
    re( const X& x )
    {
      if constexpr( Cx<X> )
        return ( x.real() );
      else
        return lift( x );
    }

    // The vector type of the result
    template<typename A, typename B>
    using cxcommon_t = common_t<std::remove_cvref_t<decltype( re( std::declval<const A&>() ) )>,
                                std::remove_cvref_t<decltype( re( std::declval<const B&>() ) )>>;
  }

  //--------------------------------------------------------------------------

  // may_alias: the lanes are also read and written as Dual<S> (operator[] below, and the
  // buffers of fptype that MemoryAccess*.h views as vectors), which gcc takes for another object.
  template<typename S, int N>
  class __attribute__( ( may_alias ) ) DualLanes
  {
  public:
    typedef dualnum::native_t<S, N> V;
    DualLanes() = default;
    DualLanes( const DualLanes& ) = default;
    DualLanes& operator=( const DualLanes& ) = default;
    // Kernels mark some temporaries volatile (#736)
    DualLanes( const volatile DualLanes& x )
    {
      m_half[0] = x.m_half[0];
      m_half[1] = x.m_half[1];
    }
    // One element per lane, 0 in the lanes left out
    template<typename... L>
      requires( sizeof...( L ) <= N && sizeof...( L ) > 1 && ( std::is_convertible_v<L, Dual<S>> && ... ) )
    DualLanes( const L&... lanes )
      : DualLanes( Dual<V>( V{ Dual<S>( lanes ).val()... }, V{ Dual<S>( lanes ).tan()... } ) ) {}
    DualLanes( const Dual<V>& x )
      : m_half{ dualnum::zip<0>( x.val(), x.tan(), std::make_index_sequence<N>{} ),
                dualnum::zip<1>( x.val(), x.tan(), std::make_index_sequence<N>{} ) } {}
    // A native vector or a plain number: no derivative
    DualLanes( const V& x )
      : DualLanes( Dual<V>( x ) ) {}
    template<typename X>
      requires dualnum::Arithmetic<X>
    DualLanes( const X& x )
      : DualLanes( Dual<V>( x ) ) {}
    DualLanes( const Dual<S>& x )
      : DualLanes( Dual<V>( x ) ) {}
    operator Dual<V>() const
    {
      return Dual<V>( dualnum::pick<V, 0, 2>( m_half[0], m_half[1], std::make_index_sequence<N>{} ),
                      dualnum::pick<V, 1, 2>( m_half[0], m_half[1], std::make_index_sequence<N>{} ) );
    }
    Dual<S>& operator[]( int i ) { return reinterpret_cast<Dual<S>*>( m_half )[i]; }
    const Dual<S>& operator[]( int i ) const { return reinterpret_cast<const Dual<S>*>( m_half )[i]; }
    template<typename X>
    DualLanes& operator+=( const X& x ) { return *this = DualLanes( *this + x ); }
    template<typename X>
    DualLanes& operator-=( const X& x ) { return *this = DualLanes( *this - x ); }
    template<typename X>
    DualLanes& operator*=( const X& x ) { return *this = DualLanes( *this * x ); }
    template<typename X>
    DualLanes& operator/=( const X& x ) { return *this = DualLanes( *this / x ); }

  private:
    static_assert( sizeof( Dual<S> ) == 2 * sizeof( S ) );
    // The N Dual<S> in a row. As vectors: gcc copies an array of Dual<S> element by element,
    // and a vector load just after such stores stalls.
    V m_half[2];
  };

  template<typename S, int N>
  DUAL_INLINE auto
  operator-( const DualLanes<S, N>& a )
  {
    return -dualnum::lift( a );
  }

  template<typename S, int N>
  DUAL_INLINE DualLanes<S, N>
  operator+( const DualLanes<S, N>& a )
  {
    return a;
  }

  //--------------------------------------------------------------------------

  template<typename V>
  class cxDual
  {
  public:
    cxDual() = default;
    // Both parts, of any real operand
    template<typename R, typename I>
      requires( dualnum::Operand<R> && dualnum::Operand<I> )
    cxDual( const R& r, const I& i )
      : m_real( dualnum::lift( r ) ), m_imag( dualnum::lift( i ) ) {}
    template<typename R>
      requires dualnum::Operand<R>
    cxDual( const R& r )
      : m_real( dualnum::lift( r ) ), m_imag() {}
    // A scalar complex, broadcast
    template<typename T>
    cxDual( const cxsmpl<T>& c )
      : m_real( c.real() ), m_imag( c.imag() ) {}
    // Another precision
    template<typename V2>
      requires( !std::is_same_v<V, V2> )
    explicit cxDual( const cxDual<V2>& c )
      : m_real( c.real() ), m_imag( c.imag() ) {}
    const Dual<V>& real() const { return m_real; }
    const Dual<V>& imag() const { return m_imag; }
    template<typename X>
    cxDual& operator+=( const X& x ) { return *this = *this + x; }
    template<typename X>
    cxDual& operator-=( const X& x ) { return *this = *this - x; }
    template<typename X>
    cxDual& operator*=( const X& x ) { return *this = *this * x; }
    template<typename X>
    cxDual& operator/=( const X& x ) { return *this = *this / x; }

  private:
    Dual<V> m_real, m_imag;
  };

  template<typename A, typename B>
    requires dualnum::CxPair<A, B>
  DUAL_INLINE auto
  operator+( const A& a, const B& b )
  {
    using namespace dualnum;
    typedef cxDual<cxcommon_t<A, B>> C;
    if constexpr( !Cx<B> )
      return C( re( a ) + re( b ), a.imag() );
    else if constexpr( !Cx<A> )
      return C( re( a ) + re( b ), b.imag() );
    else
      return C( re( a ) + re( b ), a.imag() + b.imag() );
  }

  template<typename A, typename B>
    requires dualnum::CxPair<A, B>
  DUAL_INLINE auto
  operator-( const A& a, const B& b )
  {
    using namespace dualnum;
    typedef cxDual<cxcommon_t<A, B>> C;
    if constexpr( !Cx<B> )
      return C( re( a ) - re( b ), a.imag() );
    else if constexpr( !Cx<A> )
      return C( re( a ) - re( b ), -b.imag() );
    else
      return C( re( a ) - re( b ), a.imag() - b.imag() );
  }

  template<typename A, typename B>
    requires dualnum::CxPair<A, B>
  DUAL_INLINE auto
  operator*( const A& a, const B& b )
  {
    using namespace dualnum;
    typedef cxDual<cxcommon_t<A, B>> C;
    if constexpr( !Cx<B> )
      return C( a.real() * re( b ), a.imag() * re( b ) );
    else if constexpr( !Cx<A> )
      return C( re( a ) * b.real(), re( a ) * b.imag() );
    else
      return C( a.real() * b.real() - a.imag() * b.imag(), a.imag() * b.real() + a.real() * b.imag() );
  }

  // q = a / b and dq = ( da - q db ) / b, with the one real division of the plain code
  template<typename A, typename B>
    requires dualnum::CxPair<A, B>
  DUAL_INLINE auto
  operator/( const A& a, const B& b )
  {
    using namespace dualnum;
    typedef cxcommon_t<A, B> V;
    if constexpr( !Cx<B> )
    {
      return cxDual<V>( a.real() / re( b ), a.imag() / re( b ) );
    }
    else
    {
      const Dual<V> ar = Dual<V>( re( a ) );
      const Dual<V> br = Dual<V>( b.real() );
      const Dual<V> bi = Dual<V>( b.imag() );
      const V rnorm = 1 / ( br.val() * br.val() + bi.val() * bi.val() );
      if constexpr( Cx<A> )
      {
        const Dual<V> ai = Dual<V>( a.imag() );
        const V qr = ( ar.val() * br.val() + ai.val() * bi.val() ) * rnorm;
        const V qi = ( ai.val() * br.val() - ar.val() * bi.val() ) * rnorm;
        const V nr = ar.tan() - ( qr * br.tan() - qi * bi.tan() );
        const V ni = ai.tan() - ( qr * bi.tan() + qi * br.tan() );
        return cxDual<V>( Dual<V>( qr, ( nr * br.val() + ni * bi.val() ) * rnorm ),
                          Dual<V>( qi, ( ni * br.val() - nr * bi.val() ) * rnorm ) );
      }
      else
      {
        const V qr = ( ar.val() * br.val() ) * rnorm;
        const V qi = ( -ar.val() * bi.val() ) * rnorm;
        const V nr = ar.tan() - ( qr * br.tan() - qi * bi.tan() );
        const V ni = -( qr * bi.tan() + qi * br.tan() );
        return cxDual<V>( Dual<V>( qr, ( nr * br.val() + ni * bi.val() ) * rnorm ),
                          Dual<V>( qi, ( ni * br.val() - nr * bi.val() ) * rnorm ) );
      }
    }
  }

  template<typename V>
  DUAL_INLINE cxDual<V>
  operator-( const cxDual<V>& a )
  {
    return cxDual<V>( -a.real(), -a.imag() );
  }

  template<typename V>
  DUAL_INLINE cxDual<V>
  operator+( const cxDual<V>& a )
  {
    return a;
  }

  //--------------------------------------------------------------------------
  // The helpers of MadMatrixVectors.h

  template<typename R, typename I>
    requires( dualnum::Operand<R> && dualnum::Operand<I> && ( dualnum::RealVector<R> || dualnum::RealVector<I> ) )
  DUAL_INLINE auto
  cxmake( const R& r, const I& i )
  {
    return cxDual<dualnum::common_t<R, I>>( r, i );
  }

  template<typename V>
  DUAL_INLINE const Dual<V>&
  cxreal( const cxDual<V>& c )
  {
    return c.real();
  }

  template<typename V>
  DUAL_INLINE const Dual<V>&
  cximag( const cxDual<V>& c )
  {
    return c.imag();
  }

  template<typename V>
  DUAL_INLINE cxDual<V>
  cxconj( const cxDual<V>& c )
  {
    return cxDual<V>( c.real(), -c.imag() );
  }

  // 0 in the lanes with v <= 0, as the plain fpsqrt of a volatile (#736). There a constant has
  // no derivative and any other number an infinite one, as in the scalar sqrt
  template<typename X>
    requires( dualnum::IsDual<dualnum::arithmetic_t<X>> && dualnum::RealVector<X> )
  DUAL_INLINE auto
  fpsqrt( X x ) // by value as in MadMatrixFptypes.h, whose template this one outranks
  {
    const dualnum::arithmetic_t<X> d = dualnum::lift( x );
    typedef typename dualnum::arithmetic_t<X>::value_type V;
    const auto positive = d.val() > 0;
    const V safe = positive ? d.val() : V{} + 1;
    V s = {};
    for( int i = 0; i < dualnum::nlane<V>; i++ ) s[i] = std::sqrt( safe[i] );
    const V root = positive ? s : V{};
    return Dual<V>( root, d.tan() / ( d.tan() == 0 ? V{} + 1 : 2 * root ) );
  }

  template<typename X>
    requires( dualnum::IsDual<dualnum::arithmetic_t<X>> && dualnum::RealVector<X> )
  DUAL_INLINE auto
  fpsignbit( X x )
  {
    return x < 0;
  }

  namespace dualnum
  {
    // The vector type of a selection by a mask of N lanes: scalars on both sides are broadcast
    template<typename A, typename B, int N>
    struct selected
    {
      typedef common_t<A, B> C;
      static auto pick()
      {
        if constexpr( Vector<C> )
          return C{};
        else
          return native_t<C, N>{};
      }
      typedef decltype( pick() ) type;
    };

    template<typename V, typename M, typename A, typename B>
    DUAL_INLINE Dual<V>
    select( const M& mask, const A& a_, const B& b_ )
    {
      const Dual<V> a = Dual<V>( lift( a_ ) );
      const Dual<V> b = Dual<V>( lift( b_ ) );
      return Dual<V>( mask ? a.val() : b.val(), mask ? a.tan() : b.tan() );
    }
  }

  template<typename M, typename A, typename B>
    requires( dualnum::Vector<M> && dualnum::Pair<A, B> )
  DUAL_INLINE auto
  fpternary( const M& mask, const A& a, const B& b )
  {
    return dualnum::select<typename dualnum::selected<A, B, dualnum::nlane<M>>::type>( mask, a, b );
  }

  template<typename M, typename A, typename B>
    requires( dualnum::Vector<M> && dualnum::Cx<A> && dualnum::Cx<B> )
  DUAL_INLINE auto
  cxternary( const M& mask, const A& a, const B& b )
  {
    typedef std::remove_cvref_t<decltype( a.real() )> RA;
    typedef std::remove_cvref_t<decltype( b.real() )> RB;
    typedef typename dualnum::selected<RA, RB, dualnum::nlane<M>>::type V;
    return cxDual<V>( dualnum::select<V>( mask, a.real(), b.real() ), dualnum::select<V>( mask, a.imag(), b.imag() ) );
  }

  template<typename A, typename B>
    requires( dualnum::Pair<A, B> && ( dualnum::RealVector<A> || dualnum::RealVector<B> ) )
  DUAL_INLINE auto
  fpmax( const A& a, const B& b )
  {
    return fpternary( b < a, a, b );
  }

  template<typename A, typename B>
    requires( dualnum::Pair<A, B> && ( dualnum::RealVector<A> || dualnum::RealVector<B> ) )
  DUAL_INLINE auto
  fpmin( const A& a, const B& b )
  {
    return fpternary( a < b, a, b );
  }

  template<typename V>
  inline std::ostream&
  operator<<( std::ostream& out, const cxDual<V>& c )
  {
    out << "{ [" << c.real()[0] << "," << c.imag()[0] << "]";
    for( int i = 1; i < dualnum::nlane<V>; i++ ) out << ", [" << c.real()[i] << "," << c.imag()[i] << "]";
    return out << " }";
  }
}

#endif // MADMATRIXDUALSIMD_H

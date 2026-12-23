// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Created (Dec 2026) for the MadGraph7 MadMatrix.

#ifndef MADMATRIXDUAL_H
#define MADMATRIXDUAL_H 1

// DUAL=1: forward-mode derivatives. A Dual is a value and its derivative along one
// direction in the model inputs ("tangent"), v + t*eps with eps^2 = 0. The amplitudes,
// couplings, denominators and model parameters of a dual build are Duals; its momenta
// stay plain numbers, since the derivative is taken at fixed momenta.
// See dev/notes/madmatrix_dual_numbers.md.
//
// Same component order as the P-wave dual numbers of aloha/template_files/dual_variables.f:
// the value first, the derivative second.
//
// Comparisons look at the value only: a branch of the plain code is taken as the plain
// build takes it. Where a zero has to be exact in both components (the good-helicity scan),
// the caller tests both.

#include <cfloat>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <type_traits>

#ifndef __host__
#define __host__
#endif
#ifndef __device__
#define __device__
#endif
#define DUAL_INLINE inline __attribute__( ( always_inline ) ) __host__ __device__

namespace madmatrix
{
  template<typename T>
  class Dual;

  template<typename FP>
  class cxsmpl; // MadMatrixCxtypes.h

  // Parameters.cc calls these unqualified, on constants too: the overloads below would hide them
  using std::abs;
  using std::acos;
  using std::asin;
  using std::atan;
  using std::cos;
  using std::cosh;
  using std::exp;
  using std::fabs;
  using std::log;
  using std::pow;
  using std::sin;
  using std::sinh;
  using std::sqrt;
  using std::tan;
  using std::tanh;

  namespace dualnum
  {
    template<typename X>
    struct traits
    {
      static constexpr bool dual = false;
      typedef X value;
    };
    template<typename T>
    struct traits<Dual<T>>
    {
      static constexpr bool dual = true;
      typedef T value;
    };

    template<typename X>
    concept IsDual = traits<std::remove_cvref_t<X>>::dual;

    template<typename X>
    concept Arithmetic = std::is_arithmetic_v<std::remove_cvref_t<X>>;

    // A native SIMD vector (gcc/clang extension): indexable, neither a class nor a pointer
    template<typename X>
    concept Vector = !std::is_class_v<std::remove_cvref_t<X>> && !std::is_pointer_v<std::remove_cvref_t<X>>
                     && !std::is_array_v<std::remove_cvref_t<X>> && !std::is_arithmetic_v<std::remove_cvref_t<X>>
                     && requires( std::remove_cvref_t<X> x ) { x[0]; };

    // Storage types of the SIMD backend (MadMatrixDualSIMD.h) name their arithmetic form here
    template<typename X>
    struct arithmetic_form
    {
      typedef X type;
    };
    template<typename X>
    using arithmetic_t = typename arithmetic_form<std::remove_cvref_t<X>>::type;
    template<typename X>
    concept Storage = !std::is_same_v<arithmetic_t<X>, std::remove_cvref_t<X>>;

    template<typename X>
    concept Operand = IsDual<arithmetic_t<X>> || Arithmetic<X> || Vector<X>;

    // The operand pairs of the operators below: at least one Dual, the other a Dual or a plain number
    template<typename A, typename B>
    concept Pair = Operand<A> && Operand<B> && ( IsDual<arithmetic_t<A>> || IsDual<arithmetic_t<B>> );

    template<typename A, typename B>
    struct common
    {
      static auto pick()
      {
        if constexpr( Vector<A> )
          return A{};
        else if constexpr( Vector<B> )
          return B{};
        else
          return std::common_type_t<A, B>{};
      }
      typedef decltype( pick() ) type;
    };
    // The value type of the result: a vector if either is one, else the wider scalar
    template<typename A, typename B>
    using common_t = typename common<typename traits<arithmetic_t<A>>::value, typename traits<arithmetic_t<B>>::value>::type;

    // Conversion of a plain value: scalar to scalar, scalar broadcast to a vector, vector to vector
    template<typename V, typename X>
    DUAL_INLINE constexpr V to( const X& x )
    {
      if constexpr( std::is_same_v<V, X> )
        return x;
      else if constexpr( std::is_arithmetic_v<V> )
        return static_cast<V>( x );
      else if constexpr( std::is_arithmetic_v<X> )
        return V{} + static_cast<std::remove_cvref_t<decltype( V{}[0] )>>( x );
      else
        return __builtin_convertvector( x, V );
    }

    template<typename V, typename X>
    DUAL_INLINE constexpr V value( const X& x )
    {
      if constexpr( IsDual<X> )
        return to<V>( x.val() );
      else
        return to<V>( x );
    }

    template<typename X>
    DUAL_INLINE constexpr decltype( auto ) lift( const X& x )
    {
      if constexpr( Storage<X> )
        return arithmetic_t<X>( std::remove_cvref_t<X>( x ) ); // x may be volatile
      else
        return static_cast<const X&>( x );
    }
  }

  //--------------------------------------------------------------------------

  template<typename T>
  class Dual
  {
  public:
    typedef T value_type;
    constexpr Dual() = default;
    DUAL_INLINE constexpr Dual( const T& v, const T& t )
      : m_val( v ), m_tan( t ) {}
    // A plain number is a constant: no derivative
    template<typename X>
      requires( std::is_same_v<X, T> || dualnum::Arithmetic<X> )
    DUAL_INLINE constexpr Dual( const X& v )
      : m_val( dualnum::to<T>( v ) ), m_tan{} {}
    // Another precision, or a scalar broadcast to a vector
    template<typename T2>
      requires( !std::is_same_v<T2, T> )
    DUAL_INLINE constexpr Dual( const Dual<T2>& x )
      : m_val( dualnum::to<T>( x.val() ) ), m_tan( dualnum::to<T>( x.tan() ) ) {}
    // The value alone, never silently
    template<typename X>
      requires std::is_arithmetic_v<X>
    DUAL_INLINE constexpr explicit operator X() const
    {
      return static_cast<X>( m_val );
    }
    DUAL_INLINE constexpr const T& val() const { return m_val; }
    DUAL_INLINE constexpr const T& tan() const { return m_tan; }
    DUAL_INLINE constexpr void set_tan( const T& t ) { m_tan = t; }
    // One lane of a vector
    DUAL_INLINE constexpr auto operator[]( int i ) const
      requires dualnum::Vector<T>
    {
      return Dual<std::remove_cvref_t<decltype( m_val[i] )>>( m_val[i], m_tan[i] );
    }
    template<typename X>
    DUAL_INLINE constexpr Dual& operator+=( const X& x ) { return *this = Dual( *this + x ); }
    template<typename X>
    DUAL_INLINE constexpr Dual& operator-=( const X& x ) { return *this = Dual( *this - x ); }
    template<typename X>
    DUAL_INLINE constexpr Dual& operator*=( const X& x ) { return *this = Dual( *this * x ); }
    template<typename X>
    DUAL_INLINE constexpr Dual& operator/=( const X& x ) { return *this = Dual( *this / x ); }

  private:
    T m_val; // not initialised by default, as a plain number is not
    T m_tan;
  };

  //--------------------------------------------------------------------------

  template<typename A, typename B>
    requires dualnum::Pair<A, B>
  DUAL_INLINE constexpr auto
  operator+( const A& a_, const B& b_ )
  {
    using namespace dualnum;
    typedef common_t<A, B> V;
    const auto& a = lift( a_ );
    const auto& b = lift( b_ );
    const V v = value<V>( a ) + value<V>( b );
    if constexpr( !IsDual<arithmetic_t<B>> )
      return Dual<V>( v, to<V>( a.tan() ) );
    else if constexpr( !IsDual<arithmetic_t<A>> )
      return Dual<V>( v, to<V>( b.tan() ) );
    else
      return Dual<V>( v, to<V>( a.tan() ) + to<V>( b.tan() ) );
  }

  template<typename A, typename B>
    requires dualnum::Pair<A, B>
  DUAL_INLINE constexpr auto
  operator-( const A& a_, const B& b_ )
  {
    using namespace dualnum;
    typedef common_t<A, B> V;
    const auto& a = lift( a_ );
    const auto& b = lift( b_ );
    const V v = value<V>( a ) - value<V>( b );
    if constexpr( !IsDual<arithmetic_t<B>> )
      return Dual<V>( v, to<V>( a.tan() ) );
    else if constexpr( !IsDual<arithmetic_t<A>> )
      return Dual<V>( v, -to<V>( b.tan() ) );
    else
      return Dual<V>( v, to<V>( a.tan() ) - to<V>( b.tan() ) );
  }

  template<typename A, typename B>
    requires dualnum::Pair<A, B>
  DUAL_INLINE constexpr auto
  operator*( const A& a_, const B& b_ )
  {
    using namespace dualnum;
    typedef common_t<A, B> V;
    const auto& a = lift( a_ );
    const auto& b = lift( b_ );
    const V av = value<V>( a );
    const V bv = value<V>( b );
    if constexpr( !IsDual<arithmetic_t<B>> )
      return Dual<V>( av * bv, to<V>( a.tan() ) * bv );
    else if constexpr( !IsDual<arithmetic_t<A>> )
      return Dual<V>( av * bv, av * to<V>( b.tan() ) );
    else
      return Dual<V>( av * bv, av * to<V>( b.tan() ) + to<V>( a.tan() ) * bv );
  }

  template<typename A, typename B>
    requires dualnum::Pair<A, B>
  DUAL_INLINE constexpr auto
  operator/( const A& a_, const B& b_ )
  {
    using namespace dualnum;
    typedef common_t<A, B> V;
    const auto& a = lift( a_ );
    const auto& b = lift( b_ );
    const V bv = value<V>( b );
    const V q = value<V>( a ) / bv;
    if constexpr( !IsDual<arithmetic_t<B>> )
      return Dual<V>( q, to<V>( a.tan() ) / bv );
    else if constexpr( !IsDual<arithmetic_t<A>> )
      return Dual<V>( q, -( q * to<V>( b.tan() ) ) / bv );
    else
      return Dual<V>( q, ( to<V>( a.tan() ) - q * to<V>( b.tan() ) ) / bv );
  }

  template<typename T>
  DUAL_INLINE constexpr Dual<T>
  operator+( const Dual<T>& a )
  {
    return a;
  }

  template<typename T>
  DUAL_INLINE constexpr Dual<T>
  operator-( const Dual<T>& a )
  {
    return Dual<T>( -a.val(), -a.tan() );
  }

  // Comparisons: of the values
#define MADMATRIX_DUAL_COMPARE( OP )                                                          \
  template<typename A, typename B>                                                            \
    requires dualnum::Pair<A, B>                                                              \
  DUAL_INLINE constexpr auto                                                                  \
  operator OP( const A& a, const B& b )                                                       \
  {                                                                                           \
    typedef dualnum::common_t<A, B> V;                                                        \
    return dualnum::value<V>( dualnum::lift( a ) ) OP dualnum::value<V>( dualnum::lift( b ) ); \
  }
  MADMATRIX_DUAL_COMPARE( < )
  MADMATRIX_DUAL_COMPARE( <= )
  MADMATRIX_DUAL_COMPARE( > )
  MADMATRIX_DUAL_COMPARE( >= )
  MADMATRIX_DUAL_COMPARE( == )
  MADMATRIX_DUAL_COMPARE( != )
#undef MADMATRIX_DUAL_COMPARE

  template<typename T>
  inline std::ostream&
  operator<<( std::ostream& out, const Dual<T>& x )
  {
    return out << x.val();
  }

  //--------------------------------------------------------------------------
  // Functions of a scalar Dual: f(v) and f'(v) t.
  // A constant (t == 0) has no derivative wherever f' is infinite, as sqrt at 0: the
  // square roots of helas.h are taken at 0 for a momentum along the beam.

  namespace dualnum
  {
    template<typename T>
    DUAL_INLINE Dual<T>
    chain( const T& value, const T& slope, const Dual<T>& x )
    {
      return Dual<T>( value, x.tan() == T( 0 ) ? T( 0 ) : slope * x.tan() );
    }
  }

  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE Dual<T>
  sqrt( const Dual<T>& x )
  {
    const T s = std::sqrt( x.val() );
    return Dual<T>( s, x.tan() == T( 0 ) ? T( 0 ) : x.tan() / ( 2 * s ) );
  }

  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE Dual<T>
  abs( const Dual<T>& x )
  {
    return x.val() < T( 0 ) ? -x : x;
  }

  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE Dual<T>
  fabs( const Dual<T>& x )
  {
    return abs( x );
  }

  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE Dual<T>
  exp( const Dual<T>& x )
  {
    const T e = std::exp( x.val() );
    return dualnum::chain( e, e, x );
  }

  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE Dual<T>
  log( const Dual<T>& x )
  {
    return dualnum::chain<T>( std::log( x.val() ), 1 / x.val(), x );
  }

  template<typename T, typename U>
    requires( std::is_arithmetic_v<T> && std::is_arithmetic_v<U> )
  DUAL_INLINE Dual<T>
  pow( const Dual<T>& x, U e )
  {
    const T n = static_cast<T>( e );
    if( n == T( 0 ) ) return Dual<T>( T( 1 ) );
    return dualnum::chain<T>( std::pow( x.val(), n ), n * std::pow( x.val(), n - 1 ), x );
  }

  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE Dual<T>
  pow( const Dual<T>& x, const Dual<T>& e )
  {
    if( e.tan() == T( 0 ) ) return pow( x, e.val() );
    return exp( e * log( x ) );
  }

  template<typename T, typename U>
    requires( std::is_arithmetic_v<T> && std::is_arithmetic_v<U> )
  DUAL_INLINE Dual<T>
  pow( U x, const Dual<T>& e )
  {
    return pow( Dual<T>( x ), e );
  }

#define MADMATRIX_DUAL_FUNCTION( NAME, SLOPE )         \
  template<typename T>                                 \
    requires std::is_arithmetic_v<T>                   \
  DUAL_INLINE Dual<T>                                  \
  NAME( const Dual<T>& x )                             \
  {                                                    \
    const T v = x.val();                               \
    const T f = std::NAME( v );                        \
    return dualnum::chain<T>( f, SLOPE, x );           \
  }
  MADMATRIX_DUAL_FUNCTION( sin, std::cos( v ) )
  MADMATRIX_DUAL_FUNCTION( cos, -std::sin( v ) )
  MADMATRIX_DUAL_FUNCTION( tan, 1 + f * f )
  MADMATRIX_DUAL_FUNCTION( asin, 1 / std::sqrt( 1 - v * v ) )
  MADMATRIX_DUAL_FUNCTION( acos, -1 / std::sqrt( 1 - v * v ) )
  MADMATRIX_DUAL_FUNCTION( atan, 1 / ( 1 + v * v ) )
  MADMATRIX_DUAL_FUNCTION( sinh, std::cosh( v ) )
  MADMATRIX_DUAL_FUNCTION( cosh, std::sinh( v ) )
  MADMATRIX_DUAL_FUNCTION( tanh, 1 - f * f )
#undef MADMATRIX_DUAL_FUNCTION

  // The compile-time functions of constexpr_math.h, which the alpha_s-dependent couplings
  // apply to the model parameters too (computeDependentCouplings_fromG)
  template<typename T>
  DUAL_INLINE Dual<T> constexpr_sqrt( const Dual<T>& x ) { return sqrt( x ); }
  template<typename T, typename U>
  DUAL_INLINE Dual<T> constexpr_pow( const Dual<T>& x, const U& e ) { return pow( x, e ); }
  template<typename T>
  DUAL_INLINE Dual<T> constexpr_sin( const Dual<T>& x ) { return sin( x ); }
  template<typename T>
  DUAL_INLINE Dual<T> constexpr_cos( const Dual<T>& x ) { return cos( x ); }
  template<typename T>
  DUAL_INLINE Dual<T> constexpr_tan( const Dual<T>& x ) { return tan( x ); }
  template<typename T>
  DUAL_INLINE Dual<T> constexpr_atan( const Dual<T>& x ) { return atan( x ); }

  // amp2 of umami: a sampling weight, of the values
  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE double
  channel_amp2( const Dual<T>& numerator, const Dual<T>& denominator )
  {
    return static_cast<double>( numerator.val() ) / ( static_cast<double>( denominator.val() ) + DBL_MIN );
  }

  //--------------------------------------------------------------------------
  // The helpers of MadMatrixFptypes.h: constrained, so that they outrank its templates

  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE Dual<T>
  fpsqrt( Dual<T> x )
  {
    return sqrt( x );
  }

  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE bool
  fpsignbit( Dual<T> x )
  {
    return std::signbit( x.val() );
  }

  //--------------------------------------------------------------------------
  // cxsmpl<Dual<T>>: its own templates want both operands of one type

  // Those templates again, for Duals: gcc does not inline them by itself
  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE constexpr cxsmpl<Dual<T>>
  operator+( const cxsmpl<Dual<T>>& a, const cxsmpl<Dual<T>>& b )
  {
    return cxsmpl<Dual<T>>( a.real() + b.real(), a.imag() + b.imag() );
  }
  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE constexpr cxsmpl<Dual<T>>
  operator-( const cxsmpl<Dual<T>>& a, const cxsmpl<Dual<T>>& b )
  {
    return cxsmpl<Dual<T>>( a.real() - b.real(), a.imag() - b.imag() );
  }
  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE constexpr cxsmpl<Dual<T>>
  operator*( const cxsmpl<Dual<T>>& a, const cxsmpl<Dual<T>>& b )
  {
    return cxsmpl<Dual<T>>( a.real() * b.real() - a.imag() * b.imag(), a.imag() * b.real() + a.real() * b.imag() );
  }

  template<typename T, typename U>
  concept DualForeign = dualnum::Arithmetic<U>
                        || ( dualnum::IsDual<U> && std::is_arithmetic_v<typename dualnum::traits<U>::value> && !std::is_same_v<U, Dual<T>> );

#define MADMATRIX_DUAL_CX_MIXED( OP )                                \
  template<typename T, typename U>                                   \
    requires( std::is_arithmetic_v<T> && DualForeign<T, U> )         \
  DUAL_INLINE constexpr cxsmpl<Dual<T>>                              \
  operator OP( const U& a, const cxsmpl<Dual<T>>& b )                \
  {                                                                  \
    return cxsmpl<Dual<T>>( Dual<T>( a ) ) OP b;                     \
  }                                                                  \
  template<typename T, typename U>                                   \
    requires( std::is_arithmetic_v<T> && DualForeign<T, U> )         \
  DUAL_INLINE constexpr cxsmpl<Dual<T>>                              \
  operator OP( const cxsmpl<Dual<T>>& a, const U& b )                \
  {                                                                  \
    return a OP cxsmpl<Dual<T>>( Dual<T>( b ) );                     \
  }                                                                  \
  /* a plain complex constant */                                     \
  template<typename T, typename U>                                   \
    requires( std::is_arithmetic_v<T> && std::is_arithmetic_v<U> )   \
  DUAL_INLINE constexpr cxsmpl<Dual<T>>                              \
  operator OP( const cxsmpl<U>& a, const cxsmpl<Dual<T>>& b )        \
  {                                                                  \
    return cxsmpl<Dual<T>>( a.real(), a.imag() ) OP b;               \
  }                                                                  \
  template<typename T, typename U>                                   \
    requires( std::is_arithmetic_v<T> && std::is_arithmetic_v<U> )   \
  DUAL_INLINE constexpr cxsmpl<Dual<T>>                              \
  operator OP( const cxsmpl<Dual<T>>& a, const cxsmpl<U>& b )        \
  {                                                                  \
    return a OP cxsmpl<Dual<T>>( b.real(), b.imag() );               \
  }
  MADMATRIX_DUAL_CX_MIXED( + )
  MADMATRIX_DUAL_CX_MIXED( - )
  MADMATRIX_DUAL_CX_MIXED( * )
  MADMATRIX_DUAL_CX_MIXED( / )
#undef MADMATRIX_DUAL_CX_MIXED

  // Analytic functions of a complex Dual, for the complex model parameters
  // (the complex masses of the complex-mass scheme): f(v) and f'(v) t
  namespace dualnum
  {
    template<typename T>
    inline cxsmpl<Dual<T>>
    analytic( const cxsmpl<Dual<T>>& z, const std::complex<T>& f, const std::complex<T>& slope )
    {
      const std::complex<T> t( z.real().tan(), z.imag().tan() );
      const std::complex<T> d = t == std::complex<T>( 0 ) ? std::complex<T>( 0 ) : slope * t;
      return cxsmpl<Dual<T>>( Dual<T>( f.real(), d.real() ), Dual<T>( f.imag(), d.imag() ) );
    }
    template<typename T>
    inline std::complex<T>
    cxvalue( const cxsmpl<Dual<T>>& z )
    {
      return std::complex<T>( z.real().val(), z.imag().val() );
    }
  }

  template<typename T>
  inline cxsmpl<Dual<T>>
  sqrt( const cxsmpl<Dual<T>>& z )
  {
    const std::complex<T> s = std::sqrt( dualnum::cxvalue( z ) );
    return dualnum::analytic( z, s, T( 0.5 ) / s );
  }

  template<typename T>
  inline cxsmpl<Dual<T>>
  exp( const cxsmpl<Dual<T>>& z )
  {
    const std::complex<T> e = std::exp( dualnum::cxvalue( z ) );
    return dualnum::analytic( z, e, e );
  }

  template<typename T>
  inline cxsmpl<Dual<T>>
  log( const cxsmpl<Dual<T>>& z )
  {
    const std::complex<T> v = dualnum::cxvalue( z );
    return dualnum::analytic( z, std::log( v ), T( 1 ) / v );
  }

  template<typename T, typename U>
    requires std::is_arithmetic_v<U>
  inline cxsmpl<Dual<T>>
  pow( const cxsmpl<Dual<T>>& z, const U& e )
  {
    const std::complex<T> v = dualnum::cxvalue( z );
    const T n = static_cast<T>( e );
    return dualnum::analytic( z, std::pow( v, n ), n * std::pow( v, n - 1 ) );
  }

  template<typename T>
  inline cxsmpl<Dual<T>>
  pow( const cxsmpl<Dual<T>>& z, const Dual<T>& e )
  {
    if( e.tan() == T( 0 ) ) return pow( z, e.val() );
    return exp( cxsmpl<Dual<T>>( e ) * log( z ) );
  }
}

// std::abs is written out in helas.h and SigmaKin.cc
namespace std
{
  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE madmatrix::Dual<T>
  abs( const madmatrix::Dual<T>& x )
  {
    return madmatrix::abs( x );
  }

  template<typename T>
    requires std::is_arithmetic_v<T>
  DUAL_INLINE madmatrix::Dual<T>
  copysign( const madmatrix::Dual<T>& x, const madmatrix::Dual<T>& y )
  {
    return std::signbit( x.val() ) == std::signbit( y.val() ) ? x : -x;
  }

  template<typename T>
  class numeric_limits<madmatrix::Dual<T>> : public numeric_limits<T>
  {
  };
}

#endif // MADMATRIXDUAL_H

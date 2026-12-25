// Copyright (C) 2026 UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// The arithmetic of the loop couplings of the C++ virtual (LoopCouplings.h, written by
// madmatrix/loop_couplings.py; dev/notes/nlo_madmatrix_virtual_phase3d.md, the bridge): the
// model's parameters and couplings in a real type R, double in the virtual's library and
// double-double in its rescue (as MadLoop's quadruple-precision rescue computes its MP__
// couplings from the card's values promoted), with a complex type of R, the UFO functions of
// the loop models (MadLoop's model_functions.f: cond, condif, recms, reglog, reglogp, reglogm,
// regsqrt, grreglog, arg) and, for double-double, the elementary functions that its
// arithmetic lacks (exp, log, sin, cos, atan2), to its precision.
//
// These run on the host, once per run for the parameters that do not depend on the strong
// coupling or the renormalisation scale, and once per event for the others.

#ifndef MADMATRIX_LOOPMODEL_H
#define MADMATRIX_LOOPMODEL_H 1

#include <cmath>
#include <limits>

// double-double: in the rescue's build, and in a file of the double build compiled as the rescue
// (strict arithmetic, MADMATRIX_LOOP_MODEL_DOUBLEDOUBLE), which computes the rescue's couplings
#if defined( MADMATRIX_DOUBLEDOUBLE ) || defined( MADMATRIX_LOOP_MODEL_DOUBLEDOUBLE )
#define MADMATRIX_LOOP_MODEL_DD 1
#include "Arithmetics/CompleXDW/DW.h"
#endif

namespace madmatrix
{
  namespace loop
  {
    namespace model
    {
      // ---- the real type ----
      inline double leading( const double x ) { return x; }
      inline double exp( const double x ) { return std::exp( x ); }
      inline double log( const double x ) { return std::log( x ); }
      inline double sqrt( const double x ) { return std::sqrt( x ); }
      inline double sin( const double x ) { return std::sin( x ); }
      inline double cos( const double x ) { return std::cos( x ); }
      inline double atan2( const double y, const double x ) { return std::atan2( y, x ); }
      inline double fabs( const double x ) { return std::fabs( x ); }
      template<class R>
      inline R pi();
      template<>
      inline double pi<double>() { return 3.141592653589793238462643383279502884; }

#ifdef MADMATRIX_LOOP_MODEL_DD
      typedef DW<double> dd;
      inline double leading( const dd& x ) { return x.hi(); }
      template<>
      inline dd pi<dd>() { return dd( 3.141592653589793116, 1.2246467991473532072e-16 ); }
      inline dd ln2() { return dd( 0.6931471805599452862, 2.3190468138462995584e-17 ); }
      inline dd fabs( const dd& x ) { return x.hi() < 0 ? -x : x; }
      inline dd sqrt( const dd& x ) { return x.hi() == 0 ? dd( 0 ) : ::sqrt( x ); }
      // exp(x) = 2^k exp(r), x = k ln2 + r, exp(r) from its Taylor series at r / 512, squared 9 times
      inline dd exp( const dd& x )
      {
        if( x.hi() > 709.7 ) return dd( std::numeric_limits<double>::infinity() );
        if( x.hi() < -745 ) return dd( 0 );
        const double k = std::nearbyint( x.hi() / 0.6931471805599452862 );
        const dd r = ( x - ln2() * dd( k ) ) / dd( 512. );
        dd term = r, sum = r; // exp(r) - 1
        for( int n = 2; n < 20; n++ )
        {
          term = term * r / dd( double( n ) );
          sum = sum + term;
          if( std::fabs( term.hi() ) < 1e-36 * ( 1 + std::fabs( sum.hi() ) ) ) break;
        }
        for( int i = 0; i < 9; i++ ) sum = sum * ( sum + dd( 2. ) ); // e^(2r) - 1 = (e^r - 1)(e^r + 1)
        const dd e = sum + dd( 1. );
        return dd( std::ldexp( e.hi(), int( k ) ), std::ldexp( e.lo(), int( k ) ) );
      }
      // log(x): one Newton step y + x exp(-y) - 1 from the double logarithm y
      inline dd log( const dd& x )
      {
        if( !( x.hi() > 0 ) ) return dd( std::log( x.hi() ) );
        const dd y( std::log( x.hi() ) );
        return y + x * exp( -y ) - dd( 1. );
      }
      // sin and cos of r, |r| <= pi/4, from their Taylor series
      inline void sincosReduced( const dd& r, dd& s, dd& c )
      {
        const dd r2 = r * r;
        dd ts = r, tc = dd( 1. );
        s = ts;
        c = tc;
        for( int n = 1; n < 30; n++ )
        {
          ts = -ts * r2 / dd( double( ( 2 * n ) * ( 2 * n + 1 ) ) );
          tc = -tc * r2 / dd( double( ( 2 * n - 1 ) * ( 2 * n ) ) );
          s = s + ts;
          c = c + tc;
          if( std::fabs( ts.hi() ) < 1e-36 && std::fabs( tc.hi() ) < 1e-36 ) break;
        }
      }
      inline void sincos( const dd& x, dd& s, dd& c )
      {
        const dd halfpi = pi<dd>() / dd( 2. );
        const double k = std::nearbyint( x.hi() / halfpi.hi() );
        dd rs, rc;
        sincosReduced( x - halfpi * dd( k ), rs, rc );
        switch( ( long( k ) % 4 + 4 ) % 4 )
        {
          case 0: s = rs; c = rc; break;
          case 1: s = rc; c = -rs; break;
          case 2: s = -rs; c = -rc; break;
          default: s = -rc; c = rs; break;
        }
      }
      inline dd sin( const dd& x )
      {
        dd s, c;
        sincos( x, s, c );
        return s;
      }
      inline dd cos( const dd& x )
      {
        dd s, c;
        sincos( x, s, c );
        return c;
      }
      // atan2(y, x): one Newton step from the double angle t, t + (y cos t - x sin t) / (x cos t + y sin t)
      inline dd atan2( const dd& y, const dd& x )
      {
        if( x.hi() == 0 && y.hi() == 0 ) return dd( 0 );
        const dd t( std::atan2( y.hi(), x.hi() ) );
        dd s, c;
        sincos( t, s, c );
        return t + ( y * c - x * s ) / ( x * c + y * s );
      }
#endif

      // an external parameter's place in the card: its block (lower case) and its one or two codes
      struct CardEntry
      {
        const char* block;
        int ncodes;
        int codes[2];
      };

      // ---- the complex type of R ----
      template<class R>
      struct Cx
      {
        R re, im;
        Cx()
          : re( 0. ), im( 0. ) {}
        Cx( const R& r )
          : re( r ), im( 0. ) {}
        Cx( const R& r, const R& i )
          : re( r ), im( i ) {}
        template<class U>
        explicit Cx( const Cx<U>& c )
          : re( c.re ), im( c.im ) {}
      };
      template<class R>
      inline Cx<R> operator+( const Cx<R>& a, const Cx<R>& b ) { return Cx<R>( a.re + b.re, a.im + b.im ); }
      template<class R>
      inline Cx<R> operator-( const Cx<R>& a, const Cx<R>& b ) { return Cx<R>( a.re - b.re, a.im - b.im ); }
      template<class R>
      inline Cx<R> operator-( const Cx<R>& a ) { return Cx<R>( -a.re, -a.im ); }
      template<class R>
      inline Cx<R> operator+( const Cx<R>& a ) { return a; }
      template<class R>
      inline Cx<R> operator*( const Cx<R>& a, const Cx<R>& b ) { return Cx<R>( a.re * b.re - a.im * b.im, a.re * b.im + a.im * b.re ); }
      template<class R>
      inline Cx<R> operator/( const Cx<R>& a, const Cx<R>& b )
      {
        const R d = b.re * b.re + b.im * b.im;
        return Cx<R>( ( a.re * b.re + a.im * b.im ) / d, ( a.im * b.re - a.re * b.im ) / d );
      }
      // with a real of R, or a double constant of the expressions
      template<class R>
      inline Cx<R> operator+( const Cx<R>& a, const R& b ) { return Cx<R>( a.re + b, a.im ); }
      template<class R>
      inline Cx<R> operator+( const R& a, const Cx<R>& b ) { return Cx<R>( a + b.re, b.im ); }
      template<class R>
      inline Cx<R> operator-( const Cx<R>& a, const R& b ) { return Cx<R>( a.re - b, a.im ); }
      template<class R>
      inline Cx<R> operator-( const R& a, const Cx<R>& b ) { return Cx<R>( a - b.re, -b.im ); }
      template<class R>
      inline Cx<R> operator*( const Cx<R>& a, const R& b ) { return Cx<R>( a.re * b, a.im * b ); }
      template<class R>
      inline Cx<R> operator*( const R& a, const Cx<R>& b ) { return Cx<R>( a * b.re, a * b.im ); }
      template<class R>
      inline Cx<R> operator/( const Cx<R>& a, const R& b ) { return Cx<R>( a.re / b, a.im / b ); }
      template<class R>
      inline Cx<R> operator/( const R& a, const Cx<R>& b ) { return Cx<R>( a ) / b; }
      template<class R>
      inline bool operator==( const Cx<R>& a, const Cx<R>& b ) { return a.re == b.re && a.im == b.im; }

      template<class R>
      inline R real( const Cx<R>& z ) { return z.re; }
      template<class R>
      inline R imag( const Cx<R>& z ) { return z.im; }
      template<class R>
      inline R real( const R& x ) { return x; }
      template<class R>
      inline R imag( const R& ) { return R( 0. ); }
      template<class R>
      inline Cx<R> conj( const Cx<R>& z ) { return Cx<R>( z.re, -z.im ); }
      template<class R>
      inline R abs( const Cx<R>& z ) { return sqrt( z.re * z.re + z.im * z.im ); }
      template<class R>
      inline R arg( const Cx<R>& z ) { return atan2( z.im, z.re ); }
      template<class R>
      inline Cx<R> sqrt( const Cx<R>& z )
      {
        // principal branch, the cut along the negative real axis (std::sqrt)
        if( leading( z.im ) == 0 )
        {
          if( !( leading( z.re ) < 0 ) ) return Cx<R>( sqrt( z.re ), R( 0. ) );
          return Cx<R>( R( 0. ), sqrt( -z.re ) );
        }
        const R m = abs( z );
        const R a = sqrt( ( m + fabs( z.re ) ) / R( 2. ) );
        if( !( leading( z.re ) < 0 ) ) return Cx<R>( a, z.im / ( R( 2. ) * a ) );
        return Cx<R>( fabs( z.im ) / ( R( 2. ) * a ), leading( z.im ) < 0 ? -a : a );
      }
      template<class R>
      inline Cx<R> log( const Cx<R>& z ) { return Cx<R>( log( abs( z ) ), arg( z ) ); }
      template<class R>
      inline Cx<R> exp( const Cx<R>& z )
      {
        const R m = exp( z.re );
        return Cx<R>( m * cos( z.im ), m * sin( z.im ) );
      }
      // x^y as the expressions write it, pow(x, 6.): exact products for an integral y
      template<class T, class R>
      inline T powInteger( T x, long n )
      {
        if( n < 0 ) return T( R( 1. ) ) / powInteger<T, R>( x, -n );
        T result( R( 1. ) );
        while( n )
        {
          if( n & 1 ) result = result * x;
          x = x * x;
          n >>= 1;
        }
        return result;
      }
      template<class R, class Y>
      inline R pow( const R& x, const Y& y )
      {
        const double n = leading( y );
        if( n == std::nearbyint( n ) && std::fabs( n ) < 64 ) return powInteger<R, R>( x, long( n ) );
        return exp( R( y ) * log( x ) );
      }
      template<class R, class Y>
      inline Cx<R> pow( const Cx<R>& x, const Y& y )
      {
        const double n = leading( y );
        if( n == std::nearbyint( n ) && std::fabs( n ) < 64 ) return powInteger<Cx<R>, R>( x, long( n ) );
        return exp( Cx<R>( R( y ) ) * log( x ) );
      }

      // A value as a parameter of either type (MadLoop's Fortran assigns a complex value to a
      // real parameter by taking its real part)
      template<class R>
      inline R toReal( const R& x ) { return x; }
      template<class R>
      inline R toReal( const Cx<R>& z ) { return z.re; }
      template<class R>
      inline Cx<R> toComplex( const R& x ) { return Cx<R>( x ); }
      template<class R>
      inline Cx<R> toComplex( const Cx<R>& z ) { return z; }

      // ---- the UFO functions of model_functions.f ----
      // MadLoop's regularisation of an argument: an imaginary part of zero is +0, a real part of zero
      // is +0 (Fortran's DCMPLX(DBLE(ARG), 0D0) and DCMPLX(0D0, DIMAG(ARG)))
      template<class R>
      inline Cx<R> regularised( Cx<R> z )
      {
        if( leading( z.im ) == 0 ) z.im = R( 0. );
        if( leading( z.re ) == 0 ) z.re = R( 0. );
        return z;
      }
      template<class R>
      inline Cx<R> COND_c( const Cx<R>& condition, const Cx<R>& truecase, const Cx<R>& falsecase )
      {
        return ( leading( condition.re ) == 0 && leading( condition.im ) == 0 ) ? truecase : falsecase;
      }
      template<class R>
      inline Cx<R> condif_c( const bool condition, const Cx<R>& truecase, const Cx<R>& falsecase ) { return condition ? truecase : falsecase; }
      template<class R>
      inline Cx<R> RECMS_c( const bool condition, const Cx<R>& expr ) { return condition ? expr : Cx<R>( expr.re ); }
      template<class R>
      inline Cx<R> reglog_c( const Cx<R>& in )
      {
        const Cx<R> z = regularised( in );
        if( leading( z.re ) == 0 && leading( z.im ) == 0 ) return Cx<R>();
        return log( z );
      }
      template<class R>
      inline Cx<R> reglogp_c( const Cx<R>& in )
      {
        const Cx<R> z = regularised( in );
        if( leading( z.re ) == 0 && leading( z.im ) == 0 ) return Cx<R>();
        Cx<R> l = log( z );
        if( leading( z.re ) < 0 && leading( z.im ) < 0 ) l.im = l.im + R( 2. ) * pi<R>();
        return l;
      }
      template<class R>
      inline Cx<R> reglogm_c( const Cx<R>& in )
      {
        const Cx<R> z = regularised( in );
        if( leading( z.re ) == 0 && leading( z.im ) == 0 ) return Cx<R>();
        Cx<R> l = log( z );
        if( leading( z.re ) < 0 && leading( z.im ) > 0 ) l.im = l.im - R( 2. ) * pi<R>();
        return l;
      }
      template<class R>
      inline Cx<R> regsqrt_c( const Cx<R>& in ) { return sqrt( regularised( in ) ); }
      template<class R>
      inline Cx<R> grreglog_c( const R& logsw, const Cx<R>& in1, const Cx<R>& in2 )
      {
        const Cx<R> a = regularised( in1 ), b = regularised( in2 );
        if( leading( a.re ) == 0 && leading( a.im ) == 0 ) return Cx<R>();
        const bool firstsheet = !( leading( a.im * b.im ) < 0 ) || !( leading( a.re ) < 0 ) || !( leading( b.re ) < 0 );
        Cx<R> l = log( a );
        if( !firstsheet ) l.im = leading( a.im ) > 0 ? l.im - logsw * R( 2. ) * pi<R>() : l.im + logsw * R( 2. ) * pi<R>();
        return l;
      }

      // The front functions: their arguments real or complex (the writer makes every constant of
      // the expressions an R, so that each argument is an R or a Cx<R>)
      template<class A, class B, class C>
      inline auto COND( const A& c, const B& t, const C& f ) { return COND_c( toComplex( c ), toComplex( t ), toComplex( f ) ); }
      template<class B, class C>
      inline auto condif( const bool c, const B& t, const C& f ) { return condif_c( c, toComplex( t ), toComplex( f ) ); }
      template<class A>
      inline auto RECMS( const bool c, const A& x ) { return RECMS_c( c, toComplex( x ) ); }
      template<class A>
      inline auto reglog( const A& x ) { return reglog_c( toComplex( x ) ); }
      template<class A>
      inline auto reglogp( const A& x ) { return reglogp_c( toComplex( x ) ); }
      template<class A>
      inline auto reglogm( const A& x ) { return reglogm_c( toComplex( x ) ); }
      template<class A>
      inline auto regsqrt( const A& x ) { return regsqrt_c( toComplex( x ) ); }
      template<class L, class A, class B>
      inline auto grreglog( const L& logsw, const A& a, const B& b ) { return grreglog_c( toReal( logsw ), toComplex( a ), toComplex( b ) ); }
      template<class R>
      inline R ABS( const R& x ) { return fabs( x ); }
      template<class R>
      inline R ABS( const Cx<R>& z ) { return abs( z ); }
    }
  }
}

#endif // MADMATRIX_LOOPMODEL_H

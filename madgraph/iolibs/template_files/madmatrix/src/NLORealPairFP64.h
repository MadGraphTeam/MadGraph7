// FP64 FKS pair currents of the NLO real-emission matrix elements, for FPTYPE=v (FP32 amplitudes, FP64 momenta).
//
// Near the collinear limit of two massless external partons i, j the current J_ij loses ~ 1/sqrt(1 - cos theta_ij)
// digits in FP32: the numerator contractions are O(E theta) out of O(E) components. MADMATRIX_PAIR_FP64 evaluates
// such a current, its two external wavefunctions included, in FP64 on the SIMD pages where any lane has
// 1 - cos theta_ij below the gate (MG7_NLO_REAL_COLLINEAR_GATE, default 1e-3), with
//  - s_ij = |p_i||p_j||n_i - n_j|^2 (no cancellation at small angle),
//  - the FD projection of a gluon current, exact in Feynman gauge (the rest of the amplitude is a conserved current).
// The result is narrowed back to the FP32 wavefunction. Other builds keep the generated FP32 call.
#ifndef NLOREALPAIRFP64_H
#define NLOREALPAIRFP64_H 1

#if not defined MADMATRIX_GPUIMPL and defined MADMATRIX_FPTYPE_FLOAT and defined MADMATRIX_FPTYPE_MOMENTA_DOUBLE
#define MADMATRIX_NLO_PAIR_FP64 1
#endif

#ifdef MADMATRIX_NLO_PAIR_FP64

#include <cmath>
#include <cstdlib>
#include <new>

// One generated statement: the FP64 current on gated pages, then (else) the FP32 call that follows the macro.
#define MADMATRIX_PAIR_FP64( a, b, ... ) \
  if( __builtin_expect( jij64::near_collinear<M_ACCESS>( momenta, a, b ), 0 ) ) { __VA_ARGS__ } else

namespace jij64
{
  using namespace madmatrix;
  using cxd = madmatrix::cxsmpl<double>;

#ifdef MADMATRIX_SIMD
  constexpr int lanes = neppV;
  using dv = fptype_momenta_sv;
  using bv = decltype( dv{} < dv{} );

  struct cxv
  {
    dv r, i;
    cxv() : r{ 0 }, i{ 0 } {}
    cxv( const dv& re, const dv& im ) : r( re ), i( im ) {}
    cxv( const dv& re ) : r( re ), i{ 0 } {}
    cxv( double re ) : r( dv{} + re ), i{ 0 } {}
    cxv( const cxd& c ) : r( dv{} + c.real() ), i( dv{} + c.imag() ) {}
    const dv& real() const { return r; }
    const dv& imag() const { return i; }
    cxv& operator+=( const cxv& c ) { r += c.r; i += c.i; return *this; }
    cxv& operator-=( const cxv& c ) { r -= c.r; i -= c.i; return *this; }
    cxv& operator*=( const cxv& c ) { const dv re = r * c.r - i * c.i; i = r * c.i + i * c.r; r = re; return *this; }
  };

  inline cxv operator+( const cxv& a ) { return a; }
  inline cxv operator-( const cxv& a ) { return { -a.r, -a.i }; }
  inline cxv operator+( const cxv& a, const cxv& b ) { return { a.r + b.r, a.i + b.i }; }
  inline cxv operator-( const cxv& a, const cxv& b ) { return { a.r - b.r, a.i - b.i }; }
  inline cxv operator*( const cxv& a, const cxv& b ) { return { a.r * b.r - a.i * b.i, a.r * b.i + a.i * b.r }; }
  inline cxv operator/( const cxv& a, const cxv& b )
  {
    const dv n = 1. / ( b.r * b.r + b.i * b.i );
    return { ( a.r * b.r + a.i * b.i ) * n, ( a.i * b.r - a.r * b.i ) * n };
  }
  inline cxv operator+( const cxv& a, const dv& b ) { return { a.r + b, a.i }; }
  inline cxv operator+( const dv& a, const cxv& b ) { return { a + b.r, b.i }; }
  inline cxv operator-( const cxv& a, const dv& b ) { return { a.r - b, a.i }; }
  inline cxv operator-( const dv& a, const cxv& b ) { return { a - b.r, -b.i }; }
  inline cxv operator*( const cxv& a, const dv& b ) { return { a.r * b, a.i * b }; }
  inline cxv operator*( const dv& a, const cxv& b ) { return { a * b.r, a * b.i }; }
  inline cxv operator/( const cxv& a, const dv& b ) { const dv rb = 1. / b; return { a.r * rb, a.i * rb }; }
  inline cxv operator/( const dv& a, const cxv& b ) { return cxv( a ) / b; }
  inline cxv operator+( const cxv& a, double b ) { return { a.r + b, a.i }; }
  inline cxv operator+( double a, const cxv& b ) { return { a + b.r, b.i }; }
  inline cxv operator-( const cxv& a, double b ) { return { a.r - b, a.i }; }
  inline cxv operator-( double a, const cxv& b ) { return { a - b.r, -b.i }; }
  inline cxv operator*( const cxv& a, double b ) { return { a.r * b, a.i * b }; }
  inline cxv operator*( double a, const cxv& b ) { return { a * b.r, a * b.i }; }
  inline cxv operator/( const cxv& a, double b ) { return { a.r / b, a.i / b }; }
  inline cxv operator/( double a, const cxv& b ) { return cxv( a ) / b; }
  inline cxv operator+( const cxv& a, const cxd& b ) { return a + cxv( b ); }
  inline cxv operator+( const cxd& a, const cxv& b ) { return cxv( a ) + b; }
  inline cxv operator-( const cxv& a, const cxd& b ) { return a - cxv( b ); }
  inline cxv operator-( const cxd& a, const cxv& b ) { return cxv( a ) - b; }
  inline cxv operator*( const cxv& a, const cxd& b ) { return { a.r * b.real() - a.i * b.imag(), a.r * b.imag() + a.i * b.real() }; }
  inline cxv operator*( const cxd& a, const cxv& b ) { return b * a; }
  inline cxv operator/( const cxv& a, const cxd& b ) { return a / cxv( b ); }
  inline cxv operator/( const cxd& a, const cxv& b ) { return cxv( a ) / b; }
  inline cxv operator*( const dv& a, const cxd& b ) { return { a * b.real(), a * b.imag() }; }
  inline cxv operator*( const cxd& a, const dv& b ) { return b * a; }

  // dv by value: the generated code passes volatile vectors.
  inline dv fpternary( const bv& m, dv a, dv b ) { return m ? a : b; }
  inline dv fpternary( const bv& m, dv a, double b ) { return fpternary( m, a, dv{} + b ); }
  inline dv fpternary( const bv& m, double a, dv b ) { return fpternary( m, dv{} + a, b ); }
  inline dv fpternary( const bv& m, double a, double b ) { return fpternary( m, dv{} + a, dv{} + b ); }
  inline cxv cxternary( const bv& m, const cxv& a, const cxv& b ) { return { fpternary( m, a.r, b.r ), fpternary( m, a.i, b.i ) }; }
  inline double fpsqrt( double v ) { return std::sqrt( v ); }
  inline dv fpsqrt( dv v )
  {
    dv out;
    for( int l = 0; l < lanes; l++ ) out[l] = std::sqrt( v[l] );
    return out;
  }
  inline dv fpmax( dv a, dv b ) { return fpternary( a >= b, a, b ); }
  inline dv fpmax( dv a, double b ) { return fpmax( a, dv{} + b ); }
  inline dv fpmax( double a, dv b ) { return fpmax( dv{} + a, b ); }
  inline dv fpmin( dv a, dv b ) { return fpternary( a <= b, a, b ); }
  inline dv fpmin( dv a, double b ) { return fpmin( a, dv{} + b ); }
  inline dv fpmin( double a, dv b ) { return fpmin( dv{} + a, b ); }
  inline bv fpsignbit( dv v ) { return v < 0. || ( v == 0. && 1. / v < 0. ); }
  inline cxv cxmake( dv re, dv im ) { return { re, im }; }
  inline cxv cxmake( dv re, double im ) { return { re, dv{} + im }; }
  inline cxv cxmake( double re, dv im ) { return { dv{} + re, im }; }
  inline cxv cxconj( const cxv& c ) { return { c.r, -c.i }; }
  inline dv cxreal( const cxv& c ) { return c.r; }
  inline dv cximag( const cxv& c ) { return c.i; }
  inline bool any( const bv& m )
  {
    for( int l = 0; l < lanes; l++ )
      if( m[l] ) return true;
    return false;
  }

  inline dv widen( const fptype_amp_sv& x ) { return __builtin_convertvector( x, dv ); }
  inline cxv widen( const cxtype_sv& c ) { return { widen( c.real() ), widen( c.imag() ) }; }
  inline cxtype_amp_sv narrow( const cxv& c )
  {
    return cxtype_amp_sv( __builtin_convertvector( c.r, fptype_amp_sv ), __builtin_convertvector( c.i, fptype_amp_sv ) );
  }
#else
  constexpr int lanes = 1;
  using dv = double;
  using bv = bool;
  using cxv = cxd;
  inline double fpternary( bool m, double a, double b ) { return m ? a : b; }
  inline cxd cxternary( bool m, const cxd& a, const cxd& b ) { return m ? a : b; }
  inline double fpsqrt( double v ) { return std::sqrt( v ); }
  inline double fpmax( double a, double b ) { return a >= b ? a : b; }
  inline double fpmin( double a, double b ) { return a <= b ? a : b; }
  inline bool fpsignbit( double v ) { return std::signbit( v ); }
  inline bool any( bool m ) { return m; }
  inline double widen( double x ) { return x; }
  inline cxd widen( const cxtype_sv& c ) { return cxd( c.real(), c.imag() ); }
  inline cxtype_amp_sv narrow( const cxd& c ) { return madmatrix::cxmake( static_cast<fptype_amp>( c.real() ), static_cast<fptype_amp>( c.imag() ) ); }
#endif
  inline cxd cxmake( double re, double im ) { return cxd( re, im ); }

  struct A64
  {
    static constexpr int np4 = 4;
    dv pvec[4];
    cxv w[5];
    int flv_index;
#ifdef MADMATRIX_MIXED_FLAVOR_PAGES
    int flv_lane[lanes];
#endif
  };

  // The flavour of each lane, as for ALOHAOBJ in HelAmps_<model>.h.
#ifdef MADMATRIX_MIXED_FLAVOR_PAGES
  inline int flv_at( const A64& o, int l ) { return o.flv_index == flv_mixed_id ? o.flv_lane[l] : o.flv_index; }
  inline bool flv_mixed( const A64& a, const A64& b ) { return a.flv_index == flv_mixed_id || b.flv_index == flv_mixed_id; }
  template<class D, class S>
  inline void flv_copy( D& d, const S& s )
  {
    d.flv_index = s.flv_index;
    if( s.flv_index == flv_mixed_id )
      for( int l = 0; l < lanes; l++ ) d.flv_lane[l] = s.flv_lane[l];
  }
  inline void flv_set_lanes( A64& o, const int* flavours )
  {
    o.flv_index = flv_mixed_id;
    for( int l = 0; l < lanes; l++ ) o.flv_lane[l] = flavours[l];
  }
  inline dv flv_diag_keep( const A64& a, const A64& b )
  {
    dv keep = dv{} + 0.;
    for( int l = 0; l < lanes; l++ ) keep[l] = flv_at( a, l ) == flv_at( b, l ) && flv_at( a, l ) != -1 ? 1. : 0.;
    return keep;
  }
#else
  constexpr bool flv_mixed( const A64&, const A64& ) { return false; }
  template<class D, class S>
  inline void flv_copy( D& d, const S& s ) { d.flv_index = s.flv_index; }
  inline dv flv_diag_keep( const A64&, const A64& ) { return dv{}; } // never called
#endif

  template<class T>
  inline const T& id64( const T& x ) { return x; }

  // FP64 external wavefunctions of the gated currents, computed on first use in a page.
  template<int N>
  struct Externals
  {
    union { A64 wf[N]; }; // left unconstructed: most pages gate nothing
    bool ready[N] = {};
    Externals() {}
    A64& fill( int leg )
    {
      ready[leg] = true;
      return *new( &wf[leg] ) A64;
    }
  };

  inline double collinear_gate()
  {
    static const double gate = [] {
      const char* value = std::getenv( "MG7_NLO_REAL_COLLINEAR_GATE" );
      return value ? std::atof( value ) : 1e-3;
    }();
    return gate;
  }

  // Massless legs, pvec signed by flow (incoming < 0): (a + b)^2 = 2 a.b = s_a s_b |a||b| |n_a - n_b|^2,
  // n = sign(E) p/|p| the physical direction.
  inline dv stable_s( const dv a[4], const dv b[4] )
  {
    const dv sign_a = fpternary( a[0] > 0., dv{} + 1., dv{} - 1. );
    const dv sign_b = fpternary( b[0] > 0., dv{} + 1., dv{} - 1. );
    const dv norm_a = fpsqrt( a[1] * a[1] + a[2] * a[2] + a[3] * a[3] );
    const dv norm_b = fpsqrt( b[1] * b[1] + b[2] * b[2] + b[3] * b[3] );
    dv diff2 = dv{} + 0.;
    for( int k = 1; k < 4; k++ )
    {
      const dv d = sign_a * a[k] / norm_a - sign_b * b[k] / norm_b;
      diff2 += d * d;
    }
    return sign_a * sign_b * norm_a * norm_b * diff2;
  }

  inline cxv pair_denom( double ccoeff, const cxv& coup, double M, double W, const dv a[4], const dv b[4] )
  {
    const dv s = stable_s( a, b );
    const dv im = fpternary( s > 0., dv{} + M * W, dv{} + 0. );
    return ccoeff * coup / cxmake( s - M * M, im );
  }

  template<class M_ACCESS>
  inline bool near_collinear( const fptype_momenta* momenta, int a, int b )
  {
    dv dot = dv{} + 0., na = dv{} + 0., nb = dv{} + 0.;
    for( int k = 1; k < 4; k++ )
    {
      const dv pa = M_ACCESS::kernelAccessIp4IparConst( momenta, k, a );
      const dv pb = M_ACCESS::kernelAccessIp4IparConst( momenta, k, b );
      dot += pa * pb;
      na += pa * pa;
      nb += pb * pb;
    }
    // 1 - cos < gate without sqrt: dot > (1 - gate) |a||b|.
    const double cos_min = 1. - collinear_gate();
    return any( ( dot > 0. ) & ( dot * dot > cos_min * cos_min * na * nb ) );
  }

  // Drops the parts of an off-shell gluon current along its momentum q and the FD direction n = (sgn q0, -q/|q|).
  inline void fd_project( A64& v )
  {
    dv q[4], n[4];
    for( int k = 0; k < 4; k++ ) q[k] = -v.pvec[k];
    const dv qabs = fpsqrt( q[1] * q[1] + q[2] * q[2] + q[3] * q[3] );
    n[0] = fpternary( q[0] >= 0., dv{} + 1., dv{} - 1. );
    for( int k = 1; k < 4; k++ ) n[k] = -q[k] / qabs;
    const dv nq = n[0] * q[0] - n[1] * q[1] - n[2] * q[2] - n[3] * q[3];
    const cxv js1 = ( n[0] * v.w[0] - n[1] * v.w[1] - n[2] * v.w[2] - n[3] * v.w[3] ) / nq;
    const cxv js2 = ( q[0] * v.w[0] - q[1] * v.w[1] - q[2] * v.w[2] - q[3] * v.w[3] ) / nq;
    for( int k = 0; k < 4; k++ ) v.w[k] = v.w[k] - q[k] * js1 - n[k] * js2;
  }

  template<class A>
  inline void to_fp32( const A64& in, A& out, cxtype_amp_sv* w )
  {
    for( int k = 0; k < 4; k++ ) out.pvec[k] = in.pvec[k];
    for( int k = 0; k < 4; k++ ) w[k] = narrow( in.w[k] );
    jij64::flv_copy( out, in );
  }
}

#else
#define MADMATRIX_PAIR_FP64( a, b, ... )
#endif

#endif // NLOREALPAIRFP64_H

// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//==========================================================================
// The QCD three-gluon vertex, written by hand instead of by ALOHA. A fragment
// of namespace madmatrix, not a standalone header: it is #included inside the
// namespace by SigmaKin.cc and by HelRecyclingChunks.h.
//
// The exporter only calls it for a model whose gluon vertices are exactly
// those of QCD (madmatrix/gluon_vertices.py), for a massless gluon propagator
// -g/p^2:
//   three gluons  coup3 * f(a,b,c)
//                 * ( g_ab (pb-pa)_c + g_ac (pa-pc)_b + g_bc (pc-pb)_a )
//   four gluons   coup4 * f(a,b,e) f(c,d,e) * ( g_ad g_bc - g_ac g_bd ) + ...
//
// What is different from the ALOHA routines:
//  - the kinematics of the vertex (GluonKin: sums of momenta, propagator) are
//    computed once for all the helicity copies of a call (--hel_recycling);
//  - with --gluon_tensor the four-gluon vertex is part of these routines. A
//    gluon current J made of two others also carries their antisymmetric
//    product X^{mu nu} = Ja^mu Jb^nu - Ja^nu Jb^mu, and the next three-gluon
//    vertex adds X with the coupling of the four-gluon one: the two vertices
//    share the color factor of the cubic diagram they come from. The flags
//    XA, XB, XC tell which legs carry an X (an external gluon, or one made by
//    a quark line, does not) and XO whether the output's is read later.
//
// X is stored apart from the wavefunctions (x_sv, one [6] per current that
// needs it), as its components 01, 02, 03, 12, 13, 23.
//==========================================================================

// Not inlined on the CPU: inline, g g > g g g is 1.4 times slower and takes
// three times as long to build. Hidden: every P* library has its own.
#ifdef MADMATRIX_GPUIMPL
#define MG_GLUON_FUNCTION __device__ inline void
#else
#define MG_GLUON_FUNCTION __attribute__( ( noinline, visibility( "hidden" ) ) ) void
#endif

// What a three-gluon vertex needs of the momenta of two of its legs, a and b
// (the third one has -pa-pb), and its couplings times i, over p^2 for a current.
struct GluonKin
{
  fptype_amp_sv dba[4];   // pb - pa
  fptype_amp_sv sa[4];    // 2 pa + pb
  fptype_amp_sv sb[4];    // pa + 2 pb
  fptype_momenta_sv p[4]; // pa + pb
  cxtype_amp_sv f3;       // of the three-gluon vertex
  cxtype_amp_sv f4;       // of the four-gluon vertex (set if CONTACT only)
};

// PROP: with the propagator of the third leg. CONTACT: with the four-gluon coupling.
template<class C_ACCESS, bool PROP, bool CONTACT>
__device__ inline void
gluon_kin( const ALOHAOBJ& A, const ALOHAOBJ& B, const fptype* coup3, [[maybe_unused]] const fptype* coup4, GluonKin& k )
{
  const cxtype_amp_sv cI = cxmake( fptype_amp( 0 ), fptype_amp( 1 ) );
  for( int i = 0; i < 4; i++ ) k.p[i] = A.pvec[i] + B.pvec[i];
  for( int i = 0; i < 4; i++ )
  {
    k.dba[i] = fpamp_of_mom( B.pvec[i] - A.pvec[i] );
    k.sa[i] = fpamp_of_mom( k.p[i] + A.pvec[i] );
    k.sb[i] = fpamp_of_mom( k.p[i] + B.pvec[i] );
  }
  if constexpr( PROP )
  {
    // the same denominator as the ALOHA routines (precision, see MadMatrixDenom.h)
    const fptype_denom zero = 0.;
    const fptype_denom_sv q[4] = { -k.p[0], -k.p[1], -k.p[2], -k.p[3] };
    k.f3 = cI * cxtype_amp_sv( denom_sum2( fptype( 1 ), C_ACCESS::kernelAccessConst( coup3 ), q, A.pvec, B.pvec, zero, zero, 1., 1., true ) );
    if constexpr( CONTACT )
      k.f4 = cI * cxtype_amp_sv( denom_sum2( fptype( 1 ), C_ACCESS::kernelAccessConst( coup4 ), q, A.pvec, B.pvec, zero, zero, 1., 1., true ) );
  }
  else
  {
    k.f3 = cI * cxtype_amp_sv( C_ACCESS::kernelAccessConst( coup3 ) );
    if constexpr( CONTACT ) k.f4 = cI * cxtype_amp_sv( C_ACCESS::kernelAccessConst( coup4 ) );
  }
}

// The Minkowski product of a current with a current or a momentum
template<typename V>
__device__ inline cxtype_amp_sv
gluon_dot( const cxtype_amp_sv* a, const V* v )
{
  return a[0] * v[0] - a[1] * v[1] - a[2] * v[2] - a[3] * v[3];
}

// Component M of X^{mu nu} v_nu
template<int M>
__device__ inline cxtype_amp_sv
gluon_x_dot( const cxtype_amp_sv* x, const cxtype_amp_sv* v )
{
  if constexpr( M == 0 )
    return -( x[0] * v[1] + x[1] * v[2] + x[2] * v[3] );
  else if constexpr( M == 1 )
    return -( x[0] * v[0] + x[3] * v[2] + x[4] * v[3] );
  else if constexpr( M == 2 )
    return x[3] * v[1] - x[1] * v[0] - x[5] * v[3];
  else
    return x[4] * v[1] - x[2] * v[0] + x[5] * v[2];
}

// u_mu X^{mu nu} v_nu
__device__ inline cxtype_amp_sv
gluon_x_dot2( const cxtype_amp_sv* x, const cxtype_amp_sv* u, const cxtype_amp_sv* v )
{
  return x[0] * ( u[1] * v[0] - u[0] * v[1] ) + x[1] * ( u[2] * v[0] - u[0] * v[2] ) + x[2] * ( u[3] * v[0] - u[0] * v[3] ) +
    x[3] * ( u[1] * v[2] - u[2] * v[1] ) + x[4] * ( u[1] * v[3] - u[3] * v[1] ) + x[5] * ( u[2] * v[3] - u[3] * v[2] );
}

// Component M (upper index) of the vertex with its third leg left off
template<int M, bool XA, bool XB>
__device__ inline cxtype_amp_sv
gluon_component( const GluonKin& k,
                 const cxtype_amp_sv* a,
                 [[maybe_unused]] const cxtype_amp_sv* xa,
                 const cxtype_amp_sv* b,
                 [[maybe_unused]] const cxtype_amp_sv* xb,
                 const cxtype_amp_sv& a_sb,
                 const cxtype_amp_sv& b_sa,
                 const cxtype_amp_sv& ab )
{
  const cxtype_amp_sv v3 = ab * k.dba[M] + a[M] * b_sa - b[M] * a_sb;
  if constexpr( XA && XB )
    return k.f3 * v3 + k.f4 * ( gluon_x_dot<M>( xb, a ) - gluon_x_dot<M>( xa, b ) );
  else if constexpr( XB )
    return k.f3 * v3 + k.f4 * gluon_x_dot<M>( xb, a );
  else if constexpr( XA )
    return k.f3 * v3 - k.f4 * gluon_x_dot<M>( xa, b );
  else
    return k.f3 * v3;
}

// The current of two gluons (VVV1P0_1), k from gluon_kin<..., true, XA || XB>
template<class W_ACCESS, bool XA, bool XB, bool XO>
MG_GLUON_FUNCTION
gluon_current( const GluonKin& k,
               const ALOHAOBJ& A,
               const cxtype_amp_sv* xa,
               const ALOHAOBJ& B,
               const cxtype_amp_sv* xb,
               ALOHAOBJ& O,
               [[maybe_unused]] cxtype_amp_sv* xo )
{
  const cxtype_amp_sv* a = W_ACCESS::kernelAccessConst( A.w );
  const cxtype_amp_sv* b = W_ACCESS::kernelAccessConst( B.w );
  cxtype_amp_sv* o = W_ACCESS::kernelAccess( O.w );
  for( int i = 0; i < 4; i++ ) O.pvec[i] = k.p[i];
  const cxtype_amp_sv b_sa = gluon_dot( b, k.sa );
  const cxtype_amp_sv a_sb = gluon_dot( a, k.sb );
  const cxtype_amp_sv ab = gluon_dot( a, b );
  o[0] = gluon_component<0, XA, XB>( k, a, xa, b, xb, a_sb, b_sa, ab );
  o[1] = gluon_component<1, XA, XB>( k, a, xa, b, xb, a_sb, b_sa, ab );
  o[2] = gluon_component<2, XA, XB>( k, a, xa, b, xb, a_sb, b_sa, ab );
  o[3] = gluon_component<3, XA, XB>( k, a, xa, b, xb, a_sb, b_sa, ab );
  if constexpr( XO )
  {
    xo[0] = a[0] * b[1] - b[0] * a[1];
    xo[1] = a[0] * b[2] - b[0] * a[2];
    xo[2] = a[0] * b[3] - b[0] * a[3];
    xo[3] = a[1] * b[2] - b[1] * a[2];
    xo[4] = a[1] * b[3] - b[1] * a[3];
    xo[5] = a[2] * b[3] - b[2] * a[3];
  }
}

// The vertex with its third leg left off (VVV1P1N), k as for the amplitude: the
// amplitude is the plain sum over the components of O (and of xo) times those of
// that leg.
template<class W_ACCESS, bool XA, bool XB, bool XO>
MG_GLUON_FUNCTION
gluon_open( const GluonKin& k,
            const ALOHAOBJ& A,
            const cxtype_amp_sv* xa,
            const ALOHAOBJ& B,
            const cxtype_amp_sv* xb,
            ALOHAOBJ& O,
            [[maybe_unused]] cxtype_amp_sv* xo )
{
  const cxtype_amp_sv* a = W_ACCESS::kernelAccessConst( A.w );
  const cxtype_amp_sv* b = W_ACCESS::kernelAccessConst( B.w );
  cxtype_amp_sv* o = W_ACCESS::kernelAccess( O.w );
  for( int i = 0; i < 4; i++ ) O.pvec[i] = k.p[i];
  const cxtype_amp_sv b_sa = gluon_dot( b, k.sa );
  const cxtype_amp_sv a_sb = gluon_dot( a, k.sb );
  const cxtype_amp_sv ab = gluon_dot( a, b );
  o[0] = gluon_component<0, XA, XB>( k, a, xa, b, xb, a_sb, b_sa, ab );
  o[1] = -gluon_component<1, XA, XB>( k, a, xa, b, xb, a_sb, b_sa, ab );
  o[2] = -gluon_component<2, XA, XB>( k, a, xa, b, xb, a_sb, b_sa, ab );
  o[3] = -gluon_component<3, XA, XB>( k, a, xa, b, xb, a_sb, b_sa, ab );
  if constexpr( XO )
  {
    xo[0] = k.f4 * ( b[0] * a[1] - a[0] * b[1] );
    xo[1] = k.f4 * ( b[0] * a[2] - a[0] * b[2] );
    xo[2] = k.f4 * ( b[0] * a[3] - a[0] * b[3] );
    xo[3] = k.f4 * ( a[1] * b[2] - b[1] * a[2] );
    xo[4] = k.f4 * ( a[1] * b[3] - b[1] * a[3] );
    xo[5] = k.f4 * ( a[2] * b[3] - b[2] * a[3] );
  }
}

// The amplitude of three gluons (VVV1_0), k from gluon_kin<..., false, XA || XB || XC>
template<class W_ACCESS, class A_ACCESS, bool XA, bool XB, bool XC>
MG_GLUON_FUNCTION
gluon_vertex( const GluonKin& k,
              const ALOHAOBJ& A,
              [[maybe_unused]] const cxtype_amp_sv* xa,
              const ALOHAOBJ& B,
              [[maybe_unused]] const cxtype_amp_sv* xb,
              const ALOHAOBJ& C,
              [[maybe_unused]] const cxtype_amp_sv* xc,
              fptype_amp* allvertexes )
{
  const cxtype_amp_sv* a = W_ACCESS::kernelAccessConst( A.w );
  const cxtype_amp_sv* b = W_ACCESS::kernelAccessConst( B.w );
  const cxtype_amp_sv* c = W_ACCESS::kernelAccessConst( C.w );
  cxtype_amp_sv v = k.f3 * ( gluon_dot( a, b ) * gluon_dot( c, k.dba ) + gluon_dot( a, c ) * gluon_dot( b, k.sa ) - gluon_dot( b, c ) * gluon_dot( a, k.sb ) );
  if constexpr( XA || XB || XC )
  {
    cxtype_amp_sv x = cxzero_sv<cxtype_amp_sv>();
    if constexpr( XA ) x = x - gluon_x_dot2( xa, c, b );
    if constexpr( XB ) x = x + gluon_x_dot2( xb, c, a );
    if constexpr( XC ) x = x + gluon_x_dot2( xc, a, b );
    v = v + k.f4 * x;
  }
  ( *A_ACCESS::kernelAccess( allvertexes ) ) = v;
}

// The same current and amplitude in one call, for the plain code (--gluon_tensor)
template<class W_ACCESS, class C_ACCESS, bool XA, bool XB, bool XO>
__device__ inline void
gluon_current1( const ALOHAOBJ& A,
                const cxtype_amp_sv* xa,
                const ALOHAOBJ& B,
                const cxtype_amp_sv* xb,
                const fptype* coup3,
                const fptype* coup4,
                ALOHAOBJ& O,
                cxtype_amp_sv* xo )
{
  GluonKin k;
  gluon_kin<C_ACCESS, true, XA || XB>( A, B, coup3, coup4, k );
  gluon_current<W_ACCESS, XA, XB, XO>( k, A, xa, B, xb, O, xo );
}

template<class W_ACCESS, class A_ACCESS, class C_ACCESS, bool XA, bool XB, bool XC>
__device__ inline void
gluon_vertex1( const ALOHAOBJ& A,
               const cxtype_amp_sv* xa,
               const ALOHAOBJ& B,
               const cxtype_amp_sv* xb,
               const ALOHAOBJ& C,
               const cxtype_amp_sv* xc,
               const fptype* coup3,
               const fptype* coup4,
               fptype_amp* allvertexes )
{
  GluonKin k;
  gluon_kin<C_ACCESS, false, XA || XB || XC>( A, B, coup3, coup4, k );
  gluon_vertex<W_ACCESS, A_ACCESS, XA, XB, XC>( k, A, xa, B, xb, C, xc, allvertexes );
}

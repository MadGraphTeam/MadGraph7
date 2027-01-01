// Copyright (C) 2026 UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// The polynomials in the loop momentum q of the one-loop numerator, for the
// C++ port of MadLoop's optimized output (dev/notes/nlo_madmatrix_virtual_phase3d.md,
// piece 2). The same code serves every process and every backend: the
// monomial tables are computed at compile time, in MadLoop's order (Eq. C.15
// of hep-ph/1405.0301, madgraph/various/q_polynomial.py), so the coefficients
// of a loop group are those of LOOPCOEFS in the Fortran output, entry for
// entry.
//
// Layouts, all arrays of cxtype_sv (one vector of events per entry):
//   loop wavefunction W[i][l][j]: i the component of the cut particle (LCUT),
//     l the monomial (ncoef( R )), j the component of the loop line (SIZE);
//     the memory order of MadLoop's WL(j,l,i), with the actual sizes in
//     place of MAXLWFSIZE and LOOPMAXCOEFS;
//   vertex coefficients B[k][m][j]: k the component of the incoming loop line
//     (IN), m the monomial of the vertex (ncoef( RB )), j the component of the
//     outgoing loop line (OUT); MadLoop's COEFS(j,m,k);
//   loop polynomial C[l]: the coefficients of one loop group, LOOPCOEFS(l).
//
// A loop wavefunction at the cut is the identity, so the first update of a
// loop is the vertex itself: B[k][m][j] has the layout of W[i][m][j] with
// i = k, and the generated numerator lets the vertex write into W directly.

#ifndef MADMATRIX_LOOPPOLYNOMIAL_H
#define MADMATRIX_LOOPPOLYNOMIAL_H 1

#include "MadMatrixConfig.h"

#ifdef MADMATRIX_HAS_VECTORS_H // the simd backend (see its MadMatrixConfig.h)
#include "MadMatrixVectors.h"
#else
#include "MadMatrixCxtypes.h"
#endif

// The loop routines, their updaters and the functions of a kernel are compiled once and called: a
// kernel has thousands of calls, whose inlined copies multiply its compile time and its code size
// (dev/notes/nlo_madmatrix_virtual_phase3d.md, "The size of the kernel")
#ifndef MADMATRIX_LOOP_NOINLINE
#if defined( __CUDACC__ ) || defined( __HIPCC__ )
#define MADMATRIX_LOOP_NOINLINE
#else
#define MADMATRIX_LOOP_NOINLINE __attribute__( ( noinline ) )
#endif
#endif

namespace madmatrix
{
  namespace loop
  {
    //--------------------------------------------------------------------------
    // Monomial tables

    // The number of coefficients of a polynomial of rank r in q, all ranks from
    // 0 to r included (q_polynomial.get_number_of_coefs_for_rank); 0 for r < 0
    __host__ __device__ constexpr int
    ncoef( const int r )
    {
      int n = 0;
      for( int ri = 0; ri <= r; ri++ ) n += ( 3 + ri ) * ( 2 + ri ) * ( 1 + ri ) / 6;
      return n;
    }

    __host__ __device__ constexpr int
    binomial( const int n, const int k )
    {
      if( k < 0 || k > n ) return 0;
      int result = 1;
      for( int i = 1; i <= k; i++ ) result = result * ( n - k + i ) / i;
      return result;
    }

    // The position of the monomial q_{idx[0]} ... q_{idx[r-1]}, with idx sorted
    // in increasing order (Polynomial.get_coef_position)
    __host__ __device__ constexpr int
    monomial_position( const int* idx, const int r )
    {
      if( r == 0 ) return 0;
      int position = ncoef( r - 1 );
      for( int i = 0; i < r; i++ )
        if( idx[i] > 0 ) position += binomial( idx[i] + i, i + 1 );
      return position;
    }

    // The rank and the sorted indices of every monomial up to rank R
    template<int R>
    struct Monomials
    {
      static constexpr int N = ncoef( R );
      int rank[N];
      int index[N][R > 0 ? R : 1];
    };

    template<int R>
    constexpr Monomials<R>
    make_monomials()
    {
      Monomials<R> table{};
      int idx[R > 0 ? R : 1] = {};
      for( int r = 0; r <= R; r++ )
      {
        // every non-decreasing sequence of r indices in [0,3]
        for( int i = 0; i < r; i++ ) idx[i] = 0;
        while( true )
        {
          const int position = monomial_position( idx, r );
          table.rank[position] = r;
          for( int i = 0; i < r; i++ ) table.index[position][i] = idx[i];
          int i = r - 1;
          while( i >= 0 && idx[i] == 3 ) i--;
          if( i < 0 ) break;
          idx[i]++;
          for( int j = i + 1; j < r; j++ ) idx[j] = idx[i];
        }
      }
      return table;
    }

    template<int R>
    inline constexpr Monomials<R> monomials = make_monomials<R>();

    // pos[l][m]: the position of the product of monomial l (rank up to RA) and
    // monomial m (rank up to RB), MadLoop's COMB_COEF_POS(l,m)
    template<int RA, int RB>
    struct Product
    {
      int pos[ncoef( RA )][ncoef( RB )];
    };

    template<int RA, int RB>
    constexpr Product<RA, RB>
    make_product()
    {
      constexpr int R = RA + RB;
      Product<RA, RB> table{};
      const Monomials<R> mono = make_monomials<R>();
      for( int l = 0; l < ncoef( RA ); l++ )
        for( int m = 0; m < ncoef( RB ); m++ )
        {
          int idx[R > 0 ? R : 1] = {};
          int r = 0;
          for( int i = 0; i < mono.rank[l]; i++ ) idx[r++] = mono.index[l][i];
          for( int i = 0; i < mono.rank[m]; i++ ) idx[r++] = mono.index[m][i];
          for( int i = 1; i < r; i++ ) // insertion sort
            for( int j = i; j > 0 && idx[j - 1] > idx[j]; j-- )
            {
              const int swap = idx[j];
              idx[j] = idx[j - 1];
              idx[j - 1] = swap;
            }
          table.pos[l][m] = monomial_position( idx, r );
        }
      return table;
    }

    template<int RA, int RB>
    inline constexpr Product<RA, RB> product = make_product<RA, RB>();

    //--------------------------------------------------------------------------
    // N complex numbers that are not initialised: the loop wavefunctions, vertex coefficients and
    // traces of a kernel, which the routines write in full (an array of cxtype_sv would be zeroed)
    template<int N>
    class Scratch
    {
    public:
      __host__ __device__ Scratch() {}
      __host__ __device__ operator cxtype_sv*() { return m_values; }
    private:
      union
      {
        cxtype_sv m_values[N];
      };
    };

    // i z
    __host__ __device__ inline cxtype_sv
    times_i( const cxtype_sv& z )
    {
      return cxmake( -cximag( z ), cxreal( z ) );
    }

    //--------------------------------------------------------------------------
    // Updates of a loop wavefunction (UPDATE_WL_<RA>_<RB> of MadLoop)

    // W[i][pos(l,m)][j] = sum_k A[i][l][k] * B[k][m][j], without assumptions on
    // the zeros of B. The generated numerators call the updater of each vertex
    // routine instead, which leaves out the zeros of its coefficients; this one
    // is the reference those are checked against.
    template<int RA, int RB, int LCUT, int IN, int OUT>
    __host__ __device__ inline void
    update_wl( const cxtype_sv* __restrict__ A, const cxtype_sv* __restrict__ B, cxtype_sv* __restrict__ W )
    {
      constexpr int NA = ncoef( RA ), NB = ncoef( RB ), NW = ncoef( RA + RB );
      constexpr const Product<RA, RB>& pos = product<RA, RB>;
      for( int n = 0; n < LCUT * NW * OUT; n++ ) W[n] = cxzero_sv();
      for( int i = 0; i < LCUT; i++ )
        for( int l = 0; l < NA; l++ )
          for( int k = 0; k < IN; k++ )
          {
            const cxtype_sv a = A[( i * NA + l ) * IN + k];
            for( int m = 0; m < NB; m++ )
            {
              cxtype_sv* w = W + ( i * NW + pos.pos[l][m] ) * OUT;
              const cxtype_sv* b = B + ( k * NB + m ) * OUT;
              for( int j = 0; j < OUT; j++ ) w[j] += a * b[j];
            }
          }
    }

    // The last update of a loop and its trace in one step: the polynomial
    // T[pos(l,m)] = sum_i sum_k A[i][l][k] * B[k][m][i], what MERGE_WL reads
    // of the diagonal of the last loop wavefunction (DP_TERMINAL_WL). The loop
    // closes on the cut particle, so the outgoing line has LCUT components.
    template<int RA, int RB, int LCUT, int IN>
    __host__ __device__ inline void
    terminal_wl( const cxtype_sv* __restrict__ A, const cxtype_sv* __restrict__ B, cxtype_sv* __restrict__ T )
    {
      constexpr int NA = ncoef( RA ), NB = ncoef( RB ), NT = ncoef( RA + RB );
      constexpr const Product<RA, RB>& pos = product<RA, RB>;
      for( int n = 0; n < NT; n++ ) T[n] = cxzero_sv();
      for( int i = 0; i < LCUT; i++ )
        for( int l = 0; l < NA; l++ )
          for( int k = 0; k < IN; k++ )
          {
            const cxtype_sv a = A[( i * NA + l ) * IN + k];
            for( int m = 0; m < NB; m++ ) T[pos.pos[l][m]] += a * B[( k * NB + m ) * LCUT + i];
          }
    }

    // The trace of a complete loop wavefunction W[i][l][j] (LCUT = SIZE), for a
    // wavefunction that is also the parent of others
    template<int R, int LCUT>
    __host__ __device__ inline void
    trace_wl( const cxtype_sv* __restrict__ W, cxtype_sv* __restrict__ T )
    {
      constexpr int N = ncoef( R );
      for( int l = 0; l < N; l++ ) T[l] = cxzero_sv();
      for( int i = 0; i < LCUT; i++ )
        for( int l = 0; l < N; l++ ) T[l] += W[( i * N + l ) * LCUT + i];
    }

    //--------------------------------------------------------------------------
    // Operations on loop polynomials

    // C[l] += factor * T[l] for the N coefficients of T (MERGE_WL, once the
    // trace is taken, and ADD_COEFS with factor one)
    template<int N>
    __host__ __device__ inline void
    add_coefs( cxtype_sv* __restrict__ C, const cxtype_sv* __restrict__ T, const cxtype_sv& factor )
    {
      for( int l = 0; l < N; l++ ) C[l] += factor * T[l];
    }

    template<int N>
    __host__ __device__ inline void
    add_coefs( cxtype_sv* __restrict__ C, const cxtype_sv* __restrict__ T )
    {
      for( int l = 0; l < N; l++ ) C[l] += T[l];
    }

    // The polynomial of rank R at q (EVAL_POLY)
    template<int R>
    __host__ __device__ inline cxtype_sv
    eval_poly( const cxtype_sv* C, const cxtype_sv q[4] )
    {
      constexpr const Monomials<R>& mono = monomials<R>;
      cxtype_sv out = C[0];
      for( int l = 1; l < ncoef( R ); l++ )
      {
        cxtype_sv term = C[l];
        for( int i = 0; i < mono.rank[l]; i++ ) term = term * q[mono.index[l][i]];
        out += term;
      }
      return out;
    }

    // q -> -q: the sign of the odd ranks flips (INVERT_MOMENTA_IN_POLYNOMIAL)
    template<int R>
    __host__ __device__ inline void
    invert_momenta( cxtype_sv* C )
    {
      constexpr const Monomials<R>& mono = monomials<R>;
      for( int l = 0; l < ncoef( R ); l++ )
        if( mono.rank[l] % 2 == 1 ) C[l] = -C[l];
    }

  } // end namespace loop
} // end namespace madmatrix

#endif // MADMATRIX_LOOPPOLYNOMIAL_H

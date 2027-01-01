// Copyright (C) 2026 UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// The flavour of each event in the loop numerator of a grouped virtual (the
// C++ port of MadLoop's optimized output, dev/notes/nlo_madmatrix_virtual_phase3d.md,
// step 3). The events of a page share one helicity, as MadLoop computes one
// helicity at a time, but each has its own flavour row:
//   - flv_sv holds one flavour index, or one row, per event: a vector of
//     neppV lanes on the SIMD backend, an int on the scalar backend and the
//     GPU, which have one event per page or thread;
//   - the generated numerator reads the flavour of a Born wavefunction with
//     flv_of, the flavour tables of a flavour coupling with flv_lookup, and
//     builds the coupling of each lane with flv_coupling;
//   - a row mask (the rows on which MadLoop runs a call or a loop) gives the
//     lanes it keeps (rows_keep), once per kernel call. A guarded call runs
//     when it keeps a lane, and its amplitudes and its contributions to the
//     coefficients are zeroed on the other lanes (flv_select): MadLoop leaves
//     them at zero on those rows. The wavefunctions it computes on the other
//     lanes are read by guarded calls only, whose results are zeroed there.
// Include after HelAmps_<model>.h (ALOHAOBJ, flv_mixed_id, flv_set_lanes).

#ifndef MADMATRIX_LOOPFLAVOUR_H
#define MADMATRIX_LOOPFLAVOUR_H 1

namespace madmatrix
{
  namespace loop
  {
#ifdef MADMATRIX_SIMD
#ifdef __clang__
    typedef long int flv_sv __attribute__( ( ext_vector_type( neppV ) ) );
#else
    typedef long int flv_sv __attribute__( ( vector_size( neppV * sizeof( long int ) ) ) );
#endif
    // a comparison of two flv_sv is a mask of the lanes (bool_sv)
    static_assert( sizeof( bool_sv ) == sizeof( flv_sv ), "the loop numerator runs in double or double-double" );
#else
    typedef int flv_sv;
#endif

    // the same flavour (or -1) in every lane
    __host__ __device__ inline flv_sv
    flv_splat( const int k )
    {
      return flv_sv{} + k;
    }

    // the rows of the lanes, rows[lane]
    __host__ __device__ inline flv_sv
    flv_load( const int* rows )
    {
#ifdef MADMATRIX_SIMD
      flv_sv r;
      for( int l = 0; l < neppV; l++ ) r[l] = rows[l];
      return r;
#else
      return rows[0];
#endif
    }

    // the flavour of each lane of a wavefunction (-1: none)
    __host__ __device__ inline flv_sv
    flv_of( const ALOHAOBJ& o )
    {
#ifdef MADMATRIX_SIMD
      flv_sv f = flv_splat( o.flv_index );
      if( o.flv_index == flv_mixed_id )
        for( int l = 0; l < neppV; l++ ) f[l] = o.flv_lane[l];
      return f;
#else
      return o.flv_index;
#endif
    }

    // the flavour of each lane of an external wavefunction: flavors[lane * nexternal + leg]
    __host__ __device__ inline void
    flv_external( [[maybe_unused]] ALOHAOBJ& w, [[maybe_unused]] const int* flavors, [[maybe_unused]] const int leg,
                  [[maybe_unused]] const int nexternal )
    {
#ifdef MADMATRIX_SIMD
      int lanes[neppV];
      for( int l = 0; l < neppV; l++ ) lanes[l] = flavors[l * nexternal + leg];
      flv_set_lanes( w, lanes );
#endif
    }

    // the entry of the table t of N flavours for the flavour k of each lane, -1 for none
    template<int N>
    __host__ __device__ inline flv_sv
    flv_lookup( const int ( &t )[N], const flv_sv& k )
    {
#ifdef MADMATRIX_SIMD
      flv_sv r;
      for( int l = 0; l < neppV; l++ ) r[l] = k[l] < 0 || k[l] >= N ? -1 : t[k[l]];
      return r;
#else
      return k < 0 || k >= N ? -1 : t[k];
#endif
    }

    // The coupling COUP[c[k1]] of the flavours k1, k2 of the first and second
    // fermion of a vertex, lane by lane: 0 unless k2 is the partner p[k1] of k1
    template<int N>
    __host__ __device__ inline cxtype_sv
    flv_coupling( const cxtype_sv* COUP, const int ( &p )[N], const int ( &c )[N], const flv_sv& k1, const flv_sv& k2 )
    {
#ifdef MADMATRIX_SIMD
      fptype_sv re{}, im{};
      for( int l = 0; l < neppV; l++ )
      {
        const int f1 = k1[l], f2 = k2[l];
        if( f1 < 0 || f1 >= N || f2 < 0 || p[f1] != f2 || c[f1] < 0 ) continue;
        re[l] = COUP[c[f1]].real()[l];
        im[l] = COUP[c[f1]].imag()[l];
      }
      return cxmake( re, im );
#else
      if( k1 < 0 || k1 >= N || k2 < 0 || p[k1] != k2 || c[k1] < 0 ) return cxzero_sv();
      return COUP[c[k1]];
#endif
    }

    // The lanes whose row is in the mask: bit r % 64 of mask[r / 64] for row r
    template<int NW>
    __host__ __device__ inline bool_sv
    rows_keep( const flv_sv& rows, const unsigned long long ( &mask )[NW] )
    {
#ifdef MADMATRIX_SIMD
      bool_sv keep{};
      for( int l = 0; l < neppV; l++ ) keep[l] = ( ( mask[rows[l] / 64] >> ( rows[l] % 64 ) ) & 1 ) ? -1 : 0;
      return keep;
#else
      return ( mask[rows / 64] >> ( rows % 64 ) ) & 1;
#endif
    }

    // whether a lane is kept
    __host__ __device__ inline bool
    any_lane( const bool_sv& keep )
    {
#ifdef MADMATRIX_SIMD
      for( int l = 0; l < neppV; l++ )
        if( keep[l] ) return true;
      return false;
#else
      return keep;
#endif
    }

    // c on the lanes of keep, 0 on the others
    __host__ __device__ inline cxtype_sv
    flv_select( const bool_sv& keep, const cxtype_sv& c )
    {
      return cxternary( keep, c, cxzero_sv() );
    }

  } // end namespace loop
} // end namespace madmatrix

#endif // MADMATRIX_LOOPFLAVOUR_H

// Copyright (C) 2010 The ALOHA Development team and Contributors.
// Copyright (C) 2010 The MadGraph7 development team and contributors.
// Created by: J. Alwall (Sep 2010) for the MadGraph7 backend.
//==========================================================================
// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Modified originally by: A. Valassi (Sep 2021) for the MadGraph7 CUDACPP plugin.
// Further modified by: J. Teig, A. Valassi (2021-2024) for the MadGraph7 CUDACPP plugin.
// Integrated with the MadGraph7 project in Feb 2026.
//==========================================================================
// This file has been automatically generated for %(output_name)s by
%(info_lines)s
//==========================================================================

#ifndef HelAmps_%(model_name)s_H
#define HelAmps_%(model_name)s_H 1

#include "MadMatrixConfig.h"
#include "HelRecyclingBuild.h" // MADMATRIX_MIXED_FLAVOR_PAGES

#ifdef MADMATRIX_HAS_VECTORS_H // the simd backend (see its MadMatrixConfig.h)
#include "MadMatrixVectors.h"
#else
#include "MadMatrixCxtypes.h"
#endif
#include "MadMatrixDenom.h"

#include "Parameters.h"

#include <cassert>
//#include <cmath>
//#include <cstdlib>
//#include <iomanip>
//#include <iostream>

namespace madmatrix
{

  // ALOHA-style object for easy flavor consolidation and non-template API

  struct ALOHAOBJ {

      static constexpr int np4 = 4; // dimensions of 4-momenta (E,px,py,pz)
      static constexpr int nw6 = %(nwave)d; // dimensions of each wavefunction (notice, this is +1 in case of FD gauge)
      fptype_momenta_sv * pvec;
      fptype_amp * w;
      int flv_index;
#ifdef MADMATRIX_MIXED_FLAVOR_PAGES
      // The flavour of each lane, read only when flv_index is flv_mixed_id:
      // the lanes of one SIMD page then carry different flavours.
      int flv_lane[neppV];
#endif

      __host__ __device__ ALOHAOBJ() {}
      __host__ __device__ ALOHAOBJ(fptype_momenta_sv * pvec_sv, cxtype_amp_sv * w_sv, int flv = -1)
          : pvec(pvec_sv), w(reinterpret_cast<fptype_amp*>(w_sv)), flv_index(flv) {}
  };

  // Flavours per lane (MADMATRIX_MIXED_FLAVOR_PAGES; dev/notes/nlo_flavour_grouping_validation.md,
  // Phase 3). A page whose lanes share one flavour keeps it in flv_index and
  // runs the scalar flavour checks of the routines. A page of several
  // flavours sets flv_index to flv_mixed_id and the routines take the branch
  // that reads each lane: a 0/1 mask on the output of a vertex without
  // flavour matrix couplings, a coupling built lane by lane (0 where the pair
  // has no entry) for one with them. The GPU runs one event per thread, the
  // scalar backend one event per page and --hel_recycling pages of one
  // flavour: there flv_mixed is false at compile time.
#ifdef MADMATRIX_MIXED_FLAVOR_PAGES
  constexpr int flv_mixed_id = -2;
  inline int flv_at( const ALOHAOBJ& o, const int l ) { return o.flv_index == flv_mixed_id ? o.flv_lane[l] : o.flv_index; }
  inline bool flv_mixed( const ALOHAOBJ& a, const ALOHAOBJ& b ) { return a.flv_index == flv_mixed_id || b.flv_index == flv_mixed_id; }
  inline void flv_copy( ALOHAOBJ& d, const ALOHAOBJ& s )
  {
    d.flv_index = s.flv_index;
    if( s.flv_index == flv_mixed_id )
      for( int l = 0; l < neppV; l++ ) d.flv_lane[l] = s.flv_lane[l];
  }
  // Set the flavour of each lane, back to one flavour when every lane agrees
  // (an unmerged leg, or a current whose lanes all lost their flavour).
  inline void flv_set_lanes( ALOHAOBJ& o, const int* lanes )
  {
    bool same = true;
    for( int l = 1; l < neppV; l++ ) same = same && lanes[l] == lanes[0];
    if( same )
    {
      o.flv_index = lanes[0];
      return;
    }
    o.flv_index = flv_mixed_id;
    for( int l = 0; l < neppV; l++ ) o.flv_lane[l] = lanes[l];
  }
  // 1 on the lanes where the two fermions have the same (valid) flavour, as the
  // scalar check of a vertex without flavour matrix couplings
  inline fptype_amp_sv flv_diag_keep( const ALOHAOBJ& a, const ALOHAOBJ& b )
  {
    fptype_amp_sv keep{};
    for( int l = 0; l < neppV; l++ )
    {
      const int f1 = flv_at( a, l ), f2 = flv_at( b, l );
      keep[l] = ( f1 == f2 && f1 != -1 ) ? 1 : 0;
    }
    return keep;
  }
  // After each external wavefunction of EvaluateDiagrams.inc: the flavour of
  // each lane, from flv_external, which JampsPreamble.h defines for the page
#define MADMATRIX_FLV_LANES( obj, leg ) flv_external( obj, leg )
#else
#define MADMATRIX_FLV_LANES( obj, leg )
  __host__ __device__ constexpr bool flv_mixed( const ALOHAOBJ&, const ALOHAOBJ& ) { return false; }
  __host__ __device__ inline void flv_copy( ALOHAOBJ& d, const ALOHAOBJ& s ) { d.flv_index = s.flv_index; }
  __host__ __device__ inline fptype_amp_sv flv_diag_keep( const ALOHAOBJ&, const ALOHAOBJ& ) { return fptype_amp_sv{}; } // never called
#endif

  // Sum two currents standing for the same off shell line: the four gluon
  // current and the pair of three gluon vertices it factorises into carry the
  // same colour factor, so the amplitude reading the sum gets both
  // contributions from a single call. See
  // HelasMatrixElement.get_quartic_current_sums. The two share their momentum,
  // so only the wavefunction is added and the rest is taken from the first.
  template<class W_ACCESS>
  __device__ inline void
  SUMW_1( const ALOHAOBJ& V2, const ALOHAOBJ& V3, ALOHAOBJ& V1 )
  {
    const cxtype_sv* wV2 = W_ACCESS::kernelAccessConst( V2.w );
    const cxtype_sv* wV3 = W_ACCESS::kernelAccessConst( V3.w );
    cxtype_sv* wV1 = W_ACCESS::kernelAccess( V1.w );
    for( int i = 0; i < ALOHAOBJ::np4; i++ ) V1.pvec[i] = V2.pvec[i];
    for( int i = 0; i < ALOHAOBJ::nw6; i++ ) wV1[i] = wV2[i] + wV3[i];
    flv_copy( V1, V2 );
    return;
  }

  // As SUMW_1, for the contributions which enter with a minus sign.
  template<class W_ACCESS>
  __device__ inline void
  SUBW_1( const ALOHAOBJ& V2, const ALOHAOBJ& V3, ALOHAOBJ& V1 )
  {
    const cxtype_sv* wV2 = W_ACCESS::kernelAccessConst( V2.w );
    const cxtype_sv* wV3 = W_ACCESS::kernelAccessConst( V3.w );
    cxtype_sv* wV1 = W_ACCESS::kernelAccess( V1.w );
    for( int i = 0; i < ALOHAOBJ::np4; i++ ) V1.pvec[i] = V2.pvec[i];
    for( int i = 0; i < ALOHAOBJ::nw6; i++ ) wV1[i] = wV2[i] - wV3[i];
    flv_copy( V1, V2 );
    return;
  }

  struct FLV_COUPLING_VIEW {

      const int* const partner1;
      const int* const partner2;
      const fptype* const value;

      __host__ __device__
      FLV_COUPLING_VIEW(const int* p1, const int* p2, const fptype* v)
      : partner1(p1), partner2(p2), value(v) {}
  };

#ifdef MADMATRIX_MIXED_FLAVOR_PAGES
  // The coupling of each lane of a mixed page for the pair (a, b) of fermion
  // flavours, read at the slot of a's flavour; 0 where the table has no entry
  // for the pair. The amplitude is linear in it, so a zero needs no mask.
  template<class C_ACCESS>
  inline cxtype_sv flv_lane_coupling( const FLV_COUPLING_VIEW& M, const ALOHAOBJ& a, const ALOHAOBJ& b )
  {
    fptype_sv re{}, im{};
    for( int l = 0; l < neppV; l++ )
    {
      const int f1 = flv_at( a, l ), f2 = flv_at( b, l );
      if( f1 == -1 || f2 == -1 || M.partner1[f1] != f2 ) continue;
      const cxtype_sv c = C_ACCESS::kernelAccessConst( M.value + C_ACCESS::flv_stride * f1 );
      re[l] = c.real()[l];
      im[l] = c.imag()[l];
    }
    return cxmake( re, im );
  }
  // A fermion current through flavour matrix couplings on a mixed page, lane
  // by lane as the scalar code of the routine: the outgoing flavour is the
  // partner of the incoming one in the first coupling that has one (partner1
  // when the incoming fermion is F1, partner2 when it is F2), the couplings
  // are read at the slot of F1's flavour, and, with check, a coupling whose
  // table does not pair the two flavours is 0. Returns the 0/1 mask of the
  // lanes that keep a flavour.
  template<class C_ACCESS, int NCOUP>
  inline fptype_amp_sv flv_lane_current( const FLV_COUPLING_VIEW* const ( &M )[NCOUP], cxtype_sv* const ( &COUP )[NCOUP],
                                         const bool check, const ALOHAOBJ& Fin, const bool from1, ALOHAOBJ& Fout )
  {
    fptype_amp_sv keep{};
    fptype_sv re[NCOUP]{}, im[NCOUP]{};
    int out[neppV];
    for( int l = 0; l < neppV; l++ )
    {
      const int fin = flv_at( Fin, l );
      int other = -1;
      for( int k = 0; fin != -1 && other == -1 && k < NCOUP; k++ )
        other = from1 ? M[k]->partner1[fin] : M[k]->partner2[fin];
      out[l] = other;
      if( other == -1 ) continue;
      keep[l] = 1;
      const int f1 = from1 ? fin : other, f2 = from1 ? other : fin;
      for( int k = 0; k < NCOUP; k++ )
      {
        if( check && M[k]->partner1[f1] != f2 ) continue;
        const cxtype_sv c = C_ACCESS::kernelAccessConst( M[k]->value + C_ACCESS::flv_stride * f1 );
        re[k][l] = c.real()[l];
        im[k][l] = c.imag()[l];
      }
    }
    for( int k = 0; k < NCOUP; k++ ) *COUP[k] = cxmake( re[k], im[k] );
    flv_set_lanes( Fout, out );
    return keep;
  }
#else // never called
  template<class C_ACCESS>
  __host__ __device__ inline cxtype_sv flv_lane_coupling( const FLV_COUPLING_VIEW&, const ALOHAOBJ&, const ALOHAOBJ& ) { return cxzero_sv(); }
  template<class C_ACCESS, int NCOUP>
  __host__ __device__ inline fptype_amp_sv flv_lane_current( const FLV_COUPLING_VIEW* const ( & )[NCOUP], cxtype_sv* const ( & )[NCOUP],
                                                             const bool, const ALOHAOBJ&, const bool, ALOHAOBJ& ) { return fptype_amp_sv{}; }
#endif

  // FSTRIDE is the number of fptype's used to store one flavor slot of the value buffer:
  //  - independent (fixed) flavored couplings: FSTRIDE = nx2 = 2 (a single scalar complex, broadcast across the SIMD vector)
  //  - dependent (event-by-event, running-alphas) flavored couplings: FSTRIDE = nx2*neppC (an AOSOA SIMD record)
  // It must match C_ACCESS::flv_stride of the access type the consuming vertex routine is instantiated with.
  template<int SIZE, int STRIDE, int FSTRIDE = 2>
  class FLV_COUPLING_ARRAY {

      static_assert(SIZE >= 0, "flvCOUPs SIZE must be non-negative");
      static_assert(STRIDE > 0, "flvCOUPs STRIDE must be positive");
      static_assert(FSTRIDE > 0, "flvCOUPs FSTRIDE must be positive");
      const int* const partner1;
      const int* const partner2;
      const fptype* const value;

    public:
      __host__ __device__
      FLV_COUPLING_ARRAY(const int* p1, const int* p2, const fptype* v)
      : partner1(p1), partner2(p2), value(v) {}

      __host__ __device__
      FLV_COUPLING_VIEW operator[](const int i) const {
        return FLV_COUPLING_VIEW{
          partner1 + i*STRIDE,
          partner2 + i*STRIDE,
          value + i*FSTRIDE*STRIDE
        };
      }
  };

  // Amplitude routines run out of line in big f/v subprocesses (MADMATRIX_AMPS_BYVAL = amplitude
  // count, see madmatrix.mk): inlined at every diagram they overflow the instruction cache.
  // On the 99 KB shared-memory parts (sm_86/89/120/121) fewer wavefunctions fit in shared
  // memory and the calls cost more than they save up to 300 amplitudes (L40S 0.88-1.03x).
#if defined MADMATRIX_AMPS_BYVAL && defined __CUDACC__
#if !( defined __CUDA_ARCH__ && ( __CUDA_ARCH__ == 860 || __CUDA_ARCH__ == 890 || __CUDA_ARCH__ == 1200 || __CUDA_ARCH__ == 1210 ) && MADMATRIX_AMPS_BYVAL <= 300 )
#define MADMATRIX_AMPS_OUT_OF_LINE 1
#endif
#endif

#ifdef MADMATRIX_AMPS_OUT_OF_LINE
  // Wavefunctions, couplings and amplitude cross the call by value, so the call ABI keeps
  // them in registers: an ALOHAOBJ argument would put them in local memory.
  struct ALOHAVAL_W { cxtype_amp_sv w[ALOHAOBJ::nw6]; };
  struct ALOHAVAL_P { fptype_amp_sv p[ALOHAOBJ::np4]; };

  struct ALOHAVAL_COUPLING
  {
    static __device__ inline cxtype_sv kernelAccessConst( const fptype* buffer ) { return cxmake( buffer[0], buffer[1] ); }
  };

  template<class W_ACCESS>
  __device__ __forceinline__ ALOHAVAL_W
  alohaval_w( const ALOHAOBJ& o )
  {
    const cxtype_amp_sv* w = W_ACCESS::kernelAccessConst( o.w );
    ALOHAVAL_W v;
    for( int i = 0; i < ALOHAOBJ::nw6; i++ ) v.w[i] = w[i];
    return v;
  }

  // Exact: amplitude routines only read fpamp_of_mom( pvec ).
  __device__ __forceinline__ ALOHAVAL_P
  alohaval_p( const ALOHAOBJ& o )
  {
    ALOHAVAL_P v;
    for( int i = 0; i < ALOHAOBJ::np4; i++ ) v.p[i] = fpamp_of_mom( o.pvec[i] );
    return v;
  }
#endif
%(function_declarations)s

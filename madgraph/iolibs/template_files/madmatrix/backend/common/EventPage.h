// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Dec 2026.
//
// The events of one call of calculate_jamps, and the value of each of them in what
// it returns: for the code that does its own algebra on the colour amplitudes, in
// double precision (NloBorn.cc, EWSudakov.cc). CPU backends only.

#ifndef MADMATRIX_EVENTPAGE_H
#define MADMATRIX_EVENTPAGE_H 1

#include "MadMatrixConfig.h"

#ifdef MADMATRIX_HAS_VECTORS_H // the simd backend (see its MadMatrixConfig.h)
#include "MadMatrixVectors.h"
#else
#include "MadMatrixCxtypes.h"
#endif
#include "MemoryAccessMomenta.h"

#include <type_traits>

namespace madmatrix
{
  namespace EventPage
  {
    // One SIMD page of events, or two of them in mixed precision
#if defined MADMATRIX_SIMD and defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
    constexpr int nParity = 2;
#else
    constexpr int nParity = 1;
#endif
    constexpr int npage = nParity * neppV;
    static_assert( npage % MemoryAccessMomentaBase::neppM == 0, "an event page must hold whole momenta pages" );

    // One SIMD lane of a component of an amplitude (the component itself without SIMD)
    template<typename V>
    inline double lane( const V& v, const int i )
    {
      if constexpr( std::is_arithmetic_v<V> )
      {
        (void)i;
        return v;
      }
      else
        return v[i];
    }

#ifdef MADMATRIX_DUAL
    // DUAL=1: the value, and the derivative
    template<typename T>
    inline double lane( const Dual<T>& v, const int i )
    {
      return lane( v.val(), i );
    }
    template<typename T>
    inline double tangent( const Dual<T>& v, const int i )
    {
      return lane( v.tan(), i );
    }
#endif
  }
}

#endif // MADMATRIX_EVENTPAGE_H

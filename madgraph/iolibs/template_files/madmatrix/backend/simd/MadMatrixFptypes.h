// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Created originally by: A. Valassi (Jan 2022) for the MadGraph7 CUDACPP plugin.
// Further modified by: J. Teig, A. Valassi (2022-2024).
// Integrated with the MadGraph7 project in Feb 2026.

#ifndef MADMATRIXFPTYPES_H
#define MADMATRIXFPTYPES_H 1

#include "MadMatrixConfig.h"

#include <algorithm>
#include <cmath>
#include <type_traits>

namespace madmatrix
{
  //==========================================================================


  //==========================================================================


  //------------------------------
  // Floating point types - C++
  //------------------------------

  template<typename FP>
  inline const FP&
  fpmax( const FP& a, const FP& b )
  {
    return std::max( a, b );
  }

  template<typename FP>
  inline const FP&
  fpmin( const FP& a, const FP& b )
  {
    return std::min( a, b );
  }

  // Non-template overloads
  inline const fptype_amp&
  fpmax( const fptype_amp& a, const fptype_amp& b ) { return std::max( a, b ); }

  inline const fptype_amp&
  fpmin( const fptype_amp& a, const fptype_amp& b ) { return std::min( a, b ); }

  template<typename FP>
  inline FP
  fpsqrt( FP f )
  {
    return std::sqrt( f );
  }

  template<typename FP>
  inline bool
  fpsignbit( FP f ) { return std::signbit( f ); }

  // A constant of a Lorentz structure or of a colour sum that a double does not
  // hold, such as 93/17: hi, the double nearest to it, and lo, the double nearest
  // to the remainder. The generators write both (madmatrix/model_handling.py,
  // madmatrix/loop_numerator.py), so that the constant is exact in every precision
  // with no arithmetic at run time: FPTYPE=dd takes hi + lo, the other types hi
  inline __host__ __device__ fptype_amp
  fpconstant( const double hi, [[maybe_unused]] const double lo )
  {
#ifdef MADMATRIX_DOUBLEDOUBLE
    return fptype_amp( hi, lo );
#else
    return fptype_amp( hi );
#endif
  }

  //==========================================================================

} // end namespace madmatrix

#endif // MADMATRIXFPTYPES_H

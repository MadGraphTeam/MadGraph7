// Copyright (C) 2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// exp( a ) v, with which the parameters that running.py evolves go from the scale of their
// param card block to the extra scale of an event: those of the tree matrix elements
// (RunningEvolution.h) and those of the C++ virtual (LoopModelValues.cc).

#ifndef MATRIXEXPONENTIAL_H
#define MATRIXEXPONENTIAL_H 1

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

namespace madmatrix
{
  // exp( a ) v for the n x n matrix a (row major), in place: the Taylor series of
  // exp( a/s ) applied s times, s = ceil( |a| ) in the maximum row sum norm, which
  // bounds every step by 1. The series of a step stops at the first term below
  // 2^-53 of the sum in the maximum norm: the terms after it are smaller still.
  // Returns false, changing nothing, if |a| exceeds log( DBL_MAX ), above which
  // exp( a ) v may overflow.
  inline bool
  expmv( const int n, const double* a, double* v )
  {
    double norm = 0;
    for( int i = 0; i < n; ++i )
    {
      double row = 0;
      for( int j = 0; j < n; ++j ) row += std::abs( a[i * n + j] );
      norm = std::max( norm, row );
    }
    if( !( norm <= std::log( std::numeric_limits<double>::max() ) ) ) return false;
    const int steps = std::max( 1, (int)std::ceil( norm ) );
    std::vector<double> term( n ), next( n );
    for( int step = 0; step < steps; ++step )
    {
      std::copy( v, v + n, term.begin() );
      for( int k = 1; k <= 40; ++k )
      {
        double termMax = 0, sumMax = 0;
        for( int i = 0; i < n; ++i )
        {
          double x = 0;
          for( int j = 0; j < n; ++j ) x += a[i * n + j] * term[j];
          next[i] = x / ( steps * k );
        }
        term.swap( next );
        for( int i = 0; i < n; ++i )
        {
          v[i] += term[i];
          termMax = std::max( termMax, std::abs( term[i] ) );
          sumMax = std::max( sumMax, std::abs( v[i] ) );
        }
        if( termMax <= 0x1p-53 * sumMax ) break;
      }
    }
    return true;
  }
}

#endif // MATRIXEXPONENTIAL_H

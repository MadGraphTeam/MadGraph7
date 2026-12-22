// Copyright (C) 2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// The parameters that running.py evolves with the strong coupling, for a process
// whose couplings use them (RunningBlocks.h, generated with the process). Each
// block of them evolves from the scale Q of its param card block, where the strong
// coupling is g0, to the extra scale mu' of the event, where it is g
// (UMAMI_IN_G_STRONG_EXTRA_SCALE), as
//   C(mu') = exp( M1 r1 + M2 r2 ) C(Q),
//   r1 = ( 1/g - 1/g0 ) / beta0,  r2 = log( g0/g ) / beta0,  beta0 = 11 - 2/3 nf,
// with C(Q) the parameter values of the instance (param card, umami_set_parameter).

#ifndef RUNNINGEVOLUTION_H
#define RUNNINGEVOLUTION_H 1

#include "RunningBlocks.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace madmatrix
{
  // The constants of the evolution, which the caller sets with umami_set_parameter,
  // from its own alpha_s: "umami:running_flavours", the number of flavours nf of
  // beta0, and "umami:running_g0:<block>", g0 at the scale of the param card block
  // <block> (in lower case) for each RunningBlocks::scaleBlocks. None has a default.
  struct RunningConstants
  {
    // [0] nf, [1 + k] g0 at the scale of scaleBlocks[k]
    double value[1 + RunningBlocks::nscale] = {};
    bool given[1 + RunningBlocks::nscale] = {};

    // The index in value of a parameter name, -1 if it is not one of the constants
    static int index( const std::string& name )
    {
      if( name == "umami:running_flavours" ) return 0;
      for( int k = 0; k < RunningBlocks::nscale; ++k )
        if( name == std::string( "umami:running_g0:" ) + RunningBlocks::scaleBlocks[k] ) return 1 + k;
      return -1;
    }

    // Sets value[i]: false, setting nothing, if it is not a number of flavours
    // (an integer of [0,6]) for i = 0, or a positive g0 for the others
    bool set( int i, double x )
    {
      if( i == 0 ? !( x >= 0 && x <= 6 && x == std::floor( x ) ) : !( x > 0 ) ) return false;
      value[i] = x;
      given[i] = true;
      return true;
    }

    bool ready() const
    {
      return std::all_of( given, given + 1 + RunningBlocks::nscale, []( bool g ) { return g; } );
    }
  };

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

  // The parameters at the extra scale of the lanes of a call, as G2COUP takes them:
  // running[ipagV][nrunning][neppV]. Lane l is event source[l] of g, and the lanes
  // with the same g share one evolution. Only the parameters of RunningBlocks are
  // set: those of the other blocks of the model are not used by the process. Returns
  // false if a g is not positive, or so far from g0 that the evolution may overflow.
  inline bool
  evolveRunning( const RunningConstants& constants,
                 const Parameters& parameters,
                 const double* g,
                 const std::size_t* source,
                 const std::size_t nlane,
                 fptype* running )
  {
    using namespace RunningBlocks;
    using Parameters_dependentCouplings::nrunning;
    for( std::size_t lane = 0; lane < nlane; ++lane )
      if( !( g[source[lane]] > 0 ) ) return false;
    std::vector<double> m1( nentry ), m2( nentry );
    setMatrices( parameters, m1.data(), m2.data() );
    const double beta0 = 11. - 2. / 3. * constants.value[0];
    std::unordered_map<double, std::vector<double>> evolved;
    std::vector<double> a;
    for( std::size_t lane = 0; lane < nlane; ++lane )
    {
      const double gl = g[source[lane]];
      std::vector<double>& c = evolved[gl];
      if( c.empty() )
      {
        c.resize( nparam );
        for( int i = 0; i < nparam; ++i ) c[i] = parameters.*cardValue[i];
        for( int b = 0, first = 0, entry = 0; b < nblock; first += blockSize[b], entry += blockSize[b] * blockSize[b], ++b )
        {
          const double g0 = constants.value[1 + blockScale[b]];
          const double r1 = ( 1. / gl - 1. / g0 ) / beta0;
          const double r2 = std::log( g0 / gl ) / beta0;
          a.resize( blockSize[b] * blockSize[b] );
          for( int k = 0; k < blockSize[b] * blockSize[b]; ++k ) a[k] = m1[entry + k] * r1 + m2[entry + k] * r2;
          if( !expmv( blockSize[b], a.data(), c.data() + first ) ) return false;
        }
      }
      const std::size_t ipagV = lane / neppV, ieppV = lane % neppV;
      for( int i = 0; i < nparam; ++i ) running[( ipagV * nrunning + irunning[i] ) * neppV + ieppV] = c[i];
    }
    return true;
  }
}

#endif // RUNNINGEVOLUTION_H

// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Dec 2026.
//
// The momenta of a partner amplitude of the EW Sudakov approximation
// (EWSudakov.h): those of the Born with one or two legs on another mass shell. The
// same maps as reshuffle_momenta of MadFKS (momentum_reshuffling.f):
//  - two final legs: at fixed momentum of the pair, in its rest frame;
//  - one final leg: at fixed three-momenta of the final state, the massless
//    incoming momenta along z take the energy;
//  - one initial leg: at fixed total momentum, in the rest frame of the changed leg;
// two legs that are not both final one after the other, the second one first. For
// 2 > n processes in a frame where the beams are along z, the first one towards +z.

#ifndef MADMATRIX_EWSUDAKOVRESHUFFLING_H
#define MADMATRIX_EWSUDAKOVRESHUFFLING_H 1

#include <algorithm>
#include <cmath>

namespace madmatrix
{
  namespace EWSudakovReshuffling
  {
    // How a set of external legs moves: legs counted from 0, masses before and after
    struct MassChange
    {
      int nlegs = 0;
      int legs[2] = {};
      double from[2] = {};
      double to[2] = {};
      bool none() const
      {
        for( int i = 0; i < nlegs; i++ )
          if( from[i] != to[i] ) return false;
        return true;
      }
    };

    inline double dot3( const double* a, const double* b ) { return a[1] * b[1] + a[2] * b[2] + a[3] * b[3]; }
    inline double dot4( const double* a, const double* b ) { return a[0] * b[0] - dot3( a, b ); }

    // p boosted from the rest frame of q to the frame of q (sign 1, boostx of
    // HELAS), or the other way round (sign -1)
    inline void boost( const double* p, const double* q, const double sign, double* out )
    {
      const double q2 = dot3( q, q );
      if( q2 == 0. )
      {
        for( int mu = 0; mu < 4; mu++ ) out[mu] = p[mu];
        return;
      }
      const double pq = sign * dot3( p, q );
      const double m = std::sqrt( std::max( q[0] * q[0] - q2, 0. ) );
      const double factor = ( ( q[0] - m ) * pq / q2 + p[0] ) / m;
      const double energy = ( p[0] * q[0] + pq ) / m;
      for( int i = 1; i < 4; i++ ) out[i] = p[i] + sign * q[i] * factor;
      out[0] = energy;
    }

    // Two final legs a and b
    inline bool final_pair( double ( *p )[4], const MassChange& change )
    {
      const int a = change.legs[0], b = change.legs[1];
      double total[4];
      for( int mu = 0; mu < 4; mu++ ) total[mu] = p[a][mu] + p[b][mu];
      const double s = dot4( total, total );
      const double m2a = change.to[0] * change.to[0], m2b = change.to[1] * change.to[1];
      if( std::sqrt( s ) < change.to[0] + change.to[1] ) return false;
      const double q2 = ( s * s + m2a * m2a + m2b * m2b - 2. * ( s * m2a + s * m2b + m2a * m2b ) ) / ( 4. * s );
      double rest[2][4];
      for( int i = 0; i < 2; i++ ) boost( p[change.legs[i]], total, -1., rest[i] );
      const double ratio = std::sqrt( q2 / dot3( rest[0], rest[0] ) );
      for( int i = 0; i < 2; i++ )
      {
        double q[4] = { std::sqrt( ( i == 0 ? m2a : m2b ) + q2 ), rest[i][1] * ratio, rest[i][2] * ratio, rest[i][3] * ratio };
        boost( q, total, 1., p[change.legs[i]] );
      }
      return true;
    }

    // One final leg
    inline bool final_leg( double ( *p )[4], const int npar, const int leg, const double to )
    {
      p[leg][0] = std::sqrt( to * to + dot3( p[leg], p[leg] ) );
      double energy = 0., pz = 0.;
      for( int k = 2; k < npar; k++ )
      {
        energy += p[k][0];
        pz += p[k][3];
      }
      for( int i = 0; i < 2; i++ )
      {
        const double e = 0.5 * ( i == 0 ? energy + pz : energy - pz );
        const double direction = p[i][3];
        p[i][0] = e;
        p[i][1] = 0.;
        p[i][2] = 0.;
        p[i][3] = std::copysign( e, direction );
      }
      return true;
    }

    // One initial leg
    inline bool initial_leg( double ( *p )[4], const int leg, const double to )
    {
      double total[4];
      for( int mu = 0; mu < 4; mu++ ) total[mu] = p[0][mu] + p[1][mu];
      const double s = dot4( total, total );
      const int other = 1 - leg;
      const double m2 = dot4( p[other], p[other] );
      const double e = ( s - m2 - to * to ) / ( 2. * to );
      if( e < 0. || e * e - m2 < 0. ) return false;
      double rest[2][4] = {};
      rest[leg][0] = to;
      rest[other][0] = e;
      rest[other][3] = std::copysign( std::sqrt( e * e - m2 ), p[other][3] );
      double sum[4];
      for( int mu = 0; mu < 4; mu++ ) sum[mu] = rest[0][mu] + rest[1][mu];
      for( int i = 0; i < 2; i++ ) boost( rest[i], sum, -1., p[i] );
      return true;
    }

    // Move p[npar][4] in place; false if the new masses do not fit in the energy
    inline bool reshuffle( double ( *p )[4], const int npar, const MassChange& change )
    {
      if( change.nlegs == 2 && change.legs[0] > 1 && change.legs[1] > 1 )
        return change.none() || final_pair( p, change );
      for( int i = change.nlegs - 1; i >= 0; i-- )
      {
        if( change.from[i] == change.to[i] ) continue;
        const bool done = change.legs[i] > 1 ? final_leg( p, npar, change.legs[i], change.to[i] )
                                             : initial_leg( p, change.legs[i], change.to[i] );
        if( !done ) return false;
      }
      return true;
    }
  }
}

#endif // MADMATRIX_EWSUDAKOVRESHUFFLING_H

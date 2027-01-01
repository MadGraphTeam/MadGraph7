// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Dec 2026.
//
// The matrix elements of the EW Sudakov approximation (EWSudakov.h). The colour
// amplitudes of the Born come from the backend's calculate_jamps, those of the
// other amplitudes from their units (EWSudakovUnit.h), one event page at a time
// and one helicity row at a time; the colour algebra is done here in double
// precision. With C the colour matrix between two amplitudes, and m, n the pairs
// of amplitude orders that make the squared order asked for,
//   square of a base:  sum_mn sum_ij C_ij  M_m,j M_n,i^*
//   interference:      sum_mn sum_ij C_ij M'_m,j M_n,i^*   (i: colours of the base)
// All of them are normalised as the matrix element of the Born (its identical-
// particle factor over the spin and colour average): MadFKS compensates the
// identical-particle factor of the Goldstone amplitudes to the same effect.

#include "EWSudakov.h"

#include "EWSudakovData.h"
#include "EWSudakovReshuffling.h"
#include "EventPage.h"
#include "MemoryAccessCouplings.h"
#include "MemoryAccessMomenta.h"
#include "ProcessData.h"
#include "ProcessParameters.h"
#include "ProcessTables.h"
#include "SigmaKin.h"            // calculate_jamps, getHelicities, broken_symmetry_factor
#include "process_fingerprint.h" // UmamiOrders

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <vector>

namespace madmatrix
{
  namespace
  {
    using namespace ProcessData;
    using EventPage::nParity;
    using EventPage::npage;
    using EWSudakovData::nbase;
    static_assert( !ProcessTables::use_crossing, "an NLO Born library is written without crossing" );
    static_assert( npari == 2, "the EW Sudakov approximation is that of a 2 > n process" );
    static_assert( nmaxflavor == 1, "the EW Sudakov amplitudes are written for one flavour of the Born" );
#ifdef MADMATRIX_DUAL
    constexpr int npartner = 0;
#else
    constexpr int npartner = EWSudakovData::npartner;
#endif

    // An amplitude is evaluated for all its helicity rows for this many events; a row
    // that is exactly zero for all of them is skipped from then on, until the
    // parameters change. (As nlearn of umami.cc, for a row filter without threshold:
    // an interference is as large as the square root of the ratio of the rows.)
    constexpr int nlearn = 16;

    // A component of an amplitude for the events of a page
    struct Lanes
    {
      double re[npage];
      double im[npage];
    };

    // A row of the Born and the same helicities in the table of another amplitude
    struct Row
    {
      int born;
      int own;
      bool vanishes; // for every event so far
    };

    // An amplitude and the rows of the Born that take it
    struct Amplitude
    {
      std::unique_ptr<EWSudakovUnit> unit; // nullptr: the Born itself
      std::vector<Row> rows;
      int njamps = 0;
      long seen = 0; // events evaluated since the last change of the parameters
      bool evaluated( const Row& row ) const { return seen < nlearn || !row.vanishes; }
      void forget()
      {
        seen = 0;
        for( Row& row : rows ) row.vanishes = true;
      }
    };

    // The rows of an amplitude for the rows of the Born in `wanted`, those of the same
    // helicities: a Goldstone boson has helicity 0, as the longitudinal boson it
    // stands for, and an amplitude without some helicity of the Born has no such row
    std::vector<Row> match_rows( const std::vector<int>& wanted, const short* own, const int nown )
    {
      const short* born = getHelicities();
      std::vector<Row> rows;
      for( int h : wanted )
        for( int g = 0; g < nown; g++ )
          if( std::equal( born + h * npar, born + ( h + 1 ) * npar, own + g * npar ) )
          {
            rows.push_back( { h, g, true } );
            break;
          }
      return rows;
    }

    std::unique_ptr<EWSudakovUnit> make_unit( const EWSudakovUnitFactory make, const std::shared_ptr<Parameters>& pars, const int njamps )
    {
      std::unique_ptr<EWSudakovUnit> unit = make( pars );
      if( unit->jampCount() != njamps || unit->particleCount() != npar )
      {
        fprintf( stderr, "ERROR: madmatrix: EWSudakovData.h was written for other EW Sudakov amplitudes than those of this library\n" );
        std::abort();
      }
      return unit;
    }

    // Re( sum_i row_i x_i^* ) and Im, with row_i = sum_j colour_ij y_j, added to z
    inline void contract( const double* colour, const int nrow, const int ncolumn, const Lanes* x, const Lanes* y, Lanes& z )
    {
      for( int i = 0; i < nrow; i++ )
      {
        Lanes sum = {};
        for( int j = 0; j < ncolumn; j++ )
        {
          const double c = colour[i * ncolumn + j];
          for( int l = 0; l < npage; l++ )
          {
            sum.re[l] += c * y[j].re[l];
            sum.im[l] += c * y[j].im[l];
          }
        }
        for( int l = 0; l < npage; l++ )
        {
          z.re[l] += sum.re[l] * x[i].re[l] + sum.im[l] * x[i].im[l];
          z.im[l] += sum.im[l] * x[i].re[l] - sum.re[l] * x[i].im[l];
        }
      }
    }

    // The contribution of a list of pairs of amplitude orders, y the amplitude and x its base
    inline Lanes interference( const EWSudakovData::Range pairs, const double* colour, const int nrow, const int ncolumn, const Lanes* x, const Lanes* y )
    {
      Lanes z = {};
      for( int k = pairs.first; k < pairs.first + pairs.count; k++ )
        contract( colour, nrow, ncolumn, x + EWSudakovData::orderPairs[k].baseOrder * nrow, y + EWSudakovData::orderPairs[k].order * ncolumn, z );
      return z;
    }
  }

  struct EWSudakov::State
  {
    Amplitude bases[nbase];
    int baseOfRow[ncomb];
#ifndef MADMATRIX_DUAL
    Amplitude partners[std::max( npartner, 1 )];
    EWSudakovReshuffling::MassChange moves[EWSudakovData::nmove];
    // The momenta of a page after a change of masses, and the events that have the
    // energy for it
    struct Moved
    {
      bool ready = false;
      alignas( cppAlign ) fptype_momenta momenta[npage * npar * 4];
      bool valid[npage];
      int nvalid = 0;
    };
    Moved moved[EWSudakovData::nmove];
    const Moved& move_page( int m, const fptype_momenta* momenta, const bool* used );
#endif
    std::shared_ptr<Parameters> parameters;

    // What a page needs, kept from one to the next. calculate_jamps reads whole
    // SIMD vectors: its buffers have their alignment.
    std::vector<cxtype_amp_sv> jamps;
    std::vector<fptype_amp_sv> numerators;
    alignas( cppAlign ) fptype_amp denominators[npage] = {};
    alignas( cppAlign ) unsigned int flavors[npage] = {};
    std::vector<Lanes> amplitudes; // of every row of the Born, those of its base
    std::vector<Lanes> tangents;   // DUAL=1: their derivatives
    std::vector<Lanes> partner;    // those of one row of a partner
    std::size_t position[ncomb];   // of a row in amplitudes
    bool contributes[ncomb];       // whether the base of the row was evaluated
    std::vector<long> eventOfLane;

    // The amplitudes of one row for one page: true if one of the used lanes is not zero
    bool evaluate_row( const Amplitude& amplitude, const Row& row, const ProcessParameters& params, const fptype_momenta* momenta, const fptype* couplings, const bool* used, Lanes* values, Lanes* derivatives );
  };

  EWSudakov::EWSudakov( const std::shared_ptr<Parameters>& pars )
    : m_state( new State )
  {
    State& s = *m_state;
    s.parameters = pars;
    const short* helicities = getHelicities();
    std::vector<int> rowsOfBase[nbase];
    std::size_t size = 0;
    for( int h = 0; h < ncomb; h++ )
    {
      // the first Goldstone amplitude whose replaced legs are all longitudinal
      s.baseOfRow[h] = 0;
      for( int b = nbase - 1; b > 0; b-- )
      {
        bool longitudinal = true;
        for( int k = 0; k < npar; k++ )
          if( ( EWSudakovData::bases[b].legs >> k ) & 1u ) longitudinal = longitudinal && helicities[h * npar + k] == 0;
        if( longitudinal ) s.baseOfRow[h] = b;
      }
      const EWSudakovData::Base& base = EWSudakovData::bases[s.baseOfRow[h]];
      rowsOfBase[s.baseOfRow[h]].push_back( h );
      s.position[h] = size;
      size += base.ncolor * base.norders;
    }
    s.amplitudes.resize( size );
#ifdef MADMATRIX_DUAL
    s.tangents.resize( size );
#endif
    int maxjamps = njampso, maxdiagrams = ndiagrams;
    for( int b = 0; b < nbase; b++ )
    {
      const EWSudakovData::Base& data = EWSudakovData::bases[b];
      Amplitude& base = s.bases[b];
      base.njamps = data.ncolor * data.norders;
      if( data.make )
      {
        base.unit = make_unit( data.make, pars, base.njamps );
        maxjamps = std::max( maxjamps, base.njamps );
        maxdiagrams = std::max( maxdiagrams, base.unit->diagramCount() );
        base.rows = match_rows( rowsOfBase[b], base.unit->helicities(), base.unit->helicityCount() );
      }
      else
        base.rows = match_rows( rowsOfBase[b], helicities, ncomb );
    }
#ifndef MADMATRIX_DUAL
    for( int t = 0; t < npartner; t++ )
    {
      const EWSudakovData::Partner& data = EWSudakovData::partners[t];
      Amplitude& partner = s.partners[t];
      partner.njamps = data.ncolor * data.norders;
      partner.unit = make_unit( data.make, pars, partner.njamps );
      maxjamps = std::max( maxjamps, partner.njamps );
      maxdiagrams = std::max( maxdiagrams, partner.unit->diagramCount() );
      partner.rows = match_rows( rowsOfBase[data.base], partner.unit->helicities(), partner.unit->helicityCount() );
    }
#endif
    s.jamps.resize( (std::size_t)nParity * maxjamps );
    s.partner.resize( maxjamps );
    s.numerators.resize( (std::size_t)nParity * maxdiagrams );
    refresh();
  }

  EWSudakov::~EWSudakov() = default;

  void EWSudakov::refresh()
  {
    State& s = *m_state;
    for( Amplitude& base : s.bases )
    {
      if( base.unit ) base.unit->refresh();
      base.forget();
    }
#ifndef MADMATRIX_DUAL
    for( Amplitude& partner : s.partners )
    {
      if( partner.unit ) partner.unit->refresh();
      partner.forget();
    }
    for( int m = 0; m < EWSudakovData::nmove; m++ )
    {
      const EWSudakovData::Move& data = EWSudakovData::moves[m];
      EWSudakovReshuffling::MassChange& move = s.moves[m];
      move.nlegs = data.nlegs;
      for( int i = 0; i < data.nlegs; i++ )
      {
        move.legs[i] = data.legs[i] - 1;
        move.from[i] = std::abs( double( s.parameters.get()->*data.from[i] ) );
        move.to[i] = std::abs( double( s.parameters.get()->*data.to[i] ) );
      }
    }
#endif
  }

  bool EWSudakov::State::evaluate_row( const Amplitude& amplitude, const Row& row, const ProcessParameters& params, const fptype_momenta* momenta, const fptype* couplings, const bool* used, Lanes* values, [[maybe_unused]] Lanes* derivatives )
  {
    std::fill_n( jamps.begin(), nParity * amplitude.njamps, cxzero_sv<cxtype_amp_sv>() );
    fptype_amp* scratch = reinterpret_cast<fptype_amp*>( numerators.data() );
    if( amplitude.unit )
      amplitude.unit->jamps( row.own, momenta, couplings, flavors, scratch, denominators, jamps.data() );
    else
      calculate_jamps( params, getHelicities() + row.own * npar, nullptr, momenta, couplings, flavors, jamps.data(), false, scratch, denominators, nullptr, 0 );
    bool nonzero = false;
    for( int j = 0; j < amplitude.njamps; j++ )
      for( int iParity = 0; iParity < nParity; iParity++ )
      {
        const cxtype_amp_sv& jamp_sv = jamps[iParity * amplitude.njamps + j];
        for( int i = 0; i < neppV; i++ )
        {
          const int l = iParity * neppV + i;
          values[j].re[l] = EventPage::lane( cxreal( jamp_sv ), i );
          values[j].im[l] = EventPage::lane( cximag( jamp_sv ), i );
          nonzero = nonzero || ( used[l] && ( values[j].re[l] != 0. || values[j].im[l] != 0. ) );
#ifdef MADMATRIX_DUAL
          derivatives[j].re[l] = EventPage::tangent( cxreal( jamp_sv ), i );
          derivatives[j].im[l] = EventPage::tangent( cximag( jamp_sv ), i );
          nonzero = nonzero || ( used[l] && ( derivatives[j].re[l] != 0. || derivatives[j].im[l] != 0. ) );
#endif
        }
      }
    return nonzero;
  }

#ifndef MADMATRIX_DUAL
  const EWSudakov::State::Moved& EWSudakov::State::move_page( const int m, const fptype_momenta* momenta, const bool* used )
  {
    Moved& page = moved[m];
    if( page.ready ) return page;
    page.ready = true;
    page.nvalid = 0;
    for( int l = 0; l < npage; l++ )
    {
      double p[npar][4], q[npar][4];
      for( int k = 0; k < npar; k++ )
        for( int mu = 0; mu < 4; mu++ ) p[k][mu] = q[k][mu] = MemoryAccessMomenta::ieventAccessIp4IparConst( momenta, l, mu, k );
      page.valid[l] = used[l] && EWSudakovReshuffling::reshuffle( q, npar, moves[m] );
      if( page.valid[l] ) page.nvalid++;
      for( int k = 0; k < npar; k++ )
        for( int mu = 0; mu < 4; mu++ )
          MemoryAccessMomenta::ieventAccessIp4Ipar( page.momenta, l, mu, k ) = (fptype_momenta)( page.valid[l] ? q[k][mu] : p[k][mu] );
    }
    return page;
  }
#endif

  void EWSudakov::evaluate( const ProcessParameters& params,
                            const fptype_momenta* allmomenta,
                            const fptype* allcouplings,
                            const unsigned int* allflavors,
                            const std::size_t nevt,
                            const std::size_t* laneOfEvent,
                            const std::size_t count,
                            const std::size_t stride,
                            const std::size_t offset,
                            const double* gEw,
                            const double referenceEw,
                            const EWSudakovOutputs& out )
  {
    State& s = *m_state;
    s.eventOfLane.assign( nevt, -1 );
    for( std::size_t i = 0; i < count; i++ ) s.eventOfLane[laneOfEvent ? laneOfEvent[i] : i] = (long)i;
    // A row or an interference that is not evaluated below vanishes
    const auto clear = [&]( double* output, const std::size_t rows )
    {
      if( output )
        for( std::size_t r = 0; r < rows; r++ ) std::fill_n( output + r * stride + offset, count, 0. );
    };
    clear( out.diagonal, ncomb );
    clear( out.lo2, ncomb );
    clear( out.derivative, ncomb );
    clear( out.interference, (std::size_t)2 * ncomb * npartner );

    for( std::size_t ievt00 = 0; ievt00 < nevt; ievt00 += npage )
    {
      bool used[npage];
      int nused = 0;
      double norm[2][npage]; // of the LO1 and of the LO2
      for( int l = 0; l < npage; l++ )
      {
        const long event = s.eventOfLane[ievt00 + l];
        used[l] = event >= 0; // the others are padding
        if( used[l] ) nused++;
        const unsigned int flavor = allflavors[ievt00 + l];
        const double average = flavor < (unsigned int)nmaxflavor ? double( broken_symmetry_factor( (int)flavor ) ) / double( helcolDenominators[0] )
                                                                 : std::numeric_limits<double>::quiet_NaN();
        for( int lo = 0; lo < 2; lo++ )
          // the power of e over the card coupling (UMAMI_IN_G_EW)
          norm[lo][l] = average * ( gEw && used[l] ? std::pow( gEw[event + offset] / referenceEw, EWSudakovData::qedPowers[lo] ) : 1. );
      }
      if( nused == 0 ) continue;
      const auto store = [&]( double* output, const double* values, const double* factor )
      {
        for( int l = 0; l < npage; l++ )
          if( used[l] ) output[s.eventOfLane[ievt00 + l] + offset] = values[l] * factor[l];
      };
      const fptype_momenta* momenta = allmomenta + ievt00 * npar * 4;
      const fptype* couplings = MemoryAccessCouplings::ieventAccessRecordConst( allcouplings, (int)ievt00 );

      std::fill_n( s.contributes, ncomb, false );
      for( int b = 0; b < nbase; b++ )
      {
        const EWSudakovData::Base& data = EWSudakovData::bases[b];
        Amplitude& base = s.bases[b];
        const double* colour = EWSudakovData::colour + data.colour;
        for( Row& row : base.rows )
        {
          if( !base.evaluated( row ) ) continue;
          const int h = row.born;
          Lanes* values = &s.amplitudes[s.position[h]];
          Lanes* derivatives = s.tangents.empty() ? nullptr : &s.tangents[s.position[h]];
          if( s.evaluate_row( base, row, params, momenta, couplings, used, values, derivatives ) ) row.vanishes = false;
          s.contributes[h] = true;
          if( out.diagonal )
            store( out.diagonal + h * stride, interference( data.lo1, colour, data.ncolor, data.ncolor, values, values ).re, norm[0] );
          if( out.lo2 )
            store( out.lo2 + h * stride, interference( data.lo2, colour, data.ncolor, data.ncolor, values, values ).re, norm[1] );
          if( out.derivative )
          {
            // d( M_m M_n^* ), summed over the ordered pairs (m, n): twice Re( dM_m M_n^* )
            Lanes z = interference( data.lo1, colour, data.ncolor, data.ncolor, values, derivatives );
            for( double& x : z.re ) x *= 2.;
            store( out.derivative + h * stride, z.re, norm[0] );
          }
        }
        base.seen += nused;
      }

#ifndef MADMATRIX_DUAL
      if( !out.interference ) continue;
      for( State::Moved& page : s.moved ) page.ready = false;
      for( int t = 0; t < npartner; t++ )
      {
        const EWSudakovData::Partner& data = EWSudakovData::partners[t];
        Amplitude& partner = s.partners[t];
        const State::Moved& page = s.move_page( data.move, momenta, used );
        if( page.nvalid == 0 ) continue; // none of the events has the energy for the new masses
        const EWSudakovData::Base& base = EWSudakovData::bases[data.base];
        for( Row& row : partner.rows )
        {
          if( !s.contributes[row.born] || !partner.evaluated( row ) ) continue;
          if( s.evaluate_row( partner, row, params, page.momenta, couplings, page.valid, s.partner.data(), nullptr ) ) row.vanishes = false;
          const Lanes z = interference( data.lo1, EWSudakovData::colour + data.colour, base.ncolor, data.ncolor, &s.amplitudes[s.position[row.born]], s.partner.data() );
          double factor[npage];
          for( int l = 0; l < npage; l++ ) factor[l] = page.valid[l] ? norm[0][l] : 0.;
          double* output = out.interference + ( row.born + (std::size_t)ncomb * t ) * stride;
          store( output, z.re, factor );
          store( output + (std::size_t)ncomb * npartner * stride, z.im, factor );
        }
        partner.seen += page.nvalid;
      }
#endif
    }
  }

  UmamiStatus EWSudakov::meta( UmamiMetaKey key, void* result )
  {
#ifndef MADMATRIX_DUAL
    switch( key )
    {
      case UMAMI_META_EW_SUDAKOV_INTERFERENCE_COUNT:
        *static_cast<int*>( result ) = npartner;
        return UMAMI_SUCCESS;
      case UMAMI_META_EW_SUDAKOV_INTERFERENCES:
        for( int t = 0; t < npartner; t++ )
        {
          const EWSudakovData::Partner& data = EWSudakovData::partners[t];
          int* entry = static_cast<int*>( result ) + 6 * t;
          entry[0] = data.type;
          entry[1] = data.base;
          for( int i = 0; i < 2; i++ )
          {
            entry[2 + 2 * i] = data.legs[i];
            entry[3 + 2 * i] = data.pdgs[i];
          }
        }
        return UMAMI_SUCCESS;
      default:
        break;
    }
#else
    (void)key;
    (void)result;
#endif
    return UMAMI_ERROR_UNSUPPORTED_META;
  }
}

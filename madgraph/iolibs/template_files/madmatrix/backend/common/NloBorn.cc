// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Feb 2026.
//
// The NLO Born outputs (NloBorn.h). The colour amplitudes of every helicity row
// that contributes come from the backend's calculate_jamps, one event page at a
// time; the colour and spin algebra is done here, on one SIMD register of events
// at a time, in double precision. It is the algebra of the Fortran FKS Born
// (born.f of a MadFKS P directory, and the colour density of
// madgraph/iolibs/born_support.py), term by term:
//  - the colour density D(s, p): for every helicity row and every ordered pair
//    (m, n) of amplitude orders of squared order s, Re(A_m,j A*_n,i) for the
//    colour pair p = (i <= j);
//  - the Born of squared order s and its colour correlations <T_m . T_n>, every
//    leg taken as outgoing, of every pair m < n of coloured legs: a packed
//    colour matrix (the Born's, or that of the pair, which is the colour link
//    of MadFKS) on D(s, .), the off-diagonal entries doubled;
//  - the helicity-flip interference of a massless vector leg k (the
//    spin-correlated Born of MadFKS): over the rows h whose helicity of k is
//    that of the first row, sum_ij C_ij A_m,j(h') A*_n,i(h), h' being h with the
//    helicity of k reversed;
//  - the square of amplitude order m at row h, sum_ij C_ij A_m,j(h) A*_m,i(h);
//  - the colour-flow weight of flow i, the sum over the rows and over the
//    amplitude orders m of |A_m,i(h)|^2.
// All of them are normalised as the matrix element of sigmaKin (the
// identical-particle factor of the flavor over the spin and colour average),
// except the colour amplitudes.

#include "NloBorn.h"

#include "ColorData.h" // sqSoIndex
#include "EventPage.h" // DUAL=1: lane() gives the value alone, the outputs of this file have no derivative
#include "MemoryAccessMomenta.h"
#include "NloBornData.h"
#include "Parameters.h"
#include "ProcessData.h"
#include "ProcessParameters.h"
#include "ProcessTables.h"
#include "SigmaKin.h"            // calculate_jamps, getHelicities, broken_symmetry_factor
#include "process_fingerprint.h" // UmamiOrders

#include <algorithm>
#include <cfloat>
#include <cmath>
#include <limits>
#include <vector>

namespace madmatrix
{
  namespace
  {
    using namespace ProcessData;
    using ColorMatrixData::sqSoIndex;

    using EventPage::lane;
    using EventPage::nParity;
    using EventPage::npage;
    static_assert( !ProcessTables::use_crossing, "an NLO Born library is written without crossing" );

    // The events of one step of the algebra, one double each: the lanes of an
    // amplitude in double precision, half of them in single precision (as many
    // doubles as fit in a register), one event without SIMD
#ifndef MADMATRIX_SIMD
    constexpr int nlanes = 1;
    typedef double double_sv;
#else
#ifdef MADMATRIX_FPTYPE_FLOAT
    constexpr int nlanes = neppV / 2;
#else
    constexpr int nlanes = neppV;
#endif
#ifdef __clang__
    typedef double double_sv __attribute__( ( ext_vector_type( nlanes ) ) );
#else
    typedef double double_sv __attribute__( ( vector_size( nlanes * sizeof( double ) ) ) );
#endif
#endif
    static_assert( neppV % nlanes == 0 && sizeof( double_sv ) == nlanes * sizeof( double ) );

    // The nlanes events from lane first of a component of an amplitude
    template<typename V>
    inline double_sv lanes( const V& v, const int first )
    {
#ifndef MADMATRIX_SIMD
      return lane( v, first );
#elif defined MADMATRIX_FPTYPE_FLOAT or defined MADMATRIX_DUAL
      double_sv out{};
      for( int i = 0; i < nlanes; i++ ) out[i] = lane( v, first + i );
      return out;
#else
      (void)first; // the whole register
      return v;
#endif
    }

    constexpr int npairs = ncolor * ( ncolor + 1 ) / 2;
    static_assert( NloBornData::npairs == npairs, "NloBornData.h was written for another colour basis" );
    static_assert( NloBornData::ndiagramorders == ndiagrams, "NloBornData.h was written for other diagrams" );

    // The colour matrices of NloBornData.h are on the basis of the jamps when its
    // Born matrix is the one of the colour sum (ColorData.h)
    constexpr bool bornMatchesColorData()
    {
      int p = 0;
      for( int i = 0; i < ncolor; i++ )
        for( int j = i; j < ncolor; j++, p++ )
          if( double( NloBornData::bornNumerator[p] ) * double( ColorMatrixData::colorDenom[i] ) !=
              double( NloBornData::bornDenominator[p] ) * double( ColorMatrixData::colorMatrix[i][j] ) * ( i == j ? 1. : 2. ) )
            return false;
      return true;
    }
    static_assert( bornMatchesColorData(), "NloBornData.h has another Born colour matrix than ColorData.h" );
    constexpr int nlinks = NloBornData::nlinks;
    constexpr int nspin = NloBornData::nspinlegs;
    static_assert( NloBornData::nlegs == npar, "NloBornData.h was written for other legs" );

    // The pairs of UMAMI_OUT_COLOR_CORRELATED are those of the coloured legs of
    // NloBornData::colors, in its order: (1, 2), (1, 3), ..., (2, 3), ...
    constexpr bool colorPairsInOrder()
    {
      if( !NloBornData::colorCorrelated ) return nlinks == 0;
      int l = 0;
      for( int m = 1; m <= npar; m++ )
      {
        if( NloBornData::colors[m - 1] == 1 ) continue;
        for( int n = m + 1; n <= npar; n++ )
        {
          if( NloBornData::colors[n - 1] == 1 ) continue;
          if( l >= nlinks || NloBornData::links[l][0] != m || NloBornData::links[l][1] != n ) return false;
          l++;
        }
      }
      return l == nlinks;
    }
    static_assert( colorPairsInOrder(), "NloBornData.h has other colour pairs than its coloured legs" );
    constexpr int nlinkRows = nlinks > 0 ? nlinks : 1;
    constexpr int nspinRows = nspin > 0 ? nspin : 1;

    // The colour matrices in double precision: that of the Born, and those of the
    // colour pairs in the packed order of the Fortran CF, where pair p runs over
    // i <= j, j fastest, and an off-diagonal entry stands for (i, j) and (j, i)
    struct ColorMatrices
    {
      double born[ncolor][ncolor];
      double link[nlinkRows][npairs];
      ColorMatrices()
        : born(), link()
      {
        int q = 0;
        for( int i = 0; i < ncolor; i++ )
          for( int j = i; j < ncolor; j++, q++ )
            born[i][j] = born[j][i] = double( NloBornData::bornNumerator[q] ) / double( NloBornData::bornDenominator[q] ) * ( i == j ? 1. : 0.5 );
        for( int l = 0; l < nlinks; l++ )
          for( int p = 0; p < npairs; p++ )
            link[l][p] = double( NloBornData::linkNumerator[l][p] ) / double( NloBornData::linkDenominator[l][p] );
      }
    };
    const ColorMatrices& colorMatrices()
    {
      static const ColorMatrices matrices;
      return matrices;
    }

    // The helicity rows, from the table of ProcessData.h: the C-parity mirror of
    // each row (every helicity reversed), and for every spin leg whether a row is
    // one of those the helicity-flip sum runs over (its helicity of the leg is
    // that of the first row) and its partner (that helicity reversed, -1 if the
    // table has no such row)
    struct RowTables
    {
      int mirror[ncomb];
      bool first[nspinRows][ncomb];
      int partner[nspinRows][ncomb];
      RowTables()
        : mirror(), first(), partner()
      {
        for( int h = 0; h < ncomb; h++ )
        {
          mirror[h] = h;
          for( int g = 0; g < ncomb; g++ )
          {
            bool same = true;
            for( int k = 0; k < npar && same; k++ ) same = tHel[g][k] == -tHel[h][k];
            if( same )
            {
              mirror[h] = g;
              break;
            }
          }
        }
        for( int s = 0; s < nspin; s++ )
        {
          const int leg = NloBornData::spinLegs[s] - 1;
          for( int h = 0; h < ncomb; h++ )
          {
            first[s][h] = tHel[h][leg] == tHel[0][leg];
            partner[s][h] = -1;
            for( int g = 0; g < ncomb; g++ )
            {
              bool same = tHel[g][leg] == -tHel[h][leg];
              for( int k = 0; k < npar && same; k++ )
                if( k != leg ) same = tHel[g][k] == tHel[h][k];
              if( same )
              {
                partner[s][h] = g;
                break;
              }
            }
          }
        }
      }
    };
    const RowTables& rowTables()
    {
      static const RowTables tables;
      return tables;
    }

    // The colour amplitudes A of one amplitude order at one helicity row, and the
    // Born colour matrix C on them
    struct ColorVector
    {
      double_sv re[ncolor], im[ncolor];
      double_sv cre[ncolor], cim[ncolor];
      double_sv square; // A^+ C A
    };

    // What a call needs, kept from one call to the next of the same thread
    struct Scratch
    {
      std::vector<int> rows;      // the helicity rows evaluated, ascending
      std::vector<int> position;  // position[h]: the index of row h in rows, -1 if it is not evaluated
      std::vector<cxtype_amp_sv> jamps;
      std::vector<long> eventOfLane;
      std::vector<ColorVector> colors; // [rows][nampso], for the events of one step
    };

    // The sums over the helicity rows, for the events of one step. The links and
    // the spin terms are set only if the call asks for them.
    struct RowSums
    {
      double_sv born[nsqampso];
      double_sv links[nsqampso][nlinkRows];
      double_sv spinRe[nsqampso][nspinRows], spinIm[nsqampso][nspinRows];
      double_sv flows[nampso][ncolor];
    };

    // The rows to evaluate: the good helicities of the parameters and, where the
    // C-parity de-duplication kept one row of a mirror pair, its mirror (as
    // sigmaKin does when it captures the squared orders). The helicity-flip
    // interference needs every row, not representatives, and a row that is not good
    // contributes nothing: its amplitudes vanish.
    void select_rows( const ProcessParameters& params, Scratch& s )
    {
      const RowTables& tables = rowTables();
      std::vector<char> keep( ncomb, 0 );
      for( int i = 0; i < params.nGoodHel; i++ )
      {
        const int h = params.goodHel[i];
        keep[h] = 1;
        if( params.csymOk ) keep[tables.mirror[h]] = 1;
      }
      s.rows.clear();
      s.position.assign( ncomb, -1 );
      for( int h = 0; h < ncomb; h++ )
      {
        if( !keep[h] ) continue;
        s.position[h] = (int)s.rows.size();
        s.rows.push_back( h );
      }
    }

    // The algebra of the nlanes events from lane first of parity page iParity, on
    // the jamps of the rows. A lane that holds no event, or a point where an
    // amplitude is not a number, does not touch the others.
    void row_algebra( Scratch& s, const int iParity, const int first, const bool wantLinks, const bool wantSpin, RowSums& r )
    {
      const ColorMatrices& cf = colorMatrices();
      const int nrows = (int)s.rows.size();
      const double_sv zero{};
      double_sv density[nsqampso][npairs];
      for( int so = 0; so < nsqampso; so++ )
      {
        r.born[so] = zero;
        for( int p = 0; p < npairs; p++ ) density[so][p] = zero;
      }
      for( int m = 0; m < nampso; m++ )
        for( int c = 0; c < ncolor; c++ ) r.flows[m][c] = zero;
      for( int i = 0; i < nrows; i++ )
      {
        const cxtype_amp_sv* jamp_sv = &s.jamps[( (size_t)i * nParity + iParity ) * njampso];
        ColorVector* row = &s.colors[(size_t)i * nampso];
        for( int m = 0; m < nampso; m++ )
        {
          ColorVector& a = row[m];
          for( int c = 0; c < ncolor; c++ )
          {
            a.re[c] = lanes( cxreal( jamp_sv[m * ncolor + c] ), first );
            a.im[c] = lanes( cximag( jamp_sv[m * ncolor + c] ), first );
            r.flows[m][c] += a.re[c] * a.re[c] + a.im[c] * a.im[c];
          }
          a.square = zero;
          for( int ic = 0; ic < ncolor; ic++ )
          {
            double_sv re = zero, im = zero;
            for( int jc = 0; jc < ncolor; jc++ )
            {
              re += cf.born[ic][jc] * a.re[jc];
              im += cf.born[ic][jc] * a.im[jc];
            }
            a.cre[ic] = re;
            a.cim[ic] = im;
            a.square += re * a.re[ic] + im * a.im[ic];
          }
          // the Born: the square, and twice the interference with the earlier orders
          r.born[sqSoIndex[m][m]] += a.square;
          for( int n = 0; n < m; n++ )
          {
            double_sv z = zero;
            for( int c = 0; c < ncolor; c++ ) z += a.cre[c] * row[n].re[c] + a.cim[c] * row[n].im[c];
            r.born[sqSoIndex[m][n]] += 2. * z;
          }
        }
        if( !wantLinks ) continue;
        for( int m = 0; m < nampso; m++ )
          for( int n = 0; n < nampso; n++ )
          {
            const ColorVector &a = row[m], &b = row[n];
            double_sv* d = density[sqSoIndex[m][n]];
            int p = 0;
            for( int ic = 0; ic < ncolor; ic++ )
              for( int jc = ic; jc < ncolor; jc++ ) d[p++] += a.re[jc] * b.re[ic] + a.im[jc] * b.im[ic];
          }
      }
      if( wantLinks )
        for( int so = 0; so < nsqampso; so++ )
          for( int l = 0; l < nlinks; l++ )
          {
            double_sv link = zero;
            for( int p = 0; p < npairs; p++ ) link += cf.link[l][p] * density[so][p];
            r.links[so][l] = link;
          }
      if( !wantSpin ) return;
      const RowTables& tables = rowTables();
      for( int k = 0; k < nspin; k++ )
      {
        for( int so = 0; so < nsqampso; so++ ) r.spinRe[so][k] = r.spinIm[so][k] = zero;
        for( int i = 0; i < nrows; i++ )
        {
          const int h = s.rows[i];
          if( !tables.first[k][h] ) continue;
          const int partner = tables.partner[k][h];
          const int j = partner >= 0 ? s.position[partner] : -1;
          if( j < 0 ) continue; // the partner row vanishes
          for( int m = 0; m < nampso; m++ )
            for( int n = 0; n < nampso; n++ )
            {
              const ColorVector &a = s.colors[(size_t)j * nampso + m], &b = s.colors[(size_t)i * nampso + n];
              double_sv re = zero, im = zero;
              for( int c = 0; c < ncolor; c++ )
              {
                re += a.cre[c] * b.re[c] + a.cim[c] * b.im[c];
                im += a.cim[c] * b.re[c] - a.cre[c] * b.im[c];
              }
              r.spinRe[sqSoIndex[m][n]][k] += re;
              r.spinIm[sqSoIndex[m][n]][k] += im;
            }
        }
      }
    }
  }

  bool nloBornOutput( UmamiOutputKey key )
  {
    switch( key )
    {
      case UMAMI_OUT_COLOR_CORRELATED:
        return NloBornData::colorCorrelated;
      case UMAMI_OUT_HELICITY_MATRIX_ELEMENTS:
      case UMAMI_OUT_HELICITY_FLIP:
      case UMAMI_OUT_COLOR_FLOW_WEIGHTS:
      case UMAMI_OUT_COLOR_AMPLITUDES:
        return true;
      default:
        return false;
    }
  }

  UmamiStatus nloBornMeta( UmamiMetaKey key, void* result )
  {
    switch( key )
    {
      case UMAMI_META_COLOR_COUNT:
        *static_cast<int*>( result ) = ncolor;
        break;
      case UMAMI_META_COLOR_REPRESENTATIONS:
        for( int k = 0; k < npar; k++ ) static_cast<int*>( result )[k] = NloBornData::colors[k];
        break;
      case UMAMI_META_AMPLITUDE_ORDER_COUNT:
        *static_cast<int*>( result ) = nampso;
        break;
      case UMAMI_META_AMPLITUDE_ORDER_SQUARES:
        for( int m = 0; m < nampso; m++ ) static_cast<int*>( result )[m] = sqSoIndex[m][m];
        break;
      case UMAMI_META_DIAGRAM_AMPLITUDE_ORDERS:
        for( int d = 0; d < ndiagrams; d++ ) static_cast<int*>( result )[d] = NloBornData::diagramAmplitudeOrder[d];
        break;
      case UMAMI_META_HELICITIES:
        for( int h = 0; h < ncomb; h++ )
          for( int k = 0; k < npar; k++ ) static_cast<int*>( result )[h * npar + k] = tHel[h][k];
        break;
      case UMAMI_META_COLOR_LINK_COUNT:
        *static_cast<int*>( result ) = nlinks;
        break;
      case UMAMI_META_COLOR_LINKS:
        for( int l = 0; l < nlinks; l++ )
        {
          static_cast<int*>( result )[2 * l] = NloBornData::links[l][0];
          static_cast<int*>( result )[2 * l + 1] = NloBornData::links[l][1];
        }
        break;
      case UMAMI_META_SPIN_LEG_COUNT:
        *static_cast<int*>( result ) = nspin;
        break;
      case UMAMI_META_SPIN_LEGS:
        for( int k = 0; k < nspin; k++ ) static_cast<int*>( result )[k] = NloBornData::spinLegs[k];
        break;
      case UMAMI_META_COLOR_BASIS:
        *static_cast<const char**>( result ) = NloBornData::colorBasisFingerprint;
        break;
      default:
        return UMAMI_ERROR_UNSUPPORTED_META;
    }
    return UMAMI_SUCCESS;
  }

  void nloBornEvaluate( const ProcessParameters& params,
                        const fptype_momenta* allmomenta,
                        const fptype* allcouplings,
                        const unsigned int* allflavors,
                        fptype_amp* numerators,
                        fptype_amp* denominators,
                        const std::size_t nevt,
                        const std::size_t* laneOfEvent,
                        const std::size_t count,
                        const std::size_t stride,
                        const std::size_t offset,
                        const double* gEw,
                        const double referenceEw,
                        const NloBornOutputs& out )
  {
    static thread_local Scratch s;
    select_rows( params, s );
    const int nrows = (int)s.rows.size();
    const short* hels = getHelicities();
    const bool wantAmp2 = out.diagram_amp2 != nullptr;
    s.jamps.resize( (size_t)std::max( nrows, 1 ) * nParity * njampso );
    s.colors.resize( (size_t)std::max( nrows, 1 ) * nampso );
    s.eventOfLane.assign( nevt, -1 );
    for( std::size_t i = 0; i < count; i++ ) s.eventOfLane[laneOfEvent ? laneOfEvent[i] : i] = (long)i;
    const bool wantLinks = out.correlated && nlinks > 0;
    const bool wantSpin = out.flip && nspin > 0;
    RowSums r;
    for( std::size_t ievt00 = 0; ievt00 < nevt; ievt00 += npage )
    {
      bool used = false;
      for( int l = 0; l < npage && !used; l++ ) used = s.eventOfLane[ievt00 + l] >= 0;
      if( !used ) continue; // a page of padding only
      // calculate_jamps adds the |amp|^2 of every row to the numerators of the page
      if( wantAmp2 ) std::fill( numerators + ievt00 * ndiagrams, numerators + ( ievt00 + npage ) * ndiagrams, fptype_amp( 0 ) );
      for( int i = 0; i < nrows; i++ )
      {
        cxtype_amp_sv* jamp_sv = &s.jamps[(size_t)i * nParity * njampso];
        for( int j = 0; j < nParity * njampso; j++ ) jamp_sv[j] = cxzero_sv<cxtype_amp_sv>();
        calculate_jamps( params, hels + (size_t)s.rows[i] * npar, nullptr, allmomenta, allcouplings, allflavors, jamp_sv, wantAmp2, numerators, denominators, nullptr, (int)ievt00 );
      }
      for( int step = 0; step < npage; step += nlanes )
      {
        used = false;
        for( int l = 0; l < nlanes && !used; l++ ) used = s.eventOfLane[ievt00 + step + l] >= 0;
        if( !used ) continue;
        const int iParity = step / neppV;
        row_algebra( s, iParity, step % neppV, wantLinks, wantSpin, r );
        for( int l = 0; l < nlanes; l++ )
        {
          const std::size_t lane0 = ievt00 + step + l;
          const long event = s.eventOfLane[lane0];
          if( event < 0 ) continue; // padding
          const std::size_t e = (std::size_t)event + offset;
          const unsigned int flavor = allflavors[lane0];
          const bool valid = flavor < (unsigned int)nmaxflavor;
          const double norm = valid ? double( broken_symmetry_factor( (int)flavor ) ) / double( helcolDenominators[0] )
                                    : std::numeric_limits<double>::quiet_NaN();
          // The powers of e of every squared order over the card coupling (UMAMI_IN_G_EW)
          double ew[nsqampso];
          for( int so = 0; so < nsqampso; so++ )
            ew[so] = ( gEw && UmamiOrders::qed[so] ) ? std::pow( gEw[e] / referenceEw, UmamiOrders::qed[so] ) : 1.;
          double total = 0.;
          for( int so = 0; so < nsqampso; so++ )
          {
            const double born = lane( r.born[so], l ) * norm * ew[so];
            if( UmamiOrders::selected[so] ) total += born;
            if( out.squared_orders ) out.squared_orders[so * stride + e] = born;
            if( out.correlated )
              for( int k = 0; k < nlinks; k++ ) out.correlated[( so + nsqampso * k ) * stride + e] = lane( r.links[so][k], l ) * norm * ew[so];
            if( out.flip )
              for( int k = 0; k < nspin; k++ )
              {
                out.flip[( so + nsqampso * k ) * stride + e] = lane( r.spinRe[so][k], l ) * norm * ew[so];
                out.flip[( so + nsqampso * ( k + nspin ) ) * stride + e] = lane( r.spinIm[so][k], l ) * norm * ew[so];
              }
          }
          if( out.matrix_element ) out.matrix_element[e] = total;
          if( out.flows )
            for( int c = 0; c < ncolor; c++ )
            {
              double flow = 0.;
              for( int m = 0; m < nampso; m++ ) flow += lane( r.flows[m][c], l ) * ew[sqSoIndex[m][m]];
              out.flows[c * stride + e] = flow * norm;
            }
          if( out.helicities )
          {
            for( int h = 0; h < ncomb; h++ )
            {
              const int i = s.position[h];
              for( int m = 0; m < nampso; m++ )
                out.helicities[( m + nampso * h ) * stride + e] =
                  i < 0 ? 0. : lane( s.colors[(size_t)i * nampso + m].square, l ) * norm * ew[sqSoIndex[m][m]];
            }
          }
          if( out.amplitudes )
          {
            for( int h = 0; h < ncomb; h++ )
            {
              const int i = s.position[h];
              for( int m = 0; m < nampso; m++ )
              {
                const double scale = std::sqrt( ew[sqSoIndex[m][m]] );
                for( int c = 0; c < ncolor; c++ )
                {
                  double re = 0., im = 0.;
                  if( i >= 0 )
                  {
                    const ColorVector& a = s.colors[(size_t)i * nampso + m];
                    re = lane( a.re[c], l ) * scale;
                    im = lane( a.im[c], l ) * scale;
                  }
                  out.amplitudes[( h + ncomb * ( m + nampso * c ) ) * stride + e] = re;
                  out.amplitudes[( h + ncomb * ( m + nampso * ( c + ncolor ) ) ) * stride + e] = im;
                }
              }
            }
          }
          if( out.diagram_amp2 )
          {
            // the multichannel numerators of the lane (page-major, see umami.cc),
            // each at its own power of e, over their sum
            const std::size_t ipage = lane0 / MemoryAccessMomentaBase::neppM;
            const std::size_t ivec = lane0 % MemoryAccessMomentaBase::neppM;
            double amp2[ndiagrams], sum = 0.;
            for( int d = 0; d < ndiagrams; d++ )
            {
              const int m = NloBornData::diagramAmplitudeOrder[d];
              const double weight = double( numerators[ipage * MemoryAccessMomentaBase::neppM * ndiagrams + d * MemoryAccessMomentaBase::neppM + ivec] ) *
                                    ( m >= 0 ? ew[sqSoIndex[m][m]] : 1. );
              amp2[d] = weight;
              sum += weight;
            }
            for( int d = 0; d < ndiagrams; d++ ) out.diagram_amp2[d * stride + e] = amp2[d] / ( sum + DBL_MIN );
          }
        }
      }
    }
  }
}

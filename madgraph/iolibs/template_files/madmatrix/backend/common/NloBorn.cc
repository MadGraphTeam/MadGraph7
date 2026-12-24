// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Feb 2026.
//
// The NLO Born outputs (NloBorn.h). The colour amplitudes of every helicity row
// that contributes come from the backend's calculate_jamps, one event page at a
// time; the colour and spin algebra is done here, per event, in double
// precision. It is the algebra of the Fortran FKS Born (born.f of a MadFKS P
// directory, and the colour density of madgraph/iolibs/born_support.py), term by
// term:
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
#include <complex>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace madmatrix
{
  namespace
  {
    using namespace ProcessData;
    using cplx = std::complex<double>;
    using ColorMatrixData::sqSoIndex;

    // Events evaluated by one call of calculate_jamps (two SIMD pages in mixed precision)
#if defined MADMATRIX_SIMD and defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
    constexpr int nParity = 2;
#else
    constexpr int nParity = 1;
#endif
    constexpr int npage = nParity * neppV;
    static_assert( npage % MemoryAccessMomentaBase::neppM == 0, "an event page must hold whole momenta pages" );
    static_assert( !ProcessTables::use_crossing, "an NLO Born library is written without crossing" );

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

    // One SIMD lane of a jamp component (the value itself without SIMD)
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
    // DUAL=1: the value alone, the outputs of this file have no derivative
    template<typename T>
    inline double lane( const Dual<T>& v, const int i )
    {
      return lane( v.val(), i );
    }
#endif

    // The packed colour matrices in double precision, in the order of the
    // Fortran CF: pair p runs over i <= j, j fastest, and an off-diagonal entry
    // stands for (i, j) and (j, i)
    struct PackedMatrices
    {
      double born[npairs];
      double link[nlinkRows][npairs];
      PackedMatrices()
        : born(), link()
      {
        for( int p = 0; p < npairs; p++ )
          born[p] = double( NloBornData::bornNumerator[p] ) / double( NloBornData::bornDenominator[p] );
        for( int l = 0; l < nlinks; l++ )
          for( int p = 0; p < npairs; p++ )
            link[l][p] = double( NloBornData::linkNumerator[l][p] ) / double( NloBornData::linkDenominator[l][p] );
      }
    };
    const PackedMatrices& packed()
    {
      static const PackedMatrices matrices;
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

    // What a call needs, kept from one call to the next of the same thread
    struct Scratch
    {
      std::vector<int> rows;      // the helicity rows evaluated, ascending
      std::vector<int> position;  // position[h]: the index of row h in rows, -1 if it is not evaluated
      std::vector<cxtype_amp_sv> jamps;
      std::vector<long> eventOfLane;
      std::vector<cplx> jl;       // the jamps of one lane, [rows][njampso]
    };

    // The outputs of one event, before they are written out
    struct EventResult
    {
      double density[nsqampso][npairs];
      double born[nsqampso];
      double links[nsqampso][nlinkRows];
      cplx spin[nsqampso][nspinRows];
      double flows[nampso][ncolor];
      double amp2[ndiagrams];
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

    // The algebra of one event, on the jamps of its rows (jl[row][njampso])
    void event_algebra( const Scratch& s, EventResult& r )
    {
      const PackedMatrices& cf = packed();
      const RowTables& tables = rowTables();
      const int nrows = (int)s.rows.size();
      std::memset( r.density, 0, sizeof( r.density ) );
      for( int m = 0; m < nampso; m++ )
        for( int c = 0; c < ncolor; c++ ) r.flows[m][c] = 0.;
      for( int i = 0; i < nrows; i++ )
      {
        const cplx* a = &s.jl[(size_t)i * njampso];
        for( int m = 0; m < nampso; m++ )
        {
          for( int n = 0; n < nampso; n++ )
          {
            double* d = r.density[sqSoIndex[m][n]];
            int p = 0;
            for( int ic = 0; ic < ncolor; ic++ )
              for( int jc = ic; jc < ncolor; jc++ ) d[p++] += std::real( a[m * ncolor + jc] * std::conj( a[n * ncolor + ic] ) );
          }
          for( int c = 0; c < ncolor; c++ ) r.flows[m][c] += std::norm( a[m * ncolor + c] );
        }
      }
      for( int so = 0; so < nsqampso; so++ )
      {
        double born = 0.;
        for( int p = 0; p < npairs; p++ ) born += cf.born[p] * r.density[so][p];
        r.born[so] = born;
        for( int l = 0; l < nlinks; l++ )
        {
          double link = 0.;
          for( int p = 0; p < npairs; p++ ) link += cf.link[l][p] * r.density[so][p];
          r.links[so][l] = link;
        }
        for( int k = 0; k < nspin; k++ ) r.spin[so][k] = 0.;
      }
      for( int k = 0; k < nspin; k++ )
      {
        for( int i = 0; i < nrows; i++ )
        {
          const int h = s.rows[i];
          if( !tables.first[k][h] ) continue;
          const int partner = tables.partner[k][h];
          const int j = partner >= 0 ? s.position[partner] : -1;
          if( j < 0 ) continue; // the partner row vanishes
          const cplx* ah = &s.jl[(size_t)i * njampso];
          const cplx* ap = &s.jl[(size_t)j * njampso];
          for( int m = 0; m < nampso; m++ )
          {
            for( int n = 0; n < nampso; n++ )
            {
              cplx z = 0.;
              int p = 0;
              for( int ic = 0; ic < ncolor; ic++ )
                for( int jc = ic; jc < ncolor; jc++, p++ )
                  z += cf.born[p] * ( ap[m * ncolor + jc] * std::conj( ah[n * ncolor + ic] ) + ap[m * ncolor + ic] * std::conj( ah[n * ncolor + jc] ) );
              r.spin[sqSoIndex[m][n]][k] += 0.5 * z;
            }
          }
        }
      }
    }

    // The square of amplitude order m alone at one row, as the Fortran SBORN_HEL
    inline double helicity_square( const cplx* a, const int m )
    {
      const PackedMatrices& cf = packed();
      cplx z = 0.;
      int p = 0;
      for( int ic = 0; ic < ncolor; ic++ )
      {
        cplx row = 0.;
        for( int jc = ic; jc < ncolor; jc++ ) row += cf.born[p++] * a[m * ncolor + jc];
        z += row * std::conj( a[m * ncolor + ic] );
      }
      return std::real( z );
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
    s.jl.resize( (size_t)std::max( nrows, 1 ) * njampso );
    s.eventOfLane.assign( nevt, -1 );
    for( std::size_t i = 0; i < count; i++ ) s.eventOfLane[laneOfEvent ? laneOfEvent[i] : i] = (long)i;
    EventResult r;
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
      for( int iParity = 0; iParity < nParity; iParity++ )
      {
        for( int ieppV = 0; ieppV < neppV; ieppV++ )
        {
          const std::size_t lane0 = ievt00 + iParity * neppV + ieppV;
          const long event = s.eventOfLane[lane0];
          if( event < 0 ) continue; // padding
          const std::size_t e = (std::size_t)event + offset;
          const unsigned int flavor = allflavors[lane0];
          const bool valid = flavor < (unsigned int)nmaxflavor;
          const double norm = valid ? double( broken_symmetry_factor( (int)flavor ) ) / double( helcolDenominators[0] )
                                    : std::numeric_limits<double>::quiet_NaN();
          for( int i = 0; i < nrows; i++ )
          {
            const cxtype_amp_sv* jamp_sv = &s.jamps[( (size_t)i * nParity + iParity ) * njampso];
            for( int j = 0; j < njampso; j++ )
              s.jl[(size_t)i * njampso + j] = cplx( lane( cxreal( jamp_sv[j] ), ieppV ), lane( cximag( jamp_sv[j] ), ieppV ) );
          }
          event_algebra( s, r );
          // The powers of e of every squared order over the card coupling (UMAMI_IN_G_EW)
          double ew[nsqampso];
          for( int so = 0; so < nsqampso; so++ )
            ew[so] = ( gEw && UmamiOrders::qed[so] ) ? std::pow( gEw[e] / referenceEw, UmamiOrders::qed[so] ) : 1.;
          double total = 0.;
          for( int so = 0; so < nsqampso; so++ )
          {
            const double born = r.born[so] * norm * ew[so];
            if( UmamiOrders::selected[so] ) total += born;
            if( out.squared_orders ) out.squared_orders[so * stride + e] = born;
            if( out.correlated )
              for( int l = 0; l < nlinks; l++ ) out.correlated[( so + nsqampso * l ) * stride + e] = r.links[so][l] * norm * ew[so];
            if( out.flip )
              for( int k = 0; k < nspin; k++ )
              {
                out.flip[( so + nsqampso * k ) * stride + e] = std::real( r.spin[so][k] ) * norm * ew[so];
                out.flip[( so + nsqampso * ( k + nspin ) ) * stride + e] = std::imag( r.spin[so][k] ) * norm * ew[so];
              }
          }
          if( out.matrix_element ) out.matrix_element[e] = total;
          if( out.flows )
            for( int c = 0; c < ncolor; c++ )
            {
              double flow = 0.;
              for( int m = 0; m < nampso; m++ ) flow += r.flows[m][c] * ew[sqSoIndex[m][m]];
              out.flows[c * stride + e] = flow * norm;
            }
          if( out.helicities )
          {
            for( int h = 0; h < ncomb; h++ )
            {
              const int i = s.position[h];
              for( int m = 0; m < nampso; m++ )
                out.helicities[( m + nampso * h ) * stride + e] =
                  i < 0 ? 0. : helicity_square( &s.jl[(size_t)i * njampso], m ) * norm * ew[sqSoIndex[m][m]];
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
                  const cplx a = i < 0 ? cplx( 0. ) : s.jl[(size_t)i * njampso + m * ncolor + c] * scale;
                  out.amplitudes[( h + ncomb * ( m + nampso * c ) ) * stride + e] = std::real( a );
                  out.amplitudes[( h + ncomb * ( m + nampso * ( c + ncolor ) ) ) * stride + e] = std::imag( a );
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
            double sum = 0.;
            for( int d = 0; d < ndiagrams; d++ )
            {
              const int m = NloBornData::diagramAmplitudeOrder[d];
              const double weight = double( numerators[ipage * MemoryAccessMomentaBase::neppM * ndiagrams + d * MemoryAccessMomentaBase::neppM + ivec] ) *
                                    ( m >= 0 ? ew[sqSoIndex[m][m]] : 1. );
              r.amp2[d] = weight;
              sum += weight;
            }
            for( int d = 0; d < ndiagrams; d++ ) out.diagram_amp2[d * stride + e] = r.amp2[d] / ( sum + DBL_MIN );
          }
        }
      }
    }
  }
}

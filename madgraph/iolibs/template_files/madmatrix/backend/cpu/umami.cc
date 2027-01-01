// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Created originally by: T. Heimel (Nov 2025) for the MadGraph7 CUDACPP plugin.
// Further modified by: D. Massaro (2026).
// Integrated with the MadGraph7 project in Feb 2026.

#include "umami.h"

#include "ProcessData.h"
#include "UmamiOrderMetadata.h"
#include "ColorData.h" // diagram-to-color configuration map
#include "ProcessTables.h" // the crossing rows (choose_good_helicities)
#include "CPPProcess.h" // needed to construct/initProc the process object (umami_initialize)
#include "HelRecyclingBuild.h" // MADMATRIX_NLO_BORN
#include "SigmaKin.h" // sigmaKin_getGoodHel/setGoodHel
#include "UmamiInstance.h"
#ifdef MADMATRIX_NLO_BORN
#include "NloBorn.h" // the library of an NLO Born: its colour links, spin correlations and helicities
#endif
#include "MemoryAccessMomenta.h"
#include "MemoryBuffers.h"
#include "rambo.h" // the RAMBO points of choose_good_helicities

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>
#include <array>
#include <memory>
#include <utility>

using namespace madmatrix;

namespace
{

  // The per-diagram channel weight handed to madspace as amp2. A subprocess whose
  // matrix element is identically zero -- an FCNC channel with every Wilson
  // coefficient at zero, say -- has all numerators at zero, so their sum, the
  // denominator, is zero too. Dividing would give 0/0 = nan for every diagram, and
  // that nan becomes the amp2 madspace builds its channel weights from, turning a
  // channel that should simply contribute nothing into a non-finite event weight
  // that aborts the whole integration.
  //
  // The denominator is a sum of |amp|^2 and so never negative: adding the smallest
  // normal double floors it away from zero (0/tiny is 0, no channel preferred) while
  // leaving every denominator a real amplitude produces bit-for-bit unchanged. This
  // must NOT be written as a test for zero -- this is compiled with -ffast-math, and
  // its -ffinite-math-only lets the compiler assume the quotient is finite and drop
  // such a guard as dead code (the trap behind #117 and #516).
  //
  // This is called from both the host and the device code paths, hence the
  // __host__ __device__ decoration in GPU builds. DBL_MIN is used rather than
  // std::numeric_limits<double>::min(), which is a host function and cannot be
  // called from device code.
    // Unused for FPTYPE=dd (DW<double> overload in MadMatrixDouble.h) and DUAL=1 (MadMatrixDual.h).
    [[maybe_unused]] inline double
    channel_amp2( double numerator, double denominator )
  {
    return numerator / ( denominator + DBL_MIN );
  }


  // The good helicities are chosen at run time, on the events the instance is
  // called with, as in the Fortran standalone output (matrix_standalone_v4.inc, on
  // its first 20 calls): every helicity is evaluated on the first nlearn events,
  // and the helicities that contribute to one of them are kept for the rest of the
  // run, or until umami_set_parameter changes a parameter. A helicity contributes
  // if its |M|^2 is above limhel/ncomb of the sum over helicities at one of them
  // (madevent's rule), or, with a massive external leg, if it is not exactly 0,
  // the list then closed over the legs whose helicity states mix under a boost
  // (sigmaKin_getGoodHel). So they are chosen at the energies, and in the frame,
  // that the matrix element is used at. Chosen at initialization instead, on RAMBO
  // points at sqrt(s) = 1.5 TeV, a helicity that is a power of m/sqrt(s) below the
  // others there was dropped for the whole run: the all-plus helicities of
  // g g > h g in the heft model, 1e-9 of |M|^2 at 1.5 TeV and 42% of it at 130 GeV.
  // Nor does a first call of special points fix the choice: one event in the exact
  // forward direction of u u~ > e+ e-, where the (1 - cos theta) helicities
  // vanish, is one of the nlearn events, and the next ones add them. With
  // crossing, the scan evaluates every row of the crossing table on these events,
  // into the one list they share (a crossing that moves a mass is then off shell,
  // scanned the conservative way, see sigmaKin_getGoodHel). nlearn is the number of
  // events sigmaKin_getGoodHel samples in a call (goodHelScanEvents, 16 at run
  // time), so that a first call of 16 events or more chooses at once; the events of
  // a call that it does not sample are evaluated with the helicities chosen so far.
  // Where there is no phase space (a decay below threshold: its momenta are off
  // shell, and in its rest frame a scalar to two off-shell vectors only has the
  // rows of equal helicities, the others are rounding residuals that are not 0 once
  // the decay is boosted), every helicity is kept instead
  // (UmamiInstance::keep_every_helicity).
  constexpr std::size_t nlearn = goodHelScanEvents;

  // Where the base process has no phase space at the masses of the instance
  bool no_phase_space( UmamiInstance* instance )
  {
    const std::vector<fptype>& instanceMasses = instance->process.getMasses();
    const std::vector<double> masses( instanceMasses.begin(), instanceMasses.end() );
    return !rambo::has_phase_space( ProcessData::npari, masses );
  }

  // Keep every helicity of an instance (UmamiInstance::keep_every_helicity)
  void keep_all_helicities( UmamiInstance* instance )
  {
    for( bool& good : instance->good_hel ) good = true;
    instance->good_hel_by_flavor = false;
    instance->learned = nlearn;
    instance->csym_bad = false;
    sigmaKin_setGoodHel( instance->process.parameters(), instance->good_hel ); // no scan: no C-parity dedup
  }

  // Add the helicities that contribute to the first events of a call to those of
  // the instance. Returns the number of lanes of the call it looked at.
  int learn_good_helicities(
    UmamiInstance* instance,
    const fptype_momenta* momenta,
    const fptype* couplings,
    const unsigned int* flavor_indices,
    fptype* matrix_elements,
    fptype_amp* numerators,
    fptype_amp* denominators,
    std::size_t count )
  {
    ProcessParameters& params = instance->process.parameters();
    bool is_good_hel[ProcessData::ncomb];
    constexpr std::size_t nflavorhel = (std::size_t)ProcessData::nmaxflavor * ProcessData::ncomb;
    std::unique_ptr<bool[]> is_good_hel_flavor( new bool[nflavorhel] );
    const int scanned = sigmaKin_getGoodHel(
      params, momenta, couplings, flavor_indices, matrix_elements, numerators, denominators,
      is_good_hel,
      count, is_good_hel_flavor.get() );
    for( int ihel = 0; ihel < ProcessData::ncomb; ihel++ )
      if( is_good_hel[ihel] ) instance->good_hel[ihel] = true;
    for( std::size_t i = 0; i < nflavorhel; i++ )
      if( is_good_hel_flavor[i] ) instance->good_hel_flavor[i] = true;
    // per-flavor rows only without split amplitude orders (see sigmaKin_setGoodHel)
    instance->good_hel_by_flavor = ProcessData::nampso == 1;
    // one C-parity verdict for every scan of the instance
    if( sigmaKin_csymScanBad() ) instance->csym_bad = true;
    sigmaKin_setCsymVerdict( instance->csym_bad );
    sigmaKin_setGoodHel( params, instance->good_hel, instance->good_hel_flavor );
    return scanned;
  }

  // Forget the good helicities of an instance: the next events choose them again
  void reset_good_helicities( UmamiInstance* instance )
  {
    instance->learned = 0;
    instance->csym_bad = false;
    for( bool& good : instance->good_hel ) good = false;
    for( bool& good : instance->good_hel_flavor ) good = false;
    instance->good_hel_by_flavor = false;
    instance->process.parameters().hrStale = false; // see hr_check_stale (SigmaKin.cc)
    instance->keep_every_helicity = no_phase_space( instance );
  }

#ifdef MADMATRIX_DUAL
  // Whether the matrix element has a derivative along the direction of the instance: not in
  // the mass of an external particle that is massless at these parameters. The external
  // wavefunctions of a massless particle are another branch of the code, in which the mass
  // does not appear: the derivative would silently miss it.
  bool derivative_defined( UmamiInstance* instance )
  {
    for( const fptype& mass : instance->process.getMasses() )
      if( mass.val() == 0 && mass.tan() != 0 )
      {
        static std::atomic<bool> said{ false };
        if( !said.exchange( true ) )
          fprintf( stderr, "ERROR: madmatrix: no derivative of the matrix element in the mass of an external particle that is massless at these parameters\n" );
        return false;
      }
    return true;
  }
#endif

    void
    transpose_momenta( const double* momenta_in, fptype_momenta* momenta_out, std::size_t i_event_in, std::size_t i_event_out, std::size_t stride )
  {
    std::size_t page_size = MemoryAccessMomentaBase::neppM;
    std::size_t i_page = i_event_out / page_size;
    std::size_t i_vector = i_event_out % page_size;

    for( std::size_t i_part = 0; i_part < ProcessData::npar; ++i_part )
    {
      for( std::size_t i_mom = 0; i_mom < 4; ++i_mom )
      {
        momenta_out[i_page * ProcessData::npar * 4 * page_size +
                    i_part * 4 * page_size + i_mom * page_size + i_vector] = momenta_in[stride * ( ProcessData::npar * i_mom + i_part ) + i_event_in];
      }
    }
  }


  // The masses of the most recently initialized or modified instance, for
  // umami_get_meta(UMAMI_META_MASSES), which takes no handle
  std::vector<double> g_externalMasses;

  // nevt RAMBO points of a 2 > n (n >= 2) process of external masses `masses` at a
  // collider of centre-of-mass energy sqrt_s, whose frame moves at `rapidity` along
  // the beams in the lab (asymmetric beams), in the layout of
  // rambo::helicity_scan_points (momenta[nevt * ( npar * mu + ipar ) + ievt]); none
  // if the process is closed at sqrt_s or RAMBO does not converge. The points come
  // in pairs, one in the partonic centre-of-mass frame and one in the lab frame,
  // since the matrix element is called in either (me_frame) and the helicity of a
  // massive leg is not boost invariant: a helicity can vanish in one frame only.
  // With `spread`, the partonic energy varies (PDFs, ISR, beamstrahlung): a pair at
  // each of nevt/2 energies, from just above the threshold of the process up to
  // sqrt_s in geometric steps, since a helicity whose |M|^2 is a power of
  // m/sqrt(s) below the others matters near threshold only (the all-plus
  // helicities of g g > h g in the heft model are (m_H^2/s)^4 of the rest: 1e-14 at
  // 13 TeV, 42% at 130 GeV). With massless external legs there is no threshold,
  // the helicities scale alike up to the internal masses, and the lowest energy is
  // sqrt_s/100. The partonic system of a lab-frame point moves by a random rapidity
  // of at most max_boost, or, if max_boost is negative, of at most
  // log( sqrt_s / energy ), the most that the beams boost a system of that energy.
  // Without `spread`, every point is at sqrt_s. With `generic_frame` the lab-frame
  // points are in no frame of the beams: a transverse boost follows the one along
  // the beams, as for a matrix element evaluated in the rest frame of final-state
  // particles (me_frame).
  std::vector<double> collider_scan_points( const std::vector<double>& masses, std::size_t nevt, double sqrt_s, double rapidity, bool spread, double max_boost, bool generic_frame = false )
  {
    constexpr int npar = ProcessData::npar;
    constexpr int npari = 2;
    double mfinal = 0, mtotal = 0;
    for( int ipar = 0; ipar < npar; ++ipar )
    {
      mtotal += masses[ipar];
      if( ipar >= npari ) mfinal += masses[ipar];
    }
    const double threshold = std::max( mtotal - mfinal, mfinal ); // incoming or outgoing masses
    // rambo exits on a closed phase space: check it first
    if( !( sqrt_s > threshold ) ) return {};
    const double ehigh = sqrt_s;
    double elow = ehigh;
    if( spread ) elow = threshold > 0 ? std::min( 1.1 * threshold, 0.5 * ( threshold + ehigh ) ) : ehigh / 100;
    const std::size_t nenergy = nevt / 2;
    // A private generator: the shared one (rambo::rn) makes the points of the check
    // drivers, which must not move.
    rambo::Random random;
    random.rmarin( 1802, 9373 );
    auto draw = [&random]( int )
    {
      double r = random.ranmar();
      while( r <= 1e-16 ) r = random.ranmar();
      return r;
    };
    std::vector<double> momenta( nevt * npar * 4 ); // momenta[nevt * ( npar * mu + ipar ) + ievt]
    for( std::size_t ievt = 0; ievt < nevt; ++ievt )
    {
      const double energy = elow * std::pow( ehigh / elow, double( ievt / 2 ) / ( nenergy - 1 ) );
      double weight = 0;
      std::vector<std::vector<double>> p = rambo::get_momenta( npari, energy, masses, weight, draw );
      double y = 0; // the partonic centre-of-mass frame, or the lab frame:
      if( ievt % 2 == 1 )
      {
        y = rapidity;
        if( max_boost != 0 ) y += ( max_boost < 0 ? std::log( ehigh / energy ) : max_boost ) * ( 2 * draw( 0 ) - 1 );
      }
      if( y != 0 )
      {
        const double ch = std::cosh( y ), sh = std::sinh( y );
        for( std::vector<double>& q : p )
        {
          const double e = q[0], pz = q[3];
          q[0] = e * ch + pz * sh;
          q[3] = pz * ch + e * sh;
        }
      }
      if( generic_frame && ievt % 2 == 1 )
      {
        const double yt = 0.2 + 1.3 * draw( 0 ), phi = 2 * M_PI * draw( 0 );
        const double ch = std::cosh( yt ), sh = std::sinh( yt ), cphi = std::cos( phi ), sphi = std::sin( phi );
        for( std::vector<double>& q : p )
        {
          const double e = q[0], pt = q[1] * cphi + q[2] * sphi;
          const double shift = ( ch - 1 ) * pt + sh * e;
          q[0] = e * ch + pt * sh;
          q[1] += shift * cphi;
          q[2] += shift * sphi;
        }
      }
      for( int ipar = 0; ipar < npar; ++ipar )
      {
        // on shell, or rambo did not converge: no points
        const double m2 = p[ipar][0] * p[ipar][0] - p[ipar][1] * p[ipar][1] - p[ipar][2] * p[ipar][2] - p[ipar][3] * p[ipar][3];
        if( std::abs( m2 - masses[ipar] * masses[ipar] ) > 1e-6 * p[ipar][0] * p[ipar][0] ) return {};
        for( int mu = 0; mu < 4; ++mu ) momenta[nevt * ( npar * mu + ipar ) + ievt] = p[ipar][mu];
      }
    }
    return momenta;
  }

  // The good-helicity scan points of choose_good_helicities: nlearn points per row
  // of the crossing table, block K (events K*nlearn on) at the masses of crossing K
  // -- its input slot k carries the mass of the base slot it is fed to -- and with
  // its extended id K*nmaxflavor, which is how sigmaKin_getGoodHel finds it, made
  // by points( masses ). The base points serve a crossing that moves no mass. A
  // crossing that does needs its own: a massive leg in a massless slot is off shell
  // on the base points, where a row it needs can vanish to rounding. A crossing
  // with no phase space at its masses (t > b e+ ve crossed into b~ > t~ e+ ve) is
  // never evaluated on shell and needs no row: getGoodHel skips it
  // (sigmaKin_setNoPhaseSpace), as the fortran warm-up does, and its block holds
  // the base points under the base id. One that `points` gives none for (closed at
  // the collider energy, RAMBO did not converge) gets them too, which getGoodHel
  // scans the conservative way. Returns the number of events, 0 when `points`
  // gives none for the base process. masses0 are the external masses of the
  // instance (in the base slot order).
  template<typename Points>
  std::size_t scan_points( const std::vector<double>& masses0, Points points, std::vector<double>& momenta, std::vector<unsigned int>& flavor_indices )
  {
    constexpr std::size_t nevt = nlearn;
    constexpr int npar = ProcessData::npar;
    constexpr int nblock = ProcessTables::use_crossing ? ProcessTables::ncross : 1;
    sigmaKin_setNoPhaseSpace( -1 ); // the rows of this instance only
    const std::vector<double> base = points( masses0 );
    if( base.empty() ) return 0;
    const std::size_t count = nblock * nevt;
    momenta.assign( count * npar * 4, 0. );
    flavor_indices.assign( count, 0 );
    for( int cross = 0; cross < nblock; ++cross )
    {
      std::vector<double> own;
      if( cross > 0 && !ProcessTables::xonshell_tab[cross] )
      {
        std::vector<double> masses( npar );
        for( int k = 0; k < npar; ++k ) masses[k] = masses0[ProcessTables::xmass_slot_tab[cross * npar + k]];
        if( rambo::has_phase_space( ProcessData::npari, masses ) )
          own = points( masses );
        else
          sigmaKin_setNoPhaseSpace( cross );
      }
      const bool use_base = own.empty();
      const std::vector<double>& block = use_base ? base : own;
      const bool own_id = cross == 0 || ProcessTables::xonshell_tab[cross] || !use_base;
      for( std::size_t ievt = 0; ievt < nevt; ++ievt )
      {
        const std::size_t jevt = cross * nevt + ievt;
        flavor_indices[jevt] = own_id ? cross * ProcessData::nmaxflavor : 0;
        for( int i = 0; i < npar * 4; ++i ) momenta[count * i + jevt] = block[nevt * i + ievt];
      }
    }
    return count;
  }

  // Choose the good helicities of an instance at once, on RAMBO points of a
  // collider (scan_points), rather than on the first nlearn events it is called
  // with: for a 2 > n process (n >= 2), collider_scan_points at centre-of-mass
  // energy sqrt_s, frame rapidity `rapidity`, `spread` and max_boost; for a decay
  // or a 2 > 1, rambo::helicity_scan_points (at rest or at the final mass, half of
  // them boosted in random directions: sqrt_s and rapidity are not used). Where the
  // process has no phase space at all (a decay below threshold), every helicity is
  // kept. Returns false, and chooses nothing, where it has some but the points do
  // not reach it (closed at sqrt_s, RAMBO did not converge): the first events
  // choose then.
  bool choose_good_helicities( UmamiInstance* instance, double sqrt_s, double rapidity, bool spread, double max_boost, bool generic_frame = false )
  {
    const std::vector<fptype>& instanceMasses = instance->process.getMasses();
    const std::vector<double> masses( instanceMasses.begin(), instanceMasses.end() );
    reset_good_helicities( instance );
    if( instance->keep_every_helicity )
    {
      keep_all_helicities( instance );
      return true;
    }
#ifdef MADMATRIX_RUNNING_PROCESS
    // A helicity that vanishes with the running parameters at their param card
    // values need not at the extra scale of an event (a coefficient that is zero
    // at the card scale is not at another one): the first events, which bring
    // their extra scale, choose
    return false;
#endif
    std::vector<double> momenta;
    std::vector<unsigned int> flavor_indices;
    std::size_t count = 0;
    if( ProcessData::npari == 2 && ProcessData::npar > 3 )
      count = scan_points(
        masses, [&]( const std::vector<double>& m ) { return collider_scan_points( m, nlearn, sqrt_s, rapidity, spread, max_boost, generic_frame ); },
        momenta, flavor_indices );
    else
      count = scan_points(
        masses, []( const std::vector<double>& m ) { return rambo::helicity_scan_points( ProcessData::npari, m, nlearn ); },
        momenta, flavor_indices );
    if( count == 0 ) return false;
    // every helicity is evaluated on these points, for every flavor and crossing
    std::vector<double> matrix_elements( count );
    const UmamiInputKey input_keys[] = { UMAMI_IN_MOMENTA, UMAMI_IN_FLAVOR_INDEX };
    const void* inputs[] = { momenta.data(), flavor_indices.data() };
    const UmamiOutputKey output_keys[] = { UMAMI_OUT_MATRIX_ELEMENT };
    void* outputs[] = { matrix_elements.data() };
    if( umami_matrix_element( instance, count, count, 0, 2, input_keys, inputs, 1, output_keys, outputs ) != UMAMI_SUCCESS )
      return false;
    instance->learned = nlearn;
    return true;
  }

#ifdef MG_HR_PROBE
  // The --hel_recycling warm-up probe (make HRPROBE=1: built and run at generation
  // time, see madmatrix/hel_recycling_filter.py) bakes the helicity rows it finds
  // into the recycled code, and a row it misses is computed without recycling at
  // run time (hr_unbaked_row). So it chooses at initialization, on RAMBO points
  // that cover the energies and the frames of a run, and not on the events of
  // check_sa (one energy, the centre-of-mass frame): up to max( 1500 GeV, twice the
  // sum of the masses ), boosted by up to 2 units of rapidity when an incoming
  // parton comes from a PDF (or from the photon flux of a lepton). It chooses on
  // those points only: sigmaKin_setGoodHel prints the rows and the vanishing
  // amplitudes at every choice, the latter as seen so far, and the exporter takes
  // the union of what it prints.
  constexpr bool has_pdf_beams()
  {
    if( ProcessData::npari != 2 ) return false;
    for( int iflav = 0; iflav < ProcessData::nmaxflavor; ++iflav )
      for( int ipar = 0; ipar < ProcessData::npari; ++ipar )
      {
        const int pdg = ProcessData::flavorPDGs[iflav][ipar];
        const int apdg = pdg < 0 ? -pdg : pdg;
        if( ( apdg >= 1 && apdg <= 6 ) || apdg == 21 || apdg == 22 ) return true;
      }
    return false;
  }

  void choose_good_helicities_for_probe( UmamiInstance* instance )
  {
    double mtotal = 0;
    for( fptype mass : instance->process.getMasses() ) mtotal += mass;
    // MG_HR_GENERIC_FRAME: the run evaluates the matrix element in a frame whose
    // beams are not along z (me_frame), where the amplitudes that vanish for beams
    // along z do not (hel_recycling_filter.py)
    const bool generic_frame = std::getenv( "MG_HR_GENERIC_FRAME" ) != nullptr;
    choose_good_helicities( instance, std::max( 1500., 2 * mtotal ), 0, true, has_pdf_beams() ? 2 : 0, generic_frame );
  }
#endif

}

extern "C"
{
  UmamiStatus umami_get_meta( UmamiMetaKey meta_key, void* result )
  {
    switch( meta_key )
    {
      case UMAMI_META_DEVICE:
      {
        UmamiDevice& device = *static_cast<UmamiDevice*>( result );
        device = UMAMI_DEVICE_CPU;
        break;
      }
      case UMAMI_META_PARTICLE_COUNT:
        *static_cast<int*>( result ) = ProcessData::npar;
        break;
      case UMAMI_META_DIAGRAM_COUNT:
        *static_cast<int*>( result ) = ProcessData::ndiagrams;
        break;
      case UMAMI_META_HELICITY_COUNT:
        *static_cast<int*>( result ) = ProcessData::ncomb;
        break;
      case UMAMI_META_COLOR_COUNT:
#ifdef MADMATRIX_NLO_BORN
        return nloBornMeta( meta_key, result );
#else
        return UMAMI_ERROR_UNSUPPORTED_META;
#endif
      case UMAMI_META_MASSES:
      {
        if( g_externalMasses.size() != (size_t)ProcessData::npar ) return UMAMI_ERROR_UNINITIALIZED_META;

        for( int ipar = 0; ipar < ProcessData::npar; ++ipar )
          static_cast<double*>( result )[ipar] = g_externalMasses[ipar];
        break;
      }
      case UMAMI_META_ABI_MAJOR_VERSION:
        *static_cast<int*>( result ) = UMAMI_MAJOR_VERSION;
        break;
      case UMAMI_META_ABI_MINOR_VERSION:
        *static_cast<int*>( result ) = UMAMI_MINOR_VERSION;
        break;
      case UMAMI_META_PROCESS_FINGERPRINT:
        *static_cast<const char**>( result ) = MADMATRIX_PROCESS_FINGERPRINT;
        break;
      case UMAMI_META_SQUARED_ORDER_COUNT:
        *static_cast<int*>( result ) = ProcessData::nsqampso;
        break;
#ifdef MADMATRIX_DUAL
      case UMAMI_META_PARAMETER_DERIVATIVES:
        *static_cast<int*>( result ) = 1;
        break;
#endif
      default:
#ifdef MADMATRIX_NLO_BORN
        if( orderMetadata( meta_key, result ) == UMAMI_SUCCESS ) return UMAMI_SUCCESS;
#ifdef MADMATRIX_EWSUDAKOV
        if( EWSudakov::meta( meta_key, result ) == UMAMI_SUCCESS ) return UMAMI_SUCCESS;
#endif
        return nloBornMeta( meta_key, result );
#else
        return orderMetadata( meta_key, result );
#endif
    }
    return UMAMI_SUCCESS;
  }

  UmamiStatus umami_supported_inputs( bool const** supported, int* count )
  {
    static const auto data = [] {
      std::array<bool, UMAMI_INPUT_KEY_COUNT> keys{};
      for( auto key : { UMAMI_IN_MOMENTA, UMAMI_IN_ALPHA_S, UMAMI_IN_FLAVOR_INDEX,
                        UMAMI_IN_RANDOM_COLOR, UMAMI_IN_RANDOM_HELICITY, UMAMI_IN_RANDOM_DIAGRAM,
                        UMAMI_IN_HELICITY_INDEX, UMAMI_IN_DIAGRAM_INDEX, UMAMI_IN_G_STRONG } )
        keys[key] = true;
      keys[UMAMI_IN_G_EW] = UmamiOrders::ewResolved;
#ifdef MADMATRIX_RUNNING_PROCESS
      keys[UMAMI_IN_G_STRONG_EXTRA_SCALE] = true;
#endif
      return keys;
    }();
    *supported = data.data();
    *count = UMAMI_INPUT_KEY_COUNT;
    return UMAMI_SUCCESS;
  }

  UmamiStatus umami_required_inputs( bool const** required, int* count )
  {
    // UMAMI_IN_G_STRONG_EXTRA_SCALE too is optional: without it, the parameters
    // that running.py evolves keep their param card values
    static const bool data[UMAMI_INPUT_KEY_COUNT] = { true }; // MOMENTA only
    *required = data;
    *count = UMAMI_INPUT_KEY_COUNT;
    return UMAMI_SUCCESS;
  }

  UmamiStatus umami_supported_outputs( bool const** supported, int* count )
  {
    static const auto data = [] {
      std::array<bool, UMAMI_OUTPUT_KEY_COUNT> keys{};
      for( auto key : { UMAMI_OUT_MATRIX_ELEMENT, UMAMI_OUT_DIAGRAM_AMP2,
                        UMAMI_OUT_COLOR_INDEX, UMAMI_OUT_HELICITY_INDEX, UMAMI_OUT_DIAGRAM_INDEX } )
        keys[key] = true;
      keys[UMAMI_OUT_SQUARED_ORDERS] = true;
#ifdef MADMATRIX_NLO_BORN
      for( auto key : { UMAMI_OUT_COLOR_CORRELATED, UMAMI_OUT_COLOR_FLOW_WEIGHTS, UMAMI_OUT_HELICITY_MATRIX_ELEMENTS,
                        UMAMI_OUT_HELICITY_FLIP, UMAMI_OUT_COLOR_AMPLITUDES } )
        keys[key] = nloBornOutput( key );
#endif
#ifdef MADMATRIX_DUAL
      for( auto key : { UMAMI_OUT_MATRIX_ELEMENT_DERIVATIVE, UMAMI_OUT_SQUARED_ORDERS_DERIVATIVE } )
        keys[key] = true;
#endif
#ifdef MADMATRIX_EWSUDAKOV
      keys[UMAMI_OUT_EW_SUDAKOV_DIAGONAL] = true;
      keys[UMAMI_OUT_EW_SUDAKOV_LO2] = true;
#ifdef MADMATRIX_DUAL
      keys[UMAMI_OUT_EW_SUDAKOV_DERIVATIVE] = true;
#else
      keys[UMAMI_OUT_EW_SUDAKOV_INTERFERENCE] = true;
#endif
#endif
      return keys;
    }();
    *supported = data.data();
    *count = UMAMI_OUTPUT_KEY_COUNT;
    return UMAMI_SUCCESS;
  }

  UmamiStatus umami_initialize( UmamiHandle* handle, char const* param_card_path )
  {
    std::unique_ptr<UmamiInstance> instance( new UmamiInstance() );
    instance->process.initProc( param_card_path );

    const std::vector<fptype>& masses = instance->process.getMasses();
    g_externalMasses.clear();
    for( const fptype& mass : masses ) g_externalMasses.push_back( static_cast<double>( mass ) );
    reset_good_helicities( instance.get() ); // keep_every_helicity
#ifdef MADMATRIX_EWSUDAKOV
    instance->sudakov = std::make_unique<EWSudakov>( instance->process.sharedModelParameters() );
#endif

#ifdef MG_HR_PROBE
    choose_good_helicities_for_probe( instance.get() );
#endif
    *handle = instance.release();
    return UMAMI_SUCCESS;
  }

  UmamiStatus umami_set_parameter(
    UmamiHandle handle,
    char const* name,
    double parameter_real,
    double parameter_imag )
  {
    UmamiInstance* instance = static_cast<UmamiInstance*>( handle );
#ifdef MADMATRIX_RUNNING_PROCESS
    // The constants of the evolution to the extra scale (RunningConstants)
    const int running_index = RunningConstants::index( name );
    if( running_index >= 0 )
      return instance->running.set( running_index, parameter_real ) ? UMAMI_SUCCESS : UMAMI_ERROR;
#endif
    // The run card bw_cutoff (the $-excluded propagator window). Per instance, like
    // the model parameters read by umami_initialize.
    if( std::string( name ) == "bwcutoff" )
    {
      instance->process.parameters().bwcutoff = parameter_real;
      return UMAMI_SUCCESS;
    }
    // Non-zero: the helicity choice of an interference |M|^2 keeps the helicity
    // sum as the |M|^2 (lower variance), and the chosen helicity is then not
    // meaningful (mg7 writes 9 in the LHE). Zero, the default: the madevent
    // convention, see umami_matrix_element. Per instance.
    if( std::string( name ) == "interference_helicity_summed" )
    {
      instance->summed_helicity = parameter_real != 0;
      return UMAMI_SUCCESS;
    }
    // The model parameters are the instance's own (those of its CPPProcess)
    if( !instance->process.modelParameters().setParameterByName( name, parameter_real, parameter_imag ) )
      return UMAMI_ERROR_UNKNOWN_PARAMETER;
    // sigmaKin() and friends read copies of the independent parameters/couplings
    // (cIPD/cIPC/cIPF/bsmIndepParam) and of the masses, not the model parameters
    // themselves, for performance; refresh them so that the override takes effect.
    instance->process.refreshIndependentParams();
    const std::vector<fptype>& masses = instance->process.getMasses();
    g_externalMasses.clear();
    for( const fptype& mass : masses ) g_externalMasses.push_back( static_cast<double>( mass ) );
    // A helicity may vanish with some parameters and not with others: choose again
    reset_good_helicities( instance );
#ifdef MADMATRIX_EWSUDAKOV
    instance->sudakov->refresh();
#endif
#ifdef MG_HR_PROBE
    choose_good_helicities_for_probe( instance );
#endif
    return UMAMI_SUCCESS;
  }

  UmamiStatus umami_get_parameter(
    UmamiHandle handle,
    char const* name,
    double* parameter_real,
    double* parameter_imag )
  {
#ifdef MADMATRIX_RUNNING_PROCESS
    const RunningConstants& running = static_cast<UmamiInstance*>( handle )->running;
    const int running_index = RunningConstants::index( name );
    if( running_index >= 0 )
    {
      if( !running.given[running_index] ) return UMAMI_ERROR;
      *parameter_real = running.value[running_index];
      if( parameter_imag ) *parameter_imag = 0.;
      return UMAMI_SUCCESS;
    }
#endif
    if( !static_cast<UmamiInstance*>( handle )->process.modelParameters().getParameterByName( name, parameter_real, parameter_imag ) )
      return UMAMI_ERROR_UNKNOWN_PARAMETER;
    return UMAMI_SUCCESS;
  }

  // Numbering of the outputs of a crossed call (crossing on, flavor index
  // K*nmaxflavor + flavor: row K of the crossing table in ProcessTables.h).
  // - UMAMI_OUT_HELICITY_INDEX is the crossed process's own helicity code,
  //   the one its --use_crossing=False output reports (selected_hel_code);
  //   UMAMI_IN_HELICITY_INDEX takes the same code (base_row_of_code).
  // - UMAMI_OUT_COLOR_INDEX, UMAMI_OUT_DIAGRAM_INDEX and UMAMI_OUT_DIAGRAM_AMP2
  //   number the colour flows and diagrams of the BASE subprocess (this P
  //   directory's). To read a flow on the crossed legs, input slot k is base
  //   leg xpinv_tab[K*npar+k], with colour and anticolour exchanged when
  //   xsgni_tab is -1 (the leg changed side). This is not the numbering of the
  //   --use_crossing=False output: two rows can serve the same flavours with
  //   different leg assignments, so one base flow is a different flow of the
  //   crossed process under each. `output mg7` decodes through the base this
  //   way (export_mg7.py, get_crossed_subprocess_info).
  UmamiStatus umami_matrix_element(
    UmamiHandle handle,
    size_t count,
    size_t stride,
    size_t offset,
    size_t input_count,
    UmamiInputKey const* input_keys,
    void const* const* inputs,
    size_t output_count,
    UmamiOutputKey const* output_keys,
    void* const* outputs )
  {
    const double* momenta_in = nullptr;
    const double* alpha_s_in = nullptr;
    const double* g_strong_in = nullptr;
    const double* g_ew_in = nullptr;
#ifdef MADMATRIX_RUNNING_PROCESS
    const double* g_extra_in = nullptr;
#endif
    const unsigned int* flavor_indices_in = nullptr;
    const double* random_color_in = nullptr;
    const double* random_helicity_in = nullptr;
    const double* random_diagram_in = nullptr;
    const int* helicity_in = nullptr;
    const int* diagram_in = nullptr;

    for( std::size_t i = 0; i < input_count; ++i )
    {
      const void* input = inputs[i];
      switch( input_keys[i] )
      {
        case UMAMI_IN_MOMENTA:
          momenta_in = static_cast<const double*>( input );
          break;
        case UMAMI_IN_ALPHA_S:
          alpha_s_in = static_cast<const double*>( input );
          break;
        case UMAMI_IN_G_EW:
          if( !UmamiOrders::ewResolved ) return UMAMI_ERROR_UNSUPPORTED_INPUT;
          g_ew_in = static_cast<const double*>( input );
          break;
        case UMAMI_IN_G_STRONG:
          g_strong_in = static_cast<const double*>( input );
          break;
#ifdef MADMATRIX_RUNNING_PROCESS
        case UMAMI_IN_G_STRONG_EXTRA_SCALE:
          g_extra_in = static_cast<const double*>( input );
          break;
#endif
        case UMAMI_IN_FLAVOR_INDEX:
          flavor_indices_in = static_cast<const unsigned int*>( input );
          break;
        case UMAMI_IN_RANDOM_COLOR:
          random_color_in = static_cast<const double*>( input );
          break;
        case UMAMI_IN_RANDOM_HELICITY:
          random_helicity_in = static_cast<const double*>( input );
          break;
        case UMAMI_IN_RANDOM_DIAGRAM:
          random_diagram_in = static_cast<const double*>( input );
          break;
        case UMAMI_IN_HELICITY_INDEX:
          helicity_in = static_cast<const int*>( input );
          break;
        case UMAMI_IN_DIAGRAM_INDEX:
          diagram_in = static_cast<const int*>( input );
          break;
        default:
          return UMAMI_ERROR_UNSUPPORTED_INPUT;
      }
    }
    if( !momenta_in ) return UMAMI_ERROR_MISSING_INPUT;
#ifdef MADMATRIX_RUNNING_PROCESS
    // The couplings use parameters that running.py evolves: to the extra scale of
    // each event when it is given, which needs the constants of the evolution;
    // otherwise they keep their param card values (the values at the scale of
    // their blocks), as the Fortran does where nothing sets the extra scale
    if( g_extra_in && !static_cast<UmamiInstance*>( handle )->running.ready() ) return UMAMI_ERROR;
#endif
    if( alpha_s_in && g_strong_in ) return UMAMI_ERROR;
    if( diagram_in )
    {
      for( std::size_t i_event = 0; i_event < count; ++i_event )
      {
        const int diagram = diagram_in[i_event + offset];
        if( diagram < -1 || ( diagram >= 0 &&
            ( static_cast<unsigned int>( diagram ) >= madmatrix::nchannels ||
              madmatrix::channel2iconfig[diagram] <= 0 ) ) ) return UMAMI_ERROR;
      }
    }
    // UMAMI_IN_HELICITY_INDEX: evaluate each event for the one helicity it is given, an index
    // into the full helicity table [0,ncomb) (the UMAMI_OUT_HELICITY_INDEX convention), instead
    // of summing over the helicities. The |M|^2 is then the contribution of that helicity to
    // the helicity-summed (and averaged) |M|^2, so that the sum over all ncomb helicities gives
    // back the |M|^2 without this input; UMAMI_OUT_HELICITY_INDEX returns the given helicity,
    // the color and diagram are chosen for it, and UMAMI_IN_RANDOM_HELICITY is not used.
    if( helicity_in )
    {
      for( std::size_t i_event = 0; i_event < count; ++i_event )
      {
        const int ihel = helicity_in[i_event + offset];
        if( ihel < 0 || ihel >= ProcessData::ncomb ) return UMAMI_ERROR;
      }
    }

    double* m2_out = nullptr;
    double* squared_orders_out = nullptr;
    double* amp2_out = nullptr;
    int* diagram_out = nullptr;
    int* color_out = nullptr;
    int* helicity_out = nullptr;
#ifdef MADMATRIX_DUAL
    double* derivative_out = nullptr;
    double* orders_derivative_out = nullptr;
#endif
#ifdef MADMATRIX_EWSUDAKOV
    EWSudakovOutputs sudakov_out;
#endif
#ifdef MADMATRIX_NLO_BORN
    NloBornOutputs born_out;
#endif
    for( std::size_t i = 0; i < output_count; ++i )
    {
      void* output = outputs[i];
      switch( output_keys[i] )
      {
        case UMAMI_OUT_MATRIX_ELEMENT:
          m2_out = static_cast<double*>( output );
          break;
        case UMAMI_OUT_SQUARED_ORDERS:
          squared_orders_out = static_cast<double*>( output );
          break;
        case UMAMI_OUT_DIAGRAM_AMP2:
          amp2_out = static_cast<double*>( output );
          break;
        case UMAMI_OUT_COLOR_INDEX:
          color_out = static_cast<int*>( output );
          break;
        case UMAMI_OUT_HELICITY_INDEX:
          helicity_out = static_cast<int*>( output );
          break;
        case UMAMI_OUT_DIAGRAM_INDEX:
          diagram_out = static_cast<int*>( output );
          break;
#ifdef MADMATRIX_NLO_BORN
        case UMAMI_OUT_COLOR_CORRELATED:
          // not that of an extra counterterm (no colour correlations)
          if( !nloBornOutput( UMAMI_OUT_COLOR_CORRELATED ) ) return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
          born_out.correlated = static_cast<double*>( output );
          break;
        case UMAMI_OUT_COLOR_FLOW_WEIGHTS:
          born_out.flows = static_cast<double*>( output );
          break;
        case UMAMI_OUT_HELICITY_MATRIX_ELEMENTS:
          born_out.helicities = static_cast<double*>( output );
          break;
        case UMAMI_OUT_HELICITY_FLIP:
          born_out.flip = static_cast<double*>( output );
          break;
        case UMAMI_OUT_COLOR_AMPLITUDES:
          born_out.amplitudes = static_cast<double*>( output );
          break;
#endif
#ifdef MADMATRIX_DUAL
        case UMAMI_OUT_MATRIX_ELEMENT_DERIVATIVE:
          derivative_out = static_cast<double*>( output );
          break;
        case UMAMI_OUT_SQUARED_ORDERS_DERIVATIVE:
          orders_derivative_out = static_cast<double*>( output );
          break;
#endif
#ifdef MADMATRIX_EWSUDAKOV
        case UMAMI_OUT_EW_SUDAKOV_DIAGONAL:
          sudakov_out.diagonal = static_cast<double*>( output );
          break;
        case UMAMI_OUT_EW_SUDAKOV_LO2:
          sudakov_out.lo2 = static_cast<double*>( output );
          break;
#ifdef MADMATRIX_DUAL
        case UMAMI_OUT_EW_SUDAKOV_DERIVATIVE:
          sudakov_out.derivative = static_cast<double*>( output );
          break;
#else
        case UMAMI_OUT_EW_SUDAKOV_INTERFERENCE:
          sudakov_out.interference = static_cast<double*>( output );
          break;
#endif
#endif
        default:
          return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
      }
    }
#ifdef MADMATRIX_NLO_BORN
    // A call for an NLO Born output (NloBorn.h) gets every output from NloBorn.cc:
    // sums over the helicities, colours and diagrams, none of them chosen or given.
    // So does one for the EW Sudakov outputs, which EWSudakov.cc computes.
#ifdef MADMATRIX_EWSUDAKOV
    const bool born_outputs = born_out.born() || sudakov_out.any();
#else
    const bool born_outputs = born_out.born();
#endif
    if( born_outputs )
    {
      if( helicity_in || diagram_in || random_color_in || random_helicity_in || random_diagram_in )
        return UMAMI_ERROR_UNSUPPORTED_INPUT;
      if( color_out || helicity_out || diagram_out ) return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
      born_out.matrix_element = m2_out;
      born_out.squared_orders = squared_orders_out;
      born_out.diagram_amp2 = amp2_out;
    }
#else
    constexpr bool born_outputs = false;
#endif

    const double reference_ew = g_ew_in && UmamiOrders::hasQED ? static_cast<UmamiInstance*>( handle )->process.modelParameters().ewReference() : 1.;
    if( g_ew_in && !( reference_ew > 0. ) ) return UMAMI_ERROR_UNSUPPORTED_INPUT;
    if( count == 0 ) return UMAMI_SUCCESS;
    // The component API rejects invalid rows. Ordinary matrix-element calls
    // keep the kernel's per-event sentinel for IDs outside the crossing table.
#ifdef MADMATRIX_DUAL
    if( ( squared_orders_out || orders_derivative_out || born_outputs ) && flavor_indices_in )
#else
    if( ( squared_orders_out || born_outputs ) && flavor_indices_in )
#endif
      for( std::size_t event = 0; event < count; ++event )
        if( flavor_indices_in[event + offset] >= ProcessTables::ncross * ProcessData::nmaxflavor ) return UMAMI_ERROR;
    // Components retain their physical helicity sum; the separate signed
    // interference-helicity estimator has no all-component output contract.
    // A change of relative order weights also changes sampling probabilities.
    if( !born_outputs && g_ew_in && ProcessData::nampso > 1 &&
        ( amp2_out || diagram_out || color_out || ( helicity_out && !helicity_in ) ) )
      return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
    if( ( squared_orders_out || g_ew_in ) && ProcessData::nampso > 1 && random_helicity_in &&
        !helicity_in && !static_cast<UmamiInstance*>( handle )->summed_helicity )
      return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
#ifdef MADMATRIX_DUAL
#ifdef MADMATRIX_EWSUDAKOV
    if( derivative_out || orders_derivative_out || sudakov_out.derivative )
#else
    if( derivative_out || orders_derivative_out )
#endif
    {
      // NloBorn.cc returns the values of its outputs only
      if( born_outputs && ( derivative_out || orders_derivative_out ) ) return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
      UmamiInstance* seeded = static_cast<UmamiInstance*>( handle );
      if( !derivative_defined( seeded ) ) return UMAMI_ERROR;
      // UMAMI_IN_G_EW replaces the electric coupling of the card by the caller's, whose
      // dependence on the parameters is not known here
      if( g_ew_in ) return UMAMI_ERROR_UNSUPPORTED_INPUT;
      // the signed helicity estimator of an interference is not the helicity sum
      if( ProcessData::nampso > 1 && random_helicity_in && !helicity_in && !seeded->summed_helicity )
        return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
    }
#endif
    constexpr std::size_t vector_size = MemoryAccessMomentaBase::neppM;
    // The kernels run on one SIMD page of events at a time (neppM == neppV events,
    // a single event for the scalar backend), and on two pages at a time in mixed
    // precision (double amplitudes, float colour algebra): the batch is rounded up
    // to that, and no further. Every extra event is computed for nothing: a call
    // with one event used to evaluate two of them on the scalar backend.
    constexpr std::size_t page_size2 = vector_size;
    std::vector<std::size_t> permutation;
    std::size_t rounded_count;

    // The SIMD grouping key is the REDUCED flavor (id % nmaxflavor), not the
    // full extended flavorID. The extended id encodes both a reduced flavor and
    // a crossing (id = cross*nmaxflavor + flavor). calculate_jamps only requires
    // the reduced flavor to be constant across a SIMD vector (the wavefunction
    // flavor is read once per vector); the crossing is applied per event by the
    // momentum gather, so one vector may legitimately mix crossings. Indexing
    // the grouping arrays by the full id (as an earlier version did) overflowed
    // them whenever a crossing was present (id >= nmaxflavor), corrupting the
    // stack and crashing (SIGABRT/SIGSEGV).
    constexpr std::size_t flavor_count = ProcessData::nmaxflavor;
    HostBufferBase<unsigned int, false> flavor_indices( ((count + page_size2 - 1) / page_size2 + flavor_count) * page_size2 );
    bool sort_flavors = vector_size > 1 && flavor_count > 1 && flavor_indices_in;
    if ( sort_flavors )
    {
      permutation.resize(count);
      std::size_t voffset = 0;
      std::size_t vector_indices[flavor_count] = {};
      std::size_t vector_counts[flavor_count] = {};
      // determine permutation of inputs such that all entries in a SIMD vector
      // share the same reduced flavor (they may still carry different crossings)
      for( std::size_t i_event = 0; i_event < count; ++i_event )
      {
        unsigned int flav = flavor_indices_in[i_event + offset];
        unsigned int rflav = flav % (unsigned int)ProcessData::nmaxflavor;
        auto& vcount = vector_counts[rflav];
        auto& vindex = vector_indices[rflav];
        if ( vcount == 0 )
        {
          vindex = voffset * page_size2;
          // no pre-fill: a padding lane copies the first event of its page,
          // extended id included (see the lane loop below)
          voffset += 1;
        }
        permutation[i_event] = vindex + vcount;
        vcount = (vcount + 1) % page_size2;
      }
      rounded_count = voffset * page_size2;
    } else {
      rounded_count = ( count + page_size2 - 1 ) / page_size2 * page_size2;
    }

    HostBufferBase<fptype_momenta, false> momenta( rounded_count * ProcessData::npar * 4 );
    HostBufferBase<fptype, false> couplings( rounded_count * madmatrix::Parameters_dependentCouplings::ndcoup * 2 );
    HostBufferBase<fptype, false> g_s( rounded_count );
    HostBufferBase<fptype, false> helicity_random( rounded_count );
    HostBufferBase<fptype, false> color_random( rounded_count );
    HostBufferBase<fptype, false> diagram_random( rounded_count );
    HostBufferBase<fptype, false> matrix_elements( rounded_count );
#ifdef MADMATRIX_DUAL
    const bool capture_squared_orders = !born_outputs && ( squared_orders_out || orders_derivative_out || g_ew_in ) && ProcessData::nampso > 1;
#else
    const bool capture_squared_orders = !born_outputs && ( squared_orders_out || g_ew_in ) && ProcessData::nampso > 1;
#endif
    HostBufferBase<fptype, false> squared_orders(
      capture_squared_orders ? rounded_count * ProcessData::nsqampso : 0 );
    HostBufferBase<unsigned int, false> diagram_index( rounded_count );
    HostBufferBase<unsigned int, false> diagram_given( rounded_count );
    HostBufferBase<fptype_amp, false> numerators( rounded_count * ProcessData::ndiagrams );
    HostBufferBase<fptype_amp, false> denominators( rounded_count );
    HostBufferBase<int, false> helicity_index( rounded_count );
    HostBufferBase<int, false> color_index( rounded_count );
    HostBufferBase<int, false> helicity_given( rounded_count ); // as the other inputs, the padding lanes copy their source event
    // The input event of each lane. The padding lanes, which complete the last page
    // of a flavor, are copies of the first event of their page, as on GPUs. Left at
    // zero (momenta and g_s), they evaluated to nan, and the good-helicity filter of
    // the first call (a helicity is kept if its |M|^2 is not 0 for one of its first
    // events) took that for a non-zero value whenever a padding lane was among
    // them, as in a first call with a single event: every helicity was then kept
    // for the rest of the run, the vanishing ones of a q q~ initial state included.
    std::vector<std::size_t> source( rounded_count, count );
    for( std::size_t i_event = 0; i_event < count; ++i_event )
    {
      source[sort_flavors ? permutation[i_event] : i_event] = i_event;
    }
    for( std::size_t lane = 0; lane < rounded_count; ++lane )
    {
      // a page is opened by an event, so its first lane is never padding
      if( source[lane] == count ) source[lane] = source[lane - lane % page_size2];
    }
    for( std::size_t lane = 0; lane < rounded_count; ++lane )
    {
      const std::size_t i_event = source[lane];
      transpose_momenta( &momenta_in[offset], momenta.data(), i_event, lane, stride );
      helicity_random[lane] = random_helicity_in ? random_helicity_in[i_event + offset] : 0.5;
      color_random[lane] = random_color_in ? random_color_in[i_event + offset] : 0.5;
      diagram_random[lane] = random_diagram_in ? random_diagram_in[i_event + offset] : 0.5;
      // UMAMI uses zero-based diagram indices; the kernels use one-based indices,
      // with zero requesting the usual sampling for this event.
      if( diagram_in ) diagram_given[lane] = diagram_in[i_event + offset] + 1;
      g_s[lane] = g_strong_in ? g_strong_in[i_event + offset]
        : ( alpha_s_in ? sqrt( 4 * M_PI * alpha_s_in[i_event + offset] ) : 1.2177157847767195 );
      flavor_indices[lane] = flavor_indices_in ? flavor_indices_in[i_event + offset] : 0;
      if( helicity_in ) helicity_given[lane] = helicity_in[i_event + offset];
    }
    UmamiInstance* instance = static_cast<UmamiInstance*>( handle );
    ProcessParameters& params = instance->process.parameters();
#ifdef MADMATRIX_RUNNING_PROCESS
    HostBufferBase<fptype, false> running( g_extra_in ? rounded_count * madmatrix::Parameters_dependentCouplings::nrunning : 0 );
    if( g_extra_in && !evolveRunning( instance->running, instance->process.modelParameters(), &g_extra_in[offset], source.data(), rounded_count, running.data() ) )
      return UMAMI_ERROR;
    computeDependentCouplings( params, g_s.data(), couplings.data(), rounded_count, g_extra_in ? running.data() : nullptr );
#else
    computeDependentCouplings( params, g_s.data(), couplings.data(), rounded_count );
#endif

#ifdef MADMATRIX_EWSUDAKOV
    if( sudakov_out.any() )
    {
      instance->sudakov->evaluate( params, momenta.data(), couplings.data(), flavor_indices.data(), rounded_count,
                                   sort_flavors ? permutation.data() : nullptr, count, stride, offset,
                                   g_ew_in, reference_ew, sudakov_out );
      // the Born outputs of the call, if there are some, need the good helicities
      if( !born_out.any() ) return UMAMI_SUCCESS;
    }
#endif

    // A selected total can vanish while individual orders remain nonzero.
    // Component requests (including EW reweighting) and the NLO Born outputs,
    // which hold every order, need the complete sum.
    if( ( capture_squared_orders || ( born_outputs && ProcessData::nampso > 1 ) ) && count > 0 )
    {
      // A recycling table can have omitted amplitudes at helicities that
      // vanished in its selected total. Component evaluations already use the
      // plain code; keep it for later total-only requests on this instance too.
      params.hrStale = true;
      instance->keep_every_helicity = true;
      // A cached helicity choice may have been installed since the last call.
      keep_all_helicities( instance );
    }
    if( instance->learned < nlearn && count > 0 )
    {
      if( instance->keep_every_helicity )
        keep_all_helicities( instance );
      else
      {
        const std::size_t scanned = learn_good_helicities(
          instance,
          momenta.data(),
          couplings.data(),
          flavor_indices.data(),
          matrix_elements.data(),
          numerators.data(),
          denominators.data(),
          rounded_count );
        // the events among them, not the padding lanes (copies of the event that opens their page)
        for( std::size_t lane = 0; lane < scanned; ++lane )
          if( lane % page_size2 == 0 || source[lane] != source[lane - lane % page_size2] ) ++instance->learned;
      }
    }

#ifdef MADMATRIX_NLO_BORN
    if( born_outputs )
    {
      nloBornEvaluate( params, momenta.data(), couplings.data(), flavor_indices.data(),
                       numerators.data(), denominators.data(), rounded_count,
                       sort_flavors ? permutation.data() : nullptr, count, stride, offset,
                       g_ew_in, reference_ew, born_out );
      return UMAMI_SUCCESS;
    }
#endif
    if( capture_squared_orders )
      std::fill( squared_orders.data(), squared_orders.data() + rounded_count * ProcessData::nsqampso, fptype( 0 ) );

    sigmaKin(
      params,
      momenta.data(),
      couplings.data(),
      flavor_indices.data(),
      helicity_random.data(),
      color_random.data(),
      diagram_in ? diagram_given.data() : nullptr,
      diagram_random.data(),
      matrix_elements.data(),
      helicity_index.data(),
      color_index.data(),
      numerators.data(),
      denominators.data(),
      diagram_index.data(),
      false,
      rounded_count,
      // a caller drawing the helicity (event generation) gets the madevent convention for
      // an interference |M|^2, see select_helicity_signed, unless the instance was asked
      // to keep the helicity sum (interference_helicity_summed); without the random number
      // the |M|^2 stays the helicity sum (systematics re-evaluation, standalone checks)
      random_helicity_in != nullptr && !instance->summed_helicity,
      helicity_in ? helicity_given.data() : nullptr,
      capture_squared_orders ? squared_orders.data() : nullptr,
      rounded_count );

    if( squared_orders_out || g_ew_in )
    {
      for( std::size_t event = 0; event < count; ++event )
      {
        const std::size_t lane = sort_flavors ? permutation[event] : event;
        double selected_total = 0.;
        for( int iso = 0; iso < ProcessData::nsqampso; ++iso )
        {
          double component = static_cast<double>( capture_squared_orders ? squared_orders[iso * rounded_count + lane]
                                                                         : matrix_elements[lane] );
          if( g_ew_in && UmamiOrders::qed[iso] )
            component *= std::pow( g_ew_in[offset + event] / reference_ew, UmamiOrders::qed[iso] );
          if( squared_orders_out ) squared_orders_out[iso * stride + offset + event] = component;
          if( UmamiOrders::selected[iso] ) selected_total += component;
        }
        if( g_ew_in && m2_out ) m2_out[event + offset] = selected_total;
      }
    }

#ifdef MADMATRIX_DUAL
    for( std::size_t event = 0; event < count; ++event )
    {
      const std::size_t lane = sort_flavors ? permutation[event] : event;
      if( derivative_out ) derivative_out[offset + event] = static_cast<double>( matrix_elements[lane].tan() );
      if( orders_derivative_out )
        for( int iso = 0; iso < ProcessData::nsqampso; ++iso )
          orders_derivative_out[iso * stride + offset + event] =
            static_cast<double>( ( capture_squared_orders ? squared_orders[iso * rounded_count + lane] : matrix_elements[lane] ).tan() );
    }
#endif

    if ( sort_flavors )
    {
      for( std::size_t i_event = 0; i_event < count; ++i_event )
      {
        std::size_t i_sorted = permutation[i_event];
        std::size_t page_size = MemoryAccessMomentaBase::neppM;
        std::size_t i_page = i_sorted / page_size;
        std::size_t i_vector = i_sorted % page_size; // vector lane

        const fptype_amp denominator = denominators[i_sorted];
        if( m2_out && !g_ew_in )
        {
          m2_out[i_event + offset] = static_cast<double>( matrix_elements[i_sorted] );
        }
        if( amp2_out != nullptr )
        {
          for( std::size_t i_diag = 0; i_diag < ProcessData::ndiagrams; ++i_diag )
          {
            amp2_out[stride * i_diag + i_event + offset] = channel_amp2( numerators[i_page * page_size * ProcessData::ndiagrams + i_diag * page_size + i_vector], denominator );
          }
        }
        if( diagram_out != nullptr )
        {
          diagram_out[i_event + offset] = diagram_index[i_sorted] - 1;
        }
        if( color_out != nullptr )
        {
          color_out[i_event + offset] = color_index[i_sorted] - 1;
        }
        if( helicity_out != nullptr )
        {
          helicity_out[i_event + offset] = helicity_index[i_sorted] - 1;
        }
      }
    } else {
      std::size_t page_size = MemoryAccessMomentaBase::neppM;
      for( std::size_t i_event = 0; i_event < count; ++i_event )
      {
        std::size_t i_page = i_event / page_size;
        std::size_t i_vector = i_event % page_size;

        const fptype_amp denominator = denominators[i_event];
        if( m2_out && !g_ew_in )
        {
          m2_out[i_event + offset] = static_cast<double>( matrix_elements[i_event] );
        }
        if( amp2_out != nullptr )
        {
          for( std::size_t i_diag = 0; i_diag < ProcessData::ndiagrams; ++i_diag )
          {
            amp2_out[stride * i_diag + i_event + offset] = channel_amp2( numerators[i_page * page_size * ProcessData::ndiagrams + i_diag * page_size + i_vector], denominator );
          }
        }
        if( diagram_out != nullptr )
        {
          diagram_out[i_event + offset] = diagram_index[i_event] - 1;
        }
        if( color_out != nullptr )
        {
          color_out[i_event + offset] = color_index[i_event] - 1;
        }
        if( helicity_out != nullptr )
        {
          helicity_out[i_event + offset] = helicity_index[i_event] - 1;
        }
      }
    }
    return UMAMI_SUCCESS;
  }

#ifdef MADMATRIX_DUAL
  // The derivatives of the matrix element (DUAL=1, see dev/notes/madmatrix_dual_numbers.md
  // and UMAMI_META_PARAMETER_DERIVATIVES).
  //
  // One evaluation gives the matrix element and its derivative along one direction in the
  // parameters that umami_set_parameter sets, at fixed momenta and fixed strong coupling:
  //   sum_i t_i d/dp_i, with t_i the value given here for the parameter p_i (0 for the others).
  // Every parameter and coupling the model derives from the p_i follows. The direction
  // belongs to the instance, as the parameters do, and is kept when they change. As a
  // parameter does, it decides which helicities contribute: they are chosen again.
  //
  // The outputs UMAMI_OUT_MATRIX_ELEMENT_DERIVATIVE and UMAMI_OUT_SQUARED_ORDERS_DERIVATIVE
  // of umami_matrix_element are those derivatives; with UMAMI_IN_HELICITY_INDEX they are those
  // of the helicity of each event. Not with UMAMI_IN_G_EW, nor, for an interference of split
  // orders, with UMAMI_IN_RANDOM_HELICITY (unless interference_helicity_summed). UMAMI_ERROR
  // where the derivative is not defined (derivative_defined).
  UmamiStatus umami_set_parameter_derivative( UmamiHandle handle, char const* name, double derivative )
  {
    UmamiInstance* instance = static_cast<UmamiInstance*>( handle );
    if( !instance->process.modelParameters().setDerivativeByName( name, derivative ) )
      return UMAMI_ERROR_UNKNOWN_PARAMETER;
    instance->process.refreshIndependentParams();
    reset_good_helicities( instance );
#ifdef MADMATRIX_EWSUDAKOV
    instance->sudakov->refresh();
#endif
    return UMAMI_SUCCESS;
  }

  // A madmatrix extension, not part of UMAMI: the derivative of any parameter or coupling
  // umami_get_parameter knows along that direction
  UmamiStatus madmatrix_get_parameter_derivative(
    UmamiHandle handle,
    char const* name,
    double* derivative_real,
    double* derivative_imag )
  {
    if( !static_cast<UmamiInstance*>( handle )->process.modelParameters().getDerivativeByName( name, derivative_real, derivative_imag ) )
      return UMAMI_ERROR_UNKNOWN_PARAMETER;
    return UMAMI_SUCCESS;
  }
#endif

  UmamiStatus umami_free( UmamiHandle handle )
  {
    delete static_cast<UmamiInstance*>( handle );
    return UMAMI_SUCCESS;
  }

  // A madmatrix extension, not part of UMAMI: the number of rows in the one
  // good-helicity list of an instance, shared by every flavor and crossing (see
  // nlearn): 0 before its first umami_matrix_element call, and while it is still
  // choosing, the rows that contribute to the events it has looked at so far. It
  // counts both rows of a C-parity pair even when the helicity loop runs only one
  // of them, so every backend gives the same number.
  int madmatrix_good_helicity_count( UmamiHandle handle )
  {
    return static_cast<UmamiInstance*>( handle )->process.parameters().nGoodHelRows;
  }

  // A madmatrix extension, not part of UMAMI: choose the good helicities of an
  // instance at once, on nlearn RAMBO points of a collider of centre-of-mass energy
  // sqrt_s, whose frame moves at `rapidity` along the beams, the partonic energy and
  // frame varying with `spread` (beams with PDFs, ISR or beamstrahlung), see
  // choose_good_helicities. They are kept until umami_set_parameter changes a
  // parameter. mg7 chooses so, from its cards, on a CPU build, and gives the choice
  // to the libraries of the run (madmatrix_get_helicity_choice,
  // madmatrix_set_helicity_choice): the same for every thread, device and run.
  // With crossing, every row of the crossing table is scanned, each on points of
  // its own masses (scan_points). Where the process has no phase space at all (a
  // decay below threshold), every helicity is kept. UMAMI_ERROR where it has some
  // but the points do not reach it (the collider is below its threshold, RAMBO did
  // not converge); the first events choose then.
  UmamiStatus madmatrix_choose_good_helicities( UmamiHandle handle, double sqrt_s, double rapidity, int spread )
  {
    UmamiInstance* instance = static_cast<UmamiInstance*>( handle );
    return choose_good_helicities( instance, sqrt_s, rapidity, spread != 0, spread != 0 ? -1. : 0. ) ? UMAMI_SUCCESS : UMAMI_ERROR;
  }

  // A madmatrix extension, not part of UMAMI: the good helicities an instance has
  // chosen, as madmatrix_set_helicity_choice takes them: choice[0] is a set of
  // flags -- 1 if --hel_recycling has to use the plain code (hr_check_stale,
  // SigmaKin.cc), 2 if the C-parity dedup holds (params.csymOk: every good row is
  // paired with its mirror, of the same |M|^2 at every scan point), 4 if the rows
  // of each flavor follow (a flavor-merged process where a flavor has fewer
  // rows than the others) -- then the rows of the helicity table that are kept,
  // then (flag 4) ncomb * ( 1 + iflavor ) + ihel for every
  // row ihel of flavor iflavor (ProcessParameters::goodHelFlavor). Returns the size
  // of the choice, written if it is at most `capacity`, or -1 while the instance is
  // still choosing.
  int madmatrix_get_helicity_choice( UmamiHandle handle, int* choice, int capacity )
  {
    UmamiInstance* instance = static_cast<UmamiInstance*>( handle );
    if( instance->learned < nlearn ) return -1;
    // the rows of each flavor only where one of them has fewer than the union:
    // otherwise they carry nothing, and the choice is that of a single list
    bool by_flavor = false;
    if( instance->good_hel_by_flavor && ProcessData::nmaxflavor > 1 )
      for( int i = 0; i < ProcessData::nmaxflavor * ProcessData::ncomb; i++ )
        if( instance->good_hel[i % ProcessData::ncomb] && !instance->good_hel_flavor[i] ) by_flavor = true;
    int size = 1;
    for( bool good : instance->good_hel ) size += good ? 1 : 0;
    if( by_flavor )
      for( int i = 0; i < ProcessData::nmaxflavor * ProcessData::ncomb; i++ )
        size += instance->good_hel_flavor[i] && instance->good_hel[i % ProcessData::ncomb] ? 1 : 0;
    if( choice != nullptr && size <= capacity )
    {
      int k = 0;
      const ProcessParameters& params = instance->process.parameters();
      choice[k++] = ( params.hrStale ? 1 : 0 ) | ( params.csymOk ? 2 : 0 ) | ( by_flavor ? 4 : 0 );
      for( int ihel = 0; ihel < ProcessData::ncomb; ihel++ )
        if( instance->good_hel[ihel] ) choice[k++] = ihel;
      if( by_flavor )
        for( int i = 0; i < ProcessData::nmaxflavor * ProcessData::ncomb; i++ )
          if( instance->good_hel_flavor[i] && instance->good_hel[i % ProcessData::ncomb] ) choice[k++] = ProcessData::ncomb + i;
    }
    return size;
  }

  // A madmatrix extension, not part of UMAMI: give an instance the good helicities
  // that madmatrix_get_helicity_choice wrote for an instance of this process with
  // the same parameters, of this build or of another (backend, precision). They are
  // kept until umami_set_parameter changes a parameter; the instance then chooses
  // on its first events again. The C-parity flag is the verdict of the scan that
  // made the choice, which this instance has not run (the dedup is off without
  // one, see sigmaKin_setGoodHel). UMAMI_ERROR, and nothing changes, if the choice
  // does not fit the helicities of this process.
  UmamiStatus madmatrix_set_helicity_choice( UmamiHandle handle, const int* choice, int size )
  {
    UmamiInstance* instance = static_cast<UmamiInstance*>( handle );
    if( choice == nullptr || size < 1 ) return UMAMI_ERROR;
#ifdef MADMATRIX_DUAL
    // the choice of another instance did not look at the derivative along the direction of this one
    return UMAMI_ERROR;
#endif
    // flag 4: the rows of each flavor follow, as ncomb * ( 1 + iflavor ) + ihel
    const bool by_flavor = ( choice[0] & 4 ) != 0;
    const int nvalue = by_flavor ? ProcessData::ncomb * ( 1 + ProcessData::nmaxflavor ) : ProcessData::ncomb;
    for( int k = 1; k < size; ++k )
      if( choice[k] < 0 || choice[k] >= nvalue ) return UMAMI_ERROR;
    for( bool& good : instance->good_hel ) good = false;
    for( bool& good : instance->good_hel_flavor ) good = false;
    for( int k = 1; k < size; ++k )
    {
      if( choice[k] < ProcessData::ncomb )
        instance->good_hel[choice[k]] = true;
      else
        instance->good_hel_flavor[choice[k] - ProcessData::ncomb] = true;
    }
    instance->good_hel_by_flavor = by_flavor;
    instance->learned = nlearn;
    ProcessParameters& params = instance->process.parameters();
    params.hrStale = ( choice[0] & 1 ) != 0;
    instance->csym_bad = ( choice[0] & 2 ) == 0;
    sigmaKin_setCsymVerdict( instance->csym_bad );
    sigmaKin_setGoodHel( params, instance->good_hel, by_flavor ? instance->good_hel_flavor : nullptr );
    return UMAMI_SUCCESS;
  }
}

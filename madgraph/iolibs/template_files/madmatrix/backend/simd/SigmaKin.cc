// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Feb 2026.
//
// Backend-owned driver: sigmaKin, calculate_jamps, good-helicity filtering.
// The diagram/vertex-call sequence (helas_calls) is process-specific and
// lives in the P1-generated EvaluateDiagrams.inc, #include'd below.
//
// The parameters of the process (cIPD/cIPC/cIPF/bsmIndepParam, the good
// helicities) are an argument of every function here (ProcessParameters.h):
// they belong to the CPPProcess, and so to the UMAMI instance, evaluated.

#include "SigmaKin.h"

#include "ProcessParameters.h"

#include "CPPProcess.h" // ProcessData.h, Parameters.h, HelAmps_<model>.h transitively
#include "ProcessTables.h"
#if __has_include( "RunningBlocks.h" )
#include "RunningBlocks.h" // defines MADMATRIX_RUNNING_PROCESS
#endif
#include "CrossingBlend.h" // xblend, for the crossed externals

#include "MemoryAccessAmplitudes.h"
#include "MemoryAccessChannelIds.h"
#include "MemoryAccessCouplings.h"
#include "MemoryAccessCouplingsFixed.h"
#include "MemoryAccessDenominators.h"
#include "MemoryAccessGs.h"
#include "MemoryAccessIflavorVec.h"
#include "MemoryAccessMatrixElements.h"
#include "MemoryAccessMomenta.h"
#include "MemoryAccessNumerators.h"
#include "MemoryAccessWavefunctions.h"
#include "ColorData.h"       // for shouldUseBlas/madmatrix::nchannels/channel2iconfig/icolamp/nconfigSDE
#include "color_sum.h"       // for color_sum_cpu/color_sum_cpu_blas
#include "MadMatrixConfig.h"

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdlib> // for std::abort (crossing guard in EvaluateDiagrams.inc)
#include <cmath>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <type_traits>
#include <vector>

// FPTYPE=dd: plain matrix element. The recycled build skips the amplitudes the FP64
// warm-up judged vanishing, an error of up to ~1e-14 on a double-double result.
// DUAL=1: the same, as the warm-up did not look at the derivative of what it skips.
#if __has_include( "HelRecycling.inc" ) and !defined MG_HR_PROBE and !defined MADMATRIX_DOUBLEDOUBLE and !defined MADMATRIX_DUAL
#define MADMATRIX_HR_BUILD 1
#include "HelRecyclingScratch.h" // --hel_recycling: the per-thread tables, shared by the subprocess libraries
#endif

namespace madmatrix
{
  using namespace ProcessData;
  using namespace ProcessTables;
  using Parameters_dependentCouplings::ndcoup;   // #couplings that vary event by event (depend on running alphas QCD)
  using Parameters_independentCouplings::nicoup; // #couplings that are fixed for all events (do not depend on running alphas QCD)

  // The number of SIMD vectors of events processed by calculate_jamps
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
  constexpr int nParity = 2;
#else
  constexpr int nParity = 1;
#endif

  // ncolor_flow (unlike ncolor) is not in ProcessData.h: the color sum can run
  // on a smaller (DDM) basis than the color flow probabilities do, so this stays
  // a CPPProcess-generated constant (see process_class.inc/set_color_flow_lines_cpp).
  constexpr int ncolor_flow = CPPProcess::ncolor_flow;

  // The helicity and flavor tables of the process (ProcessData.h), which are the
  // same for every CPPProcess
  static constexpr const short ( &cHel )[ncomb][npar] = tHel;
  static constexpr const short ( &cFlavors )[nmaxflavor][npar] = tFlavors;

  //--------------------------------------------------------------------------
  // Crossing symmetry (ProcessTables::use_crossing, from --use_crossing).
  // An event's flavor index is then the EXTENDED id K*nmaxflavor + flav:
  // flav picks the flavor combination as usual (and is constant across a SIMD
  // page, see umami.cc), while the crossing-table row K may differ from lane
  // to lane. calculate_jamps permutes each lane's momenta into the base slot
  // order (the preamble of EvaluateDiagrams.inc) and evaluates, in every lane,
  // the SAME helicity row of the base table: a leg that changed side is fed
  // the opposite helicity (with its NSF flag, see _crossing_external_block),
  // which is the same all-outgoing configuration. The crossed amplitude being
  // the analytic continuation of the base one, the crossings share their zero
  // rows, so ONE good-helicity list (params.goodHel) serves every lane: the scan
  // below takes the union over the crossings this ME records, which only
  // differs from the base's own by the frame-dependent rows of a massive leg.

  // C-parity good-helicity de-duplication. Two helicity rows that are exact
  // mirrors (every helicity negated) give an identical |M|^2 under a parity/C
  // conserving amplitude, so only one of the two need ever be computed: the
  // good-helicity list is REDUCED to the lower-index representative of each
  // C-pair, every representative is counted twice, and the event-by-event
  // helicity choice returns the representative or its cFlip partner at equal
  // rate. That halves the sigmaKin trip count and the calculate_jamps + colour
  // sum calls. The verdict is taken in the (serial) good-helicity scan, so
  // sigmaKin only ever reads these tables and stays thread-safe. It is
  // all-or-nothing: one unpaired good row or one mismatched pair turns it off.
  // With crossing the pairing is the same for every crossing (each evaluates
  // the base row, so the mirror of a row is the base mirror), and the scan
  // tests every crossing: one verdict for all of them.
  // The verdict (params.csymOk) belongs to the parameters of each CPPProcess,
  // as the good helicities do; the scan hands it to sigmaKin_setGoodHel through
  // the two flags below, which the same thread calls right after the scan.
  // (built when the library is loaded: a constexpr table would take ncomb^2
  // steps of the compile-time evaluator, too many for a process of many vectors)
  struct FlipTable // C-parity partner: every helicity negated (an involution)
  {
    FlipTable()
      : v()
    {
      for( int h = 0; h < ncomb; h++ )
      {
        v[h] = h;
        for( int j = 0; j < ncomb; j++ )
        {
          bool same = true;
          for( int k = 0; k < npar; k++ )
            if( tHel[j][k] != -tHel[h][k] ) same = false;
          if( same )
          {
            v[h] = j;
            break;
          }
        }
      }
    }
    int v[ncomb];
  };
  static const FlipTable cFlipTable;
  static const int ( &cFlip )[ncomb] = cFlipTable.v;
  static thread_local bool cCsymScanned = false; // the validating scan actually ran (never trust a default)
  static thread_local bool cCsymBad = false;     // latched when ANY pair mismatched at a scan point (any crossing)

  // xblend: the per-lane NSF blend of a crossed external leg (CrossingBlend.h)

  // The crossing-table rows with no phase space at their own masses
  // (sigmaKin_setNoPhaseSpace): never evaluated on shell, so they need no
  // good helicity, and the scan skips them as the fortran warm-up does.
  static thread_local bool cNoPhaseSpace[ncross] = {}; // marked by umami right before the scan, on this thread

  // Initial-state spin*color average of the process crossing-table row
  // `cross` crosses into (the product of the per-leg spin*color of the base
  // legs it puts in the initial state, tabulated by the exporter). 0 for a
  // row out of range, which the per-event denominator turns into a zero ME.
  inline int
  spincol_cross( int cross )
  {
    return ( cross >= 0 && cross < ncross ) ? xspincol_tab[cross] : 0;
  }

  // Identical-final-state factor (product of n!) of the crossed process.
  // Flavor dependent, hence runtime: two crossed final legs are identical when
  // they carry the same flavor group (same representative PDG -- ids_base,
  // conjugated to antipid_base when the leg changes side) and the same actual
  // flavor. FLAVOR is not permuted, so input slot k reads the base leg
  // pinv[k] it is fed to: cFlavors[iflavor][pinv[k]]. A decay-block leaf
  // (countable_tab 0) is skipped -- a crossing never moves one, and the
  // resonance-level symmetry of the blocks is the constant ident_resonance --
  // exactly as the fortran GET_IDENT_CROSS.
  int
  ident_cross( int cross, int iflavor )
  {
    int perm[npar], ic[npar];
    cross_pinv( cross, perm, ic );
    int bpid[npar];
    for( int k = 0; k < npar; k++ )
      bpid[k] = ( ic[k] == 1 ) ? ids_base[perm[k]] : antipid_base[perm[k]];
    bool used[npar];
    for( int k = 0; k < npar; k++ ) used[k] = false;
    int fact = ident_resonance;
    for( int k = npari; k < npar; k++ )
    {
      if( used[k] || !countable_tab[perm[k]] ) continue;
      int n = 1;
      for( int l = k + 1; l < npar; l++ )
      {
        if( used[l] || !countable_tab[perm[l]] ) continue;
        if( bpid[k] == bpid[l] && cFlavors[iflavor][perm[k]] == cFlavors[iflavor][perm[l]] )
        {
          used[l] = true;
          n = n + 1;
          fact = fact * n;
        }
      }
    }
    return fact;
  }

  // Crossed-event selected helicity code (allselhel). For a crossed event the
  // reported helicity is the CROSSED process's own canonical code, not the
  // base row: input slot k carries base leg pinv[k], which the crossed lane
  // evaluated with the base row's helicity negated when the leg changed side
  // (xic[k] = -1, see _crossing_external_block). The NSF flag keeps that fed
  // value physical, so it is the crossed leg's helicity, encoded in mixed
  // radix over the crossed process's own per-leg states (xhel_states row K,
  // see the exporter). That is the code the expanded output of the crossed
  // process reports, the one the madevent output writes for a routed event,
  // and the one an `output mg7` crossed entry decodes with its own helicity
  // table. Row 0 is the identity (base row+1), so the non-crossing path is
  // unchanged; a row out of the table reports 0 (its |M|^2 is 0).
  //
  // xhel_states MUST be the allow_reverse=True per-leg order (see the exporter).
  inline int
  selected_hel_code( int base_ihel, unsigned int flavor_id )
  {
    const int xcross = (int)( flavor_id / nmaxflavor );
    if( xcross == 0 ) return base_ihel + 1;
    if( xcross >= ncross ) return 0;
    int xperm[npar], xic[npar];
    cross_pinv( xcross, xperm, xic );
    int code = 0;
    for( int k = 0; k < npar; k++ )
    {
      const int val = (int)cHel[base_ihel][xperm[k]] * xic[k];
      const int slot = xcross * npar + k; // this crossing's own states for slot k
      int d = 0;
      for( int dd = 0; dd < xhel_nhstate[slot]; dd++ )
      {
        if( xhel_states[slot * xhel_maxhel + dd] == val )
        {
          d = dd;
          break;
        }
      }
      code = code * xhel_nhstate[slot] + d;
    }
    return code + 1;
  }

  // The inverse of selected_hel_code: the base row (0-based) evaluated for the
  // 0-based helicity code `code` of an event with this flavor id, the code being
  // the crossed process's own for a crossed event (UMAMI_IN_HELICITY_INDEX, so
  // that the index an event is given is the one its selected helicity reports).
  // Row 0 is the identity; a row out of the table evaluates row 0 (its |M|^2 is 0).
  inline int
  base_row_of_code( int code, unsigned int flavor_id )
  {
    const int xcross = use_crossing ? (int)( flavor_id / nmaxflavor ) : 0;
    if( xcross == 0 ) return code;
    if( xcross >= ncross ) return 0;
    int xperm[npar], xic[npar];
    cross_pinv( xcross, xperm, xic );
    int want[npar];
    for( int k = npar - 1; k >= 0; k-- )
    {
      const int slot = xcross * npar + k;
      const int d = code % xhel_nhstate[slot];
      code /= xhel_nhstate[slot];
      // the crossed leg's helicity, fed to base leg xperm[k] times xic[k]
      want[xperm[k]] = xhel_states[slot * xhel_maxhel + d] * xic[k];
    }
    for( int ihel = 0; ihel < ncomb; ihel++ )
    {
      bool same = true;
      for( int ipar = 0; ipar < npar; ipar++ )
        if( cHel[ihel][ipar] != want[ipar] ) same = false;
      if( same ) return ihel;
    }
    return 0;
  }

  // Whether the total of a running |M|^2 (or jamp2) sum can drive an event-by-event
  // choice: a zero, infinite or NaN total chooses no helicity/colour (0, reported
  // as -1). The test reads the exponent bits of a volatile copy because the build
  // uses -ffast-math: finite-math-only folds std::isfinite and NaN comparisons
  // away, after which a NaN cumulative ratio passes `rnd < ratio` and the event
  // reports an arbitrary helicity.
  template<typename T>
  inline bool
  selectable_total( const T total )
  {
    static_assert( sizeof( T ) == sizeof( uint64_t ) || sizeof( T ) == sizeof( uint32_t ) );
    volatile T vtotal = total;
    const T t = vtotal;
    if constexpr( sizeof( T ) == sizeof( uint64_t ) )
    {
      uint64_t bits;
      memcpy( &bits, &t, sizeof( bits ) );
      if( ( bits & 0x7ff0000000000000ULL ) == 0x7ff0000000000000ULL ) return false;
    }
    else
    {
      uint32_t bits;
      memcpy( &bits, &t, sizeof( bits ) );
      if( ( bits & 0x7f800000U ) == 0x7f800000U ) return false;
    }
    return t != 0;
  }

  // A quiet NaN made from its bits through a volatile: under -ffast-math
  // (finite-math-only) a NaN constant counts as poison, and the compiler may
  // drop a store of std::numeric_limits<T>::quiet_NaN() altogether.
  template<typename T>
  inline T
  quiet_nan_bits()
  {
    static_assert( sizeof( T ) == sizeof( uint64_t ) || sizeof( T ) == sizeof( uint32_t ) );
    T t;
    if constexpr( sizeof( T ) == sizeof( uint64_t ) )
    {
      volatile uint64_t vbits = 0x7ff8000000000000ULL;
      const uint64_t bits = vbits;
      memcpy( &t, &bits, sizeof( t ) );
    }
    else
    {
      volatile uint32_t vbits = 0x7fc00000U;
      const uint32_t bits = vbits;
      memcpy( &t, &bits, sizeof( t ) );
    }
    return t;
  }

#ifdef MADMATRIX_DOUBLEDOUBLE
  // FPTYPE=dd: a normalized double-double is zero, infinite or NaN through its high word.
  inline bool
  selectable_total( const fptype total ) { return selectable_total( total.hi() ); }

  template<>
  inline fptype
  quiet_nan_bits<fptype>() { return fptype( quiet_nan_bits<double>(), 0. ); }
#endif

#ifdef MADMATRIX_DUAL
  // DUAL=1: the choices are made on the values; an undefined |M|^2 has no derivative either.
  template<typename T>
  inline bool
  selectable_total( const Dual<T>& total ) { return selectable_total( total.val() ); }

  template<>
  inline fptype
  quiet_nan_bits<fptype>() { return fptype( quiet_nan_bits<fptype::value_type>(), quiet_nan_bits<fptype::value_type>() ); }

  // What the good-helicity scan compares of a |M|^2: the value and, on its own, the
  // derivative. A row can have a negligible or vanishing |M|^2 (an interference of split
  // orders, a cancellation at these parameters) and a derivative that is not.
  typedef fptype::value_type fptype_scan;
  constexpr int nscanpart = 2;
  inline fptype_scan
  scan_part( const fptype& me, const int part ) { return part == 0 ? me.val() : me.tan(); }
#else
  // What the good-helicity scan compares of a |M|^2: its value (DUAL=1: and its derivative)
  typedef fptype fptype_scan;
  constexpr int nscanpart = 1;
  inline const fptype&
  scan_part( const fptype& me, const int ) { return me; }
#endif

  // Whether an event's flavor id names a flavor of this process: an index of
  // cFlavors or, with crossing, an extended id whose crossing-table row exists.
  // An id past the table is a process that does not exist: |M|^2 = 0, as in the
  // Fortran and standalone_cpp crossing code, and, as for any zero |M|^2, no
  // helicity, colour or diagram choice (its numerators and jamp2 are those of
  // another crossing). Without crossing, any other id is evaluated with the
  // reduced flavor of its page (see JampsPreamble.h), so that nothing is read
  // out of bounds, and then gets a NaN |M|^2 and no choice either, as on GPU
  // (normalise_output).
  inline bool
  valid_flavor_id( const unsigned int flavor_id )
  {
    if constexpr( use_crossing )
      return spincol_cross( (int)( flavor_id / (unsigned int)nmaxflavor ) ) != 0;
    else
      return flavor_id < (unsigned int)nmaxflavor;
  }

  // Pick the helicity row to report for the ighel-th good helicity of a lane.
  // The row stands for a C-parity PAIR counted twice when the de-duplication
  // is on, so either member must come out at equal rate or the event-level
  // helicity distribution is biased while |M|^2 and the cross section stay
  // perfectly correct. The fair coin is recycled from the selection variate
  // itself: given that the (unnormalised) CDF landed in [lo,hi), rnd is exactly
  // uniform on that interval, so its position within the bin is an independent
  // U(0,1). Drawing a fresh random number instead would desynchronise the
  // stream shared with the Fortran integrator.
  // Returns the 0-based base row; every lane, crossed or not, evaluated the
  // ighel-th row of the one good-helicity list.
  inline int
  csym_selected_row( const ProcessParameters& params, const int ihel, const fptype rnd, const fptype lo, const fptype hi )
  {
    if( !params.csymOk ) return ihel;
    const fptype w = hi - lo;
    if( !( w > (fptype)0 ) ) return ihel; // degenerate bin: cannot be selected anyway
    return ( ( rnd - lo ) < (fptype)0.5 * w ) ? ihel : cFlip[ihel];
  }

  // The reported (Fortran-indexed, [1,ncomb]) helicity of one lane.
  // The CDF runs over the one good-helicity list in base-row order for every
  // crossing, so a crossed lane gets the same helicity distribution as the
  // --use_crossing=False output but, for a given rndhel, not necessarily the
  // same helicity (that output orders the rows by its own legs).
  inline int
  selected_helicity( const ProcessParameters& params, int ighel, unsigned int flavor_id, fptype rnd, fptype lo, fptype hi )
  {
    const int row = csym_selected_row( params, params.goodHel[ighel], rnd, lo, hi );
    if constexpr( use_crossing )
      return selected_hel_code( row, flavor_id );
    else
      return row + 1;
  }

  // Whether the helicity sum of the lane with this flavor id is C-parity
  // de-duplicated (its representatives then each stand for two rows): one
  // verdict for every crossing, see sigmaKin_getGoodHel
  inline bool
  csym_lane_on( const ProcessParameters& params, unsigned int flavor_id )
  {
    (void)flavor_id;
    return params.csymOk;
  }

  // The good helicities of the flavors of one page (two in mixed precision), as
  // bits over the positions in params.goodHel: the rows of goodHelFlavor
  // (ProcessParameters.h) of every flavor its lanes carry. UMAMI sorts a call so
  // that a page holds one flavor; OR-ing over the lanes keeps a page of several
  // complete all the same. The helicity loops of sigmaKin and hr_page skip the
  // other rows: they vanish for the flavor of the page, and computing them was the
  // cost of a merged matrix element over a dedicated one (6 of the 15 rows of
  // q q~ > w+ q q~ for d d~ > w+ s c~).
  struct PageHelMask
  {
    unsigned long long bits[ProcessParameters::nGoodHelWords];
    bool has( const int ighel ) const { return ( ( bits[ighel / 64] >> ( ighel % 64 ) ) & 1ULL ) != 0; }
  };

  inline PageHelMask
  page_hel_mask( const ProcessParameters& params, const unsigned int* iflavorVec, const int ievt00, const int nlanes )
  {
    PageHelMask mask;
    for( int w = 0; w < ProcessParameters::nGoodHelWords; w++ ) mask.bits[w] = 0;
    for( int ie = 0; ie < ( iflavorVec != nullptr ? nlanes : nmaxflavor ); ie++ )
    {
      const unsigned int iflavor = iflavorVec != nullptr ? iflavorVec[ievt00 + ie] % (unsigned int)nmaxflavor : (unsigned int)ie;
      for( int w = 0; w < ProcessParameters::nGoodHelWords; w++ ) mask.bits[w] |= params.goodHelFlavor[iflavor][w];
    }
    return mask;
  }

  const short* getHelicities()
  {
    return &cHel[0][0];
  }

  //--------------------------------------------------------------------------

  // SCALAR channelId for the whole SIMD neppV2 event page (C++), i.e. one or two neppV event page(s)
  // The madmatrix implementation ASSUMES (and checks!) that all channelIds are the same in a neppV2 SIMD event page
  // **NB! in "mixed" precision, using SIMD, calculate_wavefunctions computes MEs for TWO neppV pages with a single channelId! #924
  __device__ INLINE unsigned int
  getChannelId( const unsigned int* allChannelIds, const int ievt00, bool sanityCheckMixedPrecision = true )
  {
    unsigned int channelId = 0; // disable multichannel single-diagram enhancement unless allChannelIds != nullptr
    using CID_ACCESS = HostAccessChannelIds; // non-trivial access: buffer includes all events
    if( allChannelIds != nullptr )
    {
      // First - and/or only - neppV page of channels (iParity=0 => ievt0 = ievt00 + 0 * neppV)
      const unsigned int* channelIds = CID_ACCESS::ieventAccessRecordConst( allChannelIds, ievt00 ); // fix bug #899/#911
      uint_sv channelIds_sv = CID_ACCESS::kernelAccessConst( channelIds );                           // fix #895 (compute this only once for all diagrams)
      // NB: channelIds_sv is a vector in SIMD C++
      channelId = channelIds_sv[0];    // element[0]
      for( int i = 1; i < neppV; ++i ) // elements[1...neppV-1]
      {
        assert( channelId == channelIds_sv[i] ); // SANITY CHECK #898: check that all events in a SIMD vector have the same channelId
      }
      assert( channelId > 0 ); // SANITY CHECK: scalar channelId must be > 0 if multichannel is enabled (allChannelIds != nullptr)
      if( sanityCheckMixedPrecision )
      {
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
        // Second neppV page of channels (iParity=1 => ievt0 = ievt00 + 1 * neppV)
        const unsigned int* channelIds2 = CID_ACCESS::ieventAccessRecordConst( allChannelIds, ievt00 + neppV ); // fix bug #899/#911
        uint_v channelIds2_v = CID_ACCESS::kernelAccessConst( channelIds2 );                                    // fix #895 (compute this only once for all diagrams)
        // **NB! in "mixed" precision, using SIMD, calculate_wavefunctions computes MEs for TWO neppV pages with a single channelId! #924
        for( int i = 0; i < neppV; ++i )
        {
          assert( channelId == channelIds2_v[i] ); // SANITY CHECKS #898 #924: all events in the 2nd SIMD vector have the same channelId as that of the 1st SIMD vector
        }
#else
        (void)sanityCheckMixedPrecision; // no second SIMD page to cross-check outside mixed precision
#endif
      }
    }
    return channelId;
  }

  //--------------------------------------------------------------------------

  __global__ void
  computeDependentCouplings( const ProcessParameters& params, const fptype* allgs, fptype* allcouplings, const int nevt, [[maybe_unused]] const fptype* allrunning )
  {
    using G_ACCESS = HostAccessGs;
    using C_ACCESS = HostAccessCouplings;
    for( int ipagV = 0; ipagV < nevt / neppV; ++ipagV )
    {
      const int ievt0 = ipagV * neppV;
      const fptype* gs = MemoryAccessGs::ieventAccessRecordConst( allgs, ievt0 );
      fptype* couplings = MemoryAccessCouplings::ieventAccessRecord( allcouplings, ievt0 );
#ifdef MADMATRIX_RUNNING_PROCESS
      const fptype* running = allrunning ? allrunning + ievt0 * Parameters_dependentCouplings::nrunning : nullptr;
      G2COUP<G_ACCESS, C_ACCESS>( gs, couplings, params.bsmIndepParam, running );
#else
      G2COUP<G_ACCESS, C_ACCESS>( gs, couplings, params.bsmIndepParam );
#endif
    }
  }

  //--------------------------------------------------------------------------

  // The mass an external leg marked off-shell ('*': MadSpin's decaying particles)
  // is evaluated with: the invariant mass of its momentum, as in the Fortran
  // standalone output (SQRT(P(0,i)**2-...)), so that the wavefunction is the one
  // of the momentum the leg actually has. The pole mass comes first only for the
  // code generator, which maps it to its parameter. The events of a SIMD page
  // have different invariant masses: the mass is a vector, which the overloads of
  // ixxxxx/oxxxxx/vxxxxx below take.
  template<class M_ACCESS>
  inline fptype_amp_v
  offshell_mass( const fptype_amp poleMass, const fptype_momenta* momenta, const int ipar )
  {
    (void)poleMass;
    const fptype_amp_sv e = fpamp_of_mom( M_ACCESS::kernelAccessIp4IparConst( momenta, 0, ipar ) );
    const fptype_amp_sv px = fpamp_of_mom( M_ACCESS::kernelAccessIp4IparConst( momenta, 1, ipar ) );
    const fptype_amp_sv py = fpamp_of_mom( M_ACCESS::kernelAccessIp4IparConst( momenta, 2, ipar ) );
    const fptype_amp_sv pz = fpamp_of_mom( M_ACCESS::kernelAccessIp4IparConst( momenta, 3, ipar ) );
    volatile fptype_amp_v m2 = e * e - px * px - py * py - pz * pz;
    return fpsqrt( m2 ); // 0 for the lanes where m2 <= 0
  }

  // The wavefunction of an external leg whose mass differs from lane to lane:
  // the scalar-mass routine (any gauge) evaluated at each distinct mass, each
  // lane taken from the evaluation at its own mass. Only the external legs
  // marked off-shell come here, a handful of calls per page.
  template<class W_ACCESS, class CALL>
  inline void
  wavefunction_per_lane_mass( const fptype_amp_v& mass, ALOHAOBJ& obj, const CALL& call )
  {
    call( (fptype_amp)mass[0], obj );
    cxtype_amp_sv* w = W_ACCESS::kernelAccess( obj.w );
    for( int i = 1; i < neppV; i++ )
    {
      bool done = false;
      for( int j = 0; j < i && !done; j++ ) done = mass[j] == mass[i];
      if( done ) continue; // evaluated with lane j, at the same mass
      cxtype_amp_sv wtmp[ALOHAOBJ::nw6] = {};
      fptype_momenta_sv ptmp[ALOHAOBJ::np4];
      ALOHAOBJ tmp( ptmp, wtmp, obj.flv_index );
      call( (fptype_amp)mass[i], tmp );
      const cxtype_amp_sv* t = W_ACCESS::kernelAccess( tmp.w );
      const bool_v same = ( mass == (fptype_amp)mass[i] );
      for( int k = 0; k < ALOHAOBJ::nw6; k++ ) w[k] = cxternary( same, t[k], w[k] );
    }
  }

  template<class M_ACCESS, class W_ACCESS>
  inline void
  ixxxxx( const fptype_momenta momenta[], const std::same_as<fptype_amp_v> auto& fmass, const fptype_amp_sv nhel, const int nsf, const int flv, ALOHAOBJ& fi, const int ipar )
  {
    wavefunction_per_lane_mass<W_ACCESS>( fmass, fi, [&]( const fptype_amp m, ALOHAOBJ& out ) { ixxxxx<M_ACCESS, W_ACCESS>( momenta, m, nhel, nsf, flv, out, ipar ); } );
  }

  template<class M_ACCESS, class W_ACCESS>
  inline void
  oxxxxx( const fptype_momenta momenta[], const std::same_as<fptype_amp_v> auto& fmass, const fptype_amp_sv nhel, const int nsf, const int flv, ALOHAOBJ& fo, const int ipar )
  {
    wavefunction_per_lane_mass<W_ACCESS>( fmass, fo, [&]( const fptype_amp m, ALOHAOBJ& out ) { oxxxxx<M_ACCESS, W_ACCESS>( momenta, m, nhel, nsf, flv, out, ipar ); } );
  }

  template<class M_ACCESS, class W_ACCESS>
  inline void
  vxxxxx( const fptype_momenta momenta[], const std::same_as<fptype_amp_v> auto& vmass, const fptype_amp_sv nhel, const int nsv, const int flv, ALOHAOBJ& vc, const int ipar )
  {
    wavefunction_per_lane_mass<W_ACCESS>( vmass, vc, [&]( const fptype_amp m, ALOHAOBJ& out ) { vxxxxx<M_ACCESS, W_ACCESS>( momenta, m, nhel, nsv, flv, out, ipar ); } );
  }

  //--------------------------------------------------------------------------

  // The helicities of the npar external legs for the events of one page (neppV events,
  // one SIMD lane each, or one event without SIMD), as the external wavefunctions take
  // them: the helicities hel[npar] for every event, or the helicity allihel[ievt] of each event.
  // With crossing, allihel of a crossed event is the crossed process's own code: the base
  // row it is evaluated for is base_row_of_code's.
  static inline void
  fillHelicities( fptype_amp_sv* hel_sv,          // output: hel_sv[npar] helicities of the external legs
                  const short* hel,               // input: helicity of each leg, hel[npar], of all events (if allihel == nullptr)
                  const int* allihel,             // input: helicity index [0,ncomb) of each event[nevt] (nullptr: hel for all events)
                  const unsigned int* iflavorVec, // input: indices of the flavor combinations (crossing: the code of allihel)
                  const int ievt0 )               // input: first event number in current C++ event page
  {
    for( int ieppV = 0; ieppV < neppV; ieppV++ )
    {
      const short* heli = ( allihel != nullptr ? cHel[base_row_of_code( allihel[ievt0 + ieppV], iflavorVec[ievt0 + ieppV] )] : hel );
      for( int ipar = 0; ipar < npar; ipar++ ) hel_sv[ipar][ieppV] = heli[ipar];
    }
  }

  //--------------------------------------------------------------------------

  // Accumulate a multichannel numerator contribution in place. In C++ each
  // event page is processed serially within the helicity loop, so a plain
  // sum suffices (CUDA needs atomicAdd instead: see backend/gpu/SigmaKin.cc).
#define NUM_ATOMIC_ADD( DST, VAL ) ( DST ) += ( VAL )

  // --hel_recycling warm-up probe (madmatrix/output.py). The recycled build drops
  // the amplitudes that vanish at a given helicity, and it has to be told which
  // those are. A build with -DMG_HR_PROBE has every amplitude of the
  // generated diagrams record |amp|^2 (MG_HR_PROBE_AMP), and an amplitude is alive
  // at a helicity once it is above zeroamp_tol of the largest amplitude of that
  // helicity at the same point: a cancellation zero is a rounding residual, never
  // an exact 0 (the same rule as the fortran hel_zeroamp detection). The answer is
  // the union over the points and extended flavor ids (every crossing) that
  // getGoodHel samples, so an amplitude is dropped at a base row only if it
  // vanishes for every crossing served; sigmaKin_setGoodHel prints it under
  // MG_DUMP_GOODHEL. Scalar double builds only.
  // With a massive external leg (hel_massive) only an exact 0 is dropped, as for
  // the rows (see limhel): the points sit at one sqrt(s), where an amplitude
  // suppressed by powers of m/E against the others of its row can look like a
  // residual although near threshold it is not.
  // Under --axial_gauge (MG_HR_EXACT_ZERO set by the exporter) only an exact 0 is
  // dropped too. The zeros of the reference-vector choice are exact only for
  // exactly lightlike momenta: near the beam axis the 1/theta growth of the axial
  // polarisation turns their rounding residual into a needed part of the gauge
  // cancellation (dropped, d d~ > g g is 1.5e-5 off at 1e-6 rad), so they
  // stay, as in the fortran standalone warm-up (AMP.ne.0).
#ifdef MG_HR_PROBE
#error "MG_HR_PROBE needs BACKEND=scalar FPTYPE=d"
  static std::vector<double> hrProbeAbs2;           // |amp|^2 at the current point, by amplitude number
  static std::vector<std::vector<char>> hrProbeSeen;  // [ihel][namp]: evaluated at this helicity
  static std::vector<std::vector<char>> hrProbeAlive; // [ihel][namp]: not a cancellation zero
  static std::vector<int> hrProbeOffShell;             // crossings scanned on points off shell for them
  inline void
  hr_probe_record( const int namp, const cxtype_amp_sv& amp )
  {
    if( (int)hrProbeAbs2.size() <= namp ) hrProbeAbs2.resize( namp + 1, -1. );
    hrProbeAbs2[namp] = cxabs2( amp );
  }
  inline void
  hr_probe_close( const int ihel )
  {
    static const double zeroamp_tol = hel_massive || getenv( "MG_HR_EXACT_ZERO" ) != nullptr ? 0. : 1e-12;
    if( hrProbeSeen.empty() )
    {
      hrProbeSeen.resize( ncomb );
      hrProbeAlive.resize( ncomb );
    }
    double ampmax = 0;
    for( double a : hrProbeAbs2 ) ampmax = std::max( ampmax, a );
    std::vector<char>& seen = hrProbeSeen[ihel];
    std::vector<char>& alive = hrProbeAlive[ihel];
    if( seen.size() < hrProbeAbs2.size() )
    {
      seen.resize( hrProbeAbs2.size(), 0 );
      alive.resize( hrProbeAbs2.size(), 0 );
    }
    for( size_t namp = 0; namp < hrProbeAbs2.size(); namp++ )
    {
      if( hrProbeAbs2[namp] < 0 ) continue;
      seen[namp] = 1;
      if( hrProbeAbs2[namp] > zeroamp_tol * zeroamp_tol * ampmax ) alive[namp] = 1;
      hrProbeAbs2[namp] = -1.;
    }
  }
#define MG_HR_PROBE_AMP( NAMP ) hr_probe_record( NAMP, amp_sv[0] )
#elif defined MADMATRIX_HR_BUILD
  // --hel_recycling run-time check. The recycled build skips the (helicity,
  // amplitude) pairs the warm-up found vanishing (cHrDropped), and that is only
  // right at the parameters it measured them at: a coupling that was zero there
  // (a Wilson coefficient left at 0 in the output's param_card) has all its
  // amplitudes skipped, at any parameters. So whenever the good helicities are
  // chosen (sigmaKin_getGoodHel: on the first events of a UMAMI instance, and again
  // after every change of its parameters), the plain code it runs records which amplitudes
  // are alive, as the warm-up probe does; if one of the skipped pairs is,
  // hr_check_stale sets params.hrStale and sigmaKin uses the plain code for that
  // instance (complete, just not recycled). The threshold is looser than the
  // probe's (1e-12): the run time may be in single precision, where a
  // cancellation zero is a residual of order 1e-6, and a pair it lets through
  // is below hrCheckTol of the largest amplitude of its helicity at every
  // event looked at.
#define MADMATRIX_HR_CHECK 1
  namespace // internal linkage: every P* library has its own (see hrUnbakedRowSaid)
  {
    constexpr double hrCheckTol = std::numeric_limits<fptype_amp>::epsilon() > 1e-10 ? 1e-4 : 1e-9;
    template<typename V>
    inline double
    hr_check_lane( const V& v, [[maybe_unused]] const int lane )
    {
      if constexpr( std::is_arithmetic_v<V> )
        return v;
      else
        return (double)v[lane];
    }
    struct HrCheck
    {
      static constexpr int nlane = sizeof( fptype_amp_sv ) / sizeof( fptype_amp );
      std::vector<fptype_amp_sv> abs2;      // |amp|^2 on the current page, by amplitude number
      std::vector<char> recorded;           // abs2[namp] was set on the current page
      std::vector<std::vector<char>> alive; // [ihel][namp]: above hrCheckTol at one event at least
      void
      record( const int namp, const cxtype_amp_sv& amp )
      {
        if( (int)abs2.size() <= namp )
        {
          abs2.resize( namp + 1 );
          recorded.resize( namp + 1, 0 );
        }
        abs2[namp] = cxabs2( amp );
        recorded[namp] = 1;
      }
      void
      close( const int ihel )
      {
        if( alive.empty() ) alive.resize( ncomb );
        std::vector<char>& hel = alive[ihel];
        if( hel.size() < abs2.size() ) hel.resize( abs2.size(), 0 );
        for( int lane = 0; lane < nlane; lane++ )
        {
          double ampmax = 0;
          for( size_t namp = 0; namp < abs2.size(); namp++ )
            if( recorded[namp] ) ampmax = std::max( ampmax, hr_check_lane( abs2[namp], lane ) );
          for( size_t namp = 0; namp < abs2.size(); namp++ )
            if( recorded[namp] && hr_check_lane( abs2[namp], lane ) > hrCheckTol * hrCheckTol * ampmax ) hel[namp] = 1;
        }
        std::fill( recorded.begin(), recorded.end(), 0 );
      }
    };
    thread_local HrCheck* hrCheck = nullptr; // set by sigmaKin_getGoodHel only
  }
#define MG_HR_PROBE_AMP( NAMP ) \
  do { if( hrCheck ) hrCheck->record( NAMP, amp_sv[0] ); } while( 0 )
#else
#define MG_HR_PROBE_AMP( NAMP )
#endif

  // Evaluate QCD partial amplitudes jamps for this given helicity from Feynman diagrams.
  // Also compute running sums over helicities adding jamp2, numerator, denominator
  // (NB: this function no longer handles matrix elements as the color sum has now been
  // moved to a separate function/kernel). This function processes a single event "page"
  // or SIMD vector (or for two in "mixed" precision mode, nParity=2). Accepts a SCALAR
  // channelId because it is GUARANTEED that all events in a SIMD vector have the same
  // channelId #898. The helicity, on the other hand, may differ from one event (SIMD lane)
  // to the next: the external wavefunctions are branch-free in the helicity (see helas.h),
  // so that the events of a page with different helicities are computed in lock-step.
  void
  calculate_jamps( const ProcessParameters& params,    // input: parameters of the process
                   const short* hel,                   // input: helicity of each leg, hel[npar], of all events (if allihel == nullptr): a row of cHel, or not (see Density.cc)
                   const int* allihel,                 // input: helicity index [0,ncomb) of each event[nevt] (nullptr: hel for all events)
                   const fptype_momenta* allmomenta,   // input: momenta[nevt*npar*4]
                   const fptype* allcouplings,         // input: couplings[nevt*ndcoup*2]
                   const unsigned int* iflavorVec,     // input: indices of the flavor combinations
                   cxtype_amp_sv* allJamp_sv,          // output: jamp_sv[njampso] (float/double) or jamp_sv[2*njampso] (mixed) for this helicity
                   bool storeChannelWeights,
                   fptype_amp* allNumerators,          // input/output: multichannel numerators[nevt], add helicity ihel
                   fptype_amp* allDenominators,        // input/output: multichannel denominators[nevt], add helicity ihel
                   fptype_amp_sv* jamp2_sv,            // output: jamp2[nParity][ncolor_flow][neppV] for color choice (nullptr if disabled)
                   const int ievt00 )                  // input: first event number in current C++ event page
  {
    using M_ACCESS = HostAccessMomenta;         // non-trivial access: buffer includes all events
    using W_ACCESS = HostAccessWavefunctions;   // TRIVIAL ACCESS (no kernel splitting yet): buffer for one event
    using A_ACCESS = HostAccessAmplitudes;      // TRIVIAL ACCESS (no kernel splitting yet): buffer for one event
    using CD_ACCESS = HostAccessCouplings;      // non-trivial access (dependent couplings): buffer includes all events
    using CI_ACCESS = HostAccessCouplingsFixed; // TRIVIAL access (independent couplings): buffer for one event
    using CDPF_ACCESS = CD_ACCESS;              // the running flavor couplings gathered into dpf_value (one event page, as CD_ACCESS)
    using F_ACCESS = HostAccessIflavorVec;      // non-trivial access: buffer includes all events
    using NUM_ACCESS = HostAccessNumerators;    // non-trivial access: buffer includes all events
    mgDebug( 0, __FUNCTION__ );

    // The parameters of the process, under the names EvaluateDiagrams.inc uses. The
    // independent parameters are copied: a local array cannot alias the buffers written
    // below, so that they are not read again after every store.
    fptype_denom cIPD[ProcessParameters::nIPD];
    for( int i = 0; i < ProcessParameters::nIPD; i++ ) cIPD[i] = params.IPD[i];
    const fptype* cIPC = params.IPC;
    const int* cIPF_partner1 = params.IPF_partner1;
    const int* cIPF_partner2 = params.IPF_partner2;
    const fptype* cIPF_value = params.IPF_value;
    [[maybe_unused]] const fptype cBWCUTOFF = params.bwcutoff; // the $-excluded propagators (ALOHA P1D tag)

    // Local TEMPORARY variables for a subset of Feynman diagrams in the given C++ event
    // page (ipagV) [NB these variables are reused several times (and re-initialised each
    // time) within the same event or event page]. Create memory for both momenta and
    // wavefunctions separately, and later wrap them in ALOHAOBJ.
    fptype_momenta_sv pvec_sv[nwf][np4];
    cxtype_amp_sv w_sv[nwf][nw6]; // particle wavefunctions within Feynman diagrams
    cxtype_amp_sv amp_sv[1];      // invariant amplitude for one given Feynman diagram
    ALOHAOBJ aloha_obj[nwf];
    for( int iwf = 0; iwf < nwf; iwf++ ) aloha_obj[iwf] = ALOHAOBJ{ pvec_sv[iwf], w_sv[iwf] };
    fptype_amp* amp_fp = reinterpret_cast<fptype_amp*>( amp_sv );

    // special temporary ALOHAOBJ to hold F/Vtmp values in the combined vertex functions
    // while using the FD gauge (harmless, unused, when the model doesn't need it)
    fptype_momenta_sv pvec_sv_tmp[1][np4];
    cxtype_amp_sv w_sv_tmp[1][nw6];
    ALOHAOBJ aloha_obj_tmp[1];
    aloha_obj_tmp[0] = ALOHAOBJ{ pvec_sv_tmp[0], w_sv_tmp[0] };
    cxtype_amp_sv amp_tmp_sv[1]; // to ensure proper alignment for vector instructions
    fptype_amp* amp_tmp_fp = reinterpret_cast<fptype_amp*>( amp_tmp_sv );

    // jamp: sum (for one event or event page) of the invariant amplitudes for all Feynman
    // diagrams in a given color combination (NB: vector cxtype_v IS initialized to 0, but
    // scalar cxtype is NOT, if "= {}" is missing!)
    // (njampso = ncolor * nampso: one vector per amplitude split order, just ncolor without them)
    cxtype_amp_sv jamp_sv[njampso] = {};
    // jampTmp: partial sums of amplitudes that several color flows share, so that they are
    // computed only once (see MadMatrixUFOHelasCallWriter.build_jamp_plan); no "= {}", each
    // one is assigned before it is ever read.
    cxtype_amp_sv jampTmp_sv[ProcessTables::nb_tmp_jamp > 0 ? ProcessTables::nb_tmp_jamp : 1];

    // === Calculate wavefunctions and amplitudes for all diagrams in all processes
    // === (for one event page in C++, or for two in mixed mode)

    // START LOOP ON IPARITY
    for( int iParity = 0; iParity < nParity; ++iParity )
    {
      const int ievt0 = ievt00 + iParity * neppV;

#include "JampsPreamble.h" // a fragment of the iParity loop body, not a header
      fptype_amp* numerators = NUM_ACCESS::ieventAccessRecord( allNumerators, ievt0 * ndiagrams );
      // The helicities of the external legs for the events of this page, one per SIMD lane:
      // the same helicities hel for all of them, or the helicity allihel of each event
      fptype_amp_sv hel_sv[npar];
      fillHelicities( hel_sv, hel, allihel, iflavorVec, ievt0 );

      // Reset color flows (reset jamp_sv) at the beginning of a new event or event page
      for( int i = 0; i < njampso; i++ ) { jamp_sv[i] = cxzero_sv<cxtype_amp_sv>(); }

      // Numerators for the current event page (C++); denominators are no longer
      // accumulated here: they are derived as the sum of numerators later.
      fptype_amp_sv* numerators_sv = NUM_ACCESS::kernelAccessP( numerators );
#include "EvaluateDiagrams.inc"
#ifdef MG_HR_PROBE
      // the probe runs from sigmaKin_getGoodHel, which passes the rows of cHel
      assert( allihel == nullptr && hel >= cHel[0] && hel < cHel[0] + ncomb * npar );
      hr_probe_close( (int)( ( hel - cHel[0] ) / npar ) );
#elif defined MADMATRIX_HR_CHECK
      // the run-time check runs from sigmaKin_getGoodHel, which passes the rows of cHel
      if( hrCheck && allihel == nullptr ) hrCheck->close( (int)( ( hel - cHel[0] ) / npar ) );
#endif
#include "ColorFlows.inc" // defines jampflow_sv[ncolor_flow], which is not jamp_sv on the DDM basis

      // *** COLOR CHOICE BELOW ***
      // Store the leading color flows for choice of color
      if( jamp2_sv ) // disable color choice if nullptr
      {
        for( int icol = 0; icol < ncolor_flow; icol++ )
          jamp2_sv[ncolor_flow * iParity + icol] += cxabs2( jampflow_sv[icol] ); // may underflow #831
      }

      // *** PREPARE OUTPUT JAMPS ***
      // In C++, copy the local jamp to the output array passed as function argument
      for( int icol = 0; icol < njampso; icol++ )
        allJamp_sv[iParity * njampso + icol] = jamp_sv[icol];
    }
    // END LOOP ON IPARITY

    mgDebug( 1, __FUNCTION__ );
  }

#undef NUM_ATOMIC_ADD
#undef MG_HR_PROBE_AMP

  //--------------------------------------------------------------------------

  // --hel_recycling (CPU only; on GPU blockIdx.y already parallelises over the
  // helicities). A wavefunction only depends on the helicities of the external
  // legs it descends from, so the helicity rows that agree on those legs can
  // share it. calculate_jamps rebuilds everything once per row; the recycled
  // build, generated by madevent's hel_recycle into HelRecyclingCalls.inc, makes
  // each wavefunction once per COPY, skips the amplitudes the warm-up probe found
  // vanishing at a row, and folds the others into per-row tables that load_jamps
  // then hands back to the helicity loop one row at a time. Without the generated
  // files (no --hel_recycling, or a warm-up that could not run) this is not
  // compiled and the helicity loop calls calculate_jamps as before.
#ifdef MADMATRIX_HR_BUILD
#define MADMATRIX_HEL_RECYCLING 1
#include "HelRecycling.inc" // nHrRows, cHrRow[ncomb], hrNwf (and the declarations of the chunks, if any: see HelRecyclingChunks.h)
#include "HelRecyclingTables.h" // the tabulated P1N groups (a fragment of this namespace)

  // The warn-once flags of hr_unbaked_row and hr_declined, one per subprocess
  // library. They must have internal linkage: a static local of an inline
  // function is a weak symbol that the dynamic loader coalesces across the
  // subprocess libraries, and only the first library to warn would say it.
  namespace
  {
    std::atomic<bool> hrUnbakedRowSaid{ false }; // the helicity loop runs in OpenMP/madspace threads
    std::atomic<bool> hrDeclinedSaid{ false };
    std::atomic<bool> hrStaleSaid{ false };   // see hr_check_stale   // called from every thread of the helicity loop
  }

  // The rows that were built are the rows that contributed AT THE PARAMETERS THE
  // WARM-UP RAN AT. getGoodHel still runs at run time, and may ask for a row that
  // is not in the table: a different param_card, a C-parity verdict that differs
  // from the warm-up's (only representatives are built), MADMATRIX_NOCSYM. That
  // helicity is computed with the plain code instead (hr_row_or_plain): complete,
  // but not recycled, so say so once.
  inline void
  hr_unbaked_row( int ihel )
  {
    std::atomic<bool>& said = hrUnbakedRowSaid;
    if( said.exchange( true ) ) return;
    printf( "INFO: helicity row %d is not in the --hel_recycling table: it is\n"
            "INFO: computed without recycling.\n",
            ihel );
  }

  // The recycled build keeps, for the event page it works on, a table of what
  // every helicity row leaves for the color flows: in the rows mode every
  // amplitude of every row (g g > t t~ g g g: 128 rows x 1890 amplitudes), in
  // the others the color flows, their shared sub-expressions and the
  // multichannel numerators of every row. That is a fixed amount of memory
  // traffic per EVENT, whatever the SIMD width, while the arithmetic gets
  // cheaper with every doubling of the width; past some size the traffic is all
  // that is left and the plain build, which keeps next to nothing, is faster.
  // Measured (check_sa, recycled over plain), g g > t t~ g g g: 8.3 MB per page
  // at simd_128 1.6x-1.9x faster on one thread of an Intel Xeon Gold 6346 and an
  // Apple M5 Pro, and still 1.2x-1.3x with every hardware thread of a 2x AMD EPYC
  // 7452 busy (64 cores, 128 threads); 16.6 MB at simd_256 1.3x on one thread
  // but 0.66x-0.75x with every thread busy, 33 MB at simd_512 0.60x-0.71x;
  // g g > u u~ g g (0.6 MB at simd_512) 1.36x and more everywhere. Above
  // MADMATRIX_HR_MAX_TABLE_MB (make HRMAXMB=<n>, 0 for no limit) this build uses
  // the plain helicity loop, which is compiled in the same library anyway. The
  // size is per SIMD page of neppV events: in mixed precision a call makes two
  // pages (nParity), which does not change the traffic per event, and the
  // measurements above are all of that kind. It counts the wavefunction slots
  // too (hrNwf: ~1 MB per page for g g > t t~ g g g at simd_128), which every
  // page writes and reads as well.
#ifndef MADMATRIX_HR_MAX_TABLE_MB
#define MADMATRIX_HR_MAX_TABLE_MB 10
#endif
  constexpr size_t hrWfBytes = (size_t)hrNwf * ( np4 * sizeof( fptype_momenta_sv ) + nw6 * sizeof( cxtype_amp_sv ) );
#ifdef MADMATRIX_HR_ROWS
  constexpr size_t hrPageTableBytes = hrWfBytes + (size_t)nHrRows * hrNamp * sizeof( cxtype_amp_sv );
#else
  constexpr size_t hrPageTableBytes = hrWfBytes + (size_t)nHrRows * ( ( hrNtmp + njampso ) * sizeof( cxtype_amp_sv ) + ndiagrams * sizeof( fptype_amp_sv ) );
#endif
  constexpr bool hrUseRecycling = MADMATRIX_HR_MAX_TABLE_MB <= 0 || hrPageTableBytes <= (size_t)MADMATRIX_HR_MAX_TABLE_MB * 1024 * 1024;

  // Say once that the limit took the plain build instead.
  inline void
  hr_declined()
  {
    std::atomic<bool>& said = hrDeclinedSaid;
    if( said.exchange( true ) ) return;
    printf( "INFO: --hel_recycling is not used by this build: its tables would be %.1f MB per SIMD page at\n"
            "INFO: this SIMD width, more than MADMATRIX_HR_MAX_TABLE_MB=%d (make HRMAXMB=<n>, 0 for no limit);\n"
            "INFO: the plain matrix element is faster there.\n",
            hrPageTableBytes / ( 1024. * 1024. ), (int)MADMATRIX_HR_MAX_TABLE_MB );
  }

  // The run-time check (see MADMATRIX_HR_CHECK): whether one of the pairs the
  // recycled build skips is alive at the parameters sigmaKin_getGoodHel just ran
  // at, among the helicities it found good. Says so once.
  inline bool
  hr_check_stale( const HrCheck& check, const bool* isGoodHel )
  {
    int nalive = 0, firstHel = 0, firstAmp = 0;
    for( int i = 0; i < nHrDropped && !check.alive.empty(); i++ )
    {
      const int ihel = cHrDropped[i][0] - 1;
      const int namp = cHrDropped[i][1];
      if( !isGoodHel[ihel] ) continue;
      const std::vector<char>& hel = check.alive[ihel];
      if( namp < (int)hel.size() && hel[namp] )
      {
        if( nalive++ == 0 )
        {
          firstHel = ihel + 1;
          firstAmp = namp;
        }
      }
    }
    if( nalive > 0 && !hrStaleSaid.exchange( true ) )
      printf( "WARNING: --hel_recycling: %d (helicity, amplitude) pair(s) that the recycled build skips\n"
              "WARNING: do not vanish at these parameters (helicity %d, amplitude %d, ...): the build was\n"
              "WARNING: measured at other parameters (a coupling that was zero there, typically). The matrix\n"
              "WARNING: element is computed WITHOUT recycling: complete, but slower. Regenerate the output\n"
              "WARNING: at these parameters to recycle it (an mg7 launch measures them again itself).\n",
              nalive, firstHel, firstAmp );
    return nalive > 0;
  }

  // Build every helicity row of the table at once, for one event page (two in
  // mixed precision). What it leaves for the color flows depends on the mode
  // (OneProcessExporterMadMatrix.hr_jamps_inc): in the rows mode (the default,
  // MADMATRIX_HR_ROWS) every amplitude of every row, ampAll_sv[nHrRows][nParity]
  // [hrNamp], as the fortran recycler's AMP(NCOMB,NGRAPHS), which hr_row then
  // reads; in the fold and expanded modes the color flows of every row,
  // jampAll_sv[nHrRows][nParity][njampso], and if storeChannelWeights the
  // multichannel numerators numAll_sv[nHrRows][nParity][ndiagrams].
  void
  calculate_all_jamps( const ProcessParameters& params,  // input: parameters of the process
                       const fptype_momenta* allmomenta, // input: momenta[nevt*npar*4]
                       const fptype* allcouplings,       // input: couplings[nevt*ndcoup*2]
                       const unsigned int* iflavorVec,   // input: indices of the flavor combinations
                       cxtype_amp_sv* ampAll_sv,         // output: amplitudes of every row (rows mode)
                       cxtype_amp_sv* jampTmpAll_sv,     // scratch: shared sub-expressions of every row (fold mode)
                       cxtype_amp_sv* jampAll_sv,        // output: jamps of every row (fold, expanded)
                       fptype_amp_sv* numAll_sv,         // output: |amp|^2 by diagram of every row (fold, expanded)
                       fptype_momenta_sv* pvec_sv,       // scratch: momenta of the wavefunction slots, [hrNwf][np4]
                       cxtype_amp_sv* w_sv,              // scratch: the wavefunction slots, [hrNwf][nw6]
                       bool storeChannelWeights,
                       const int ievt00 )                // input: first event number in current C++ event page
  {
    using M_ACCESS = HostAccessMomenta;
    using W_ACCESS = HostAccessWavefunctions;
    using A_ACCESS = HostAccessAmplitudes;
    using CD_ACCESS = HostAccessCouplings;
    using CDPF_ACCESS = CD_ACCESS;              // the running flavor couplings gathered into dpf_value (as in calculate_jamps)
    using CI_ACCESS = HostAccessCouplingsFixed;
    using F_ACCESS = HostAccessIflavorVec;
    mgDebug( 0, __FUNCTION__ );
    // The parameters of the process, under the names the recycled calls use (as in calculate_jamps)
    fptype_denom cIPD[ProcessParameters::nIPD];
    for( int i = 0; i < ProcessParameters::nIPD; i++ ) cIPD[i] = params.IPD[i];
    const fptype* cIPC = params.IPC;
    const int* cIPF_partner1 = params.IPF_partner1;
    const int* cIPF_partner2 = params.IPF_partner2;
    const fptype* cIPF_value = params.IPF_value;
    [[maybe_unused]] const fptype cBWCUTOFF = params.bwcutoff; // the $-excluded propagators (ALOHA P1D tag)
    // one wavefunction slot per COPY, which is more than the nwf of one row and
    // far fewer than one row's worth per row. A big process has thousands of
    // them (g g > t t~ g g g: 4826, 1.0 MB at simd_128), more than the stack of a worker
    // thread (512 kB on macOS), so they live in the scratch area of hr_page.
    static thread_local std::vector<ALOHAOBJ> aloha_objs( hrNwf );
    ALOHAOBJ* aloha_obj = aloha_objs.data();
    for( int iwf = 0; iwf < hrNwf; iwf++ )
      aloha_obj[iwf] = ALOHAOBJ{ pvec_sv + (size_t)iwf * np4, w_sv + (size_t)iwf * nw6 };
    cxtype_amp_sv amp_sv[1]; // every amplitude goes through this one scratch, then into the tables
    [[maybe_unused]] fptype_amp* amp_fp = reinterpret_cast<fptype_amp*>( amp_sv );
    // the vertex with one leg left off, shared by every row that differs only in
    // that leg (the P1N amplitude split)
    fptype_momenta_sv p1n_pvec_sv[np4];
    cxtype_amp_sv p1n_w_sv[nw6];
    [[maybe_unused]] ALOHAOBJ _p1n = ALOHAOBJ{ p1n_pvec_sv, p1n_w_sv };
    // The fold and expanded modes add into their tables, which start every page
    // at zero. The rows mode stores into its amplitude table, and every page
    // stores the same (row, amplitude) entries: those it never stores (an
    // amplitude that vanishes at a row) keep the zero hr_page's scratch area
    // gives the table whenever this library takes the area over, so it is not
    // cleared -- for g g > t t~ g g g at simd_128 that would be 15 MB of writes
    // per call on a path bound by memory traffic.
#ifndef MADMATRIX_HR_ROWS
    for( int i = 0; i < nHrRows * nParity * njampso; i++ ) jampAll_sv[i] = cxzero_sv<cxtype_amp_sv>();
    for( int i = 0; i < nHrRows * nParity * hrNtmp; i++ ) jampTmpAll_sv[i] = cxzero_sv<cxtype_amp_sv>();
    if( storeChannelWeights )
      for( int i = 0; i < nHrRows * nParity * ndiagrams; i++ ) numAll_sv[i] = fptype_amp_sv{ 0 };
#endif
    for( int iParity = 0; iParity < nParity; ++iParity )
    {
      const int ievt0 = ievt00 + iParity * neppV;
#include "JampsPreamble.h" // a fragment of the iParity loop body, not a header
#include "HelRecyclingCalls.inc"
    }
#ifndef MADMATRIX_HR_ROWS
    // fold: the color flows of each row out of its shared sub-expressions
    for( int slot = 0; slot < nHrRows * nParity; slot++ )
    {
      [[maybe_unused]] cxtype_amp_sv* jamp_sv = jampAll_sv + (size_t)slot * njampso;
#include "HelRecyclingJamps.inc"
    }
#endif
    mgDebug( 1, __FUNCTION__ );
  }

  // One helicity of the page, out of the tables above: its color flows
  // (allJamp_sv[nParity][njampso], zero on input), its multichannel numerators
  // added to the event's and its color flows for the choice of color -- the
  // bookkeeping calculate_jamps does for its own helicity, in the same order.
  // In the rows mode this is where the row's color flows are made, from its
  // amplitudes, as the fortran recycler's DO K = 1, NCOMB loop makes them: the
  // numerators go straight into the event's (no table of every row's), and the
  // color flows of one row at a time are all that is kept. They read iflavor:
  // in a flavour-merged process an amplitude that only some flavours have is
  // guarded with their mask, as in calculate_jamps, and calculate_all_jamps
  // neither makes nor stores it at the others.
  inline void
  hr_row( int ihel,
          [[maybe_unused]] const unsigned int* iflavorVec, // input: indices of the flavor combinations (rows mode)
          [[maybe_unused]] const cxtype_amp_sv* ampAll_sv,  // input: amplitudes of every row (rows mode)
          [[maybe_unused]] const cxtype_amp_sv* jampAll_sv, // input: jamps of every row (fold, expanded)
          [[maybe_unused]] const fptype_amp_sv* numAll_sv,  // input: |amp|^2 by diagram of every row (fold, expanded)
          cxtype_amp_sv* allJamp_sv,       // output: jamp_sv[nParity*njampso] for this helicity
          bool storeChannelWeights,
          fptype_amp* allNumerators,       // input/output: multichannel numerators[nevt], add helicity ihel
          fptype_amp_sv* jamp2_sv,         // output: jamp2[nParity][ncolor_flow][neppV] for color choice (nullptr if disabled)
          const int ievt00 )               // input: first event number in current C++ event page
  {
    using NUM_ACCESS = HostAccessNumerators;
    using F_ACCESS [[maybe_unused]] = HostAccessIflavorVec;
    const int row = cHrRow[ihel]; // >= 0: hr_page computes a row that was not built with calculate_jamps
    for( int iParity = 0; iParity < nParity; ++iParity )
    {
      const int ievt0 = ievt00 + iParity * neppV;
      const size_t slot = (size_t)( row < 0 ? 0 : row ) * nParity + iParity;
      cxtype_amp_sv* jamp_sv = allJamp_sv + iParity * njampso;
      [[maybe_unused]] fptype_amp_sv* numerators_sv = storeChannelWeights
        ? NUM_ACCESS::kernelAccessP( NUM_ACCESS::ieventAccessRecord( allNumerators, ievt0 * ndiagrams ) )
        : nullptr;
      if( row >= 0 )
      {
#ifdef MADMATRIX_HR_ROWS
        // the scalar iflavor of the page, as JampsPreamble.h reads it for calculate_all_jamps
        const unsigned int* iflavor_rec = F_ACCESS::ieventAccessRecordConst( iflavorVec, ievt0 );
        const uint_sv iflavor_sv = F_ACCESS::kernelAccessConst( iflavor_rec );
        // reduced to the flavour, as JampsPreamble.h does: with crossing the id is
        // cross*nmaxflavor + flavor, and the flavour masks of HelRecyclingJamps.inc
        // are indexed by the flavour alone
        [[maybe_unused]] const unsigned int iflavor = reinterpret_cast<const unsigned int*>( &iflavor_sv )[0] % (unsigned int)nmaxflavor;
#include "HelRecyclingJamps.inc"
#else
        for( int icol = 0; icol < njampso; icol++ ) jamp_sv[icol] = jampAll_sv[slot * njampso + icol];
        if( storeChannelWeights )
          for( int idiag = 0; idiag < ndiagrams; idiag++ ) numerators_sv[idiag] += numAll_sv[slot * ndiagrams + idiag];
#endif
      }
#include "ColorFlows.inc" // defines jampflow_sv[ncolor_flow], which is not jamp_sv on the DDM basis
      if( jamp2_sv ) // disable color choice if nullptr
      {
        for( int icol = 0; icol < ncolor_flow; icol++ )
          jamp2_sv[ncolor_flow * iParity + icol] += cxabs2( jampflow_sv[icol] ); // may underflow #831
      }
    }
  }

  // One good helicity of the page: out of the recycled tables (hr_row), or, for
  // a helicity the warm-up did not find (another param_card, typically) and so
  // did not build, with the plain code of that helicity (calculate_jamps): the
  // matrix element stays complete, that helicity is just not recycled.
  inline void
  hr_row_or_plain( const ProcessParameters& params,
                   int ihel,
                   const fptype_momenta* allmomenta,
                   const fptype* allcouplings,
                   const unsigned int* iflavorVec,
                   const cxtype_amp_sv* ampAll_sv,
                   const cxtype_amp_sv* jampAll_sv,
                   const fptype_amp_sv* numAll_sv,
                   cxtype_amp_sv* allJamp_sv,
                   bool storeChannelWeights,
                   fptype_amp* allNumerators,
                   fptype_amp* allDenominators,
                   fptype_amp_sv* jamp2_sv,
                   const int ievt00 )
  {
    if( cHrRow[ihel] >= 0 )
    {
      hr_row( ihel, iflavorVec, ampAll_sv, jampAll_sv, numAll_sv, allJamp_sv, storeChannelWeights, allNumerators, jamp2_sv, ievt00 );
      return;
    }
    hr_unbaked_row( ihel );
    calculate_jamps( params, cHel[ihel], nullptr, allmomenta, allcouplings, iflavorVec, allJamp_sv, storeChannelWeights,
                     allNumerators, allDenominators, jamp2_sv, ievt00 );
  }

  namespace
  {
    // Its address names THIS subprocess library to the scratch area
    // (hr_thread_scratch). It must have internal linkage: a static local of
    // the inline hr_page is a weak symbol with the same name in every
    // subprocess library, which the dynamic loader coalesces into one
    // object, so every library would pass the same owner and the rows-mode
    // table would never be zeroed when another library took the area over
    // (stale amplitudes of another subprocess in the slots of the
    // (helicity, amplitude) pairs this one drops).
    const char hrOwnerTag = 0;
  }

  // The whole page: the recycled block (calculate_all_jamps), then the helicity
  // loop of sigmaKin over the good helicities, one row at a time (hr_row), with
  // its color sum. MEs_ighel[ighel] (and MEs_ighel2 for the second page in mixed
  // precision) get the running sum over the helicities up to ighel. csymExtra
  // (csymExtra2) is the per-lane C-parity weight of sigmaKin: a de-duplicated
  // representative stands for two rows there as in the plain loop.
  inline void
  hr_page( const ProcessParameters& params,
           const fptype_momenta* allmomenta,
           const fptype* allcouplings,
           const unsigned int* iflavorVec,
           fptype* allMEs,
           fptype_amp* allNumerators,
           fptype_amp* allDenominators,
           fptype_amp_sv* jamp2_sv,
           fptype_sv* MEs_ighel,
           [[maybe_unused]] fptype_sv* MEs_ighel2,
           const fptype_sv& csymExtra,
           [[maybe_unused]] const fptype_sv* csymExtra2,
           const bool storeChannelWeights,
           const PageHelMask& helMask,       // the rows of the flavor of the page (page_hel_mask)
           const int ievt00 )
  {
    using E_ACCESS = HostAccessMatrixElements;
    const int cNGoodHel = params.nGoodHel;
    const int* cGoodHel = params.goodHel;
    // The tables of the page, the wavefunction slots and the jamps of every
    // helicity for BLAS: MBs for a big process, in this thread's scratch area
    // (HelRecyclingScratch.h), which every recycled subprocess library of the
    // output shares rather than each keeping its own per thread. The rows mode
    // relies on its table being zero where a page stores nothing: the area
    // gives it zeroed whenever this library takes it over.
    constexpr auto hr_round = []( size_t bytes ) { return ( bytes + 63 ) / 64 * 64; };
#ifdef MADMATRIX_HR_ROWS
    constexpr size_t ampBytes = hr_round( (size_t)nHrRows * nParity * hrNamp * sizeof( cxtype_amp_sv ) );
    constexpr size_t tableBytes = ampBytes;
    constexpr size_t zeroedBytes = tableBytes;
#else
    constexpr size_t tmpBytes = hr_round( (size_t)nHrRows * nParity * ( hrNtmp > 0 ? hrNtmp : 1 ) * sizeof( cxtype_amp_sv ) );
    constexpr size_t jampBytes = hr_round( (size_t)nHrRows * nParity * njampso * sizeof( cxtype_amp_sv ) );
    constexpr size_t numBytes = hr_round( (size_t)nHrRows * nParity * ndiagrams * sizeof( fptype_amp_sv ) );
    constexpr size_t tableBytes = tmpBytes + jampBytes + numBytes;
    constexpr size_t zeroedBytes = 0; // the fold and expanded modes clear their tables every page
#endif
    constexpr size_t pvecBytes = hr_round( (size_t)hrNwf * np4 * sizeof( fptype_momenta_sv ) );
    constexpr size_t wBytes = hr_round( (size_t)hrNwf * nw6 * sizeof( cxtype_amp_sv ) );
#if defined MADMATRIX_CPP_HAS_BLAS and !defined MADMATRIX_HR_NO_BLAS
    constexpr size_t blasBytes = ColorMatrixData::shouldUseBlas ? hr_round( (size_t)ncomb * nParity * ncolor * sizeof( cxtype_sv ) ) : 0;
#else
    constexpr size_t blasBytes = 0;
#endif
    char* scratch = static_cast<char*>( hr_thread_scratch( tableBytes + pvecBytes + wBytes + blasBytes, zeroedBytes, &hrOwnerTag ) );
#ifdef MADMATRIX_HR_ROWS
    cxtype_amp_sv* ampAll_sv = reinterpret_cast<cxtype_amp_sv*>( scratch );
    cxtype_amp_sv* jampTmpAll_sv = nullptr;
    cxtype_amp_sv* jampAll_sv = nullptr;
    fptype_amp_sv* numAll_sv = nullptr;
#else
    cxtype_amp_sv* ampAll_sv = nullptr;
    cxtype_amp_sv* jampTmpAll_sv = reinterpret_cast<cxtype_amp_sv*>( scratch );
    cxtype_amp_sv* jampAll_sv = reinterpret_cast<cxtype_amp_sv*>( scratch + tmpBytes );
    fptype_amp_sv* numAll_sv = reinterpret_cast<fptype_amp_sv*>( scratch + tmpBytes + jampBytes );
#endif
    fptype_momenta_sv* pvec_sv = reinterpret_cast<fptype_momenta_sv*>( scratch + tableBytes );
    cxtype_amp_sv* w_sv = reinterpret_cast<cxtype_amp_sv*>( scratch + tableBytes + pvecBytes );
    calculate_all_jamps( params, allmomenta, allcouplings, iflavorVec, ampAll_sv, jampTmpAll_sv, jampAll_sv, numAll_sv,
                         pvec_sv, w_sv, storeChannelWeights, ievt00 );
#if defined MADMATRIX_CPP_HAS_BLAS and !defined MADMATRIX_HR_NO_BLAS
    // The color matrix does not depend on the helicity: for a large-enough one
    // the jamps of every good helicity go to BLAS in one call (see sigmaKin).
    if( ColorMatrixData::shouldUseBlas )
    {
      cxtype_sv* ghelJamp_sv = reinterpret_cast<cxtype_sv*>( scratch + tableBytes + pvecBytes + wBytes );
      for( int ighel = 0; ighel < cNGoodHel; ighel++ )
      {
        cxtype_sv* jamp_sv = ghelJamp_sv + (size_t)ighel * nParity * ncolor;
        for( int i = 0; i < nParity * ncolor; i++ ) jamp_sv[i] = cxzero_sv<cxtype_sv>();
        if( !helMask.has( ighel ) ) continue; // a row of another flavor: zero jamps
        hr_row_or_plain( params, cGoodHel[ighel], allmomenta, allcouplings, iflavorVec, ampAll_sv, jampAll_sv, numAll_sv, jamp_sv,
                         storeChannelWeights, allNumerators, allDenominators, jamp2_sv, ievt00 );
      }
      color_sum_cpu_blas( allMEs, MEs_ighel, MEs_ighel2, ghelJamp_sv, cNGoodHel, ievt00,
                          reinterpret_cast<const fptype*>( &csymExtra ), reinterpret_cast<const fptype*>( csymExtra2 ) );
      return;
    }
#endif
    for( int ighel = 0; ighel < cNGoodHel; ighel++ )
    {
      if( !helMask.has( ighel ) )
      {
        // a row of another flavor: the running sum stays
        MEs_ighel[ighel] = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 ) );
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
        MEs_ighel2[ighel] = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 + neppV ) );
#endif
        continue;
      }
      const fptype_sv me1before = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 ) );
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
      const fptype_sv me2before = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 + neppV ) );
#endif
      cxtype_amp_sv jamp_sv[nParity * njampso] = {};
      hr_row_or_plain( params, cGoodHel[ighel], allmomenta, allcouplings, iflavorVec, ampAll_sv, jampAll_sv, numAll_sv, jamp_sv,
                       storeChannelWeights, allNumerators, allDenominators, jamp2_sv, ievt00 );
      color_sum_cpu( allMEs, jamp_sv, ievt00 );
      // the C-parity weight, as in the plain loop of sigmaKin
      fptype_sv& me1 = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 ) );
      me1 = me1 + ( me1 - me1before ) * csymExtra;
      MEs_ighel[ighel] = me1;
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
      fptype_sv& me2 = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 + neppV ) );
      me2 = me2 + ( me2 - me2before ) * *csymExtra2;
      MEs_ighel2[ighel] = me2;
#endif
    }
  }
#endif // HelRecycling.inc

  //--------------------------------------------------------------------------

  // The good-helicity filter of madevent (matrix_madevent_group_v4.inc): a
  // helicity contributes if, at one of the sampled events, its |M|^2 is more than
  // limhel/ncomb of the sum over all helicities there (limhel is the hidden
  // run_card parameter of madevent, 1e-8 by default). Comparing to an exact 0 kept
  // every helicity whose amplitudes only cancel to rounding -- the all-plus and
  // one-minus helicities of a purely gluonic process, 12 of the 32 of g g > g g g --
  // so that every evaluation then computed them for nothing.
  //
  // The relative test is only made for a process of massless external legs.
  // The scan points sit at one sqrt(s) (rambo::helicity_scan_points), where a
  // row suppressed by powers of m/E looks negligible: in heft g g > b b~ two
  // rows are 2e-11 of the sum at 1500 GeV but 4% each near threshold, and the
  // relative test lost 11% of the cross section. With a massive external leg
  // (ProcessTables::hel_massive) a helicity is good when it is not exactly 0.
  // That also covers a crossing scanned on points off shell for it (xonshell_tab
  // 0, only with a massive leg), where a row it needs can come out at rounding
  // level: a longitudinal Z fed a lightlike momentum is proportional to it. The
  // list is then closed over the legs whose helicity states mix under a boost
  // (close_good_hel), so that it holds in every frame the events come in.
#ifndef MG_HR_PROBE
  constexpr double limhel = 1e-8;
#else
  // The --hel_recycling warm-up bakes the rows it finds into the recycled table.
  // A row the run time asks for and the table lacks is still computed, without
  // recycling (load_jamps), but at a cost on every event. So the probe keeps
  // every row above a much lower threshold -- still far above a rounding
  // residual (~1e-30 of the sum) -- on more events (goodHelScanEvents).
  constexpr double limhel = 1e-14;
#endif

  //--------------------------------------------------------------------------

  // Close the good rows over the legs whose helicity states mix under a boost
  // (ProcessTables::hel_frame_leg: massive legs with spin, massless spin-2
  // ones). Only the sum over such a leg's states, the other helicities fixed,
  // is frame invariant: a row of a massive b that vanishes at the CM scan
  // points is non-zero once boosted. Every row differing from a good one only
  // at those legs is good too, as the fortran warm-up's HMV closure does.
  inline void
  close_good_hel( bool* isGoodHel, const short ( *hel )[npar] )
  {
    bool closed[ncomb];
    for( int ihel = 0; ihel < ncomb; ihel++ ) closed[ihel] = isGoodHel[ihel];
    for( int ihel = 0; ihel < ncomb; ihel++ )
    {
      if( !isGoodHel[ihel] ) continue;
      for( int jhel = 0; jhel < ncomb; jhel++ )
      {
        bool same = true;
        for( int k = 0; k < npar; k++ )
          if( !hel_frame_leg[k] && hel[jhel][k] != hel[ihel][k] ) same = false;
        if( same ) closed[jhel] = true;
      }
    }
    for( int ihel = 0; ihel < ncomb; ihel++ ) isGoodHel[ihel] = closed[ihel];
  }

  //--------------------------------------------------------------------------

  // The first event of the points crossing `cross` is scanned on: its own block
  // of the batch when it has one -- events cross*goodHelScanEvents on, every one
  // of them of this crossing, as scan_points (umami.cc) makes them at the
  // crossing's own masses -- or -1, the first events then, which are the base
  // process's (an API caller's first batch, a crossing RAMBO found no point
  // for; one with no phase space at all is not scanned, cNoPhaseSpace).
  inline int
  scan_block( const int cross, const unsigned int* iflavorVec, const int nevt )
  {
    if( cross == 0 ) return 0;
    const int ievt0 = cross * goodHelScanEvents;
    if( iflavorVec == nullptr || nevt < ievt0 + goodHelScanEvents ) return -1;
    for( int ievt = ievt0; ievt < ievt0 + goodHelScanEvents; ievt++ )
      if( iflavorVec[ievt] / (unsigned int)nmaxflavor != (unsigned int)cross ) return -1;
    return ievt0;
  }

  int // output: the number of events it looked at, the first ones
  sigmaKin_getGoodHel( const ProcessParameters& params,   // input: parameters of the process
                       const fptype_momenta* allmomenta, // input: momenta[nevt*npar*4]
                       const fptype* allcouplings,       // input: couplings[nevt*ndcoup*2]
                       const unsigned int* iflavorVec,   // input: index of the flavor combination
                       fptype* allMEs,                   // output: allMEs[nevt], |M|^2 final_avg_over_helicities
                       fptype_amp* allNumerators,        // output: multichannel numerators[nevt], running_sum_over_helicities
                       fptype_amp* allDenominators,      // output: multichannel denominators[nevt], running_sum_over_helicities
                       bool* isGoodHel,                  // output: isGoodHel[ncomb] - host array
                       const int nevt,                   // input: #events (for cuda: nevt == ndim == gpublocks*gputhreads)
                       bool* isGoodHelFlavor )           // output: isGoodHelFlavor[nmaxflavor*ncomb] (if not nullptr), the good helicities of each flavor
  {
    // Allocate arrays at build time to contain at least 16 events (or at least neppV events if neppV>16, e.g. in future VPUs)
    constexpr int maxtry0 = goodHelScanEvents; // 16, but at least neppV
    // Loop over only nevt events if nevt is < 16 (note that nevt is always >= neppV)
    assert( nevt >= neppV );
    const int maxtry = std::min( maxtry0, nevt ); // 16, but at most nevt (avoid invalid memory access if nevt<maxtry0)
    // HELICITY LOOP: CALCULATE WAVEFUNCTIONS
    const int npagV = maxtry / neppV;
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
    // Mixed fptypes #537: float for color algebra and double elsewhere
    // Delay color algebra and ME updates (only on even pages)
    assert( npagV % 2 == 0 ); // SANITY CHECK for mixed fptypes: two neppV-pages are merged to one 2*neppV-page
    const int npagV2 = npagV / 2; // loop on two SIMD pages (neppV events) at a time
#else
    const int npagV2 = npagV; // loop on one SIMD page (neppV events) at a time
#endif /* clang-format on */
    // Per-flavor good-helicity union (merged flavors, e.g. PDG=81): a helicity
    // that vanishes for the sampled flavor may be non-zero for another merged
    // flavor and must not be dropped. Sample every flavor combination on the
    // same momenta and OR the result, so cGoodHel becomes the union over all
    // flavors (extra helicities simply contribute 0 for a given flavor at run
    // time, exactly as in the scalar standalone_cpp per-flavor good-hel filter).
    for( int ihel = 0; ihel < ncomb; ihel++ ) isGoodHel[ihel] = false;
    // and the list of each flavor on its own (ProcessParameters::goodHelFlavor),
    // the union over the crossings of that flavor: sigmaKin skips the rows of the
    // union a page's flavor does not have, as Fortran's GOODHEL(NCOMB,NFLAV)
    if( isGoodHelFlavor != nullptr )
      for( int i = 0; i < nmaxflavor * ncomb; i++ ) isGoodHelFlavor[i] = false;
#ifdef MADMATRIX_HR_CHECK
    // --hel_recycling: record which amplitudes are alive at these parameters (hr_check_stale)
    HrCheck check;
    hrCheck = &check;
#endif
    // the flavor is forced below to scan every flavor combination; iflavorVec
    // only says where each crossing's own points are (scan_block)
    unsigned int hgFlavorVec[maxtry0] = {}; // forced single-flavor index buffer
    // the per-hel |M|^2 of the current scan page for the C-parity test (cFlip
    // is the C-parity partner of every helicity row)
    fptype me_scan[ncomb][neppV];
    cCsymScanned = false;
    cCsymBad = false;
    // |M|^2 of every helicity at every sampled event (of the current flavor),
    // compared at the end to the sum over helicities at the same event
    std::vector<fptype> helMEs( (size_t)ncomb * maxtry0, 0. );
    // Crossing: sample every extended flavor id, i.e. every row of the
    // crossing table -- the crossings this ME records (every applicable one
    // only with --crossing_table=all) -- times every flavor, and OR them into
    // the one list: each crossing is evaluated in its own frame, at its own
    // masses, where a massive leg can need a row the base does not. Each row
    // costs a full ncomb-helicity calculate_jamps scan, which is why the
    // table carries no merely applicable crossing by default (scanning those
    // was a 46x one-off startup cost on g g > t t~ g g g: 48 applicable, 0
    // recorded).
    constexpr int nscan = use_crossing ? ProcessTables::ncross * nmaxflavor : nmaxflavor;
    for( int iflav = 0; iflav < nscan; ++iflav )
    {
    const int xcross = iflav / nmaxflavor; // always 0 without crossing
    if constexpr( use_crossing )
    {
      if( spincol_cross( xcross ) == 0 ) continue;
      // a crossed decay lighter than its products has no physical point
      if( cNoPhaseSpace[xcross] ) continue;
    }
    for( int i = 0; i < maxtry0; ++i ) hgFlavorVec[i] = (unsigned int)iflav;
    // the points of this crossing: whole pages of the batch, so its momenta and
    // couplings start at a page boundary
    static_assert( goodHelScanEvents % MemoryAccessMomentaBase::neppM == 0 );
    const int iscan = scan_block( xcross, iflavorVec, nevt );
    const size_t iscan0 = iscan > 0 ? (size_t)iscan : 0;
    const fptype_momenta* scanMomenta = allmomenta + iscan0 * npar * np4;
    const fptype* scanCouplings = allcouplings + iscan0 * ndcoup * 2;
#ifdef MG_HR_PROBE
    // the recycled build would drop the amplitudes measured off shell
    if( iscan < 0 && !xonshell_tab[xcross] ) hrProbeOffShell.push_back( xcross );
#endif
    for( int ipagV2 = 0; ipagV2 < npagV2; ++ipagV2 )
    {
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
      const int ievt00 = ipagV2 * neppV * 2; // loop on two SIMD pages (neppV events) at a time
#else
      const int ievt00 = ipagV2 * neppV; // loop on one SIMD page (neppV events) at a time
#endif /* clang-format on */
      for( int ihel = 0; ihel < ncomb; ihel++ )
      {
        // NEW IMPLEMENTATION OF GETGOODHEL (#630): RESET THE RUNNING SUM OVER HELICITIES TO 0 BEFORE ADDING A NEW HELICITY
        for( int ieppV = 0; ieppV < neppV; ++ieppV )
        {
          const int ievt = ievt00 + ieppV;
          allMEs[ievt] = 0;
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
          const int ievt2 = ievt00 + ieppV + neppV;
          allMEs[ievt2] = 0;
#endif
        }
        constexpr fptype_amp_sv* jamp2_sv = nullptr; // no need for color selection during helicity filtering
#if defined MADMATRIX_FPTYPE2_FLOAT
        cxtype_amp_sv jamp_sv[2 * njampso] = {}; // all zeros
#else
        cxtype_amp_sv jamp_sv[njampso] = {}; // all zeros
#endif
        calculate_jamps( params, cHel[ihel], nullptr, scanMomenta, scanCouplings, hgFlavorVec, jamp_sv, false, allNumerators, allDenominators, jamp2_sv, ievt00 );
        color_sum_cpu( allMEs, jamp_sv, ievt00 );
        for( int ie = 0; ie < neppV; ++ie ) me_scan[ihel][ie] = allMEs[ievt00 + ie];
        for( int ieppV = 0; ieppV < neppV; ++ieppV )
        {
          const int ievt = ievt00 + ieppV;
          helMEs[(size_t)ihel * maxtry0 + ievt] = allMEs[ievt];
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
          const int ievt2 = ievt00 + ieppV + neppV;
          helMEs[(size_t)ihel * maxtry0 + ievt2] = allMEs[ievt2];
#endif
        }
      }
      // C-parity test of this (flavor, page). The largest |M|^2 is the scale a
      // difference has to be significant against: a RELATIVE test alone
      // compares the roundoff noise of two numerically-zero rows against itself
      // and fails at random -- which latched "not C-symmetric" on manifestly
      // C-symmetric processes (the MHV-vanishing gluon configurations of
      // u u~ > g g sit at |M|^2 ~ 1e-30 out of ~10), silently disabling the
      // dedup. A row that far below the largest cannot bias the helicity sum
      // whichever way it is paired, while a genuine parity violation shows up
      // at the relative level. One verdict for every crossing.
      // FP32 amplitudes (FPTYPE=f and the default v) round at ~1e-7 per
      // operation: an FP64 tolerance there switches the dedup off (all ncomb
      // rows evaluated, the mirrored half outside the hel-recycling table: v
      // ran 1.7x slower than d on g g > t t~ g g). Measured on the scan
      // points (simd_128, FP32), the mirror rows of C-symmetric processes
      // differ by up to 7e-7 of the largest |M|^2 and 1.3e-5 of the pair
      // (g g > t t~ g g (g), u u~ > t t~ g g), a genuine parity violation by
      // O(1) on both (0.7 for u u~ > e+ e-, u u~ > z g g). A pair is flagged
      // only above both FP32 tolerances (1e-5): the cut against the largest
      // |M|^2 stays ~15x above the roundoff (as the verdict latches, one
      // harder point of the run must not switch the dedup off).
      for( int part = 0; part < nscanpart; part++ )
      {
#if defined MADMATRIX_FPTYPE_FLOAT
        const fptype_scan csymRel = (fptype_scan)1e-5, csymAbs = (fptype_scan)1e-5;
#else
        const fptype_scan csymRel = (fptype_scan)1e-6, csymAbs = (fptype_scan)1e-12;
#endif
        fptype_scan mmax = (fptype_scan)0.;
        for( int h = 0; h < ncomb; h++ )
          for( int ie = 0; ie < neppV; ++ie )
          {
            const fptype_scan me = scan_part( me_scan[h][ie], part );
            const fptype_scan v = me < (fptype_scan)0. ? -me : me;
            if( v > mmax ) mmax = v;
          }
        for( int h = 0; h < ncomb; h++ )
        {
          if( cFlip[h] > h )
          {
            for( int ie = 0; ie < neppV; ++ie )
            {
              const fptype_scan a = scan_part( me_scan[h][ie], part );
              const fptype_scan b = scan_part( me_scan[cFlip[h]][ie], part );
              fptype_scan d = a - b;
              if( d < (fptype_scan)0. ) d = -d;
              const fptype_scan aa = a < (fptype_scan)0. ? -a : a;
              const fptype_scan bb = b < (fptype_scan)0. ? -b : b;
              if( d > csymRel * ( aa + bb ) && d > csymAbs * mmax )
                cCsymBad = true;
            }
          }
        }
      }
      cCsymScanned = true; // a full ncomb-row comparison has been made
    }
    // a helicity is good for this extended flavor id if it is above limhel/ncomb
    // of the sum over helicities at one of the events -- not exactly 0 with a
    // massive leg (see limhel) -- OR-ed over the ids: one list for every crossing
    const double relhel = hel_massive ? 0. : limhel;
    bool* isGoodHelThisFlavor = isGoodHelFlavor != nullptr ? isGoodHelFlavor + ( iflav % nmaxflavor ) * ncomb : nullptr;
    for( int ievt = 0; ievt < maxtry; ++ievt )
    for( int part = 0; part < nscanpart; part++ )
    {
      fptype_scan sumhel = 0;
      for( int ihel = 0; ihel < ncomb; ihel++ ) sumhel += std::abs( scan_part( helMEs[(size_t)ihel * maxtry0 + ievt], part ) );
      for( int ihel = 0; ihel < ncomb; ihel++ )
        if( std::abs( scan_part( helMEs[(size_t)ihel * maxtry0 + ievt], part ) ) > sumhel * relhel / ncomb )
        {
          isGoodHel[ihel] = true;
          if( isGoodHelThisFlavor != nullptr ) isGoodHelThisFlavor[ihel] = true;
        }
    }
    } // end loop over flavor combinations (per-flavor good-helicity union)
    close_good_hel( isGoodHel, cHel );
    if( isGoodHelFlavor != nullptr )
      for( int iflavor = 0; iflavor < nmaxflavor; iflavor++ ) close_good_hel( isGoodHelFlavor + iflavor * ncomb, cHel );
#ifdef MADMATRIX_HR_CHECK
    hrCheck = nullptr;
    // stale if it is at one of the scans of an instance (until reset_good_helicities, umami.cc)
    if( hr_check_stale( check, isGoodHel ) ) params.hrStale = true;
#endif
    return maxtry;
  }

  //--------------------------------------------------------------------------

  int                                          // output: nGoodHel (the number of good helicity combinations out of ncomb)
  sigmaKin_setGoodHel( ProcessParameters& params, // output: the good helicities of the process
                       const bool* isGoodHel,    // input: isGoodHel[ncomb] - host array
                       const bool* isGoodHelFlavor ) // input: isGoodHelFlavor[nmaxflavor*ncomb] (nullptr: isGoodHel for every flavor)
  {
    int nGoodHel = 0;
    int goodHel[ncomb] = { 0 }; // all zeros https://en.cppreference.com/w/c/language/array_initialization#Notes
    for( int ihel = 0; ihel < ncomb; ihel++ )
    {
      if( isGoodHel[ihel] )
      {
        goodHel[nGoodHel] = ihel;
        nGoodHel++;
      }
    }
    params.nGoodHel = nGoodHel;
    params.nGoodHelRows = nGoodHel; // before the C-parity reduction: the count of every backend
    for( int ihel = 0; ihel < ncomb; ihel++ ) params.goodHel[ihel] = goodHel[ihel];
    {
      // All-or-nothing C-parity verdict. cCsymScanned is the load-bearing term:
      // if the validating scan never ran (cached good helicities, an API caller
      // reaching setGoodHel on its own) the flag must default to OFF, never to
      // ON -- trusting an un-run scan is how this dedup was once silently
      // enabled on a parity-violating process.
      params.csymOk = cCsymScanned && !cCsymBad;
      cCsymScanned = false; // one scan, one verdict
      for( int h = 0; h < ncomb; h++ )
        if( isGoodHel[h] && ( cFlip[h] == h || !isGoodHel[cFlip[h]] ) ) params.csymOk = false;
#ifdef MADMATRIX_NOCSYM
      params.csymOk = false; // ablation knob: force the full helicity sum
#endif
      if( params.csymOk )
      {
        // Keep only the lower-index representative of every C-parity pair.
        // sigmaKin counts each one twice and csym_selected_row hands back the
        // representative or its mirror at equal rate, so this is exact rather
        // than approximate: the dropped rows have an identical |M|^2.
        int n = 0;
        for( int g = 0; g < nGoodHel; g++ )
          if( goodHel[g] < cFlip[goodHel[g]] ) { params.goodHel[n] = goodHel[g]; n++; }
        for( int h = n; h < ncomb; h++ ) params.goodHel[h] = 0;
        params.nGoodHel = n;
        nGoodHel = n;
      }
    }
    // The rows of each flavor, as bits over the positions in params.goodHel. A
    // C-parity representative stands for its mirror too: it is kept for a flavor
    // that has either (they have the same |M|^2 when the dedup holds).
    // Only without split amplitude orders (nampso == 1): there a row whose |M|^2
    // vanishes for a flavor has vanishing jamps, and skipping it changes nothing.
    // With them, the scan sees the |M|^2 of the chosen squared orders (an
    // interference such as QED^2==2), which can vanish for a flavor while the jamps
    // of the row do not: they still weigh the colour choice (jamp2) and the squared
    // orders captured for every order (allSquaredOrderMEs). Every flavor keeps the
    // union there, as on GPU, which chooses the same colours.
    for( int iflavor = 0; iflavor < nmaxflavor; iflavor++ )
    {
      unsigned long long* mask = params.goodHelFlavor[iflavor];
      for( int w = 0; w < ProcessParameters::nGoodHelWords; w++ ) mask[w] = 0;
      const bool* flavorGood = isGoodHelFlavor != nullptr && nampso == 1 ? isGoodHelFlavor + iflavor * ncomb : nullptr;
      for( int ighel = 0; ighel < params.nGoodHel; ighel++ )
      {
        const int ihel = params.goodHel[ighel];
        const bool good = flavorGood == nullptr || flavorGood[ihel] || ( params.csymOk && flavorGood[cFlip[ihel]] );
        if( good ) mask[ighel / 64] |= 1ULL << ( ighel % 64 );
      }
    }
#ifdef MG_HR_PROBE
    // --hel_recycling warm-up: the good helicities and, for each, the amplitudes
    // the probe never saw alive, in the protocol the madevent warm-up prints.
    // The rows the helicity loop reads: after the C-parity reduction above,
    // only the representatives (params.goodHel), as madevent bakes them; a row
    // the run time asks for and the table lacks is computed without recycling.
    if( getenv( "MG_DUMP_GOODHEL" ) != nullptr )
    {
      for( int cross : hrProbeOffShell )
        printf( "HEL/OFFSHELL: %d\n", cross );
      for( int ighel = 0; ighel < params.nGoodHel; ighel++ )
        printf( "Matrix Element/Good Helicity: %d %d\n", 1, params.goodHel[ighel] + 1 );
      for( int ighel = 0; ighel < params.nGoodHel; ighel++ )
      {
        const int ihel = params.goodHel[ighel];
        if( hrProbeSeen.empty() ) break;
        for( size_t namp = 0; namp < hrProbeSeen[ihel].size(); namp++ )
          if( hrProbeSeen[ihel][namp] and !hrProbeAlive[ihel][namp] )
            printf( "HEL/ZEROAMP: %d %d %d\n", 1, ihel + 1, (int)namp );
      }
    }
#endif
    return nGoodHel;
  }

  //--------------------------------------------------------------------------

  bool
  sigmaKin_csymScanBad()
  {
    return cCsymBad;
  }

  void
  sigmaKin_setCsymVerdict( const bool bad )
  {
    cCsymScanned = true;
    cCsymBad = bad;
  }

  //--------------------------------------------------------------------------

  void
  sigmaKin_setNoPhaseSpace( const int cross )
  {
    // a negative row clears them all: umami marks them anew for each instance
    if( cross < 0 )
      for( int k = 0; k < ncross; k++ ) cNoPhaseSpace[k] = false;
    if( cross > 0 && cross < ncross ) cNoPhaseSpace[cross] = true;
  }

  //--------------------------------------------------------------------------
  // Decay-aware identical-particle (broken-)symmetry factor, shared with the
  // Fortran / standalone_cpp exporters (_get_broken_symmetry_data). Two
  // entries contribute to the over-counting factor only when they have the
  // same top-level PID AND the same full decay/flavour block, so e.g. two Z
  // bosons decaying to different families are correctly distinguished.
  int
  broken_symmetry_factor( const int iflavor )
  {
    int pid_work[broken_sym_nentries];
    for( int i = 0; i < broken_sym_nentries; i++ )
      pid_work[i] = broken_sym_pid_list[i];

    int total_factor = 1;
    for( int icomp = 0; icomp < broken_sym_ncomponents; icomp++ )
    {
      int old_factor = broken_sym_component_old_factors[icomp];
      if( broken_sym_component_old_factors[icomp] > 1 )
      {
        for( int i = broken_sym_component_starts[icomp] - 1; i < broken_sym_component_ends[icomp]; i++ )
        {
          if( pid_work[i] == 0 )
            continue;
          int n_tot = 1;
          for( int j = i + 1; j < broken_sym_component_ends[icomp]; j++ )
          {
            if( pid_work[i] != pid_work[j] )
              continue;
            bool same_block = ( broken_sym_block_lengths[i] == broken_sym_block_lengths[j] );
            for( int k = 0; same_block && k < broken_sym_block_lengths[i]; k++ )
            {
              if( cFlavors[iflavor][broken_sym_block_starts[i] - 1 + k] != cFlavors[iflavor][broken_sym_block_starts[j] - 1 + k] )
                same_block = false;
            }
            if( same_block )
            {
              pid_work[j] = 0;
              n_tot = n_tot + 1;
              old_factor = old_factor / n_tot;
            }
          }
        }
      }
      total_factor = total_factor * old_factor;
    }
    return total_factor;
  }

  //--------------------------------------------------------------------------
  // Helicity choice when a helicity can contribute negatively: a squared split-order
  // selection that keeps an interference (nampso > 1). As madevent does
  // (matrix_madevent_group_v4.inc), helicity i is chosen with probability
  // |T_i| / sum_j |T_j| and the event gets sign(T_i) * sum_j |T_j|, whose average over
  // the choice is sum_j T_j: the chosen helicity then reproduces the signed per-helicity
  // |M|^2. Choosing on the signed running sum, as the positive case does, would not:
  // with mixed signs it is not a distribution, and a negative total turns it upside down.
  // ighelSum[ighel] is the running sum of T_j over the good helicities j <= ighel, as the
  // helicity loop leaves it. Returns the |M|^2 of the event (before the helicity/color
  // average and the channel weight) and sets selhel; a vanishing |M|^2 returns 0 and
  // leaves selhel alone, as the positive case does, and so does a NaN or infinite
  // one, returned as is for the abnormal-ME check.
  [[maybe_unused]] static inline fptype
  select_helicity_signed( const ProcessParameters& params, // input: parameters of the process (good helicities)
                          const fptype* ighelSum,          // input: running sums over the good helicities
                          const int ngood,                 // input: number of good helicities in ighelSum
                          const unsigned int flavor_id,    // input: flavor (crossing) index of the event
                          const fptype rndhel,             // input: random number for the helicity choice
                          int& selhel )                    // output: chosen helicity (Fortran range [1,ncomb])
  {
    fptype absTotal = 0;
    for( int ighel = 0; ighel < ngood; ighel++ )
      absTotal += std::abs( ighelSum[ighel] - ( ighel > 0 ? ighelSum[ighel - 1] : 0 ) );
    if( !selectable_total( absTotal ) ) return absTotal;
    fptype absSum = 0, absLo = 0, absHi = 0;
    int ighelLast = -1; // last non-vanishing helicity, in case rndhel is not below 1
    for( int ighel = 0; ighel < ngood; ighel++ )
    {
      const fptype t = ighelSum[ighel] - ( ighel > 0 ? ighelSum[ighel - 1] : 0 );
      if( t == 0 ) continue;
      ighelLast = ighel;
      absLo = absSum;
      absSum += std::abs( t );
      absHi = absSum;
      if( rndhel < absSum / absTotal ) // the last ratio is exactly 1 (same terms, same order)
        break;
    }
    const fptype tLast = ighelSum[ighelLast] - ( ighelLast > 0 ? ighelSum[ighelLast - 1] : 0 );
    // The same row choice as the positive case (selected_helicity): the lane's own
    // crossed helicity code with crossing, and the C-parity partner of a
    // de-duplicated representative picked within its |T| bin [absLo, absHi)
    selhel = selected_helicity( params, ighelLast, flavor_id, rndhel * absTotal, absLo, absHi ); // NB Fortran [1,ncomb], madmatrix [0,ncomb-1]
    return std::copysign( absTotal, tLast );
  }

  //--------------------------------------------------------------------------
  // Evaluate |M|^2, part independent of incoming flavour

  void
  sigmaKin( const ProcessParameters& params,   // input: parameters of the process
            const fptype_momenta* allmomenta,  // input: momenta[nevt*npar*4]
            const fptype* allcouplings,        // input: couplings[nevt*ndcoup*2]
            const unsigned int* iflavorVec,    // input: index of the flavor combination
            const fptype* allrndhel,           // input: random numbers[nevt] for helicity selection
            const fptype* allrndcol,           // input: random numbers[nevt] for color selection
            const unsigned int* allChannelIds, // input: multichannel channelIds[nevt] (1 to #diagrams); nullptr to disable single-diagram enhancement (fix #899)
            const fptype* allrnddiagram,       // input: random numbers[nevt] for channel sampling
            fptype* allMEs,                    // output: allMEs[nevt], |M|^2 final_avg_over_helicities
            int* allselhel,                    // output: helicity selection[nevt]
            int* allselcol,                    // output: helicity selection[nevt]
            fptype_amp* allNumerators,         // tmp: multichannel numerators[nevt], running_sum_over_helicities
            fptype_amp* allDenominators,       // tmp: multichannel denominators[nevt], running_sum_over_helicities
            unsigned int* allDiagramIdsOut,    // output: multichannel channelIds[nevt] (1 to #diagrams)
            bool mulChannelWeight,             // if true, multiply channel weight to ME output
            const int nevt,                    // input: #events (for cuda: nevt == ndim == gpublocks*gputhreads)
            const bool sampleSignedHelicity,   // input: choose the helicity on |T_i| and return sign(T_i)*sum|T| (split orders only)
            const int* allihel,
            fptype* allSquaredOrderMEs,
            const std::size_t squaredOrderStride )               // input: helicity index [0,ncomb) of each event[nevt]; nullptr to sum over the good helicities
  {
    mgDebugInitialise();

    if( allSquaredOrderMEs != nullptr && allihel == nullptr && params.csymOk )
    {
      ProcessParameters fullParams = params;
      bool learned[ncomb] = {};
      for( int i = 0; i < params.nGoodHel; ++i )
      {
        const int h = params.goodHel[i];
        learned[h] = true;
        learned[cFlip[h]] = true;
      }
      fullParams.nGoodHel = 0;
      for( int h = 0; h < ncomb; ++h )
        if( learned[h] ) fullParams.goodHel[fullParams.nGoodHel++] = h;
      fullParams.nGoodHelRows = fullParams.nGoodHel;
      fullParams.csymOk = false;
      // goodHelFlavor indexes positions in goodHel, which this list renumbers: every
      // flavor gets every row (the union, as sigmaKin_setGoodHel sets with nampso > 1,
      // the only case that captures the squared orders)
      for( int iflavor = 0; iflavor < nmaxflavor; iflavor++ )
        for( int w = 0; w < ProcessParameters::nGoodHelWords; w++ )
          fullParams.goodHelFlavor[iflavor][w] = 0;
      for( int iflavor = 0; iflavor < nmaxflavor; iflavor++ )
        for( int ighel = 0; ighel < fullParams.nGoodHel; ighel++ )
          fullParams.goodHelFlavor[iflavor][ighel / 64] |= 1ULL << ( ighel % 64 );
      sigmaKin( fullParams, allmomenta, allcouplings, iflavorVec, allrndhel, allrndcol,
                allChannelIds, allrnddiagram, allMEs, allselhel, allselcol,
                allNumerators, allDenominators, allDiagramIdsOut, mulChannelWeight,
                nevt, sampleSignedHelicity, allihel, allSquaredOrderMEs, squaredOrderStride );
      return;
    }

    // SANITY CHECKS for madmatrix code generation
    {
      // nprocesses == 2 may happen for "mirror processes" such as P0_uux_ttx within pp_tt012j (see PR #754)
      static_assert( nproc == 1 || nproc == 2, "Assume nprocesses == 1 or 2" );
      static_assert( proc_id == 1, "Assume process_id == 1" );
    }

    using E_ACCESS = HostAccessMatrixElements; // non-trivial access: buffer includes all events
    using NUM_ACCESS = HostAccessNumerators;   // non-trivial access: buffer includes all events
    using DEN_ACCESS = HostAccessDenominators; // non-trivial access: buffer includes all events

    // The good helicities of the process
    const int cNGoodHel = params.nGoodHel;
    const int* cGoodHel = params.goodHel;

    // === PART 0 - INITIALISATION (before calculate_jamps) ===
    // Reset the "matrix elements" - running sums of |M|^2 over helicities for the given event
    const int npagV = nevt / neppV;
    for( int ipagV = 0; ipagV < npagV; ++ipagV )
    {
      const int ievt0 = ipagV * neppV;
      fptype* MEs = E_ACCESS::ieventAccessRecord( allMEs, ievt0 );
      fptype_sv& MEs_sv = E_ACCESS::kernelAccess( MEs );
      MEs_sv = fptype_sv{ 0 };
      fptype_amp* numerators = NUM_ACCESS::ieventAccessRecord( allNumerators, ievt0 * ndiagrams );
      fptype_amp* denominators = DEN_ACCESS::ieventAccessRecord( allDenominators, ievt0 );
      fptype_amp_sv* numerators_sv = NUM_ACCESS::kernelAccessP( numerators );
      fptype_amp_sv& denominators_sv = DEN_ACCESS::kernelAccess( denominators );
      for( int i = 0; i < ndiagrams; ++i )
      {
        numerators_sv[i] = fptype_amp_sv{ 0 };
      }
      denominators_sv = fptype_amp_sv{ 0 };
    }

    // === PART 1 - HELICITY LOOP: CALCULATE WAVEFUNCTIONS ===
    // (using precomputed good helicities)
    // With allihel, each event has a single helicity of its own instead: the "loop" is one
    // evaluation in which the events of a SIMD page carry different helicities in lock-step,
    // and everything below (color sum, color and channel choice) runs on that one helicity.
    const int nhelEval = ( allihel != nullptr ? 1 : cNGoodHel );
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
    // Mixed fptypes #537: float for color algebra and double elsewhere
    // Delay color algebra and ME updates (only on even pages)
    assert( npagV % 2 == 0 );     // SANITY CHECK for mixed fptypes: two neppV-pages are merged to one 2*neppV-page
    const int npagV2 = npagV / 2; // loop on two SIMD pages (neppV events) at a time
#else
    const int npagV2 = npagV; // loop on one SIMD page (neppV events) at a time
#endif
    // The good-helicity loop bound: the (possibly C-parity halved) good
    // helicity count, the same for every lane (crossed or not)
    const int nGoodLoop = cNGoodHel;
#ifdef _OPENMP
    // OMP multithreading #575 (NB: tested only with gcc11 so far)
#define _OMPLIST0 cHel, allcouplings, allMEs, allmomenta, allrndcol, allrndhel, allselcol, allselhel, allihel, params, cNGoodHel, cGoodHel, nhelEval, nGoodLoop, npagV2, sampleSignedHelicity, allSquaredOrderMEs, squaredOrderStride
#define _OMPLIST1 , allDenominators, allNumerators, allChannelIds, allDiagramIdsOut, allrnddiagram, iflavorVec, madmatrix::icolamp, madmatrix::channel2iconfig
#pragma omp parallel for default( none ) shared( _OMPLIST0 _OMPLIST1 )
#undef _OMPLIST0
#undef _OMPLIST1
#endif // _OPENMP
    for( int ipagV2 = 0; ipagV2 < npagV2; ++ipagV2 )
    {
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
      const int ievt00 = ipagV2 * neppV * 2; // loop on two SIMD pages (neppV events) at a time
#else
      const int ievt00 = ipagV2 * neppV; // loop on one SIMD page (neppV events) at a time
#endif
      // Running sum of partial amplitudes squared for event by event color selection (#402)
      fptype_amp_sv jamp2_sv[nParity * ncolor_flow] = {};
      fptype_sv MEs_ighel[ncomb] = {}; // sum of MEs for all good helicities up to ighel (first - and/or only - neppV page)
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
      fptype_sv MEs_ighel2[ncomb] = {}; // sum of MEs for all good helicities up to ighel (second neppV page)
#endif

      // Per-lane C-parity weight: 1 where this lane's helicity sum was
      // de-duplicated (every good helicity then stands for two rows), 0
      // otherwise. Materialised once per page and consumed by the scalar
      // helicity loop, the BLAS batch and the recycled page alike: letting
      // them drift apart is what once made the batch return exactly half of
      // |M|^2. With allihel there is no sum: each event is evaluated for its
      // own helicity, which stands for itself only.
      fptype_sv csymExtra{};
      for( int ie = 0; ie < neppV; ie++ )
        reinterpret_cast<fptype*>( &csymExtra )[ie] = ( allihel == nullptr && csym_lane_on( params, iflavorVec[ievt00 + ie] ) ) ? (fptype)1. : (fptype)0.;
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
      fptype_sv csymExtra2{};
      for( int ie = 0; ie < neppV; ie++ )
        reinterpret_cast<fptype*>( &csymExtra2 )[ie] = ( allihel == nullptr && csym_lane_on( params, iflavorVec[ievt00 + neppV + ie] ) ) ? (fptype)1. : (fptype)0.;
#endif
      // the good helicities of the flavor of this page (page_hel_mask)
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
      const PageHelMask helMask = page_hel_mask( params, iflavorVec, ievt00, 2 * neppV );
#else
      const PageHelMask helMask = page_hel_mask( params, iflavorVec, ievt00, neppV );
#endif

#ifdef MADMATRIX_HEL_RECYCLING
      // --hel_recycling: the recycled block for every helicity row of this page at
      // once, then the helicity loop below, one row at a time (see hr_page) --
      // unless its tables are too big for this SIMD width (hrUseRecycling), or
      // each event has a helicity of its own (allihel: the recycled rows are made
      // for the good helicities, not per SIMD lane)
      if( hrUseRecycling && allihel == nullptr && !params.hrStale && allSquaredOrderMEs == nullptr )
      {
        hr_page( params, allmomenta, allcouplings, iflavorVec, allMEs, allNumerators, allDenominators, jamp2_sv, MEs_ighel,
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
                 MEs_ighel2, csymExtra, &csymExtra2,
#else
                 nullptr, csymExtra, nullptr,
#endif
                 allChannelIds != nullptr || allrnddiagram != nullptr, helMask, ievt00 );
      }
      else
#endif
      {
#ifdef MADMATRIX_HEL_RECYCLING
      if( !hrUseRecycling ) hr_declined();
#endif

      // The color matrix does not depend on the helicity, so for a large-enough color matrix
      // (ColorMatrixData::shouldUseBlas) it pays to keep the jamps of every good helicity and
      // hand them all to BLAS in one call after the loop instead of the per-helicity color sum.
#ifdef MADMATRIX_CPP_HAS_BLAS
      // The BLAS buffers below hold one ncolor jamp vector per helicity (cpp_blas_wanted is false once split)
      static_assert( !ColorMatrixData::shouldUseBlas || nampso == 1, "the BLAS color sum does not pair split amplitude orders" );
      if( ColorMatrixData::shouldUseBlas )
      {
        static thread_local std::vector<cxtype_sv> ghelJamp_sv( (size_t)ncomb * nParity * ncolor );
        for( int ighel = 0; ighel < nhelEval; ighel++ )
        {
          const int ihel = ( allihel != nullptr ? -1 : cGoodHel[ighel] ); // unused with allihel
          cxtype_sv* jamp_sv = ghelJamp_sv.data() + (size_t)ighel * nParity * ncolor;
          for( int i = 0; i < nParity * ncolor; i++ ) jamp_sv[i] = cxzero_sv<cxtype_sv>(); // calculate_jamps accumulates into jamp_sv
          if( allihel == nullptr && !helMask.has( ighel ) ) continue; // a row of another flavor: zero jamps
          // **NB! in "mixed" precision, using SIMD, calculate_jamps computes MEs for TWO neppV pages with a single channelId! #924
          bool storeChannelWeights = allChannelIds != nullptr || allrnddiagram != nullptr;
          calculate_jamps( params, ( allihel != nullptr ? nullptr : cHel[ihel] ), allihel, allmomenta, allcouplings, iflavorVec, jamp_sv, storeChannelWeights, allNumerators, allDenominators, jamp2_sv, ievt00 );
        }
        // nhelEval may be 0 (no good helicity): the color sum of no helicity leaves allMEs at 0.
        // The C-parity weight is NOT optional here: with the de-duplication on,
        // every helicity this loop just computed stands for two. The scalar loop
        // below adds the second copy per helicity; the batch has no per-helicity
        // step to hang that on, so the same per-lane 0/1 vector goes into
        // color_sum_cpu_blas and is applied while it builds the running sums.
        if( nhelEval > 0 )
        {
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
          color_sum_cpu_blas( allMEs, MEs_ighel, MEs_ighel2, ghelJamp_sv.data(), nhelEval, ievt00,
                              reinterpret_cast<const fptype*>( &csymExtra ), reinterpret_cast<const fptype*>( &csymExtra2 ) );
#else
          color_sum_cpu_blas( allMEs, MEs_ighel, nullptr, ghelJamp_sv.data(), nhelEval, ievt00,
                              reinterpret_cast<const fptype*>( &csymExtra ), nullptr );
#endif
        }
      }
      else
#endif // MADMATRIX_CPP_HAS_BLAS
      {
        for( int ighel = 0; ighel < nhelEval; ighel++ )
        {
          const int ihel = ( allihel != nullptr ? -1 : cGoodHel[ighel] ); // unused with allihel
          if( allihel == nullptr && !helMask.has( ighel ) )
          {
            // a row of another flavor: the running sum stays
            MEs_ighel[ighel] = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 ) );
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
            MEs_ighel2[ighel] = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 + neppV ) );
#endif
            continue;
          }
          // Snapshot the running |M|^2 sum before this helicity's contribution is
          // added, so the C-parity step below can add the very same contribution again
          const fptype_sv me1before = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 ) );
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
          const fptype_sv me2before = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 + neppV ) );
#endif
          cxtype_amp_sv jamp_sv[nParity * njampso] = {}; // fixed nasty bug (omitting 'nParity' caused memory corruptions after calling calculate_jamps)
          // **NB! in "mixed" precision, using SIMD, calculate_jamps computes MEs for TWO neppV pages with a single channelId! #924
          bool storeChannelWeights = allChannelIds != nullptr || allrnddiagram != nullptr;
          calculate_jamps( params, ( allihel != nullptr ? nullptr : cHel[ihel] ), allihel, allmomenta, allcouplings, iflavorVec, jamp_sv, storeChannelWeights, allNumerators, allDenominators, jamp2_sv, ievt00 );
          color_sum_cpu( allMEs, jamp_sv, ievt00, allSquaredOrderMEs, squaredOrderStride );
          MEs_ighel[ighel] = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 ) );
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
          MEs_ighel2[ighel] = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 + neppV ) );
#endif
          // C-parity weight 2 where the lane's sum was de-duplicated: the mirror
          // row this representative stands for has an identical |M|^2. MEs_ighel
          // is updated too -- it is the running CDF the helicity choice samples.
          {
            fptype_sv& me1 = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 ) );
            me1 = me1 + ( MEs_ighel[ighel] - me1before ) * csymExtra;
            MEs_ighel[ighel] = me1;
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
            fptype_sv& me2 = E_ACCESS::kernelAccess( E_ACCESS::ieventAccessRecord( allMEs, ievt00 + neppV ) );
            me2 = me2 + ( MEs_ighel2[ighel] - me2before ) * csymExtra2;
            MEs_ighel2[ighel] = me2;
#endif
          }
        }
      }

      } // the plain helicity loop

      // Event-by-event random choice of helicity #403. No helicity (0) unless one is
      // chosen below: a vanishing or NaN |M|^2 chooses none, and the buffer may hold
      // the previous call's choice.
      for( int ieppV = 0; ieppV < neppV; ++ieppV )
      {
        const int ievt = ievt00 + ieppV;
        allselhel[ievt] = 0;
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
        allselhel[ievt00 + ieppV + neppV] = 0;
#endif
        if( allihel != nullptr )
        {
          // No choice: each event was evaluated for its given helicity only, whose |M|^2 (signed,
          // with an interference) is the color sum above
          allselhel[ievt] = allihel[ievt] + 1; // NB Fortran [1,ncomb], madmatrix [0,ncomb-1]
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
          allselhel[ievt + neppV] = allihel[ievt + neppV] + 1;
#endif
          continue;
        }
        if constexpr( nampso > 1 )
        {
          if( sampleSignedHelicity )
          {
            fptype ighelSum[ncomb];
            for( int ighel = 0; ighel < nGoodLoop; ighel++ )
              ighelSum[ighel] = MEs_ighel[ighel][ieppV];
            if( valid_flavor_id( iflavorVec[ievt] ) )
              *E_ACCESS::ieventAccessRecord( allMEs, ievt ) = select_helicity_signed( params, ighelSum, nGoodLoop, iflavorVec[ievt], allrndhel[ievt], allselhel[ievt] );
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
            const int ievt2 = ievt00 + ieppV + neppV;
            for( int ighel = 0; ighel < nGoodLoop; ighel++ )
              ighelSum[ighel] = MEs_ighel2[ighel][ieppV];
            if( valid_flavor_id( iflavorVec[ievt2] ) )
              *E_ACCESS::ieventAccessRecord( allMEs, ievt2 ) = select_helicity_signed( params, ighelSum, nGoodLoop, iflavorVec[ievt2], allrndhel[ievt2], allselhel[ievt2] );
#endif
            continue;
          }
        }
        const bool okcdf = nGoodLoop > 0 && valid_flavor_id( iflavorVec[ievt] ) && selectable_total( MEs_ighel[nGoodLoop - 1][ieppV] );
        // The hit, or the last helicity with a weight when rndhel is not below 1
        // (a double just below 1 rounds to 1 in a float fptype, #542), as in select_helicity_signed
        int ighelSel = -1;
        for( int ighel = 0; okcdf && ighel < nGoodLoop; ighel++ )
        {
          if( MEs_ighel[ighel][ieppV] == ( ighel > 0 ? MEs_ighel[ighel - 1][ieppV] : (fptype)0 ) ) continue; // no weight
          ighelSel = ighel;
          if( allrndhel[ievt] < ( MEs_ighel[ighel][ieppV] / MEs_ighel[nGoodLoop - 1][ieppV] ) ) break;
        }
        if( ighelSel >= 0 )
        {
          // Unnormalised CDF bin [clo,chi) of the selected ighel, and the total
          // ctot the stored variate is normalised by
          const fptype ctot = MEs_ighel[nGoodLoop - 1][ieppV];
          const fptype chi = MEs_ighel[ighelSel][ieppV];
          const fptype clo = ighelSel > 0 ? MEs_ighel[ighelSel - 1][ieppV] : (fptype)0;
          allselhel[ievt] = selected_helicity( params, ighelSel, iflavorVec[ievt], allrndhel[ievt] * ctot, clo, chi ); // NB Fortran [1,ncomb], madmatrix [0,ncomb-1]
        }
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
        const int ievt2 = ievt00 + ieppV + neppV;
        const bool okcdf2 = nGoodLoop > 0 && valid_flavor_id( iflavorVec[ievt2] ) && selectable_total( MEs_ighel2[nGoodLoop - 1][ieppV] );
        int ighelSel2 = -1; // as ighelSel above
        for( int ighel = 0; okcdf2 && ighel < nGoodLoop; ighel++ )
        {
          if( MEs_ighel2[ighel][ieppV] == ( ighel > 0 ? MEs_ighel2[ighel - 1][ieppV] : (fptype)0 ) ) continue; // no weight
          ighelSel2 = ighel;
          if( allrndhel[ievt2] < ( MEs_ighel2[ighel][ieppV] / MEs_ighel2[nGoodLoop - 1][ieppV] ) ) break;
        }
        if( ighelSel2 >= 0 )
        {
          const fptype ctot = MEs_ighel2[nGoodLoop - 1][ieppV];
          const fptype chi = MEs_ighel2[ighelSel2][ieppV];
          const fptype clo = ighelSel2 > 0 ? MEs_ighel2[ighelSel2 - 1][ieppV] : (fptype)0;
          allselhel[ievt2] = selected_helicity( params, ighelSel2, iflavorVec[ievt2], allrndhel[ievt2] * ctot, clo, chi ); // NB Fortran [1,ncomb], madmatrix [0,ncomb-1]
        }
#endif
      }
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
      const int vecsize = 2 * neppV;
#else
      const int vecsize = neppV;
#endif
      unsigned int channelIdVec[vecsize] = {};
      if( allChannelIds != nullptr )
      {
        for( int ieppV = 0; ieppV < vecsize; ++ieppV )
        {
          const int ievt = ievt00 + ieppV;
          channelIdVec[ieppV] = allChannelIds[ievt];
          if( allDiagramIdsOut ) allDiagramIdsOut[ievt] = channelIdVec[ieppV];
        }
      }

      // Event-by-event random choice of channel
      if( allrnddiagram != nullptr )
      {
        for( int ieppV = 0; ieppV < vecsize; ++ieppV )
        {
          const int ievt = ievt00 + ieppV;
          // A diagram supplied by MLM takes precedence over a new random draw.
          if( channelIdVec[ieppV] != 0 ) continue;
          fptype numerator_sum = 0., normalization = 0.;
          for( unsigned int ichan = 0; ichan < madmatrix::nchannels; ichan++ )
          {
            if( madmatrix::channel2iconfig[ichan] == -1 ) continue;
            normalization += allNumerators[ievt / neppV * neppV * ndiagrams +
                                           ichan * neppV + ieppV % neppV];
          }
          // No diagram weight (a zero or NaN sum): keep the last channel, which has an
          // iconfig (#919), as the GPU does; -ffast-math could pass rnd < 0/0 instead
          channelIdVec[ieppV] = madmatrix::nchannels;
          const bool okcdf = valid_flavor_id( iflavorVec[ievt] ) && selectable_total( normalization );
          // channelIdVec ends as the hit, or as the last channel with a weight when
          // rnddiagram is not below 1 (a double just below 1 rounds to 1 in a float fptype, #542)
          for( unsigned int ichan = 0; okcdf && ichan < madmatrix::nchannels; ichan++ )
          {
            if( madmatrix::channel2iconfig[ichan] == -1 ) continue;
            const fptype numerator = allNumerators[ievt / neppV * neppV * ndiagrams +
                                                   ichan * neppV + ieppV % neppV];
            if( !( numerator > 0 ) ) continue;
            numerator_sum += numerator;
            channelIdVec[ieppV] = ichan + 1;
            if( allrnddiagram[ievt] < numerator_sum / normalization ) break;
          }
          if( allDiagramIdsOut ) allDiagramIdsOut[ievt] = channelIdVec[ieppV];
        }
      }

      // Event-by-event random choice of color #402
      if( allChannelIds != nullptr || allrnddiagram != nullptr ) // no event-by-event choice of color if channelId == 0 (fix FPE #783)
      {
        for( int ieppV = 0; ieppV < vecsize; ++ieppV )
        {
          unsigned int channelId = channelIdVec[ieppV];
          if( channelId > madmatrix::nchannels )
          {
            printf( "INTERNAL ERROR! Cannot choose an event-by-event random color for channelId=%d which is greater than nchannels=%d\n", channelId, madmatrix::nchannels );
            assert( channelId <= madmatrix::nchannels ); // SANITY CHECK #919 #910
          }
          // NB (see #877): in the array channel2iconfig, the input index uses C indexing (channelId -1), the output index uses F indexing (iconfig)
          const int iconfig = madmatrix::channel2iconfig[channelId - 1]; // map N_diagrams to N_config <= N_diagrams configs (fix LHE color mismatch #856: see also #826, #852, #853)
          if( iconfig <= 0 )
          {
            printf( "INTERNAL ERROR! Cannot choose an event-by-event random color for channelId=%d which has no associated SDE iconfig\n", channelId );
            assert( iconfig > 0 ); // SANITY CHECK #917
          }
          else if( iconfig > (int)madmatrix::nconfigSDE )
          {
            printf( "INTERNAL ERROR! Cannot choose an event-by-event random color for channelId=%d (invalid SDE iconfig=%d\n > nconfig=%d)", channelId, iconfig, madmatrix::nconfigSDE );
            assert( iconfig <= (int)madmatrix::nconfigSDE ); // SANITY CHECK #917
          }
          fptype_amp targetamp[ncolor_flow] = { 0 };
          // NB (see #877): explicitly use 'icolC' rather than 'icol' to indicate that icolC uses C indexing in [0, N_colors-1]
          for( int icolC = 0; icolC < ncolor_flow; icolC++ )
          {
            if( icolC == 0 )
              targetamp[icolC] = 0;
            else
              targetamp[icolC] = targetamp[icolC - 1];
            if( madmatrix::icolamp[iconfig - 1][icolC] ) targetamp[icolC] +=
              jamp2_sv[icolC + ncolor_flow * ( ieppV / neppV )][ieppV % neppV];
          }
          const int ievt = ievt00 + ieppV;
          allselcol[ievt] = 0; // no color unless one is chosen below (vanishing or NaN jamp2 sum)
          const bool okcdf = valid_flavor_id( iflavorVec[ievt] ) && selectable_total( targetamp[ncolor_flow - 1] );
          // allselcol ends as the hit, or as the last flow with a weight when rndcol is
          // not below 1 (a double just below 1 rounds to 1 in a float fptype, #542)
          for( int icolC = 0; okcdf && icolC < ncolor_flow; icolC++ )
          {
            if( !( targetamp[icolC] > ( icolC > 0 ? targetamp[icolC - 1] : 0 ) ) ) continue; // no weight
            allselcol[ievt] = icolC + 1; // NB Fortran [1,ncolor], madmatrix [0,ncolor-1]
            if( allrndcol[ievt] < ( targetamp[icolC] / targetamp[ncolor_flow - 1] ) ) break;
          }
        }
      }
      else
      {
        for( int ieppV = 0; ieppV < neppV; ++ieppV )
        {
          const int ievt = ievt00 + ieppV;
          allselcol[ievt] = 0; // no color selected in Fortran range [1,ncolor] if channelId == 0 (see #931)
#if defined MADMATRIX_FPTYPE_DOUBLE and defined MADMATRIX_FPTYPE2_FLOAT
          const int ievt2 = ievt00 + ieppV + neppV;
          allselcol[ievt2] = 0; // no color selected in Fortran range [1,ncolor] if channelId == 0 (see #931)
#endif
        }
      }
    }
    // *** END OF PART 1 - C++ (loop on event pages)

    // PART 2 - FINALISATION (after calculate_jamps)
    // Get the final |M|^2 as an average over helicities/colors of the running sum of |M|^2 over helicities for the given event
    const bool storeChannelWeights = allChannelIds != nullptr || allrnddiagram != nullptr;
    for( int ipagV = 0; ipagV < npagV; ++ipagV )
    {
      const int ievt0 = ipagV * neppV;
      fptype* MEs = E_ACCESS::ieventAccessRecord( allMEs, ievt0 );
      fptype_sv& MEs_sv = E_ACCESS::kernelAccess( MEs );
      auto normalize = [&]( fptype* output )
      {
        fptype* values = E_ACCESS::ieventAccessRecord( output, ievt0 );
        fptype_sv& output_sv = E_ACCESS::kernelAccess( values );
      if constexpr( !use_crossing ) // the flavor of each lane (JampsPreamble.h: a page may hold several)
        for( int ieppV = 0; ieppV < neppV; ++ieppV )
        {
          fptype& me = reinterpret_cast<fptype*>( &output_sv )[ieppV];
          me = me * static_cast<fptype>( broken_symmetry_factor( iflavorVec[ievt0 + ieppV] % nmaxflavor ) ) / static_cast<fptype>( helcolDenominators[0] );
        }
      else
      {
        // Per-event crossing-aware denominator: the crossing may differ per
        // lane. cross==0 keeps the historical IDEN/BROKEN_SYM path; a genuine
        // crossing rebuilds it from the crossed initial-state spin*color times
        // the identical-final-state factor of the actual flavors. An invalid
        // crossing must ASSIGN 0 (not multiply), because its unphysical
        // momentum relabelling can make the lane's |M|^2 a NaN and nan*0 = nan.
        for( int ieppV = 0; ieppV < neppV; ++ieppV )
        {
          const unsigned int fid = iflavorVec[ievt0 + ieppV];
          const int dcr = (int)( fid / nmaxflavor );
          const int dfl = (int)( fid % nmaxflavor );
          fptype& me = reinterpret_cast<fptype*>( &output_sv )[ieppV];
          if( dcr == 0 )
            me *= (fptype)broken_symmetry_factor( dfl ) / helcolDenominators[0];
          else if( spincol_cross( dcr ) == 0 )
            me = (fptype)0.; // no such crossing-table row -> ME 0
          else
            me *= (fptype)1. / ( (fptype)spincol_cross( dcr ) * (fptype)ident_cross( dcr, dfl ) );
        }
      }
      };
      normalize( allMEs );
      if( allSquaredOrderMEs )
      {
        for( int iso = 0; iso < ProcessData::nsqampso; ++iso )
        {
          normalize( allSquaredOrderMEs + iso * squaredOrderStride );
        }
      }
      if( storeChannelWeights ) // fix segfault #892 (not 'channelIds[0] != 0')
      {
        // The numerators have already been accumulated over all good helicities in place (running sum
        // over the helicity loop), so there is no helicity dimension to sum here. The denominator is
        // just the sum of all numerators for this event page: derive it once and store it for the
        // downstream consumers (e.g. the multichannel amp2 output).
        fptype_amp* numerators = NUM_ACCESS::ieventAccessRecord( allNumerators, ievt0 * ndiagrams );
        fptype_amp* denominators = DEN_ACCESS::ieventAccessRecord( allDenominators, ievt0 );
        fptype_amp_sv* numerators_sv = NUM_ACCESS::kernelAccessP( numerators );
        fptype_amp_sv& denominators_sv = DEN_ACCESS::kernelAccess( denominators );
        denominators_sv = fptype_amp_sv{ 0 };
        for( int idiag = 0; idiag < ndiagrams; ++idiag )
          denominators_sv += numerators_sv[idiag];
        if( mulChannelWeight && allChannelIds != nullptr )
        {
          const unsigned int channelId = getChannelId( allChannelIds, ievt0, false );
          // A vanishing denominator means every diagram's |amp|^2 is zero for this event; clamp to the
          // smallest normal value so the channel-weight division stays finite (0/tiny is 0) rather than
          // turning a matrix element that is simply zero into a nan (see color_sum.cc fix #435 note).
          const fptype_sv safe_den = denominators_sv + std::numeric_limits<fptype>::min();
          MEs_sv *= numerators_sv[channelId - 1] / safe_den;
        }
      }
      // Without crossing, an id that names no flavor: NaN, as on GPU, in the
      // |M|^2 and the denominator, so its channel weights (amp2) too (with
      // crossing, an id past the table got the zero |M|^2 above)
      if constexpr( !use_crossing )
      {
        for( int ieppV = 0; ieppV < neppV; ++ieppV )
        {
          if( valid_flavor_id( iflavorVec[ievt0 + ieppV] ) ) continue;
          reinterpret_cast<fptype*>( &MEs_sv )[ieppV] = quiet_nan_bits<fptype>();
          if( storeChannelWeights )
            allDenominators[ievt0 + ieppV] = quiet_nan_bits<fptype_amp>(); // ARRAY[nevt]
        }
      }
    }
    mgDebugFinalise();
  }

  //--------------------------------------------------------------------------

} // end namespace

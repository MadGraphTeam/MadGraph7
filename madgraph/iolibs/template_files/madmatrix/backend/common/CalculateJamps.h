// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//==========================================================================
// calculate_jamps: the colour amplitudes of one helicity for one event page, from
// the generated diagrams of a process (EvaluateDiagrams.inc, ColorFlows.inc). The
// cpu and simd backends run the same text.
// A fragment, not a header: #include'd once in a translation unit, in the
// namespace that holds the names of one process (npar, nwf, cFlavors, ...) and the
// backend's fillHelicities, NUM_ATOMIC_ADD and MG_HR_PROBE_AMP:
// - backend/{cpu,simd}/SigmaKin.cc: the process of the library;
// - backend/common/EWSudakovUnit.cc: each EW Sudakov amplitude of an NLO Born
//   library, a process of its own compiled into the same library.
//==========================================================================

  // EvaluateDiagrams.inc of a process with many diagrams comes in pieces
  // (OneProcessExporterMadMatrix.cut_diagram_calls): each is a function of its
  // own, because one function that size does not compile in a reasonable time.
#define MG_DIAGRAMS_OPEN [&]() __attribute__( ( noinline ) ) {
#define MG_DIAGRAMS_CLOSE }();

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

#undef MG_DIAGRAMS_OPEN
#undef MG_DIAGRAMS_CLOSE

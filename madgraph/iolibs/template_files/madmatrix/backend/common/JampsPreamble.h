// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//==========================================================================
// The per-page setup the generated diagram calls read: the couplings of the
// page (dependent and fixed), its momenta, the flavor coupling views and the
// scalar iflavor. A fragment, not a header: #include'd inside the iParity loop of calculate_jamps and, for
// --hel_recycling, of calculate_all_jamps, which evaluate the same calls.
//==========================================================================
constexpr size_t nxcoup = ndcoup + nIPC; // both dependent and independent couplings
// nxcoup can be 0 (no alpha_s-dependent coupling, and only flavor couplings, e.g.
// u u~ > u u~ QED^2==4 with flavor grouping): a zero-sized array is only a compiler
// extension (and refused in GPU device code), so size them at least 1, as cIPD/cIPC
const fptype* allCOUPs[nxcoup > 0 ? nxcoup : 1];
for( size_t idcoup = 0; idcoup < ndcoup; idcoup++ )
  allCOUPs[idcoup] = CD_ACCESS::idcoupAccessBufferConst( allcouplings, idcoup ); // dependent couplings, vary event-by-event
for( size_t iicoup = 0; iicoup < nIPC; iicoup++ )
  allCOUPs[ndcoup + iicoup] = CI_ACCESS::iicoupAccessBufferConst( cIPC, iicoup ); // independent couplings, fixed for all events
// C++ kernels take input/output buffers with momenta/MEs for one specific event (the first in the current event page)
const fptype_momenta* momenta = M_ACCESS::ieventAccessRecordConst( allmomenta, ievt0 );
const fptype* COUPs[nxcoup > 0 ? nxcoup : 1];
for( size_t idcoup = 0; idcoup < ndcoup; idcoup++ )
  COUPs[idcoup] = CD_ACCESS::ieventAccessRecordConst( allCOUPs[idcoup], ievt0 ); // dependent couplings, vary event-by-event
for( size_t iicoup = 0; iicoup < nIPC; iicoup++ )
  COUPs[ndcoup + iicoup] = allCOUPs[ndcoup + iicoup]; // independent couplings, fixed for all events
// Create an array of views over the Flavor Couplings
FLV_COUPLING_ARRAY<nIPF, nMF> flvCOUPs{ cIPF_partner1, cIPF_partner2, cIPF_value };

// Dependent (event-by-event, running-alphas) flavor couplings (Step 3): the per-flavor
// values are NOT baked in (they run per event). Gather the current values of the
// underlying dependent couplings for this event page into an AOSOA buffer dpf_value
// (one nx2*neppC SIMD record per (coupling,flavor) slot, matching CD_ACCESS), then build
// an ordinary value-based view over it. Every (coupling,flavor) slot holds the running
// value of every lane, so each lane gets its own running value: at the page's flavor
// selection on a page of one flavor, at its own flavor's slot on a page of several
// (flv_lane_coupling, cpp_hel_amps_h.inc). This is the direct analogue of Fortran's
// FLV_xx%VAL(k)%P => GC_yyy(J). The vertex routines are instantiated with CDPF_ACCESS
// (= CD_ACCESS here) so get_coupling_def reads dpf_value with the right per-flavor stride.
constexpr int ndpfbuf = ( nDPF > 0 ? nDPF * nMF * CDPF_ACCESS::flv_stride : 1 );
// cppAlign is only defined for SIMD
alignas( madmatrix::cppAlign ) fptype dpf_value[ndpfbuf]{};
for( int idpf = 0; idpf < nDPF; idpf++ )
  for( int imf = 0; imf < nMF; imf++ )
  {
    const int idc = cDPF_idcoup[idpf * nMF + imf];
    if( idc >= 0 )
      CDPF_ACCESS::kernelAccess( dpf_value + ( idpf * nMF + imf ) * CDPF_ACCESS::flv_stride ) =
        CD_ACCESS::kernelAccessConst( COUPs[idc] );
  }
FLV_COUPLING_ARRAY<nDPF, nMF, CDPF_ACCESS::flv_stride> flvCOUPs_dep{ cDPF_partner1, cDPF_partner2, dpf_value };

// Scalar iflavor for the current event page: the flavour of its first lane,
// that of every lane on a page of one flavour (see below for the others).
// With crossing the per-event id is cross*nmaxflavor + flavor: the flavor
// indexes cFlavors and the flavor masks; the crossing is applied per lane by
// EvaluateDiagrams.inc.
// Without crossing an id past cFlavors names no flavor (a NaN |M|^2 in
// sigmaKin): reduced as well, it is the flavor umami grouped its page by, so
// the valid lanes sharing the page keep theirs and nothing reads out of bounds.
const unsigned int* iflavor_rec = F_ACCESS::ieventAccessRecordConst( iflavorVec, ievt0 );
const uint_sv iflavor_sv = F_ACCESS::kernelAccessConst( iflavor_rec );
const unsigned int iflavor_ext = reinterpret_cast<const unsigned int*>( &iflavor_sv )[0];
const unsigned int iflavor = iflavor_ext % (unsigned int)nmaxflavor;
// The grouped flavours of the page as bits, 64 a word, for the flavour guards
// of EvaluateDiagrams.inc (page_flavour_guard in madmatrix/model_handling.py)
constexpr int nflvwords = ( nmaxflavor + 63 ) / 64;
[[maybe_unused]] unsigned long long page_flv_bits[nflvwords] = {};
#ifdef MADMATRIX_MIXED_FLAVOR_PAGES
// The flavour of each lane (dev/notes/nlo_flavour_grouping_validation.md,
// Phase 3): a page may hold several (HelRecyclingBuild.h). Then the external
// wavefunctions take the flavour of each lane (MADMATRIX_FLV_LANES after each
// call of EvaluateDiagrams.inc) and the HELAS routines read each lane. A page
// of one flavour keeps iflavor, the flavour its wavefunctions were given.
unsigned int lane_flv[neppV];
bool page_flv_uniform = true;
for( int l = 0; l < neppV; l++ )
{
  lane_flv[l] = reinterpret_cast<const unsigned int*>( &iflavor_sv )[l] % (unsigned int)nmaxflavor;
  page_flv_uniform = page_flv_uniform && lane_flv[l] == iflavor;
  page_flv_bits[lane_flv[l] / 64] |= 1ULL << ( lane_flv[l] % 64 );
}
[[maybe_unused]] auto flv_external = [&]( auto& obj, const int leg )
{
  if( page_flv_uniform ) return;
  int lanes[neppV];
  for( int l = 0; l < neppV; l++ ) lanes[l] = cFlavors[lane_flv[l]][leg];
  flv_set_lanes( obj, lanes );
};
#else
page_flv_bits[iflavor / 64] |= 1ULL << ( iflavor % 64 );
#ifdef MADMATRIX_SIMD
// A page of several flavours would get the matrix element of its first event
for( int l = 1; l < neppV; l++ )
  if( reinterpret_cast<const unsigned int*>( &iflavor_sv )[l] % (unsigned int)nmaxflavor != iflavor ) mixed_flavor_page_error();
#endif
#endif
#ifdef MADMATRIX_NLO_PAIR_FP64
[[maybe_unused]] jij64::Externals<npar> pair_externals;
#endif

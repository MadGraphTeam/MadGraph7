// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Feb 2026.
//
// Backend-owned driver: sigmaKin, calculate_jamps, good-helicity filtering.
// The diagram/vertex-call sequence (helas_calls) is process-specific and
// lives in the P1-generated EvaluateDiagrams.inc, #include'd below.
//
// The parameters of the process (cIPD/cIPC/cIPF/bsmIndepParam, the good
// helicities) are an argument of every function and kernel here
// (ProcessParameters.h): they belong to the CPPProcess, and so to the UMAMI
// instance, evaluated. Nothing in device memory depends on them, so that the
// instances of a library are independent, also on different devices.

#include "SigmaKin.h"

#include "CPPProcess.h" // ProcessData.h, Parameters.h, HelAmps_<model>.h transitively
#include "ProcessTables.h"

#include "GpuRuntime.h"
#include "MemoryAccessAmplitudes.h"
#include "MemoryAccessChannelIds.h"
#include "MemoryAccessCouplings.h"
#include "MemoryAccessCouplingsFixed.h"
#include "MemoryAccessGs.h"
#include "MemoryAccessIflavorVec.h"
#include "MemoryAccessMomenta.h"
#include "MemoryAccessWavefunctions.h"
#include "color_sum.h" // for DeviceAccessJamp
#include "ColorData.h" // for madmatrix::nchannels/channel2iconfig/icolamp/nconfigSDE

#include <algorithm>
#include <array>
#include <cassert>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace madmatrix
{
  using namespace ProcessData;
  using namespace ProcessTables;
  using Parameters_dependentCouplings::ndcoup;   // #couplings that vary event by event (depend on running alphas QCD)
  using Parameters_independentCouplings::nicoup; // #couplings that are fixed for all events (do not depend on running alphas QCD)

  // ncolor_flow (unlike ncolor) is not in ProcessData.h: the color sum can run
  // on a smaller (DDM) basis than the color flow probabilities do, so this stays
  // a CPPProcess-generated constant (see process_class.inc/set_color_flow_lines_cpp).
  constexpr int ncolor_flow = CPPProcess::ncolor_flow;

  // Squared split orders (nampso > 1): the jamps carry an amplitude-order index,
  // njampso = ncolor * nampso of them per helicity (EvaluateDiagrams.inc offsets each
  // amplitude onto the vector of its order), and color_sum_kernel pairs them, as
  // backend/{cpu,simd} do. The device jamp buffers and DeviceAccessJamp are sized
  // njampso, which is ncolor without split orders.

  // The helicity and flavor tables of the process (ProcessData.h), the same for every
  // CPPProcess. Statically initialized: every device has them as soon as the module is
  // loaded, with nothing to copy to it.
  //
  // The crossing-table rows with no phase space at their own masses
  // (sigmaKin_setNoPhaseSpace), which the good-helicity scan skips, as cpu.
  // Marked by umami's choose_good_helicities right before the scan, on the
  // same thread, for the masses of the instance at hand.
  static thread_local bool cNoPhaseSpace[ncross] = {};
  //
  // Crossing symmetry (ProcessTables::use_crossing, from --use_crossing), as on
  // the cpu/simd backends: an event's flavor index is the EXTENDED id
  // K*nmaxflavor + flav, K a row of the crossing table. One event per thread:
  // calculate_jamps reads the thread's row once (the preamble of
  // EvaluateDiagrams.inc) and evaluates the SAME base helicity row as every
  // other thread, a leg that changed side being fed the opposite helicity with
  // the opposite NSF flag (the same all-outgoing configuration). The crossings
  // therefore share one good-helicity list, the union of their scans in
  // sigmaKin_getGoodHel (it differs from the base's own only by the
  // frame-dependent rows of a massive leg). The C-parity de-duplication is that
  // of backend/cpu (see there): a good row stands for itself and its mirror.
  struct HelicityTable
  {
    constexpr HelicityTable()
      : v()
    {
      for( int ihel = 0; ihel < ncomb; ihel++ )
        for( int ipar = 0; ipar < npar; ipar++ ) v[ihel][ipar] = tHel[ihel][ipar];
    }
    short v[ncomb][npar];
  };
  struct FlavorTable
  {
    constexpr FlavorTable()
      : v()
    {
      for( int iflav = 0; iflav < nmaxflavor; iflav++ )
        for( int ipar = 0; ipar < npar; ipar++ ) v[iflav][ipar] = tFlavors[iflav][ipar];
    }
    short v[nmaxflavor][npar];
  };
  __device__ __constant__ HelicityTable cHelTable{};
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
  __device__ __constant__ FlavorTable cFlavorTable{};

  //--------------------------------------------------------------------------

  DeviceProcessParameters::DeviceProcessParameters()
    : m_device( nullptr )
  {
    if constexpr( !processParametersByValue ) gpuMalloc( (void**)&m_device, sizeof( ProcessParameters ) );
  }

  DeviceProcessParameters::~DeviceProcessParameters()
  {
    if( m_device ) gpuFree( m_device );
  }

  void
  DeviceProcessParameters::update( const ProcessParameters& params )
  {
    if( m_device ) gpuMemcpy( m_device, &params, sizeof( ProcessParameters ), gpuMemcpyHostToDevice );
  }

  // The kernel argument: the parameters themselves, or their device copy
  static inline void
  setArg( ProcessParameters& arg, const ProcessParameters& params, const ProcessParameters* /*device*/ ) { arg = params; }
  static inline void
  setArg( const ProcessParameters*& arg, const ProcessParameters& /*params*/, const ProcessParameters* device ) { arg = device; }

  ProcessParametersArg
  DeviceProcessParameters::arg( const ProcessParameters& params ) const
  {
    ProcessParametersArg arg;
    setArg( arg, params, m_device );
    return arg;
  }

  //--------------------------------------------------------------------------

  // Per-event access into the ncolor_flow super-buffer of jamp2 values (one fptype_amp per event per color)
  class DeviceAccessJamp2
  {
  public:
    static __device__ inline fptype_amp&
    kernelAccessIcol( fptype_amp* buffer, const int icol )
    {
      const int nevt = gridDim.x * blockDim.x;
      const int ievt = blockDim.x * blockIdx.x + threadIdx.x;
      return buffer[icol * nevt + ievt];
    }
    static __device__ inline const fptype_amp&
    kernelAccessIcolConst( const fptype_amp* buffer, const int icol )
    {
      const int nevt = gridDim.x * blockDim.x;
      const int ievt = blockDim.x * blockIdx.x + threadIdx.x;
      return buffer[icol * nevt + ievt];
    }
  };

  //--------------------------------------------------------------------------

  // Initial-state spin*color average of the process crossing-table row
  // `cross` crosses into; 0 for a row out of range, which normalise_output
  // turns into a zero ME (as on cpu).
  __device__ inline int
  spincol_cross( int cross )
  {
    return ( cross >= 0 && cross < ncross ) ? xspincol_tab[cross] : 0;
  }

  // Whether an event's flavor id names a flavor of this process, as on cpu
  // (backend/cpu valid_flavor_id): an index of cFlavors or, with crossing, an
  // extended id whose crossing-table row exists. Any other id gets no helicity,
  // colour or diagram choice, and normalise_output gives it a NaN |M|^2 without
  // crossing, 0 with (a row past the table, as in the Fortran crossing code).
  __device__ inline bool
  valid_flavor_id( const unsigned int flavor_id )
  {
    if constexpr( use_crossing )
      return spincol_cross( (int)( flavor_id / (unsigned int)nmaxflavor ) ) != 0;
    else
      return flavor_id < (unsigned int)nmaxflavor;
  }

  // Whether the total of a running |M|^2, jamp2 or diagram-weight sum can drive
  // an event-by-event choice: the device copy of backend/cpu selectable_total. A
  // zero, infinite or NaN total chooses nothing (helicity/colour 0, the fallback
  // channel). The exponent bits of a volatile copy are read (CUDA/HIP bit-cast
  // intrinsics), not isnan/isinf or a comparison, which fast math may fold away
  // (then a NaN ratio passes rnd < ratio). For a float or a double fptype.
  template<typename T>
  __device__ inline bool
  selectable_total( const T total )
  {
    static_assert( sizeof( T ) == sizeof( double ) || sizeof( T ) == sizeof( float ) );
    volatile T vtotal = total;
    const T t = vtotal;
    if constexpr( sizeof( T ) == sizeof( double ) )
    {
      const unsigned long long bits = (unsigned long long)__double_as_longlong( t );
      if( ( bits & 0x7ff0000000000000ULL ) == 0x7ff0000000000000ULL ) return false;
    }
    else
    {
      const unsigned int bits = __float_as_uint( t );
      if( ( bits & 0x7f800000U ) == 0x7f800000U ) return false;
    }
    return t != 0;
  }

#ifdef MADMATRIX_DOUBLEDOUBLE
  // FPTYPE=dd: a normalized double-double is zero, infinite or NaN through its high word.
  __device__ inline bool
  selectable_total( const fptype total ) { return selectable_total( total.hi() ); }
#endif

  // Identical-final-state factor of the crossed process: the device copy of
  // backend/cpu ident_cross (see there).
  __device__ int
  ident_cross( int cross, int iflavor )
  {
    const auto& cFlavors = cFlavorTable.v;
    int perm[npar], ic[npar];
    cross_pinv( cross, perm, ic );
    int bpid[npar];
    for( int k = 0; k < npar; k++ )
      bpid[k] = ( ic[k] == 1 ) ? ids_base[perm[k]] : antipid_base[perm[k]];
    bool used[npar];
    for( int k = 0; k < npar; k++ ) used[k] = false;
    int fact = ident_resonance_tab[iflavor];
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

  // The row a C-parity representative reports: itself or its mirror at equal
  // rate, the coin recycled from where rnd fell in its CDF bin [lo,hi) (see
  // csym_selected_row in backend/cpu)
  __device__ inline int
  csym_selected_row( const bool csym, const int ihel, const fptype rnd, const fptype lo, const fptype hi )
  {
    const fptype w = hi - lo;
    if( !csym || !( w > (fptype)0 ) || rnd - lo < (fptype)0.5 * w ) return ihel;
    const auto& cHel = cHelTable.v;
    for( int j = 0; j < ncomb; j++ )
    {
      bool mirror = true;
      for( int k = 0; k < npar; k++ )
        if( cHel[j][k] != -cHel[ihel][k] ) mirror = false;
      if( mirror ) return j;
    }
    return ihel;
  }

  // Reported (Fortran-indexed) helicity code of the base row `base_ihel`
  // evaluated for this flavor id: the crossed process's own canonical code for
  // a crossed event, the row+1 otherwise -- the device copy of backend/cpu
  // selected_hel_code (see there for the convention).
  __device__ inline int
  selected_hel_code( int base_ihel, unsigned int flavor_id )
  {
    const auto& cHel = cHelTable.v;
    const int xcross = (int)( flavor_id / nmaxflavor );
    if( xcross == 0 ) return base_ihel + 1;
    if( xcross >= ncross ) return 0;
    int xperm[npar], xic[npar];
    cross_pinv( xcross, xperm, xic );
    int code = 0;
    for( int k = 0; k < npar; k++ )
    {
      // the base row's value, negated for a leg that changed side (xic -1)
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

  // The inverse of selected_hel_code, 0-based: the base row evaluated for the
  // helicity code `code` (UMAMI_IN_HELICITY_INDEX) of an event with this flavor
  // id -- the device copy of backend/cpu base_row_of_code (see there).
  __device__ inline int
  base_row_of_code( int code, unsigned int flavor_id )
  {
    const auto& cHel = cHelTable.v;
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

  // Multichannel numerators of the current event (CUDA thread), see numeratorsIndex.
  template<typename Fp>
  class DeviceNumerators
  {
  public:
    __device__ explicit DeviceNumerators( Fp* buffer )
      : m_event( buffer + numeratorsIndex( blockDim.x * blockIdx.x + threadIdx.x, 0 ) ) {}
    __device__ Fp& operator[]( const int idiag ) const { return m_event[idiag * neppN]; }
  private:
    Fp* m_event;
  };

  //--------------------------------------------------------------------------

  // SCALAR channelId for the current event (CUDA)
  __device__ INLINE unsigned int
  gpu_channelId( const unsigned int* allChannelIds )
  {
    unsigned int channelId = 0; // disable multichannel single-diagram enhancement unless allChannelIds != nullptr
    using CID_ACCESS = DeviceAccessChannelIds; // non-trivial access: buffer includes all events
    if( allChannelIds != nullptr )
    {
      const unsigned int* channelIds = allChannelIds;                            // fix #899 (distinguish channelIds and allChannelIds)
      const uint_sv channelIds_sv = CID_ACCESS::kernelAccessConst( channelIds ); // fix #895 (compute this only once for all diagrams)
      // NB: channelIds_sv is a scalar in CUDA
      channelId = channelIds_sv;
      assert( channelId > 0 ); // SANITY CHECK: scalar channelId must be > 0 if multichannel is enabled (allChannelIds != nullptr)
    }
    return channelId;
  }

  //--------------------------------------------------------------------------

  __global__ void
  computeDependentCouplings( MADMATRIX_GRID_CONSTANT const ProcessParametersArg params, const fptype* allgs, fptype* allcouplings )
  {
    using G_ACCESS = DeviceAccessGs;
    using C_ACCESS = DeviceAccessCouplings;
    G2COUP<G_ACCESS, C_ACCESS>( allgs, allcouplings, deref( params ).bsmIndepParam );
  }

  //--------------------------------------------------------------------------

  // The mass an external leg marked off-shell ('*': MadSpin's decaying particles)
  // is evaluated with: the invariant mass of its momentum, as in the Fortran
  // standalone output (SQRT(P(0,i)**2-...)) and the C++ backends; one event per
  // thread. The pole mass comes first only for the code generator, which maps
  // it to its parameter.
  template<class M_ACCESS>
  __device__ inline fptype_amp
  offshell_mass( const fptype_amp poleMass, const fptype_momenta* momenta, const int ipar )
  {
    (void)poleMass;
    const fptype_momenta e = M_ACCESS::kernelAccessIp4IparConst( momenta, 0, ipar );
    const fptype_momenta px = M_ACCESS::kernelAccessIp4IparConst( momenta, 1, ipar );
    const fptype_momenta py = M_ACCESS::kernelAccessIp4IparConst( momenta, 2, ipar );
    const fptype_momenta pz = M_ACCESS::kernelAccessIp4IparConst( momenta, 3, ipar );
    const fptype_momenta m2 = e * e - px * px - py * py - pz * pz;
    return static_cast<fptype_amp>( m2 > 0 ? sqrt( m2 ) : 0 );
  }

  //--------------------------------------------------------------------------

  // Accumulate a multichannel numerator contribution in place. All good-helicity
  // blocks/streams for a given event race on the same numerator slot (the helicity
  // dimension has been removed to save memory), so an atomicAdd is mandatory.
#define NUM_ATOMIC_ADD( DST, VAL ) atomicAdd( &( DST ), VAL )

  // --hel_recycling on GPU. The GPU backend never builds the recycled block of
  // backend/{cpu,simd}/SigmaKin.cc, by design: it makes every helicity row of an
  // event in one thread and keeps every amplitude of every row until the color
  // flows (g g > t t~ g g g: 3.9 MB of amplitudes and 0.5 MB of wavefunctions per
  // event), where a GPU thread holds one helicity of one event; and the GPU
  // already runs the helicities in parallel (blockIdx.y). What carries over is
  // the other half of recycling: an amplitude that vanishes at a helicity (a
  // cancellation zero, or one that a gauge choice makes vanish) need not be
  // computed there, nor any wavefunction that only such amplitudes read. All the
  // threads of a block share one helicity (blockIdx.y, or ihel), so the guards
  // MG_HR_WF/MG_HR_AMP that a recycled output's EvaluateDiagrams.inc puts on
  // every call branch the same way across a warp: no divergence, less
  // arithmetic, and an exact 0 where the plain build adds a rounding residual.
  //
  // HelZeroAmps.inc (written by the warm-up, see madmatrix/output.py) has the
  // (helicity, amplitude) pairs that vanish AT THE PARAMETERS THE WARM-UP RAN AT,
  // the graph of the guarded calls, and the bit of each call in the masks, -1 for
  // the calls that vanish at no helicity: their guard is a compile-time true, so
  // the kernel only branches where something can be skipped (a guard on every
  // call cost 24% on g g > t t~ g g g). At run time sigmaKin_getGoodHel evaluates
  // every amplitude of every helicity on its sample events (nothing skipped,
  // MG_HR_PROBE_AMP records |amp|^2 of the ones that may vanish, and the largest
  // |jamp|^2 is their scale), so that sigmaKin_setGoodHel keeps only the zeros
  // that still vanish at the parameters of the run, says so if some do not
  // (another param_card, typically: those are computed, as hr_row_or_plain does
  // on the CPU; the run time can find fewer zeros, never more), and derives from
  // them the masks of dcHrAlive, per helicity row of cHel. Until it has run, or
  // with one helicity per event (allihel, where the threads of a warp differ),
  // nothing is skipped.
#if __has_include( "HelZeroAmps.inc" )
#define MADMATRIX_HR_GPU 1
#include "HelZeroAmps.inc" // namespace hrgpu: the zero list and the graph
  static_assert( hrgpu::ncomb == ncomb, "HelZeroAmps.inc is not for this process" );
  constexpr int hrNwords = ( hrgpu::nbits + 31 ) / 32; // the calls that can be skipped (hrgpu::wfBit, hrgpu::ampBit)
  static std::vector<char> hstHrAliveRun;      // [ncomb][namp]: seen alive by the last sigmaKin_getGoodHel
  static bool hstHrProbed = false;             // hstHrAliveRun holds a scan
#ifdef MADMATRIX_HR_MASKS
  // One kernel, the per-helicity masks read at run time.
#if MADMATRIX_HR_MASK_BYTES <= 16384
  __device__ __constant__ unsigned int dcHrAlive[ncomb][hrNwords]; // read uniformly by a warp: the constant cache broadcasts it
#else
  __device__ unsigned int dcHrAlive[ncomb][hrNwords]; // too big for the 64 kB of constant memory
#endif
  __device__ __constant__ int dcHrOn = 0;      // 0: nothing is skipped (the masks are not set)
#define MG_HR_BIT( B ) ( ( B ) < 0 || hrAll || ( ( dcHrAlive[ihel][( ( B ) < 0 ? 0 : ( B ) ) >> 5] >> ( ( B ) & 31 ) ) & 1u ) )
  constexpr int nHrPat = 1;
#else
  // One kernel per zero pattern of the warm-up (hrgpu::helPat), the guards of
  // its dead calls compile-time false: no branch, no mask read, and only the
  // live code in the instruction cache. Pattern 0 computes everything: the
  // probe, a helicity whose zeros the probe saw alive, and one helicity per
  // event (allihel).
#define MADMATRIX_HR_PATTERNS 1
#define MG_HR_BIT( B ) ( hrgpu::PatAlive<HRPAT, ( B )>::value )
  constexpr int nHrPat = hrgpu::npat;
#endif
#define MG_HR_WF( K ) MG_HR_BIT( hrgpu::WfBit<( K )>::value )
#define MG_HR_AMP( N ) MG_HR_BIT( hrgpu::AmpBit<( N )>::value )
#define MG_HR_PROBE_AMP( NAMP ) \
  if( HRPAT == 0 && hrgpu::AmpBit<( NAMP )>::value >= 0 && hrProbe != nullptr ) hrProbe[( NAMP ) * nevt + ievt] = cxabs2( amp_sv[0] )
#else
#define MG_HR_WF( K ) true
#define MG_HR_AMP( N ) true
#define MG_HR_PROBE_AMP( NAMP )
#undef MADMATRIX_HR_MASKS // nothing to skip
  constexpr int nHrPat = 1;
#endif
  // The good helicities of pattern p: params.goodHel[hstPatStart[p], hstPatStart[p + 1]) (sigmaKin_setGoodHel)
  static int hstPatStart[nHrPat + 1] = {};

  //--------------------------------------------------------------------------

  // Shared-memory wavefunctions. calculate_jamps runs at the 255-register cap and spills
  // wavefunctions to local memory; the slots that hold the most reads over the longest
  // lifetimes (SharedWavefunctions.inc, by the generator) live instead in dynamic shared
  // memory, one padded record per thread, as many as fit with sharedWfBlockThreads threads
  // per block. MADMATRIX_NO_SHARED_WF turns it off.
#ifdef MADMATRIX_DIRECT_JAMPS
#include "SharedWavefunctionsDirect.inc"
#else
#include "SharedWavefunctions.inc"
#endif

  // Dynamic shared memory per block that a kernel can opt in to, by compute capability.
  constexpr size_t
  sharedWfOptinBytes( int sm )
  {
#ifdef MADMATRIX_NO_SHARED_WF
    return 0;
#else
    switch( sm )
    {
      case 70:
      case 72: return 98304;
      case 75: return 65536;
      case 80:
      case 87: return 166912;
      case 86:
      case 89:
      case 120:
      case 121: return 101376;
      case 90:
      case 100:
      case 101:
      case 103:
      case 107:
      case 110: return 232448;
      default: return 49152; // Unknown arch: no opt-in needed.
    }
#endif
  }

  constexpr int sharedWfBlockThreads = 256; // as umami launches; more threads per block are refused
  constexpr size_t sharedWfSlotBytes = np4 * sizeof( fptype_momenta_sv ) + nw6 * sizeof( cxtype_amp_sv );

  // Odd multiple of 16 bytes: the records of consecutive threads start in different banks.
  constexpr size_t
  sharedWfStride( int nslots )
  {
    const size_t chunks = ( nslots * sharedWfSlotBytes + 15 ) / 16;
    return ( chunks % 2 ? chunks : chunks + 1 ) * 16;
  }

  constexpr int
  sharedWfCount( int sm )
  {
    // FP64 on a 99 KB part lost 8% (L40S, g g > t t~ g g): the shared memory shrinks L1.
    if( sharedWfOptinBytes( sm ) < 128 * 1024 && sizeof( fptype_amp ) == 8 ) return 0;
    int nslots = 0;
    while( nslots < nSharedWfSlots && sharedWfStride( nslots + 1 ) * sharedWfBlockThreads <= sharedWfOptinBytes( sm ) ) nslots++;
    return nslots;
  }

#ifdef __CUDA_ARCH__
  constexpr int nSharedWf = sharedWfCount( __CUDA_ARCH__ / 10 );
#else
  constexpr int nSharedWf = 0; // host and HIP passes: the size comes from dSharedWfStride
#endif

  struct SharedWfRecord
  {
    fptype_momenta_sv pvec[nSharedWf > 0 ? nSharedWf : 1][np4];
    cxtype_amp_sv w[nSharedWf > 0 ? nSharedWf : 1][nw6];
  };

  constexpr size_t sharedWfStrideBytes = nSharedWf > 0 ? sharedWfStride( nSharedWf ) : 0;

  // Bytes per thread of the cubin the device runs (also PTX compiled for a newer GPU): the host reads it back.
  __device__ const size_t dSharedWfStride = sharedWfStrideBytes;

#ifdef __CUDA_ARCH__
  // After amplitudes: without it the compiler keeps the shared values in registers as well. Bit n-1 of mask
  // (generator): needed with nSharedWf = n. Every barrier costs cicc time, 1890 of them 3x on g g > t t~ g g g.
#define SHWF_RELOAD( mask ) \
  if constexpr( nSharedWf > 32 || ( nSharedWf > 0 && ( ( ( mask ) >> ( nSharedWf > 0 ? nSharedWf - 1 : 0 ) ) & 1 ) ) ) asm volatile( "" ::: "memory" )
#else
#define SHWF_RELOAD( mask )
#endif

  // Evaluate QCD partial amplitudes jamps for this given helicity from Feynman diagrams.
  // Also compute running sums over helicities adding jamp2, numerator, denominator
  // (NB: this function no longer handles matrix elements as the color sum has now been
  // moved to a separate function/kernel). This is a kernel function: it processes a
  // single event (the CUDA thread), and takes a channelId array as input. The helicity
  // may differ from one thread to the next (allihel): the external wavefunctions are
  // branch-free in the helicity (see helas.h), so the threads of a warp do not diverge.
  template<int HRPAT> // the zero pattern whose dead calls are compiled out (0: none, see MADMATRIX_HR_PATTERNS)
  __global__ void /* clang-format off */
  calculate_jamps( MADMATRIX_GRID_CONSTANT const ProcessParametersArg kparams, // input: parameters of the process
                   int ihel,                           // input: helicity index [0,ncomb) of all events (if !processAllHelicities and allihel == nullptr), else the good helicity of blockIdx.y == 0
                   const int* allihel,                 // input: helicity index [0,ncomb) of each event[nevt] (nullptr: ihel, or the good helicity blockIdx.y)
                   const fptype_momenta* allmomenta,   // input: momenta[nevt*npar*4]
                   const fptype* allcouplings,         // input: couplings[nevt*ndcoup*2]
                   const unsigned int* iflavorVec,     // input: indices of the flavor combinations
                   fptype_amp* allJamps,               // output: jamp[2*njampso*nevt] buffer for one helicity _within a super-buffer for nhel helicities_
                   bool storeChannelWeights,
                   fptype_amp* allNumerators,          // input/output: multichannel numerators[nevt], add helicity ihel
                   fptype_amp* allDenominators,        // input/output: multichannel denominators[nevt], add helicity ihel
                   fptype_amp* colAllJamp2s,           // output: allJamp2s[ncolor_flow][nevt] super-buffer, sum over col/hel (nullptr to disable)
                   const int nevt,                     // input: #events (nevt == ndim == gpublocks*gputhreads)
                   const int nhel,                     // input: #helicities in the allJamps super-buffer (nGoodHel, or 1 with allihel)
                   const bool processAllHelicities,    // input: if true, use blockIdx.y to index helicities
                   fptype_amp* hrProbe )               // output: |amp|^2[namp][nevt] of every amplitude, nothing skipped (nullptr: --hel_recycling skips, see above)
  /* clang-format on */
  {
    using M_ACCESS = DeviceAccessMomenta;         // non-trivial access: buffer includes all events
    using W_ACCESS = DeviceAccessWavefunctions;   // TRIVIAL ACCESS (no kernel splitting yet): buffer for one event
    using A_ACCESS = DeviceAccessAmplitudes;      // TRIVIAL ACCESS (no kernel splitting yet): buffer for one event
    using CD_ACCESS = DeviceAccessCouplings;      // non-trivial access (dependent couplings): buffer includes all events
    using CI_ACCESS = DeviceAccessCouplingsFixed; // TRIVIAL access (independent couplings): buffer for one event
    using CDPF_ACCESS = CI_ACCESS;                // TRIVIAL access: the running flavor couplings gathered into dpf_value for this event
    using F_ACCESS = DeviceAccessIflavorVec;      // non-trivial access: buffer includes all events
    mgDebug( 0, __FUNCTION__ );

    // The parameters of the process, read in place (see ProcessParametersArg), under the
    // names EvaluateDiagrams.inc uses
    const ProcessParameters& params = deref( kparams );
    const fptype_denom* cIPD = params.IPD;
    const fptype* cIPC = params.IPC;
    const int* cIPF_partner1 = params.IPF_partner1;
    const int* cIPF_partner2 = params.IPF_partner2;
    const fptype* cIPF_value = params.IPF_value;
    [[maybe_unused]] const fptype cBWCUTOFF = params.bwcutoff; // the $-excluded propagators (ALOHA P1D tag)
    const auto& cHel = cHelTable.v;
    const auto& cFlavors = cFlavorTable.v;

    const int ievt = blockDim.x * blockIdx.x + threadIdx.x; // index of event (thread) in grid
    if( processAllHelicities )
    {
      const int ighel = ihel + blockIdx.y;
      if( allihel == nullptr ) ihel = params.goodHel[ighel];
      allJamps = allJamps + ighel * nevt;
      // NB: the numerators buffer has NO helicity dimension anymore: all good-helicity blocks
      // for a given event accumulate in place into the same numerator slots via atomicAdd.
      // The denominators are no longer accumulated here (derived as the sum of numerators later).
    }
    // One helicity per event (nhel == 1 and gridDim.y == 1): the given helicity of this event
    // (with crossing, a crossed event's is the crossed process's own code: base_row_of_code)
    if( allihel != nullptr ) ihel = base_row_of_code( allihel[ievt], F_ACCESS::kernelAccessConst( iflavorVec ) );
    // The helicities of the external legs for this event, as the external wavefunctions take them
    fptype_amp_sv hel_sv[npar];
    for( int ipar = 0; ipar < npar; ipar++ ) hel_sv[ipar] = cHel[ihel][ipar];
#ifdef MADMATRIX_HR_MASKS
    // skip nothing when probing, with one helicity per event, or before the masks are set
    const bool hrAll = hrProbe != nullptr || allihel != nullptr || !dcHrOn;
#endif
    (void)hrProbe;

    // Local TEMPORARY variables for a subset of Feynman diagrams in the given CUDA event
    // (ievt) [NB these variables are reused several times (and re-initialised each time)
    // within the same event]. Create memory for both momenta and wavefunctions separately,
    // and later wrap them in ALOHAOBJ.
    // nWfSlots, not nwf: slots are reused, and unused ones still cost local memory and stores.
    fptype_momenta_sv pvec_sv[nWfSlots][np4];
    cxtype_amp_sv w_sv[nWfSlots][nw6]; // particle wavefunctions within Feynman diagrams
    cxtype_amp_sv amp_sv[1];           // invariant amplitude for one given Feynman diagram
    ALOHAOBJ aloha_obj[nWfSlots];
    for( int iwf = 0; iwf < nWfSlots; iwf++ ) aloha_obj[iwf] = ALOHAOBJ{ pvec_sv[iwf], w_sv[iwf] };
#ifdef __CUDA_ARCH__
    if constexpr( nSharedWf > 0 )
    {
      extern __shared__ __align__( 16 ) unsigned char sharedWfRaw[];
      SharedWfRecord* sharedWf = reinterpret_cast<SharedWfRecord*>( sharedWfRaw + threadIdx.x * sharedWfStrideBytes );
      // Unrolled: a runtime index into aloha_obj would put all of it in local memory.
#pragma unroll
      for( int k = 0; k < nSharedWf; k++ ) aloha_obj[sharedWfSlots[k]] = ALOHAOBJ{ sharedWf->pvec[k], sharedWf->w[k] };
    }
#endif
    fptype_amp* amp_fp = reinterpret_cast<fptype_amp*>( amp_sv );

    // special temporary ALOHAOBJ to hold F/Vtmp values in the combined vertex functions
    // while using the FD gauge (harmless, unused, when the model doesn't need it)
    fptype_momenta_sv pvec_sv_tmp[1][np4];
    cxtype_amp_sv w_sv_tmp[1][nw6];
    ALOHAOBJ aloha_obj_tmp[1];
    aloha_obj_tmp[0] = ALOHAOBJ{ pvec_sv_tmp[0], w_sv_tmp[0] };
    cxtype_amp_sv amp_tmp_sv[1]; // to ensure proper alignment for vector instructions
    fptype_amp* amp_tmp_fp = reinterpret_cast<fptype_amp*>( amp_tmp_sv );

    // jamp: sum (for one event) of the invariant amplitudes for all Feynman diagrams in a
    // given color combination (NB: vector cxtype_v IS initialized to 0, but scalar cxtype
    // is NOT, if "= {}" is missing!)
    // (njampso = ncolor * nampso: one vector per amplitude split order, just ncolor without them)
    cxtype_amp_sv jamp_sv[njampso] = {};
    // jampTmp: partial sums of amplitudes that several color flows share, so that they are
    // computed only once (see MadMatrixUFOHelasCallWriter.build_jamp_plan); no "= {}", each
    // one is assigned before it is ever read.
    cxtype_amp_sv jampTmp_sv[ProcessTables::nb_tmp_jamp > 0 ? ProcessTables::nb_tmp_jamp : 1];

    // === Calculate wavefunctions and amplitudes for all diagrams in all processes

    constexpr size_t nxcoup = ndcoup + nIPC; // both dependent and independent couplings
    // nxcoup can be 0: a process with no alpha_s-dependent coupling whose couplings are
    // all flavor couplings (cIPF, e.g. u u~ > u u~ QED^2==4 with flavor grouping), and a
    // zero-sized array is not allowed in device code (the host compilers take it as an
    // extension): size them at least 1, as cIPD/cIPC above
    const fptype* allCOUPs[nxcoup > 0 ? nxcoup : 1];
#ifdef __CUDACC__ // this must be __CUDACC__
#pragma nv_diagnostic push
#pragma nv_diag_suppress 186 // e.g. <<warning #186-D: pointless comparison of unsigned integer with zero>>
#endif
    for( size_t idcoup = 0; idcoup < ndcoup; idcoup++ )
      allCOUPs[idcoup] = CD_ACCESS::idcoupAccessBufferConst( allcouplings, idcoup ); // dependent couplings, vary event-by-event
    for( size_t iicoup = 0; iicoup < nIPC; iicoup++ )
      allCOUPs[ndcoup + iicoup] = CI_ACCESS::iicoupAccessBufferConst( cIPC, iicoup ); // independent couplings, fixed for all events
#ifdef __CUDACC__ // this must be __CUDACC__
#pragma nv_diagnostic pop
#endif
    // CUDA kernels take input/output buffers with momenta/MEs for all events
    const fptype_momenta* momenta = allmomenta;
    const fptype* COUPs[nxcoup > 0 ? nxcoup : 1];
    for( size_t ixcoup = 0; ixcoup < nxcoup; ixcoup++ ) COUPs[ixcoup] = allCOUPs[ixcoup];
    // Create an array of views over the Flavor Couplings
    FLV_COUPLING_ARRAY<nIPF, nMF> flvCOUPs{ cIPF_partner1, cIPF_partner2, cIPF_value };

    // Dependent (event-by-event, running-alphas) flavor couplings (Step 3): the per-flavor
    // values are NOT baked in (they run per event). Gather the current values of the
    // underlying dependent couplings for this event into dpf_value, one complex per
    // (coupling,flavor) slot, then build an ordinary value-based view over it. This is the
    // direct analogue of Fortran's FLV_xx%VAL(k)%P => GC_yyy(J). A GPU thread is one event,
    // so dpf_value is a one-event buffer, read with the trivial CDPF_ACCESS (= CI_ACCESS) by
    // the vertex routines; CD_ACCESS would add the offset of this event in the all-events
    // coupling buffer, outside dpf_value for every event past the first page.
    constexpr int ndpfbuf = ( nDPF > 0 ? nDPF * nMF * CDPF_ACCESS::flv_stride : 1 );
    fptype dpf_value[ndpfbuf]{};
    for( int idpf = 0; idpf < nDPF; idpf++ )
      for( int imf = 0; imf < nMF; imf++ )
      {
        const int idc = cDPF_idcoup[idpf * nMF + imf];
        if( idc >= 0 )
        {
          const cxtype coup = CD_ACCESS::kernelAccessConst( COUPs[idc] );
          fptype* slot = dpf_value + ( idpf * nMF + imf ) * CDPF_ACCESS::flv_stride;
          slot[0] = cxreal( coup );
          slot[1] = cximag( coup );
        }
      }
    FLV_COUPLING_ARRAY<nDPF, nMF, CDPF_ACCESS::flv_stride> flvCOUPs_dep{ cDPF_partner1, cDPF_partner2, dpf_value };

    // Reset color flows (reset jamp_sv) at the beginning of a new event or event page
    for( int i = 0; i < njampso; i++ ) { jamp_sv[i] = cxzero_sv<cxtype_amp_sv>(); }

    // Numerators for the current event (CUDA); denominators are no longer
    // accumulated here: they are derived as the sum of numerators later.
    const DeviceNumerators numerators_sv( allNumerators );
    // Scalar iflavor for the current event. With crossing, the id is the extended
    // K*nmaxflavor + flav: flav indexes cFlavors and the flavor masks, and the row
    // K is applied by the preamble of EvaluateDiagrams.inc. Without crossing only
    // an index below nmaxflavor names a flavor: any other one gets a NaN |M|^2 in
    // normalise_output, and is evaluated as flavor 0 here only so that cFlavors is
    // never read out of bounds.
    const unsigned int iflavor_ext = F_ACCESS::kernelAccessConst( iflavorVec );
    const unsigned int iflavor = use_crossing ? iflavor_ext % (unsigned int)nmaxflavor
                                              : ( iflavor_ext < (unsigned int)nmaxflavor ? iflavor_ext : 0 );
#ifdef MADMATRIX_DIRECT_JAMPS
#include "EvaluateDiagramsDirect.inc"
#else
#include "EvaluateDiagrams.inc"
#endif
#ifdef MADMATRIX_HR_GPU
    if( hrProbe != nullptr )
    {
      // the scale of the amplitudes probed, in slot 0 (amplitude numbers start at 1)
      fptype_amp jampmax = 0;
      for( int icol = 0; icol < njampso; icol++ ) jampmax = fpmax( jampmax, cxabs2( jamp_sv[icol] ) );
      hrProbe[ievt] = jampmax;
    }
#endif
#include "ColorFlows.inc" // defines jampflow_sv[ncolor_flow], which is not jamp_sv on the DDM basis

    // *** COLOR CHOICE BELOW ***
    // Store the leading color flows for choice of color
    if( colAllJamp2s ) // disable color choice if nullptr
    {
      using J2_ACCESS = DeviceAccessJamp2;
      for( int icol = 0; icol < ncolor_flow; icol++ )
        // NB: atomicAdd is needed after moving to cuda streams with one helicity per stream!
        atomicAdd( &J2_ACCESS::kernelAccessIcol( colAllJamp2s, icol ), cxabs2( jampflow_sv[icol] ) ); // may underflow #831
    }

    // *** PREPARE OUTPUT JAMPS ***
    // allJamps already points at this helicity's slot (ighel * nevt) in the
    // [2][ncolor][nhel][nevt] super-buffer, hence ihel0 = 0; nhel stays the
    // number of helicities because it is the color stride, and color_sum reads with it.
    {
      constexpr int ihel0 = 0;
      using J_ACCESS = DeviceAccessJamp;
      for( int icol = 0; icol < njampso; icol++ )
        J_ACCESS::kernelAccessIcolIhelNhel( allJamps, icol, ihel0, nhel ) = jamp_sv[icol];
    }

    mgDebug( 1, __FUNCTION__ );
  }

#undef NUM_ATOMIC_ADD
#undef MG_HR_PROBE_AMP
#undef SHWF_RELOAD
#undef MG_HR_WF
#undef MG_HR_AMP

  template<int... P>
  auto
  jamps_kernels( std::integer_sequence<int, P...> )
  {
    return std::array{ &calculate_jamps<P>... };
  }
  // calculate_jamps of each zero pattern
  static const auto cJampsKernels = jamps_kernels( std::make_integer_sequence<int, nHrPat>{} );

  //--------------------------------------------------------------------------

  // Dynamic shared memory of calculate_jamps for nthreads per block on the current device.
  static size_t
  sharedWfBytes( int nthreads )
  {
#if defined __CUDACC__ && !defined MADMATRIX_NO_SHARED_WF
    static std::mutex mutex;
    static std::map<int, size_t> strides; // the opt-in is per device, the cubin per architecture
    int device;
    checkGpu( cudaGetDevice( &device ) );
    size_t stride;
    {
      std::lock_guard<std::mutex> lock( mutex );
      auto it = strides.find( device );
      if( it == strides.end() )
      {
        gpuMemcpyFromSymbol( &stride, dSharedWfStride, sizeof( stride ) );
        if( stride > 0 )
          for( auto kernel : cJampsKernels )
            checkGpu( cudaFuncSetAttribute( kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)( stride * sharedWfBlockThreads ) ) );
        it = strides.emplace( device, stride ).first;
      }
      stride = it->second;
    }
    if( stride > 0 && nthreads > sharedWfBlockThreads )
      throw std::runtime_error( "calculate_jamps: shared-memory wavefunctions are sized for " + std::to_string( sharedWfBlockThreads ) +
                                " threads per block, got " + std::to_string( nthreads ) + ": use fewer or build with -DMADMATRIX_NO_SHARED_WF" );
    return stride * nthreads;
#else
    return 0;
#endif
  }

  //--------------------------------------------------------------------------

  // Close the good rows over the legs whose helicity states mix under a boost
  // (ProcessTables::hel_frame_leg), as backend/cpu does: every row differing
  // from a good one only at those legs is good too (host helicity table).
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
  // of the batch, or -1 for the first events (the host copy of backend/cpu
  // scan_block, which reads the flavor ids of the block from the device).
  inline int
  scan_block( const int cross, const unsigned int* devFlavorVec, const int nevt )
  {
    if( cross == 0 ) return 0;
    const int ievt0 = cross * goodHelScanEvents;
    if( devFlavorVec == nullptr || nevt < ievt0 + goodHelScanEvents ) return -1;
    unsigned int ids[goodHelScanEvents];
    gpuMemcpy( ids, devFlavorVec + ievt0, goodHelScanEvents * sizeof( unsigned int ), gpuMemcpyDeviceToHost );
    for( int ievt = 0; ievt < goodHelScanEvents; ievt++ )
      if( ids[ievt] / (unsigned int)nmaxflavor != (unsigned int)cross ) return -1;
    return ievt0;
  }

  int /* clang-format off */ // output: the number of events it looked at, the first ones
  sigmaKin_getGoodHel( const ProcessParametersArg params,  // input: parameters of the process
                       const fptype_momenta* allmomenta, // input: momenta[nevt*npar*4]
                       const fptype* allcouplings,       // input: couplings[nevt*ndcoup*2]
                       const unsigned int* iflavorVec,   // input: indices of the flavor combinations
                       fptype* allMEs,                   // output: allMEs[nevt], |M|^2 final_avg_over_helicities
                       fptype_amp* allNumerators,        // output: multichannel numerators[nevt], running_sum_over_helicities
                       fptype_amp* allDenominators,      // output: multichannel denominators[nevt], running_sum_over_helicities
                       fptype_amp_sv* allJamps,          // tmp: jamp[njampso*2*nevt] _for one helicity_ (reused in the getGoodHel helicity loop)
                       bool* isGoodHel,                  // output: isGoodHel[ncomb] - host array
                       const int nevt )                  // input: #events (for cuda: nevt == ndim == gpublocks*gputhreads)
  { /* clang-format on */
    constexpr int maxtry0 = goodHelScanEvents; // 16
    fptype hstMEs[maxtry0];
    const int maxtry = std::min( maxtry0, nevt ); // 16, but at most nevt (avoid invalid memory access if nevt<maxtry0)
    // Per-flavor good-helicity union (merged flavors, e.g. PDG=81): sample every
    // flavor combination on the same momenta and OR the result, so cGoodHel is
    // the union over all flavors (see the C++ branch below for the rationale).
    for( int ihel = 0; ihel < ncomb; ihel++ ) isGoodHel[ihel] = false;
    cCsymScanned = false;
    cCsymBad = false;
    // the flavor is forced below to scan every flavor combination; iflavorVec
    // only says where each crossing's own points are (scan_block)
    unsigned int hstFlavorVec[maxtry0] = {};
    // |M|^2 of every helicity at every sampled event (of the current flavor): a
    // helicity is good if, at one event, it is above limhel/ncomb of the sum over
    // helicities there -- madevent's filter (matrix_madevent_group_v4.inc, limhel
    // its hidden run_card parameter, 1e-8 by default). Comparing to an exact 0 kept
    // the helicities whose amplitudes only cancel to rounding. With a massive
    // external leg (hel_massive) only an exact 0 is dropped: at the one sqrt(s) of
    // the scan points a row suppressed by powers of m/E looks negligible, though
    // it is several % of |M|^2 near threshold (heft g g > b b~, see backend/cpu).
    // The list is then closed over the frame-dependent legs (close_good_hel).
    constexpr double limhel = 1e-8;
    std::vector<fptype> helMEs( (size_t)ncomb * maxtry0, 0. );
    unsigned int* devFlavorVec = nullptr;
    gpuMalloc( (void**)&devFlavorVec, maxtry * sizeof( unsigned int ) );
    fptype_amp* hrProbe = nullptr; // --hel_recycling: |amp|^2 of every amplitude at the sample events
#ifdef MADMATRIX_HR_GPU
    // An amplitude that may vanish is alive at a helicity once it is above
    // zeroamp_tol of the largest color flow of that helicity at one sample event:
    // the warm-up probe (backend/cpu/SigmaKin.cc) compares with the largest
    // amplitude, which the kernel would have to record for every amplitude. A
    // cancellation zero is a rounding residual of the largest amplitudes, and the
    // color flows can be smaller than those, so the bound is looser than the
    // warm-up's 1e-12; FP32 amplitudes (f, v) have residuals far above that, and
    // only see the zeros that are not even close. Too strict a bound only computes more.
    constexpr double zeroamp_tol = sizeof( fptype_amp ) >= 8 ? 1e-10 : 1e-3; // 16 bytes: FPTYPE=dd
    std::vector<fptype_amp> hstProbe( (size_t)hrgpu::namp * maxtry );
    gpuMalloc( (void**)&hrProbe, hstProbe.size() * sizeof( fptype_amp ) );
    hstHrAliveRun.assign( (size_t)ncomb * hrgpu::namp, 0 );
#endif
    // Crossing: every extended flavor id, i.e. every row of the crossing table
    // times every flavor (as backend/cpu does), OR-ed into the one list.
    constexpr int nscan = use_crossing ? ProcessTables::ncross * nmaxflavor : nmaxflavor;
    for( int iflav = 0; iflav < nscan; ++iflav )
    {
    if constexpr( use_crossing )
    {
      // a placeholder row serves no process (xspincol_tab 0, read on the
      // host through its copy): skipped, as backend/cpu does
      if( xspincol_host_tab[iflav / nmaxflavor] == 0 ) continue;
      // a crossed decay lighter than its products has no physical point
      if( cNoPhaseSpace[iflav / nmaxflavor] ) continue;
    }
    for( int i = 0; i < maxtry; ++i ) hstFlavorVec[i] = (unsigned int)iflav;
    gpuMemcpy( devFlavorVec, hstFlavorVec, maxtry * sizeof( unsigned int ), gpuMemcpyHostToDevice );
    // the points of this crossing: whole pages of the batch, so its momenta and
    // couplings start at a page boundary
    static_assert( goodHelScanEvents % MemoryAccessMomentaBase::neppM == 0 );
    const int iscan = scan_block( iflav / nmaxflavor, iflavorVec, nevt );
    const size_t iscan0 = iscan > 0 ? (size_t)iscan : 0;
    const fptype_momenta* scanMomenta = allmomenta + iscan0 * npar * np4;
    const fptype* scanCouplings = allcouplings + iscan0 * ndcoup * 2;
    for( int ihel = 0; ihel < ncomb; ihel++ )
    {
      const int gpublocks = 1;
      const int gputhreads = maxtry;
      constexpr int nOneHel = 1; // use a jamp buffer for a single helicity
      // NEW IMPLEMENTATION OF GETGOODHEL (#630): RESET THE RUNNING SUM OVER HELICITIES TO 0 BEFORE ADDING A NEW HELICITY
      gpuMemset( allMEs, 0, maxtry * sizeof( fptype ) );
      // NB: color_sum ADDS |M|^2 for one helicity to the running sum of |M|^2 over helicities for the given event(s)
      constexpr fptype_amp_sv* allJamp2s = nullptr; // no need for color selection during helicity filtering
#ifdef MADMATRIX_HR_GPU
      gpuMemset( hrProbe, 0, hstProbe.size() * sizeof( fptype_amp ) ); // 0: not evaluated (a flavor guard)
#endif
      gpuLaunchKernelSharedMem( calculate_jamps<0>, gpublocks, gputhreads, sharedWfBytes( gputhreads ), params, ihel, nullptr, scanMomenta, scanCouplings, devFlavorVec, allJamps, false, allNumerators, allDenominators, allJamp2s, gpublocks * gputhreads, nOneHel, false, hrProbe );
      gpuLaunchKernel( color_sum_kernel, gpublocks, gputhreads, allMEs, allJamps, nOneHel, 0 );
      gpuMemcpy( hstMEs, allMEs, maxtry * sizeof( fptype ), gpuMemcpyDeviceToHost );
      for( int ievt = 0; ievt < maxtry; ++ievt )
        helMEs[(size_t)ihel * maxtry0 + ievt] = hstMEs[ievt];
#ifdef MADMATRIX_HR_GPU
      gpuMemcpy( hstProbe.data(), hrProbe, hstProbe.size() * sizeof( fptype_amp ), gpuMemcpyDeviceToHost );
      for( int ievt = 0; ievt < maxtry; ++ievt )
      {
        const double jampmax = (double)hstProbe[ievt]; // slot 0
        for( int namp = 1; namp < hrgpu::namp; ++namp )
          if( hrgpu::ampBit[namp] >= 0 && (double)hstProbe[(size_t)namp * maxtry + ievt] > zeroamp_tol * zeroamp_tol * jampmax )
            hstHrAliveRun[(size_t)ihel * hrgpu::namp + namp] = 1;
      }
#endif
    }
    {
      // C-parity test of this flavor, at the tolerances of backend/cpu (see there):
      // a pair is flagged above both the roundoff of the amplitudes relative to the
      // pair and to the largest |M|^2
      constexpr bool fp32 = sizeof( fptype_amp ) == 4;
      const double csymRel = fp32 ? 1e-5 : 1e-6, csymAbs = fp32 ? 1e-5 : 1e-12;
      double mmax = 0;
      for( int ihel = 0; ihel < ncomb; ihel++ )
        for( int ievt = 0; ievt < maxtry; ++ievt ) mmax = std::max( mmax, std::abs( (double)helMEs[(size_t)ihel * maxtry0 + ievt] ) );
      for( int h = 0; h < ncomb; h++ )
        if( cFlip[h] > h )
          for( int ievt = 0; ievt < maxtry; ++ievt )
          {
            const double a = (double)helMEs[(size_t)h * maxtry0 + ievt], b = (double)helMEs[(size_t)cFlip[h] * maxtry0 + ievt];
            const double d = std::abs( a - b );
            if( d > csymRel * ( std::abs( a ) + std::abs( b ) ) && d > csymAbs * mmax ) cCsymBad = true;
          }
    }
    const double relhel = hel_massive ? 0. : limhel;
    for( int ievt = 0; ievt < maxtry; ++ievt )
    {
      fptype sumhel = 0;
      for( int ihel = 0; ihel < ncomb; ihel++ ) sumhel += std::abs( helMEs[(size_t)ihel * maxtry0 + ievt] );
      for( int ihel = 0; ihel < ncomb; ihel++ )
        if( std::abs( helMEs[(size_t)ihel * maxtry0 + ievt] ) > sumhel * relhel / ncomb ) isGoodHel[ihel] = true;
    }
    } // end loop over flavor combinations (per-flavor good-helicity union)
    gpuFree( devFlavorVec );
    cCsymScanned = true; // a full ncomb-row comparison has been made
    close_good_hel( isGoodHel, tHel );
#ifdef MADMATRIX_HR_GPU
    gpuFree( hrProbe );
    hstHrProbed = true;
#endif
    return maxtry;
  }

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

#ifdef MADMATRIX_HR_MASKS
  // The masks of the guarded calls for the good helicities (see MADMATRIX_HR_GPU
  // above): an amplitude is skipped at a helicity if the warm-up found it
  // vanishing there and the last getGoodHel did not see it alive, and a
  // wavefunction if nothing that is computed at that helicity reads it. The
  // graph is in code order, so one backward pass carries the liveness of the
  // amplitudes up to every wavefunction they read, however indirectly.
  // Returns the number of (helicity, amplitude) pairs skipped.
  int
  hr_set_masks( const int nGoodHel, const int* goodHel )
  {
    int on = 0, nskip = 0, nrevived = 0;
    std::vector<unsigned int> masks( (size_t)ncomb * hrNwords, ~0u );
    if( hstHrProbed )
    {
      std::vector<char> deadAmp( (size_t)ncomb * hrgpu::namp, 0 );
      for( int izero = 0; izero < hrgpu::nzero; ++izero )
      {
        const int ihel = hrgpu::zeroAmp[izero][0], namp = hrgpu::zeroAmp[izero][1];
        if( hstHrAliveRun[(size_t)ihel * hrgpu::namp + namp] )
          nrevived++;
        else
          deadAmp[(size_t)ihel * hrgpu::namp + namp] = 1;
      }
      std::vector<char> aliveWf( hrgpu::nwf );
      for( int ighel = 0; ighel < nGoodHel; ++ighel )
      {
        const int ihel = goodHel[ighel];
        const char* dead = &deadAmp[(size_t)ihel * hrgpu::namp];
        std::fill( aliveWf.begin(), aliveWf.end(), 0 );
        for( int namp = 0; namp < hrgpu::namp; ++namp )
          if( !dead[namp] )
            for( int i = hrgpu::ampOffset[namp]; i < hrgpu::ampOffset[namp + 1]; ++i ) aliveWf[hrgpu::ampMother[i]] = 1;
        for( int k = hrgpu::nwf - 1; k >= 0; --k )
          if( aliveWf[k] )
            for( int i = hrgpu::wfOffset[k]; i < hrgpu::wfOffset[k + 1]; ++i ) aliveWf[hrgpu::wfMother[i]] = 1;
        // the run time finds a subset of the warm-up's zeros, so every call it
        // skips has a bit (hrgpu::wfBit and ampBit hold the warm-up's union)
        unsigned int* mask = &masks[(size_t)ihel * hrNwords];
        auto clear = [mask]( int bit )
        {
          assert( bit >= 0 );
          mask[bit >> 5] &= ~( 1u << ( bit & 31 ) );
        };
        for( int k = 0; k < hrgpu::nwf; ++k )
          if( !aliveWf[k] ) clear( hrgpu::wfBit[k] );
        for( int namp = 0; namp < hrgpu::namp; ++namp )
          if( dead[namp] )
          {
            clear( hrgpu::ampBit[namp] );
            nskip++;
          }
      }
      on = 1;
    }
    gpuMemcpyToSymbol( dcHrAlive, masks.data(), masks.size() * sizeof( unsigned int ) );
    gpuMemcpyToSymbol( dcHrOn, &on, sizeof( int ) );
    if( nrevived > 0 )
    {
      static bool said = false;
      if( !said )
        printf( "INFO: %d (helicity, amplitude) pairs that the --hel_recycling warm-up found vanishing (at the\n"
                "INFO: parameters of the output) do not vanish at these parameters: they are computed.\n",
                nrevived );
      said = true;
    }
    return nskip;
  }
#endif

#ifdef MADMATRIX_HR_PATTERNS
  // The zero pattern of each good helicity: the warm-up's, unless the probe of
  // the last sigmaKin_getGoodHel saw one of its zeros alive (or there was none),
  // then 0. Groups params.goodHel by pattern (hstPatStart). Returns the number of
  // (helicity, amplitude) pairs skipped.
  int
  hr_set_patterns( ProcessParameters& params )
  {
    std::vector<char> revived( ncomb, 0 );
    std::vector<int> nzeroHel( ncomb, 0 );
    int nrevived = 0;
    for( int izero = 0; izero < hrgpu::nzero; ++izero )
    {
      const int ihel = hrgpu::zeroAmp[izero][0], namp = hrgpu::zeroAmp[izero][1];
      nzeroHel[ihel]++;
      if( hstHrProbed && hstHrAliveRun[(size_t)ihel * hrgpu::namp + namp] && !revived[ihel] )
      {
        revived[ihel] = 1;
        nrevived++;
      }
    }
    const int nGoodHel = params.nGoodHel;
    std::vector<int> goodHel( params.goodHel, params.goodHel + nGoodHel );
    auto patOf = [&]( int ihel ) { return hstHrProbed && !revived[ihel] ? (int)hrgpu::helPat[ihel] : 0; };
    int n = 0, nskip = 0;
    for( int ipat = 0; ipat < nHrPat; ++ipat )
    {
      hstPatStart[ipat] = n;
      for( int ihel : goodHel )
        if( patOf( ihel ) == ipat )
        {
          params.goodHel[n++] = ihel;
          if( ipat > 0 ) nskip += nzeroHel[ihel];
        }
    }
    hstPatStart[nHrPat] = n;
    if( nrevived > 0 )
    {
      static bool said = false;
      if( !said )
        printf( "INFO: %d helicities whose amplitudes the --hel_recycling warm-up found vanishing (at the\n"
                "INFO: parameters of the output) do not vanish at these parameters: nothing is skipped there.\n",
                nrevived );
      said = true;
    }
    return nskip;
  }
#endif

  //--------------------------------------------------------------------------

  int                                          // output: nGoodHel (the number of good helicity combinations out of ncomb)
  sigmaKin_setGoodHel( ProcessParameters& params, // output: the good helicities of the process
                       const bool* isGoodHel )   // input: isGoodHel[ncomb] - host array (CUDA and C++)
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
    // The helicity loop of sigmaKin, and the helicity stride of the jamp buffers
    // (params.nGoodHel): the good helicities, the same list for every crossing.
    params.nGoodHel = nGoodHel;
    params.nGoodHelRows = nGoodHel; // before the C-parity reduction: the count of every backend
    for( int ihel = 0; ihel < ncomb; ihel++ ) params.goodHel[ihel] = goodHel[ihel];
    // All-or-nothing C-parity verdict, never on without a scan (see backend/cpu)
    params.csymOk = cCsymScanned && !cCsymBad;
    cCsymScanned = false; // one scan, one verdict
    for( int h = 0; h < ncomb; h++ )
      if( isGoodHel[h] && ( cFlip[h] == h || !isGoodHel[cFlip[h]] ) ) params.csymOk = false;
#ifdef MADMATRIX_NOCSYM
    params.csymOk = false; // ablation knob: force the full helicity sum
#endif
    if( params.csymOk )
    {
      // the lower-index representative of every pair, counted twice by add_and_select_hel
      int n = 0;
      for( int g = 0; g < nGoodHel; g++ )
        if( goodHel[g] < cFlip[goodHel[g]] ) params.goodHel[n++] = goodHel[g];
      for( int h = n; h < ncomb; h++ ) params.goodHel[h] = 0;
      params.nGoodHel = n;
      nGoodHel = n;
    }
    if( getenv( "MG_DUMP_GOODHEL" ) != nullptr )
      printf( "HEL/CSYM: %s, %d good rows evaluated of %d\n", params.csymOk ? "on" : "off", nGoodHel, params.nGoodHelRows );
    // the zeros of the good helicities left (the C-parity representatives)
#if defined MADMATRIX_HR_PATTERNS
    const int nskip = hr_set_patterns( params );
    if( getenv( "MG_DUMP_GOODHEL" ) != nullptr )
    {
      printf( "HEL/GPUSKIP: %d (helicity, amplitude) pairs skipped of %d, helicities per pattern:", nskip, nGoodHel * hrgpu::namp );
      for( int ipat = 0; ipat < nHrPat; ++ipat ) printf( " %d", hstPatStart[ipat + 1] - hstPatStart[ipat] );
      printf( "\n" );
    }
#elif defined MADMATRIX_HR_MASKS
    hstPatStart[1] = nGoodHel;
    const int nskip = hr_set_masks( nGoodHel, params.goodHel );
    if( getenv( "MG_DUMP_GOODHEL" ) != nullptr )
      printf( "HEL/GPUSKIP: %d (helicity, amplitude) pairs skipped of %d\n", nskip, nGoodHel * hrgpu::namp );
#else
    hstPatStart[1] = nGoodHel;
#endif
    return nGoodHel;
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
  __device__ int
  broken_symmetry_factor( const int iflavor )
  {
    const auto& cFlavors = cFlavorTable.v;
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

  __global__ void
  normalise_output( fptype* allMEs,                    // output: allMEs[nevt], |M|^2 running_sum_over_helicities
                    const unsigned int* iflavorVec,
                    fptype_amp* allNumerators,          // input: multichannel numerators (see numeratorsIndex), already summed over helicities (atomicAdd)
                    fptype_amp* allDenominators,        // output: multichannel denominators[nevt], derived here as the sum of numerators
                    const unsigned int* allChannelIds,  // input: multichannel channelIds[nevt] (1 to #diagrams); nullptr to disable SDE enhancement (fix #899/#911)
                    bool storeChannelWeights,            // if true, compute final multichannel weights
                    bool mulChannelWeight,               // if true, multiply matrix element by channel weight
                    const fptype globaldenom )
  {
    const int ievt = blockDim.x * blockIdx.x + threadIdx.x; // index of event (thread)
    // Without crossing, an event whose flavor index is not a row of cFlavors was
    // evaluated as flavor 0 by calculate_jamps. Flavor 0 stands in for it here too,
    // so that broken_symmetry_factor never reads out of bounds, and its outputs are
    // then overwritten with NaN, which cannot pass for a valid matrix element.
    // With crossing the crossed denominator is rebuilt per event, as on cpu --
    // row 0 keeps the IDEN/BROKEN_SYM path, a crossed row takes the crossed
    // initial-state spin*color times the identical-final-state factor of the
    // actual flavors, and a row out of the table gives 0 (not NaN).
    const unsigned int fid = iflavorVec[ievt];
    const bool validFlavor = valid_flavor_id( fid );
    if constexpr( use_crossing )
    {
      const int dcr = (int)( fid / (unsigned int)nmaxflavor );
      const int dfl = (int)( fid % (unsigned int)nmaxflavor );
      if( dcr == 0 )
        allMEs[ievt] = allMEs[ievt] * broken_symmetry_factor( dfl ) / globaldenom;
      else if( spincol_cross( dcr ) == 0 )
        allMEs[ievt] = 0; // no such crossing-table row -> ME 0
      else
        allMEs[ievt] = allMEs[ievt] / ( (fptype)spincol_cross( dcr ) * (fptype)ident_cross( dcr, dfl ) );
    }
    else
      allMEs[ievt] = allMEs[ievt] * broken_symmetry_factor( validFlavor ? (int)fid : 0 ) / globaldenom;
    if( storeChannelWeights ) // fix segfault #892 (not 'channelIds[0] != 0')
    {
      // The numerators have already been accumulated over all good helicities in place (atomicAdd in
      // calculate_jamps), so there is no helicity dimension to sum here. The denominator is just the
      // sum of all numerators for this event: derive it once and store it for the downstream consumers.
      const DeviceNumerators numerators( allNumerators );
      fptype denominator = 0;
      for( int idiag = 0; idiag < ndiagrams; ++idiag )
        denominator += numerators[idiag];
      allDenominators[ievt] = denominator;
      if( mulChannelWeight )
      {
        unsigned int channelId = allChannelIds[ievt];
        // denominator == 0 means every diagram's |amp|^2 vanishes for this event (a
        // subprocess whose matrix element is identically zero); 0/0 would turn a zero
        // matrix element into a nan. Floored rather than tested, so that -ffast-math
        // cannot drop the guard - see backend/cpu/SigmaKin.cc for the reasoning.
#if defined MADMATRIX_FPTYPE_DOUBLE
        constexpr fptype fptypeMin = DBL_MIN; // smallest normal double
#elif defined MADMATRIX_FPTYPE_FLOAT
        constexpr fptype fptypeMin = FLT_MIN; // smallest normal float
#endif
        allMEs[ievt] *= numerators[channelId - 1] / ( denominator + fptypeMin );
      }
    }
    if( !use_crossing && !validFlavor )
    {
      // Plain stores, nothing computed with the NaN afterwards: the denominator
      // turns every channel weight (amp2) of the event into a NaN as well.
      allMEs[ievt] = (fptype)nan( "" );
      if( storeChannelWeights ) allDenominators[ievt] = (fptype_amp)nan( "" );
    }
  }

  //--------------------------------------------------------------------------

  __global__ void
  add_and_select_hel( MADMATRIX_GRID_CONSTANT const ProcessParametersArg kparams, // input: parameters of the process (good helicities)
                      int* allselhel,                   // output: helicity selection[nevt]
                      const fptype* allrndhel,          // input: random numbers[nevt] for helicity selection
                      fptype* ghelAllMEs,               // input/tmp: allMEs for nGoodHel <= ncomb individual/runningsum helicities (index is ighel)
                      fptype* allMEs,                   // output: allMEs[nevt], final sum over helicities
                      const unsigned int* iflavorVec,   // input: flavor ids (crossing: the row of each helicity index is the event's own)
                      const int nevt,                   // input: #events (for cuda: nevt == ndim == gpublocks*gputhreads)
                      const bool sampleSignedHelicity,  // input: see sigmaKin
                      const int* allihel )              // input: helicity index [0,ncomb) of each event[nevt] (nullptr: choose one)
  {
    const int ievt = blockDim.x * blockIdx.x + threadIdx.x; // index of event (thread)
    const int dcNGoodHel = deref( kparams ).nGoodHel;
    const int* dcGoodHel = deref( kparams ).goodHel;
    const bool csym = deref( kparams ).csymOk; // each good row also stands for its mirror
    if( allihel != nullptr )
    {
      // No sum and no choice: each event was evaluated for its given helicity only, whose
      // |M|^2 (signed, with an interference) is the one entry of ghelAllMEs (nhel == 1)
      allMEs[ievt] = ghelAllMEs[ievt];
      allselhel[ievt] = allihel[ievt] + 1; // NB Fortran [1,ncomb], madmatrix [0,ncomb-1]
      return;
    }
    // no helicity (0) unless one is chosen below: a vanishing or NaN |M|^2 chooses none, and
    // callers may reuse allselhel across calls (cleared per event here, as on cpu/simd)
    allselhel[ievt] = 0;
    // Nor does an id that names no flavor: normalise_output then sets its |M|^2
    // to NaN, or to 0 for a crossing row past the table
    if( !valid_flavor_id( iflavorVec[ievt] ) ) return;
    if constexpr( nampso > 1 )
    {
      if( sampleSignedHelicity )
      {
        // A helicity can contribute negatively to an interference: choose it as madevent
        // does (see select_helicity_signed in backend/{cpu,simd}/SigmaKin.cc), helicity i
        // with probability |T_i| / sum_j |T_j|, and give the event sign(T_i) * sum_j |T_j|,
        // whose average over the choice is sum_j T_j. ghelAllMEs holds the T_i themselves.
        fptype absTotal = 0;
        for( int ighel = 0; ighel < dcNGoodHel; ighel++ )
          absTotal += fabs( ghelAllMEs[ighel * nevt + ievt] );
        // no helicity, as in the positive case, for a vanishing, NaN or infinite
        // total (the last two kept for the abnormal-ME check)
        const fptype weight = csym ? 2 : 1;
        allMEs[ievt] = weight * absTotal;
        if( !selectable_total( absTotal ) ) return;
        fptype absSum = 0, absLo = 0;
        int ighelLast = -1; // last non-vanishing helicity, in case rndhel is not below 1
        for( int ighel = 0; ighel < dcNGoodHel; ighel++ )
        {
          const fptype t = ghelAllMEs[ighel * nevt + ievt];
          if( t == 0 ) continue;
          ighelLast = ighel;
          absLo = absSum;
          absSum += fabs( t );
          if( allrndhel[ievt] < absSum / absTotal ) break; // the last ratio is exactly 1
        }
        // The reported code as in the positive case below: with crossing the
        // event's own crossed code
        const int row = csym_selected_row( csym, dcGoodHel[ighelLast], allrndhel[ievt], absLo / absTotal, absSum / absTotal );
        if constexpr( use_crossing )
          allselhel[ievt] = selected_hel_code( row, iflavorVec[ievt] );
        else
          allselhel[ievt] = row + 1; // NB Fortran [1,ncomb], madmatrix [0,ncomb-1]
        allMEs[ievt] = copysign( weight * absTotal, ghelAllMEs[ighelLast * nevt + ievt] );
        return;
      }
    }
    // Compute the sum of MEs over all good helicities (defer this after the helicity loop to avoid breaking streams parallelism)
    for( int ighel = 0; ighel < dcNGoodHel; ighel++ )
    {
      allMEs[ievt] += ghelAllMEs[ighel * nevt + ievt];
      ghelAllMEs[ighel * nevt + ievt] = allMEs[ievt]; // reuse the buffer to store the running sum for helicity selection
    }
    // Event-by-event random choice of helicity #403. With crossing, the reported
    // code is the crossed one (selected_hel_code). An event with a zero or NaN
    // |M|^2 (including a crossing row out of the table) keeps the 0 set above.
    // The CDF runs in base-row order for every crossing: the same helicity
    // distribution as --use_crossing=False, not the same helicity per rndhel.
    // A zero, NaN or infinite total chooses none (selectable_total, as on cpu).
    const bool okcdf = selectable_total( allMEs[ievt] );
    // The hit, or the last helicity with a weight when rndhel is not below 1
    // (a double just below 1 rounds to 1 in a float fptype, #542), as in the signed case above
    int ighelSel = -1;
    for( int ighel = 0; okcdf && ighel < dcNGoodHel; ighel++ )
    {
      const fptype cum = ghelAllMEs[ighel * nevt + ievt];
      if( cum == ( ighel > 0 ? ghelAllMEs[( ighel - 1 ) * nevt + ievt] : 0 ) ) continue; // no weight
      ighelSel = ighel;
      if( allrndhel[ievt] < ( cum / allMEs[ievt] ) ) break;
    }
    if( ighelSel >= 0 )
    {
      const fptype lo = ighelSel > 0 ? ghelAllMEs[( ighelSel - 1 ) * nevt + ievt] / allMEs[ievt] : 0;
      const int row = csym_selected_row( csym, dcGoodHel[ighelSel], allrndhel[ievt], lo, ghelAllMEs[ighelSel * nevt + ievt] / allMEs[ievt] );
      if constexpr( use_crossing )
        allselhel[ievt] = selected_hel_code( row, iflavorVec[ievt] );
      else
      {
        (void)iflavorVec;
        allselhel[ievt] = row + 1; // NB Fortran [1,ncomb], madmatrix [0,ncomb-1]
      }
    }
    if( csym ) allMEs[ievt] *= 2;
  }

  //--------------------------------------------------------------------------

  __global__ void
  select_col_and_diag( int* allselcol,                    // output: color selection[nevt]
                       unsigned int* allDiagramIdsOut,    // output: sampled diagram ids
                       const fptype* allrndcol,           // input: random numbers[nevt] for color selection
                       const fptype* allrnddiagram,       // input: random numbers[nevt] for diagram selection
                       const unsigned int* allChannelIds, // input: multichannel channelIds[nevt] (1 to #diagrams); nullptr to disable SDE enhancement (fix #899/#911)
                       const fptype_amp_sv* allJamp2s,    // input: jamp2[ncolor_flow][nevt] for color choice (nullptr if disabled)
                       const fptype_amp* allNumerators,   // input: all numerators
                       const fptype_amp* allDenominators, // input: all denominators
                       const unsigned int* iflavorVec,    // input: flavor ids (one naming no flavor chooses nothing)
                       const int nevt )                   // input: #events (for cuda: nevt == ndim == gpublocks*gputhreads)
  {
    const int ievt = blockDim.x * blockIdx.x + threadIdx.x; // index of event (thread)
    // An id that names no flavor (a NaN |M|^2, or 0 for a crossing row past the
    // table, see normalise_output) keeps the fallback channel and chooses no
    // color, as on cpu/simd
    const bool validFlavor = valid_flavor_id( iflavorVec[ievt] );
    // SCALAR channelId for the current event (CUDA)
    unsigned int channelId = allChannelIds ? allChannelIds[ievt] : 0;

    // Event-by-event random choice of channel
    if( allrnddiagram != nullptr && channelId == 0 )
    {
      const DeviceNumerators numerators( allNumerators );
      fptype numerator_sum = 0., normalization = 0.;
      for( unsigned int ichan = 0; ichan < madmatrix::nchannels; ichan++ )
      {
        if( madmatrix::channel2iconfig[ichan] == -1 ) continue;
        normalization += numerators[ichan];
      }
      // No diagram weight (a zero, NaN or infinite sum): keep the last channel,
      // as on cpu/simd
      channelId = madmatrix::nchannels;
      const bool okcdf = validFlavor && selectable_total( normalization );
      // channelId ends as the hit, or as the last channel with a weight when
      // rnddiagram is not below 1 (a double just below 1 rounds to 1 in a float fptype, #542)
      for( unsigned int ichan = 0; okcdf && ichan < madmatrix::nchannels; ichan++ )
      {
        if( madmatrix::channel2iconfig[ichan] == -1 || !( numerators[ichan] > 0 ) ) continue;
        numerator_sum += numerators[ichan];
        channelId = ichan + 1;
        if( allrnddiagram[ievt] < numerator_sum / normalization ) break;
      }
    }
    if( allDiagramIdsOut ) allDiagramIdsOut[ievt] = channelId;

    if( channelId != 0 ) // no event-by-event choice of color if channelId == 0 (fix FPE #783)
    {
      if( channelId > madmatrix::nchannels )
      {
        printf( "INTERNAL ERROR! Cannot choose an event-by-event random color for channelId=%d which is greater than nchannels=%d\n", channelId, madmatrix::nchannels );
        assert( channelId <= madmatrix::nchannels ); // SANITY CHECK #919 #910
      }
      // Determine the jamp2 for this event (TEMPORARY? could do this with a dedicated memory accessor instead...)
      fptype_amp_sv jamp2_sv[ncolor_flow] = { 0 };
      assert( allJamp2s != nullptr ); // sanity check

      using J2_ACCESS = DeviceAccessJamp2;
      for( int icolC = 0; icolC < ncolor_flow; icolC++ )
        jamp2_sv[icolC] = J2_ACCESS::kernelAccessIcolConst( allJamp2s, icolC );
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
        // NB (see #877): in the array icolamp, the input index uses C indexing (iconfig -1)
        if( madmatrix::icolamp[iconfig - 1][icolC] ) targetamp[icolC] += jamp2_sv[icolC];
      }
      allselcol[ievt] = 0; // no color unless one is chosen below (vanishing or NaN jamp2 sum)
      const bool okcdf = validFlavor && selectable_total( targetamp[ncolor_flow - 1] );
      // allselcol ends as the hit, or as the last flow with a weight when rndcol is
      // not below 1 (a double just below 1 rounds to 1 in a float fptype, #542)
      for( int icolC = 0; okcdf && icolC < ncolor_flow; icolC++ )
      {
        if( !( targetamp[icolC] > ( icolC > 0 ? targetamp[icolC - 1] : 0 ) ) ) continue; // no weight
        allselcol[ievt] = icolC + 1; // NB Fortran [1,ncolor], madmatrix [0,ncolor-1]
        if( allrndcol[ievt] < ( targetamp[icolC] / targetamp[ncolor_flow - 1] ) ) break;
      }
    }
    else
    {
      allselcol[ievt] = 0; // no color selected in Fortran range [1,ncolor] if channelId == 0 (see #931)
    }
  }

  //--------------------------------------------------------------------------
  // Evaluate |M|^2, part independent of incoming flavour

  void /* clang-format off */
  sigmaKin( const ProcessParameters& params,    // input: parameters of the process (host)
            const ProcessParametersArg kparams, // input: the same, as the kernels take them
            const fptype_momenta* allmomenta,   // input: momenta[nevt*npar*4]
            const fptype* allcouplings,         // input: couplings[nevt*ndcoup*2]
            const unsigned int* iflavorVec,     // input: index of the flavor combination
            const fptype* allrndhel,            // input: random numbers[nevt] for helicity selection
            const fptype* allrndcol,            // input: random numbers[nevt] for color selection
            const unsigned int* allChannelIds,  // input: multichannel channelIds[nevt] (1 to #diagrams); nullptr to disable single-diagram enhancement (fix #899/#911)
            const fptype* allrnddiagram,        // input: random numbers[nevt] for channel sampling
            fptype* allMEs,                     // output: allMEs[nevt], |M|^2 final_avg_over_helicities
            int* allselhel,                     // output: helicity selection[nevt]
            int* allselcol,                     // output: helicity selection[nevt]
            fptype_amp* colAllJamp2s,           // tmp: allJamp2s super-buffer for ncolor individual colors, running sum over colors and helicities
            fptype_amp* ghelAllNumerators,      // tmp: allNumerators super-buffer for nGoodHel <= ncomb individual helicities (index is ighel)
            fptype_amp* ghelAllDenominators,    // tmp: allDenominators super-buffer for nGoodHel <= ncomb individual helicities (index is ighel)
            unsigned int* allDiagramIdsOut,     // output: multichannel channelIds[nevt] (1 to #diagrams)
            bool mulChannelWeight,              // if true, multiply channel weight to ME output
            fptype* ghelAllMEs,                 // tmp: allMEs super-buffer for nGoodHel <= ncomb individual helicities (index is ighel)
            fptype_amp* ghelAllJamps,           // tmp: jamp[2*ncolor*nGoodHel*nevt] super-buffer for nGoodHel <= ncomb individual helicities
            fptype_colour* ghelAllBlasTmp,      // tmp: allBlasTmp super-buffer for nGoodHel <= ncomb individual helicities
            gpuBlasHandle_t* pBlasHandle,       // input: cuBLAS/hipBLAS handle
            gpuStream_t* ghelStreams,           // input: cuda streams (index is ighel: only the first nGoodHel <= ncomb are non-null)
            const bool async,
            const int gpublocks,                // input: cuda gpublocks
            const int gputhreads,               // input: cuda gputhreads
            const bool sampleSignedHelicity,    // input: choose the helicity on |T_i| and return sign(T_i)*sum|T| (split orders only)
            const int* allihel )                // input: helicity index [0,ncomb) of each event[nevt]; nullptr to sum over the good helicities
  /* clang-format on */
  {
    mgDebugInitialise();

    // SANITY CHECKS for madmatrix code generation
    {
      // nprocesses == 2 may happen for "mirror processes" such as P0_uux_ttx within pp_tt012j (see PR #754)
      static_assert( nproc == 1 || nproc == 2, "Assume nprocesses == 1 or 2" );
      static_assert( proc_id == 1, "Assume process_id == 1" );
    }

    // === PART 0 - INITIALISATION (before calculate_jamps) ===
    // In async mode (umami) all the work goes to the caller's stream ghelStreams[0], in stream
    // order with what the caller does before and after, also when that stream does not
    // synchronise with the default stream (a non-blocking stream, e.g. a torch side stream).
    // Otherwise the default stream, which the helicity streams synchronise with.
    gpuStream_t stream = async ? ghelStreams[0] : 0;
    // Reset the "matrix elements" - running sums of |M|^2 over helicities for the given event
    // (the sizes are computed in size_t, from sizeof: the int product could overflow)
    const int nevt = gpublocks * gputhreads;
    // With allihel, each event has a single helicity of its own instead of the sum over the good
    // helicities: one evaluation (nhel == 1) in which the threads carry different helicities in
    // lock-step, and the color sum, the color and channel choice all run on that one helicity.
    const int nhel = ( allihel != nullptr ? 1 : params.nGoodHel );
    gpuMemsetAsync( allMEs, 0, sizeof( fptype ) * nevt, stream );
    gpuMemsetAsync( ghelAllJamps, 0, sizeof( fptype_amp ) * nhel * njampso * madmatrix::nx2 * nevt, stream );
    gpuMemsetAsync( colAllJamp2s, 0, sizeof( fptype_amp ) * ncolor_flow * nevt, stream );
    // The numerators buffer has NO helicity dimension: all good helicities accumulate in place via
    // atomicAdd, so it is zeroed once (see numeratorsIndex). The denominators are derived from the
    // numerators in normalise_output, so the buffer is just [nevt].
    gpuMemsetAsync( ghelAllNumerators, 0, sizeof( fptype_amp ) * numeratorsBufferSize( nevt ), stream );
    gpuMemsetAsync( ghelAllDenominators, 0, sizeof( fptype_amp ) * nevt, stream );
    gpuMemsetAsync( ghelAllMEs, 0, sizeof( fptype ) * nhel * nevt, stream );

    // === PART 1 - HELICITY LOOP: CALCULATE WAVEFUNCTIONS (one event per GPU thread) ===

    // Use CUDA/HIP streams to process different helicities in parallel (one good helicity per stream)
    // (1) First, within each helicity stream, compute the QCD partial amplitudes jamp's for each helicity
    // In multichannel mode, also compute the running sums over helicities of numerators, denominators and squared jamp2s
    // No good helicity (a subprocess whose |M|^2 vanishes identically, e.g. an FCNC channel with
    // every Wilson coefficient at zero): nothing to compute, the |M|^2 stays 0 as on the CPU (a
    // launch with gridDim.y = 0 is an invalid configuration)
    bool storeChannelWeights = allChannelIds != nullptr || allrnddiagram != nullptr;
    if( nhel > 0 && async )
    {
      // one launch per zero pattern, each over its good helicities (one with allihel)
      for( int ipat = 0; ipat < nHrPat; ++ipat )
      {
        const int ighel0 = allihel != nullptr ? 0 : hstPatStart[ipat];
        const int npat = allihel != nullptr ? ( ipat == 0 ? nhel : 0 ) : hstPatStart[ipat + 1] - hstPatStart[ipat];
        const auto kernel = cJampsKernels[ipat]; // Plain name: host_hip rewrites only name<<<>>>.
        if( npat > 0 )
          gpuLaunchKernel2DSharedMem( kernel, gpublocks, npat, gputhreads, sharedWfBytes( gputhreads ), ghelStreams[0], kparams, ighel0, allihel, allmomenta, allcouplings, iflavorVec, ghelAllJamps, storeChannelWeights, ghelAllNumerators, ghelAllDenominators, colAllJamp2s, nevt, nhel, true, nullptr );
      }
      color_sum_gpu( ghelAllMEs, ghelAllJamps, ghelAllBlasTmp, pBlasHandle, ghelStreams, nhel, gpublocks, gputhreads, true );
    }
    else if( nhel > 0 )
    {
      for( int ighel = 0; ighel < nhel; ighel++ )
      {
        const int ihel = ( allihel != nullptr ? 0 : params.goodHel[ighel] ); // unused with allihel
        fptype_amp* hAllJamps = ghelAllJamps + ighel * nevt; // HACK: bypass DeviceAccessJamp (consistent with layout defined there)
        // NB: the numerators buffer has no helicity dimension: every helicity stream accumulates in place
        // into the same numerator slots via atomicAdd. The denominators are derived later.
        int ipat = 0;
        while( allihel == nullptr && ipat + 1 < nHrPat && ighel >= hstPatStart[ipat + 1] ) ipat++;
        const auto kernel = cJampsKernels[ipat];
        gpuLaunchKernelStreamSharedMem( kernel, gpublocks, gputhreads, sharedWfBytes( gputhreads ), ghelStreams[ighel], kparams, ihel, allihel, allmomenta, allcouplings, iflavorVec, hAllJamps, storeChannelWeights, ghelAllNumerators, ghelAllDenominators, colAllJamp2s, nevt, nhel, false, nullptr );
      }
      // (2) Then compute the ME for that helicity from the color sum of QCD partial amplitudes jamps
      color_sum_gpu( ghelAllMEs, ghelAllJamps, ghelAllBlasTmp, pBlasHandle, ghelStreams, nhel, gpublocks, gputhreads, false );
      checkGpu( gpuDeviceSynchronize() ); // do not start helicity/color selection until the loop over helicities has completed
      // (3) Wait for all helicity streams to complete, then finally compute the ME sum over all helicities and choose one helicity and one color
    }
    // Event-by-event random choice of helicity #403 and ME sum over helicities (defer this after the helicity loop to avoid breaking streams parallelism)
    gpuLaunchKernelStream( add_and_select_hel, gpublocks, gputhreads, stream, kparams, allselhel, allrndhel, ghelAllMEs, allMEs, iflavorVec, gpublocks * gputhreads, sampleSignedHelicity, allihel );

    gpuLaunchKernelStream( normalise_output, gpublocks, gputhreads, stream, allMEs, iflavorVec, ghelAllNumerators, ghelAllDenominators, allChannelIds, storeChannelWeights, mulChannelWeight, helcolDenominators[0] );

    // Event-by-event random choice of color and diagram #402
    gpuLaunchKernelStream( select_col_and_diag, gpublocks, gputhreads, stream, allselcol, allDiagramIdsOut, allrndcol, allrnddiagram, allChannelIds, colAllJamp2s, ghelAllNumerators, ghelAllDenominators, iflavorVec, gpublocks * gputhreads );

    mgDebugFinalise();
  }

  //--------------------------------------------------------------------------

} // end namespace

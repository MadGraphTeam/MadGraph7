// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Feb 2026.
//
// Backend-owned driver: sigmaKin and everything it calls (calculate_jamps,
// good-helicity filtering, color/channel selection). Declared here so that
// umami.cc can call them. They all take the parameters of the process they
// evaluate (ProcessParameters.h) as an argument.

#ifndef SIGMAKIN_H
#define SIGMAKIN_H 1

#include "MadMatrixConfig.h"
#include "MadMatrixCxtypes.h" // for cxtype, fptype_amp_sv
#include "GpuAbstraction.h"
#include "ProcessData.h"
#include "ProcessParameters.h"

#include <cstddef>
#include <type_traits>

// A kernel argument that the kernel reads in place, without a copy per thread: from
// the constant bank, as __constant__ memory (CUDA 11.7 and later; HIP passes the
// kernel arguments in a read-only segment of their own)
#if defined __CUDACC__ && ( __CUDACC_VER_MAJOR__ > 11 || ( __CUDACC_VER_MAJOR__ == 11 && __CUDACC_VER_MINOR__ >= 7 ) )
#define MADMATRIX_GRID_CONSTANT __grid_constant__
#else
#define MADMATRIX_GRID_CONSTANT
#endif

namespace madmatrix
{
  // Multichannel numerators: AoSoA [npagN][ndiagrams][neppN], one page per warp. A warp's
  // per-diagram atomics coalesce and each diagram's offset is a compile-time constant.
  constexpr int neppN = 32;

  __host__ __device__ constexpr std::size_t
  numeratorsIndex( const std::size_t ievt, const int idiag )
  {
    return ievt / neppN * ProcessData::ndiagrams * neppN + idiag * neppN + ievt % neppN;
  }

  // Whole pages: nevt need not be a multiple of neppN.
  constexpr std::size_t
  numeratorsBufferSize( const std::size_t nevt )
  {
    return ( nevt + neppN - 1 ) / neppN * neppN * ProcessData::ndiagrams;
  }

  // The parameters of the process as the kernels take them: by value, which puts them
  // in the constant bank (as fast as __constant__ memory, and private to each launch,
  // hence to each instance and device), unless they do not fit in the kernel arguments
  // (4 kB): a pointer to a copy in global memory (DeviceProcessParameters) then. The
  // latter can be forced with -DMADMATRIX_PARAMS_IN_GLOBAL_MEMORY.
#ifdef MADMATRIX_PARAMS_IN_GLOBAL_MEMORY
  constexpr bool processParametersByValue = false;
#else
  constexpr bool processParametersByValue = sizeof( ProcessParameters ) <= 4000;
#endif
  using ProcessParametersArg = std::conditional_t<processParametersByValue, ProcessParameters, const ProcessParameters*>;

  __device__ inline const ProcessParameters&
  deref( const ProcessParameters& params ) { return params; }
  __device__ inline const ProcessParameters&
  deref( const ProcessParameters* params ) { return *params; }

  // The copy of the parameters of a process on the current device, for the kernels
  // when they take them through a pointer, and the kernel argument made of them
  class DeviceProcessParameters
  {
  public:
    DeviceProcessParameters();
    ~DeviceProcessParameters();
    DeviceProcessParameters( const DeviceProcessParameters& ) = delete;
    DeviceProcessParameters& operator=( const DeviceProcessParameters& ) = delete;
    // Copies params to the device (when the kernels take them through a pointer)
    void update( const ProcessParameters& params );
    // The kernel argument for params, which update() must have been given
    ProcessParametersArg arg( const ProcessParameters& params ) const;
  private:
    ProcessParameters* m_device; // nullptr when the kernels take the parameters by value
  };

  __global__ void
  computeDependentCouplings( MADMATRIX_GRID_CONSTANT const ProcessParametersArg params, // input: parameters of the process
                             const fptype* allgs,                                 // input: Gs[nevt]
                             fptype* allcouplings );                              // output: couplings[nevt*ndcoup*2]

  // The events sigmaKin_getGoodHel looks at, which umami_initialize makes for it
  // (choose_good_helicities): one constant, so that the two never disagree
  constexpr int goodHelScanEvents = 16;

  int // output: the number of events it looked at, the first ones
  sigmaKin_getGoodHel( const ProcessParametersArg params,  // input: parameters of the process
                       const fptype_momenta* allmomenta, // input: momenta[nevt*npar*4]
                       const fptype* allcouplings,       // input: couplings[nevt*ndcoup*2]
                       const unsigned int* iflavorVec,   // input: index of the flavor combination
                       fptype* allMEs,                   // output: allMEs[nevt], |M|^2 final_avg_over_helicities
                       fptype_amp* allNumerators,         // output: multichannel numerators[nevt], running_sum_over_helicities
                       fptype_amp* allDenominators,       // output: multichannel denominators[nevt], running_sum_over_helicities
                       fptype_amp_sv* allJamps,           // output: jamp[ncolor*2*nevt]
                       bool* isGoodHel,                  // output: isGoodHel[ncomb] - device array (GPU device implementation)
                       const int nevt );                 // input: #events (for cuda: nevt == ndim == gpublocks*gputhreads)

  int                                          // output: nGoodHel (the number of good helicity combinations out of ncomb)
  sigmaKin_setGoodHel( ProcessParameters& params, // output: the good helicities of the process
                       const bool* isGoodHel );  // input: isGoodHel[ncomb] - host array

  // A crossing-table row with no phase space at its own masses (a crossed
  // decay lighter than its products, see scan_points in umami.cc): set before
  // sigmaKin_getGoodHel, which then leaves it out of the good-helicity scan.
  void sigmaKin_setNoPhaseSpace( const int cross );

  // The C-parity verdict of the last sigmaKin_getGoodHel scan of this thread, and the
  // one the next sigmaKin_setGoodHel uses instead (see backend/cpu/SigmaKin.h)
  bool sigmaKin_csymScanBad();
  void sigmaKin_setCsymVerdict( const bool bad );

  void
  sigmaKin( const ProcessParameters& params,     // input: parameters of the process (host)
            const ProcessParametersArg kparams,  // input: the same, as the kernels take them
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
            fptype_amp* colAllJamp2s,            // tmp: allJamp2s super-buffer for ncolor individual colors, running sum over colors and helicities
            fptype_amp* ghelAllNumerators,       // tmp: allNumerators super-buffer for nGoodHel <= ncomb individual helicities (index is ighel)
            fptype_amp* ghelAllDenominators,     // tmp: allDenominators super-buffer for nGoodHel <= ncomb individual helicities (index is ighel)
            unsigned int* allDiagramIdsOut,      // output: multichannel channelIds[nevt] (1 to #diagrams)
            bool mulChannelWeight,               // if true, multiply channel weight to ME output
            fptype* ghelAllMEs,                  // tmp: allMEs super-buffer for nGoodHel <= ncomb individual helicities (index is ighel)
            fptype_amp* ghelAllJamps,            // tmp: allJamps super-buffer[2][njampso][nGoodHel][nevt] for nGoodHel <= ncomb individual helicities
            fptype_colour* ghelAllBlasTmp,       // tmp: allBlasTmp super-buffer for nGoodHel <= ncomb individual helicities
            gpuBlasHandle_t* pBlasHandle,        // input: cuBLAS/hipBLAS handle
            gpuStream_t* ghelStreams,            // input: cuda streams (index is ighel: only the first nGoodHel <= ncomb are non-null)
            const bool async,                    // input: if true, run everything asynchronously in first stream in ghelStreams
            const int gpublocks,                 // input: cuda gpublocks
            const int gputhreads,                // input: cuda gputhreads
            // input: when the |M|^2 keeps an interference (squared split orders, nampso > 1),
            // choose the helicity on |T_i| and return sign(T_i) * sum_j |T_j| as madevent does,
            // so that the chosen helicity is exact; false returns sum_j T_j (no effect otherwise)
            const bool sampleSignedHelicity = false,
            // input: the helicity index [0,ncomb) of each event (a device array), which is then
            // evaluated for that helicity alone (and returns its contribution to the helicity-summed
            // |M|^2, see umami_matrix_element); nullptr, the default, sums over the good helicities
            const int* allihel = nullptr );

  // Shared with the diagram chunks of a large subprocess (DiagramChunk.h)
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
}

#endif // SIGMAKIN_H

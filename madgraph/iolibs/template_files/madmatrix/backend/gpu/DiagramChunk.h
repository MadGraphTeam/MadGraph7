// What a diagram chunk of calculate_jamps (DiagramChunk_<k>.cc, written by
// madmatrix/gpu_diagram_chunks.py) sees of backend/gpu/SigmaKin.cc

#ifndef DIAGRAMCHUNK_H
#define DIAGRAMCHUNK_H 1

#include "SigmaKin.h"

#include "CPPProcess.h"
#include "GpuRuntime.h"
#include "MemoryAccessAmplitudes.h"
#include "MemoryAccessCouplings.h"
#include "MemoryAccessCouplingsFixed.h"
#include "MemoryAccessIflavorVec.h"
#include "MemoryAccessMomenta.h"
#include "MemoryAccessWavefunctions.h"
#include "ProcessTables.h"

#include "DiagramChunks.h"

// As in calculate_jamps
#define NUM_ATOMIC_ADD( DST, VAL ) atomicAdd( &( DST ), VAL )
#define MG_HR_PROBE_AMP( NAMP )
// A cut subprocess is far above HR_GPU_MAX_CALLS: no zero table, every guard true.
#if __has_include( "HelZeroAmps.inc" )
#error "HelZeroAmps.inc with --gpu_chunk: the chunks do not read the zero masks"
#endif
#define MG_HR_WF( K ) true
#define MG_HR_AMP( N ) true
// Only a hint that keeps shared-memory wavefunctions out of registers.
#define SHWF_RELOAD( mask )
#define MADMATRIX_DIAGRAM_ACCESS_TYPES                                   \
  using M_ACCESS [[maybe_unused]] = DeviceAccessMomenta;                 \
  using W_ACCESS [[maybe_unused]] = DeviceAccessWavefunctions;           \
  using A_ACCESS [[maybe_unused]] = DeviceAccessAmplitudes;              \
  using CD_ACCESS [[maybe_unused]] = DeviceAccessCouplings;              \
  using CI_ACCESS [[maybe_unused]] = DeviceAccessCouplingsFixed;         \
  using CDPF_ACCESS [[maybe_unused]] = CI_ACCESS;                        \
  using F_ACCESS [[maybe_unused]] = DeviceAccessIflavorVec;

namespace madmatrix
{
  using Parameters_dependentCouplings::ndcoup;
  using Parameters_independentCouplings::nicoup;

  // Wavefunction slot s from the kernel's arrays, not its aloha_obj: the compiler then knows where it lives.
  template<typename State>
  __device__ __forceinline__ ALOHAOBJ
  chunkWf( const State& state, int s )
  {
    auto pvec = state.pvec_sv;
    auto w = state.w_sv;
    __builtin_assume( __isLocal( pvec ) );
    __builtin_assume( __isLocal( w ) );
    return ALOHAOBJ{ pvec[s], w[s], state.aloha_obj[s].flv_index };
  }
}

#endif // DIAGRAMCHUNK_H

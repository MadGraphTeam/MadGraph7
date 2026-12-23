// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Nov 2026.
//
// The parameters the matrix element of one CPPProcess is evaluated with: the
// independent parameters and couplings of the model it uses, the run card
// bw_cutoff and the good helicities. Each CPPProcess, and so each UMAMI instance,
// has its own: two instances of the same library can have different parameters,
// and (on GPUs) live on different devices. The kernels take them as an argument,
// see backend/{cpu,simd,gpu}/SigmaKin.cc.

#ifndef PROCESSPARAMETERS_H
#define PROCESSPARAMETERS_H 1

#include "MadMatrixConfig.h"

#include "MadMatrixCxtypes.h"

#include "Parameters.h"    // nBsmIndepParam
#include "ProcessData.h"   // ncomb, nIPD, nIPC, nIPF
#include "ProcessTables.h" // nMF

namespace madmatrix
{
  struct ProcessParameters
  {
    // The arrays are sized at least 1: a zero-sized array is only a compiler extension
    static constexpr int nIPD = ProcessData::nIPD > 0 ? ProcessData::nIPD : 1;
    static constexpr int nIPC = ProcessData::nIPC > 0 ? ProcessData::nIPC : 1;
    static constexpr int nIPF = ProcessTables::nMF * ProcessData::nIPF > 0 ? ProcessTables::nMF * ProcessData::nIPF : 1;
    static constexpr int nBsm = Parameters::nBsmIndepParam > 0 ? Parameters::nBsmIndepParam : 1;

    fptype_denom IPD[nIPD];    // independent parameters (cIPD in EvaluateDiagrams.inc); FP64 in v, masses enter P^2 - M^2
    fptype IPC[nIPC * 2];      // independent couplings, real and imaginary parts (cIPC)
    int IPF_partner1[nIPF];    // flavor couplings (cIPF)
    int IPF_partner2[nIPF];
    fptype IPF_value[nIPF * 2];
    fpmodel bsmIndepParam[nBsm]; // BSM parameters needed by the alphas-dependent couplings
    fptype bwcutoff = 15.;     // window (in widths) of the $-excluded propagators, the run card bw_cutoff
    int nGoodHel = 0;          // the good helicities: goodHel[0..nGoodHel) index the helicity table
    int goodHel[ProcessData::ncomb] = {};
    int nGoodHelRows = 0;      // the good rows before the C-parity reduction (madmatrix_good_helicity_count)
    bool csymOk = false;       // cpu/simd: the good helicities are the C-parity representatives, each counted twice
#ifndef MADMATRIX_GPUIMPL
    // cpu/simd: the good helicities of each flavor (the flavor id modulo nmaxflavor,
    // every crossing of it together), as Fortran's GOODHEL(NCOMB,NFLAV): bit ighel of
    // goodHelFlavor[iflavor] is set when the row goodHel[ighel] contributes to that
    // flavor. goodHel is their union; a flavor-merged matrix element has rows that
    // vanish for some of its flavors (a W attached to the other quark line), and the
    // helicity loop of sigmaKin skips them for a page of those flavors (UMAMI sorts a
    // call so that a SIMD page holds one flavor). Set by sigmaKin_setGoodHel: every
    // bit of goodHel when the scan did not tell the flavors apart. Not on GPUs, where
    // the lanes of a warp may carry different flavors and goodHel serves all of them.
    static constexpr int nGoodHelWords = ( ProcessData::ncomb + 63 ) / 64;
    unsigned long long goodHelFlavor[ProcessData::nmaxflavor][nGoodHelWords] = {};
#endif
    // --hel_recycling: an amplitude the recycled build skips does not vanish at
    // these parameters, so this instance uses the plain code. Set by
    // sigmaKin_getGoodHel at one of its scans of the good helicities (hr_check_stale
    // in backend/{cpu,simd}/SigmaKin.cc), hence mutable, and cleared when they are
    // chosen again (reset_good_helicities, backend/{cpu,simd}/umami.cc).
    mutable bool hrStale = false;
  };
}

#endif // PROCESSPARAMETERS_H

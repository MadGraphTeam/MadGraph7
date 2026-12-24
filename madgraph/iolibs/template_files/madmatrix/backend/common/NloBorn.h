// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Feb 2026.
//
// The outputs of an NLO Born library (UMAMI 1.6 draft, see umami.h and
// dev/notes/nlo_madmatrix_born_phase3c.md): the Born of every squared order,
// its colour correlations (UMAMI_OUT_COLOR_CORRELATED, a provisional key of
// madspace-fks) and helicity-flip interferences, the square of every amplitude
// order at every helicity row, the colour-flow weights (UMAMI_OUT_COLOR_FLOW_WEIGHTS,
// madspace-fks) and the colour amplitudes, all from one evaluation of the colour
// amplitudes of every contributing helicity row. The FKS sector picks among
// these results; none of them depends on it.
//
// Only a library written for an NLO Born has them: its P directory holds
// NloBornData.h (the colour-correlation matrices and the spin legs), umami.cc
// tests for that header with __has_include, and the makefile builds NloBorn.o
// there. CPU backends only.

#ifndef MADMATRIX_NLOBORN_H
#define MADMATRIX_NLOBORN_H 1

#include "MadMatrixConfig.h"
#include "umami.h"

#include <cstddef>

namespace madmatrix
{
  struct ProcessParameters;

  // The outputs of one call, nullptr for those it does not ask for. Each has
  // the UMAMI layout: event index i of the batch at i + offset, the other
  // indices flattened column-major and strided by stride.
  struct NloBornOutputs
  {
    double* matrix_element = nullptr; // UMAMI_OUT_MATRIX_ELEMENT (the selected squared orders)
    double* squared_orders = nullptr; // UMAMI_OUT_SQUARED_ORDERS
    double* diagram_amp2 = nullptr;   // UMAMI_OUT_DIAGRAM_AMP2
    double* helicities = nullptr;     // UMAMI_OUT_HELICITY_MATRIX_ELEMENTS
    double* correlated = nullptr;     // UMAMI_OUT_COLOR_CORRELATED
    double* flip = nullptr;           // UMAMI_OUT_HELICITY_FLIP
    double* flows = nullptr;          // UMAMI_OUT_COLOR_FLOW_WEIGHTS
    double* amplitudes = nullptr;     // UMAMI_OUT_COLOR_AMPLITUDES
    // whether the call asks for an output that only this file computes
    bool born() const { return helicities || correlated || flip || flows || amplitudes; }
    bool any() const { return born() || matrix_element || squared_orders || diagram_amp2; }
  };

  // Whether key is one of the Born outputs that only NloBorn.cc computes and
  // this library returns (UMAMI_OUT_COLOR_CORRELATED: not that of an extra
  // counterterm, written without colour correlations)
  bool nloBornOutput( UmamiOutputKey key );

  // The 1.6 draft metadata of the Born, and UMAMI_META_COLOR_REPRESENTATIONS
  // (which every flavour row of an NLO Born shares, and UmamiOrderMetadata.h
  // gives for one row only); UMAMI_ERROR_UNSUPPORTED_META for any other key
  UmamiStatus nloBornMeta( UmamiMetaKey key, void* result );

  // Evaluate the outputs for nevt lanes (whole event pages) prepared as for
  // sigmaKin: momenta in the kernel layout, couplings from
  // computeDependentCouplings and one flavor index per lane (no crossing). The
  // count events of the call are at the lanes laneOfEvent[i] (the identity if
  // nullptr). gEw (UMAMI_IN_G_EW, nullptr if not given) rescales every output by
  // its power of e over referenceEw, the parameter-card coupling. The
  // multichannel buffers are scratch, as for sigmaKin.
  void nloBornEvaluate( const ProcessParameters& params,
                        const fptype_momenta* allmomenta,
                        const fptype* allcouplings,
                        const unsigned int* allflavors,
                        fptype_amp* allNumerators,   // scratch: numerators[nevt*ndiagrams]
                        fptype_amp* allDenominators, // scratch: denominators[nevt]
                        std::size_t nevt,
                        const std::size_t* laneOfEvent,
                        std::size_t count,
                        std::size_t stride,
                        std::size_t offset,
                        const double* gEw,
                        double referenceEw,
                        const NloBornOutputs& out );
}

#endif // MADMATRIX_NLOBORN_H

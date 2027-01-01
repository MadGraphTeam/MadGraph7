// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//==========================================================================
// What this build evaluates, decided here only: the kernels
// (HelAmps_<model>.h, JampsPreamble.h, SigmaKin.cc) and the code that lays out
// their events (umami.cc) must agree.
//==========================================================================
#ifndef HELRECYCLINGBUILD_H
#define HELRECYCLINGBUILD_H 1

#include "MadMatrixConfig.h" // MADMATRIX_SIMD, MADMATRIX_GPUIMPL

// MADMATRIX_HR_BUILD: the build has the recycled calls of --hel_recycling.
// Not on GPUs. Not the warm-up probe, which measures the plain calls. Not
// FPTYPE=dd: the recycled calls skip the amplitudes the FP64 warm-up judged
// vanishing, an error of up to ~1e-14 on a double-double result.
// Not DUAL=1: the warm-up did not look at the derivative of what they skip.
// Not the NLO reals in FPTYPE=v: they have no FP64 pair currents (NLORealPairFP64.h).
#if __has_include( "NLORealPairRoutines.h" ) and defined MADMATRIX_FPTYPE_FLOAT and defined MADMATRIX_FPTYPE_MOMENTA_DOUBLE
#define MADMATRIX_NLO_REAL_V 1
#endif
#if __has_include( "HelRecycling.inc" ) and !defined MADMATRIX_GPUIMPL and !defined MG_HR_PROBE and !defined MADMATRIX_DOUBLEDOUBLE and !defined MADMATRIX_DUAL and !defined MADMATRIX_NLO_REAL_V
#define MADMATRIX_HR_BUILD 1
#endif

// MADMATRIX_MIXED_FLAVOR_PAGES: the events of a SIMD page may have different
// flavors. The recycled calls test the flavor of their page once, so every
// kernel of their build takes pages of one flavor, and has no code to look at
// the flavor of each lane: that would cost up to 5 % of the matrix element.
#if defined MADMATRIX_SIMD and !defined MADMATRIX_HR_BUILD
#define MADMATRIX_MIXED_FLAVOR_PAGES 1
#endif

// MADMATRIX_NLO_BORN: the library of an NLO Born, whose outputs (NloBorn.h) take
// the amplitudes of every helicity row. Not on GPUs, nor with FPTYPE=dd.
#if __has_include( "NloBornData.h" ) and !defined MADMATRIX_GPUIMPL and !defined MADMATRIX_DOUBLEDOUBLE
#define MADMATRIX_NLO_BORN 1
#endif

#endif // HELRECYCLINGBUILD_H

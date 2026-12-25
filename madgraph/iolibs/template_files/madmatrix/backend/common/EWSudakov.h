// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Dec 2026.
//
// The matrix elements of the Sudakov approximation of the EW corrections (Denner
// and Pozzorini; Pagani and Zaro, arXiv 2110.03714) of an NLO Born, for every
// helicity row of the Born (UMAMI 1.6 draft, see umami.h and
// dev/notes/nlo_madmatrix_ewsudakov_phase3f.md):
//  - the square of its base amplitude M_h: the first Goldstone amplitude whose
//    replaced legs all have helicity 0 in the row, or the Born, in the LO1 (the
//    order of the Born that gets the EW logarithms) and the LO2 (the one that gets
//    QCD ones);
//  - its interference M'_t M_h^* with every partner amplitude t, at momenta on the
//    mass shell of the replaced legs;
//  - with DUAL=1, the derivative of the LO1 square, which the renormalisation of
//    the parameters takes.
// The logarithms that multiply them do not depend on the process, and are the
// caller's.
//
// Only a library written for an NLO Born with --ewsudakov has them: its P
// directory holds EWSudakovData.h, which umami.cc tests for, and a directory for
// each amplitude (EWSudakovUnit.h). CPU backends only.

#ifndef MADMATRIX_EWSUDAKOV_H
#define MADMATRIX_EWSUDAKOV_H 1

#include "MadMatrixConfig.h"
#include "umami.h"

#include <cstddef>
#include <memory>

namespace madmatrix
{
  class Parameters;
  struct ProcessParameters;

  // The outputs of one call, nullptr for those it does not ask for, in the UMAMI
  // layout (see NloBornOutputs)
  struct EWSudakovOutputs
  {
    double* diagonal = nullptr;     // UMAMI_OUT_EW_SUDAKOV_DIAGONAL
    double* lo2 = nullptr;          // UMAMI_OUT_EW_SUDAKOV_LO2
    double* interference = nullptr; // UMAMI_OUT_EW_SUDAKOV_INTERFERENCE (not with DUAL=1)
    double* derivative = nullptr;   // UMAMI_OUT_EW_SUDAKOV_DERIVATIVE (DUAL=1)
    bool any() const { return diagonal || lo2 || interference || derivative; }
  };

  class EWSudakov
  {
  public:
    // The amplitudes read pars, the parameters of the Born, which are not copied
    explicit EWSudakov( const std::shared_ptr<Parameters>& pars );
    ~EWSudakov();

    // After a change of the parameters
    void refresh();

    // Evaluate the outputs; the arguments are those of nloBornEvaluate (NloBorn.h)
    void evaluate( const ProcessParameters& params,
                   const fptype_momenta* allmomenta,
                   const fptype* allcouplings,
                   const unsigned int* allflavors,
                   std::size_t nevt,
                   const std::size_t* laneOfEvent,
                   std::size_t count,
                   std::size_t stride,
                   std::size_t offset,
                   const double* gEw,
                   double referenceEw,
                   const EWSudakovOutputs& out );

    // The metadata of these outputs; UMAMI_ERROR_UNSUPPORTED_META for any other key
    static UmamiStatus meta( UmamiMetaKey key, void* result );

  private:
    struct State;
    std::unique_ptr<State> m_state;
  };
}

#endif // MADMATRIX_EWSUDAKOV_H

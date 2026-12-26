// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Dec 2026.
//
// One amplitude of the EW Sudakov approximation of an NLO Born (EWSudakov.h):
// the Born with some external legs replaced by Goldstone bosons or by their
// SU(2) partners. Each is a process of its own, whose generated files are in
// EWSudakov/<unit>/ of the P directory of the Born; EWSudakovUnit.cc compiles
// each of them into the library of the Born. This is what the library sees of
// it: the colour amplitudes of one helicity row for one event page.

#ifndef MADMATRIX_EWSUDAKOVUNIT_H
#define MADMATRIX_EWSUDAKOVUNIT_H 1

#include "MadMatrixConfig.h"

#ifdef MADMATRIX_HAS_VECTORS_H // the simd backend (see its MadMatrixConfig.h)
#include "MadMatrixVectors.h"
#else
#include "MadMatrixCxtypes.h"
#endif

#include <cstddef>
#include <memory>

namespace madmatrix
{
  class Parameters;

  class EWSudakovUnit
  {
  public:
    virtual ~EWSudakovUnit() = default;

    virtual int particleCount() const = 0;
    virtual int helicityCount() const = 0;
    virtual const short* helicities() const = 0; // [helicityCount()][particleCount()]
    virtual int jampCount() const = 0; // colours times amplitude orders
    virtual int diagramCount() const = 0;

    // Read the parameters again, after a change of the model parameters given to
    // the factory (those of the Born, which are not copied)
    virtual void refresh() = 0;

    // The amplitudes jamps[jampCount()] of the row ihel of this process' own
    // helicity table for one event page (jamps[2*jampCount()] for the two pages
    // of the mixed precision). The buffers have the layout of calculate_jamps
    // (CalculateJamps.h) and hold the page alone; numerators is scratch.
    virtual void jamps( const int ihel,
                        const fptype_momenta* momenta,
                        const fptype* couplings,
                        const unsigned int* flavors,
                        fptype_amp* numerators,
                        fptype_amp* denominators,
                        cxtype_amp_sv* jamps ) const = 0;
  };

  using EWSudakovUnitFactory = std::unique_ptr<EWSudakovUnit> ( * )( const std::shared_ptr<Parameters>& );
}

#endif // MADMATRIX_EWSUDAKOVUNIT_H

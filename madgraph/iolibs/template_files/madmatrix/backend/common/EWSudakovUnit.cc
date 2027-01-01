// Copyright (C) 2020-2026 CERN and UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
// Integrated with the MadGraph7 project in Dec 2026.
//
// One EW Sudakov amplitude (EWSudakovUnit.h). madmatrix.mk compiles this file once
// for each directory EWSudakov/<unit> of a P directory, with
// -DMADMATRIX_EWSUDAKOV_UNIT=<unit> and that directory first in the include path:
// CPPProcess.cc, ProcessData.h, EvaluateDiagrams.inc ... below are those of the
// amplitude, not those of the Born. The model, the HELAS routines and the backend
// are those of the library.

#ifndef MADMATRIX_EWSUDAKOV_UNIT
#error "MADMATRIX_EWSUDAKOV_UNIT must name the unit (see madmatrix.mk)"
#endif

// The names that belong to one process take the name of the unit: the library
// holds those of the Born and of every other unit too
#define MADMATRIX_EWSUDAKOV_CAT_( name, unit ) name##_##unit
#define MADMATRIX_EWSUDAKOV_CAT( name, unit ) MADMATRIX_EWSUDAKOV_CAT_( name, unit )
#define MADMATRIX_EWSUDAKOV_NAME( name ) MADMATRIX_EWSUDAKOV_CAT( name, MADMATRIX_EWSUDAKOV_UNIT )
#define ProcessData MADMATRIX_EWSUDAKOV_NAME( ProcessData )
#define ProcessTables MADMATRIX_EWSUDAKOV_NAME( ProcessTables )
#define ProcessParameters MADMATRIX_EWSUDAKOV_NAME( ProcessParameters )
#define ColorMatrixData MADMATRIX_EWSUDAKOV_NAME( ColorMatrixData )
#define CPPProcess MADMATRIX_EWSUDAKOV_NAME( CPPProcess )

#include "EWSudakovUnit.h"

#include "CPPProcess.cc" // the generated process: its class, parameters and tables

#include "CrossingBlend.h"
#include "EventPage.h"
#include "MemoryAccessDenominators.h"
#include "MemoryAccessNumerators.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <type_traits>

namespace madmatrix
{
  namespace MADMATRIX_EWSUDAKOV_NAME( EWSudakov )
  {
    using namespace ProcessData;
    using namespace ProcessTables;
    using Parameters_dependentCouplings::ndcoup;
    using Parameters_independentCouplings::nicoup;

    using EventPage::nParity;
    constexpr int ncolor_flow = CPPProcess::ncolor_flow;
    static constexpr const short ( &cHel )[ncomb][npar] = tHel;
    [[maybe_unused]] static constexpr const short ( &cFlavors )[nmaxflavor][npar] = tFlavors;
    static_assert( !use_crossing, "the EW Sudakov amplitudes are written without crossing" );

    // One helicity row for the whole page
    static inline void
    fillHelicities( fptype_amp_sv* hel_sv, const short* hel, const int* /*allihel*/, const unsigned int* /*iflavorVec*/, const int /*ievt0*/ )
    {
      for( int ipar = 0; ipar < npar; ipar++ ) hel_sv[ipar] = fptype_amp_sv{} + (fptype_amp)hel[ipar];
    }

#define NUM_ATOMIC_ADD( DST, VAL ) ( DST ) += ( VAL )
#define MG_HR_PROBE_AMP( NAMP )
    static
#include "CalculateJamps.h" // calculate_jamps of this amplitude (a fragment of this namespace, not a header)
#undef NUM_ATOMIC_ADD
#undef MG_HR_PROBE_AMP

    class Unit final : public EWSudakovUnit
    {
    public:
      explicit Unit( const std::shared_ptr<Parameters>& pars ) { m_process.shareModelParameters( pars ); }
      int particleCount() const override { return npar; }
      int helicityCount() const override { return ncomb; }
      const short* helicities() const override { return cHel[0]; }
      int jampCount() const override { return njampso; }
      int diagramCount() const override { return ndiagrams; }
      void refresh() override { m_process.refreshIndependentParams(); }
      void jamps( const int ihel,
                  const fptype_momenta* momenta,
                  const fptype* couplings,
                  const unsigned int* flavors,
                  fptype_amp* numerators,
                  fptype_amp* denominators,
                  cxtype_amp_sv* jamps ) const override
      {
        // qualified: SigmaKin.h declares the one of the library's own process
        MADMATRIX_EWSUDAKOV_NAME( EWSudakov )::calculate_jamps(
          m_process.parameters(), cHel[ihel], nullptr, momenta, couplings, flavors, jamps, false, numerators, denominators, nullptr, 0 );
      }

    private:
      CPPProcess m_process;
    };
  }

  std::unique_ptr<EWSudakovUnit> MADMATRIX_EWSUDAKOV_NAME( makeEWSudakovUnit )( const std::shared_ptr<Parameters>& pars )
  {
    return std::make_unique<MADMATRIX_EWSUDAKOV_NAME( EWSudakov )::Unit>( pars );
  }
}

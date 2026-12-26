// Copyright (C) 2026 UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// The couplings, masses and widths of the C++ virtual's kernel for each event, from the card
// (dev/notes/nlo_madmatrix_virtual_phase3d.md, the bridge): LoopCouplings.h, which
// madmatrix/loop_couplings.py writes for the process, evaluated in LoopModelValues.cc. That file
// is compiled as LoopVirtual.cc is, with strict floating-point arithmetic (no fast-math, no
// contraction), so that it computes the rescue's double-double values too: the kernel's build may
// use fast-math, which the error-free transforms of double-double arithmetic do not survive.

#ifndef MADMATRIX_LOOPMODELVALUES_H
#define MADMATRIX_LOOPMODELVALUES_H 1

#include <complex>
#include <memory>

namespace madmatrix
{
  namespace loop
  {
    class ModelValues
    {
    public:
      // the external parameters it reads (LoopCouplings.h's external_names), and the number of
      // couplings and parameters of an event (the kernel's coupling_names and parameter_names)
      static int nexternal();
      static const char* externalName( int i );
      // where the card has external i (i < nexternal()), the strong coupling aS (nexternal()) and the
      // renormalisation scale MU_R (nexternal() + 1): its block, lower case, and its ncodes codes
      static const char* cardBlock( int i, int* ncodes, const int** codes );
      // the value of entry i when the card lacks it: the model's value (NaN for aS and MU_R)
      static double cardFallback( int i );
      static int ncouplings();
      static int nparameters();
      // the masses and widths of the kernel depend on the strong coupling or the scale
      static bool parametersPerEvent();
      // the couplings read the extra scale mu' of running.py (block LOOP, code 2), which each
      // event then gives (UMAMI_IN_EXTRA_SCALE)
      static bool readsExtraScale();
      // the card's electric charge, which UMAMI_IN_G_EW is relative to (0: the model has none)
      double ewReference() const;
      // the parameters that the couplings read and running.py evolves with the strong coupling (0:
      // none), and the param card blocks, lower case, at whose scales the strong coupling g0 is a
      // constant of their evolution (RunningEvolution.h's scaleBlocks)
      static int nrunning();
      static int nrunningScales();
      static const char* runningScaleBlock( int k );
      // the constants of the run from the card's values external[nexternal()], in their order
      explicit ModelValues( const double* external );
      ~ModelValues();
      // the parameters that running.py evolves at the extra scale of an event, where the strong
      // coupling is g, from their card values at the scale of their block, as RunningEvolution.h
      // evolves those of the tree matrix elements: running[nrunning()]. constants[0] is the number
      // of flavours nf of beta0, constants[1 + k] g0 at the scale of runningScaleBlock( k ). False,
      // setting nothing, if g is not positive or so far from g0 that the evolution may overflow.
      bool evolve( const double* constants, double g, double* running ) const;
      // the couplings and parameters of an event at the strong coupling g, alpha_s as (as MadLoop has
      // them both: its G and AS), the scale mu_r and the extra scale mu_extra of running.py (read
      // only where readsExtraScale), with the parameters that running.py evolves at
      // running[nrunning()] (evolve), their card values for null
      void event( double g, double as, double mu_r, double mu_extra, std::complex<double>* couplings, double* parameters,
                  const double* running = nullptr ) const;
      // the same in double-double, as pairs of doubles (hi, lo): couplings[ncouplings()][4] (re hi,
      // re lo, im hi, im lo) and parameters[nparameters()][2] (the rescue's dd_couplings and
      // dd_parameters, LoopRescue.h); the evolved parameters are those of evolve, in double
      void eventQuad( double g, double as, double mu_r, double mu_extra, double* couplings, double* parameters,
                      const double* running = nullptr ) const;

    private:
      struct Constants;
      std::unique_ptr<Constants> m_constants;
    };
  }
}

#endif // MADMATRIX_LOOPMODELVALUES_H

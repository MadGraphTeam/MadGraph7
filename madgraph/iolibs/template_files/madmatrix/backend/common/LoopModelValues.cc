// Copyright (C) 2026 UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// LoopModelValues.h's evaluation of the process's LoopCouplings.h, in double and double-double.
// Compiled with strict floating-point arithmetic (-fno-fast-math -ffp-contract=off) and
// MADMATRIX_LOOP_MODEL_DOUBLEDOUBLE.

#ifndef MADMATRIX_LOOP_MODEL_DOUBLEDOUBLE
#error "LoopModelValues.cc is compiled with MADMATRIX_LOOP_MODEL_DOUBLEDOUBLE and strict arithmetic"
#endif
#if defined( __FAST_MATH__ ) || defined( __FINITE_MATH_ONLY__ ) && __FINITE_MATH_ONLY__
#error "LoopModelValues.cc is compiled without fast-math (double-double arithmetic)"
#endif

#include "LoopModelValues.h"

#include "LoopModel.h"
#include "LoopCouplings.h"

#include <vector>

namespace madmatrix
{
  namespace loop
  {
    typedef model::LoopCouplingsOfProcess Couplings;

    struct ModelValues::Constants
    {
      Couplings::Model<double> d;
      Couplings::Model<model::dd> q;
    };

    int ModelValues::nexternal() { return Couplings::nexternal; }
    const char* ModelValues::externalName( const int i ) { return i >= 0 && i < Couplings::nexternal ? Couplings::external_names[i] : nullptr; }
    const char* ModelValues::cardBlock( const int i, int* ncodes, const int** codes )
    {
      if( i < 0 || i >= Couplings::ncard ) return nullptr;
      *ncodes = Couplings::card[i].ncodes;
      *codes = Couplings::card[i].codes;
      return Couplings::card[i].block;
    }
    int ModelValues::ncouplings() { return Couplings::ncouplings; }
    int ModelValues::nparameters() { return Couplings::nparameters; }
    bool ModelValues::parametersPerEvent() { return Couplings::parameters_per_event; }
    double ModelValues::ewReference() const { return m_constants->d.ew_reference; }

    ModelValues::ModelValues( const double* external )
      : m_constants( new Constants )
    {
      Couplings::independent( external, m_constants->d );
      Couplings::independent( external, m_constants->q );
    }

    ModelValues::~ModelValues() = default;

    void ModelValues::event( const double g, const double as, const double mu_r, std::complex<double>* couplings, double* parameters ) const
    {
      std::vector<model::Cx<double>> c( Couplings::ncouplings + 1 );
      std::vector<double> p( Couplings::nparameters + 1 );
      Couplings::event( m_constants->d, g, as, mu_r, c.data(), p.data() );
      for( int n = 0; n < Couplings::ncouplings; n++ ) couplings[n] = std::complex<double>( c[n].re, c[n].im );
      for( int n = 0; n < Couplings::nparameters; n++ ) parameters[n] = p[n];
    }

    void ModelValues::eventQuad( const double g, const double as, const double mu_r, double* couplings, double* parameters ) const
    {
      typedef model::dd dd;
      std::vector<model::Cx<dd>> c( Couplings::ncouplings + 1 );
      std::vector<dd> p( Couplings::nparameters + 1 );
      Couplings::event( m_constants->q, dd( g ), dd( as ), dd( mu_r ), c.data(), p.data() );
      for( int n = 0; n < Couplings::ncouplings; n++ )
      {
        couplings[4 * n] = c[n].re.hi();
        couplings[4 * n + 1] = c[n].re.lo();
        couplings[4 * n + 2] = c[n].im.hi();
        couplings[4 * n + 3] = c[n].im.lo();
      }
      for( int n = 0; n < Couplings::nparameters; n++ )
      {
        parameters[2 * n] = p[n].hi();
        parameters[2 * n + 1] = p[n].lo();
      }
    }
  }
}

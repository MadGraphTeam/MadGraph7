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
#include "MatrixExponential.h"

#include <cmath>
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
      // the card values of the parameters that running.py evolves, and M1 and M2 of their blocks
      std::vector<double> running_card, m1, m2;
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
    double ModelValues::cardFallback( const int i ) { return Couplings::card[i].fallback; }
    int ModelValues::ncouplings() { return Couplings::ncouplings; }
    int ModelValues::nparameters() { return Couplings::nparameters; }
    bool ModelValues::parametersPerEvent() { return Couplings::parameters_per_event; }
    bool ModelValues::readsExtraScale() { return Couplings::reads_extra_scale; }
    double ModelValues::ewReference() const { return m_constants->d.ew_reference; }
    int ModelValues::nrunning() { return Couplings::nrunning; }
    int ModelValues::nrunningScales() { return Couplings::nrunning_scale; }
    const char* ModelValues::runningScaleBlock( const int k )
    {
      return k >= 0 && k < Couplings::nrunning_scale ? Couplings::running_scale_blocks[k] : nullptr;
    }

    ModelValues::ModelValues( const double* external )
      : m_constants( new Constants )
    {
      Couplings::independent( external, m_constants->d );
      Couplings::independent( external, m_constants->q );
      m_constants->running_card.assign( Couplings::nrunning + 1, 0. );
      m_constants->m1.assign( Couplings::nrunning_entry + 1, 0. );
      m_constants->m2.assign( Couplings::nrunning_entry + 1, 0. );
      Couplings::runningCard( m_constants->d, m_constants->running_card.data() );
      Couplings::runningMatrices( m_constants->d, m_constants->m1.data(), m_constants->m2.data() );
    }

    ModelValues::~ModelValues() = default;

    bool ModelValues::evolve( const double* constants, const double g, double* running ) const
    {
      if( !( g > 0 ) ) return false;
      const Constants& k = *m_constants;
      std::vector<double> c( k.running_card ), a;
      const double beta0 = 11. - 2. / 3. * constants[0];
      for( int b = 0, first = 0, entry = 0; b < Couplings::nrunning_block; ++b )
      {
        const int size = Couplings::running_block_size[b];
        const double g0 = constants[1 + Couplings::running_block_scale[b]];
        const double r1 = ( 1. / g - 1. / g0 ) / beta0;
        const double r2 = std::log( g0 / g ) / beta0;
        a.resize( size * size );
        for( int n = 0; n < size * size; ++n ) a[n] = k.m1[entry + n] * r1 + k.m2[entry + n] * r2;
        if( !expmv( size, a.data(), c.data() + first ) ) return false;
        first += size;
        entry += size * size;
      }
      for( int i = 0; i < Couplings::nrunning; ++i ) running[i] = c[i];
      return true;
    }

    void ModelValues::event( const double g, const double as, const double mu_r, const double mu_extra, std::complex<double>* couplings,
                             double* parameters, const double* running ) const
    {
      std::vector<model::Cx<double>> c( Couplings::ncouplings + 1 );
      std::vector<double> p( Couplings::nparameters + 1 );
      Couplings::event( m_constants->d, g, as, mu_r, mu_extra, running, c.data(), p.data() );
      for( int n = 0; n < Couplings::ncouplings; n++ ) couplings[n] = std::complex<double>( c[n].re, c[n].im );
      for( int n = 0; n < Couplings::nparameters; n++ ) parameters[n] = p[n];
    }

    void ModelValues::eventQuad( const double g, const double as, const double mu_r, const double mu_extra, double* couplings,
                                 double* parameters, const double* running ) const
    {
      typedef model::dd dd;
      std::vector<model::Cx<dd>> c( Couplings::ncouplings + 1 );
      std::vector<dd> p( Couplings::nparameters + 1 );
      Couplings::event( m_constants->q, dd( g ), dd( as ), dd( mu_r ), dd( mu_extra ), running, c.data(), p.data() );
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

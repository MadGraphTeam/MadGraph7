// Copyright (C) 2026 UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// The kernel's part of the C++ virtual (LoopVirtual.h, dev/notes/nlo_madmatrix_virtual_phase3d.md,
// step 4): the process tables of a kernel (describe), and for a page of events the counterterms,
// the coefficients of the loop polynomials and the momenta of the Born wavefunctions of each lane,
// summed over the helicities of the lane with MadLoop's multipliers (KernelPage). Each lane takes its
// own helicities, as the Born and reals of MadMatrix do (hel_sv per lane): a page of events with one
// helicity each, different from lane to lane (MC over helicities), costs one helicity, not the
// union of its lanes' helicities (dev/notes/nlo_madmatrix_virtual_phase3d.md, step 5). It is compiled
// with the kernel, after the kernel's header, with the kernel's flags; Virtual is not (LoopVirtual.cc).
// CPU backends: one event per page, or neppV on the SIMD backend. The rescue library runs the same
// page in double-double (LoopRescue.h).

#ifndef MADMATRIX_LOOPKERNELPAGE_H
#define MADMATRIX_LOOPKERNELPAGE_H 1

#include "LoopVirtual.h"

#include <complex>
#include <stdexcept>
#include <string>
#include <vector>

namespace madmatrix
{
  namespace loop
  {
    // The tables of Kernel (madmatrix/loop_numerator.py, driver_table_lines) for Virtual
    template<class Kernel>
    Process describe()
    {
      Process p;
      p.nexternal = Kernel::nexternal;
      p.ncomb = Kernel::ncomb;
      p.nsqso = Kernel::nsqso;
      p.nsqsoborn = Kernel::nsqsoborn;
      p.nflavors = Kernel::nflavors;
      p.ngroups = Kernel::nloopgroups;
      p.loopmaxcoefs = Kernel::loopmaxcoefs;
      p.maxrank = Kernel::loopmaxrank;
      p.nwavefuncs = Kernel::nwavefuncs;
      p.nparameters = Kernel::nparameters;
      p.broken_sym = Kernel::broken_sym;
      p.iden = Kernel::iden;
      p.helavgfactor = Kernel::helavgfactor;
      p.chosen_sqso = Kernel::chosen_sqso;
      p.filter_flavor = Kernel::filter_flavor;
      p.nfilterslots = Kernel::nfilterslots;
      p.filter_slots = Kernel::filter_slots;
      p.maxloopline = Kernel::maxloopline;
      p.maxloopmothers = Kernel::maxloopmothers;
      p.max_spin_connected_to_loop = Kernel::max_spin_connected_to_loop;
      p.group_denominators = Kernel::group_denominators;
      p.group_heft = Kernel::group_heft;
      p.group_sqso = &Kernel::group_sqso[0][0];
      p.nreductions = Kernel::nloopgroups > 0 ? Kernel::group_reductions[Kernel::nloopgroups] : 0;
      p.reduction_group = Kernel::reduction_group;
      p.reduction_rank = Kernel::reduction_rank;
      p.reduction_pairing = &Kernel::reduction_pairing[0][0];
      p.reduction_mothers = &Kernel::reduction_mothers[0][0];
      p.reduction_masses = &Kernel::reduction_masses[0][0][0];
      p.group_reduction = &Kernel::group_reduction;
      p.coefficient_powers = &Kernel::coefficient_powers[0][0];
      p.ncollierslots = Kernel::ncollierslots;
      p.ninitial = Kernel::ninitial;
      p.external_masses = Kernel::external_masses;
      p.external_offshell = Kernel::external_offshell;
      return p;
    }

#ifdef MADMATRIX_SIMD
    constexpr int pageLanes = neppV;
    // (the conversions are explicit for FPTYPE=dd, whose lanes Virtual reads rounded to double)
    template<class V>
    inline double laneOf( const V& v, const int l ) { return double( v[l] ); }
    inline std::complex<double> laneOf( const cxtype_sv& c, const int l ) { return { double( c.real()[l] ), double( c.imag()[l] ) }; }
    inline void setLane( fptype_sv& v, const int l, const fptype x ) { v[l] = x; }
    inline void setHelicity( fptype_amp_sv& v, const int l, const int x ) { v[l] = fptype_amp( x ); }
    inline fptype valueOf( const fptype_sv& v, const int l ) { return v[l]; }
    inline fptype realOf( const cxtype_sv& c, const int l ) { return c.real()[l]; }
    inline fptype imagOf( const cxtype_sv& c, const int l ) { return c.imag()[l]; }
#else
    constexpr int pageLanes = 1;
    template<class V>
    inline double laneOf( const V& v, const int ) { return double( v ); }
    inline std::complex<double> laneOf( const cxtype_sv& c, const int ) { return { double( cxreal( c ) ), double( cximag( c ) ) }; }
    inline void setLane( fptype_sv& v, const int, const fptype x ) { v = x; }
    inline void setHelicity( fptype_amp_sv& v, const int, const int x ) { v = fptype_amp( x ); }
    inline fptype valueOf( const fptype_sv& v, const int ) { return v; }
    inline fptype realOf( const cxtype_sv& c, const int ) { return cxreal( c ); }
    inline fptype imagOf( const cxtype_sv& c, const int ) { return cximag( c ); }
#endif

    // The kernel run over the helicities of a page: M_ACCESS reads the momenta, W_ACCESS and
    // A_ACCESS the wavefunctions and amplitudes (the host access classes)
    template<class Kernel, class M_ACCESS, class W_ACCESS, class A_ACCESS>
    class KernelPage
    {
    public:
      static constexpr int nlanes = pageLanes;
      static constexpr int ncoefficients = Kernel::loopmaxcoefs * Kernel::nsqso * Kernel::nloopgroups;
      static constexpr int ncounterterms = 3 * ( Kernel::nsqso + 1 );

      KernelPage()
        : m_w( ALOHAOBJ::nw6 * Kernel::nwavefuncs ), m_pw( 4 * Kernel::nwavefuncs ), m_W( Kernel::nwavefuncs ),
          m_amp( Kernel::nbornamps + 1 ), m_ampl( 3 * Kernel::nctamps + 1 ), m_ct( ncounterterms ), m_ct1( ncounterterms ),
          m_lc( ncoefficients ), m_born( Kernel::nsqsoborn + 1 ), m_born1( Kernel::nsqsoborn + 1 )
      {
        for( int n = 0; n < Kernel::nwavefuncs; n++ ) m_W[n] = ALOHAOBJ( &m_pw[4 * n], &m_w[ALOHAOBJ::nw6 * n] );
        for( auto& c: m_lc ) c = cxzero_sv();
      }

      // One page: the momenta (M_ACCESS's layout), rows[l] the 0-based flavour row of lane l, the
      // couplings of the kernel's coupling_names (one vector of lanes each) and the values of its
      // parameter_names; and mult[h * nlanes + l] the multiplier of helicity configuration h
      // (0-based) in lane l, MadLoop's HEL_MULT, 0 where the lane does not take h. Pass k of the
      // page computes, in each lane, the k-th configuration that the lane takes (in increasing order,
      // so that a lane sums its helicities in the order of a page of its own); a lane that has
      // taken all of its configurations computes its last again with multiplier 0, and the page
      // makes as many passes as its lanes take configurations at most. The legs take the flavours of their lane's row
      // (Kernel::flavours, as MadLoop's GET_VIRTUAL_FLAVOR gives them), and a row the process lacks
      // stops the page before the kernel reads outside its tables (plan change 15 of
      // dev/notes/nlo_madmatrix_virtual_phase3d.md): every lane needs a row of the process, a lane
      // that takes no helicity too.
      // loops false: the Born alone (laneBorn), without the counterterms and coefficients, for a call
      // that needs the Born of every helicity configuration (the set-up of the filters, an output)
      void run( const fptype_momenta* momenta, const int* rows, const cxtype_sv* couplings, const fptype* parameters, const int* mult,
                const bool loops = true )
      {
        for( int l = 0; l < nlanes; l++ )
        {
          if( rows[l] < 0 || rows[l] >= Kernel::nflavors )
            throw std::runtime_error( "MadMatrix virtual: flavour row " + std::to_string( rows[l] + 1 ) + " in lane " + std::to_string( l ) +
                                      ", which the process lacks (rows 1 to " + std::to_string( Kernel::nflavors ) + ")" );
          for( int i = 0; i < Kernel::nexternal; i++ ) m_flavours[l * Kernel::nexternal + i] = Kernel::flavours[rows[l]][i];
        }
        for( auto& c: m_ct ) c = fptype_sv{};
        if( loops ) used( [this]( const int n ) { m_lc[n] = cxzero_sv(); } );
        for( auto& c: m_born ) c = fptype_sv{};
        // the configurations of each lane, m_take[k * nlanes + l] the k-th of lane l
        int count[nlanes] = {}, passes = 0;
        for( int h = 0; h < Kernel::ncomb; h++ )
          for( int l = 0; l < nlanes; l++ )
            if( mult[h * nlanes + l] != 0 ) m_take[count[l]++ * nlanes + l] = h;
        for( int l = 0; l < nlanes; l++ ) passes = count[l] > passes ? count[l] : passes;
        for( int k = 0; k < passes; k++ )
        {
          fptype_sv m{};
          fptype_amp_sv hel_sv[Kernel::nexternal];
          for( int l = 0; l < nlanes; l++ )
          {
            const int h = count[l] == 0 ? 0 : m_take[( k < count[l] ? k : count[l] - 1 ) * nlanes + l];
            setLane( m, l, k < count[l] ? fptype( mult[h * nlanes + l] ) : fptype( 0 ) );
            for( int i = 0; i < Kernel::nexternal; i++ ) setHelicity( hel_sv[i], l, Kernel::helicities[h][i] );
          }
          Kernel::template tree_amplitudes<M_ACCESS, W_ACCESS, A_ACCESS>( momenta, hel_sv, m_flavours, rows, couplings, parameters,
                                                                          m_W.data(), m_amp.data(), m_ampl.data() );
          for( auto& c: m_born1 ) c = fptype_sv{};
          Kernel::born_sum( m_amp.data(), fptype( 1 ), m_born1.data() );
          for( int n = 1; n <= Kernel::nsqsoborn; n++ ) m_born[n] += m * m_born1[n];
          if( !loops ) continue;
          for( auto& c: m_ct1 ) c = fptype_sv{};
          Kernel::counterterm_sum( m_amp.data(), m_ampl.data(), fptype( 1 ), m_ct1.data() );
          for( int n = 0; n < ncounterterms; n++ ) m_ct[n] += m * m_ct1[n];
          // loop_coefficients adds to m_lc what is linear in the Born amplitudes (colour_sums): the
          // multiplier goes into them
          for( int n = 0; n < Kernel::nbornamps; n++ ) m_amp[n] = m * m_amp[n];
          Kernel::template loop_coefficients<W_ACCESS>( m_W.data(), m_amp.data(), rows, couplings, parameters, m_lc.data() );
        }
      }

      // What Virtual::evaluate reads of lane l (Event): coefficients[ncoefficients],
      // counterterms[ncounterterms], momenta[4 * nwavefuncs]. Of the coefficients, those that a loop
      // of the process can have: the caller zeroes the others once
      void lane( const int l, std::complex<double>* coefficients, double* counterterms, double* momenta ) const
      {
        used( [&]( const int n ) { coefficients[n] = laneOf( m_lc[n], l ); } );
        for( int n = 0; n < ncounterterms; n++ ) counterterms[n] = laneOf( m_ct[n], l );
        for( int n = 0; n < 4 * Kernel::nwavefuncs; n++ ) momenta[n] = laneOf( m_pw[n], l );
      }

      // The Born of lane l summed over the helicity configurations of the page with their
      // multipliers, normalised as born_matrix.f's call with the row and helicity hel (USERHEL) of
      // the lane: born[nsqsoborn + 1], MadLoop's ANS(0, 0..nsqsoborn) when the page took every
      // configuration (hel -1) or hel's alone with multiplier 1 (a page with loops false, say).
      // The kernel takes it at the momenta it was given (improved when ImprovePSPoint >= 0),
      // MadLoop at P_USER.
      void laneBorn( const int l, const int row, const int hel, double* born ) const
      {
        born[0] = 0;
        for( int s = 1; s <= Kernel::nsqsoborn; s++ )
        {
          born[s] = laneOf( m_born[s], l ) / Kernel::iden * Kernel::broken_sym[row];
          if( Kernel::chosen_sqso_born[s - 1] ) born[0] += born[s];
        }
        if( hel != -1 )
          for( int s = 0; s <= Kernel::nsqsoborn; s++ ) born[s] *= Kernel::helavgfactor;
      }

#ifdef MADMATRIX_DOUBLEDOUBLE
      // What the rescue reads of lane l (LoopRescue.h), each double-double as its two doubles (hi,
      // lo): coefficients[ncoefficients][4] (the real part, then the imaginary part) and
      // counterterms[ncounterterms][2]; momenta[4 * nwavefuncs], the wavefunction momenta rounded
      // to double, which MadLoop's rescue gives CutTools (MP_COMPUTE_LOOP_COEFS copies its
      // quadruple-precision wavefunctions into the double ones, DPW_COPIED); and momenta_dd[4 *
      // nwavefuncs][2], the same as pairs of doubles, from which Ninja, NinjaRS and TIRust take the
      // loop momenta in quadruple precision (MP_PL). The coefficients as in lane
      void laneQuad( const int l, double* coefficients, double* counterterms, double* momenta, double* momenta_dd ) const
      {
        used( [&]( const int n ) {
          const fptype re = realOf( m_lc[n], l ), im = imagOf( m_lc[n], l );
          coefficients[4 * n] = re.hi();
          coefficients[4 * n + 1] = re.lo();
          coefficients[4 * n + 2] = im.hi();
          coefficients[4 * n + 3] = im.lo();
        } );
        for( int n = 0; n < ncounterterms; n++ )
        {
          const fptype c = valueOf( m_ct[n], l );
          counterterms[2 * n] = c.hi();
          counterterms[2 * n + 1] = c.lo();
        }
        for( int n = 0; n < 4 * Kernel::nwavefuncs; n++ )
        {
          const fptype p = valueOf( m_pw[n], l );
          momenta[n] = p.hi() + p.lo(); // the double nearest the double-double, normalised or not
          momenta_dd[2 * n] = p.hi();
          momenta_dd[2 * n + 1] = p.lo();
        }
      }
#endif

    private:
      // f( n ) for the coefficients n that a loop of the process can have: those of the squared
      // orders of each group (group_sqso), up to the rank of its loops (group_coefficients). The
      // others, most of them for a group of low rank, stay zero
      template<class F>
      static void used( const F& f )
      {
        for( int g = 0; g < Kernel::nloopgroups; g++ )
          for( int s = 0; s < Kernel::nsqso; s++ )
            if( Kernel::group_sqso[g][s] )
            {
              const int first = ( g * Kernel::nsqso + s ) * Kernel::loopmaxcoefs;
              for( int n = first; n < first + Kernel::group_coefficients[g]; n++ ) f( n );
            }
      }

      std::vector<cxtype_sv> m_w;
      std::vector<fptype_momenta_sv> m_pw;
      std::vector<ALOHAOBJ> m_W;
      std::vector<cxtype_sv> m_amp, m_ampl;
      std::vector<fptype_sv> m_ct, m_ct1;
      std::vector<cxtype_sv> m_lc;
      std::vector<fptype_sv> m_born, m_born1; // the Born per squared order (born_sum), [0] unused
      int m_flavours[nlanes * Kernel::nexternal] = {}; // the flavours of each lane's legs, from its row
      int m_take[Kernel::ncomb * nlanes] = {};         // the configurations each lane takes (run)
    };
  }
}

#endif // MADMATRIX_LOOPKERNELPAGE_H

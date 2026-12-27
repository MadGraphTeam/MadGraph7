// Copyright (C) 2026 UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// The quadruple-precision rescue of the C++ virtual (dev/notes/nlo_madmatrix_virtual_phase3d.md,
// D1): a library of its own, built from the process's generated source with FPTYPE=dd, which the
// double build loads the first time an event needs it (MadLoop's switch to quadruple precision:
// Virtual::evaluate returns false). For each event it improves P_USER in double-double (SET_MP_PS),
// runs the double-double kernel there (MP_COMPUTE_LOOP_COEFS), and runs MadLoop's stability test
// with the libraries that have a quadruple-precision mode (Virtual::rescue).
//
// The two builds share only the C interface below. Most other symbols of the rescue library have
// the double build's names, so the library is compiled with -fvisibility=hidden
// -fvisibility-inlines-hidden and linked with a list that exports only these functions (D1); the
// reductions, which it takes from a shared library, have names of their own (LoopVirtual.h).
//
// The rescue takes the kernel's couplings and parameters in double-double from its caller:
// MadMatrix computes its model in double only. A test passes MadLoop's quadruple-precision values.

#ifndef MADMATRIX_LOOPRESCUE_H
#define MADMATRIX_LOOPRESCUE_H 1

extern "C"
{
  // One event to rescue: what the double build's Event and Answer (LoopVirtual.h) hold for it,
  // and where its answer goes
  struct madmatrix_loop_rescue_event
  {
    int row;                    // Event::row
    int hel;                    // Event::hel
    double mu_r;                // Event::mu_r
    double prec_asked;          // Event::prec_asked
    const int* mult;            // [ncomb]: HEL_MULT of each helicity configuration, 0 where the event
                                // does not take it; null: 1 for hel's configuration, or for all
                                // (Answer::mult)
    const char* goodamp;        // [ngroups][nsqso]: the loop filter of the call (Answer::goodamp), null
                                // for none
    const double* p_user;       // [nexternal][4]: Event::p_user
    const double* p;            // [nexternal][4]: Event::p, the momenta of the double pass
    const double* momenta;      // [nwavefuncs][4]: Event::momenta, the double pass's wavefunction
                                // momenta, which give the loop momenta of the reductions when the
                                // rescue's integrand is in double (MadLoop's rescue then computes
                                // them again at the improved momenta rounded to double, which
                                // ImprovePSPoint >= 0 makes the double pass's); in quadruple
                                // precision it takes its own, rounded to double, as MadLoop's does
    const double* born;         // [nsqsoborn + 1]: Event::born
    const double* parameters;   // [nparameters]: Event::parameters (the masses of the loop lines)
    const double* coefficients; // [ngroups][nsqso][loopmaxcoefs][2]: Event::coefficients (re, im) and
    const double* counterterms; // [3][nsqso + 1]: Event::counterterms, which the rescue takes when its
                                // integrand is in double (UseQPIntegrandFor .FALSE.)
    const double* evaluations;  // [2][3][nsqso + 1]: Answer::evaluations
    // the kernel's model in double-double, pairs of doubles (hi, lo): the values of its
    // parameter_names [nparameters][2], and dd_ncouplings couplings [dd_ncouplings][4] (re hi,
    // re lo, im hi, im lo), its coupling_names and any its flavour table reads after them
    const double* dd_parameters;
    int dd_ncouplings;
    const double* dd_couplings;
    // the answer: Answer::ans [4][max(nsqso, nsqsoborn) + 1], Answer::prec [nsqso + 1], Answer::ret_code
    double* ans;
    double* prec;
    int* ret_code;
  };

  // The rescue of the library's process with the MadLoopParams.dat at params_path: a handle, or
  // null with a message in error (at most nerror characters with its end)
  void* madmatrix_loop_rescue_new( const char* params_path, char* error, int nerror );
  // The rescue of n events, each with its own momenta, row and helicity: 0, or 1 with a message
  // in error where MadLoop stops
  int madmatrix_loop_rescue_run( void* rescue, int n, const madmatrix_loop_rescue_event* events, char* error, int nerror );
  // For the validation, what MP_COMPUTE_LOOP_COEFS computes for each of n events, in pages as
  // madmatrix_loop_rescue_run forms them, as pairs of doubles: the improved momenta p
  // [n][nexternal][4][2], the coefficients [n][ngroups][nsqso][loopmaxcoefs][4] and the
  // counterterms [n][3][nsqso + 1][2]. 0, or 1 with a message in error
  int madmatrix_loop_rescue_coefficients( void* rescue, int n, const madmatrix_loop_rescue_event* events, double* p,
                                          double* coefficients, double* counterterms, char* error, int nerror );
  void madmatrix_loop_rescue_delete( void* rescue );

  // their types, for dlsym
  typedef void* ( *madmatrix_loop_rescue_new_t )( const char*, char*, int );
  typedef int ( *madmatrix_loop_rescue_run_t )( void*, int, const madmatrix_loop_rescue_event*, char*, int );
  typedef int ( *madmatrix_loop_rescue_coefficients_t )( void*, int, const madmatrix_loop_rescue_event*, double*, double*, double*, char*,
                                                         int );
  typedef void ( *madmatrix_loop_rescue_delete_t )( void* );
}

#ifdef MADMATRIX_DOUBLEDOUBLE

#include "LoopKernelPage.h"
#include "MemoryAccessAmplitudes.h"
#include "MemoryAccessWavefunctions.h"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <exception>
#include <memory>
#include <stdexcept>
#include <vector>

namespace madmatrix
{
  namespace loop
  {
    template<class Kernel>
    class Rescue
    {
    public:
      explicit Rescue( const Params& params )
        : m_virtual( describe<Kernel>(), params, true ), m_momenta( Kernel::nexternal * 4 * Page::nlanes ),
          m_p( Page::nlanes * 8 * Kernel::nexternal ), m_coefs( Page::nlanes * 4 * Page::ncoefficients ),
          m_ct( Page::nlanes * 2 * Page::ncounterterms ), m_ctd( Page::ncounterterms ), m_pw( Page::nlanes * 4 * Kernel::nwavefuncs ),
          m_pwdd( Page::nlanes * 8 * Kernel::nwavefuncs ),
          m_param( Kernel::nparameters + 1 ),
          m_rows( Page::nlanes ), m_mult( Kernel::ncomb * Page::nlanes )
      {
      }

      // the rescue of n events, a page of up to nlanes at a time: consecutive events with the same
      // parameters (the kernel reads them once per page); each lane has its event's couplings
      void run( const int n, const madmatrix_loop_rescue_event* events )
      {
        constexpr int ns = Kernel::nsqso, ncol = ( Kernel::nsqso > Kernel::nsqsoborn ? Kernel::nsqso : Kernel::nsqsoborn ) + 1;
        for( int first = 0, lanes = 0; first < n; first += lanes )
        {
          lanes = 1;
          while( lanes < Page::nlanes && first + lanes < n && sameParameters( events[first], events[first + lanes] ) ) lanes++;
          compute( events + first, lanes );
          for( int l = 0; l < lanes; l++ )
          {
            const madmatrix_loop_rescue_event& e = events[first + l];
            Event ev;
            ev.row = e.row;
            ev.hel = e.hel;
            ev.mu_r = e.mu_r;
            ev.prec_asked = e.prec_asked;
            ev.born = e.born;
            ev.parameters = e.parameters;
            ev.coefficients = reinterpret_cast<const std::complex<double>*>( e.coefficients );
            // the loop momenta of the reductions: in quadruple precision those of the rescue's own
            // wavefunctions rounded to double (MP_COMPUTE_LOOP_COEFS copies its wavefunctions
            // into the double ones, DPW_COPIED), else the double pass's
            ev.momenta = m_virtual.quadIntegrand() ? &m_pw[l * 4 * Kernel::nwavefuncs] : e.momenta;
            // and, for Ninja, NinjaRS and TIRust, those of its wavefunctions in quadruple precision
            ev.dd_momenta = m_virtual.quadIntegrand() ? &m_pwdd[l * 8 * Kernel::nwavefuncs] : nullptr;
            ev.p = e.p;
            ev.p_user = e.p_user;
            ev.goodamp = e.goodamp;
            ev.dd_coefficients = &m_coefs[l * 4 * Page::ncoefficients];
            if( m_virtual.quadIntegrand() )
            {
              // ANSDP: the counterterm sum of MP_COMPUTE_LOOP_COEFS rounded to double (the high
              // word of a normalised double-double)
              for( int c = 0; c < Page::ncounterterms; c++ ) m_ctd[c] = m_ct[( l * Page::ncounterterms + c ) * 2];
              ev.counterterms = m_ctd.data();
            }
            else
              ev.counterterms = e.counterterms;
            Answer a;
            m_virtual.rescue( ev, e.evaluations, a );
            if( a.ncolumns != ncol || static_cast<int>( a.prec.size() ) != ns + 1 ) throw std::logic_error( "the rescue's answer" );
            std::copy( a.ans.begin(), a.ans.end(), e.ans );
            std::copy( a.prec.begin(), a.prec.end(), e.prec );
            *e.ret_code = a.ret_code;
          }
        }
      }

      // what MP_COMPUTE_LOOP_COEFS computes for n events (madmatrix_loop_rescue_coefficients), in
      // the pages of run
      void coefficients( const int n, const madmatrix_loop_rescue_event* events, double* p, double* coefficients, double* counterterms )
      {
        constexpr int np = 8 * Kernel::nexternal, nc = 4 * Page::ncoefficients, nt = 2 * Page::ncounterterms;
        for( int first = 0, lanes = 0; first < n; first += lanes )
        {
          lanes = 1;
          while( lanes < Page::nlanes && first + lanes < n && sameParameters( events[first], events[first + lanes] ) ) lanes++;
          compute( events + first, lanes );
          std::copy( m_p.begin(), m_p.begin() + lanes * np, p + first * np );
          std::copy( m_coefs.begin(), m_coefs.begin() + lanes * nc, coefficients + first * nc );
          std::copy( m_ct.begin(), m_ct.begin() + lanes * nt, counterterms + first * nt );
        }
      }

    private:
      // The momenta of a page: buffer[( ipar * 4 + ip4 ) * nlanes + lane]
      struct Momenta
      {
        static fptype_momenta_sv kernelAccessIp4IparConst( const fptype_momenta* buffer, const int ip4, const int ipar )
        {
          static_assert( sizeof( fptype_momenta_sv ) == pageLanes * sizeof( fptype_momenta ) );
          fptype_momenta_sv v;
          std::memcpy( static_cast<void*>( &v ), buffer + ( ipar * 4 + ip4 ) * pageLanes, sizeof( v ) );
          return v;
        }
      };
      typedef KernelPage<Kernel, Momenta, HostAccessWavefunctions, HostAccessAmplitudes> Page;

      static fptype dd( const double* pair ) { return fptype( pair[0], pair[1] ); }

      // whether two events have the same parameters in double-double (by value: each event may
      // have its own copy)
      static bool sameParameters( const madmatrix_loop_rescue_event& a, const madmatrix_loop_rescue_event& b )
      {
        if( a.dd_parameters == b.dd_parameters ) return true;
        if( !a.dd_parameters || !b.dd_parameters ) return false;
        return std::memcmp( a.dd_parameters, b.dd_parameters, 2 * Kernel::nparameters * sizeof( double ) ) == 0;
      }

      // SET_MP_PS and MP_COMPUTE_LOOP_COEFS for the events e[0..lanes) of one page: their improved
      // momenta into m_p, their coefficients and counterterms into m_coefs and m_ct (the double
      // ones promoted when the integrand is in double), and, with the integrand in quadruple
      // precision, their wavefunction momenta rounded to double into m_pw and as pairs of doubles
      // into m_pwdd
      void compute( const madmatrix_loop_rescue_event* e, const int lanes )
      {
        constexpr int nl = Page::nlanes, next = Kernel::nexternal;
        for( int l = 0; l < lanes; l++ )
        {
          if( e[l].dd_ncouplings < Kernel::ncouplings || !e[l].dd_parameters || !e[l].dd_couplings )
            throw std::runtime_error( "the rescue needs the kernel's couplings and parameters in double-double" );
          if( e[l].dd_ncouplings != e[0].dd_ncouplings || !sameParameters( e[l], e[0] ) )
            throw std::logic_error( "a page of the rescue with different parameters" );
        }
        for( int l = 0; l < nl; l++ )
        {
          // a short page repeats its last event
          const madmatrix_loop_rescue_event& ev = e[std::min( l, lanes - 1 )];
          double* p = &m_p[l * 8 * next];
          if( l < lanes )
            m_virtual.improveQuad( ev.p_user, ev.dd_parameters, p );
          else
            std::copy( m_p.begin() + ( lanes - 1 ) * 8 * next, m_p.begin() + lanes * 8 * next, p );
          for( int i = 0; i < next; i++ )
            for( int k = 0; k < 4; k++ ) m_momenta[( i * 4 + k ) * nl + l] = fptype_momenta( p[2 * ( 4 * i + k )], p[2 * ( 4 * i + k ) + 1] );
          if( ev.row < 0 || ev.row >= Kernel::nflavors ) throw std::runtime_error( "the rescue of a flavour row the process lacks" );
          m_rows[l] = ev.row;
          for( int h = 0; h < Kernel::ncomb; h++ )
            m_mult[h * nl + l] = ev.mult ? ev.mult[h] : ( ev.hel == -1 || ev.hel == h + 1 ? 1 : 0 );
        }
        if( !m_virtual.quadIntegrand() )
        {
          // MP_COMPUTE_LOOP_COEFS with COMPUTE_INTEGRAND_IN_QP false: the double ones, promoted
          for( int l = 0; l < lanes; l++ )
          {
            for( int c = 0; c < Page::ncoefficients; c++ )
            {
              double* q = &m_coefs[( l * Page::ncoefficients + c ) * 4];
              q[0] = e[l].coefficients[2 * c];
              q[1] = 0.;
              q[2] = e[l].coefficients[2 * c + 1];
              q[3] = 0.;
            }
            for( int c = 0; c < Page::ncounterterms; c++ )
            {
              m_ct[( l * Page::ncounterterms + c ) * 2] = e[l].counterterms[c];
              m_ct[( l * Page::ncounterterms + c ) * 2 + 1] = 0.;
            }
          }
          return;
        }
        const int ncoup = e[0].dd_ncouplings;
        if( static_cast<int>( m_coup.size() ) < ncoup + 1 ) m_coup.resize( ncoup + 1 );
        // each lane its event's couplings (alpha_s may differ from event to event); a short page
        // repeats its last event
        for( int c = 0; c < ncoup; c++ )
        {
#ifdef MADMATRIX_SIMD
          fptype_sv re{}, im{};
          for( int l = 0; l < nl; l++ )
          {
            const double* q = e[std::min( l, lanes - 1 )].dd_couplings + 4 * c;
            re[l] = dd( q );
            im[l] = dd( q + 2 );
          }
          m_coup[c] = cxmake( re, im );
#else
          const double* q = e[0].dd_couplings + 4 * c;
          m_coup[c] = cxmake( dd( q ), dd( q + 2 ) );
#endif
        }
        for( int k = 0; k < Kernel::nparameters; k++ ) m_param[k] = dd( e[0].dd_parameters + 2 * k );
        m_page.run( m_momenta.data(), m_rows.data(), m_coup.data(), m_param.data(), m_mult.data() );
        for( int l = 0; l < lanes; l++ )
          m_page.laneQuad( l, &m_coefs[l * 4 * Page::ncoefficients], &m_ct[l * 2 * Page::ncounterterms], &m_pw[l * 4 * Kernel::nwavefuncs],
                           &m_pwdd[l * 8 * Kernel::nwavefuncs] );
      }

      Virtual m_virtual;
      Page m_page;
      std::vector<fptype_momenta> m_momenta;
      std::vector<double> m_p, m_coefs, m_ct, m_ctd, m_pw, m_pwdd;
      std::vector<cxtype_sv> m_coup;
      std::vector<fptype> m_param;
      std::vector<int> m_rows, m_mult;
    };

    // the C entry points' bodies: a failure becomes a message
    inline void rescueMessage( const std::exception& x, char* error, const int nerror )
    {
      if( error && nerror > 0 ) std::snprintf( error, nerror, "%s", x.what() );
    }

    template<class Kernel>
    void* rescueNew( const char* params_path, char* error, const int nerror )
    {
      try
      {
        return new Rescue<Kernel>( Params::read( params_path ) );
      }
      catch( const std::exception& x )
      {
        rescueMessage( x, error, nerror );
        return nullptr;
      }
    }

    template<class Kernel>
    int rescueRun( void* rescue, const int n, const madmatrix_loop_rescue_event* events, char* error, const int nerror )
    {
      try
      {
        static_cast<Rescue<Kernel>*>( rescue )->run( n, events );
        return 0;
      }
      catch( const std::exception& x )
      {
        rescueMessage( x, error, nerror );
        return 1;
      }
    }

    template<class Kernel>
    int rescueCoefficients( void* rescue, const int n, const madmatrix_loop_rescue_event* events, double* p, double* coefficients,
                            double* counterterms, char* error, const int nerror )
    {
      try
      {
        static_cast<Rescue<Kernel>*>( rescue )->coefficients( n, events, p, coefficients, counterterms );
        return 0;
      }
      catch( const std::exception& x )
      {
        rescueMessage( x, error, nerror );
        return 1;
      }
    }
  }
}

// The rescue library's entry points for the kernel KERNEL, in one translation unit of the library
#define MADMATRIX_LOOP_RESCUE_ENTRY_POINTS( KERNEL )                                                                             \
  extern "C" __attribute__( ( visibility( "default" ) ) ) void* madmatrix_loop_rescue_new( const char* path, char* error, int n ) \
  {                                                                                                                               \
    return madmatrix::loop::rescueNew<KERNEL>( path, error, n );                                                                  \
  }                                                                                                                               \
  extern "C" __attribute__( ( visibility( "default" ) ) ) int madmatrix_loop_rescue_run( void* r, int n,                          \
                                                                                         const madmatrix_loop_rescue_event* e,    \
                                                                                         char* error, int nerror )                \
  {                                                                                                                               \
    return madmatrix::loop::rescueRun<KERNEL>( r, n, e, error, nerror );                                                          \
  }                                                                                                                               \
  extern "C" __attribute__( ( visibility( "default" ) ) ) int madmatrix_loop_rescue_coefficients(                                \
    void* r, int n, const madmatrix_loop_rescue_event* e, double* p, double* c, double* t, char* error, int nerror )              \
  {                                                                                                                               \
    return madmatrix::loop::rescueCoefficients<KERNEL>( r, n, e, p, c, t, error, nerror );                                        \
  }                                                                                                                               \
  extern "C" __attribute__( ( visibility( "default" ) ) ) void madmatrix_loop_rescue_delete( void* r )                           \
  {                                                                                                                               \
    delete static_cast<madmatrix::loop::Rescue<KERNEL>*>( r );                                                                    \
  }

#endif // MADMATRIX_DOUBLEDOUBLE

#endif // MADMATRIX_LOOPRESCUE_H

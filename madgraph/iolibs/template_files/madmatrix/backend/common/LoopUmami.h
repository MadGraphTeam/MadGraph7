// Copyright (C) 2026 UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// The UMAMI interface of the C++ virtual (dev/notes/nlo_madmatrix_virtual_phase3d.md, the bridge;
// the keys in phase3d-bridge-plan.md): one process per library, which a generated LoopUmami.cc
// makes with MADMATRIX_LOOP_UMAMI_ENTRY_POINTS. A call of umami_matrix_element is, for each event,
// one call of MadLoop's SLOOPMATRIXHEL_THRES_FLAVOR with ALWAYS_TEST_STABILITY, in the order of the
// events: the improvement of the momenta, the kernel by pages of events, the stability test, and
// the quadruple-precision rescue, a library of its own (LoopRescue.h) that the first event to need
// it loads.
//
// Inputs: UMAMI_IN_MOMENTA (required); UMAMI_IN_FLAVOR_INDEX, the 0-based flavour row (MadLoop's
// FLAV_IDX - 1, 0 without it); UMAMI_IN_HELICITY_INDEX, the 0-based helicity configuration of the
// table of UMAMI_META_HELICITIES, -1 (or without it) for the sum; UMAMI_IN_SCALE, the
// renormalisation scale MU_R (the card's without it); UMAMI_IN_G_STRONG or UMAMI_IN_ALPHA_S (the
// card's without them; the card of an NLO output has neither, so its calls give both);
// UMAMI_IN_G_EW, which scales each squared order by its QED power; UMAMI_IN_G_STRONG_EXTRA_SCALE,
// the strong coupling g' at the extra scale of running.py, to which the parameters that running.py
// evolves go from their card values (ModelValues::evolve, as the tree matrix elements' do), and
// which, not positive (MadFKS's GOTHER before the model sets one) or without it, leaves them at
// their card values, as MadLoop does; UMAMI_IN_EXTRA_SCALE, the extra scale mu' itself, which a
// process whose couplings read it (ModelValues::readsExtraScale, as SMEFTatNLO_running's UV
// counterterms do) requires and another ignores.
// Outputs: UMAMI_OUT_LOOP, UMAMI_OUT_LOOP_ACCURACY, UMAMI_OUT_LOOP_RETURN_CODE and
// UMAMI_OUT_MATRIX_ELEMENT, the Born of the chosen squared orders (MadLoop's ANS(0, 0)).
// Options (umami_set_parameter): umami:loop_threshold (PREC_ASKED, the card's MLStabThres when not
// positive), before the first call umami:loop_forbid_helicity_double_check
// (SET_FORBID_HEL_DOUBLECHECK), umami:loop_collier_uv_poles and umami:loop_collier_ir_poles
// (COLLIER_COMPUTE_UV_POLES, COLLIER_COMPUTE_IR_POLES), and umami:loop_force_stability_check, which
// must be 1 (the only mode of the C++); umami:loop_timers, 1 to measure the calls from now on (0, the
// default: no clock is read); the external parameters of the model by name; and, for a
// process whose couplings use parameters that running.py evolves, the constants of their evolution
// as the tree libraries take them (RunningEvolution.h): umami:running_flavours, the number of
// flavours of beta0, and umami:running_g0:<block>, the strong coupling at the scale of the param
// card block <block> (ModelValues::runningScaleBlock), which an event with a positive
// UMAMI_IN_G_STRONG_EXTRA_SCALE needs.
// umami_get_parameter gives back the threshold, the constants and the parameters of the model, and
// also umami:loop_library:<k>, the number in MLReductionLib of the k-th library (from 1) that the
// calls try, once there was a call, and the seconds spent since umami:loop_timers was set to 1 in
// the kernel (umami:loop_time_kernel: the coefficients of the numerators and the Born), in the
// calls of the reduction libraries in double precision, with their scalar integrals
// (umami:loop_time_reduction), and in the rescue (umami:loop_time_rescue, its own kernel and
// reductions). The rest of a call is the couplings, the inputs of the reductions, the contraction of
// tensor integrals, the counterterms and the stability test.
//
// MadLoop5_resources (MadLoopParams.dat, and the filter files that the first calls set up) and the
// rescue library are found beside the library, or where madmatrix_loop_set_paths says.
//
// The reduction libraries keep global state (COLLIER's caches, CutTools's initialisation), so the
// calls of a library are serialised: one driving thread at a time, whatever the instances.

#ifndef MADMATRIX_LOOPUMAMI_H
#define MADMATRIX_LOOPUMAMI_H 1

#include "LoopKernelPage.h"
#include "LoopModelValues.h"
#include "LoopRescue.h"
#include "MemoryAccessAmplitudes.h"
#include "MemoryAccessWavefunctions.h"
#include "read_slha.h"
#include "umami.h"

#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dlfcn.h>
#include <exception>
#include <functional>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

namespace madmatrix
{
  namespace loop
  {
    // NaN by its bits: this file is compiled with -ffast-math, where the compiler takes
    // std::isnan( x ) for false and any comparison with a NaN for true
    inline bool isNaN( const double& x )
    {
      std::uint64_t bits;
      std::memcpy( &bits, &x, sizeof( bits ) );
      return ( bits & 0x7fffffffffffffffull ) > 0x7ff0000000000000ull;
    }

    // the momenta of one page, buffer[( ipar * 4 + ip4 ) * pageLanes + lane]
    struct UmamiPageMomenta
    {
      static fptype_momenta_sv kernelAccessIp4IparConst( const fptype_momenta* buffer, const int ip4, const int ipar )
      {
        static_assert( sizeof( fptype_momenta_sv ) == pageLanes * sizeof( fptype_momenta ) );
        fptype_momenta_sv v;
        std::memcpy( static_cast<void*>( &v ), buffer + ( ipar * 4 + ip4 ) * pageLanes, sizeof( v ) );
        return v;
      }
    };

    // the calls of every instance of the library, one at a time
    inline std::mutex& umamiLoopMutex()
    {
      static std::mutex m;
      return m;
    }

    template<class Kernel>
    class UmamiLoop
    {
    public:
      typedef KernelPage<Kernel, UmamiPageMomenta, HostAccessWavefunctions, HostAccessAmplitudes> Page;
      static constexpr int nl = Page::nlanes;
      static constexpr int nsqso = Kernel::nsqso;
      static constexpr int ncols = ( Kernel::nsqso > Kernel::nsqsoborn ? Kernel::nsqso : Kernel::nsqsoborn ) + 1;

      // the card's values; params: MadLoopParams.dat; filters: the start of the path of the filter
      // files (MadLoop's MLPATH and PROC_PREFIX); rescue: the rescue library
      UmamiLoop( const char* param_card, const std::string& params, const std::string& filters, const std::string& rescue )
        : m_params_path( params ), m_filters( filters ), m_rescue_path( rescue ), m_external( ModelValues::nexternal() )
      {
        if( ModelValues::ncouplings() != Kernel::ncouplings || ModelValues::nparameters() != Kernel::nparameters )
          throw std::runtime_error( "MadMatrix virtual: LoopCouplings.h is not the kernel's" );
        if( ModelValues::parametersPerEvent() )
          throw std::runtime_error( "MadMatrix virtual: masses or widths that depend on the strong coupling or the scale" );
        SLHAReader card( param_card, false );
        for( int i = 0; i < ModelValues::nexternal() + 2; i++ )
        {
          int ncodes = 0;
          const int* codes = nullptr;
          const std::string block = ModelValues::cardBlock( i, &ncodes, &codes );
          const double value = card.get_block_entry( block, std::vector<int>( codes, codes + ncodes ), ModelValues::cardFallback( i ) );
          // the strong coupling and the scale: the defaults of the events that do not give them, which
          // an NLO output's card lacks (its run sets them)
          if( isNaN( value ) && i < ModelValues::nexternal() )
            throw std::runtime_error( "MadMatrix virtual: the card " + std::string( param_card ) + " lacks block " + block + " entry " +
                                      std::to_string( codes[0] ) );
          if( i < ModelValues::nexternal() )
            m_external[i] = value;
          else if( i == ModelValues::nexternal() )
          {
            m_card_as = value;
            m_card_g = std::sqrt( 4 * M_PI * value );
          }
          else
            m_card_mur = value;
        }
        model();
      }

      ~UmamiLoop()
      {
        if( m_rescue ) m_rescue_delete( m_rescue );
      }

      // umami_set_parameter: an option, or an external parameter of the model
      UmamiStatus set( const std::string& name, const double value )
      {
        if( name == "umami:loop_threshold" )
        {
          m_prec_asked = value > 0 ? value : -1;
          return UMAMI_SUCCESS;
        }
        if( name == "umami:loop_force_stability_check" ) return value == 1 ? UMAMI_SUCCESS : UMAMI_ERROR;
        if( name == "umami:loop_timers" )
        {
          m_timed = value != 0;
          if( m_timed ) m_time_kernel = m_time_reduction = m_time_rescue = 0;
          if( m_virtual ) m_virtual->timeLibraries( clock( m_time_reduction ) );
          return UMAMI_SUCCESS;
        }
        const int running_index = runningIndex( name );
        if( running_index >= 0 )
        {
          // a number of flavours is an integer of [0,6], a g0 positive (RunningConstants::set)
          if( running_index == 0 ? !( value >= 0 && value <= 6 && value == std::floor( value ) ) : !( value > 0 ) ) return UMAMI_ERROR;
          m_running_constants[running_index] = value;
          m_last_known = false; // the couplings of the next event again
          return UMAMI_SUCCESS;
        }
        std::optional<bool>* option = name == "umami:loop_forbid_helicity_double_check" ? &m_forbid_double_check
                                      : name == "umami:loop_collier_uv_poles"            ? &m_collier_uv
                                      : name == "umami:loop_collier_ir_poles"            ? &m_collier_ir
                                                                                         : nullptr;
        if( option )
        {
          if( m_virtual ) return UMAMI_ERROR; // MadLoop reads them at its initialisation
          *option = value != 0;
          return UMAMI_SUCCESS;
        }
        for( int i = 0; i < ModelValues::nexternal(); i++ )
          if( name == ModelValues::externalName( i ) )
          {
            m_external[i] = value;
            model();
            return UMAMI_SUCCESS;
          }
        return UMAMI_ERROR_UNKNOWN_PARAMETER;
      }

      UmamiStatus get( const std::string& name, double* value ) const
      {
        if( name == "umami:loop_threshold" )
        {
          *value = m_prec_asked;
          return UMAMI_SUCCESS;
        }
        if( name == "umami:loop_time_kernel" || name == "umami:loop_time_reduction" || name == "umami:loop_time_rescue" )
        {
          *value = name == "umami:loop_time_kernel" ? m_time_kernel : name == "umami:loop_time_reduction" ? m_time_reduction : m_time_rescue;
          return UMAMI_SUCCESS;
        }
        static const std::string library = "umami:loop_library:";
        if( m_virtual && name.compare( 0, library.size(), library ) == 0 )
        {
          const std::vector<int>& libraries = m_virtual->params().libraries;
          const int k = std::atoi( name.c_str() + library.size() );
          if( k < 1 || k > int( libraries.size() ) ) return UMAMI_ERROR_UNKNOWN_PARAMETER;
          *value = libraries[k - 1];
          return UMAMI_SUCCESS;
        }
        const int running_index = runningIndex( name );
        if( running_index >= 0 )
        {
          *value = m_running_constants[running_index];
          return UMAMI_SUCCESS;
        }
        for( int i = 0; i < ModelValues::nexternal(); i++ )
          if( name == ModelValues::externalName( i ) )
          {
            *value = m_external[i];
            return UMAMI_SUCCESS;
          }
        return UMAMI_ERROR_UNKNOWN_PARAMETER;
      }

      // before the first call: null keeps a path
      UmamiStatus setPaths( const char* params, const char* filters, const char* rescue )
      {
        if( m_virtual ) return UMAMI_ERROR;
        if( params ) m_params_path = params;
        if( filters ) m_filters = filters;
        if( rescue ) m_rescue_path = rescue;
        return UMAMI_SUCCESS;
      }

      // NinjaRS's compensated retry in the last event (Virtual::ninjarsRetry)
      Virtual::NinjaRSRetry ninjarsRetry() const { return m_virtual ? m_virtual->ninjarsRetry() : Virtual::NinjaRSRetry{ 0, 0, 0, 0, -1, -1 }; }
      const std::string& error() const { return m_error; }
      void setError( const std::string& e ) { m_error = e; }

      UmamiStatus evaluate( const std::size_t count, const std::size_t stride, const std::size_t offset, const std::size_t input_count,
                            const UmamiInputKey* input_keys, const void* const* inputs, const std::size_t output_count,
                            const UmamiOutputKey* output_keys, void* const* outputs )
      {
        const double *momenta_in = nullptr, *scale_in = nullptr, *g_strong_in = nullptr, *alpha_s_in = nullptr, *g_ew_in = nullptr,
                     *g_extra_in = nullptr, *extra_scale_in = nullptr;
        const unsigned int* flavor_in = nullptr;
        const int* helicity_in = nullptr;
        for( std::size_t i = 0; i < input_count; i++ )
          switch( input_keys[i] )
          {
            case UMAMI_IN_MOMENTA: momenta_in = static_cast<const double*>( inputs[i] ); break;
            case UMAMI_IN_SCALE: scale_in = static_cast<const double*>( inputs[i] ); break;
            case UMAMI_IN_G_STRONG: g_strong_in = static_cast<const double*>( inputs[i] ); break;
            case UMAMI_IN_ALPHA_S: alpha_s_in = static_cast<const double*>( inputs[i] ); break;
            case UMAMI_IN_G_EW: g_ew_in = static_cast<const double*>( inputs[i] ); break;
            case UMAMI_IN_G_STRONG_EXTRA_SCALE: g_extra_in = static_cast<const double*>( inputs[i] ); break;
            case UMAMI_IN_EXTRA_SCALE: extra_scale_in = static_cast<const double*>( inputs[i] ); break;
            case UMAMI_IN_FLAVOR_INDEX: flavor_in = static_cast<const unsigned int*>( inputs[i] ); break;
            case UMAMI_IN_HELICITY_INDEX: helicity_in = static_cast<const int*>( inputs[i] ); break;
            default: return UMAMI_ERROR_UNSUPPORTED_INPUT;
          }
        if( !momenta_in ) return UMAMI_ERROR_MISSING_INPUT;
        if( g_strong_in && alpha_s_in ) return UMAMI_ERROR;
        // a card without the strong coupling or the scale (an NLO output's): the events give them
        if( ( isNaN( m_card_mur ) && !scale_in ) || ( isNaN( m_card_as ) && !g_strong_in && !alpha_s_in ) )
        {
          m_error = "MadMatrix virtual: the card has no strong coupling or scale, and the call does not give them";
          return UMAMI_ERROR_MISSING_INPUT;
        }
        if( ModelValues::readsExtraScale() && !extra_scale_in )
        {
          m_error = "MadMatrix virtual: the couplings read the extra scale of running.py, and the call does not give it";
          return UMAMI_ERROR_MISSING_INPUT;
        }
        double *loop_out = nullptr, *accuracy_out = nullptr, *born_out = nullptr;
        int* code_out = nullptr;
        for( std::size_t i = 0; i < output_count; i++ )
          switch( output_keys[i] )
          {
            case UMAMI_OUT_LOOP: loop_out = static_cast<double*>( outputs[i] ); break;
            case UMAMI_OUT_LOOP_ACCURACY: accuracy_out = static_cast<double*>( outputs[i] ); break;
            case UMAMI_OUT_LOOP_RETURN_CODE: code_out = static_cast<int*>( outputs[i] ); break;
            case UMAMI_OUT_MATRIX_ELEMENT: born_out = static_cast<double*>( outputs[i] ); break;
            default: return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
          }
        // UMAMI_IN_G_EW scales each squared order of the loop by its QED power; the Born's sum mixes
        // the Born's squared orders, whose powers this library does not have
        if( g_ew_in && born_out ) return UMAMI_ERROR_UNSUPPORTED_INPUT;
        const double ew_reference = g_ew_in ? m_model->ewReference() : 1.;
        if( g_ew_in && !( ew_reference > 0 ) ) return UMAMI_ERROR_UNSUPPORTED_INPUT;
        int qed = -1;
        for( int o = 0; o < Kernel::nsplitorders; o++ )
          if( std::string( Kernel::split_order_names[o] ) == "QED" ) qed = o;
        for( std::size_t e = 0; e < count; e++ )
        {
          if( flavor_in && flavor_in[offset + e] >= unsigned( Kernel::nflavors ) )
          {
            m_error = "MadMatrix virtual: flavour index " + std::to_string( flavor_in[offset + e] ) + " of event " +
                      std::to_string( offset + e ) + ", the library has " + std::to_string( Kernel::nflavors );
            return UMAMI_ERROR;
          }
          if( helicity_in && helicity_in[offset + e] >= Kernel::ncomb )
          {
            m_error = "MadMatrix virtual: helicity index " + std::to_string( helicity_in[offset + e] ) + " of event " +
                      std::to_string( offset + e ) + ", the library has " + std::to_string( Kernel::ncomb );
            return UMAMI_ERROR;
          }
        }
        if( !m_virtual ) setUp();
        for( std::size_t first = 0; first < count; first += nl )
        {
          const int lanes = int( std::min<std::size_t>( nl, count - first ) );
          page( momenta_in, scale_in, g_strong_in, alpha_s_in, g_extra_in, extra_scale_in, flavor_in, helicity_in, stride, offset + first,
                lanes, born_out != nullptr );
          for( int l = 0; l < lanes; l++ )
          {
            const std::size_t e = offset + first + l;
            const Answer& a = m_answers[l];
            for( int s = 0; s < nsqso; s++ )
            {
              double factor = 1;
              if( g_ew_in && qed >= 0 ) factor = std::pow( g_ew_in[e] / ew_reference, Kernel::sqso_powers[s][qed] );
              if( loop_out )
                for( int k = 0; k < 3; k++ ) loop_out[( s + nsqso * k ) * stride + e] = a.at( k + 1, s + 1 ) * factor;
            }
            if( accuracy_out )
              for( int s = 0; s <= nsqso; s++ ) accuracy_out[s * stride + e] = a.prec[s];
            if( code_out ) code_out[e] = a.ret_code;
            if( born_out ) born_out[e] = a.at( 0, 0 );
          }
        }
        return UMAMI_SUCCESS;
      }

      // the masses of the external legs of the instance last made or modified, for
      // UMAMI_META_MASSES, which takes no handle (as in the tree libraries): negative without one.
      // Atomic: the threads of a run may make their instances at the same time
      static std::array<std::atomic<double>, Kernel::nexternal>& externalMasses()
      {
        static std::array<std::atomic<double>, Kernel::nexternal> masses;
        static const bool unset = [] { for( auto& mass: masses ) mass = -1.; return true; }();
        (void)unset;
        return masses;
      }

    private:
      // where a Stopwatch adds its seconds: nowhere without umami:loop_timers
      double* clock( double& seconds ) { return m_timed ? &seconds : nullptr; }

      // the kernel on a page, for the helicity multipliers mult; loops: with the loops, or the Born alone
      void runKernel( const int* rows, const int* mult, const bool loops = true )
      {
        const Stopwatch time( clock( m_time_kernel ) );
        m_page.run( m_momenta.data(), rows, m_ccoup.data(), m_fparameters.data(), mult, loops );
      }

      // the couplings and parameters of the card's values, and the parameters of every event
      void model()
      {
        m_model.reset( new ModelValues( m_external.data() ) );
        m_parameters.assign( Kernel::nparameters + 1, 0. );
        m_dd_parameters.assign( 2 * Kernel::nparameters + 2, 0. );
        std::vector<std::complex<double>> c( Kernel::ncouplings + 1 );
        std::vector<double> cq( 4 * Kernel::ncouplings + 4 );
        // the masses and widths do not depend on the strong coupling or the scale (parametersPerEvent)
        const double as = isNaN( m_card_as ) ? 0.118 : m_card_as, mur = isNaN( m_card_mur ) ? 91.188 : m_card_mur;
        const double g = std::sqrt( 4 * M_PI * as );
        // nor on the extra scale: any finite one
        m_model->event( g, as, mur, mur, c.data(), m_parameters.data() );
        m_model->eventQuad( g, as, mur, mur, cq.data(), m_dd_parameters.data() );
        m_fparameters.assign( m_parameters.begin(), m_parameters.end() );
        auto& masses = externalMasses();
        for( int i = 0; i < Kernel::nexternal; i++ )
          masses[i] = Kernel::external_masses[i] < 0 ? 0. : m_parameters[Kernel::external_masses[i]];
        m_last_known = false;
      }

      // the index of umami:running_flavours (0) or umami:running_g0:<block> (1 + k) in
      // m_running_constants, -1 for another name or a process without running
      static int runningIndex( const std::string& name )
      {
        if( ModelValues::nrunning() == 0 ) return -1;
        if( name == "umami:running_flavours" ) return 0;
        for( int k = 0; k < ModelValues::nrunningScales(); k++ )
          if( name == std::string( "umami:running_g0:" ) + ModelValues::runningScaleBlock( k ) ) return 1 + k;
        return -1;
      }

      // the parameters that running.py evolves at the extra scale of an event where the strong
      // coupling is gx: m_last_running, null (their card values) for gx not positive or a process
      // without them
      const double* running( const double gx )
      {
        if( ModelValues::nrunning() == 0 || !( gx > 0 ) ) return nullptr;
        for( const double constant: m_running_constants )
          if( isNaN( constant ) )
            throw std::runtime_error( "MadMatrix virtual: an event at the extra scale of running.py, before umami:running_flavours and "
                                      "umami:running_g0 of every block are set" );
        m_last_running.resize( ModelValues::nrunning() );
        if( !m_model->evolve( m_running_constants.data(), gx, m_last_running.data() ) )
          throw std::runtime_error( "MadMatrix virtual: the parameters that running.py evolves overflow at the extra scale g' = " +
                                    std::to_string( gx ) );
        return m_last_running.data();
      }

      void setUp()
      {
        Params params = Params::read( m_params_path );
        if( m_forbid_double_check && *m_forbid_double_check ) params.double_check_helicity_filter = false;
        if( m_collier_uv ) params.collier_compute_uv_poles = *m_collier_uv;
        if( m_collier_ir ) params.collier_compute_ir_poles = *m_collier_ir;
        m_params = params;
        m_virtual.reset( new Virtual( describe<Kernel>(), params, false, m_filters ) );
        m_virtual->timeLibraries( clock( m_time_reduction ) );
      }

      // the couplings of an event, the last ones again when its strong couplings and scales are the
      // last's; m_last_evolved: whether they read the parameters that running.py evolves at the
      // extra scale, m_last_running; mux: the extra scale itself (0 where the couplings do not read it)
      const std::complex<double>* couplings( const double g, const double as, const double mu_r, const double gx, const double mux )
      {
        if( !( m_last_known && g == m_last_g && as == m_last_as && mu_r == m_last_mur && gx == m_last_gx && mux == m_last_mux ) )
        {
          m_couplings.resize( Kernel::ncouplings + 1 );
          std::vector<double> p( Kernel::nparameters + 1 );
          const double* evolved = running( gx );
          m_model->event( g, as, mu_r, mux, m_couplings.data(), p.data(), evolved );
          m_last_evolved = evolved != nullptr;
          m_last_g = g;
          m_last_as = as;
          m_last_mur = mu_r;
          m_last_gx = gx;
          m_last_mux = mux;
          m_last_known = true;
        }
        return m_couplings.data();
      }

      // the rescue's couplings of an event in double-double, then its double ones as the rescue's
      // flavour table reads them (LoopRescue.h, dd_couplings); evolved: the parameters that
      // running.py evolves, as the double couplings c read them (null: their card values)
      void quadCouplings( const double g, const double as, const double mu_r, const double mux, const double* evolved,
                          const std::complex<double>* c, std::vector<double>& out ) const
      {
        out.assign( 8 * Kernel::ncouplings + 4, 0. );
        std::vector<double> p( 2 * Kernel::nparameters + 2 );
        m_model->eventQuad( g, as, mu_r, mux, out.data(), p.data(), evolved );
        for( int n = 0; n < Kernel::ncouplings; n++ )
        {
          out[4 * ( Kernel::ncouplings + n )] = c[n].real();
          out[4 * ( Kernel::ncouplings + n ) + 2] = c[n].imag();
        }
      }

      void loadRescue()
      {
        void* lib = dlopen( m_rescue_path.c_str(), RTLD_NOW | RTLD_LOCAL );
        if( !lib ) throw std::runtime_error( "MadMatrix virtual: the rescue library " + m_rescue_path + ": " + dlerror() );
        auto rescue_new = reinterpret_cast<madmatrix_loop_rescue_new_t>( dlsym( lib, "madmatrix_loop_rescue_new" ) );
        m_rescue_run = reinterpret_cast<madmatrix_loop_rescue_run_t>( dlsym( lib, "madmatrix_loop_rescue_run" ) );
        m_rescue_delete = reinterpret_cast<madmatrix_loop_rescue_delete_t>( dlsym( lib, "madmatrix_loop_rescue_delete" ) );
        char error[512] = "";
        m_rescue = rescue_new ? rescue_new( m_params_path.c_str(), error, sizeof( error ) ) : nullptr;
        if( !m_rescue || !m_rescue_run || !m_rescue_delete )
          throw std::runtime_error( "MadMatrix virtual: the rescue library " + m_rescue_path + ": " + ( rescue_new ? error : "no entry points" ) );
      }

      // one page of lanes events from event first: m_answers
      void page( const double* momenta_in, const double* scale_in, const double* g_strong_in, const double* alpha_s_in,
                 const double* g_extra_in, const double* extra_scale_in, const unsigned int* flavor_in, const int* helicity_in,
                 const std::size_t stride, const std::size_t first, const int lanes, const bool born_wanted )
      {
        constexpr int nexternal = Kernel::nexternal, ncomb = Kernel::ncomb;
        Virtual& virt = *m_virtual;
        m_answers.assign( nl, Answer() );
        std::vector<Event> events( nl );
        std::array<int, nl> rows{}, hels{};
        std::array<double, nl> gs{}, ass{}, murs{}, gxs{}, muxs{};
        m_p_user.assign( nl * nexternal * 4, 0. );
        m_p.assign( nl * nexternal * 4, 0. );
        std::vector<int> mult( ncomb * nl, 0 ), lane_mult( ncomb );
        bool planned = true;
        for( int l = 0; l < nl; l++ )
        {
          const std::size_t e = first + std::min( l, lanes - 1 ); // a short page repeats its last event
          rows[l] = flavor_in ? int( flavor_in[e] ) : 0;
          hels[l] = helicity_in && helicity_in[e] >= 0 ? helicity_in[e] + 1 : -1;
          murs[l] = scale_in ? scale_in[e] : m_card_mur;
          // G and alpha_s as MadFKS gives them to MadLoop: the one the caller has, the other from it
          ass[l] = alpha_s_in ? alpha_s_in[e] : g_strong_in ? g_strong_in[e] * g_strong_in[e] / ( 4 * M_PI ) : m_card_as;
          gs[l] = alpha_s_in ? std::sqrt( 4 * M_PI * alpha_s_in[e] ) : g_strong_in ? g_strong_in[e] : m_card_g;
          // the extra scale only matters to the parameters that running.py evolves, and not without
          // a positive g' (their card values): 0 for all those events, which share their couplings
          gxs[l] = ModelValues::nrunning() > 0 && g_extra_in && g_extra_in[e] > 0 ? g_extra_in[e] : 0.;
          // the extra scale itself, only where the couplings read it (evaluate requires it there)
          muxs[l] = ModelValues::readsExtraScale() ? extra_scale_in[e] : 0.;
          for( int i = 0; i < nexternal; i++ )
            for( int k = 0; k < 4; k++ ) m_p_user[( l * nexternal + i ) * 4 + k] = momenta_in[stride * ( nexternal * k + i ) + e];
          std::memcpy( &m_p[l * nexternal * 4], &m_p_user[l * nexternal * 4], sizeof( double ) * nexternal * 4 );
          if( l < lanes )
          {
            // MadLoop improves the momenta of the call before any amplitude: the C++ before the kernel
            virt.improve( reinterpret_cast<double( * )[4]>( &m_p[l * nexternal * 4] ), m_parameters.data() );
            planned = virt.plan( rows[l], hels[l], lane_mult.data() ) && planned;
            for( int h = 0; h < ncomb; h++ ) mult[h * nl + l] = lane_mult[h];
          }
        }
        m_momenta.resize( nexternal * 4 * nl );
        for( int l = 0; l < nl; l++ )
          for( int i = 0; i < nexternal; i++ )
            for( int k = 0; k < 4; k++ ) m_momenta[( i * 4 + k ) * nl + l] = m_p[( l * nexternal + i ) * 4 + k];
        // the couplings of each lane
        m_lane_couplings.assign( nl * ( Kernel::ncouplings + 1 ), std::complex<double>() );
        const int nrunning = ModelValues::nrunning();
        m_lane_running.assign( nl * ( nrunning + 1 ), 0. );
        std::array<bool, nl> evolved{};
        for( int l = 0; l < nl; l++ )
        {
          const std::complex<double>* c = couplings( gs[l], ass[l], murs[l], gxs[l], muxs[l] );
          std::copy( c, c + Kernel::ncouplings, &m_lane_couplings[l * ( Kernel::ncouplings + 1 )] );
          evolved[l] = m_last_evolved;
          if( m_last_evolved ) std::copy( m_last_running.begin(), m_last_running.end(), &m_lane_running[l * ( nrunning + 1 )] );
        }
        m_ccoup.assign( Kernel::ncouplings + 1, cxtype_sv{} );
        for( int n = 0; n < Kernel::ncouplings; n++ )
        {
          fptype_sv re{}, im{};
          for( int l = 0; l < nl; l++ )
          {
            setLane( re, l, fptype( m_lane_couplings[l * ( Kernel::ncouplings + 1 ) + n].real() ) );
            setLane( im, l, fptype( m_lane_couplings[l * ( Kernel::ncouplings + 1 ) + n].imag() ) );
          }
          m_ccoup[n] = cxmake( re, im );
        }
        m_lcs.resize( nl, std::vector<std::complex<double>>( Page::ncoefficients ) ); // KernelPage::lane leaves the unused ones zero
        m_cts.assign( nl, std::vector<double>( Page::ncounterterms ) );
        m_pws.assign( nl, std::vector<double>( 4 * Kernel::nwavefuncs ) );
        m_borns.assign( nl, std::vector<double>( ncols ) );
        // the Born, where the set-up of the filters or the caller needs it: a page without loops, with
        // the event's helicity configuration or all of them (MadLoop's ANS(0, :), born_matrix.f)
        const bool born = born_wanted || !planned;
        if( born )
        {
          std::vector<int> bmult( ncomb * nl, 0 );
          for( int l = 0; l < nl; l++ )
            for( int h = 0; h < ncomb; h++ ) bmult[h * nl + l] = ( hels[l] == -1 || hels[l] == h + 1 ) ? 1 : 0;
          runKernel( rows.data(), bmult.data(), false );
          for( int l = 0; l < lanes; l++ ) m_page.laneBorn( l, rows[l], hels[l], m_borns[l].data() );
        }
        for( int l = 0; l < lanes; l++ )
        {
          Event& ev = events[l];
          ev.row = rows[l];
          ev.hel = hels[l];
          ev.mu_r = murs[l];
          ev.prec_asked = m_prec_asked;
          ev.born = born ? m_borns[l].data() : nullptr;
          ev.parameters = m_parameters.data();
          ev.coefficients = m_lcs[l].data();
          ev.counterterms = m_cts[l].data();
          ev.momenta = m_pws[l].data();
          ev.p = &m_p[l * nexternal * 4];
          ev.p_user = &m_p_user[l * nexternal * 4];
        }
        std::vector<std::vector<double>> dd_couplings( nl );
        auto rescueEvent = [&]( const int l, const Event& ev, Answer& a ) {
          quadCouplings( gs[l], ass[l], murs[l], muxs[l], evolved[l] ? &m_lane_running[l * ( nrunning + 1 )] : nullptr,
                         &m_lane_couplings[l * ( Kernel::ncouplings + 1 )], dd_couplings[l] );
          madmatrix_loop_rescue_event r{};
          r.row = ev.row;
          r.hel = ev.hel;
          r.mu_r = ev.mu_r;
          r.prec_asked = ev.prec_asked;
          r.mult = a.mult.data();
          r.goodamp = a.goodamp;
          r.p_user = ev.p_user;
          r.p = ev.p;
          r.momenta = ev.momenta;
          r.born = ev.born;
          r.parameters = ev.parameters;
          r.coefficients = reinterpret_cast<const double*>( ev.coefficients );
          r.counterterms = ev.counterterms;
          r.evaluations = a.evaluations.data();
          r.dd_parameters = m_dd_parameters.data();
          r.dd_ncouplings = 2 * Kernel::ncouplings;
          r.dd_couplings = dd_couplings[l].data();
          r.ans = a.ans.data();
          r.prec = a.prec.data();
          r.ret_code = &a.ret_code;
          return r;
        };
        auto rescueRun = [&]( std::vector<madmatrix_loop_rescue_event>& flagged ) {
          if( !m_rescue ) loadRescue();
          const Stopwatch time( clock( m_time_rescue ) );
          char error[512] = "";
          if( m_rescue_run( m_rescue, int( flagged.size() ), flagged.data(), error, sizeof( error ) ) != 0 )
            throw std::runtime_error( std::string( "MadMatrix virtual: the rescue: " ) + error );
        };
        if( planned )
        {
          runKernel( rows.data(), mult.data() );
          std::vector<madmatrix_loop_rescue_event> flagged;
          for( int l = 0; l < lanes; l++ ) m_page.lane( l, m_lcs[l].data(), m_cts[l].data(), m_pws[l].data() );
          // the events of the page together, whose reductions NinjaRS takes in batches (the same bits
          // as one event after the other)
          bool done[nl];
          virt.evaluate( events.data(), lanes, m_answers.data(), done );
          for( int l = 0; l < lanes; l++ )
            if( !done[l] ) flagged.push_back( rescueEvent( l, events[l], m_answers[l] ) );
          if( !flagged.empty() ) rescueRun( flagged );
          virt.remember( m_answers[lanes - 1] );
        }
        else
          for( int l = 0; l < lanes; l++ )
          {
            const Virtual::KernelRun kernel = [&]( const int* m, Event& ) {
              std::vector<int> one( ncomb * nl, 0 );
              for( int h = 0; h < ncomb; h++ ) one[h * nl + l] = m[h];
              runKernel( rows.data(), one.data() );
              m_page.lane( l, m_lcs[l].data(), m_cts[l].data(), m_pws[l].data() );
            };
            const Virtual::RescueRun rescue = [&]( const Event& ev, const double*, Answer& a ) {
              std::vector<madmatrix_loop_rescue_event> one( 1, rescueEvent( l, ev, a ) );
              rescueRun( one );
            };
            virt.call( events[l], kernel, rescue, m_answers[l] );
          }
      }

      std::string m_params_path, m_filters, m_rescue_path, m_error;
      std::vector<double> m_external;
      double m_card_g = 0, m_card_as = 0, m_card_mur = 0;
      std::unique_ptr<ModelValues> m_model;
      std::vector<double> m_parameters, m_dd_parameters;
      std::vector<fptype> m_fparameters;
      bool m_last_known = false; // whether m_couplings holds the couplings of the values below
      double m_last_g = 0, m_last_as = 0, m_last_mur = 0, m_last_gx = 0, m_last_mux = 0;
      std::vector<std::complex<double>> m_couplings, m_lane_couplings;
      // the constants of the running (runningIndex: nf, then g0 of each scale block), NaN until set;
      // the parameters that running.py evolves of the last couplings and of the lanes of a page
      std::vector<double> m_running_constants = std::vector<double>( 1 + ModelValues::nrunningScales(), std::nan( "" ) );
      std::vector<double> m_last_running, m_lane_running;
      bool m_last_evolved = false;
      double m_prec_asked = -1;
      bool m_timed = false; // umami:loop_timers, and the seconds since it was set
      double m_time_kernel = 0, m_time_reduction = 0, m_time_rescue = 0;
      std::optional<bool> m_forbid_double_check, m_collier_uv, m_collier_ir;
      Params m_params;
      std::unique_ptr<Virtual> m_virtual;
      Page m_page;
      std::vector<Answer> m_answers;
      std::vector<double> m_p_user, m_p;
      std::vector<fptype_momenta> m_momenta;
      std::vector<cxtype_sv> m_ccoup;
      std::vector<std::vector<std::complex<double>>> m_lcs;
      std::vector<std::vector<double>> m_cts, m_pws, m_borns;
      void* m_rescue = nullptr;
      madmatrix_loop_rescue_run_t m_rescue_run = nullptr;
      madmatrix_loop_rescue_delete_t m_rescue_delete = nullptr;
    };

    // the directory of the library that holds this function (the program's for a static link)
    inline std::string umamiLoopLibraryDirectory()
    {
      Dl_info info;
      if( dladdr( reinterpret_cast<const void*>( &umamiLoopLibraryDirectory ), &info ) && info.dli_fname )
      {
        const std::string path = info.dli_fname;
        const std::size_t slash = path.find_last_of( '/' );
        return slash == std::string::npos ? std::string( "." ) : path.substr( 0, slash );
      }
      return ".";
    }

    // the metadata of the process
    template<class Kernel>
    UmamiStatus umamiLoopMeta( const UmamiMetaKey key, void* result, const char* fingerprint )
    {
      switch( key )
      {
        case UMAMI_META_DEVICE: *static_cast<UmamiDevice*>( result ) = UMAMI_DEVICE_CPU; break;
        case UMAMI_META_PARTICLE_COUNT: *static_cast<int*>( result ) = Kernel::nexternal; break;
        case UMAMI_META_HELICITY_COUNT: *static_cast<int*>( result ) = Kernel::ncomb; break;
        case UMAMI_META_HELICITIES:
          for( int h = 0; h < Kernel::ncomb; h++ )
            for( int i = 0; i < Kernel::nexternal; i++ ) static_cast<int*>( result )[h * Kernel::nexternal + i] = Kernel::helicities[h][i];
          break;
        case UMAMI_META_MASSES:
        {
          const auto& masses = UmamiLoop<Kernel>::externalMasses();
          if( masses[0] < 0 ) return UMAMI_ERROR_UNINITIALIZED_META;
          for( int i = 0; i < Kernel::nexternal; i++ ) static_cast<double*>( result )[i] = masses[i];
          break;
        }
        case UMAMI_META_ABI_MAJOR_VERSION: *static_cast<int*>( result ) = UMAMI_MAJOR_VERSION; break;
        case UMAMI_META_ABI_MINOR_VERSION: *static_cast<int*>( result ) = UMAMI_MINOR_VERSION; break;
        case UMAMI_META_PROCESS_FINGERPRINT: *static_cast<const char**>( result ) = fingerprint; break;
        case UMAMI_META_SQUARED_ORDER_COUNT: *static_cast<int*>( result ) = Kernel::nsqso; break;
        case UMAMI_META_SQUARED_ORDER_POWERS:
          for( int c = 0; c < Kernel::nsplitorders; c++ )
            for( int s = 0; s < Kernel::nsqso; s++ ) static_cast<int*>( result )[s + Kernel::nsqso * c] = Kernel::sqso_powers[s][c];
          break;
        case UMAMI_META_COUPLING_NAMES:
        {
          static const std::string names = [] {
            std::string n;
            for( int c = 0; c < Kernel::nsplitorders; c++ ) n += ( c ? "," : "" ) + std::string( Kernel::split_order_names[c] );
            return n;
          }();
          *static_cast<const char**>( result ) = names.c_str();
          break;
        }
        case UMAMI_META_SQUARED_ORDER_SELECTED:
          for( int s = 0; s < Kernel::nsqso; s++ ) static_cast<bool*>( result )[s] = Kernel::chosen_sqso[s];
          break;
        case UMAMI_META_LOOP_SCHEME: *static_cast<const char**>( result ) = "CDR"; break;
        default: return UMAMI_ERROR_UNSUPPORTED_META;
      }
      return UMAMI_SUCCESS;
    }

    template<class Kernel>
    UmamiStatus umamiLoopCall( void* handle, const std::function<UmamiStatus( UmamiLoop<Kernel>& )>& f )
    {
      if( !handle ) return UMAMI_ERROR;
      UmamiLoop<Kernel>& loop = *static_cast<UmamiLoop<Kernel>*>( handle );
      std::lock_guard<std::mutex> lock( umamiLoopMutex() );
      try
      {
        return f( loop );
      }
      catch( const std::exception& e )
      {
        loop.setError( e.what() );
        std::fprintf( stderr, "%s\n", e.what() );
        return UMAMI_ERROR;
      }
    }
  }
}

// The UMAMI functions of a library of the virtual of KERNEL: its filter files are
// MadLoop5_resources/<FILTER_PREFIX>..., its rescue library RESCUE beside it, and FINGERPRINT its
// process fingerprint. Besides UMAMI: madmatrix_loop_set_paths (MadLoopParams.dat, the start of the
// path of the filter files and the rescue library elsewhere, before the first call; null keeps one), madmatrix_loop_ninjars_retry (the NinjaRS retries of
// the last event: count, pass, fail, hard skip; the accuracies before and after) and
// madmatrix_loop_error (the message of the last error)
#define MADMATRIX_LOOP_UMAMI_ENTRY_POINTS( KERNEL, FILTER_PREFIX, RESCUE, FINGERPRINT )                                                      \
  extern "C"                                                                                                                                 \
  {                                                                                                                                          \
    UmamiStatus umami_get_meta( UmamiMetaKey meta_key, void* result )                                                                       \
    {                                                                                                                                        \
      return madmatrix::loop::umamiLoopMeta<KERNEL>( meta_key, result, FINGERPRINT );                                                       \
    }                                                                                                                                        \
    UmamiStatus umami_supported_inputs( bool const** supported, int* count )                                                                \
    {                                                                                                                                        \
      static const auto data = [] {                                                                                                          \
        std::array<bool, UMAMI_INPUT_KEY_COUNT> keys{};                                                                                      \
        for( auto key: { UMAMI_IN_MOMENTA, UMAMI_IN_ALPHA_S, UMAMI_IN_FLAVOR_INDEX, UMAMI_IN_HELICITY_INDEX, UMAMI_IN_SCALE, UMAMI_IN_G_STRONG, \
                         UMAMI_IN_G_EW, UMAMI_IN_G_STRONG_EXTRA_SCALE, UMAMI_IN_EXTRA_SCALE } )                                              \
          keys[key] = true;                                                                                                                  \
        return keys;                                                                                                                         \
      }();                                                                                                                                   \
      *supported = data.data();                                                                                                              \
      *count = UMAMI_INPUT_KEY_COUNT;                                                                                                        \
      return UMAMI_SUCCESS;                                                                                                                  \
    }                                                                                                                                        \
    UmamiStatus umami_required_inputs( bool const** required, int* count )                                                                  \
    {                                                                                                                                        \
      static const bool data[UMAMI_INPUT_KEY_COUNT] = { true };                                                                              \
      *required = data;                                                                                                                      \
      *count = UMAMI_INPUT_KEY_COUNT;                                                                                                        \
      return UMAMI_SUCCESS;                                                                                                                  \
    }                                                                                                                                        \
    UmamiStatus umami_supported_outputs( bool const** supported, int* count )                                                               \
    {                                                                                                                                        \
      static const auto data = [] {                                                                                                          \
        std::array<bool, UMAMI_OUTPUT_KEY_COUNT> keys{};                                                                                     \
        for( auto key: { UMAMI_OUT_MATRIX_ELEMENT, UMAMI_OUT_LOOP, UMAMI_OUT_LOOP_ACCURACY, UMAMI_OUT_LOOP_RETURN_CODE } ) keys[key] = true; \
        return keys;                                                                                                                         \
      }();                                                                                                                                   \
      *supported = data.data();                                                                                                              \
      *count = UMAMI_OUTPUT_KEY_COUNT;                                                                                                       \
      return UMAMI_SUCCESS;                                                                                                                  \
    }                                                                                                                                        \
    UmamiStatus umami_initialize( UmamiHandle* handle, char const* param_card_path )                                                        \
    {                                                                                                                                        \
      try                                                                                                                                    \
      {                                                                                                                                      \
        const std::string dir = madmatrix::loop::umamiLoopLibraryDirectory();                                                                \
        *handle = new madmatrix::loop::UmamiLoop<KERNEL>( param_card_path, dir + "/MadLoop5_resources/MadLoopParams.dat",                  \
                                                          dir + "/MadLoop5_resources/" + FILTER_PREFIX, dir + "/" + RESCUE );                \
        return UMAMI_SUCCESS;                                                                                                                \
      }                                                                                                                                      \
      catch( const std::exception& e )                                                                                                       \
      {                                                                                                                                      \
        std::fprintf( stderr, "%s\n", e.what() );                                                                                            \
        return UMAMI_ERROR;                                                                                                                  \
      }                                                                                                                                      \
    }                                                                                                                                        \
    UmamiStatus umami_set_parameter( UmamiHandle handle, char const* name, double parameter_real, double )                                  \
    {                                                                                                                                        \
      return madmatrix::loop::umamiLoopCall<KERNEL>( handle, [&]( auto& loop ) { return loop.set( name, parameter_real ); } );             \
    }                                                                                                                                        \
    UmamiStatus umami_get_parameter( UmamiHandle handle, char const* name, double* parameter_real, double* parameter_imag )                 \
    {                                                                                                                                        \
      if( parameter_imag ) *parameter_imag = 0;                                                                                              \
      return madmatrix::loop::umamiLoopCall<KERNEL>( handle, [&]( auto& loop ) { return loop.get( name, parameter_real ); } );             \
    }                                                                                                                                        \
    UmamiStatus umami_matrix_element( UmamiHandle handle, size_t count, size_t stride, size_t offset, size_t input_count,                   \
                                      UmamiInputKey const* input_keys, void const* const* inputs, size_t output_count,                     \
                                      UmamiOutputKey const* output_keys, void* const* outputs )                                            \
    {                                                                                                                                        \
      return madmatrix::loop::umamiLoopCall<KERNEL>( handle, [&]( auto& loop ) {                                                           \
        return loop.evaluate( count, stride, offset, input_count, input_keys, inputs, output_count, output_keys, outputs );                 \
      } );                                                                                                                                   \
    }                                                                                                                                        \
    UmamiStatus umami_free( UmamiHandle handle )                                                                                            \
    {                                                                                                                                        \
      std::lock_guard<std::mutex> lock( madmatrix::loop::umamiLoopMutex() );                                                                 \
      delete static_cast<madmatrix::loop::UmamiLoop<KERNEL>*>( handle );                                                                     \
      return UMAMI_SUCCESS;                                                                                                                  \
    }                                                                                                                                        \
    __attribute__( ( visibility( "default" ) ) ) UmamiStatus madmatrix_loop_set_paths( UmamiHandle handle, const char* params,             \
                                                                                       const char* filters, const char* rescue )            \
    {                                                                                                                                        \
      return madmatrix::loop::umamiLoopCall<KERNEL>( handle, [&]( auto& loop ) { return loop.setPaths( params, filters, rescue ); } );     \
    }                                                                                                                                        \
    __attribute__( ( visibility( "default" ) ) ) UmamiStatus madmatrix_loop_ninjars_retry( UmamiHandle handle, int* counts, double* acc )  \
    {                                                                                                                                        \
      return madmatrix::loop::umamiLoopCall<KERNEL>( handle, [&]( auto& loop ) {                                                           \
        const auto r = loop.ninjarsRetry();                                                                                                  \
        counts[0] = r.count;                                                                                                                 \
        counts[1] = r.pass;                                                                                                                  \
        counts[2] = r.fail;                                                                                                                  \
        counts[3] = r.hard_skip;                                                                                                             \
        acc[0] = r.native_acc;                                                                                                               \
        acc[1] = r.comp_acc;                                                                                                                 \
        return UMAMI_SUCCESS;                                                                                                                \
      } );                                                                                                                                   \
    }                                                                                                                                        \
    __attribute__( ( visibility( "default" ) ) ) const char* madmatrix_loop_error( UmamiHandle handle )                                     \
    {                                                                                                                                        \
      return handle ? static_cast<madmatrix::loop::UmamiLoop<KERNEL>*>( handle )->error().c_str() : "";                                     \
    }                                                                                                                                        \
  }

#endif // MADMATRIX_LOOPUMAMI_H

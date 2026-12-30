#include "nlo_real_bridge.h"

#include "nlo_real_bridge_config.h"
#include "nlo_real_build_identity.h"
#include "umami.h"

#include <dlfcn.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
  typedef UmamiStatus ( *GetMeta )( UmamiMetaKey, void* );
  typedef UmamiStatus ( *Initialize )( UmamiHandle*, const char* );
  typedef UmamiStatus ( *Evaluate )( UmamiHandle, size_t, size_t, size_t,
                                    size_t, const UmamiInputKey*,
                                    const void* const*, size_t,
                                    const UmamiOutputKey*, void* const* );
  typedef UmamiStatus ( *Free )( UmamiHandle );
  typedef UmamiStatus ( *GetParameter )( UmamiHandle, const char*, double*,
                                        double* );
  typedef UmamiStatus ( *SetParameter )( UmamiHandle, const char*, double,
                                        double );

  struct RealLibrary
  {
    void* library = nullptr;
    UmamiHandle handle = nullptr;
    GetMeta get_meta = nullptr;
    Evaluate evaluate = nullptr;
    Free free_handle = nullptr;
    int squared_order_count = 0;
    int particle_count = 0;
    int flavour_count = 0;
    int diagram_count = 0;
    std::vector<int> qcd_power, qed_power;
    // The e that UMAMI_IN_G_EW is relative to (the model's, from the param
    // card) and whether any squared order has a power of e.
    double ew_reference = 0.;
    bool has_qed = false;
    // False once the library refused diagram weights with UMAMI_IN_G_EW
    // (several amplitude orders): they are then requested without it.
    bool ew_with_diagrams = true;
    // The param_card blocks of the parameters that running.py evolves and
    // the couplings use (MG7NLORealConfig::running_blocks), and whether
    // mg7_nlo_real_set_running gave the constants of their evolution.
    std::vector<std::string> running_blocks;
    SetParameter set_parameter = nullptr;
    bool running_ready = false;
    // Evaluated at the physical G (MG7NLORealConfig::physical_g): a running
    // real, or one that is not g**QCD times its value at unit G (heft's
    // G**2 Higgs couplings have order HIG).
    bool physical_g = false;
  };

  // FPTYPE=v builds send the events past the xi gate (the emitted parton takes almost all the partonic energy, the
  // FP32 amplitudes cancel) to the FP64 library of MG7_NLO_REAL_HARD_FPTYPE. Near-collinear pairs need no routing:
  // the libraries evaluate their currents in FP64 (NLORealPairFP64.h).
  struct Partition
  {
    std::vector<size_t> order, hard_events; // order: regular, then hard events
    std::vector<unsigned int> flavours;
    std::vector<double> inputs[5], outputs[2];
  };

  struct BridgeContext
  {
    mg7_trace_input_fn trace_input = nullptr;
    mg7_trace_output_fn trace_output = nullptr;
    std::vector<RealLibrary> reals, hard_reals;
    std::vector<unsigned int> flavours;
    std::vector<double> units;
    double xi_gate = 0.;
    Partition partition;
    std::string error;
  };

  thread_local std::string g_last_error;

  template<typename Function>
  Function resolve( void* library, const char* name )
  {
    dlerror();
    void* symbol = dlsym( library, name );
    const char* error = dlerror();
    if( error || !symbol )
      throw std::runtime_error( std::string( "cannot resolve " ) + name +
                                ": " + ( error ? error : "missing symbol" ) );
    return reinterpret_cast<Function>( symbol );
  }

  std::string library_path( const char* directory, const char* process,
                            const char* backend, const char* fptype )
  {
    std::string path = directory;
    if( !path.empty() && path.back() != '/' ) path += '/';
    return path + "libmadmatrix" + MG7_NLO_REAL_LIBTAG + "_" +
      MG7_NLO_LIBRARY_MODEL + "_" + process + "_" + backend + "_" +
      fptype + ".so";
  }

  std::string relative_to_bridge( const char* relative )
  {
    Dl_info info{};
    if( dladdr( reinterpret_cast<const void*>( &mg7_nlo_real_initialize ),
                &info ) == 0 || !info.dli_fname )
      throw std::runtime_error( "cannot resolve NLO real bridge location" );
    std::string path = info.dli_fname;
    const std::string::size_type slash = path.find_last_of( '/' );
    path = slash == std::string::npos ? "." : path.substr( 0, slash );
    return path + "/" + relative;
  }

  void close_context( BridgeContext* context )
  {
    if( !context ) return;
    for( auto* reals : { &context->reals, &context->hard_reals } )
      for( auto& real : *reals )
      {
        if( real.handle && real.free_handle ) real.free_handle( real.handle );
        real.handle = nullptr;
        if( real.library ) dlclose( real.library );
        real.library = nullptr;
      }
  }

  int fail( BridgeContext* context, const std::string& message )
  {
    if( context ) context->error = message;
    g_last_error = message;
    return 1;
  }

  std::vector<std::string> split_names( const char* names )
  {
    std::vector<std::string> result;
    std::istringstream stream( names );
    for( std::string name; std::getline( stream, name, ',' ); )
      result.push_back( name );
    return result;
  }

  void load_library( RealLibrary& real, const MG7NLORealConfig& config,
                     const std::string& path, const std::string& param_card )
  {
    real.library = dlopen( path.c_str(), RTLD_NOW | RTLD_LOCAL );
    if( !real.library )
      throw std::runtime_error( "cannot load " + path + ": " + dlerror() );
    real.get_meta = resolve<GetMeta>( real.library, "umami_get_meta" );
    Initialize initialize = resolve<Initialize>(
      real.library, "umami_initialize" );
    real.evaluate = resolve<Evaluate>( real.library,
                                       "umami_matrix_element" );
    real.free_handle = resolve<Free>( real.library, "umami_free" );
    const GetParameter get_parameter = resolve<GetParameter>(
      real.library, "umami_get_parameter" );

    int major = 0;
    int minor = 0;
    const char* fingerprint = nullptr;
    if( real.get_meta( UMAMI_META_ABI_MAJOR_VERSION, &major ) != UMAMI_SUCCESS ||
        real.get_meta( UMAMI_META_ABI_MINOR_VERSION, &minor ) != UMAMI_SUCCESS ||
        real.get_meta( UMAMI_META_PROCESS_FINGERPRINT, &fingerprint ) != UMAMI_SUCCESS ||
        real.get_meta( UMAMI_META_SQUARED_ORDER_COUNT,
                       &real.squared_order_count ) != UMAMI_SUCCESS ||
        real.get_meta( UMAMI_META_PARTICLE_COUNT,
                       &real.particle_count ) != UMAMI_SUCCESS )
      throw std::runtime_error( "incomplete UMAMI metadata in " + path );
    if( major != UMAMI_MAJOR_VERSION || minor < 5 )
      throw std::runtime_error( "incompatible UMAMI ABI in " + path );
    if( !fingerprint || std::string( fingerprint ) != config.fingerprint )
      throw std::runtime_error( "process fingerprint mismatch in " + path );
    if( real.squared_order_count != config.squared_order_count ||
        real.particle_count != MG7_NLO_PARTICLE_COUNT )
      throw std::runtime_error( "process dimension mismatch in " + path );
    const char* names = nullptr;
    if( real.get_meta( UMAMI_META_COUPLING_NAMES, &names ) != UMAMI_SUCCESS ||
        !names || std::string( names ) != MG7_NLO_COUPLINGS )
      throw std::runtime_error( "coupling order names mismatch in " + path );
    std::vector<int> powers( real.squared_order_count * MG7_NLO_COUPLING_COUNT );
    if( powers.empty() ||
        real.get_meta( UMAMI_META_SQUARED_ORDER_POWERS, powers.data() ) != UMAMI_SUCCESS )
      throw std::runtime_error( "missing squared-order powers in " + path );
    real.qcd_power.assign( real.squared_order_count, 0 );
    real.qed_power.assign( real.squared_order_count, 0 );
    std::istringstream columns( names );
    for( int column = 0; column < MG7_NLO_COUPLING_COUNT; ++column )
    {
      std::string name;
      std::getline( columns, name, ',' );
      auto first = powers.begin() + column * real.squared_order_count;
      if( name == "QCD" ) real.qcd_power.assign( first, first + real.squared_order_count );
      if( name == "QED" ) real.qed_power.assign( first, first + real.squared_order_count );
    }
    real.flavour_count = config.flavour_count;
    real.running_blocks = split_names( config.running_blocks );
    real.physical_g = config.physical_g != 0 || !real.running_blocks.empty();
    if( !real.running_blocks.empty() )
      real.set_parameter = resolve<SetParameter>( real.library,
                                                  "umami_set_parameter" );
    // Without it, a request for diagram weights stops the run.
    if( real.get_meta( UMAMI_META_DIAGRAM_COUNT, &real.diagram_count ) != UMAMI_SUCCESS ||
        real.diagram_count < 0 )
      real.diagram_count = 0;
    if( initialize( &real.handle, param_card.c_str() ) != UMAMI_SUCCESS ||
        !real.handle )
      throw std::runtime_error( "UMAMI initialization failed for " + path );
    for( int order = 0; order < real.squared_order_count; ++order )
      real.has_qed = real.has_qed || real.qed_power[order] != 0;
    if( get_parameter( real.handle, "umami:ew_reference",
                       &real.ew_reference, nullptr ) != UMAMI_SUCCESS )
      real.ew_reference = 0.;
  }

  // Past the xi gate: 2 p_a.P/P^2 of a massless final-state QCD parton, P = p_1 + p_2.
  // Not leptons: in q q~ > l+ l- g they sit at ~1 whenever the gluon is soft.
  bool hard( const BridgeContext& context, unsigned parton_legs, const double* momenta, size_t count, size_t event, int particles )
  {
    const auto at = [&]( int mu, int leg ) { return momenta[count * ( mu * particles + leg ) + event]; };
    double total[4];
    for( int mu = 0; mu < 4; ++mu ) total[mu] = at( mu, 0 ) + at( mu, 1 );
    const double shat = total[0] * total[0] - total[1] * total[1] - total[2] * total[2] - total[3] * total[3];
    for( int leg = 2; leg < particles; ++leg )
    {
      if( !( parton_legs >> leg & 1u ) ) continue;
      const double p[4] = { at( 0, leg ), at( 1, leg ), at( 2, leg ), at( 3, leg ) };
      // Massless: |p^2| below 1e-6 E^2 (a top at 14 TeV has m^2/E^2 > 1e-4).
      if( std::abs( p[0] * p[0] - p[1] * p[1] - p[2] * p[2] - p[3] * p[3] ) >= 1e-6 * p[0] * p[0] ) continue;
      if( 2. * ( p[0] * total[0] - p[1] * total[1] - p[2] * total[2] - p[3] * total[3] ) > context.xi_gate * shat ) return true;
    }
    return false;
  }

  // The library call of a batch. With FP64 companions (hard_reals) the hard events go to theirs, the rest to the
  // FPTYPE library: each group is a contiguous batch of its own.
  UmamiStatus evaluate_batch( BridgeContext& context, int real_me_id, size_t count,
                              size_t input_count, const UmamiInputKey* input_keys, const void* const* inputs,
                              size_t output_count, const UmamiOutputKey* output_keys, void* const* outputs )
  {
    const RealLibrary& real = context.reals[real_me_id - 1];
    Partition& part = context.partition;
    part.order.clear();
    part.hard_events.clear();
    if( !context.hard_reals.empty() )
      for( size_t event = 0; event < count; ++event )
        ( hard( context, MG7_NLO_REAL_CONFIGS[real_me_id - 1].parton_legs, static_cast<const double*>( inputs[0] ),
                count, event, real.particle_count ) ? part.hard_events : part.order ).push_back( event );
    if( part.hard_events.empty() )
      return real.evaluate( real.handle, count, count, 0, input_count, input_keys, inputs, output_count, output_keys, outputs );
    const size_t regular = part.order.size();
    part.order.insert( part.order.end(), part.hard_events.begin(), part.hard_events.end() );
    const size_t first[2] = { 0, regular };
    const size_t size[2] = { regular, count - regular };
    for( int group = 0; group < 2; ++group )
    {
      const size_t n = size[group];
      if( n == 0 ) continue;
      const size_t* events = part.order.data() + first[group];
      const RealLibrary& library = group == 0 ? real : context.hard_reals[real_me_id - 1];
      const void* group_inputs[5];
      for( size_t k = 0; k < input_count; ++k )
      {
        if( input_keys[k] == UMAMI_IN_FLAVOR_INDEX )
        {
          part.flavours.resize( n );
          for( size_t e = 0; e < n; ++e ) part.flavours[e] = static_cast<const unsigned int*>( inputs[k] )[events[e]];
          group_inputs[k] = part.flavours.data();
          continue;
        }
        const size_t components = input_keys[k] == UMAMI_IN_MOMENTA ? 4 * real.particle_count : 1;
        std::vector<double>& packed = part.inputs[k];
        packed.resize( components * n );
        for( size_t c = 0; c < components; ++c )
          for( size_t e = 0; e < n; ++e ) packed[n * c + e] = static_cast<const double*>( inputs[k] )[count * c + events[e]];
        group_inputs[k] = packed.data();
      }
      void* group_outputs[2];
      const auto components_of = [&]( size_t k ) -> size_t {
        return output_keys[k] == UMAMI_OUT_DIAGRAM_AMP2 ? real.diagram_count : real.squared_order_count;
      };
      for( size_t k = 0; k < output_count; ++k )
      {
        part.outputs[k].resize( components_of( k ) * n );
        group_outputs[k] = part.outputs[k].data();
      }
      const UmamiStatus status = library.evaluate( library.handle, n, n, 0, input_count, input_keys, group_inputs,
                                                   output_count, output_keys, group_outputs );
      if( status != UMAMI_SUCCESS ) return status;
      for( size_t k = 0; k < output_count; ++k )
        for( size_t c = 0; c < components_of( k ); ++c )
          for( size_t e = 0; e < n; ++e ) static_cast<double*>( outputs[k] )[count * c + events[e]] = part.outputs[k][n * c + e];
    }
    return UMAMI_SUCCESS;
  }
}

extern "C"
{
  int mg7_nlo_real_initialize( void** opaque, const char* param_card,
                               const char* library_dir, const char* backend )
  {
    if( !opaque || *opaque || !param_card || !library_dir || !backend )
      return fail( nullptr, "invalid NLO real initialization arguments" );
    BridgeContext* context = nullptr;
    try
    {
      context = new BridgeContext();
      context->reals.resize( MG7_NLO_REAL_COUNT );
      if( *MG7_NLO_REAL_HARD_FPTYPE )
      {
        context->hard_reals.resize( MG7_NLO_REAL_COUNT );
        const char* gate = std::getenv( "MG7_NLO_REAL_XI_GATE" );
        context->xi_gate = gate ? std::atof( gate ) : 0.99;
      }
      const std::string selected = std::string( backend ) == "auto"
                                     ? "scalar" : backend;
      // The card that the Fortran compiles, written by treatcards next to
      // param_card.inc: its widths are not those of Cards/param_card.dat
      const bool compiled_card = std::string( param_card ) == "auto";
      const std::string selected_param_card = compiled_card
        ? relative_to_bridge( "../../Source/param_card_compiled.dat" ) : param_card;
      if( compiled_card && !std::ifstream( selected_param_card ) )
        throw std::runtime_error( "cannot read " + selected_param_card +
                                  " (written by treatcards)" );
      const std::string selected_library_dir = std::string( library_dir ) == "auto"
        ? relative_to_bridge( "../../lib" ) : library_dir;
      // Every real library must load: an mg7 output has no other real
      // matrix element (dev/notes/nlo_mg7_fortran_free_phase3e.md).
      for( int index = 0; index < MG7_NLO_REAL_COUNT; ++index )
      {
        const MG7NLORealConfig& config = MG7_NLO_REAL_CONFIGS[index];
        const auto load = [&]( RealLibrary& real, const char* fptype ) {
          load_library( real, config, library_path( selected_library_dir.c_str(), config.library_process_id,
                                                    selected.c_str(), fptype ), selected_param_card );
        };
        load( context->reals[index], MG7_NLO_REAL_FPTYPE );
        if( *MG7_NLO_REAL_HARD_FPTYPE ) load( context->hard_reals[index], MG7_NLO_REAL_HARD_FPTYPE );
      }
      *opaque = context;
      return 0;
    }
    catch( const std::exception& error )
    {
      const std::string message = error.what();
      close_context( context );
      delete context;
      return fail( nullptr, message );
    }
    catch( ... )
    {
      close_context( context );
      delete context;
      return fail( nullptr, "unknown exception while initializing NLO real bridge" );
    }
  }

  int mg7_nlo_real_diagram_count( const void* opaque, int real_me_id )
  {
    const auto* context = static_cast<const BridgeContext*>( opaque );
    if( !context || real_me_id < 1 || static_cast<size_t>( real_me_id ) > context->reals.size() )
      return 0;
    const RealLibrary& real = context->reals[real_me_id - 1];
    return real.handle && real.evaluate ? real.diagram_count : 0;
  }

  int mg7_nlo_real_set_running( void* opaque, double flavours, int block_count,
                                const double* g0 )
  {
    BridgeContext* context = static_cast<BridgeContext*>( opaque );
    try
    {
      const std::vector<std::string> blocks = split_names( MG7_NLO_RUNNING_BLOCKS );
      if( !context || !g0 || block_count != static_cast<int>( blocks.size() ) )
        return fail( context, "invalid NLO real running constants" );
      for( size_t index = 0; index < context->reals.size(); ++index )
      {
        RealLibrary& real = context->reals[index];
        if( real.running_blocks.empty() ) continue;
        const auto set = [&]( const std::string& name, double value ) {
          for( auto* reals : { &context->reals, &context->hard_reals } )
            if( index < reals->size() &&
                ( *reals )[index].set_parameter( ( *reals )[index].handle, name.c_str(), value, 0. ) != UMAMI_SUCCESS )
              throw std::runtime_error( "real ME " + std::to_string( index + 1 ) +
                                        " refused " + name + " = " + std::to_string( value ) );
        };
        set( "umami:running_flavours", flavours );
        for( const std::string& block : real.running_blocks )
          set( "umami:running_g0:" + block,
               g0[std::find( blocks.begin(), blocks.end(), block ) - blocks.begin()] );
        real.running_ready = true;
      }
      context->error.clear();
      return 0;
    }
    catch( const std::exception& error )
    {
      return fail( context, error.what() );
    }
  }

  static int evaluate_real( void* opaque, int real_me_id,
                             size_t event_count, const double* momenta,
                             const double* g_strong, const double* g_extra,
                             const double* g_ew, const int32_t* flavour,
                             double* squared_orders, double* diagram_weights )
  {
    BridgeContext* context = static_cast<BridgeContext*>( opaque );
    try
    {
      if( !context || real_me_id < 1 ||
          real_me_id > static_cast<int>( context->reals.size() ) )
        return fail( context, "invalid NLO real matrix-element id" );
      if( event_count == 0 ) return 0;
      if( !momenta || !g_strong || !flavour || !squared_orders )
        return fail( context, "null NLO real evaluation buffer" );
      RealLibrary& real = context->reals[real_me_id - 1];
      if( !real.handle || !real.evaluate )
        return fail( context, "real ME " + std::to_string( real_me_id ) +
          " is not loaded" );
      // Its couplings use parameters that running.py evolves to the extra
      // scale of each event, from the constants of mg7_nlo_real_set_running.
      // g_extra = 0 is an event for which the model set no extra scale
      // (GOTHER = 0: test_soft_col_limits sets no scale), whose parameters
      // keep their param card values, as in the Fortran: the library's
      // values without UMAMI_IN_G_STRONG_EXTRA_SCALE.
      const bool running = !real.running_blocks.empty();
      bool pass_extra = false;
      if( running )
      {
        if( !real.running_ready )
          return fail( context, "the running constants of real ME " +
            std::to_string( real_me_id ) + " are not set" );
        if( !g_extra )
          return fail( context, "real ME " + std::to_string( real_me_id ) +
            " needs the strong coupling at the extra scale of each event" );
        size_t unset = 0;
        for( size_t event = 0; event < event_count; ++event )
          if( g_extra[event] == 0. ) ++unset;
        if( unset != 0 && unset != event_count )
          return fail( context, "real ME " + std::to_string( real_me_id ) +
            ": the model set the extra scale of running.py for some events of the call only" );
        pass_extra = unset == 0;
      }
      // A batch may mix the local flavours of this real ME: the SIMD kernels
      // read the flavour of each lane, the scalar and GPU ones of each event
      // (dev/notes/nlo_flavour_grouping_validation.md, Phase 3). The caller
      // maps the squared orders of the whole batch with one order map, so it
      // packs together only rows that share it.
      auto& local_flavour = context->flavours;
      local_flavour.resize( event_count );
      for( size_t event = 0; event < event_count; ++event )
      {
        if( flavour[event] < 0 || flavour[event] >= real.flavour_count )
          return fail( context, "NLO real flavour index is out of range" );
        local_flavour[event] = static_cast<unsigned int>( flavour[event] );
      }
      // Legacy callers provide physical G and take e from the parameter card.
      // The NLO workflow supplies both couplings and requests unit blocks,
      // except G for a physical_g real (running, or not g**QCD at unit G):
      // it takes the physical G, as the Fortran matrix element does, and its
      // squared orders are not rescaled by g.
      auto& unit = context->units;
      if( g_ew ) unit.resize( event_count, 1. );
      // The Fortran GAL(1) and the e of the MadMatrix model are two formulas
      // for the e of the same param card: they agree up to rounding, but
      // not bit for bit (complex arithmetic in the complex-mass G_mu
      // scheme). Both read every digit of the card (param_card.inc keeps
      // them, check_param_card.fortran_double). Anything else is a
      // different coupling, which the diagram weights below could not
      // follow. The Born loader (mc_born_madmatrix.f90) checks the same.
      if( g_ew && real.has_qed &&
          !( real.ew_reference > 0. &&
             std::abs( *g_ew - real.ew_reference ) <= 1e-14 * real.ew_reference ) )
      {
        std::ostringstream message;
        message.precision( 17 );
        message << "the electroweak coupling GAL(1) = " << *g_ew
                << " is not the e of the model of real ME " << real_me_id
                << " (" << real.ew_reference << ")";
        return fail( context, message.str() );
      }
      // The diagram weights are the kernels' multichannel numerators over
      // their sum, which every call computes: asking for them changes no
      // squared order. Only their ratios are meaningful.
      if( diagram_weights && real.diagram_count <= 0 )
      {
        const std::string message = "real ME " + std::to_string( real_me_id ) +
          " publishes no diagram count";
        context->error = message;
        g_last_error = message;
        return 2;
      }
      // A library with several amplitude orders returns no diagram weights
      // with UMAMI_IN_G_EW (umami.cc): they are then computed at the e of
      // the model, which is GAL(1) up to rounding (checked above), and the
      // squared orders are rescaled from it. Its diagrams have different
      // coupling orders, so their weights are compared at the physical G
      // too, as the Fortran real's (a weight at unit G would give the QCD
      // diagrams the wrong share of the multi-channel). With UMAMI_IN_G_EW
      // every coupling is unit and the squared orders are rescaled by both.
      bool pass_ew = g_ew && !( diagram_weights && !real.ew_with_diagrams );
      bool unit_g = pass_ew && !real.physical_g;
      UmamiInputKey input_keys[5] = {
        UMAMI_IN_MOMENTA, UMAMI_IN_G_STRONG, UMAMI_IN_FLAVOR_INDEX };
      const void* inputs[5] = { momenta, unit_g ? unit.data() : g_strong, local_flavour.data() };
      size_t input_count = 3;
      if( pass_extra )
      {
        input_keys[input_count] = UMAMI_IN_G_STRONG_EXTRA_SCALE;
        inputs[input_count++] = g_extra;
      }
      // UMAMI_IN_G_EW is the last input, passed only with pass_ew
      input_keys[input_count] = UMAMI_IN_G_EW;
      inputs[input_count] = unit.data();
      const UmamiOutputKey output_keys[] = { UMAMI_OUT_SQUARED_ORDERS, UMAMI_OUT_DIAGRAM_AMP2 };
      void* outputs[] = { squared_orders, diagram_weights };
      if( context->trace_input && g_ew )
        context->trace_input( event_count, real.particle_count, real_me_id, momenta, g_strong, *g_ew, flavour );
      UmamiStatus status = evaluate_batch(
        *context, real_me_id, event_count, pass_ew ? input_count + 1 : input_count,
        input_keys, inputs, diagram_weights ? 2 : 1, output_keys, outputs );
      if( status == UMAMI_ERROR_UNSUPPORTED_OUTPUT && diagram_weights && pass_ew )
      {
        real.ew_with_diagrams = false;
        pass_ew = false;
        unit_g = false;
        inputs[1] = g_strong;
        status = evaluate_batch( *context, real_me_id, event_count, input_count,
                                 input_keys, inputs, 2, output_keys, outputs );
      }
      if( status == UMAMI_ERROR_UNSUPPORTED_OUTPUT && diagram_weights )
      {
        const std::string message = "real ME " + std::to_string( real_me_id ) +
          " cannot return diagram weights with these inputs";
        context->error = message;
        g_last_error = message;
        return 2;
      }
      if( status != UMAMI_SUCCESS )
      {
        std::ostringstream message;
        message << "UMAMI evaluation failed for real ME " << real_me_id
                << " with status " << static_cast<int>( status );
        return fail( context, message.str() );
      }
      if( g_ew )
      {
        // With UMAMI_IN_G_EW (unit) the library divided by the reference e.
        const double ew_ratio = pass_ew ? *g_ew : *g_ew / real.ew_reference;
        for( int order = 0; order < real.squared_order_count; ++order )
        {
          const double ew_weight = real.qed_power[order] == 0 ? 1. :
            std::pow( ew_ratio, real.qed_power[order] );
          const int qcd_power = unit_g ? real.qcd_power[order] : 0;
          for( size_t event = 0; event < event_count; ++event )
            squared_orders[order * event_count + event] *=
              std::pow( g_strong[event], qcd_power ) * ew_weight;
        }
      }
      if( context->trace_output && g_ew )
        context->trace_output( event_count, real.squared_order_count, squared_orders );
      // Non-finite components are returned unchanged. At degenerate
      // soft/collinear points the retained Fortran real matrix element is
      // itself non-finite, and the caller must see what the Fortran path
      // would give: rejecting the batch made the Fortran wrapper switch
      // backends in the middle of a run.
      context->error.clear();
      return 0;
    }
    catch( const std::exception& error )
    {
      return fail( context, error.what() );
    }
    catch( ... )
    {
      return fail( context, "unknown exception in NLO real evaluation" );
    }
  }

  int mg7_nlo_real_evaluate( void* context, int real_me_id, size_t count,
                             const double* momenta, const double* g_strong,
                             const int32_t* flavour, double* squared_orders )
  {
    return evaluate_real( context, real_me_id, count, momenta, g_strong,
                          nullptr, nullptr, flavour, squared_orders, nullptr );
  }

  int mg7_nlo_real_evaluate_ew( void* context, int real_me_id, size_t count,
                                const double* momenta, const double* g_strong,
                                const double* g_extra, double g_ew,
                                const int32_t* flavour, double* squared_orders )
  {
    return evaluate_real( context, real_me_id, count, momenta, g_strong,
                          g_extra, &g_ew, flavour, squared_orders, nullptr );
  }

  int mg7_nlo_real_evaluate_ew_diagrams( void* context, int real_me_id, size_t count,
                                         const double* momenta, const double* g_strong,
                                         const double* g_extra, double g_ew,
                                         const int32_t* flavour, double* squared_orders,
                                         double* diagram_weights )
  {
    if( !diagram_weights )
      return fail( static_cast<BridgeContext*>( context ), "null diagram-weight buffer" );
    return evaluate_real( context, real_me_id, count, momenta, g_strong,
                          g_extra, &g_ew, flavour, squared_orders, diagram_weights );
  }

  void mg7_nlo_real_set_trace( void* opaque, mg7_trace_input_fn input, mg7_trace_output_fn output )
  {
    auto* context = static_cast<BridgeContext*>( opaque );
    if( context )
    {
      context->trace_input = input;
      context->trace_output = output;
    }
  }

  int mg7_nlo_real_finalize( void** opaque )
  {
    if( !opaque ) return fail( nullptr, "null NLO real context pointer" );
    BridgeContext* context = static_cast<BridgeContext*>( *opaque );
    close_context( context );
    delete context;
    *opaque = nullptr;
    return 0;
  }

  const char* mg7_nlo_real_last_error( void* opaque )
  {
    BridgeContext* context = static_cast<BridgeContext*>( opaque );
    return context ? context->error.c_str() : g_last_error.c_str();
  }
}

// UMAMI library of a MadLoop matrix element. MadLoop itself runs in worker
// processes (loop_worker.c): every instance, so every thread of madspace, starts
// its own at the first call. This file holds no Fortran and is thread-safe.
#include "loop_worker.h"
#include "umami.h"
#include "worker_process.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <map>
#include <memory>
#include <mutex>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
  constexpr int nexternal = WORKER_NEXTERNAL;

  // points of each status evaluated by this library, see loop_statistics
  std::atomic<long long> status_counts[LOOP_STATUS_COUNT];

  // a MadLoop worker
  class Worker : public WorkerProcess
  {
  public:
    explicit Worker( const std::string& card_content ) :
      WorkerProcess( "MadLoop", library_directory(), "loop_worker", "loop_worker.log", WORKER_PROTOCOL, WORKER_ROWS_OFFSET + capacity() * row_size ),
      _card_content( card_content ),
      _header( reinterpret_cast<WorkerHeader*>( control() ) )
    {
      _header->control.inputs = WORKER_INPUTS;
      _header->control.outputs = WORKER_OUTPUTS;
      _header->control.capacity = capacity();
      start();
    }

    static constexpr std::size_t capacity() { return std::clamp<std::size_t>( ( 4 << 20 ) / row_size, 16, 256 ); }
    const double* masses() const { return _header->masses; }
    int* helicity_map() { return _header->helicity_map; }
    double* input( std::size_t row )
    {
      return reinterpret_cast<double*>( reinterpret_cast<char*>( _header ) + WORKER_ROWS_OFFSET ) + row * WORKER_INPUTS;
    }
    double* output( std::size_t row ) { return input( capacity() ) + row * WORKER_OUTPUTS; }

    // set the helicities, and restart the worker in the state all workers start from
    void configure( const int* helicity_map, const double* warm_up )
    {
      stop();
      std::copy_n( helicity_map, WORKER_NCOMB, _header->helicity_map );
      std::copy_n( warm_up, WORKER_INPUTS, _header->warm_up );
      _configured = true;
      start();
    }

    // evaluate the first `count` rows; a point that crashes the worker twice fails
    void evaluate( int count )
    {
      evaluate_rows( count, [this]( int row ) {
        std::fill_n( output( row ), WORKER_OUTPUTS, 0. );
        output( row )[WORKER_OUT_STATUS] = LOOP_FAILED;
      } );
    }

  private:
    static constexpr std::size_t row_size = sizeof( double ) * ( WORKER_INPUTS + WORKER_OUTPUTS );

    void start() override
    {
      // read by the worker before its first message
      const TemporaryCard card( _card_content );
      launch( { directory(), card.path } );
      if( _configured ) warm_up();
    }

    std::string _card_content;
    WorkerHeader* _header;
    bool _configured = false;
  };

  using HelicityMap = std::array<int, WORKER_NCOMB>;

  // the fixed points of the probe and of the warm-up of the workers
  constexpr int probe_points = 5;
  std::vector<double> fixed_points( const double* masses )
  {
    constexpr double energies[probe_points] = { 1.2, 2., 3., 5., 8. };
    double incoming = 0, outgoing = 0;
    for( int i = 0; i < nexternal; ++i ) ( i < WORKER_NINITIAL ? incoming : outgoing ) += masses[i];
    const double threshold = std::max( { incoming, outgoing, 100. } );
    std::mt19937_64 random( 20261215 );
    std::vector<double> rows( probe_points * WORKER_INPUTS );
    for( int i = 0; i < probe_points; ++i )
    {
      double* row = &rows[i * WORKER_INPUTS];
      // (the helicity of the only final particle changes sign with its direction)
      random_point( random, nexternal, WORKER_NINITIAL, masses, threshold * energies[i], i % 2 ? -1 : 1, row );
      row[4 * nexternal] = 0.118;
      row[4 * nexternal + 1] = 0;
      row[4 * nexternal + 2] = 0;
    }
    return rows;
  }

#if WORKER_LOOP_INDUCED

  // The helicities that vanish and those equal to another one, weights included, at a
  // few fixed points. MadLoop's own filters are learned on the first events and
  // written to a file, so they would depend on the number of workers.
  HelicityMap probe_helicities( Worker& worker, const std::vector<double>& inputs )
  {
    constexpr int points = probe_points;
    constexpr double zero_threshold = 1e-9, equal_threshold = 1e-6;
    HelicityMap result;
    for( int i = 0; i < WORKER_NCOMB; ++i ) result[i] = i + 1;
    std::copy( inputs.begin(), inputs.end(), worker.input( 0 ) );
    // |M|^2 and the weights of each helicity alone
    constexpr int nvalues = 1 + WORKER_NDIAGRAMS + WORKER_NFLOWS;
    std::vector<double> values( static_cast<std::size_t>( WORKER_NCOMB ) * points * nvalues );
    double total[points] = {};
    bool usable[points];
    std::fill_n( usable, points, true );
    for( int ihel = 0; ihel < WORKER_NCOMB; ++ihel )
    {
      std::fill_n( worker.helicity_map(), WORKER_NCOMB, 0 );
      worker.helicity_map()[ihel] = ihel + 1;
      worker.evaluate( points );
      for( int i = 0; i < points; ++i )
      {
        double* row = &values[( static_cast<std::size_t>( ihel ) * points + i ) * nvalues];
        const double* output = worker.output( i );
        row[0] = output[WORKER_OUT_VALUES + ihel];
        std::copy_n( output + WORKER_OUT_AMP2, nvalues - 1, row + 1 );
        total[i] += std::abs( row[0] );
        // an unstable value says nothing, unless it is the noise of a zero
        if( output[WORKER_OUT_STATUS] == LOOP_FAILED && !std::isfinite( row[0] ) ) usable[i] = false;
      }
    }
    auto equal = [&]( int a, int b )
    {
      for( int i = 0; i < points; ++i )
      {
        const double* row_a = &values[( static_cast<std::size_t>( a ) * points + i ) * nvalues];
        const double* row_b = &values[( static_cast<std::size_t>( b ) * points + i ) * nvalues];
        // weights far below the largest one are noise
        double largest = 0;
        for( int j = 0; j < nvalues; ++j ) largest = std::max( largest, std::abs( row_a[j] ) );
        for( int j = 0; usable[i] && j < nvalues; ++j )
          if( std::abs( row_a[j] - row_b[j] ) > equal_threshold * ( std::abs( row_a[j] ) + std::abs( row_b[j] ) ) + zero_threshold * largest ) return false;
      }
      return true;
    };
    bool any = false;
    for( bool use : usable ) any |= use;
    if( !any ) return result;
    for( int ihel = 0; ihel < WORKER_NCOMB; ++ihel )
    {
      bool zero = true;
      for( int i = 0; i < points; ++i )
        if( usable[i] && std::abs( values[( static_cast<std::size_t>( ihel ) * points + i ) * nvalues] ) > zero_threshold * total[i] ) zero = false;
      if( zero )
      {
        result[ihel] = 0;
        continue;
      }
      for( int other = 0; other < ihel; ++other )
        if( result[other] == other + 1 && equal( ihel, other ) )
        {
          result[ihel] = other + 1;
          break;
        }
    }
    // all zero: the process vanishes at these parameters, keep everything
    if( std::all_of( result.begin(), result.end(), []( int rep ) { return rep == 0; } ) )
      for( int i = 0; i < WORKER_NCOMB; ++i ) result[i] = i + 1;
    return result;
  }

  // the map of the parameters of a card, made by the first instance that needs it
  HelicityMap helicity_map( Worker& worker, const std::vector<double>& inputs, const std::string& card_content )
  {
    static std::mutex mutex;
    static std::map<std::string, HelicityMap> maps;
    std::lock_guard<std::mutex> lock( mutex );
    auto found = maps.find( card_content );
    if( found == maps.end() ) found = maps.emplace( card_content, probe_helicities( worker, inputs ) ).first;
    return found->second;
  }

  // the index drawn with `random` from the weights, -1 if they vanish
  template<typename Weight>
  int draw( int count, double random, Weight weight )
  {
    double total = 0, sum = 0;
    for( int i = 0; i < count; ++i ) total += weight( i );
    int result = -1;
    for( int i = 0; i < count && total > 0; ++i )
    {
      const double value = weight( i );
      if( !( value > 0 ) ) continue;
      sum += value;
      result = i;
      if( random * total < sum ) break;
    }
    return result;
  }

#endif

  struct Instance
  {
    std::string card_content;
    std::unique_ptr<Worker> worker;
#if WORKER_LOOP_INDUCED
    bool summed_helicity = false;
#endif

    void start()
    {
      if( worker ) return;
      auto started = std::make_unique<Worker>( card_content );
      const std::vector<double> inputs = fixed_points( started->masses() );
#if WORKER_LOOP_INDUCED
      const HelicityMap helicities = helicity_map( *started, inputs, card_content );
#else
      HelicityMap helicities;
      for( int i = 0; i < WORKER_NCOMB; ++i ) helicities[i] = i + 1;
#endif
      started->configure( helicities.data(), inputs.data() );
      worker = std::move( started );
    }
  };

  constexpr auto required_inputs = key_table<UmamiInputKey, UMAMI_INPUT_KEY_COUNT>(
    { UMAMI_IN_MOMENTA, UMAMI_IN_ALPHA_S } );
#if WORKER_LOOP_INDUCED
  constexpr auto supported_inputs = key_table<UmamiInputKey, UMAMI_INPUT_KEY_COUNT>(
    { UMAMI_IN_MOMENTA, UMAMI_IN_ALPHA_S, UMAMI_IN_FLAVOR_INDEX, UMAMI_IN_RANDOM_COLOR, UMAMI_IN_RANDOM_HELICITY, UMAMI_IN_RANDOM_DIAGRAM, UMAMI_IN_SCALE, UMAMI_IN_HELICITY_INDEX } );
  constexpr auto supported_outputs = key_table<UmamiOutputKey, UMAMI_OUTPUT_KEY_COUNT>(
    { UMAMI_OUT_MATRIX_ELEMENT, UMAMI_OUT_DIAGRAM_AMP2, UMAMI_OUT_COLOR_INDEX, UMAMI_OUT_HELICITY_INDEX, UMAMI_OUT_DIAGRAM_INDEX } );
#else
  constexpr auto supported_inputs = key_table<UmamiInputKey, UMAMI_INPUT_KEY_COUNT>(
    { UMAMI_IN_MOMENTA, UMAMI_IN_ALPHA_S, UMAMI_IN_FLAVOR_INDEX, UMAMI_IN_SCALE } );
  constexpr auto supported_outputs = key_table<UmamiOutputKey, UMAMI_OUTPUT_KEY_COUNT>( {} );
#endif

  // evaluate the points in batches of the worker's memory, and hand each row of
  // results to use_row( event, row )
  template<typename UseRow>
  UmamiStatus evaluate_points(
    Instance& instance, std::size_t count, std::size_t stride, std::size_t offset, std::size_t input_count, UmamiInputKey const* input_keys, void const* const* inputs, UseRow use_row )
  {
    const double *momenta = nullptr, *alpha_s = nullptr, *scale = nullptr;
    const int* helicity = nullptr;
    for( std::size_t i = 0; i < input_count; ++i )
    {
      const double* input = static_cast<const double*>( inputs[i] );
      switch( input_keys[i] )
      {
        case UMAMI_IN_MOMENTA: momenta = input; break;
        case UMAMI_IN_ALPHA_S: alpha_s = input; break;
        case UMAMI_IN_SCALE: scale = input; break;
        case UMAMI_IN_HELICITY_INDEX: helicity = static_cast<const int*>( inputs[i] ); break;
        default:
          if( input_keys[i] < 0 || input_keys[i] >= UMAMI_INPUT_KEY_COUNT || !supported_inputs[input_keys[i]] ) return UMAMI_ERROR_UNSUPPORTED_INPUT;
      }
    }
    if( !momenta || !alpha_s ) return UMAMI_ERROR_MISSING_INPUT;
#if WORKER_LOOP_INDUCED
    for( std::size_t i = offset; helicity && i < offset + count; ++i )
      if( helicity[i] < 0 || helicity[i] >= WORKER_NCOMB ) return UMAMI_ERROR;
#endif
    if( count == 0 ) return UMAMI_SUCCESS;
    instance.start();
    Worker& worker = *instance.worker;
    for( std::size_t start = 0; start < count; start += worker.capacity() )
    {
      const std::size_t size = std::min( worker.capacity(), count - start );
      for( std::size_t row = 0; row < size; ++row )
      {
        const std::size_t event = offset + start + row;
        double* input = worker.input( row );
        for( int leg = 0; leg < nexternal; ++leg )
          for( int mu = 0; mu < 4; ++mu ) input[4 * leg + mu] = momenta[stride * ( nexternal * mu + leg ) + event];
        input[4 * nexternal] = alpha_s[event];
        input[4 * nexternal + 1] = scale ? scale[event] : 0.;
        input[4 * nexternal + 2] = helicity ? helicity[event] + 1 : 0;
      }
      worker.evaluate( size );
      for( std::size_t row = 0; row < size; ++row )
      {
        const double* output = worker.output( row );
        const int status = static_cast<int>( output[WORKER_OUT_STATUS] );
        status_counts[std::clamp( status, 0, LOOP_STATUS_COUNT - 1 )]++;
        use_row( offset + start + row, output );
      }
    }
    return UMAMI_SUCCESS;
  }

}

extern "C"
{
  // The number of points of each status (loop_worker.h) since the library was loaded
  void loop_statistics( long long* counts )
  {
    for( int i = 0; i < LOOP_STATUS_COUNT; ++i ) counts[i] = status_counts[i];
  }

  // The raw output rows of the worker (loop_worker.h), WORKER_OUTPUTS per event
  UmamiStatus loop_evaluate_rows(
    UmamiHandle handle, size_t count, size_t stride, size_t offset, size_t input_count, UmamiInputKey const* input_keys, void const* const* inputs, double* rows )
  {
    return guarded( "MadLoop", [&] {
      return evaluate_points(
        *static_cast<Instance*>( handle ), count, stride, offset, input_count, input_keys, inputs, [&]( std::size_t event, const double* output ) {
          std::copy_n( output, WORKER_OUTPUTS, rows + ( event - offset ) * WORKER_OUTPUTS );
        } );
    } );
  }

  UmamiStatus umami_get_meta( UmamiMetaKey meta_key, void* result )
  {
    switch( meta_key )
    {
      case UMAMI_META_DEVICE: *static_cast<UmamiDevice*>( result ) = UMAMI_DEVICE_CPU; break;
      case UMAMI_META_PARTICLE_COUNT: *static_cast<int*>( result ) = nexternal; break;
      case UMAMI_META_HELICITY_COUNT: *static_cast<int*>( result ) = WORKER_NCOMB; break;
      case UMAMI_META_ABI_MAJOR_VERSION: *static_cast<int*>( result ) = UMAMI_MAJOR_VERSION; break;
      case UMAMI_META_ABI_MINOR_VERSION: *static_cast<int*>( result ) = UMAMI_MINOR_VERSION; break;
#if WORKER_LOOP_INDUCED
      case UMAMI_META_DIAGRAM_COUNT: *static_cast<int*>( result ) = WORKER_NDIAGRAMS; break;
      case UMAMI_META_COLOR_COUNT: *static_cast<int*>( result ) = WORKER_NFLOWS; break;
#endif
      default: return UMAMI_ERROR_UNSUPPORTED_META;
    }
    return UMAMI_SUCCESS;
  }

  UmamiStatus umami_supported_inputs( bool const** supported, int* count )
  {
    *supported = supported_inputs.data();
    *count = supported_inputs.size();
    return UMAMI_SUCCESS;
  }

  UmamiStatus umami_required_inputs( bool const** required, int* count )
  {
    *required = required_inputs.data();
    *count = required_inputs.size();
    return UMAMI_SUCCESS;
  }

  UmamiStatus umami_supported_outputs( bool const** supported, int* count )
  {
    *supported = supported_outputs.data();
    *count = supported_outputs.size();
    return UMAMI_SUCCESS;
  }

  UmamiStatus umami_initialize( UmamiHandle* handle, char const* param_card_path )
  {
    return guarded( "MadLoop", [&] {
      auto instance = std::make_unique<Instance>();
      instance->card_content = read_file( param_card_path );
      *handle = instance.release();
      return UMAMI_SUCCESS;
    } );
  }

  UmamiStatus umami_set_parameter( UmamiHandle handle, char const* name, double parameter_real, double )
  {
    // the window of the $-excluded propagators, which a loop does not have
    if( std::string( name ) == "bwcutoff" ) return UMAMI_SUCCESS;
#if WORKER_LOOP_INDUCED
    if( std::string( name ) == "interference_helicity_summed" )
    {
      static_cast<Instance*>( handle )->summed_helicity = parameter_real != 0;
      return UMAMI_SUCCESS;
    }
#endif
    return UMAMI_ERROR_UNKNOWN_PARAMETER;
  }

  UmamiStatus umami_get_parameter( UmamiHandle, char const*, double*, double* )
  {
    return UMAMI_ERROR_UNKNOWN_PARAMETER;
  }

  UmamiStatus umami_matrix_element(
    UmamiHandle handle,
    size_t count,
    size_t stride,
    size_t offset,
    size_t input_count,
    UmamiInputKey const* input_keys,
    void const* const* inputs,
    size_t output_count,
    UmamiOutputKey const* output_keys,
    void* const* outputs )
  {
    for( std::size_t i = 0; i < output_count; ++i )
      if( output_keys[i] < 0 || output_keys[i] >= UMAMI_OUTPUT_KEY_COUNT || !supported_outputs[output_keys[i]] )
        return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
#if WORKER_LOOP_INDUCED
    Instance& instance = *static_cast<Instance*>( handle );
    const double *random_color = nullptr, *random_helicity = nullptr, *random_diagram = nullptr;
    const int* helicity_in = nullptr;
    for( std::size_t i = 0; i < input_count; ++i )
    {
      const double* input = static_cast<const double*>( inputs[i] );
      if( input_keys[i] == UMAMI_IN_RANDOM_COLOR ) random_color = input;
      if( input_keys[i] == UMAMI_IN_RANDOM_HELICITY ) random_helicity = input;
      if( input_keys[i] == UMAMI_IN_RANDOM_DIAGRAM ) random_diagram = input;
      if( input_keys[i] == UMAMI_IN_HELICITY_INDEX ) helicity_in = static_cast<const int*>( inputs[i] );
    }
    double* m2_out = output_pointer<double>( output_count, output_keys, outputs, UMAMI_OUT_MATRIX_ELEMENT );
    double* amp2_out = output_pointer<double>( output_count, output_keys, outputs, UMAMI_OUT_DIAGRAM_AMP2 );
    int* color_out = output_pointer<int>( output_count, output_keys, outputs, UMAMI_OUT_COLOR_INDEX );
    int* helicity_out = output_pointer<int>( output_count, output_keys, outputs, UMAMI_OUT_HELICITY_INDEX );
    int* diagram_out = output_pointer<int>( output_count, output_keys, outputs, UMAMI_OUT_DIAGRAM_INDEX );

    auto use_row = [&]( std::size_t event, const double* output )
    {
      const double* helicities = output + WORKER_OUT_VALUES;
      const double* jamp2 = output + WORKER_OUT_JAMP2;
      const bool failed = output[WORKER_OUT_STATUS] >= LOOP_FAILED;
      double sum = 0, absolute = 0;
      for( int i = 0; i < WORKER_NCOMB && !failed; ++i )
      {
        sum += helicities[i];
        absolute += std::abs( helicities[i] );
      }
      const int helicity = helicity_in ? helicity_in[event] : draw( failed ? 0 : WORKER_NCOMB, random_helicity ? random_helicity[event] : 0.5, [&]( int i ) { return std::abs( helicities[i] ); } );
      // an interference can be negative for some helicities: as madevent, the sign is
      // that of the chosen one
      if( random_helicity && !helicity_in && helicity >= 0 && !instance.summed_helicity ) sum = std::copysign( absolute, helicities[helicity] );

      // flat weights where all configurations vanish but not their interference, as madevent
      double amp2[WORKER_NDIAGRAMS], amp2_sum = 0;
      for( int i = 0; i < WORKER_NDIAGRAMS; ++i )
      {
        amp2[i] = failed || !worker_diagram_has_channel[i] ? 0. : output[WORKER_OUT_AMP2 + i];
        amp2_sum += amp2[i];
      }
      const double flat = failed || absolute == 0 ? 1. : 1e-5 * absolute;
      if( !( amp2_sum >= flat ) )
        for( int i = 0; i < WORKER_NDIAGRAMS; ++i )
          if( worker_diagram_has_channel[i] ) amp2[i] += flat / WORKER_NCHANNELS;

      const int diagram = draw( WORKER_NDIAGRAMS, random_diagram ? random_diagram[event] : 0.5, [&]( int i ) { return amp2[i]; } );
      const int color = draw( WORKER_NFLOWS, random_color ? random_color[event] : 0.5, [&]( int i ) {
        return worker_diagram_has_flow[diagram][i] ? jamp2[i] : 0.;
      } );
      if( m2_out ) m2_out[event] = sum / WORKER_HELICITY_AVERAGE;
      if( amp2_out )
        for( int i = 0; i < WORKER_NDIAGRAMS; ++i ) amp2_out[stride * i + event] = amp2[i];
      if( helicity_out ) helicity_out[event] = std::max( helicity, 0 );
      if( diagram_out ) diagram_out[event] = diagram;
      if( color_out ) color_out[event] = std::max( color, 0 );
    };
    return guarded( "MadLoop", [&] {
      return evaluate_points( instance, count, stride, offset, input_count, input_keys, inputs, use_row );
    } );
#else
    return UMAMI_ERROR_NOT_IMPLEMENTED;
#endif
  }

  UmamiStatus umami_free( UmamiHandle handle )
  {
    delete static_cast<Instance*>( handle );
    return UMAMI_SUCCESS;
  }
}

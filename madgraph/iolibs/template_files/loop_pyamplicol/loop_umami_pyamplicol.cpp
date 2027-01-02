// UMAMI library of a loop-induced matrix element of pyAmpliCol. Every instance, so
// every thread of madspace, has its own runtime with one thread of its own.
#include "loop_pyamplicol_process.h"
#include "rusticol_virtual.h"
#include "umami.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace
{
  constexpr int nexternal = LOOP_NEXTERNAL;
  // points per call of the runtime
  constexpr std::size_t max_batch = 256;
  // the runtime is evaluated at this alpha_s, every order is rescaled
  constexpr double reference_alpha_s = 0.118;
  // a point refused by the reduction is used below this relative uncertainty
  constexpr double max_uncertainty = 1e-2;

  // status of a point, as for MadLoop (loop_worker.h)
  enum
  {
    LOOP_STABLE = 0,
    LOOP_RESCUED = 1,
    LOOP_UNCERTAIN = 2,
    LOOP_FAILED = 3,
    LOOP_STATUS_COUNT = 4
  };
  std::atomic<long long> status_counts[LOOP_STATUS_COUNT];

  std::string library_directory()
  {
    Dl_info info;
    char path[PATH_MAX];
    if( !dladdr( reinterpret_cast<void*>( &library_directory ), &info ) || !realpath( info.dli_fname, path ) )
      throw std::runtime_error( "cannot find the directory of the library" );
    const std::string file( path );
    return file.substr( 0, file.rfind( '/' ) );
  }

  void check( int status )
  {
    if( status != RUSTICOL_VIRTUAL_OK ) throw std::runtime_error( rusticol_virtual_last_error_message() );
  }

  // the entries of a param card, as written there: "block code ..." in lower case
  using ParamCard = std::map<std::string, std::string>;
  ParamCard read_card( const std::string& path )
  {
    std::ifstream file( path );
    if( !file ) throw std::runtime_error( "cannot read " + path );
    ParamCard card;
    std::string line, block;
    while( std::getline( file, line ) )
    {
      std::istringstream stream( line.substr( 0, line.find( '#' ) ) );
      std::vector<std::string> words;
      for( std::string word; stream >> word; )
      {
        std::transform( word.begin(), word.end(), word.begin(), []( unsigned char c ) { return std::tolower( c ); } );
        words.push_back( word );
      }
      if( words.size() < 2 ) continue;
      if( words[0] == "block" )
        block = words[1];
      else if( words[0] == "decay" )
      {
        block.clear();
        if( words.size() > 2 ) card["decay " + words[1]] = words[2];
      }
      else if( !block.empty() )
      {
        std::string key = block;
        for( std::size_t i = 0; i + 1 < words.size(); ++i ) key += " " + words[i];
        card[key] = words.back();
      }
    }
    // exponents of Fortran
    for( auto& entry : card ) std::replace( entry.second.begin(), entry.second.end(), 'd', 'e' );
    return card;
  }

  double card_value( const ParamCard& card, const std::string& key )
  {
    auto found = card.find( key );
    return found == card.end() ? 0. : std::strtod( found->second.c_str(), nullptr );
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

  struct HandleDeleter
  {
    void operator()( rusticol_virtual_handle* handle ) const { rusticol_virtual_free( handle ); }
  };
  struct ResultDeleter
  {
    void operator()( rusticol_virtual_result* result ) const { rusticol_virtual_result_free( result ); }
  };

  class Instance
  {
  public:
    explicit Instance( const std::string& card_path )
    {
      const ParamCard card = read_card( card_path );
      std::string parameters = "{\"" LOOP_ALPHA_S_PARAMETER "\":[\"" + std::to_string( reference_alpha_s ) + "\",\"0\"]";
      for( const auto& parameter : loop_parameters )
      {
        auto found = card.find( parameter.entry );
        if( found == card.end() ) throw std::runtime_error( std::string( "no entry '" ) + parameter.entry + "' in " + card_path );
        parameters += std::string( ",\"" ) + parameter.name + "\":[\"" + found->second + "\",\"0\"]";
      }
      parameters += "}";
      const std::string artifact = library_directory() + "/" LOOP_ARTIFACT;
      rusticol_virtual_handle* handle = nullptr;
      check( rusticol_virtual_open_with_options(
        artifact.c_str(), LOOP_PROCESS_ID, parameters.c_str(), nullptr, "[evaluation]\nthreads = 1\npoles = \"none\"\n", &handle ) );
      _handle.reset( handle );
      rusticol_virtual_shape_info shape;
      check( rusticol_virtual_shape( handle, &shape ) );
      if( shape.external_count != nexternal || shape.helicities != LOOP_NROWS || shape.virtual_orders != LOOP_NORDERS )
        throw std::runtime_error( artifact + " is not the one this library was made for" );
      for( int i = 0; i < LOOP_NPROPAGATORS; ++i )
      {
        const std::string pdg = std::to_string( loop_propagators[i].pdg );
        const double mass = card_value( card, "mass " + pdg ), width = card_value( card, "decay " + pdg );
        _mass2[i] = mass * mass;
        _mass_width2[i] = mass * mass * width * width;
      }
    }

    // |M|^2 of the rows of helicities of `count` points, and the status of each point.
    // With `helicity_rows` only that row of each point, -1 for a helicity without one.
    void evaluate( std::size_t count, const double* momenta, const double* alpha_s, const int* helicity_rows, double* rows, int* statuses )
    {
      std::fill_n( rows, count * LOOP_NROWS, 0. );
      std::fill_n( statuses, count, static_cast<int>( LOOP_FAILED ) );
      // the runtime refuses the whole batch for one unusable point: leave those out.
      // (a finite result does not depend on the renormalisation scale, here s)
      _momenta.clear();
      _scales.clear();
      _ids.clear();
      _rows.clear();
      for( std::size_t i = 0; i < count; ++i )
      {
        const double* point = momenta + 4 * nexternal * i;
        double total[4] = {};
        bool finite = std::isfinite( alpha_s[i] );
        for( int j = 0; j < 4 * nexternal; ++j ) finite &= std::isfinite( point[j] );
        for( int leg = 0; leg < LOOP_NINCOMING; ++leg )
          for( int mu = 0; mu < 4; ++mu ) total[mu] += point[4 * leg + mu];
        const double s = total[0] * total[0] - total[1] * total[1] - total[2] * total[2] - total[3] * total[3];
        if( !finite || !( s > 0 ) || !std::isfinite( s ) ) continue;
        if( helicity_rows && helicity_rows[i] < 0 )
        {
          statuses[i] = LOOP_STABLE;
          continue;
        }
        if( helicity_rows ) _rows.push_back( helicity_rows[i] );
        _momenta.insert( _momenta.end(), point, point + 4 * nexternal );
        _scales.push_back( s );
        _ids.push_back( i );
      }
      const std::size_t used = _ids.size();
      if( used == 0 ) return;
      const rusticol_virtual_batch_request request = { _momenta.data(), _momenta.size(), used, _ids.data(), _scales.data(), used, helicity_rows ? 0u : 1u, nullptr };
      rusticol_virtual_result* result_pointer = nullptr;
      rusticol_virtual_selection selection = {};
      selection.helicity_by_point = _rows.data();
      selection.helicity_by_point_count = _rows.size();
      check( helicity_rows ? rusticol_virtual_evaluate_selected( _handle.get(), &request, &selection, &result_pointer )
                           : rusticol_virtual_evaluate( _handle.get(), &request, &result_pointer ) );
      const std::unique_ptr<rusticol_virtual_result, ResultDeleter> result( result_pointer );
      rusticol_virtual_result_shape_info shape;
      check( rusticol_virtual_result_shape( result.get(), &shape ) );
      const std::size_t nrows = helicity_rows ? 1 : LOOP_NROWS;
      const std::size_t row_size = LOOP_NORDERS * nrows;
      const std::size_t neps = shape.axes.epsilon_count;
      if( shape.virtual_values != shape.successful_points * row_size * neps ) throw std::runtime_error( "unexpected layout of the results" );
      std::vector<double> values( shape.virtual_values ), uncertainties( used );
      std::vector<uint32_t> point_statuses( used );
      std::vector<uint64_t> points( shape.successful_points );
      check( rusticol_virtual_result_copy_virtual( result.get(), values.data(), values.size() ) );
      check( rusticol_virtual_result_copy_statuses( result.get(), point_statuses.data(), used ) );
      check( rusticol_virtual_result_copy_uncertainties( result.get(), uncertainties.data(), used ) );
      check( rusticol_virtual_result_copy_successful_ids( result.get(), points.data(), points.size() ) );
      for( std::size_t i = 0, request_index = 0; i < points.size(); ++i )
      {
        const std::size_t point = points[i];
        while( _ids[request_index] != point ) ++request_index;
        double* row = rows + point * LOOP_NROWS;
        double sum = 0;
        for( int order = 0; order < LOOP_NORDERS; ++order )
        {
          const double factor = std::pow( alpha_s[point] / reference_alpha_s, loop_alpha_s_powers[order] );
          for( std::size_t value = 0; value < nrows; ++value )
            row[helicity_rows ? helicity_rows[point] : value] += factor * values[( row_size * i + nrows * order + value ) * neps];
        }
        for( int helicity = 0; helicity < LOOP_NROWS; ++helicity ) sum += row[helicity];
        if( !std::isfinite( sum ) ) continue;
        if( point_statuses[request_index] != RUSTICOL_VIRTUAL_BEST_EFFORT )
          statuses[point] = LOOP_STABLE;
        else if( uncertainties[request_index] < max_uncertainty )
          statuses[point] = LOOP_UNCERTAIN;
      }
    }

    // The diagram of the event record, one per configuration. Without the amplitudes of
    // the diagrams it is drawn from the propagators outside the loop.
    int draw_diagram( const double* momenta, double random ) const
    {
      double weights[LOOP_NCONFIGS];
      std::fill_n( weights, LOOP_NCONFIGS, 1. );
      for( int i = 0; i < LOOP_NPROPAGATORS; ++i )
      {
        double total[4] = {};
        for( int leg = 0; leg < nexternal; ++leg )
          if( loop_propagators[i].legs >> leg & 1 )
            for( int mu = 0; mu < 4; ++mu ) total[mu] += ( leg < LOOP_NINCOMING ? -1 : 1 ) * momenta[4 * leg + mu];
        const double offshell = total[0] * total[0] - total[1] * total[1] - total[2] * total[2] - total[3] * total[3] - _mass2[i];
        weights[loop_propagators[i].configuration] /= std::max( offshell * offshell + _mass_width2[i], 1e-300 );
      }
      return loop_diagrams[std::max( draw( LOOP_NCONFIGS, random, [&]( int i ) { return weights[i]; } ), 0 )];
    }

  private:
    std::unique_ptr<rusticol_virtual_handle, HandleDeleter> _handle;
    std::vector<double> _momenta, _scales;
    std::vector<uint64_t> _ids;
    std::vector<uint32_t> _rows;
    std::array<double, LOOP_NPROPAGATORS + 1> _mass2{}, _mass_width2{};
  };

  template<typename T, std::size_t N>
  constexpr std::array<bool, N> key_table( std::initializer_list<T> keys )
  {
    std::array<bool, N> table{};
    for( T key : keys ) table[key] = true;
    return table;
  }

  constexpr auto required_inputs = key_table<UmamiInputKey, UMAMI_INPUT_KEY_COUNT>( { UMAMI_IN_MOMENTA, UMAMI_IN_ALPHA_S } );
  constexpr auto supported_inputs = key_table<UmamiInputKey, UMAMI_INPUT_KEY_COUNT>(
    { UMAMI_IN_MOMENTA, UMAMI_IN_ALPHA_S, UMAMI_IN_FLAVOR_INDEX, UMAMI_IN_RANDOM_COLOR, UMAMI_IN_RANDOM_HELICITY, UMAMI_IN_RANDOM_DIAGRAM, UMAMI_IN_HELICITY_INDEX } );
  constexpr auto supported_outputs = key_table<UmamiOutputKey, UMAMI_OUTPUT_KEY_COUNT>(
    { UMAMI_OUT_MATRIX_ELEMENT, UMAMI_OUT_COLOR_INDEX, UMAMI_OUT_HELICITY_INDEX, UMAMI_OUT_DIAGRAM_INDEX } );

  template<typename Function>
  UmamiStatus guarded( Function function )
  {
    try
    {
      return function();
    }
    catch( const std::exception& error )
    {
      std::fprintf( stderr, "pyAmpliCol loop matrix element: %s\n", error.what() );
      return UMAMI_ERROR;
    }
  }
}

extern "C"
{
  // The number of points of each status since the library was loaded
  void loop_statistics( long long* counts )
  {
    for( int i = 0; i < LOOP_STATUS_COUNT; ++i ) counts[i] = status_counts[i];
  }

  UmamiStatus umami_get_meta( UmamiMetaKey meta_key, void* result )
  {
    switch( meta_key )
    {
      case UMAMI_META_DEVICE: *static_cast<UmamiDevice*>( result ) = UMAMI_DEVICE_CPU; break;
      case UMAMI_META_PARTICLE_COUNT: *static_cast<int*>( result ) = nexternal; break;
      case UMAMI_META_HELICITY_COUNT: *static_cast<int*>( result ) = LOOP_NCOMB; break;
      case UMAMI_META_DIAGRAM_COUNT: *static_cast<int*>( result ) = LOOP_NDIAGRAMS; break;
      case UMAMI_META_COLOR_COUNT: *static_cast<int*>( result ) = 1; break;
      case UMAMI_META_ABI_MAJOR_VERSION: *static_cast<int*>( result ) = UMAMI_MAJOR_VERSION; break;
      case UMAMI_META_ABI_MINOR_VERSION: *static_cast<int*>( result ) = UMAMI_MINOR_VERSION; break;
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
    return guarded( [&] {
      *handle = new Instance( param_card_path );
      return UMAMI_SUCCESS;
    } );
  }

  UmamiStatus umami_set_parameter( UmamiHandle, char const* name, double, double )
  {
    // the window of the $-excluded propagators, which a loop does not have
    if( std::string( name ) == "bwcutoff" ) return UMAMI_SUCCESS;
    // (|M|^2 of a helicity is positive: the sum is the same for both settings)
    if( std::string( name ) == "interference_helicity_summed" ) return UMAMI_SUCCESS;
    return UMAMI_ERROR_UNKNOWN_PARAMETER;
  }

  UmamiStatus umami_get_parameter( UmamiHandle, char const*, double*, double* ) { return UMAMI_ERROR_UNKNOWN_PARAMETER; }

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
    const double *momenta = nullptr, *alpha_s = nullptr, *random_helicity = nullptr, *random_diagram = nullptr;
    const int* helicity_in = nullptr;
    for( std::size_t i = 0; i < input_count; ++i )
    {
      if( input_keys[i] < 0 || input_keys[i] >= UMAMI_INPUT_KEY_COUNT || !supported_inputs[input_keys[i]] ) return UMAMI_ERROR_UNSUPPORTED_INPUT;
      const double* input = static_cast<const double*>( inputs[i] );
      if( input_keys[i] == UMAMI_IN_MOMENTA ) momenta = input;
      if( input_keys[i] == UMAMI_IN_ALPHA_S ) alpha_s = input;
      if( input_keys[i] == UMAMI_IN_RANDOM_HELICITY ) random_helicity = input;
      if( input_keys[i] == UMAMI_IN_RANDOM_DIAGRAM ) random_diagram = input;
      if( input_keys[i] == UMAMI_IN_HELICITY_INDEX ) helicity_in = static_cast<const int*>( inputs[i] );
    }
    if( !momenta || !alpha_s ) return UMAMI_ERROR_MISSING_INPUT;
    for( std::size_t i = offset; helicity_in && i < offset + count; ++i )
      if( helicity_in[i] < 0 || helicity_in[i] >= LOOP_NCOMB ) return UMAMI_ERROR;
    double* m2_out = nullptr;
    int *color_out = nullptr, *helicity_out = nullptr, *diagram_out = nullptr;
    for( std::size_t i = 0; i < output_count; ++i )
      switch( output_keys[i] )
      {
        case UMAMI_OUT_MATRIX_ELEMENT: m2_out = static_cast<double*>( outputs[i] ); break;
        case UMAMI_OUT_COLOR_INDEX: color_out = static_cast<int*>( outputs[i] ); break;
        case UMAMI_OUT_HELICITY_INDEX: helicity_out = static_cast<int*>( outputs[i] ); break;
        case UMAMI_OUT_DIAGRAM_INDEX: diagram_out = static_cast<int*>( outputs[i] ); break;
        default: return UMAMI_ERROR_UNSUPPORTED_OUTPUT;
      }
    return guarded( [&] {
      const std::size_t capacity = std::min( count, max_batch );
      std::vector<double> points( 4 * nexternal * capacity ), rows( LOOP_NROWS * capacity );
      std::vector<int> statuses( capacity ), helicity_rows( helicity_in ? capacity : 0 );
      for( std::size_t start = 0; start < count; start += max_batch )
      {
        const std::size_t size = std::min( max_batch, count - start ), first = offset + start;
        for( std::size_t i = 0; i < size; ++i )
          for( int leg = 0; leg < nexternal; ++leg )
            for( int mu = 0; mu < 4; ++mu ) points[4 * ( nexternal * i + leg ) + mu] = momenta[stride * ( nexternal * mu + leg ) + first + i];
        Instance& instance = *static_cast<Instance*>( handle );
        for( std::size_t i = 0; i < helicity_rows.size() && i < size; ++i )
        {
          const int* found = std::find( std::begin( loop_row_helicities ), std::end( loop_row_helicities ), helicity_in[first + i] );
          helicity_rows[i] = found == std::end( loop_row_helicities ) ? -1 : static_cast<int>( found - loop_row_helicities );
        }
        instance.evaluate( size, points.data(), alpha_s + first, helicity_in ? helicity_rows.data() : nullptr, rows.data(), statuses.data() );
        for( std::size_t i = 0; i < size; ++i )
        {
          status_counts[statuses[i]]++;
          const double* row = &rows[LOOP_NROWS * i];
          const bool failed = statuses[i] == LOOP_FAILED;
          double sum = 0;
          for( int helicity = 0; helicity < LOOP_NROWS && !failed; ++helicity ) sum += row[helicity];
          const std::size_t event = first + i;
          if( m2_out ) m2_out[event] = sum;
          if( color_out ) color_out[event] = 0;
          if( helicity_out && helicity_in )
            helicity_out[event] = helicity_in[event];
          else if( helicity_out )
          {
            const int chosen = draw( failed ? 0 : LOOP_NROWS, random_helicity ? random_helicity[event] : 0.5, [&]( int h ) { return std::abs( row[h] ); } );
            helicity_out[event] = loop_row_helicities[std::max( chosen, 0 )];
          }
          if( diagram_out ) diagram_out[event] = instance.draw_diagram( &points[4 * nexternal * i], random_diagram ? random_diagram[event] : 0.5 );
        }
      }
      return UMAMI_SUCCESS;
    } );
  }

  UmamiStatus umami_free( UmamiHandle handle )
  {
    delete static_cast<Instance*>( handle );
    return UMAMI_SUCCESS;
  }
}

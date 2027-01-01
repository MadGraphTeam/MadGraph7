// Copyright (C) 2026 UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//==========================================================================
//
// The check program of a one-loop process of `output standalone`: it evaluates
// the C++ virtual of its directory through the UMAMI interface (umami.h, the
// keys and options in backend/common/LoopUmami.h).
//
//   * matrix (default): the phase-space point of the 'check' program of the
//     Fortran output (standalone_fortran) at the same energy, or the points of
//     a file: the Born, the finite part and the poles of the virtual, its
//     accuracy and return code, for each flavour.
//   * perf: the time per event for several numbers of events per call, for the
//     sum over the helicities and for one helicity, with its parts.
//
//==========================================================================

#include "LoopProcess.h" // the process: generated beside this file
#include "rambo.h"
#include "read_slha.h"
#include "umami.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

extern "C" const char* madmatrix_loop_error( UmamiHandle handle );

namespace
{
  using namespace madmatrix::loop_process; // name, ninitial, nexternal, nflavours, flavours

  const char* const card = "../../Cards/param_card.dat";
  typedef std::array<std::array<double, 4>, nexternal> Point; // (E, px, py, pz) of each leg

  struct Options
  {
    bool perf = false, verbose = false, per_call_given = false;
    double energy = 1000.;
    double energy_max = -1.; // the points are spread up to this energy, if it is larger
    double scale = -1.;     // the renormalisation scale, the energy of the point if not positive
    double threshold = -1.; // the stability threshold, the card's if not positive
    int flavour = -1;       // all of them (matrix), the first one (perf)
    int helicity = -1;      // the sum
    int events = 0, repeat = 5;
    std::vector<int> per_call = { 1, 2, 4, 8, 16, 32 };
    std::string momenta, dump, dump_momenta;
  };

  int usage( const char* argv0, const int ret )
  {
    ( ret ? std::cerr : std::cout )
      << "Usage:\n"
      << "  " << argv0 << " [matrix] [options] [<energy>]\n"
      << "  " << argv0 << " perf [options] [<energy>]\n"
      << "\n"
      << "matrix (default) evaluates one phase-space point, the one of the check program of the\n"
      << "tree-level output at the same energy (default 1000 GeV, twice the sum of the masses if\n"
      << "that is larger), for each flavour. perf measures the time per event.\n"
      << "\n"
      << "Options:\n"
      << "  --energy <GeV>         the centre-of-mass energy, as <energy>\n"
      << "  --energy-max <GeV>     spread the energies of the points from <energy> to this one: points at\n"
      << "                         one energy share scalar integrals, which NinjaRS and TIRust keep\n"
      << "  --scale <GeV>          the renormalisation scale (default: the energy of the point)\n"
      << "  --threshold <x>        the largest accuracy of a stable point, which else goes to the\n"
      << "                         quadruple precision (default: MLStabThres of MadLoopParams.dat)\n"
      << "  --flavor <i>           one flavour, from 0 (default: all of them; perf: 0)\n"
      << "  --helicity <i>         one helicity configuration, from 0 (default: their sum)\n"
      << "  --momenta <file>       the points of a file of raw doubles, E px py pz for each leg of\n"
      << "                         each event (perf repeats them if it needs more)\n"
      << "  --dump <file>          (matrix) write the results of every event and flavour, raw doubles:\n"
      << "                         return code, Born, then for each squared order (the finite part, the\n"
      << "                         single pole, the double pole), then the accuracies, the sum's first\n"
      << "  --dump-momenta <file>  write the points, raw doubles\n"
      << "  --events <n>           (perf) the number of events of a measurement (default: about half a\n"
      << "                         second of them; matrix: evaluate the first <n> points drawn)\n"
      << "  --events-per-call <l>  (perf) the numbers of events in a call, default 1,2,4,8,16,32\n"
      << "                         (matrix: the first one, default 1024)\n"
      << "  --repeat <n>           (perf) measurements, of which the median is given (default 5)\n"
      << "  -v, --verbose          the accuracies of each squared order\n"
      << "\n"
      << "The parameters are read in " << card << ", the options of the reduction in\n"
      << "../../Cards/MadLoopParams.dat.\n";
    return ret;
  }

  // the value of a command-line option, a number to its last character
  double number( const std::string& option, const std::string& text )
  {
    char* end = nullptr;
    const double value = std::strtod( text.c_str(), &end );
    if( text.empty() || *end != '\0' ) throw std::runtime_error( "not a number for " + option + ": '" + text + "'" );
    return value;
  }
  int integer( const std::string& option, const std::string& text, const int smallest )
  {
    const double value = number( option, text );
    if( value != std::floor( value ) || value < smallest || value > 1e9 )
      throw std::runtime_error( "not an integer from " + std::to_string( smallest ) + " for " + option + ": '" + text + "'" );
    return int( value );
  }

  Options parse( int argc, char** argv )
  {
    Options o;
    for( int i = 1; i < argc; i++ )
    {
      const std::string a = argv[i];
      const auto next = [&]() -> std::string {
        if( i + 1 >= argc ) throw std::runtime_error( "no value for " + a );
        return argv[++i];
      };
      if( i == 1 && ( a == "matrix" || a == "perf" ) )
        o.perf = a == "perf";
      else if( a == "-v" || a == "--verbose" )
        o.verbose = true;
      else if( a == "--energy" )
        o.energy = number( a, next() );
      else if( a == "--energy-max" )
        o.energy_max = number( a, next() );
      else if( a == "--scale" )
        o.scale = number( a, next() );
      else if( a == "--threshold" )
        o.threshold = number( a, next() );
      else if( a == "--flavor" )
        o.flavour = integer( a, next(), 0 );
      else if( a == "--helicity" )
        o.helicity = integer( a, next(), 0 );
      else if( a == "--events" )
        o.events = integer( a, next(), 1 );
      else if( a == "--repeat" )
        o.repeat = integer( a, next(), 1 );
      else if( a == "--momenta" )
        o.momenta = next();
      else if( a == "--dump" )
        o.dump = next();
      else if( a == "--dump-momenta" )
        o.dump_momenta = next();
      else if( a == "--events-per-call" )
      {
        o.per_call.clear();
        o.per_call_given = true;
        std::stringstream list( next() );
        std::string item;
        while( std::getline( list, item, ',' ) ) o.per_call.push_back( integer( a, item, 1 ) );
        if( o.per_call.empty() ) throw std::runtime_error( "no value for " + a );
      }
      else if( a[0] != '-' )
        o.energy = number( "the energy", a );
      else
        throw std::runtime_error( "unknown option " + a );
    }
    if( !( o.energy > 0 ) ) throw std::runtime_error( "the energy must be positive" );
    if( o.flavour >= nflavours ) throw std::runtime_error( "the process has " + std::to_string( nflavours ) + " flavour(s), from 0" );
    return o;
  }

  // The library: one instance, its metadata, and calls that stop the program on an error
  class Library
  {
  public:
    int ncomb = 0, nsqso = 0;
    std::vector<std::vector<int>> powers; // of each squared order
    std::vector<std::string> orders;      // the names of the couplings
    std::vector<bool> selected;
    std::vector<int> helicities;
    std::vector<double> masses;

    explicit Library( const Options& o )
    {
      if( umami_initialize( &m_handle, card ) != UMAMI_SUCCESS ) throw std::runtime_error( "umami_initialize failed" );
      int npar = 0;
      meta( UMAMI_META_PARTICLE_COUNT, &npar );
      if( npar != nexternal ) throw std::runtime_error( "the library has " + std::to_string( npar ) + " legs, LoopProcess.h another number" );
      meta( UMAMI_META_HELICITY_COUNT, &ncomb );
      meta( UMAMI_META_SQUARED_ORDER_COUNT, &nsqso );
      helicities.resize( ncomb * nexternal );
      meta( UMAMI_META_HELICITIES, helicities.data() );
      masses.resize( nexternal );
      meta( UMAMI_META_MASSES, masses.data() );
      const char* names = nullptr;
      meta( UMAMI_META_COUPLING_NAMES, &names );
      std::stringstream list( names );
      for( std::string item; std::getline( list, item, ',' ); ) orders.push_back( item );
      std::vector<int> flat( nsqso * std::max<std::size_t>( 1, orders.size() ) );
      meta( UMAMI_META_SQUARED_ORDER_POWERS, flat.data() );
      std::vector<char> chosen( nsqso * sizeof( bool ) );
      meta( UMAMI_META_SQUARED_ORDER_SELECTED, chosen.data() );
      for( int s = 0; s < nsqso; s++ )
      {
        powers.emplace_back();
        for( std::size_t c = 0; c < orders.size(); c++ ) powers.back().push_back( flat[s + nsqso * c] );
        selected.push_back( reinterpret_cast<const bool*>( chosen.data() )[s] );
      }
      if( o.helicity >= ncomb ) throw std::runtime_error( "the process has " + std::to_string( ncomb ) + " helicity configurations, from 0" );
      if( o.threshold > 0 ) set( "umami:loop_threshold", o.threshold );
    }
    ~Library() { umami_free( m_handle ); }
    Library( const Library& ) = delete;
    Library& operator=( const Library& ) = delete;

    void set( const char* parameter, const double value )
    {
      if( umami_set_parameter( m_handle, parameter, value, 0. ) != UMAMI_SUCCESS )
        throw std::runtime_error( std::string( "the library refuses the parameter " ) + parameter );
    }
    bool get( const std::string& parameter, double& value ) { return umami_get_parameter( m_handle, parameter.c_str(), &value, nullptr ) == UMAMI_SUCCESS; }
    double get( const std::string& parameter )
    {
      double value = 0;
      if( !get( parameter, value ) ) throw std::runtime_error( "the library has no parameter " + parameter );
      return value;
    }

    // the name of the reduction library number of MLReductionLib
    static std::string reduction( const int number )
    {
      static const std::map<int, std::string> names = { { 1, "CutTools" }, { 6, "Ninja" }, { 7, "COLLIER" }, { 8, "NinjaRS" }, { 9, "TIRust" } };
      const auto found = names.find( number );
      return found == names.end() ? "library " + std::to_string( number ) : found->second;
    }
    // the libraries that the calls try, in their order (after a call)
    std::string reductions()
    {
      std::string text;
      double value = 0;
      for( int k = 1; get( "umami:loop_library:" + std::to_string( k ), value ); k++ ) text += ( k > 1 ? ", " : "" ) + reduction( int( value ) );
      return text;
    }

    // The results of a run of events
    struct Results
    {
      std::vector<double> loop, accuracy, born; // [events] for each [order + nsqso * pole] and [order]
      std::vector<int> code;
    };

    // events events in calls of per_call events, on the points in turn; helicity: -1 for the sum
    void run( const std::vector<double>& momenta, const std::vector<double>& scales, const int flavour, const int helicity,
              const int per_call, Results& r, const bool with_born )
    {
      const std::size_t n = scales.size();
      r.loop.resize( 3 * nsqso * n );
      r.accuracy.resize( ( nsqso + 1 ) * n );
      r.born.resize( n );
      r.code.resize( n );
      const std::vector<unsigned int> flavours_in( n, flavour );
      const std::vector<int> helicities_in( n, helicity );
      const UmamiInputKey in[] = { UMAMI_IN_MOMENTA, UMAMI_IN_SCALE, UMAMI_IN_FLAVOR_INDEX, UMAMI_IN_HELICITY_INDEX };
      const void* inputs[] = { momenta.data(), scales.data(), flavours_in.data(), helicities_in.data() };
      const UmamiOutputKey out[] = { UMAMI_OUT_LOOP, UMAMI_OUT_LOOP_ACCURACY, UMAMI_OUT_LOOP_RETURN_CODE, UMAMI_OUT_MATRIX_ELEMENT };
      void* outputs[] = { r.loop.data(), r.accuracy.data(), r.code.data(), r.born.data() };
      for( std::size_t first = 0; first < n; first += per_call )
        if( umami_matrix_element( m_handle, std::min<std::size_t>( per_call, n - first ), n, first, 4, in, inputs, with_born ? 4 : 3, out, outputs ) !=
            UMAMI_SUCCESS )
          throw std::runtime_error( std::string( "umami_matrix_element failed: " ) + madmatrix_loop_error( m_handle ) );
    }

  private:
    void meta( const UmamiMetaKey key, void* result )
    {
      if( umami_get_meta( key, result ) != UMAMI_SUCCESS ) throw std::runtime_error( "umami_get_meta failed for key " + std::to_string( int( key ) ) );
    }
    UmamiHandle m_handle = nullptr;
  };

  // The first n points of the classic RAMBO: the first one is that of check_sa.cc and of the first
  // evaluation of the 'check' program of the Fortran output
  std::vector<Point> generate( const int n, double energy, const double energy_max, const std::vector<double>& masses )
  {
    double total = 0;
    for( const double m: masses ) total += m;
    if( ninitial == 1 )
      energy = masses[0];
    else
      energy = std::max( energy, 2 * total );
    std::vector<Point> points( n );
    if( ninitial == 2 && nexternal == 3 )
    {
      // two particles to one: the energy is its mass
      const double m1 = masses[0], m2 = masses[1], m3 = masses[2];
      if( !( m3 > m1 + m2 ) ) throw std::runtime_error( "no phase space for this 2 > 1 process" );
      const double e1 = ( m3 * m3 + m1 * m1 - m2 * m2 ) / ( 2 * m3 ), p = std::sqrt( e1 * e1 - m1 * m1 );
      Point one{};
      one[0] = { e1, 0., 0., p };
      one[1] = { m3 - e1, 0., 0., -p };
      one[2] = { m3, 0., 0., 0. };
      std::fill( points.begin(), points.end(), one );
      return points;
    }
    rambo::Random random;
    random.rmarin( 1802, 9373 );
    const auto draw = [&random]( int ) {
      double r = random.ranmar();
      while( r <= 1e-16 ) r = random.ranmar();
      return r;
    };
    const double spread = ninitial == 1 ? 0. : std::max( 0., energy_max - energy );
    for( int e = 0; e < n; e++ )
    {
      Point& point = points[e];
      double weight = 0;
      // the energies are even over the interval, and those of neighbours far from each other
      const double sqrts = energy + spread * std::fmod( e * 0.6180339887498949, 1. );
      const std::vector<std::vector<double>> p = rambo::get_momenta( ninitial, sqrts, masses, weight, draw );
      for( int i = 0; i < nexternal; i++ )
        for( int k = 0; k < 4; k++ ) point[i][k] = p[i][k];
    }
    return points;
  }

  std::vector<Point> read( const std::string& path )
  {
    static_assert( sizeof( Point ) == 4 * nexternal * sizeof( double ), "Point must be contiguous doubles" );
    std::ifstream in( path, std::ios::binary );
    if( !in ) throw std::runtime_error( "cannot open " + path );
    std::vector<Point> points;
    Point point;
    while( in.read( reinterpret_cast<char*>( &point ), sizeof( Point ) ) ) points.push_back( point );
    if( points.empty() || in.gcount() != 0 )
      throw std::runtime_error( path + " is not a whole number of points of " + std::to_string( nexternal ) + " momenta" );
    return points;
  }

  std::ofstream create( const std::string& path )
  {
    std::ofstream out( path, std::ios::binary );
    if( !out ) throw std::runtime_error( "cannot write " + path );
    return out;
  }

  // UMAMI's layout of n events, the points in turn, and their scales
  void layout( const std::vector<Point>& points, const std::size_t n, const double scale, std::vector<double>& momenta, std::vector<double>& scales )
  {
    momenta.resize( 4 * nexternal * n );
    scales.resize( n );
    for( std::size_t e = 0; e < n; e++ )
    {
      const Point& p = points[e % points.size()];
      double total[4] = { 0., 0., 0., 0. };
      for( int i = 0; i < nexternal; i++ )
        for( int k = 0; k < 4; k++ )
        {
          momenta[n * ( nexternal * k + i ) + e] = p[i][k];
          if( i < ninitial ) total[k] += p[i][k];
        }
      scales[e] = scale > 0 ? scale : std::sqrt( std::abs( total[0] * total[0] - total[1] * total[1] - total[2] * total[2] - total[3] * total[3] ) );
    }
  }

  std::string flavourText( const int f )
  {
    std::string text;
    for( int i = 0; i < nexternal; i++ ) text += ( i == ninitial ? " > " : i ? " " : "" ) + std::to_string( flavours[f][i] );
    return text;
  }

  std::string orderText( const Library& lib, const int s )
  {
    std::string text;
    for( std::size_t c = 0; c < lib.orders.size(); c++ ) text += ( c ? " " : "" ) + lib.orders[c] + "=" + std::to_string( lib.powers[s][c] );
    return text;
  }

  // MadLoop's return code, 100 H + 10 T + U (loop_optimized/check_sa.inc)
  std::string codeText( const int code )
  {
    const int h = code / 100, u = code % 10;
    std::string text = h == 2   ? "stable in double precision"
                       : h == 3 ? "unstable in double precision, stable in quadruple precision"
                       : h == 4 ? "unstable in double and quadruple precision"
                                : "no accuracy (CTModeRun, or a helicity that the filter drops)";
    const std::map<int, const char*> by = { { 1, "CutTools" }, { 2, "NinjaRS" }, { 3, "TIRust" }, { 6, "Ninja" }, { 7, "COLLIER" }, { 8, "Ninja" }, { 9, "CutTools" } };
    if( h != 4 && by.count( u ) ) text += std::string( ", by " ) + by.at( u );
    return text;
  }

  double alphaS()
  {
    SLHAReader slha( card, false );
    return slha.get_block_entry( "sminputs", 3, 1.180000e-01 );
  }

  int matrix( const Options& o )
  {
    Library lib( o );
    const std::vector<Point> points = o.momenta.empty() ? generate( std::max( 1, o.events ), o.energy, o.energy_max, lib.masses ) : read( o.momenta );
    std::vector<double> momenta, scales;
    layout( points, points.size(), o.scale, momenta, scales );
    if( !o.dump_momenta.empty() ) create( o.dump_momenta ).write( reinterpret_cast<const char*>( points.data() ), points.size() * sizeof( Point ) );
    std::ofstream dump;
    if( !o.dump.empty() ) dump = create( o.dump );
    const int power = -( 2 * nexternal - 8 );
    const double ao2pi = alphaS() / ( 2 * 3.14159265358979323846 );
    const std::string line( 79, '-' );
    std::cout << "Process: " << name << std::endl;
    std::vector<Library::Results> results( nflavours );
    // (the results of every flavour before the text: the set-up of the filters may print)
    for( int f = 0; f < nflavours; f++ )
      if( o.flavour < 0 || o.flavour == f ) lib.run( momenta, scales, f, o.helicity, o.per_call_given ? o.per_call.front() : 1024, results[f], true );
    std::cout << "Reduction libraries, in their order: " << lib.reductions() << std::endl;
    std::cout << std::scientific;
    const std::size_t n = points.size();
    for( std::size_t e = 0; e < n; e++ )
    {
      // a dump is for many points: only the first one is printed then
      if( e == 0 || o.dump.empty() )
      {
        std::cout << "Phase space point" << ( n > 1 ? " " + std::to_string( e + 1 ) : "" ) << ":" << std::endl
                  << line << std::endl
                  << " n        E             px             py              pz" << std::endl
                  << std::setprecision( 7 );
        for( int i = 0; i < nexternal; i++ )
        {
          std::cout << std::setw( 2 ) << i + 1;
          for( int k = 0; k < 4; k++ ) std::cout << std::setw( 16 ) << points[e][i][k];
          std::cout << std::endl;
        }
        std::cout << line << std::endl
                  << "Renormalisation scale = " << scales[e] << " GeV, alpha_s/(2 pi) = " << ao2pi << std::endl;
      }
      for( int f = 0; f < nflavours; f++ )
      {
        if( o.flavour >= 0 && o.flavour != f ) continue;
        const Library::Results& r = results[f];
        const auto loop = [&]( const int s, const int k ) { return r.loop[( s + lib.nsqso * k ) * n + e]; };
        const double born = r.born[e];
        if( dump.is_open() )
        {
          std::vector<double> row = { double( r.code[e] ), born };
          for( int s = 0; s < lib.nsqso; s++ )
            for( int k = 0; k < 3; k++ ) row.push_back( loop( s, k ) );
          for( int s = 0; s <= lib.nsqso; s++ ) row.push_back( r.accuracy[s * n + e] );
          dump.write( reinterpret_cast<const char*>( row.data() ), row.size() * sizeof( double ) );
          if( e > 0 ) continue;
        }
        double sum[3] = { 0., 0., 0. };
        for( int s = 0; s < lib.nsqso; s++ )
          if( lib.selected[s] )
            for( int k = 0; k < 3; k++ ) sum[k] += loop( s, k );
        std::cout << line << std::endl << "Flavour " << f << ": " << flavourText( f );
        if( o.helicity >= 0 )
        {
          std::cout << ", helicity " << o.helicity << " (";
          for( int i = 0; i < nexternal; i++ ) std::cout << ( i ? " " : "" ) << lib.helicities[o.helicity * nexternal + i];
          std::cout << ")";
        }
        std::cout << std::endl << std::setprecision( 16 );
        std::cout << "Matrix element born   = " << std::setw( 23 ) << born << " GeV^" << power << std::endl
                  << "Matrix element finite = " << std::setw( 23 ) << sum[0] << " GeV^" << power << std::endl
                  << "Matrix element 1eps   = " << std::setw( 23 ) << sum[1] << " GeV^" << power << std::endl
                  << "Matrix element 2eps   = " << std::setw( 23 ) << sum[2] << " GeV^" << power << std::endl;
        if( born != 0 )
          std::cout << "finite / (born*ao2pi) = " << std::setw( 23 ) << sum[0] / born / ao2pi << std::endl
                    << "1eps   / (born*ao2pi) = " << std::setw( 23 ) << sum[1] / born / ao2pi << std::endl
                    << "2eps   / (born*ao2pi) = " << std::setw( 23 ) << sum[2] / born / ao2pi << std::endl;
        if( lib.nsqso > 1 )
          for( int s = 0; s < lib.nsqso; s++ )
          {
            std::cout << "  " << orderText( lib, s ) << ( lib.selected[s] ? "" : " (not in the sum)" ) << ": finite " << loop( s, 0 ) << ", 1eps "
                      << loop( s, 1 ) << ", 2eps " << loop( s, 2 );
            if( o.verbose ) std::cout << std::setprecision( 1 ) << ", accuracy " << r.accuracy[( s + 1 ) * n + e] << std::setprecision( 16 );
            std::cout << std::endl;
          }
        std::cout << std::setprecision( 1 ) << "Relative accuracy     = " << r.accuracy[e] << std::endl
                  << "MadLoop return code   = " << r.code[e] << ": " << codeText( r.code[e] ) << std::endl;
      }
      if( e == 0 || o.dump.empty() ) std::cout << line << std::endl;
    }
    return 0;
  }

  double seconds()
  {
    return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count();
  }

  double median( std::vector<double> v )
  {
    std::sort( v.begin(), v.end() );
    const std::size_t n = v.size();
    return n % 2 ? v[n / 2] : ( v[n / 2 - 1] + v[n / 2] ) / 2;
  }

  // the helicity configuration with the largest virtual at the first point, for the measurement of one
  int largestHelicity( Library& lib, const std::vector<double>& momenta, const std::vector<double>& scales, const int flavour )
  {
    int best = 0;
    double largest = -1;
    for( int h = 0; h < lib.ncomb; h++ )
    {
      Library::Results r;
      lib.run( momenta, scales, flavour, h, 1, r, false );
      double sum = 0;
      for( int s = 0; s < lib.nsqso; s++ )
        if( lib.selected[s] ) sum += r.loop[s];
      if( std::abs( sum ) > largest )
      {
        largest = std::abs( sum );
        best = h;
      }
    }
    return best;
  }

  int perf( const Options& o )
  {
    Library lib( o );
    const int flavour = std::max( 0, o.flavour );
    std::vector<Point> points = o.momenta.empty() ? generate( std::max( 256, o.events ), o.energy, o.energy_max, lib.masses ) : read( o.momenta );
    if( !o.dump_momenta.empty() ) create( o.dump_momenta ).write( reinterpret_cast<const char*>( points.data() ), points.size() * sizeof( Point ) );
    std::vector<double> momenta, scales;
    Library::Results r;
    // the set-up of the filters and the first calls of the libraries are not measured
    layout( points, 1, o.scale, momenta, scales );
    for( int k = 0; k < 12; k++ ) lib.run( momenta, scales, flavour, -1, 1, r, false );
    const int one = o.helicity >= 0 ? o.helicity : largestHelicity( lib, momenta, scales, flavour );
    std::cout << "Process: " << name << std::endl
              << "Flavour " << flavour << ": " << flavourText( flavour ) << std::endl
              << "Reduction libraries, in their order: " << lib.reductions() << std::endl
              << "Time per event in microseconds, the median of " << o.repeat << " measurements on one thread." << std::endl
              << "kernel: the numerators and the Born; reduction: the calls of the reduction libraries in double" << std::endl
              << "precision, with their scalar integrals; rescue: the points in quadruple precision; glue: the rest." << std::endl
              << "The parts come from measurements of their own, scaled to the total; unstable: % of the events." << std::endl;
    for( int mode = o.helicity >= 0 ? 1 : 0; mode < 2; mode++ )
    {
      const int helicity = mode == 0 ? -1 : one;
      if( mode == 0 )
        std::cout << std::endl << "Sum over the helicities" << std::endl;
      else
      {
        std::cout << std::endl << "Helicity " << one << " (";
        for( int i = 0; i < nexternal; i++ ) std::cout << ( i ? " " : "" ) << lib.helicities[one * nexternal + i];
        std::cout << ")" << std::endl;
      }
      std::cout << std::setw( 12 ) << "events/call" << std::setw( 9 ) << "events" << std::setw( 12 ) << "total" << std::setw( 12 ) << "kernel" << std::setw( 12 )
                << "reduction" << std::setw( 12 ) << "rescue" << std::setw( 12 ) << "glue" << std::setw( 10 ) << "spread %" << std::setw( 12 ) << "unstable %"
                << std::endl;
      for( const int per_call: o.per_call )
      {
        std::size_t n = o.events;
        if( n == 0 )
        {
          // about half a second
          layout( points, std::max( per_call, 8 ), o.scale, momenta, scales );
          const double start = seconds();
          lib.run( momenta, scales, flavour, helicity, per_call, r, false );
          const double each = ( seconds() - start ) / double( scales.size() );
          n = std::size_t( std::min( 1e6, std::max( 1., 0.5 / each ) ) );
        }
        n = ( n + per_call - 1 ) / per_call * per_call; // whole calls
        layout( points, n, o.scale, momenta, scales );
        std::vector<double> total, timed, kernel, reduction, rescue;
        for( int k = 0; k < o.repeat; k++ )
        {
          double start = seconds();
          lib.run( momenta, scales, flavour, helicity, per_call, r, false );
          total.push_back( seconds() - start );
          lib.set( "umami:loop_timers", 1 );
          start = seconds();
          lib.run( momenta, scales, flavour, helicity, per_call, r, false );
          timed.push_back( seconds() - start );
          kernel.push_back( lib.get( "umami:loop_time_kernel" ) );
          reduction.push_back( lib.get( "umami:loop_time_reduction" ) );
          rescue.push_back( lib.get( "umami:loop_time_rescue" ) );
          lib.set( "umami:loop_timers", 0 );
        }
        const double t = median( total ), part = t / median( timed );
        const double a = median( kernel ) * part, b = median( reduction ) * part, c = median( rescue ) * part;
        int unstable = 0;
        for( const int code: r.code ) unstable += code / 100 >= 3;
        const auto us = [n]( const double s ) { return s / double( n ) * 1e6; };
        const auto range = std::minmax_element( total.begin(), total.end() );
        std::cout << std::fixed << std::setprecision( 2 ) << std::setw( 12 ) << per_call << std::setw( 9 ) << n << std::setw( 12 ) << us( t )
                  << std::setw( 12 ) << us( a ) << std::setw( 12 ) << us( b ) << std::setw( 12 ) << us( c ) << std::setw( 12 ) << us( t - a - b - c )
                  << std::setw( 10 ) << 100 * ( *range.second - *range.first ) / t << std::setw( 12 ) << 100. * unstable / double( n ) << std::endl;
      }
    }
    return 0;
  }
}

int main( int argc, char** argv )
{
  for( int i = 1; i < argc; i++ )
    if( !std::strcmp( argv[i], "-h" ) || !std::strcmp( argv[i], "--help" ) ) return usage( argv[0], 0 );
  Options options;
  try
  {
    options = parse( argc, argv );
  }
  catch( const std::exception& error )
  {
    std::cerr << "ERROR! " << error.what() << std::endl;
    return usage( argv[0], 1 );
  }
  try
  {
    return options.perf ? perf( options ) : matrix( options );
  }
  catch( const std::exception& error )
  {
    std::cerr << "ERROR! " << error.what() << std::endl;
    return 2;
  }
}

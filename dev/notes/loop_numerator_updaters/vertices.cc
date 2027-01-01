// time of every updater before (old.inc) and after (new.inc), ns per event; the inputs are random numbers
#include "LoopHelAmps_loop_sm.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>
using namespace madmatrix;
namespace oldv {
#include "old.inc"
}
namespace newv {
#include "new.inc"
}
static void fill( cxtype_sv* p, int n ) { double* d = reinterpret_cast<double*>( p ); for( size_t i = 0; i < n * sizeof( cxtype_sv ) / 8; i++ ) d[i] = 2. * drand48() - 1.; }
template<class F, class G>
static void compare( const char* name, int ra, F f, G g, int n )
{
  using clock = std::chrono::steady_clock;
  std::vector<double> t1, t2;
  for( int r = 0; r < 15; r++ )
  {
    auto a = clock::now();
    for( int k = 0; k < n; k++ ) { f(); asm volatile( "" ::: "memory" ); }
    auto b = clock::now();
    for( int k = 0; k < n; k++ ) { g(); asm volatile( "" ::: "memory" ); }
    auto c = clock::now();
    t1.push_back( std::chrono::duration<double, std::nano>( b - a ).count() / n );
    t2.push_back( std::chrono::duration<double, std::nano>( c - b ).count() / n );
  }
  std::sort( t1.begin(), t1.end() ); std::sort( t2.begin(), t2.end() );
  const int L = sizeof( fptype_sv ) / 8;
  std::printf( "%-26s rank %d %8.1f -> %8.1f  x%.2f\n", name, ra, t1[7] / L, t2[7] / L, t1[7] / t2[7] );
}
static cxtype_sv A[4 * 70 * 4], B[80], W[4 * 126 * 4];
static fptype_sv P[4];
#define ONE( R, RA ) \
  compare( #R "_UPDATE", RA, [&] { oldv::R##_UPDATE<RA, 4>( A, B, W ); }, [&] { newv::R##_UPDATE<RA, 4>( A, B, P, M, W ); }, 20000 / loop::ncoef( RA ) ); \
  compare( #R "_TERMINAL", RA, [&] { oldv::R##_TERMINAL<RA>( A, B, W ); }, [&] { newv::R##_TERMINAL<RA>( A, B, P, M, W ); }, 60000 / loop::ncoef( RA ) );
#define ALL( R ) ONE( R, 1 ) ONE( R, 2 ) ONE( R, 3 )
int main()
{
  fill( A, 4 * 70 * 4 ); fill( B, 80 );
  for( auto& x: P ) x = fptype_sv{} + 300. * drand48();
  for( const double mass: { 173., 0. } )
  {
    volatile double m = mass; const double M = m;
    std::printf( "mass %g, %d lanes, ns per event\n", mass, int( sizeof( fptype_sv ) / 8 ) );
    ALL( FFV1L2_1 ) ALL( FFV1L1_2 ) ALL( FFV1L3_1 ) ALL( FFV1L3_2 )
    if( mass == 0 ) { ALL( FFV1L1P0_3 ) ALL( FFV1L2P0_3 ) ALL( VVV1L2P0_1 ) ALL( VVVV1L2P0_1 ) ALL( VVVV3L2P0_1 ) }
  }
}

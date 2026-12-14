// mecheck: evaluate |M|^2 of one madmatrix UMAMI library (CPU or CUDA) on
// deterministic massless RAMBO points; print the first points and time batches.
// usage: mecheck <lib.so> <param_card> <nevt> <nrep> <nprint> [flavor]
#include <cuda_runtime.h>
#include <dlfcn.h>
#include <array>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "umami.h"

typedef UmamiStatus ( *get_meta_t )( UmamiMetaKey, void* );
typedef UmamiStatus ( *init_t )( UmamiHandle*, const char* );
typedef UmamiStatus ( *me_t )( UmamiHandle, size_t, size_t, size_t, size_t, const UmamiInputKey*, const void* const*, size_t, const UmamiOutputKey*, void* const* );

// RAMBO (massless), 2 -> n at sqrt(s) = E in the partonic CM frame
static void rambo( int nf, double E, std::mt19937_64& rng, std::vector<std::array<double, 4>>& p )
{
  std::uniform_real_distribution<double> u( 0., 1. );
  p.assign( nf + 2, { 0, 0, 0, 0 } );
  p[0] = { E / 2, 0, 0, E / 2 };
  p[1] = { E / 2, 0, 0, -E / 2 };
  std::vector<std::array<double, 4>> q( nf );
  double R[4] = { 0, 0, 0, 0 };
  for( int i = 0; i < nf; i++ )
  {
    double c = 2 * u( rng ) - 1, s = std::sqrt( 1 - c * c ), f = 2 * M_PI * u( rng );
    double e = -std::log( u( rng ) * u( rng ) );
    q[i] = { e, e * s * std::cos( f ), e * s * std::sin( f ), e * c };
    for( int k = 0; k < 4; k++ ) R[k] += q[i][k];
  }
  double Rm = std::sqrt( R[0] * R[0] - R[1] * R[1] - R[2] * R[2] - R[3] * R[3] );
  double b[3] = { -R[1] / Rm, -R[2] / Rm, -R[3] / Rm };
  double g = R[0] / Rm, a = 1. / ( 1. + g ), x = E / Rm;
  for( int i = 0; i < nf; i++ )
  {
    double bq = b[0] * q[i][1] + b[1] * q[i][2] + b[2] * q[i][3];
    p[i + 2][0] = x * ( g * q[i][0] + bq );
    for( int k = 1; k < 4; k++ ) p[i + 2][k] = x * ( q[i][k] + b[k - 1] * q[i][0] + a * bq * b[k - 1] );
  }
}

int main( int argc, char** argv )
{
  if( argc < 6 ) { fprintf( stderr, "usage: mecheck lib param_card nevt nrep nprint [flavor]\n" ); return 1; }
  setvbuf( stdout, nullptr, _IONBF, 0 );
  if( const char* st = getenv( "MECHECK_STACK" ) )
  {
    cudaError_t e = cudaDeviceSetLimit( cudaLimitStackSize, atol( st ) );
    size_t got = 0; cudaDeviceGetLimit( &got, cudaLimitStackSize );
    printf( "stack limit set to %zu (%s)\n", got, cudaGetErrorString( e ) );
  }
  void* h = dlopen( argv[1], RTLD_NOW | RTLD_LOCAL );
  if( !h ) { fprintf( stderr, "dlopen: %s\n", dlerror() ); return 1; }
  auto get_meta = (get_meta_t)dlsym( h, "umami_get_meta" );
  auto init = (init_t)dlsym( h, "umami_initialize" );
  auto me = (me_t)dlsym( h, "umami_matrix_element" );
  const size_t nevt = atol( argv[3] );
  const int nrep = atoi( argv[4] ), nprint = atoi( argv[5] );
  const int flavor = argc > 6 ? atoi( argv[6] ) : 0;
  UmamiDevice dev;
  int npar = 0;
  get_meta( UMAMI_META_DEVICE, &dev );
  get_meta( UMAMI_META_PARTICLE_COUNT, &npar );
  UmamiHandle uh;
  if( init( &uh, argv[2] ) != UMAMI_SUCCESS ) { fprintf( stderr, "init failed\n" ); return 1; }
  std::mt19937_64 rng( 12345 );
  std::vector<double> mom( 4 * npar * nevt ), as( nevt, 0.118 ), mes( nevt );
  std::vector<int> flv( nevt, flavor );
  std::vector<std::array<double, 4>> p;
  for( size_t ievt = 0; ievt < nevt; ievt++ )
  {
    rambo( npar - 2, 1000., rng, p );
    for( int ip4 = 0; ip4 < 4; ip4++ )
      for( int ipar = 0; ipar < npar; ipar++ ) mom[(size_t)ip4 * npar * nevt + ipar * nevt + ievt] = p[ipar][ip4];
  }
  const bool gpu = ( dev == UMAMI_DEVICE_CUDA );
  const void* in[3];
  void* out[1];
  double *dmom = nullptr, *das = nullptr, *dme = nullptr;
  int* dflv = nullptr;
  if( gpu )
  {
    cudaMalloc( &dmom, mom.size() * 8 ); cudaMalloc( &das, nevt * 8 ); cudaMalloc( &dme, nevt * 8 ); cudaMalloc( &dflv, nevt * 4 );
    cudaMemcpy( dmom, mom.data(), mom.size() * 8, cudaMemcpyHostToDevice );
    cudaMemcpy( das, as.data(), nevt * 8, cudaMemcpyHostToDevice );
    cudaMemcpy( dflv, flv.data(), nevt * 4, cudaMemcpyHostToDevice );
    in[0] = dmom; in[1] = dflv; in[2] = das; out[0] = dme;
  }
  else
  {
    in[0] = mom.data(); in[1] = flv.data(); in[2] = as.data(); out[0] = mes.data();
  }
  UmamiInputKey ik[3] = { UMAMI_IN_MOMENTA, UMAMI_IN_FLAVOR_INDEX, UMAMI_IN_ALPHA_S };
  UmamiOutputKey ok[1] = { UMAMI_OUT_MATRIX_ELEMENT };
  double best = 1e99, sum = 0;
  for( int irep = 0; irep < nrep + 1; irep++ ) // rep 0 = warm-up (helicity filter)
  {
    auto t0 = std::chrono::steady_clock::now();
    if( me( uh, nevt, nevt, 0, 3, ik, in, 1, ok, out ) != UMAMI_SUCCESS ) { fprintf( stderr, "me failed\n" ); return 1; }
    if( gpu ) cudaDeviceSynchronize();
    double dt = std::chrono::duration<double>( std::chrono::steady_clock::now() - t0 ).count();
    if( irep > 0 ) { best = std::min( best, dt ); sum += dt; }
    else printf( "warm-up call %.3f s\n", dt );
  }
  if( gpu ) cudaMemcpy( mes.data(), dme, nevt * 8, cudaMemcpyDeviceToHost );
  cudaError_t err = gpu ? cudaGetLastError() : cudaSuccess;
  if( err != cudaSuccess ) printf( "CUDA error: %s\n", cudaGetErrorString( err ) );
  for( int i = 0; i < nprint && i < (int)nevt; i++ ) printf( "ME %d %.15e\n", i, mes[i] );
  double s = 0; int nnan = 0;
  for( size_t i = 0; i < nevt; i++ ) { if( std::isfinite( mes[i] ) ) s += mes[i]; else nnan++; }
  printf( "SUMME %.15e nonfinite %d\n", s, nnan );
  if( nrep > 0 ) printf( "TIME nevt %zu best %.4f s mean %.4f s  -> %.4e ME/s\n", nevt, best, sum / nrep, nevt / best );
  return 0;
}

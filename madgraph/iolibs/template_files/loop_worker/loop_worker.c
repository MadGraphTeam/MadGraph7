/* A process evaluating MadLoop matrix elements for the UMAMI library that
 * started it. MadLoop keeps its state in COMMON blocks, so one process serves one
 * thread. Usage (by loop_umami.cpp only): loop_worker <directory> <param_card> */
#include "loop_worker.h"

#include <string.h>

/* loop_worker_interface.f; the last argument is the hidden length of the string */
void loop_worker_init_( const char* param_card, double* masses, size_t length );
void loop_worker_point_( const double* input, const int* helicity_map, double* output );

static WorkerHeader* header;

static void prepare( int command )
{
  static double unused[WORKER_OUTPUTS];
  if( command == WORKER_WARM_UP )
    for( int i = 0; i < WORKER_WARM_UP_CALLS; ++i )
      loop_worker_point_( header->warm_up, header->helicity_map, unused );
  else if( command != WORKER_EVALUATE )
    worker_fail( "unknown command" );
}

static void evaluate( int row )
{
  const double* input = (const double*)( (char*)header + WORKER_ROWS_OFFSET );
  double* output = (double*)( input + (size_t)header->control.capacity * WORKER_INPUTS );
  loop_worker_point_( input + (size_t)row * WORKER_INPUTS, header->helicity_map, output + (size_t)row * WORKER_OUTPUTS );
}

int main( int argc, char** argv )
{
  char param_card[512];

  if( argc != 3 ) worker_fail( "started by the matrix element library only" );
  if( strlen( argv[2] ) >= sizeof( param_card ) ) worker_fail( "the param_card path is too long" );
  memset( param_card, ' ', sizeof( param_card ) );
  memcpy( param_card, argv[2], strlen( argv[2] ) );

  header = (WorkerHeader*)worker_open( argv[1], WORKER_PROTOCOL );
  if( header->control.inputs != WORKER_INPUTS || header->control.outputs != WORKER_OUTPUTS )
    worker_fail( "built for another version of the library" );
  loop_worker_init_( param_card, header->masses, sizeof( param_card ) );
  return worker_serve( &header->control, prepare, evaluate );
}

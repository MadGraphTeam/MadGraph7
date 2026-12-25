/* A process evaluating MadLoop matrix elements for the UMAMI library that
 * started it. MadLoop keeps its state in COMMON blocks, so one process serves one
 * thread. Usage (by loop_umami.cpp only): loop_worker <directory> <param_card> */
#include "loop_worker.h"

#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

/* loop_worker_interface.f; the last argument is the hidden length of the string */
void loop_worker_init_( const char* param_card, double* masses, size_t length );
void loop_worker_point_( const double* input, const int* helicity_map, double* output );

static void fail( const char* message )
{
  fprintf( stderr, "loop_worker: %s\n", message );
  exit( 1 );
}

static int send_byte( void )
{
  const char byte = 1;
  ssize_t sent;
  do
    sent = write( WORKER_SOCKET_FD, &byte, 1 );
  while( sent < 0 && errno == EINTR );
  return sent == 1;
}

int main( int argc, char** argv )
{
  const pid_t parent = getppid();
  char param_card[512];
  struct stat info;
  WorkerHeader* header;
  const double* input;
  double* output;

  if( argc != 3 ) fail( "started by the matrix element library only" );
  if( chdir( argv[1] ) != 0 ) fail( "cannot enter the subprocess directory" );
  if( strlen( argv[2] ) >= sizeof( param_card ) ) fail( "the param_card path is too long" );
  memset( param_card, ' ', sizeof( param_card ) );
  memcpy( param_card, argv[2], strlen( argv[2] ) );

  if( fstat( WORKER_MEMORY_FD, &info ) != 0 ) fail( "no shared memory" );
  header = mmap( NULL, info.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, WORKER_MEMORY_FD, 0 );
  if( header == MAP_FAILED ) fail( "cannot map the shared memory" );
  if( header->magic != WORKER_MAGIC || header->protocol != WORKER_PROTOCOL ||
      header->inputs != WORKER_INPUTS || header->outputs != WORKER_OUTPUTS )
    fail( "built for another version of the library" );
  input = (const double*)( (char*)header + WORKER_ROWS_OFFSET );
  output = (double*)( input + (size_t)header->capacity * WORKER_INPUTS );

  loop_worker_init_( param_card, header->masses, sizeof( param_card ) );
  if( !send_byte() ) return 0;

  for( ;; )
  {
    struct pollfd request = { WORKER_SOCKET_FD, POLLIN, 0 };
    char byte;
    ssize_t received;
    const int ready = poll( &request, 1, WORKER_IDLE_SECONDS * 1000 );
    if( ready == 0 ) return WORKER_EXIT_IDLE;
    if( ready < 0 )
    {
      if( errno == EINTR ) continue;
      return 1;
    }
    received = read( WORKER_SOCKET_FD, &byte, 1 );
    if( received < 0 && errno == EINTR ) continue;
    if( received != 1 ) return 0; /* the parent is gone, or done with us */
    if( header->command == WORKER_WARM_UP )
    {
      static double unused[WORKER_OUTPUTS];
      for( int i = 0; i < WORKER_WARM_UP_CALLS; ++i )
        loop_worker_point_( header->warm_up, header->helicity_map, unused );
    }
    else if( header->command == WORKER_EVALUATE )
      for( int i = header->first; i < header->count; ++i )
      {
        if( getppid() != parent ) return 0;
        loop_worker_point_( input + (size_t)i * WORKER_INPUTS, header->helicity_map, output + (size_t)i * WORKER_OUTPUTS );
        __atomic_store_n( &header->done, i + 1, __ATOMIC_RELEASE );
      }
    else
      fail( "unknown command" );
    fflush( NULL );
    if( !send_byte() ) return 0;
  }
}

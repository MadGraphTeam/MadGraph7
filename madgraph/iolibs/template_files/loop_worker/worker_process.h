/* What a worker process and the UMAMI library that started it have in common,
 * whatever it evaluates: the start of their shared memory, and the loop of the
 * worker. Fortran code keeps its state in COMMON blocks, so one process serves
 * one thread.
 *
 * The library fills the input rows and sends one byte; the worker evaluates the
 * rows [first, count), raises `done` after each, and sends one byte back. */
#ifndef WORKER_PROCESS_H
#define WORKER_PROCESS_H 1

#define WORKER_MAGIC 0x4d4c5750
#define WORKER_SOCKET_FD 3
#define WORKER_MEMORY_FD 4
/* exit status of a worker that was not used for WORKER_IDLE_SECONDS */
#define WORKER_EXIT_IDLE 42
#define WORKER_IDLE_SECONDS 300

enum
{
  WORKER_EVALUATE = 1,
  WORKER_WARM_UP = 2
};

/* the first member of the shared memory of a worker */
typedef struct
{
  int magic, protocol;
  /* doubles per input and output row, number of rows */
  int inputs, outputs, capacity;
  int command, first, count;
  int done;
} WorkerControl;

#ifndef __cplusplus

#include <errno.h>
#include <poll.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

static void worker_fail( const char* message )
{
  fprintf( stderr, "worker: %s\n", message );
  exit( 1 );
}

static int worker_send_byte( void )
{
  const char byte = 1;
  ssize_t sent;
  do
    sent = write( WORKER_SOCKET_FD, &byte, 1 );
  while( sent < 0 && errno == EINTR );
  return sent == 1;
}

/* enters the directory and maps the shared memory */
static WorkerControl* worker_open( const char* directory, int protocol )
{
  struct stat info;
  WorkerControl* control;
  if( chdir( directory ) != 0 ) worker_fail( "cannot enter the subprocess directory" );
  if( fstat( WORKER_MEMORY_FD, &info ) != 0 ) worker_fail( "no shared memory" );
  control = mmap( NULL, info.st_size, PROT_READ | PROT_WRITE, MAP_SHARED, WORKER_MEMORY_FD, 0 );
  if( control == MAP_FAILED ) worker_fail( "cannot map the shared memory" );
  if( control->magic != WORKER_MAGIC || control->protocol != protocol )
    worker_fail( "built for another version of the library" );
  return control;
}

/* answers the requests until the library closes the socket, and returns the exit
 * status: prepare( command ) once per request, then for WORKER_EVALUATE
 * evaluate( row ) for each row */
static int worker_serve( WorkerControl* control, void ( *prepare )( int ), void ( *evaluate )( int ) )
{
  const pid_t parent = getppid();
  if( !worker_send_byte() ) return 0;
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
    prepare( control->command );
    if( control->command == WORKER_EVALUATE )
      for( int i = control->first; i < control->count; ++i )
      {
        if( getppid() != parent ) return 0;
        evaluate( i );
        __atomic_store_n( &control->done, i + 1, __ATOMIC_RELEASE );
      }
    fflush( NULL );
    if( !worker_send_byte() ) return 0;
  }
}

#endif

#endif

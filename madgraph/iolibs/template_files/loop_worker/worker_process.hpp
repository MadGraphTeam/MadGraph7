// The process handling of the UMAMI libraries whose matrix elements run in worker
// processes (worker_process.h). Fortran code keeps its state in COMMON blocks, so a
// library starts one process per thread; it holds no Fortran itself and is
// thread-safe. To be included in one source file of a library.
#ifndef WORKER_PROCESS_HPP
#define WORKER_PROCESS_HPP 1

#include "umami.h"
#include "worker_process.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fcntl.h>
#include <fstream>
#include <mutex>
#include <random>
#include <set>
#include <spawn.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/wait.h>
#include <unistd.h>
#include <vector>

extern char** environ;

namespace
{
  // restarts of a crashed worker before the run stops
  constexpr int max_restarts = 20;

  std::string library_directory()
  {
    Dl_info info;
    char path[PATH_MAX];
    if( !dladdr( reinterpret_cast<void*>( &library_directory ), &info ) || !realpath( info.dli_fname, path ) )
      throw std::runtime_error( "cannot find the directory of the library" );
    const std::string file( path );
    return file.substr( 0, file.rfind( '/' ) );
  }

  std::string read_file( const std::string& path )
  {
    std::ifstream file( path, std::ios::binary );
    if( !file ) throw std::runtime_error( "cannot read " + path );
    std::ostringstream content;
    content << file.rdbuf();
    return content.str();
  }

  // a temporary copy of the param card: the model code looks for ident_card.dat next
  // to a file named param_card.dat, and a restarted worker needs the original values
  class TemporaryCard
  {
  public:
    explicit TemporaryCard( const std::string& content )
    {
      const char* directory = std::getenv( "TMPDIR" );
      path = std::string( directory && *directory ? directory : "/tmp" ) + "/mg7_loop_card_XXXXXX";
      const int fd = mkstemp( path.data() );
      if( fd < 0 ) throw std::runtime_error( "cannot create " + path );
      close( fd );
      std::ofstream file( path, std::ios::binary );
      file << content;
      file.close();
      if( !file ) throw std::runtime_error( "cannot write " + path );
    }
    TemporaryCard( const TemporaryCard& ) = delete;
    ~TemporaryCard() { unlink( path.c_str() ); }

    std::string path;
  };

  // a file descriptor closed with its owner, out of the way of those of the worker
  class Descriptor
  {
  public:
    Descriptor() = default;
    explicit Descriptor( int fd ) : _fd( fcntl( fd, F_DUPFD_CLOEXEC, 10 ) )
    {
      ::close( fd );
      if( _fd < 0 ) throw std::runtime_error( "no file descriptor left" );
    }
    Descriptor( const Descriptor& ) = delete;
    Descriptor& operator=( Descriptor&& other )
    {
      std::swap( _fd, other._fd );
      return *this;
    }
    ~Descriptor() { close(); }
    void close()
    {
      if( _fd >= 0 ) ::close( _fd );
      _fd = -1;
    }
    int get() const { return _fd; }

  private:
    int _fd = -1;
  };

  // A worker process and the memory shared with it, which begins with a
  // WorkerControl. A class for one kind of worker derives from it.
  class WorkerProcess
  {
  public:
    WorkerProcess( const WorkerProcess& ) = delete;
    virtual ~WorkerProcess()
    {
      stop();
      munmap( _control, _size );
    }

    // whether there is no process any more: one that exits after being idle stays a
    // zombie until this or stop()
    bool finished()
    {
      if( _pid > 0 && waitpid( _pid, nullptr, WNOHANG ) == 0 ) return false;
      _socket.close();
      _pid = -1;
      return true;
    }

  protected:
    // `title` names the code in the messages; the executable and the log are in the
    // directory
    WorkerProcess( const std::string& title, const std::string& directory, const std::string& executable, const std::string& log, int protocol, std::size_t size ) :
      _title( title ), _directory( directory ), _executable( executable ), _log( log ), _size( size )
    {
      static std::atomic<int> counter{ 0 };
      const std::string name = "/mg7_" + std::to_string( getpid() ) + "_" + std::to_string( counter++ );
      // the same name can be in use by another library of this process
      const std::string unique = name + "_" + std::to_string( reinterpret_cast<std::uintptr_t>( &counter ) % 1000000 );
      const int fd = shm_open( unique.c_str(), O_RDWR | O_CREAT | O_EXCL, 0600 );
      if( fd < 0 ) throw std::runtime_error( "cannot create shared memory" );
      shm_unlink( unique.c_str() );
      _memory = Descriptor( fd );
      if( ftruncate( _memory.get(), _size ) != 0 ) throw std::runtime_error( "cannot size the shared memory" );
      void* address = mmap( nullptr, _size, PROT_READ | PROT_WRITE, MAP_SHARED, _memory.get(), 0 );
      if( address == MAP_FAILED ) throw std::runtime_error( "cannot map the shared memory" );
      _control = static_cast<WorkerControl*>( address );
      _control->magic = WORKER_MAGIC;
      _control->protocol = protocol;
    }

    // starts the process and brings it to the state all workers start from
    virtual void start() = 0;

    // evaluate the first `count` rows; a point that crashes the worker twice goes to
    // failed( row )
    template<typename Failed>
    void evaluate_rows( int count, Failed failed )
    {
      int first = 0, crashed = -1;
      while( first < count )
      {
        if( _pid <= 0 ) start();
        _control->first = first;
        _control->count = count;
        __atomic_store_n( &_control->done, first, __ATOMIC_RELEASE );
        if( request( WORKER_EVALUATE ) ) return;
        const int status = stop();
        const int done = __atomic_load_n( &_control->done, __ATOMIC_ACQUIRE );
        if( done == first && WIFEXITED( status ) && WEXITSTATUS( status ) == WORKER_EXIT_IDLE ) continue;
        if( ++_restarts > max_restarts )
          throw std::runtime_error( "the " + _title + " worker crashed too often, see " + log_path() );
        first = done;
        if( done == count ) return;
        if( done == crashed )
        {
          failed( done );
          ++first;
        }
        crashed = done;
      }
    }

    bool running() const { return _pid > 0; }

    // whether the process has done the command
    bool request( int command )
    {
      _control->command = command;
      return send() && receive();
    }

    void warm_up()
    {
      if( request( WORKER_WARM_UP ) ) return;
      stop();
      throw std::runtime_error( "the " + _title + " worker crashed at its first point, see " + log_path() );
    }

    // the process with these arguments, ready for its first request
    void launch( std::vector<std::string> arguments )
    {
      int sockets[2];
      int type = SOCK_STREAM;
#ifdef SOCK_CLOEXEC
      // a worker that another thread starts meanwhile must not inherit them: this one
      // would not see its socket close, and stop() would wait for both
      type |= SOCK_CLOEXEC;
#endif
      if( socketpair( AF_UNIX, type, 0, sockets ) != 0 ) throw std::runtime_error( "cannot create a socket" );
      Descriptor remote;
      _socket = Descriptor( sockets[0] );
      remote = Descriptor( sockets[1] );
#ifdef SO_NOSIGPIPE
      const int on = 1;
      setsockopt( _socket.get(), SOL_SOCKET, SO_NOSIGPIPE, &on, sizeof( on ) );
#endif
      // the first worker of a run starts the log afresh
      {
        static std::mutex mutex;
        static std::set<std::string> logs;
        std::lock_guard<std::mutex> lock( mutex );
        if( logs.insert( log_path() ).second ) std::ofstream( log_path(), std::ios::trunc );
      }
      const bool has_log = access( log_path().c_str(), W_OK ) == 0;

      posix_spawn_file_actions_t actions;
      posix_spawn_file_actions_init( &actions );
      posix_spawn_file_actions_addopen( &actions, 0, "/dev/null", O_RDONLY, 0 );
      posix_spawn_file_actions_addopen( &actions, 1, has_log ? log_path().c_str() : "/dev/null", O_WRONLY | O_APPEND, 0 );
      posix_spawn_file_actions_adddup2( &actions, 1, 2 );
      posix_spawn_file_actions_adddup2( &actions, remote.get(), WORKER_SOCKET_FD );
      posix_spawn_file_actions_adddup2( &actions, _memory.get(), WORKER_MEMORY_FD );
      posix_spawnattr_t attributes;
      posix_spawnattr_init( &attributes );
      // own process group: the Ctrl-C of a run is for the driver only
      short flags = POSIX_SPAWN_SETPGROUP;
#ifdef POSIX_SPAWN_CLOEXEC_DEFAULT
      flags |= POSIX_SPAWN_CLOEXEC_DEFAULT;
#endif
      posix_spawnattr_setflags( &attributes, flags );
      posix_spawnattr_setpgroup( &attributes, 0 );
      const std::string executable = _directory + "/" + _executable;
      std::vector<char*> argv{ const_cast<char*>( executable.c_str() ) };
      for( std::string& argument : arguments ) argv.push_back( argument.data() );
      argv.push_back( nullptr );
      // a gridpack has the shared libraries of the worker (madgraph/mg7/loop_gridpack.py)
      std::vector<char*> environment;
      for( char** entry = environ; *entry; ++entry ) environment.push_back( *entry );
      const std::string libraries = _directory + "/../../runtime_lib";
#ifdef __APPLE__
      const std::string name = "DYLD_LIBRARY_PATH";
#else
      const std::string name = "LD_LIBRARY_PATH";
#endif
      std::string setting = name + "=" + libraries;
      if( access( libraries.c_str(), R_OK ) == 0 )
      {
        if( const char* previous = std::getenv( name.c_str() ); previous && *previous ) setting += std::string( ":" ) + previous;
        environment.erase( std::remove_if( environment.begin(), environment.end(), [&name]( const char* entry )
                                           { return std::string( entry ).rfind( name + "=", 0 ) == 0; } ),
                           environment.end() );
        environment.push_back( setting.data() );
      }
      environment.push_back( nullptr );
      const int error = posix_spawn( &_pid, executable.c_str(), &actions, &attributes, argv.data(), environment.data() );
      posix_spawn_file_actions_destroy( &actions );
      posix_spawnattr_destroy( &attributes );
      remote.close();
      if( error != 0 )
      {
        _pid = -1;
        throw std::runtime_error( "cannot start " + executable + ": " + std::strerror( error ) );
      }
      if( !receive() )
      {
        stop();
        throw std::runtime_error( "the " + _title + " worker did not start, see " + log_path() );
      }
    }

    // ends the worker, which exits when its socket closes, and returns its status
    int stop()
    {
      int status = 0;
      _socket.close();
      if( _pid > 0 )
        while( waitpid( _pid, &status, 0 ) < 0 && errno == EINTR )
          ;
      _pid = -1;
      return status;
    }

    WorkerControl* control() const { return _control; }
    const std::string& directory() const { return _directory; }

  private:
    std::string log_path() const { return _directory + "/" + _log; }

    bool send()
    {
      const char byte = 1;
      ssize_t sent;
      do
#ifdef MSG_NOSIGNAL
        sent = ::send( _socket.get(), &byte, 1, MSG_NOSIGNAL );
#else
        sent = ::send( _socket.get(), &byte, 1, 0 );
#endif
      while( sent < 0 && errno == EINTR );
      return sent == 1;
    }

    bool receive()
    {
      char byte;
      ssize_t received;
      do
        received = read( _socket.get(), &byte, 1 );
      while( received < 0 && errno == EINTR );
      return received == 1;
    }

    std::string _title, _directory, _executable, _log;
    std::size_t _size = 0;
    Descriptor _memory, _socket;
    WorkerControl* _control = nullptr;
    pid_t _pid = -1;
    int _restarts = 0;
  };

  // a point of RAMBO with massive legs, (E, px, py, pz) per leg, seen from a frame
  // moving along the beams, forwards or backwards as `direction` is 1 or -1
  void random_point( std::mt19937_64& random, int nexternal, int nin, const double* masses, double energy, double direction, double* momenta )
  {
    std::uniform_real_distribution<double> uniform( 1e-12, 1. );
    const int nout = nexternal - nin;
    std::fill_n( momenta, 4 * nexternal, 0. );
    if( nin == 2 && nout == 1 ) energy = masses[nin];
    if( nin == 1 )
      momenta[0] = energy = masses[0];
    else
    {
      const double s = energy * energy, m1 = masses[0] * masses[0], m2 = masses[1] * masses[1];
      momenta[0] = ( s + m1 - m2 ) / ( 2 * energy );
      momenta[4] = ( s + m2 - m1 ) / ( 2 * energy );
      momenta[3] = std::sqrt( std::max( momenta[0] * momenta[0] - m1, 0. ) );
      momenta[7] = -momenta[3];
    }
    if( nout == 1 )
      momenta[4 * nin] = energy;
    else
    {
      std::vector<std::array<double, 4>> q( nout ), p( nout );
      double total[4] = {};
      for( auto& k : q )
      {
        const double cos_theta = 2 * uniform( random ) - 1, phi = 2 * M_PI * uniform( random );
        const double sin_theta = std::sqrt( 1 - cos_theta * cos_theta );
        k[0] = -std::log( uniform( random ) * uniform( random ) );
        k[1] = k[0] * sin_theta * std::cos( phi );
        k[2] = k[0] * sin_theta * std::sin( phi );
        k[3] = k[0] * cos_theta;
        for( int mu = 0; mu < 4; ++mu ) total[mu] += k[mu];
      }
      const double mass = std::sqrt( total[0] * total[0] - total[1] * total[1] - total[2] * total[2] - total[3] * total[3] );
      const double gamma = total[0] / mass, a = 1 / ( 1 + gamma ), x = energy / mass;
      for( int i = 0; i < nout; ++i )
      {
        double bq = 0;
        for( int j = 1; j < 4; ++j ) bq -= total[j] / mass * q[i][j];
        p[i][0] = x * ( gamma * q[i][0] + bq );
        for( int j = 1; j < 4; ++j ) p[i][j] = x * ( q[i][j] - total[j] / mass * ( q[i][0] + a * bq ) );
      }
      // rescale the momenta to the masses
      double scale = 1;
      for( int iteration = 0; iteration < 50; ++iteration )
      {
        double f = -energy, derivative = 0;
        for( int i = 0; i < nout; ++i )
        {
          const double m = masses[nin + i], e = std::sqrt( m * m + scale * scale * p[i][0] * p[i][0] );
          f += e;
          derivative += scale * p[i][0] * p[i][0] / e;
        }
        scale -= f / derivative;
      }
      for( int i = 0; i < nout; ++i )
      {
        double* out = momenta + 4 * ( nin + i );
        const double m = masses[nin + i];
        out[0] = std::sqrt( m * m + scale * scale * p[i][0] * p[i][0] );
        for( int j = 1; j < 4; ++j ) out[j] = scale * p[i][j];
      }
    }
    if( nin == 2 )
    {
      const double rapidity = direction * ( 0.2 + 1.3 * uniform( random ) ), ch = std::cosh( rapidity ), sh = std::sinh( rapidity );
      for( int i = 0; i < nexternal; ++i )
      {
        double* k = momenta + 4 * i;
        const double e = k[0], z = k[3];
        k[0] = ch * e + sh * z;
        k[3] = sh * e + ch * z;
      }
    }
  }

  template<typename T>
  T* output_pointer( std::size_t count, UmamiOutputKey const* keys, void* const* outputs, UmamiOutputKey key )
  {
    for( std::size_t i = 0; i < count; ++i )
      if( keys[i] == key ) return static_cast<T*>( outputs[i] );
    return nullptr;
  }

  template<typename T, std::size_t N>
  constexpr std::array<bool, N> key_table( std::initializer_list<T> keys )
  {
    std::array<bool, N> table{};
    for( T key : keys ) table[key] = true;
    return table;
  }

  template<typename Function>
  UmamiStatus guarded( const char* title, Function function )
  {
    try
    {
      return function();
    }
    catch( const std::exception& error )
    {
      std::fprintf( stderr, "%s matrix element: %s\n", title, error.what() );
      return UMAMI_ERROR;
    }
  }
}

#endif

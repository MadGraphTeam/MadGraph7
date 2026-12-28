// Record the inputs of the double-precision Ninja calls of the C++ virtual (LoopVirtual.cc), event by event.
// Included by the copies of LoopVirtual.cc and LoopUmami.h that patch_output.py changes; not part of MadGraph7.
//
// Environment: VT_DIR (directory of the files, one per process; without it nothing is recorded), VT_EVERY (one event
// in this many), VT_MAX (at most this many of them per process), VT_HARD (record also every event whose accuracy is
// above this; 0: none), VT_HARDMAX (at most this many of those), VT_REF (1: also compute the answer of the recorded
// events in quadruple precision).
//
// An event of the file, native byte order:
//   int32  magic 0x31545645, ncalls, nc (squared orders + 1), row, hel, hard, ref (1: quadruple precision), ret_code
//   double norm (of the sum of the reductions), acc (the largest accuracy of the event)
//   double counterterms[3 * nc], pass1[3 * nc], pass2[3 * nc], final[3 * nc] (normalised; index k * nc + s)
//   the calls: int32 n, rank, s, ctmode, status, ncoef; double mur2; complex coefs[ncoef]; double smat[n * n], p[4 * n];
//   complex m2[n], tot[3], totr
#ifndef VT_RECORD_H
#define VT_RECORD_H 1

#include <unistd.h>

#include <algorithm>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace vt
{
  struct Pending
  {
    std::vector<char> data;
    std::size_t final_at = 0, code_at = 0;
    int nc = 0;
    const void* answer = nullptr;
  };
  struct State
  {
    bool on = false, active = false, ref = false;
    long every = 1, max = 0, hardmax = 0, seen = 0, kept = 0, hard = 0;
    double hardacc = 0;
    FILE* f = nullptr;
    std::vector<char> calls;
    int32_t ncalls = 0;
    std::vector<Pending> pending;
    State()
    {
      const char* d = std::getenv( "VT_DIR" );
      if( !d || !*d ) return;
      const auto num = []( const char* n, const char* def ) { const char* v = std::getenv( n ); return std::atof( v && *v ? v : def ); };
      on = true;
      every = std::max( 1L, long( num( "VT_EVERY", "1" ) ) );
      max = long( num( "VT_MAX", "100" ) );
      hardacc = num( "VT_HARD", "0" );
      hardmax = long( num( "VT_HARDMAX", "100" ) );
      ref = num( "VT_REF", "0" ) != 0;
      f = std::fopen( ( std::string( d ) + "/" + std::to_string( getpid() ) + ".ev" ).c_str(), "wb" );
      if( !f ) on = false;
    }
    ~State() { if( f ) std::fclose( f ); }
  };
  inline State& state()
  {
    static State s;
    return s;
  }
  template<class T> void put( std::vector<char>& b, const T* x, std::size_t n )
  {
    const char* c = reinterpret_cast<const char*>( x );
    b.insert( b.end(), c, c + n * sizeof( T ) );
  }
  inline void begin()
  {
    State& t = state();
    t.active = t.on && ( t.kept < t.max || t.hard < t.hardmax );
    t.calls.clear();
    t.ncalls = 0;
  }
  inline void call( int n, int rank, int s, int ctmode, int status, double mur2, const std::complex<double>* coefs, int nc,
                    const double* smat, const double* p, const std::complex<double>* m2, const std::complex<double>* tot,
                    const std::complex<double>& totr )
  {
    State& t = state();
    if( !t.active ) return;
    const int32_t h[6] = { n, rank, s, ctmode, status, nc };
    put( t.calls, h, 6 );
    put( t.calls, &mur2, 1 );
    put( t.calls, coefs, nc );
    put( t.calls, smat, n * n );
    put( t.calls, p, 4 * n );
    put( t.calls, m2, n );
    put( t.calls, tot, 3 );
    put( t.calls, &totr, 1 );
    t.ncalls++;
  }
  // The first library's two passes are done: whether the event is kept and wants its answer in quadruple precision
  template<class Answer>
  bool end( const Answer& out, int row, int hel, int nc, double norm, double acc, const double* counterterms,
            const std::vector<std::vector<double>>& res )
  {
    State& t = state();
    if( !t.active ) return false;
    t.active = false;
    const bool regular = t.seen++ % t.every == 0 && t.kept < t.max;
    const bool hard = t.hardacc > 0 && !( acc < t.hardacc ) && t.hard < t.hardmax;
    if( !regular && !hard ) return false;
    if( regular ) t.kept++;
    if( hard ) t.hard++;
    Pending e;
    e.nc = nc;
    e.answer = &out;
    // hard: 0 a regular event, 1 a regular one that is also hard, 2 kept only because it is hard
    const int32_t h[8] = { 0x31545645, t.ncalls, nc, row, hel, hard ? ( regular ? 1 : 2 ) : 0, t.ref ? 1 : 0, 0 };
    put( e.data, h, 8 );
    e.code_at = 7 * sizeof( int32_t );
    put( e.data, &norm, 1 );
    put( e.data, &acc, 1 );
    put( e.data, counterterms, 3 * nc );
    put( e.data, res[0].data(), 3 * nc );
    put( e.data, res[1].data(), 3 * nc );
    e.final_at = e.data.size();
    put( e.data, res[0].data(), 3 * nc );
    e.data.insert( e.data.end(), t.calls.begin(), t.calls.end() );
    t.pending.push_back( std::move( e ) );
    return t.ref;
  }
  // The answers of the page are final (after the rescue): write its events
  template<class Answer>
  void flush( const Answer* )
  {
    State& t = state();
    for( Pending& e: t.pending )
    {
      const Answer& a = *static_cast<const Answer*>( e.answer );
      double* fin = reinterpret_cast<double*>( e.data.data() + e.final_at );
      for( int k = 0; k < 3; k++ )
        for( int s = 0; s < e.nc; s++ ) fin[k * e.nc + s] = a.ans[( k + 1 ) * a.ncolumns + s];
      *reinterpret_cast<int32_t*>( e.data.data() + e.code_at ) = a.ret_code;
      std::fwrite( e.data.data(), 1, e.data.size(), t.f );
    }
    if( !t.pending.empty() ) std::fflush( t.f );
    t.pending.clear();
  }
}

#endif

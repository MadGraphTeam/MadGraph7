// Replay the loop integrals recorded by vt_record.h with Ninja, NinjaRS (through our bridge) or vNinja, each the way
// it is or would be called by the C++ virtual (LoopVirtual.cc), and compare the results.
//
// replay <mode> <file.ev>... [options]
//   ninja      one integral at a time, the cache of masters emptied for each event
//   ninjars1   one integral at a time
//   ninjars    the batches of Virtual::collectBatches: up to 32 integrals with the same numbers of lines and rank, both
//              loop directions, over the events of a page
//   vninja     --vlib <libvninja_*.so>: the batches of vninja_replay.cc: the integrals of one loop direction with the
//              same number of lines, rank, massless lines and skipped bubbles, over the events of a page
//   quad       Ninja in quadruple precision on the recorded (double-precision) inputs
//   stat       nothing evaluated: the contents of the files and the lanes that vNinja's batches would fill
// options: --page N (events per page, 8), --first N, --events N, --repeat N, --clear page|pass|event|never (when the cache of
//   masters is emptied: the default is each library's own), --no-hard (skip the events kept only because they are
//   unstable), --out <file> (a line per event and squared order), --calls <file> (binary: the results of every call),
//   --direction (ninjars, ninjars1; a bridge of ABI 6): with the symmetric cache, as LoopVirtual.cc since then: each loop
//   direction in batches of its own, and the invariants of a pass that are equal up to rounding made equal,
//   --class (time per class of integral, one integral at a time: ninja, ninjars1), --timers (time in the masters;
//   for ninja through a wrapper of its integral library, for vninja with the library *_tm), --replan (vninja: form the
//   batches inside the timing)
// -DNINJARS_ABI=5 for a bridge from before the symmetric cache
#ifndef NINJARS_ABI
#define NINJARS_ABI 6
#endif
#include <dlfcn.h>
#include <x86intrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <ninja/avholo.hh>
#include <ninja/ninja.hh>
#include <quadmath.h>
#include <string>
#include <tuple>
#include <vector>

typedef std::complex<double> cplx;
typedef std::complex<__float128> qcplx;

extern "C"
{
  void ninja_tensor_evaluate_smat_cm_( const cplx*, const int& n, const int& rank, double* s, const double* p, const cplx* m2,
                                       const double& mur2, cplx tot[3], cplx& totr, int& status );
  void quadninja_tensor_evaluate_smat_cm_( const qcplx*, const int& n, const int& rank, __float128* s, const __float128* p,
                                           const qcplx* m2, const __float128& mur2, qcplx tot[3], qcplx& totr, int& status );
  void ninja_clear_integral_cache_();
  void ninja_set_integral_library_( const int& );
#ifndef NO_NINJARS
  struct ninjars_context;
  int32_t ninjars_context_create( uint32_t version, ninjars_context** );
  int32_t ninjars_context_destroy( ninjars_context* );
  int32_t ninjars_evaluate_dp( ninjars_context*, int32_t n, int32_t rank, size_t count, const cplx*, const double* s, size_t,
                               const double* p, size_t, const cplx* m, size_t, double mu2, cplx* laurent, size_t, cplx* rational, size_t );
  int32_t ninjars_evaluate_dp_batch( ninjars_context*, int32_t n, int32_t rank, size_t lanes, size_t count, const cplx*,
                                     const double* s, size_t, const double* p, size_t, const cplx* m, size_t, const double* mu2,
                                     cplx* laurent, size_t, cplx* rational, size_t, int32_t* statuses, int32_t pole_mode
#if NINJARS_ABI >= 6
                                     ,
                                     int32_t direction
#endif
  );
  // the replay variant of the bridge only (ninjars_variants.patch)
  __attribute__( ( weak ) ) void ninjars_replay_clear();
  __attribute__( ( weak ) ) void ninjars_replay_stats( uint64_t* );
#endif
}

namespace
{
  struct Call
  {
    int32_t n, rank, s, ctmode, status, ncoef;
    double mur2;
    const cplx* coefs;
    const double *smat, *p;
    const cplx *m2, *tot; // tot[4]: the recorded results, the rational part last
    std::tuple<int, int, unsigned, unsigned long long> key;
  };
  struct Event
  {
    int32_t ncalls, nc, row, hel, hard, ref, code;
    double norm, acc;
    const double *ct, *r1, *r2, *fin;
    std::size_t first;
  };
  std::vector<std::vector<double>> storage;
  std::vector<Event> events;
  std::vector<Call> calls;

  void fail( const std::string& m )
  {
    std::fprintf( stderr, "replay: %s\n", m.c_str() );
    std::exit( 1 );
  }

  void read( const std::string& name, const bool hard_too, std::size_t& skip, const std::size_t maxevents )
  {
    FILE* f = std::fopen( name.c_str(), "rb" );
    if( !f ) fail( "cannot open " + name );
    int32_t h[8];
    while( events.size() < maxevents && std::fread( h, 4, 8, f ) == 8 )
    {
      if( h[0] != 0x31545645 ) fail( "not an event in " + name );
      Event e{ h[1], h[2], h[3], h[4], h[5], h[6], h[7], 0, 0, nullptr, nullptr, nullptr, nullptr, calls.size() };
      std::vector<double> head( 2 + 12 * e.nc );
      if( std::fread( head.data(), 8, head.size(), f ) != head.size() ) break;
      // the calls of an event in one block, each at a multiple of 64 bytes
      std::vector<Call> mine;
      std::vector<std::size_t> at;
      std::vector<double> block;
      bool whole = true;
      for( int i = 0; i < e.ncalls && whole; i++ )
      {
        Call c;
        whole = std::fread( &c.n, 4, 6, f ) == 6;
        if( !whole ) break;
        const std::size_t size = 1 + 2 * c.ncoef + c.n * c.n + 4 * c.n + 2 * c.n + 8;
        at.push_back( block.size() );
        block.resize( block.size() + ( size + 7 ) / 8 * 8 );
        whole = std::fread( &block[at.back()], 8, size, f ) == size;
        mine.push_back( c );
      }
      if( !whole ) break; // the last event of a process that was stopped
      if( ( e.hard == 2 && !hard_too ) || skip > 0 )
      {
        if( !( e.hard == 2 && !hard_too ) ) skip--;
        continue;
      }
      e.norm = head[0];
      e.acc = head[1];
      storage.push_back( std::move( head ) );
      const double* d = storage.back().data() + 2;
      e.ct = d;
      e.r1 = d + 3 * e.nc;
      e.r2 = d + 6 * e.nc;
      e.fin = d + 9 * e.nc;
      storage.push_back( std::move( block ) );
      for( std::size_t i = 0; i < mine.size(); i++ )
      {
        Call& c = mine[i];
        const double* x = storage.back().data() + at[i];
        c.mur2 = x[0];
        c.coefs = reinterpret_cast<const cplx*>( x + 1 );
        c.smat = x + 1 + 2 * c.ncoef;
        c.p = c.smat + c.n * c.n;
        c.m2 = reinterpret_cast<const cplx*>( c.p + 4 * c.n );
        c.tot = c.m2 + c.n;
        // the class of vninja_replay.cc: the massive lines, and the pairs of massless lines whose bubble Ninja skips
        unsigned massive = 0;
        unsigned long long bubbles = 0;
        for( int k = 0; k < c.n; k++ )
          if( c.m2[k] != cplx( 0 ) ) massive |= 1u << k;
        for( int j = 0, ib = 0; j < c.n - 1; j++ )
          for( int k = j + 1; k < c.n; k++, ib++ )
            if( c.m2[j] == cplx( 0 ) && c.m2[k] == cplx( 0 ) && std::abs( c.smat[j + c.n * k] ) < 1e-9 ) bubbles |= 1ull << ib;
        c.key = { c.n, c.rank, massive, bubbles };
        calls.push_back( c );
      }
      events.push_back( e );
    }
    std::fclose( f );
  }

  struct Result
  {
    cplx tot[4];
    int status = -1;
  };
  std::vector<Result> results;

  double now() { return std::chrono::duration<double>( std::chrono::steady_clock::now().time_since_epoch() ).count(); }

  // Ninja's OneLOop with a clock around it
  unsigned long long master_ticks = 0;
  long master_requests = 0;
  struct Clock
  {
    unsigned long long t0 = __rdtsc();
    Clock() { master_requests++; }
    ~Clock() { master_ticks += __rdtsc() - t0; }
  };
  using ninja::Complex;
  using ninja::Real;
  struct TimedLibrary : public ninja::IntegralLibrary
  {
    ninja::IntegralLibrary& l = ninja::avh_olo;
    void init( Real m ) override { l.init( m ); }
    void exit() override { l.exit(); }
    void getBoxIntegralRM( Complex r[3], Real a, Real b, Real c, Real d, Real e, Real f, Real m1, Real m2, Real m3, Real m4 ) override { Clock t; l.getBoxIntegralRM( r, a, b, c, d, e, f, m1, m2, m3, m4 ); }
    void getBoxIntegralCM( Complex r[3], Real a, Real b, Real c, Real d, Real e, Real f, const Complex& m1, const Complex& m2, const Complex& m3, const Complex& m4 ) override { Clock t; l.getBoxIntegralCM( r, a, b, c, d, e, f, m1, m2, m3, m4 ); }
    void getTriangleIntegralRM( Complex r[3], Real a, Real b, Real c, Real m1, Real m2, Real m3 ) override { Clock t; l.getTriangleIntegralRM( r, a, b, c, m1, m2, m3 ); }
    void getTriangleIntegralCM( Complex r[3], Real a, Real b, Real c, const Complex& m1, const Complex& m2, const Complex& m3 ) override { Clock t; l.getTriangleIntegralCM( r, a, b, c, m1, m2, m3 ); }
    void getBubbleIntegralRM( Complex r[3], Real a, Real m1, Real m2 ) override { Clock t; l.getBubbleIntegralRM( r, a, m1, m2 ); }
    void getBubbleIntegralCM( Complex r[3], Real a, const Complex& m1, const Complex& m2 ) override { Clock t; l.getBubbleIntegralCM( r, a, m1, m2 ); }
    void getRank2BubbleIntegralRM( Complex x[3], Complex y[3], Complex z[3], Real a, Real m1, Real m2 ) override { Clock t; l.getRank2BubbleIntegralRM( x, y, z, a, m1, m2 ); }
    void getRank2BubbleIntegralCM( Complex x[3], Complex y[3], Complex z[3], Real a, const Complex& m1, const Complex& m2 ) override { Clock t; l.getRank2BubbleIntegralCM( x, y, z, a, m1, m2 ); }
    void getRank3BubbleIntegralRM( Complex w[3], Complex x[3], Complex y[3], Complex z[3], Real a, Real m1, Real m2 ) override { Clock t; l.getRank3BubbleIntegralRM( w, x, y, z, a, m1, m2 ); }
    void getRank3BubbleIntegralCM( Complex w[3], Complex x[3], Complex y[3], Complex z[3], Real a, const Complex& m1, const Complex& m2 ) override { Clock t; l.getRank3BubbleIntegralCM( w, x, y, z, a, m1, m2 ); }
    void getTadpoleIntegralRM( Complex r[3], Real m ) override { Clock t; l.getTadpoleIntegralRM( r, m ); }
    void getTadpoleIntegralCM( Complex r[3], const Complex& m ) override { Clock t; l.getTadpoleIntegralCM( r, m ); }
    void getBoxIntegralNM( Complex r[3], Real a, Real b, Real c, Real d, Real e, Real f ) override { Clock t; l.getBoxIntegralNM( r, a, b, c, d, e, f ); }
    void getTriangleIntegralNM( Complex r[3], Real a, Real b, Real c ) override { Clock t; l.getTriangleIntegralNM( r, a, b, c ); }
    void getBubbleIntegralNM( Complex r[3], Real a ) override { Clock t; l.getBubbleIntegralNM( r, a ); }
    void getRank2BubbleIntegralNM( Complex x[3], Complex y[3], Complex z[3], Real a ) override { Clock t; l.getRank2BubbleIntegralNM( x, y, z, a ); }
    void getRank3BubbleIntegralNM( Complex w[3], Complex x[3], Complex y[3], Complex z[3], Real a ) override { Clock t; l.getRank3BubbleIntegralNM( w, x, y, z, a ); }
    void getTadpoleIntegralNM( Complex r[3] ) override { Clock t; l.getTadpoleIntegralNM( r ); }
  } timed_library;

  enum Clear { DEFAULT, PAGE, PASS, EVENT, NEVER };

  // vNinja
  void ( *vbatch )( int, int, int, int, const cplx* const*, double* const*, const double* const*, const cplx* const*, const double*,
                    cplx*, cplx*, int* );
  int ( *vwidth )();
  void ( *vclear )();
  void ( *vcounters )();
  unsigned long long ( *vticks )();
  struct Batch
  {
    int n, rank, ncoef;
    std::vector<std::size_t> calls;
  };
  struct Pass
  {
    bool page_start;
    std::vector<Batch> batches;
  };
  // the batches of the events from first to last: a list for each loop direction
  void plan( const std::size_t first, const std::size_t last, const int W, std::vector<Pass>& out )
  {
    for( int ct = 1; ct <= 2; ct++ )
    {
      std::map<std::tuple<int, int, unsigned, unsigned long long>, std::vector<std::size_t>> classes;
      for( std::size_t e = first; e < last; e++ )
        for( std::size_t i = events[e].first; i < events[e].first + events[e].ncalls; i++ )
          if( calls[i].ctmode == ct ) classes[calls[i].key].push_back( i );
      Pass p{ ct == 1, {} };
      for( const auto& c: classes )
        for( std::size_t k = 0; k < c.second.size(); k += W )
        {
          const Call& c0 = calls[c.second[k]];
          p.batches.push_back( { c0.n, c0.rank, c0.ncoef,
                                 std::vector<std::size_t>( c.second.begin() + k, c.second.begin() + std::min( c.second.size(), k + W ) ) } );
        }
      out.push_back( std::move( p ) );
    }
  }
  void runVninja( const std::vector<Pass>& passes, const Clear clear )
  {
    for( const Pass& p: passes )
    {
      if( p.page_start ) ninja_clear_integral_cache_();
      if( clear == NEVER || ( clear == PAGE && !p.page_start ) )
        ;
      else
        vclear();
      for( const Batch& b: p.batches )
      {
        const cplx *tensor[8], *m2[8];
        double* smat[8];
        const double* mom[8];
        double mur2[8];
        cplx tot[24], totr[8];
        int status[8];
        const int nb = int( b.calls.size() );
        for( int l = 0; l < nb; l++ )
        {
          const Call& c = calls[b.calls[l]];
          tensor[l] = c.coefs;
          smat[l] = const_cast<double*>( c.smat );
          mom[l] = c.p;
          m2[l] = c.m2;
          mur2[l] = c.mur2;
        }
        vbatch( nb, b.n, b.rank, b.ncoef, tensor, smat, mom, m2, mur2, tot, totr, status );
        for( int l = 0; l < nb; l++ )
        {
          Result& r = results[b.calls[l]];
          for( int k = 0; k < 3; k++ ) r.tot[k] = tot[3 * l + k];
          r.tot[3] = totr[l];
          r.status = status[l];
        }
      }
    }
  }

#ifndef NO_NINJARS
  ninjars_context* context = nullptr;
  // Virtual::queueBatch and runBatch, with their copies
  struct Queue
  {
    std::vector<cplx> coefs, m2;
    std::vector<double> s, p, mur2;
    std::vector<std::size_t> where;
  };
  bool directions = false; // --direction
  // LoopVirtual.cc's
  void shareInvariants( const int n, double* real_s, std::vector<double>& seen )
  {
    constexpr double tolerance = 1e-12;
    for( int j = 1; j < n; j++ )
      for( int i = 0; i < j; i++ )
      {
        const double v = real_s[i + n * j], margin = tolerance * std::abs( v );
        std::size_t k = 0;
        while( k < seen.size() && seen[k] != v && !( std::abs( v - seen[k] ) < margin ) ) k++;
        if( k == seen.size() ) seen.push_back( v );
        real_s[i + n * j] = real_s[j + n * i] = seen[k];
      }
  }
  std::vector<double> seen;
  std::size_t seen_calls = 0; // the next integral of the pass of seen
  // the kinematic matrix of integral i, in s; the integrals come in order
  void matrix( const std::size_t i, double* s )
  {
    const Call& c = calls[i];
    std::copy( c.smat, c.smat + c.n * c.n, s );
    if( !directions ) return;
    if( i != seen_calls || i == 0 || calls[i - 1].ctmode != c.ctmode ) seen.clear();
    seen_calls = i + 1;
    shareInvariants( c.n, s, seen );
  }
  int batch( const int n, const int rank, const std::size_t lanes, const std::size_t nc, const cplx* coefs, const double* s,
             const double* p, const cplx* m2, const double* mur2, cplx* res, cplx* r1, int32_t* status, const int direction )
  {
    return ninjars_evaluate_dp_batch( context, n, rank, lanes, nc, coefs, s, lanes * n * n, p, lanes * 4 * n, m2, lanes * n, mur2, res,
                                      3 * lanes, r1, lanes, status, 0
#if NINJARS_ABI >= 6
                                      ,
                                      direction
#endif
    );
  }
  void runQueue( const int n, const int rank, const int direction, Queue& b )
  {
    const std::size_t lanes = b.where.size();
    if( lanes == 0 ) return;
    cplx res[3 * 32], r1[32];
    int32_t status[32];
    if( batch( n, rank, lanes, b.coefs.size(), b.coefs.data(), b.s.data(), b.p.data(), b.m2.data(), b.mur2.data(), res, r1, status,
               direction ) != 0 )
      for( std::size_t l = 0; l < lanes; l++ ) status[l] = 2;
    for( std::size_t l = 0; l < lanes; l++ )
    {
      Result& r = results[b.where[l]];
      for( int k = 0; k < 3; k++ ) r.tot[k] = res[3 * l + k];
      r.tot[3] = r1[l];
      r.status = status[l];
    }
    b.coefs.clear();
    b.m2.clear();
    b.s.clear();
    b.p.clear();
    b.mur2.clear();
    b.where.clear();
  }
  void runNinjars( const std::size_t first, const std::size_t last, const Clear clear )
  {
    static std::map<std::pair<int, int>, Queue> queues;
    double s[16 * 16];
    const auto forget = []() { if( ninjars_replay_clear ) ninjars_replay_clear(); };
    if( clear == PAGE ) forget();
    // the passes apart: each loop direction in batches of its own, and with PASS a cache of its own
    const bool apart = clear == PASS || directions;
    for( int part = 1; part <= ( apart ? 2 : 1 ); part++ )
    {
      const int direction = directions ? part : 0;
      if( clear == PASS ) forget();
      for( std::size_t e = first; e < last; e++ )
        for( std::size_t i = events[e].first; i < events[e].first + events[e].ncalls; i++ )
        {
          const Call& c = calls[i];
          if( apart && c.ctmode != part ) continue;
          Queue& b = queues[{ c.n, c.rank }];
          matrix( i, s );
          b.coefs.insert( b.coefs.end(), c.coefs, c.coefs + c.ncoef );
          b.m2.insert( b.m2.end(), c.m2, c.m2 + c.n );
          b.s.insert( b.s.end(), s, s + c.n * c.n );
          b.p.insert( b.p.end(), c.p, c.p + 4 * c.n );
          b.mur2.push_back( c.mur2 );
          b.where.push_back( i );
          if( b.where.size() == 32 ) runQueue( c.n, c.rank, direction, b );
        }
      for( auto& b: queues ) runQueue( b.first.first, b.first.second, direction, b.second );
    }
  }
  void oneNinjars( const Call& c, Result& r )
  {
    if( directions )
    {
      double s[16 * 16];
      matrix( &c - calls.data(), s );
      if( batch( c.n, c.rank, 1, c.ncoef, c.coefs, s, c.p, c.m2, &c.mur2, r.tot, &r.tot[3], &r.status, c.ctmode ) != 0 ) r.status = 2;
      return;
    }
    r.status = ninjars_evaluate_dp( context, c.n, c.rank, c.ncoef, c.coefs, c.smat, c.n * c.n, c.p, 4 * c.n, c.m2, c.n, c.mur2, r.tot, 3,
                                    &r.tot[3], 1 );
  }
#endif

  void oneNinja( const Call& c, Result& r )
  {
    ninja_tensor_evaluate_smat_cm_( c.coefs, c.n, c.rank, const_cast<double*>( c.smat ), c.p, c.m2, c.mur2, r.tot, r.tot[3], r.status );
  }
  // the recorded inputs as they are, in quadruple precision: the invariants from the momenta, but for those that
  // MadLoop's thresholds have set to zero or to a squared mass
  void oneQuad( const Call& c, Result& r )
  {
    std::vector<qcplx> coefs( c.ncoef ), m2( c.n );
    std::vector<__float128> s( c.n * c.n ), p( 4 * c.n );
    for( int i = 0; i < c.ncoef; i++ ) coefs[i] = qcplx( c.coefs[i].real(), c.coefs[i].imag() );
    for( int i = 0; i < c.n; i++ ) m2[i] = qcplx( c.m2[i].real(), c.m2[i].imag() );
    for( int i = 0; i < 4 * c.n; i++ ) p[i] = c.p[i];
    for( int i = 0; i < c.n; i++ )
      for( int j = 0; j < c.n; j++ )
      {
        const double given = c.smat[i + c.n * j];
        __float128 q = 0;
        for( int k = 0; k < 4; k++ ) q += ( k ? -1 : 1 ) * ( p[4 * i + k] - p[4 * j + k] ) * ( p[4 * i + k] - p[4 * j + k] );
        const bool snapped = given == 0 || given == c.m2[i].real() || given == c.m2[j].real();
        s[i + c.n * j] = snapped ? __float128( given ) : q;
      }
    qcplx tot[3], totr;
    const __float128 mur2 = c.mur2;
    quadninja_tensor_evaluate_smat_cm_( coefs.data(), c.n, c.rank, s.data(), p.data(), m2.data(), mur2, tot, totr, r.status );
    for( int k = 0; k < 3; k++ ) r.tot[k] = cplx( double( tot[k].real() ), double( tot[k].imag() ) );
    r.tot[3] = cplx( double( totr.real() ), double( totr.imag() ) );
  }

  bool finite( const double x )
  {
    uint64_t b;
    std::memcpy( &b, &x, 8 );
    return ( b >> 52 & 0x7ff ) != 0x7ff;
  }

  // The event's answers from the results of the calls, as Virtual::pass and COMPUTE_ACCURACY; a line for each squared
  // order: event, order, hard, the recorded accuracy; for the finite part and the two poles pass 1, pass 2 and the
  // reference (the final answer of the run, in quadruple precision with VT_REF=1), then the accuracy
  void report( const char* name )
  {
    FILE* f = std::fopen( name, "w" );
    if( !f ) fail( std::string( "cannot write " ) + name );
    const double norm = 1. / ( 16. * M_PI * M_PI );
    for( std::size_t e = 0; e < events.size(); e++ )
    {
      const Event& ev = events[e];
      std::vector<double> ans[2];
      bool bad = false;
      for( int j = 0; j < 2; j++ ) ans[j].assign( ev.ct, ev.ct + 3 * ev.nc );
      for( std::size_t i = ev.first; i < ev.first + ev.ncalls; i++ )
      {
        const Call& c = calls[i];
        const Result& r = results[i];
        bad = bad || r.status != 0;
        for( int k = 0; k < 3; k++ )
        {
          const double x = norm * 2. * r.tot[k].real();
          bad = bad || !finite( x );
          ans[c.ctmode - 1][k * ev.nc + c.s] += x;
          ans[c.ctmode - 1][k * ev.nc] += x;
        }
      }
      for( int s = 0; s < ev.nc; s++ )
      {
        // as Virtual::computeAccuracy
        double acc = 0, sum = 0;
        for( int k = 0; k < 3; k++ )
        {
          const double a = ans[0][k * ev.nc + s] * ev.norm, b = ans[1][k * ev.nc + s] * ev.norm;
          acc += std::abs( a - b );
          sum += ( a + b ) / 2;
        }
        if( sum != 0 ) acc /= std::abs( sum ) / 3;
        if( bad ) acc = 1;
        std::fprintf( f, "%zu %d %d %d %.17g %.17g", e, s, ev.hard, ev.ref, ev.acc, acc );
        for( int k = 0; k < 3; k++ )
          std::fprintf( f, " %.17g %.17g %.17g", ans[0][k * ev.nc + s] * ev.norm, ans[1][k * ev.nc + s] * ev.norm, ev.fin[k * ev.nc + s] );
        std::fprintf( f, "\n" );
      }
    }
    std::fclose( f );
  }
}

int main( int argc, char** argv )
{
  if( argc < 3 ) fail( "replay <ninja|ninjars1|ninjars|vninja|quad|stat> <file.ev>... [options]" );
  const std::string mode = argv[1];
  std::vector<std::string> files;
  std::size_t page = 8, nevents = ~std::size_t( 0 ), skip = 0;
  int repeat = 1;
  Clear clear = DEFAULT;
  bool hard_too = true, by_class = false, timers = false, replan = false;
  const char *vlib = nullptr, *out = nullptr, *call_file = nullptr;
  for( int i = 2; i < argc; i++ )
  {
    const std::string a = argv[i];
    const auto next = [&]() { if( ++i >= argc ) fail( "a value after " + a ); return argv[i]; };
    if( a == "--page" ) page = std::atol( next() );
    else if( a == "--events" ) nevents = std::atol( next() );
    else if( a == "--first" ) skip = std::atol( next() );
    else if( a == "--repeat" ) repeat = std::atoi( next() );
    else if( a == "--vlib" ) vlib = next();
    else if( a == "--out" ) out = next();
    else if( a == "--calls" ) call_file = next();
    else if( a == "--no-hard" ) hard_too = false;
#if !defined NO_NINJARS && NINJARS_ABI >= 6
    else if( a == "--direction" ) directions = true;
#endif
    else if( a == "--class" ) by_class = true;
    else if( a == "--timers" ) timers = true;
    else if( a == "--replan" ) replan = true;
    else if( a == "--clear" )
    {
      const std::string c = next();
      clear = c == "page" ? PAGE : c == "pass" ? PASS : c == "event" ? EVENT : c == "never" ? NEVER : DEFAULT;
    }
    else if( a[0] == '-' ) fail( "option " + a );
    else files.push_back( a );
  }
  // the same share of every file
  for( std::size_t i = 0; i < files.size() && events.size() < nevents; i++ )
  {
    std::size_t s = skip;
    const std::size_t left = nevents == ~std::size_t( 0 ) ? nevents : events.size() + ( nevents - events.size() + files.size() - i - 1 ) / ( files.size() - i );
    read( files[i], hard_too, s, left );
  }
  if( events.empty() ) fail( "no events" );
  results.resize( calls.size() );
  std::printf( "%zu events, %zu integrals (%.1f per event)\n", events.size(), calls.size(), double( calls.size() ) / events.size() );

  if( mode == "stat" )
  {
    std::map<std::pair<int, int>, long> types;
    for( const Call& c: calls ) types[{ c.n, c.rank }]++;
    for( const auto& t: types ) std::printf( "lines %d rank %d: %.1f per event\n", t.first.first, t.first.second, double( t.second ) / events.size() );
    for( const std::size_t g: { 1, 2, 4, 8 } )
      for( const int W: { 4, 8 } )
      {
        std::vector<Pass> passes;
        for( std::size_t e = 0; e < events.size(); e += g ) plan( e, std::min( events.size(), e + g ), W, passes );
        std::size_t batches = 0;
        for( const Pass& p: passes ) batches += p.batches.size();
        std::printf( "events per page %zu, lanes %d: %.1f %% filled\n", g, W, 100. * calls.size() / ( batches * W ) );
      }
    long hard = 0, ref = 0, unstable = 0;
    for( const Event& e: events ) hard += e.hard != 0, ref += e.ref, unstable += !( e.acc < 1e-3 );
    std::printf( "recorded: %ld hard, %ld with a reference, %ld with an accuracy above 1e-3\n", hard, ref, unstable );
    return 0;
  }

  ninja_set_integral_library_( 1 ); // OneLOop
  std::vector<Pass> passes;
  if( mode == "vninja" )
  {
    if( !vlib ) fail( "--vlib" );
    void* h = dlopen( vlib, RTLD_NOW | RTLD_LOCAL );
    if( !h ) fail( dlerror() );
    vbatch = reinterpret_cast<decltype( vbatch )>( dlsym( h, "vninja_tensor_evaluate_batch_smat_cm" ) );
    vwidth = reinterpret_cast<decltype( vwidth )>( dlsym( h, "vninja_width" ) );
    vclear = reinterpret_cast<decltype( vclear )>( dlsym( h, "vninja_clear_integral_cache" ) );
    vcounters = reinterpret_cast<decltype( vcounters )>( dlsym( h, "vninja_print_counters" ) );
    vticks = reinterpret_cast<decltype( vticks )>( dlsym( h, "vninja_master_ticks" ) );
    if( !vbatch || !vwidth || !vclear || !vcounters ) fail( "not a vNinja library" );
    for( std::size_t e = 0; e < events.size(); e += page ) plan( e, std::min( events.size(), e + page ), vwidth(), passes );
    const auto version = reinterpret_cast<const char* ( * )()>( dlsym( h, "vninja_version" ) );
    std::printf( "%s, %d lanes\n", version ? version() : "?", vwidth() );
  }
#ifndef NO_NINJARS
  if( mode == "ninjars" || mode == "ninjars1" )
    if( ninjars_context_create( NINJARS_ABI, &context ) != 0 ) fail( "no NinjaRS context" );
#endif
  if( mode == "ninja" && timers ) ninja::setDefaultIntegralLibrary( timed_library );

  std::map<std::pair<int, int>, std::pair<long, double>> classes;
  const auto one = [&]( const Call& c, Result& r ) {
    if( mode == "ninja" ) oneNinja( c, r );
    else if( mode == "quad" ) oneQuad( c, r );
#ifndef NO_NINJARS
    else oneNinjars( c, r );
#endif
  };
  const auto run = [&]() {
    if( mode == "vninja" )
    {
      if( replan )
      {
        passes.clear();
        for( std::size_t e = 0; e < events.size(); e += page ) plan( e, std::min( events.size(), e + page ), vwidth(), passes );
      }
      return runVninja( passes, clear );
    }
#ifndef NO_NINJARS
    if( mode == "ninjars" )
    {
      for( std::size_t e = 0; e < events.size(); e += page ) runNinjars( e, std::min( events.size(), e + page ), clear );
      return;
    }
#endif
    for( const Event& ev: events )
    {
      if( mode == "ninja" || mode == "quad" ) ninja_clear_integral_cache_();
#ifndef NO_NINJARS
      if( clear == EVENT && ninjars_replay_clear ) ninjars_replay_clear();
#endif
      for( std::size_t i = ev.first; i < ev.first + ev.ncalls; i++ )
      {
        const Call& c = calls[i];
        if( ( mode == "ninja" || clear == PASS ) && i > ev.first && c.ctmode != calls[i - 1].ctmode && clear == PASS )
        {
          if( mode == "ninja" ) ninja_clear_integral_cache_();
#ifndef NO_NINJARS
          else if( ninjars_replay_clear ) ninjars_replay_clear();
#endif
        }
        if( !by_class )
        {
          one( c, results[i] );
          continue;
        }
        const double t0 = now();
        one( c, results[i] );
        auto& t = classes[{ c.n, c.rank }];
        t.first++;
        t.second += now() - t0;
      }
    }
  };
  if( repeat > 1 ) run(); // the first pass sets the libraries up
  classes.clear();
  master_ticks = master_requests = 0;
  if( vticks ) vticks();
#ifndef NO_NINJARS
  uint64_t stats[58] = {}; // cache::NSTATS
  if( context && ninjars_replay_stats ) ninjars_replay_stats( stats );
#endif
  std::vector<double> times;
  const unsigned long long c0 = __rdtsc();
  const double w0 = now();
  for( int r = 0; r < repeat; r++ )
  {
#ifndef NO_NINJARS
    // the masters of the previous repetition must not be found again
    if( ninjars_replay_clear ) ninjars_replay_clear();
    else if( context && ( ninjars_context_destroy( context ) != 0 || ninjars_context_create( NINJARS_ABI, &context ) != 0 ) )
      fail( "no NinjaRS context" );
#endif
    const double t0 = now();
    run();
    times.push_back( now() - t0 );
  }
  const double ticks = double( __rdtsc() - c0 ), wall = now() - w0;
  std::sort( times.begin(), times.end() );
  const double best = times[0], median = times[times.size() / 2];
  std::printf( "TIME %s us/integral median %.4f min %.4f, ms/event median %.4f, %d repetitions, %.2f s\n", mode.c_str(),
               1e6 * median / calls.size(), 1e6 * best / calls.size(), 1e3 * median / events.size(), repeat, wall );
  const double per = double( repeat ) * events.size();
  if( mode == "ninja" && timers )
    std::printf( "MASTERS %.4f of the time, %.1f requests per event\n", master_ticks / ticks, master_requests / per );
  if( mode == "vninja" )
  {
    if( vticks ) std::printf( "MASTERS %.4f of the time\n", vticks() / ticks );
    vcounters();
  }
#ifndef NO_NINJARS
  if( context && ninjars_replay_stats )
  {
    ninjars_replay_stats( stats );
    std::printf( "MASTERS %.4f of the time, %.4f outside the cache\n", stats[20] / ticks, stats[21] / ticks );
    const char* names[] = { "tadpoles", "bubbles (rank 2)", "bubbles (rank 3)", "triangles", "boxes" };
    for( int k = 0; k < 5; k++ )
      if( stats[4 * k] )
        std::printf( "%s per event: %.1f requests, %.1f found by exact arguments, %.1f by symmetry, %.1f evaluated\n", names[k],
                     stats[4 * k] / per, stats[4 * k + 1] / per, stats[4 * k + 2] / per, stats[4 * k + 3] / per );
    // NINJARS_REPLAY_CACHE=check: the masters that the symmetries would have found, against those evaluated
    for( int k = 0; k < 2; k++ )
    {
      const uint64_t* h = stats + 22 + 18 * k;
      double all = 0;
      for( int i = 0; i < 18; i++ ) all += h[i];
      if( all == 0 ) continue;
      std::printf( "CHECK %s: %.0f found by symmetry, %.2f %% with the same bits; relative difference", names[3 + k], all, 100 * h[0] / all );
      for( int i = 1; i < 18; i++ )
        if( h[i] ) std::printf( " %s1e%d: %.4f %%", i < 17 ? "below " : "above ", i < 17 ? i - 17 : -1, 100 * h[i] / all );
      std::printf( "\n" );
    }
  }
#endif
  for( const auto& t: classes )
    std::printf( "CLASS lines %d rank %d: %.1f per event, %.3f us\n", t.first.first, t.first.second, t.second.first / per,
                 1e6 * t.second.second / t.second.first );
  // against the results of the run
  long bits = 0, codes = 0;
  double worst = 0;
  for( std::size_t i = 0; i < calls.size(); i++ )
  {
    const Call& c = calls[i];
    const Result& r = results[i];
    if( ( r.status != 0 ) != ( c.status != 0 ) ) codes++;
    if( std::memcmp( r.tot, c.tot, 3 * sizeof( cplx ) ) != 0 ) bits++;
    const double d = std::abs( r.tot[0] - c.tot[0] ), m = std::max( std::abs( r.tot[0] ), std::abs( c.tot[0] ) );
    if( m > 0 ) worst = std::max( worst, d / m );
  }
  std::printf( "against the run: %ld of %zu integrals with other bits, %ld with another status, worst relative difference of the finite part %.2e\n",
               bits, calls.size(), codes, worst );
  if( out ) report( out );
  if( call_file )
  {
    FILE* f = std::fopen( call_file, "wb" );
    if( !f ) fail( std::string( "cannot write " ) + call_file );
    for( std::size_t i = 0; i < calls.size(); i++ )
    {
      const double h[4] = { double( calls[i].n ), double( calls[i].rank ), double( calls[i].ctmode ), double( results[i].status ) };
      std::fwrite( h, 8, 4, f );
      std::fwrite( results[i].tot, 16, 3, f );
    }
    std::fclose( f );
  }
  return 0;
}

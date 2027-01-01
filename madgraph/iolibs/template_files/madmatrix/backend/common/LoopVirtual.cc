// Copyright (C) 2026 UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// The one-loop virtual of LoopVirtual.h: MadLoop's reduction calls, stability test and return
// codes (madgraph/iolibs/template_files/loop_optimized/loop_matrix_standalone.inc, CT_interface.inc,
// TIR_interface.inc, helas_loop_amplitude.inc; Template/loop_material/StandAlone/SubProcesses/
// MadLoopCommons.inc and MadLoopParamReader.f), for one event at a time.
//
// Compile with -fno-fast-math -ffp-contract=off, and with MADMATRIX_LOOP_<library> for each
// reduction library the build links: MADMATRIX_LOOP_NINJA (libninja, in double precision),
// MADMATRIX_LOOP_COLLIER (libcollier, through LoopCollier.f90), MADMATRIX_LOOP_CUTTOOLS (CutTools'
// quadruple-precision build, through LoopCutTools.f90), MADMATRIX_LOOP_NINJARS (NinjaRS, through
// LoopNinjaRS.f90) and MADMATRIX_LOOP_TIRUST (TIRust, through LoopTIRust.f90); and with
// MADMATRIX_LOOP_<library>_QUAD for the quadruple precision of Ninja (its quadninja build, through
// LoopNinjaQuad.f90), NinjaRS and TIRust (their installs' quad_precision), which the rescue
// library calls and the double-precision build counts among the rescue's libraries
// (QP_TOOLS_AVAILABLE). The two builds take the same macros.

#include "LoopVirtual.h"

#include "Arithmetics/CompleXDW/DW.h"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <sstream>
#include <stdexcept>

#ifdef MADMATRIX_LOOP_COLLIER
#include <dlfcn.h>
#endif

#if defined( __FAST_MATH__ ) || ( defined( __FINITE_MATH_ONLY__ ) && __FINITE_MATH_ONLY__ )
#error "LoopVirtual.cc tests NaN and thresholds: compile it with -fno-fast-math"
#endif

#ifdef MADMATRIX_LOOP_NINJA
extern "C"
{
  // Ninja's C interface (ninja_wraps.cc), which MadLoop's mninja module calls: RealMomentum is four
  // doubles (E, px, py, pz), Complex std::complex<double>, s_mat column-major
  void ninja_tensor_evaluate_smat_cm_( const std::complex<double>* tensor, const int& n, const int& rank, double* s_mat,
                                       const double* p, const std::complex<double>* m2, const double& mur2,
                                       std::complex<double> tot[3], std::complex<double>& totr, int& return_status );
  void ninja_set_integral_library_( const int& flag );
  void ninja_clear_integral_cache_();
}
#endif

#ifdef MADMATRIX_LOOP_CUTTOOLS
extern "C"
{
  // LoopCutTools.f90: MadLoop's INITCT, and CTLOOP's call of CTSXCUT for one integral
  void madmatrix_cuttools_init( double thres, int looplib );
  void madmatrix_cuttools_loop( int ctmode, double lscale, double mu_r, int n, int rank, const double* pct, const std::complex<double>* m2,
                                const std::complex<double>* coefs, const double* dd, const int* powers, std::complex<double>* res );
}
#endif

#ifdef MADMATRIX_LOOP_COLLIER
extern "C"
{
  // LoopCollier.f90: COLLIER's routines, which this file calls as MadLoop's INITCOLLIER and
  // COLLIER_interface.inc call them
  void madmatrix_collier_init( int nmax, int rmax, int canoutput );
  void madmatrix_collier_set_req_acc( double acc );
  void madmatrix_collier_set_mode( int mode );
  void madmatrix_collier_init_cache_system( int ncaches, int nmax );
  void madmatrix_collier_switch_off_cache_system();
  void madmatrix_collier_switch_on_cache( int cache );
  void madmatrix_collier_switch_off_cache( int cache );
  void madmatrix_collier_switch_off_err_stop();
  void madmatrix_collier_init_event( int cache );
  void madmatrix_collier_set_delta_uv( double delta );
  void madmatrix_collier_set_delta_ir( double delta1, double delta2 );
  void madmatrix_collier_set_mu_uv2( double mu2 );
  void madmatrix_collier_set_mu_ir2( double mu2 );
  void madmatrix_collier_tnten( std::complex<double>* tn, const std::complex<double>* momvec, const std::complex<double>* mominv,
                                const std::complex<double>* masses2, int n, int rank, double* tnerr );
  std::intptr_t madmatrix_collier_data_address();
}
#endif

#if defined( MADMATRIX_LOOP_NINJA ) && defined( MADMATRIX_LOOP_NINJA_QUAD )
extern "C"
{
  // LoopNinjaQuad.f90: MP_NINJA_LOOP
  void madmatrix_ninja_qp( int ctmode, int n, int rank, const double* wdd, const int* mothers, const int* pairing,
                           const std::complex<double>* m2l, const double* dd, double mu_r, double osthres, double* res, int* flag );
}
#endif

#ifdef MADMATRIX_LOOP_NINJARS
extern "C"
{
  // LoopNinjaRS.f90: NINJARS_LOOP's reductions (a batch of plain ones, a compensated one) and MP_NINJARS_LOOP
  void madmatrix_ninjars_dp_batch( int n, int rank, int lanes, const std::complex<double>* coefs, const double* s, const double* p,
                                   const std::complex<double>* m2, const double* mur2, int pole_mode, int direction,
                                   std::complex<double>* res, int* statuses );
  void madmatrix_ninjars_dp_compensated( int n, int rank, const std::complex<double>* coefs, const double* s, const double* p,
                                         const std::complex<double>* m2, double mur2, int pole_mode,
                                         std::complex<double>* res, int* status );
  void madmatrix_ninjars_qp( int ctmode, int n, int rank, const double* wdd, const int* mothers, const int* pairing,
                             const std::complex<double>* m2l, const double* dd, double mu_r, double osthres, int pole_mode,
                             double* res, int* stable );
}
#endif

#ifdef MADMATRIX_LOOP_TIRUST
extern "C"
{
  // LoopTIRust.f90: TIRUST_SUPPORTS, INITIALIZE_TIRUST's pieces, TIRUST_SET_CACHE_BUDGET,
  // CLEAR_TIRUST_CACHE, TIRUST_TENSOR_DIAGNOSTIC's reduction and MP_TIRUST_LOOP
  int madmatrix_tirust_supports( int n, int rank );
  int madmatrix_tirust_generation();
  int madmatrix_tirust_register_plan( int n, int rank );
  int madmatrix_tirust_set_cache_budget( long long bytes );
  void madmatrix_tirust_clear_cache();
  void madmatrix_tirust_dp( int n, int rank, const double* shifts, const double* invariants, const std::complex<double>* masses,
                            double scale, int pole_mode, int check_pass, int cache_enabled, std::complex<double>* raw, int* status );
  void madmatrix_tirust_qp( int ctmode, int n, int rank, const double* wdd, const int* mothers, const int* pairing,
                            const std::complex<double>* m2l, const double* dd, double mu_r, double osthres, int pole_mode,
                            int global_cache, const int* map, double* res, int* stable );
}
#endif

namespace madmatrix
{
  namespace loop::inline MADMATRIX_LOOP_REDUCTIONS
  {
    namespace
    {
      typedef std::complex<double> cplx;

      [[noreturn]] void fail( const std::string& what ) { throw std::runtime_error( "MadMatrix virtual: " + what ); }

      // The number of coefficients of a polynomial of rank r in the four components of q
      int ncoef( const int r ) { return ( r + 1 ) * ( r + 2 ) * ( r + 3 ) * ( r + 4 ) / 24; }

      // The check of NINJA_LOOP and CTLOOP (CT_interface.inc, flags CT692 and CT95) that the n loop
      // momenta pl sum to zero within 1e-6 of the sum of their absolute values (at least 1e-6 of the
      // largest): ptot, their sum. False where MadLoop stops; Virtual flags the event instead
      [[maybe_unused]] bool loopConserves( const int n, const double ( *pl )[4], double ptot[4] )
      {
        double absp[4] = { 0., 0., 0., 0. };
        for( int k = 0; k < 4; k++ )
        {
          ptot[k] = 0.;
          for( int j = 0; j < n; j++ )
          {
            ptot[k] = ptot[k] + pl[j][k];
            absp[k] = absp[k] + std::abs( pl[j][k] );
          }
        }
        const double refp = std::max( std::max( absp[0], absp[1] ), std::max( absp[2], absp[3] ) );
        for( int k = 0; k < 4; k++ ) absp[k] = std::max( refp * 1e-6, absp[k] );
        if( refp > 1e-8 )
          for( int k = 0; k < 4; k++ )
            if( ptot[k] / absp[k] > 1e-6 ) return false;
        return true;
      }

      // The check of NINJARS_LOOP and TIRUST_TENSOR_DIAGNOSTIC that the n loop momenta pl sum to zero
      // (loopConserves' test on the absolute value of the sum), and the momenta of their
      // denominators into pn: the sum of all lines (zero up to rounding), then the sums of lines 1
      // to j, each accumulated in order from zero. False when the loop does not conserve momentum
      [[maybe_unused]] bool denominators( const int n, const double ( *pl )[4], double ( *pn )[4] )
      {
        double ptot[4], absp[4] = { 0., 0., 0., 0. };
        for( int k = 0; k < 4; k++ )
        {
          ptot[k] = 0.;
          for( int j = 0; j < n; j++ )
          {
            ptot[k] = ptot[k] + pl[j][k];
            absp[k] = absp[k] + std::abs( pl[j][k] );
          }
        }
        const double refp = std::max( std::max( absp[0], absp[1] ), std::max( absp[2], absp[3] ) );
        if( refp > 1e-8 )
          for( int k = 0; k < 4; k++ )
            if( std::abs( ptot[k] ) / std::max( refp * 1e-6, absp[k] ) > 1e-6 ) return false;
        for( int k = 0; k < 4; k++ )
        {
          pn[0][k] = ptot[k];
          double sum = 0.;
          for( int j = 1; j < n; j++ )
          {
            sum = sum + pl[j - 1][k];
            pn[j][k] = sum;
          }
        }
        return true;
      }

      // The coefficients of an integral of rank rank for q -> -q (INVERT_MOMENTA_IN_POLYNOMIAL: those
      // of odd rank change sign), into out
      [[maybe_unused]] void invertCoefficients( const int rank, const std::complex<double>* coefs, std::complex<double>* out )
      {
        for( int r = 0, c = 0; r <= rank; r++ )
          for( ; c < ncoef( r ); c++ ) out[c] = r % 2 == 1 ? -coefs[c] : coefs[c];
      }

      // ---- MadLoopParams.dat (MadLoopParamReader.f) ----

      // The first word of each line that has one: what a list-directed READ(*) of one value takes
      // from a record (a blank, comma or slash ends it). A blank record is skipped, as the READ then
      // goes on to the next one.
      std::vector<std::string> firstWords( std::istream& in )
      {
        std::vector<std::string> out;
        std::string line;
        while( std::getline( in, line ) )
        {
          const size_t b = line.find_first_not_of( " \t\r" );
          if( b == std::string::npos ) continue;
          const size_t e = line.find_first_of( " \t\r,/", b );
          out.push_back( line.substr( b, e == std::string::npos ? std::string::npos : e - b ) );
        }
        return out;
      }

      [[noreturn]] void badValue( const std::string& key, const std::string& value, const char* type )
      {
        fail( "MadLoopParams.dat: the value '" + value + "' of #" + key + " is not " + type );
      }

      long long toInteger( const std::string& key, const std::string& value )
      {
        char* end = nullptr;
        errno = 0;
        const long long v = std::strtoll( value.c_str(), &end, 10 );
        if( value.empty() || *end != '\0' || errno != 0 ) badValue( key, value, "an integer" );
        return v;
      }

      int toInt( const std::string& key, const std::string& value )
      {
        const long long v = toInteger( key, value );
        if( v < std::numeric_limits<int>::min() || v > std::numeric_limits<int>::max() ) badValue( key, value, "an integer" );
        return static_cast<int>( v );
      }

      // Fortran's real forms: 1.0d-3, 1.E-3, 1, .5
      double toReal( const std::string& key, const std::string& value )
      {
        std::string v = value;
        for( char& c: v )
          if( c == 'd' || c == 'D' || c == 'q' || c == 'Q' ) c = 'e';
        char* end = nullptr;
        errno = 0;
        const double x = std::strtod( v.c_str(), &end );
        if( v.empty() || *end != '\0' || errno == ERANGE || !std::isfinite( x ) ) badValue( key, value, "a real number" );
        return x;
      }

      // Fortran's logical forms: T, .T, .TRUE., f, .false. (an optional period, then T or F)
      bool toBool( const std::string& key, const std::string& value )
      {
        const size_t i = !value.empty() && value[0] == '.' ? 1 : 0;
        if( i < value.size() && ( value[i] == 't' || value[i] == 'T' ) ) return true;
        if( i < value.size() && ( value[i] == 'f' || value[i] == 'F' ) ) return false;
        badValue( key, value, "a logical" );
      }

      // MLReductionLib: numbers separated by |, each one digit; the first of a repeated one is kept
      std::vector<int> toLibraries( const std::string& value )
      {
        std::vector<int> out;
        size_t start = 0;
        for( ;; )
        {
          const size_t bar = value.find( '|', start );
          const std::string piece = value.substr( start, bar == std::string::npos ? std::string::npos : bar - start );
          if( piece.size() != 1 || piece[0] < '1' || piece[0] > '9' ) fail( "MLReductionLib is wrong: " + value );
          const int lib = piece[0] - '0';
          if( lib == PJFRY )
            fail( "PJFry (MLReductionLib=2) has been retired. Select NinjaRS with MLReductionLib=8 or another supported backend." );
          if( std::find( out.begin(), out.end(), lib ) == out.end() ) out.push_back( lib );
          if( bar == std::string::npos ) break;
          start = bar + 1;
        }
        return out;
      }

      // ---- the reductions ----

      // DETECT_LOOPLIB (MadLoopCommons.inc): whether a library reduces an integral of n lines and
      // rank rank
      bool detect( const int library, const int n, const int rank, const bool heft, const int maxspin, const int colliermode )
      {
        switch( library )
        {
          case CUTTOOLS:
          {
            const int maxrank = maxspin <= 3 && heft ? n + 1 : n;
            return !( rank > maxrank || n > 10 );
          }
          case NINJA: return !( n + 1 < rank || rank >= 20 );
          case COLLIER: return colliermode == 1 || !( n > 6 || rank > n );
          case NINJARS: return n >= 1 && rank >= 0 && rank <= n + 2;
          case TIRUST: return n >= 1 && n <= 6 && rank >= 0 && rank <= 6;
          default: return false;
        }
      }

      // SET_RET_CODE_U (MadLoopCommons.inc)
      int retCodeU( const int library, const bool quad, const bool stable )
      {
        if( !stable ) return 0;
        if( quad )
        {
          switch( library )
          {
            case CUTTOOLS: return 9;
            case NINJA: return 8;
            case NINJARS: return 2;
            case TIRUST: return 3;
            default: fail( "Requested library has no quadruple precision adapter" );
          }
        }
        if( library == NINJARS ) return 2;
        if( library == TIRUST ) return 3;
        return library;
      }

      // SWITCH_ORDER (TIR_interface.inc): the loop read the other way, for the loop-direction test
      [[maybe_unused]] void switchOrder( const int ctmode, const int n, double ( *pl )[4], cplx* m2l )
      {
        if( ( ctmode != 2 && ctmode != 5 ) || n <= 2 ) return;
        cplx m[16];
        double p[16][4];
        for( int i = 1; i < n; i++ ) m[i] = m2l[n - i];
        for( int i = 1; i < n; i++ ) m2l[i] = m[i];
        for( int i = 0; i < n; i++ )
          for( int k = 0; k < 4; k++ ) p[i][k] = -pl[n - 1 - i][k];
        for( int i = 0; i < n; i++ )
          for( int k = 0; k < 4; k++ ) pl[i][k] = p[i][k];
      }

#ifdef MADMATRIX_LOOP_COLLIER
      // SWITCH_ORDER's reversal of PDEN, the momenta of the denominators (lines 1 to n - 1)
      void switchDenominators( const int ctmode, const int n, double ( *pden )[4] )
      {
        if( ( ctmode != 2 && ctmode != 5 ) || n <= 2 ) return;
        double p[16][4];
        for( int i = 0; i < n - 1; i++ )
          for( int k = 0; k < 4; k++ ) p[n - 2 - i][k] = pden[i][k];
        for( int i = 0; i < n - 1; i++ )
          for( int k = 0; k < 4; k++ ) pden[i][k] = p[i][k];
      }

      // COLLIER's global state, which every Virtual of the loaded image (the library or program
      // this file is built into) shares: its initialisation (INITCOLLIER) for the largest loop and
      // rank of the processes, the caches handed out, and the cache switched on. It is right only
      // when the image has its own COLLIER (linked statically, with hidden symbols): two images
      // sharing one COLLIER would set each other's caches up again and hand out the same cache
      // numbers. collierInOwnImage checks it, unless Virtual::shareCollier says that the program
      // keeps the images' COLLIER use apart itself. COLLIER runs on one thread.
      struct CollierSystem
      {
        bool initialised = false;
        int nmax = 0, rmax = 0, ncaches = 0;
        double reqacc = 0;
        int mode = 0, global_cache = 0;
        bool can_output = false;
        long generation = 0; // InitCacheSystem_cll calls: a process's call counts are valid for one
        int on = 0;          // the cache switched on (0: none)
      };
      CollierSystem& collierSystem()
      {
        static CollierSystem system;
        return system;
      }
      bool& collierShared()
      {
        static bool shared = false;
        return shared;
      }
      // whether the COLLIER that this image calls is in this image (see CollierSystem)
      bool collierInOwnImage()
      {
        Dl_info mine{}, theirs{};
        if( !dladdr( reinterpret_cast<const void*>( &collierSystem() ), &mine ) ||
            !dladdr( reinterpret_cast<const void*>( madmatrix_collier_data_address() ), &theirs ) )
          return false;
        return mine.dli_fbase == theirs.dli_fbase;
      }
      // the global cache, as INITCOLLIER sets it up: every cache switched off
      void collierCaches( CollierSystem& c )
      {
        madmatrix_collier_init_cache_system( std::max( 1, c.ncaches ), c.global_cache == -1 ? c.nmax : c.global_cache );
        madmatrix_collier_switch_off_cache_system();
        c.generation++;
        c.on = 0;
      }
      // INITCOLLIER, for the system's present sizes
      void collierInitialise( CollierSystem& c )
      {
        madmatrix_collier_init( c.nmax, c.rmax, c.can_output ? 1 : 0 );
        madmatrix_collier_set_req_acc( c.reqacc );
        madmatrix_collier_set_mode( c.mode );
        if( c.global_cache != 0 ) collierCaches( c );
        madmatrix_collier_switch_off_err_stop();
        c.initialised = true;
      }
#endif

      // BUILD_KINEMATIC_MATRIX (CT_interface.inc): s(i, j) = (p_i - p_j)^2 - m_i^2 - m_j^2 with
      // MadLoop's on-shell thresholds, then Ninja's real form, s(i, j) + m_i^2 + m_j^2, column-major
      [[maybe_unused]] void kinematicMatrix( const int n, const double ( *p )[4], const cplx* m2l, const double osthres, double* real_s )
      {
        for( int i = 0; i < n; i++ )
          for( int j = 0; j < n; j++ )
          {
            cplx s;
            if( i == j )
              s = -( m2l[i] + m2l[j] );
            else
            {
              cplx diffsq = ( cplx( p[i][0], 0. ) - cplx( p[j][0], 0. ) ) * ( cplx( p[i][0], 0. ) - cplx( p[j][0], 0. ) );
              for( int k = 1; k < 4; k++ )
              {
                const cplx d = cplx( p[i][k], 0. ) - cplx( p[j][k], 0. );
                diffsq = diffsq - d * d;
              }
              s = diffsq - m2l[i] - m2l[j];
              if( std::abs( m2l[i] ) != 0. && std::abs( ( diffsq - m2l[i] ) / m2l[i] ) < osthres ) s = -m2l[j];
              if( std::abs( m2l[j] ) != 0. && std::abs( ( diffsq - m2l[j] ) / m2l[j] ) < osthres ) s = -m2l[i];
              double ref = std::abs( p[i][0] ) + std::abs( p[j][0] );
              ref = ( ref / 2. ) * ( ref / 2. );
              if( ref != 0. && std::abs( diffsq / ref ) < osthres ) s = -( m2l[i] + m2l[j] );
            }
            real_s[i + n * j] = ( s + m2l[i] + m2l[j] ).real();
          }
      }

      // The invariants of a kinematic matrix, each replaced by the first one of the pass that it
      // equals up to rounding (seen has those). Two loops with the same invariant add its momenta in
      // different orders; with the same bits, they share the master integrals that NinjaRS keeps
      [[maybe_unused]] void shareInvariants( const int n, double* real_s, std::vector<double>& seen )
      {
        constexpr double tolerance = 1e-12; // relative; the stability test's is 1e-3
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

      // COMPUTE_ACCURACY (loop_matrix.f) of length evaluations res[j][k * nc + s] (k the order in
      // epsilon, s the squared order): the estimate (the middle of the extremes) and the accuracy
      // of each squared order. MAXVAL and MINVAL as gfortran's, which skip NaN. A non-finite
      // value gives 1e99: MadLoop tests NaN only, so that an infinity would be stable there.
      void computeAccuracy( const std::vector<std::vector<double>>& res, const int length, const int nc, const bool* chosen,
                            const bool first, std::vector<double>& acc, std::vector<double>& estimate )
      {
        const double nan = std::numeric_limits<double>::quiet_NaN();
        for( int s = 0; s < nc; s++ )
        {
          double accuracies[3];
          for( int k = 0; k < 3; k++ )
          {
            double hi = nan, lo = nan;
            for( int j = 0; j < length; j++ )
            {
              const double v = res[j][k * nc + s];
              if( std::isnan( v ) ) continue;
              if( std::isnan( hi ) || v > hi ) hi = v;
              if( std::isnan( lo ) || v < lo ) lo = v;
            }
            const double diff = hi - lo, avg = ( hi + lo ) / 2.0;
            estimate[k * nc + s] = avg;
            accuracies[k] = avg == 0.0 ? diff : diff / std::abs( avg );
          }
          double a = 0.0, avg = 0.0;
          for( int k = 0; k < 3; k++ )
          {
            a = a + accuracies[k] * std::abs( estimate[k * nc + s] );
            avg = avg + estimate[k * nc + s];
          }
          if( avg != 0.0 ) a = a / ( std::abs( avg ) / 3.0 );
          // COLLIER with its internal stability test: its first evaluation is the estimate
          if( first )
            for( int k = 0; k < 3; k++ ) estimate[k * nc + s] = res[0][k * nc + s];
          if( s != 0 && !chosen[s - 1] ) a = 0.0;
          for( int k = 0; k < 3; k++ )
            for( int j = 0; j < length; j++ )
              if( !std::isfinite( res[j][k * nc + s] ) ) a = 1.0e99;
          acc[s] = a;
        }
      }

      // The end of SLOOPMATRIXHEL_FLAVOR: the best estimate estimate[3][nsqso + 1] into ANS(1:3), the
      // sum of the squared orders asked for into ANS(k, 0), the accuracies and the return code
      void finishAnswer( const Process& P, const std::vector<double>& estimate, const std::vector<double>& accuracy, const int H,
                         const int T, const int U, Answer& out )
      {
        const int ns = P.nsqso, nc = ns + 1;
        for( int k = 0; k < 3; k++ )
          for( int s = 0; s < nc; s++ ) out.ans[( k + 1 ) * out.ncolumns + s] = estimate[k * nc + s];
        for( int k = 1; k <= 3; k++ )
        {
          double sum = 0.;
          for( int s = 1; s <= ns; s++ )
            if( P.chosen_sqso[s - 1] ) sum = sum + out.ans[k * out.ncolumns + s];
          out.ans[k * out.ncolumns] = sum;
        }
        for( int s = 0; s < nc; s++ ) out.prec[s] = accuracy[s];
        out.ret_code = 100 * H + 10 * T + U;
      }

      // ---- MadLoop's helicity and loop filters (loop_matrix_standalone.inc) ----

      constexpr int HELOFFSET = 10000;

      // ISZERO without its LOOP argument (-1): |x| / |ref| below ZeroThres. A zero reference stops MadLoop
      bool isZero( const double x, const double ref, const double thres )
      {
        if( std::abs( ref ) == 0. ) fail( "##E02 ERROR Reference value for comparison is zero." );
        return std::abs( x ) / std::abs( ref ) < thres;
      }

      // ISSAME: w when the three orders in epsilon of a[3] are w times those of b[3], for w = 1, or
      // also -1 when usemax or HelInitStartOver; 0 when none
      int isSame( const double* a, const double* b, const double ref, const bool usemax, const bool startover, const double thres )
      {
        const int weights[2] = { 1, -1 };
        const int n = !startover && !usemax ? 1 : 2;
        for( int i = 0; i < n; i++ )
        {
          bool same = true;
          for( int j = 0; j < 3 && same; j++ )
          {
            if( isZero( std::abs( b[j] ), ref, thres ) )
              same = isZero( std::abs( b[j] ) + std::abs( a[j] ), ref, thres );
            else
              same = isZero( std::abs( a[j] / b[j] - double( weights[i] ) ), 1.0, thres );
          }
          if( same ) return weights[i];
        }
        return 0;
      }

      // Fortran's list-directed input of the filter files, one READ at a time: the values of the
      // next records (a blank record is skipped, the rest of the last record read is not used)
      class ListedInput
      {
      public:
        explicit ListedInput( const std::string& path ) : m_in( path ) {}
        bool open() const { return bool( m_in ); }
        // the next n values of a READ: false at the end of the file (MadLoop's END=)
        bool read( const int n, std::vector<std::string>& values )
        {
          values.clear();
          std::string line;
          while( int( values.size() ) < n )
          {
            if( !std::getline( m_in, line ) ) return false;
            std::string value;
            for( const char c: line + " " )
            {
              if( c == ' ' || c == '\t' || c == ',' || c == '\r' )
              {
                if( !value.empty() && int( values.size() ) < n ) values.push_back( value );
                value.clear();
              }
              else
                value += c;
            }
          }
          return true;
        }

      private:
        std::ifstream m_in;
      };

      int listedInteger( const std::string& v, const std::string& file )
      {
        char* end = nullptr;
        errno = 0;
        const long x = std::strtol( v.c_str(), &end, 10 );
        if( *end != '\0' || errno != 0 || x < std::numeric_limits<int>::min() || x > std::numeric_limits<int>::max() )
          fail( "Bad integer '" + v + "' in " + file );
        return int( x );
      }

      bool listedLogical( const std::string& v, const std::string& file )
      {
        const size_t i = v[0] == '.' ? 1 : 0;
        if( i < v.size() && ( v[i] == 'T' || v[i] == 't' ) ) return true;
        if( i < v.size() && ( v[i] == 'F' || v[i] == 'f' ) ) return false;
        fail( "Bad logical value '" + v + "' in " + file );
      }

      // OPEN with STATUS='NEW': null when the file exists or cannot be made (MadLoop's ERR= then
      // skips the WRITE)
      FILE* openNew( const std::string& path ) { return std::fopen( path.c_str(), "wx" ); }

      // Fortran's list-directed output of a double (gfortran's 1PG25.17E3, near enough for a message)
      std::string listed( const double x )
      {
        char buffer[40];
        std::snprintf( buffer, sizeof( buffer ), " %24.16E", x );
        return buffer;
      }
    } // namespace

    Params Params::read( const std::string& path )
    {
      std::ifstream in( path );
      if( !in ) fail( "##E00 Error:: MadLoop parameter file " + path + " could not be found or is malformed. Please specify it." );
      const std::vector<std::string> words = firstWords( in );
      Params p;
      for( size_t i = 0; i < words.size(); i++ )
      {
        if( words[i].empty() || words[i][0] != '#' ) continue;
        if( i + 1 == words.size() ) break; // MadLoop's READ meets the end of the file
        const std::string key = words[i].substr( 1 ), value = words[++i];
        const auto range = []( const bool ok, const char* what ) {
          if( !ok ) fail( std::string( "MadLoopParams.dat: " ) + what );
        };
        if( key == "CTModeInit" )
        {
          p.ctmode_init = toInt( key, value );
          range( p.ctmode_init >= 0 && p.ctmode_init <= 6, "CTModeInit must be >= 0 and <=6." );
        }
        else if( key == "CTModeRun" )
        {
          p.ctmode_run = toInt( key, value );
          range( p.ctmode_run >= -1 && p.ctmode_run <= 6, "CTModeRun must be >= -1 and <=6." );
        }
        else if( key == "LoopPoleMode" )
        {
          p.loop_pole_mode = toInt( key, value );
          range( p.loop_pole_mode >= -1 && p.loop_pole_mode <= 3, "LoopPoleMode must be -1, 0, 1, 2 or 3." );
        }
        else if( key == "TIRustComputeFinite" )
          p.tirust_compute_finite = toBool( key, value );
        else if( key == "UseQPIntegrandForTIRust" )
          p.use_qp_integrand_for_tirust = toBool( key, value );
        else if( key == "TIRustGlobalCache" )
        {
          p.tirust_global_cache = toInt( key, value );
          range( p.tirust_global_cache >= -1, "TIRustGlobalCache must be >= -1" );
        }
        else if( key == "TIRustCacheMaxBytes" )
        {
          p.tirust_cache_max_bytes = toInteger( key, value );
          range( p.tirust_cache_max_bytes >= 0, "TIRustCacheMaxBytes must be nonnegative" );
        }
        else if( key == "COLLIERGlobalCache" )
        {
          p.collier_global_cache = toInt( key, value );
          range( p.collier_global_cache >= -1, "COLLIERGlobalCache must be >= -1" );
        }
        else if( key == "NRotations_DP" )
        {
          p.nrotations_dp = toInt( key, value );
          range( p.nrotations_dp >= 0 && p.nrotations_dp <= 2, "NRotations_DP must be >= 0 and <=2." );
        }
        else if( key == "NRotations_QP" )
        {
          p.nrotations_qp = toInt( key, value );
          range( p.nrotations_qp >= 0 && p.nrotations_qp <= 2, "NRotations_QP must be >= 0 and <=2." );
        }
        else if( key == "MLStabThres" )
        {
          p.mlstabthres = toReal( key, value );
          range( p.mlstabthres >= 0., "MLStabThres must be >= 0" );
        }
        else if( key == "COLLIERRequiredAccuracy" )
        {
          p.collier_required_accuracy = toReal( key, value );
          range( p.collier_required_accuracy > 0. || p.collier_required_accuracy == -1., "COLLIERRequiredAccuracy must be > 0 or = -1.0" );
        }
        else if( key == "CTLoopLibrary" )
        {
          p.ctlooplibrary = toInt( key, value );
          range( p.ctlooplibrary >= 2 && p.ctlooplibrary <= 3, "CTLoopLibrary must be >= 2 and <=3." );
        }
        else if( key == "CTStabThres" )
        {
          p.ctstabthres = toReal( key, value );
          range( p.ctstabthres > 0., "CTStabThres must be > 0" );
        }
        else if( key == "ZeroThres" )
        {
          p.zero_thres = toReal( key, value );
          range( p.zero_thres > 0., "ZeroThres must be > 0" );
        }
        else if( key == "OSThres" )
        {
          p.os_thres = toReal( key, value );
          range( p.os_thres > 0., "OSThres must be > 0" );
        }
        else if( key == "CheckCycle" )
        {
          p.checkcycle = toInt( key, value );
          range( p.checkcycle >= 1, "CheckCycle must be >= 1" );
        }
        else if( key == "MaxAttempts" )
        {
          p.maxattempts = toInt( key, value );
          range( p.maxattempts >= 1, "MaxAttempts must be >= 1" );
        }
        else if( key == "COLLIERComputeUVpoles" )
          p.collier_compute_uv_poles = toBool( key, value );
        else if( key == "COLLIERComputeIRpoles" )
          p.collier_compute_ir_poles = toBool( key, value );
        else if( key == "COLLIERUseInternalStabilityTest" )
          p.collier_use_internal_stability_test = toBool( key, value );
        else if( key == "COLLIERUseCacheForPoles" )
          p.collier_use_cache_for_poles = toBool( key, value );
        else if( key == "COLLIERCanOutput" )
          p.collier_can_output = toBool( key, value );
        else if( key == "UseLoopFilter" )
          p.use_loop_filter = toBool( key, value );
        else if( key == "DoubleCheckHelicityFilter" )
          p.double_check_helicity_filter = toBool( key, value );
        else if( key == "LoopInitStartOver" )
          p.loop_init_start_over = toBool( key, value );
        else if( key == "HelInitStartOver" )
          p.hel_init_start_over = toBool( key, value );
        else if( key == "WriteOutFilters" )
          p.write_out_filters = toBool( key, value );
        else if( key == "UseQPIntegrandForNinja" )
          p.use_qp_integrand_for_ninja = toBool( key, value );
        else if( key == "UseQPIntegrandForNinjaRS" )
          p.use_qp_integrand_for_ninjars = toBool( key, value );
        else if( key == "UseQPIntegrandForCutTools" )
          p.use_qp_integrand_for_cuttools = toBool( key, value );
        else if( key == "ImprovePSPoint" )
        {
          p.improve_ps_point = toInt( key, value );
          range( p.improve_ps_point >= -1 && p.improve_ps_point <= 2, "ImprovePSPoint must be >= -1 and <=2." );
        }
        else if( key == "HelicityFilterLevel" )
        {
          p.helicity_filter_level = toInt( key, value );
          range( p.helicity_filter_level >= 0 && p.helicity_filter_level <= 2, "HelicityFilterLevel must be >= 0 and <=2." );
        }
        else if( key == "MLReductionLib" )
          p.libraries = toLibraries( value );
        else if( key == "COLLIERMode" )
        {
          p.collier_mode = toInt( key, value );
          range( p.collier_mode >= 1 && p.collier_mode <= 3, "COLLIERMode must be >=1 and <=3." );
        }
        else if( key == "IREGIRECY" )
          p.iregi_recy = toBool( key, value );
        else if( key == "IREGIMODE" )
        {
          p.iregi_mode = toInt( key, value );
          range( p.iregi_mode >= 0 && p.iregi_mode <= 2, "IREGIMODE must be >=0 and <=2." );
        }
        else
          fail( "MadLoopParams.dat: the parameter name " + key + " is not recognised" );
      }
      return p;
    }

    bool libraryAvailable( const int library )
    {
      switch( library )
      {
#ifdef MADMATRIX_LOOP_NINJA
        case NINJA: return true;
#endif
#ifdef MADMATRIX_LOOP_COLLIER
        case COLLIER: return true;
#endif
#ifdef MADMATRIX_LOOP_CUTTOOLS
        case CUTTOOLS: return true;
#endif
#ifdef MADMATRIX_LOOP_NINJARS
        case NINJARS: return true;
#endif
#ifdef MADMATRIX_LOOP_TIRUST
        case TIRUST: return true;
#endif
        default: return false;
      }
    }

    // LOOPLIBS_QPAVAILABLE: CutTools always, Ninja, NinjaRS and TIRust when their quadruple
    // precision is in the build
    bool libraryQuadAvailable( [[maybe_unused]] const int library )
    {
#ifdef MADMATRIX_LOOP_CUTTOOLS
      if( library == CUTTOOLS ) return true;
#endif
#if defined( MADMATRIX_LOOP_NINJA ) && defined( MADMATRIX_LOOP_NINJA_QUAD )
      if( library == NINJA ) return true;
#endif
#if defined( MADMATRIX_LOOP_NINJARS ) && defined( MADMATRIX_LOOP_NINJARS_QUAD )
      if( library == NINJARS ) return true;
#endif
#if defined( MADMATRIX_LOOP_TIRUST ) && defined( MADMATRIX_LOOP_TIRUST_QUAD )
      if( library == TIRUST ) return true;
#endif
      return false;
    }

    Virtual::Virtual( const Process& process, const Params& params, const bool rescue, const std::string& filters )
      : m_filters( filters ), m_process( process ), m_params( params ), m_rescue( rescue )
    {
      Params& p = m_params;
      const Process& P = m_process;
      // ML_INIT: no filters for a process whose MadLoop filters are off (FILTER_FLAV_IDX = 0, a
      // grouped standalone output)
      if( P.filter_flavor == 0 )
      {
        p.use_loop_filter = false;
        p.helicity_filter_level = 0;
        p.double_check_helicity_filter = false;
      }
      if( P.filter_flavor < -1 || P.filter_flavor > P.nflavors ) fail( "a filter flavour the process lacks" );
      if( P.filter_flavor == -1 && ( !P.filter_slots || P.nfilterslots < 1 ) ) fail( "a filter per row without the slots of the rows" );
      if( p.nrotations_dp != 0 || p.nrotations_qp != 0 )
        fail( "the rotation tests (NRotations_DP, NRotations_QP) are not supported: set both to 0" );
      if( p.ctmode_run < -1 || p.ctmode_run > 2 || p.ctmode_run == 0 )
        fail( "CTModeRun must be -1, 1 or 2: the modes 0 and 4 to 6 (quadruple precision) are not in this build" );
      if( P.nexternal < 3 || P.nexternal > 16 ) fail( "a process of 3 to 16 legs" );
      // the rescue improves every point (SET_MP_PS)
      if( ( p.improve_ps_point >= 0 || rescue ) && ( P.ninitial < 1 || P.ninitial > 2 || !P.external_masses || !P.external_offshell ) )
        fail( "ImprovePSPoint >= 0 and the rescue need the masses of the legs" );
      if( !p.tirust_compute_finite ) fail( "Poles-only tensors are not complete amplitudes (TIRustComputeFinite)" );
      if( p.loop_pole_mode > 0 ) fail( "LoopPoleMode 1 to 3 (the diagnostic pole modes) are not in this build" );
      // MLReductionLib: as MadLoop's ML_INIT, the libraries the build lacks are skipped, after the
      // message for a lone NinjaRS or TIRust. IREGI, Golem95 and Samurai have no C++ interface.
      if( p.libraries.size() == 1 && p.libraries[0] == NINJARS && !libraryAvailable( NINJARS ) )
        fail( "NinjaRS (MLReductionLib=8) is unavailable in this build: Requested NinjaRS backend is unavailable." );
      if( p.libraries.size() == 1 && p.libraries[0] == TIRUST && !libraryAvailable( TIRUST ) )
        fail( "TIRust (MLReductionLib=9) is unavailable in this build: Requested TIRust backend is unavailable." );
      std::vector<int> kept;
      for( const int lib: p.libraries )
      {
        if( lib == IREGI || lib == GOLEM || lib == SAMURAI )
        {
          std::cerr << "MadMatrix virtual: MLReductionLib " << lib << " (IREGI, Golem95 or Samurai) has no C++ interface: skipped" << std::endl;
          continue;
        }
        if( libraryAvailable( lib ) ) kept.push_back( lib );
      }
      if( kept.empty() ) fail( "No available loop reduction lib is provided. Make sure MLReductionLib is correct." );
      for( const int lib: kept ) m_quad = m_quad || libraryQuadAvailable( lib );
      if( rescue )
      {
        // INDEX_QP_TOOLS: the libraries with a quadruple-precision mode, in MLReductionLib's order
        std::vector<int> quad;
        for( const int lib: kept )
          if( libraryQuadAvailable( lib ) ) quad.push_back( lib );
        if( quad.empty() ) fail( "No qp tools available, please make sure MLReductionLib is correct" );
        kept = quad;
      }
      p.libraries = kept;
      // With ImprovePSPoint -1 and UseQPIntegrandFor<library> .FALSE., MadLoop's rescue computes the
      // double-precision coefficients again at the improved momenta (MP_COMPUTE_LOOP_COEFS), which
      // the double-precision pass did not use
      if( m_quad && p.improve_ps_point < 0 )
        for( const int lib: kept )
          if( libraryQuadAvailable( lib ) )
          {
            if( !quadIntegrand( lib ) )
              fail( "UseQPIntegrandFor<library> .FALSE. with ImprovePSPoint -1 is not in this build: set ImprovePSPoint "
                    "to 0, 1 or 2, or UseQPIntegrandFor<library> to .TRUE." );
            break;
          }
      // Ninja, NinjaRS and TIRust take the loop momenta of the rescue's own wavefunctions in
      // quadruple precision (MP_PL, from MP_W), which a rescue with its integrand in double
      // precision (UseQPIntegrandFor<its first library> .FALSE.) does not compute
      if( rescue && !quadIntegrand( kept[0] ) )
        for( const int lib: kept )
          if( lib == NINJA || lib == NINJARS || lib == TIRUST )
            fail( "the rescue through Ninja, NinjaRS or TIRust with its integrand in double precision (UseQPIntegrandFor"
                  "<library> .FALSE. for its first library) is not in this build" );
      // every reduction's rank and number of lines within what the arrays hold
      for( int k = 0; k < P.nreductions; k++ )
      {
        const int g = P.reduction_group[k];
        if( g < 0 || g >= P.ngroups || P.group_denominators[g] < 1 || P.group_denominators[g] > 16 ||
            ncoef( P.reduction_rank[k] ) > P.loopmaxcoefs )
          fail( "a loop group out of the driver's range" );
      }
      m_pl.resize( 4 * 16 );
      m_coefs.resize( P.loopmaxcoefs );
      m_res.assign( 2, std::vector<double>( 3 * ( P.nsqso + 1 ) ) );
      m_lr.assign( 3 * P.nsqso * std::max( 1, P.ngroups ), 0. );
      // COLLIER: the poles it computes (ML_LOOP_POLE_FLAGS), its integrals of an event, its caches
      m_collier = std::find( kept.begin(), kept.end(), int( COLLIER ) ) != kept.end();
      m_collier_uv = p.collier_compute_uv_poles;
      m_collier_ir = p.collier_compute_ir_poles;
      if( p.loop_pole_mode >= 0 )
      {
        m_collier_uv = p.loop_pole_mode == 0 || p.loop_pole_mode == 1;
        m_collier_ir = p.loop_pole_mode == 0 || p.loop_pole_mode == 2;
      }
      // The filters. BYPASS_FILTERS for every call: the explicit pole modes (refused above), and
      // COLLIER's legacy pole switches, whose filters may have been set up without a pole origin
      m_bypass_filters = p.loop_pole_mode > 0 || ( p.loop_pole_mode == 0 && m_collier && !( p.collier_compute_uv_poles && p.collier_compute_ir_poles ) );
      m_acc.assign( P.nsqso + 1, 1.0 ); // COMMON ACC's DATA: ACCURACY 1, H = 1, T = 1, U = 0
      if( !rescue )
      {
        // LOCAL_ML_INIT: no helicity filter for 2 > 1 and 1 > 2, whose zero helicities depend on the
        // frame, and a dummy filter file
        if( P.nexternal <= 3 && p.helicity_filter_level != 0 )
        {
          std::cerr << " ##INFO: Helicity filter deactivated for 2>1 and 1>2 processes." << std::endl;
          p.helicity_filter_level = 0;
          if( FILE* f = m_filters.empty() ? nullptr : openNew( m_filters + "HelFilter.dat" ) )
          {
            for( int h = 0; h < P.ncomb; h++ ) std::fprintf( f, "%12d\n", 1 );
            std::fclose( f );
          }
        }
        m_filters_on = !m_bypass_filters && ( p.helicity_filter_level != 0 || p.use_loop_filter );
        if( m_filters_on && p.ctmode_init != 1 && p.ctmode_init != 2 )
          fail( "CTModeInit must be 1 or 2 with the helicity or loop filter: the set-up of the filters in the modes 0 and "
                "4 to 6 (quadruple precision) is not in this build" );
        if( m_filters_on && m_filters.empty() ) fail( "the helicity and loop filters without the path of their files" );
        Slot slot;
        slot.goodhel.assign( P.ncomb, 1 );
        slot.goodamp.assign( P.ngroups * P.nsqso, 1 );
        slot.loopfilterbuff.assign( P.ngroups * P.nsqso, 0 );
        m_slots.assign( P.filter_flavor == -1 ? P.nfilterslots : 1, slot );
        m_helsaved.assign( 3 * P.ncomb, 0. );
      }
      m_tirust = std::find( kept.begin(), kept.end(), int( TIRUST ) ) != kept.end();
      if( m_collier || m_tirust )
      {
        m_tir.assign( 2 * 3 * P.loopmaxcoefs * std::max( 1, P.ngroups ), 0. );
        m_tir_state.assign( 2 * std::max( 1, P.ngroups ), 0 );
      }
      if( m_tirust )
      {
        if( !P.coefficient_powers ) fail( "TIRust without the powers of q of the coefficients" );
        // TIRUST_MAP (q_polynomial.py's get_TIRUST_mapping): TIRust's packed order runs over the
        // ranks and, within one, over the powers of q0, then q1, then q2, each decreasing
        std::map<long, int> packed;
        for( int r = 0; r <= P.maxrank; r++ )
          for( int t = r; t >= 0; t-- )
            for( int x = r - t; x >= 0; x-- )
              for( int y = r - t - x; y >= 0; y-- )
                packed.emplace( ( ( long( t ) * 64 + x ) * 64 + y ) * 64 + ( r - t - x - y ), int( packed.size() ) + 1 );
        m_tirust_map.resize( P.loopmaxcoefs );
        for( int i = 0; i < P.loopmaxcoefs; i++ )
        {
          const int* w = P.coefficient_powers + 4 * i;
          const auto at = packed.find( ( ( long( w[0] ) * 64 + w[1] ) * 64 + w[2] ) * 64 + w[3] );
          if( at == packed.end() ) fail( "a coefficient beyond the process's largest rank" );
          m_tirust_map[i] = at->second;
        }
        // INITIALIZE_TIRUST's plans: the (lines, rank) of the reductions, within TIRust's range
        for( int k = 0; k < P.nreductions; k++ )
        {
          const int n = P.group_denominators[P.reduction_group[k]], r = P.reduction_rank[k];
          if( n < 1 || n > 6 || r < 0 || r > 6 ) continue;
          bool seen = false;
          for( std::size_t q = 0; q < m_tirust_plans.size(); q += 2 ) seen = seen || ( m_tirust_plans[q] == n && m_tirust_plans[q + 1] == r );
          if( !seen )
          {
            m_tirust_plans.push_back( n );
            m_tirust_plans.push_back( r );
          }
        }
        m_tirust_raw.resize( 4 * P.loopmaxcoefs );
      }
      if( m_collier )
      {
        const int r1 = P.maxrank + 1;
        m_tir_err.assign( r1 * std::max( 1, P.ngroups ), 0. );
        m_tn.assign( 4 * r1 * r1 * r1 * r1, 0. );
        if( P.maxrank >= 64 || !P.coefficient_powers ) fail( "a process out of the COLLIER driver's range" );
        for( int k = 0; k < P.nreductions; k++ )
          if( P.reduction_rank[k] > P.maxrank || P.group_denominators[P.reduction_group[k]] > P.nexternal )
            fail( "a loop group out of the driver's range" );
      }
#ifdef MADMATRIX_LOOP_COLLIER
      if( m_collier )
      {
        // INITCOLLIER, once for the program: COLLIER's parameters are global, so the processes that
        // use it must agree on them. One cache per flavour row (when rows make different calls),
        // used by the first library of a call only: when a later library redoes the point, the
        // cache is off for the rest of the call and its calls are not counted (MadLoop since its
        // PR 685), so that the cache sees one sequence of calls in every event.
        if( !collierShared() && !collierInOwnImage() )
          fail( "COLLIER is not in the library of the virtual: link it statically, with hidden symbols (two libraries sharing "
                "one COLLIER would reset each other's caches)" );
        CollierSystem& c = collierSystem();
        const double reqacc = p.collier_required_accuracy == -1. ? p.mlstabthres * 1.0e-3 : p.collier_required_accuracy;
        if( c.initialised && ( c.reqacc != reqacc || c.mode != p.collier_mode || c.global_cache != p.collier_global_cache ||
                               c.can_output != p.collier_can_output ) )
          fail( "COLLIER's parameters (COLLIERRequiredAccuracy, COLLIERMode, COLLIERGlobalCache, COLLIERCanOutput) differ "
                "between two processes of the program" );
        const int ncaches = p.collier_global_cache != 0 ? P.ncollierslots : 0;
        const bool again = !c.initialised || P.nexternal > c.nmax || P.maxrank > c.rmax || ncaches > 0;
        m_collier_base = c.ncaches;
        c.nmax = std::max( c.nmax, P.nexternal );
        c.rmax = std::max( c.rmax, P.maxrank );
        c.ncaches += ncaches;
        c.reqacc = reqacc;
        c.mode = p.collier_mode;
        c.global_cache = p.collier_global_cache;
        c.can_output = p.collier_can_output;
        if( again ) collierInitialise( c ); // the caches of the processes before are set up again
        m_ncalls_first.assign( ncaches, -1 );
        m_ncalls.assign( ncaches, 0 );
        m_collier_generation = c.generation;
      }
#else
      (void)m_collier_base;
      (void)m_collier_generation;
#endif
#ifndef MADMATRIX_LOOP_TIRUST
      (void)m_tirust_generation;
#endif
#ifdef MADMATRIX_LOOP_NINJA
      // INITNINJA: OneLOop, whatever CTLoopLibrary says
      static const bool ninja = []() {
        const int oneloop = 1;
        ninja_set_integral_library_( oneloop );
        return true;
      }();
      (void)ninja;
#endif
    }

    int Virtual::chooseLibrary( const int lib, const int k ) const
    {
      const Process& P = m_process;
      const int nlib = static_cast<int>( m_params.libraries.size() );
      const int g = P.reduction_group[k];
      int i = lib;
      for( ;; )
      {
        if( detect( m_params.libraries[i], P.group_denominators[g], P.reduction_rank[k], P.group_heft[g],
                    P.max_spin_connected_to_loop, m_params.collier_mode ) )
          return i;
        i = ( i + 1 ) % nlib;
        if( i == lib ) fail( m_rescue ? "No qp loop library can deal with this integral" : "No dp loop library can deal with this integral" );
      }
    }

    void Virtual::reduce( const Event& ev, const int g, const int s, const int lib, [[maybe_unused]] const int ctmode,
                          [[maybe_unused]] double res[3], [[maybe_unused]] bool& fpe )
    {
      const Process& P = m_process;
      // the group's call for the row (MadLoop's guarded LOOP_<n> calls of the group)
      const int kr = P.group_reduction( g, ev.row );
      if( kr < 0 ) fail( "a loop group reduced for a row none of its calls is for" );
      [[maybe_unused]] const int n = P.group_denominators[g], rank = P.reduction_rank[kr];
      // LOOP_n: the momentum entering at each vertex, minus the momenta of its tree wavefunctions
      double( *pl )[4] = reinterpret_cast<double( * )[4]>( m_pl.data() );
      const int* mothers = P.reduction_mothers + kr * P.maxloopmothers;
      const int* pairing = P.reduction_pairing + kr * P.maxloopline;
      for( int k = 0; k < 4; k++ )
      {
        int m = 0;
        for( int j = 0; j < n; j++ )
        {
          pl[j][k] = 0.;
          for( int c = 0; c < pairing[j]; c++ ) pl[j][k] = pl[j][k] - ev.momenta[4 * mothers[m + c] + k];
          m += pairing[j];
        }
      }
      // the squared masses, in M2L's order
      cplx m2l[16];
      for( int j = 0; j < n; j++ )
      {
        const int* mass = P.reduction_masses + ( kr * P.maxloopline + j ) * 2;
        const cplx m( mass[0] < 0 ? 0. : ev.parameters[mass[0]], mass[1] < 0 ? 0. : ev.parameters[mass[1]] );
        m2l[j] = m * m;
      }
      const int library = m_params.libraries[chooseLibrary( lib, kr )];
      if( ( ctmode >= 4 ) != m_rescue ) fail( "a reduction in the other precision's mode" );
      [[maybe_unused]] const cplx* coefs = ev.coefficients + ( g * P.nsqso + ( s - 1 ) ) * P.loopmaxcoefs;
      // the rescue's inputs of the reductions in real*16 (MP_PL's wavefunction momenta and
      // MP_LOOPCOEFS), as pairs of doubles
      [[maybe_unused]] const auto quadMomenta = [&ev]() {
        if( !ev.dd_momenta ) fail( "the rescue's reduction without the momenta of its wavefunctions (Event::dd_momenta)" );
        return ev.dd_momenta;
      };
      [[maybe_unused]] const auto quadCoefficients = [&ev, &P, g, s]() {
        if( !ev.dd_coefficients ) fail( "the rescue's reduction without its coefficients (Event::dd_coefficients)" );
        return ev.dd_coefficients + 4 * ( ( g * P.nsqso + ( s - 1 ) ) * P.loopmaxcoefs );
      };
      [[maybe_unused]] const double normalization = 1. / ( 16. * ( 3.14159265358979323846 * 3.14159265358979323846 ) );
      [[maybe_unused]] const int pole_mode = std::max( 0, m_params.loop_pole_mode ); // MAX(0, LoopPoleMode)
      if( m_collecting && library != NINJARS ) return; // collectBatches: NinjaRS's reductions only
      switch( library )
      {
#ifdef MADMATRIX_LOOP_NINJA
        case NINJA:
        {
          if( ctmode >= 4 )
          {
#ifdef MADMATRIX_LOOP_NINJA_QUAD
            // MP_NINJA_LOOP (LoopNinjaQuad.f90), in real*16; a loop that does not conserve momentum
            // flags the event, where MadLoop stops (flag:CT968)
            int flag = 0;
            madmatrix_ninja_qp( ctmode, n, rank, quadMomenta(), mothers, pairing, m2l, quadCoefficients(), ev.mu_r,
                                m_params.os_thres, res, &flag );
            if( flag != 0 ) fpe = true;
            return;
#else
            fail( "Ninja in quadruple precision is not in this build" );
#endif
          }
          // NINJA_LOOP (CT_interface.inc)
          switchOrder( ctmode, n, pl, m2l );
          double ptot[4];
          // a loop that does not conserve momentum flags the event, where MadLoop stops (flag:CT692)
          if( !loopConserves( n, pl, ptot ) )
          {
            fpe = true;
            res[0] = res[1] = res[2] = 0.;
            return;
          }
          // the momenta of the denominators: the sum of all lines (zero up to rounding), then the
          // partial sums
          double pn[16][4];
          for( int k = 0; k < 4; k++ )
          {
            pn[0][k] = ptot[k];
            for( int j = 1; j < n; j++ )
            {
              pn[j][k] = 0.;
              for( int i = 0; i < j; i++ ) pn[j][k] = pn[j][k] + pl[i][k];
            }
          }
          // the tensor coefficients, for q -> -q (INVERT_MOMENTA_IN_POLYNOMIAL)
          invertCoefficients( rank, coefs, m_coefs.data() );
          double smat[16 * 16];
          kinematicMatrix( n, pn, m2l, m_params.os_thres, smat );
          const double mur2 = ev.mu_r * ev.mu_r;
          cplx tot[3], totr;
          int status = 0;
          {
            const Stopwatch time( m_library_time );
            ninja_tensor_evaluate_smat_cm_( m_coefs.data(), n, rank, smat, &pn[0][0], m2l, mur2, tot, totr, status );
          }
          if( status == 2 ) fpe = true; // NINJA_UNSTABLE_KINEMATICS
          for( int k = 0; k < 3; k++ ) res[k] = normalization * 2.0 * tot[k].real();
          return;
        }
#endif
#ifdef MADMATRIX_LOOP_CUTTOOLS
        case CUTTOOLS:
        {
          // CTLOOP (CT_interface.inc): the lines in their order (CutTools reverses them itself for
          // CTMode 2); a loop that does not conserve momentum flags the event (flag:CT95)
          double pct[16][4];
          if( !loopConserves( n, pl, pct[0] ) )
          {
            fpe = true;
            res[0] = res[1] = res[2] = 0.;
            return;
          }
          // the momenta of the denominators: the sum of all lines, then the partial sums
          for( int k = 0; k < 4; k++ )
            for( int j = 1; j < n; j++ )
            {
              pct[j][k] = 0.;
              for( int i = 0; i < j; i++ ) pct[j][k] = pct[j][k] + pl[i][k];
            }
          // LSCALE: the invariant mass of the first two legs
          if( !ev.p ) fail( "CutTools needs the momenta of the event (Event::p)" );
          double s12[4];
          for( int k = 0; k < 4; k++ ) s12[k] = ev.p[k] + ev.p[4 + k];
          const double lscale = std::sqrt( std::abs( s12[0] * s12[0] - s12[1] * s12[1] - s12[2] * s12[2] - s12[3] * s12[3] ) );
          madmatrix_cuttools_init( m_params.ctstabthres, m_params.ctlooplibrary ); // INITCT, once
          // CTMode 4 and 5 (the rescue): MPLOOPNUM on the rescue's coefficients, which CutTools
          // evaluates in real*16; it reads only those
          const double* dd = nullptr;
          if( ctmode >= 4 )
          {
            if( !ev.dd_coefficients ) fail( "the rescue's reduction without its coefficients (Event::dd_coefficients)" );
            dd = ev.dd_coefficients + 4 * ( ( g * P.nsqso + ( s - 1 ) ) * P.loopmaxcoefs );
          }
          cplx amp[3];
          {
            const Stopwatch time( m_library_time );
            madmatrix_cuttools_loop( ctmode, lscale, ev.mu_r, n, rank, &pct[0][0], m2l, ctmode >= 4 ? nullptr : coefs, dd,
                                     P.coefficient_powers, amp );
          }
          for( int k = 0; k < 3; k++ ) res[k] = normalization * 2.0 * amp[k].real();
          return;
        }
#endif
#ifdef MADMATRIX_LOOP_COLLIER
        case COLLIER:
        {
          // TIRLOOP: the coefficients contracted with the group's tensor integrals
          const cplx* tir = tirIntegrals( ev, g, ctmode, library, pl, m2l, fpe );
          if( !tir )
          {
            res[0] = res[1] = res[2] = 0.;
            return;
          }
          const int nc = ncoef( rank );
          for( int k = 0; k < 3; k++ )
          {
            cplx r( 0., 0. );
            for( int j = 0; j < nc; j++ ) r = r + coefs[j] * tir[k * P.loopmaxcoefs + j];
            res[k] = normalization * 2.0 * r.real();
          }
          return;
        }
#endif
#ifdef MADMATRIX_LOOP_NINJARS
        case NINJARS:
        {
          res[0] = res[1] = res[2] = 0.;
          if( ctmode >= 4 )
          {
#ifdef MADMATRIX_LOOP_NINJARS_QUAD
            // MP_NINJARS_LOOP (LoopNinjaRS.f90), in real*16
            int stable = 0;
            madmatrix_ninjars_qp( ctmode, n, rank, quadMomenta(), mothers, pairing, m2l, quadCoefficients(), ev.mu_r,
                                  m_params.os_thres, pole_mode, res, &stable );
            if( !stable ) fpe = true;
            return;
#else
            fail( "NinjaRS in quadruple precision is not in this build" );
#endif
          }
          // NINJARS_LOOP (NINJARS_interface.inc): the loop in MadLoop's order for the loop-direction
          // test, the momenta of the denominators as Ninja's, the coefficients for q -> -q and
          // MadLoop's kinematic matrix; the compensated reduction in NinjaRS's retry
          const std::size_t where = ( ( 2 * std::max( m_batch_event, 0 ) + ctmode - 1 ) * std::size_t( P.ngroups ) + g ) * P.nsqso + s - 1;
          cplx out[3];
          int status = -1;
          if( m_batch_event >= 0 && lib == 0 && !m_collecting && !m_nrs_retry_mode )
          {
            // the page's batches, of the first library's passes, have it, unless its loop does not
            // conserve momentum
            const Batched& ready = m_batched[where];
            status = ready.status;
            for( int k = 0; k < 3; k++ ) out[k] = ready.res[k];
          }
          if( status < 0 )
          {
            switchOrder( ctmode, n, pl, m2l );
            double pn[16][4];
            if( !denominators( n, pl, pn ) )
            {
              fpe = true;
              return;
            }
            invertCoefficients( rank, coefs, m_coefs.data() );
            double smat[16 * 16];
            kinematicMatrix( n, pn, m2l, m_params.os_thres, smat );
            const double mur2 = ev.mu_r * ev.mu_r;
            if( m_nrs_retry_mode )
            {
              const Stopwatch time( m_library_time );
              madmatrix_ninjars_dp_compensated( n, rank, m_coefs.data(), smat, &pn[0][0], m2l, mur2, pole_mode, out, &status );
            }
            else
            {
              shareInvariants( n, smat, m_invariants );
              if( m_collecting )
              {
                queueBatch( n, rank, ctmode, where, m2l, smat, &pn[0][0], mur2 );
                return;
              }
              const Stopwatch time( m_library_time );
              madmatrix_ninjars_dp_batch( n, rank, 1, m_coefs.data(), smat, &pn[0][0], m2l, &mur2, pole_mode, ctmode, out, &status );
            }
          }
          bool stable = status == 0; // NINJARS_SUCCESS
          for( int k = 0; k < 3; k++ ) stable = stable && std::isfinite( out[k].real() ) && std::isfinite( out[k].imag() );
          if( !stable )
          {
            fpe = true;
            return;
          }
          for( int k = 0; k < 3; k++ ) res[k] = normalization * 2.0 * out[k].real();
          for( int k = 0; k < 3; k++ ) stable = stable && std::isfinite( res[k] );
          if( !stable )
          {
            fpe = true;
            res[0] = res[1] = res[2] = 0.;
          }
          return;
        }
#endif
#ifdef MADMATRIX_LOOP_TIRUST
        case TIRUST:
        {
          res[0] = res[1] = res[2] = 0.;
          if( ctmode >= 4 )
          {
#ifdef MADMATRIX_LOOP_TIRUST_QUAD
            // MP_TIRUST_LOOP (LoopTIRust.f90), in real*16, after the checks of
            // MP_TIRUST_TENSOR_DIAGNOSTIC: the rank, TIRust's range, its plans and cache budget
            int stable = 0;
            if( rank >= 0 && rank <= P.maxrank && tirustReady( n, rank ) )
              madmatrix_tirust_qp( ctmode, n, rank, quadMomenta(), mothers, pairing, m2l, quadCoefficients(), ev.mu_r,
                                   m_params.os_thres, pole_mode, m_params.tirust_global_cache, m_tirust_map.data(), res, &stable );
            if( !stable ) fpe = true;
            return;
#else
            fail( "TIRust in quadruple precision is not in this build" );
#endif
          }
          // TIRLOOP with TIRUSTLOOP: the coefficients contracted with the group's tensor
          // integrals, then TIRLOOP's finiteness test for TIRust
          const cplx* tir = tirIntegrals( ev, g, ctmode, library, pl, m2l, fpe );
          if( !tir ) return;
          const int nc = ncoef( rank );
          bool finite = true;
          for( int k = 0; k < 3; k++ )
          {
            cplx r( 0., 0. );
            for( int j = 0; j < nc; j++ ) r = r + coefs[j] * tir[k * P.loopmaxcoefs + j];
            res[k] = normalization * 2.0 * r.real();
            finite = finite && std::isfinite( res[k] );
          }
          if( !finite )
          {
            fpe = true;
            res[0] = res[1] = res[2] = 0.;
          }
          return;
        }
#endif
        default: fail( "library " + std::to_string( library ) + " chosen but not in this build" );
      }
    }

    void Virtual::collierEvent( const Event& ev )
    {
#ifdef MADMATRIX_LOOP_COLLIER
      CollierSystem& c = collierSystem();
      int cache = 0;
      if( m_params.collier_global_cache != 0 && !m_checking && m_collier_cache_live )
      {
        if( m_collier_generation != c.generation ) // the cache system was set up again since this process's last event
        {
          std::fill( m_ncalls_first.begin(), m_ncalls_first.end(), -1 );
          std::fill( m_ncalls.begin(), m_ncalls.end(), 0 );
          m_collier_generation = c.generation;
        }
        const int local = m_process.ncollierslots > 1 ? ev.row : 0;
        // MadLoop's consistency check: the calls of the cache's last cached event against those of its first
        if( m_ncalls_first[local] == -1 && m_ncalls[local] > 0 ) m_ncalls_first[local] = m_ncalls[local];
        if( m_ncalls_first[local] != -1 && m_ncalls[local] != m_ncalls_first[local] )
        {
          std::cerr << "WARNING: A consistency check in MadMatrix's virtual failed and, for safety, forced it to reinitialize the "
                       "global cache of COLLIER. The problematic cache was number "
                    << m_collier_base + local + 1 << std::endl;
          collierCaches( c );
          std::fill( m_ncalls_first.begin(), m_ncalls_first.end(), -1 );
          std::fill( m_ncalls.begin(), m_ncalls.end(), 0 );
          m_collier_generation = c.generation;
        }
        cache = m_collier_base + local + 1;
        if( c.on != cache )
        {
          if( c.on > 0 ) madmatrix_collier_switch_off_cache( c.on );
          madmatrix_collier_switch_on_cache( cache );
          c.on = cache;
        }
        madmatrix_collier_init_event( cache );
        m_ncalls[local] = 0;
      }
      else
      {
        // no global cache, a call that sets the filters up (m_checking), or a call whose first
        // library failed the stability test: every cache off, and the calls are not counted
        // (InitEvent_cll(CACHE_BASE+1) of MadLoop on a cache that is off does the same)
        if( c.on > 0 )
        {
          madmatrix_collier_switch_off_cache( c.on );
          c.on = 0;
        }
        madmatrix_collier_init_event( 0 );
      }
      m_collier_open = cache > 0 ? 1 : 0;
      const double pi = 3.14159265358979323846;
      madmatrix_collier_set_delta_ir( 0.0, ( pi * pi ) / 6.0 );
      madmatrix_collier_set_delta_uv( 0.0 );
      madmatrix_collier_set_mu_ir2( ev.mu_r * ev.mu_r );
      madmatrix_collier_set_mu_uv2( ev.mu_r * ev.mu_r );
#else
      (void)ev;
#endif
    }

    void Virtual::collierCacheOff()
    {
      m_collier_cache_live = false;
#ifdef MADMATRIX_LOOP_COLLIER
      CollierSystem& c = collierSystem();
      if( c.on > 0 && m_params.collier_global_cache != 0 )
      {
        madmatrix_collier_switch_off_cache( c.on );
        c.on = 0;
      }
#endif
    }

    void Virtual::shareCollier()
    {
#ifdef MADMATRIX_LOOP_COLLIER
      collierShared() = true;
#endif
    }

    void Virtual::collierBrokenEvent()
    {
      // A loop of the event skips TNten (its momenta are not conserved), so the event's sequence
      // of COLLIER calls is not the one the cache was set up for, or will be set up for when this
      // is the cache's first event: COLLIER 1.2.9 then writes out of bounds at the next event that
      // makes more calls. The rest of the event goes without the cache, and the cache system is set
      // up again when the event had already used it.
      const bool used = m_collier_open == 1;
      collierCacheOff();
#ifdef MADMATRIX_LOOP_COLLIER
      if( used && m_params.collier_global_cache != 0 )
      {
        CollierSystem& c = collierSystem();
        collierCaches( c );
        std::fill( m_ncalls_first.begin(), m_ncalls_first.end(), -1 );
        std::fill( m_ncalls.begin(), m_ncalls.end(), 0 );
        m_collier_generation = c.generation;
      }
#else
      (void)used;
#endif
    }

    void Virtual::collierEnd()
    {
#ifdef MADMATRIX_LOOP_COLLIER
      CollierSystem& c = collierSystem();
      if( c.on > 0 && m_params.collier_global_cache != 0 )
      {
        madmatrix_collier_switch_off_cache( c.on );
        c.on = 0;
      }
#endif
      m_collier_open = -1;
      std::fill( m_tir_state.begin(), m_tir_state.end(), 0 );
    }

    void Virtual::clearCaches()
    {
#ifdef MADMATRIX_LOOP_NINJA
      ninja_clear_integral_cache_(); // both precisions
#endif
#ifdef MADMATRIX_LOOP_TIRUST
      if( m_tirust ) madmatrix_tirust_clear_cache();
#endif
      if( m_collier ) collierEnd();
      std::fill( m_tir_state.begin(), m_tir_state.end(), 0 );
      m_tir_library = -1;
    }

    const std::complex<double>* Virtual::tirIntegrals( const Event& ev, const int g, const int ctmode, const int library,
                                                       const double ( *pl )[4], const cplx* m2l, bool& fpe )
    {
      // CLEAR_TIR_CACHE when the library changes (TIRLOOP's LAST_LIB_USED)
      if( library != m_tir_library )
      {
        std::fill( m_tir_state.begin(), m_tir_state.end(), 0 );
        m_tir_library = library;
      }
      if( library == TIRUST ) return tirustIntegrals( ev, g, ctmode, pl, m2l, fpe );
      return collierIntegrals( ev, g, ctmode, pl, m2l, fpe );
    }

    bool Virtual::tirustReady( [[maybe_unused]] const int n, [[maybe_unused]] const int rank )
    {
#ifdef MADMATRIX_LOOP_TIRUST
      if( madmatrix_tirust_supports( n, rank ) == 0 ) return false;
      // INITIALIZE_TIRUST: this process's plans, again for every new context
      if( m_tirust_generation != madmatrix_tirust_generation() )
      {
        for( std::size_t k = 0; k < m_tirust_plans.size(); k += 2 )
          if( madmatrix_tirust_register_plan( m_tirust_plans[k], m_tirust_plans[k + 1] ) != 0 ) return false;
        m_tirust_generation = madmatrix_tirust_generation();
      }
      return madmatrix_tirust_set_cache_budget( m_params.tirust_cache_max_bytes ) == 0;
#else
      return false;
#endif
    }

    const std::complex<double>* Virtual::tirustIntegrals( [[maybe_unused]] const Event& ev, [[maybe_unused]] const int g,
                                                          [[maybe_unused]] const int ctmode, [[maybe_unused]] const double ( *plin )[4],
                                                          [[maybe_unused]] const cplx* m2lin, [[maybe_unused]] bool& fpe )
    {
#ifdef MADMATRIX_LOOP_TIRUST
      const Process& P = m_process;
      const int L = P.loopmaxcoefs, n = P.group_denominators[g], rank = P.reduction_rank[P.group_reduction( g, ev.row )],
                nc = ncoef( rank );
      if( ctmode != 1 && ctmode != 2 )
        fail( "TIRust's tensor integrals in double precision are for CTMode 1 or 2, not " + std::to_string( ctmode ) );
      signed char& state = m_tir_state[2 * g + ctmode - 1];
      cplx* tir = &m_tir[( 2 * g + ctmode - 1 ) * 3 * L];
      if( state == 1 ) return tir;
      if( state == -1 )
      {
        fpe = true;
        return nullptr;
      }
      // TIRUST_TENSOR_DIAGNOSTIC: the rank, TIRust's range, its plans and cache budget; the loop in
      // MadLoop's order for the loop-direction test (SWITCH_ORDER); NINJARS_LOOP's momentum check;
      // the shifts (the momenta of the denominators) and the invariants of MadLoop's kinematic
      // matrix. A failure flags the event, and the group for the rest of it.
      const auto failed = [&fpe]() -> const cplx* {
        fpe = true;
        return nullptr;
      };
      state = -1;
      if( rank < 0 || rank > P.maxrank || !tirustReady( n, rank ) ) return failed();
      double pl[16][4], shifts[16][4], inv[16 * 16];
      cplx m2l[16];
      for( int j = 0; j < n; j++ )
      {
        m2l[j] = m2lin[j];
        for( int k = 0; k < 4; k++ ) pl[j][k] = plin[j][k];
      }
      switchOrder( ctmode, n, pl, m2l );
      if( !denominators( n, pl, shifts ) ) return failed();
      kinematicMatrix( n, shifts, m2l, m_params.os_thres, inv );
      // TIRust reads the upper triangle: the lower one takes its values when all are finite
      bool finite = true;
      for( int i = 0; i < n * n; i++ ) finite = finite && std::isfinite( inv[i] );
      if( finite )
        for( int j = 1; j < n; j++ )
          for( int i = 0; i < j; i++ )
            if( inv[j + n * i] != inv[i + n * j] ) inv[j + n * i] = inv[i + n * j];
      const int cache = m_params.tirust_global_cache == -1 || n <= m_params.tirust_global_cache;
      const int check = ctmode == 2 || ctmode == 5;
      cplx* raw = m_tirust_raw.data();
      int status = 0;
      {
        const Stopwatch time( m_library_time );
        madmatrix_tirust_dp( n, rank, &shifts[0][0], inv, m2l, ev.mu_r * ev.mu_r, std::max( 0, m_params.loop_pole_mode ), check, cache,
                             raw, &status );
      }
      if( status != 0 ) return failed(); // TIRUST_SUCCESS
      // TIRCOEFS in MadLoop's order: the finite part, the single pole (UV and IR), the double pole
      for( int i = 0; i < nc; i++ )
      {
        const int k = m_tirust_map[i] - 1;
        for( int j = 0; j < 4; j++ )
          if( !std::isfinite( raw[j * nc + k].real() ) || !std::isfinite( raw[j * nc + k].imag() ) ) return failed();
        tir[i] = raw[3 * nc + k];
        tir[L + i] = raw[k] + raw[nc + k];
        tir[2 * L + i] = raw[2 * nc + k];
      }
      state = 1;
      return tir;
#else
      fail( "TIRust is not in this build" );
#endif
    }

    const std::complex<double>* Virtual::collierIntegrals( const Event& ev, const int g, const int ctmode,
                                                           const double ( *plin )[4], const cplx* m2lin, bool& fpe )
    {
#ifdef MADMATRIX_LOOP_COLLIER
      const Process& P = m_process;
      const int L = P.loopmaxcoefs, n = P.group_denominators[g], rank = P.reduction_rank[P.group_reduction( g, ev.row )],
                nc = ncoef( rank );
      if( ctmode != 1 && ctmode != 2 )
        fail( "COLLIER only support the computational mode CTMODE equal to 1 or 2, not " + std::to_string( ctmode ) );
      signed char& state = m_tir_state[2 * g + ctmode - 1];
      cplx* tir = &m_tir[( 2 * g + ctmode - 1 ) * 3 * L];
      if( state == 1 ) return tir;
      if( state == -1 )
      {
        fpe = true;
        return nullptr;
      }
      const int* powers = P.coefficient_powers;
      double* err = &m_tir_err[g * ( P.maxrank + 1 )];
      const bool internal = m_params.collier_use_internal_stability_test;
      if( internal && ctmode == 2 )
      {
        // COLLIER's own error estimate in place of the loop-direction test: the integrals of
        // CTMode 1, each moved by COLLIER's error for its rank relative to the largest finite part
        // of that rank (COLLIERLOOP's TIRCOEFSERRORS, added in TIRLOOP)
        const cplx* first = collierIntegrals( ev, g, 1, plin, m2lin, fpe );
        if( !first )
        {
          state = -1;
          return nullptr;
        }
        double maxcoef[64];
        for( int r = 0; r <= rank; r++ ) maxcoef[r] = 0.;
        for( int i = 0; i < nc; i++ )
        {
          const int r = powers[4 * i] + powers[4 * i + 1] + powers[4 * i + 2] + powers[4 * i + 3];
          maxcoef[r] = std::max( maxcoef[r], std::abs( first[i] ) );
        }
        for( int k = 0; k < 3; k++ )
          for( int i = 0; i < nc; i++ )
          {
            const int r = powers[4 * i] + powers[4 * i + 1] + powers[4 * i + 2] + powers[4 * i + 3];
            cplx shift( 0., 0. );
            if( maxcoef[r] != 0. ) shift = ( err[r] / maxcoef[r] ) * first[k * L + i];
            tir[k * L + i] = first[k * L + i] + shift;
          }
        state = 1;
        return tir;
      }
      // TIRLOOP: a loop that does not conserve momentum flags the event (MadLoop stops, flag: TIR),
      // then the momenta of the denominators, the partial sums of the lines
      double pl[16][4], pden[16][4];
      cplx m2l[16];
      for( int j = 0; j < n; j++ )
      {
        m2l[j] = m2lin[j];
        for( int k = 0; k < 4; k++ ) pl[j][k] = plin[j][k];
      }
      double pct[4] = { 0., 0., 0., 0. }, absp[4] = { 0., 0., 0., 0. };
      for( int k = 0; k < 4; k++ )
        for( int j = 0; j < n; j++ )
        {
          pct[k] = pct[k] + pl[j][k];
          absp[k] = absp[k] + std::abs( pl[j][k] );
        }
      const double refp = std::max( std::max( absp[0], absp[1] ), std::max( absp[2], absp[3] ) );
      for( int k = 0; k < 4; k++ ) absp[k] = std::max( refp * 1e-6, absp[k] );
      if( refp > 1e-8 )
        for( int k = 0; k < 4; k++ )
          if( pct[k] / absp[k] > 1e-6 )
          {
            state = -1;
            fpe = true;
            collierBrokenEvent();
            return nullptr;
          }
      for( int k = 0; k < 4; k++ )
      {
        double sum = 0.;
        for( int j = 0; j < n - 1; j++ )
        {
          sum = sum + pl[j][k];
          pden[j][k] = sum;
        }
      }
      // COLLIERLOOP. Without COLLIER's own test, CTMode 2 reads the loop the other way.
      if( !internal )
      {
        switchDenominators( ctmode, n, pden );
        switchOrder( ctmode, n, pl, m2l );
      }
      if( m_collier_open < 0 ) collierEvent( ev );
      cplx m2c[16], momvec[16][4], mominv[120];
      for( int j = 0; j < n; j++ ) m2c[j] = m2l[j];
      for( int j = 0; j < n - 1; j++ )
        for( int k = 0; k < 4; k++ ) momvec[j][k] = cplx( pden[j][k], 0. );
      // the invariants in COLLIER's order: the sums of 1, 2, ... consecutive lines, from each line;
      // within OSThres of a squared mass, that mass; within OSThres of zero (relative to the
      // energy per line), zero
      const double osthres = m_params.os_thres;
      const int ninv = ( n * ( n - 1 ) ) / 2;
      int at = 0;
      for( int span = 0; span < n && at < ninv; span++ )
        for( int i = 0; i < n && at < ninv; i++ )
        {
          double r[4] = { 0., 0., 0., 0. };
          for( int j = i; j <= i + span; j++ )
            for( int k = 0; k < 4; k++ ) r[k] = r[k] + pl[j % n][k];
          cplx inv( r[0] * r[0] - r[1] * r[1] - r[2] * r[2] - r[3] * r[3], 0. );
          for( int k = 0; k < n; k++ )
            if( std::abs( m2l[k] ) != 0. && std::abs( ( inv - m2l[k] ) / m2l[k] ) < osthres ) inv = m2l[k];
          double ref = std::abs( r[0] );
          ref = ( ref / ( span + 1 ) ) * ( ref / ( span + 1 ) );
          if( ref != 0. && std::abs( inv / ref ) < osthres ) inv = cplx( 0., 0. );
          mominv[at++] = inv;
        }
      // the finite part, then the poles with the main cache off: the UV pole from Delta_UV = 1,
      // the IR poles from Delta_IR1 = 1 and Delta_IR2 = 1
      const int r1 = rank + 1, ntn = r1 * r1 * r1 * r1;
      cplx *tn = m_tn.data(), *tnuv = tn + ntn, *tnir1 = tnuv + ntn, *tnir2 = tnir1 + ntn;
      double perr[64];
      const double pi = 3.14159265358979323846;
      const int cache = m_collier_open == 1 ? collierSystem().on : 0; // the cache of the open event, while it is on
      {
        const Stopwatch time( m_library_time );
        madmatrix_collier_tnten( tn, &momvec[0][0], mominv, m2c, n, rank, err );
        if( cache > 0 ) m_ncalls[m_process.ncollierslots > 1 ? ev.row : 0]++;
        if( m_collier_uv )
        {
          if( cache > 0 ) madmatrix_collier_switch_off_cache( cache );
          madmatrix_collier_set_delta_uv( 1.0 );
          madmatrix_collier_tnten( tnuv, &momvec[0][0], mominv, m2c, n, rank, perr );
          if( cache > 0 ) madmatrix_collier_switch_on_cache( cache );
          madmatrix_collier_set_delta_uv( 0.0 );
        }
        if( m_collier_ir )
        {
          if( cache > 0 ) madmatrix_collier_switch_off_cache( cache );
          madmatrix_collier_set_delta_ir( 1.0, ( pi * pi ) / 6.0 );
          madmatrix_collier_tnten( tnir1, &momvec[0][0], mominv, m2c, n, rank, perr );
          madmatrix_collier_set_delta_ir( 0.0, 1.0 + ( pi * pi ) / 6.0 );
          madmatrix_collier_tnten( tnir2, &momvec[0][0], mominv, m2c, n, rank, perr );
          if( cache > 0 ) madmatrix_collier_switch_on_cache( cache );
          madmatrix_collier_set_delta_ir( 0.0, ( pi * pi ) / 6.0 );
        }
      }
      // TNten(c0, c1, c2, c3) in MadLoop's order of the coefficients, for q -> -q
      for( int i = 0; i < nc; i++ )
      {
        const int* pw = powers + 4 * i;
        const int t = pw[0] + r1 * ( pw[1] + r1 * ( pw[2] + r1 * pw[3] ) );
        const double sgn = ( pw[0] + pw[1] + pw[2] + pw[3] ) % 2 == 1 ? -1. : 1.;
        tir[i] = sgn * tn[t];
        tir[L + i] = m_collier_uv ? sgn * ( tnuv[t] - tn[t] ) : cplx( 0., 0. );
        tir[2 * L + i] = cplx( 0., 0. );
        if( m_collier_ir )
        {
          tir[L + i] = tir[L + i] + sgn * ( tnir1[t] - tn[t] );
          tir[2 * L + i] = sgn * ( tnir2[t] - tn[t] );
        }
      }
      state = 1;
      return tir;
#else
      (void)ev;
      (void)g;
      (void)ctmode;
      (void)plin;
      (void)m2lin;
      (void)fpe;
      fail( "COLLIER is not in this build" );
#endif
    }

    void Virtual::pass( const Event& ev, const int lib, const int ctmode, double* ans, bool& fpe, const char* goodamp, const bool normalise )
    {
      const Process& P = m_process;
      const int ns = P.nsqso, nc = ns + 1;
      for( int n = 0; n < 3 * nc; n++ ) ans[n] = ev.counterterms[n];
      // the reductions of every group and squared order (the loop_CT_calls), then their sum in
      // MadLoop's order. A group without coefficients for a squared order (group_sqso) or not
      // reduced for this row (its guard) is zero: MadLoop reduces the first and finds zero. So is
      // one the loop filter drops (GOODAMP), which MadLoop does not reduce.
      std::vector<double>& lr = m_lr;
      std::fill( lr.begin(), lr.end(), 0. );
      m_invariants.clear();
      for( int g = 0; g < P.ngroups; g++ )
      {
        if( P.group_reduction( g, ev.row ) < 0 ) continue;
        for( int s = 1; s <= ns; s++ )
          if( P.group_sqso[g * ns + s - 1] && ( !goodamp || goodamp[g * ns + s - 1] ) )
            reduce( ev, g, s, lib, ctmode, &lr[3 * ( g * ns + s - 1 )], fpe );
      }
      for( int g = 0; g < P.ngroups; g++ )
        for( int s = 1; s <= ns; s++ )
          for( int k = 0; k < 3; k++ )
          {
            ans[k * nc + s] = ans[k * nc + s] + lr[3 * ( g * ns + s - 1 ) + k];
            ans[k * nc] = ans[k * nc] + lr[3 * ( g * ns + s - 1 ) + k];
          }
      // MadLoop's FPE_IN_DP_REDUCTION test is a NaN test; an infinity fails here too
      for( int s = 1; s <= ns; s++ )
        for( int k = 0; k < 3; k++ )
          if( !std::isfinite( ans[k * nc + s] ) ) fpe = true;
      // the normalisation: IDEN, BROKEN_SYM of the row, and HELAVGFACTOR for one helicity
      if( !normalise ) return;
      for( int k = 0; k < 3; k++ )
        for( int s = 0; s < nc; s++ )
        {
          double& a = ans[k * nc + s];
          a = a / double( P.iden ) * double( P.broken_sym[ev.row] );
          if( ev.hel != -1 ) a = a * double( P.helavgfactor );
        }
    }

    bool Virtual::quadIntegrand( const int library ) const
    {
      switch( library )
      {
        case CUTTOOLS: return m_params.use_qp_integrand_for_cuttools;
        case NINJA: return m_params.use_qp_integrand_for_ninja;
        case NINJARS: return m_params.use_qp_integrand_for_ninjars;
        case TIRUST: return m_params.use_qp_integrand_for_tirust;
        default: return false;
      }
    }

    bool Virtual::quadIntegrand() const { return m_rescue && quadIntegrand( m_params.libraries[0] ); }

    // ---- the calls: SLOOPMATRIXHEL_THRES_FLAVOR and SLOOPMATRIXHEL_FLAVOR with their filters ----

    void Virtual::startAnswer( const Event& ev, Answer& out ) const
    {
      const Process& P = m_process;
      out.ncolumns = std::max( P.nsqso, P.nsqsoborn ) + 1;
      out.ans.assign( 4 * out.ncolumns, 0. );
      out.prec.assign( P.nsqso + 1, 0. );
      out.ret_code = 0;
      out.evaluations.clear();
      out.mult.clear();
      out.goodamp = nullptr;
      if( ev.born && ev.row >= 0 && ev.row < P.nflavors )
        for( int s = 0; s <= P.nsqsoborn; s++ ) out.ans[s] = ev.born[s];
    }

    void Virtual::resetNinjaRSRetry()
    {
      m_nrs_retry_mode = m_nrs_retry_used = false;
      m_nrs_retry_count = m_nrs_retry_pass = m_nrs_retry_fail = m_nrs_retry_hard_skip = 0;
      m_nrs_native_acc = m_nrs_comp_acc = -1.;
    }

    void Virtual::returnCode( Answer& out ) const
    {
      out.prec.assign( m_acc.begin(), m_acc.end() );
      out.ret_code = 100 * m_H + 10 * m_T + m_U;
    }

    void Virtual::remember( const Answer& out )
    {
      m_H = out.ret_code / 100;
      m_T = ( out.ret_code / 10 ) % 10;
      m_U = out.ret_code % 10;
      m_acc.assign( out.prec.begin(), out.prec.end() );
    }

    Virtual::Slot& Virtual::slot( const int row )
    {
      if( m_process.filter_flavor != -1 ) return m_slots[0];
      const int n = m_process.filter_slots[row];
      if( n < 1 || n > static_cast<int>( m_slots.size() ) )
        fail( "##E03 ERROR The MadLoop filters are not set up for the virtual flavour " + std::to_string( row + 1 ) );
      return m_slots[n - 1];
    }

    std::string Virtual::filterFile( const int row, const char* name ) const
    {
      return m_filters + name + ( m_process.filter_flavor == -1 ? "_" + std::to_string( row + 1 ) : std::string() ) + ".dat";
    }

    void Virtual::readFilters( Slot& s, const int row )
    {
      // MadLoop's call with NTRY = 0: the filters from their files, or open until their set-up
      const Process& P = m_process;
      const Params& p = m_params;
      const int ns = P.nsqso;
      s.double_checked = !p.double_check_helicity_filter || p.helicity_filter_level == 0;
      std::vector<std::string> values;
      if( p.use_loop_filter ) // (without it, GOODAMP is .TRUE. whatever the file says)
      {
        const std::string file = filterFile( row, "LoopFilter" );
        ListedInput in( file );
        if( in.open() )
        {
          for( int g = 0; g < P.ngroups && in.read( ns, values ); g++ )
            for( int i = 0; i < ns; i++ ) s.goodamp[g * ns + i] = listedLogical( values[i], file );
        }
        else
        {
          s.found_loop = false;
          std::fill( s.goodamp.begin(), s.goodamp.end(), 0 );
        }
      }
      else
        std::fill( s.goodamp.begin(), s.goodamp.end(), 1 );
      if( p.helicity_filter_level == 0 )
      {
        s.found_hel = true;
        std::fill( s.goodhel.begin(), s.goodhel.end(), 1 );
        return;
      }
      const std::string file = filterFile( row, "HelFilter" );
      ListedInput in( file );
      if( in.open() )
      {
        for( int h = 0; h < P.ncomb && in.read( 1, values ); h++ ) s.goodhel[h] = listedInteger( values[0], file );
      }
      else
      {
        s.found_hel = false;
        std::fill( s.goodhel.begin(), s.goodhel.end(), 1 );
      }
      // level 1: no helicities matched to others
      if( p.helicity_filter_level == 1 )
        for( int& g: s.goodhel )
          if( g > 1 || g < -HELOFFSET ) g = 1;
    }

    Virtual::Kind Virtual::begin( const int row, const int hel, const bool bypass )
    {
      Slot& s = slot( row ); // a row without filters stops MadLoop (##E03), whether they are on or not
      if( !m_filters_on ) return NORMAL; // GOODHEL 1 and GOODAMP .TRUE. throughout: no set-up, no file
      const Params& p = m_params;
      if( s.ntry == 0 ) readFilters( s, row );
      if( !bypass ) s.ntry++;
      if( s.done_double_check && !s.double_checked )
      {
        s.double_checked = true;
        s.done_double_check = false;
      }
      s.checkphase = s.ntry <= p.checkcycle && ( ( !s.found_loop && p.use_loop_filter ) || !s.found_hel );
      // the set-up ends: the filters into their files, unless a file is there (STATUS='NEW')
      if( p.write_out_filters && !bypass )
      {
        if( p.helicity_filter_level != 0 && !s.checkphase && !s.found_hel )
        {
          if( FILE* f = openNew( filterFile( row, "HelFilter" ) ) )
          {
            for( const int g: s.goodhel ) std::fprintf( f, "%12d\n", g );
            std::fclose( f );
          }
          s.found_hel = true;
        }
        if( !s.checkphase && !s.found_loop && p.use_loop_filter )
        {
          if( FILE* f = openNew( filterFile( row, "LoopFilter" ) ) )
          {
            const int ns = m_process.nsqso;
            for( int g = 0; g < m_process.ngroups; g++ )
            {
              for( int i = 0; i < ns; i++ ) std::fputs( s.goodamp[g * ns + i] ? " T" : " F", f );
              std::fputs( "\n", f );
            }
            std::fclose( f );
          }
          s.found_loop = true;
        }
      }
      // a call that bypasses the filters evaluates without them and leaves them as they are
      if( bypass ) return NORMAL;
      if( s.checkphase || !s.double_checked ) return CHECK;
      if( hel != -1 && s.goodhel[hel - 1] == -HELOFFSET ) return ZERO;
      return NORMAL;
    }

    bool Virtual::settled( const Slot& s ) const
    {
      // NTRY > 0 (no file to read), CHECKPHASE false at the next call, which NTRY's growth keeps
      // false, and the helicity filter double checked (or about to be marked so)
      const Params& p = m_params;
      if( s.ntry < 1 ) return false;
      const bool checkphase = s.ntry + 1 <= p.checkcycle && ( ( !s.found_loop && p.use_loop_filter ) || !s.found_hel );
      return !checkphase && ( s.double_checked || s.done_double_check );
    }

    void Virtual::multipliers( const Slot* s, const int hel, int* mult ) const
    {
      // HEL_MULT: 1 for the helicity asked for; for the sum, GOODHEL of the helicities that
      // contribute (those it matches others to count them too), 1 for all without the filters
      for( int h = 0; h < m_process.ncomb; h++ )
      {
        if( hel != -1 )
          mult[h] = h + 1 == hel ? 1 : 0;
        else if( !s )
          mult[h] = 1;
        else
        {
          const int g = s->goodhel[h];
          mult[h] = g > -HELOFFSET && g != 0 ? g : 0;
        }
      }
    }

    bool Virtual::plan( const int row, const int hel, int* mult ) const
    {
      const Process& P = m_process;
      if( m_rescue || row < 0 || row >= P.nflavors || ( hel != -1 && ( hel < 1 || hel > P.ncomb ) ) ) return false;
      if( P.filter_flavor > 0 && row + 1 != P.filter_flavor ) return false;
      const Slot* s = &m_slots[0];
      if( P.filter_flavor == -1 )
      {
        const int n = P.filter_slots[row];
        if( n < 1 || n > static_cast<int>( m_slots.size() ) ) return false;
        s = &m_slots[n - 1];
      }
      // With CTModeRun 1 or 2 a call has no accuracy, so its answer is that of its rerun, which
      // bypasses the filters
      const bool rerun = m_params.ctmode_run != -1;
      if( m_filters_on )
      {
        if( !settled( *s ) ) return false;
        if( !rerun && hel != -1 && s->goodhel[hel - 1] == -HELOFFSET ) return false; // the answer of the call before
      }
      multipliers( m_filters_on && !rerun ? s : nullptr, hel, mult );
      return true;
    }

    bool Virtual::evaluate( const Event& ev, Answer& out )
    {
      if( m_rescue ) fail( "Virtual::evaluate on the rescue's Virtual" );
      resetNinjaRSRetry();
      const Process& P = m_process;
      if( ev.row < 0 || ev.row >= P.nflavors || ( ev.hel != -1 && ( ev.hel < 1 || ev.hel > P.ncomb ) ) ||
          ( P.filter_flavor > 0 && ev.row + 1 != P.filter_flavor ) )
        fail( "Virtual::evaluate on a call that Virtual::plan does not give (row " + std::to_string( ev.row + 1 ) + "): use Virtual::call" );
      const bool rerun = m_params.ctmode_run != -1;
      const Kind kind = begin( ev.row, ev.hel, false );
      if( kind == CHECK || ( kind == ZERO && !rerun ) )
        fail( "Virtual::evaluate on a call that Virtual::plan does not give (the filters of row " + std::to_string( ev.row + 1 ) +
              "): use Virtual::call" );
      if( rerun ) begin( ev.row, ev.hel, true ); // the rerun, whose answer is the call's
      startAnswer( ev, out );
      const Slot* s = m_filters_on && !rerun ? &slot( ev.row ) : nullptr;
      if( !evaluateCall( ev, out, s && m_params.use_loop_filter ? s->goodamp.data() : nullptr ) )
      {
        out.mult.resize( P.ncomb );
        multipliers( s, ev.hel, out.mult.data() );
        return false;
      }
      if( rerun )
      {
        if( m_T == 2 ) m_T = 4;
        if( m_T == 1 ) m_T = 3;
      }
      returnCode( out );
      return true;
    }

    void Virtual::evaluate( const Event* events, const int nevents, Answer* out, bool* done, NinjaRSRetry* retries )
    {
      collectBatches( events, nevents );
      // (reset if an event throws: m_batch_event is an index of this page)
      struct Reset
      {
        int& event;
        ~Reset() { event = -1; }
      } reset{ m_batch_event };
      const bool batched = !m_batched.empty();
      for( int l = 0; l < nevents; l++ )
      {
        if( batched ) m_batch_event = l;
        done[l] = evaluate( events[l], out[l] );
        if( retries ) retries[l] = ninjarsRetry();
      }
    }

    void Virtual::collectBatches( [[maybe_unused]] const Event* events, [[maybe_unused]] const int nevents )
    {
      m_batched.clear();
#ifdef MADMATRIX_LOOP_NINJARS
      const Process& P = m_process;
      if( std::find( m_params.libraries.begin(), m_params.libraries.end(), int( NINJARS ) ) == m_params.libraries.end() ) return;
      struct Reset
      {
        Virtual& v;
        ~Reset()
        {
          v.m_collecting = false;
          v.m_batch_event = -1;
        }
      } reset{ *this };
      for( auto& b: m_batches )
        if( !b.second.where.empty() ) b.second = Batch(); // left by a page that threw
      m_batched.assign( std::size_t( 2 * nevents ) * P.ngroups * P.nsqso, Batched() );
      m_collecting = true;
      std::vector<double> unused( 3 * ( P.nsqso + 1 ) );
      bool fpe = false;
      const bool rerun = m_params.ctmode_run != -1; // evaluate's: one CTMode, without the filters
      for( int ctmode = 1; ctmode <= 2; ctmode++ )
      {
        if( rerun && ctmode != m_params.ctmode_run ) continue;
        for( int l = 0; l < nevents; l++ )
        {
          const Event& ev = events[l];
          if( ev.row < 0 || ev.row >= P.nflavors ) continue; // evaluate refuses it
          m_batch_event = l;
          // the pass that evaluateCall makes with the first library, whatever the event is
          const char* goodamp = m_filters_on && !rerun && m_params.use_loop_filter ? slot( ev.row ).goodamp.data() : nullptr;
          pass( ev, 0, ctmode, unused.data(), fpe, goodamp );
        }
        for( auto& b: m_batches ) runBatch( b.first.first, b.first.second, ctmode, b.second ); // one CTMode in a batch
      }
#endif
    }

    void Virtual::queueBatch( [[maybe_unused]] const int n, [[maybe_unused]] const int rank, [[maybe_unused]] const int ctmode,
                              [[maybe_unused]] const std::size_t where, [[maybe_unused]] const cplx* m2, [[maybe_unused]] const double* s,
                              [[maybe_unused]] const double* p, [[maybe_unused]] const double mur2 )
    {
#ifdef MADMATRIX_LOOP_NINJARS
      Batch& b = m_batches[{ n, rank }];
      b.coefs.insert( b.coefs.end(), m_coefs.begin(), m_coefs.begin() + ncoef( rank ) );
      b.m2.insert( b.m2.end(), m2, m2 + n );
      b.s.insert( b.s.end(), s, s + n * n );
      b.p.insert( b.p.end(), p, p + 4 * n );
      b.mur2.push_back( mur2 );
      b.where.push_back( where );
      if( b.where.size() == batchLanes ) runBatch( n, rank, ctmode, b );
#endif
    }

    void Virtual::runBatch( [[maybe_unused]] const int n, [[maybe_unused]] const int rank, [[maybe_unused]] const int ctmode,
                            [[maybe_unused]] Batch& b )
    {
#ifdef MADMATRIX_LOOP_NINJARS
      const int lanes = static_cast<int>( b.where.size() );
      if( lanes == 0 ) return;
      cplx res[3 * batchLanes];
      int statuses[batchLanes];
      {
        const Stopwatch time( m_library_time );
        madmatrix_ninjars_dp_batch( n, rank, lanes, b.coefs.data(), b.s.data(), b.p.data(), b.m2.data(), b.mur2.data(),
                                    std::max( 0, m_params.loop_pole_mode ), ctmode, res, statuses );
      }
      for( int l = 0; l < lanes; l++ )
      {
        Batched& r = m_batched[b.where[l]];
        for( int k = 0; k < 3; k++ ) r.res[k] = res[3 * l + k];
        r.status = statuses[l];
      }
      b.coefs.clear();
      b.m2.clear();
      b.s.clear();
      b.p.clear();
      b.mur2.clear();
      b.where.clear();
#endif
    }

    void Virtual::call( Event& ev, const KernelRun& kernel, const RescueRun& rescue, Answer& out )
    {
      // SLOOPMATRIXHEL_THRES_FLAVOR with ALWAYS_TEST_STABILITY: a call without an accuracy (H = 1:
      // the set-up of the filters, CTModeRun 1 or 2) is made again with the filters bypassed
      if( m_rescue ) fail( "Virtual::call on the rescue's Virtual" );
      callOnce( ev, kernel, rescue, out, false );
      if( m_H == 1 || m_acc[0] < 0. )
      {
        callOnce( ev, kernel, rescue, out, true );
        if( m_T == 2 ) m_T = 4;
        if( m_T == 1 ) m_T = 3;
      }
      returnCode( out );
    }

    void Virtual::callOnce( Event& ev, const KernelRun& kernel, const RescueRun& rescue, Answer& out, const bool bypass )
    {
      const Process& P = m_process;
      resetNinjaRSRetry();
      startAnswer( ev, out );
      // a row the process does not have: zero, and the return code and accuracies of the call before
      if( ev.row < 0 || ev.row >= P.nflavors ) return;
      if( P.filter_flavor > 0 && ev.row + 1 != P.filter_flavor )
        fail( "##E03 ERROR The MadLoop filters describe the virtual flavour " + std::to_string( P.filter_flavor ) + " only, not flavour " +
              std::to_string( ev.row + 1 ) );
      if( ev.hel != -1 && ( ev.hel < 1 || ev.hel > P.ncomb ) ) fail( "no helicity configuration " + std::to_string( ev.hel ) );
      const Kind kind = begin( ev.row, ev.hel, bypass );
      std::vector<int> mult( P.ncomb );
      if( kind == ZERO )
      {
        m_T = 1; // the loop's answer is zero; H, U and the accuracies are those of the call before
        return;
      }
      if( kind == CHECK )
      {
        // each helicity configuration on its own (HELPICKED from 1 to NCOMB) with CTModeInit, for the
        // set-up or the double check of the filters; COLLIER without its global cache. The call's
        // answer has no accuracy (H = 1), so call makes it again
        Slot& s = slot( ev.row );
        double ref = 0.; // REF: the Born of the helicity asked for, summed over its squared orders
        if( !ev.born ) fail( "the set-up of the filters needs the Born of the event (Event::born)" );
        for( int i = 1; i <= P.nsqsoborn; i++ ) ref = ref + ev.born[i];
        clearCaches();
        m_checking = true;
        // a point whose evaluation of any configuration has a floating-point exception teaches the
        // filters nothing: the slot is put back as it was before begin counted the point, and no
        // filter file is deleted (MadLoop uses the point)
        const Slot before = s;
        m_check_fpe = false;
        m_check_remove.clear();
        for( int h = 1; h <= P.ncomb; h++ )
        {
          for( int k = 0; k < P.ncomb; k++ ) mult[k] = k + 1 == h ? 1 : 0;
          kernel( mult.data(), ev );
          checkHelicity( s, ev.row, ev, h, ref );
        }
        m_checking = false;
        if( m_check_fpe )
        {
          s = before;
          s.ntry--; // begin counted the point (at 0 again, it counts as a failed attempt below)
          std::cerr << " ##W03 WARNING A floating point exception in the set-up of the filters: the point is not used for it." << std::endl;
        }
        else if( !m_check_remove.empty() )
          std::remove( m_check_remove.c_str() );
        if( m_collier ) collierEnd();
        if( s.ntry == 0 )
        {
          s.nattempts++;
          if( s.nattempts == m_params.maxattempts )
            fail( "##E01 ERROR Could not initialize the filters in " + std::to_string( m_params.maxattempts ) + " trials" );
        }
        m_H = 1;
        m_T = 3; // T = 1 (double precision), + 2 for no accuracy
        m_U = 0;
        std::fill( m_acc.begin(), m_acc.end(), -1. );
        return;
      }
      // NORMAL. With CTModeRun 1 or 2 a call that does not bypass the filters has no accuracy (H =
      // 1): its answer is its rerun's, which call makes, so it is not computed
      if( m_params.ctmode_run != -1 && !bypass )
      {
        m_H = 1;
        m_T = 1;
        m_U = 0;
        std::fill( m_acc.begin(), m_acc.end(), -1. );
        return;
      }
      const Slot* s = m_filters_on && !bypass ? &slot( ev.row ) : nullptr;
      multipliers( s, ev.hel, mult.data() );
      kernel( mult.data(), ev );
      // the rerun of a call that sets the filters up: COLLIER without its global cache, whose events
      // are those of the calls with the filters (with CTModeRun 1 or 2, the reruns themselves)
      m_checking = bypass && m_filters_on && m_params.ctmode_run == -1;
      const bool done = evaluateCall( ev, out, s && m_params.use_loop_filter ? s->goodamp.data() : nullptr );
      m_checking = false;
      if( !done )
      {
        out.mult = mult;
        rescue( ev, out.evaluations.data(), out ); // the quadruple-precision rescue: H 3 or 4, T 2
        remember( out );
      }
    }

    void Virtual::checkHelicity( Slot& s, const int row, const Event& ev, const int h, const double ref )
    {
      const Process& P = m_process;
      const Params& p = m_params;
      const int ns = P.nsqso, nc = ns + 1;
      const double zt = p.zero_thres;
      // the answer of the configuration h alone, without the normalisation, and HELSAVED: its sum
      // over the squared orders asked for
      bool fpe = false;
      pass( ev, 0, p.ctmode_init, m_res[0].data(), fpe, nullptr, false );
      if( fpe || m_check_fpe )
      {
        m_check_fpe = true; // the point is not used (callOnce puts the slot back)
        return;
      }
      double* saved = &m_helsaved[3 * ( h - 1 )];
      saved[0] = saved[1] = saved[2] = 0.;
      for( int i = 1; i <= ns; i++ )
        if( P.chosen_sqso[i - 1] )
          for( int k = 0; k < 3; k++ ) saved[k] = saved[k] + m_res[0][k * nc + i];
      int* goodhel = s.goodhel.data();
      if( s.checkphase && s.ntry != 0 )
      {
        // the helicity filter: zero, or the same as an earlier configuration (+-1 times)
        if( !s.found_hel )
        {
          bool inconsistent = false;
          if( isZero( std::abs( saved[0] ) + std::abs( saved[1] ) + std::abs( saved[2] ), ref / double( P.ncomb ), zt ) )
          {
            if( s.ntry == 1 )
              goodhel[h - 1] = -HELOFFSET;
            else if( goodhel[h - 1] != -HELOFFSET )
            {
              std::cerr << " ##W02A WARNING Inconsistent zero helicity " << std::setw( 12 ) << h << std::endl;
              if( p.hel_init_start_over )
              {
                std::cerr << " ##I01 INFO Initialization starting over because of inconsistency in the helicity filter setup." << std::endl;
                s.ntry = 0;
              }
              else
                inconsistent = true;
            }
          }
          else if( p.helicity_filter_level > 1 )
          {
            for( int g = 1; g < h; g++ )
            {
              if( goodhel[g - 1] <= -HELOFFSET ) continue;
              const int same = isSame( saved, &m_helsaved[3 * ( g - 1 )], ref, false, p.hel_init_start_over, zt );
              if( same == 0 ) continue;
              if( s.ntry == 1 )
              {
                goodhel[g - 1] = goodhel[g - 1] + same; // g counts h too
                goodhel[h - 1] = -g - HELOFFSET;
              }
              else if( goodhel[h - 1] != -g - HELOFFSET )
              {
                std::cerr << " ##W02B WARNING Inconsistent matching helicity " << std::setw( 12 ) << h << std::endl;
                if( p.hel_init_start_over )
                {
                  std::cerr << " ##I01 INFO Initialization starting over because of inconsistency in the helicity filter setup." << std::endl;
                  s.ntry = 0;
                }
                else
                  inconsistent = true;
              }
            }
          }
          if( inconsistent )
          {
            // h is computed on its own from now on: out of the count of the one it matched, and the
            // first of those matched to it, if any, takes their count
            if( goodhel[h - 1] < -HELOFFSET ) goodhel[-goodhel[h - 1] - HELOFFSET - 1] -= 1;
            if( goodhel[h - 1] > -HELOFFSET && goodhel[h - 1] != 1 )
            {
              int newref = -1;
              for( int g = 1; g <= P.ncomb; g++ )
              {
                if( goodhel[g - 1] != -HELOFFSET - h ) continue;
                if( newref == -1 )
                {
                  newref = g;
                  goodhel[g - 1] = goodhel[h - 1] - 1;
                }
                else
                  goodhel[g - 1] = -newref - HELOFFSET;
              }
            }
            goodhel[h - 1] = 1;
          }
        }
        // the loop filter: the groups and squared orders that contribute (LOOPRES)
        if( !s.found_loop && p.use_loop_filter )
        {
          for( int g = 0; g < P.ngroups; g++ )
            for( int i = 0; i < ns; i++ )
            {
              const double* lr = &m_lr[3 * ( g * ns + i )];
              if( isZero( std::abs( lr[0] ) + std::abs( lr[1] ) + std::abs( lr[2] ), ref * 1.0e-4, zt ) ) continue;
              const int at = g * ns + i;
              if( s.ntry == 1 )
              {
                s.goodamp[at] = 1;
                s.loopfilterbuff[at] = 1;
              }
              else if( !s.loopfilterbuff[at] )
              {
                std::cerr << " ##W02 WARNING Inconsistent loop amp " << std::setw( 12 ) << g + 1 << "." << std::endl;
                if( p.loop_init_start_over )
                {
                  std::cerr << " ##I01 INFO Initialization starting over because of inconsistency in the loop filter setup." << std::endl;
                  s.ntry = 0;
                }
                else
                  s.goodamp[at] = 1;
              }
            }
        }
      }
      else if( !s.double_checked && s.ntry != 0 )
      {
        // the double check of the helicity filter read from its file or just set up; a failure
        // deletes the file, for a new set-up from the next call
        const std::string file = filterFile( row, "HelFilter" );
        // (MadLoop's test adds the single pole twice)
        if( goodhel[h - 1] == -HELOFFSET &&
            !isZero( std::abs( saved[0] ) + std::abs( saved[1] ) + std::abs( saved[1] ), ref / double( P.ncomb ), zt ) )
        {
          std::cerr << " ##W15 Helicity filter could not be successfully double checked.\n"
                    << " ##One reason for this is that you might have changed sensitive parameters which affected what are the zero "
                       "helicity configurations.\n"
                    << " ##MadLoop will try to reset the Helicity filter with the next PS points it receives." << std::endl;
          s.ntry = 0;
          m_check_remove = file; // deleted after the point, unless it had a floating-point exception
        }
        if( goodhel[h - 1] < -HELOFFSET && s.ntry != 0 &&
            isSame( saved, &m_helsaved[3 * ( std::abs( goodhel[h - 1] + HELOFFSET ) - 1 )], ref, true, p.hel_init_start_over, zt ) == 0 )
        {
          std::cerr << " ##W15 Helicity filter could not be successfully double checked.\n"
                    << " ##One reason for this is that you might have changed sensitive parameters which affected the helicity "
                       "dependence relations.\n"
                    << " ##MadLoop will try to reset the Helicity filter with the next PS points it receives." << std::endl;
          s.ntry = 0;
          m_check_remove = file; // deleted after the point, unless it had a floating-point exception
        }
        if( h == P.ncomb && ( s.ntry != 0 || !p.hel_init_start_over ) ) s.done_double_check = true;
      }
    }

    bool Virtual::evaluateCall( const Event& ev, Answer& out, const char* goodamp )
    {
      const Process& P = m_process;
      const int ns = P.nsqso, nc = ns + 1;
      clearCaches();
      m_collier_cache_live = true; // SET_COLLIER_GLOBAL_CACHE(.TRUE.)
      const double thres = ev.prec_asked > 0. ? ev.prec_asked : m_params.mlstabthres;
      int H = 1, U = 0;
      std::vector<double> accuracy( nc, -1. ), acc( nc ), estimate( 3 * nc );
      if( m_params.ctmode_run != -1 )
      {
        // one evaluation in the mode asked for, without the stability test
        bool fpe = false;
        pass( ev, 0, m_params.ctmode_run, m_res[0].data(), fpe, goodamp );
        estimate = m_res[0];
        if( fpe )
        {
          // a partial sum (MadLoop returns it with H = 1): unstable, with the accuracy of an FPE
          accuracy.assign( nc, 1.0 );
          H = 4;
          U = 0;
          unstableDoubleMessage( ev, m_res, 1, true );
        }
      }
      else
      {
        const int nlib = static_cast<int>( m_params.libraries.size() );
        for( int lib = 0;; )
        {
          // CTMode 1, then 2: the loop read the other way (the loop-direction test, which every
          // library has: LOOPLIBS_DIRECTEST)
          bool fpe = false;
          pass( ev, lib, 1, m_res[0].data(), fpe, goodamp );
          pass( ev, lib, 2, m_res[1].data(), fpe, goodamp );
          computeAccuracy( m_res, 2, nc, P.chosen_sqso,
                           m_params.libraries[lib] == COLLIER && m_params.collier_use_internal_stability_test, acc, estimate );
          if( fpe ) std::fill( acc.begin(), acc.end(), 1.0 );
          bool unstable = false; // MAXVAL(ACC) >= MLSTABTHRES, and a NaN accuracy
          double maxacc = acc[0];
          for( const double a: acc )
          {
            unstable = unstable || std::isnan( a ) || a >= thres;
            maxacc = std::max( maxacc, a );
          }
          if( m_nrs_retry_mode )
          {
            // the end of NinjaRS's compensated retry
            m_nrs_comp_acc = maxacc;
            m_nrs_retry_mode = false;
            if( !unstable && !fpe )
              m_nrs_retry_pass++;
            else
              m_nrs_retry_fail++;
          }
          if( unstable && m_params.libraries[lib] == NINJARS && !m_nrs_retry_used )
          {
            // NinjaRS's one compensated retry of an unstable point with finite evaluations, with
            // COLLIER's global cache off (MadLoop's PR 685)
            m_nrs_native_acc = maxacc;
            bool finite = !fpe;
            for( const double a: acc ) finite = finite && std::isfinite( a );
            for( int j = 0; j < 2; j++ )
              for( const double x: m_res[j] ) finite = finite && std::isfinite( x );
            if( finite )
            {
              m_nrs_retry_used = true;
              m_nrs_retry_mode = true;
              m_nrs_retry_count++;
              if( m_collier ) collierCacheOff();
              continue;
            }
            m_nrs_retry_hard_skip++;
          }
          if( unstable )
          {
            // the next library redoes the point with COLLIER's global cache off (MadLoop's PR 685)
            if( m_collier ) collierCacheOff();
            if( lib + 1 < nlib )
            {
              lib++;
              continue;
            }
            if( m_quad )
            {
              if( m_collier ) collierEnd();
              out.evaluations.assign( m_res[0].begin(), m_res[0].end() );
              out.evaluations.insert( out.evaluations.end(), m_res[1].begin(), m_res[1].end() );
              out.goodamp = goodamp;
              return false;
            }
            accuracy = acc;
            H = 4;
            U = 0;
            unstableDoubleMessage( ev, m_res, 2, fpe );
            break;
          }
          accuracy = acc;
          H = 2;
          U = retCodeU( m_params.libraries[lib], false, true );
          break;
        }
      }
      finishAnswer( P, estimate, accuracy, H, 1, U, out );
      m_H = H;
      m_T = 1;
      m_U = U;
      m_acc = accuracy;
      if( m_collier ) collierEnd(); // SET_COLLIER_GLOBAL_CACHE(.FALSE.)
      return true;
    }

    void Virtual::unstableDoubleMessage( const Event& ev, const std::vector<std::vector<double>>& res, const int nevals, const bool fpe )
    {
      // MadLoop's ##W03 on an unstable point without quadruple precision (its first ten NEPS)
      const Process& P = m_process;
      const int ns = P.nsqso, nc = ns + 1;
      m_neps++;
      if( m_neps <= 10 )
      {
        std::vector<double> acc( nc ), estimate( 3 * nc );
        computeAccuracy( res, nevals, nc, P.chosen_sqso, false, acc, estimate );
        std::ostringstream m;
        m << " ##W03 WARNING An unstable PS point was detected.\n ##W03 WARNING No quadruple precision will be used.\n";
        if( fpe ) m << " ## The last DP reduction was deemed unstable because a floating point exception was encountered.\n";
        if( ns != 1 )
        {
          m << " Accuracies for each split order, starting with the summed case\n DP accuracies (for each split order): ";
          for( int s = 0; s < nc; s++ ) m << listed( acc[s] );
          m << "\n";
        }
        else
          m << " DP accuracy: " << listed( acc[1] ) << "\n";
        for( int s = 0; s < nc; s++ )
        {
          if( ns == 1 && s == 0 ) continue;
          if( s == 0 )
            m << " Details for all split orders summed :\n";
          else
            m << " Details for split order index :" << std::setw( 12 ) << s << "\n";
          m << " Best estimate (fin,1eps,2eps):";
          for( int k = 0; k < 3; k++ ) m << listed( estimate[k * nc + s] );
          m << "\n Finite double precision evaluations :";
          for( int j = 0; j < nevals; j++ ) m << listed( res[j][s] );
          m << "\n";
        }
        m << " PS point specification :\n Renormalization scale MU_R=" << listed( ev.mu_r ) << "\n";
        for( int i = 0; ev.p && i < P.nexternal; i++ )
        {
          char line[160];
          std::snprintf( line, sizeof( line ), "%2d %27.17E%27.17E%27.17E%27.17E\n", i + 1, ev.p[4 * i], ev.p[4 * i + 1], ev.p[4 * i + 2],
                         ev.p[4 * i + 3] );
          m << line;
        }
        std::cerr << m.str();
      }
      if( m_neps == 10 ) std::cerr << " Further output of the details of these unstable PS points will now be suppressed." << std::endl;
    }

    void Virtual::rescue( const Event& ev, const double* evaluations, Answer& out )
    {
      // loop_matrix_standalone.inc from its switch to quadruple precision (CTMODE=4, DOING_QP_EVALS):
      // the libraries of INDEX_QP_TOOLS in their order, each with CTMode 4 and 5 on the coefficients
      // of MP_COMPUTE_LOOP_COEFS (computed once, for the first), until one passes the test
      if( !m_rescue ) fail( "Virtual::rescue on a double-precision Virtual" );
      clearCaches(); // the switch's CLEAR_CACHES (label 200)
      const Process& P = m_process;
      const int ns = P.nsqso, nc = ns + 1;
      out.ncolumns = std::max( ns, P.nsqsoborn ) + 1;
      out.ans.assign( 4 * out.ncolumns, 0. );
      out.prec.assign( nc, 0. );
      out.ret_code = 0;
      out.evaluations.clear();
      if( ev.row < 0 || ev.row >= P.nflavors ) fail( "the rescue of flavour row " + std::to_string( ev.row + 1 ) + ", which the process lacks" );
      if( ev.hel != -1 && ( ev.hel < 1 || ev.hel > P.ncomb ) ) fail( "no helicity configuration " + std::to_string( ev.hel ) );
      if( ev.born )
        for( int s = 0; s <= P.nsqsoborn; s++ ) out.ans[s] = ev.born[s];
      const double thres = ev.prec_asked > 0. ? ev.prec_asked : m_params.mlstabthres;
      const int nlib = static_cast<int>( m_params.libraries.size() );
      std::vector<double> accuracy( nc ), acc( nc ), estimate( 3 * nc );
      int H = 3, U = 0;
      for( int lib = 0;; lib++ )
      {
        // a new library starts with its FPE flag down (FPE_IN_QP_REDUCTION)
        bool fpe = false;
        pass( ev, lib, 4, m_res[0].data(), fpe, ev.goodamp );
        pass( ev, lib, 5, m_res[1].data(), fpe, ev.goodamp );
        computeAccuracy( m_res, 2, nc, P.chosen_sqso, false, acc, estimate );
        if( fpe ) std::fill( acc.begin(), acc.end(), 1.0 );
        accuracy = acc;
        H = 3;
        U = retCodeU( m_params.libraries[lib], true, true );
        bool unstable = false; // MAXVAL(ACC) >= MLSTABTHRES, and a NaN accuracy
        for( const double a: acc ) unstable = unstable || std::isnan( a ) || a >= thres;
        if( !unstable ) break;
        if( lib + 1 < nlib ) continue;
        H = 4;
        U = retCodeU( m_params.libraries[lib], true, false );
        // ##W03, with both accuracies computed again (the quadruple one without the FPE's 1)
        m_neps++;
        if( m_neps <= 10 )
        {
          std::vector<std::vector<double>> dp( 2, std::vector<double>( 3 * nc, 0. ) );
          if( evaluations )
            for( int j = 0; j < 2; j++ ) std::copy( evaluations + j * 3 * nc, evaluations + ( j + 1 ) * 3 * nc, dp[j].begin() );
          std::vector<double> dpacc( nc ), dpest( 3 * nc ), qpacc( nc );
          computeAccuracy( dp, 2, nc, P.chosen_sqso, false, dpacc, dpest );
          computeAccuracy( m_res, 2, nc, P.chosen_sqso, false, qpacc, estimate );
          std::ostringstream m;
          m << " ##W03 WARNING An unstable PS point was detected.\n";
          if( fpe ) m << " ## The last QP reduction was deemed unstable because a floating point exception was encountered.\n";
          if( ns != 1 )
          {
            m << " ##Accuracies for each split order, starting with the summed case\n ##DP accuracies (for each split order): ";
            for( int s = 0; s < nc; s++ ) m << listed( dpacc[s] );
            m << "\n ##QP accuracies (for each split order): ";
            for( int s = 0; s < nc; s++ ) m << listed( qpacc[s] );
            m << "\n";
          }
          else
            m << " ##DP accuracy: " << listed( dpacc[1] ) << "\n ##QP accuracy: " << listed( qpacc[1] ) << "\n";
          for( int s = 0; s < nc; s++ )
          {
            if( ns == 1 && s == 0 ) continue;
            if( s == 0 )
              m << " Details for all split orders summed :\n";
            else
              m << " Details for split order index :" << std::setw( 12 ) << s << "\n";
            m << " Best estimate (fin,1eps,2eps):";
            for( int k = 0; k < 3; k++ ) m << listed( estimate[k * nc + s] );
            m << "\n Finite double precision evaluations :" << listed( dp[0][s] ) << listed( dp[1][s] );
            m << "\n Finite quad   precision evaluations :" << listed( m_res[0][s] ) << listed( m_res[1][s] ) << "\n";
          }
          m << " PS point specification :\n Renormalization scale MU_R=" << listed( ev.mu_r ) << "\n";
          for( int i = 0; ev.p && i < P.nexternal; i++ )
          {
            char line[160];
            std::snprintf( line, sizeof( line ), "%2d %27.17E%27.17E%27.17E%27.17E\n", i + 1, ev.p[4 * i], ev.p[4 * i + 1], ev.p[4 * i + 2],
                           ev.p[4 * i + 3] );
            m << line;
          }
          std::cerr << m.str();
        }
        if( m_neps == 10 ) std::cerr << " Further output of the details of these unstable PS points will now be suppressed." << std::endl;
        break;
      }
      finishAnswer( P, estimate, accuracy, H, 2, U, out ); // T = 2: MP_DONE_ONCE
    }

    // ---------------------------------------------------------------------------------------------
    // IMPROVE_PS_POINT_PRECISION (loop_optimized/improve_ps.inc), which MadLoop computes in real*16
    // (its MP_ routines, 113 bits) and rounds to double: here in double-double (106 bits), with the
    // accurate modes of the XDW headers' defaults. The thresholds, error codes and messages are
    // MadLoop's, and so are two quirks: IS_PHYSICAL tests the signed four-momentum sum, and FUNCT's
    // derivative for the first leg is 2 x |p|^2 / E where d/dx of its energy is 2 x^3 |p|^2 / E, which
    // changes only the path of FINDX's Newton search. No leg is in a density matrix (DENS_NPOS = 0).
    namespace
    {
      typedef DW<double> dd;
      constexpr int maxlegs = 16; // the driver's limit on nexternal
      typedef dd Momenta[maxlegs][4];

      dd sq( const dd& x ) { return x * x; }
      // Fortran's SIGN(a, b)
      dd sign( const dd& a, const dd& b ) { return std::signbit( b.hi() ) ? -abs( a ) : abs( a ); }

      class ImprovePS
      {
      public:
        // n legs, the first ninitial incoming; mass[i]: the mass of leg i, unless offshell[i];
        // mode: ImprovePSPoint (1: PSMC first, 0 or 2: the original method first)
        ImprovePS( const int n, const int ninitial, const bool* offshell, const dd* mass, const int mode, int& warned, bool& told )
          : n( n ), ninitial( ninitial ), offshell( offshell ), mass( mass ), mode( mode ), warned( warned ), told( told ) {}
        // MP_IMPROVE_PS_POINT_PRECISION: true when p was improved, p is unchanged otherwise
        bool run( Momenta& p );

      private:
        const int n, ninitial;
        const bool* offshell;
        const dd* mass;
        const int mode;
        int& warned; // WARNED
        bool& told;  // TOLD_SUPPRESS
        void masses( const Momenta& p, dd* m ) const;
        bool isPhysical( const Momenta& p );
        bool isClose( const Momenta& p, const Momenta& newp );
        int orig( Momenta& p );
        int psmc( Momenta& p );
        int findx( const Momenta& p, const dd& seed, dd& xscale ) const;
        int funct( const dd* m, const dd* pvecsq, const dd& x, bool derivative, dd& res ) const;
        void writeMom( const Momenta& p ) const;
        void copy( const Momenta& from, Momenta& to ) const
        {
          for( int i = 0; i < n; i++ )
            for( int j = 0; j < 4; j++ ) to[i][j] = from[i][j];
        }
      };

      // MASSES (masses_def, loop_exporters.py): the leg's mass, or for a leg marked off-shell the
      // invariant mass of its momentum in p, which each routine takes from its own argument
      void ImprovePS::masses( const Momenta& p, dd* m ) const
      {
        for( int i = 0; i < n; i++ )
          m[i] = offshell[i] ? sqrt( abs( sq( p[i][0] ) - sq( p[i][1] ) - sq( p[i][2] ) - sq( p[i][3] ) ) ) : mass[i];
      }

      // MP_WRITE_MOM
      void ImprovePS::writeMom( const Momenta& p ) const
      {
        dd psum[4];
        for( int i = 0; i < 4; i++ )
        {
          psum[i] = 0.;
          for( int j = 0; j < ninitial; j++ ) psum[i] = psum[i] + p[j][i];
          for( int j = ninitial; j < n; j++ ) psum[i] = psum[i] - p[j][i];
        }
        char line[160];
        std::cerr << " Phase space point:\n    ---------------------\n    E | px | py | pz | m \n";
        for( int i = 0; i < n; i++ )
        {
          const dd dot = sqrt( abs( p[i][0] * p[i][0] - p[i][1] * p[i][1] - p[i][2] * p[i][2] - p[i][3] * p[i][3] ) );
          std::snprintf( line, sizeof line, " %27.17e%27.17e%27.17e%27.17e%27.17e\n", p[i][0].hi(), p[i][1].hi(), p[i][2].hi(),
                         p[i][3].hi(), dot.hi() );
          std::cerr << line;
        }
        std::snprintf( line, sizeof line, " %27.17e%27.17e%27.17e%27.17e\n", psum[0].hi(), psum[1].hi(), psum[2].hi(), psum[3].hi() );
        std::cerr << "    Four-momentum conservation sum:\n" << line << "   ---------------------" << std::endl;
      }

      // MP_IS_PHYSICAL: four-momentum conservation within 1e-6 of the sum of the energies, every
      // leg on its mass shell within 1e-2 of the sum of its components
      bool ImprovePS::isPhysical( const Momenta& p )
      {
        dd m[maxlegs];
        masses( p, m );
        bool physical = true;
        dd ref = 0.;
        for( int j = 0; j < n; j++ ) ref = ref + abs( p[j][0] );
        for( int i = 0; i < 4; i++ )
        {
          dd buff = 0.;
          for( int j = 0; j < ninitial; j++ ) buff = buff - p[j][i];
          for( int j = ninitial; j < n; j++ ) buff = buff + p[j][i];
          if( buff / ref > dd( 1.0e-6 ) ) // signed, as MadLoop's
          {
            if( warned < 20 )
            {
              std::cerr << "ERROR:: Four-momentum conservation is not accurate enough, " << ( buff / ref ).hi() << std::endl;
              writeMom( p );
              warned++;
            }
            physical = false;
          }
        }
        for( int i = 0; i < n; i++ )
        {
          const dd r = abs( p[i][0] ) + abs( p[i][1] ) + abs( p[i][2] ) + abs( p[i][3] );
          const dd off = sqrt( abs( sq( p[i][0] ) - sq( p[i][1] ) - sq( p[i][2] ) - sq( p[i][3] ) - sq( m[i] ) ) ) / r;
          if( off > dd( 1.0e-2 ) )
          {
            if( warned < 20 )
            {
              std::cerr << "ERROR:: Onshellness of the momentum of particle " << i + 1 << " of mass " << m[i].hi()
                        << " is not accurate enough, " << off.hi() << std::endl;
              writeMom( p );
              warned++;
            }
            physical = false;
          }
        }
        return physical;
      }

      // MP_IS_CLOSE: the improved point within 1e-2 of the original, in the sum of the components
      bool ImprovePS::isClose( const Momenta& p, const Momenta& newp )
      {
        dd ref = 0., ref2 = 0.;
        for( int j = 0; j < n; j++ )
          for( int i = 0; i < 4; i++ )
          {
            ref2 = ref2 + abs( p[j][i] );
            ref = ref + abs( p[j][i] - newp[j][i] );
          }
        if( ref / ref2 > dd( 1.0e-2 ) )
        {
          if( warned < 20 )
          {
            std::cerr << "WARNING:: The improved PS point is too far from the original one " << ( ref / ref2 ).hi() << std::endl;
            warned++;
          }
          return false;
        }
        return true;
      }

      // MP_ORIG_IMPROVE_PS_POINT_PRECISION: the final legs put on shell through their pz, and the
      // two massless incoming legs along the z axis shifted to conserve momentum (the one with
      // positive pz takes the transverse residual)
      int ImprovePS::orig( Momenta& p )
      {
        dd m[maxlegs];
        masses( p, m );
        int err = 0;
        dd ref = 0.;
        for( int j = 0; j < n; j++ ) ref = ref + abs( p[j][0] );
        if( ninitial != 2 ) err = 100;
        const dd thrs = 1.0e-15;
        if( abs( p[0][1] / ref ) > thrs || abs( p[0][2] / ref ) > thrs || abs( p[1][1] / ref ) > thrs || abs( p[1][2] / ref ) > thrs )
          err = 200;
        if( m[0] != dd( 0. ) || m[1] != dd( 0. ) ) err = 300;
        for( int i = 0; i < n; i++ )
          if( p[i][0] < dd( 0. ) ) err = 400 + i + 1;
        if( err != 0 ) return err;
        Momenta newp;
        dd pt[4] = { 0., 0., 0., 0. };
        for( int i = ninitial; i < n; i++ )
          for( int j = 0; j < 4; j++ )
          {
            if( j == 3 )
              newp[i][3] = sign( sqrt( abs( sq( p[i][0] ) - sq( p[i][1] ) - sq( p[i][2] ) - sq( m[i] ) ) ), p[i][3] );
            else
              newp[i][j] = p[i][j];
            pt[j] = pt[j] + newp[i][j];
          }
        int p1, p2;
        if( p[0][3] > dd( 0. ) )
        {
          p1 = 0;
          p2 = 1;
        }
        else if( p[1][3] > dd( 0. ) )
        {
          p1 = 1;
          p2 = 0;
        }
        else
          return 500;
        // (600, P1 in a density matrix, does not arise)
        const dd two = 2.;
        dd discr = -sq( pt[0] ) + sq( pt[1] ) + sq( pt[2] ) + sq( pt[3] );
        if( discr < dd( 0. ) ) discr = -discr;
        const dd den = two * ( pt[0] - pt[3] ) * ( pt[0] + pt[3] );
        const dd shifte1 = ( pt[0] * ( -two * p[p1][0] * pt[0] + sq( pt[0] ) + sq( pt[1] ) + sq( pt[2] ) ) +
                             ( two * p[p1][0] - pt[0] ) * sq( pt[3] ) + pt[3] * discr ) / den;
        const dd shifte2 = -( pt[0] * ( two * p[p2][0] * pt[0] - sq( pt[0] ) + sq( pt[1] ) + sq( pt[2] ) ) +
                              ( -two * p[p2][0] + pt[0] ) * sq( pt[3] ) + pt[3] * discr ) / den;
        const dd den2 = two * ( sq( pt[0] ) - sq( pt[3] ) );
        const dd shiftz1 = ( -two * p[p1][3] * ( sq( pt[0] ) - sq( pt[3] ) ) + pt[3] * ( sq( pt[0] ) + sq( pt[1] ) + sq( pt[2] ) - sq( pt[3] ) ) +
                             pt[0] * discr ) / den2;
        const dd shiftz2 = -( two * p[p2][3] * ( sq( pt[0] ) - sq( pt[3] ) ) + pt[3] * ( -sq( pt[0] ) + sq( pt[1] ) + sq( pt[2] ) + sq( pt[3] ) ) +
                              pt[0] * discr ) / den2;
        newp[p1][0] = p[p1][0] + shifte1;
        newp[p1][3] = p[p1][3] + shiftz1;
        newp[p2][0] = p[p2][0] + shifte2;
        newp[p2][3] = p[p2][3] + shiftz2;
        newp[p2][1] = p[p2][1];
        newp[p2][2] = p[p2][2];
        for( int j = 1; j <= 2; j++ )
        {
          dd r = 0.;
          for( int i = ninitial; i < n; i++ ) r = r + p[i][j];
          newp[p1][j] = r - p[p2][j];
        }
        if( !isClose( p, newp ) ) return 999;
        copy( newp, p );
        return 0;
      }

      // MP_FUNCT: the sum of the energies, incoming legs negative, with the 3-momenta of the first
      // leg scaled by x^2 and the others' by x, or its derivative in x (MadLoop's, above)
      int ImprovePS::funct( const dd* m, const dd* pvecsq, const dd& x, const bool derivative, dd& res ) const
      {
        res = 0.;
        for( int i = 0; i < n; i++ )
        {
          const dd factor = i < ninitial ? -1. : 1.;
          const dd buff = i == 0 ? sq( m[i] ) + pvecsq[i] * ( sq( x ) * sq( x ) ) : sq( m[i] ) + pvecsq[i] * sq( x );
          if( buff < dd( 0. ) )
          {
            res = 0.;
            return 1;
          }
          if( derivative )
            res = res + factor * ( i == 0 ? ( dd( 2. ) * x * pvecsq[i] ) / sqrt( buff ) : ( x * pvecsq[i] ) / sqrt( buff ) );
          else
            res = res + factor * sqrt( buff );
        }
        return 0;
      }

      // FINDX: Newton's search of the root of FUNCT from seed, at most 8 steps to a relative change
      // below 1e-26, then one more step; 0 when found (into xscale), else FUNCT's error or 9
      int ImprovePS::findx( const Momenta& p, const dd& seed, dd& xscale ) const
      {
        dd m[maxlegs], pvecsq[maxlegs];
        masses( p, m );
        xscale = seed;
        for( int i = 0; i < n; i++ ) pvecsq[i] = sq( p[i][1] ) + sq( p[i][2] ) + sq( p[i][3] );
        dd xn = seed, fval, dval;
        bool converged = false;
        for( int it = 0; it < 8 && !converged; it++ )
        {
          int error = funct( m, pvecsq, xn, false, fval );
          if( error == 0 ) error = funct( m, pvecsq, xn, true, dval );
          if( error != 0 ) return error;
          const dd xnp1 = xn - fval / dval;
          converged = abs( ( ( xnp1 - xn ) * dd( 2. ) ) / ( xnp1 + xn ) ) < dd( 1.0e-26 );
          xn = xnp1;
        }
        if( !converged ) return 9;
        int error = funct( m, pvecsq, xn, false, fval );
        if( error == 0 ) error = funct( m, pvecsq, xn, true, dval );
        if( error != 0 ) return error;
        xscale = xn - fval / dval;
        return 0;
      }

      // MP_PSMC_IMPROVE_PS_POINT_PRECISION: the final leg of largest |p| takes the 3-momentum
      // residual, the 3-momenta are rescaled to conserve energy (FINDX) and the energies put on shell
      int ImprovePS::psmc( Momenta& p )
      {
        dd m[maxlegs];
        masses( p, m );
        int err = 0;
        Momenta newp;
        copy( p, newp );
        int iabsorb = n - 1;
        dd buff = 0.;
        for( int i = ninitial; i < n; i++ )
        {
          const dd buff2 = sq( newp[i][1] ) + sq( newp[i][2] ) + sq( newp[i][3] );
          if( buff2 > buff )
          {
            buff = buff2;
            iabsorb = i;
          }
        }
        dd pbuff[4] = { 0., 0., 0., 0. };
        for( int i = 0; i < n; i++ )
        {
          if( i == iabsorb ) continue;
          for( int j = 1; j < 4; j++ ) pbuff[j] = i < ninitial ? pbuff[j] + newp[i][j] : pbuff[j] - newp[i][j];
        }
        for( int j = 1; j < 4; j++ ) newp[iabsorb][j] = iabsorb < ninitial ? -pbuff[j] : pbuff[j];
        // the seeds APPROX_ZEROS: 1, 1.1 and 0.9
        const dd seeds[3] = { dd( 1. ), dd( 11. ) / dd( 10. ), dd( 9. ) / dd( 10. ) };
        const int weight[3] = { 1, 10, 100 };
        dd xscale = 1.;
        bool found = false;
        for( int i = 0; i < 3 && !found; i++ )
        {
          const int error = findx( newp, seeds[i], xscale );
          if( error == 0 )
            found = true;
          else
            err = err + weight[i] * error;
        }
        if( !found )
        {
          if( warned < 20 )
          {
            std::cerr << "WARNING:: Could not find the proper rescaling factor x. Restoring precision ala PSMC will therefore not be used."
                      << std::endl;
            warned++;
          }
          if( err < 1000 ) err = err + 1000;
          return err;
        }
        for( int i = 0; i < n; i++ )
          for( int j = 1; j < 4; j++ ) newp[i][j] = i == 0 ? newp[i][j] * sq( xscale ) : newp[i][j] * xscale;
        for( int i = 0; i < n; i++ )
        {
          dd b = sq( m[i] );
          for( int j = 1; j < 4; j++ ) b = b + sq( newp[i][j] );
          newp[i][0] = sqrt( b );
        }
        dd b1 = 0., b2 = 0.;
        for( int i = 0; i < ninitial; i++ )
        {
          b1 = b1 - newp[i][0];
          b2 = b2 + newp[i][0];
        }
        for( int i = ninitial; i < n; i++ )
        {
          b1 = b1 + newp[i][0];
          b2 = b2 + newp[i][0];
        }
        if( abs( b1 ) / b2 > dd( 1.0e-25 ) )
        {
          if( warned < 20 )
          {
            std::cerr << "WARNING:: The consistency check in the a la PSMC precision restoring algorithm failed. The result will "
                         "therefore not be used."
                      << std::endl;
            warned++;
          }
          return 1000;
        }
        if( !isClose( p, newp ) ) return 999;
        copy( newp, p );
        return 0;
      }

      bool ImprovePS::run( Momenta& p )
      {
        int err = 0, errtmp = 0;
        Momenta newp;
        copy( p, newp );
        bool improved = false;
        if( !isPhysical( newp ) )
        {
          err = 1;
          std::cerr << "ERROR:: The input PS point is not precise enough." << std::endl;
        }
        else
        {
          err = mode == 1 ? psmc( newp ) : orig( newp );
          improved = err == 0;
          if( !improved )
          {
            if( err != 600 && warned < 20 )
            {
              std::cerr << "INFO:: Attempting to rescue the precision improvement with an alternative method." << std::endl;
              warned++;
            }
            errtmp = mode == 1 ? orig( newp ) : psmc( newp );
            improved = errtmp == 0;
          }
        }
        if( improved )
          copy( newp, p );
        else if( warned < 20 )
        {
          std::cerr << "WARNING:: This PS point could not be improved. Error code = " << err << " " << errtmp << std::endl;
          writeMom( p );
          warned++;
        }
        if( warned >= 20 && !told )
        {
          std::cerr << "INFO:: Further warnings from the improve_ps routine will now be suppressed." << std::endl;
          told = true;
        }
        return improved;
      }
    }

    bool Virtual::improve( double ( *p )[4], const double* parameters )
    {
      if( m_params.improve_ps_point < 0 ) return false;
      const Process& P = m_process;
      dd mass[maxlegs];
      Momenta q;
      for( int i = 0; i < P.nexternal; i++ )
      {
        mass[i] = P.external_masses[i] < 0 ? dd( 0. ) : dd( parameters[P.external_masses[i]] );
        for( int j = 0; j < 4; j++ ) q[i][j] = p[i][j];
      }
      ImprovePS improver( P.nexternal, P.ninitial, P.external_offshell, mass, m_params.improve_ps_point, m_improve_warned, m_improve_told );
      if( !improver.run( q ) ) return false;
      // a normalised double-double's high word is its value rounded to the nearest double
      for( int i = 0; i < P.nexternal; i++ )
        for( int j = 0; j < 4; j++ ) p[i][j] = q[i][j].hi();
      return true;
    }

    bool Virtual::improveQuad( const double* p_user, const double* parameters, double* p )
    {
      const Process& P = m_process;
      dd mass[maxlegs];
      Momenta q;
      for( int i = 0; i < P.nexternal; i++ )
      {
        const int m = P.external_masses[i];
        mass[i] = m < 0 ? dd( 0. ) : dd( parameters[2 * m], parameters[2 * m + 1] );
        for( int j = 0; j < 4; j++ ) q[i][j] = p_user[4 * i + j];
      }
      ImprovePS improver( P.nexternal, P.ninitial, P.external_offshell, mass, m_params.improve_ps_point, m_improve_warned, m_improve_told );
      const bool improved = improver.run( q );
      for( int i = 0; i < P.nexternal; i++ )
        for( int j = 0; j < 4; j++ )
        {
          p[2 * ( 4 * i + j )] = q[i][j].hi();
          p[2 * ( 4 * i + j ) + 1] = q[i][j].lo();
        }
      return improved;
    }
  }
}

"""The C++ virtual (MadMatrix's LoopVirtual.cc on the C++ numerator) against MadLoop's
SLOOPMATRIXHEL_THRES_FLAVOR, point by point: the answers, accuracies and return codes of
both, with the parameters of one MadLoopParams.dat (dev/notes/nlo_madmatrix_virtual_phase3d.md,
step 4).

python tests/input_files/loop_virtual_harness.py <directory> <MadLoop output> <P directory>
    <MadMatrix output> [--points N] [--threshold MLStabThres] [--libraries 6] [--hel sum|random]

The MadLoop output is a standalone output with its ME.pkl, as for loop_numerator_harness.py,
whose generate and build this uses. The run sets the MadLoopParams.dat of the output for its
length (by default HelicityFilterLevel 0 and no loop filter, so no set-up of the filters;
ImprovePSPoint -1; no rotations; --set changes any key) and puts the output's card back
afterwards. With the filters on, MadLoop and the C++ set them up from the same points, each in
its own files: MadLoop in MadLoop5_resources (whose filter files the run deletes first, unless
--filters keep), the C++ in <directory>/cpp_filters; the check compares them byte for byte.

The criteria (the step 4 plan): the same return code at every point, except where an accuracy
estimate of either side (the answer's, or that of NinjaRS's retry, whose library may have failed
before) is within a factor 10 of the threshold; where both agree, the finite
part and the poles of every squared order within max(1e-9, MadLoop's accuracy) of the sum of
their sizes.
"""

import fcntl
import os
import re
import shutil
import subprocess
import sys
from os.path import join as pjoin

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import loop_numerator_harness as harness  # noqa: E402

VIRTUAL_MAIN = r"""
// ---- tests/input_files/loop_virtual_harness.py: the C++ virtual against MadLoop ----
#ifdef DRIVER_DOUBLEDOUBLE
#error "the virtual's check is a double build"
#endif
#include "LoopKernelPage.h"
#include "LoopRescue.h"
#include "LoopUmami.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <fstream>
#include <map>
#include <set>
#include <sstream>

extern "C" void ml_harness_virt( const double* p, int flav_idx, int hel, double* ans, double* prec, int* ret, double* mur );
extern "C" void ml_harness_scale( double mur );
extern "C" void ml_harness_event( double mur, double alpha_s );
extern "C" void ml_harness_running( double* nf, double* g0 );
extern "C" void ml_harness_nrs( int* stats, double* acc );
extern "C" void ml_harness_improve( const double* p, double* pout );
extern "C" int ml_harness_ct_done();
extern "C" void madmatrix_cuttools_initialised();

// the bridge's UMAMI entry points (LoopUmami.h), which the check below calls as a caller would
MADMATRIX_LOOP_UMAMI_ENTRY_POINTS( Kernel, "ML5_0_", "none", "harness" )

namespace
{
  constexpr int NCOLS = ( NSQSO > Kernel::nsqsoborn ? NSQSO : Kernel::nsqsoborn ) + 1;
  // A point and MadLoop's answer: ans[s][k] is MadLoop's ANS(k, s)
  struct Point
  {
    double p[NEXTERNAL][4];
    int row = 0, hel = -1, ret = 0;
    double ans[NCOLS][4], prec[NSQSO + 1], mur = 0;
    // NinjaRS's compensated retry in MadLoop's call: its retries, passed, failed and skipped,
    // and its largest accuracy before and after the retry
    int nrs[4] = { 0, 0, 0, 0 };
    double nrs_acc[2] = { -1., -1. };
    double ml_time = 0; // MadLoop's time for the point
    std::vector<double> dd_coup; // --energy-spread: the rescue's couplings at the point's scale
  };
  // The slowest events of a run, slowest first: their time, point and return code
  struct Slow
  {
    double t;
    int point, code;
  };
  void note_slow( std::vector<Slow>& top, const double t, const int point, const int code )
  {
    top.push_back( { t, point, code } );
    std::sort( top.begin(), top.end(), []( const Slow& a, const Slow& b ) { return a.t > b.t; } );
    if( top.size() > 3 ) top.pop_back();
  }
  // One of the accuracies is within a factor 10 of the threshold: rounding may then decide whether a
  // library passes. They are those of the answers and of NinjaRS's retry (-1 for none), whose library
  // may have failed at the threshold before another one gave the answer
  bool near_threshold( const std::initializer_list<double> accuracies, const double threshold )
  {
    for( const double a: accuracies )
      if( a >= threshold / 10 && a <= threshold * 10 ) return true;
    return false;
  }
  // the largest accuracy of the squared orders: what MadLoop compares with its threshold
  double largest( const double* prec )
  {
    double w = prec[0];
    for( int s = 1; s <= NSQSO; s++ ) w = std::max( w, prec[s] );
    return w;
  }
  // The helicity configurations that MadLoop's filter keeps on their own (MadFKS's independent
  // helicities: GOODHEL above -HELOFFSET and not 0, neither zero nor equal to another), in every
  // row: its file <prefix>HelFilter.dat in MadLoop5_resources, or one per row (_<row>). Empty when
  // MadLoop has not written its filter
  std::vector<int> kept_helicities( const std::string& prefix, const int nflavors, const int ncomb )
  {
    std::vector<std::string> files( 1, "MadLoop5_resources/" + prefix + "HelFilter.dat" );
    if( !std::ifstream( files[0] ) )
    {
      files.clear();
      for( int r = 1; r <= nflavors; r++ ) files.push_back( "MadLoop5_resources/" + prefix + "HelFilter_" + std::to_string( r ) + ".dat" );
    }
    std::vector<int> count( ncomb, 0 );
    for( const std::string& name: files )
    {
      std::ifstream in( name );
      if( !in ) return {};
      for( int h = 0; h < ncomb; h++ )
      {
        int goodhel = 0;
        if( !( in >> goodhel ) ) return {};
        if( goodhel > -10000 && goodhel != 0 ) count[h]++;
      }
    }
    std::vector<int> kept;
    for( int h = 0; h < ncomb; h++ )
      if( count[h] == static_cast<int>( files.size() ) ) kept.push_back( h + 1 );
    return kept;
  }
}

int main( int argc, char** argv )
{
  // unbuffered: a Fortran STOP or an abort keeps what the check printed before it
  std::setvbuf( stdout, nullptr, _IONBF, 0 );
  const int npoints = argc > 1 ? std::atoi( argv[1] ) : 20;
  const double energy = argc > 2 ? std::atof( argv[2] ) : 1000.;
  // --energy-spread: a generator of its own, so that the other draws stay the same
  const char* spread_text = std::getenv( "ML_HARNESS_ENERGY_SPREAD" );
  const double spread = spread_text ? std::atof( spread_text ) : 0.;
  std::mt19937_64 spread_rng( 20261225 );
  std::uniform_real_distribution<double> spread_draw( 0., 1. );
  // the helicities: the sum (HEL = -1), one random configuration per point, or "mixed": the sum
  // for the first points of each row, while MadLoop sets its filters up (where a configuration
  // asked for with a vanishing Born stops it: ##E02), then random; or "paged": as mixed, with one
  // random configuration for each page of points, as a caller that fills its pages by drawn
  // helicity does; or "filtered": as paged, the configuration drawn among those MadLoop's filter
  // keeps on their own, equally likely (MadFKS never asks for a zero one, and weights the others
  // by their Born)
  const std::string hel_mode = argc > 3 ? argv[3] : "sum";
  // the points' momenta rounded to float ("float"), rotated by 0.3 about the y axis ("tilt", so
  // that the incoming legs leave the z axis and MadLoop's original method declines), or as rambo
  // gives them ("-"). Not both: MadLoop's PSMC method scales the 3-momentum of the first leg by x^2
  // and the others' by x, which breaks momentum conservation by (x - 1) |p1|, and its reductions
  // stop the run when x - 1 is the 1e-7 of float momenta
  const std::string perturb = argc > 5 ? argv[5] : "-";
  // the rescue library (loop_numerator_harness.build_rescue), "-" for none
  const std::string rescue_path = argc > 6 ? argv[6] : "-";
  // "double": MadLoop's rescue adds flavour couplings in double (plan change 13), so the check of the
  // rescue's coefficients and counterterm sums takes the double-precision bounds
  const bool double_reference = argc > 7 && std::string( argv[7] ) == "double";
  // where the C++ keeps its helicity and loop filter files (MLPATH and PROC_PREFIX), apart from
  // MadLoop's: "-" for none
  const std::string filters = argc > 8 && std::string( argv[8] ) != "-" ? argv[8] : "";
  // where the instance of the UMAMI check keeps its filter files, "-" for no such check
  const std::string umami_filters = argc > 12 && std::string( argv[12] ) != "-" ? argv[12] : "";
  // points whose answers the check prints in full, as "3,152" ("-" for none)
  std::set<int> show_points;
  if( argc > 9 && std::string( argv[9] ) != "-" )
  {
    std::stringstream list( argv[9] );
    for( std::string item; std::getline( list, item, ',' ); )
      if( !item.empty() ) show_points.insert( std::atoi( item.c_str() ) );
  }
  // a file for a line per point: both codes' return codes, largest accuracies and NinjaRS retries
  // ("-" for none)
  FILE* dump = nullptr;
  // Virtual::evaluate for each event of a page alone, not for the page (NinjaRS in batches)
  const bool one_by_one = std::getenv( "ML_HARNESS_ONE_BY_ONE" ) != nullptr;
  if( argc > 10 && std::string( argv[10] ) != "-" )
  {
    dump = std::fopen( argv[10], "w" );
    if( !dump )
    {
      std::printf( "FAILED: cannot write %%s\n", argv[10] );
      return 2;
    }
    std::fprintf( dump, "# point row hel | return code MadLoop C++ | largest accuracy MadLoop C++ | NinjaRS retries, passed, failed, "
                        "skipped, accuracy before and after: MadLoop | C++\n" );
  }
  // the row of each point: "cycle", rows 0, 1, ... in turn, or "shuffled", each run of nflavors
  // points a permutation of the rows drawn anew (its own generator: the momenta stay those of
  // "cycle"), so that a row follows each other row and every call has a new point
  const bool shuffled = argc > 11 && std::string( argv[11] ) == "shuffled";
  std::mt19937_64 row_rng( 2027 );
  std::vector<int> row_order( Kernel::nflavors );
  using namespace madmatrix::loop;
  typedef KernelPage<Kernel, PageMomenta, HostAccessWavefunctions, HostAccessAmplitudes> VirtualPage;
  const Process process = describe<Kernel>();
  Params params;
  // MadLoop and the C++ use one COLLIER in turn, the harness keeping them apart, before any Virtual
  // (Virtual::shareCollier). With LOOP_VIRTUAL_HARNESS_OWN_COLLIER set, the check of the refusal
  if( !std::getenv( "LOOP_VIRTUAL_HARNESS_OWN_COLLIER" ) ) Virtual::shareCollier();
  try
  {
    params = Params::read( "MadLoop5_resources/MadLoopParams.dat" );
    // the C++'s own COLLIERGlobalCache: MadLoop runs every point first with the card's (0), then
    // the C++ sets COLLIER up again with its cache
    if( argc > 4 && std::string( argv[4] ) != "-" ) params.collier_global_cache = std::atoi( argv[4] );
    Virtual check( process, params, false, filters );
  }
  catch( const std::exception& e )
  {
    std::printf( "FAILED: %%s\n", e.what() );
    return 2;
  }
  ml_harness_set_hook( 0 );
  double pm[NEXTERNAL];
  ml_harness_pmass( pm );
  // MadLoop's running of the parameters of running.py, before anything asks it for alpha_s (the card is read above)
  double running_nf = 0;
  std::vector<double> running_g0( madmatrix::loop::ModelValues::nrunningScales() + 1, 0. );
  ml_harness_running( &running_nf, running_g0.data() );
  std::mt19937_64 rng( 2026 );
  std::vector<Point> points( npoints );
  const bool paged = hel_mode == "paged" || hel_mode == "filtered";
  const bool drawn = hel_mode == "random" || hel_mode == "mixed" || paged;
  std::vector<int> kept; // filtered: the configurations to draw from
  int drawn_hel = -1;
  // the points of the set-up: MadLoop's helicity sums while it sets its filters up (mixed, paged,
  // filtered), after which the filters of every row are settled. The time after them is what a
  // long run (MadFKS) sees
  const int nsum = hel_mode == "mixed" || paged ? ( params.checkcycle + 2 ) * Kernel::nflavors : 0;
  const int nsetup = ( params.checkcycle + 2 ) * Kernel::nflavors;
  double t_ml_steady = 0;
  std::vector<Slow> slow_ml, slow_calls, slow_pages;
  typedef std::chrono::steady_clock clock;
  const auto t0 = clock::now();
  for( int i = 0; i < npoints; i++ )
  {
    Point& pt = points[i];
    const double factor = 1. + spread * spread_draw( spread_rng ); // of the energy and the scale
    rambo( factor * point_energy( energy, pm ), pm, rng, pt.p );
    if( spread > 0 && i > 0 ) ml_harness_scale( factor * points[0].mur );
    if( perturb == "tilt" )
      for( int k = 0; k < NEXTERNAL; k++ )
      {
        const double c = std::cos( 0.3 ), s = std::sin( 0.3 ), x = pt.p[k][1], z = pt.p[k][3];
        pt.p[k][1] = c * x + s * z;
        pt.p[k][3] = c * z - s * x;
      }
    if( perturb == "float" )
      for( int k = 0; k < NEXTERNAL; k++ )
        for( int j = 0; j < 4; j++ ) pt.p[k][j] = double( float( pt.p[k][j] ) );
    if( shuffled && i %% Kernel::nflavors == 0 )
    {
      for( int r = 0; r < Kernel::nflavors; r++ ) row_order[r] = r;
      std::shuffle( row_order.begin(), row_order.end(), row_rng );
    }
    pt.row = shuffled ? row_order[i %% Kernel::nflavors] : i %% Kernel::nflavors;
    if( hel_mode == "filtered" && i == nsum )
    {
      kept = kept_helicities( filters.substr( filters.find_last_of( '/' ) + 1 ), Kernel::nflavors, NCOMB );
      if( kept.empty() )
        std::printf( "note: MadLoop has written no helicity filter after %%d points: the configurations are drawn among all\n", nsum );
      else
        std::printf( "helicities: drawn among the %%zu of %%d configurations that MadLoop's filter keeps on their own\n", kept.size(), NCOMB );
    }
    // paged: a new configuration where a page of the C++ starts, and at the first drawn point
    if( drawn && i >= nsum && ( !paged || i == nsum || i %% NL == 0 ) )
      drawn_hel = kept.empty() ? 1 + int( rng() %% NCOMB ) : kept[rng() %% kept.size()];
    pt.hel = drawn && i >= nsum ? drawn_hel : -1;
    const auto tp = clock::now();
    ml_harness_virt( &pt.p[0][0], pt.row + 1, pt.hel, &pt.ans[0][0], pt.prec, &pt.ret, &pt.mur );
    ml_harness_nrs( pt.nrs, pt.nrs_acc );
    pt.ml_time = std::chrono::duration<double>( clock::now() - tp ).count();
    if( i >= nsetup ) t_ml_steady += pt.ml_time;
    note_slow( slow_ml, pt.ml_time, i, pt.ret );
  }
  const double t_ml = std::chrono::duration<double>( clock::now() - t0 ).count();
  // --energy-spread: the couplings that MadLoop's rescue computes from each point's scale
  // (MP_UPDATE_AS_PARAM), for the C++'s; then MadLoop back to the card's scale, at which the checks
  // of the couplings read it
  if( spread > 0 )
  {
    std::vector<double> unused( 2 * Kernel::nparameters + 2 );
    for( Point& pt: points )
    {
      ml_harness_scale( pt.mur );
      pt.dd_coup.assign( 8 * Kernel::ncouplings + 4, 0. );
      ml_harness_mp_inputs( pt.dd_coup.data(), unused.data() );
    }
    ml_harness_scale( points[0].mur );
  }
  Virtual virt( process, params, false, filters ); // after MadLoop, which sets COLLIER up when it first uses it
  if( ml_harness_ct_done() ) madmatrix_cuttools_initialised(); // the same CutTools, initialised by MadLoop
  // the couplings and parameters of the kernel (fixed in a standalone output), as MadLoop has them
  Values v;
  v.resize();
  std::vector<cplx> coup( Kernel::ncouplings + 1 );
  std::vector<double> param( Kernel::nparameters + 1 );
  int flv[NEXTERNAL], hel[NEXTERNAL];
  ml_harness_helicity( &points[0].p[0][0], 1, 1, v.w.data(), v.pw.data(), v.amp.data(), v.lc.data(), coup.data(), param.data(),
                       v.ampl.data(), flv, hel, v.ans.data() );
  // the bridge's couplings, masses and widths (LoopModelValues.h on LoopCouplings.h, as its UMAMI
  // instance computes them) against MadLoop's, then in their place; and in double-double against
  // MadLoop's quadruple-precision ones (MP__, which promote the card's values, G and AS)
  double coupling_diff = 0;
  {
    std::vector<double> card( harness_card, harness_card + std::max( 1, madmatrix::loop::ModelValues::nexternal() ) );
    madmatrix::loop::ModelValues values( card.data() );
    std::vector<std::complex<double>> lcc( Kernel::ncouplings + 1 );
    std::vector<double> lcp( Kernel::nparameters + 1 );
    values.event( std::sqrt( 4 * M_PI * harness_card_as ), harness_card_as, harness_card_mur, harness_card_mux, lcc.data(), lcp.data() );
    auto rel = []( const double a, const double b ) { return a == b ? 0. : std::abs( a - b ) / std::max( std::abs( a ), std::abs( b ) ); };
    for( int n = 0; n < Kernel::ncouplings; n++ )
    {
      const cplx ours = lcc[n];
      const double d = ( ours == coup[n] ) ? 0. : std::abs( ours - coup[n] ) / std::max( std::abs( ours ), std::abs( coup[n] ) );
      if( d > 1e-13 ) std::printf( "coupling %%s: MadLoop %%+.17e %%+.17e, LoopCouplings %%+.17e %%+.17e\n", Kernel::coupling_names[n], coup[n].real(), coup[n].imag(), ours.real(), ours.imag() );
      coupling_diff = std::max( coupling_diff, d );
      coup[n] = ours;
    }
    for( int n = 0; n < Kernel::nparameters; n++ )
    {
      const double d = rel( lcp[n], param[n] );
      if( d > 1e-13 ) std::printf( "parameter %%s: MadLoop %%+.17e, LoopCouplings %%+.17e\n", Kernel::parameter_names[n], param[n], lcp[n] );
      coupling_diff = std::max( coupling_diff, d );
      param[n] = lcp[n];
    }
    std::printf( "%%s couplings: %%d couplings and %%d masses and widths from the card (LoopModelValues.h), largest relative difference to MadLoop's %%.3e (bound 1e-13)\n",
                 coupling_diff <= 1e-13 ? "PASSED" : "FAILED", Kernel::ncouplings, Kernel::nparameters, coupling_diff );
    // double-double: the pairs (hi, lo) of both, the difference over the size of the value
    std::vector<double> qc( 4 * Kernel::ncouplings + 4 ), qp( 2 * Kernel::nparameters + 2 ), mc( 4 * Kernel::ncouplings + 4 ),
      mp( 2 * Kernel::nparameters + 2 );
    values.eventQuad( std::sqrt( 4 * M_PI * harness_card_as ), harness_card_as, harness_card_mur, harness_card_mux, qc.data(), qp.data() );
    ml_harness_mp_inputs( mc.data(), mp.data() );
    double quad_diff = 0;
    int quad_worst = -1;
    auto pairDiff = []( const double* a, const double* b, const double size ) {
      return size == 0 ? 0. : std::abs( ( a[0] - b[0] ) + ( a[1] - b[1] ) ) / size;
    };
    for( int n = 0; n < Kernel::ncouplings; n++ )
    {
      const double size = std::hypot( mc[4 * n], mc[4 * n + 2] );
      const double d = std::max( pairDiff( &qc[4 * n], &mc[4 * n], size ), pairDiff( &qc[4 * n + 2], &mc[4 * n + 2], size ) );
      if( d > quad_diff ) quad_diff = d, quad_worst = n;
    }
    for( int n = 0; n < Kernel::nparameters; n++ )
    {
      const double d = pairDiff( &qp[2 * n], &mp[2 * n], std::abs( mp[2 * n] ) );
      if( d > quad_diff ) quad_diff = d, quad_worst = Kernel::ncouplings + n;
    }
    const bool quad_ok = quad_diff <= 1e-28;
    if( !quad_ok && quad_worst >= 0 )
      std::printf( "worst double-double value: %%s\n", quad_worst < Kernel::ncouplings ? Kernel::coupling_names[quad_worst]
                                                                                    : Kernel::parameter_names[quad_worst - Kernel::ncouplings] );
    std::printf( "%%s couplings in double-double: largest difference to MadLoop's quadruple-precision values %%.3e of their size (bound 1e-28)\n",
                 quad_ok ? "PASSED" : "FAILED", quad_diff );
    if( coupling_diff > 1e-13 || !quad_ok ) return 1;
  }
  std::vector<cxtype_sv> ccoup( Kernel::ncouplings + 1 );
  for( int n = 0; n < Kernel::ncouplings; n++ ) ccoup[n] = lanes_cx( coup.data(), 0, n );
  std::vector<fptype> fparam( param.begin(), param.end() );

  // The rescue library, loaded as a double build loads it (RTLD_LOCAL), with MadLoop's
  // quadruple-precision couplings and parameters (MP__, as pairs) and, for the kernel's flavour
  // table, its double couplings, as MadLoop's rescue reads them
  void* rescue_handle = nullptr;
  madmatrix_loop_rescue_run_t rescue_run = nullptr;
  madmatrix_loop_rescue_coefficients_t rescue_coefficients = nullptr;
  std::vector<double> dd_coup( 2 * Kernel::ncouplings * 4 + 4, 0. ), dd_param( 2 * Kernel::nparameters + 2, 0. );
  if( rescue_path != "-" )
  {
    void* lib = dlopen( rescue_path.c_str(), RTLD_NOW | RTLD_LOCAL );
    if( !lib )
    {
      std::printf( "FAILED: the rescue library: %%s\n", dlerror() );
      return 2;
    }
    auto rescue_new = reinterpret_cast<madmatrix_loop_rescue_new_t>( dlsym( lib, "madmatrix_loop_rescue_new" ) );
    rescue_run = reinterpret_cast<madmatrix_loop_rescue_run_t>( dlsym( lib, "madmatrix_loop_rescue_run" ) );
    rescue_coefficients = reinterpret_cast<madmatrix_loop_rescue_coefficients_t>( dlsym( lib, "madmatrix_loop_rescue_coefficients" ) );
    char error[512] = "";
    rescue_handle = rescue_new ? rescue_new( "MadLoop5_resources/MadLoopParams.dat", error, sizeof( error ) ) : nullptr;
    if( !rescue_handle || !rescue_run || !rescue_coefficients )
    {
      std::printf( "FAILED: the rescue library: %%s\n", rescue_new ? error : "no entry points" );
      return 2;
    }
    std::vector<double> cq( ( Kernel::ncouplings + 1 ) * 4 );
    ml_harness_mp_inputs( cq.data(), dd_param.data() );
    std::vector<cplx> cdp( Kernel::ncouplings + 1 );
    ml_harness_coupdp( cdp.data() );
    for( int n = 0; n < 4 * Kernel::ncouplings; n++ ) dd_coup[n] = cq[n];
    for( int n = 0; n < Kernel::ncouplings; n++ )
    {
      dd_coup[4 * ( Kernel::ncouplings + n )] = cdp[n].real();
      dd_coup[4 * ( Kernel::ncouplings + n ) + 2] = cdp[n].imag();
    }
    if( spread > 0 ) // the flavour couplings are MadLoop's double ones, of the card's scale
      for( Point& pt: points ) std::copy( dd_coup.begin() + 4 * Kernel::ncouplings, dd_coup.end(), pt.dd_coup.begin() + 4 * Kernel::ncouplings );
  }
  int rescued = 0, rescued_stable = 0;
  double t_rescue = 0;
  std::vector<int> rescued_points;

  VirtualPage page;
  std::vector<fptype_momenta> momenta;
  std::vector<std::complex<double>> lc( VirtualPage::ncoefficients );
  std::vector<double> ct( VirtualPage::ncounterterms ), pw( 4 * Kernel::nwavefuncs );
  const double thres = params.mlstabthres;
  std::map<int, int> codes_ml, codes_cpp;
  int same = 0, differ = 0, differ_near = 0, rescue = 0, compared = 0, shown = 0;
  double worst_ratio = 0, worst_rel = 0, born_diff = 0, acc_lo = 1e300, acc_hi = 0;
  // NaN and infinities among the answers (Born, finite part, poles) of every point, MadLoop's and the
  // C++'s: the comparisons take maxima, which a NaN would pass
  long nonfinite_ml = 0, nonfinite_cpp = 0;
  // FNV-1a of the bits of the C++'s answers, accuracies and return codes: two runs with the same
  // print have the same answers to the bit
  struct
  {
    std::uint64_t value = 14695981039346656037ull;
    void add( const std::vector<double>& x )
    {
      const unsigned char* bytes = reinterpret_cast<const unsigned char*>( x.data() );
      for( std::size_t n = 0; n < x.size() * sizeof( double ); n++ ) value = ( value ^ bytes[n] ) * 1099511628211ull;
    }
  } fingerprint;
  int worst_point = -1;
  // the worst number's point in full, and the worst difference in units of the larger of the two
  // codes' accuracy estimates of its point (reported only: criterion (b) takes MadLoop's)
  char worst_line[512] = "";
  double worst_either = 0;
  int worst_either_point = -1;
  double t_cpp = 0;
  // where the C++'s time goes: the momenta improved and the multipliers planned, the page's
  // buffers set up, the kernel of the pages Virtual::plan gives, their evaluation (reductions,
  // stability checks, rescue), and the events that go through Virtual::call
  double t_prepare = 0, t_setup = 0, t_kernel = 0, t_evaluate = 0, t_calls = 0;
  double t_cpp_steady = 0; // the pages that start after the set-up, and their points
  int n_cpp_steady = 0;
  // the C++'s improved momenta of each point (ImprovePSPoint >= 0), and how many it improved
  std::vector<std::array<double, 4 * NEXTERNAL>> improved( npoints );
  int nimproved = 0;
  // The pages, in MadLoop's order of calls: when Virtual::plan gives the multipliers of every event
  // of a page (the filters of their rows set up), the kernel runs the page once, Virtual::evaluate
  // takes each event and the rescue those it flags; otherwise each event goes through
  // Virtual::call, which runs the kernel (and the rescue) as often as MadLoop's call needs
  int npaged = 0, ncalled = 0;
  std::vector<Answer> cpp_answers( npoints ); // each point's, for the UMAMI check
  for( int first = 0; first < npoints; first += NL )
  {
    double pl[NL][NEXTERNAL][4];
    int rows[NL];
    std::vector<int> mult( NCOMB * NL, 0 ), lane_mult( NCOMB );
    const int lanes = std::min( NL, npoints - first );
    const auto t1 = clock::now();
    bool planned = true;
    for( int l = 0; l < NL; l++ )
    {
      const int i = std::min( first + l, npoints - 1 ); // a short last page repeats its last point
      const Point& pt = points[i];
      std::memcpy( pl[l], pt.p, sizeof( pl[l] ) );
      // MadLoop improves the momenta of the call before any amplitude: the C++ before the kernel
      if( l < lanes )
      {
        if( virt.improve( pl[l], param.data() ) ) nimproved++;
        std::memcpy( improved[i].data(), pl[l], sizeof( pl[l] ) );
        planned = virt.plan( pt.row, pt.hel, lane_mult.data() ) && planned;
        for( int h = 0; h < NCOMB; h++ ) mult[h * NL + l] = lane_mult[h];
      }
      rows[l] = pt.row;
    }
    fill_page( pl, momenta );
    const auto ta = clock::now();
    std::vector<Answer> answers( NL );
    std::vector<int> done( NL, 1 );
    std::vector<std::vector<std::complex<double>>> lcs( NL, std::vector<std::complex<double>>( VirtualPage::ncoefficients ) );
    std::vector<std::vector<double>> cts( NL, std::vector<double>( VirtualPage::ncounterterms ) ),
      pws( NL, std::vector<double>( 4 * Kernel::nwavefuncs ) ), borns( NL, std::vector<double>( NCOLS ) );
    std::vector<Event> events( NL );
    std::vector<Virtual::NinjaRSRetry> retries( NL ); // each event's, before the next call resets it
    // the Born of each event, as the library computes it: a page of the kernel without loops, with
    // the event's helicity configuration or all of them (MadLoop's ANS(0, :), born_matrix.f)
    {
      std::vector<int> bmult( NCOMB * NL, 0 );
      for( int l = 0; l < NL; l++ )
      {
        const Point& pt = points[std::min( first + l, npoints - 1 )];
        for( int h = 0; h < NCOMB; h++ ) bmult[h * NL + l] = ( pt.hel == -1 || pt.hel == h + 1 ) ? 1 : 0;
      }
      page.run( momenta.data(), rows, ccoup.data(), fparam.data(), bmult.data(), false );
      for( int l = 0; l < lanes; l++ ) page.laneBorn( l, points[first + l].row, points[first + l].hel, borns[l].data() );
    }
    for( int l = 0; l < lanes; l++ )
    {
      const int i = first + l;
      const Point& pt = points[i];
      Event& ev = events[l];
      ev.row = pt.row;
      ev.hel = pt.hel;
      ev.mu_r = pt.mur;
      ev.born = borns[l].data();
      ev.parameters = param.data();
      ev.coefficients = lcs[l].data();
      ev.counterterms = cts[l].data();
      ev.momenta = pws[l].data();
      ev.p = improved[i].data();
      ev.p_user = &pt.p[0][0];
    }
    // the rescue of an event that Virtual flagged, with what its answer holds for the rescue
    auto rescueEvent = [&]( const int l, const Event& ev, Answer& a ) {
      madmatrix_loop_rescue_event r{};
      r.row = ev.row;
      r.hel = ev.hel;
      r.mu_r = ev.mu_r;
      r.prec_asked = ev.prec_asked;
      r.mult = a.mult.data();
      r.goodamp = a.goodamp;
      r.p_user = ev.p_user;
      r.p = ev.p;
      r.momenta = ev.momenta;
      r.born = ev.born;
      r.parameters = ev.parameters;
      r.coefficients = reinterpret_cast<const double*>( ev.coefficients );
      r.counterterms = ev.counterterms;
      r.evaluations = a.evaluations.data();
      r.dd_parameters = dd_param.data();
      r.dd_ncouplings = 2 * Kernel::ncouplings;
      r.dd_couplings = spread > 0 ? points[first + l].dd_coup.data() : dd_coup.data();
      r.ans = a.ans.data();
      r.prec = a.prec.data();
      r.ret_code = &a.ret_code;
      return r;
    };
    auto rescueRun = [&]( std::vector<madmatrix_loop_rescue_event>& flagged ) {
      const auto t2 = clock::now();
      char error[512] = "";
      if( rescue_run( rescue_handle, int( flagged.size() ), flagged.data(), error, sizeof( error ) ) != 0 )
      {
        std::printf( "FAILED: the rescue: %%s\n", error );
        std::exit( 2 );
      }
      t_rescue += std::chrono::duration<double>( clock::now() - t2 ).count();
      for( const auto& r: flagged )
      {
        rescued++;
        if( *r.ret_code / 100 == 3 ) rescued_stable++;
      }
    };
    const auto tb = clock::now();
    auto tc = tb;
    if( planned )
    {
      npaged += lanes;
      page.run( momenta.data(), rows, ccoup.data(), fparam.data(), mult.data() );
      tc = clock::now();
      std::vector<madmatrix_loop_rescue_event> flagged;
      for( int l = 0; l < lanes; l++ ) page.lane( l, lcs[l].data(), cts[l].data(), pws[l].data() );
      bool evaluated[NL];
      if( one_by_one )
        for( int l = 0; l < lanes; l++ )
        {
          evaluated[l] = virt.evaluate( events[l], answers[l] );
          retries[l] = virt.ninjarsRetry();
        }
      else
        virt.evaluate( events.data(), lanes, answers.data(), evaluated, retries.data() );
      for( int l = 0; l < lanes; l++ )
      {
        done[l] = evaluated[l];
        if( !done[l] && rescue_handle )
        {
          flagged.push_back( rescueEvent( l, events[l], answers[l] ) );
          done[l] = 1;
          rescued_points.push_back( first + l );
        }
      }
      if( !flagged.empty() ) rescueRun( flagged );
      virt.remember( answers[lanes - 1] );
    }
    else
      for( int l = 0; l < lanes; l++ )
      {
        ncalled++;
        const Virtual::KernelRun kernel = [&]( const int* m, Event& ) {
          std::vector<int> one( NCOMB * NL, 0 );
          for( int h = 0; h < NCOMB; h++ ) one[h * NL + l] = m[h];
          page.run( momenta.data(), rows, ccoup.data(), fparam.data(), one.data() );
          page.lane( l, lcs[l].data(), cts[l].data(), pws[l].data() );
        };
        const Virtual::RescueRun rescue_one = [&]( const Event& ev, const double*, Answer& a ) {
          if( !rescue_handle )
          {
            done[l] = 0;
            return;
          }
          std::vector<madmatrix_loop_rescue_event> one( 1, rescueEvent( l, ev, a ) );
          rescueRun( one );
          rescued_points.push_back( first + l );
        };
        const auto tl = clock::now();
        virt.call( events[l], kernel, rescue_one, answers[l] );
        note_slow( slow_calls, std::chrono::duration<double>( clock::now() - tl ).count(), first + l, answers[l].ret_code );
        retries[l] = virt.ninjarsRetry();
      }
    const auto te = clock::now();
    t_cpp += std::chrono::duration<double>( te - t1 ).count();
    if( first >= nsetup )
    {
      t_cpp_steady += std::chrono::duration<double>( te - t1 ).count();
      n_cpp_steady += lanes;
    }
    if( planned ) note_slow( slow_pages, std::chrono::duration<double>( te - t1 ).count(), first, answers[0].ret_code );
    t_prepare += std::chrono::duration<double>( ta - t1 ).count();
    t_setup += std::chrono::duration<double>( tb - ta ).count();
    if( planned )
    {
      t_kernel += std::chrono::duration<double>( tc - tb ).count();
      t_evaluate += std::chrono::duration<double>( te - tc ).count();
    }
    else
      t_calls += std::chrono::duration<double>( te - tb ).count();
    for( int l = 0; l < NL && first + l < npoints; l++ )
    {
      const int i = first + l;
      const Point& pt = points[i];
      const Answer& a = answers[l];
      if( !done[l] )
      {
        rescue++;
        continue;
      }
      cpp_answers[i] = a;
      codes_ml[pt.ret]++;
      codes_cpp[a.ret_code]++;
      fingerprint.add( a.ans );
      fingerprint.add( a.prec );
      fingerprint.add( { double( a.ret_code ) } );
      const double acc_ml = largest( pt.prec ), acc_cpp = largest( a.prec.data() );
      if( dump )
      {
        const Virtual::NinjaRSRetry& r = retries[l];
        std::fprintf( dump, "%%d %%d %%d %%d %%d %%.6e %%.6e %%d %%d %%d %%d %%.6e %%.6e %%d %%d %%d %%d %%.6e %%.6e\n", i, pt.row, pt.hel, pt.ret,
                      a.ret_code, acc_ml, acc_cpp, pt.nrs[0], pt.nrs[1], pt.nrs[2], pt.nrs[3], pt.nrs_acc[0], pt.nrs_acc[1], r.count,
                      r.pass, r.fail, r.hard_skip, r.native_acc, r.comp_acc );
      }
      for( int s = 0; s < NCOLS; s++ )
        for( int k = 0; k < 4; k++ )
        {
          const double ml = pt.ans[s][k], cpp = a.at( k, s );
          nonfinite_ml += nonfinite( &ml, 1 );
          nonfinite_cpp += nonfinite( &cpp, 1 );
        }
      if( a.ret_code != pt.ret )
      {
        differ++;
        // a different path is allowed when an accuracy is within a factor 10 of the threshold
        const bool near = near_threshold( { acc_ml, acc_cpp, pt.nrs_acc[0], pt.nrs_acc[1], retries[l].native_acc, retries[l].comp_acc }, thres );
        if( near ) differ_near++;
        std::printf( "point %%d (row %%d, hel %%d): return code MadLoop %%d C++ %%d, accuracy MadLoop %%.3e C++ %%.3e, threshold %%.1e%%s\n",
                     i, pt.row, pt.hel, pt.ret, a.ret_code, acc_ml, acc_cpp, thres, near ? " (near the threshold)" : "" );
        if( show_points.count( i ) )
          std::printf( "point %%d values: finite MadLoop %%+.15e C++ %%+.15e; single pole %%+.15e %%+.15e; double pole %%+.15e %%+.15e\n", i,
                       pt.ans[0][1], a.at( 1, 0 ), pt.ans[0][2], a.at( 2, 0 ), pt.ans[0][3], a.at( 3, 0 ) );
        continue;
      }
      same++;
      for( int s = 0; s <= NSQSO; s++ )
      {
        if( pt.prec[s] > 0 && a.prec[s] > 0 )
        {
          acc_lo = std::min( acc_lo, a.prec[s] / pt.prec[s] );
          acc_hi = std::max( acc_hi, a.prec[s] / pt.prec[s] );
        }
        const double size = std::abs( pt.ans[s][1] ) + std::abs( pt.ans[s][2] ) + std::abs( pt.ans[s][3] );
        for( int k = 1; k <= 3; k++ )
        {
          const double d = std::abs( a.at( k, s ) - pt.ans[s][k] );
          const double rel = size > 0 ? d / size : d;
          const double ratio = rel / std::max( 1e-9, pt.prec[s] );
          compared++;
          if( ratio > worst_ratio || harness_isnan( a.at( k, s ) ) )
          {
            worst_ratio = harness_isnan( a.at( k, s ) ) ? 1e300 : ratio;
            worst_point = i;
            std::snprintf( worst_line, sizeof( worst_line ),
                           "worst point %%d (row %%d, hel %%d), return code MadLoop %%d C++ %%d, squared order %%d, epsilon order %%d: "
                           "MadLoop %%+.15e C++ %%+.15e (sum of sizes %%.6e); accuracy MadLoop %%.3e C++ %%.3e",
                           i, pt.row, pt.hel, pt.ret, a.ret_code, s, k, pt.ans[s][k], a.at( k, s ), size, pt.prec[s], a.prec[s] );
          }
          const double either = harness_isnan( a.at( k, s ) ) ? 1e300 : rel / std::max( 1e-9, std::max( pt.prec[s], a.prec[s] ) );
          if( either > worst_either )
          {
            worst_either = either;
            worst_either_point = i;
          }
          worst_rel = std::max( worst_rel, rel );
        }
      }
      // the Born, against MadLoop's (born_matrix.f at P_USER, the C++ at the improved momenta)
      for( int s = 0; s <= Kernel::nsqsoborn; s++ )
        if( pt.ans[s][0] != 0 || a.at( 0, s ) != 0 )
          born_diff = std::max( born_diff, std::abs( a.at( 0, s ) - pt.ans[s][0] ) / std::max( std::abs( pt.ans[s][0] ), std::abs( a.at( 0, s ) ) ) );
      if( shown < 3 || show_points.count( i ) )
      {
        if( shown < 3 ) shown++;
        std::printf( "point %%d (row %%d, hel %%d), return code %%d: finite MadLoop %%+.15e C++ %%+.15e; single pole %%+.15e %%+.15e; double pole %%+.15e %%+.15e; accuracy %%.3e %%.3e\n",
                     i, pt.row, pt.hel, pt.ret, pt.ans[0][1], a.at( 1, 0 ), pt.ans[0][2], a.at( 2, 0 ), pt.ans[0][3], a.at( 3, 0 ),
                     pt.prec[0], a.prec[0] );
      }
    }
  }
  // The rescue's own steps against MadLoop's rescue, per rescued point (the first 20) and
  // helicity: its momenta put on shell again in double-double (SET_MP_PS), its coefficients and
  // counterterm sums (MP_COMPUTE_LOOP_COEFS), the coefficients in the group norm of the double
  // check, all with the bounds of the step 3 double-double check (the double bounds times 2^-53).
  // Where MadLoop's rescue adds flavour couplings in double, the coefficients and counterterm sums
  // take the double bounds (plan change 13); the momenta keep theirs.
  bool rescue_ok = true;
  if( rescue_handle && !rescued_points.empty() )
  {
    if( !Virtual( process, params, true ).quadIntegrand() )
      std::printf( "rescue: its integrand is in double (UseQPIntegrandFor .FALSE.): the double pass's coefficients\n" );
    else
    {
      const double E = point_energy( energy, pm ), unit = std::ldexp( 1., -53 );
      const double scale_bound = double_reference ? 1. : unit;
      const double p_bound = 1e-15 * unit, c_bound = 1e-12 * scale_bound, small_bound = 1e-14 * scale_bound;
      double p_worst = 0, c_worst = 0, c_small = 0, ct_worst = 0;
      int c_compared = 0, c_vanishing = 0, c_zero = 0, c_point = -1, c_hel = 0, c_group = 0, ct_compared = 0;
      // criterion (a)'s fallback: a group over the bound passes if its error, in units of its own
      // epsilon (2^-104), is within DD_OVER_IEEE times that of MadLoop's double coefficients of the
      // double pass's momenta against the same quadruple-precision ones, in units of 2^-52.
      // DD_OVER_IEEE: the largest ratio of the worst-case relative errors of one operation, in these
      // units, of the double-double arithmetic of the rescue (CompleXDW's default modes: an add
      // within 2u^2, a product within 5u^2, a quotient within 9.8u^2, u = 2^-53; Joldes, Muller and
      // Popescu 2017, Muller and Rideau 2022) to IEEE double's (u): the quotient's 2.45 against 0.5.
      // Double-double is less accurate than IEEE double in units of its epsilon, so a ratio of 1
      // cannot be asked of it.
      constexpr double DD_OVER_IEEE = 4.9;
      int over = 0, over_failed = 0;
      double over_ratio = 0;
      Values vdp;
      vdp.resize();
      std::vector<cplx> cdp_unused( Kernel::ncouplings + 1 );
      std::vector<double> pdp_unused( Kernel::nparameters + 1 );
      long nonfinite_r = 0, nonfinite_q = 0;
      std::vector<std::vector<double>> lr( NCOMB + 1, std::vector<double>( 4 * NLC ) ), lq( NCOMB + 1, std::vector<double>( 4 * NLC ) );
      std::vector<double> pr( 8 * NEXTERNAL ), pq( 8 * NEXTERNAL ), ctr( 2 * NANS ), qa( 2 * NANS ), cq( 4 * ( Kernel::ncouplings + 1 ) ),
        pmq( 2 * Kernel::nparameters + 2 );
      const int ncheck = std::min( int( rescued_points.size() ), 20 );
      for( int j = 0; j < ncheck; j++ )
      {
        const int i = rescued_points[j];
        const Point& pt = points[i];
        double scale = 0; // the point's largest coefficient times the energy to its rank and denominators
        for( int h = 1; h <= NCOMB; h++ )
        {
          madmatrix_loop_rescue_event r{};
          r.row = pt.row;
          r.hel = h;
          r.mu_r = pt.mur;
          r.p_user = &pt.p[0][0];
          r.p = improved[i].data();
          r.dd_parameters = dd_param.data();
          r.dd_ncouplings = 2 * Kernel::ncouplings;
          r.dd_couplings = dd_coup.data();
          char error[512] = "";
          if( rescue_coefficients( rescue_handle, 1, &r, pr.data(), lr[h].data(), ctr.data(), error, sizeof( error ) ) != 0 )
          {
            std::printf( "FAILED: the rescue's coefficients: %%s\n", error );
            return 2;
          }
          int f[NEXTERNAL], hl[NEXTERNAL];
          ml_harness_mp( &pt.p[0][0], h, pt.row + 1, pq.data(), lq[h].data(), cq.data(), pmq.data(), f, hl );
          ml_harness_mp_ans( qa.data() );
          nonfinite_r += nonfinite( pr.data(), 8 * NEXTERNAL ) + nonfinite( lr[h].data(), 4 * NLC ) + nonfinite( ctr.data(), 2 * NANS );
          nonfinite_q += nonfinite( pq.data(), 8 * NEXTERNAL ) + nonfinite( lq[h].data(), 4 * NLC ) + nonfinite( qa.data(), 2 * NANS );
          if( h == 1 )
          {
            double emax = 0;
            for( int k = 0; k < NEXTERNAL; k++ ) emax = std::max( emax, std::abs( pq[8 * k] ) );
            for( int n = 0; n < 4 * NEXTERNAL; n++ )
              p_worst = std::max( p_worst, std::abs( ( pr[2 * n] - pq[2 * n] ) + ( pr[2 * n + 1] - pq[2 * n + 1] ) ) / emax );
          }
          // the counterterm sums of the helicity: ours [order][split order][pair], MadLoop's
          // [split order][order][pair]; the largest difference against the largest sum
          double size = 0, diff = 0;
          for( int o = 0; o < 3; o++ )
            for( int s = 0; s <= NSQSO; s++ )
            {
              const double *m = &qa[( s * 3 + o ) * 2], *c = &ctr[( o * ( NSQSO + 1 ) + s ) * 2];
              size = std::max( size, std::abs( m[0] ) );
              diff = std::max( diff, std::abs( ( c[0] - m[0] ) + ( c[1] - m[1] ) ) );
            }
          if( size > 0 )
          {
            ct_worst = std::max( ct_worst, diff / size );
            ct_compared++;
          }
          for( int n = 0; n < NLC; n++ )
            scale = std::max( scale, std::hypot( lq[h][4 * n], lq[h][4 * n + 2] ) *
                                       std::pow( E, monomial_rank( n %% LOOPMAXCOEFS ) - 2 * Kernel::group_denominators[n / ( NSQSO * LOOPMAXCOEFS )] ) );
        }
        int dp_hel = 0; // the helicity whose MadLoop double coefficients vdp.lc holds
        for( int h = 1; h <= NCOMB; h++ )
          for( int s = 0; s < NSQSO; s++ )
          {
            double all = 0;
            for( int g = 0; g < NGROUPS; g++ )
              for( int c = 0; c < LOOPMAXCOEFS; c++ )
              {
                const double* q = &lq[h][4 * ( ( g * NSQSO + s ) * LOOPMAXCOEFS + c )];
                all = std::max( all, std::hypot( q[0], q[2] ) * std::pow( E, monomial_rank( c ) - 2 * Kernel::group_denominators[g] ) );
              }
            const double reference = all >= SMALL * scale ? all : scale;
            for( int g = 0; g < NGROUPS; g++ )
            {
              double num = 0, den = 0;
              for( int c = 0; c < LOOPMAXCOEFS; c++ )
              {
                const int n = 4 * ( ( g * NSQSO + s ) * LOOPMAXCOEFS + c );
                const double *q = &lq[h][n], *x = &lr[h][n], w = std::pow( E, monomial_rank( c ) );
                num = std::max( num, std::hypot( ( x[0] - q[0] ) + ( x[1] - q[1] ), ( x[2] - q[2] ) + ( x[3] - q[3] ) ) * w );
                den = std::max( den, std::hypot( q[0], q[2] ) * w );
              }
              if( num == 0 && den == 0 )
              {
                c_zero++;
                continue;
              }
              const double to_amplitude = std::pow( E, -2 * Kernel::group_denominators[g] );
              double err;
              if( den * to_amplitude >= SMALL * reference )
                err = num / den;
              else
              {
                c_vanishing++;
                err = num * to_amplitude / reference;
                c_small = std::max( c_small, err );
              }
              c_compared++;
              if( err > c_worst )
              {
                c_worst = err;
                c_point = i;
                c_hel = h;
                c_group = g + 1;
              }
              if( err > c_bound && !double_reference )
              {
                if( dp_hel != h )
                {
                  int fd[NEXTERNAL], hd[NEXTERNAL];
                  ml_harness_helicity( improved[i].data(), h, pt.row + 1, vdp.w.data(), vdp.pw.data(), vdp.amp.data(), vdp.lc.data(),
                                       cdp_unused.data(), pdp_unused.data(), vdp.ampl.data(), fd, hd, vdp.ans.data() );
                  dp_hel = h;
                }
                double num_dp = 0;
                for( int c = 0; c < LOOPMAXCOEFS; c++ )
                {
                  const int n = ( g * NSQSO + s ) * LOOPMAXCOEFS + c;
                  const double* q = &lq[h][4 * n];
                  num_dp = std::max( num_dp, std::hypot( ( vdp.lc[n].real() - q[0] ) - q[1], ( vdp.lc[n].imag() - q[2] ) - q[3] ) *
                                               std::pow( E, monomial_rank( c ) ) );
                }
                const double err_dp = den * to_amplitude >= SMALL * reference ? num_dp / den : num_dp * to_amplitude / reference;
                const double ratio = ( err / std::ldexp( 1., -104 ) ) / std::max( err_dp / std::ldexp( 1., -52 ), 1e-300 );
                over++;
                over_ratio = std::max( over_ratio, ratio );
                if( ratio > DD_OVER_IEEE ) over_failed++;
                std::printf( "rescue: point %%d helicity %%d group %%d over the bound: %%.3e, %%.0f epsilons; MadLoop's double %%.3e, %%.0f epsilons\n", i, h,
                             g + 1, err, err / std::ldexp( 1., -104 ), err_dp, err_dp / std::ldexp( 1., -52 ) );
              }
            }
          }
      }
      // the coefficients: within the bounds, or over the group norm's within DD_OVER_IEEE of
      // MadLoop's double's accuracy in units of epsilon (criterion (a)'s fallback)
      const bool c_ok = ( c_worst <= c_bound || ( !double_reference && over_failed == 0 ) ) && c_small <= small_bound;
      rescue_ok = p_worst <= p_bound && c_ok && ct_worst <= c_bound && c_compared > 0 && nonfinite_r == 0 && nonfinite_q == 0;
      std::printf( "%%s rescue against MadLoop's quadruple precision, %%d points, every helicity: momenta within %%.3e of the largest energy "
                   "(bound %%.1e); coefficients, %%d (point, helicity, group, order): worst group norm %%.3e (bound %%.1e) at point %%d "
                   "helicity %%d group %%d, %%d groups below %%.0e of the largest, worst %%.3e (bound %%.1e), %%d zero in both; counterterm "
                   "sums, %%d (point, helicity) not zero, within %%.3e of the largest (bound %%.1e); %%ld and %%ld NaN or infinite numbers\n",
                   rescue_ok ? "PASSED" : "FAILED", ncheck, p_worst, p_bound, c_compared, c_worst, c_bound, c_point, c_hel, c_group, c_vanishing,
                   SMALL, c_small, small_bound, c_zero, ct_compared, ct_worst, c_bound, nonfinite_r, nonfinite_q );
      if( double_reference )
        std::printf( "rescue: the bounds of the coefficients and counterterm sums are those of double precision: MadLoop's rescue adds "
                     "flavour couplings in double (plan change 13)\n" );
      if( over > 0 )
        std::printf( "%%s rescue: %%d (point, helicity, group, order) over the group norm's bound, %%d of them less accurate than MadLoop's "
                     "double in units of epsilon by more than %%.2g, double-double's worst ratio per operation (worst ratio %%.3g)\n",
                     over_failed == 0 ? "PASSED" : "FAILED", over, over_failed, DD_OVER_IEEE, over_ratio );
    }
  }
  // A page of the rescue whose events have different couplings, as with an alpha_s per event:
  // each lane must give, to the bit, what its event gives alone, and the couplings must matter.
  // The second event's couplings are the first's times 2, exact in double-double.
  bool page_ok = true;
  if( rescue_handle && Virtual( process, params, true ).quadIntegrand() )
  {
    const int idx[2] = { rescued_points.empty() ? 0 : rescued_points[0],
                         rescued_points.size() > 1 ? rescued_points[1] : std::min( 1, npoints - 1 ) };
    std::vector<double> dd_coup2( dd_coup );
    for( auto& x: dd_coup2 ) x *= 2;
    madmatrix_loop_rescue_event r[2] = {};
    for( int k = 0; k < 2; k++ )
    {
      const Point& pt = points[idx[k]];
      r[k].row = pt.row;
      r[k].hel = -1; // every helicity: one alone may have no coefficient (u d > u d at helicity 1)
      r[k].mu_r = pt.mur;
      r[k].p_user = &pt.p[0][0];
      r[k].p = improved[idx[k]].data();
      r[k].dd_parameters = dd_param.data();
      r[k].dd_ncouplings = 2 * Kernel::ncouplings;
      r[k].dd_couplings = k ? dd_coup2.data() : dd_coup.data();
    }
    constexpr int np = 8 * NEXTERNAL, nc = 4 * NLC, nt = 2 * NANS;
    std::vector<double> pp( 2 * np ), cc( 2 * nc ), tt( 2 * nt ), p1( np ), c1( nc ), t1( nt ), c0( nc );
    char error[512] = "";
    bool failed = rescue_coefficients( rescue_handle, 2, r, pp.data(), cc.data(), tt.data(), error, sizeof( error ) ) != 0;
    long lane_differ = 0, nonfinite_page = nonfinite( cc.data(), 2 * nc ) + nonfinite( tt.data(), 2 * nt );
    for( int k = 0; k < 2 && !failed; k++ )
    {
      failed = rescue_coefficients( rescue_handle, 1, &r[k], p1.data(), c1.data(), t1.data(), error, sizeof( error ) ) != 0;
      for( int n = 0; n < np && !failed; n++ ) lane_differ += std::memcmp( &pp[k * np + n], &p1[n], sizeof( double ) ) != 0;
      for( int n = 0; n < nc && !failed; n++ ) lane_differ += std::memcmp( &cc[k * nc + n], &c1[n], sizeof( double ) ) != 0;
      for( int n = 0; n < nt && !failed; n++ ) lane_differ += std::memcmp( &tt[k * nt + n], &t1[n], sizeof( double ) ) != 0;
    }
    // the second event with the first's couplings: its coefficients must change
    madmatrix_loop_rescue_event same = r[1];
    same.dd_couplings = dd_coup.data();
    if( !failed ) failed = rescue_coefficients( rescue_handle, 1, &same, p1.data(), c0.data(), t1.data(), error, sizeof( error ) ) != 0;
    long changed = 0;
    for( int n = 0; n < nc && !failed; n++ ) changed += c0[n] != cc[nc + n];
    if( failed )
    {
      std::printf( "FAILED: the rescue's coefficients of a page with two couplings: %%s\n", error );
      return 2;
    }
    page_ok = lane_differ == 0 && changed > 0 && nonfinite_page == 0;
    std::printf( "%%s rescue page with two sets of couplings (an alpha_s per event): points %%d and %%d, the second's couplings doubled; "
                 "%%ld numbers of a lane differ from its event alone, %%ld coefficients change with the couplings, %%ld NaN or infinite\n",
                 page_ok ? "PASSED" : "FAILED", idx[0], idx[1], lane_differ, changed, nonfinite_page );
  }
  if( params.improve_ps_point >= 0 )
  {
    // MadLoop's own improvement of each point (IMPROVE_PS_POINT_PRECISION, in real*16)
    int same_bits = 0, ncomp = 0;
    double worst = 0, moved_ml = 0, moved_cpp = 0;
    for( int i = 0; i < npoints; i++ )
    {
      double q[NEXTERNAL][4], emax = 0;
      ml_harness_improve( &points[i].p[0][0], &q[0][0] );
      for( int k = 0; k < NEXTERNAL; k++ ) emax = std::max( emax, std::abs( q[k][0] ) );
      for( int k = 0; k < NEXTERNAL; k++ )
        for( int j = 0; j < 4; j++ )
        {
          const double c = improved[i][4 * k + j];
          ncomp++;
          moved_ml = std::max( moved_ml, std::abs( q[k][j] - points[i].p[k][j] ) / emax );
          moved_cpp = std::max( moved_cpp, std::abs( c - points[i].p[k][j] ) / emax );
          if( std::memcmp( &c, &q[k][j], sizeof( double ) ) == 0 )
            same_bits++;
          else
            worst = std::max( worst, std::abs( c - q[k][j] ) / emax );
        }
    }
    std::printf( "%%s improvement (ImprovePSPoint %%d): the C++ improved %%d of %%d points; its momenta are MadLoop's in %%d of %%d components, "
                 "the others within %%.3e of the point's largest energy\n",
                 worst <= 1e-15 ? "PASSED" : "FAILED", params.improve_ps_point, nimproved, npoints, same_bits, ncomp, worst );
    std::printf( "improvement: the largest change of a component, over the point's largest energy: MadLoop %%.3e, C++ %%.3e\n", moved_ml,
                 moved_cpp );
    if( worst > 1e-15 ) return 1;
  }
  std::printf( "answers of the C++: fingerprint %%016llx\n", static_cast<unsigned long long>( fingerprint.value ) );
  std::printf( "return codes, MadLoop:" );
  for( const auto& c: codes_ml ) std::printf( " %%d x%%d", c.first, c.second );
  std::printf( "; C++:" );
  for( const auto& c: codes_cpp ) std::printf( " %%d x%%d", c.first, c.second );
  std::printf( "\n" );
  const bool codes_ok = differ == differ_near && rescue == 0;
  std::printf( "%%s return codes: %%d points the same, %%d differ (%%d with an accuracy within a factor 10 of the threshold %%.1e), %%d need the rescue\n",
               codes_ok ? "PASSED" : "FAILED", same, differ, differ_near, thres, rescue );
  const bool ans_ok = same > 0 && worst_ratio <= 1. && born_diff <= 1e-10 && nonfinite_ml == 0 && nonfinite_cpp == 0;
  std::printf( "%%s answers: %%d (point, squared order, order in epsilon) compared; worst difference %%.3e of max(1e-9, MadLoop's accuracy)%%s, %%.3e of the sum of sizes; Born computed, largest relative difference %%.3e (bound 1e-10); NaN or infinite answers: MadLoop %%ld, C++ %%ld\n",
               ans_ok ? "PASSED" : "FAILED", compared, worst_ratio,
               worst_point >= 0 ? ( " at point " + std::to_string( worst_point ) ).c_str() : "", worst_rel, born_diff,
               nonfinite_ml, nonfinite_cpp );
  if( worst_line[0] ) std::printf( "%%s\n", worst_line );
  if( worst_either_point >= 0 )
    std::printf( "answers against the larger accuracy of the two codes: worst difference %%.3e of max(1e-9, accuracy) at point %%d\n",
                 worst_either, worst_either_point );
  if( acc_hi > 0 )
    std::printf( "accuracies: C++ over MadLoop from %%.3g to %%.3g\n", acc_lo, acc_hi );
  if( rescue_handle )
    std::printf( "rescue: the C++ rescued %%d points, %%d of them stable (H = 3), in %%.1f us per rescued point\n", rescued, rescued_stable,
                 rescued > 0 ? 1e6 * t_rescue / rescued : 0. );
  std::printf( "calls: %%d events through Virtual::evaluate (a page with the filters set up), %%d through Virtual::call\n", npaged, ncalled );
  std::printf( "time (indicative): MadLoop %%.1f us per point, C++ %%.1f us per point (%%s backend, %%d lanes)\n", 1e6 * t_ml / npoints,
               1e6 * t_cpp / npoints, NL > 1 ? "SIMD" : "scalar", NL );
  std::printf( "time split of the C++ (us per point): momenta and plan %%.1f, page set-up %%.1f, kernel of the planned pages %%.1f, "
               "their evaluation (reductions, checks, rescue) %%.1f, events through Virtual::call %%.1f\n",
               1e6 * t_prepare / npoints, 1e6 * t_setup / npoints, 1e6 * t_kernel / npoints, 1e6 * t_evaluate / npoints,
               1e6 * t_calls / npoints );
  if( npoints > nsetup && n_cpp_steady > 0 )
    std::printf( "time after the set-up (from point %%d, the filters settled, as in a long run): MadLoop %%.1f us per point, C++ %%.1f us "
                 "per point\n", nsetup, 1e6 * t_ml_steady / ( npoints - nsetup ), 1e6 * t_cpp_steady / n_cpp_steady );
  const auto slowest = [&]( const char* what, const std::vector<Slow>& top ) {
    std::printf( "slowest %%s:", what );
    for( std::size_t k = 0; k < top.size(); k++ )
      std::printf( "%%s point %%d (row %%d, hel %%d, return code %%d) %%.3g ms", k ? "," : "", top[k].point, points[top[k].point].row,
                   points[top[k].point].hel, top[k].code, 1e3 * top[k].t );
    std::printf( "%%s\n", top.empty() ? " none" : "" );
  };
  slowest( "MadLoop points", slow_ml );
  slowest( "C++ events through Virtual::call", slow_calls );
  slowest( "C++ pages (their first point and its code)", slow_pages );
  // The bridge's entry point (LoopUmami.h): every point again, in one call of umami_matrix_element,
  // with a new instance whose filters (umami_filters) start as the C++'s did, the couplings its own
  // from the card at the alpha_s of UMAMI_IN_ALPHA_S: against MadLoop's answers by the
  // criteria above (the Born, UMAMI_OUT_MATRIX_ELEMENT, too), and against the C++'s answers of the
  // check above, which the same calls in the same order give bit for bit
  bool umami_ok = true;
  if( !umami_filters.empty() )
  {
    UmamiHandle h = nullptr;
    if( umami_initialize( &h, "../../Cards/param_card.dat" ) != UMAMI_SUCCESS ||
        madmatrix_loop_set_paths( h, "MadLoop5_resources/MadLoopParams.dat", umami_filters.c_str(),
                                  rescue_path != "-" ? rescue_path.c_str() : "/no/rescue/library" ) != UMAMI_SUCCESS )
    {
      std::printf( "FAILED umami: the instance\n" );
      return 1;
    }
    const std::size_t n = npoints;
    std::vector<double> mom( n * NEXTERNAL * 4 ), scale( n ), g( n, harness_card_as );
    std::vector<unsigned int> flavor( n );
    std::vector<int> helicity( n ), code( n );
    for( std::size_t e = 0; e < n; e++ )
    {
      for( int i = 0; i < NEXTERNAL; i++ )
        for( int k = 0; k < 4; k++ ) mom[n * ( NEXTERNAL * k + i ) + e] = points[e].p[i][k];
      scale[e] = points[e].mur;
      flavor[e] = points[e].row;
      helicity[e] = points[e].hel - 1; // -1: the sum
    }
    std::vector<double> loop( n * 3 * NSQSO ), acc( n * ( NSQSO + 1 ) ), born( n );
    const UmamiInputKey in_keys[] = { UMAMI_IN_MOMENTA, UMAMI_IN_FLAVOR_INDEX, UMAMI_IN_HELICITY_INDEX, UMAMI_IN_SCALE, UMAMI_IN_ALPHA_S };
    const void* in[] = { mom.data(), flavor.data(), helicity.data(), scale.data(), g.data() };
    const UmamiOutputKey out_keys[] = { UMAMI_OUT_LOOP, UMAMI_OUT_LOOP_ACCURACY, UMAMI_OUT_LOOP_RETURN_CODE, UMAMI_OUT_MATRIX_ELEMENT };
    void* out[] = { loop.data(), acc.data(), code.data(), born.data() };
    const auto tu = clock::now();
    const UmamiStatus status = umami_matrix_element( h, n, n, 0, 5, in_keys, in, 4, out_keys, out );
    const double t_umami = std::chrono::duration<double>( clock::now() - tu ).count();
    if( status != UMAMI_SUCCESS )
    {
      std::printf( "FAILED umami: umami_matrix_element returns %%d: %%s\n", int( status ), madmatrix_loop_error( h ) );
      return 1;
    }
    int u_same = 0, u_differ = 0, u_near = 0, u_identical = 0, u_compared = 0;
    double u_worst = 0, u_born = 0, u_cpp = 0;
    for( std::size_t e = 0; e < n; e++ )
    {
      const Point& pt = points[e];
      double acc_ml = 0, acc_um = 0;
      for( int s = 0; s <= NSQSO; s++ )
      {
        acc_ml = std::max( acc_ml, pt.prec[s] );
        acc_um = std::max( acc_um, acc[s * n + e] );
      }
      bool identical = code[e] == cpp_answers[e].ret_code;
      for( int s = 0; s < NSQSO; s++ )
        for( int k = 0; k < 3; k++ )
        {
          const double u = loop[( s + NSQSO * k ) * n + e], c = cpp_answers[e].ncolumns ? cpp_answers[e].at( k + 1, s + 1 ) : 0.;
          identical = identical && u == c;
          if( u != c ) u_cpp = std::max( u_cpp, std::abs( u - c ) / std::max( std::abs( u ), std::abs( c ) ) );
        }
      if( identical ) u_identical++;
      if( code[e] != pt.ret )
      {
        u_differ++;
        if( near_threshold( { acc_ml, acc_um, pt.nrs_acc[0], pt.nrs_acc[1] }, thres ) ) u_near++;
        continue;
      }
      u_same++;
      for( int s = 1; s <= NSQSO; s++ )
      {
        const double size = std::abs( pt.ans[s][1] ) + std::abs( pt.ans[s][2] ) + std::abs( pt.ans[s][3] );
        for( int k = 1; k <= 3; k++ )
        {
          const double u = loop[( s - 1 + NSQSO * ( k - 1 ) ) * n + e];
          const double d = std::abs( u - pt.ans[s][k] );
          u_compared++;
          u_worst = std::max( u_worst, harness_isnan( u ) ? 1e300 : ( size > 0 ? d / size : d ) / std::max( 1e-9, pt.prec[s] ) );
        }
      }
      if( pt.ans[0][0] != 0 || born[e] != 0 )
        u_born = std::max( u_born, std::abs( born[e] - pt.ans[0][0] ) / std::max( std::abs( pt.ans[0][0] ), std::abs( born[e] ) ) );
    }
    umami_ok = u_differ == u_near && u_same > 0 && u_worst <= 1. && u_born <= 1e-10;
    std::printf( "%%s umami: %%zu points in one call of umami_matrix_element (LoopUmami.h, couplings from the card): return codes %%d the same as "
                 "MadLoop's, %%d differ (%%d near the threshold); %%d answers within %%.3e of max(1e-9, MadLoop's accuracy); Born within "
                 "%%.3e (bound 1e-10); %%d of %%zu points bit for bit the C++'s above (largest relative difference otherwise %%.3e); "
                 "%%.1f us per point\n",
                 umami_ok ? "PASSED" : "FAILED", n, u_same, u_differ, u_near, u_compared, u_worst, u_born, u_identical, n, u_cpp,
                 1e6 * t_umami / n );
    // Events that each have their own scale and strong coupling, as MadFKS's do: in one call of
    // umami_matrix_element (pages of events that differ in both) against MadLoop with the couplings of
    // each event, and against a call per event, bit for bit. The filters are settled by the calls above.
    // MadLoop evolves the parameters of running.py to the strong coupling of the event: so do these
    using madmatrix::loop::ModelValues;
    const std::size_t m = std::min<std::size_t>( n, 1000 );
    std::mt19937_64 event_rng( 20261227 );
    std::uniform_real_distribution<double> event_draw( 0., 1. );
    std::vector<double> gx( m, 0. ), mux( m );
    for( std::size_t e = 0; e < m; e++ )
    {
      scale[e] = points[e].mur * ( 0.5 + 1.5 * event_draw( event_rng ) );
      g[e] = harness_card_as * ( 0.7 + 0.6 * event_draw( event_rng ) );
      mux[e] = harness_card_mux;
      if( ModelValues::nrunning() > 0 ) gx[e] = std::sqrt( 4 * M_PI * g[e] );
    }
    struct Result
    {
      std::vector<double> loop, acc, born;
      std::vector<int> code;
      bool operator==( const Result& r ) const
      {
        const auto same = []( const std::vector<double>& a, const std::vector<double>& b ) {
          return a.size() == b.size() && std::memcmp( a.data(), b.data(), a.size() * sizeof( double ) ) == 0;
        };
        return same( loop, r.loop ) && same( acc, r.acc ) && same( born, r.born ) && code == r.code;
      }
    };
    bool called = true;
    const auto setRunning = [&]( const double nf, const double* g0 ) {
      called = called && umami_set_parameter( h, "umami:running_flavours", nf, 0. ) == UMAMI_SUCCESS;
      for( int k = 0; k < ModelValues::nrunningScales(); k++ )
        called = called && umami_set_parameter( h, ( std::string( "umami:running_g0:" ) + ModelValues::runningScaleBlock( k ) ).c_str(),
                                                g0[k], 0. ) == UMAMI_SUCCESS;
    };
    if( ModelValues::nrunning() > 0 ) setRunning( running_nf, running_g0.data() );
    // the m events in calls of size events each
    const auto run = [&]( const std::size_t size ) {
      Result r{ std::vector<double>( n * 3 * NSQSO ), std::vector<double>( n * ( NSQSO + 1 ) ), std::vector<double>( n ),
                std::vector<int>( n ) };
      const UmamiInputKey keys[] = { UMAMI_IN_MOMENTA, UMAMI_IN_FLAVOR_INDEX, UMAMI_IN_HELICITY_INDEX, UMAMI_IN_SCALE,
                                     UMAMI_IN_ALPHA_S, UMAMI_IN_G_STRONG_EXTRA_SCALE, UMAMI_IN_EXTRA_SCALE };
      const void* values[] = { mom.data(), flavor.data(), helicity.data(), scale.data(), g.data(), gx.data(), mux.data() };
      void* results[] = { r.loop.data(), r.acc.data(), r.code.data(), r.born.data() };
      for( std::size_t e = 0; e < m; e += size )
        if( umami_matrix_element( h, std::min( size, m - e ), n, e, 7, keys, values, 4, out_keys, results ) != UMAMI_SUCCESS )
        {
          std::printf( "FAILED umami events: %%s\n", madmatrix_loop_error( h ) );
          called = false;
          break;
        }
      return r;
    };
    const Result batch = run( m ), single = run( 1 ), odd = run( NL + 1 ); // odd: pages that are not full
    int e_same = 0, e_differ = 0, e_near = 0, e_moved = 0;
    double e_worst = 0, e_born = 0;
    for( std::size_t e = 0; e < m; e++ )
    {
      double a[NCOLS][4], prec[NSQSO + 1], mur = 0, acc_ml = 0, acc_um = 0;
      int ret = 0;
      ml_harness_event( scale[e], g[e] );
      ml_harness_virt( &points[e].p[0][0], points[e].row + 1, points[e].hel, &a[0][0], prec, &ret, &mur );
      int nrs[4];
      double nrs_acc[2];
      ml_harness_nrs( nrs, nrs_acc );
      if( std::abs( mur / scale[e] - 1 ) > 1e-14 ) called = false;
      for( int s = 0; s <= NSQSO; s++ )
      {
        acc_ml = std::max( acc_ml, prec[s] );
        acc_um = std::max( acc_um, batch.acc[s * n + e] );
      }
      if( batch.loop[e] != loop[e] ) e_moved++;
      if( batch.code[e] != ret )
      {
        e_differ++;
        if( near_threshold( { acc_ml, acc_um, nrs_acc[0], nrs_acc[1] }, thres ) )
          e_near++;
        else
          std::printf( "umami events: event %%zu (row %%d, helicity %%d): return code %%d with the accuracy %%.3e, MadLoop %%d with %%.3e\n", e,
                       points[e].row, points[e].hel, batch.code[e], acc_um, ret, acc_ml );
        continue;
      }
      e_same++;
      for( int s = 1; s <= NSQSO; s++ )
      {
        const double size = std::abs( a[s][1] ) + std::abs( a[s][2] ) + std::abs( a[s][3] );
        for( int k = 1; k <= 3; k++ )
        {
          const double u = batch.loop[( s - 1 + NSQSO * ( k - 1 ) ) * n + e], d = std::abs( u - a[s][k] );
          e_worst = std::max( e_worst, harness_isnan( u ) ? 1e300 : ( size > 0 ? d / size : d ) / std::max( 1e-9, prec[s] ) );
        }
      }
      if( a[0][0] != 0 || batch.born[e] != 0 )
        e_born = std::max( e_born, std::abs( batch.born[e] - a[0][0] ) / std::max( std::abs( a[0][0] ), std::abs( batch.born[e] ) ) );
    }
    ml_harness_event( points[0].mur, harness_card_as );
    const bool events_ok = called && batch == single && batch == odd && e_differ == e_near && e_same > 0 && e_worst <= 1. &&
                           e_born <= 1e-10 && e_moved > 0;
    std::printf( "%%s umami events: %%zu events with a scale and an alpha_s of their own: one call %%s a call per event, and %%s calls of %%d; "
                 "return codes %%d the same as MadLoop's, %%d differ (%%d near the threshold); answers within %%.3e of max(1e-9, MadLoop's "
                 "accuracy); Born within %%.3e (bound 1e-10); %%d answers are not those of the card's scale\n",
                 events_ok ? "PASSED" : "FAILED", m, batch == single ? "gives the bits of" : "DIFFERS from",
                 batch == odd ? "of" : "DIFFERS from", NL + 1, e_same, e_differ, e_near, e_worst, e_born, e_moved );
    umami_ok = umami_ok && events_ok;
    // The parameters that running.py evolves: events at different extra scales in one page, with one set of
    // constants of the running and then, in the same instance, another. Against a call per event, and
    // against the instance with the evolved values in place of the card's and no running
    if( ModelValues::nrunning() > 0 )
    {
      const double extra[4] = { 0., 1.05, 1.17, 1.3 };
      std::vector<int> which( m );
      for( std::size_t e = 0; e < m; e++ ) which[e] = int( 4 * event_draw( event_rng ) ) %% 4;
      const ModelValues values( harness_card );
      std::vector<double> card( ModelValues::nrunning() );
      for( int i = 0; i < ModelValues::nrunning(); i++ ) called = called && umami_get_parameter( h, harness_running[i], &card[i], nullptr ) == UMAMI_SUCCESS;
      std::vector<Result> of_constants;
      for( int c = 0; c < 2; c++ )
      {
        std::vector<double> constants( 1 + ModelValues::nrunningScales(), c ? 1.10 : 1.2177 );
        constants[0] = c ? 4. : 5.;
        setRunning( constants[0], constants.data() + 1 );
        for( std::size_t e = 0; e < m; e++ ) gx[e] = extra[which[e]];
        const Result together = run( m ), apart = run( 1 );
        of_constants.push_back( together );
        double worst = 0, moved = 0;
        for( int x = 0; x < 4; x++ )
        {
          std::vector<double> evolved( card );
          if( x > 0 ) called = called && values.evolve( constants.data(), extra[x], evolved.data() );
          for( int i = 0; i < ModelValues::nrunning(); i++ ) called = called && umami_set_parameter( h, harness_running[i], evolved[i], 0. ) == UMAMI_SUCCESS;
          std::fill( gx.begin(), gx.end(), 0. );
          const Result fixed = run( m );
          for( std::size_t e = 0; e < m; e++ )
          {
            double size = 0, d = 0, shift = 0;
            for( int j = 0; j < 3; j++ )
            {
              const std::size_t at = NSQSO * j * n + e; // the first squared order
              size += std::abs( fixed.loop[at] );
              d = std::max( d, std::abs( together.loop[at] - fixed.loop[at] ) );
              shift = std::max( shift, std::abs( batch.loop[at] - fixed.loop[at] ) );
            }
            if( which[e] == x && size > 0 ) worst = std::max( worst, d / size );
            if( x > 0 && size > 0 ) moved = std::max( moved, shift / size );
          }
        }
        for( int i = 0; i < ModelValues::nrunning(); i++ ) called = called && umami_set_parameter( h, harness_running[i], card[i], 0. ) == UMAMI_SUCCESS;
        const bool other = c == 0 || !( of_constants[0] == of_constants[1] );
        const bool running_ok = called && together == apart && worst <= 1e-12 && moved > 1e-6 && other;
        std::printf( "%%s umami running, constants %%d: %%zu events at four extra scales: one call %%s a call per event; within %%.3e of the answers "
                     "with the evolved parameters as the card's (bound 1e-12), which change the answers by up to %%.3e%%s\n",
                     running_ok ? "PASSED" : "FAILED", c + 1, m, together == apart ? "gives the bits of" : "DIFFERS from", worst, moved,
                     c == 0 ? "" : other ? "; not the answers of the first constants" : "; THE ANSWERS OF THE FIRST CONSTANTS" );
        umami_ok = umami_ok && running_ok;
      }
    }
    umami_free( h );
  }
  if( dump ) std::fclose( dump );
  return codes_ok && ans_ok && rescue_ok && page_ok && umami_ok ? 0 : 1;
}
"""

# MadLoop's parameters of the step 4 check: no check phase (HelicityFilterLevel 0, no loop
# filter), the point as given (ImprovePSPoint -1, unless --set says otherwise), no rotations, the
# stability test of every point (CTModeRun -1), no COLLIER cache
SETTINGS = {'HelicityFilterLevel': '0', 'UseLoopFilter': '.FALSE.', 'ImprovePSPoint': '-1', 'NRotations_DP': '0',
            'NRotations_QP': '0', 'CTModeRun': '-1', 'COLLIERGlobalCache': '0'}


def set_params(pdir, settings):
    """Set the keys of the MadLoopParams.dat that the P directory reads; return its path and
    its previous text"""
    path = os.path.realpath(pjoin(pdir, 'MadLoop5_resources', 'MadLoopParams.dat'))
    with open(path) as stream:
        original = stream.read()
    lines = original.split('\n')
    for key, value in settings.items():
        places = [i for i, line in enumerate(lines) if line.split()[:1] == ['#' + key]]
        if len(places) > 1:
            raise RuntimeError('%s: #%s %d times' % (path, key, len(places)))
        if not places:
            lines += ['#' + key, value]
            continue
        j = places[0] + 1
        while not lines[j].strip():
            j += 1
        lines[j] = value
    with open(path, 'w') as stream:
        stream.write('\n'.join(lines))
    return path, original


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    parser.add_argument('directory')
    parser.add_argument('output', help='the MadLoop standalone output, with its ME.pkl')
    parser.add_argument('pname', help='the P directory')
    parser.add_argument('madmatrix_output', help='a MadMatrix output of the same model (its C++ sources)')
    parser.add_argument('--mg-root', default=os.path.dirname(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__)))))
    parser.add_argument('--model', help='the UFO model, when the pickle needs its directory on the path')
    parser.add_argument('--points', type=int, default=100)
    parser.add_argument('--energy', type=float, default=1000.,
                        help='partonic centre-of-mass energy (a decay takes the mass)')
    parser.add_argument('--energy-spread', type=float, default=0., metavar='X',
                        help='each point has its own energy, up to (1+X) times --energy, and a scale in proportion: '
                             'with one energy the events share loop integrals, which NinjaRS\'s bridge caches')
    parser.add_argument('--backend', choices=('cpu', 'simd'), default='cpu')
    parser.add_argument('--threshold', default='1.0d-3', help='MLStabThres (MadLoop\'s default 1.0d-3)')
    parser.add_argument('--libraries', default='6', help='MLReductionLib')
    parser.add_argument('--hel', choices=('sum', 'random', 'mixed', 'paged', 'filtered'), default='sum',
                        help='the sum over helicities (HEL = -1), one random configuration per point, '
                             'mixed: the sum while MadLoop sets its filters up, then random, paged: '
                             'as mixed with one random configuration per page of the C++ (SIMD lanes), or '
                             'filtered: as paged, drawn among the configurations MadLoop\'s filter keeps on '
                             'their own, as MadFKS draws them (MadFKS weights them by their Born)')
    parser.add_argument('--filters', choices=('fresh', 'keep'), default='fresh',
                        help='fresh: both start without filter files (MadLoop\'s are deleted first); keep: '
                             'the C++ starts from a copy of MadLoop\'s files. Either way the files are '
                             'compared byte for byte at the end')
    parser.add_argument('--set', action='append', default=[], metavar='KEY=VALUE',
                        help='another key of MadLoopParams.dat, for both (repeatable)')
    parser.add_argument('--cpp-collier-cache', default='-',
                        help='COLLIERGlobalCache of the C++ only (MadLoop keeps 0)')
    parser.add_argument('--perturb', choices=('-', 'float', 'tilt'), default='-',
                        help='round the momenta to float, or rotate them about the y axis (tilt), '
                             'for ImprovePSPoint >= 0')
    parser.add_argument('--show-points', default='-',
                        help='points whose answers the check prints in full, as 3,152')
    parser.add_argument('--dump', default='-',
                        help='a file for a line per point: both codes\' return codes, largest accuracies and NinjaRS '
                             'retries')
    parser.add_argument('--one-by-one', action='store_true',
                        help='the C++ evaluates the events of a page one by one, not together (NinjaRS in batches): the '
                             'fingerprint of the answers must be the same')
    parser.add_argument('--no-rescue', action='store_true',
                        help='without the rescue library: the points that need it fail the check')
    parser.add_argument('--rows', choices=('cycle', 'shuffled'), default='cycle',
                        help='the flavour row of each point: in turn, or each run of nflavors points a new permutation')
    parser.add_argument('--extra-cxxflags', default='')
    parser.add_argument('--skip-generate', action='store_true', help='build and run what is generated')
    parser.add_argument('--build-only', action='store_true', help='generate and build, without running')
    parser.add_argument('--reuse-build', action='store_true',
                        help='run the executable (and rescue library) that an earlier build of this backend left')
    options = parser.parse_args()
    if options.one_by_one:
        os.environ['ML_HARNESS_ONE_BY_ONE'] = '1' # read by the driver
    if options.energy_spread:
        os.environ['ML_HARNESS_ENERGY_SPREAD'] = repr(options.energy_spread) # the same
    sys.path.insert(0, options.mg_root)
    if not options.skip_generate:
        harness.generate(options.directory, options.output, options.pname, options.mg_root,
                         options.madmatrix_output, options.model, virtual_main=VIRTUAL_MAIN)
    exe = pjoin(options.directory, 'virtual_check' if options.backend == 'cpu' else 'virtual_check_' + options.backend)
    if not (options.reuse_build and os.path.isfile(exe)):
        exe = harness.build(options.directory, options.output, options.pname, backend=options.backend,
                            extra=options.extra_cxxflags.split(), virtual=True, rescue=not options.no_rescue)
    if options.build_only:
        sys.exit(0)
    pdir = pjoin(options.output, 'SubProcesses', options.pname)
    # The card is the output's (Cards/MadLoopParams.dat, through each P directory's
    # MadLoop5_resources), and the check reads it twice: MadLoop and the C++ when they start, the
    # rescue library after MadLoop's points. A case on another P directory of the output that
    # restores the card in between gives the rescue the card's own MLReductionLib and MLStabThres,
    # and a case on the same P directory deletes the filter files. A lock on the card keeps one case
    # at a time on an output, from here to its end (the process's exit releases it).
    lock = open(os.path.realpath(pjoin(pdir, 'MadLoop5_resources', 'MadLoopParams.dat')) + '.harness.lock', 'w')
    fcntl.flock(lock, fcntl.LOCK_EX)
    # the filter files: MadLoop's in MadLoop5_resources, the C++'s apart, with the same names
    with open(pjoin(pdir, 'loop_matrix.f')) as stream:
        prefix = re.search(r"PROC_PREFIX\s*=\s*'([^']*)'", stream.read()).group(1)
    ml_filters = os.path.realpath(pjoin(pdir, 'MadLoop5_resources'))
    cpp_filters = os.path.abspath(pjoin(options.directory, 'cpp_filters'))
    filter_name = re.compile(re.escape(prefix) + r'(Hel|Loop)Filter(_[0-9]+)?\.dat$')

    def filter_files(directory):
        return sorted(f for f in os.listdir(directory) if filter_name.match(f))
    # and those of the instance of the UMAMI check, which starts as the C++ does
    umami_filters = os.path.abspath(pjoin(options.directory, 'umami_filters'))
    for directory in (cpp_filters, umami_filters):
        shutil.rmtree(directory, ignore_errors=True)
        os.makedirs(directory)
    for name in filter_files(ml_filters):
        if options.filters == 'fresh':
            os.remove(pjoin(ml_filters, name))
        else:
            shutil.copy(pjoin(ml_filters, name), pjoin(cpp_filters, name))
            shutil.copy(pjoin(ml_filters, name), pjoin(umami_filters, name))
    # not with --energy-spread, whose points keep the couplings of the card's scale while an instance
    # takes those of each event's, nor with a COLLIER cache that is not the card's, which it refuses
    umami = not options.energy_spread and options.cpp_collier_cache == '-'
    if not umami:
        print('note: no UMAMI check with --energy-spread or --cpp-collier-cache')
    settings = dict(SETTINGS, MLStabThres=options.threshold, MLReductionLib=options.libraries)
    settings.update(item.split('=', 1) for item in options.set)
    path, original = set_params(pdir, settings)
    try:
        rescue = [r for r in (exe + '_rescue.dylib', exe + '_rescue.so') if os.path.isfile(r)]
        combined = harness.double_sum_flavour_vertices(options.output, pdir)
        if combined and rescue and not options.no_rescue:
            print('note: MadLoop\'s rescue adds the flavour couplings of %s in double (DOUBLE COMPLEX COUP2): the check '
                  'of the rescue\'s coefficients takes the double-precision bounds (plan change 13)' % ', '.join(combined))
        result = subprocess.run([exe, str(options.points), str(options.energy), options.hel, options.cpp_collier_cache,
                                 options.perturb, rescue[0] if rescue and not options.no_rescue else '-',
                                 'double' if combined else '-', pjoin(cpp_filters, prefix), options.show_points,
                                 os.path.abspath(options.dump) if options.dump != '-' else '-', options.rows,
                                 pjoin(umami_filters, prefix) if umami else '-'],
                                cwd=pdir, capture_output=True, text=True)
    finally:
        with open(path, 'w') as stream:
            stream.write(original)
    print(result.stdout, result.stderr[-20000:])
    if result.returncode == 0 and 'PASSED answers' not in result.stdout:
        # a Fortran STOP (MadLoop's) exits with 0
        print('FAILED: the check stopped before its summary')
        sys.exit(1)
    # the filter files of both, byte for byte, and those of the UMAMI check's instance
    differ_any = False
    for label, cpp_dir in (('', cpp_filters),) + (((' (umami)', umami_filters),) if umami else ()):
        names = sorted(set(filter_files(ml_filters)) | set(filter_files(cpp_dir)))
        differ = []
        for name in names:
            texts = []
            for directory in (ml_filters, cpp_dir):
                path = pjoin(directory, name)
                texts.append(open(path, 'rb').read() if os.path.isfile(path) else None)
            if texts[0] != texts[1]:
                differ.append(name + ('' if None not in texts else ' (MadLoop: %s, C++: %s)' % tuple(
                    'none' if t is None else 'written' for t in texts)))
        print('%s filter files%s: %d compared (%s), %d differ%s' % (
            'FAILED' if differ else 'PASSED', label, len(names), ', '.join(names) or 'none',
            len(differ), (': ' + ', '.join(differ)) if differ else ''))
        differ_any = differ_any or bool(differ)
    sys.exit(result.returncode or (1 if differ_any else 0))

// Copyright (C) 2026 UCLouvain.
// Licensed under the GNU Lesser General Public License (version 3 or later).
//
// The one-loop virtual of a MadLoop process in C++ (dev/notes/nlo_madmatrix_virtual_phase3d.md,
// step 4): what MadLoop's SLOOPMATRIXHEL_THRES_FLAVOR does once the kernel (LoopNumerator, run
// over a page of events by LoopKernelPage.h) has the coefficients of the loop polynomials and the
// counterterms of an event. Virtual::evaluate reduces the loop integrals of the event with the
// libraries of MadLoopParams.dat, tests their stability as MadLoop does (the loop-direction test,
// then the next library), and returns MadLoop's answer, accuracies and return code.
//
// This file and LoopVirtual.cc use double and std::complex<double> only. LoopVirtual.cc is
// compiled on its own with strict floating-point flags (-fno-fast-math -ffp-contract=off): the
// stability test reads NaN and compares accuracies with thresholds, which the kernel's
// -ffast-math would not keep.

#ifndef MADMATRIX_LOOPVIRTUAL_H
#define MADMATRIX_LOOPVIRTUAL_H 1

#include <chrono>
#include <complex>
#include <functional>
#include <map>
#include <string>
#include <utility>
#include <vector>

// The rescue library calls a LoopVirtual.cc of its own (MADMATRIX_LOOP_RESCUE), in a shared library
// that one process loads besides that of the double-precision virtuals: neither can be taken for the
// other, as their names differ.
#ifdef MADMATRIX_LOOP_RESCUE
#define MADMATRIX_LOOP_REDUCTIONS rescue_reductions
#else
#define MADMATRIX_LOOP_REDUCTIONS double_reductions
#endif

namespace madmatrix
{
  namespace loop::inline MADMATRIX_LOOP_REDUCTIONS
  {
    // MadLoop's reduction libraries, by their number in MLReductionLib
    enum Library : int
    {
      CUTTOOLS = 1,
      PJFRY = 2, // retired
      IREGI = 3,
      GOLEM = 4,
      SAMURAI = 5,
      NINJA = 6,
      COLLIER = 7,
      NINJARS = 8,
      TIRUST = 9
    };

    // MadLoopParams.dat, with MadLoop's keys and defaults (MadLoopParamReader.f, DefaultParam)
    struct Params
    {
      std::vector<int> libraries = { NINJA, COLLIER, CUTTOOLS }; // MLReductionLib, in their order of use
      int loop_pole_mode = -1;
      bool tirust_compute_finite = true, use_qp_integrand_for_tirust = true;
      int tirust_global_cache = -1;
      long long tirust_cache_max_bytes = 268435456;
      int iregi_mode = 2;
      bool iregi_recy = true;
      bool collier_compute_ir_poles = true, collier_compute_uv_poles = true;
      bool collier_use_cache_for_poles = false, collier_can_output = false;
      int collier_global_cache = -1, collier_mode = 1;
      double collier_required_accuracy = 1e-8;
      bool collier_use_internal_stability_test = true;
      int ctmode_init = 0, ctmode_run = -1;
      int nrotations_dp = 0, nrotations_qp = 0;
      double mlstabthres = 1e-3, ctstabthres = 1e-2;
      int ctlooplibrary = 3, checkcycle = 3, maxattempts = 10;
      int helicity_filter_level = 2;
      bool use_loop_filter = false, double_check_helicity_filter = true;
      bool loop_init_start_over = false, hel_init_start_over = false, write_out_filters = true;
      double zero_thres = 1e-9, os_thres = 1e-13;
      int improve_ps_point = 2;
      bool use_qp_integrand_for_cuttools = true, use_qp_integrand_for_ninja = true, use_qp_integrand_for_ninjars = true;

      // The parameters of a MadLoopParams.dat. As MadLoop's reader: a key is the first word of a
      // line that starts with #, its value the first word of the next line that is not blank; an
      // unknown key, a value MadLoop refuses or a missing file is an error (std::runtime_error).
      static Params read( const std::string& path );
    };

    // The libraries of this build of LoopVirtual.cc (its MADMATRIX_LOOP_<library> macros), by
    // number, and those it has in quadruple precision (MadLoop's LOOPLIBS_QPAVAILABLE)
    bool libraryAvailable( int library );
    bool libraryQuadAvailable( int library );

    // The process, from the tables of its kernel (describe<Kernel>() in LoopKernelPage.h). The
    // arrays are the kernel's, row-major, 0-based.
    struct Process
    {
      int nexternal = 0, ncomb = 0, nsqso = 0, nsqsoborn = 0, nflavors = 0;
      int ngroups = 0, loopmaxcoefs = 0, maxrank = 0, nwavefuncs = 0, nparameters = 0;
      const int* broken_sym = nullptr;         // [nflavors]
      int iden = 1, helavgfactor = 1;          // IDEN, HELAVGFACTOR
      const bool* chosen_sqso = nullptr;       // [nsqso]: CHOSEN_SO_CONFIGS
      int filter_flavor = 0;                   // FILTER_FLAV_IDX: the only row the filters describe (1-based), 0 when
                                               // they are off, -1 for a filter per row
      int nfilterslots = 1;                    // NFILTER_SLOTS
      const int* filter_slots = nullptr;       // [nflavors]: FILTER_SLOT, the slot of each row (1-based, 0: none)
      int maxloopline = 1, maxloopmothers = 1, max_spin_connected_to_loop = 0;
      const int* group_denominators = nullptr; // [ngroups]: the loop lines
      const bool* group_heft = nullptr;        // [ngroups]
      const bool* group_sqso = nullptr;        // [ngroups][nsqso]
      // the reduction calls (MadLoop's LOOP_<n>, loop_helas_objects.loop_group_reductions): one per
      // group, or one per set of rows whose loops attach different wavefunctions
      int nreductions = 0;
      const int* reduction_group = nullptr;    // [nreductions]: its loop group (0-based)
      const int* reduction_rank = nullptr;     // [nreductions]: the rank of its amplitude
      const int* reduction_pairing = nullptr;  // [nreductions][maxloopline]
      const int* reduction_mothers = nullptr;  // [nreductions][maxloopmothers]
      const int* reduction_masses = nullptr;   // [nreductions][maxloopline][2]: indices of parameters
      int ( *group_reduction )( int group, int row ) = nullptr; // the reduction of the group for the row, -1: none
      const int* coefficient_powers = nullptr; // [loopmaxcoefs][4]: the powers of q0..q3 of each coefficient
      int ncollierslots = 1;                   // COLLIER's cache sets: one per row when the rows make different calls
      int ninitial = 2;                        // NINITIAL
      const int* external_masses = nullptr;    // [nexternal]: the mass of each leg, an index of parameters (-1: zero)
      const bool* external_offshell = nullptr; // [nexternal]: the leg keeps the invariant mass of its momentum ('*')
    };

    // One event of Virtual::evaluate: what the kernel computed for it, summed over the helicities
    // of the call with their multipliers (LoopKernelPage::lane), and what MadLoop takes besides
    struct Event
    {
      int row = 0;                                        // the flavour row, MadLoop's FLAV_IDX - 1
      int hel = -1;                                       // USERHEL: -1 for the sum over helicities, else the configuration (1-based)
      double mu_r = 0;                                    // the renormalisation scale MU_R
      double prec_asked = -1;                             // PREC_ASKED: the threshold of this event when positive
      const double* born = nullptr;                       // [nsqsoborn + 1]: ANS(0, 0..NSQSO_BORN), the Born of the row
      const double* parameters = nullptr;                 // [nparameters]: the values of the kernel's parameter_names
      const std::complex<double>* coefficients = nullptr; // [ngroups][nsqso][loopmaxcoefs]: LOOPCOEFS
      const double* counterterms = nullptr;               // [3][nsqso + 1]: ANS(1:3, 0:NSQUAREDSO) of the counterterms
      const double* momenta = nullptr;                    // [nwavefuncs][4]: W(n)%P of the Born wavefunctions
      const double* p = nullptr;                          // [nexternal][4]: the momenta of the kernel, MadLoop's P
                                                          // (improved when ImprovePSPoint >= 0)
      const double* p_user = nullptr;                     // [nexternal][4]: the momenta as the caller gave them, P_USER
      const double* dd_coefficients = nullptr;            // the rescue's (Virtual::rescue): MP_COMPUTE_LOOP_COEFS's
                                                          // LOOPCOEFS, [ngroups][nsqso][loopmaxcoefs][4], each the
                                                          // real and imaginary parts as pairs of doubles (hi, lo)
      const double* dd_momenta = nullptr;                 // the rescue's, with its integrand in quadruple precision:
                                                          // [nwavefuncs][4][2] the momenta of its wavefunctions as
                                                          // pairs of doubles (hi, lo), MP_W(n)%P, from which Ninja,
                                                          // NinjaRS and TIRust take the loop momenta in real*16
      const char* goodamp = nullptr;                      // the rescue's: the loop filter of the call (Answer::goodamp)
    };

    // MadLoop's answer for one event
    struct Answer
    {
      int ncolumns = 0;         // max(nsqso, nsqsoborn) + 1, MadLoop's ANS_DIMENSION + 1
      std::vector<double> ans;  // [4][ncolumns]: ANS(k, s), k = 0 the Born (its squared orders), 1 to 3
                                // the finite part and the single and double poles (the loop's), s = 0
                                // the sum over the chosen squared orders
      std::vector<double> prec; // [nsqso + 1]: PREC_FOUND
      int ret_code = 0;         // 100 H + 10 T + U
      // When Virtual::evaluate returns false, what the rescue takes besides the event: the two
      // evaluations of the last double-precision library, [2][3][nsqso + 1] (MadLoop's DP_RES), for
      // its message on a point it cannot make stable; the multipliers of the helicity configurations
      // of the call, mult[ncomb] (HEL_MULT); and its loop filter, goodamp[ngroups][nsqso] (GOODAMP:
      // the groups and squared orders the reductions skip, null for none), which MadLoop's
      // quadruple-precision evaluation keeps
      std::vector<double> evaluations;
      std::vector<int> mult;
      const char* goodamp = nullptr;
      double at( int k, int s ) const { return ans[k * ncolumns + s]; }
    };

    // The seconds from its construction to its destruction, added to *seconds (no clock is read when
    // it is null): the timers of LoopUmami.h (umami:loop_timers)
    class Stopwatch
    {
    public:
      explicit Stopwatch( double* seconds )
        : m_seconds( seconds )
      {
        if( m_seconds ) m_start = std::chrono::steady_clock::now();
      }
      ~Stopwatch()
      {
        if( m_seconds ) *m_seconds += std::chrono::duration<double>( std::chrono::steady_clock::now() - m_start ).count();
      }
      Stopwatch( const Stopwatch& ) = delete;
      Stopwatch& operator=( const Stopwatch& ) = delete;

    private:
      double* m_seconds;
      std::chrono::steady_clock::time_point m_start;
    };

    class Virtual
    {
    public:
      // The process and parameters of a run: what this build cannot do as MadLoop does is refused
      // here (std::runtime_error), so that every event takes MadLoop's path. rescue: the Virtual of
      // the rescue library (LoopRescue.h), whose libraries are those of MLReductionLib that have a
      // quadruple-precision mode (INDEX_QP_TOOLS), in their order. filters: where MadLoop's helicity
      // and loop filter files are, the start of their path (MadLoop's MLPATH and PROC_PREFIX, as
      // "MadLoop5_resources/ML5_0_"): <filters>HelFilter.dat and <filters>LoopFilter.dat, or
      // <filters>HelFilter_<row>.dat and <filters>LoopFilter_<row>.dat with a filter per row
      Virtual( const Process& process, const Params& params, bool rescue = false, const std::string& filters = "" );

      // The constructor refuses a COLLIER that is not in the library (or program) of this file:
      // the library keeps COLLIER's state, its initialisation and caches, for every Virtual it has,
      // so it must have its own COLLIER, linked statically with hidden symbols. shareCollier, before
      // the first Virtual, lifts the check for a program that keeps the use of one COLLIER apart
      // itself: the validation harness, which calls MadLoop's Fortran and this file in turn.
      static void shareCollier();

      // One call of MadLoop's SLOOPMATRIXHEL_THRES_FLAVOR with ALWAYS_TEST_STABILITY (BinothLHA's
      // FORCE_STABILITY_CHECK) for each event. A call reads and sets the state of MadLoop's filters
      // and of its last return code (COMMON ACC), so the events go to Virtual in MadLoop's order, by
      // one of two paths:
      // - when plan gives the multipliers of every event of a page (the filters of their rows are
      //   set up, the usual case), the kernel runs the page once with them, then evaluate takes each
      //   event in turn, the rescue runs on those it flags, and remember takes the answer of the
      //   page's last event;
      // - otherwise each event goes through call, which runs the kernel and the rescue itself as
      //   often as MadLoop's call needs them: once per helicity configuration while the filters are
      //   set up or checked, then for the rerun of a call without an accuracy.
      // The kernel run of one event: the multipliers mult[ncomb] of the helicity configurations
      // (MadLoop's HEL_MULT, 0 for one not computed) in; the event's coefficients, counterterms and
      // momenta (Event) out, the kernel's sum over the configurations with these multipliers
      typedef std::function<void( const int* mult, Event& event )> KernelRun;
      // The rescue of one event as LoopRescue.h runs it (Virtual::rescue in the rescue library):
      // the event, Answer::evaluations, and the answer with its ans and prec sized, filled
      typedef std::function<void( const Event& event, const double* evaluations, Answer& out )> RescueRun;
      // NinjaRS's compensated retry in one call, as MadLoop's NRS_RETRY_STATS and NRS_RETRY_ACC give
      // it to its callers: the retries, those that passed, failed and were skipped (an evaluation
      // not finite), and the largest accuracy before and after the retry (-1 for none)
      struct NinjaRSRetry
      {
        int count, pass, fail, hard_skip;
        double native_acc, comp_acc;
      };
      // The multipliers mult[ncomb] of the next call of row (0-based) with helicity hel (USERHEL),
      // when that call is one evaluation with them whatever the calls before it in the page
      // compute: true then. False for a call that goes through call: the filters of its row not
      // set up yet or being checked, a helicity they drop, a row the process lacks.
      bool plan( int row, int hel, int* mult ) const;
      // The call of an event that plan gave multipliers for, the kernel having computed it with
      // them: true when out holds the answer, false when the event needs the quadruple-precision
      // rescue (out.evaluations then holds what the rescue takes besides the event)
      bool evaluate( const Event& event, Answer& out );
      // evaluate for the nevents events of a page, in turn: done[l] what it returns for event l, and
      // retries[l] its ninjarsRetry (when not null). The answers are the same to the bit; where
      // NinjaRS is the first library of a loop, the reductions of the whole page reach it in
      // batches, which it evaluates faster than one by one
      void evaluate( const Event* events, int nevents, Answer* out, bool* done, NinjaRSRetry* retries = nullptr );
      // The return code and accuracies that a call leaves to the next (MadLoop's COMMON ACC, which a
      // call for a helicity the filter drops or a row the process lacks returns): those of out,
      // the answer of the last call of a page that went through evaluate, once rescued if it was
      void remember( const Answer& out );
      // The whole call of one event: kernel sets event.coefficients, counterterms and momenta
      void call( Event& event, const KernelRun& kernel, const RescueRun& rescue, Answer& out );
      // The rescue of one event (the rescue library's Virtual): MadLoop's stability test from its
      // switch to quadruple precision (CTMODE=4), on event.dd_coefficients, with the counterterms
      // event.counterterms that MP_COMPUTE_LOOP_COEFS computed (rounded to double, its ANSDP) and the
      // rest of the event as the double-precision pass had it. evaluations: Answer::evaluations of
      // the double-precision evaluate. out: the answer, with T = 2 and H = 3, or 4 when no library
      // makes the point stable
      void rescue( const Event& event, const double* evaluations, Answer& out );
      // SET_MP_PS for the rescue: the momenta p_user[nexternal][4] improved in double-double whatever
      // ImprovePSPoint (MadLoop's MP_IMPROVE_PS_POINT_PRECISION takes -1 as 2), with the masses of
      // parameters [nparameters][2] (pairs of doubles), into p[nexternal][4][2]: p_user itself when
      // the point could not be improved, then false
      bool improveQuad( const double* p_user, const double* parameters, double* p );
      // IMPROVE_PS_POINT_PRECISION when ImprovePSPoint >= 0 (LoopVirtual.cc): the momenta
      // p[nexternal][4] of one event put on shell and made to conserve momentum in double-double,
      // then rounded to double. MadLoop applies it to the momenta of a call before any amplitude,
      // so the caller applies it before the kernel; parameters holds the values of the kernel's
      // parameter_names. False, with p unchanged, when ImprovePSPoint is -1 or when the point
      // could not be improved: it is then evaluated as it is, as MadLoop does
      bool improve( double ( *p )[4], const double* parameters );
      // The rescue's COMPUTE_INTEGRAND_IN_QP: UseQPIntegrandFor<library> of its first library, for
      // every library of the rescue (MP_COMPUTE_LOOP_COEFS runs once per call). When false, MadLoop
      // promotes the double-precision coefficients and counterterms, which the rescue then takes
      bool quadIntegrand() const;
      const Params& params() const { return m_params; }
      // The seconds spent in the calls of the reduction libraries, with their scalar integrals, are
      // added to *seconds from now on (null: not measured)
      void timeLibraries( double* seconds ) { m_library_time = seconds; }
      // NinjaRSRetry of the last call that evaluate or call made
      NinjaRSRetry ninjarsRetry() const
      {
        return { m_nrs_retry_count, m_nrs_retry_pass, m_nrs_retry_fail, m_nrs_retry_hard_skip, m_nrs_native_acc, m_nrs_comp_acc };
      }

    private:
      // the reduction of group g's integral for squared order s with library position lib
      // (MLReductionLib(I_LIB)), CTMode ctmode, into res[3]; sets fpe on a floating-point exception
      void reduce( const Event& event, int g, int s, int lib, int ctmode, double res[3], bool& fpe );
      // ---- MadLoop's helicity and loop filters (LoopVirtual.cc) ----
      // The filters of one slot (a row, with a filter per row; else the process) and the state of
      // their set-up
      struct Slot
      {
        long long ntry = 0;                               // NTRY
        int nattempts = 0;                                // NATTEMPTS
        bool found_hel = true, found_loop = true;         // FOUNDHELFILTER, FOUNDLOOPFILTER
        bool checkphase = true;                           // CHECKPHASE
        bool double_checked = false, done_double_check = false; // HELDOUBLECHECKED, DONEHELDOUBLECHECK
        std::vector<int> goodhel;                         // [ncomb]: GOODHEL
        std::vector<char> goodamp, loopfilterbuff;        // [ngroups][nsqso]: GOODAMP, LOOPFILTERBUFF
      };
      enum Kind
      {
        NORMAL, // the evaluation, with the filters or (BYPASS_FILTERS) without
        CHECK,  // the set-up of the filters (CHECKPHASE) or the double check of the helicity filter
        ZERO    // the helicity asked for is one the helicity filter drops
      };
      // MadLoop's call up to its choice of HELPICKED and CTMODE, for row (in the process): the slot
      // of the row, its filter files read when NTRY is 0, NTRY, CHECKPHASE, the files written when
      // the set-up ends. bypass: the call bypasses the filters (BYPASS_FILTERS: the rerun of
      // ALWAYS_TEST_STABILITY, or the card's), which then leaves them as they are
      Kind begin( int row, int hel, bool bypass );
      Slot& slot( int row );
      std::string filterFile( int row, const char* name ) const;
      void readFilters( Slot& s, int row );
      // whether the next call of the slot that does not bypass the filters, and every one after it,
      // evaluates with them (NORMAL or ZERO)
      bool settled( const Slot& s ) const;
      // the multipliers of an evaluation of row with helicity hel: with the filters of s, or none
      void multipliers( const Slot* s, int hel, int* mult ) const;
      // the evaluation of a NORMAL call (MadLoop's stability test from CTMODE 1, then the next
      // library), goodamp the groups it reduces (null: all): false when it needs the rescue. It
      // sets the answer and MadLoop's return code and accuracies (m_H, m_T, m_U, m_acc)
      bool evaluateCall( const Event& event, Answer& out, const char* goodamp );
      // a helicity configuration of a CHECK call (h, 1-based): its reductions with CTModeInit, then
      // the set-up or double check of the filters of slot s; ref: MadLoop's REF
      void checkHelicity( Slot& s, int row, const Event& event, int h, double ref );
      // one call of SLOOPMATRIXHEL_FLAVOR, for call
      void callOnce( Event& event, const KernelRun& kernel, const RescueRun& rescue, Answer& out, bool bypass );
      // the answer's size, its Born, and zero for the rest
      void startAnswer( const Event& event, Answer& out ) const;
      // NinjaRS's retry state, which SLOOPMATRIX_FLAVOR resets at the start of every call: a zero
      // helicity then returns the answer of the call before, but no retry
      void resetNinjaRSRetry();
      // the return code and accuracies of m_H, m_T, m_U and m_acc into out
      void returnCode( Answer& out ) const;
      std::vector<Slot> m_slots;
      std::string m_filters;                // where the filter files are: MLPATH and PROC_PREFIX
      bool m_filters_on = false;            // a call can be CHECK: the helicity or the loop filter is on
      bool m_bypass_filters = false;        // the card's BYPASS_FILTERS: COLLIER with the legacy pole choice
      std::vector<double> m_helsaved;       // [ncomb][3]: HELSAVED
      bool m_checking = false;              // in a CHECK call: COLLIER without its global cache
      std::vector<double> m_acc;            // MadLoop's COMMON ACC: ACCURACY(0:NSQUAREDSO), H, T and U
      int m_H = 1, m_T = 1, m_U = 0;
      // the position of the library that makes reduction call k, from position lib (CHOOSE_LOOPLIB)
      int chooseLibrary( int lib, int k ) const;
      // UseQPIntegrandFor<library>
      bool quadIntegrand( int library ) const;
      // the answer of one pass of the reductions with library position lib, CTMode ctmode, into
      // ans[3][nsqso + 1]: the counterterms, the loop integrals of the groups and squared orders
      // goodamp[ngroups][nsqso] keeps (all when null) and, when normalise, the normalisation
      void pass( const Event& event, int lib, int ctmode, double* ans, bool& fpe, const char* goodamp = nullptr, bool normalise = true );
      Process m_process;
      Params m_params;
      bool m_quad = false;                       // QP_TOOLS_AVAILABLE
      bool m_rescue = false;                     // the rescue library's Virtual
      int m_neps = 0;                            // the messages on unstable points (##W03): MadLoop's NEPS
      bool m_check_fpe = false;                  // a floating-point exception in the check phase's point
      std::string m_check_remove;                // the filter file its double check failed, deleted after the point
      // MadLoop's ##W03 message on an unstable point that stays in double precision: the nevals
      // evaluations res[j][k * (nsqso + 1) + s]
      void unstableDoubleMessage( const Event& ev, const std::vector<std::vector<double>>& res, int nevals, bool fpe );
      std::vector<double> m_pl;                  // scratch: the loop momenta of a group
      std::vector<std::complex<double>> m_coefs; // scratch: the coefficients of one integral
      std::vector<std::vector<double>> m_res;    // the evaluations of the stability test
      std::vector<double> m_lr;                  // scratch: LOOPRES(1:3, squared order, group)
      int m_improve_warned = 0;                  // the improvement's messages: its WARNED
      bool m_improve_told = false;               // and TOLD_SUPPRESS

      // CLEAR_CACHES at the start of a point: Ninja's integrals, the tensor integrals of the event
      // (CLEAR_TIR_CACHE), TIRust's and COLLIER's
      void clearCaches();
      // TIRLOOP's tensor integrals of group g for CTMode ctmode (1 or 2) at this event, from
      // library (COLLIER or TIRust), [3][loopmaxcoefs] in the coefficients' order (the finite
      // part, the single and the double pole), from the loop momenta pl and squared masses m2l;
      // null when the reduction fails (fpe is then set). Each group's are computed once per event
      // and CTMode, and again when the library changes (TIRLOOP's TIRCaching and LAST_LIB_USED).
      const std::complex<double>* tirIntegrals( const Event& event, int g, int ctmode, int library, const double ( *pl )[4],
                                                const std::complex<double>* m2l, bool& fpe );
      // COLLIER's (MADMATRIX_LOOP_COLLIER, LoopVirtual.cc)
      const std::complex<double>* collierIntegrals( const Event& event, int g, int ctmode, const double ( *pl )[4],
                                                    const std::complex<double>* m2l, bool& fpe );
      // TIRust's (MADMATRIX_LOOP_TIRUST): TIRUSTLOOP
      const std::complex<double>* tirustIntegrals( const Event& event, int g, int ctmode, const double ( *pl )[4],
                                                   const std::complex<double>* m2l, bool& fpe );
      // INITIALIZE_TIRUST and TIRUST_SET_CACHE_BUDGET before a TIRust reduction: false when TIRust
      // refuses them, or (TIRUST_SUPPORTS) the integral of n lines and rank rank
      bool tirustReady( int n, int rank );
      // the start of the COLLIER event of a call (InitEvent_cll), before its first tensor integral;
      // the global cache off for the rest of the call (SET_COLLIER_GLOBAL_CACHE(.FALSE.) when a
      // later library redoes the point); and the end of the event (CLEAR_COLLIER_CACHE)
      void collierEvent( const Event& event );
      void collierCacheOff();
      void collierBrokenEvent(); // a loop of the event skipped COLLIER: its cache off, set up again if used
      void collierEnd();
      bool m_collier = false;                    // COLLIER is in MLReductionLib
      bool m_collier_uv = true, m_collier_ir = true; // the poles COLLIER computes (ML_LOOP_POLE_FLAGS)
      std::vector<std::complex<double>> m_tir;   // [ngroups][2][3][loopmaxcoefs]: the integrals of the event
      std::vector<double> m_tir_err;             // [ngroups][maxrank + 1]: COLLIER's error per rank (TNerr)
      std::vector<signed char> m_tir_state;      // [ngroups][2]: 0 to compute, 1 done, -1 flagged
      int m_tir_library = -1;                    // the library of m_tir (TIRLOOP's LAST_LIB_USED)
      // TIRust (MADMATRIX_LOOP_TIRUST)
      bool m_tirust = false;                     // TIRust is in MLReductionLib
      int m_tirust_generation = -2;              // the context generation of this process's plans (INITIALIZE_TIRUST)
      std::vector<int> m_tirust_plans;           // [n][2]: the (lines, rank) of the groups it reduces
      std::vector<int> m_tirust_map;             // [loopmaxcoefs]: TIRUST_MAP, 1-based
      std::vector<std::complex<double>> m_tirust_raw; // scratch: its tensor [4][ncoef]
      // NinjaRS's compensated retry (NRS_RETRY_FLAGS, NRS_RETRY_STATS and NRS_RETRY_ACC, reset by
      // every call): the retry under way, done; the retries, those that passed, failed and the
      // unstable evaluations that could not be retried; the accuracies before and after
      bool m_nrs_retry_mode = false, m_nrs_retry_used = false;
      int m_nrs_retry_count = 0, m_nrs_retry_pass = 0, m_nrs_retry_fail = 0, m_nrs_retry_hard_skip = 0;
      double m_nrs_native_acc = -1., m_nrs_comp_acc = -1.;
      // NinjaRS's plain double-precision reductions of the page that evaluate takes, computed in
      // batches before its events: [event][CTMode 1, 2][ngroups][nsqso]. collectBatches makes them,
      // reduce queues them (queueBatch) and then reads them
      struct Batch // the queued integrals of one number of lines and rank, in one CTMode, one after the other
      {
        std::vector<std::complex<double>> coefs, m2;
        std::vector<double> s, p, mur2;
        std::vector<std::size_t> where; // the place of each in m_batched
      };
      struct Batched
      {
        std::complex<double> res[3];
        int status = -1; // NinjaRS's, -1 for a reduction not computed
      };
      static constexpr int batchLanes = 32; // the integrals of a full batch
      void collectBatches( const Event* events, int nevents );
      void queueBatch( int n, int rank, int ctmode, std::size_t where, const std::complex<double>* m2, const double* s, const double* p,
                       double mur2 );
      void runBatch( int n, int rank, int ctmode, Batch& batch );
      std::map<std::pair<int, int>, Batch> m_batches;
      std::vector<Batched> m_batched;
      double* m_library_time = nullptr; // timeLibraries
      int m_batch_event = -1;                    // the event of the page under way, -1 for none
      bool m_collecting = false;                 // reduce queues, and computes nothing
      std::vector<double> m_invariants;          // the invariants of the pass under way (shareInvariants)
      std::vector<std::complex<double>> m_tn;    // scratch: COLLIER's tensors
      int m_collier_base = 0;                    // this process's first cache, less 1
      int m_collier_open = -1;                   // the event of the call: -1 none, 0 open without a cache, 1 with its cache
      bool m_collier_cache_live = false;         // the call may still use the global cache (until collierCacheOff)
      long m_collier_generation = -1;            // the cache system's, for m_ncalls
      std::vector<int> m_ncalls_first, m_ncalls; // per cache: the calls of its first event (-1: none yet), of its last
    };
  }
}

#endif // MADMATRIX_LOOPVIRTUAL_H

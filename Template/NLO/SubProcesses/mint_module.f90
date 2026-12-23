!cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
! MINT Integrator Package
!cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
! Original version by Paolo Nason (for POWHEG (BOX))
! Modified by Rikkert Frederix (for MadGraph7)
!cccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccccc
!      subroutine mint(fun,ndim,ncalls0,itmax,imode,
! ndim=number of dimensions
! ncalls0=# of calls per iteration
! itmax =# of iterations
! fun(xx,www,ifirst): returns the function to be integrated multiplied by www;
!                     xx(1:ndim) are the variables of integration
!                     ifirst=0: normal behaviour
! imode: integer flag
!
! imode=-1:
! same as imode=0 as far as this routine is concerned, except for the
! fact that a grid is read at the beginning (rather than initialized).
! The return value of imode will be zero.
!
! imode=0:
! When called with imode=0 the routine integrates the absolute value of
! the function and sets up a grid xgrid(0:50,ndim) such that in each
! ndim-1 dimensional slice (i.e. xgrid(m-1,n)<xx(n)<xgrid(m,n)) the
! contribution of the integral is the same the array xgrid is setup at
! this stage; ans and err are the integral and its error
!
! imode=1 (in fact #0)
! When called with imode=1, the routine performs the integral of the
! function fun using the grid xgrid. If some number in the array ifold,
! (say, ifold(n)) is different from 1, it must be a divisor of 50, and
! the 50 intervals xgrid(0:50,n) are grouped into ifold(n) groups, each
! group containing 50/ifold(n) nearby intervals. For example, if
! ifold(1)=5, the 50 intervals for the first dimension are divided in 5
! groups of 10. The integral is then performed by folding on top of each
! other these 5 groups. Suppose, for example, that we choose a random
! point in xx(1) = xgrid(2,1)+x*(xgrid(3,1)-xgrid(2,1)), in the group of
! the first 5 interval.  we sum the contribution of this point to the
! contributions of points
! xgrid(2+m*10,1)+x*(xgrid(3+m*10,1)-xgrid(2+m*10,1)), with m=1,...,4.
! In the sequence of calls to the function fun, the call for the first
! point is performed with ifirst=0, and that for all subsequent points
! with ifirst=1, so that the function can avoid to compute quantities
! that only depend upon dimensions that have ifold=1, and do not change
! in each group of folded call. The values returned by fun in a sequence
! of folded calls with ifirst=0 and ifirst=1 are not used. The function
! itself must accumulate the values, and must return them when called
! with ifirst=2.
! 
! Added the possibility to keep track of more than one integral:
!
! nintegrals=1 : the function that is used to update the grids. This is
! the ABS cross section. If imode.eq.1, this does not contain the
! virtual corrections because for them a separate maximum is kept using (5).
! nintegrals=2 : the actual cross section. This includes virtual corrections.
! nintegrals=3 : the cross section from the M_Virt/M_Born ratio alone:
! this defines the average virtual that is added to each phase-space
! point
! nintegrals=4 : the cross section of the actual virtual minus the
! average virtual. This is used to determine the fraction of phase-space
! points for which we include the virtual.
! nintegrals=5 : abs of 3
! nintegrals=6 : born
! nintegrals>6 : virtual and born order by order
!

module mint_module
  ! Keep IEEE imports local to the procedures using them. Module-level
  ! imports make gfortran save/restore FPU state in unrelated module users.
  use FKSParams ! contains use_poly_virtual
  use virt_surrogate, only: vs_begin_point,vs_vcomp,vs_ratio_set,vs_ratio, &
       vs_reset,vs_solve,vs_write_grids,vs_read_grids,surrogate_point,capture_surrogate_point,restore_surrogate_point
  use iso_fortran_env, only: int64
  implicit none
  integer, parameter, private :: nintervals=32    ! max number of intervals in the integration grids
  integer, parameter, public  :: ndimmax=60       ! max number of dimensions of the integral
  integer, parameter, public  :: n_ave_virt=16    ! max number of grids to set up to approx virtual
  integer, parameter, public  :: nintegrals=38    ! number of integrals to keep track of
  integer, parameter, private :: nintervals_virt=8! max number of intervals in the grids for the approx virtual
  integer, parameter, private :: min_inter=4      ! minimal number of intervals
  integer, parameter, private :: min_it0=4        ! minimal number of iterations in the mint step 0 phase
  integer, parameter, private :: min_it1=5        ! minimal number of iterations in the mint step 1 phase
  ! The ordinary MINT bound remains 8^3. In local mode the same storage
  ! holds X and the two Poisson lists. Reserve a full list budget even
  ! for the largest nested X. See reserve_sites in deltar_local.f.
  integer, parameter, public :: max_mint_folds=512
  integer, parameter, public :: max_fold=max_mint_folds+256
  integer, parameter, private :: max_points=100000! maximum number of points to trow per iteration if not enough non-zero points can be found.
  integer, parameter, public  :: maxchannels=20 ! set as least as large as in amcatnlo_run_interface
  integer, parameter, public :: born_spread_nxi=40,born_spread_ny=40
  integer, parameter, private :: born_spread_nbins=born_spread_nxi*born_spread_ny
  integer, parameter, private :: born_spread_train_points=800000
  integer, parameter, private :: born_spread_validation_points=200000
  ! Total exploration share, divided equally over all integration channels.
  double precision, parameter, private :: channel_exploration=0.05d0
  ! Note that the number of intervals in the integration grids, 'nintervals', cannot be arbitrarily large.
  ! It should be equal to
  !     nintervals = min_inter * 2^n,
  ! where 'n' is an integer smaller than or equal to min(min_it0,min_it1).
  !
  ! The number of integrals should be equal to
  !     nintegrals=6+2*n_ave_virt
  !

! public variables 
  integer, public :: ncalls0,ndim,itmax,imode,n_ord_virt,nchans,iconfig,ichan,ifold_energy,ifold_yij,ifold_phi
  integer, dimension(ndimmax), public :: ifold
  integer, public :: native_mc_capacity=1
  integer(int64), private :: issued_draws=0,calibration_draws=0,cohorts_evaluated=0
  integer, private :: peak_cohort=0
  integer, dimension(maxchannels), public :: iconfigs
  double precision, public :: accuracy,min_virt_fraction_mint,wgt_mult
  double precision, dimension(0:n_ave_virt,maxchannels), public :: average_virtual
  double precision, dimension(0:n_ave_virt), public :: virt_wgt_mint,born_wgt_mint,polyfit
  double precision, dimension(maxchannels), public :: virtual_fraction
  double precision, dimension(nintegrals,0:maxchannels), public :: ans,unc
  logical, public :: born_spread_active=.false.,born_spread_ready=.false.
  logical, private :: born_spread_calibrating=.false.
  integer, public :: born_spread_phase=0,born_spread_current_bin=1
  integer, public :: born_spread_bin_fold(max_fold)=1
  integer, public :: born_spread_current_sector=1
  integer, public :: born_spread_sector_fold(max_fold)=1
  integer, private :: born_spread_nexternal=0,born_spread_nincoming=0
  integer, private :: born_spread_nfks=0,born_spread_ndim=0
  integer, private :: born_spread_restart_ncalls=0
  integer, private :: born_spread_training_count=0
  integer, private :: born_spread_validation_count=0
  double precision, public :: born_spread_x=0d0,born_spread_y=0d0
  ! Each sampled Born FKS sector carries its own unit normalization.
  double precision, allocatable, public :: born_spread_factor(:,:,:)
  double precision, private :: born_spread_mean_delta=0d0
  double precision, private :: born_spread_m2_delta=0d0
  double precision, private :: born_spread_base_total=0d0
  double precision, private :: born_spread_spread_total=0d0
  double precision, private :: born_spread_point_base=0d0
  double precision, private :: born_spread_point_spread=0d0
  double precision, allocatable, private :: born_spread_deriv0(:,:)
  ! Flatten (bin,sector) here so one sort groups all sector fits.
  integer, dimension(:), allocatable, private :: born_spread_break_bin
  double precision, dimension(:), allocatable, private :: born_spread_break
  double precision, dimension(:), allocatable, private :: born_spread_jump
  integer, private :: born_spread_nbreak=0,born_spread_capacity=0
  logical :: only_virt,new_point,pass_cuts_check
  integer,allocatable :: mint_schannel_order(:)

! private variables
  character(len=13), parameter, dimension(nintegrals), private :: title=(/ &
                                                   'ABS integral ', & !  1
                                                   'Integral     ', & !  2
                                                   'Virtual      ', & !  3
                                                   'Virtual ratio', & !  4
                                                   'ABS virtual  ', & !  5
                                                   'Born         ', & !  6
                                                   'V  1         ', & !  7
                                                   'B  1         ', & !  8
                                                   'V  2         ', & !  9
                                                   'B  2         ', & ! 10
                                                   'V  3         ', & ! 11
                                                   'B  3         ', & ! 12
                                                   'V  4         ', & ! 13
                                                   'B  4         ', & ! 14
                                                   'V  5         ', & ! 15
                                                   'B  5         ', & ! 16
                                                   'V  6         ', & ! 17
                                                   'B  6         ', & ! 18
                                                   'V  7         ', & ! 19
                                                   'B  7         ', & ! 20
                                                   'V  8         ', & ! 21
                                                   'B  8         ', & ! 22
                                                   'V  9         ', & ! 23
                                                   'B  9         ', & ! 24
                                                   'V 10         ', & ! 25
                                                   'B 10         ', & ! 26
                                                   'V 11         ', & ! 27
                                                   'B 11         ', & ! 28
                                                   'V 12         ', & ! 29
                                                   'B 12         ', & ! 30
                                                   'V 13         ', & ! 31
                                                   'B 13         ', & ! 32
                                                   'V 14         ', & ! 33
                                                   'B 14         ', & ! 34
                                                   'V 15         ', & ! 35
                                                   'B 15         ', & ! 36
                                                   'V 16         ', & ! 37
                                                   'B 16         '/)  ! 38


  integer, private :: nit,nit_included,kpoint_iter,nint_used,nint_used_virt,min_it,ncalls,pass_cuts_point,ng,npg,k
  integer, dimension(ndimmax), private :: icell,ncell
  integer, dimension(nintegrals), private :: non_zero_point,ntotcalls
  integer, dimension(nintervals,ndimmax,maxchannels), private :: nhits
  integer, dimension(maxchannels), private :: nhits_in_grids
  integer, dimension(nintervals_virt,ndimmax,0:n_ave_virt,maxchannels), private :: nvirt,nvirt_acc
  integer, dimension(13), private :: gen_counters
  logical, private :: double_events,reset,even_rn,firsttime
  ! Reset grids need a per-channel pilot even when a spreading fit is ready.
  logical, private :: initial_channel_scan_pending=.false.
  private :: bootstrap_virtual_envelopes
  logical, dimension(maxchannels), private :: regridded
  double precision, dimension(0:nintervals,ndimmax,maxchannels), private :: xgrid,xacc
  double precision, dimension(nintervals,ndimmax,maxchannels), private :: ymax,xmmm
  double precision, dimension(nintegrals,0:maxchannels), private :: vtot,etot,chi2
  ! Keep the legacy harmonic errors used to choose iteration weights apart
  ! from the propagated uncertainty of the weighted estimator itself.
  double precision, dimension(nintegrals), private :: iteration_weight_unc
  ! MINT step 1 of (N)LO+PS runs instead weights the iterations by their
  ! number of phase-space points (see combine_iterations).
  double precision, dimension(nintegrals), private :: iteration_points, &
       included_points,special_loop_points
  double precision, dimension(nintegrals,3), private :: ans3,unc3,npt3
  double precision, dimension(nintegrals), private :: ans_l3,unc_l3,chi2_l3,f
  double precision, dimension(0:maxchannels), private :: ymax_virt,ans_chan
  double precision, dimension(maxchannels), private :: channel_moment,channel_squares,channel_probability
  integer(kind=8), dimension(maxchannels), private :: channel_moment_calls,channel_calls
  double precision, dimension(2), private :: HwU_values
  double precision, dimension(nintervals_virt,ndimmax,0:n_ave_virt,maxchannels), private :: ave_virt,ave_virt_acc,ave_born_acc
  double precision, private :: upper_bound,vol_chan
  integer, private :: audit_unit=-1
  ! Ratio of the integrand to the bound of the last tested point, at least
  ! 1. With keep_overweight each written event leaves it in overweight.dat,
  ! together with its stream (1 virtual, 2 the rest, 3 Born), which has a
  ! bound and a share of the events of its own. collect_events.py divides
  ! by the mean of the stream and changes the event weights.
  logical, public, protected :: keep_overweight=.false.
  double precision, public, protected :: overweight=1d0
  integer, private :: overweight_unit=-1
  integer, private :: copy_audit_unit=-1, first_audit_unit=-1
  double precision, public :: first_norms(21)=0d0
  ! Redistributed hard term of mode 3: sign, kind (first emission, hard),
  ! outer class and part (native, import, native debit, export).
  double precision, public :: hard_norms(2,2,2,4)=0d0
  ! Its settings: version, law, reference survival, start. All zero
  ! without it. Recorded as IDE 22, together with version 12 of IDE 18.
  integer, public :: hard_marker(4)=0
  ! Real points of this job, those with an invalid history and native terms
  ! without a proposal at their point, recorded as IDE 23 (settings-free).
  integer(8), public :: hard_counts(3)=0
  integer, private :: hard_audit_unit=-1
  ! Outer jet partition. An inclusive tagging run uses the original grid.
  ! A restricted sample records version, sample, flavour limit and the
  ! int32 pairs of ptj, outer ptj, algorithm, radius and eta limit.
  integer, public :: outer_marker(13)=0
  ! Conventional FxFx. Schema, external multiplicity and exact ptj bits.
  ! Zero for unmerged, fixed-order and joint FxFx calculations.
  integer, public :: native_fxfx_marker(4)=0
  logical, public :: outer_active=.false.
  double precision, public :: outer_norms(2,5)=0d0
  integer, private :: outer_audit_unit=-1,fx_passive_unit=-1
  double precision, public :: fx_passive(2,3,3)=0d0
  double precision, private :: copy_norms(4)=0d0
  double precision, dimension(ndimmax), private :: rand
  ! Per-lane copies of the random cell state (vector mode): get_random_x
  ! leaves the cells of the last lane in icell/ncell/rand, but each lane
  ! must be added to the grids (and folded) with its own cells.
  integer, allocatable, dimension(:,:), private :: icell_vec,ncell_vec
  double precision, allocatable, dimension(:,:), private :: rand_vec
  double precision, dimension(0:nintervals,ndimmax) :: xgrid_new

  ! Restores the unreduced absolute integrand for envelope training
  ! when a random cancellation is used. The integral itself uses f(1).
  double precision, public :: envelope_padding=0d0

  ! The MINT half of an in-flight point. Grids, sampler statistics, fitted
  ! coefficients and RNG engines belong to the job; none is rolled back.
  type :: mint_draw
     integer(int64) :: id=0
     integer :: channel=0, config=0, fold_number=1, ifl=0
     integer :: cell(ndimmax), base_cell(ndimmax), folds(ndimmax)
     double precision :: offset(ndimmax), coordinates(ndimmax), volume, channel_prob, envelope
     double precision :: padding=0d0, overweight=1d0
     double precision :: integrals(nintegrals)=0d0, virtual_approx(0:n_ave_virt)=0d0
     double precision :: virtual_weight(0:n_ave_virt)=0d0, born_weight(0:n_ave_virt)=0d0
     logical :: first=.true., passed_cuts=.false., complete=.false.
     type(surrogate_point) :: surrogate
     integer, allocatable :: schannel_order(:)
     integer :: spread_bin=1, spread_sector=1
     double precision :: spread_x=0d0, spread_y=0d0
     integer, allocatable :: spread_by_fold(:,:)
  end type

  abstract interface
     subroutine mc_evaluate_cohort(draws)
       import :: mint_draw
       type(mint_draw), intent(inout) :: draws(:)
     end subroutine
  end interface

! Common blocks used elsewhere in the code
  integer                                   npoints
  double precision            cross_section
  common /for_FixedOrder_lhe/ cross_section,npoints
  logical              fixed_order,nlo_ps
  common /c_fnlo_nlops/fixed_order,nlo_ps

! functions and subroutines:
  public :: mint,gen,read_grids_from_file,mint_vec,get_ave_virt
  public :: get_mint_wgt
  ! Fixed-order analyses may register a checkpoint for their text summary.
  ! Other users of the generic integrator need no plotting dependency.
  abstract interface
     subroutine fo_text_step(keep)
       logical, intent(in) :: keep
     end subroutine fo_text_step
  end interface
  procedure(fo_text_step), pointer, private :: fo_text_checkpoint => null()
  public :: set_fo_text_checkpoint
  public :: born_spread_configure,born_spread_set_point
  public :: born_spread_observe_sample,born_spread_get_factor
  public :: born_spread_load_table,born_spread_write_table
  private :: initialise_mint,setup_basic_mint &
       &,update_accumulated_results,prepare_next_iteration &
       &,check_desired_accuracy,update_integration_grids &
       &,combine_final_three_iterations &
       &,print_results_accumulated_three_iterations &
       &,update_virtual_fraction,combine_iterations &
       &,print_results_accumulated,check_fractional_uncertainty &
       &,print_results_current_iteration &
       &,compute_fractional_uncertainty,combine_results_channels &
       &,check_for_special_channels_loop &
       &,combine_results_channels_special_loop,get_amount_of_points &
       &,add_point_to_grids,add_point_to_bounding_envelope &
       &,accumulate_the_point,compute_integrand,get_random_x &
       &,start_iteration,reset_accumulated_grids_for_updating &
       &,check_evenly_random_numbers,finalise_mint,write_results &
       &,write_channel_info,setup_imode_1 &
       &,reset_upper_bounding_envelope,setup_imode_m1,setup_imode_0 &
       &,reset_mint_grids,setup_common,write_grids_to_file &
       &,double_grid,regrid,smooth_xacc,nextlexi ,init_ave_virt&
       &,fill_ave_virt,regrid_ave_virt ,double_ave_virt&
       &,get_channel,update_channel_sampling,set_channel_probabilities,close_run_zero_res,ran3 &
       &,initialize_even_random_numbers,get_ran &
       &,increase_gen_counters_middle,check_upper_bound &
       &,get_random_cell_flat,get_weighted_cell,initialise_mint_gen &
       &,print_gen_counters,deltar_grid_marker,check_deltar_grid_marker &
       &,print_deltar_marker,deltar3_grid_marker,deltar3_marker_problem &
       &,require_valid_deltar3_settings,read_deltar3_grid_marker &
       &,check_deltar3_grid_marker,print_deltar3_marker,deltar_lattice_on
  public :: deltar_lattice_rule
  ! IDE 16 marker: strength, cap and qfactor as two 32-bit words each
  ! (exact, integer-only for the split-grid combiner), then trials,
  ! damping, guard and profile.
  integer, parameter, private :: deltar_marker_len=10
  ! IDE 18 marker of deltar_mode=3 stage-1 grids, integers only (the
  ! split-grid combiner passes them through Python floats, exact below
  ! 2**53): (1) schema version, (2:3) deltar_qcut, (4:5) deltar_ratio,
  ! (6:7) deltar_density as the two 32-bit words of each double,
  ! (8) deltar_running, (9) MCVirtualInS, (10) FKSExplicitSum,
  ! (11) MCExplicitKLSum, (12) MCSFoldCopies, (13:15) physical xi, y and
  ! phi fold counts, (16) deltar_kernel, (17) deltar_sudakov_remnant,
  ! (18) deltar_run_hard, (19) deltar_screen, (20:21) deltar_pt0 as two
  ! words, (22) deltar_project, (23) deltar_dipoles, (24) deltar_pdf,
  ! (25) deltar_ordering, (26:27) deltar_shared as two words,
  ! (28) deltar_ordered, (29:30) deltar_fsr_ptmin as two words,
  ! (31) deltar_isr_cover, (32) deltar_isr_restore, (33) deltar_hf_guard,
  ! (34) deltar_born_scales, (35) deltar_evolution (two input selection bits)
  ! plus 4*deltar_shower_pdf, so that builds without the latter refuse the grid,
  ! (36) deltar_isr_shape, (37) deltar_lattice, (38) deltar_label_average,
  ! (39) deltar_isr_control. Version 11 also allows MCExplicitKLSum=.true.
  ! (word 11, compared like every other word).
  integer, parameter, public :: deltar3_marker_len=39, deltar3_schema_version=11
  ! With hard_law=1 the row has version 12 and IDE 22 and 23 follow, so that a
  ! build without this law refuses the grid.
  integer, parameter, public :: deltar3_schema_hard=12
  ! The mode-3 lattice is identified by the folding tuple and the flag
  ! (IDE 18 words 13:15 and 37). Keep the original 32-point rule. Each
  ! successive column doubles N and reduces to its predecessor modulo
  ! N/2. At the same base shift the even indices reproduce that orbit.
  ! Each coordinate traverses every one of the 32 MINT cells N/32 times.
  integer, parameter, private :: deltar_lattice_cells=32
  integer, parameter, private :: deltar_lattice_folds(3,4)=reshape([4,4,2, 4,4,4, 8,4,4, 8,8,4],[3,4])
  integer, parameter, private :: deltar_lattice_generator(3,4)=reshape([1,7,9, 1,39,9, 1,39,9, 1,167,137],[3,4])
contains
  subroutine set_fo_text_checkpoint(step)
    procedure(fo_text_step), optional :: step

    nullify(fo_text_checkpoint)
    if (present(step)) fo_text_checkpoint => step
  end subroutine set_fo_text_checkpoint


  subroutine read_mc_job_header(unit,mode,capacity,label,events)
    use iso_fortran_env, only: iostat_end
    integer,intent(in) :: unit,mode
    integer,intent(out) :: capacity,label,events
    integer :: status,second,comment
    character(512) :: header
    capacity=1
    label=0
    events=0
    read(unit,'(a)',iostat=status) header
    if (status==iostat_end.and.mode/=2) return
    if (status/=0) error stop 'Missing native MINT job header'
    comment=index(header,'!')
    if (comment>0) header(comment:)=' '
    read(header,*,iostat=status) capacity
    if (status/=0) error stop 'Invalid native MINT job header'
    read(header,*,iostat=status) label,second
    if (status==0) then
       if (mode/=2) error stop 'Expected only a native MINT integration width'
       ! The legacy first pair is a process label (which may be zero)
       ! and an event target. Its implicit capacity is one.
       events=second
       capacity=1
    else
       if (status/=iostat_end.or.capacity<1) error stop 'Invalid native MINT vector size'
       if (mode==2) then
          read(unit,*,iostat=status) label,events
          if (status/=0) error stop 'Expected native process label and number of events'
       endif
    endif
    if (mode==2.and.events<0) error stop 'Negative native event count'
  end subroutine

  subroutine trace_mc_draw(action)
    use mc_batch_trace, only: batch_trace_unit
    use mc_decision_ledger, only: current_draw
    character(*), intent(in) :: action
    integer :: unit
    unit=batch_trace_unit()
    if (unit/=-1) write(unit,'(a,1x,i0,1x,i0)') action,imode,current_draw
  end subroutine

  subroutine begin_mc_draw()
    use mc_decision_ledger, only: decision_begin_draw
    call decision_begin_draw()
    issued_draws=issued_draws+1
    if (born_spread_calibrating) calibration_draws=calibration_draws+1
    call trace_mc_draw('DRAW')
  end subroutine

  subroutine record_native_cohort(active)
    integer,intent(in) :: active
    cohorts_evaluated=cohorts_evaluated+1
    peak_cohort=max(peak_cohort,active)
  end subroutine

  subroutine report_native_draws()
    write(*,'(a,i0,4(1x,i0))') 'Native MINT mode/draws/calibration/cohorts/max-cohort ', &
         imode,issued_draws,calibration_draws,cohorts_evaluated,peak_cohort
  end subroutine

  subroutine mint(fun,evaluate_cohort,capacity)
    implicit none
    integer kpoint
    double precision :: vol
    double precision, dimension(ndimmax) :: x
    integer, dimension(ndimmax) :: kfold
    double precision, external :: fun
    procedure(mc_evaluate_cohort), optional :: evaluate_cohort
    integer, optional, intent(in) :: capacity
    type(mint_draw), allocatable :: draws(:)
    integer :: active,lane
    logical :: enough_points,channel_loop_done
    logical :: joint
    common /c_fxfx_delta/ joint
    character(8) :: passive_flag
    if (imode==1.and.outer_active.and.joint) then
       call get_environment_variable('MG7_FX_RHO_AUDIT',passive_flag)
       if (passive_flag=='1') open(newunit=fx_passive_unit,file='fx_rho.dat',status='replace',action='write')
    endif
    if (present(evaluate_cohort)) then
       if (fixed_order.or..not.present(capacity)) error stop 'Native MC cohort requires an explicit capacity'
       if (capacity<1) error stop 'Invalid native MC cohort capacity'
       allocate(draws(capacity))
    endif
    call initialise_mint
10  continue
    do while (nit.lt.itmax)
       call start_iteration
2      kpoint_iter=kpoint_iter+1
       if (present(evaluate_cohort)) then
          do kpoint=1,ncalls,size(draws)
             active=min(size(draws),ncalls-kpoint+1)
             do lane=1,active
                call collect_mint_draw(draws(lane),0)
             enddo
             call record_native_cohort(active)
             if (fx_passive_unit/=-1) then
                if (active/=1) error stop 'FxFx outer audit needs scalar draws'
                fx_passive=0d0
             endif
             call evaluate_cohort(draws(:active))
             do lane=1,active
                if (.not.draws(lane)%complete) error stop 'Committing an unfinished native MC draw'
                call activate_mint_draw(draws(lane))
                call accumulate_the_point(draws(lane)%coordinates)
                call trace_mc_draw('COMMIT')
             enddo
          enddo
       else
        do kpoint=1,ncalls
          if (.not.fixed_order) call begin_mc_draw()
          new_point=.true.
          call get_channel
          call get_random_x(x,vol,kfold)
          if (fx_passive_unit/=-1) fx_passive=0d0
          call compute_integrand(fun,x,vol)
          call accumulate_the_point(x)
          if (.not.fixed_order) call trace_mc_draw('COMMIT')
        enddo
       endif
       call get_amount_of_points(enough_points)
       if (.not.enough_points) goto 2
       ! Only a grid reset installs the unit channel markers for this scan.
       ! A calibrated restart retains its grids; bad-iteration recovery does not.
       if (initial_channel_scan_pending) then
          call check_for_special_channels_loop(channel_loop_done)
          if (.not.channel_loop_done) goto 2
          call combine_results_channels_special_loop
       else
          call combine_results_channels
       endif
       call update_accumulated_results
    enddo
    if (imode.eq.0 .and. born_spread_active .and. &
         .not.born_spread_ready) then
       call calibrate_born_spreading(fun,evaluate_cohort,capacity)
       call born_spread_write_table
       born_spread_ready=.true.
       born_spread_phase=3
       if (double_events) born_spread_restart_ncalls= &
            80*ndim*(nchans/3+1)
       ncalls0=born_spread_restart_ncalls
       call setup_common
       call reset_MC_grid
       call reset_accumulated_grids_for_updating
       if (even_rn) call initialize_even_random_numbers
       write(*,*) 'Restarting MINT with the normalized born-spreading table'
       goto 10
    endif
    call finalise_mint
    if (fx_passive_unit/=-1) close(fx_passive_unit)
    fx_passive_unit=-1
  end subroutine mint

  subroutine collect_mint_draw(point,stream)
    use mc_decision_ledger, only: current_draw
    type(mint_draw), intent(inout) :: point
    integer, intent(in) :: stream
    integer :: count
    call begin_mc_draw()
    new_point=.true.
    point%id=current_draw
    point%fold_number=1
    point%ifl=0
    point%folds=1
    point%coordinates=0d0
    point%envelope=0d0
    select case(stream)
    case(-1)
       ! Calibration samples the current channel at its fixed post-fit grids.
       call get_random_x(point%coordinates,point%volume,point%folds)
    case(0)
       call get_channel
       call get_random_x(point%coordinates,point%volume,point%folds)
    case(1)
       call get_random_cell_flat(point%coordinates,point%volume)
       point%envelope=upper_bound
    case(2,3)
       call get_weighted_cell(point%coordinates,point%volume)
       point%envelope=upper_bound
    case default
       error stop 'Unknown native MC candidate stream'
    end select
    point%channel=ichan
    point%config=iconfig
    point%channel_prob=vol_chan
    point%first=.true.
    if (allocated(point%schannel_order)) deallocate(point%schannel_order)
    point%passed_cuts=.false.
    point%complete=.false.
    point%integrals=0d0
    point%padding=0d0
    point%virtual_weight=0d0
    point%born_weight=0d0
    point%surrogate=surrogate_point()
    if (born_spread_active) then
       count=product(ifold(:ndim))
       if (count<1.or.count>max_mint_folds) error stop 'Invalid fold count collecting native draw'
       if (allocated(point%spread_by_fold)) then
          if (size(point%spread_by_fold,2)/=count) deallocate(point%spread_by_fold)
       endif
       if (.not.allocated(point%spread_by_fold)) allocate(point%spread_by_fold(2,count))
       point%spread_by_fold=1
       point%spread_bin=1
       point%spread_sector=1
       point%spread_x=0d0
       point%spread_y=0d0
    endif
    call capture_draw_cells(point)
  end subroutine

  subroutine capture_draw_cells(point)
    type(mint_draw), intent(inout) :: point
    point%cell(:ndim)=icell(:ndim)
    point%base_cell(:ndim)=ncell(:ndim)
    point%offset(:ndim)=rand(:ndim)
    if (use_poly_virtual) then
       point%virtual_approx(:n_ord_virt)=polyfit(:n_ord_virt)
    else
       point%virtual_approx(:n_ord_virt)=average_virtual(:n_ord_virt,ichan)
    endif
  end subroutine

  subroutine activate_mint_draw(point)
    use mc_decision_ledger, only: decision_context,stage_physics,stage_closing
    type(mint_draw), intent(in) :: point
    integer :: count
    call decision_context(point%id,point%fold_number,merge(stage_closing,stage_physics,point%ifl==2))
    ichan=point%channel
    iconfig=point%config
    vol_chan=point%channel_prob
    upper_bound=point%envelope
    icell(:ndim)=point%cell(:ndim)
    ncell(:ndim)=point%base_cell(:ndim)
    rand(:ndim)=point%offset(:ndim)
    if (use_poly_virtual) then
       polyfit(:n_ord_virt)=point%virtual_approx(:n_ord_virt)
    else
       average_virtual(:n_ord_virt,ichan)=point%virtual_approx(:n_ord_virt)
    endif
    new_point=point%first
    if (allocated(point%schannel_order)) then
       mint_schannel_order=point%schannel_order
    elseif (allocated(mint_schannel_order)) then
       deallocate(mint_schannel_order)
    endif
    pass_cuts_check=point%passed_cuts
    f=point%integrals
    envelope_padding=point%padding
    virt_wgt_mint=point%virtual_weight
    born_wgt_mint=point%born_weight
    call restore_surrogate_point(point%surrogate)
    if (born_spread_active) then
       count=size(point%spread_by_fold,2)
       born_spread_current_bin=point%spread_bin
       born_spread_current_sector=point%spread_sector
       born_spread_x=point%spread_x
       born_spread_y=point%spread_y
       born_spread_bin_fold(:count)=point%spread_by_fold(1,:)
       born_spread_sector_fold(:count)=point%spread_by_fold(2,:)
    endif
  end subroutine

  ! Called with the owner's MINT cells active, only after the native
  ! evaluator has completely finished its current fold (including closing).
  subroutine finish_mint_fold(point)
    use mc_decision_ledger, only: decision_context,stage_physics,stage_closing
    type(mint_draw),intent(inout) :: point
    integer :: last
    if (point%complete) error stop 'Native MINT fold already closed'
    if (point%ifl==2) then
       point%complete=.true.
       return
    endif
    last=1
    if (imode/=0) call nextlexi(ifold,point%folds,last)
    if (last==0) then
       point%fold_number=point%fold_number+1
       point%ifl=1
       call decision_context(point%id,point%fold_number,stage_physics)
       call get_random_x_next_fold(point%coordinates,point%volume,point%folds)
    else
       point%ifl=2
       call decision_context(point%id,point%fold_number,stage_closing)
    endif
  end subroutine

  subroutine park_mint_draw(point)
    type(mint_draw), intent(inout) :: point
    integer :: count
    point%first=new_point
    if (allocated(mint_schannel_order)) point%schannel_order=mint_schannel_order
    point%passed_cuts=pass_cuts_check
    point%padding=envelope_padding
    point%virtual_weight=virt_wgt_mint
    point%born_weight=born_wgt_mint
    call capture_surrogate_point(point%surrogate)
    if (born_spread_active) then
       count=size(point%spread_by_fold,2)
       point%spread_bin=born_spread_current_bin
       point%spread_sector=born_spread_current_sector
       point%spread_x=born_spread_x
       point%spread_y=born_spread_y
       point%spread_by_fold(1,:)=born_spread_bin_fold(:count)
       point%spread_by_fold(2,:)=born_spread_sector_fold(:count)
    endif
    call capture_draw_cells(point)
  end subroutine

  
  subroutine mint_vec(fun)
   use driver_vec
    implicit none
    integer kpoint
    double precision :: vol
    double precision, dimension(ndimmax) :: x
    integer, dimension(ndimmax) :: kfold
    double precision, external :: fun
    logical :: enough_points,channel_loop_done
    integer :: vector_size, ivec
    double precision :: max_f
    call initialise_mint
      if(driver_vector_size.eq.0) then
         write(*,*)'Error: driver_vector_size not set in mint_vec'
         stop 1
      endif
      vector_size=driver_vector_size
      call allocate_cell_vec(vector_size)
    do while (nit.lt.itmax)
       call start_iteration
2      kpoint_iter=kpoint_iter+1
       do kpoint=1,ncalls,vector_size
          driver_active_size=min(vector_size,ncalls-kpoint+1)
         f_vec(:,:)=0d0
          new_point=.true.
          call get_channel
           do ivec=1,driver_active_size
             call get_random_x(x,vol,kfold)
             x_mint_vec(:,ivec)=x
             vegas_wgt_vec(ivec)=vol
             call save_cells(ivec)
          enddo
          call compute_integrand_vec(fun)
           do ivec=1,driver_active_size
             call restore_cells(ivec)
             x(:)=x_mint_vec(:,ivec)
             f(:)=f_vec(:,ivec)
             virt_wgt_mint(:)=virt_wgt_vec(:,ivec)
               born_wgt_mint(:)=born_wgt_vec(:,ivec)
             pass_cuts_check=pass_cuts_check_vec(ivec)
             ! Reconstruct this lane's virtual for approximation-grid training.
             average_virtual(:,ichan)=average_virtual_vec(:,ivec)
             polyfit(:)=polyfit_vec(:,ivec)
             call accumulate_the_point(x)
             virt_wgt_vec(:,ivec)=virt_wgt_mint
               born_wgt_vec(:,ivec)=born_wgt_mint
          enddo
       enddo
       call get_amount_of_points(enough_points)
       if (.not.enough_points) goto 2
       if (imode.eq.0 .and. nit.eq.1 .and. double_events) then
          call check_for_special_channels_loop(channel_loop_done)
          if (.not.channel_loop_done) goto 2
          call combine_results_channels_special_loop
       else
          call combine_results_channels
       endif
       call update_accumulated_results
    enddo
    call finalise_mint
  end subroutine mint_vec
  subroutine calibrate_born_spreading(fun,evaluate_cohort,capacity)
    implicit none
    double precision, external :: fun
    procedure(mc_evaluate_cohort), optional :: evaluate_cohort
    integer,intent(in), optional :: capacity
    logical :: old_even_rn
    born_spread_phase=1
    born_spread_calibrating=.true.
    born_spread_training_count=0
    born_spread_validation_count=0
    born_spread_mean_delta=0d0
    born_spread_m2_delta=0d0
    born_spread_base_total=0d0
    born_spread_spread_total=0d0
    born_spread_point_base=0d0
    born_spread_point_spread=0d0
    born_spread_deriv0=0d0
    born_spread_nbreak=0
    old_even_rn=even_rn
    even_rn=.false.
    write(*,*) 'Training born-spreading table with ', &
         born_spread_train_points,' independent phase-space points'
    call sample_born_calibration(born_spread_train_points,fun,evaluate_cohort,capacity)
    call solve_born_spreading_table
    born_spread_phase=2
    write(*,*) 'Validating born-spreading table with ', &
         born_spread_validation_points,' independent phase-space points'
    call sample_born_calibration(born_spread_validation_points,fun,evaluate_cohort,capacity)
    born_spread_calibrating=.false.
    even_rn=old_even_rn
    call finish_born_spreading_validation
    call deallocate_born_spread_lines
    if (allocated(born_spread_break_bin)) deallocate(born_spread_break_bin)
    if (allocated(born_spread_break)) deallocate(born_spread_break)
    if (allocated(born_spread_jump)) deallocate(born_spread_jump)
    born_spread_nbreak=0
    born_spread_capacity=0
  end subroutine calibrate_born_spreading

  subroutine sample_born_calibration(number,fun,evaluate_cohort,capacity)
    double precision, external :: fun
    procedure(mc_evaluate_cohort), optional :: evaluate_cohort
    integer,intent(in), optional :: capacity
    integer,intent(in) :: number
    integer :: ipoint,lane,active,kfold(ndimmax)
    double precision :: x(ndimmax),vol
    type(mint_draw),allocatable :: draws(:)
    if (present(evaluate_cohort)) then
       allocate(draws(capacity))
       do ipoint=1,number,capacity
          active=min(capacity,number-ipoint+1)
          do lane=1,active
             call collect_mint_draw(draws(lane),-1)
          enddo
          call record_native_cohort(active)
          call evaluate_cohort(draws(:active))
          do lane=1,active
             if (.not.draws(lane)%complete) error stop 'Incomplete native calibration sample'
             call activate_mint_draw(draws(lane))
             call trace_mc_draw('COMMIT')
          enddo
       enddo
    else
       do ipoint=1,number
          call begin_mc_draw()
          new_point=.true.
          call get_random_x(x,vol,kfold)
          call compute_integrand(fun,x,vol)
          call trace_mc_draw('COMMIT')
       enddo
    endif
  end subroutine sample_born_calibration

  subroutine solve_born_spreading_table
    implicit none
    integer :: isector,first,last
    if (born_spread_nbreak.gt.1) &
         call born_spread_sort_breaks(1,born_spread_nbreak)
    first=1
    do isector=1,born_spread_nfks
       last=first-1
       do while (last.lt.born_spread_nbreak)
          if (born_spread_break_bin(last+1).gt.isector*born_spread_nbins) exit
          last=last+1
       enddo
       call solve_born_spreading_sector(isector,first,last)
       first=last+1
    enddo
  end subroutine solve_born_spreading_table

  subroutine solve_born_spreading_sector(isector,first_break,last_break)
    implicit none
    integer, intent(in) :: isector,first_break,last_break
    integer, allocatable :: seg_bin(:)
    double precision, allocatable :: seg_slope(:),seg_length(:)
    double precision, dimension(born_spread_nbins) :: caps,bin_area
    double precision :: deriv,prev,turn,jump_total,length,remaining
    double precision :: group_slope,cap_total,low,high,mid,trial,total_add
    double precision :: max_factor,weighted_norm,slope_scale
    integer :: ibin,k,j,nseg,iseg,first,last,pass,global_bin,capacity
    capacity=last_break-first_break+1+born_spread_nbins
    allocate(seg_bin(capacity),seg_slope(capacity),seg_length(capacity))
    nseg=0
    k=first_break
    do ibin=1,born_spread_nbins
       global_bin=(isector-1)*born_spread_nbins+ibin
       bin_area(ibin)=born_spread_bin_area()
       max_factor=1d0/bin_area(ibin)
       deriv=born_spread_deriv0(ibin,isector)
       slope_scale=abs(deriv)
       j=k
       do while (j.le.last_break)
          if (born_spread_break_bin(j).ne.global_bin) exit
          slope_scale=slope_scale+born_spread_jump(j)
          j=j+1
       enddo
       prev=0d0
       do while (k.le.last_break)
          if (born_spread_break_bin(k).ne.global_bin) exit
          turn=born_spread_break(k)
          jump_total=0d0
          j=k
          do while (j.le.last_break)
             if (born_spread_break_bin(j).ne.global_bin) exit
             if (.not.born_spread_same_break(turn, &
                  born_spread_break(j))) exit
             jump_total=jump_total+born_spread_jump(j)
             j=j+1
          enddo
          if (turn.gt.prev.and.prev.lt.max_factor) then
             length=min(turn-prev,max_factor-prev)
             if (length.gt.0d0) then
                nseg=nseg+1
                seg_bin(nseg)=ibin
                seg_slope(nseg)=deriv/bin_area(ibin)
                if (abs(deriv).le.1d-13*slope_scale) seg_slope(nseg)=0d0
                seg_length(nseg)=length
             endif
          endif
          deriv=deriv+jump_total
          prev=max(prev,turn)
          k=j
       enddo
       if (prev.lt.max_factor) then
          nseg=nseg+1
          seg_bin(nseg)=ibin
          seg_slope(nseg)=deriv/bin_area(ibin)
          ! Cancelling the initial slope against its jumps can leave a tiny
          ! residual. A truly flat tail must participate in the closest-to-
          ! one tie break, rather than attract an entire sector's mass.
          if (abs(deriv).le.1d-13*slope_scale) seg_slope(nseg)=0d0
          seg_length(nseg)=max_factor-prev
       endif
    enddo
    if (nseg.le.0) then
       born_spread_factor(:,:,isector)=1d0
       deallocate(seg_bin,seg_slope,seg_length)
       return
    endif
    if (nseg.gt.1) call born_spread_sort_segments( &
         seg_slope,seg_bin,seg_length,1,nseg)
    born_spread_factor(:,:,isector)=0d0
    remaining=1d0
    iseg=1
    do while (iseg.le.nseg.and.remaining.gt.1d-12)
       first=iseg
       group_slope=seg_slope(iseg)
       do while (iseg.le.nseg)
          if (.not.born_spread_same_slope(group_slope, &
               seg_slope(iseg))) exit
          iseg=iseg+1
       enddo
       last=iseg-1
       caps=0d0
       do j=first,last
          caps(seg_bin(j))=caps(seg_bin(j))+seg_length(j)
       enddo
       cap_total=sum(caps*bin_area)
       if (remaining.ge.cap_total-1d-12) then
          do ibin=1,born_spread_nbins
             if (caps(ibin).gt.0d0) then
                j=(ibin-1)/born_spread_nxi+1
                k=ibin-(j-1)*born_spread_nxi
                born_spread_factor(k,j,isector)=born_spread_factor(k,j,isector)+caps(ibin)
             endif
          enddo
          remaining=max(0d0,remaining-cap_total)
       else
          low=-maxval(1d0/bin_area)
          high=maxval(1d0/bin_area)
          do pass=1,100
             mid=(low+high)/2d0
             total_add=0d0
             do ibin=1,born_spread_nbins
                if (caps(ibin).le.0d0) cycle
                j=(ibin-1)/born_spread_nxi+1
                k=ibin-(j-1)*born_spread_nxi
                trial=max(born_spread_factor(k,j,isector), &
                     min(born_spread_factor(k,j,isector)+caps(ibin),1d0+mid))
                total_add=total_add+bin_area(ibin)* &
                     (trial-born_spread_factor(k,j,isector))
             enddo
             if (total_add.lt.remaining) then
                low=mid
             else
                high=mid
             endif
          enddo
          mid=(low+high)/2d0
          do ibin=1,born_spread_nbins
             if (caps(ibin).le.0d0) cycle
             j=(ibin-1)/born_spread_nxi+1
             k=ibin-(j-1)*born_spread_nxi
             trial=max(born_spread_factor(k,j,isector), &
                  min(born_spread_factor(k,j,isector)+caps(ibin),1d0+mid))
             born_spread_factor(k,j,isector)=trial
          enddo
          remaining=0d0
       endif
    enddo
    if (remaining.gt.1d-7) then
       write(*,*) 'ERROR: born-spreading optimizer could not satisfy', &
            ' its normalization constraint',remaining
       stop 1
    endif
    weighted_norm=0d0
    do ibin=1,born_spread_nbins
       j=(ibin-1)/born_spread_nxi+1
       k=ibin-(j-1)*born_spread_nxi
       weighted_norm=weighted_norm+bin_area(ibin)* &
            born_spread_factor(k,j,isector)
    enddo
    if (weighted_norm.le.0d0.or.abs(weighted_norm-1d0).gt.1d-7) then
       write(*,*) 'ERROR: born-spreading optimizer produced invalid ', &
            'normalization',weighted_norm
       stop 1
    endif
    born_spread_factor(:,:,isector)=born_spread_factor(:,:,isector)/weighted_norm
    deallocate(seg_bin,seg_slope,seg_length)
  end subroutine solve_born_spreading_sector

  pure double precision function born_spread_bin_area()
    implicit none
    ! The Born prefactor contains the radiation Jacobians. The table
    ! coordinates are uniform in that measure, not in the raw MINT x's.
    born_spread_bin_area=1d0/born_spread_nbins
  end function born_spread_bin_area

  subroutine born_spread_solver_self_test
    implicit none
    integer :: ibin,ix,iy
    double precision :: expected,bval(1),cval(1),area
    born_spread_deriv0=0d0
    born_spread_nbreak=0
    born_spread_phase=1
    do ibin=1,born_spread_nbins
       born_spread_current_bin=ibin
       area=born_spread_bin_area()
       ix=mod(ibin-1,born_spread_nxi)+1
       bval(1)=area
       cval(1)=-2d0*area
       if (ix.gt.born_spread_nxi/2) then
          bval(1)=-area
          cval(1)=-area
       endif
       call born_spread_observe_sample(bval,cval,1)
    enddo
    born_spread_phase=0
    call solve_born_spreading_table
    do ibin=1,born_spread_nbins
       iy=(ibin-1)/born_spread_nxi+1
       ix=ibin-(iy-1)*born_spread_nxi
       expected=0d0
       if (ix.le.born_spread_nxi/2) expected=2d0
       if (abs(born_spread_factor(ix,iy,1)-expected).gt.1d-10) then
          write(*,*) 'ERROR: born-spreading optimizer self-test failed'
          stop 1
       endif
    enddo
    born_spread_deriv0=0d0
    born_spread_nbreak=0
    born_spread_training_count=0
    call solve_born_spreading_table
    if (maxval(abs(born_spread_factor-1d0)).gt.1d-10) then
       write(*,*) 'ERROR: born-spreading tie-break self-test failed'
       stop 1
    endif
    born_spread_factor=1d0
    born_spread_deriv0=0d0
    born_spread_current_bin=1
    born_spread_nbreak=0
    born_spread_capacity=0
    if (allocated(born_spread_break_bin)) deallocate(born_spread_break_bin)
    if (allocated(born_spread_break)) deallocate(born_spread_break)
    if (allocated(born_spread_jump)) deallocate(born_spread_jump)
  end subroutine born_spread_solver_self_test

  subroutine finish_born_spreading_validation
    implicit none
    double precision :: validation_error,improvement,required
    validation_error=0d0
    if (born_spread_validation_count.gt.1) &
         validation_error=sqrt(max(0d0,born_spread_m2_delta/ &
         (born_spread_validation_count-1)/born_spread_validation_count))
    improvement=born_spread_base_total-born_spread_spread_total
    required=2d0*validation_error*born_spread_validation_count
    if (born_spread_validation_count.lt.2.or. &
         born_spread_base_total.le.0d0.or.improvement.le.required) then
       born_spread_factor=1d0
       write(*,*) 'Born spreading validation found no significant reduction; ', &
            'using the normalized unit table'
    else
       write(*,*) 'Born spreading validation reduced sampled negative mass by ', &
            improvement,' +/- ',validation_error*born_spread_validation_count
    endif
  end subroutine finish_born_spreading_validation

  recursive subroutine born_spread_sort_breaks(left,right)
    implicit none
    integer, intent(in) :: left,right
    integer :: i,j,pivot_bin,temp_bin
    double precision :: pivot_turn,temp_turn,temp_jump
    i=left
    j=right
    pivot_bin=born_spread_break_bin((left+right)/2)
    pivot_turn=born_spread_break((left+right)/2)
    do
       do while (born_spread_break_bin(i).lt.pivot_bin.or. &
            (born_spread_break_bin(i).eq.pivot_bin.and. &
            born_spread_break(i).lt.pivot_turn))
          i=i+1
       enddo
       do while (born_spread_break_bin(j).gt.pivot_bin.or. &
            (born_spread_break_bin(j).eq.pivot_bin.and. &
            born_spread_break(j).gt.pivot_turn))
          j=j-1
       enddo
       if (i.le.j) then
          temp_bin=born_spread_break_bin(i)
          born_spread_break_bin(i)=born_spread_break_bin(j)
          born_spread_break_bin(j)=temp_bin
          temp_turn=born_spread_break(i)
          born_spread_break(i)=born_spread_break(j)
          born_spread_break(j)=temp_turn
          temp_jump=born_spread_jump(i)
          born_spread_jump(i)=born_spread_jump(j)
          born_spread_jump(j)=temp_jump
          i=i+1
          j=j-1
       endif
       if (i.gt.j) exit
    enddo
    if (left.lt.j) call born_spread_sort_breaks(left,j)
    if (i.lt.right) call born_spread_sort_breaks(i,right)
  end subroutine born_spread_sort_breaks

  pure recursive subroutine born_spread_sort_segments(slopes,bins,lengths,left,right)
    implicit none
    integer, intent(in) :: left,right
    integer, intent(inout) :: bins(:)
    double precision, intent(inout) :: slopes(:),lengths(:)
    integer :: i,j,temp_bin
    double precision :: pivot,temp_slope,temp_length
    i=left
    j=right
    pivot=slopes((left+right)/2)
    do
       do while (slopes(i).lt.pivot)
          i=i+1
       enddo
       do while (slopes(j).gt.pivot)
          j=j-1
       enddo
       if (i.le.j) then
          temp_slope=slopes(i)
          slopes(i)=slopes(j)
          slopes(j)=temp_slope
          temp_length=lengths(i)
          lengths(i)=lengths(j)
          lengths(j)=temp_length
          temp_bin=bins(i)
          bins(i)=bins(j)
          bins(j)=temp_bin
          i=i+1
          j=j-1
       endif
       if (i.gt.j) exit
    enddo
    if (left.lt.j) call born_spread_sort_segments( &
         slopes,bins,lengths,left,j)
    if (i.lt.right) call born_spread_sort_segments( &
         slopes,bins,lengths,i,right)
  end subroutine born_spread_sort_segments

  pure logical function born_spread_same_break(a,b)
    implicit none
    double precision, intent(in) :: a,b
    born_spread_same_break=(a.eq.b)
  end function born_spread_same_break

  pure logical function born_spread_same_slope(a,b)
    implicit none
    double precision, intent(in) :: a,b
    double precision :: scale
    scale=max(abs(a),abs(b),1d-300)
    born_spread_same_slope=abs(a-b).le.1d-13*scale
  end function born_spread_same_slope

  subroutine born_spread_configure(enabled,nexternal,nincoming,nfks,ndim_in)
    implicit none
    logical, intent(in) :: enabled
    integer, intent(in) :: nexternal,nincoming,nfks,ndim_in
    born_spread_active=enabled
    born_spread_ready=.false.
    born_spread_calibrating=.false.
    born_spread_phase=0
    if (allocated(born_spread_factor)) deallocate(born_spread_factor)
    if (allocated(born_spread_deriv0)) deallocate(born_spread_deriv0)
    if (nfks.lt.1) call born_spread_table_error('Invalid Born-spreading sector count')
    allocate(born_spread_factor(born_spread_nxi,born_spread_ny,nfks))
    allocate(born_spread_deriv0(born_spread_nbins,nfks))
    born_spread_factor=1d0
    born_spread_x=0d0
    born_spread_y=0d0
    born_spread_current_bin=1
    born_spread_current_sector=1
    born_spread_nexternal=nexternal
    born_spread_bin_fold=1
    born_spread_sector_fold=1
    born_spread_nincoming=nincoming
    born_spread_nfks=nfks
    born_spread_ndim=ndim_in
    born_spread_restart_ncalls=0
    born_spread_training_count=0
    born_spread_validation_count=0
    born_spread_mean_delta=0d0
    born_spread_m2_delta=0d0
    born_spread_base_total=0d0
    born_spread_spread_total=0d0
    born_spread_point_base=0d0
    born_spread_point_spread=0d0
    born_spread_deriv0=0d0
    born_spread_nbreak=0
    born_spread_capacity=0
    if (allocated(born_spread_break_bin)) deallocate(born_spread_break_bin)
    if (allocated(born_spread_break)) deallocate(born_spread_break)
    if (allocated(born_spread_jump)) deallocate(born_spread_jump)
    if (enabled) call born_spread_solver_self_test
  end subroutine born_spread_configure

  subroutine born_spread_set_point(x,y)
    implicit none
    double precision, intent(in) :: x,y
    integer :: ix,iy
    born_spread_x=max(0d0,min(x,1d0))
    born_spread_y=max(0d0,min(y,1d0))
    ix=min(int(born_spread_x*born_spread_nxi)+1,born_spread_nxi)
    iy=min(int(born_spread_y*born_spread_ny)+1,born_spread_ny)
    born_spread_current_bin=(iy-1)*born_spread_nxi+ix
  end subroutine born_spread_set_point

  double precision function born_spread_get_factor()
    implicit none
    integer :: ix,iy
    iy=(born_spread_current_bin-1)/born_spread_nxi+1
    ix=born_spread_current_bin-(iy-1)*born_spread_nxi
    born_spread_get_factor=born_spread_factor(ix,iy,born_spread_current_sector)
  end function born_spread_get_factor

  subroutine born_spread_observe_sample(bvals,cvals,nvals,point_complete)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    implicit none
    integer, intent(in) :: nvals
    double precision, intent(in) :: bvals(*),cvals(*)
    logical, intent(in), optional :: point_complete
    integer :: j,ibin,isector
    double precision :: b,c,turn,base_neg,spread_neg,delta,old_mean
    if (born_spread_phase.eq.1) then
       if (.not.present(point_complete)) then
          born_spread_training_count=born_spread_training_count+1
       elseif (point_complete) then
          born_spread_training_count=born_spread_training_count+1
       endif
       ibin=born_spread_current_bin
       isector=born_spread_current_sector
       do j=1,nvals
          b=bvals(j)
          c=cvals(j)
          if (.not.ieee_is_finite(b) .or. .not.ieee_is_finite(c)) cycle
          if (b.eq.0d0) cycle
          if (c.lt.0d0.or.(c.eq.0d0.and.b.lt.0d0)) &
               born_spread_deriv0(ibin,isector)=born_spread_deriv0(ibin,isector)-b
          turn=-c/b
          if (.not.ieee_is_finite(turn)) cycle
          if (turn.eq.0d0.and.c.lt.0d0.and.b.gt.0d0) &
               born_spread_deriv0(ibin,isector)=born_spread_deriv0(ibin,isector)+b
          if (turn.gt.0d0.and.turn.lt.1d0/born_spread_bin_area())call &
               born_spread_append((isector-1)*born_spread_nbins+ibin,turn,abs(b))
       enddo
    elseif (born_spread_phase.eq.2) then
       base_neg=0d0
       spread_neg=0d0
       do j=1,nvals
          b=bvals(j)
          c=cvals(j)
          if (.not.ieee_is_finite(b) .or. .not.ieee_is_finite(c)) cycle
          base_neg=base_neg+max(0d0,-(b+c))
          spread_neg=spread_neg+max(0d0,-(b*born_spread_get_factor()+c))
       enddo
       born_spread_point_base=born_spread_point_base+base_neg
       born_spread_point_spread=born_spread_point_spread+spread_neg
       if (present(point_complete)) then
          if (point_complete) then
             born_spread_validation_count=born_spread_validation_count+1
             delta=born_spread_point_spread-born_spread_point_base
             old_mean=born_spread_mean_delta
             born_spread_mean_delta=old_mean+ &
                  (delta-old_mean)/born_spread_validation_count
             born_spread_m2_delta=born_spread_m2_delta+ &
                  (delta-old_mean)*(delta-born_spread_mean_delta)
             born_spread_base_total=born_spread_base_total+ &
                  born_spread_point_base
             born_spread_spread_total=born_spread_spread_total+ &
                  born_spread_point_spread
             born_spread_point_base=0d0
             born_spread_point_spread=0d0
          endif
       else
! Preserve the standalone observer contract for single-fold callers.
          born_spread_validation_count=born_spread_validation_count+1
          delta=born_spread_point_spread-born_spread_point_base
          old_mean=born_spread_mean_delta
          born_spread_mean_delta=old_mean+ &
               (delta-old_mean)/born_spread_validation_count
          born_spread_m2_delta=born_spread_m2_delta+ &
               (delta-old_mean)*(delta-born_spread_mean_delta)
          born_spread_base_total=born_spread_base_total+ &
               born_spread_point_base
          born_spread_spread_total=born_spread_spread_total+ &
               born_spread_point_spread
          born_spread_point_base=0d0
          born_spread_point_spread=0d0
       endif
    endif
  end subroutine born_spread_observe_sample

  subroutine born_spread_append(ibin,turn,jump)
    implicit none
    integer, intent(in) :: ibin
    double precision, intent(in) :: turn,jump
    integer, allocatable :: itemp(:)
    double precision, allocatable :: dtemp(:)
    integer :: new_capacity
    if (born_spread_nbreak.eq.born_spread_capacity) then
       new_capacity=max(1024,2*born_spread_capacity)
       allocate(itemp(new_capacity))
       if (born_spread_nbreak.gt.0) &
            itemp(1:born_spread_nbreak)=born_spread_break_bin
       call move_alloc(itemp,born_spread_break_bin)
       allocate(dtemp(new_capacity))
       if (born_spread_nbreak.gt.0) &
            dtemp(1:born_spread_nbreak)=born_spread_break
       call move_alloc(dtemp,born_spread_break)
       allocate(dtemp(new_capacity))
       if (born_spread_nbreak.gt.0) &
            dtemp(1:born_spread_nbreak)=born_spread_jump
       call move_alloc(dtemp,born_spread_jump)
       born_spread_capacity=new_capacity
    endif
    born_spread_nbreak=born_spread_nbreak+1
    born_spread_break_bin(born_spread_nbreak)=ibin
    born_spread_break(born_spread_nbreak)=turn
    born_spread_jump(born_spread_nbreak)=jump
  end subroutine born_spread_append

  subroutine born_spread_load_table
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    implicit none
    integer :: ios,version,nxi,ny,nexternal,nincoming,nfks,ndim_in
    integer :: i,j,isector
    character(len=32) :: tag
    integer, parameter :: lun=71
    open(unit=lun,file='born_spreading.dat',status='old',iostat=ios)
    if (ios.ne.0) call born_spread_table_error( &
         'Cannot open born_spreading.dat; rerun integration step 0 or set born_spreading = False')
    read(lun,*,iostat=ios) tag,version
    if (ios.ne.0) &
         call born_spread_table_error('Unsupported born_spreading.dat format')
    if (trim(tag).ne.'BORN_SPREAD'.or.version.ne.3) &
         call born_spread_table_error('Unsupported born_spreading.dat format; rerun integration step 0')
    read(lun,*,iostat=ios) nxi,ny,nexternal,nincoming,nfks,ndim_in
    if (ios.ne.0) call born_spread_table_error('Corrupt born_spreading.dat signature')
    if (nxi.ne.born_spread_nxi.or.ny.ne.born_spread_ny.or. &
         nexternal.ne.born_spread_nexternal.or. &
         nincoming.ne.born_spread_nincoming.or. &
         nfks.ne.born_spread_nfks.or.ndim_in.ne.born_spread_ndim) &
         call born_spread_table_error( &
         'born_spreading.dat belongs to an incompatible process; rerun step 0')
    read(lun,*,iostat=ios) born_spread_training_count, &
         born_spread_validation_count
    if (ios.ne.0) call born_spread_table_error('Corrupt born_spreading.dat statistics')
    read(lun,*,iostat=ios) born_spread_base_total, &
         born_spread_spread_total,born_spread_mean_delta,born_spread_m2_delta
    if (ios.ne.0) call born_spread_table_error('Corrupt born_spreading.dat statistics')
    do isector=1,born_spread_nfks
       do j=1,born_spread_ny
          read(lun,*,iostat=ios) (born_spread_factor(i,j,isector),i=1,born_spread_nxi)
          if (ios.ne.0) call born_spread_table_error('Corrupt born_spreading.dat table')
       enddo
    enddo
    close(lun)
    if (any(.not.ieee_is_finite(born_spread_factor)).or. &
         any(born_spread_factor.lt.0d0)) &
         call born_spread_table_error('born_spreading.dat contains invalid factors')
    do isector=1,born_spread_nfks
       if (abs(born_spread_normalization(isector)-1d0).gt.1d-7) &
            call born_spread_table_error('born_spreading.dat violates a sector normalization constraint')
    enddo
    born_spread_ready=.true.
    born_spread_phase=3
    write(*,*) 'Loaded normalized born-spreading table from born_spreading.dat'
  end subroutine born_spread_load_table

  pure double precision function born_spread_normalization(isector)
    implicit none
    integer, intent(in) :: isector
    born_spread_normalization=sum(born_spread_bin_area()*born_spread_factor(:,:,isector))
  end function born_spread_normalization

  subroutine born_spread_write_table
    implicit none
    integer :: ios,i,j,isector
    integer, parameter :: lun=72
    open(unit=lun,file='born_spreading.dat',status='replace',iostat=ios)
    if (ios.ne.0) then
       write(*,*) 'ERROR: cannot write born_spreading.dat'
       stop 1
    endif
    write(lun,*) 'BORN_SPREAD',3
    write(lun,*) born_spread_nxi,born_spread_ny,born_spread_nexternal, &
         born_spread_nincoming,born_spread_nfks,born_spread_ndim
    write(lun,*) born_spread_training_count,born_spread_validation_count
    write(lun,'(4(1x,es24.16))') born_spread_base_total, &
         born_spread_spread_total,born_spread_mean_delta,born_spread_m2_delta
    do isector=1,born_spread_nfks
       do j=1,born_spread_ny
          write(lun,'(40(1x,es24.16))') &
               (born_spread_factor(i,j,isector),i=1,born_spread_nxi)
       enddo
    enddo
    close(lun)
  end subroutine born_spread_write_table

  subroutine born_spread_table_error(message)
    implicit none
    character(len=*), intent(in) :: message
    write(*,*) 'ERROR: ',trim(message)
    stop 1
  end subroutine born_spread_table_error

  subroutine initialise_mint
    implicit none
    initial_channel_scan_pending=.false.
    channel_moment=0d0
    channel_moment_calls=0
    if (imode.ne.0) call read_grids_from_file
    call setup_basic_mint
    if (imode.eq.0) then
       call setup_imode_0
    elseif (imode.eq.-1) then
       call setup_imode_m1
    elseif (imode.eq.1) then
       call setup_imode_1
    endif
    call set_channel_probabilities
    cross_section=ans_chan(0) * wgt_mult
    call setup_common
  end subroutine initialise_mint

  subroutine setup_basic_mint
    implicit none
    ! if ncalls0 is greater than 0, use the default running, i.e. do not
    ! double the events after each iteration as well as use a fixed number
    ! of intervals in the grids.
    if (ncalls0.gt.0) then
       double_events=.false.
       nint_used=nintervals
       nint_used_virt=nintervals_virt
    else
       ! if ncalls0.le.0, reset it and double the events per iteration
       ncalls0=80*ndim*(nchans/3+1)
       double_events=.true.
       if (imode.eq.1 .or. imode.eq.-1) then
          nint_used=nintervals
          nint_used_virt=nintervals_virt
       else
          nint_used=min_inter
          nint_used_virt=min_inter
       endif
    endif
    reset=.false.
    ncalls=0  ! # PS points (updated below)
    if (imode.eq.0.and.born_spread_active.and. &
         born_spread_restart_ncalls.eq.0) &
         born_spread_restart_ncalls=ncalls0
  end subroutine setup_basic_mint

  subroutine update_accumulated_results
    implicit none
    double precision, dimension(nintegrals) :: efrac
    logical :: iterations_done
    call compute_fractional_uncertainty(efrac)
    call print_results_current_iteration(efrac)
! Keep sampling information even from an iteration rejected for a large
! fluctuation: these observations identify channels needing more points.
    call update_channel_sampling
    call check_fractional_uncertainty(efrac)
    ! With fixed-size iterations topout divides by nit_included. Roll back
    ! rejected contributions before the early return, using the same gate.
    if (fixed_order .and. associated(fo_text_checkpoint)) then
       if (.not.double_events) call fo_text_checkpoint(.not.reset)
    endif
    if (reset) return ! iteration was not accurate enough: do not include it
    call bootstrap_virtual_envelopes
    call combine_iterations
    call combine_final_three_iterations
    if (fixed_order) then
       call accum(.true.)
       call HwU_accum_iter(.true.,ntotcalls(1),HwU_values)
    endif
    if (imode.eq.0) then
       call update_virtual_fraction
       call update_integration_grids
    endif
    call check_desired_accuracy(iterations_done)
    if (.not. iterations_done) then
       call prepare_next_iteration
    else
       nit=itmax
    endif
  end subroutine update_accumulated_results

  subroutine prepare_next_iteration
    implicit none
    integer :: kchan,kdim,k_ord_virt
    if (double_events) then
! Double the number of intervals in the grids if not yet reach the maximum
       if (2*nint_used.le.nintervals) then
          do kchan=1,nchans
             do kdim=1,ndim
                call double_grid(kdim,kchan)
             enddo
          enddo
          nint_used=2*nint_used
       endif
       if (2*nint_used_virt.le.nintervals_virt) then
          do k_ord_virt=0,n_ord_virt
             call double_ave_virt(k_ord_virt)
          enddo
          nint_used_virt=2*nint_used_virt
       endif
! double the number of points for the next iteration
       ncalls0=ncalls0*2
    endif
  end subroutine prepare_next_iteration
  
  subroutine check_desired_accuracy(iterations_done)
    implicit none
    logical :: iterations_done
    integer :: i
! Quit if the desired accuracy has been reached
    iterations_done=.false.
    if (nit_included.ge.min_it .and. accuracy.gt.0d0) then
       if (unc(1,0)/ans(1,0)*max(1d0,chi2(1,0)/dble(nit_included-1)).lt.accuracy) then
          write (*,*) 'Found desired accuracy'
          iterations_done=.true.
       elseif(unc_l3(1)/ans_l3(1)*max(1d0,chi2_l3(1)).lt.accuracy) then
          write (*,*) 'Found desired accuracy in last 3 iterations'
          iterations_done=.true.
          ! overwrite results with the results from the last three iterations
          do i=1,nintegrals
             ans(i,0)=ans_l3(i)
             unc(i,0)=unc_l3(i)
             chi2(i,0)=chi2_l3(i)*dble(nit_included-1)
          enddo
       endif
    endif
  end subroutine check_desired_accuracy
  
  subroutine update_integration_grids
    implicit none
    integer :: kchan,kdim,k_ord_virt
    do kchan=1,nchans
       do kdim=1,ndim
          call regrid(kdim,kchan)
       enddo
       ! overwrite xgrid with the new xgrid
       if (regridded(kchan)) xgrid(1:nint_used,1:ndim,kchan)=xgrid_new(1:nint_used,1:ndim)
    enddo
    if (use_poly_virtual) then
       call do_polyfit()
    else
       do k_ord_virt=0,n_ord_virt
          call regrid_ave_virt(k_ord_virt)
       enddo
    endif
    if (VirtTrickSurrogate.ge.1) then
       do kchan=1,nchans
          call vs_solve(kchan,.not.fixed_order)
       enddo
    endif
! Regrid the MC over integers (used for the MC over FKS dirs)
    call regrid_MC_integer
  end subroutine update_integration_grids

  
  subroutine combine_final_three_iterations
    implicit none
    integer :: i,j
    double precision :: weight_unc,old_weight,new_weight,wsum
    logical :: initialized
! Update the results of the last tree iterations
    do j=1,2
       ans3(1:nintegrals,j)=ans3(1:nintegrals,j+1)
       unc3(1:nintegrals,j)=unc3(1:nintegrals,j+1)
       npt3(1:nintegrals,j)=npt3(1:nintegrals,j+1)
    enddo
    ans3(1:nintegrals,3)=vtot(1:nintegrals,0)
    unc3(1:nintegrals,3)=etot(1:nintegrals,0)
    npt3(1:nintegrals,3)=iteration_points(1:nintegrals)
! Compute the results of the last three iterations
    if (nit_included.ge.4 .and. point_weighted_iterations()) then
! Fixed grids: weights from the number of points, as in combine_iterations
       do i=1,nintegrals
          ans_l3(i)=0d0
          unc_l3(i)=0d0
          chi2_l3(i)=0d0
          wsum=0d0
          do j=1,3 ! the three final iterations
             if (i.ne.1 .and. unc3(i,j).eq.0d0) cycle
             wsum=wsum+npt3(i,j)
             ans_l3(i)=ans_l3(i)+npt3(i,j)*ans3(i,j)
             unc_l3(i)=unc_l3(i)+(npt3(i,j)*unc3(i,j))**2
          enddo
          if (wsum.le.0d0) cycle
          ans_l3(i)=ans_l3(i)/wsum
          unc_l3(i)=sqrt(unc_l3(i))/wsum
          do j=1,3
             if (unc3(i,j).eq.0d0) cycle
             chi2_l3(i)=chi2_l3(i)+(ans3(i,j)-ans_l3(i))**2/unc3(i,j)**2
          enddo
          chi2_l3(i)=chi2_l3(i)/2d0 ! three iterations, so 2 degrees of freedom
       enddo
       call print_results_accumulated_three_iterations
    elseif (nit_included.ge.4) then
       do i=1,nintegrals
          ans_l3(i)=0d0
          unc_l3(i)=0d0
          weight_unc=0d0
          initialized=.false.
          chi2_l3(i)=0d0
          do j=1,3 ! the three final iterations
             if (i.ne.1 .and. unc3(i,j).eq.0d0) then
                continue ! do not do anything
             elseif (.not.initialized) then
                ! Start with an actual observation instead of the signed
                ! ans3*1d99 sentinel, which fails for a zero first mean.
                ans_l3(i)=ans3(i,j)
                unc_l3(i)=unc3(i,j)
                weight_unc=unc3(i,j)
                initialized=.true.
             else
                old_weight=unc3(i,j)/(weight_unc+unc3(i,j))
                new_weight=weight_unc/(weight_unc+unc3(i,j))
                ans_l3(i)=(ans_l3(i)/weight_unc+ans3(i,j)/unc3(i,j))/(1d0/weight_unc+1d0/unc3(i,j))
                unc_l3(i)=sqrt((old_weight*unc_l3(i))**2+(new_weight*unc3(i,j))**2)
                weight_unc=1d0/sqrt(1d0/weight_unc**2+1d0/unc3(i,j)**2)
                chi2_l3(i)=chi2_l3(i)+(ans3(i,j)-ans_l3(i))**2/unc3(i,j)**2
             endif
          enddo
          chi2_l3(i)=chi2_l3(i)/2d0 ! three iterations, so 2 degrees of freedom
       enddo
       call print_results_accumulated_three_iterations
    endif
  end subroutine combine_final_three_iterations


  subroutine print_results_accumulated_three_iterations
    implicit none
    integer :: i
    double precision, dimension(nintegrals) :: efrac
    do i=1,2
       if (ans_l3(i).ne.0d0) then
          efrac(i)=abs(unc_l3(i)/ans_l3(i))
       else
          efrac(i)=0d0
       endif
       if (ans_l3(i).ne.0d0 .and. unc_l3(i).ne.0d0) then
          write(*,'(a,1x,e10.4,1x,a,1x,e10.4,1x,a,1x,f7.3,1x,a)')  &
               'accumulated results last 3 iterations '//title(i)//' =' , &
               ans_l3(i),' +/- ',unc_l3(i) ,' (',efrac(i)*100d0 ,'%)'
       endif
    enddo
    write(*,'(a,1x,e10.4)') 'accumulated result over the last 3 iterations Chi^2 per DoF =' &
         ,chi2_l3(1)
  end subroutine print_results_accumulated_three_iterations


  
  subroutine update_virtual_fraction
! Update the fraction of the events for which we include the virtual corrections
! in the calculation
    implicit none
    integer kchan,k_ord_virt
    double precision :: error_virt
    do kchan=1,nchans
       error_virt=0d0
       do k_ord_virt=1,n_ord_virt
          error_virt=error_virt+etot(2*k_ord_virt+5,kchan)**2
       enddo
       error_virt=sqrt(error_virt)
       virtual_fraction(kchan)=max(min(virtual_fraction(kchan) &
            *max(min(2d0*error_virt/etot(1,kchan),2d0),0.25d0),1d0) &
            ,Min_virt_fraction_mint)
    enddo
  end subroutine update_virtual_fraction

  
  logical function point_weighted_iterations()
! MINT step 1 of (N)LO+PS runs (imode=1): the integration grids are kept
! fixed, so all iterations sample the same distribution and differ only
! by their number of points. Everywhere else (grid set-up, imode=0, and
! fixed-order runs) the grids adapt between iterations.
    point_weighted_iterations=imode.eq.1 .and. .not.fixed_order
  end function point_weighted_iterations

  subroutine combine_iterations
! Combine the current iteration with the accumulated results.
!
! While the grids adapt (grid set-up, fixed-order runs), an iteration is
! weighted by the inverse of its own error, so that early iterations on
! poor grids, or with outliers the grids will adapt to, count less.
!
! With fixed grids (MINT step 1 of (N)LO+PS runs) each iteration is an
! unbiased estimate of the same integral, with a variance per point that
! does not change. The iterations are then weighted by their number of
! phase-space points n_k, which is fixed before they are evaluated:
!    ans = sum_k n_k v_k / sum_k n_k,
!    unc = sqrt(sum_k n_k^2 e_k^2) / sum_k n_k.
! Weights from an iteration's own error would be correlated with its
! value whenever the weight distribution is skewed (an upward fluctuation
! from a few large weights comes with a larger error and gets a smaller
! weight). That biases the result, here the cross section the events are
! normalised to, and the bias does not decrease with more iterations.
    implicit none
    integer i,kchan
    double precision :: old_weight,new_weight
    HwU_values(1)=etot(1,0)
    HwU_values(2)=iteration_weight_unc(1)
    if(nit.eq.1) then ! first iteration
       ans(1:nintegrals,0:nchans)=vtot(1:nintegrals,0:nchans)
       unc(1:nintegrals,0:nchans)=etot(1:nintegrals,0:nchans)
       iteration_weight_unc(1:nintegrals)=etot(1:nintegrals,0)
       do i=1,nintegrals
          included_points(i)=0d0
          if (i.eq.1 .or. etot(i,0).ne.0d0) included_points(i)=iteration_points(i)
       enddo
       ans_chan(0:nchans)=ans(1,0:nchans)
       write (*,'(a,1x,e10.4)') 'Chi^2 per d.o.f.',0d0
    elseif (point_weighted_iterations()) then
       do i=1,nintegrals
          ! An integral without any contribution in this iteration (e.g.
          ! the virtual where it was not computed) carries no information.
          if (i.ne.1 .and. etot(i,0).eq.0d0) cycle
          if (included_points(i).le.0d0) then
             ! first iteration with a contribution to this integral
             ans(i,0:nchans)=vtot(i,0:nchans)
             unc(i,0:nchans)=etot(i,0:nchans)
             included_points(i)=iteration_points(i)
             cycle
          endif
          old_weight=included_points(i)/(included_points(i)+iteration_points(i))
          new_weight=iteration_points(i)/(included_points(i)+iteration_points(i))
          do kchan=0,nchans
             ans(i,kchan)=old_weight*ans(i,kchan)+new_weight*vtot(i,kchan)
             ! Every channel uses the weights of the total; the weights
             ! are fixed, so the variances simply add.
             unc(i,kchan)=sqrt((old_weight*unc(i,kchan))**2+(new_weight*etot(i,kchan))**2)
             if (etot(i,kchan).gt.0d0) chi2(i,kchan)= &
                  chi2(i,kchan)+(vtot(i,kchan)-ans(i,kchan))**2/etot(i,kchan)**2
          enddo
          included_points(i)=included_points(i)+iteration_points(i)
       enddo
       ans_chan(0:nchans)=ans(1,0:nchans)
       write (*,'(a,1x,e10.4)') 'Chi^2=',(vtot(1,0)-ans(1,0))**2/etot(1,0)**2
    else
       do kchan=nchans,0,-1 ! go backwards so that kchan=0 goes last
                            ! (this makes sure central value is correctly updated).
          do i=1,nintegrals
             if (i.ne.1 .and. (etot(i,0).eq.0d0 .or. iteration_weight_unc(i).eq.0d0)) then
                continue ! do not do anything
             else
                old_weight=etot(i,0)/(iteration_weight_unc(i)+etot(i,0))
                new_weight=iteration_weight_unc(i)/(iteration_weight_unc(i)+etot(i,0))
                ans(i,kchan)=(ans(i,kchan)/iteration_weight_unc(i)+vtot(i,kchan)/etot(i,0)) &
                     /(1d0/iteration_weight_unc(i)+1d0/etot(i,0))
                ! Every channel uses the total-integral weights. Propagate
                ! its variance with those same weights, including zero
                ! channel errors; the total retains its own covariance.
                ! As for HwU, this treats the estimated weights as fixed.
                unc(i,kchan)=sqrt((old_weight*unc(i,kchan))**2+(new_weight*etot(i,kchan))**2)
                if (kchan.eq.0) iteration_weight_unc(i)= &
                     1d0/sqrt(1d0/iteration_weight_unc(i)**2+1d0/etot(i,0)**2)
                if (etot(i,kchan).gt.0d0) chi2(i,kchan)= &
                     chi2(i,kchan)+(vtot(i,kchan)-ans(i,kchan))**2/etot(i,kchan)**2
             endif
          enddo
          ans_chan(kchan)=ans(1,kchan)
       enddo
       write (*,'(a,1x,e10.4)') 'Chi^2=',(vtot(1,0)-ans(1,0))**2/etot(1,0)**2
    endif
    nit_included=nit_included+1
    call print_results_accumulated
    cross_section=ans(1,0)
  end subroutine combine_iterations

  subroutine print_results_accumulated
    implicit none
    integer i
    double precision, dimension(nintegrals) :: efrac
    do i=1,nintegrals
       if (ans(i,0).ne.0d0) then
          efrac(i)=abs(unc(i,0)/ans(i,0))
       else
          efrac(i)=0d0
       endif
       if (ans(i,0).ne.0d0 .and. unc(i,0).ne.0d0) then
          write(*,'(a,1x,e10.4,1x,a,1x,e10.4,1x,a,1x,f7.3,1x,a)')  &
               'accumulated results '//title(i)//' =',ans(i,0),' +/- ',unc(i,0) ,' (',efrac(i)*100d0,'%)'
       endif
    enddo
    if (nit_included.le.1) then
       write (*,'(a,1x,e10.4)') 'accumulated result Chi^2 per DoF =',0d0
    else
       write (*,'(a,1x,e10.4)') 'accumulated result Chi^2 per DoF =',chi2(1,0)/dble(nit_included-1)
    endif
  end subroutine print_results_accumulated

 
  subroutine check_fractional_uncertainty(efrac)
    implicit none
    double precision, dimension(nintegrals) :: efrac
    logical, save :: bad_iteration=.false.
    integer iappl
    common /for_applgrid/ iappl
! If there was a large fluctation in this iteration, be careful with
! including it in the accumulated results and plots.
    if (efrac(1).gt.0.3d0 .and. iappl.eq.0 .and. nit.gt.3) then
! Do not include the results in the plots
       if (fixed_order) call accum(.false.)
       if (fixed_order) call HwU_accum_iter(.false.,ntotcalls(1),HwU_values)
! Do not include the results in the updating of the grids.
       write (*,*) 'Large fluctuation ( >30 % ). Not including iteration in results.'
! empty the accumulated results in the MC over integers
       call empty_MC_integer
! empty the accumulated results for the MINT grids (Cannot really
! skip the increase of the upper bounding envelope. So, simply
! continue here. Note that no matter how large the integrand for the
! PS point, the upper bounding envelope is at most increased by a
! factor 2, so this should be fine).
       reset=.true.
! double the number of points for the next iteration
       if (double_events) ncalls0=ncalls0*2
       if (bad_iteration .and. imode.eq.0 .and. double_events) then
! 2nd bad iteration is a row. Reset grids
          write (*,*)'2nd bad iteration in a row. Resetting grids and starting from scratch...'
          if (double_events) then
             if (imode.eq.0) nint_used=min_inter ! reset number of intervals
             ncalls0=ncalls0/8   ! Start with larger number
          endif
          call reset_mint_grids
          call reset_MC_grid  ! reset the grid for the integers
          if (fixed_order) call initplot  ! Also reset all the plots
          call setup_common
          bad_iteration=.false.
       else
          bad_iteration=.true.
       endif
    else
       bad_iteration=.false.
    endif
  end subroutine check_fractional_uncertainty

  

  subroutine print_results_current_iteration(efrac)
    implicit none
    integer :: i
    double precision, dimension(nintegrals) :: efrac
    do i=1,nintegrals
       if (vtot(i,0).ne.0d0 .and. etot(i,0).ne.0d0) then
          write(*,'(a,1x,e10.4,1x,a,1x,e10.4,1x,a,1x,f7.3,1x,a)') &
               title(i)//' =',vtot(i,0),' +/- ',etot(i,0),' (',efrac(i)*100d0 ,'%)'
       endif
    enddo
  end subroutine print_results_current_iteration

  subroutine compute_fractional_uncertainty(efrac)
    implicit none
    integer :: i
    double precision, dimension(nintegrals) :: efrac
    do i=1,nintegrals
       if (vtot(i,0).ne.0d0) then
          efrac(i)=abs(etot(i,0)/vtot(i,0))
       else
          efrac(i)=0d0
       endif
    enddo
  end subroutine compute_fractional_uncertainty
  
  subroutine combine_results_channels
    implicit none
    integer :: kchan
    vtot(1:nintegrals,0)=sum(vtot(1:nintegrals,1:nchans),dim=2)
    etot(1:nintegrals,0)=sum(etot(1:nintegrals,1:nchans),dim=2)
    iteration_points(1:nintegrals)=dble(ntotcalls(1:nintegrals))
    do kchan=0,nchans
       vtot(1:nintegrals,kchan)=vtot(1:nintegrals,kchan)/dble(ntotcalls(1:nintegrals))
       etot(1:nintegrals,kchan)=etot(1:nintegrals,kchan)/dble(ntotcalls(1:nintegrals))
       etot(1:nintegrals,kchan)=sqrt(abs(etot(1:nintegrals,kchan)-vtot(1:nintegrals,kchan)**2)  &
                                /dble(ntotcalls(1:nintegrals)))
    enddo
  end subroutine combine_results_channels
  
  subroutine check_for_special_channels_loop(channel_loop_done)
    implicit none
    logical, intent(out) :: channel_loop_done
    integer :: kchan
    do kchan=nchans,1,-1
       if (ans_chan(kchan).eq.1d0) then
! results of the current channel
          vtot(1:nintegrals,kchan)=vtot(1:nintegrals,kchan)/dble(ntotcalls(1:nintegrals))
          etot(1:nintegrals,kchan)=etot(1:nintegrals,kchan)/dble(ntotcalls(1:nintegrals))
          etot(1:nintegrals,kchan)=sqrt(abs(etot(1:nintegrals,kchan)-vtot(1:nintegrals,kchan)**2)  &
                                   /dble(ntotcalls(1:nintegrals)))
          if (kchan.eq.nchans) then
! done all channels
             channel_loop_done=.true.
             return
          endif
! prepare for the next channel
          ans_chan(kchan)=0d0
          ans_chan(kchan+1)=1d0
          special_loop_points(1:nintegrals)=special_loop_points(1:nintegrals) &
               +dble(ntotcalls(1:nintegrals))
          ntotcalls(1:nintegrals)=0
          non_zero_point(1:nintegrals)=0
          pass_cuts_point=0
          kpoint_iter=0
          channel_loop_done=.false.
          return
       endif
    enddo
    error stop 'Missing active channel in initial MINT channel loop'
  end subroutine check_for_special_channels_loop

  subroutine combine_results_channels_special_loop
    implicit none
! set the total result for the first iteration to the sum over all the channels
    vtot(1:nintegrals,0)=sum(vtot(1:nintegrals,1:nchans),dim=2)
    etot(1:nintegrals,0)=sum(etot(1:nintegrals,1:nchans)**2,dim=2)
    etot(1:nintegrals,0)=sqrt(etot(1:nintegrals,0))
! points of all the channels of this iteration (the last one is still in ntotcalls)
    iteration_points(1:nintegrals)=special_loop_points(1:nintegrals) &
         +dble(ntotcalls(1:nintegrals))
    special_loop_points(1:nintegrals)=0d0
    ncalls0=ncalls0*nchans
    initial_channel_scan_pending=.false.
  end subroutine combine_results_channels_special_loop
  

  subroutine get_amount_of_points(enough_points)
    ! fill the ntotcalls() array with the total number of calls used
    ! and check if this is enough for this iteration.
    implicit none
    logical :: enough_points
    integer :: i
    do i=1,nintegrals
! Number of phase-space points used
       ntotcalls(i)=ncalls*kpoint_iter
! Special for the computation of the 'computed virtual'
       if (i.eq.4 .and. non_zero_point(i).ne.0 ) &
            ntotcalls(i) = non_zero_point(i)
    enddo
    
    if (.not.double_events) then
! If not doubling the number of events for each iteration, nothing
! needs to be done here.
       enough_points=.true.
       return
    endif
    if (pass_cuts_point.lt.25) then
! Not enough points have passed to cuts to get a reliable estimate
       if (ntotcalls(1).gt.max_points) then
! tried many points already. Need to crash. 
          write (*,*) 'ERROR: NOT ENOUGH POINTS PASS THE CUTS. ' // &
               'RESULTS CANNOT BE TRUSTED. ' // &
               'LOOSEN THE GENERATION CUTS, OR ADAPT SET_TAU_MIN()' // &
               ' IN SETCUTS.F ACCORDINGLY.'
          stop 1
       else
          enough_points=.false.
          return
       endif
    endif
    if (non_zero_point(1).lt.int(0.99*ncalls)) then
! Not enough (non-zero) points have been generated
       if ( pass_cuts_point.gt.ncalls .and. &
            non_zero_point(1).lt.2) then
! Many points passed the cuts, but less than 2 non-zero integrand
! values: must be that the PDFs or the matrix elements (e.g. coupling
! constants) are numerically zero. End the run gracefully
          if (nit.gt.1 .or. imode.ne.0) then
             write (*,*) 'THE INTEGRAL APPEARS TO BE ZERO: END THE RUN GRACEFULLY.'
             write (*,*) 'TRIED',ntotcalls(1),'PS POINTS AND ONLY '  &
                  ,non_zero_point(1),' GAVE A NON-ZERO INTEGRAND.'
             call close_run_zero_res
             stop 0
          else
! This is for the special channels loop. Simply assume that the result
! for this channel is zero, and go to the next channel. If all
! channels give a zero result, end the run gracefully.
             vtot(1,ichan)=0d0
             if(ichan.eq.nchans .and. all(vtot(1,1:nchans).eq.0d0) ) then
                write (*,*) 'THE INTEGRAL APPEARS TO BE ZERO: END THE RUN GRACEFULLY.'
                write (*,*) 'TRIED',ntotcalls(1),'PS POINTS AND ONLY '  &
                     ,non_zero_point(1),' GAVE A NON-ZERO INTEGRAND.'
                call close_run_zero_res
                stop 0
             endif
             enough_points=.true.
             return
          endif
       else
          if (ntotcalls(1).lt.max_points) then
             enough_points=.false.
             return
          endif
       endif
    endif
    enough_points=.true.
  end subroutine get_amount_of_points
  
  

  subroutine add_point_to_grids(x)
    implicit none
    integer :: kdim,k_ord_virt,ithree,isix
    double precision, dimension(ndimmax) :: x
    double precision :: virtual,born,ratio
! accumulate the function in xacc(icell(kdim),kdim) to adjust the grid later
    do kdim=1,ndim
       xacc(icell(kdim),kdim,ichan) = xacc(icell(kdim),kdim,ichan) + f(1)
    enddo
! Set the Born contribution (to compute the average_virtual) to zero if
! the virtual was not computed for this phase-space point. Compensate by
! including the virtual_fraction.
    do k_ord_virt=0,n_ord_virt
       if (k_ord_virt.eq.0) then
          ithree=3
          isix=6
       else
          ithree=2*k_ord_virt+5
          isix=2*k_ord_virt+6
       endif
       if (f(ithree).ne.0d0.or.(vs_vcomp.and.f(isix).ne.0d0)) then
          born=f(isix)
          ! Undo the actual surrogate used for this point so the fallback
          ! continues learning the exact virtual alongside the fit.
          if (vs_ratio_set) then
             ratio=vs_ratio
          elseif (use_poly_virtual) then
             ratio=polyfit(k_ord_virt)
          else
             ratio=average_virtual(k_ord_virt,ichan)
          endif
          virtual=f(ithree)*virtual_fraction(ichan)+ratio*born
          if (use_poly_virtual) then
             call add_point_polyfit(ichan,k_ord_virt,x(1:ndim-3), &
                  virtual/born,born/wgt_mult)
          else
             call fill_ave_virt(x,k_ord_virt,virtual,born)
          endif
       else
          f(isix)=0d0
       endif
    enddo
  end subroutine add_point_to_grids

  subroutine add_point_to_bounding_envelope
    implicit none
    integer :: kdim,k_ord_virt,ithree,isix
    double precision :: prod
! update the upper bounding envelope total rate
    prod=1d0
    do kdim=1,ndim
       prod=prod*ymax(ncell(kdim),kdim,ichan)
    enddo
    prod=(f(1)+envelope_padding)/prod
    if (prod.gt.1d0) then
! Weight for this PS point is larger than current upper bound. Increase
! the bound so that it is equal to the current max weight.  If the new
! point is more than twice as large as current upper bound, increase
! bound by factor 2 only to prevent a single unstable points to
! completely screw up the efficiency
       prod=min(2d0,prod)
       prod=prod**(1d0/dble(ndim))
       do kdim=1,ndim
          ymax(ncell(kdim),kdim,ichan)=ymax(ncell(kdim),kdim,ichan)*prod
       enddo
    endif
! Update the upper bounding envelope virtual. Do not include the
! enhancement due to the virtual_fraction. (And again limit by factor 2
! at most).
    if(ymax_virt(ichan).gt.0d0)then
       if (f(5)*virtual_fraction(ichan).gt.ymax_virt(ichan)) &
            ymax_virt(ichan) = min(f(5)*virtual_fraction(ichan),ymax_virt(ichan)*2d0)
    endif
! for consistent printing in the log files (in particular when doing LO
! runs), set also f(6) to zero when imode.eq.1 and the virtuals are not
! included.
    do k_ord_virt=0,n_ord_virt
       if (k_ord_virt.eq.0) then
          ithree=3
          isix=6
       else
          ithree=2*k_ord_virt+5
          isix=2*k_ord_virt+6
       endif
       if (f(ithree).eq.0) f(isix)=0d0
    enddo
  end subroutine add_point_to_bounding_envelope
     
  subroutine allocate_cell_vec(vector_size)
    implicit none
    integer :: vector_size
    if (allocated(icell_vec)) then
       if (size(icell_vec,2).ge.vector_size) return
       deallocate(icell_vec,ncell_vec,rand_vec)
    endif
    allocate(icell_vec(ndimmax,vector_size),ncell_vec(ndimmax,vector_size))
    allocate(rand_vec(ndimmax,vector_size))
  end subroutine allocate_cell_vec

  subroutine save_cells(ivec)
    implicit none
    integer :: ivec
    icell_vec(:,ivec)=icell(:)
    ncell_vec(:,ivec)=ncell(:)
    rand_vec(:,ivec)=rand(:)
  end subroutine save_cells

  subroutine restore_cells(ivec)
    implicit none
    integer :: ivec
    icell(:)=icell_vec(:,ivec)
    ncell(:)=ncell_vec(:,ivec)
    rand(:)=rand_vec(:,ivec)
  end subroutine restore_cells
  subroutine bootstrap_virtual_envelopes
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    implicit none
    integer :: kchan
    double precision :: candidate
    ! A zero step-zero estimate cannot grow through the factor-two cap.
    ! Seed from an accepted iteration's mean, never from a single point.
    ! This is only needed while setting up the unweighting envelopes.
    ! f(5)=|V|/virtual_fraction on that fraction of the points and zero
    ! elsewhere, so its mean already excludes the enhancement. This is
    ! the same seed as ans(5) in reset_upper_bounding_envelope.
    if(imode.ne.1)return
    do kchan=1,nchans
       if(ymax_virt(kchan).ne.0d0)cycle
       candidate=vtot(5,kchan)
       if(.not.ieee_is_finite(candidate))cycle
       if(candidate.gt.0d0)ymax_virt(kchan)=candidate
    enddo
  end subroutine bootstrap_virtual_envelopes

  subroutine accumulate_the_point(x)
    implicit none
    integer :: i
    double precision :: channel_weight
    double precision, dimension(ndimmax) :: x
    if (fixed_order.and.nchans.gt.1) then
! Remove the channel-selection compensation and split-job normalization.
! The second moment of this conditional weight determines the optimal
! random-channel probabilities. Count rejected/zero points as well.
       channel_weight=f(1)*vol_chan/wgt_mult
       channel_squares(ichan)=channel_squares(ichan)+channel_weight**2
       channel_calls(ichan)=channel_calls(ichan)+1
    endif
    if(imode.eq.0) then
       call add_point_to_grids(x)
    else
       call add_point_to_bounding_envelope
    endif
    do i=1,nintegrals
       if (f(i).ne.0d0) non_zero_point(i)=non_zero_point(i)+1
    enddo
    if (pass_cuts_check) pass_cuts_point=pass_cuts_point+1
    ! Passive weights use the exact integration measure, including zeros.
    if (fx_passive_unit/=-1) write(fx_passive_unit,'(3(i0,1x),20(es26.17e3,1x))') &
         nit,kpoint_iter,ichan,f(1:2),fx_passive
! Add the PS point to the result of this iteration
    vtot(1:nintegrals,ichan)=vtot(1:nintegrals,ichan)+f(1:nintegrals)
    etot(1:nintegrals,ichan)=etot(1:nintegrals,ichan)+f(1:nintegrals)**2
! Accumulate the points in the HwU histograms    
    if (f(1).ne.0d0) call HwU_add_points
  end subroutine accumulate_the_point

  
  subroutine compute_integrand(fun,x,vol)
    use mc_decision_ledger, only: decision_context,current_draw,stage_physics,stage_closing
    implicit none
    integer :: ifirst,iret,fold
    integer, dimension(ndimmax) :: kfold
    double precision :: dummy,vol
    double precision, dimension(nintegrals) :: f1
    double precision, dimension(ndimmax) :: x
    double precision, external :: fun
    envelope_padding=0d0
    ! Select once per complete point; never consume physics random numbers.
    call timing_begin_point()
    ! contribution to integral
    ifirst=0
    fold=1
    if(imode.eq.0) then
       if (.not.fixed_order) call decision_context(current_draw,fold,stage_physics)
       dummy=fun(x,vol,ifirst,f1)
       if (.not.fixed_order) then
          call decision_context(current_draw,fold,stage_closing)
          dummy=fun(x,vol,2,f1)
       endif
       f(1:nintegrals)=f1(1:nintegrals)
    else
       f(1:nintegrals)=0d0
       kfold(1:ndim)=1
1      continue
       ! this accumulated value will not be used
       if (.not.fixed_order) call decision_context(current_draw,fold,stage_physics)
       dummy=fun(x,vol,ifirst,f1)
       ifirst=1
       call nextlexi(ifold,kfold,iret)
       if(iret.eq.0) then
          call get_random_x_next_fold(x,vol,kfold)
          fold=fold+1
          goto 1
       endif
       !closing call: accumulated value with correct sign
       ifirst=2
       if (.not.fixed_order) call decision_context(current_draw,fold,stage_closing)
       dummy=fun(x,vol,ifirst,f1)
       f(1:nintegrals)=f1(1:nintegrals)
    endif
    call timing_end_point()
  end subroutine compute_integrand

  
  subroutine compute_integrand_vec(fun)
    use driver_vec
    implicit none
    integer :: ifirst,iret
    integer, dimension(ndimmax) :: kfold
    double precision :: dummy,vol
    double precision, dimension(nintegrals) :: f1
    double precision, dimension(ndimmax) :: x
    double precision, external :: fun
    integer :: ivec, vector_size
    ! Sample one vector page as compute_integrand samples one point, so the
    ! category timings of batched fixed-order runs are filled too.
    call timing_begin_point()
    ! contribution to integral
    ifirst=0
    vector_size = driver_active_size
    if(vector_size.eq.0) then
         write(*,*) 'ERROR: driver_vector_size not set in compute_integrand_vec'
         stop 1
    endif
    if(imode.eq.0) then
       dummy=fun(ifirst)
       if (.not. fixed_order) dummy=fun(2)
       f(1:nintegrals)=f_vec(1:nintegrals,1)
    else
       f(1:nintegrals)=0d0
       f_vec(1:nintegrals,1:vector_size)=0d0
       kfold(1:ndim)=1
1      continue
       ! this accumulated value will not be used
       dummy=fun(ifirst)
       ifirst=1
       call nextlexi(ifold,kfold,iret)
       if(iret.eq.0) then
          do ivec=1,vector_size
            x(:) = x_mint_vec(:,ivec)
            vol = vegas_wgt_vec(ivec)
            call restore_cells(ivec)
            call get_random_x_next_fold(x,vol,kfold)
            call save_cells(ivec)
            x_mint_vec(:,ivec) = x(:)
            vegas_wgt_vec(ivec) = vol
          enddo
          goto 1
       endif
       !closing call: accumulated value with correct sign
       ifirst=2
       dummy=fun(2)
       f(1:nintegrals)=f_vec(1:nintegrals,1)
    endif
    call timing_end_point()
  end subroutine compute_integrand_vec
  subroutine get_mint_wgt(x,vol)
    ! Given a random point x, compute the corresponding wgt from the
    ! importance sampling accompanying that point.
    implicit none
    double precision, dimension(ndimmax),intent(in) :: x
    double precision,intent(out) :: vol
    integer :: kdim,icell
    double precision :: dx
    ! This assumes we are in channel 'ichan'
    vol=1d0/vol_chan * wgt_mult
    do kdim=1,ndim
       ! determine the cell
       icell=1
       do while (xgrid(icell,kdim,ichan).lt.x(kdim))
          icell=icell+1
       enddo
       ! compute wgt
       dx=xgrid(icell,kdim,ichan)-xgrid(icell-1,kdim,ichan)
       vol=vol*dx*nint_used/ifold(kdim)
    enddo
  end subroutine get_mint_wgt
  
  subroutine get_random_x(x,vol,kfold)
    implicit none
    integer :: kdim,k_ord_virt,nintcurr,jlattice
    integer :: rule,npts,repeats,delta,stride(3)
    integer, dimension(ndimmax) :: kfold
    double precision :: vol,dx,u,t
    double precision, dimension(ndimmax) :: x
    logical :: lattice
!    call get_channel
! find random x, and its random cell
    do kdim=1,ndim
! if(even_rn), we should compute the ncell and the rand from the ran3()
       if (even_rn) then
          rand(kdim)=ran3(even_rn)
          ncell(kdim)= min(int(rand(kdim)*nint_used)+1,nint_used)
          rand(kdim)=rand(kdim)*nint_used-(ncell(kdim)-1)
       else
          ncell(kdim)=min(int(nint_used/ifold(kdim)*ran3(even_rn))+1,nint_used/ifold(kdim))
          rand(kdim)=ran3(even_rn)
       endif
    enddo
    kfold(1:ndim)=1
    entry get_random_x_next_fold(x,vol,kfold)
    vol=1d0/vol_chan * wgt_mult
    lattice=deltar_lattice_on()
    jlattice=0
    if (lattice) then
       rule=deltar_lattice_rule(ifold(ndim-2:ndim))
       npts=product(ifold(ndim-2:ndim))
       repeats=npts/deltar_lattice_cells
       stride=[1,ifold(ndim-2),ifold(ndim-2)*ifold(ndim-1)]
       jlattice=dot_product(kfold(ndim-2:ndim)-1,stride)
    endif
! convert 'flat x' ('rand') to 'vegas x' ('x') and include jacobian ('vol')
    do kdim=1,ndim
       nintcurr=nint_used/ifold(kdim)
       if (lattice.and.kdim>ndim-3) then
! Keep the original MINT envelope indexed by ncell. Translate the flat
! coordinate by j*g/N on the unit torus before applying the VEGAS map.
! Split the translation into whole cells and a dyadic phase so that the
! 32-point case keeps its original arithmetic. The Jacobian below uses
! the cell actually visited and the full product of 1/ifold is 1/N.
          t=(ncell(kdim)-1+rand(kdim))*ifold(kdim)
          delta=modulo(deltar_lattice_generator(kdim+3-ndim,rule)*jlattice,npts)
          icell(kdim)=1+modulo(int(t)+delta/repeats,deltar_lattice_cells)
          u=(t-int(t))+dble(mod(delta,repeats))/repeats
          if (u>=1d0) then
             icell(kdim)=1+mod(icell(kdim),deltar_lattice_cells)
             u=u-1d0
          endif
       else
          icell(kdim)=ncell(kdim)+(kfold(kdim)-1)*nintcurr
          u=rand(kdim)
       endif
       dx=xgrid(icell(kdim),kdim,ichan)-xgrid(icell(kdim)-1,kdim,ichan)
       vol=vol*dx*nintcurr
       x(kdim)=xgrid(icell(kdim)-1,kdim,ichan)+u*dx
       if(imode.eq.0.and..not.born_spread_calibrating) &
            nhits(icell(kdim),kdim,ichan)= &
            nhits(icell(kdim),kdim,ichan)+1
    enddo
    do k_ord_virt=0,n_ord_virt
       if (use_poly_virtual) then
          call get_polyfit(ichan,k_ord_virt,x(1:ndim-3),polyfit(k_ord_virt))
       else
          call get_ave_virt(x,k_ord_virt)
       endif
    enddo
  end subroutine get_random_x

  function deltar_lattice_rule(folds) result(rule)
    implicit none
    integer, intent(in) :: folds(3)
    integer :: rule
    do rule=1,size(deltar_lattice_folds,2)
       if (all(folds==deltar_lattice_folds(:,rule))) return
    enddo
    rule=0
  end function deltar_lattice_rule

  logical function deltar_lattice_on()
! Apply only in MINT steps 1 and 2 of mode 3. Step 0, fixed order and
! other modes retain ordinary folding. Only radiation variables fold.
    implicit none
    integer :: deltar_mode
    logical :: deltar_lattice
    common /c_deltar_mode/ deltar_mode
    common /c_deltar_lattice/ deltar_lattice
    deltar_lattice_on=deltar_mode==3.and.deltar_lattice.and.imode>=1.and..not.fixed_order
    if (.not.deltar_lattice_on) return
    if (ndim<3) error stop 'DeltaR lattice: needs the three radiation variables'
    if (MCSFoldCopies/=1.or.nint_used/=deltar_lattice_cells.or.even_rn.or. &
         deltar_lattice_rule(ifold(ndim-2:ndim))==0.or.any(ifold(1:ndim-3)/=1)) then
       write(*,*) 'ERROR: deltar_lattice needs folds 4 4 2, 4 4 4, 8 4 4 or 8 8 4, MCSFoldCopies=1 and', &
            deltar_lattice_cells,' grid intervals; found folds',ifold(ndim-2:ndim), &
            ' MCSFoldCopies',MCSFoldCopies,' intervals',nint_used
       error stop 'DeltaR lattice: unsupported folds, MCSFoldCopies or grid'
    endif
  end function deltar_lattice_on
  

  subroutine start_iteration
    implicit none
    call write_channel_info
    nit=nit+1
    write (*,*) '------- iteration',nit
    call check_evenly_random_numbers
    if (imode.eq.0) then
       call reset_accumulated_grids_for_updating
    else
       ! Start MINT1 with a fresh iteration-rejection flag.
       reset=.false.
    endif
    vtot(1:nintegrals,0:nchans)=0d0
    etot(1:nintegrals,0:nchans)=0d0
    kpoint_iter=0
    non_zero_point(1:nintegrals)=0
    pass_cuts_point=0
    channel_squares=0d0
    channel_calls=0
  end subroutine start_iteration

  subroutine reset_accumulated_grids_for_updating
    implicit none
    integer :: kchan
    do kchan=1,nchans
       ! only reset if grids were updated (or there is a forced reset)
       if (regridded(kchan).or.reset) then
          if (regridded(kchan) .and. .not. reset) then
             ! set nhits_in_grids equal to the number of points used for the last update
             nhits_in_grids(kchan)=sum(nhits(1:nint_used,1,kchan),dim=1)
          elseif (regridded(kchan) .and. reset) then
             nhits_in_grids(kchan)=0
          endif
          xacc(0:nint_used,1:ndim,kchan)=0d0
          nhits(1:nint_used,1:ndim,kchan)=0
       endif
    enddo
    reset=.false.
  end subroutine reset_accumulated_grids_for_updating

  subroutine check_evenly_random_numbers
    implicit none
    if (even_rn .and. ncalls.ne.ncalls0) then
       ! Uses more evenly distributed random numbers. This overwrites
       ! the number of calls
       call initialize_even_random_numbers
       write (*,*) 'Update # PS points (even_rn): ',ncalls0,' --> ',ncalls
    elseif (ncalls0.ne.ncalls) then
       ncalls=ncalls0
       write (*,*) 'Update # PS points: ',ncalls0,' --> ',ncalls
    endif
    npoints=ncalls
  end subroutine check_evenly_random_numbers

  subroutine finalise_mint
    implicit none
    integer :: kchan
    call write_channel_info
    if (nit_included.ge.2) then
       chi2(1,0:nchans)=chi2(1,0:nchans)/dble(nit_included-1)
    else
       chi2(1,0:nchans)=0d0
    endif
    write (*,*) '-------'
    ncalls0=ncalls*kpoint_iter ! return number of points used
    if (double_events) then
       itmax=2
    else
       itmax=nit_included
    endif
    cross_section=ans(2,0)
    do kchan=1,nchans
       if (regridded(kchan)) then
       ! set equal to number of points used for the last update
          nhits_in_grids(kchan)=sum(nhits(1:nint_used,1,kchan),dim=1) 
       endif
    enddo
    call write_grids_to_file
    call write_results
  end subroutine finalise_mint

  subroutine write_results
    implicit none
    integer :: kchan
    if (fixed_order) then
       write(*,*)'Final result [ABS]:',ans(1,0),' +/-',unc(1,0)
       write(*,*)'Final result:',ans(2,0),' +/-',unc(2,0)
       write(*,*)'chi**2 per D.o.F.:',chi2(1,0)
       open(unit=58,file='results.dat',status='unknown')
       do kchan=0,nchans
          write(58,*) ans(1,kchan),unc(2,kchan),0d0,0,0,0,0,0d0,0d0,ans(2,kchan)
       enddo
       close(58)
    else
       if (imode.eq.0) then
          open(unit=58,file='res_0',status='unknown')
          write(58,*)'Final result [ABS]:',ans(1,1),' +/-',unc(1,1)
          write(58,*)'Final result:',ans(2,1),' +/-',unc(2,1)
          close(58)
          write(*,*)'Final result [ABS]:',ans(1,1),' +/-',unc(1,1)
          write(*,*)'Final result:',ans(2,1),' +/-',unc(2,1)
          write(*,*)'chi**2 per D.o.F.:',chi2(1,1)
       elseif (imode.eq.1) then
! If integrating the virtuals alone, we include the virtuals in
! ans(1). Therefore, no need to have them in ans(5) and we have to set
! them to zero.
          if (only_virt) then
             ans(3,1)=0d0 ! virtual Xsec
             ans(5,1)=0d0 ! ABS virtual Xsec
          endif
          open(unit=58,file='res_1',status='unknown')
          write(58,*)'Final result [ABS]:',ans(1,1)+ans(5,1),' +/-',sqrt(unc(1,1)**2+unc(5,1)**2)
          write(58,*)'Final result:',ans(2,1),' +/-',unc(2,1)
          close(58)
          write(*,*)'Final result [ABS]:',ans(1,1)+ans(5,1),' +/-',sqrt(unc(1,1)**2+unc(5,1)**2)
          write(*,*)'Final result:',ans(2,1),' +/-',unc(2,1)
          write(*,*)'chi**2 per D.o.F.:',chi2(1,1)
          open(unit=58,file='results.dat',status='unknown')
          write(58,*)ans(1,1)+ans(5,1),unc(2,1),0d0,0,0,0,0,0d0,0d0,ans(2,1) 
          close(58)
       else
          continue
       endif
    endif
  end subroutine write_results
  
  subroutine write_channel_info
    implicit none
    integer :: kchan,np
    do kchan=1,nchans
       np=sum(nhits(1:nint_used,1,kchan))
       write (*,250) 'channel',kchan,':',iconfigs(kchan) &
            ,regridded(kchan),np,nhits_in_grids(kchan)   &
            ,ans_chan(kchan),ans(2,kchan),virtual_fraction(kchan)
    enddo
    if (fixed_order.and.nchans.gt.1) &
         write (*,*) 'Channel sampling probabilities:',channel_probability(1:nchans)
    call flush(6)
    return
250 format(a7,i5,1x,a1,1x,i5,1x,l,1x,i8,1x,i8,2x,e10.4,2x,e10.4,2x,e10.4)
  end subroutine write_channel_info
  

  function s_copy_marker() result(values)
    integer :: values(4)
    ! ifold contains the expanded energy fold count during steps 1 and 2.
    values=[MCSFoldCopies,ifold(ndim-2)/MCSFoldCopies,ifold(ndim-1),ifold(ndim)]
  end function s_copy_marker

  subroutine setup_imode_1
    implicit none
    even_rn=.false.
    min_it=min_it1
    call reset_upper_bounding_envelope
    ans_chan(1:nchans)=ans(1,1:nchans)
    ans_chan(0)=sum(ans(1,1:nchans))
  end subroutine setup_imode_1

  subroutine reset_upper_bounding_envelope
    implicit none
    integer :: kdim,kint,nintcurr,nintcurr_virt
    do kdim=1,ndim
       nintcurr=nint_used/ifold(kdim)
       nintcurr_virt=nint_used_virt/ifold(kdim)
       if(nintcurr*ifold(kdim).ne.nint_used .or. &
            nintcurr_virt*ifold(kdim).ne.nint_used_virt) then
          write(*,*) 'mint: the values in the ifold array should be divisors of', &
               nint_used,'and',nint_used_virt
          stop 1
       endif
       do kint=1,nintcurr
          ymax(kint,kdim,1:nchans)=ans(1,1:nchans)**(1d0/ndim)
       enddo
    enddo
    ymax_virt(1:nchans)=ans(5,1:nchans)
  end subroutine reset_upper_bounding_envelope
  
  subroutine setup_imode_m1
    implicit none
    even_rn=.true.
    imode=0
    min_it=min_it0
    ans_chan(1:nchans)=ans(1,1:nchans)
    ans_chan(0)=sum(ans(1,1:nchans))
  end subroutine setup_imode_m1
  
  subroutine setup_imode_0
    implicit none
    even_rn=.true.
    min_it=min_it0
    call reset_mint_grids
  end subroutine setup_imode_0

  subroutine reset_mint_grids
    implicit none
    integer :: kint
    call vs_reset
    do kint=0,nint_used
       xgrid(kint,1:ndim,1:nchans)=dble(kint)/nint_used
    enddo
    nhits(1:nint_used,1:ndim,1:nchans)=0
    regridded(1:nchans)=.true.
    nhits_in_grids(1:nchans)=0
    if (use_poly_virtual) then
       call init_polyfit(ndim-3,nchans,n_ord_virt,1000)
    else
       call init_ave_virt
    endif
    virtual_fraction(1:nchans)=max(virt_fraction,min_virt_fraction)
    average_virtual(0:n_ave_virt,1:nchans)=0d0
    ans_chan(0:nchans)=0d0
    initial_channel_scan_pending=double_events
    if (double_events) then
       ! when double events, start with the very first channel only. For the
       ! first iteration, we compute each channel separately.
       ans_chan(0)=1d0
       ans_chan(1)=1d0
       ncalls0=ncalls0/nchans
    endif
  end subroutine reset_mint_grids
  
  subroutine setup_common
    implicit none
    nit=0
    nit_included=0
    ans(1:nintegrals,0:nchans)=0d0
    unc(1:nintegrals,0:nchans)=0d0
    iteration_weight_unc=0d0
    iteration_points=0d0
    included_points=0d0
    special_loop_points=0d0
    chi2(1:nintegrals,0:nchans)=0d0
    ans3(1:nintegrals,1:3)=0d0
    unc3(1:nintegrals,1:3)=0d0
    npt3(1:nintegrals,1:3)=0d0
    ans_l3(1:nintegrals)=0d0
    unc_l3(1:nintegrals)=0d0
    chi2_l3(1:nintegrals)=0d0
    vtot(1:nintegrals,0:nchans)=0d0
    etot(1:nintegrals,0:nchans)=0d0
    ntotcalls(1:nintegrals)=0
    non_zero_point(1:nintegrals)=0
    pass_cuts_point=0
    HwU_values(1:2)=0d0
  end subroutine setup_common
  
  
  subroutine write_grids_to_file
! Write the MINT integration grids to file
    implicit none
    integer :: i,j,k,kchan
    integer :: deltar_marker(deltar_marker_len)
    integer :: deltar3_marker(deltar3_marker_len)
    logical :: deltar_active,deltar3_active
    logical :: fxfx_delta
    integer :: fxfx_marker(5)
    common /c_fxfx_delta/ fxfx_delta
    common /c_fxfx_delta_marker/ fxfx_marker
    ! Refuse settings that the IDE 18 schema cannot represent before the
    ! file is truncated, so that earlier grids survive.
    if (imode.ge.1.and..not.fixed_order) call require_valid_deltar3_settings
    open (unit=12,file='mint_grids',status='unknown')
    do kchan=1,nchans
       do j=0,nintervals
          write (12,*) 'AVE',(xgrid(j,i,kchan),i=1,ndim)
       enddo
       if (imode.ge.1) then
          do j=1,nintervals
             write (12,*) 'MAX',(ymax(j,i,kchan),i=1,ndim)
          enddo
       endif
       if (.not.use_poly_virtual) then
          do j=1,nintervals_virt
             do k=0,n_ord_virt
                write (12,*) 'AVE',(ave_virt(j,i,k,kchan),i=1,ndim-3)
             enddo
          enddo
       endif
       if (imode.ge.1) then
          write (12,*) 'MAX',ymax_virt(kchan)
       endif
       write (12,*) 'SUM',(ans(i,kchan),i=1,nintegrals)
       write (12,*) 'QSM',(unc(i,kchan),i=1,nintegrals)
       if (fixed_order.and.nchans.gt.1) then
! Optional trailing fields are ignored by older readers. The moment is
! independent of wgt_mult, so split jobs can pool it using the call count.
          write (12,*) 'SPE',ncalls0,itmax,nhits_in_grids(kchan), &
               channel_moment(kchan),channel_moment_calls(kchan)
       else
          write (12,*) 'SPE',ncalls0,itmax,nhits_in_grids(kchan)
       endif
       write (12,*) 'AVE',virtual_fraction(kchan),average_virtual(0,kchan)
    enddo
    ! Generation must use the same virtual split and H grouping as the
    ! absolute integral. The split-grid combiner preserves these IDE rows.
    ! Legacy grids and the ordinary prescription have no markers.
    if (imode.ge.1.and..not.fixed_order) then
       if (MCVirtualInS) write(12,'(a)') 'IDE 15'
       if (MCSumVirtualHelicities) write(12,'(a)') 'IDE 14'
       if (MCGroupHistoryRows) write(12,'(a)') 'IDE 13'
       if (MCSumHistoryFlows) write(12,'(a)') 'IDE 12'
       if (MCHistoryScaleFolds>1) write(12,'(a,i0)') 'IDE 11 ',MCHistoryScaleFolds
       call deltar_grid_marker(deltar_active,deltar_marker)
       if (deltar_active) write(12,'(a,*(1x,i0))') 'IDE 16',deltar_marker
       if (MCSFoldCopies>1) write(12,'(a,4(1x,i0))') 'IDE 17',s_copy_marker()
       call deltar3_grid_marker(deltar3_active,deltar3_marker)
       if (deltar3_active) write(12,'(a,*(1x,i0))') 'IDE 18',deltar3_marker
       if (deltar3_active.and.hard_marker(1)/=0) then
          write(12,'(a,*(1x,i0))') 'IDE 22',hard_marker
          write(12,'(a,*(1x,i0))') 'IDE 23',hard_counts
       endif
       if (deltar3_active.and.outer_marker(1)/=0) write(12,'(a,*(1x,i0))') 'IDE 20',outer_marker
    endif
    ! Merged methods mark step 0 as well as the envelope.
    ! IDE 19 v7 and IDE 21 v5 also use balanced beam distances.
    ! v8 and v6 distinguish a massive top pair with the same jet
    ! count (IDE 19) or external multiplicity (IDE 21).
    if (fxfx_delta.and..not.fixed_order) write(12,'(a,5(1x,i0))') 'IDE 19',fxfx_marker
    if (native_fxfx_marker(1)/=0) write(12,'(a,4(1x,i0))') 'IDE 21',native_fxfx_marker
    if (use_poly_virtual) call save_polyfit(12)
    if (VirtTrickSurrogate.ge.1) call vs_write_grids(12,nchans)
    close (12)
  end subroutine write_grids_to_file
  
  subroutine read_grids_from_file
! Read the MINT integration grids from file
    implicit none
    integer :: i,j,k,kchan,idum,ios,saved_scale_folds
    integer,dimension(maxchannels) :: points
    integer(kind=8) :: saved_calls
    double precision :: saved_moment
    character(len=3) :: dummy
    character(len=4096) :: marker
    logical :: saved_surrogate,saved_virtual_in_s,saved_hel_sum,saved_group_rows,saved_flow_sum
    logical :: saved_deltar,saved_deltar3
    logical :: fxfx_delta,saved_fxfx_delta
    integer :: fxfx_marker(5),saved_fxfx_marker(5)
    common /c_fxfx_delta/ fxfx_delta
    common /c_fxfx_delta_marker/ fxfx_marker
    integer :: saved_deltar_marker(deltar_marker_len)
    integer :: saved_deltar3_marker(deltar3_marker_len)
    integer :: saved_outer(size(outer_marker))
    integer :: saved_hard(size(hard_marker))
    integer(8) :: saved_counts(3)
    logical :: has_hard,has_counts
    integer :: saved_native_fxfx(size(native_fxfx_marker))
    logical :: has_native_fxfx
    logical :: has_outer
    integer :: saved_copies(4)
    logical :: copy_marker
    character(len=1) :: extra_field
    character(len=512) :: channel_info
    open (unit=12, file='mint_grids',status='old')
    saved_surrogate=.false.
    saved_virtual_in_s=.false.
    saved_hel_sum=.false.
    saved_group_rows=.false.
    saved_flow_sum=.false.
    saved_scale_folds=1
    saved_deltar=.false.
    saved_deltar_marker=0
    saved_deltar3=.false.
    saved_fxfx_delta=.false.
    saved_deltar3_marker=0
    saved_outer=0
    saved_hard=0
    has_hard=.false.
    has_counts=.false.
    saved_native_fxfx=0
    has_native_fxfx=.false.
    has_outer=.false.
    copy_marker=.false.
    saved_copies=0
    call vs_reset
    do
       read(12,'(a)',iostat=ios) marker
       if (ios.lt.0) exit
       if (ios.ne.0) then
          write(*,*) 'ERROR: cannot inspect mint_grids.'
          stop 1
       endif
       marker=adjustl(marker)
       if (marker.eq.'IDE 15') saved_virtual_in_s=.true.
       if (marker.eq.'IDE 14') saved_hel_sum=.true.
       if (marker.eq.'IDE 13') saved_group_rows=.true.
       if (marker.eq.'IDE 12') saved_flow_sum=.true.
       if (marker(1:7).eq.'IDE 11 ') read(marker(8:),*) saved_scale_folds
       if (marker(1:7)=='IDE 17 ') then
          if (copy_marker) error stop 'Duplicate MCSFoldCopies marker in mint_grids'
          copy_marker=.true.
          if (verify(marker(8:),' 0123456789'//achar(9))/=0) error stop 'Malformed MCSFoldCopies (IDE 17) in mint_grids'
          read(marker(8:),*,iostat=ios) saved_copies
          if (ios/=0) error stop 'Malformed MCSFoldCopies (IDE 17) in mint_grids'
          read(marker(8:),*,iostat=ios) saved_copies,extra_field
          if (ios>=0) error stop 'Malformed MCSFoldCopies (IDE 17) in mint_grids'
       endif
       if (marker(1:7).eq.'IDE 16 ') then
          if (saved_deltar) error stop 'mint_grids has more than one DeltaR (IDE 16) row'
          ! Reject list-directed null fields and early termination, as
          ! well as a future grid format with additional settings.
          if (verify(marker(8:),' 0123456789+-'//achar(9))/=0) &
               error stop 'Malformed DeltaR (IDE 16) row in mint_grids, rerun integration'
          read(marker(8:),*,iostat=ios) saved_deltar_marker
          if (ios.ne.0) error stop 'Malformed DeltaR (IDE 16) row in mint_grids, rerun integration'
          read(marker(8:),*,iostat=ios) saved_deltar_marker, extra_field
          if (ios>=0) error stop 'Malformed DeltaR (IDE 16) row in mint_grids, rerun integration'
          saved_deltar=.true.
       endif
       ! Validated at every imode; only generation compares it below.
       if (marker(1:7)=='IDE 18 ') &
            call read_deltar3_grid_marker(marker(8:),saved_deltar3,saved_deltar3_marker)
       if (marker(:6)=='IDE 22') then
          if (has_hard) error stop 'Duplicate hard sum marker in mint_grids'
          has_hard=.true.
          if (marker(7:7)/=' '.or.verify(marker(8:),' 0123456789+-'//achar(9))/=0) &
               error stop 'Malformed hard sum marker (IDE 22) in mint_grids'
          read(marker(8:),*,iostat=ios) saved_hard
          if (ios/=0.or.saved_hard(1)/=1.or.saved_hard(2)/=1.or.any(saved_hard(3:4)<0).or.any(saved_hard(3:4)>2)) &
               error stop 'Invalid hard sum marker (IDE 22) in mint_grids'
          read(marker(8:),*,iostat=ios) saved_hard,extra_field
          if (ios>=0) error stop 'Extra fields in hard sum marker (IDE 22) in mint_grids'
       endif
       if (marker(:6)=='IDE 23') then
          if (has_counts) error stop 'Duplicate hard sum counts in mint_grids'
          has_counts=.true.
          if (marker(7:7)/=' '.or.verify(marker(8:),' 0123456789'//achar(9))/=0) &
               error stop 'Malformed hard sum counts (IDE 23) in mint_grids'
          read(marker(8:),*,iostat=ios) saved_counts
          if (ios/=0) error stop 'Invalid hard sum counts (IDE 23) in mint_grids'
          read(marker(8:),*,iostat=ios) saved_counts,extra_field
          if (ios>=0) error stop 'Extra fields in hard sum counts (IDE 23) in mint_grids'
          if (any(saved_counts(2:3)>0)) write(*,*) 'WARNING: grids of the hard sum with invalid', &
               ' histories or uncovered terms (points, invalid, uncovered):',saved_counts
       endif
       if (marker(:6)=='IDE 20') then
          if (has_outer) error stop 'Duplicate DeltaR outer marker in mint_grids'
          has_outer=.true.
          if (marker(7:7)/=' '.or.verify(marker(8:),' 0123456789+-'//achar(9))/=0) &
               error stop 'Malformed DeltaR outer marker in mint_grids'
          read(marker(8:),*,iostat=ios) saved_outer
          ! Version 1 selects real pass/fail or all S0. Version 2 applies
          ! the outer measurement to both real and Born records.
          ! Version 3 measures the corresponding joint FxFx histories.
          if (ios/=0.or..not.((saved_outer(1)==1.and.saved_outer(2)>=1.and.saved_outer(2)<=3).or. &
               (any(saved_outer(1)==[2,3]).and.any(saved_outer(2)==[4,5])))) &
               error stop 'Invalid DeltaR outer marker in mint_grids'
          read(marker(8:),*,iostat=ios) saved_outer,extra_field
          if (ios>=0) error stop 'Extra fields in DeltaR outer marker in mint_grids'
       endif
       if (marker(:6)=='IDE 19') then
          if (saved_fxfx_delta) error stop 'Duplicate FxFx Delta marker in mint_grids'
          saved_fxfx_delta=.true.
          if (marker(7:7)/=' '.or.verify(marker(8:),' 0123456789+-'//achar(9))/=0) &
               error stop 'Malformed FxFx Delta marker in mint_grids'
          read(marker(8:),*,iostat=ios) saved_fxfx_marker
          if (ios/=0) error stop 'Invalid FxFx Delta marker in mint_grids'
          read(marker(8:),*,iostat=ios) saved_fxfx_marker,extra_field
          if (ios>=0) error stop 'Extra fields in FxFx Delta marker in mint_grids'
       endif
       if (marker(:6)=='IDE 21') then
          if (has_native_fxfx) error stop 'Duplicate conventional FxFx marker in mint_grids'
          has_native_fxfx=.true.
          if (marker(7:7)/=' '.or.verify(marker(8:),' 0123456789+-'//achar(9))/=0) &
               error stop 'Malformed conventional FxFx marker in mint_grids'
          read(marker(8:),*,iostat=ios) saved_native_fxfx
          if (ios/=0) error stop 'Invalid conventional FxFx marker in mint_grids'
          read(marker(8:),*,iostat=ios) saved_native_fxfx,extra_field
          if (ios>=0) error stop 'Extra fields in conventional FxFx marker in mint_grids'
       endif
       if (marker(1:3).eq.'VSU') saved_surrogate=.true.
    enddo
    if ((has_native_fxfx.neqv.(native_fxfx_marker(1)/=0)).or.any(saved_native_fxfx/=native_fxfx_marker)) &
         error stop 'Conventional FxFx support (IDE 21) differs from mint_grids, rerun integration'
    if (saved_fxfx_delta.neqv.(fxfx_delta.and..not.fixed_order)) &
         error stop 'FxFx Delta (IDE 19) differs from mint_grids, rerun integration'
    if (saved_fxfx_delta) then
       if (any(saved_fxfx_marker/=fxfx_marker)) &
            error stop 'FxFx Delta core, mode, multiplicity or jet cut changed since integration'
    endif
    if (imode.eq.2.and..not.fixed_order.and.(saved_virtual_in_s.neqv.MCVirtualInS)) &
         error stop 'MCVirtualInS differs from mint_grids, rerun integration'
    if (imode.eq.2.and..not.fixed_order.and.(saved_hel_sum.neqv.MCSumVirtualHelicities)) &
         error stop 'MCSumVirtualHelicities differs from mint_grids, rerun integration'
    if (imode.eq.2.and..not.fixed_order.and.(saved_group_rows.neqv.MCGroupHistoryRows)) &
         error stop 'MCGroupHistoryRows differs from mint_grids, rerun integration'
    if (imode.eq.2.and..not.fixed_order.and.(saved_flow_sum.neqv.MCSumHistoryFlows)) &
         error stop 'MCSumHistoryFlows differs from mint_grids, rerun integration'
    if (imode==2.and..not.fixed_order.and.saved_scale_folds/=MCHistoryScaleFolds) &
         error stop 'MCHistoryScaleFolds differs from mint_grids, rerun integration'
    ! The mode 3 guard runs first, so that a grid of the other DeltaR
    ! prescription is reported with its IDE 18 reason.
    if ((has_hard.neqv.has_counts).or.(has_hard.neqv.(saved_deltar3.and.saved_deltar3_marker(1)==deltar3_schema_hard))) &
         error stop 'Inconsistent hard sum markers (IDE 18, 22 and 23) in mint_grids'
    if (imode==2.and.any(saved_hard/=hard_marker)) &
         error stop 'hard_law, its survival or its start differ from mint_grids, rerun integration'
    if (imode==2.and..not.fixed_order) &
         call check_deltar3_grid_marker(saved_deltar3,saved_deltar3_marker)
    if (has_outer.and.((saved_outer(1)==3).neqv.saved_fxfx_delta)) &
         error stop 'Invalid DeltaR outer marker for FxFx mode in mint_grids'
    if (imode==2.and.any(saved_outer/=outer_marker)) &
         error stop 'DeltaR outer jet partition differs from mint_grids, rerun integration'
    if (imode==2.and..not.fixed_order) &
         call check_deltar_grid_marker(saved_deltar,saved_deltar_marker)
    if (imode==2.and..not.fixed_order) then
       if (copy_marker.neqv.(MCSFoldCopies>1)) &
            error stop 'MCSFoldCopies differs from mint_grids, rerun integration'
       if (copy_marker) then
          if (any(saved_copies/=s_copy_marker())) &
               error stop 'MCSFoldCopies or folding differs from mint_grids, rerun integration'
       endif
    endif
    rewind(12)
    ans(1,0)=0d0
    unc(1,0)=0d0
    do kchan=1,nchans
       do j=0,nintervals
          read (12,*) dummy,(xgrid(j,i,kchan),i=1,ndim)
       enddo
       if (imode.ge.2) then
          do j=1,nintervals
             read (12,*) dummy,(ymax(j,i,kchan),i=1,ndim)
          enddo
       endif
       if (.not.use_poly_virtual) then
          do j=1,nintervals_virt
             do k=0,n_ord_virt
                read (12,*) dummy,(ave_virt(j,i,k,kchan),i=1,ndim-3)
             enddo
          enddo
       endif
       if (imode.ge.2) then
          read (12,*) dummy,ymax_virt(kchan)
       endif
       read (12,*) dummy,(ans(i,kchan),i=1,nintegrals)
       read (12,*) dummy,(unc(i,kchan),i=1,nintegrals)
       read (12,'(a)') channel_info
       read (channel_info,*) dummy,idum,idum,nhits_in_grids(kchan)
! Legacy grids have no second moment. Their ABS integral supplies the
! initial relative importance; exploration also covers zero estimates.
       channel_moment(kchan)=ans(1,kchan)**2
       channel_moment_calls(kchan)=0
       read (channel_info,*,iostat=ios) dummy,idum,idum,idum,saved_moment,saved_calls
       if (ios.eq.0) then
          channel_moment(kchan)=max(0d0,saved_moment)
          channel_moment_calls(kchan)=max(0_8,saved_calls)
       endif
       read (12,*) dummy,virtual_fraction(kchan),average_virtual(0,kchan)
       ans(1,0)=ans(1,0)+ans(1,kchan)
       unc(1,0)=unc(1,0)+unc(1,kchan)**2
    enddo
    unc(1,0)=sqrt(unc(1,0))
    if (saved_virtual_in_s) read(12,*) dummy,idum
    if (saved_hel_sum) read(12,*) dummy,idum
    if (saved_group_rows) read(12,*) dummy,idum
    if (saved_flow_sum) read(12,*) dummy,idum
    if (saved_scale_folds>1) read(12,*) dummy,idum,idum
    if (saved_deltar) read(12,*) dummy
    if (copy_marker) read(12,*) dummy
    if (saved_deltar3) read(12,*) dummy
    if (has_hard) read(12,*) dummy
    if (has_counts) read(12,*) dummy
    if (has_outer) read(12,*) dummy
    if (saved_fxfx_delta) read(12,*) dummy
    if (has_native_fxfx) read(12,*) dummy
    ! polyfit stuff:
    if (use_poly_virtual) then
       do kchan=1,nchans
          read (12,*) dummy,points(kchan)
       enddo
       do kchan=1,nchans
          backspace(12)
       enddo
       call init_polyfit(ndim-3,nchans,n_ord_virt,maxval(points(1:nchans)))
       call restore_polyfit(12)
       call do_polyfit()
    endif
    ! Older grids have no VSU rows and keep the grid/polynomial fallback.
    ! Consume saved rows even when the fitted surrogate has been disabled.
    if (saved_surrogate) call vs_read_grids(12,nchans,VirtTrickSurrogate.ge.1)
    close (12)
! check for zero cross-section: if restoring grids corresponding to
! sigma=0, just terminate the run
    if (imode.ne.0.and.ans(1,0).eq.0d0.and.unc(1,0).eq.0d0) then
       call initplot()
       call close_run_zero_res
       stop 0
    endif
  end subroutine read_grids_from_file

  subroutine deltar_grid_marker(active,values)
! Current DeltaR generation settings. run.inc is fixed form, so its
! commons are declared here; tests/validation/deltar/test_deltar_grid.py
! checks that they still match run.inc.
    use iso_fortran_env, only: int32
    implicit none
    logical, intent(out) :: active
    integer, intent(out) :: values(deltar_marker_len)
    integer :: deltar_mode,deltar_trials,deltar_profile
    double precision :: deltar_strength,deltar_cap,deltar_qfactor
    logical :: deltar_damping,deltar_guard
    integer(int32) :: words(2)
    common /c_deltar_mode/ deltar_mode
    common /c_deltar_strength/ deltar_strength
    common /c_deltar_cap/ deltar_cap
    common /c_deltar_qfactor/ deltar_qfactor
    common /c_deltar_trials/ deltar_trials
    common /c_deltar_damping/ deltar_damping
    common /c_deltar_guard/ deltar_guard
    common /c_deltar_profile/ deltar_profile
    ! Only mode 2 changes the generated weights, and only when it transfers.
    active=deltar_mode==2.and.(deltar_strength>0d0.or.deltar_cap>0d0)
    ! For nonnegative inputs abs canonicalizes the two signed zeros.
    values(1:2)=transfer(abs(deltar_strength),words)
    values(3:4)=transfer(abs(deltar_cap),words)
    values(5:6)=transfer(deltar_qfactor,words)
    values(7)=deltar_trials
    values(8)=merge(1,0,deltar_damping)
    values(9)=merge(1,0,deltar_guard)
    values(10)=deltar_profile
  end subroutine deltar_grid_marker

  subroutine check_deltar_grid_marker(saved,saved_values)
! Generation (imode=2) must use the DeltaR transfer the grids were
! integrated with. Marker-free grids remain valid without a transfer.
    implicit none
    logical, intent(in) :: saved
    integer, intent(in) :: saved_values(deltar_marker_len)
    integer :: values(deltar_marker_len)
    logical :: active
    call deltar_grid_marker(active,values)
    if (active.and..not.saved) then
       write(*,*) 'ERROR: deltar_mode=2 with a nonzero deltar_strength or deltar_cap,'
       write(*,*) 'but mint_grids has no DeltaR (IDE 16) marker: the grids were'
       write(*,*) 'integrated without this transfer or by an older version.'
       error stop 'DeltaR transfer missing from mint_grids, rerun integration'
    endif
    if (saved.and..not.active) then
       write(*,*) 'ERROR: mint_grids were integrated with a DeltaR transfer, but the'
       write(*,*) 'current settings have none (deltar_mode 0 or 1, or zero'
       write(*,*) 'deltar_strength and deltar_cap).'
       call print_deltar_marker('mint_grids',saved_values)
       error stop 'DeltaR transfer differs from mint_grids, rerun integration'
    endif
    if (saved.and.any(values/=saved_values)) then
       write(*,*) 'ERROR: DeltaR settings differ from those used for mint_grids.'
       call print_deltar_marker('mint_grids',saved_values)
       call print_deltar_marker('current   ',values)
       error stop 'DeltaR settings differ from mint_grids, rerun integration'
    endif
  end subroutine check_deltar_grid_marker

  subroutine print_deltar_marker(label,values)
    use iso_fortran_env, only: int32
    implicit none
    character(len=*), intent(in) :: label
    integer, intent(in) :: values(deltar_marker_len)
    double precision :: x
    write(*,'(1x,a,a)',advance='no') label,':'
    write(*,'(a,es24.16)',advance='no') ' strength=',transfer(int(values(1:2),int32),x)
    write(*,'(a,es24.16)',advance='no') ' cap=',transfer(int(values(3:4),int32),x)
    write(*,'(a,es24.16)') ' qfactor=',transfer(int(values(5:6),int32),x)
    write(*,'(1x,a,i0,a,l1,a,l1,a,i0)') '  trials=',values(7),' damping=',values(8)==1, &
         ' guard=',values(9)==1,' profile=',values(10)
  end subroutine print_deltar_marker

  subroutine deltar3_grid_marker(active,values)
! Current deltar_mode=3 settings in the IDE 18 layout (see
! deltar3_marker_len). run.inc is fixed form, so its commons are declared
! here; tests/validation/deltar/local_emission/test_grid18.py checks that
! they match run.inc.
    use iso_fortran_env, only: int32
    implicit none
    logical, intent(out) :: active
    integer, intent(out) :: values(deltar3_marker_len)
    integer :: deltar_mode,deltar_kernel,deltar_screen,deltar_ordering
    double precision :: deltar_qcut,deltar_ratio,deltar_density,deltar_pt0
    double precision :: deltar_shared,deltar_fsr_ptmin
    logical :: deltar_running,deltar_sudakov_remnant,deltar_run_hard
    logical :: deltar_project,deltar_dipoles,deltar_pdf,deltar_ordered,deltar_isr_cover
    logical :: deltar_isr_restore,deltar_hf_guard,deltar_born_scales
    integer :: deltar_evolution,deltar_shower_pdf,deltar_isr_shape,deltar_isr_control
    logical :: deltar_lattice,deltar_label_average
    integer(int32) :: words(2)
    common /c_deltar_mode/ deltar_mode
    common /c_deltar_qcut/ deltar_qcut
    common /c_deltar_ratio/ deltar_ratio
    common /c_deltar_density/ deltar_density
    common /c_deltar_running/ deltar_running
    common /c_deltar_kernel/ deltar_kernel
    common /c_deltar_sudakov_remnant/ deltar_sudakov_remnant
    common /c_deltar_run_hard/ deltar_run_hard
    common /c_deltar_screen/ deltar_screen
    common /c_deltar_pt0/ deltar_pt0
    common /c_deltar_project/ deltar_project
    common /c_deltar_dipoles/ deltar_dipoles
    common /c_deltar_pdf/ deltar_pdf
    common /c_deltar_ordering/ deltar_ordering
    common /c_deltar_shared/ deltar_shared
    common /c_deltar_ordered/ deltar_ordered
    common /c_deltar_fsr_ptmin/ deltar_fsr_ptmin
    common /c_deltar_isr_cover/ deltar_isr_cover
    common /c_deltar_isr_restore/ deltar_isr_restore
    common /c_deltar_hf_guard/ deltar_hf_guard
    common /c_deltar_born_scales/ deltar_born_scales
    common /c_deltar_evolution/ deltar_evolution
    common /c_deltar_shower_pdf/ deltar_shower_pdf
    common /c_deltar_isr_shape/ deltar_isr_shape
    common /c_deltar_lattice/ deltar_lattice
    common /c_deltar_label_average/ deltar_label_average
    common /c_deltar_isr_control/ deltar_isr_control
    active=deltar_mode==3
    values(1)=merge(deltar3_schema_hard,deltar3_schema_version,hard_marker(1)/=0)
    ! One encoding for zero: a signed zero would otherwise compare unequal.
    values(2:3)=transfer(merge(0d0,deltar_qcut,deltar_qcut==0d0),words)
    values(4:5)=transfer(merge(0d0,deltar_ratio,deltar_ratio==0d0),words)
    values(6:7)=transfer(merge(0d0,deltar_density,deltar_density==0d0),words)
    values(8)=merge(1,0,deltar_running)
    values(9)=merge(1,0,MCVirtualInS)
    values(10)=merge(1,0,FKSExplicitSum)
    values(11)=merge(1,0,MCExplicitKLSum)
    values(12)=MCSFoldCopies
    ! ifold holds the expanded energy fold count during steps 1 and 2.
    values(13)=ifold(ndim-2)/max(1,MCSFoldCopies)
    values(14)=ifold(ndim-1)
    values(15)=ifold(ndim)
    values(16)=deltar_kernel
    values(17)=merge(1,0,deltar_sudakov_remnant)
    values(18)=merge(1,0,deltar_run_hard)
    values(19)=deltar_screen
    values(20:21)=transfer(merge(0d0,deltar_pt0,deltar_pt0==0d0),words)
    values(22)=merge(1,0,deltar_project)
    values(23)=merge(1,0,deltar_dipoles)
    values(24)=merge(1,0,deltar_pdf)
    values(25)=deltar_ordering
    values(26:27)=transfer(merge(0d0,deltar_shared,deltar_shared==0d0),words)
    values(28)=merge(1,0,deltar_ordered)
    values(29:30)=transfer(merge(0d0,deltar_fsr_ptmin,deltar_fsr_ptmin==0d0),words)
    values(31)=merge(1,0,deltar_isr_cover)
    values(32)=merge(1,0,deltar_isr_restore)
    values(33)=merge(1,0,deltar_hf_guard)
    values(34)=merge(1,0,deltar_born_scales)
    values(35)=deltar_evolution+4*deltar_shower_pdf
    values(36)=deltar_isr_shape
    values(37)=merge(1,0,deltar_lattice)
    values(38)=merge(1,0,deltar_label_average)
    values(39)=deltar_isr_control
  end subroutine deltar3_grid_marker

  function deltar3_marker_problem(values) result(problem)
! Empty when values is a valid IDE 18 row, otherwise the first violation.
! Works on the integer words only (no floating-point traps on NaN rows).
    use iso_fortran_env, only: int32
    implicit none
    integer, intent(in) :: values(deltar3_marker_len)
    character(len=96) :: problem
    character(len=16), parameter :: names(6)=[character(len=16) :: &
         'deltar_qcut','deltar_ratio','deltar_density','deltar_pt0', &
         'deltar_shared','deltar_fsr_ptmin']
    ! Low word of each double; the high word follows it.
    integer, parameter :: at(6)=[2,4,6,20,26,29]
    double precision :: x(6)
    integer :: k
    problem=''
    if (values(1)/=deltar3_schema_version.and.values(1)/=deltar3_schema_hard) then
       problem='unsupported schema version'
       return
    endif
    do k=1,6
       ! High word: sign bit, 11 exponent bits (all set for Inf and NaN).
       ! deltar_pt0, deltar_shared and deltar_fsr_ptmin may be zero; finite
       ! and non-negative is all they need.
       if (values(at(k)+1)<0) then
          problem=trim(names(k))//' is negative or a negative zero'
          return
       endif
       if (iand(ishft(values(at(k)+1),-20),2047)==2047) then
          problem=trim(names(k))//' is not finite'
          return
       endif
       x(k)=transfer(int(values(at(k):at(k)+1),int32),x(k))
    enddo
    ! The ranges deltar_local.f accepts for deltar_mode=3.
    if (x(1)<=0d0) then
       problem='deltar_qcut is not positive'
    elseif (x(2)<1d0) then
       problem='deltar_ratio is below 1'
    elseif (x(3)<1d0) then
       problem='deltar_density is below 1'
    elseif (any(values(8:11)<0).or.any(values(8:11)>1).or. &
         any(values(17:18)<0).or.any(values(17:18)>1).or. &
         any(values(22:24)<0).or.any(values(22:24)>1).or. &
         values(28)<0.or.values(28)>1.or.any(values(31:34)<0).or.any(values(31:34)>1).or. &
         any(values(37:38)<0).or.any(values(37:38)>1)) then
       problem='a logical field is not 0 or 1'
    elseif (values(16)<0.or.values(16)>2) then
       problem='deltar_kernel is not 0, 1 or 2'
    elseif (values(19)<0.or.values(19)>2) then
       problem='deltar_screen is not 0, 1 or 2'
    elseif (values(25)<0.or.values(25)>2) then
       problem='deltar_ordering is not 0, 1 or 2'
    elseif (values(28)==1.and.values(17)/=1) then
       problem='deltar_ordered requires deltar_sudakov_remnant'
    elseif (x(6)>0d0.and.values(25)==0) then
       problem='deltar_fsr_ptmin > 0 requires deltar_ordering=1 or 2'
    elseif (values(32)==1.and.(x(4)<=0d0.or.values(22)==1.or.values(17)==0)) then
       problem='invalid deltar_isr_restore combination'
    elseif (values(35)<0.or.values(35)>11) then
       problem='deltar_evolution is not 0, 1, 2 or 3, or deltar_shower_pdf not 0, 1 or 2'
    elseif (values(35)>3.and.(.not.btest(values(35),1).or.values(18)==1.or.values(11)==1)) then
       problem='deltar_shower_pdf requires deltar_evolution 2 or 3, no run_hard and no history sum'
    elseif (values(35)>0.and.(values(8)==0.or.values(25)==0)) then
       problem='shower inputs require running and evolution ordering'
    elseif (btest(values(35),1).and.values(24)==0) then
       problem='shower PDF evolution requires deltar_pdf'
    elseif (values(36)<0.or.values(36)>2) then
       problem='deltar_isr_shape is not 0, 1 or 2'
    elseif (values(36)/=0.and.values(32)/=1) then
       problem='deltar_isr_shape requires deltar_isr_restore'
    elseif (values(9)/=1) then
       problem='deltar_mode=3 requires MCVirtualInS=.true.'
    elseif (values(10)/=1) then
       problem='deltar_mode=3 requires FKSExplicitSum=.true.'
    elseif (values(12)/=1) then
       problem='deltar_mode=3 requires MCSFoldCopies=1'
    elseif (any(values(13:15)<1)) then
       problem='a fold count is below 1'
    elseif (values(37)==1.and.deltar_lattice_rule(values(13:15))==0) then
       problem='deltar_lattice requires folding 4 4 2, 4 4 4, 8 4 4 or 8 8 4'
    elseif (values(38)==1.and.(values(19)/=1.or.values(17)/=1.or.values(28)/=0)) then
       problem='deltar_label_average requires screen=1, sudakov_remnant, not ordered'
    elseif (values(39)<0.or.values(39)>3) then
       problem='deltar_isr_control is not 0, 1, 2 or 3'
    elseif (values(39)/=0.and.(values(16)/=2.or.x(5)/=0d0.or.values(31)/=1.or. &
         values(36)/=2)) then
       problem='deltar_isr_control requires kernel=2, shared=0, isr_cover, isr_shape=2'
    endif
  end function deltar3_marker_problem

  subroutine require_valid_deltar3_settings
! Stop when deltar_mode=3 settings cannot be written as a valid IDE 18 row.
! The grid writer calls it before opening mint_grids; a driver may call it
! once ifold is set to fail before integrating.
    implicit none
    integer :: values(deltar3_marker_len)
    logical :: active
    character(len=96) :: problem
    call deltar3_grid_marker(active,values)
    if (.not.active) return
    problem=deltar3_marker_problem(values)
    if (problem=='') return
    write(*,*) 'ERROR: deltar_mode=3 settings cannot be stored in mint_grids: ',trim(problem)
    call print_deltar3_marker('current   ',values)
    error stop 'Invalid DeltaR mode 3 settings for the IDE 18 grid marker'
  end subroutine require_valid_deltar3_settings

  subroutine read_deltar3_grid_marker(text,seen,values)
! Parse the fields of an IDE 18 row (text after 'IDE 18 '). Stops on a
! second row, anything but an exact list of deltar3_marker_len integers,
! an unknown schema version or an invalid row.
    implicit none
    character(len=*), intent(in) :: text
    logical, intent(inout) :: seen
    integer, intent(out) :: values(deltar3_marker_len)
    integer :: ios,version
    character(len=1) :: extra_field
    character(len=96) :: problem
    values=0
    if (seen) error stop 'mint_grids has more than one DeltaR mode 3 (IDE 18) row'
    ! Reject list-directed separators, null fields, repeat counts and '/'.
    if (verify(text,' 0123456789+-'//achar(9))/=0) &
         error stop 'Malformed DeltaR mode 3 (IDE 18) row in mint_grids, rerun integration'
    read(text,*,iostat=ios) version
    if (ios/=0) error stop 'Malformed DeltaR mode 3 (IDE 18) row in mint_grids, rerun integration'
    if (version/=deltar3_schema_version.and.version/=deltar3_schema_hard) then
       write(*,*) 'ERROR: mint_grids IDE 18 schema version ',version, &
            ', this build reads version ',deltar3_schema_version
       if (version==1) write(*,*) 'Version 1 grids do not record deltar_kernel,', &
            ' deltar_sudakov_remnant and deltar_run_hard.'
       if (version==1.or.version==2) write(*,'(1x,a,i0,2a)') 'Version ',version, &
            ' grids do not record deltar_screen, deltar_pt0, deltar_project,', &
            ' deltar_dipoles, deltar_pdf and deltar_ordering.'
       if (version>=1.and.version<=3) write(*,'(1x,a,i0,a)') 'Version ',version, &
            ' grids do not record deltar_shared, deltar_ordered and deltar_fsr_ptmin.'
       if (version>=1.and.version<=4) write(*,'(1x,a,i0,a)') 'Version ',version, &
            ' grids do not record deltar_isr_cover.'
       if (version>=1.and.version<=5) write(*,'(1x,a,i0,a)') 'Version ',version, &
            ' grids do not record deltar_isr_restore, deltar_hf_guard and deltar_born_scales.'
       if (version>=1.and.version<=6) write(*,'(1x,a,i0,a)') 'Version ',version, &
            ' grids do not record deltar_evolution.'
       if (version>=1.and.version<=7) write(*,'(1x,a,i0,a)') 'Version ',version, &
            ' grids do not record deltar_isr_shape.'
       if (version>=1.and.version<=8) write(*,'(1x,a,i0,a)') 'Version ',version, &
            ' grids do not record deltar_lattice.'
       if (version>=1.and.version<=9) write(*,'(1x,a,i0,a)') 'Version ',version, &
            ' grids do not record deltar_label_average.'
       if (version>=1.and.version<=10) write(*,'(1x,a,i0,a)') 'Version ',version, &
            ' grids do not record deltar_isr_control.'
       error stop 'Unsupported DeltaR mode 3 (IDE 18) schema version in mint_grids, rerun integration'
    endif
    read(text,*,iostat=ios) values
    if (ios/=0) error stop 'Malformed DeltaR mode 3 (IDE 18) row in mint_grids, rerun integration'
    read(text,*,iostat=ios) values,extra_field
    if (ios>=0) error stop 'Malformed DeltaR mode 3 (IDE 18) row in mint_grids, rerun integration'
    problem=deltar3_marker_problem(values)
    if (problem/='') then
       write(*,*) 'ERROR: mint_grids IDE 18 row: ',trim(problem)
       error stop 'Invalid DeltaR mode 3 (IDE 18) row in mint_grids, rerun integration'
    endif
    seen=.true.
  end subroutine read_deltar3_grid_marker

  subroutine check_deltar3_grid_marker(saved,saved_values)
! Generation (imode=2) must use the deltar_mode=3 settings of the stage-1
! grids, and only grids with an IDE 18 row may generate with deltar_mode=3.
    implicit none
    logical, intent(in) :: saved
    integer, intent(in) :: saved_values(deltar3_marker_len)
    integer :: values(deltar3_marker_len)
    logical :: active
    call deltar3_grid_marker(active,values)
    if (active.and..not.saved) then
       write(*,*) 'ERROR: deltar_mode=3, but mint_grids has no DeltaR mode 3 (IDE 18)'
       write(*,*) 'marker: the grids were integrated with another deltar_mode or by'
       write(*,*) 'an older version.'
       call print_deltar3_marker('current   ',values)
       error stop 'DeltaR mode 3 marker (IDE 18) missing from mint_grids, rerun integration'
    endif
    if (saved.and..not.active) then
       write(*,*) 'ERROR: mint_grids were integrated with deltar_mode=3, but the'
       write(*,*) 'current deltar_mode is not 3.'
       call print_deltar3_marker('mint_grids',saved_values)
       error stop 'DeltaR mode 3 (IDE 18) grids used without deltar_mode=3, rerun integration'
    endif
    if (saved.and.any(values/=saved_values)) then
       write(*,*) 'ERROR: deltar_mode=3 settings differ from those used for mint_grids.'
       call print_deltar3_marker('mint_grids',saved_values)
       call print_deltar3_marker('current   ',values)
       error stop 'DeltaR mode 3 settings differ from mint_grids, rerun integration'
    endif
  end subroutine check_deltar3_grid_marker

  subroutine print_deltar3_marker(label,values)
    use iso_fortran_env, only: int32
    implicit none
    character(len=*), intent(in) :: label
    integer, intent(in) :: values(deltar3_marker_len)
    double precision :: x
    write(*,'(1x,a,a,a,i0)',advance='no') label,':',' version=',values(1)
    write(*,'(a,es24.16)',advance='no') ' qcut=',transfer(int(values(2:3),int32),x)
    write(*,'(a,es24.16)',advance='no') ' ratio=',transfer(int(values(4:5),int32),x)
    write(*,'(a,es24.16)') ' density=',transfer(int(values(6:7),int32),x)
    write(*,'(1x,a,i0,a,i0,a,i0,a,i0,a,i0,a,3(1x,i0))') '  running=',values(8), &
         ' MCVirtualInS=',values(9),' FKSExplicitSum=',values(10), &
         ' MCExplicitKLSum=',values(11),' MCSFoldCopies=',values(12), &
         ' folds(xi,y,phi)=',values(13:15)
    write(*,'(1x,a,i0,a,i0,a,i0,a,i0)',advance='no') '  kernel=',values(16), &
         ' sudakov_remnant=',values(17),' run_hard=',values(18),' screen=',values(19)
    write(*,'(a,es24.16)') ' pt0=',transfer(int(values(20:21),int32),x)
    write(*,'(1x,a,i0,a,i0,a,i0,a,i0)') '  project=',values(22), &
         ' dipoles=',values(23),' pdf=',values(24),' ordering=',values(25)
    write(*,'(a,es24.16)',advance='no') '   shared=',transfer(int(values(26:27),int32),x)
    write(*,'(a,i0)',advance='no') ' ordered=',values(28)
    write(*,'(a,es24.16)') ' fsr_ptmin=',transfer(int(values(29:30),int32),x)
    write(*,'(9(a,i0))') ' isr_cover=',values(31),' isr_restore=',values(32), &
         ' hf_guard=',values(33),' born_scales=',values(34),' evolution=',values(35), &
         ' isr_shape=',values(36),' lattice=',values(37),' label_average=',values(38), &
         ' isr_control=',values(39)
  end subroutine print_deltar3_marker

  subroutine double_grid(kdim,kchan)
    implicit none
    integer :: kchan,kdim,i
    do i=nint_used,1,-1
       xgrid(i*2,kdim,kchan)=xgrid(i,kdim,kchan)
       xgrid(i*2-1,kdim,kchan)=(xgrid(i,kdim,kchan)+xgrid(i-1,kdim,kchan))/2d0
       if ((.not.regridded(kchan)) .and. (.not.reset)) then
          nhits(i*2,kdim,kchan)=nhits(i,kdim,kchan)/2
          nhits(i*2-1,kdim,kchan)=nhits(i,kdim,kchan)-nhits(i*2,kdim,kchan)
          if (nhits(i,kdim,kchan).ne.0) then
             xacc(i*2,kdim,kchan)=xacc(i,kdim,kchan)*nhits(i*2,kdim,kchan)/dble(nhits(i,kdim,kchan))
             xacc(i*2-1,kdim,kchan)=xacc(i,kdim,kchan)*nhits(i*2-1,kdim,kchan)/dble(nhits(i,kdim,kchan))
          else
             xacc(i*2,kdim,kchan)=0d0
             xacc(i*2-1,kdim,kchan)=0d0
          endif
       endif
    enddo
  end subroutine double_grid

  subroutine regrid(kdim,kchan)
    implicit none
    integer :: kdim,kchan,kint,jint
    double precision :: r,total
    double precision, parameter :: tiny=1d-8
! compute total number of points and update grids if large
    regridded(kchan)=.false.
    if (sum(nhits(1:nint_used,kdim,kchan),dim=1).lt.nint(0.9*nhits_in_grids(kchan))) return
    regridded(kchan)=.true.
! Use the same smoothing as in VEGAS uses for the grids, i.e. use the
! average of the central and the two neighbouring grid points: (Only do
! this if we are already at the maximum intervals, because the doubling
! of the grids also includes a smoothing).
    if (nint_used.eq.nintervals) then
       call smooth_xacc(kdim,kchan)
    endif
    do kint=1,nint_used
       if (nhits(kint,kdim,kchan).ne.0) then
          xacc(kint,kdim,kchan)=abs(xacc(kint,kdim,kchan))/nhits(kint,kdim,kchan)
       else
          xacc(kint,kdim,kchan)=0d0
       endif
    enddo
! Overwrite xacc so that it accumulates the cross section with each
! successive interval.  It already contains a factor equal to the
! interval size. Thus the integral of rho is performed by summing up
    total=sum(xacc(1:nint_used,kdim,kchan),dim=1)
    do kint=1,nint_used
       if(nhits(kint,kdim,kchan).ne.0) then
!     take logarithm to help convergence (taken from LO dsample.f)
          if (xacc(kint,kdim,kchan).ne.total) then
             xacc(kint,kdim,kchan)=((xacc(kint,kdim,kchan)/total-1d0)/log(xacc(kint,kdim,kchan)/total))**1.5
          else
             xacc(kint,kdim,kchan)=1d0
          endif
          xacc(kint,kdim,kchan)= xacc(kint-1,kdim,kchan) + abs(xacc(kint,kdim,kchan))
       else
          xacc(kint,kdim,kchan)=xacc(kint-1,kdim,kchan)
       endif
    enddo
! No valid points. Simply return
    if (xacc(nint_used,kdim,kchan).eq.0d0) return
! normalise xacc so that it goes from 0 to 1.
    xacc(1:nint_used,kdim,kchan)=xacc(1:nint_used,kdim,kchan)/xacc(nint_used,kdim,kchan)
! Check that we have a reasonable result and update the accumulated results if need be
    do kint=1,nint_used
       if (xacc(kint,kdim,kchan).lt.(xacc(kint-1,kdim,kchan)+tiny)) then
          xacc(kint,kdim,kchan)=xacc(kint-1,kdim,kchan)+tiny
       endif
    enddo
! it could happen that the change above yielded xacc() values greater than 1: one more update needed
    xacc(nint_used,kdim,kchan)=1d0
    do kint=1,nint_used
       if (xacc(nint_used-kint,kdim,kchan).gt.(xacc(nint_used-kint+1,kdim,kchan)-tiny)) then
          xacc(nint_used-kint,kdim,kchan)=1d0-dble(kint)*tiny
       else
          exit
       endif
    enddo
! adjust 'xgrid_new' (temporary grid) so that each element contains identical cross section    
    xgrid_new(0,kdim)=0d0
    do kint=1,nint_used
       r=dble(kint)/dble(nint_used)
       do jint=1,nint_used
          if(r.lt.xacc(jint,kdim,kchan)) then
             xgrid_new(kint,kdim)=xgrid(jint-1,kdim,kchan)+(r-xacc(jint-1,kdim,kchan))/ &
                  (xacc(jint,kdim,kchan)-xacc(jint-1,kdim,kchan))* &
                  (xgrid(jint,kdim,kchan)-xgrid(jint-1,kdim,kchan))
             goto 11
          endif
       enddo
       if(jint.ne.nint_used+1.and.kint.ne.nint_used) then
          write(*,*) 'ERROR',jint,nint_used
          stop 1
       endif
11     continue
    enddo
    xgrid_new(nint_used,kdim)=1d0
  end subroutine regrid

  subroutine smooth_xacc(kdim,kchan)
    implicit none
    integer :: kdim,kchan,kint,kk,itot,kkint
    double precision :: tot
    integer, parameter :: isize=1
    integer, dimension(1:nintervals) :: local_nhits
    double precision, dimension(1:nintervals) :: local_xacc
    do kint=1,nint_used
       tot=0d0
       itot=0
       do kk=-isize,isize
          kkint=kint+kk
          if (kkint.le. 0) kkint=1
          if (kkint.ge.nint_used+1) kkint=nint_used
          tot=tot+xacc(kkint,kdim,kchan)
          itot=itot+nhits(kkint,kdim,kchan)
       enddo
       local_xacc(kint)=tot/dble(2*isize+1)
       local_nhits(kint)=nint(itot/dble(2*isize+1))
    enddo
    xacc(1:nint_used,kdim,kchan)=local_xacc(1:nint_used)
    nhits(1:nint_used,kdim,kchan)=local_nhits(1:nint_used)
  end subroutine smooth_xacc
    
  subroutine nextlexi(iii,kkk,iret)
! kkk: array of integers 1 <= kkk(j) <= iii(j), j=1,ndim
! each call advances kkk lexicographically, wrapping to all ones.
! for example, starting from ndim=3, kkk=(1,1,1), iii=(2,3,2)
! subsequent calls to nextlexi return
!         kkk(1)      kkk(2)      kkk(3)    iret
! 0 calls   1           1           1       0
! 1         1           1           2       0    
! 2         1           2           1       0
! 3         1           2           2       0
! 4         1           3           1       0
! 5         1           3           2       0
! 6         2           1           1       0
! 7         2           1           2       0
! 8         2           2           1       0
! 9         2           2           2       0
! 10        2           3           1       0
! 11        2           3           2       0
! 12        1           1           1       1
    implicit none
    integer :: k,iret
    integer,dimension(ndimmax) :: kkk,iii
    k=ndim
1   continue
    if(kkk(k).lt.iii(k)) then
       kkk(k)=kkk(k)+1
       iret=0
       return
    else
       kkk(k)=1
       k=k-1
       if(k.eq.0) then
          iret=1
          return
       endif
       goto 1
    endif
  end subroutine nextlexi

  subroutine init_ave_virt
    implicit none
    if (n_ord_virt.gt.n_ave_virt) then
       write (*,*) 'Too many grids to keep track off',n_ord_virt,n_ave_virt
       stop 1
    endif
    nvirt(1:nint_used_virt,1:ndim-3,0:n_ord_virt,1:nchans)=0
    ave_virt(1:nint_used_virt,1:ndim-3,0:n_ord_virt,1:nchans)=0d0
    nvirt_acc(1:nint_used_virt,1:ndim-3,0:n_ord_virt,1:nchans)=0
    ave_virt_acc(1:nint_used_virt,1:ndim-3,0:n_ord_virt,1:nchans)=0d0
    ave_born_acc(1:nint_used_virt,1:ndim-3,0:n_ord_virt,1:nchans)=0d0
  end subroutine init_ave_virt

  subroutine get_ave_virt(x,k_ord_virt)
    implicit none
    integer :: kdim,ncell,k_ord_virt
    double precision, dimension(ndimmax) :: x
    average_virtual(k_ord_virt,ichan)=0d0
    do kdim=1,ndim-3
       ncell=min(int(x(kdim)*nint_used_virt)+1,nint_used_virt)
       average_virtual(k_ord_virt,ichan)=average_virtual(k_ord_virt,ichan) &
                                        +ave_virt(ncell,kdim,k_ord_virt,ichan)
    enddo
    average_virtual(k_ord_virt,ichan)=average_virtual(k_ord_virt,ichan)/(ndim-3)
  end subroutine get_ave_virt

  subroutine fill_ave_virt(x,k_ord_virt,virtual,born)
    implicit none
    integer :: kdim,ncell,k_ord_virt
    double precision,dimension(ndimmax) :: x(ndimmax)
    double precision :: virtual,born
    do kdim=1,ndim-3
       ncell=min(int(x(kdim)*nint_used_virt)+1,nint_used_virt)
       nvirt_acc(ncell,kdim,k_ord_virt,ichan)=nvirt_acc(ncell,kdim,k_ord_virt,ichan)+1
       ave_virt_acc(ncell,kdim,k_ord_virt,ichan)=ave_virt_acc(ncell,kdim,k_ord_virt,ichan)+virtual
       ave_born_acc(ncell,kdim,k_ord_virt,ichan)=ave_born_acc(ncell,kdim,k_ord_virt,ichan)+born
    enddo
  end subroutine fill_ave_virt

  subroutine regrid_ave_virt(k_ord_virt)
    implicit none
    integer kchan,kdim,i,k_ord_virt
! need to solve for k_new = (virt+k_old*born)/born = virt/born + k_old
    do kchan=1,nchans
       do kdim=1,ndim-3
          do i=1,nint_used_virt
             if (ave_born_acc(i,kdim,k_ord_virt,kchan).eq.0d0) cycle
             if (ave_virt(i,kdim,k_ord_virt,kchan).eq.0d0) then ! i.e. first iteration
                ave_virt(i,kdim,k_ord_virt,kchan)= ave_virt_acc(i,kdim,k_ord_virt,kchan) &
                     /ave_born_acc(i,kdim,k_ord_virt,kchan)+ave_virt(i,kdim,k_ord_virt,kchan)
             else  ! give some importance to the iterations already done
                ave_virt(i,kdim,k_ord_virt,kchan)=(nvirt_acc(i,kdim,k_ord_virt,kchan)* &
                     ave_virt_acc(i,kdim,k_ord_virt,kchan)/ave_born_acc(i,kdim,k_ord_virt,kchan)+ &
                     nvirt(i,kdim,k_ord_virt,kchan)*ave_virt(i,kdim,k_ord_virt,kchan))/ &
                     dble(nvirt_acc(i,kdim,k_ord_virt,kchan)+nvirt(i,kdim,k_ord_virt,kchan))
             endif
          enddo
       enddo
    enddo
! reset the acc values
    nvirt(1:nint_used_virt,1:ndim-3,k_ord_virt,1:nchans)= &
                 nvirt(1:nint_used_virt,1:ndim-3,k_ord_virt,1:nchans)  &
                 + nvirt_acc(1:nint_used_virt,1:ndim-3,k_ord_virt,1:nchans)
    nvirt_acc(1:nint_used_virt,1:ndim-3,k_ord_virt,1:nchans)=0
    ave_born_acc(1:nint_used_virt,1:ndim-3,k_ord_virt,1:nchans)=0d0
    ave_virt_acc(1:nint_used_virt,1:ndim-3,k_ord_virt,1:nchans)=0d0
  end subroutine regrid_ave_virt


  subroutine double_ave_virt(k_ord_virt)
    implicit none
    integer :: kdim,i,k_ord_virt,kchan
    do kchan=1,nchans
       do kdim=1,ndim-3
          do i=nint_used_virt,1,-1
             ave_virt(i*2,kdim,k_ord_virt,kchan)=ave_virt(i,kdim,k_ord_virt,kchan)
             if (nvirt(i,kdim,k_ord_virt,kchan).ne.0) then
                nvirt(i*2,kdim,k_ord_virt,kchan)=max(nvirt(i,kdim,k_ord_virt,kchan)/2,1)
             else
                nvirt(i*2,kdim,k_ord_virt,kchan)=0
             endif
             if (i.ne.1) then
                ave_virt(i*2-1,kdim,k_ord_virt,kchan)=(ave_virt(i,kdim,k_ord_virt,kchan)  &
                                                      +ave_virt(i-1,kdim,k_ord_virt,kchan))/2d0
                if (nvirt(i,kdim,k_ord_virt,kchan)+nvirt(i-1,kdim,k_ord_virt,kchan).ne.0) then
                   nvirt(i*2-1,kdim,k_ord_virt,kchan)= &
                        max((nvirt(i,kdim,k_ord_virt,kchan)+nvirt(i-1,kdim,k_ord_virt,kchan))/4,1)
                else
                   nvirt(i*2-1,kdim,k_ord_virt,kchan)=0
                endif
             else
                if (nvirt(1,kdim,k_ord_virt,kchan).ne.0) then
                   nvirt(1,kdim,k_ord_virt,kchan)=max(nvirt(1,kdim,k_ord_virt,kchan)/2,1)
                else
                   nvirt(1,kdim,k_ord_virt,kchan)=0
                endif
             endif
          enddo
       enddo
    enddo
  end subroutine double_ave_virt


  subroutine update_channel_sampling
    implicit none
    integer :: kchan
    if (.not.fixed_order.or.nchans.le.1) return
    do kchan=1,nchans
! An unvisited channel has no new estimate; do not replace its history
! with a spurious zero integral and zero error.
       if (channel_calls(kchan).eq.0) cycle
       channel_moment(kchan)=channel_squares(kchan)/dble(channel_calls(kchan))
       channel_moment_calls(kchan)=channel_calls(kchan)
    enddo
    call set_channel_probabilities
  end subroutine update_channel_sampling

  subroutine set_channel_probabilities
    implicit none
    double precision :: scores(maxchannels),largest
! For random channel choice, variance is minimized by p_i proportional
! to sqrt(<w_i**2>). The same moment can be estimated from the current
! iteration as p_i*(A_i**2+N*error_i**2), not the relative error alone.
    scores(1:nchans)=sqrt(max(0d0,channel_moment(1:nchans)))
    largest=maxval(scores(1:nchans))
    if (largest.gt.0d0) then
       scores(1:nchans)=scores(1:nchans)/largest
       channel_probability(1:nchans)=(1d0-channel_exploration)* &
            scores(1:nchans)/sum(scores(1:nchans))+channel_exploration/dble(nchans)
    else
       channel_probability(1:nchans)=1d0/dble(nchans)
    endif
! Only the existing total-error criterion determines convergence. Tiny
! channels do not need small relative errors; their exploration share
! is bounded by channel_exploration for the entire job.
  end subroutine set_channel_probabilities

  subroutine get_channel
! Picks one random 'ichan' among the 'nchans' integration channels and
! fills the channels common block in mint.inc.
    implicit none
    double precision :: trgt,total
    if (nchans.eq.1) then
       ichan=1
       iconfig=iconfigs(ichan)
       vol_chan=1d0
    elseif (nchans.gt.1) then
       if (fixed_order.and..not.initial_channel_scan_pending) then
! Preserve the forced per-channel pilot loop in the first automatic
! iteration. All later selections use the RMS weights plus exploration.
          trgt=ran3(.false.)
          ichan=1
          total=channel_probability(ichan)
          do while (total.lt.trgt.and.ichan.lt.nchans)
             ichan=ichan+1
             total=total+channel_probability(ichan)
          enddo
          iconfig=iconfigs(ichan)
          vol_chan=channel_probability(ichan)
          return
       endif
       if (ans_chan(0).le.0d0) then
!     pick one at random (flat)
          ichan=int(ran3(.false.)*nchans)+1
          iconfig=iconfigs(ichan)
          vol_chan=1d0/dble(nchans)
       else
!     pick one at random (weighted by cross section)
          total=sum(ans_chan(1:nchans))
          if (abs(total-ans_chan(0))/(total+ans_chan(0)).gt.1d-8) then
             write (*,*) 'ERROR: total should be equal to ans',total,ans_chan(0)
             stop 1
          endif
          trgt=ans_chan(0)*ran3(.false.)
          total=0d0
          ichan=0
          do while (total.lt.trgt)
             ichan=ichan+1
             total=total+ans_chan(ichan)
          enddo
          if (ichan.eq.0 .or. ichan.gt.nchans) then
             write (*,*) 'ERROR: ichan cannot be zero or larger than nchans',ichan,nchans
             stop 1
          endif
          iconfig=iconfigs(ichan)
          vol_chan=ans_chan(ichan)/ans_chan(0)
       endif
    endif
  end subroutine get_channel


  subroutine close_run_zero_res
    implicit none
    integer :: kchan
    xgrid(0:nintervals,1:ndim,1:nchans)=0d0
    ymax(1:nintervals,1:ndim,1:nchans)=0d0
    ave_virt(1:nintervals_virt,1:ndim-3,0:n_ord_virt,1:nchans)=0d0
    ymax_virt(1:nchans)=0d0
    ans(1:nintegrals,1:nchans)=0d0
    unc(1:nintegrals,1:nchans)=0d0
    nhits_in_grids(1:nchans)=0
    virtual_fraction(1:nchans)=1d0
    average_virtual(0,1:nchans)=0d0
    call write_grids_to_file
    call write_results
    call regrid_MC_integer
    open (unit=12, file='res.dat',status='unknown')
    do kchan=0,nchans
       write (12,*)ans(1,kchan),unc(1,kchan),ans(2,kchan),unc(2,kchan) &
            ,itmax,ncalls0,0d0
    enddo
    close(12)
  end subroutine close_run_zero_res

  function ran3(even)
    implicit none
    double precision :: ran3
    logical :: even
    double precision, external :: ran2
    if (even) then
       ran3=get_ran()
    else
       ran3=ran2()
    endif
  end function ran3

  subroutine initialize_even_random_numbers
! Recompute the number of calls. Uses the algorithm from VEGAS
    implicit none
! Make sure that hypercubes are newly initialized
    firsttime=.true.
! Number of elements in which we can split one dimension
    ng=int((ncalls0/2.)**(1./ndim))
! Total number of hypercubes
    k=ng**ndim
! Number of PS points in each hypercube (at least 2)
    npg=max(ncalls0/k,2)
! Number of PS points for this iteration
    ncalls=npg*k
  end subroutine initialize_even_random_numbers

  function get_ran()
    implicit none
    double precision :: get_ran
    double precision, save :: dng
    double precision, external ::  ran2
    integer, dimension(ndimmax), save ::  iii,kkk
    integer, save :: current_dim
    integer :: i,iret
    if (firsttime) then
! initialise the hypercubes
       dng=1d0/dble(ng)
       current_dim=0
       do i=1,ndim
          iii(i)=ng
          kkk(i)=1
       enddo
       firsttime=.false.
    endif
    current_dim=mod(current_dim,ndim)+1
! This is the random number in the hypercube 'k' for current_dim
    get_ran=dng*(ran2()+dble(kkk(current_dim)-1))
! Advance once per point. On wrap nextlexi already resets every
! coordinate to 1. A second advance would skip the first hypercube.
    if (current_dim.eq.ndim) then
       call nextlexi(iii,kkk,iret)
    endif
  end function get_ran



  ! Scalar validation only. A channel file has one record per accepted
  ! LHE event, in write order. Batched trials can finish out of order.
  subroutine record_s_copy_norms(before,after,collapsed,signed_total)
    double precision,intent(in) :: before,after,collapsed,signed_total
    if (copy_audit_unit/=-1) copy_norms=[before,after,collapsed,signed_total]
  end subroutine

  subroutine open_mint_audit(capacity)
    integer, intent(in) :: capacity
    integer :: deltar_mode
    common /c_deltar_mode/ deltar_mode
    character(8) :: flag
    call get_environment_variable('MG7_MINT_AUDIT',flag)
    if (flag/='1') return
    if (capacity/=1) error stop 'MG7_MINT_AUDIT requires vector_size=1'
    open(newunit=audit_unit,file='mint_audit.dat',status='replace',action='write')
    if (deltar_mode==3) open(newunit=first_audit_unit,file='first_audit.dat',status='replace',action='write')
    if (deltar_mode==3.and.outer_active) &
         open(newunit=outer_audit_unit,file='outer_audit.dat',status='replace',action='write')
    if (deltar_mode==3.and.hard_marker(1)/=0) &
         open(newunit=hard_audit_unit,file='hard_audit.dat',status='replace',action='write')
    if (MCSFoldCopies>1) open(newunit=copy_audit_unit,file='s_copy_audit.dat',status='replace',action='write')
  end subroutine

  ! The setting is the last line of the input of an event job, so that
  ! finished grids and executables serve both choices.
  subroutine read_keep_overweight(unit)
    integer, intent(in) :: unit
    character(80) :: line
    integer :: ios
    read(unit,'(a)',iostat=ios) line
    if (ios/=0) line=''
    keep_overweight=index(line,'keep_overweight')==1
    if (.not.keep_overweight.and.line/='') error stop 'Unknown line at the end of the event job input'
  end subroutine

  subroutine open_overweights()
    integer :: unit,ios
    if (keep_overweight) then
       open(newunit=overweight_unit,file='overweight.dat',status='replace',action='write')
    else
       ! The factors of an earlier generation do not belong to these events.
       open(newunit=unit,file='overweight.dat',status='old',iostat=ios)
       if (ios==0) close(unit,status='delete')
    endif
  end subroutine

  ! One line per event, in the order of events.lhe.
  subroutine write_overweight(vn,factor)
    integer, intent(in) :: vn
    double precision, intent(in) :: factor
    if (overweight_unit==-1) return
    if (.not.(factor>=1d0.and.factor<huge(factor))) error stop 'keep_overweight: event without a finite bound'
    write(overweight_unit,'(i0,1x,es26.17e3)') vn,factor
  end subroutine

  subroutine gen(fun,gen_mode,vn,x)
    use mc_decision_ledger, only: decision_context,current_draw,stage_hit
    implicit none
    integer :: vn,gen_mode
    logical :: found_point
    double precision, external :: fun
    double precision, dimension(ndimmax) :: x
    double precision :: vol,bound
    if (gen_mode.eq.0) then
       call initialise_mint_gen
    elseif(gen_mode.eq.3) then
       if (audit_unit/=-1) close(audit_unit)
       if (overweight_unit/=-1) close(overweight_unit)
       overweight_unit=-1
       if (first_audit_unit/=-1) close(first_audit_unit)
       first_audit_unit=-1
       if (outer_audit_unit/=-1) close(outer_audit_unit)
       outer_audit_unit=-1
       if (hard_audit_unit/=-1) close(hard_audit_unit)
       hard_audit_unit=-1
       if (copy_audit_unit/=-1) close(copy_audit_unit)
       copy_audit_unit=-1
       audit_unit=-1
       call print_gen_counters
    elseif(gen_mode.eq.1) then
       call increase_gen_counters_before(vn)
10     continue
       call begin_mc_draw()
       new_point=.true.
       if (vn.eq.1) then
          call get_random_cell_flat(x,vol)
       else
          call get_weighted_cell(x,vol)
       endif
       if (first_audit_unit/=-1) first_norms=0d0
       if (outer_audit_unit/=-1) outer_norms=0d0
       if (hard_audit_unit/=-1) hard_norms=0d0
       if (copy_audit_unit/=-1) copy_norms=0d0
       call compute_integrand(fun,x,vol)
       call increase_gen_counters_middle(vn)
       call decision_context(current_draw,0,stage_hit)
       bound=upper_bound
       call check_upper_bound(vn,found_point)
       call trace_mc_draw('COMMIT')
       ! Include rejected draws too. The proposal is proportional to the
       ! original envelope, so divide each mass by its pre-hit bound.
       if (first_audit_unit/=-1) then
          if (.not.(bound>0d0)) error stop 'Invalid bound in first-emission audit'
          write(first_audit_unit,'(2(i0,1x),23(es26.17e3,1x))') vn,merge(1,0,found_point), &
               f(1:2)/bound,first_norms/bound
          if (outer_audit_unit/=-1) write(outer_audit_unit,'(2(i0,1x),12(es26.17e3,1x))') &
               vn,merge(1,0,found_point),f(1:2)/bound,outer_norms/bound
          if (hard_audit_unit/=-1) write(hard_audit_unit,'(5(i0,1x),34(es26.17e3,1x),3(i0,1x))') &
               vn,merge(1,0,found_point),hard_marker(2:4),f(1:2)/bound,hard_norms/bound,hard_counts
       endif
       if (copy_audit_unit/=-1) then
          if (.not.(bound>0d0)) error stop 'Invalid bound in S copy audit'
          write(copy_audit_unit,'(2(i0,1x),6(es26.17e3,1x))') vn,merge(1,0,found_point), &
               f(1:2)/bound,copy_norms/bound
       endif
       call trace_mc_draw(merge('ACCEPT','REJECT',found_point))
       if (.not.found_point) goto 10
       if (audit_unit/=-1) then
          if (.not.(bound>0d0)) error stop 'Invalid bound in MINT audit'
          write(audit_unit,'(i0,1x,es26.17e3)') vn,f(1)/bound
       endif
       call increase_gen_counters_end(vn)
    else
       write (*,*) "Unknown gen_mode in gen (from mint_module)",gen_mode
       stop 1
    endif
  end subroutine gen

  subroutine generate_mc_trials(draws,evaluate_cohort,vn,accepted)
    use mc_decision_ledger, only: decision_context,current_draw,stage_hit
    type(mint_draw),intent(inout) :: draws(:)
    procedure(mc_evaluate_cohort) :: evaluate_cohort
    integer,intent(in) :: vn
    logical,intent(out) :: accepted(:)
    integer :: lane
    if (imode/=2.or.vn<1.or.vn>3) error stop 'Invalid MINT generation stream'
    if (size(draws)<1.or.size(draws)/=size(accepted)) error stop 'Invalid MINT candidate batch'
    do lane=1,size(draws)
       call collect_mint_draw(draws(lane),vn)
    enddo
    call record_native_cohort(size(draws))
    call evaluate_cohort(draws)
    do lane=1,size(draws)
       if (.not.draws(lane)%complete) error stop 'Testing an unfinished native MC candidate'
       call activate_mint_draw(draws(lane))
       call increase_gen_counters_middle(vn)
       call decision_context(current_draw,0,stage_hit)
       call check_upper_bound(vn,accepted(lane))
       draws(lane)%overweight=overweight
       call trace_mc_draw('COMMIT')
       call trace_mc_draw(merge('ACCEPT','REJECT',accepted(lane)))
    enddo
  end subroutine


  subroutine gen_vec(fun,gen_mode,vn,nlanes,nevaluated)
! Event generation with batches of at most driver_vector_size lanes.
!  gen_mode=0: initialise.
!  gen_mode=1: draw batches of lanes for events of type vn until at least
!              one lane passes the hit-or-miss (driver_accepted). Every
!              accepted lane is an event of type vn: driver_mintMC.f
!              writes them all and serves the next requests of that type
!              from them, before it draws a new batch. The first batch
!              has nlanes lanes (default driver_vector_size); a batch
!              without any accepted lane doubles the size of the next
!              one. nevaluated returns the number of lanes evaluated.
!  gen_mode=2: count one event of type vn written to the event file.
!  gen_mode=3: print the counters.
   use driver_vec
    implicit none
    integer :: vn,gen_mode
    integer, optional :: nlanes,nevaluated
    logical :: found_point
    double precision, external :: fun
    double precision, dimension(ndimmax) :: x
    double precision :: vol
    double precision, allocatable :: upper_bounds(:)
    integer :: vector_size,ivec,nbatch,ntot
    if (overweight_unit/=-1) error stop 'keep_overweight is not available in gen_vec'
    if (driver_vector_size.le.0) then
      write (*,*) "Error: driver_vector_size not set in gen_vec"
      stop 1
    else
       vector_size=driver_vector_size
      endif
    if (gen_mode.eq.0) then
       call initialise_mint_gen
    elseif(gen_mode.eq.3) then
       call print_gen_counters
    elseif(gen_mode.eq.1) then
       nbatch=vector_size
       if (present(nlanes)) nbatch=min(max(nlanes,1),vector_size)
       ntot=0
       allocate(upper_bounds(vector_size))
       call allocate_cell_vec(vector_size)
 10     continue
       driver_active_size=nbatch
       new_point=.true.
       do ivec=1,nbatch
         if (vn.eq.1) then
            call get_random_cell_flat(x,vol)
         else
            call get_weighted_cell(x,vol)
          endif
          x_mint_vec(:,ivec)=x
          vegas_wgt_vec(ivec)=vol
          upper_bounds(ivec)=upper_bound
          call save_cells(ivec)
       enddo
       call compute_integrand_vec(fun)
       call increase_gen_counters_middle_vec(vn,nbatch)
       ntot=ntot+nbatch
       call check_upper_bound_vec(vn,upper_bounds,found_point)
       if (.not.found_point) then
          nbatch=min(2*nbatch,vector_size)
          goto 10
       endif
       deallocate(upper_bounds)
       if (present(nevaluated)) nevaluated=ntot
    elseif(gen_mode.eq.2) then
       call increase_gen_counters_before_vec(vn,1)
       call increase_gen_counters_end_vec(vn,1)
    else
       write (*,*) "Unknown gen_mode in gen (from mint_module)",gen_mode
       stop 1
    endif
  end subroutine gen_vec

  subroutine increase_gen_counters_middle(vn)
    implicit none
    integer :: vn
    gen_counters(3)=gen_counters(3)+1
    if (vn.eq.1) then
       gen_counters(5)=gen_counters(5)+1
    else
       gen_counters(6)=gen_counters(6)+1
    endif
    if (f(1).eq.0d0) then
       gen_counters(4)=gen_counters(4)+1
    endif
  end subroutine increase_gen_counters_middle

  subroutine increase_gen_counters_middle_vec(vn,vector_size)
    use driver_vec
    implicit none
    integer :: vn,ivec
    integer :: vector_size
    gen_counters(3)=gen_counters(3)+vector_size
    if (vn.eq.1) then
       gen_counters(5)=gen_counters(5)+vector_size
    else
       gen_counters(6)=gen_counters(6)+vector_size
    endif
    do ivec=1,vector_size
       if (f_vec(1,ivec).eq.0d0) then
          gen_counters(4)=gen_counters(4)+1
       endif
    enddo
  end subroutine increase_gen_counters_middle_vec

  
  subroutine increase_gen_counters_before(vn)
    implicit none
    integer :: vn
   !  if (vn.eq.1) then
   !     gen_counters(1)=gen_counters(1)+1
   !  else
   !     gen_counters(2)=gen_counters(2)+1
   !  endif
      call increase_gen_counters_before_vec(vn,1)
  end subroutine increase_gen_counters_before

  subroutine increase_gen_counters_before_vec(vn,vector_size)
    implicit none
    integer :: vn
    integer :: vector_size
    if (vn.eq.1) then
       gen_counters(1)=gen_counters(1)+vector_size
    else
       gen_counters(2)=gen_counters(2)+vector_size
    endif
  end subroutine increase_gen_counters_before_vec

  subroutine increase_gen_counters_end(vn)
    implicit none
    integer :: vn
   !  if (vn.eq.2) then
   !     gen_counters(11)=gen_counters(11)+1
   !  elseif (vn.eq.1) then
   !     gen_counters(12)=gen_counters(12)+1
   !  elseif (vn.eq.3) then
   !     gen_counters(13)=gen_counters(13)+1
   !  endif
      call increase_gen_counters_end_vec(vn,1)
  end subroutine increase_gen_counters_end

  subroutine increase_gen_counters_end_vec(vn,vector_size)
    implicit none
    integer :: vn
    integer :: vector_size
    if (vn.eq.2) then
       gen_counters(11)=gen_counters(11)+vector_size
    elseif (vn.eq.1) then
       gen_counters(12)=gen_counters(12)+vector_size
    elseif (vn.eq.3) then
       gen_counters(13)=gen_counters(13)+vector_size
    endif
  end subroutine increase_gen_counters_end_vec

  subroutine check_upper_bound(vn,found_point)
    implicit none
    logical :: found_point
    integer :: vn
    overweight=1d0
    if (f(1).gt.upper_bound) then
       overweight=huge(overweight)
       if (upper_bound.gt.0d0) overweight=f(1)/upper_bound
       if (vn.eq.2) then
          gen_counters(7)=gen_counters(7)+1
       elseif (vn.eq.1) then
          gen_counters(8)=gen_counters(8)+1
       elseif(vn.eq.3) then
          gen_counters(9)=gen_counters(9)+1
       endif
    endif
    upper_bound=upper_bound*ran3(.false.)
    if (upper_bound.gt.f(1)) then
       gen_counters(10)=gen_counters(10)+1
       found_point=.false.
    else
       found_point=.true.
    endif
  end subroutine check_upper_bound

  
  subroutine check_upper_bound_vec(vn,upper_bounds,found_point)
   use driver_vec
    implicit none
    logical :: found_point
    integer :: vn
    integer :: ivec
    double precision :: test_bound
    double precision, dimension(:) :: upper_bounds
    found_point=.false.
    driver_accepted(:)=.false.
    do ivec=1,driver_active_size
      if (f_vec(1,ivec).gt.upper_bounds(ivec)) then
         if (vn.eq.2) then
            gen_counters(7)=gen_counters(7)+1
         elseif (vn.eq.1) then
            gen_counters(8)=gen_counters(8)+1
         elseif(vn.eq.3) then
            gen_counters(9)=gen_counters(9)+1
         endif
      endif
      test_bound=upper_bounds(ivec)*ran3(.false.)
      if (test_bound.gt.f_vec(1,ivec)) then
         gen_counters(10)=gen_counters(10)+1
      else
          driver_accepted(ivec)=.true.
         found_point=.true.
      endif
   enddo
  end subroutine check_upper_bound_vec
  
  subroutine get_random_cell_flat(x,vol)
    implicit none
    double precision :: vol
    double precision, dimension(ndimmax) :: x
    integer, dimension(ndimmax) :: kfold
    call get_channel
    call get_random_x(x,vol,kfold)
    ! A constant within this generation stream. Leave the channel
    ! mixture, fitted grid, integrated rates and all event weights alone.
    if (ymax_virt(ichan)>huge(upper_bound)/MCVirtualEnvelopeFactor) &
         error stop 'MCVirtualEnvelopeFactor overflows the event bound'
    upper_bound=ymax_virt(ichan)*MCVirtualEnvelopeFactor
  end subroutine get_random_cell_flat

  subroutine get_weighted_cell(x,vol)
    implicit none
    integer :: kdim,nintcurr,kint
    integer, dimension(ndimmax) :: kfold
    double precision :: vol,r
    double precision, dimension(ndimmax) :: x
    call get_channel
    do kdim=1,ndim
       nintcurr=nintervals/ifold(kdim)
       r=ran3(.false.)
       do kint=1,nintcurr
          if(r.lt.xmmm(kint,kdim,ichan)) then
             ncell(kdim)=kint
             exit
          endif
       enddo
       rand(kdim)=ran3(.false.)
    enddo
    kfold(1:ndim)=1
    call get_random_x_next_fold(x,vol,kfold)
    upper_bound=1d0
    do kdim=1,ndim
       upper_bound=upper_bound*ymax(ncell(kdim),kdim,ichan)
    enddo
    ! A single factor after drawing the cell preserves the proposal
    ! probabilities, integration grids and stream mixture. This path also
    ! serves Born-only events. Separate virtuals use get_random_cell_flat.
    if (MCOrdinaryEnvelopeFactor>1d0) then
       if (upper_bound>huge(upper_bound)/MCOrdinaryEnvelopeFactor) &
            error stop 'MCOrdinaryEnvelopeFactor overflows the event bound'
       upper_bound=upper_bound*MCOrdinaryEnvelopeFactor
    endif
  end subroutine get_weighted_cell
  

  subroutine initialise_mint_gen
    implicit none
    integer :: kdim,kint
    integer :: nintcurr
    if (nchans.ne.1) then
       write (*,*) 'ERROR in mint_module: for event generation, can do only 1 channel at a time',nchans
       stop 1
    endif
    even_rn=.false.
    nint_used=nintervals
    nint_used_virt=nintervals_virt
    do kdim=1,ndim
       nintcurr=nintervals/ifold(kdim)
       xmmm(1,kdim,1:nchans)=ymax(1,kdim,1:nchans)
       do kint=2,nintcurr
          xmmm(kint,kdim,1:nchans)=xmmm(kint-1,kdim,1:nchans)+ymax(kint,kdim,1:nchans)
       enddo
       do kint=1,nintcurr
          xmmm(kint,kdim,1:nchans)=xmmm(kint,kdim,1:nchans)/xmmm(nintcurr,kdim,1:nchans)
       enddo
    enddo
    gen_counters(1:13)=0
  end subroutine initialise_mint_gen

  subroutine print_gen_counters
    implicit none
    double precision :: unwgt_eff, unwgt_eff_virt
    if (gen_counters( 3).ne.0) write (*,*) 'another call to the function:',gen_counters(3)
    if (gen_counters(11).ne.0) write (*,*) 'events generated, novi:',gen_counters(11)
    if (gen_counters(12).ne.0) write (*,*) 'events generated, virt:',gen_counters(12)
    if (gen_counters(13).ne.0) write (*,*) 'events generated, born:',gen_counters(13)
    if (gen_counters( 7).ne.0) write (*,*) 'upper bound failure, novi:',gen_counters(7)
    if (gen_counters( 8).ne.0) write (*,*) 'upper bound failure, virt:',gen_counters(8)
    if (gen_counters( 9).ne.0) write (*,*) 'upper bound failure, born:',gen_counters(9)
    if (gen_counters(10).ne.0) write (*,*) 'vetoed calls in inclusive cross section:',gen_counters(10)
    if (gen_counters( 4).ne.0) write (*,*) 'failed generation cuts:',gen_counters(4)
    if(gen_counters(6).ne.0) then
       unwgt_eff=dble(gen_counters(2))/dble(gen_counters(6))
    else
       unwgt_eff=-1d0
    endif
    if(gen_counters(5).ne.0) then
       unwgt_eff_virt=dble(gen_counters(1))/dble(gen_counters(5))
    else
       unwgt_eff_virt=-1d0
    endif
    write (*,*) 'Generation efficiencies:',unwgt_eff,unwgt_eff_virt
  end subroutine print_gen_counters

  
end module mint_module
  
! Dummy subroutine (normally used with vegas when resuming plots)
subroutine resume()
end subroutine resume

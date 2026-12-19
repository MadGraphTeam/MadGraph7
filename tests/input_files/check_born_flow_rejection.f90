program check_born_flow_rejection
  use, intrinsic :: ieee_arithmetic
  use flow_fixture
  use mint_module
  use scale_module
  use mc_native_points, only: native_mc_point,activate_native_point,park_native_point
  use mc_native_context, only: native_mapping,shared_real_active
  implicit none
  character(16) :: mode
  double precision :: factor,nan,inf,answer(6),dummy,x(5),sigintF,virtual_over_born,replayed(5),xs(5,3)
  integer :: flow,i,old_draws,old_calls,fold,ifold_counter,nndim,ickkw,ifks,jfks
  integer :: phase,old_rejections,j,old_fits,lane,class_labels(8)
  logical :: physical,nbody
  type(native_mc_point) :: lanes(8)
  common/test_fks_classes/class_labels,physical
  common/cnbody/nbody
  logical :: leading(3),mcatnlo_delta
  integer :: nleading
  common/c_leading_cflows/leading,nleading
  common/cfl/fold,ifold_counter
  common/tosigint/nndim
  common/test_run/ickkw,mcatnlo_delta
  common/fks_indices/ifks,jfks
  common/c_vob/virtual_over_born
  character(4) :: abrv
  common/to_abrv/abrv
  external sigintF
  call get_command_argument(1,mode)
  ! The cases below select their matching construction independently of
  ! the run-card defaults; individual cases override these settings.
  MCExplicitKLSum=.true.
  FKSExplicitSum=.false.
  no_event_projection=index(mode,'no_proj').eq.1
  nan=ieee_value(0d0,ieee_quiet_nan)
  inf=ieee_value(0d0,ieee_positive_inf)
  leading=[.true.,.true.,.false.]
  nleading=2
  class_labels=1
  physical=.false.
  if(trim(mode)=='partition'.or.trim(mode)=='lane_reset')then
    read(*,*) n_groups,physical,ini_fin
    read(*,*) class_labels
    read(*,*) group_prob
    ! A nonidentity active subset decouples group, FKS sector and class.
    group_labels=8
    do lane=1,n_groups
       group_labels(lane)=n_groups+1-lane
    enddo
    nndim=5
    ickkw=0
    mcatnlo_delta=.false.
    ifks=5
    jfks=3
    abrv='born'
    ifold=1
    do lane=1,n_groups
       ! The preceding native H history suspended at its full-real call.
       ! Its unit-cut inverse map must never reach this new Born draw.
       native_mapping=.true.
       shared_real_active=.true.
       call activate_native_point(lanes(lane))
       if(native_mapping.or.shared_real_active)error stop 'Inherited an inner radiation map'
       if(.not.allocated(pdg))error stop 'Fresh lane missing FxFx scratch'
       if(icontr/=0)error stop 'Fresh lane inherited weights'
       group_pick=lane
       x=.04d0*lane
       nbody=.false.
       pass_cuts_check=.true.
       new_point=.true.
       observe_lanes=.true.
       born_cuts=mod(lane,2)==1.or.trim(mode)=='partition'
       lanes(lane)%outer%born%valid=.true.
       call sigintF_advance(lanes(lane),x,1d0,0,answer)
       if(pass_cuts_check.neqv.born_cuts)error stop 'Fresh lane cuts inherited another draw'
       write(*,'(a,1x,i0,1x,es26.17)') 'JAC',group_labels(lane),born_jac
       observe_lanes=.false.
       call park_native_point(lanes(lane))
    enddo
    do lane=1,n_groups
       call activate_native_point(lanes(lane))
       if(.not.allocated(pdg))error stop 'Missing restored native weight lines'
       born_cuts=mod(lane,2)==1.or.trim(mode)=='partition'
       if(icontr/=merge(1,0,born_cuts))error stop 'Inherited another draw weight count'
       call sigintF_advance(lanes(lane),x,1d0,2,answer)
       if(any(answer/=merge(1d0,0d0,born_cuts)))error stop 'Closing wrong draw'
       call park_native_point(lanes(lane))
    enddo
  elseif(trim(mode).eq.'selection')then
    uniform=0.1d0
    call get_born_flow(flow,factor)
    if(flow.ne.1.or.factor.ne.0.25d0)error stop 'changed valid first-flow draw'
    uniform=0.5d0
    call get_born_flow(flow,factor)
    if(flow.ne.2.or.factor.ne.0.75d0)error stop 'changed valid second-flow draw'
    values(3)=nan
    call get_born_flow(flow,factor)
    if(flow.ne.2.or.factor.ne.0.75d0)error stop 'used inactive colour weight'
    old_draws=draws
    do i=1,6
      values=[1d0,3d0,0d0]
      select case(i)
      case(1)
        values(2)=nan
      case(2)
        values(2)=inf
      case(3)
        values(1)=-inf
      case(4)
        values(1)=-1d0
      case(5)
        values=0d0
      case(6)
        values=huge(0d0)
      end select
      flow=19
      factor=17d0
      call get_born_flow(flow,factor)
      if(flow.ne.0.or.factor.ne.0d0)error stop 'invalid draw retained a colour'
    enddo
    if(draws.ne.old_draws)error stop 'sampled an invalid colour distribution'
    if(rejected_born_flow_points.ne.6)error stop 'incorrect rejection count'
  elseif(index(mode,'learning').eq.1)then
    nndim=5
    ickkw=0
    mcatnlo_delta=.true.
    ifks=5
    jfks=3
    abrv='all'
    x=0.5d0
    FKSExplicitSum=.true.
    sector_learning_active=.true.
    point_evaluation=learning_probe_evaluation
    ifold(3)=16
    call weight_lines_allocated(5,256,1,1)
    if(trim(mode).eq.'learning_reject')then
      fail_weight_fold=2
      fail_weight_stage=6
    endif
    do phase=1,2
      old_calls=learning_selects
      old_fits=surrogate_fit_calls
      last_grid_weight=-19d0
      dummy=sigintF(x,1d0,0,answer)
      do i=1,15
        dummy=sigintF(x,1d0,1,answer)
      enddo
      dummy=sigintF(x,1d0,2,answer)
      if(learning_registers.ne.1.or.learning_begins.ne.phase)error stop 'learning layout/point lifecycle wrong'
      if(last_grid_weight.ne.-19d0)error stop 'probe changed frozen MC-integer accumulators'
      ! One closing call per completed point, none for a rejected one.
      if(surrogate_fit_calls-old_fits.ne.merge(0,1,trim(mode).eq.'learning_reject'.and.phase.eq.1)) &
           error stop 'surrogate fit not called once per completed point'
      if(trim(mode).eq.'learning_reject'.and.phase.eq.1)then
        if(learning_rejects.ne.1.or.icontr.ne.0.or.any(answer.ne.0d0))error stop 'partial rejected orbit survived'
        fail_weight_fold=0
        fail_weight_stage=0
      else
        if(learning_selects-old_calls.ne.16.or.learning_selected_slot.ne.1)error stop 'Born slot was not selected per fold'
        do i=0,15
          if(any([(learning_owner(j),j=3*i+1,3*i+3)].ne.[0,0,1])) &
               error stop 'nbody/outer history owner tags wrong across folds'
        enddo
        ! Probes record S only: no H records and no H-history reconstruction.
        ! Each sector's radiation carries its resampling Jacobian (2 here).
        if(s_only_calls.ne.nlo_calls.or.native_calls.ne.0)error stop 'probe evaluated H weights'
        if(icontr.ne.48.or.any(answer.ne.144d0))error stop 'probe changed S scalar'
      endif
    enddo
    call deallocate_weight_lines()
  elseif(trim(mode).eq.'spread_learning')then
    ! Born-spreading tables are learned from ordinary step-0 points: the
    ! complete H/S evaluation and its weights are those of production.
    nndim=5
    ickkw=0
    mcatnlo_delta=.true.
    ifks=5
    jfks=3
    abrv='all'
    x=0.5d0
    FKSExplicitSum=.true.
    call weight_lines_allocated(5,32,1,1)
    do flow=0,1
      MCExplicitKLSum=flow.eq.1
      do phase=0,1
        born_spread_learning=phase.eq.1
        native_calls=0
        s_only_calls=0
        dummy=sigintF(x,1d0,0,answer)
        dummy=sigintF(x,1d0,1,answer)
        dummy=sigintF(x,1d0,1,answer)
        dummy=sigintF(x,1d0,2,answer)
        if(native_calls.ne.3*flow.or.s_only_calls.ne.3*flow) &
             error stop 'learning changed the H/S evaluation'
        if(icontr.ne.3*(3+flow).or.any(answer.ne.18d0+12d0*flow)) &
             error stop 'learning changed the production weights'
        if(real_point_active.or.mc_S_only.or.mc_H_only) &
             error stop 'learning retained evaluation state'
      enddo
    enddo
    born_spread_learning=.false.
    call deallocate_weight_lines()
  elseif(trim(mode).eq.'fxfx_records')then
    ! FxFx keeps the real clustering record of each sector and fold that can
    ! own an H event (the common one holds only the last fold evaluated). A
    ! fold whose real momenta could not be generated has none.
    nndim=5
    ickkw=3
    mcatnlo_delta=.false.
    ifks=5
    jfks=3
    abrv='all'
    x=0.5d0
    invalid_real_fold=2
    call weight_lines_allocated(5,32,1,1)
    dummy=sigintF(x,1d0,0,answer)
    dummy=sigintF(x,1d0,1,answer)
    dummy=sigintF(x,1d0,1,answer)
    dummy=sigintF(x,1d0,2,answer)
    if(nclustering_saves.ne.3)error stop 'missing FxFx clustering records'
    if(any(saved_clustering(1,1:3).ne.1).or.any(saved_clustering(2,1:3).ne.[1,2,3])) &
         error stop 'FxFx clustering record of another sector or fold'
    if(any(saved_clustering_valid(1:3).neqv.[.true.,.false.,.true.])) &
         error stop 'FxFx clustering record without real momenta'
    call deallocate_weight_lines()
  elseif(trim(mode).eq.'sector')then
    nndim=5
    ickkw=0
    mcatnlo_delta=.false.
    ifks=5
    jfks=3
    abrv='all'
    x=0.5d0
    FKSExplicitSum=.true.
    sector_learning_active=.true.
    call weight_lines_allocated(5,32,1,1)
    ! Each fold has its own xi; sector 1's radiation is xi+0.1.
    do i=0,2
      x(3)=0.1d0*(i+1)
      xs(:,i+1)=x
      dummy=sigintF(x,1d0,min(i,1),answer)
      if(last_prefactor_weight.ne.2d0)error stop 'lost sector Jacobian in real prefactor'
    enddo
    dummy=sigintF(x,1d0,2,answer)
    if(sector_draws.ne.3.or.any(answer.ne.51d0))error stop 'sector draw or native Jacobian lost'
    do i=1,3
      call get_event_coordinates(replayed,i,1,.true.)
      if(abs(replayed(3)-(0.1d0+i*0.1d0)).gt.1d-12.or.replayed(4).ne.0.3d0) &
           error stop 'H event lost selected fold/sector radiation'
      if(any(replayed(1:2).ne.xs(1:2,i)).or.replayed(5).ne.xs(5,i)) &
           error stop 'H replay changed Born or phi'
      call get_event_coordinates(replayed,i,1,.false.)
      if(any(replayed.ne.xs(:,i)))error stop 'S replay changed Born input'
    enddo
    call deallocate_weight_lines()
  elseif(trim(mode).eq.'massive_unfolded')then
    ! One unfolded massive sector without a soft endpoint. No other fold or
    ! sector can give an S event at this Born, so its flow stays negative.
    nndim=5
    ickkw=0
    mcatnlo_delta=.false.
    ifks=5
    jfks=3
    abrv='all'
    x=0.5d0
    MCExplicitKLSum=.false.
    ifold=1
    outer_no_endpoint=.true.
    real_no_endpoint=.true.
    call weight_lines_allocated(5,32,1,1)
    dummy=sigintF(x,1d0,0,answer)
    if(born_flow_picked.ge.0)error stop 'kept a Born flow without any S event'
    dummy=sigintF(x,1d0,2,answer)
    if(born_calls.ne.0.or.any(born_wgt_mint.ne.0d0).or.any(virt_wgt_mint.ne.0d0)) &
         error stop 'included Born/virtual terms from an absent soft endpoint'
    if(icontr.ne.1.or.any(answer.ne.3d0))error stop 'lost the real-sector contribution'
    if(draws.ne.1.or.rejected_born_flow_points.ne.0)error stop 'changed flow sampling'
    if(last_grid_weight.ne.3d0.or.real_point_active)error stop 'invalid completed unfolded point'
    call deallocate_weight_lines()
  elseif(index(mode,'massive').eq.1)then
    nndim=5
    ickkw=0
    mcatnlo_delta=.false.
    ifks=5
    jfks=3
    if(trim(mode).eq.'massive_middle')ifks=4
    abrv='all'
    x=0.5d0
    FKSExplicitSum=.true.
    if(trim(mode).eq.'massive_sampled')FKSExplicitSum=.false.
    MCExplicitKLSum=.false.
    outer_no_endpoint=.true.
    born_cuts=trim(mode).ne.'massive_uncut'
    call weight_lines_allocated(5,32,1,1)
    do i=0,2
      dummy=sigintF(x,1d0,min(i,1),answer)
      if(born_cuts.and.born_flow_picked.le.0)error stop 'shared Born lost its colour flow'
      if(.not.born_cuts.and.born_flow_picked.ge.0)error stop 'ignored physical Born cuts'
    enddo
    dummy=sigintF(x,1d0,2,answer)
    if(born_calls.ne.0.or.any(born_wgt_mint.ne.0d0).or.any(virt_wgt_mint.ne.0d0)) &
         error stop 'included Born/virtual terms from an absent soft endpoint'
    if(icontr.ne.3.or.any(answer.ne.9d0))error stop 'lost supported real-sector contributions'
    if(draws.ne.1.or.rejected_born_flow_points.ne.0)error stop 'changed shared flow sampling'
    if(last_grid_weight.ne.9d0.or.real_point_active)error stop 'invalid completed massive point'
    call deallocate_weight_lines()
  elseif(index(mode,'no_proj').eq.1)then
    ! Without event projection the Born depends on the radiation variables,
    ! so neither folds nor the sectors of an explicit FKS sum share it. An
    ! unfolded Born-only or virtual-only point has one Born and no sector sum.
    nndim=5
    ickkw=0
    mcatnlo_delta=.false.
    ifks=5
    jfks=1
    abrv='all'
    x=0.5d0
    call weight_lines_allocated(5,32,1,1)
    select case(trim(mode))
    case('no_projection')
    case('no_proj_exp')
      FKSExplicitSum=.true.
      ifold=1
    case('no_proj_born','no_proj_virt')
      FKSExplicitSum=.true.
      ifold=1
      abrv=merge('born','virt',trim(mode).eq.'no_proj_born')
    case default
      error stop 'unknown test mode'
    end select
    dummy=sigintF(x,1d0,0,answer)
    if(abrv.eq.'all')error stop 'accepted a summed point without event projection'
    dummy=sigintF(x,1d0,2,answer)
    if(icontr.ne.1.or.born_calls.ne.merge(1,0,abrv.eq.'born').or. &
         any(answer.ne.merge(1d0,2d0,abrv.eq.'born'))) &
         error stop 'changed an unfolded n-body point without event projection'
    call deallocate_weight_lines()
  else
    nndim=5
    ickkw=0
    mcatnlo_delta=.false.
    ifks=5
    jfks=3
    abrv='all'
    x=0.5d0
    call weight_lines_allocated(5,32,1,1)
    fail_kinematics=index(mode,'kinematics').eq.1
    if(index(mode,'weight_').eq.1)then
      fail_weight_fold=2
      fail_weight_stage=1
      bad_weight=nan
      select case(trim(mode))
      case('weight_inf')
        bad_weight=inf
      case('weight_neginf')
        bad_weight=-inf
      case('weight_scaled')
        fail_weight_stage=2
        bad_weight=inf
      case('weight_pdf')
        fail_weight_stage=3
      case('weight_parton')
        fail_weight_stage=4
      case('weight_sum')
        fail_weight_stage=5
      end select
    elseif(trim(mode).eq.'native'.or.trim(mode).eq.'explicit'.or.fail_kinematics)then
      fail_native_fold=2
      if(trim(mode).eq.'explicit'.or.trim(mode).eq.'kinematics_exp')FKSExplicitSum=.true.
    else
      values(2)=nan
      select case(trim(mode))
      case('outer')
      case('born')
        abrv='born'
      case('virtual')
        abrv='virt'
      case('uncut')
        born_cuts=.false.
      case('legacy')
        MCExplicitKLSum=.false.
      case default
        error stop 'unknown test mode'
      end select
    endif
    dummy=sigintF(x,1d0,0,answer)
    if(fail_native_fold.eq.2.and.icontr.ne.4)error stop 'missing earlier-fold records'
    dummy=sigintF(x,1d0,1,answer)
    old_calls=born_calls
    dummy=sigintF(x,1d0,1,answer)
    if(fail_weight_stage.lt.3.and.born_calls.ne.old_calls) &
         error stop 'evaluated a later fold of a rejected point'
    dummy=sigintF(x,1d0,2,answer)
    if(any(answer.ne.0d0).or.icontr.ne.0)error stop 'retained part of a rejected point'
    if(any(virt_wgt_mint.ne.0d0).or.any(born_wgt_mint.ne.0d0).or.virtual_over_born.ne.0d0) &
         error stop 'retained virtual/Born estimates'
    if(pass_cuts_check.or.real_point_active)error stop 'retained point/cache flags'
    if(last_grid_weight.ne.0d0)error stop 'nonzero adaptive weight after rejection'
    if(ifold_counter.ne.3)error stop 'lost folding position'
    if(rejected_born_flow_points.ne.merge(0,1,fail_kinematics.or.fail_weight_stage.gt.0).or. &
         rejected_mc_kinematics_points.ne.merge(1,0,fail_kinematics).or. &
         rejected_nonfinite_points.ne.merge(1,0,fail_weight_stage.gt.0)) &
         error stop 'counted rejected point more than once'
    ! The next point must be evaluated normally, with no stale records.
    values=[1d0,3d0,0d0]
    fail_native_fold=0
    fail_weight_fold=0
    fail_weight_stage=0
    abrv='all'
    born_cuts=.true.
    dummy=sigintF(x,1d0,0,answer)
    dummy=sigintF(x,1d0,1,answer)
    dummy=sigintF(x,1d0,1,answer)
    dummy=sigintF(x,1d0,2,answer)
    if(icontr.ne.3*merge(4,3,MCExplicitKLSum).or. &
         any(answer.ne.merge(30d0,18d0,MCExplicitKLSum)))error stop 'next valid point changed'
    if(last_grid_weight.ne.answer(1).or.real_point_active)error stop 'valid-point state changed'
    call deallocate_weight_lines()
  endif
  write(*,*) 'PASS '//trim(mode)
end program

double precision function mc_born_flow_weight(i)
  use flow_fixture
  integer :: i
  mc_born_flow_weight=values(i)
end function
double precision function ran2()
  use flow_fixture
  draws=draws+1
  ran2=uniform
end function
subroutine setup_proc_map(isum,proc_map,ini_fin)
  use flow_fixture, only: n_groups,group_labels,chosen_ini_fin=>ini_fin
  include 'nFKSconfigs.inc'
  integer :: isum,proc_map(0:fks_configs,0:fks_configs),ini_fin
  isum=1
  proc_map=1
  proc_map(0,0)=n_groups
  proc_map(1:n_groups,1)=group_labels(1:n_groups)
  ini_fin=chosen_ini_fin
end subroutine
subroutine get_born_nFKSprocess(i,j)
  integer :: i,j
  j=i
end subroutine
subroutine update_fks_dir(sector)
  use flow_fixture, only: observe_lanes,group_pick,group_labels
  integer sector,nFKSprocess
  logical nbody
  common/cnbody/nbody
  common/c_nFKSprocess/nFKSprocess
  if(observe_lanes.and.(.not.nbody.or.sector/=group_labels(group_pick))) &
       error stop 'Selected incorrect n-body sector or symmetry context'
  nFKSprocess=sector
end subroutine
subroutine update_vegas_x(xx,x)
  double precision :: xx(5),x(99)
  x=0d0
  x(1:5)=xx
end subroutine
subroutine get_MC_integer(i,j,k,vol)
  use flow_fixture, only: group_pick,group_prob
  integer :: i,j,k
  double precision :: vol
  k=group_pick
  vol=group_prob(k)
end subroutine
subroutine fill_MC_integer(i,j,weight)
  use flow_fixture
  integer :: i,j
  double precision :: weight
  last_grid_weight=weight
end subroutine
logical function passcuts(p,rwgt)
  use flow_fixture
  double precision :: p(0:3,5),rwgt
  integer :: i_fks,j_fks
  common/fks_indices/i_fks,j_fks
  rwgt=1d0
  passcuts=born_cuts.and.p(0,1).gt.0d0
  if(outer_no_endpoint.and.p(0,1).gt.0d0.and.any(p(0,:).eq.0d0))then
    if(any(p(:,i_fks).ne.0d0))error stop 'missing zero-momentum FKS slot in Born cuts'
  endif
end function
logical function passcuts_native_born(p,rwgt,born_ref_scale)
  double precision :: p(0:3,5),rwgt,born_ref_scale
  logical :: passcuts
  external passcuts
  born_ref_scale=1d0
  passcuts_native_born=passcuts(p,rwgt)
end function
subroutine compute_born()
  use flow_fixture
  use mint_module
  born_calls=born_calls+1
  born_wgt_mint=5d0
  call add_record(1d0,2,1)
end subroutine
subroutine compute_nbody_noborn()
  use flow_fixture
  use mint_module
  double precision :: virtual_over_born
  common/c_vob/virtual_over_born
  virt_wgt_mint=7d0
  virtual_over_born=9d0
  call add_record(2d0,3,1)
end subroutine
subroutine sborn_frame(p,weight)
  double precision :: p(0:3,4),weight
  weight=1d0
end subroutine
subroutine determine_partner(flow,father,partner)
  integer :: flow,father,partner
  father=3
  partner=1
end subroutine
subroutine init_process_module_n1body_wrapper(flow)
  integer :: flow
  if(flow.eq.0)error stop 'invalid flow reached shower setup'
end subroutine
subroutine include_born_flow_weight(probability,proposal)
  double precision :: probability,proposal
  if(probability.le.0d0.or.proposal.le.0d0)error stop 'invalid flow reached weight evaluation'
end subroutine
subroutine advance_native_flows(state,emission,p,pc,cb,cr,probne,valid)
  use mc_point_state, only: native_real_emission,native_flow_cursor
  use flow_fixture
  type(native_flow_cursor) state
  type(native_real_emission) emission
  double precision :: p(0:3,5),pc(0:3,5),probne
  logical :: cb,cr,valid
  integer :: fold,ifold_counter
  common/cfl/fold,ifold_counter
  valid=.true.
  nlo_calls=nlo_calls+1
  if(mc_S_only)s_only_calls=s_only_calls+1
  call add_record(3d0*last_prefactor_weight,4,1)
  if(fail_weight_stage.eq.6.and.ifold_counter.eq.fail_weight_fold)then
    nonfinite_contribution=.true.
    valid=.false.
  endif
end subroutine
subroutine advance_native_histories(h,flow_state,emission,first,p,pl,pc,jac,vw,sw,bf,point,valid)
  use mc_native_points, only: native_history_cursor,native_flow_cursor
  use mc_point_state, only: native_real_emission
  use, intrinsic :: ieee_arithmetic
  use flow_fixture
  use fks_phase_space
  implicit none
  integer :: first,fold,ifold_counter,flow
  common/cfl/fold,ifold_counter
  double precision :: p(0:3,5),pl(0:3,5),pc(0:3,5),jac,vw,sw,bf,factor
  type(fks_phase_space_point),intent(in) :: point
  type(native_history_cursor),intent(inout) :: h
  type(native_flow_cursor),intent(inout) :: flow_state
  type(native_real_emission),intent(inout) :: emission
  logical,intent(out) :: valid
  native_calls=native_calls+1
  call add_record(4d0*vw,1,1)
  if(ifold_counter.eq.fail_weight_fold)then
    if(fail_weight_stage.eq.1)nonfinite_contribution=.true.
    if(fail_weight_stage.eq.2)wgt(1,icontr)=bad_weight
  endif
  if(ifold_counter.eq.fail_native_fold.and.fail_kinematics)then
    valid=.false.
    rejected_mc_kinematics_points=rejected_mc_kinematics_points+1
    return
  endif
  if(ifold_counter.eq.fail_native_fold)values(2)=ieee_value(0d0,ieee_quiet_nan)
  call get_born_flow(flow,factor)
  valid=flow.ne.0.and..not.nonfinite_contribution
end subroutine
subroutine fill_mint_function_NLOPS(answer,n1body)
  use flow_fixture
  double precision :: answer(6),n1body
  if(fail_weight_stage.eq.5)then
    nonfinite_contribution=.true.
    return
  endif
  answer=sum(wgt(1,1:icontr))
  n1body=answer(1)
end subroutine

subroutine include_PDF_and_alphas
  use flow_fixture
  if(fail_weight_stage.eq.3)wgts(1,icontr)=bad_weight
  if(fail_weight_stage.eq.4)parton_iproc(1,icontr)=bad_weight
end subroutine

subroutine compute_prefactors_n1body(vegas_weight,jac)
  use flow_fixture,only: last_prefactor_weight
  double precision :: vegas_weight,jac
  last_prefactor_weight=vegas_weight
end subroutine

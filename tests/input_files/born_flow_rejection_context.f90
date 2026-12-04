module flow_fixture
  use weight_lines
  implicit none
  double precision :: values(3)=[1d0,3d0,0d0],uniform=0.5d0,last_grid_weight=-1d0
  integer :: n_groups=1,group_labels(8)=1,group_pick=1,ini_fin=0
  real(8) :: group_prob(8)=1d0,born_jac
  logical :: observe_lanes=.false.
  integer :: draws=0,born_calls=0,fail_native_fold=0,surrogate_fit_calls=0
  integer :: nlo_calls=0,s_only_calls=0,native_calls=0
  integer :: sector_draws=0
  double precision :: last_prefactor_weight=1d0
  logical :: real_point_active=.false.,born_cuts=.true.
  logical :: outer_no_endpoint=.false.,real_no_endpoint=.false.
  logical :: no_event_projection=.false.
  logical :: fail_kinematics=.false.
  integer :: fail_weight_fold=0,fail_weight_stage=0
  ! A fold whose real-emission momenta could not be generated.
  integer :: invalid_real_fold=0
  double precision :: bad_weight=0d0
contains
  subroutine add_record(value,kind,owner)
    double precision :: value
    integer :: kind,owner
    icontr=icontr+1
    itype(icontr)=kind
    nFKS(icontr)=owner
    event_nFKS(icontr)=owner
    wgt(:,icontr)=value
    wgts(1,icontr)=value
    niproc(icontr)=1
    parton_iproc(1,icontr)=value
  end subroutine
end module

module fks_phase_space_data
  implicit none
  double precision :: p_born(0:3,4)=1d0,p1_cnt(0:3,5,0:2)=1d0,jac_cnt(0:2)=1d0
end module

module fks_phase_space
  use fks_phase_space_data
  use flow_fixture, only: outer_no_endpoint,real_no_endpoint,no_event_projection,born_jac,observe_lanes,invalid_real_fold
  implicit none
  type fks_born_point
    logical :: valid=.false.,event_projection=.true.
    double precision :: p(0:3,4)=1d0,xbjrk(2)=0.2d0
  end type
  type fks_phase_space_point
    double precision :: p(0:3,5)=1d0,p_lab(0:3,5)=1d0,p_cms(0:3,5)=1d0
    integer :: config=1
    real(8) :: weight=1d0
    type(fks_born_point) :: born
  end type
contains
  subroutine capture_fks_phase_space(point)
    type(fks_phase_space_point) point
  end subroutine
  subroutine restore_fks_phase_space(point)
    type(fks_phase_space_point) point
  end subroutine
  subroutine initialize_fks_phase_space(config)
    integer config
  end subroutine
  subroutine generate_born_contribution(ndim,config,jac,x,point,cached_born)
    integer :: ndim,config
    double precision :: jac,x(99)
    type(fks_phase_space_point) :: point
    type(fks_born_point),optional :: cached_born
    integer :: i_fks,j_fks
    common/fks_indices/i_fks,j_fks
    if(observe_lanes.and.point%born%valid)error stop 'Inherited sampled Born at fresh fold'
    born_jac=jac
    point=fks_phase_space_point()
    point%born%event_projection=.not.no_event_projection
    p_born=1d0
    p1_cnt=1d0
    p1_cnt(:,i_fks,0)=0d0
    if(outer_no_endpoint)p1_cnt(0,1,0)=-99d0
    if(present(cached_born))cached_born=point%born
  end subroutine
  subroutine generate_real_phase_space(ndim,config,jac,x,point,cached_born)
    integer :: ndim,config
    double precision :: jac,x(99)
    type(fks_phase_space_point) :: point
    type(fks_born_point),optional :: cached_born
    integer :: i_fks,j_fks,fold,ifold_counter
    common/fks_indices/i_fks,j_fks
    common/cfl/fold,ifold_counter
    point=fks_phase_space_point()
    point%born%event_projection=.not.no_event_projection
    if(ifold_counter.eq.invalid_real_fold)point%p(0,1)=-99d0
    p1_cnt(:,:,0)=1d0
    p1_cnt(:,i_fks,0)=0d0
    ! The reference sector itself, at the same radiation coordinates.
    if(real_no_endpoint)p1_cnt(0,1,0)=-99d0
    if(present(cached_born))cached_born=point%born
  end subroutine
end module

module mc_native_context
  use flow_fixture, only: real_point_active
  implicit none
  logical :: native_mapping=.false.,shared_real_active=.false.
  type native_provider_request
    integer :: slot
  end type
  type native_provider_point_state
    integer :: slot
  end type
contains
  subroutine mc_capture_provider_point(state)
    type(native_provider_point_state) state
  end subroutine
  subroutine mc_restore_provider_model(state)
    type(native_provider_point_state) state
  end subroutine
  subroutine mc_activate_provider_point(state,model_is_active)
    logical,optional :: model_is_active
    type(native_provider_point_state) state
  end subroutine
  subroutine mc_prepare_provider_request(provider,p,owner,seq,fold)
    use iso_fortran_env, only: int64
    type(native_provider_request) provider
    real(8) p(0:3,5)
    integer(int64) owner
    integer seq,fold
    error stop 'Rejected mock has no pending real requests'
  end subroutine
  subroutine mc_consume_provider_result(provider,w,split,owner,seq,fold)
    use iso_fortran_env, only: int64
    integer(int64) owner
    integer seq,fold
    type(native_provider_request) provider
    real(8) w,split(*)
    error stop 'Rejected mock has no pending real requests'
  end subroutine
  subroutine mc_begin_real_point(p)
    double precision :: p(0:3,5)
    if(real_point_active)error stop 'real-point cache was not closed'
    real_point_active=.true.
  end subroutine
  subroutine mc_end_real_point()
    if(.not.real_point_active)error stop 'real-point cache closed twice'
    real_point_active=.false.
  end subroutine
end module

module mint_module
  use FKSParams
  use flow_fixture,only: sector_draws
  ! The production evaluation modes, not a copy.
  use mint_evaluation
  implicit none
  integer,parameter :: ndimmax=5,nintegrals=6,max_fold=32
  integer :: iconfig=1,ndim=5,ifold(5)=[1,1,3,1,1]
  integer :: ifold_energy=3,ifold_yij=4,ifold_phi=5
  integer :: born_spread_sector_fold(32)=1
  logical :: born_spread_learning=.false.
  logical :: sector_learning_active=.false.
  integer :: learning_registers=0,learning_begins=0,learning_selects=0,learning_rejects=0
  integer :: learning_selected_slot=0
  logical :: new_point=.true.,pass_cuts_check=.false.
  double precision :: virt_wgt_mint(0:1)=0d0,born_wgt_mint(0:1)=0d0
contains
  subroutine sector_learning_begin_point
    if(.not.point_evaluation%learning_probe)return
    learning_begins=learning_begins+1
    learning_selected_slot=0
  end subroutine
  subroutine sector_learning_select_slot(slot)
    integer :: slot
    if(.not.sector_learning_active)return
    if(learning_selected_slot.ne.0.and.slot.ne.learning_selected_slot)error stop 'probe changed Born slot'
    learning_selected_slot=slot
    learning_selects=learning_selects+1
  end subroutine
  subroutine sector_learning_reject_point
    if(point_evaluation%learning_probe)learning_rejects=learning_rejects+1
  end subroutine
  subroutine resample_sector_radiation(x,updated,ratio,sector_id)
    ! Like production, a function of the point and the sector only.
    double precision :: x(ndimmax),updated(ndimmax),ratio
    integer :: sector_id
    updated=x
    ratio=1d0
    if(sector_learning_active)then
      sector_draws=sector_draws+1
      updated(3:4)=[x(3)+0.1d0*sector_id,0.3d0]
      ratio=2d0
    endif
  end subroutine
  subroutine born_spread_set_point(ifl,u,v)
    integer :: ifl
    double precision :: u,v
  end subroutine
  subroutine born_spread_set_sector(ifl,isector)
    integer :: ifl,isector
    born_spread_sector_fold(ifl)=isector
  end subroutine
end module

module mc_counterterms
  implicit none
  integer :: fksfather=3
  double precision :: gfactsf=1d0,gfactcl=1d0
contains
  double precision function mc_shower_scale_mass()
    mc_shower_scale_mass=0d0
  end function
end module

module process_module
  logical :: qed_matching=.false.
  integer,parameter :: ndelH=5
end module

module scale_module
  implicit none
  integer :: born_flow_picked=0
  double precision :: emsca_H(1,32,5,5)=1d0
  double precision :: shower_scale_n1body(5,5)=1d0,shower_scale_nbody(4,4)=1d0
  ! The FxFx real clustering records kept: (sector, fold) and validity.
  integer :: nclustering_saves=0,saved_clustering(2,8)=0
  logical :: saved_clustering_valid(8)=.false.
contains
  subroutine save_event_clustering_H(ifks,ifold,valid)
    integer,intent(in) :: ifks,ifold
    logical,intent(in) :: valid
    nclustering_saves=nclustering_saves+1
    saved_clustering(:,nclustering_saves)=[ifks,ifold]
    saved_clustering_valid(nclustering_saves)=valid
  end subroutine
end module

subroutine register_sector_learning_layout(slot,n,sectors)
  use mint_module,only: learning_registers,sector_learning_active
  integer :: slot,n,sectors(n)
  if(.not.sector_learning_active)return
  if(slot.ne.1.or.n.ne.1.or.any(sectors.ne.1))error stop 'bad complete slot registration'
  learning_registers=learning_registers+1
end subroutine

subroutine virt_surrogate_fit_point
  use flow_fixture,only: surrogate_fit_calls
  ! Production fits only points with the exact virtual (vs_vcomp), which a
  ! probe never evaluates (test_learning_probe_virtual); count the calls.
  surrogate_fit_calls=surrogate_fit_calls+1
end subroutine

module mc_shower_state
  type native_shower_state
    integer :: slot
  end type
contains
  subroutine park_native_shower(state)
    type(native_shower_state) state
  end subroutine
  subroutine activate_native_shower(state)
    type(native_shower_state) state
  end subroutine
  subroutine materialize_native_shower()
  end subroutine
  subroutine forget_parked_shower()
  end subroutine
end module

integer(8) function native_provider_result_bytes()
  native_provider_result_bytes=0_8
end function

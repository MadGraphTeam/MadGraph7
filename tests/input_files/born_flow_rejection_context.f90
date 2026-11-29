module flow_fixture
  use weight_lines
  implicit none
  double precision :: values(3)=[1d0,3d0,0d0],uniform=0.5d0,last_grid_weight=-1d0
  integer :: draws=0,born_calls=0,fail_native_fold=0
  integer :: nlo_calls=0,s_only_calls=0,native_calls=0
  logical :: real_point_active=.false.,born_cuts=.true.
  logical :: outer_no_endpoint=.false.,real_no_endpoint=.false.
  logical :: no_event_projection=.false.
  logical :: fail_kinematics=.false.
  integer :: fail_weight_fold=0,fail_weight_stage=0
  ! A fold whose real-emission momenta could not be generated.
  integer :: invalid_real_fold=0
  double precision :: bad_weight=0d0
contains
  subroutine add_record(value)
    double precision :: value
    icontr=icontr+1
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
  use flow_fixture, only: outer_no_endpoint,real_no_endpoint,no_event_projection,invalid_real_fold
  implicit none
  type born_fixture
    logical :: valid=.false.,event_projection=.true.
    double precision :: p(0:3,4)=1d0,xbjrk(2)=0.2d0
  end type
  type fks_phase_space_point
    double precision :: p(0:3,5)=1d0,p_lab(0:3,5)=1d0,p_cms(0:3,5)=1d0
    type(born_fixture) :: born
  end type
contains
  subroutine generate_born_contribution(ndim,config,jac,x,point)
    integer :: ndim,config
    double precision :: jac,x(99)
    type(fks_phase_space_point) :: point
    integer :: i_fks,j_fks
    common/fks_indices/i_fks,j_fks
    point=fks_phase_space_point()
    point%born%event_projection=.not.no_event_projection
    p_born=1d0
    p1_cnt=1d0
    p1_cnt(:,i_fks,0)=0d0
    if(outer_no_endpoint)p1_cnt(0,1,0)=-99d0
  end subroutine
  subroutine generate_real_phase_space(ndim,config,jac,x,point)
    integer :: ndim,config
    double precision :: jac,x(99)
    type(fks_phase_space_point) :: point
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
  end subroutine
end module

module mc_native_context
  use flow_fixture, only: real_point_active
  implicit none
contains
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
  implicit none
  integer,parameter :: ndimmax=5,nintegrals=6,max_fold=8
  integer :: iconfig=1,ndim=5,ifold(5)=[1,1,3,1,1]
  integer :: ifold_energy=3,ifold_yij=4,ifold_phi=5
  integer :: born_spread_sector_fold(8)=1
  logical :: born_spread_learning=.false.
  logical :: new_point=.true.,pass_cuts_check=.false.
  double precision :: virt_wgt_mint(0:1)=0d0,born_wgt_mint(0:1)=0d0
contains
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
  double precision :: emsca_H(1,8,5,5)=1d0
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

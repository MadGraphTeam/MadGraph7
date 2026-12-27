module weight_lines
  logical :: mc_H_only=.false.
end module

module mc_native_context
  integer :: active_context=1,local_context=1
  type result_type
    double precision :: diagrams(3)
  end type
  type(result_type) :: native_result
end module

program check_resonance_partition
  use fks_phase_space_data, only: pb => p_born,pbe => p_born_ev,pe => p_ev,pbn => p_born_norad
  use weight_lines, only: mc_H_only
  use mc_native_context
  implicit none
  integer,parameter :: nexternal=5,lmaxconfigs=3,max_branch=3,fks_configs=1
  double precision :: g,total,outer,native,mc,soft,counter,emission,born_counter,born_emission
  double precision :: wgt_me_born,wgt_me_real
  common/c_wgt_ME_tree/wgt_me_born,wgt_me_real
  integer :: requests
  common/test_coupling/g,requests
  double precision :: masses(-5:0,3,0:1),widths(-5:0,3,0:1)
  integer :: forests(2,-3:-1,3,0:1),sprops(-3:-1,3,0:1),tprids(-3:-1,3,0:1),maps(0:3,0:1)
  common/c_configurations/masses,widths,forests,sprops,tprids,maps
  integer :: mapconfig(0:3),iforest(2,-3:-1,3),sprop(-3:-1,3),tprid(-3:-1,3)
  logical :: forcebw(-3:-1,3)
  common/MC_NATIVE_BORN_TOPOLOGY/mapconfig,iforest,sprop,tprid,forcebw
  integer :: config,c,group_of(3)
  common/to_mconfigs/config
  logical :: evpr,granny,chain(-5:5),realchain(-5:5)
  integer :: igranny,iaunt
  common/to_use_evpr/evpr
  common/c_granny_res/igranny,iaunt,granny,chain,realchain
  double precision :: symmetry,fr,fs,fc,fdc,fsc,fdsc(4),fms,fmh,fss,fsh,fcs,fch,fscs,fsch
  common/dsymfactor/symmetry
  common/factor_n1body/fr,fs,fc,fdc,fsc,fdsc
  common/factor_n1body_NLOPS/fss,fsh,fcs,fch,fscs,fsch,fms,fmh
  double precision,external :: mc_outer_channel_weight,native_recoil_weight

  maps=0
  maps(:,0)=[3,1,2,3]
  mapconfig=maps(:,0)
  group_of=[1,2,2]
  evpr=.true.
  symmetry=1d0
  pe=0d0
  pe(0,1:2)=300d0
  pbe=0d0
  pbe(0,1:2)=200d0
  total=0d0
  do c=1,3
    config=c
    pb=pbe
    ! Production and decay charts have different Born projections, and
    ! mixed Born orders respond differently to the coupling scale.
    if(c.gt.1)pb(0,1:2)=100d0
    granny=c.gt.1
    call set_alphas(pe)
    fr=1d0
    requests=0
    call native_channel_weights(counter,emission,born_counter,born_emission)
    if(abs(born_emission-21d0).gt.1d-12.or. &
         abs(born_counter-merge(21d0,3d0,c.eq.1)).gt.1d-12)error stop 'Born matrix elements of the weights'
    ! One Born for both weights, unless the projections differ.
    if(requests.ne.merge(1,2,c.eq.1))error stop 'number of Born requests'
    call include_multichannel_enhance(2,emission)
    outer=mc_outer_channel_weight()
    if(abs(fr-outer).gt.1d-14)error stop 'outer real partition differs'
    if(abs(g-3d0).gt.1d-14)error stop 'real coupling not restored'
    total=total+fr
  enddo
  if(abs(total-1d0).gt.1d-14)error stop 'real charts do not sum to unity'

  pb(0,1:2)=100d0
  mc=0d0
  soft=0d0
  do c=2,3
    config=c
    fms=1d0
    fmh=1d0
    call set_alphas(pe)
    call native_channel_weights(counter,emission,born_counter,born_emission)
    call include_multichannel_enhance(4,counter)
    mc=mc+fms
    fs=1d0
    call include_multichannel_enhance(3,counter)
    soft=soft+fs
  enddo
  call set_alphas(pe)
  do active_context=1,2
    native=native_recoil_weight(pb,2,group_of)
    if(abs(mc-native).gt.1d-14.or.abs(soft-native).gt.1d-14) &
         error stop 'native recoil group differs from outer MC/G weights'
    if(abs(g-3d0).gt.1d-14)error stop 'native coupling not restored'
  enddo
  active_context=local_context

  ! Without event projection the real emission takes the weight of the Born
  ! of its counterterms, or that of its own Born if there is none.
  evpr=.false.
  pbn=0d0
  pbn(0,1:2)=250d0
  requests=0
  call native_channel_weights(counter,emission,born_counter,born_emission)
  if(emission.ne.counter.or.requests.ne.1)error stop 'weights without event projection'
  pb(0,1:2)=-100d0
  requests=0
  call native_channel_weights(counter,emission,born_counter,born_emission)
  if(counter.ne.0d0.or.requests.ne.1.or. &
       abs(emission-2.5d0**4/(1d0+2.5d0**2+2.5d0**4)).gt.1d-14)error stop 'weights without a soft Born'
  pbe(0,1:2)=-100d0
  call native_channel_weights(counter,emission,born_counter,born_emission)
  if(counter.ne.0d0.or.emission.ne.0d0)error stop 'weights without any Born'

  ! The native densities of the H sum have no channel weight.
  mc_H_only=.true.
  requests=0
  wgt_me_born=7d0
  call native_channel_weights(counter,emission,born_counter,born_emission)
  if(born_counter.ne.7d0.or.born_emission.ne.7d0)error stop 'Born matrix elements of the H sum'
  if(counter.ne.1d0.or.emission.ne.1d0.or.requests.ne.0)error stop 'weights of the H sum'
  print *, 'PASS resonance partitions and mixed Born orders'
end program

subroutine set_alphas(p)
  implicit none
  double precision :: p(0:3,*),g
  integer :: requests
  common/test_coupling/g,requests
  g=(p(0,1)+p(0,2))/200d0
end subroutine

subroutine sborn_native(p,ans)
  use mc_native_context
  implicit none
  double precision :: p(0:3,*),ans,g,amp2(3),jamp2(0:1)
  integer :: requests
  double precision :: wgt_me_born,wgt_me_real
  common/test_coupling/g,requests
  common/to_amps/amp2,jamp2
  common/c_wgt_ME_tree/wgt_me_born,wgt_me_real
  requests=requests+1
  native_result%diagrams=[1d0,g**2,g**4]
  ans=sum(native_result%diagrams)
  wgt_me_born=ans
  amp2=native_result%diagrams
  if(active_context.ne.local_context)amp2=-1d0
end subroutine

subroutine sborn_frame(p,ans)
  implicit none
  double precision :: p(0:3,*),ans
  call sborn_native(p,ans)
end subroutine

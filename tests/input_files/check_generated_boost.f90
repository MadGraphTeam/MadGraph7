! Boosts of generated real momenta out of the underlying Born CM frame.
! An ISR emission with z=shat_born/shat << 1 places the real CM at a
! rapidity of about log(1/z)/2 in that frame. One light-cone component
! of each final leg is then O(1/z) smaller than the other, and E-|pz|
! of the stored momentum loses it. The generic frame change scales this
! difference back to lab size; boost_generated_momenta recovers it from
! the model mass shell, p+ p- = m^2 + pt^2, first.

subroutine check_generated_boost()
  ! Analytic on-shell events, moved into a highly boosted generation
  ! frame by exact light-cone scaling and then rounded.
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use fks_phase_space_helpers, only: boost_generated_momenta,boost_n1_to_lab, &
       boost_n1_to_its_cms
  implicit none
  include 'nexternal.inc'
  double precision,parameter :: yborns(13)=[-10d0,-8d0,-6d0,-4d0,-2d0,-.5d0,0d0, &
       .5d0,2d0,4d0,6d0,8d0,10d0]
  double precision,parameter :: tight=1d-12
  ! Final-state three-momenta in GeV; the last leg balances pt.
  double precision,parameter :: kt(2,2)=reshape([30d0,-20d0,-12d0,41d0],[2,2])
  double precision,parameter :: kz(3)=[55d0,-160d0,40d0]
  double precision :: mass(nexternal),lab(0:3,nexternal),lc(2,nexternal),cmlc(2,nexternal)
  double precision :: p(0:3,nexternal),plab(0:3,nexternal),pcm(0:3,nexternal)
  double precision :: generic(0:3,nexternal),genericcm(0:3,nexternal),back(0:3,nexternal)
  double precision :: gen(0:3,nexternal),gencm(0:3,nexternal),ycm,yb,dummy
  double precision :: worst,worst_generic_moderate,worst_generic_large,worst_shell_generic
  double precision :: err
  integer :: mass_case,iy,i

  worst=0d0
  worst_generic_moderate=0d0
  worst_generic_large=huge(1d0)
  worst_shell_generic=huge(1d0)
  do mass_case=0,1
    ! gg > ggg, and gg > tt~g with the same three-momenta.
    mass=0d0
    if(mass_case.eq.1)mass(3:4)=173d0
    lab=0d0
    lab(1:2,3)=kt(:,1)
    lab(1:2,4)=kt(:,2)
    lab(1:2,5)=-kt(:,1)-kt(:,2)
    lab(3,3:5)=kz
    do i=3,nexternal
      lab(0,i)=sqrt(mass(i)**2+sum(lab(1:3,i)**2))
      lc(:,i)=light_cone(lab(:,i),mass(i))
    enddo
    ! Massless beams from exact light-cone momentum conservation.
    lc(1,1)=sum(lc(1,3:nexternal))
    lc(2,1)=0d0
    lc(1,2)=0d0
    lc(2,2)=sum(lc(2,3:nexternal))
    do i=1,2
      lab(0,i)=(lc(1,i)+lc(2,i))/2d0
      lab(3,i)=(lc(1,i)-lc(2,i))/2d0
    enddo
    ycm=log(lc(1,1)/lc(2,2))/2d0
    cmlc(1,:)=lc(1,:)*exp(-ycm)
    cmlc(2,:)=lc(2,:)*exp(ycm)
    do iy=1,size(yborns)
      yb=yborns(iy)
      ! The stored generation-frame momentum keeps E and pz only.
      p=0d0
      do i=1,nexternal
        call from_light_cone(lc(1,i)*exp(-yb),lc(2,i)*exp(yb),lab(1:2,i),p(:,i))
      enddo
      call boost_generated_momenta(p,mass,yb,plab,pcm)
      call boost_n1_to_lab(p,generic,-yb)
      call boost_n1_to_its_cms(p,genericcm,dummy)
      if(.not.all(ieee_is_finite(plab)).or..not.all(ieee_is_finite(pcm))) &
           error stop 'nonfinite generated boost'
      ! The beams never use the mass shell and match the generic boost.
      if(any(plab(:,1:2).ne.generic(:,1:2)).or.any(pcm(:,1:2).ne.genericcm(:,1:2))) &
           error stop 'generated boost changed the incoming momenta'
      err=max(lc_error(plab,lc),lc_error(pcm,cmlc), &
           shell_error(plab,mass),shell_error(pcm,mass), &
           conservation_error(plab),conservation_error(pcm))
      worst=max(worst,err)
      if(err.gt.tight)then
        write(*,*) 'generated boost',mass_case,yb,err
        error stop 'generated boost lost the on-shell light-cone components'
      endif
      ! Both directions use the routine: lab -> generation -> lab.
      call boost_generated_momenta(lab,mass,-yb,gen,gencm)
      call boost_generated_momenta(gen,mass,yb,back,gencm)
      err=max(lc_error(back,lc),lc_error(gencm,cmlc))
      if(err.gt.tight)then
        write(*,*) 'generated boost round trip',mass_case,yb,err
        error stop 'generated boost round trip'
      endif
      err=max(lc_error(generic,lc),shell_error(generic,mass),conservation_error(generic))
      if(abs(yb).le.2d0)then
        ! Ordinary boosts: unchanged up to roundoff.
        worst_generic_moderate=max(worst_generic_moderate,err, &
             maxval(abs(plab-generic))/maxval(abs(lab)))
      elseif(abs(yb).ge.8d0)then
        ! Here the generic boost must show the cancellation.
        worst_generic_large=min(worst_generic_large,err)
        worst_shell_generic=min(worst_shell_generic,shell_error(generic,mass))
      endif
    enddo
  enddo
  write(*,*) 'generated boost worst error, generic |y|<=2, generic |y|>=8 (min), generic shell (min):', &
       worst,worst_generic_moderate,worst_generic_large,worst_shell_generic
  ! The generic boost itself loses up to e^(2|y|) ulps of the smaller component.
  if(worst_generic_moderate.gt.10d0*tight) &
       error stop 'generated boost differs from the generic boost at moderate rapidity'
  if(worst_generic_large.lt.100d0*tight.or.worst_shell_generic.lt.100d0*tight) &
       error stop 'no E-|pz| cancellation in the generic boost'
  call check_generated_boost_limits()
contains
  function light_cone(v,m) result(pm)
    ! Accurate (p+,p-): the smaller one from the mass shell.
    double precision,intent(in) :: v(0:3),m
    double precision :: pm(2)
    if(v(3).ge.0d0)then
      pm(1)=v(0)+v(3)
      pm(2)=(m**2+sum(v(1:2)**2))/pm(1)
    else
      pm(2)=v(0)-v(3)
      pm(1)=(m**2+sum(v(1:2)**2))/pm(2)
    endif
  end function light_cone

  subroutine from_light_cone(plus,minus,pt,v)
    double precision,intent(in) :: plus,minus,pt(2)
    double precision,intent(out) :: v(0:3)
    v(0)=(plus+minus)/2d0
    v(1:2)=pt
    v(3)=(plus-minus)/2d0
  end subroutine from_light_cone

  double precision function lc_error(q,ref)
    ! Relative error of each final-leg light-cone component. The test
    ! frames have moderate rapidities, so E+-pz is formed accurately.
    double precision,intent(in) :: q(0:3,nexternal),ref(2,nexternal)
    integer :: k
    lc_error=0d0
    do k=3,nexternal
      lc_error=max(lc_error,abs(q(0,k)+q(3,k)-ref(1,k))/ref(1,k), &
           abs(q(0,k)-q(3,k)-ref(2,k))/ref(2,k))
    enddo
  end function lc_error

  double precision function shell_error(q,m)
    double precision,intent(in) :: q(0:3,nexternal),m(nexternal)
    integer :: k
    shell_error=0d0
    do k=3,nexternal
      shell_error=max(shell_error,abs((q(0,k)+q(3,k))*(q(0,k)-q(3,k)) &
           -sum(q(1:2,k)**2)-m(k)**2)/(m(k)**2+sum(q(1:2,k)**2)))
    enddo
  end function shell_error

  double precision function conservation_error(q)
    double precision,intent(in) :: q(0:3,nexternal)
    conservation_error=maxval(abs(sum(q(:,1:2),dim=2)-sum(q(:,3:nexternal),dim=2))) &
         /sqrt(4d0*q(0,1)*q(0,2))
  end function conservation_error
end subroutine check_generated_boost

subroutine check_generated_boost_limits()
  ! Legs at rest, exactly on a beam axis and exactly soft.
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use fks_phase_space_helpers, only: boost_generated_momenta,boost_n1_to_lab
  implicit none
  include 'nexternal.inc'
  double precision,parameter :: m=173d0
  double precision :: mass(nexternal),p(0:3,nexternal),plab(0:3,nexternal)
  double precision :: pcm(0:3,nexternal),generic(0:3,nexternal),yb,delta
  integer :: iy,side

  mass=0d0
  mass(3)=m
  do iy=-1,1
    yb=10d0*iy
    do side=-1,1
      p=0d0
      p(:,1)=[400d0,0d0,0d0,400d0]
      p(:,2)=[300d0,0d0,0d0,-300d0]
      ! side=0 is exactly at rest; otherwise slowly moving either way.
      delta=side*1d-9*m
      p(:,3)=[sqrt(m**2+delta**2),0d0,0d0,delta]
      p(:,4)=[250d0,0d0,0d0,merge(250d0,-250d0,side.lt.0)]
      call boost_generated_momenta(p,mass,yb,plab,pcm)
      call boost_n1_to_lab(p,generic,-yb)
      if(.not.all(ieee_is_finite(plab)).or..not.all(ieee_is_finite(pcm))) &
           error stop 'nonfinite generated boost limit'
      ! Without cancellation both boosts agree to roundoff.
      if(abs(plab(0,3)-(p(0,3)*cosh(yb)+delta*sinh(yb))) &
           +abs(plab(3,3)-(p(0,3)*sinh(yb)+delta*cosh(yb))) &
           .gt.1d-14*m*cosh(yb).or.maxval(abs(plab(:,3)-generic(:,3))).gt.1d-14*m*cosh(yb)) &
           error stop 'generated boost of a slow massive leg'
      ! At rest neither light-cone component is replaced.
      if(side.eq.0.and.any(plab(:,3).ne.generic(:,3))) &
           error stop 'generated boost of a massive leg at rest'
      ! The empty light-cone component of an axial massless leg stays zero.
      if(any(plab(1:2,4).ne.0d0).or.min(abs(plab(0,4)+plab(3,4)), &
           abs(plab(0,4)-plab(3,4))).ne.0d0) &
           error stop 'generated boost of an axial massless leg'
      ! An exactly soft leg stays exactly zero.
      if(any(plab(:,5).ne.0d0).or.any(pcm(:,5).ne.0d0)) &
           error stop 'generated boost of an exactly soft leg'
    enddo
  enddo
end subroutine check_generated_boost_limits

subroutine check_dijet_generated_boost()
  ! A gg > ggg real event at 13 TeV that the generic boost has moved off
  ! shell. Legs 3 and 4 are a 5.8 GeV gluon pair, the Born of the outer
  ! beam-2 ISR sector with z=4.2e-6. Spectator 5 has m^2=-1.1e-4 GeV^2, so
  ! two final-state native histories reject the event. Regenerating the
  ! outer sector from its native Born must give an on-shell event that
  ! every native history accepts.
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  use fks_phase_space_data, only: initial_recoil_leg,resonance_recoil, &
       tau_Born_lower_bound,tau_lower_bound,tau_lower_bound_resonance
  use fks_phase_space, only: generate_native_momenta,fks_phase_space_point
  use fks_phase_space_helpers, only: boost_n1_to_lab
  use mc_native_context, only: native_mapping
  use FKSParams, only: FKSISRMapping
  implicit none
  include 'nexternal.inc'
  include 'run.inc'
  double precision :: pmass(nexternal)
  common/to_mass/pmass
  integer :: ifks,jfks,config
  common/fks_indices/ifks,jfks
  common/to_mconfigs/config
  logical :: nbody,evpr,fixed_order,nlo_ps,softtest,colltest
  common/cnbody/nbody
  common/to_use_evpr/evpr
  common/c_fnlo_nlops/fixed_order,nlo_ps
  common/sctests/softtest,colltest
  double precision :: omx(2)
  common/to_ee_omx1/omx
  double precision,parameter :: offshell(0:3,5)=reshape([ &
       9.79411224818521532d2,0d0,0d0,9.79411224818521532d2, &
       2.07600476244205447d3,0d0,0d0,-2.07600476244205447d3, &
       9.30858514815501508d1,-4.61418657035834201d1,-3.92824390733253850d1,7.06597053198433116d1, &
       9.55790885235589826d2,-4.76038768018655219d2,-4.18793898257437775d2,7.15216735280370699d2, &
       2.00653925052877776d3,5.22180633722238667d2,4.58076337330763124d2,-1.88246997823840502d3], &
       [4,5])
  ! An ordinary dijet+jet event for the moderate-rapidity comparison.
  double precision,parameter :: moderate(3,3)=reshape([ &
       300d0,100d0,400d0,-250d0,-150d0,-900d0,-50d0,50d0,120d0],[3,3])
  double precision :: lab(0:3,nexternal),p(0:3,nexternal),outlab(0:3,nexternal)
  double precision :: cms(0:3,nexternal),generic(0:3,nexternal),jac,shat,error
  double precision :: worst,worst_moderate,shell_generic,replay,worst_replay
  type(fks_phase_space_point) :: point
  integer :: orientation,i,rejected
  logical :: pass

  native_mapping=.true.
  fixed_order=.false.
  nlo_ps=.true.
  FKSISRMapping=2
  ebeam=6500d0
  lpp=1
  pmass=0d0
  omx=0d0
  nbody=.false.
  evpr=.true.
  softtest=.false.
  colltest=.false.
  config=1
  tau_Born_lower_bound=0d0
  tau_lower_bound=0d0
  tau_lower_bound_resonance=0d0
  initial_recoil_leg=0
  resonance_recoil=.false.
  worst=0d0
  worst_moderate=0d0
  shell_generic=huge(1d0)
  worst_replay=0d0
  do orientation=-1,1,2
    ! orientation=-1 mirrors the event: the outer sector is beam-1 ISR.
    lab=offshell
    if(orientation.eq.-1)then
      lab(:,1)=offshell(:,2)
      lab(:,2)=offshell(:,1)
      lab(3,:)=-lab(3,:)
    endif
    shat=4d0*lab(0,1)*lab(0,2)
    if(lab(0,5)**2-sum(lab(1:3,5)**2).gt.-1d-12*shat) &
         error stop 'the spectator of the dijet event is on shell'
    call check_histories(lab,rejected,replay)
    if(rejected.eq.0) &
         error stop 'every native history accepts the off-shell dijet event'
    ifks=5
    jfks=merge(2,1,orientation.eq.1)
    call generate_native_momenta(lab,p,outlab,cms,jac,pass,point)
    if(.not.pass.or..not.ieee_is_finite(jac).or.jac.le.0d0) &
         error stop 'dijet outer ISR generation failed'
    if(point%born%shat/shat.gt.1d-5.or.abs(point%born%ycm).lt.5d0) &
         error stop 'dijet event outside of the asymmetric ISR region'
    ! Far inside the get_recoil tolerance of 1e-12*shat.
    error=maxval([(abs(outlab(0,i)**2-sum(outlab(1:3,i)**2)),i=3,5)])/shat
    worst=max(worst,error)
    if(error.gt.1d-14.or.event_error(outlab,lab).gt.1d-10)then
      write(*,*) 'dijet generated event',orientation,error,event_error(outlab,lab)
      error stop 'dijet generated real event is off shell or moved'
    endif
    call check_histories(outlab,rejected,replay)
    worst_replay=max(worst_replay,replay)
    if(rejected.ne.0)then
      write(*,*) 'dijet native histories',orientation,rejected
      error stop 'dijet native history rejected the generated real event'
    endif
    ! The generic frame change of the same generated momenta.
    call boost_n1_to_lab(p,generic,-point%born%ycm)
    shell_generic=min(shell_generic,maxval([(abs(generic(0,i)**2-sum(generic(1:3,i)**2)),i=3,5)])/shat)
    ! Moderate boosts are unchanged up to roundoff.
    lab=0d0
    lab(1:3,3:5)=moderate
    lab(3,3:5)=orientation*lab(3,3:5)
    do i=3,5
      lab(0,i)=sqrt(sum(lab(1:3,i)**2))
    enddo
    lab(:,1)=sum(lab(0,3:5)+lab(3,3:5))/2d0*[1d0,0d0,0d0,1d0]
    lab(:,2)=sum(lab(0,3:5)-lab(3,3:5))/2d0*[1d0,0d0,0d0,-1d0]
    ifks=5
    jfks=merge(2,1,orientation.eq.1)
    call generate_native_momenta(lab,p,outlab,cms,jac,pass,point)
    if(.not.pass.or.jac.le.0d0)error stop 'moderate ISR generation failed'
    call boost_n1_to_lab(p,generic,-point%born%ycm)
    worst_moderate=max(worst_moderate,event_error(outlab,lab), &
         maxval(abs(outlab-generic))/sqrt(4d0*lab(0,1)*lab(0,2)))
    call check_histories(outlab,rejected,replay)
    if(rejected.ne.0)error stop 'moderate native history rejected'
  enddo
  write(*,*) 'dijet generated boost: |m^2|/shat',worst, &
       'native replay',worst_replay,'generic |m^2|/shat',shell_generic, &
       'moderate',worst_moderate
  ! The generic boost of the regenerated point is again beyond the
  ! get_recoil tolerance. Both boosts agree for ordinary events.
  if(shell_generic.lt.1d-12)error stop 'generic boost keeps the dijet event on shell'
  if(worst_moderate.gt.1d-12)error stop 'generated and generic boost differ for a moderate dijet event'
contains
  double precision function event_error(q,ref)
    ! Momentum conservation and distance from the input.
    double precision,intent(in) :: q(0:3,nexternal),ref(0:3,nexternal)
    event_error=max(maxval(abs(q-ref)),maxval(abs(sum(q(:,1:2),dim=2) &
         -sum(q(:,3:nexternal),dim=2))))/sqrt(4d0*ref(0,1)*ref(0,2))
  end function event_error

  subroutine check_histories(q,rejected,replay)
    ! Both ISR legs and all six ordered final-state pairs, with i_fks=5.
    ! Count native rejections; replay is the worst accepted reconstruction
    ! residual relative to sqrt(shat).
    double precision,intent(in) :: q(0:3,nexternal)
    integer,intent(out) :: rejected
    double precision,intent(out) :: replay
    double precision :: perm(0:3,nexternal),hp(0:3,nexternal),hlab(0:3,nexternal)
    double precision :: hcms(0:3,nexternal),hjac
    integer :: i,j
    logical :: ok
    rejected=0
    replay=0d0
    do i=3,5
      do j=1,5
        if(j.eq.i)cycle
        perm=q
        if(j.le.2)then
          perm(:,3:4)=q(:,pack([3,4,5],[3,4,5].ne.i))
          jfks=j
        else
          perm(:,3)=q(:,12-i-j)
          perm(:,4)=q(:,j)
          jfks=4
        endif
        perm(:,5)=q(:,i)
        ifks=5
        call generate_native_momenta(perm,hp,hlab,hcms,hjac,ok)
        if(.not.ok.or..not.ieee_is_finite(hjac).or.hjac.le.0d0)then
          rejected=rejected+1
        else
          replay=max(replay,maxval(abs(hlab-perm))/sqrt(4d0*q(0,1)*q(0,2)))
        endif
      enddo
    enddo
  end subroutine check_histories
end subroutine check_dijet_generated_boost

! H events whose ISR takes nearly all of the energy, 1-xi down to 1d-11.
! put_on_MC_mshell_Hevin boosts them from the Born CM to the event CM with
! exp(2|y|)=1/(1-xi). Its former cosh/sinh boost lost epsilon/(1-xi) and
! stopped the run on u u~ > a g [QCD] ("Error #1", 1-xi=1.3d-8). Going back
! to the lab frame the same way broke momentum conservation in the event file.
subroutine check_mc_mass_shell_boost()
  use fks_phase_space_data, only: tau_lower_bound,ybst_til_tolab, &
       ybst_til_tocm,active_shat => shat
  use fks_phase_space_helpers, only: boost_z_onshell
  use fks_radiation_maps, only: generate_momenta_initial
  use mc_native_context, only: native_mapping
  use FKSParams, only: FKSISRMapping
  implicit none
  include 'nexternal.inc'
  include 'run.inc'
  integer, parameter :: qp=selected_real_kind(30)
  real(8), parameter :: pi=3.1415926535897932d0,roots=155.03d0
  real(8), parameter :: angles(4)=[0.02d0,0.3d0,0.75d0,0.999d0]
  real(8), parameter :: xmi=0.75d0,xmq=0.33d0
  integer :: ifks,jfks
  common/fks_indices/ifks,jfks
  logical :: softtest,colltest,fixed_order,nlo_ps
  common/sctests/softtest,colltest
  common/c_fnlo_nlops/fixed_order,nlo_ps
  real(8) :: xifix,yfix,omx(2),xmcmass(nexternal)
  common/cxiyfix/xifix,yfix
  common/to_ee_omx1/omx
  common/cxmcmass/xmcmass
  real(8) :: xp(0:3,nexternal),p(0:3,99),pin(0:3,nexternal),xb(2),xbj(2)
  real(8) :: stot,z,sborn,tauborn,ycmborn,phi,s,rs,tau,ycm,pifks(0:3)
  real(8) :: xiimax,xinorm,xi,yij,xihat,pswgt,jac,x(2),eb,error,worst
  real(8) :: total(0:3),mass,worst_total
  real(qp) :: expected(0:3,3),v(0:3)
  integer :: iz,ia,side,mfail,k,leg(3)
  logical :: pass

  native_mapping=.false.
  colltest=.false.
  fixed_order=.false.
  nlo_ps=.true.
  FKSISRMapping=2
  tau_lower_bound=0d0
  omx=0d0
  yfix=-2d0
  ebeam=6500d0
  lpp=1
  stot=4d0*ebeam(1)*ebeam(2)
  ifks=5
  leg=[1,2,5]
  phi=1.1d0
  worst=0d0
  worst_total=0d0
  do iz=1,11
     do side=1,2
        do ia=1,size(angles)
           jfks=side
           z=10d0**(-iz)*1.3d0
           if(z.ge.1d0)z=0.5d0
           sborn=z*roots**2
           tauborn=sborn/stot
           xb(side)=0.05d0*z
           xb(3-side)=tauborn/xb(side)
           ycmborn=log(xb(1)/xb(2))/2d0
           eb=sqrt(sborn)/2d0
           xp=0d0
           xp(:,1)=[eb,0d0,0d0,eb]
           xp(:,2)=[eb,0d0,0d0,-eb]
           xp(:,3)=[eb,0.6d0*eb,0d0,0.8d0*eb]
           xp(:,4)=[eb,-0.6d0*eb,0d0,-0.8d0*eb]
           ! softtest fixes xi itself; y still follows x(2).
           softtest=.true.
           xifix=1d0-z
           x=[0.5d0,angles(ia)]
           jac=1d0
           pswgt=1d0
           call generate_momenta_initial(-100,ifks,jfks,xb,tauborn,ycmborn, &
                sborn,phi,xp,x,s,stot,rs,tau,ycm,xbj,pifks,xiimax,xinorm, &
                xi,yij,xihat,pswgt,jac,pass)
           softtest=.false.
           if(.not.pass)error stop 'ISR map rejected the point'
           ybst_til_tocm=ycm-ycmborn
           ybst_til_tolab=-ycmborn
           active_shat=s
           p=0d0
           p(:,1:nexternal)=xp
           pin=xp
           call put_on_MC_mshell_Hevin(p,xmi,xmq,xmq,mfail)
           if(mfail.ne.0)error stop 'MC masses rejected'
           if(any(abs(xmcmass(1:2)-xmq).gt.0d0))error stop 'MC masses changed'
           if(any(p(:,3:4).ne.pin(:,3:4)))error stop 'recoil changed'
           call reference(pin,real(ybst_til_tocm,qp),expected)
           do k=1,3
              error=real(maxval(abs(p(:,leg(k))-expected(:,k)))/expected(0,k),8)
              worst=max(worst,error)
              if(error.gt.1d-13)then
                 write(*,*)'z,side,leg,error',z,side,leg(k),error
                 write(*,*)p(:,leg(k))
                 write(*,*)real(expected(:,k),8)
                 error stop 'MC mass-shell boost lost precision'
              endif
           enddo
           ! To the lab as add_write_info does it: momentum is conserved.
           total=0d0
           do k=1,nexternal
              mass=0d0
              if(k.le.2)mass=xmq
              if(k.eq.ifks)mass=xmi
              call boost_z_onshell(p(:,k),ybst_til_tolab,mass**2)
              total=total+merge(1,-1,k.le.2)*p(:,k)
           enddo
           error=maxval(abs(total))/maxval(p(0,1:nexternal))
           worst_total=max(worst_total,error)
           if(error.gt.1d-12)then
              write(*,*)'z,side,imbalance',z,side,error
              error stop 'momentum not conserved in the lab'
           endif
        enddo
     enddo
  enddo
  write(*,*)'worst imbalance in the lab',worst_total
  write(*,*)'worst relative error',worst

  ! The boost itself: massive and massless legs, along and against the axis.
  do iz=-14,14
     do k=1,4
        v(1:3)=[0.3_qp*k,-0.2_qp,(-1)**k*10._qp**(k-2)]
        if(k.eq.4)v(1:2)=0
        do ia=0,1
           v(0)=sqrt(sum(v(1:3)**2)+ia*xmi**2)
           p(:,1)=real(v,8)
           call boost_z_onshell(p(:,1),1d0*iz,ia*xmi**2)
           call boost(v,real(iz,qp),ia*real(xmi,qp)**2,expected(:,1))
           if(maxval(abs(p(:,1)-expected(:,1))).gt.1d-13*expected(0,1)) &
                error stop 'boost_z_onshell'
        enddo
     enddo
  enddo
  p=0d0
  call boost_z_onshell(p(:,1),3d0,0d0)
  if(any(p(:,1).ne.0d0))error stop 'zero momentum'

contains

  subroutine boost(vin,y,mass2,vout)
    real(qp), intent(in) :: vin(0:3),y,mass2
    real(qp), intent(out) :: vout(0:3)
    vout(1:2)=vin(1:2)
    vout(3)=vin(3)*cosh(y)-sqrt(sum(vin(1:3)**2)+mass2)*sinh(y)
    vout(0)=sqrt(sum(vout(1:3)**2)+mass2)
  end subroutine boost

  ! The same mass-shell projection in quadruple precision.
  subroutine reference(q,y,res)
    real(8), intent(in) :: q(0:3,nexternal)
    real(qp), intent(in) :: y
    real(qp), intent(out) :: res(0:3,3)
    real(qp) :: b1(0:3),b2(0:3),k1(0:3),e,sp,pstar,m2
    m2=real(xmq,qp)**2
    call boost(real(q(:,1),qp),y,0._qp,b1)
    call boost(real(q(:,2),qp),y,0._qp,b2)
    call boost(real(q(:,5),qp),y,0._qp,k1)
    e=b1(0)+b2(0)-k1(0)
    k1(0)=sqrt(sum(k1(1:3)**2)+real(xmi,qp)**2)
    sp=(e+k1(0))**2
    pstar=sqrt(sp/4-m2)
    b1=[sqrt(pstar**2+m2),0._qp,0._qp,pstar]
    b2=[sqrt(pstar**2+m2),0._qp,0._qp,-pstar]
    call boost(b1,-y,m2,res(:,1))
    call boost(b2,-y,m2,res(:,2))
    call boost(k1,-y,real(xmi,qp)**2,res(:,3))
  end subroutine reference
end subroutine check_mc_mass_shell_boost

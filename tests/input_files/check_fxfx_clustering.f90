program check_fxfx_clustering
  implicit none
  integer :: lpp(2),ickkw
  double precision :: bwcutoff,d
  common /test_run/ bwcutoff,lpp,ickkw
  common /to_dj/ d
  character(len=32) :: mode
  call get_command_argument(1,mode)
  lpp=1
  ickkw=3
  bwcutoff=15d0
  d=1d0
  select case (mode)
  case ('resonance')
     call check_candidate(.true.)
  case ('nonresonance')
     call check_candidate(.false.)
  case ('initial_state')
     call check_initial_state()
  case ('zero','wrapper')
     call check_zero(mode.eq.'wrapper')
  case ('lightcone')
     call check_lightcone()
  case ('roundoff')
     call check_roundoff_tie()
  case ('daughter_order')
     call check_daughter_order()
  case ('zz')
     call check_zz()
  case ('weak_frame')
     call check_weak_frame()
  case ('qcd_core')
     call check_qcd_core()
  case ('quark_core_zero')
     call check_quark_core_zero()
  case ('quark_core_branch')
     call check_quark_core_branch()
  case default
     error stop 'unknown clustering test'
  end select
  print *, 'PASS '//trim(mode)
contains
  subroutine close(actual,expected,label)
    double precision, intent(in) :: actual,expected
    character(len=*), intent(in) :: label
    if (.not.(abs(actual-expected).le.1d-10*max(1d0,abs(expected)))) then
       print *, label,actual,expected
       error stop 'unexpected clustering value'
    endif
  end subroutine

  subroutine check_candidate(resonance_first)
    logical, intent(in) :: resonance_first
    integer :: ctype(63),particle_type(6),imap(6),bw(2,0:3),lst(6,1)
    integer :: i,win,iwin,jwin
    double precision :: p(0:4,6),scale,p_inter(0:4,0:2),expected_mass
    logical :: is_bw
    integer(kind=8) :: valid_words(1),config_masks(1,63)
    p=0d0
    p(:,1)=[145d0,0d0,0d0,145d0,0d0]
    p(:,2)=[145d0,0d0,0d0,-145d0,0d0]
    p(:,3)=[45d0,27d0,0d0,36d0,0d0]
    p(:,4)=[45d0,-27d0,0d0,-36d0,0d0]
    p(:,5)=[100d0,100d0,0d0,0d0,0d0]
    p(:,6)=[100d0,-100d0,0d0,0d0,0d0]
    do i=1,6
       imap(i)=ishft(1,i-1)
    enddo
    ! The first pair wins in both fixtures. The later pair has the opposite
    ! resonance status, so using the last candidate's flag fails either way.
    ctype=0
    bw=0
    bw(1,0)=1
    if (resonance_first) then
       ctype(12)=16
       ctype(48)=1
       particle_type=[2,2,8,8,1,1]
       bw(:,1)=[12,23]
       expected_mass=90d0
    else
       ctype(12)=1
       ctype(48)=16
       particle_type=[2,2,1,1,8,8]
       bw(:,1)=[48,23]
       expected_mass=0d0
    endif
    lst(:,1)=[12,48,13,51,15,50]
    valid_words=1_8
    call make_cluster_config_masks(6,3,1,lst,config_masks)
    is_bw=.not.resonance_first
    call cluster_one_step(6,p,imap,3,1,valid_words,config_masks,bw,iwin,jwin,win,scale,is_bw,ctype,particle_type,[(1d0,i=1,6)])
    if (win.ne.12.or.iwin.ne.4.or.jwin.ne.3) error stop 'wrong winning candidate'
    if (is_bw.neqv.resonance_first) error stop 'resonance flag belongs to losing candidate'
    if (resonance_first) call close(scale,90d0,'resonance clustering scale')
    call update_momenta(6,p,iwin,jwin,p_inter,is_bw,particle_type,ctype(win))
    call close(p(4,jwin),expected_mass,'stored clustering mass')
    call close(p_inter(4,0),expected_mass,'intermediate clustering mass')
    call close(p(0,jwin),90d0,'combined energy')
    if (particle_type(jwin).ne.ctype(win)) error stop 'combined particle type'
  end subroutine

  subroutine check_initial_state()
    integer :: bw(2,0:1),cl(0:2)
    double precision :: p(0:4),beam(0:4),scale,cluster_scale
    logical :: is_bw
    external cluster_scale
    bw=0
    cl=1
    p=[5d0,3d0,0d0,4d0,0d0]
    beam=[100d0,0d0,0d0,100d0,0d0]
    is_bw=.true.
    scale=cluster_scale(bw,1,1,5,p,beam,cl,is_bw)
    if (is_bw) error stop 'initial-state clustering retained resonance flag'
    call close(scale,3d0,'initial-state scale')
  end subroutine

  subroutine check_zero(wrapper)
    use fks_phase_space_data, only: p_born
    use mc_native_context, only: native_epoch,active_context
    use weight_lines, only: pdg_uborn
    logical, intent(in) :: wrapper
    integer :: ipdg(3),cpdg(0:2,0:0,2),tree(2,-1:-1),ij(0),iord(0:0)
    integer :: conf,empty(0,2),sp(0),ctype(7),process,ib,repeat_call
    integer :: qcd_mask(0:0,2),qcd_count(0:0)
    integer(kind=8) :: config_masks(1,7)
    integer :: nren,matching(4),this_config,nFKSprocess
    double precision :: p(0:3,3),scales(0:0),mass(0),width(0),m,rapidity
    double precision :: sudakov,expanded,ren(0:4),fac
    double precision :: pmass(-4:0,2,0:1),pwidth(-4:0,2,0:1)
    integer :: iforest(2,-2:-1,2,0:1),sprop(-2:-1,2,0:1)
    integer :: tprid(-2:-1,2,0:1),mapconfig(0:2,0:1)
    common /c_configurations/pmass,pwidth,iforest,sprop,tprid,mapconfig
    common /to_mconfigs/this_config
    common /c_nFKSprocess/nFKSprocess
    pmass=0d0
    pwidth=0d0
    iforest=0
    sprop=0
    tprid=0
    mapconfig=0
    mapconfig(0,0)=2
    this_config=2
    nFKSprocess=1
    tree(:,-1)=[1,2]
    iforest(:,-1,1,0)=tree(:,-1)
    iforest(:,-1,2,0)=tree(:,-1)
    do process=1,3
       select case (process)
       case (1)
          ipdg=[2,-2,23]
          m=90d0
          lpp=1
       case (2)
          ipdg=[21,21,25]
          m=125d0
          lpp=1
       case (3)
          ipdg=[11,-11,23]
          m=90d0
          lpp=0
       end select
       do ib=0,1
          ! Test longitudinal invariance for hadronic initial states. The
          ! lepton-collider metric uses energies in its centre-of-mass frame.
          if (process.eq.3.and.ib.eq.1) cycle
          rapidity=0.7d0*ib
          p(:,1)=[m/2d0*exp(rapidity),0d0,0d0,m/2d0*exp(rapidity)]
          p(:,2)=[m/2d0*exp(-rapidity),0d0,0d0,-m/2d0*exp(-rapidity)]
          p(:,3)=p(:,1)+p(:,2)
          if (wrapper) then
             native_epoch=native_epoch+1
             active_context=process
             p_born=p
             pdg_uborn=0
             pdg_uborn(1:3,0)=ipdg
             do repeat_call=1,2
                ! The second call exercises the cached topology tables.
                call cluster_and_reweight(-1,sudakov,expanded,nren,ren,fac,matching,.false.)
                if (nren.ne.0) error stop '2->1 has a QCD branching scale'
                call close(ren(0),m,'2->1 renormalisation scale')
                call close(fac,m,'2->1 factorisation scale')
                call close(sudakov,1d0,'2->1 Sudakov')
                call close(expanded,0d0,'2->1 expanded Sudakov')
                if (matching(3).ne.0) error stop 'colour singlet requires matching'
             enddo
          else
             ctype=0
             cpdg=-777
             iord=-777
             call make_cluster_config_masks(3,0,2,empty,config_masks)
             call cluster(3,p,2,0,empty,config_masks,cpdg,qcd_mask,tree,ipdg,mass,width,2,sp,conf,scales,ij,iord,ctype,qcd_count)
             if (conf.ne.2) error stop '2->1 lost configuration selection'
             if (iord(0).ne.0) error stop '2->1 core ordering'
             if (any(cpdg(:,0,conf).ne.[ipdg(3),ipdg(1),ipdg(2)])) error stop '2->1 core PDGs'
             call close(scales(0),m,'2->1 core scale')
          endif
       enddo
    enddo
  end subroutine

  subroutine check_qcd_core()
    integer :: ipdg(4),cpdg(0:2,0:2,1),tree(2,-2:-1),ij(1),iord(0:1)
    integer :: conf,lst(2,1),sp(-1:-1),tp(-1:-1),ctype(15)
    integer :: qcd_mask(0:2,1),qcd_count(0:1),i
    integer, external :: qcd_vertex_mask
    integer(kind=8) :: config_masks(1,15)
    double precision :: p(0:3,4),scales(0:1),mass(-1:-1),width(-1:-1)
    ipdg=[2,-2,21,21]
    p(:,1)=[50d0,0d0,0d0,50d0]
    p(:,2)=[50d0,0d0,0d0,-50d0]
    p(:,3)=[50d0,30d0,0d0,40d0]
    p(:,4)=[50d0,-30d0,0d0,-40d0]
    tree(:,-1)=[3,4]
    tree(:,-2)=[1,2]
    sp=21
    tp=0
    mass=0d0
    width=0d0
    ctype=0
    call iforest_to_list(4,2,1,tree,sp,tp,ipdg,lst,cpdg,ctype)
    call make_cluster_config_masks(4,1,1,lst,config_masks)
    do i=1,2
       qcd_mask(i,1)=qcd_vertex_mask(cpdg(:,i,1))
    enddo
    call cluster(4,p,1,1,lst,config_masks,cpdg,qcd_mask,tree,ipdg,mass,width,1,sp,conf,scales,ij,iord,ctype,qcd_count)
    if (any(qcd_count.ne.3)) error stop 'QCD vertex classification'
    if (conf.ne.1.or.ij(1).ne.12.or.iord(1).ne.1) error stop 'QCD core clustering'
    if (any(cpdg(:,0,1).ne.[21,2,-2])) error stop 'QCD core PDGs'
    call close(scales(0),30d0,'QCD core transverse scale')
    call close(scales(1),30d0,'last QCD transverse scale')
  end subroutine

  subroutine check_quark_core_zero()
    ! W b -> t has two coloured legs, including the outgoing core mother.
    ! Both incoming orientations must use that mother's physical momentum.
    integer :: ipdg(3),cpdg(0:2,0:0,1),tree(2,-1:-1),ij(0),iord(0:0)
    integer :: conf,empty(0,1),sp(0),ctype(7),orientation
    integer :: qcd_mask(0:0,1),qcd_count(0:0)
    integer(kind=8) :: config_masks(1,7)
    double precision :: p(0:3,3),scales(0:0),mass(0),width(0),eb,ew
    double precision, parameter :: mt=173d0,mw=80.4d0
    eb=(mt**2-mw**2)/(2d0*mt)
    ew=(mt**2+mw**2)/(2d0*mt)
    tree(:,-1)=[1,2]
    call make_cluster_config_masks(3,0,1,empty,config_masks)
    do orientation=1,2
       if (orientation.eq.1) then
          ipdg=[5,24,6]
          p(:,1)=[eb,0d0,0d0,eb]
          p(:,2)=[ew,0d0,0d0,-eb]
       else
          ipdg=[24,5,6]
          p(:,1)=[ew,0d0,0d0,eb]
          p(:,2)=[eb,0d0,0d0,-eb]
       endif
       p(:,3)=p(:,1)+p(:,2)
       ctype=0
       cpdg=-777
       call cluster(3,p,1,0,empty,config_masks,cpdg,qcd_mask,tree,ipdg,mass,width,1,sp,conf, &
            scales,ij,iord,ctype,qcd_count)
       if (qcd_count(0).ne.2) error stop 'quark core colour count'
       if (.not.btest(qcd_mask(0,1),0)) error stop 'quark core mother is not coloured'
       call close(scales(0),sqrt(mt**2-mw**2),'Wb->t core scale')
    enddo
  end subroutine

  subroutine check_quark_core_branch()
    ! Physical t-channel single-top Born kinematics. Clustering the light
    ! line leaves a Wb->t core; its scale is sqrt(2 p_b.p_t), while the
    ! light-line scale is sqrt(2 p_q.p_qprime). Check both beam directions.
    integer :: ipdg(4),cpdg(0:2,0:2,1),tree(2,-2:-1),ij(1),iord(0:1)
    integer :: conf,lst(2,1),sp(-1:-1),tp(-1:-1),ctype(15),orientation,i,b
    integer :: qcd_mask(0:2,1),qcd_count(0:1),matching(4),nren
    integer, external :: qcd_vertex_mask
    integer(kind=8) :: config_masks(1,15)
    double precision :: p(0:3,4),scales(0:1),mass(-1:-1),width(-1:-1)
    double precision :: momentum,energy,qheavy,qlight,ren(0:4),fac,sudakov,expanded
    double precision, parameter :: mt=173d0,ecm=400d0
    momentum=(ecm**2-mt**2)/(2d0*ecm)
    energy=(ecm**2+mt**2)/(2d0*ecm)
    do orientation=1,2
       p(:,1)=[ecm/2d0,0d0,0d0,ecm/2d0]
       p(:,2)=[ecm/2d0,0d0,0d0,-ecm/2d0]
       if (orientation.eq.1) then
          ipdg=[5,2,6,1]
          b=1
          p(:,3)=[energy,0.8d0*momentum,0d0,0.6d0*momentum]
          tree(:,-1)=[1,3]
          tree(:,-2)=[-1,4]
       else
          ipdg=[2,5,6,1]
          b=2
          p(:,3)=[energy,0.8d0*momentum,0d0,-0.6d0*momentum]
          tree(:,-1)=[1,4]
          tree(:,-2)=[-1,3]
       endif
       p(:,4)=p(:,1)+p(:,2)-p(:,3)
       qheavy=sqrt(2d0*(p(0,b)*p(0,3)-sum(p(1:3,b)*p(1:3,3))))
       qlight=sqrt(2d0*(p(0,3-b)*p(0,4)-sum(p(1:3,3-b)*p(1:3,4))))
       sp=0
       tp=24
       mass=80.4d0
       width=0d0
       ctype=0
       call iforest_to_list(4,2,1,tree,sp,tp,ipdg,lst,cpdg,ctype)
       call make_cluster_config_masks(4,1,1,lst,config_masks)
       do i=1,2
          qcd_mask(i,1)=qcd_vertex_mask(cpdg(:,i,1))
       enddo
       call cluster(4,p,1,1,lst,config_masks,cpdg,qcd_mask,tree,ipdg,mass,width,1,sp,conf, &
            scales,ij,iord,ctype,qcd_count)
       if (any(qcd_count.ne.2)) error stop 'single-top electroweak colour count'
       if (cpdg(0,0,1).ne.6) error stop 'single-top core mother is not top'
       call close(scales(0),qheavy,'single-top heavy-line core scale')
       call close(scales(1),qlight,'single-top light-line branching scale')
       call reweighting(4,1,.false.,ij,ipdg,cpdg,scales,iord,qcd_count,sudakov,expanded, &
            nren,ren,fac,matching,.true.)
       if (nren.ne.0) error stop 'electroweak Born has a QCD branching'
       call close(ren(0),sqrt(qheavy*qlight),'single-top shower reference scale')
       call close(fac,ren(0),'single-top factorisation reference scale')
    enddo
  end subroutine
  subroutine check_daughter_order()
    ! Move the colourless boson without changing the event. For b g -> W- t,
    ! the W has lower transverse mass and merges with the incoming b.
    ! For g u -> W+ d select the final-state W+d diagram in both orders.
    integer :: ids(4),pdg(0:2,0:2,1),tree(2,-2:-1),ij(1),iord(0:1)
    integer :: conf,lst(2,1),sp(-1:-1),tp(-1:-1),ctype(15),iw,iq,b,j
    integer :: masks(0:2,1),counts(0:1),order
    integer,external :: qcd_vertex_mask
    integer(kind=8) :: valid(1,15)
    double precision,parameter :: mw=80.4d0,mt=173d0,root_s=400d0
    double precision :: p(0:3,4),saved(0:3,4),scales(0:1),mass(1),width(1),ew,k,expected
    do b=0,2
       do iw=3,4
          iq=7-iw
          do order=1,2
             if (b>0.and.order==2) cycle
             p(:,1)=[root_s/2,0d0,0d0,root_s/2]
             p(:,2)=[root_s/2,0d0,0d0,-root_s/2]
             tree=0
             width=0d0
             if (b>0) then
                ids(b)=5
                ids(3-b)=21
                ids(iw)=-24
                ids(iq)=6
                tree(:,-1)=[1,merge(iw,iq,b==1)]
                tree(:,-2)=[-1,merge(iq,iw,b==1)]
                sp=0
                tp=6
                mass=mt
                ew=(root_s**2+mw**2-mt**2)/(2*root_s)
             else
                ids(1:2)=[21,2]
                ids(iw)=24
                ids(iq)=1
                tree(:,-1)=merge([iq,iw],[iw,iq],order==1)
                sp=2
                tp=0
                mass=0d0
                ew=(root_s**2+mw**2)/(2*root_s)
             endif
             k=sqrt(ew**2-mw**2)
             p(:,iw)=[ew,.8d0*k,0d0,.6d0*k]
             p(:,iq)=p(:,1)+p(:,2)-p(:,iw)
             saved=p
             ctype=0
             call iforest_to_list(4,2,1,tree,sp,tp,ids,lst,pdg,ctype)
             call make_cluster_config_masks(4,1,1,lst,valid)
             do j=1,2
                masks(j,1)=qcd_vertex_mask(pdg(:,j,1))
             enddo
             call cluster(4,p,1,1,lst,valid,pdg,masks,tree,ids,mass,width,1,sp,conf, &
                  scales,ij,iord,ctype,counts)
             if (any(p/=saved)) error stop 'input mutated'
             if (counts(1)/=2) error stop 'expected two coloured legs'
             if (b>0) then
                if (ij(1)/=ibset(ibset(0,b-1),iw-1)) error stop 'unexpected beam'
                expected=sqrt(root_s*(ew-sign(1d0,dble(3-2*b))*p(3,iw)))
             else
                expected=sqrt(root_s**2-mw**2)
             endif
             call close(scales(1),expected,'coloured daughter invariant')
          enddo
       enddo
    enddo
  end subroutine

  subroutine check_zz()
    ! u ubar -> Z Z: the central vertex has the t-channel quark and one Z
    ! as daughters. Only FxFx merging looks for the quark.
    integer :: pdg(0:2,0:2,2),tree(2,-2:-1),ij(1),iord(0:1),conf,lst(2,2),ctype(15),counts(0:1)
    integer :: masks(0:2,2),i,j
    integer,parameter :: ids(4)=[2,-2,23,23]
    integer,external :: qcd_vertex_mask
    integer(kind=8) :: valid(1,15)
    double precision,parameter :: mz=90d0,e=92.5d0,cosine=.3d0
    double precision :: p(0:3,4),scales(0:1),k,q2,wanted
    k=sqrt(e**2-mz**2)
    p(:,1)=[e,0d0,0d0,e]
    p(:,2)=[e,0d0,0d0,-e]
    p(:,3)=[e,k*sqrt(1-cosine**2),0d0,k*cosine]
    p(:,4)=p(:,1)+p(:,2)-p(:,3)
    q2=2d0*e*(e-k*cosine)
    ctype=0
    do i=1,2
       tree(:,-1)=[1,2+i]
       tree(:,-2)=[-1,5-i]
       call iforest_to_list(4,2,1,tree,[0],[2],ids,lst(1,i),pdg(0,0,i),ctype)
       do j=1,2
          masks(j,i)=qcd_vertex_mask(pdg(:,j,i))
       enddo
    enddo
    call make_cluster_config_masks(4,1,2,lst,valid)
    do ickkw=0,3,3
       call cluster(4,p,2,1,lst,valid,pdg,masks,tree,ids,[0d0],[0d0],1,[0],conf, &
            scales,ij,iord,ctype,counts)
       if (ij(1).ne.5) error stop 'wrong ZZ clustering'
       wanted=sqrt(q2)
       if (ickkw.eq.0) wanted=sqrt(2d0*mz**2-q2)
       call close(scales(0),sqrt(q2),'ZZ central scale')
       call close(scales(1),wanted,'ZZ scale of the first vertex')
       ! The reference scale is the geometric mean of the two.
       if (abs(sqrt(scales(0)*scales(1))-merge(45.66d0,126.20d0,ickkw.eq.0)).gt..005d0) &
            error stop 'wrong ZZ reference scale'
    enddo
  end subroutine

  subroutine check_weak_frame()
    ! g u -> W+ d in its own CM and in the underlying Born CM of
    ! g -> d dbar. Include both the W+d and the d+beam topology.
    implicit none
    integer :: ids(4),cpdg(0:2,0:2,2),tree(2,-2:-1,2),ij(1),iord(0:1)
    integer :: conf,lst(2,2),sp(-1:-1,2),tp(-1:-1,2),ctype(15),b,i,j,k,h
    integer :: masks(0:2,2),counts(0:1),matching(4)
    integer, external :: qcd_vertex_mask
    integer(kind=8) :: config_masks(1,15)
    double precision :: p(0:3,4),saved(0:3,4),scales(0:1),mass(1),width(1)
    double precision :: z,c,s,eg,eq,pl,mi,signb
    double precision, parameter :: m=80.419d0
    double precision, parameter :: zs(4)=[0.4d0,0.15d0,0.4949499999996213d0,1d0-0.5d0/(1d0+5d-7)**2]
    double precision, parameter :: cs(4)=[0.1d0,0.9d0,-0.1d0,0d0]
    integer :: wanted(4)
    do b=1,2
       wanted=[-1,1,-1,3-2*b]
       ids=[2,2,24,1]
       ids(b)=21
       signb=dble(3-2*b)
       tree=0
       tree(:,-1,1)=[4,3]
       tree(:,-1,2)=[1,5-b]
       tree(:,-2,2)=[-1,2+b]
       sp=0
       sp(-1,1)=2
       tp=0
       tp(-1,2)=1
       mass=0d0
       width=0d0
       ctype=0
       do j=1,2
          call iforest_to_list(4,2,1,tree(:,:,j),sp(:,j),tp(:,j),ids,lst(:,j),cpdg(:,:,j),ctype)
          do i=1,2
             masks(i,j)=qcd_vertex_mask(cpdg(:,i,j))
          enddo
       enddo
       call make_cluster_config_masks(4,1,2,lst,config_masks)
       do k=1,size(zs)
          z=zs(k)
          c=cs(k)
          s=m/sqrt(z)
          do h=0,1
             eg=s/2d0
             if (h.eq.1) eg=m/(2d0*z)
             eq=s/2d0
             if (h.eq.1) eq=s*s/(4d0*eg)
             p(:,b)=[eg,0d0,0d0,signb*eg]
             p(:,3-b)=[eq,0d0,0d0,-signb*eq]
             pl=(1d0-z)*(1d0+c)*eg
             mi=(1d0-z)*(1d0-c)*eq
             p(:,4)=[(pl+mi)/2d0,sqrt(pl*mi),0d0,signb*(pl-mi)/2d0]
             p(:,3)=p(:,1)+p(:,2)-p(:,4)
             saved=p
             call cluster(4,p,2,1,lst,config_masks,cpdg,masks,tree(:,:,1),ids,mass,width,1,sp(:,1),conf, &
                  scales,ij,iord,ctype,counts)
             call matching_particles(4,1,ids,cpdg(:,:,conf),ij,iord,matching)
             if (any(saved.ne.p)) error stop 'clustering modified hard event'
             if (matching(4).ne.wanted(k)) then
                print *, 'beam, case, frame, label', b,k,h,matching(4)
                error stop 'inconsistent weak history'
             endif
          enddo
       enddo
    enddo
  end subroutine
  subroutine check_roundoff_tie()
    ! At a 2->2 step after ISR recoil the two massless beam candidates
    ! can differ only through rounding. Resolve ties by encounter order.
    implicit none
    integer :: ctype(31),ptypes(4),imap(4),bw(2,0:1),i,j,win,k
    integer(kind=8) :: valid(1),masks(1,31)
    double precision :: p(0:4,4),scale
    logical :: is_bw
    p=0d0
    p(:,1)=[50d0,0d0,0d0,50d0,0d0]
    p(:,2)=[50d0,0d0,0d0,-50d0,0d0]
    p(:,3)=[50d0,40d0,0d0,30d0,0d0]
    p(:,4)=[50d0,-40d0,0d0,-30d0,0d0]
    imap=[1,2,4,8]
    bw=0
    ctype=1
    ptypes=1
    valid=1_8
    masks=0_8
    masks(1,[5,10])=1_8
    do k=1,2
       p(0,4)=50d0-merge(spacing(50d0),1d-8,k.eq.1)
       call cluster_one_step(4,p,imap,1,1,valid,masks,bw,i,j,win,scale,is_bw,ctype,ptypes,[0d0,0d0,2d0,1d0])
       if (win.ne.merge(5,10,k.eq.1)) error stop 'beam tie resolution'
       call cluster_one_step(4,p,imap,1,1,valid,masks,bw,i,j,win,scale,is_bw,ctype,ptypes,[0d0,0d0,1d0,2d0])
       if (win.ne.10) error stop 'beam tie ignores original pT'
    enddo
    ! A recombined massless leg has a positive virtuality even
    ! as the opening angle tends to zero. Rank by the balanced
    ! pT, while retaining its true mT for the selected step.
    imap=[1,2,4,24]
    masks=0_8
    masks(1,5)=1_8
    p(0,4)=50d0+1d-8
    masks(1,26)=1_8
    call cluster_one_step(4,p,imap,1,1,valid,masks,bw,i,j,win,scale,is_bw,ctype,ptypes,[0d0,0d0,1d0,2d0])
    if (win.ne.26) error stop 'massless recombination changes beam choice'
    call close(scale,sqrt((p(0,4)-30d0)*(p(0,4)+30d0)),'retained cluster mass')
    ! A physical massive leg must keep its mass in the ranking.
    p(4,4)=sqrt(p(0,4)**2-2500d0)
    call cluster_one_step(4,p,imap,1,1,valid,masks,bw,i,j,win,scale,is_bw,ctype,ptypes,[0d0,0d0,1d0,2d0])
    if (win.ne.5) error stop 'physical mass erased'
    ! A bare pair after ISR recoil can lose precision in E-|pz|.
    imap=[5,2,8,16]
    masks=0_8
    masks(1,[13,18])=1_8
    p(4,4)=0d0
    p(3,3)=2000d0
    p(3,4)=-2000d0
    p(0,3)=hypot(40d0,2000d0)
    p(0,4)=p(0,3)+spacing(p(0,3))
    call cluster_one_step(4,p,imap,1,1,valid,masks,bw,i,j,win,scale,is_bw,ctype,ptypes,[0d0,0d0,1d0,2d0])
    if (win.ne.18) error stop 'forward ISR recoil changes ranking'
  end subroutine
  subroutine check_lightcone()
    double precision :: p(0:4,5)
    ! A longitudinal boost by 10^9 sends a 1 GeV transverse
    ! massless momentum to E=|pz| at double precision.
    p=0d0
    p(0,1:2)=[1d9,1d-9]
    p(3,1:2)=[1d9,-1d-9]
    p(:,3)=[5d8,1d0,0d0,5d8,0d0]
    p(:,4)=[5d8,1d0,0d0,5d8,1d0]
    p(:,5)=[5d8,1d3,0d0,5d8,0d0]
    call fxfx_cluster_frame(5,p)
    call close(p(0,3),1d0,'cancelled component')
    call close(p(3,3),0d0,'equatorial pz')
    call close(p(0,4),0.5d0,'massive input unchanged by on-shell repair')
    call close(p(0,5),0.5d0,'resolved off-shell input preserved')
    call close(p(3,5),0.5d0,'off-shell longitudinal momentum')
    p(0,1:2)=[1d-9,1d9]
    p(3,1:2)=[1d-9,-1d9]
    p(:,3)=[5d8,2d0,0d0,-5d8,0d0]
    call fxfx_cluster_frame(3,p)
    call close(p(0,3),2.5d0,'reversed boost')
    call close(p(3,3),1.5d0,'nonzero reconstructed pz')
  end subroutine
end program

! Model/export interfaces are controlled data. All kinematic calculations and
! clustering/reweighting routines are the production implementations.
integer function get_color(id)
  implicit none
  integer :: id
  get_color=1
  if (abs(id).le.6.and.id.ne.0) get_color=3
  if (id.eq.21) get_color=8
end function

integer function get_spin(id)
  implicit none
  integer :: id
  get_spin=2
  if (id.eq.21.or.id.eq.23) get_spin=3
  if (id.eq.25) get_spin=1
end function

double precision function get_mass_from_id(id)
  implicit none
  integer :: id
  get_mass_from_id=0d0
  if (id.eq.23) get_mass_from_id=90d0
  if (id.eq.25) get_mass_from_id=125d0
  if (abs(id).eq.6) get_mass_from_id=173d0
  if (abs(id).eq.24) get_mass_from_id=80.4d0
end function

subroutine set_pdg(dummy,iproc)
  implicit none
  integer :: dummy,iproc
  if (dummy.ne.0.or.iproc.ne.1) error stop 'unexpected process lookup'
end subroutine

subroutine QCDsudakov(q0,q2,q1,next,itype,mass,exponent,expanded,for_mcatnlo_scale)
  implicit none
  integer :: next,itype(0:next)
  double precision :: q0,q2,q1,mass(next),exponent,expanded
  logical :: for_mcatnlo_scale
  error stop '2->1 process must not request a branching Sudakov'
end subroutine

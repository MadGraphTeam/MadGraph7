program check_fxfx_top_cluster
  use FKSParams, only: configure_fxfx_sudakov,use_fxfx_finite_terms
  implicit none
  integer :: lpp(2),n,beam
  double precision :: bwcutoff,d
  common /test_run/ bwcutoff,lpp
  common /to_dj/ d
  character(len=10) :: shower
  character(len=8) :: arg
  call get_command_argument(1,arg)
  read(arg,*) n
  call get_command_argument(2,arg)
  read(arg,*) beam
  lpp=1
  bwcutoff=15d0
  d=1d0
  shower='PYTHIA8'
  call configure_fxfx_sudakov(3,.true.,shower)
  if (.not.use_fxfx_finite_terms()) error stop 'missing FxFx finite terms'
  call check(n,n-3,beam)
  print *,'PASS'
contains
  subroutine close(actual,expected,label)
    double precision, intent(in) :: actual,expected
    character(len=*), intent(in) :: label
    if (.not.(abs(actual-expected).le.1d-10*max(1d0,abs(expected)))) then
       print *,label,actual,expected
       error stop 'incorrect scale or weight'
    endif
  end subroutine

  subroutine check(next,nbr,beam)
    integer, intent(in) :: next,nbr,beam
    integer :: ids(next),cpdg(0:2,0:2*nbr,1),tree(2,-nbr-1:-1),ij(nbr),ord(0:nbr)
    integer :: conf,lst(2*nbr,1),sp(-nbr:-1),tp(-nbr:-1),ctype(maskr(next))
    integer :: qcd_mask(0:2*nbr,1),qcd_count(0:nbr),i,nren,flags(next),pass,beamtype
    integer, external :: qcd_vertex_mask
    integer(kind=8) :: masks(1,maskr(next))
    double precision, parameter :: mt=173d0,pt=90d0,pz=40d0
    double precision :: p(0:3,next),scales(0:nbr),mass(-nbr:-1),width(-nbr:-1)
    double precision :: sud,expansion,ren(0:nbr),fac,hard,low,heavy,heavy1,a,b,e
    double precision, external :: sudakov_exp,expanded_sudakov_exp
    logical :: skip,shower_scale
    ids=21
    ids(3:4)=[6,-6]
    if (beam.eq.2) ids(1:2)=[2,-2]
    beamtype=merge(1,3,beam.eq.2)
    ! A pure s-channel topology with optional radiation off each top.
    ! The clustered pair always carries transverse momenta (+pt,-pt).
    a=merge(35d0,0d0,next.ge.5)
    b=merge(10d0,0d0,next.eq.6)
    p(:,3)=[sqrt(mt**2+(pt-a)**2+pz**2),pt-a,0d0,pz]
    p(:,4)=[sqrt(mt**2+(pt-b)**2+pz**2),b-pt,0d0,-pz]
    if (next.ge.5) p(:,5)=[a,a,0d0,0d0]
    if (next.eq.6) p(:,6)=[b,-b,0d0,0d0]
    e=sum(p(0,3:next))/2d0
    p(:,1)=[e,0d0,0d0,e]
    p(:,2)=[e,0d0,0d0,-e]
    tree(:,-nbr-1)=[1,2]
    tree(:,-nbr)=[3,4]
    sp=21
    tp=0
    width=0d0
    mass=0d0
    if (next.ge.5) then
       tree(:,-1)=[3,5]
       tree(:,-nbr)=[-1,4]
       sp(-1)=6
       mass(-1)=mt
    endif
    if (next.eq.6) then
       tree(:,-2)=[4,6]
       tree(:,-nbr)=[-1,-2]
       sp(-2)=-6
       mass(-2)=mt
    endif
    ctype=0
    call iforest_to_list(next,2,nbr,tree,sp,tp,ids,lst,cpdg,ctype)
    call make_cluster_config_masks(next,nbr,1,lst,masks)
    do i=1,2*nbr
       qcd_mask(i,1)=qcd_vertex_mask(cpdg(:,i,1))
    enddo
    call cluster(next,p,1,nbr,lst,masks,cpdg,qcd_mask,tree,ids,mass,width,1,sp,conf,scales,ij,ord,ctype,qcd_count)
    if (any(qcd_count.ne.3).or.conf.ne.1) error stop 'lost QCD vertex'
    ! Four-vector recombination retains both off-shell cluster masses.
    hard=(((p(0,3)+a)**2-pz**2)*((p(0,4)+b)**2-pz**2))**0.25d0
    low=a*sqrt(1.000001d0)
    call close(scales(0),hard,'central transverse mass')
    call close(scales(nbr),hard,'last transverse mass')
    if (next.eq.6) call close(scales(1),b*sqrt(1.000001d0),'extra emission')
    if (next.ge.5) call close(scales(nbr-1),low,'massive-leg emission')
    ! n=5 can be the 0-jet real record or the 1-jet Born record.
    do pass=0,3
       skip=btest(pass,0)
       shower_scale=btest(pass,1)
       if ((next.eq.4.and.skip).or.(next.eq.6.and..not.skip)) cycle
       call Reweighting(next,nbr,skip,ij,ids,cpdg,scales,ord,qcd_count,sud,expansion,nren,ren,fac,flags,shower_scale)
       if (any(flags(3:4).ne.-1).or.any(flags(5:next).ne.1)) error stop 'incorrect matching labels'
       call close(ren(0),hard,'renormalisation scale')
       if (next-merge(1,0,skip).eq.4) then
          if (nren.ne.0) error stop 'extra Born jet'
          call close(fac,hard,'inclusive factorisation scale')
       else
          if (nren.ne.2) error stop 'lost resolved scale'
          call close(ren(1),low,'resolved emission scale')
          call close(ren(2),hard,'resolved hard scale')
          call close(fac,low,'resolved factorisation scale')
       endif
       if (shower_scale.or.nren.eq.0) then
          call close(sud,1d0,'no Sudakov')
          call close(expansion,0d0,'no expansion')
       else
          ! After clustering there are two light beams and two massive
          ! triplets. Each heavy line starts contributing above its mass.
          heavy=sudakov_exp(low,hard,2,mt)-sudakov_exp(low,mt,2,mt)
          heavy1=expanded_sudakov_exp(low,hard,2,mt)-expanded_sudakov_exp(low,mt,2,mt)
          if (abs(heavy).lt.1d-6.or.abs(heavy1).lt.1d-6) error stop 'no massive Sudakov'
          call close(sud,exp(2d0*(sudakov_exp(low,hard,beamtype,0d0)+heavy)),'massive Sudakov')
          call close(expansion,2d0*(expanded_sudakov_exp(low,hard,beamtype,0d0)+heavy1),'massive expansion')
       endif
    enddo
  end subroutine
end program

integer function get_color(id)
  implicit none
  integer :: id
  get_color=merge(8,sign(3,id),id.eq.21)
end function

integer function get_spin(id)
  implicit none
  integer :: id
  get_spin=merge(3,2,id.eq.21)
end function

double precision function get_mass_from_id(id)
  implicit none
  integer :: id
  get_mass_from_id=merge(173d0,0d0,abs(id).eq.6)
end function

double precision function alphas(q)
  implicit none
  double precision :: q
  alphas=0.118d0
end function

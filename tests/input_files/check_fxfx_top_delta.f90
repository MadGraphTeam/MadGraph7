! No-emission probability Delta of a stable top pair from q qbar, with
! the folds of compute_delta and the distributed interpolation grid.
program check_fxfx_top_delta
  use mc_counterterms, only: compute_delta,isspecial,get_delta_stopping_scales,pysudakov_safe
  use process_module
  use scale_module
  use fks_phase_space_data, only: xbjrk_cnt
  implicit none
  include 'nexternal.inc'
  integer,parameter :: n=nexternal,b=n-1
  integer :: id(b,1),mother(2,b,1),born(2,b,1),ids(n),col(2,n)
  common /test_born/ id,mother,born
  common /test_real/ ids,col
  integer :: i_fks,j_fks,nfksprocess,mccntcalled,fold,ifold_counter,lpp(2)
  common /fks_indices/ i_fks,j_fks
  common /c_nfksprocess/ nfksprocess
  common /c_MCcntcalled/ mccntcalled
  common /cfl/ fold,ifold_counter
  common /test_lpp/ lpp
  logical :: delta_scalar_h,jet(n),lp(n),lm(n),ph(n)
  common /c_delta_scalar_h/ delta_scalar_h
  common /to_specisa/ jet,lp,lm,ph
  double precision :: p(0:3,n),prob,e,q,stops(b,b),masses(b,b),mcmass(21),survival,single
  logical*1 :: dead(b,b)
  integer :: i,j,config,kind
  call init_process_module_global('PYTHIA8   ','all ',n,2,.true.,13000d0,1,1,3)
  call init_scale_module(n,1d0,1,2)
  next_n=b
  i_fks=n
  j_fks=3
  call RealToBornMapping(i_fks)
  nfksprocess=1
  ifold_counter=2
  fold=0
  lpp=1
  isspecial=.false.
  delta_scalar_h=.false.
  born_flow_picked=1
  jet=.false.
  jet(5:n)=.true.
  mcmass=0d0
  include 'MCmasses_PYTHIA8.inc'
  id(:,1)=21
  id(1:4,1)=[2,-2,6,-6]
  ids(:b)=id(:,1)
  ids(n)=21
  p=0d0
  p(:,n)=[12d0,0d0,12d0,0d0]
  if (n.eq.6) p(:,5)=[65d0,-65d0,0d0,0d0]
  p(1:3,3)=[120d0,-6d0,60d0]
  p(1:3,4)=-p(1:3,3)-sum(p(1:3,5:n),dim=2)
  do i=3,4
     p(0,i)=sqrt(173d0**2+sum(p(1:3,i)**2))
  enddo
  e=sum(p(0,3:n))/2d0
  p(:,1)=[e,0d0,0d0,e]
  p(:,2)=[e,0d0,0d0,-e]
  xbjrk_cnt(:,0)=e/6500d0
  q=merge(hypot(173d0,120d0),65d0,n.eq.5)
  call set_FxFx_shower_scale_nbody(q)
  if (any(shower_scale_nbody.ne.q)) error stop 'incorrect FxFx S starts'
  do config=1,2
     ! A massive emitter with a beam or a final-state colour partner.
     born(:,1,1)=[501,0]
     born(:,2,1)=[0,502]
     born(:,3,1)=[501,0]
     born(:,4,1)=[0,502]
     if (config.eq.2) then
        born(:,2,1)=[0,501]
        born(:,3,1)=[502,0]
     endif
     if (n.eq.6) then
        born(:,b,1)=[503,502]
        born(:,4,1)=[0,503]
     endif
     col(:,:b)=born(:,:,1)
     col(:,n)=[col(1,3),504]
     col(:,3)=[504,0]
     call connections(b,born(:,:,1),valid_dipole_n(:,:,1))
     call connections(n,col,valid_dipole_n1)
     mccntcalled=0
     emsca_H=-999d0
     call compute_delta(p,prob)
     if (.not.(prob.gt.0d0.and.prob.lt.1d0).or.mccntcalled.ne.8) error stop 'invalid physical Delta'
     if (any(emsca_H(1,1,:,:).ne.-999d0)) error stop 'changed another fold'
     if (any(valid_dipole_n1.neqv.(emsca_H(1,2,:,:).gt.0d0))) error stop 'wrong directed starts'
     call get_delta_stopping_scales(p,ids,born(:,:,1),shower_scale_nbody,7000d0,stops,masses,dead)
     survival=1d0
     do i=1,b
        do j=1,b
           if (.not.valid_dipole_n(i,j,1)) cycle
           if (dead(i,j)) error stop 'unexpected dead zone'
           if (i.eq.3.and.emsca_H(1,2,3,n).ne.stops(i,j)) error stop 'lost top H start'
           if (i.eq.4.and.emsca_H(1,2,4,merge(n,j,j.eq.3)).ne.stops(i,j)) error stop 'lost antitop H start'
           kind=merge(1,merge(2,4,j.gt.2),i.le.2)
           single=pysudakov_safe(stops(i,j),masses(i,j),id(i,1),kind,mcmass) / &
                  pysudakov_safe(q,masses(i,j),id(i,1),kind,mcmass)
           if (abs(id(i,1)).eq.6.and..not.(single.gt.0d0.and.single.lt.1d0)) error stop 'inactive top'
           survival=survival*single
        enddo
     enddo
     ! With one live connection per leg and flat PDFs the table ratios
     ! multiply directly. The extra Born gluon mixes its two intervals.
     if (n.eq.5.and.abs(survival-prob).gt.1d-11) error stop 'wrong Delta product'
     print *,'PASS',config,prob
  enddo
contains
  subroutine connections(m,colours,mask)
    integer :: m,colours(2,m),a,b
    logical :: mask(m,m)
    do a=1,m
       do b=1,m
          mask(a,b)=a.ne.b.and.((colours(1,a).gt.0.and.any(colours(:,b).eq.colours(1,a))).or. &
                                (colours(2,a).gt.0.and.any(colours(:,b).eq.colours(2,a))))
       enddo
    enddo
  end subroutine
end program

subroutine read_leshouche_info(real_ids,mothers,colours,count)
  implicit none
  include 'nexternal.inc'
  integer :: real_ids(nexternal),mothers(2,nexternal),colours(2,nexternal),count
  integer :: ids(nexternal),col(2,nexternal)
  common /test_real/ ids,col
  real_ids=ids
  mothers=0
  colours=col
  count=1
end subroutine

subroutine fill_icolor_H(flow,jpart,overwrite)
  implicit none
  include 'nexternal.inc'
  integer :: flow,jpart(7,3-nexternal:2*nexternal-3)
  logical :: overwrite
  integer :: ids(nexternal),col(2,nexternal)
  common /test_real/ ids,col
  jpart(4:5,1:nexternal)=col
end subroutine

double precision function pdg2pdf(beam,id,leg,x,q)
  implicit none
  integer :: beam,id,leg
  double precision :: x,q
  if (beam.ne.1.or.abs(id).ne.2.or.leg.gt.2) error stop 'non-beam PDF'
  pdg2pdf=1d0
end function

double precision function get_mass_from_id(id)
  implicit none
  integer :: id
  if (id.ne.4.and.id.ne.5) error stop 'unexpected flavour'
  get_mass_from_id=0d0
end function

subroutine amcatnlo_fastjetppgenkt_timed()
  error stop 'unexpected dead-zone fallback'
end subroutine

double precision function amcatnlo_fastjetdmergemax()
  error stop 'unexpected dead-zone fallback'
end function

! Read-only probe of the ordinary MC@NLO-Delta (deltar_mode 0) H-event
! integrand, linked into a PRIVATE copy of an MG7 export.
!
! It records, per MINT point, the signed weights of the H-event lines
!   type 1  real emission R (times probne)
!   type 13 MC counterterm  -M_MC (times probne)
!   type 8,9,10  G replacements -(1-G) x FKS soft / coll / soft-coll (times probne)
! binned in cumulative pT(pair)>cut of the REAL kinematics (momenta_m(:,:,2,i)),
! split by initial-state flavour class and by the support of the Delta
! factor of the native history that produced the line (raw probne > 0 or = 0).
! Per-iteration sums S1, S2 are written to hl_iter.dat for block errors.
!
! Environment:
!   HL_PROBNE = native | one | ind   (default one)
!       native: probne**HL_LAMPOW on (0,1)  (reproduces the d4 export)
!       one:    probne = 1 for every history (raw R - M, tag raw probne = 0)
!       ind:    probne = 1(raw probne > 0)  (lambda -> 0 limit of probne**lambda)
!   HL_LAMPOW = exponent for native (default 0.0625)
!   HL_NOVIRT = 1 skips the n-body soft-virtual block (never an H line)
module hl_state
  implicit none
  integer, parameter :: ncat=20, nz=3, nch=5, ncut=11, nlam=5
  double precision, parameter :: lams(nlam)=[0.0625d0,0.125d0,0.25d0,0.5d0,1d0]
  ! cat: 1 R(1) 2 MC(13) 3 Gs(8) 4 Gc(9) 5 Gsc(10) 6 H=1..5
  !      7 M_G=-(3+4+5) 8 M=-(2+3+4+5) (positive counterterm convention)
  !      9..13  H*raw^lam, 14..18 R*raw^lam for lam=lams (raw = this history's
  !      unmodified probne; used with HL_PROBNE=one, where the lines carry probne=1)
  !      19 M with its PDFs re-evaluated at the Born-state scale mu_B = max(2,H_T/2) of
  !         momenta_m(:,:,1,i) (same x, flavours), i.e. the scale of a PDF-frozen shower
  !      20 the MC part (type 13) of 19
  ! nz:  1 raw probne>0 (Delta support) 2 raw probne=0 3 both
  ! nch: 1 gg 2 qqbar 3 qg/gq 4 qq 5 all
  double precision, parameter :: cuts(ncut)=[0d0,5d0,10d0,20d0,30d0,50d0,75d0,100d0,150d0,200d0,300d0]
  integer :: mode=1
  double precision :: lampow=0.0625d0
  logical :: novirt=.false., initialised=.false.
  logical :: cur_zero=.false.
  logical, allocatable :: line_zero(:)
  double precision, allocatable :: line_raw(:)
  double precision :: cur_raw=1d0
  double precision :: v(ncat,nz,nch,ncut), s1(ncat,nz,nch,ncut), s2(ncat,nz,nch,ncut)
  integer(kind=8) :: ndelta=0, nzero=0, nunit=0, npoint_nz=0, nmis=0, niter=0, nother=0, nlog=0
  double precision :: maxmis=0d0, asmin=huge(1d0), asmax=-huge(1d0)
  integer :: pmin=huge(1), pmax=-huge(1)
  integer :: lun=-1
contains
  subroutine hl_init()
    character(len=64) :: s
    integer :: st
    if (initialised) return
    initialised=.true.
    call get_environment_variable('HL_PROBNE',s,status=st)
    if (st.eq.0) then
       select case(trim(s))
       case('native'); mode=0
       case('one');    mode=1
       case('ind');    mode=2
       case default; write(*,*) 'HL_PROBNE unknown: ',trim(s); stop 1
       end select
    endif
    call get_environment_variable('HL_LAMPOW',s,status=st)
    if (st.eq.0) read(s,*) lampow
    call get_environment_variable('HL_NOVIRT',s,status=st)
    novirt=(st.eq.0.and.trim(s).eq.'1')
    s1=0d0; s2=0d0
    open(newunit=lun,file='hl_iter.dat',status='replace',action='write')
    write(lun,'(a,i2,a,es12.5,a,l2)') '# hl_probe mode',mode,' lampow',lampow,' novirt',novirt
    write(lun,'(a,4i4)') '# dims ncat nz nch ncut',ncat,nz,nch,ncut
    write(lun,'(a,11f8.1)') '# cuts',cuts
    write(*,*) 'hl_probe: mode, lampow, novirt =',mode,lampow,novirt
  end subroutine hl_init
end module hl_state

subroutine hl_delta(probne)
  use hl_state
  implicit none
  double precision probne,raw
  call hl_init()
  raw=probne
  ndelta=ndelta+1
  cur_zero=(raw.le.0d0)
  cur_raw=raw
  if (cur_zero) nzero=nzero+1
  if (raw.ge.1d0) nunit=nunit+1
  select case(mode)
  case(0)
     if (raw.gt.0d0.and.raw.lt.1d0) probne=raw**lampow
  case(1)
     probne=1d0
  case(2)
     probne=merge(1d0,0d0,raw.gt.0d0)
  end select
end subroutine hl_delta

subroutine hl_reset_zero()
  use hl_state
  implicit none
  cur_zero=.false.
  cur_raw=1d0
end subroutine hl_reset_zero

subroutine hl_note(i)
  use hl_state
  implicit none
  integer i
  logical, allocatable :: tmp(:)
  double precision, allocatable :: tmpd(:)
  if (.not.allocated(line_zero)) allocate(line_zero(max(64,2*i)),line_raw(max(64,2*i)))
  if (size(line_zero).lt.i) then
     allocate(tmp(2*i)); tmp(1:size(line_zero))=line_zero
     call move_alloc(tmp,line_zero)
     allocate(tmpd(2*i)); tmpd(1:size(line_raw))=line_raw
     call move_alloc(tmpd,line_raw)
  endif
  line_zero(i)=cur_zero
  line_raw(i)=cur_raw
end subroutine hl_note

logical function hl_skipvirt()
  use hl_state
  implicit none
  call hl_init()
  hl_skipvirt=novirt
end function hl_skipvirt

subroutine hl_point(fsigned)
  use hl_state
  use weight_lines, only: icontr,itype,wgts,momenta_m,niproc,parton_iproc,parton_pdg,g_strong,QCDpower,wgt, &
       bjx,scales2
  implicit none
  double precision fsigned
  integer i,j,c,z,ch,k,id1,id2,l
  double precision w,pt,px,py,tot,sfr,fr(4),allsum,raw,wl,wb,frb(4),mub,mu,num,den,ht,e,pz
  integer n
  double precision, external :: pdg2pdf
  call hl_init()
  v=0d0
  allsum=0d0
  do i=1,icontr
     w=wgts(1,i)
     allsum=allsum+w
     select case(itype(i))
     case(1);  c=1
     case(13); c=2
     case(8);  c=3
     case(9);  c=4
     case(10); c=5
     case default
        nother=nother+1
        cycle
     end select
     if (w.eq.0d0) cycle
     asmin=min(asmin,g_strong(i)**2/(16d0*atan(1d0)))
     asmax=max(asmax,g_strong(i)**2/(16d0*atan(1d0)))
     pmin=min(pmin,QCDpower(i)); pmax=max(pmax,QCDpower(i))
     if (wgt(2,i).ne.0d0.or.wgt(3,i).ne.0d0) nlog=nlog+1
     px=momenta_m(1,3,2,i)+momenta_m(1,4,2,i)
     py=momenta_m(2,3,2,i)+momenta_m(2,4,2,i)
     pt=sqrt(px*px+py*py)
     z=1
     raw=1d0
     if (allocated(line_zero)) then
        if (size(line_zero).ge.i) then
           if (line_zero(i)) z=2
           raw=max(0d0,min(1d0,line_raw(i)))
        endif
     endif
     fr=0d0
     sfr=0d0
     do j=1,niproc(i)
        id1=parton_pdg(1,j,i); id2=parton_pdg(2,j,i)
        if (id1.eq.21.and.id2.eq.21) then; ch=1
        elseif (id1.eq.21.or.id2.eq.21) then; ch=3
        elseif (id1.eq.-id2) then; ch=2
        else; ch=4
        endif
        fr(ch)=fr(ch)+parton_iproc(j,i)
        sfr=sfr+parton_iproc(j,i)
     enddo
     ! PDFs of the M lines re-evaluated at the Born-state scale (same x and flavours)
     frb=0d0
     if (c.ge.2.and.c.le.5.and.sfr.ne.0d0) then
        ht=0d0
        do n=3,size(momenta_m,2)
           e=momenta_m(0,n,1,i); pz=momenta_m(3,n,1,i)
           ht=ht+sqrt(max(0d0,(e+pz)*(e-pz)))
        enddo
        mub=max(2d0,ht/2d0)
        mu=sqrt(scales2(3,i))
        do j=1,niproc(i)
           id1=parton_pdg(1,j,i); id2=parton_pdg(2,j,i)
           den=pdg2pdf(1,id1,1,bjx(1,i),mu)*pdg2pdf(1,id2,2,bjx(2,i),mu)
           num=pdg2pdf(1,id1,1,bjx(1,i),mub)*pdg2pdf(1,id2,2,bjx(2,i),mub)
           if (den.ne.0d0) then
              if (id1.eq.21.and.id2.eq.21) then; ch=1
              elseif (id1.eq.21.or.id2.eq.21) then; ch=3
              elseif (id1.eq.-id2) then; ch=2
              else; ch=4
              endif
              frb(ch)=frb(ch)+parton_iproc(j,i)*num/den
           endif
        enddo
        frb=frb/sfr
     endif
     if (sfr.ne.0d0) then
        fr=fr/sfr
     else
        fr=0d0; fr(4)=1d0
     endif
     do k=1,ncut
        if (pt.lt.cuts(k).and.k.gt.1) exit
        do ch=1,4
           v(c,z,ch,k)=v(c,z,ch,k)+w*fr(ch)
        enddo
        v(c,z,5,k)=v(c,z,5,k)+w
        if (c.ge.2.and.c.le.5) then
           wb=-w*sum(frb)
           v(19,z,5,k)=v(19,z,5,k)+wb
           if (c.eq.2) v(20,z,5,k)=v(20,z,5,k)+wb
           do ch=1,4
              v(19,z,ch,k)=v(19,z,ch,k)-w*frb(ch)
              if (c.eq.2) v(20,z,ch,k)=v(20,z,ch,k)-w*frb(ch)
           enddo
        endif
        do l=1,nlam
           wl=w*raw**lams(l)
           v(8+l,z,5,k)=v(8+l,z,5,k)+wl
           if (c.eq.1) v(13+l,z,5,k)=v(13+l,z,5,k)+wl
           do ch=1,4
              v(8+l,z,ch,k)=v(8+l,z,ch,k)+wl*fr(ch)
              if (c.eq.1) v(13+l,z,ch,k)=v(13+l,z,ch,k)+wl*fr(ch)
           enddo
        enddo
     enddo
  enddo
  v(6,:,:,:)=v(1,:,:,:)+v(2,:,:,:)+v(3,:,:,:)+v(4,:,:,:)+v(5,:,:,:)
  v(7,:,:,:)=-(v(3,:,:,:)+v(4,:,:,:)+v(5,:,:,:))
  v(8,:,:,:)=v(7,:,:,:)-v(2,:,:,:)
  v(:,3,:,:)=v(:,1,:,:)+v(:,2,:,:)
  tot=abs(allsum-fsigned)/max(1d-300,abs(fsigned)+abs(allsum))
  if (tot.gt.1d-9) then
     nmis=nmis+1
     maxmis=max(maxmis,tot)
  endif
  if (any(v.ne.0d0)) npoint_nz=npoint_nz+1
  s1=s1+v
  s2=s2+v*v
end subroutine hl_point

subroutine hl_end_iter(kp,ncalls)
  use hl_state
  implicit none
  integer kp,ncalls
  integer c,z,ch,k
  call hl_init()
  niter=niter+1
  write(lun,'(a,i6,3i12,5i12,es10.2)') 'IT',niter,kp,ncalls,npoint_nz,ndelta,nzero,nunit,nmis,nother,maxmis
  do k=1,ncut
     do ch=1,nch
        do z=1,nz
           do c=1,ncat
              if (s1(c,z,ch,k).eq.0d0.and.s2(c,z,ch,k).eq.0d0) cycle
              write(lun,'(4i3,2es24.16)') c,z,ch,k,s1(c,z,ch,k),s2(c,z,ch,k)
           enddo
        enddo
     enddo
  enddo
  write(lun,'(a,2es22.14,2i4,i12)') 'AS',asmin,asmax,pmin,pmax,nlog
  flush(lun)
  s1=0d0; s2=0d0; npoint_nz=0
end subroutine hl_end_iter

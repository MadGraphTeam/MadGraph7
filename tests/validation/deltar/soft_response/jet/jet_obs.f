! DY+jet variant of ../soft_obs.f: READ-ONLY observer of the scalar
! step-2 MINT generation. Changes: so_calls.dat carries the Born
! flavours, the Born jet, beam 1 and the gluon of each map in that map's
! Born CM; so_rows.dat carries the real (1, 11) and G (8-10) parts.
! Inserted into a PRIVATE copy of the generated code by record.py.
! It never calls ran2/ran3, never writes weight_lines, momenta or any common
! block. It records, for every MINT trial (accepted or rejected):
!   * every compute_MC_subt_term call that created type-12/13 lines
!     (the native MC map of one history/fold): Born of THAT map, gluon of
!     THAT map in the Born CM frame, FKS indices          -> so_calls.dat
!   * every row of every group right before fill_mint_function_NLOPS
!     (pre-Delta-r, mode 1), with its type-12/13 contributions resolved
!     per MC call, and the remaining (unchanged) part      -> so_rows.dat
!   * the trial bound, f(1), stream and accept flag       -> so_trials.dat
!   * the selected (written) row of accepted trials        -> so_events.dat
! A replacement M_b -> rho_b M_b of the native MC kernel of call b acts
! linearly on these lines, so new rows = rest + sum_b rho_b c_b exactly.
      module soft_obs
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      use iso_fortran_env, only: int64
      implicit none
      private
      public so_begin,so_mc_begin,so_mc_end,so_capture,so_trial,so_event
      integer :: uc=0,ur=0,ut=0,ue=0,ud=0
      integer(int64) :: ntrial=0
      integer :: ncall=0,icontr0=0,ndebug=0,nrows=0,ncapt=0
      integer,allocatable :: tag(:),tagtype(:)
      double precision,allocatable :: tagw(:)
      double precision :: rabs=0d0,maxid=0d0
      integer :: ntagbad=0
      contains

      subroutine opn()
      if (uc/=0) return
      open(newunit=uc,file='so_calls.dat',status='replace',
     $     action='write')
      open(newunit=ur,file='so_rows.dat',status='replace',
     $     action='write')
      open(newunit=ut,file='so_trials.dat',status='replace',
     $     action='write')
      open(newunit=ue,file='so_events.dat',status='replace',
     $     action='write')
      open(newunit=ud,file='so_debug.dat',status='replace',
     $     action='write')
      end subroutine

      subroutine grow(n)
      integer,intent(in) :: n
      integer,allocatable :: b1(:),b2(:)
      double precision,allocatable :: b3(:)
      integer m
      if (.not.allocated(tag)) then
         allocate(tag(max(n,256)),tagtype(max(n,256)),tagw(max(n,256)))
         tag=0
         tagtype=0
         tagw=0d0
      endif
      if (size(tag)>=n) return
      m=max(n,2*size(tag))
      allocate(b1(m),b2(m),b3(m))
      b1=0
      b2=0
      b3=0d0
      b1(:size(tag))=tag
      b2(:size(tag))=tagtype
      b3(:size(tag))=tagw
      call move_alloc(b1,tag)
      call move_alloc(b2,tagtype)
      call move_alloc(b3,tagw)
      end subroutine

! Before each MINT trial (gen, scalar path).
      subroutine so_begin()
      call opn()
      ntrial=ntrial+1
      ncall=0
      nrows=0
      ncapt=0
      rabs=0d0
      maxid=0d0
      ntagbad=0
      if (allocated(tag)) then
         tag=0
         tagtype=0
         tagw=0d0
      endif
      end subroutine

! Right before the iconnect loop of compute_MC_subt_term.
      subroutine so_mc_begin()
      use weight_lines, only: icontr
      call grow(icontr+64)
! lines above icontr are dead (stores may have been rebuilt)
      tag(icontr+1:)=0
      tagtype(icontr+1:)=0
      icontr0=icontr
      end subroutine

! Right after the iconnect loop: tag the new lines with this call and
! write the kinematics of this native map. p, p_born in their own
! frames; the Born CM gluon is formed through the lab frame using the
! Bjorken x of the real (xbk) and of this map's Born (xbjrk_cnt(:,0)).
      subroutine so_mc_end(p,p_born,xi,y,ifks,jfks)
      use weight_lines, only: icontr,itype,wgt,mc_H_only,mc_S_only
      use fks_phase_space_data, only: xbjrk_cnt
      implicit none
      include 'nexternal.inc'
      include 'run.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      double precision,intent(in) :: p(0:3,nexternal),
     $     p_born(0:3,nexternal-1),xi,y
      integer,intent(in) :: ifks,jfks
      integer nfksp,ipdg
      integer              nFKSprocess
      common/c_nFKSprocess/nFKSprocess
      integer i,n12,n13,fl,l,ijet,lr
      double precision bcm(0:3,nexternal-1),cons
      double precision pb(0:3),yfr,yfb,ylr,ylb,dy,k(0:3),t(0:3),
     $     sq,ct,cg,ph,om,kt,yb
      if (icontr<=icontr0) return
      nfksp=nFKSprocess
      ipdg=PDG_TYPE_D(nfksp,ifks)
      if (ifks/=FKS_I_D(nfksp).or.jfks/=FKS_J_D(nfksp))
     $     error stop 'so: FKS indices'
      call grow(icontr)
      ncall=ncall+1
      n12=0
      n13=0
      do i=icontr0+1,icontr
         tag(i)=ncall
         tagtype(i)=itype(i)
         tagw(i)=wgt(1,i)
         if (itype(i)==12) n12=n12+1
         if (itype(i)==13) n13=n13+1
         if (itype(i)/=12.and.itype(i)/=13)
     $        error stop 'so: non-MC line inside MC call'
      enddo
! rapidities: frame of p (real) and of p_born relative to the lab
      pb=p(:,1)+p(:,2)
      yfr=0.5d0*log((pb(0)+pb(3))/(pb(0)-pb(3)))
      ylr=0.5d0*log(xbk(1)/xbk(2))
      pb=p_born(:,1)+p_born(:,2)
      yfb=0.5d0*log((pb(0)+pb(3))/(pb(0)-pb(3)))
      ylb=0.5d0*log(xbjrk_cnt(1,0)/xbjrk_cnt(2,0))
      sq=sqrt(max(0d0,pb(0)**2-pb(1)**2-pb(2)**2-pb(3)**2))
! k: frame(p) -> lab -> Born CM ; t: frame(p_born) -> Born CM
      dy=(ylr-yfr)-ylb
      call bz(p(:,ifks),dy,k)
      call bz(p_born(:,3),-yfb,t)
      ct=t(3)/sqrt(t(1)**2+t(2)**2+t(3)**2)
      cg=k(3)/sqrt(k(1)**2+k(2)**2+k(3)**2)
      ph=modulo(atan2(k(2),k(1))-atan2(t(2),t(1)),
     $     8d0*atan(1d0))
      om=k(0)
      kt=sqrt(k(1)**2+k(2)**2)
      fl=0
      if (mc_H_only) fl=fl+1
      if (mc_S_only) fl=fl+2
! Born CM must have zero transverse momentum of the incoming pair
      if (abs(pb(1))+abs(pb(2))>1d-8*pb(0))
     $     error stop 'so: Born beams not collinear'
! Born in its CM: one coloured final leg (DY+jet), massless partons.
! Record that leg, beam 1, and the momentum-conservation defect.
! Born leg l is real leg l (l<ifks) or l+1 (l>=ifks). The jet is the
! unique final Born leg whose real leg is coloured (ijet=-1 otherwise).
      ijet=0
      do l=1,nexternal-1
         call bz(p_born(:,l),-yfb,bcm(:,l))
         lr=l
         if (l>=ifks) lr=l+1
         if (l>nincoming.and.abs(PARTICLE_TYPE_D(nfksp,lr))/=1) then
            if (ijet==0) then
               ijet=l
            else
               ijet=-1
            endif
         endif
      enddo
      cons=0d0
      do l=0,3
         cons=max(cons,abs(sum(bcm(l,nincoming+1:nexternal-1))
     $        -sum(bcm(l,1:nincoming))))
      enddo
      write(uc,'(*(i0,1x))',advance='no') ntrial,ncall,nfksp,ifks,
     $     jfks,ipdg,n12,n13,fl,ijet,PDG_TYPE_D(nfksp,1:nexternal),
     $     PARTICLE_TYPE_D(nfksp,1:nexternal)
      if (ijet>0) then
         write(uc,'(*(es17.9e3,1x))') sq,xi,y,k,bcm(:,ijet),
     $        bcm(0,1),bcm(3,1),cons/sq
      else
         write(uc,'(*(es17.9e3,1x))') sq,xi,y,k,(0d0,l=0,3),
     $        bcm(0,1),bcm(3,1),cons/sq
      endif
      if (ndebug<3000) then
         ndebug=ndebug+1
         write(ud,'(i0,1x,i0,1x,i0,1x,i0,*(1x,es23.15e3))') ntrial,
     $        ncall,nfksp,jfks,xbk(1:2),xbjrk_cnt(1:2,0),
     $        p(:,1:nexternal),p_born(:,1:nexternal-1)
      endif
      end subroutine

      subroutine bz(a,dy,b)
! boost along z increasing rapidities by dy
      double precision,intent(in) :: a(0:3),dy
      double precision,intent(out) :: b(0:3)
      double precision c,s
      c=cosh(dy)
      s=sinh(dy)
      b(0)=c*a(0)+s*a(3)
      b(1)=a(1)
      b(2)=a(2)
      b(3)=s*a(0)+c*a(3)
      end subroutine

! Right before fill_mint_function_NLOPS: every row of every group.
      subroutine so_capture()
      use weight_lines
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      integer iproc_save(fks_configs),eto(maxproc,fks_configs),
     $     etoi(maxproc,fks_configs),maxproc_found
      common/cproc_combination/iproc_save,eto,etoi,maxproc_found
      integer,parameter :: mx=4096
      integer i,j,k,m,jj,lo,hi,t,nc,c,cid(mx),ctp(mx),igrp
      double precision tot,rest,camt(mx),part,raw,sc,r1,r11,g8
      integer nr1
      logical hard
      call opn()
      ncapt=ncapt+1
      if (icontr==0) return
      call grow(icontr)
      igrp=0
      do i=1,icontr
         if (group_size(i)==0) cycle
         igrp=igrp+1
         hard=H_event(i)
         do j=1,niproc(i)
            raw=unwgt(j,i)
            tot=0d0
            rest=0d0
            r1=0d0
            r11=0d0
            g8=0d0
            nr1=0
            nc=0
            do k=1,group_size(i)
               m=group_member(k,i)
               t=itype(m)
               if (t==1) nr1=nr1+1
               lo=j
               hi=j
               if (.not.hard) then
                  lo=1
                  hi=iproc_save(nFKS(m))
               endif
               do jj=lo,hi
                  if (.not.hard) then
                     if (eto(jj,nFKS(m))/=j) cycle
                  endif
                  part=parton_iproc(jj,m)
                  tot=tot+part
                  if (t==1) r1=r1+part
                  if (t==11) r11=r11+part
                  if (t>=8.and.t<=10) g8=g8+part
                  if ((t==12.or.t==13).and.part/=0d0) then
                     if (tag(m)<=0.or.tagtype(m)/=t) then
                        ntagbad=ntagbad+1
                        rest=rest+part
                        cycle
                     endif
                     do c=1,nc
                        if (cid(c)==tag(m).and.ctp(c)==t) exit
                     enddo
                     if (c>nc) then
                        if (nc==mx) error stop 'so: too many calls'
                        nc=nc+1
                        cid(nc)=tag(m)
                        ctp(nc)=t
                        camt(nc)=0d0
                     endif
                     camt(c)=camt(c)+part
                  else
                     rest=rest+part
                  endif
               enddo
            enddo
            sc=max(abs(raw),abs(tot),1d-300)
            maxid=max(maxid,abs(tot-raw)/sc)
            rabs=rabs+abs(raw)
            nrows=nrows+1
            write(ur,'(i0,1x,i0,1x,i0,1x,i0,1x,i0,1x,i0,'//
     $           '*(1x,es23.15e3))')
     $           ntrial,igrp,j,merge(2,1,hard),nc,nr1,raw,rest,r1,r11,g8,
     $           (dble(cid(c)*100+ctp(c)),camt(c),c=1,nc)
         enddo
      enddo
      end subroutine

! After check_upper_bound in gen (accepted or not).
      subroutine so_trial(vn,bound,f1,found)
      integer,intent(in) :: vn
      double precision,intent(in) :: bound,f1
      logical,intent(in) :: found
      integer ok
      call opn()
      ok=1
      if (abs(rabs-f1)>1d-10*max(abs(f1),1d-300)) ok=0
      if (ncapt>1) ok=-ncapt
      write(ut,'(i0,1x,i0,1x,i0,1x,i0,1x,i0,1x,i0,1x,i0,'//
     $     '*(1x,es23.15e3))') ntrial,vn,merge(1,0,found),ok,ncall,
     $     nrows,ntagbad,bound,f1,rabs,maxid
      if (ok==0.and.f1/=0d0) then
         write(*,*) 'so: abs closure failed',ntrial,rabs,f1
         error stop 'so: abs closure'
      endif
      end subroutine

! After select_native_event of an accepted trial.
      subroutine so_event()
      use weight_lines
      integer i,igrp
      call opn()
      igrp=0
      do i=1,icontr_picked
         if (group_size(i)>0) igrp=igrp+1
      enddo
      write(ue,'(i0,1x,i0,1x,i0,1x,i0)') ntrial,igrp,iproc_picked,
     $     merge(2,1,H_event(icontr_picked))
      flush(uc)
      flush(ur)
      flush(ut)
      flush(ue)
      end subroutine
      end module soft_obs

      subroutine so_begin_hook()
      use soft_obs, only: so_begin
      call so_begin()
      end subroutine

      subroutine so_trial_hook(vn,bound,f1,found)
      use soft_obs, only: so_trial
      integer vn
      double precision bound,f1
      logical found
      call so_trial(vn,bound,f1,found)
      end subroutine

      subroutine so_mc_begin_hook()
      use soft_obs, only: so_mc_begin
      call so_mc_begin()
      end subroutine

      subroutine so_mc_end_hook(p,p_born,xi,y,ifks,jfks)
      use soft_obs, only: so_mc_end
      implicit none
      include 'nexternal.inc'
      double precision p(0:3,nexternal),p_born(0:3,nexternal-1),xi,y
      integer ifks,jfks
      call so_mc_end(p,p_born,xi,y,ifks,jfks)
      end subroutine

      subroutine so_capture_hook()
      use soft_obs, only: so_capture
      call so_capture()
      end subroutine

      subroutine so_event_hook()
      use soft_obs, only: so_event
      call so_event()
      end subroutine

! Validation only. owner_limits.py prepends this module to a PRIVATE
! copy of deltar_mint.f. It reads the weight lines after deltar_apply
! (mode 1, imode 2) and after every MINT acceptance test. It draws no
! random numbers and writes nothing back into the physics state.
      module owner_limits_obs
      use weight_lines
      use deltar_pairing, only: resolution,damping_factor
      use scale_module, only: emsca_S_hard,scaleMCcut
      use mc_native_context, only: history_flavours
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      implicit none
      private
      public owner_observe,owner_proposal
      integer,save :: ugrp=0,umix=0,uprop=0,napply=0
      integer,parameter :: nhead=22
      contains

! One-off table of the FKS sectors of this directory (for the partition).
      subroutine write_sectors()
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      integer u,c,i
      open(newunit=u,file='owner_sectors.dat',status='replace',action='write')
      do c=1,fks_configs
         write(u,'(a,*(1x,i0))') 'S',c,fks_i_d(c),fks_j_d(c),nexternal,
     $        fks_integrated,particle_type_d(c,1:nexternal),
     $        pdg_type_d(c,1:nexternal)
         do i=1,nexternal
            if (fks_j_from_i_d(c,i,0)<=0) cycle
            write(u,'(a,*(1x,i0))') 'J',c,i,
     $           fks_j_from_i_d(c,i,0:fks_j_from_i_d(c,i,0))
         enddo
      enddo
      close(u)
      end subroutine

      subroutine owner_observe()
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'run.inc'
      integer iproc_save(fks_configs),eto(maxproc,fks_configs),
     $     etoi(maxproc,fks_configs),maxproc_found
      common/cproc_combination/iproc_save,eto,etoi,maxproc_found
      integer i,j,k,m,mm,is,a,js,nown,nfld,nnf,orow
      logical seen
      double precision rec(nhead+4*nexternal),start,kt,d,qh,h,s,keep,
     $     absh,sgnh,elig,oppo,moved,smoved,ktm,part
      napply=napply+1
      if (ugrp==0) then
         call write_sectors()
         open(newunit=ugrp,file='owner_groups.bin',status='replace',
     $        action='write',access='stream',form='unformatted')
         open(newunit=umix,file='owner_mixed.dat',status='replace',
     $        action='write')
      endif
      if (icontr==0) return
      start=-1d0
      if (deltar_scale_owner(1)>0) start=
     $     emsca_S_hard(deltar_scale_owner(1),deltar_scale_owner(2))
      is=0
      do i=1,icontr
         if (H_event(i).or.group_size(i)==0) cycle
         is=i
      enddo
      do i=1,icontr
         if (.not.H_event(i).or.group_size(i)==0) cycle
         absh=sum(abs(unwgt(1:niproc(i),i)))
         if (absh==0d0) cycle
         sgnh=sum(unwgt(1:niproc(i),i))
         a=event_owner(i)
         kt=resolution(momenta(:,:,i),fks_i_d(a),fks_j_d(a))
         d=-1d0
         if (start>0d0.and.kt>0d0) d=damping_factor(kt,start,deltar_profile)
         qh=max(scaleMCcut,deltar_qfactor*kt)
! Distinct owners, folds and FKS configurations among the group members.
         nown=0
         nfld=0
         nnf=0
         do k=1,group_size(i)
            m=group_member(k,i)
            seen=.false.
            do mm=1,k-1
               seen=seen.or.event_owner(group_member(mm,i))==event_owner(m)
            enddo
            if (.not.seen) nown=nown+1
            seen=.false.
            do mm=1,k-1
               seen=seen.or.ifold_cnt(group_member(mm,i))==ifold_cnt(m)
            enddo
            if (.not.seen) nfld=nfld+1
            seen=.false.
            do mm=1,k-1
               seen=seen.or.nFKS(group_member(mm,i))==nFKS(m)
            enddo
            if (.not.seen) nnf=nnf+1
         enddo
! Rows that deltar_apply could pair: same projection as in deltar_mint.
         elig=0d0
         oppo=0d0
         moved=0d0
         smoved=0d0
         do j=1,niproc(i)
            h=unwgt(j,i)
            if (h==0d0) cycle
            keep=1d0
            if (allocated(deltar_keep)) keep=deltar_keep(j,i)
            moved=moved+abs(h)*(1d0-keep)
            smoved=smoved+h*(1d0-keep)
            if (is==0.or.a>FKS_INTEGRATED) cycle
            orow=event_flavour(i,j,history_flavours)
            js=eto(orow,a)
            if (js<1.or.js>niproc(is)) cycle
            s=unwgt(js,is)
            if (s==0d0.or.sign(1d0,s)*h>=0d0) cycle
            oppo=oppo+abs(h)
            if (start>0d0.and.kt>0d0.and.ieee_is_finite(kt).and.
     $          qh<start) elig=elig+abs(h)
         enddo
         rec=0d0
         rec(1:nhead)=[dble(napply),dble(i),dble(a),dble(ifold_cnt(i)),
     $        dble(group_size(i)),dble(nown),dble(nfld),dble(nnf),
     $        dble(fks_i_d(a)),dble(fks_j_d(a)),dble(itype(i)),start,kt,
     $        d,sgnh,absh,elig,oppo,moved,smoved,dble(is),
     $        merge(1d0,0d0,allocated(deltar_keep))]
         rec(nhead+1:)=reshape(momenta(0:3,1:nexternal,i),
     $        [4*nexternal])
         write(ugrp) rec
         if (nown>1.or.nfld>1) then
            do k=1,group_size(i)
               m=group_member(k,i)
               ktm=resolution(momenta(:,:,i),fks_i_d(event_owner(m)),
     $              fks_j_d(event_owner(m)))
               part=sum(parton_iproc(1:niproc(i),m))
               write(umix,'(7(i0,1x),3(es24.16e3,1x))') napply,i,m,
     $              itype(m),nFKS(m),event_owner(m),ifold_cnt(m),ktm,
     $              part,kt
            enddo
         endif
      enddo
      end subroutine

      subroutine owner_proposal(vn,hit,f1,f2,bound)
      integer,intent(in) :: vn
      logical,intent(in) :: hit
      double precision,intent(in) :: f1,f2,bound
      if (uprop==0) open(newunit=uprop,file='owner_proposals.dat',
     $     status='replace',action='write')
      write(uprop,'(i0,1x,i0,1x,i0,3(1x,es24.16e3))') napply,vn,
     $     merge(1,0,hit),f1,f2,bound
      if (hit) then
         flush(uprop)
         if (ugrp/=0) flush(ugrp)
         if (umix/=0) flush(umix)
      endif
      end subroutine
      end module owner_limits_obs

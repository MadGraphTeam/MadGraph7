! Unmerged QCD S events. Stratify the original energy-fold base interval
! into K copies. Share the random *input* of the shower-scale map across
! copies, independently for each original sector and fold. Reconstruct
! the original scale and resonance probabilities before combining weights.
      module s_fold_copies
      use FKSParams, only: MCSFoldCopies
      use mint_module, only: ndim,ifold,imode,record_s_copy_norms
      use mc_point_state, only: native_fold_sample
      use scale_module, only: compute_shower_scale_nbody,emsca_S,emsca_S_hard
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      implicit none
      private
      public copy_scale,reset_copy_scales,project_s_copies
      contains

! nextlexi changes phi first, then angle, then energy. With E ordinary
! energy folds, expanded index i*K+c is fold i of copy c (zero based).
      subroutine copy_index(fold,c,slot)
      integer,intent(in) :: fold
      integer,intent(out) :: c,slot
      integer nyphi
      nyphi=ifold(ndim-1)*ifold(ndim)
      c=1+mod((fold-1)/nyphi,MCSFoldCopies)
      slot=1+((fold-1)/(nyphi*MCSFoldCopies))*nyphi+mod(fold-1,nyphi)
      end subroutine

      subroutine reset_copy_scales(sample,nsector)
      type(native_fold_sample),intent(inout) :: sample
      integer,intent(in) :: nsector
      integer n
      n=product(ifold(1:ndim))/MCSFoldCopies
      if (.not.allocated(sample%s_uniform)) allocate(sample%s_uniform(0:nsector,n))
      sample%s_uniform=-1d0
      end subroutine

! Index zero is the fallback Born draw. A later sector call may overwrite
! that scale. Share neither this draw with a sector nor distinct sectors
! with each other. The table belongs to the MINT point, also in batches.
      subroutine copy_scale(sample,sector,fold,p,flow,mass)
      type(native_fold_sample),intent(inout) :: sample
      integer,intent(in) :: sector,fold
      integer :: flow
      double precision :: p(0:3,*)
      double precision,intent(in) :: mass
      double precision,external :: ran2
      integer c,slot
      if (MCSFoldCopies==1.or.imode<1) then
         call compute_shower_scale_nbody(p,flow,mass)
         return
      endif
      call copy_index(fold,c,slot)
      if (sample%s_uniform(sector,slot)<0d0) sample%s_uniform(sector,slot)=ran2()
      call compute_shower_scale_nbody(p,flow,mass,sample%s_uniform(sector,slot))
      end subroutine

! During integration and generation update only the absolute measure.
! On an accepted point, reconstruct the law and preselect one S outcome
! conditional on writing S. The ordinary event picker then samples H vs S
! with their respective absolute weights. The nominal signed integral has
! already been evaluated using the original groups in both steps.
      subroutine project_s_copies(absolute,granny)
      use weight_lines, only: icontr,niproc,group_size,group_member,
     $     H_event,unwgt,itype,ifold_cnt,nFKS,wgts,parton_iproc,deltar_scale_owner
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      double precision,intent(inout),optional :: absolute
      integer,intent(out),optional :: granny
      integer iproc_save(fks_configs),eto(maxproc,fks_configs),
     $     etoi(maxproc,fks_configs),maxproc_found
      common/cproc_combination/iproc_save,eto,etoi,maxproc_found
      logical write_granny(fks_configs)
      integer which_is_granny(fks_configs)
      common/write_granny_resonance/which_is_granny,write_granny
      integer i,j,k,m,nf,nr,nslot,ncopy,c,s,f,l,js,old,ig,is
      integer,allocatable :: representative(:,:),class_of(:)
      double precision,external :: ran2
      double precision total,nominal,norm,sector_norm,w,err,u,integral,scale,collapsed
      double precision,allocatable :: rows(:,:),radiation(:,:),born(:,:),
     $     fold(:),parent(:,:),choice(:,:),slot_p(:,:,:),term(:),check(:)
      if (present(granny)) then
         granny=0
         deltar_scale_owner=0
      endif
      if (present(granny).eqv.present(absolute)) error stop 'Invalid S projection request'
      is=0
      do i=1,icontr
         if (H_event(i).or.group_size(i)==0) cycle
         if (is/=0) error stop 'MCSFoldCopies requires one S leader'
         is=i
      enddo
      if (is==0) return
      nr=niproc(is)
      nf=product(ifold(1:ndim))
      ncopy=MCSFoldCopies
      nslot=nf/ncopy
      allocate(rows(nr,ncopy),radiation(fks_configs,nf),born(fks_configs,nf),
     $     fold(nf),parent(fks_configs,ncopy),choice(fks_configs,ncopy),
     $     representative(fks_configs,nslot),slot_p(ncopy,fks_configs,nslot),
     $     term(nr),check(nr),class_of(fks_configs))
      rows=0d0
      radiation=0d0
      born=0d0
      fold=0d0
      parent=0d0
      choice=0d0
      slot_p=0d0
      representative=0
      class_of=0
      scale=0d0
! In step 1 only the nonvirtual S branch contributes to f(1).
! The virtual residual is trained separately in f(5). In step 2 the
! generator already isolated the chosen stream before calling us.
      do k=1,group_size(is)
         i=group_member(k,is)
         if (imode==1.and.itype(i)==14) cycle
         s=nFKS(i)
         f=ifold_cnt(i)
         call copy_index(f,c,l)
         do j=1,iproc_save(s)
            js=eto(j,s)
            if (js<1.or.js>nr) error stop 'MCSFoldCopies: missing flavour row'
            rows(js,c)=rows(js,c)+parton_iproc(j,i)
            scale=max(scale,abs(parton_iproc(j,i)))
         enddo
         w=wgts(1,i)
         fold(f)=fold(f)+w
         parent(s,c)=parent(s,c)+w
         select case (itype(i))
         case (2,3,14,15)
            born(s,f)=born(s,f)+w
         case default
            radiation(s,f)=radiation(s,f)+w
         end select
      enddo
      nominal=sum(abs(rows))
      err=maxval(abs(sum(rows,dim=2)-unwgt(:nr,is)))
      scale=max(scale,nominal,tiny(1d0))
      if (.not.ieee_is_finite(nominal).or.err>1d-10*scale)
     $     error stop 'MCSFoldCopies: reconstructed S rows differ from generator'
      if (nominal==0d0) return

! Match pick_S_scale_owner on EACH copy. Compute probabilities using
! signed fold and sector totals, then take their magnitudes. Keep the
! fallback used when the radiation terms of a fold all vanish.
      do c=1,ncopy
         if (all(rows(:,c)==0d0)) cycle
         norm=0d0
         do f=1,nf
            call copy_index(f,m,l)
            if (m==c) norm=norm+abs(fold(f))
         enddo
         if (norm<=0d0) error stop 'MCSFoldCopies: zero fold weight'
         do f=1,nf
            call copy_index(f,m,l)
            if (m/=c.or.fold(f)==0d0) cycle
            if (all(radiation(:,f)==0d0)) radiation(:,f)=born(:,f)
            sector_norm=sum(abs(radiation(:,f)))
            if (sector_norm<=0d0) error stop 'MCSFoldCopies: zero scale weight'
            do s=1,fks_configs
               if (radiation(s,f)==0d0) cycle
               slot_p(c,s,l)=(abs(fold(f))/norm)*(abs(radiation(s,f))/sector_norm)
               old=representative(s,l)
               if (old==0) then
                  representative(s,l)=f
               elseif (emsca_S_hard(s,f)/=emsca_S_hard(s,old).or.
     $                 any(emsca_S(s,f,:,:)/=emsca_S(s,old,:,:))) then
                  error stop 'MCSFoldCopies: different starting scales in shared slot'
               endif
            enddo
         enddo

! The resonance selector in pick_unweight_contr is a second independent
! categorical draw within each copy. Coalesce only identical labels.
         norm=sum(abs(parent(:,c)))
         if (norm<=0d0) error stop 'MCSFoldCopies: zero resonance weight'
         do s=1,fks_configs
            if (parent(s,c)==0d0) cycle
            if (class_of(s)==0) then
               class_of(s)=s
               do j=1,fks_configs
                  if (class_of(j)==0.or.j==s) cycle
                  if ((write_granny(s).eqv.write_granny(j)).and.
     $                which_is_granny(s)==which_is_granny(j)) then
                     class_of(s)=class_of(j)
                     exit
                  endif
               enddo
            endif
            ig=class_of(s)
            choice(ig,c)=choice(ig,c)+abs(parent(s,c))/norm
         enddo
      enddo

! A(flav,slot,parent) = sum_c U(flav,c) p(slot|c) g(parent|c).
! Accumulate one flavour vector at a time, without a dense joint table.
      check=0d0
      total=0d0
      do ig=1,fks_configs
         if (class_of(ig)/=ig) cycle
         do l=1,nslot
            do s=1,fks_configs
               if (representative(s,l)==0) cycle
               term=matmul(rows,slot_p(:,s,l)*choice(ig,:))
               check=check+term
! Accumulate in the same order as the cumulative sampling loop below.
               do j=1,nr
                  total=total+abs(term(j))
               enddo
            enddo
         enddo
      enddo
      collapsed=sum(abs(unwgt(:nr,is)))
      if (.not.ieee_is_finite(total).or.total>nominal*(1d0+1d-10).or.
     $    collapsed-total>1d-10*scale.or.maxval(abs(check-unwgt(:nr,is)))>1d-10*scale)
     $    error stop 'MCSFoldCopies: joint S projection failed closure'
      if (present(absolute)) then
! The original combined S magnitude underestimates the norm when the
! signed terms for two different output labels have opposite signs.
         absolute=absolute+max(0d0,total-collapsed)
         call record_s_copy_norms(nominal,total,collapsed,sum(unwgt(:nr,is)))
         return
      endif
      unwgt(:nr,is)=0d0
      if (total==0d0) return
      u=ran2()
      integral=0d0
      do ig=1,fks_configs
         if (class_of(ig)/=ig) cycle
         do l=1,nslot
            do s=1,fks_configs
               f=representative(s,l)
               if (f==0) cycle
               term=matmul(rows,slot_p(:,s,l)*choice(ig,:))
               do j=1,nr
                  if (term(j)==0d0) cycle
                  integral=integral+abs(term(j))
                  if (integral<=u*total) cycle
                  unwgt(j,is)=sign(total,term(j))
                  deltar_scale_owner=[s,f]
                  granny=ig
                  return
               enddo
            enddo
         enddo
      enddo
      error stop 'MCSFoldCopies: failed to sample S outcome'
      end subroutine
      end module

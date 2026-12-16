! Validation only. Shared proposal for several predictions on one scalar
! MINT point. The positive envelope in the LHE is not a physical weight.
! Each accepted row has signed physical coefficients in angular.weights.
      module angular_joint
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      use mint_module, only: native_mc_capacity,imode
      use weight_lines, only: icontr,niproc,itype,H_event,unwgt,wgt,
     $      parton_iproc,deltar_keep,deltar_scale_owner
      implicit none
      private
      integer,parameter,public :: nmodel=5
      double precision,parameter :: cuts(2:nmodel)=
     $     [.025d0,.05d0,.1d0,.2d0]
      double precision,allocatable :: factor(:,:),stock(:,:)
      double precision,allocatable :: before(:,:,:),after(:,:,:)
      integer,save :: unit=0
      integer,public :: fixed_owner(2)=0
      integer,allocatable,public :: cached_rc(:)
      double precision,allocatable,public :: cached_pt(:),cached_max(:)
      public clear_tags
      public tag_mc,begin_scan,set_view,save_view,finish_scan,write_row
      contains

      subroutine clear_tags()
! Rejections before finish_scan must not leave factors for the next point.
      if (allocated(factor)) factor(1,:)=0d0
      end subroutine

      subroutine tag_mc(first,x,r,check)
      integer,intent(in) :: first
      double precision,intent(in) :: x,r,check
      double precision,allocatable :: more(:,:)
      double precision :: w(nmodel)
      integer :: k
      if (.not.allocated(factor)) then
         allocate(factor(nmodel,max(1024,icontr)))
         factor=0d0
      else if (size(factor,2).lt.icontr) then
         allocate(more(nmodel,2*icontr))
         more=0d0
         more(:,:size(factor,2))=factor
         call move_alloc(more,factor)
      endif
      w(1)=1d0
      w(2:)=1d0-r*x**2/(x**2+cuts**2)
      if (abs(w(3)-check).gt.1d-14.or.any(w.gt.1d0)
     $     .or.any(w.le.0d0).or..not.all(ieee_is_finite(w)))
     $     error stop 'angular map coefficient'
      do k=first+1,icontr
         if (itype(k).ne.12.and.itype(k).ne.13)
     $       error stop 'unexpected line'
         if (any(wgt(2:3,k).ne.0d0))
     $       error stop 'unexpected scale terms on MC line'
         factor(:,k)=w
      enddo
      end subroutine

      subroutine begin_scan()
      integer k,n,m
      fixed_owner=0
      if (native_mc_capacity.ne.1)
     $    error stop 'paired test is scalar only'
      if (allocated(stock))
     $    deallocate(stock,before,after,cached_rc,cached_pt,cached_max)
      if (icontr.eq.0) return
      m=maxval(niproc(1:icontr))
      allocate(stock(m,icontr),before(nmodel,m,icontr),
     $   after(nmodel,m,icontr),cached_rc(m),cached_pt(m),cached_max(m))
      cached_rc=-1
      do k=1,icontr
         n=niproc(k)
         stock(1:n,k)=parton_iproc(1:n,k)
         if (itype(k).eq.14)
     $      error stop 'paired test requires virtual in S'
         if (itype(k).ne.12.and.itype(k).ne.13) cycle
         if (.not.allocated(factor)) error stop 'missing angular tags'
         if (k.gt.size(factor,2)) error stop 'missing angular line'
         if (factor(1,k).ne.1d0) error stop 'untagged angular line'
      enddo
      end subroutine

      subroutine set_view(v)
      integer,intent(in) :: v
      integer k,n
      if (v.eq.1) return
      do k=1,icontr
         if (itype(k).ne.12.and.itype(k).ne.13) cycle
         n=niproc(k)
         parton_iproc(1:n,k)=stock(1:n,k)*factor(v,k)
      enddo
      end subroutine

      subroutine save_view(v)
      integer,intent(in) :: v
      integer k,n
      double precision diff,a
      if (icontr.eq.0) return
      if (v.eq.1) fixed_owner=deltar_scale_owner
      if (any(fixed_owner.ne.deltar_scale_owner))
     $   error stop 'different starting-scale owners'
      diff=0d0
      a=0d0
      do k=1,icontr
         n=niproc(k)
         before(v,1:n,k)=unwgt(1:n,k)
         after(v,1:n,k)=unwgt(1:n,k)
         if (allocated(deltar_keep)) then
            after(v,1:n,k)=unwgt(1:n,k)*deltar_keep(1:n,k)
         endif
         a=a+sum(abs(unwgt(1:n,k)))
         diff=diff+sum(after(v,1:n,k)-before(v,1:n,k))
      enddo
      if (abs(diff).gt.1d-11*max(a,1d-300))
     $     error stop 'non-unitary paired transfer'
      end subroutine

      subroutine finish_scan(absolute)
      double precision,intent(inout) :: absolute
      integer k,n
      double precision a,d
      if (icontr.eq.0) return
      if (allocated(deltar_keep)) deltar_keep=1d0
      a=0d0
      d=0d0
      do k=1,icontr
         n=niproc(k)
         parton_iproc(1:n,k)=stock(1:n,k)
         a=a+sum(abs(before(1,1:n,k)))
         unwgt(1:n,k)=maxval(abs(before(:,1:n,k)),dim=1)
         d=d+sum(unwgt(1:n,k))
      enddo
      if (.not.ieee_is_finite(d).or.abs(a-absolute).gt.
     $     1d-10*max(absolute,1d-300).or.d.lt.a)
     $    error stop 'inconsistent proposal normalization'
      absolute=d
      end subroutine

      subroutine write_row(j,i)
      integer,intent(in) :: j,i
      double precision scores(2*nmodel)
      if (imode.ne.2.or.unwgt(j,i).le.0d0)
     $    error stop 'invalid paired row'
      scores(1:nmodel)=before(:,j,i)/unwgt(j,i)
      scores(nmodel+1:)=after(:,j,i)/unwgt(j,i)
      if (maxval(abs(scores)).ne.1d0.or.
     $    any(abs(scores(nmodel+1:)).gt.abs(scores(1:nmodel))
     $       +1d-13).or.any(scores(nmodel+1:)*scores(1:nmodel)
     $       .lt.0d0).or..not.all(ieee_is_finite(scores)))
     $    error stop 'invalid bounded scores'
      if (unit.eq.0) open(newunit=unit,file='angular.weights',
     $      action='write',status='replace')
      write(unit,'(i0,1x,*(es24.16e3,1x))') merge(2,1,H_event(i)),scores
      end subroutine
      end module

      subroutine paired_map(first,x,r,check)
      use angular_joint, only: tag_mc
      implicit none
      integer first
      double precision x,r,check
      call tag_mc(first,x,r,check)
      end subroutine

      subroutine paired_output(j,i)
      use angular_joint, only: write_row
      implicit none
      integer j,i
      call write_row(j,i)
      end subroutine

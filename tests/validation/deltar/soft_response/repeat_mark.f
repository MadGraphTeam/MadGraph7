! Replay only. Keep the selected event, its shower and every hard draw
! unchanged. Average additional independent marks on the selected row.
! The five settings may have different sets of eligible partners.
      module repeat_mark
      use iso_c_binding
      use iso_fortran_env, only: int64
      use ieee_arithmetic, only: ieee_is_finite
      implicit none
      private
      public reset_marks, mark_view, record_set, repeat_for_selected
      integer, parameter :: nv=5, nb=4
      integer :: mark_view, unit=0, ns, nh
      integer(int64) :: state
      type weights
         integer :: anchor=0
         integer,allocatable :: owner(:),row(:)
         double precision,allocatable :: q(:),delta(:)
      end type
      type context
         logical :: used=.false.
         integer :: id(nb),col(2,nb)
         double precision :: p(0:3,nb),eb(2),start,original
         type(weights) :: view(nv)
      end type
      type(context),allocatable,target :: stored(:)
      interface
         integer(c_int) function trial(n,ids,col,p,beams,start,
     $        nt,seeds,pt,threshold) bind(C,name="mg7_deltar_first_v2")
            import c_int,c_double
            integer(c_int),value :: n,nt
            real(c_double),value :: start
            integer(c_int),intent(in) :: ids(*),col(2,*),seeds(*)
            real(c_double),intent(in) :: p(4,*),beams(2)
            real(c_double),intent(out) :: pt(*),threshold
         end function
      end interface
      contains

      subroutine reset_marks(n)
      integer n
      if (allocated(stored)) deallocate(stored)
      allocate(stored(n))
      end subroutine

      subroutine record_set(nleg,is,js,s,n,owner,row,h,q,d,r,
     $     id,col,p,eb,start,pt)
      integer nleg,is,js,n,owner(n),row(n),id(nb),col(2,nb)
      double precision s,h(n),q(n),d(n),r,p(0:3,nb),eb(2),start,pt
      type(context), pointer :: a
      type(weights), pointer :: b
      if (nleg.ne.nb.or.n.le.0.or.any(sign(1d0,s)*h.ge.0d0))
     $     error stop 'unexpected benchmark partners'
      a=>stored(js)
      if (a%used) then
         if (any(id.ne.a%id).or.any(col.ne.a%col).or.
     $       any(p.ne.a%p).or.any(eb.ne.a%eb).or.
     $       start.ne.a%start.or.pt.ne.a%original)
     $       error stop 'nonidentical cached trial inputs'
      else
         a%id=id
         a%col=col
         a%p=p
         a%eb=eb
         a%start=start
         a%original=pt
         a%used=.true.
      endif
      b=>a%view(mark_view)
      if (allocated(b%owner)) error stop 'duplicate mark context'
      b%anchor=is
      b%owner=owner
      b%row=row
      b%q=q
! Share of each H partner, including its sign. S gets the opposite.
      b%delta=-h*(min(abs(s),sum(abs(h)))/sum(abs(h)))*r*d
      end subroutine

      integer function other_seed()
! A dedicated Park-Miller sequence. Reject the extra range to avoid
! unequal seed probabilities. Never consume ran2 or Pythia's stream.
      do
         state=mod(state*48271_int64,2147483647_int64)
         if (state.le.1799999996_int64) exit
      enddo
      other_seed=int(mod(state-1,899999998_int64))+1
      end function

      subroutine repeat_for_selected(i,j,hard,den,scores)
      integer i,j,l,v,k,m,rc,tries,nfail,ncalls,seed(1),inp,nactive
      logical hard
      double precision den,scores(2*nv),base(nv),pt(1),cut
      double precision,allocatable :: fresh(:),diff(:,:)
      type(context), pointer :: a
      type(weights), pointer :: b
      integer slot(nv),previous
      if (unit.eq.0) then
         open(newunit=inp,file='replicas.in',status='old')
         read(inp,*) state,ns,nh
         close(inp)
         if (min(ns,nh).lt.2.or.mod(ns,2).ne.0.or.mod(nh,2).ne.0)
     $       error stop 'need paired blocks'
         open(newunit=unit,file='repeated.dat',status='replace')
      endif
      tries=merge(nh,ns,hard)
      nfail=0
      ncalls=0
      nactive=0
      allocate(fresh(tries),diff(nv,3))
      diff=0d0
      base=scores(:nv)
      previous=0
      do l=1,size(stored)
         a=>stored(l)
         if (.not.a%used) cycle
         slot=0
         do v=1,nv
            b=>a%view(v)
            if (b%anchor.eq.0) cycle
            if (.not.hard) then
               if (i.eq.b%anchor.and.l.eq.j) slot(v)=-1
            else
               do k=1,size(b%q)
                  if (i.eq.b%owner(k).and.j.eq.b%row(k)) then
                     if (slot(v).ne.0) error stop 'duplicate H'
                     slot(v)=k
                  endif
               enddo
            endif
         enddo
         if (all(slot.eq.0)) cycle
         if (previous.ne.0) error stop 'nonunique S partner'
         previous=l
         nactive=count(slot.ne.0)
         do m=1,tries
            seed(1)=other_seed()
            rc=trial(nb,a%id,a%col,a%p,a%eb,a%start,1,seed,pt,cut)
            ncalls=ncalls+1
            if (rc.eq.2) then
               nfail=nfail+1
               fresh(m)=0d0
            else if (rc.ne.0.or.pt(1).lt.0d0.or.
     $           .not.ieee_is_finite(pt(1))) then
               error stop 'additional mark failed'
            else
               fresh(m)=merge(pt(1),0d0,pt(1).gt.cut)
            endif
         enddo
         do v=1,nv
            if (slot(v).eq.0) cycle
            b=>a%view(v)
            do k=1,size(b%q)
               if (hard.and.slot(v).ne.k) cycle
               cut=b%delta(k)/den
               if (.not.hard) cut=-cut
               if (a%original.gt.b%q(k)) diff(v,1)=diff(v,1)+cut
               diff(v,2)=diff(v,2)+cut*
     $            count(fresh(:tries/2).gt.b%q(k))/(tries/2)
               diff(v,3)=diff(v,3)+cut*
     $            count(fresh(tries/2+1:).gt.b%q(k))/(tries/2)
            enddo
         enddo
      enddo
      if (any(abs(base+diff(:,1)-scores(nv+1:)).gt.2d-13))
     $     error stop 'single-trial reconstruction failed'
      do m=2,3
         if (any(abs(base+diff(:,m)).gt.abs(base)+2d-13).or.
     $       any(base*(base+diff(:,m)).lt.-2d-13))
     $       error stop 'repeated coefficient left original support'
      enddo
      write(unit,'(4(i0,1x),*(es24.16e3,1x))')
     $   merge(2,1,hard),nactive,ncalls,nfail,diff
      end subroutine
      end module

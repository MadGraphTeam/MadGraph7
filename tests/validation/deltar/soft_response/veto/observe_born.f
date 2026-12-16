! Passive probe for the scalar, positive, joint top proposal. The
! denominator is the row proposal D, not the signed weight of a view.
      subroutine observe_born(lead,row,den,raw)
      use weight_lines,only: H_event,itype,parton_iproc,nFKS,
     $    group_size,group_member
      use,intrinsic :: ieee_arithmetic,only: ieee_is_finite
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      integer lead,row
      double precision den,raw,b,total,w
      integer i,j,k
      integer,save :: unit=0
      integer iproc_save(fks_configs),eto(maxproc,fks_configs),
     $     etoi(maxproc,fks_configs),maxproc_found
      common/cproc_combination/iproc_save,eto,etoi,maxproc_found

      b=0d0
      if (.not.H_event(lead)) then
         total=0d0
         do k=1,group_size(lead)
            i=group_member(k,lead)
            if (H_event(i)) error stop 'unexpected H member'
            do j=1,iproc_save(nFKS(i))
               if (eto(j,nFKS(i)).ne.row) cycle
               w=parton_iproc(j,i)
               total=total+w
               if (itype(i).eq.2) b=b+w
            enddo
         enddo
         if (total.ne.raw) error stop 'S group mismatch in Born probe'
      endif
      if (den.le.0d0.or..not.ieee_is_finite(b/den))
     $     error stop 'invalid Born score'
      if (unit.eq.0) open(newunit=unit,file='born.dat',
     $     action='write',status='replace')
      write(unit,'(i0,1x,2(es24.16e3,1x))')
     $     merge(2,1,H_event(lead)),raw/den,b/den
      end subroutine

! Integral and raw cross-moments across whole MINT draws.
! Keep X folds and both competing lists within a single observation.
      subroutine drw_record(ab,sg)
      implicit none
      integer,parameter :: nvar=63
      double precision drw(9,7),ab,sg,vec(nvar),largest(nvar)
      double precision total(2),sums(nvar),squares(nvar,nvar)
      integer i,j,n,lun
      common/drw_obs/drw
      logical,save:: first=.true.
      save total,sums,squares,largest
      if (first) then
         first=.false.
         total=0d0
         sums=0d0
         squares=0d0
         largest=0d0
      endif
      if (abs(sum(drw(:,4:5))+sum(drw(:,7))-sg).gt.1d-8*max(1d-20,ab))
     $  error stop 'drw: sum of F W S0 does not reproduce the signed MINT integrand'
      total=total+[ab,sg]
      vec=reshape(drw,[nvar])
      largest=max(largest,abs(vec))
      sums=sums+vec
      do i=1,nvar
         if (vec(i).ne.0d0) squares(:,i)=squares(:,i)+vec(i)*vec
      enddo
      return

      entry drw_end(n,ab,sg)
      if (first) error stop 'drw: no observations'
      if (maxval(abs(total/n-[ab,sg])).gt.1d-8*max(1d-20,ab)) then
         print *, 'drw MINT disagreement',n,total/n,ab,sg
         error stop 'drw: incomplete iteration'
      endif
      open(newunit=lun,file='integrands.dat',position='append',status='unknown')
      write(lun,'(i12,2es26.16e3)') n,ab,sg
      write(lun,'(63es26.16e3)') sums,largest
      do j=1,nvar
         write(lun,'(63es26.16e3)') squares(:,j)
      enddo
      close(lun)
      first=.true.
      end

! Validation-only insertion in a private, scalar NLOPS export.
! One correction per native map. Restrict to an equal-mass 2 -> 2
! Born with a massive quark pair or two colour singlets. No decay.
      module angular_test
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      implicit none
      private
      public angular_apply, angular_owner_weight
      double precision,parameter :: cutoff=ANGULAR_CUT
      logical,parameter :: shadow=ANGULAR_SHADOW
      logical,parameter :: freeze=ANGULAR_FREEZE
      double precision,allocatable,save :: s_factor(:)
      integer,save :: unit=0
      contains

      double precision function angular_owner_weight(i)
      use weight_lines, only: wgts,itype
      integer,intent(in) :: i
      angular_owner_weight=wgts(1,i)
      if (.not.freeze.or.itype(i).ne.12.or.shadow) return
! Scale and parent probabilities refer to native S contributions.
! Retrieve the original coefficient, never divide by a signed sum.
      if (.not.allocated(s_factor)) error stop 'missing S tags'
      if (i.gt.size(s_factor)) error stop 'S tag out of range'
      if (.not.(s_factor(i).gt.0d0.and.s_factor(i).le.1d0))
     $    error stop 'invalid map factor for S line'
      angular_owner_weight=wgts(1,i)/s_factor(i)
      end function

      subroutine angular_apply(first,p,born,iem,jsis)
      use mint_module, only: imode,native_mc_capacity
      use weight_lines, only: icontr,wgt,itype
      use fks_phase_space_data, only: xbjrk_cnt
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'genps.inc'
      include 'born_nhel.inc'
      include 'run.inc'
      integer idup(nexternal-1,maxproc)
      integer mothup(2,nexternal-1,maxproc)
      integer icolup(2,nexternal-1,max_bcol)
      include 'born_leshouche.inc'
      logical is_leading_cflow(max_bcol)
      integer num_leading_cflows
      common/c_leading_cflows/is_leading_cflow,num_leading_cflows
      integer nFKSprocess
      common/c_nFKSprocess/nFKSprocess
      integer,intent(in) :: first,iem,jsis
      double precision,intent(in) :: p(0:3,nexternal),
     $     born(0:3,nexternal-1)
      double precision,external :: mc_born_flow_weight
      double precision,allocatable :: temp(:)
      double precision :: pb(0:3),yfr,yfb,dy,kg(0:3),bj(0:3)
      double precision :: v(3,4),dir(3),u(4),cas(4),ci(4),mass2(4)
      double precision :: sq,kt,om,alpha,x,rad,f,h,den,elcf,ratio
      double precision :: fl,flow_sum,w1,w2,dot,beta,z
      integer :: i,j,m,n,l,ic,mult,pdg
      logical :: singlet
      if (icontr.le.first.or.imode.eq.0) return
      if (native_mc_capacity.ne.1)
     $    error stop 'angular pilot requires scalar MINT'
      if (nexternal.ne.5.or.nincoming.ne.2)
     $     error stop 'angular pilot requires a two-body Born'
      if (iem.ne.fks_i_d(nFKSprocess).or.
     $    jsis.ne.fks_j_d(nFKSprocess)) error stop 'angular FKS'
      pdg=pdg_type_d(nFKSprocess,iem)
      f=1d0
      ratio=1d0
      sq=0d0
      kt=0d0
      elcf=0d0
      den=0d0
      flow_sum=0d0
      if (pdg.ne.21) goto 100
      pb=born(:,1)+born(:,2)
      if (abs(pb(1))+abs(pb(2)).gt.1d-8*pb(0))
     $    error stop 'angular transverse Born boost'
      sq=sqrt((pb(0)+pb(3))*(pb(0)-pb(3)))
      yfb=.5d0*log((pb(0)+pb(3))/(pb(0)-pb(3)))
      pb=p(:,1)+p(:,2)
      yfr=.5d0*log((pb(0)+pb(3))/(pb(0)-pb(3)))
! Boost from the real frame to the lab, then to the Born CM.
      dy=.5d0*log(xbk(1)/xbk(2))-yfr
     $     -.5d0*log(xbjrk_cnt(1,0)/xbjrk_cnt(2,0))
      kg=boost(p(:,iem),dy)
      kt=sqrt(kg(1)**2+kg(2)**2)
      om=sqrt(sum(kg(1:3)**2))
      if (.not.(sq.gt.0d0.and.om.gt.0d0))
     $    error stop 'angular invalid map kinematics'
      dir=kg(1:3)/om
      x=kt/sq
      do i=1,4
         bj=boost(born(:,i),-yfb)
         if (abs(2d0*bj(0)-sq).gt.1d-7*sq)
     $      error stop 'angular unequal Born energies'
         v(:,i)=bj(1:3)/bj(0)
         mass2(i)=max(0d0,1d0-dot_product(v(:,i),v(:,i)))
         if (i.le.2) mass2(i)=0d0
         u(i)=1d0-dot_product(v(:,i),dir)
         if (u(i).le.0d0) goto 100
         cas(i)=0d0
         if (abs(idup(i,1)).ge.1.and.abs(idup(i,1)).le.6)
     $      cas(i)=4d0/3d0
         if (idup(i,1).eq.21) cas(i)=3d0
         ci(i)=cas(i)
         if (idup(i,1).eq.21) ci(i)=1.5d0
      enddo
      singlet=all(cas(3:4).eq.0d0)
      if (cas(1).ne.cas(2).or.cas(1).eq.0d0)
     $   error stop 'angular requires conjugate incoming legs'
! Denominator is the strict soft limit with the common g_s^2 B / omega^2
! removed. Massive FSR uses a global recoiler of the same mass.
      den=2d0*(cas(1)/u(1)+cas(2)/u(2))
      if (.not.singlet) then
         if (abs(idup(3,1)).gt.6.or.idup(3,1).ne.-idup(4,1)
     $       .or.minval(mass2(3:4)).le.0d0)
     $       error stop 'angular requires a massive final pair'
         do i=3,4
            beta=sqrt(max(0d0,1d0-mass2(i)))
            z=1d0-mass2(i)/(2d0*u(i))
            den=den+cas(i)*beta*(1d0+z*z)/u(i)
         enddo
      endif
! Numerator uses the leading Born colour flows and their actual weights.
      do ic=1,max_bcol
         if (.not.is_leading_cflow(ic)) cycle
         fl=mc_born_flow_weight(ic)
         if (fl.le.0d0) cycle
         flow_sum=flow_sum+fl
         do i=1,3
            do j=i+1,4
               mult=0
               do m=1,2
                  do n=1,2
                     if (icolup(m,i,ic).ne.0.and.
     $                   icolup(m,i,ic).eq.icolup(n,j,ic)) mult=mult+1
                  enddo
               enddo
               if (mult.eq.0) cycle
               dot=1d0-dot_product(v(:,i),v(:,j))
               w1=2d0*dot/(u(i)*(u(i)+u(j)))-mass2(i)/u(i)**2
               w2=2d0*dot/(u(j)*(u(i)+u(j)))-mass2(j)/u(j)**2
               elcf=elcf+fl*mult*(ci(i)*w1+ci(j)*w2)
            enddo
         enddo
      enddo
      if (.not.(flow_sum.gt.0d0.and.den.gt.0d0))
     $    error stop 'angular missing Born flow'
      elcf=elcf/flow_sum
      ratio=elcf/den
      if (.not.ieee_is_finite(ratio)) error stop 'angular ratio'
      if (singlet) then
         if (abs(ratio-1d0).gt.1d-7) error stop 'angular null'
         goto 100
      endif
      if (x.le.0d0.or.x.ge.1d0.or.cutoff.le.0d0) goto 100
      alpha=.118d0/(1d0+.118d0*23d0/(6d0*acos(-1d0))
     $    *log(sq/91.1876d0))
      rad=alpha*(cas(1)+cas(2))/acos(-1d0)*log(x)**2
      h=x**2/(x**2+cutoff**2)*(1d0-exp(-rad))
      f=1d0-h*(1d0-max(0d0,min(1d0,ratio)))
 100  continue
      if (.not.(f.gt.0d0.and.f.le.1d0))
     $     error stop 'invalid angular factor'
      if (shadow) then
         if (unit.eq.0) open(newunit=unit,file='angular.dat',
     $        status='replace',action='write')
         write(unit,'(3(i0,1x),*(es24.16e3,1x))')
     $        nFKSprocess,jsis,pdg,sq,kt,ratio,f,elcf,den
         return
      endif
      if (freeze) then
         if (.not.allocated(s_factor)) then
            allocate(s_factor(max(1024,icontr)))
            s_factor=0d0
         else if (size(s_factor).lt.icontr) then
            allocate(temp(2*icontr))
            temp=0d0
            temp(:size(s_factor))=s_factor
            call move_alloc(temp,s_factor)
         endif
      endif
      do l=first+1,icontr
         if (itype(l).ne.12.and.itype(l).ne.13)
     $      error stop 'angular non-MC line'
         if (any(wgt(2:3,l).ne.0d0))
     $      error stop 'angular scale log on MC line'
         if (freeze) s_factor(l)=f
         wgt(1,l)=wgt(1,l)*f
      enddo
      end subroutine

      function boost(a,dy) result(b)
      double precision,intent(in) :: a(0:3),dy
      double precision :: b(0:3)
      b(1:2)=a(1:2)
      b(0)=cosh(dy)*a(0)+sinh(dy)*a(3)
      b(3)=sinh(dy)*a(0)+cosh(dy)*a(3)
      end function
      end module

c The EW Sudakov corrections of an --me_exporter=mg7 output, in place of the
c generated ewsudakov_wrapper.f of the Fortran one
c (dev/notes/nlo_madmatrix_ewsudakov_phase3f.md).
c
c The correction of a Born is a sum over its helicity rows h, and over the
c interferences t of their base amplitudes with the partner amplitudes,
c     Re sum_h ( c_h |M_h|^2 + sum_t c_ht M'_t M_h^* )
c The MadMatrix library of the Born gives |M_h|^2 and M'_t M_h^*. The
c coefficients are those of the functions get_lsc_*, get_ssc_* and get_xxc_*
c of ewsudakov_functions.f. They depend on the point only through the
c logarithms of its invariants, linearly: with
c     L = bigL(s), l = smallL(s), and for a pair of legs (i,j) but (1,2)
c     F = 2 smallL(s) (log|r_ij/s|+imlog) + bigL(r_ij,s)
c         + 2 smallL(r_ij,s) imlog,      G = 2 smallL(r_ij,s) log(MW^2/MZ^2)
c (r_12 = s: its F is proportional to l, its G is zero) they are sums of
c constants times L, l, F and G. The constants are found once, by calling these
c functions at chosen invariants, and compared with them at the first point:
c the functions stay the only place where the coefficients are written. The
c library then sums its amplitudes with the constants of each logarithm
c (mmb_sudakov_configure), for sud_mod=0 and 1 at once, and a point costs two
c short scalar products more.
c
c In the same way get_par_ren_gmu and get_par_ren_alphamz give the shifts of
c the parameters, a constant direction times smallL(s), and the library the
c derivative of the squared base amplitudes along it.
c
c Every helicity row is evaluated at every point (the Fortran wrapper picks one
c at random, sud_mc_hel). sud_mod=2, which only the comparison with the
c virtual uses (check_sudakov), has other logarithms: it needs the Fortran
c output.

      module ewsudakov_madmatrix_terms
      implicit none
c The logarithms of a point, for n legs: L, l, and Re F, Im F, G of each of
c the pairs i<j (of which the first one, (1,2), stays 0)
      integer, save :: nbasis=0
c The real terms of the coefficients: term_block and term_sum as in
c mmb_sudakov_configure, the sum of component c (1 LSC, 2 SSC, 3 XXC) and
c logarithm b for sud_mod m being number b + nbasis*(c-1 + 3*m)
      integer, save :: nterms=0
      integer, allocatable, save :: term_block(:),term_sum(:)
      double precision, allocatable, save :: coefficient(:)
      contains
      subroutine add_term(block,isum,value)
      integer block,isum
      double precision value
      integer, allocatable :: grown(:)
      double precision, allocatable :: grown_value(:)
      if (value.eq.0d0) return
      if (.not.allocated(term_block)) allocate(term_block(1024),
     $     term_sum(1024),coefficient(1024))
      if (nterms.eq.size(term_block)) then
         allocate(grown(2*nterms))
         grown(:nterms)=term_block
         call move_alloc(grown,term_block)
         allocate(grown(2*nterms))
         grown(:nterms)=term_sum
         call move_alloc(grown,term_sum)
         allocate(grown_value(2*nterms))
         grown_value(:nterms)=coefficient
         call move_alloc(grown_value,coefficient)
      endif
      nterms=nterms+1
      term_block(nterms)=block
      term_sum(nterms)=isum
      coefficient(nterms)=value
      end subroutine
      end module


      subroutine ewsudakov_madmatrix(p,provider,iflist,nbases,
     $     base_ids,base_legs,npartners,partners,gmu_scheme)
c Fills the commons of sudakov_wrapper for the common sud_mod. The arguments
c but p describe the Sudakov amplitudes (ewsudakov_wrapper.f): provider is the
c Born provider that has them (BornSupport); iflist is -1 for an initial leg
c and 1 for a final one; of a base amplitude, the PDG codes
c of its legs, and 1 for a leg that is a Goldstone boson in it; of a partner,
c its type (as UMAMI_META_EW_SUDAKOV_INTERFERENCES numbers them), its base,
c and leg, old and new PDG code of the one or two legs that change.
      use mc_born_types, only: BornRequest,BornResult,born_recording
      use ewsudakov_madmatrix_terms, only: nbasis
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      include 'ewsudakov_haslo.inc'
      integer provider,nbases,npartners
      double precision p(0:3,nexternal-1)
      integer iflist(nexternal-1),base_ids(nexternal-1,nbases)
      integer base_legs(nexternal-1,nbases),partners(8,npartners)
      logical gmu_scheme
      double complex amp_split_ewsud_lsc(amp_split_size)
      common /to_amp_ewsud_lsc/amp_split_ewsud_lsc
      double complex amp_split_ewsud_ssc(amp_split_size)
      common /to_amp_ewsud_ssc/amp_split_ewsud_ssc
      double complex amp_split_ewsud_xxc(amp_split_size)
      common /to_amp_ewsud_xxc/amp_split_ewsud_xxc
      double complex amp_split_ewsud_par(amp_split_size)
      common /to_amp_ewsud_par/amp_split_ewsud_par
      double complex amp_split_ewsud_qcd(amp_split_size)
      common /to_amp_ewsud_qcd/amp_split_ewsud_qcd
      double complex amp_split_ewsud_parqcd(amp_split_size)
      common /to_amp_ewsud_parqcd/amp_split_ewsud_parqcd
      integer sud_mod
      common /to_sud_mod/sud_mod
      double precision invariants(nexternal-1,nexternal-1)
      double precision basis(2+3*(nexternal-1)*(nexternal-2)/2)
      type(BornRequest),save :: request
      type(BornResult),save :: result
      logical ready
      save ready
      data ready/.false./
      integer first,unpolarised(nexternal-1)
      double complex smallL,get_qcd_lo2
      external smallL,get_qcd_lo2

      amp_split_ewsud_lsc(:)=(0d0,0d0)
      amp_split_ewsud_ssc(:)=(0d0,0d0)
      amp_split_ewsud_xxc(:)=(0d0,0d0)
      amp_split_ewsud_par(:)=(0d0,0d0)
      amp_split_ewsud_qcd(:)=(0d0,0d0)
      amp_split_ewsud_parqcd(:)=(0d0,0d0)
      if (sud_mod.ne.0.and.sud_mod.ne.1) then
         write (*,*) 'ERROR: the EW Sudakov of an output with '/
     $        /'--me_exporter=mg7 has no sud_mod=',sud_mod,
     $        ': use "output mcatnlo_fortran"'
         stop 1
      endif
      call sdk_get_invariants(p,iflist,invariants)
      if (.not.ready) then
         call ewsudakov_configure(invariants,provider,iflist,nbases,
     $        base_ids,base_legs,npartners,partners,gmu_scheme)
         request%sudakov=.true.
         ready=.true.
      endif
      call mc_born_local(p,request,result)
c In the prefetch pass of a fixed-order cohort the point is only recorded
      if (born_recording) return
      call ewsudakov_logarithms(invariants,basis)
      if (has_lo1) then
         first=3*nbasis*sud_mod
         amp_split_ewsud_lsc(lo1_pos)=
     $        dot_product(result%sudakov(first+1:first+nbasis),basis)
         first=first+nbasis
         amp_split_ewsud_ssc(lo1_pos)=
     $        dot_product(result%sudakov(first+1:first+nbasis),basis)
         first=first+nbasis
         amp_split_ewsud_xxc(lo1_pos)=
     $        dot_product(result%sudakov(first+1:first+nbasis),basis)
         amp_split_ewsud_par(lo1_pos)=
     $        result%sudakov_derivative*smallL(invariants(1,2))
      endif
      if (has_lo2) then
c the QCD logarithms: the same for every row and every base amplitude, which
c have the same coloured legs
         unpolarised(:)=0
         amp_split_ewsud_qcd(lo2_pos)=result%sudakov_lo2*
     $        get_qcd_lo2(base_ids(1,1),unpolarised,iflist,invariants,
     $        lo2_pos)
      endif
      end


      subroutine ewsudakov_logarithms(invariants,basis)
c The logarithms of the module ewsudakov_madmatrix_terms.
      implicit none
      include 'nexternal.inc'
      include 'coupl.inc'
      double precision invariants(nexternal-1,nexternal-1),basis(*)
      double precision s,r,imlog
      double complex bigL,smallL,bigL_a_over_b_sing
      double complex smallL_a_over_b_sing,get_imlog
      external bigL,smallL,bigL_a_over_b_sing,smallL_a_over_b_sing
      external get_imlog
      integer i,j,k
      s=invariants(1,2)
      basis(1)=dble(bigL(s))
      basis(2)=dble(smallL(s))
      k=2
      do i=1,nexternal-2
         do j=i+1,nexternal-1
            basis(k+1:k+3)=0d0
            if (j.gt.2) then
               r=invariants(i,j)
               imlog=dimag(get_imlog(r))
               basis(k+1)=2d0*basis(2)*dlog(dabs(r)/s)
     $              +dble(bigL_a_over_b_sing(dabs(r),s))
               basis(k+2)=2d0*imlog*
     $              (basis(2)+dble(smallL_a_over_b_sing(dabs(r),s)))
               basis(k+3)=2d0*dble(smallL_a_over_b_sing(dabs(r),s))
     $              *dlog(mdl_mw**2/mdl_mz**2)
            endif
            k=k+3
         enddo
      enddo
      end


      subroutine ewsudakov_configure(invariants,provider,iflist,
     $     nbases,base_ids,base_legs,npartners,partners,gmu_scheme)
c Once, at the first point (its invariants): the terms of the coefficients and
c the direction of the derivative, for the library of the Born.
      use mc_born_types, only: BornModelState
      use mc_born_support, only: born_sudakov_tables,
     $     born_sudakov_configure
      use ewsudakov_madmatrix_terms
      implicit none
      include 'nexternal.inc'
      include 'coupl.inc'
      integer provider,nbases,npartners
      double precision invariants(nexternal-1,nexternal-1)
      integer iflist(nexternal-1),base_ids(nexternal-1,nbases)
      integer base_legs(nexternal-1,nbases),partners(8,npartners)
      logical gmu_scheme
      integer sud_mod
      common /to_sud_mod/sud_mod
      type(BornModelState) :: state
      integer, allocatable :: helicities(:,:),interferences(:,:)
      double precision direction(6)
      integer caller_mod,h,b,base,t,nh
      integer diagonal(8)
      nbasis=2+3*(nexternal-1)*(nexternal-2)/2
      diagonal(:)=0
      call mc_capture_model_state(state)
      call born_sudakov_tables(provider,state%configuration_epoch,
     $     dble(gal(1)),helicities,interferences)
      nh=size(helicities,2)
      if (size(interferences,2).ne.npartners) goto 999
      do t=1,npartners
         if (interferences(1,t).ne.partners(1,t).or.
     $        interferences(2,t).ne.partners(2,t)-1.or.
     $        interferences(3,t).ne.partners(3,t).or.
     $        interferences(5,t).ne.partners(6,t)) goto 999
      enddo
      caller_mod=sud_mod
      do sud_mod=0,1
         do h=1,nh
c the base amplitude of a row: the first one with Goldstone bosons whose legs
c all have helicity 0 in it, or the Born
            base=1
            do b=nbases,2,-1
               if (all(base_legs(:,b).eq.0.or.helicities(:,h).eq.0))
     $              base=b
            enddo
            call ewsudakov_term(invariants,iflist,base_ids(1,base),
     $           helicities(1,h),diagonal,h,0)
            do t=1,npartners
               if (partners(2,t).eq.base) call ewsudakov_term(
     $              invariants,iflist,base_ids(1,base),helicities(1,h),
     $              partners(1,t),h+nh*t,h+nh*(t+npartners))
            enddo
         enddo
      enddo
      sud_mod=caller_mod
      call ewsudakov_direction(gmu_scheme,direction)
      call born_sudakov_configure(provider,direction,6*nbasis,
     $     term_block(:nterms),term_sum(:nterms),coefficient(:nterms))
      write (*,*) 'EW Sudakov: MadMatrix amplitudes,',
     $     nh,' helicity rows,',npartners,' interferences,',nterms,
     $     ' terms of the coefficients'
      return
 999  write (*,*) 'ERROR: the EW Sudakov interferences of the '/
     $     /'MadMatrix library are not those of this directory'
      stop 1
      end


      subroutine ewsudakov_term(invariants,iflist,ids,hels,partner,
     $     real_block,imaginary_block)
c Adds the terms of the coefficients, for the common sud_mod, of the squared
c base amplitude ids in the row hels (partner(1)=0; its block is real_block)
c or of its interference with a partner amplitude. A coefficient is
c     c_L L + c_l l + sum_pairs ( c_F F + c_G G )
c with the complex constants found from its values at chosen invariants: all
c r_ij=-s, where every F and G vanishes, at two values of s, then for each pair
c two values of its r_ij<0.
      use ewsudakov_madmatrix_terms
      implicit none
      include 'nexternal.inc'
      include 'coupl.inc'
      double precision invariants(nexternal-1,nexternal-1)
      integer iflist(nexternal-1),ids(nexternal-1),hels(nexternal-1)
      integer partner(8),real_block,imaginary_block
      integer sud_mod
      common /to_sud_mod/sud_mod
      double precision probe(nexternal-1,nexternal-1),s
      double precision b0(nbasis),b1(nbasis),b2(nbasis),det,scale
      double complex c(nbasis),v0,v1,v2,x
      integer component,i,j,k,isum
      logical ewsudakov_has_component
      external ewsudakov_has_component
      do component=1,3
         if (.not.ewsudakov_has_component(partner(1),component)) cycle
         c(:)=(0d0,0d0)
c L and l
         call set_probe(mdl_mw**2*exp(2d0),0,0,0d0)
         call value_at(v1,b1)
         call set_probe(mdl_mw**2*exp(1d0),0,0,0d0)
         call value_at(v0,b0)
         det=b0(1)*b1(2)-b1(1)*b0(2)
         c(1)=(v0*b1(2)-v1*b0(2))/det
         c(2)=(b0(1)*v1-b1(1)*v0)/det
c F and G of each pair but (1,2): c(k+1) multiplies F, c(k+3) G
         k=2
         do i=1,nexternal-2
            do j=i+1,nexternal-1
               if (j.gt.2) then
                  call set_probe(mdl_mw**2*exp(1d0),i,j,-exp(1d0))
                  call value_at(v1,b1)
                  call set_probe(mdl_mw**2*exp(1d0),i,j,-exp(2d0))
                  call value_at(v2,b2)
                  det=b1(k+1)*b2(k+3)-b2(k+1)*b1(k+3)
                  c(k+1)=((v1-v0)*b2(k+3)-(v2-v0)*b1(k+3))/det
                  c(k+3)=(b1(k+1)*(v2-v0)-b2(k+1)*(v1-v0))/det
               endif
               k=k+3
            enddo
         enddo
c the rounding of a constant that is zero
         scale=maxval(abs(c))
         where (abs(dble(c)).lt.1d-13*scale) c=dcmplx(0d0,dimag(c))
         where (abs(dimag(c)).lt.1d-13*scale) c=dcmplx(dble(c),0d0)
c the functions at this point
         call ewsudakov_coefficient(component,partner,ids,hels,iflist,
     $        invariants,v0)
         call ewsudakov_logarithms(invariants,b0)
         x=c(1)*b0(1)+c(2)*b0(2)
         scale=abs(c(1)*b0(1))+abs(c(2)*b0(2))
         do k=2,nbasis-3,3
            x=x+c(k+1)*dcmplx(b0(k+1),b0(k+2))+c(k+3)*b0(k+3)
            scale=scale+abs(c(k+1)*dcmplx(b0(k+1),b0(k+2)))
     $           +abs(c(k+3)*b0(k+3))
         enddo
         if (.not.abs(x-v0).le.1d-10*scale) then
            write (*,*) 'ERROR: a coefficient of the EW Sudakov is not'/
     $           /' the sum of logarithms of ewsudakov_madmatrix.f:',
     $           component,partner,hels,v0,x
            stop 1
         endif
c Re( (X+iY) (c_r+ic_i) (F_r+iF_i) ), with X the real and Y the imaginary block
         isum=nbasis*(component-1+3*sud_mod)
         call add_real(isum+1,c(1))
         call add_real(isum+2,c(2))
         do k=2,nbasis-3,3
            call add_real(isum+k+1,c(k+1))
            call add_real(isum+k+2,c(k+1)*(0d0,1d0))
            call add_real(isum+k+3,c(k+3))
         enddo
      enddo
      contains

      subroutine set_probe(s,i,j,ratio)
      double precision s,ratio
      integer i,j
      probe(:,:)=-s
      probe(1,2)=s
      probe(2,1)=s
      if (i.gt.0) then
         probe(i,j)=ratio*s
         probe(j,i)=ratio*s
      endif
      end subroutine

      subroutine value_at(value,basis)
      double complex value
      double precision basis(nbasis)
      call ewsudakov_coefficient(component,partner,ids,hels,iflist,
     $     probe,value)
      call ewsudakov_logarithms(probe,basis)
      end subroutine

      subroutine add_real(isum,value)
      integer isum
      double complex value
      call add_term(real_block,isum,dble(value))
      if (imaginary_block.gt.0)
     $     call add_term(imaginary_block,isum,-dimag(value))
      end subroutine
      end


      logical function ewsudakov_has_component(type,component)
c The components (1 LSC, 2 SSC, 3 XXC) of a term: all of them for a squared
c base amplitude (type 0), those of sudakov_term_expressions
c (madgraph/iolibs/export_ewsud_density.py) for an interference.
      implicit none
      integer type,component
      if (type.eq.0) then
         ewsudakov_has_component=.true.
      elseif (type.eq.1) then
         ewsudakov_has_component=component.ne.2
      else
         ewsudakov_has_component=component.eq.2
      endif
      end


      subroutine ewsudakov_coefficient(component,partner,ids,hels,
     $     iflist,invariants,value)
c The function of ewsudakov_functions.f that gives a component of a term.
      implicit none
      include 'nexternal.inc'
      integer component,partner(8)
      integer ids(nexternal-1),hels(nexternal-1),iflist(nexternal-1)
      double precision invariants(nexternal-1,nexternal-1)
      double complex value
      double complex get_lsc_diag,get_ssc_n_diag,get_xxc_diag
      double complex get_lsc_nondiag,get_xxc_nondiag,get_ssc_c
      double complex get_ssc_n_nondiag_1,get_ssc_n_nondiag_2
      external get_lsc_diag,get_ssc_n_diag,get_xxc_diag
      external get_lsc_nondiag,get_xxc_nondiag,get_ssc_c
      external get_ssc_n_nondiag_1,get_ssc_n_nondiag_2
      integer type,leg1,old1,new1,leg2,old2,new2
      type=partner(1)
      leg1=partner(3)
      old1=partner(4)
      new1=partner(5)
      leg2=partner(6)
      old2=partner(7)
      new2=partner(8)
      value=(0d0,0d0)
      if (type.eq.0.and.component.eq.1) then
         value=get_lsc_diag(ids,hels,iflist,invariants)
      elseif (type.eq.0.and.component.eq.2) then
         value=get_ssc_n_diag(ids,hels,iflist,invariants)
      elseif (type.eq.0) then
         value=get_xxc_diag(ids,hels,iflist,invariants)
      elseif (type.eq.1.and.component.eq.1) then
         value=get_lsc_nondiag(ids,hels,iflist,invariants,leg1,old1,
     $        new1)
      elseif (type.eq.1) then
         value=get_xxc_nondiag(ids,hels,iflist,invariants,leg1,old1,
     $        new1)
      elseif (type.eq.2) then
         value=get_ssc_n_nondiag_1(ids,hels,iflist,invariants,leg1,
     $        old1,new1)
      elseif (type.eq.3) then
         value=get_ssc_n_nondiag_2(ids,hels,iflist,invariants,leg1,
     $        old1,new1,leg2,old2,new2)
      else
         value=get_ssc_c(leg1,leg2,ids,new1,new2,hels,iflist,
     $        invariants)
      endif
      end


      subroutine ewsudakov_direction(gmu_scheme,direction)
c The shifts of the parameters that get_par_ren_gmu (or _alphamz) puts in the
c renormalisation, over smallL(s): of G_F (or 1/alpha), MZ, MW, MT with its
c Yukawa coupling, MH and the tadpole.
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      include 'coupl.inc'
      include '../../Source/MODEL/input.inc'
      include 'ewsudakov_haslo.inc'
      logical gmu_scheme
      double precision direction(6)
      double complex amp_split_ewsud_der(amp_split_size,6)
      common /to_amp_split_ewsud_der/amp_split_ewsud_der
      double complex amp_split_ewsud_der2(amp_split_size,6)
      common /to_amp_split_ewsud_der2/amp_split_ewsud_der2
      double complex amp_split_ewsud(amp_split_size)
      common /to_amp_split_ewsud/amp_split_ewsud
      double precision probe(nexternal-1,nexternal-1)
      double complex smallL
      external smallL
      integer k
      if (mdl_mt.ne.mdl_ymt) then
         write (*,*) 'ERROR mdl_mt and mdl_ymt should be equal!',
     $        mdl_mt,mdl_ymt
         stop 1
      endif
      if (mdl_ntadpole.ne.1d0) then
         write (*,*) 'Set in the paramcard ntadpole to EXACTLY 1 and '/
     $        /'not',mdl_ntadpole
         stop 2
      endif
      direction(:)=0d0
      if (.not.has_lo1) return
      probe(:,:)=mdl_mw**2*exp(1d0)
      do k=1,6
         amp_split_ewsud_der(:,:)=(0d0,0d0)
         amp_split_ewsud_der2(:,:)=(0d0,0d0)
         amp_split_ewsud_der(lo1_pos,k)=(1d0,0d0)
         if (gmu_scheme) then
            call get_par_ren_gmu(probe)
         else
            call get_par_ren_alphamz(probe)
         endif
         direction(k)=dble(amp_split_ewsud(lo1_pos)
     $        /smallL(probe(1,2)))
      enddo
      end

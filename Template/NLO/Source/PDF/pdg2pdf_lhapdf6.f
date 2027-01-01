      double precision function pdg2pdf_timed(ih,ipdg,ibeam,x,xmu)
c        function
         double precision pdg2pdf
         external pdg2pdf

c        argument

         integer ih, ipdg, ibeam
         DOUBLE  PRECISION x,xmu

c timing statistics
         include "timing_variables.inc"
         if(timing_sampled)call timing_enter(timing_pdf)
         pdg2pdf_timed = pdg2pdf(ih,ipdg,ibeam,x,xmu)
         if(timing_sampled)call timing_leave(timing_pdf)
         return

      end

      double precision function pdg2pdf(ih,ipdg,ibeam,x,xmu)
c***************************************************************************
c     Based on pdf.f, wrapper for calling the pdf of MCFM
c     ih is now signed <0 for antiparticles
c     if ih<0 does not have a dedicated pdf, then the one for ih>0 will be called
c     and the sign of ipdg flipped accordingly.
c
c     ibeam is the beam identity 1/2
c      if set to -1/-2 it meand that ipdg should not be flipped even if ih<0
c      useful for re-weighting
c***************************************************************************
      implicit none
c
c     Arguments
c
      DOUBLE  PRECISION x,xmu
      INTEGER IH,ipdg, ibeam
C
C     Include
C
      include 'pdf.inc'
C      
      integer ipart,iset,imem,i,k
c Values are kept per parton: one phase-space point asks for all flavours
c of both beams, at the few scales of its events and counterevents. The
c last nkeep points of each parton are searched, latest one first: enough
c for both beams with three muF and three dynamical scales (reweighting).
      integer nkeep
      parameter (nkeep=20)
      integer ihlast(nkeep,-7:7),imemlast(nkeep,-7:7)
     $     ,isetlast(nkeep,-7:7),last(-7:7)
      double precision xlast(nkeep,-7:7),xmulast(nkeep,-7:7)
     $     ,pdflast(nkeep,-7:7)
      save ihlast,imemlast,isetlast,last,xlast,xmulast,pdflast
c x is positive: no entry matches before it is filled
      data xlast/300*-99d9/
      data last/15*nkeep/

      if (ih.eq.0) then
c     Lepton collisions (no PDF). 
         pdg2pdf=1d0
         return
      endif

c     Make sure we have a reasonable Bjorken x. Note that even though
c     x=0 is not reasonable, we prefer to simply return pdg2pdf=0
c     instead of stopping the code, as this might accidentally happen.
      if (x.eq.0d0) then
         pdg2pdf=0d0
         return
      elseif (x.lt.0d0 .or. x.gt.1d0) then
         write (*,*) 'PDF not supported for Bjorken x ', x
         stop 1
      endif
      if (ibeam.gt.0)then
         ipart=sign(1,ih)*ipdg
      else
         ipart=ipdg
      endif
      
      if(iabs(ipart).eq.21) then
         ipart=0
      else if(iabs(ipart).eq.22) then
         ipart=7
      else if(iabs(ipart).eq.7) then
         ipart=7
      else if(iabs(ipart).gt.7)then
c     This will be called for any PDG code, but we only support up to 7
C         write(*,*) 'PDF not supported for pdg ',ipdg
C         write(*,*) 'For lepton colliders, please set the lpp* '//
C     $    'variables to 0 in the run_card'  
C         open(unit=26,file='../../../error',status='unknown')
C         write(26,*) 'Error: PDF not supported for pdg ',ipdg
C         stop 1
         pdg2pdf=0d0
         return
      endif

c     Determine the iset used in lhapdf
      call getnset(iset)
c     Determine the member of the set (function of lhapdf)
      call getnmem(iset,imem)

      k=last(ipart)
      do i=1,nkeep
         if (x.eq.xlast(k,ipart)) then
            if (xmu.eq.xmulast(k,ipart) .and. ih.eq.ihlast(k,ipart)
     $           .and. imem.eq.imemlast(k,ipart)
     $           .and. iset.eq.isetlast(k,ipart)) then
               pdg2pdf=pdflast(k,ipart)
               return
            endif
         endif
         k=k-1
         if (k.eq.0) k=nkeep
      enddo

c Calculate a new value and replace the one computed longest ago
      k=mod(last(ipart),nkeep)+1
      last(ipart)=k
      call evolvepartm(iset,ipart,x,xmu,pdg2pdf)
      pdg2pdf=pdg2pdf/x
      pdflast(k,ipart)=pdg2pdf
      xlast(k,ipart)=x
      xmulast(k,ipart)=xmu
      ihlast(k,ipart)=ih
      imemlast(k,ipart)=imem
      isetlast(k,ipart)=iset
      return
      end

      double precision function get_ee_expo()
      ! return the exponent used in the
      ! importance-sampling transformation to sample
      ! the Bjorken x's
      implicit none
      stop 21
      return
      end

      double precision function compute_eepdf(x,omx_ee, xmu, n_ee, id, idbeam)
      implicit none
      double precision x, xmu, omx_ee(*)
      integer n_ee, id, idbeam
      stop 21
      return
      end

      double precision function ee_comp_prod(comp1, comp2)
      ! compute the scalar product for the two array
      ! of eepdf components
      implicit none
      double precision comp1(*), comp2(*)
      stop 21
      return
      end
      
      

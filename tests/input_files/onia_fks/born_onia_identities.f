      program born_onia_identities
c**************************************************************************
c     Born-level data of the P-wave soft current (born_onia.f) at random
c     Born points (rambo, as in check_poles), for the identities checked by
c     test_onia_fo_soft_current_identities (test_cmd_amcatnlo.py):
c       POINT  ipoint
c       MOM    k  E px py pz        (Born legs, physical numbering)
c       BORN   born                 (sborn_frame, the FKS Born)
c       INFO   ionium spin jtot naux mq mqb
c       AUX    a label ceff baux
c       VEC    k  v0 v1 v2 v3
c       VECI   k  v0 v1 v2 v3       (imaginary parts, born_onia_soft_imag)
c       TEN    mu  t(mu,0..3)       (real part)
c       TC     tc                   (onia_coulomb_pole)
c       BSV    mu1 mu2 w1 w2 g      (bsv_onia at mu_N = mu1, mu2: the
c                                    soft gluon at the Born point)
c     The first P-wave quarkonium of born_onia.inc. Linked like
c     test_soft_col_limits, from a P* directory of a compiled aMC@NLO output
c     (born_onia_identities.mk). Input: the number of points and sqrt(shat)
c     (0: four times the sum of the final-state masses).
c**************************************************************************
      use fks_phase_space_data, only: p_born, shat
      use mint_module
      use FKSParams
      implicit none
      include 'genps.inc'
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'run.inc'
      include 'coupl.inc'
      include 'q_es.inc'
      include 'born_onia.inc'
      integer i, j, k, ipoint, npts, mu
      double precision prambo(0:3,100)
      double precision pmass(nexternal), pmass_rambo(100)
      double precision energy, totmass, born
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
      integer i_fks,j_fks
      common/fks_indices/i_fks,j_fks
      logical is_aorg(nexternal)
      common /c_is_aorg/is_aorg
      double precision vec(0:3,nexternal-1,npq),baux(nauxmax,npq)
      double precision dd(0:3,0:3,npairx)
      double complex ten(0:3,0:3,npq),vpar(0:3,0:3,npairx)
      integer ionium(npq),naux(npq),spin(npq),jtot(npq)
      integer ipair(2,npairx)
      character*2 label(nauxmax,npq)
      double precision ceff(nauxmax,npq),mq(npq),mqb(npq)
      double precision veci(0:3,nexternal-1,npq),tc(npq)
      double precision p(0:3,nexternal),mu1,mu2,bsv1,bsv2
      character*4 abrv
      common /to_abrv/ abrv

      call setrun
      call setpara('param_card.dat')
      call setcuts
      include 'pmass.inc'
      call FKSParamReader('FKS_params.dat',.TRUE.,.FALSE.)
      iconfig=1
      ichan=1
      iconfigs(1)=iconfig
      totmass = 0d0
      do i=nincoming+1,nexternal-1
         totmass = totmass + pmass(i)
      enddo
      read(*,*) npts, energy
      if (energy.le.0d0) energy = 4d0*totmass
      mu_r = energy/2d0
      qes2 = mu_r**2
      do i = nincoming+1, nexternal-1
         pmass_rambo(i-nincoming) = pmass(i)
      enddo
      do nFKSprocess=1,fks_integrated
         call fks_inc_chooser()
         if (is_aorg(i_fks)) exit
      enddo
      if (nFKSprocess.gt.fks_integrated) stop 'no Born-like FKS config'
      call fks_inc_chooser()
      call leshouche_inc_chooser()
      call setfksfactor(.false.)

      do ipoint=1,npts
         call rambo(0, nexternal-nincoming-1, energy, pmass_rambo, prambo)
         p_born(0:3,1)=(/energy/2d0,0d0,0d0,energy/2d0/)
         p_born(0:3,2)=(/energy/2d0,0d0,0d0,-energy/2d0/)
         do j=0,3
            do k=nincoming+1,nexternal-1
               p_born(j,k)=prambo(j,k-nincoming)
            enddo
         enddo
         call update_as_param()
         call sborn_frame(p_born, born)
         call born_onia_soft(p_born,vec,ten,baux,dd,vpar)
         call born_onia_info(ionium,naux,spin,jtot,label,ceff,mq,mqb,
     &        ipair)
         call born_onia_soft_imag(p_born,veci)
         call onia_coulomb_pole(tc)
         write(*,'(a,i6)') ' POINT ',ipoint
         do k=1,nexternal-1
            write(*,'(a,i3,4(1x,es24.16))') ' MOM ',k,p_born(0:3,k)
         enddo
         write(*,'(a,1x,es24.16)') ' BORN ',born
         write(*,'(a,4i4,2(1x,es24.16))') ' INFO ',ionium(1),spin(1),
     &        jtot(1),naux(1),mq(1),mqb(1)
         do i=1,naux(1)
            write(*,'(a,i3,1x,a2,2(1x,es24.16))') ' AUX ',i,label(i,1),
     &           ceff(i,1),baux(i,1)
         enddo
         do k=1,nexternal-1
            write(*,'(a,i3,4(1x,es24.16))') ' VEC ',k,vec(0:3,k,1)
         enddo
         do k=1,nexternal-1
            write(*,'(a,i3,4(1x,es24.16))') ' VECI ',k,veci(0:3,k,1)
         enddo
         do mu=0,3
            write(*,'(a,i3,4(1x,es24.16))') ' TEN ',mu,
     &           (dble(ten(mu,i,1)),i=0,3)
         enddo
         write(*,'(a,1x,es24.16)') ' TC ',tc(1)
c        bsv_onia at two NRQCD scales: its mu_N dependence is that of
c        the LDME counterterms and of the counterterm of the i pi term
         abrv='full'
         shat=energy**2
         do k=1,nexternal
            if (k.lt.i_fks) p(0:3,k)=p_born(0:3,k)
            if (k.eq.i_fks) p(0:3,k)=0d0
            if (k.gt.i_fks) p(0:3,k)=p_born(0:3,k-1)
         enddo
         mu1=mq(1)+mqb(1)
         mu2=mu1/4d0
         mu_nrqcd_ref_fixed=mu1
         call bsv_onia(p,0.5d0,bsv1)
         mu_nrqcd_ref_fixed=mu2
         call bsv_onia(p,0.5d0,bsv2)
         mu_nrqcd_ref_fixed=-1d0
         write(*,'(a,5(1x,es24.16))') ' BSV ',mu1,mu2,bsv1,bsv2,g
      enddo
      end

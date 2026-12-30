      program check_fxfx_top_cuts
      use fks_phase_space_data
      use mc_native_context
      implicit none
      include 'run.inc'
      include 'cuts.inc'
      include 'nexternal.inc'
      include 'genps.inc'
      integer idup(nexternal,1),mothup(2,nexternal,1),icolup(2,nexternal,1),niprocs
      common /c_leshouche_inc/ idup,mothup,icolup,niprocs
      integer itree(2,-max_branch:-1),iconf,nfksprocess,granny_i,granny_j
      common /to_itree/ itree,iconf
      common /c_nfksprocess/ nfksprocess
      common /fks_indices/ granny_i,granny_j
      integer need_s(nexternal),need_h(nexternal),need(nexternal)
      common /c_need_matching/ need_s,need_h,need
      integer nren,nqcd,outer,i,k,status(nexternal)
      double precision fac(2),ren(0:nexternal),p(0:4,nexternal),pqcd(0:3,nexternal)
      common /c_FxFx_scales/ fac,ren,nren
      common /dr3_fx_outer/ outer
      double precision distance,s_mass(-nexternal:nexternal),bound
      common /test_distance/ distance
      common /to_phase_space_s_channel/ s_mass
      logical is_jet(nexternal),isolated(nexternal),passcuts_fxfx,passed
      double precision,parameter :: thresholds(4)=[4.99d0,5d0,7.5d0,10d0]
      integer,parameter :: expected(4)=[0,2,2,1]
      idup(:,1)=21
      idup(3:4,1)=[6,-6]
      niprocs=1
      ebeam=6500d0
      maxjetflavor=5
      pdg_cut=0
      gamma_is_j=.false.
      ickkw=3
      ptgmin=0d0
      ptl=0d0
      mll=0d0
      mll_sf=0d0
      ptj=5d0
      call setcuts()
      itree=0
      itree(:,-1)=[3,4]
      itree(:,-2)=[1,2]
      if (nexternal.eq.6) then
         itree(:,-2)=[-1,5]
         itree(:,-3)=[1,2]
      endif
      iconf=1
      granny_i=nexternal
      granny_j=3
      bound=(346d0/13000d0)**2
      do k=0,2
         native_mapping=k.eq.2
         active_history=merge(1,0,k.eq.2)
         ptj=merge(10d0,5d0,k.eq.1)
         do nfksprocess=1,2
            call set_tau_min()
            if (maxval(abs([tau_Born_lower_bound,tau_lower_bound,tau_lower_bound_resonance]-bound)).gt.1d-15)
     $           error stop 'wrong FxFx threshold'
            if (any(s_mass(3:4).ne.173d0**2).or.s_mass(-1).ne.346d0**2)
     $           error stop 'missing physical heavy mass'
            if (nexternal.eq.6.and.s_mass(5).ne.0d0) error stop 'jet pt entered minimum mass'
         enddo
      enddo
      status=1
      status(1:2)=-1
      isolated=.false.
      need=1
      need(3:4)=-1
      p=0d0
      p(0,3:4)=173d0
      p(4,3:4)=173d0
      if (nexternal.eq.6) p(:,5)=[25d0,25d0,0d0,0d0,0d0]
      call identify_QCD_partons(isolated,p,status,idup(:,1),is_jet,pqcd,nqcd)
      if (nqcd.ne.nexternal-4.or.any(is_jet(1:4)).or..not.all(is_jet(5:nexternal)))
     $     error stop 'heavy leg entered the generation cut'
      if (any(pqcd(:,nqcd).ne.0d0)) error stop 'missing zero FKS slot'
      if (nqcd.eq.2.and.pqcd(0,1).ne.25d0) error stop 'wrong light jet'
      deltar_outer_ptj=10d0
      ren=180d0
      nren=0
      do k=0,1
         fxfx_delta=k.eq.1
         if (nqcd.eq.1) then
            if (.not.passcuts_fxfx(pqcd,nqcd)) error stop 'lost zero-jet Born'
            if (outer.ne.k) error stop 'wrong zero-jet partition'
            cycle
         endif
         nren=2
         do i=1,4
            distance=thresholds(i)**2
            ren(1)=25d0
            passed=passcuts_fxfx(pqcd,nqcd)
            if ((passed.neqv.(i.gt.1)).or.outer.ne.k*expected(i)) error stop 'incorrect kT threshold'
            distance=25d0**2
            ren(1)=thresholds(i)
            passed=passcuts_fxfx(pqcd,nqcd)
            if ((passed.neqv.(i.gt.1)).or.outer.ne.k*expected(i)) error stop 'incorrect scale threshold'
         enddo
      enddo
      print *,'PASS'
      end

      subroutine set_granny(iconf,mass)
      implicit none
      integer iconf
      double precision mass(*)
      end

      subroutine amcatnlo_fastjetppgenkt_timed(p,n,r,cut,algo,pjet,njet,jet)
      implicit none
      integer n,njet,jet(*)
      double precision p(0:3,*),pjet(0:3,*),r,cut,algo
      if (n.ne.2.or.r.ne.1d0.or.algo.ne.1d0.or.cut.ne.0d0) error stop 'unexpected kT inputs'
      end

      double precision function amcatnlo_fastjetdmergemax(n)
      implicit none
      integer n
      double precision distance
      common /test_distance/ distance
      if (n.ne.0) error stop 'wrong exclusive multiplicity'
      amcatnlo_fastjetdmergemax=distance
      end

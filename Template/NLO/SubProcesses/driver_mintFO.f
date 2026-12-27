      module fo_kinematics_reuse
c The real-emission phase-space points of a fixed-order cohort. The
c prefetch pass (fo_prefetch_draw) generates them in record mode, and
c sigint, in replay mode, restores the point of its lane and FKS
c configuration instead of generating it again (fo_real_kinematics).
c An entry serves only the configuration, integration channel and bits
c of x and of the input Jacobian it was generated from; any other
c request generates its point as before, so a mismatch costs time and
c never changes a result. Set MG7_FO_KINEMATICS_REUSE=0 (or off) to
c generate every point in sigint. See Phase 3b in
c dev/notes/nlo_flavour_grouping_validation.md.
      use fks_phase_space, only: fks_phase_space_point
      implicit none
      private
      integer, parameter, public :: kin_off=0,kin_record=1,kin_replay=2
      integer, public :: kin_mode=kin_off,kin_lane=0
      public :: fo_kin_enabled,fo_kin_begin,fo_kin_store,fo_kin_fetch,
     $     fo_kin_report
      type kin_entry
         type(fks_phase_space_point) :: point
         double precision :: x(99),jac_in,jac_out
         integer :: lane,iFKS,config,ndim
         logical :: used
      end type kin_entry
      type(kin_entry), allocatable, save :: entries(:)
      integer, allocatable, save :: first(:),last(:)
      integer, save :: nentries=0
      integer, parameter :: i8=selected_int_kind(18)
      integer(i8), save :: n_stored=0,n_reused=0,n_generated=0,
     $     n_unused=0
      contains

      logical function fo_kin_enabled()
      integer, save :: state=-1
      character(len=16) :: value
      integer :: length,status
      if (state.lt.0) then
         state=1
         call get_environment_variable('MG7_FO_KINEMATICS_REUSE',value,
     $        length,status)
         if (status.eq.0.and.(trim(value).eq.'0'.or.
     $        trim(value).eq.'off')) state=0
      endif
      fo_kin_enabled=state.eq.1
      end function fo_kin_enabled

      subroutine fo_kin_begin()
c A new cohort: the entries of the previous one are dropped.
      call count_unused()
      nentries=0
      if (allocated(first)) then
         first=0
         last=-1
      endif
      end subroutine fo_kin_begin

      subroutine count_unused()
      integer :: k
      do k=1,nentries
         if (.not.entries(k)%used) n_unused=n_unused+1
      enddo
      end subroutine count_unused

      subroutine fo_kin_store(iFKS,config,ndim,x,jac_in,jac_out,point)
c Keep the point generated for lane kin_lane. first and last bound the
c entries of a lane, which the prefetch pass makes one lane after the
c other; each entry also keeps its lane, so no order is assumed.
      integer, intent(in) :: iFKS,config,ndim
      double precision, intent(in) :: x(99),jac_in,jac_out
      type(fks_phase_space_point), intent(in) :: point
      type(kin_entry), allocatable :: grown(:)
      integer, allocatable :: grown_first(:),grown_last(:)
      integer :: n
      if (kin_lane.le.0) return
      if (.not.allocated(entries)) allocate(entries(64))
      if (nentries.eq.size(entries)) then
         allocate(grown(2*size(entries)))
         grown(1:nentries)=entries(1:nentries)
         call move_alloc(grown,entries)
      endif
      if (.not.allocated(first)) then
         allocate(first(16),last(16))
         first=0
         last=-1
      endif
      if (kin_lane.gt.size(first)) then
         n=max(kin_lane,2*size(first))
         allocate(grown_first(n),grown_last(n))
         grown_first=0
         grown_last=-1
         grown_first(1:size(first))=first
         grown_last(1:size(last))=last
         call move_alloc(grown_first,first)
         call move_alloc(grown_last,last)
      endif
      nentries=nentries+1
      entries(nentries)%point=point
      entries(nentries)%x=x
      entries(nentries)%jac_in=jac_in
      entries(nentries)%jac_out=jac_out
      entries(nentries)%lane=kin_lane
      entries(nentries)%iFKS=iFKS
      entries(nentries)%config=config
      entries(nentries)%ndim=ndim
      entries(nentries)%used=.false.
      if (first(kin_lane).eq.0) first(kin_lane)=nentries
      last(kin_lane)=nentries
      n_stored=n_stored+1
      end subroutine fo_kin_store

      logical function fo_kin_fetch(iFKS,config,ndim,x,jac,point)
c The point of lane kin_lane generated from exactly these inputs, and its
c Jacobian. Returns false, leaving jac and point unchanged, if none is.
      integer, intent(in) :: iFKS,config,ndim
      double precision, intent(in) :: x(99)
      double precision, intent(inout) :: jac
      type(fks_phase_space_point), intent(inout) :: point
      integer :: k,i
      fo_kin_fetch=.false.
      if (kin_lane.gt.0.and.allocated(first)) then
         if (kin_lane.le.size(first)) then
            do k=first(kin_lane),last(kin_lane)
               if (entries(k)%lane.ne.kin_lane.or.
     $              entries(k)%iFKS.ne.iFKS.or.
     $              entries(k)%config.ne.config.or.
     $              entries(k)%ndim.ne.ndim) cycle
               if (.not.same_bits(entries(k)%jac_in,jac)) cycle
               do i=1,ndim
                  if (.not.same_bits(entries(k)%x(i),x(i))) exit
               enddo
               if (i.le.ndim) cycle
               point=entries(k)%point
               jac=entries(k)%jac_out
               entries(k)%used=.true.
               n_reused=n_reused+1
               fo_kin_fetch=.true.
               return
            enddo
         endif
      endif
      n_generated=n_generated+1
      end function fo_kin_fetch

      logical function same_bits(a,b)
      double precision, intent(in) :: a,b
      same_bits=transfer(a,0_i8).eq.transfer(b,0_i8)
      end function same_bits

      subroutine fo_kin_report()
c Points stored by the prefetch passes; reused by sigint; generated by
c sigint in replay mode because no entry matched; stored and never used.
      call count_unused()
      nentries=0
      if (n_stored.eq.0.and.n_generated.eq.0) return
      write (*,'(a,4(a,i0))') 'Fixed-order kinematics reuse: ',
     $     'stored=',n_stored,', reused=',n_reused,
     $     ', regenerated=',n_generated,', unused=',n_unused
      end subroutine fo_kin_report
      end module fo_kinematics_reuse


      Program DRIVER
c**************************************************************************
c     This is the driver for the whole calculation
c**************************************************************************
      use extra_weights
      use mint_module
      use FKSParams
      use process_module
      use fo_kinematics_reuse, only: fo_kin_report
      use weight_lines, only: rejected_nonfinite_points,
     $     contributing_points,first_nonfinite
      implicit none
C
C     CONSTANTS
C
      include 'nexternal.inc'
      include 'genps.inc'
C
C     LOCAL
C
      integer i,j,kchan
c
c     Global
c
cc
      include 'run.inc'
      include 'coupl.inc'
      
c     Vegas stuff
      integer         nndim
      common/tosigint/nndim

      real*8 sigint
      external sigint
      integer fo_vector_size,fo_mode,mg7_fo_real_prefetch_mode
      common /c_fo_vector_size/fo_vector_size
      external fo_real_prefetch_hook,mg7_fo_real_prefetch_mode
      include 'has_ewsudakov.inc'
      integer real_channel_type
      common /c_real_channel_type/ real_channel_type
      double precision fo_cohort_time(2)
      common /c_fo_cohort_time/fo_cohort_time

      logical            flat_grid
      common/to_readgrid/flat_grid                !Tells if grid read from file

      double precision xratmax
      integer i_momcmp_count
      common/ccheckcnt/xratmax,i_momcmp_count

      character*4      abrv
      common /to_abrv/ abrv
      logical unwgt
      double precision evtsgn
      common /c_unwgt/evtsgn,unwgt

      logical Hevents
      common/SHevents/Hevents
      character*10 dum
c statistics for MadLoop      
      INTEGER NINJARS_DP_USAGE,NINJARS_QP_USAGE
      COMMON/NINJARSSTATS/NINJARS_DP_USAGE,NINJARS_QP_USAGE
      INTEGER TIRUST_DP_USAGE,TIRUST_QP_USAGE
      COMMON/TIRUSTSTATS/TIRUST_DP_USAGE,TIRUST_QP_USAGE
      integer ntot,nsun,nsps,nups,neps,n100,nddp,nqdp,nini,n10,n1(0:9)
      common/ups_stats/ntot,nsun,nsps,nups,neps,n100,nddp,nqdp,nini,n10,n1

      double precision virtual_over_born
      common/c_vob/virtual_over_born
      include 'pineappl_common.inc'
      integer orders(nsplitorders)

c timing statistics
      double precision job_started,job_finished,tTot

c PineAPPL
      logical pineappl
      common /for_pineappl/ pineappl

      logical useitmax
      common/cuseitmax/useitmax
      include 'born_nhel.inc'
C-----
C  BEGIN CODE
C-----
c Write the process PID in the log.txt files (i.e., to the screen)
      write (*,*) getpid()
      
      useitmax=.false. ! to be overwritten in open_output_files.f if need be
c
c     Setup the timing variable
c
      call timing_reset()
      call cpu_time(job_started)
      fixed_order=.true.
      nlo_ps=.false.

c     Read general MadFKS parameters
c
      call FKSParamReader(paramFileName,.TRUE.,.FALSE.)
      min_virt_fraction_mint=min_virt_fraction
      do kchan=1,maxchannels
         do i=0,n_ave_virt
            average_virtual(i,kchan)=0d0
         enddo
         virtual_fraction(kchan)=max(virt_fraction,min_virt_fraction)
      enddo
      n_ord_virt=amp_split_size
      
c
c     Read process number
c
      ntot=0
      nsun=0
      nsps=0
      nups=0
      neps=0
      n100=0
      nddp=0
      nqdp=0
      nini=0
      n10=0
      do i=0,9
        n1(i)=0
      enddo
      NINJARS_DP_USAGE=0
      NINJARS_QP_USAGE=0
      TIRUST_DP_USAGE=0
      TIRUST_QP_USAGE=0
      
      call setrun                !Sets up run parameters
      if (ickkw.eq.-1) then
         write(*,*) 'VETO XSec mode is not supported by current main'
         stop 1
      endif
      call configure_fxfx_sudakov(ickkw,nlo_ps,shower_mc,.true.)
      call print_fks_isr_mapping(nlo_ps,shower_mc)
      call setpara('param_card.dat')   !Sets up couplings and masses
      call setcuts               !Sets up cuts and particle masses
      call printout              !Prints out a summary of parameters
      call run_printout          !Prints out a summary of the run settings
      call fill_configurations_common
      call check_amp_split 
c     
c     Get user input
c
      write(*,*) "getting user params"
      call get_user_params(ncalls0,itmax,imode)
      if(imode.eq.0)then
        flat_grid=.true.
      else
        flat_grid=.false.
      endif
      ndim = 3*(nexternal-nincoming)-4
      if (abs(lpp(1)) .ge. 1) ndim=ndim+1
      if (abs(lpp(2)) .ge. 1) ndim=ndim+1
      nndim=ndim
c Don't proceed if muF1#muF2 (we need to work out the relevant formulae
c at the NLO)
      if( ( fixed_fac_scale .and.
     #       (muF1_over_ref*muF1_ref_fixed) .ne.
     #       (muF2_over_ref*muF2_ref_fixed) ) .or.
     #    ( (.not.fixed_fac_scale) .and.
     #      muF1_over_ref.ne.muF2_over_ref ) )then
        write(*,*)'NLO computations require muF1=muF2'
        stop
      endif
      write(*,*) "about to integrate ", ndim,ncalls0,itmax
c PineAPPL
      if (imode.eq.0) pineappl=.False. ! overwrite when starting completely fresh
      if(pineappl) then
         write(6,*) "Initializing PineAPPL ..."
c     Set flavor map, starting from all possible
c     parton lumi configurations defined in initial_states_map.dat
         call setup_flavourmap
c     Fill the number of combined matrix elements for given initial state luminosity
         call find_iproc_map
         write(6,*) "   ... done."
      endif
      if (abrv(1:4).eq.'virt') then
         only_virt=.true.
      else
         only_virt=.false.
      endif
c     Prepare the MINT folding
      do j=1,ndimmax
         if (j.le.ndim) then
            ifold(j)=1
         else
            ifold(j)=0
         endif
      enddo
      ifold_energy=ndim-2
      ifold_yij=ndim-1
      ifold_phi=ndim
c

      ! initialise the global, but process dependent, information in the process module.
      call init_process_module_global(shower_mc,abrv,nexternal,nincoming
     $     ,mcatnlo_delta,ebeam(1)+ebeam(2),max_bcol,maxflow,ickkw)
      ! Also put all the n-body process dependent stuff here. It does
      ! not depend on PS point or FKS config, so all global information.
      call init_process_module_nbody_wrapper()


      
      i_momcmp_count=0
      xratmax=0.d0
      unwgt=.false.
      call addfil(dum)
      if (imode.eq.-1.or.imode.eq.0) then
         if(imode.eq.0)then
c Don't safe the reweight information when just setting up the grids.
            doreweight=.false.
            do_rwgt_scale=.false.
            do_rwgt_pdf=.false.
         else
            doreweight=do_rwgt_scale.or.do_rwgt_pdf.or.store_rwgt_info
         endif
c
         write (*,*) 'imode is ',imode

         if (ickkw.eq.-1) then
            min_virt_fraction=1d0
            do kchan=1,nchans
               virtual_fraction(kchan)=1d0
            enddo
         endif
c A grouped real contribution can survive failed Born phase-space
c generation. Book histograms before either contribution is evaluated.
c PineAPPL needs the coupling orders before the analysis books its grids.
         if (pineappl) then
            appl_amp_split_size=amp_split_size
            do j=1,amp_split_size
               call amp_split_pos_to_orders(j,orders)
               appl_qcdpower(j)=orders(qcd_pos)
               appl_qedpower(j)=orders(qed_pos)
            enddo
         endif
         call initplot
c A fixed-order cohort batches the real matrix elements of vector_size
c draws (fo_real_prefetch_hook), in the real-channel jobs too, and the
c EW Sudakov amplitudes; runs without either keep the one-draw loop.
         fo_mode=0
         if (fo_vector_size.gt.1.and.
     $        abrv(1:4).ne.'born'.and.abrv(1:4).ne.'bovi'.and.
     $        (abrv(1:4).ne.'bosk'.or.has_ewsudakov).and.
     $        abrv(1:2).ne.'vi')
     $        fo_mode=mg7_fo_real_prefetch_mode()
         if (fo_mode.gt.0) then
            write (*,*) 'Fixed-order cohorts of',fo_vector_size,
     $           ' draws, real prefetch mode',fo_mode
            fo_cohort_time(1:2)=0d0
            call mint(sigint,capacity=fo_vector_size,
     $           fo_hook=fo_real_prefetch_hook)
            call fo_kin_report()
            call fo_virtual_report()
            write (*,'(a,f12.3,a,f12.3,a)') 'Fixed-order cohort time: '/
     $           /'prefetch passes',fo_cohort_time(1),' s, real batches',
     $           fo_cohort_time(2),' s'
         else
            if (fo_vector_size.gt.1) write (*,*) 'Vector size',
     $           fo_vector_size,' unused: no batched real matrix element'
            call mint(sigint)
         endif
c The real prefetch counters, and those of the MadMatrix NLO Born
         call mg7_fo_real_prefetch_report()
         call topout
         call deallocate_weight_lines
c
      else
         write (*,*) 'Unknown imode',imode
         stop
      endif

      if (ntot.ne.0) then
         write(*,*) "Statistics from MadLoop:"
         write(*,*)
     &        "  Total points tried:                              ",ntot
         write(*,*)
     &        "  Stability unknown:                               ",nsun
         write(*,*)
     &        "  Stable PS point:                                 ",nsps
         write(*,*)
     &        "  Unstable PS point (and rescued):                 ",nups
         write(*,*)
     &        "  Exceptional PS point (unstable and not rescued): ",neps
         write(*,*)
     &        "  Double precision used:                           ",nddp
         write(*,*)
     &        "  Quadruple precision used:                        ",nqdp
         write(*,*)
     &        "  Initialization phase-space points:               ",nini
         write(*,*)
     &        "  Unknown return code (100):                       ",n100
         write(*,*)
     &        "  Unknown return code (10):                        ",n10
         write(*,*)
     &        "  Unit return code distribution (1):               "
         do j=0,9
           if (n1(j).ne.0) then
              write(*,*) "#Unit ",j," = ",n1(j)
           endif
         enddo
         write(*,*) '#ReturnCodeVersion = 2'
         write(*,*) '#NinjaRS DP = ',NINJARS_DP_USAGE
         write(*,*) '#NinjaRS QP = ',NINJARS_QP_USAGE
         write(*,*) '#TIRust DP = ',TIRUST_DP_USAGE
         write(*,*) '#TIRust precision note: DP denotes input'
     &        //' precision; tensor routes can use higher precision.'
         write(*,*) '#TIRust QP = ',TIRUST_QP_USAGE
      endif

      call cpu_time(job_finished)
      tTot=job_finished-job_started
      call timing_report(tTot)

c The run summary (amcatnlo_run_interface.py) reads these two lines.
      if (rejected_nonfinite_points.gt.0) then
         write(*,*)
     $        'Total phase-space points rejected for nonfinite weights:',
     $        rejected_nonfinite_points,' of',contributing_points
         write(*,*)
     $        'First rejected contribution type, sector, native history:',
     $        first_nonfinite
         if (rejected_nonfinite_points.ge.contributing_points) then
c Nothing is left to estimate this contribution from: no res.dat.
            write(*,*) 'ERROR: all the phase-space points were rejected'
            stop 1
         endif
      endif

      open (unit=12, file='res.dat',status='unknown')
      do kchan=0,nchans
         write (12,*)ans(1,kchan),unc(1,kchan),ans(2,kchan),unc(2,kchan)
     $        ,itmax,ncalls0,tTot
      enddo
      close(12)


      if(i_momcmp_count.ne.0)then
        write(*,*)'     '
        write(*,*)'WARNING: genps_fks code 555555'
        write(*,*)i_momcmp_count,xratmax
      endif

      end


      double precision function sigint(xx,vegas_wgt,ifl,f)
      use fks_phase_space_data, only: jac_cnt
      use fks_phase_space_data, only: p1_cnt
      use fks_phase_space_data, only: p_born
      use fks_phase_space_data, only: p_born_coll
      use fks_phase_space_data, only: p_born_ev
      use fks_phase_space_data, only: p_born_norad
      use fks_phase_space_data, only: p_i_fks_cnt
      use fks_phase_space_data, only: p_i_fks_ev
      use fks_phase_space_data, only: xi_i_fks_cnt
      use fks_phase_space_data, only: xi_i_fks_ev
      use fks_phase_space_data, only: y_ij_fks_ev
      use fks_phase_space_data, only: p1_cnt,p_born
      use fks_phase_space, only: fks_phase_space_point,
     $     generate_born_contribution,generate_real_phase_space
      use weight_lines
      use extra_weights
      use mint_module
      implicit none
      logical calculatedBorn
      common/ccalculatedBorn/calculatedBorn
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'run.inc'
      include 'orders.inc'
      include 'fks_info.inc'
      include 'genps.inc'
      include 'born_nhel.inc'
c The real matrix element is evaluated here, outside the timed routines.
      include 'timing_variables.inc'
      double precision xx(ndimmax),vegas_wgt,f(nintegrals),jac,p(0:3
     $     ,nexternal),rwgt,vol,sig,x(99),MC_int_wgt
     $     ,f_class(nintegrals),sig_no_nbody
      double precision bsv_virt_cache(0:amp_split_size)
      integer ifl,nFKS_born,nFKS_picked,iFKS,nFKS_min,iamp,igroup
     $     ,nFKS_max,izero,ione,itwo,mohdr,i,j,iran_picked,nFKS_sector
     $     ,iflav_config,born_class,dum
      parameter (izero=0,ione=1,itwo=2,mohdr=-100)
      logical passcuts,passcuts_nbody,passcuts_n1body,sum,valid
      logical rejected,class_rejected
      external passcuts
      integer             ini_fin_fks(maxchannels)
      common/fks_channels/ini_fin_fks
      integer real_channel_type
      common /c_real_channel_type/ real_channel_type
      data sum /.false./
      integer         nndim
      common/tosigint/nndim
      logical       nbody
      common/cnbody/nbody
      double precision wgt_cnt(-2:2),pswgt_cnt(-2:2)
      

      double precision virtual_over_born
      common/c_vob/virtual_over_born
      character*4      abrv
      common /to_abrv/ abrv
c PineAPPL
      logical pineappl
      common /for_pineappl/ pineappl
      double precision       wgt_ME_born,wgt_ME_real
      common /c_wgt_ME_tree/ wgt_ME_born,wgt_ME_real
      integer ini_fin_fks_map(0:2,0:fks_configs)
      integer physical_fks_group_count(0:2)
      integer physical_fks_group_size(fks_configs,0:2)
      integer physical_fks_group_offset(fks_configs,0:2)
      integer physical_fks_members(fks_configs,0:2)
      common /c_fo_fks_maps/ini_fin_fks_map,physical_fks_group_count,
     $     physical_fks_group_size,physical_fks_group_offset,
     $     physical_fks_members
      include 'has_ewsudakov.inc'

C Born variables
      double precision born_amp2(ngraphs), born_jamp2(0:ncolor)
      double precision ev_amp2(ngraphs),norad_amp2(ngraphs)
      complex*16 born_ans_cnt(2,nsplitorders)
      double precision born_amp_split(amp_split_size)
      double precision born_bsv_output(amp_split_size)
      double complex born_amp_split_cnt(amp_split_size,2,nsplitorders)
      double complex born_saveamp(ngraphs,max_bhel)
      double precision wgt_born

C Storage for born-like collinears
      double precision coll_amp2(ngraphs), coll_jamp2(0:ncolor)
      complex*16 coll_ans_cnt(2,nsplitorders)
      double precision coll_amp_split(amp_split_size)
      double complex coll_amp_split_cnt(amp_split_size,2,nsplitorders)
      double complex coll_saveamp(ngraphs,max_bhel)
      double precision wgt_coll

C Virtual variables
      double precision amp_split_virt(amp_split_size),
     &     amp_split_born_for_virt(amp_split_size),
     &     amp_split_avv(amp_split_size)
      double precision amp_split_wgtnstmp(amp_split_size),
     $                 amp_split_wgtwnstmpmuf(amp_split_size),
     $                 amp_split_wgtwnstmpmur(amp_split_size)
      double precision bsv_wgt,virt_wgt,born_wgt

C Real variables
      double precision zero, one
      double precision projection_scale(0:3,nexternal)
      parameter (zero=0d0,one=1d0)
      double precision real_amp_split(amp_split_size),
     $                 ret_amp_split(amp_split_size)
      double precision fx_ev, fx_s, fx_c, fx_sc
      double precision deg_xi_c, deg_lxi_c, deg_xi_sc, deg_lxi_sc
C Real deg amplitudes
      double precision amp_split_collrem_xi(amp_split_size), 
     $                 amp_split_collrem_lxi(amp_split_size),
     $                 amp_split_wgtdegrem_xi(amp_split_size),
     $                 amp_split_wgtdegrem_lxi(amp_split_size),
     $                 amp_split_wgtdegrem_muF(amp_split_size)
      double precision amp_split_wgtpsch_p(amp_split_size),
     $                 amp_split_wgtpsch_l(amp_split_size),
     $                 amp_split_wgtpsch_d(amp_split_size)
      double precision p_born_used(0:3,nexternal-1)

      logical storeCalculatedBorn
      integer iextra_cnt,isplitorder_born,isplitorder_cnt
      common /c_extra_cnt/iextra_cnt,isplitorder_born,isplitorder_cnt

      integer              nFKSprocess
      common/c_nFKSprocess/nFKSprocess

      logical use_evpr, passcuts_coll
      common /to_use_evpr/use_evpr
      type(fks_phase_space_point) phase_space

c Share the sampled Born within this evaluation when sectors permit it.
      phase_space%born%valid=.false.
      if (new_point .and. ifl.ne.2) then
         pass_cuts_check=.false.
      endif
      call vs_begin_point
      call reset_folded_virtual
      call fo_setup_fks_maps()
      if (ifl.ne.0) then
         write (*,*) 'ERROR ifl not equal to zero in sigint',ifl
         stop 1
      endif
      bsv_virt_cache(:)=0d0
      if (pineappl .and. sum) then
         write (*,*) 'WARNING: PineAPPL only possible '/
     &        /'with MC over FKS directories',pineappl,sum
         write (*,*) 'Switching to MC over FKS directories'
         sum=.false.
      endif
      sigint=0d0
      icontr=0
      nonfinite_contribution=.false.
      do iamp=0,amp_split_size
         virt_wgt_mint(iamp)=0d0
         born_wgt_mint(iamp)=0d0
      enddo
      virtual_over_born=0d0
c      wgt_me_born=0d0
c      wgt_me_real=0d0
      if (ickkw.eq.3) call set_FxFx_scale(0,p)
      call update_vegas_x(xx,x)
      if (real_channel_type.eq.1) then
c The finite hard remainder has its own real-diagram phase space and
c sums only the FKS sectors owned by this subprocess and real ME.
         nbody=.false.
         call compute_hard_real_channels(nndim,iconfig,x,p,vegas_wgt,
     $        .false.)
         goto 12
      endif
      nFKS_sector=ini_fin_fks(ichan)

c Sample grouped fixed-order contributions by physical FKS topology. Sum all
c physical Born flavours there at the same phase-space point, so
c that flavour is stratified rather than Monte Carlo sampled.
      if (HAS_PHYSICAL_FKS_CLASSES) then
         call fo_MC_integer(max(nFKS_sector,1),
     $        physical_fks_group_count(nFKS_sector),iran_picked,vol)
         if (sum) then
            nFKS_min=1
            nFKS_max=physical_fks_group_count(nFKS_sector)
            MC_int_wgt=1d0
         else
            nFKS_min=iran_picked
            nFKS_max=iran_picked
            MC_int_wgt=1d0/vol
         endif
         f(1:nintegrals)=0d0
         sig_no_nbody=0d0
         rejected=.false.

         do iflav_config=1,NBORN_FLAVOR_CONFIGS
            icontr=0
            nonfinite_contribution=.false.
            vs_vcomp=.false.
            vs_ratio_set=.false.
            do iamp=0,amp_split_size
               virt_wgt_mint(iamp)=0d0
               born_wgt_mint(iamp)=0d0
            enddo
            virtual_over_born=0d0
            wgt_me_born=0d0
            wgt_me_real=0d0
            if (ickkw.eq.3) call set_FxFx_scale(0,p)

            nFKS_born=BORN_FKS_CONFIG_D(iflav_config)
            virtual_class=iflav_config
            born_class=BORN_FLAVOR_INDEX_D(nFKS_born)

c The n-body contribution is independent of which topology was selected.
c Evaluate each physical Born class once without a topology correction.
            if (abrv.ne.'real') then
               nbody=.true.
               call refresh_born_cache()
               call update_fks_dir_FO(nFKS_born)
               if (nFKS_sector.eq.0) then
                  jac=1d0
               else
                  jac=0.5d0
               endif
               if (nbody) then
                  call generate_born_contribution(nndim,iconfig,jac,x,
     $                 phase_space)
               else
                  call generate_real_phase_space(nndim,iconfig,jac,x,
     $                 phase_space)
               endif
               p=phase_space%p
               if (p_born(0,1).ge.0d0) then
                  call compute_prefactors_nbody(vegas_wgt)
                  call set_cms_stuff(izero)
                  if (ickkw.eq.3)
     $                 call set_FxFx_scale(1,p1_cnt(0,1,0))
                  passcuts_nbody=passcuts(p1_cnt(0,1,0),rwgt)
                  if (passcuts_nbody) then
                     pass_cuts_check=.true.
                     call set_alphaS(p1_cnt(0,1,0))
                      call sborn_amp_frame(p_born,born_amp2,
     $                     born_jamp2,born_amp_split,
     $                     born_amp_split_cnt,wgt_born,born_ans_cnt,
     $                     born_saveamp)
                      call include_multichannel_enhance_buffered(1,born_amp2,
     $                     ev_amp2,norad_amp2)
                      if (abrv(1:2).ne.'vi') then
                         call compute_born_buffered(born_amp_split,wgt_born)
                         if(abrv.ne.'born'.and.abrv.ne.'bovi')
     $                       call compute_ewsudakov_buffered(p_born,wgt_born,
     $                       born_saveamp)
                      endif
                      if (abrv.ne.'born'.and.abrv.ne.'bosk') then
                      born_bsv_output=born_amp_split
                         call bornsoftvirtual_buffered(p1_cnt(0,1,0),p_born,
     $                    bsv_wgt,virt_wgt,born_wgt,
     $                    amp_split_virt,amp_split_born_for_virt,
     $                    amp_split_avv,amp_split_wgtnstmp,
     $                    amp_split_wgtwnstmpmuf,
     $                    amp_split_wgtwnstmpmur,wgt_born,
     $                    born_ans_cnt,born_amp_split_cnt,
     $                    born_saveamp,born_bsv_output,bsv_virt_cache)
                         call compute_nbody_noborn_buffered(p1_cnt(0,1,0),
     $                    bsv_wgt,virt_wgt,born_wgt,
     $                    amp_split_virt,amp_split_born_for_virt,
     $                    amp_split_avv,amp_split_wgtnstmp,
     $                    amp_split_wgtwnstmpmuf,
     $                    amp_split_wgtwnstmpmur,born_amp_split,
     $                    wgt_born)
                      endif
                  endif
               endif
            endif

c Sum mode visits every topology exactly. Otherwise the n+1-body contribution
c belongs to the sampled topology and receives inverse topology probability
c through the phase-space Jacobian.
            do igroup=nFKS_min,nFKS_max
               do j=1,physical_fks_group_size(igroup,nFKS_sector)
                  i=physical_fks_group_offset(igroup,nFKS_sector)+j
                  iFKS=physical_fks_members(i,nFKS_sector)
                  if (BORN_FLAVOR_INDEX_D(iFKS).ne.born_class) cycle
                  if (abrv(1:4).eq.'born' .or.
     $             abrv(1:4).eq.'bovi' .or.
     $             abrv(1:4).eq.'bosk' .or.
     $               abrv(1:2).eq.'vi') cycle
                  nbody=.false.
                  call refresh_born_cache()
c MZ this is a temporary fix for processes without soft singularities
c associated to the initial state. Do not extend this to event generation.
                  wgt_me_born=0d0
                  wgt_me_real=0d0
                  jac=MC_int_wgt
c The prefetch pass (fo_prefetch_draw) repeats this selection.
                  call fo_real_kinematics(iFKS,.true.,jac,x,vegas_wgt,
     $                 phase_space,p,valid,passcuts_nbody,passcuts_coll,
     $                 passcuts_n1body)
                  if (valid) then
                  if ((passcuts_nbody.or.passcuts_coll) .and.
     $                 abrv.ne.'real') then
                     pass_cuts_check=.true.
                     call set_cms_stuff(izero)
                     if (ickkw.eq.3)
     $                  call set_FxFx_scale(-2,p1_cnt(0,1,0))
                     call set_alphaS(p1_cnt(0,1,0))
                      call sborn_amp_frame(p_born,born_amp2,
     $                     born_jamp2,real_amp_split,
     $                     born_amp_split_cnt,wgt_born,born_ans_cnt,
     $                     born_saveamp)
c The factor of all the counterterms: the collinear one can pass the cuts
c alone (see the ungrouped branch).
                      call include_multichannel_enhance_buffered(3,
     $                     born_amp2,ev_amp2,norad_amp2)
                  endif
                  if (passcuts_nbody .and. abrv.ne.'real') then
                      call sreal_store_buffered(p1_cnt(0,1,0),0d0,
     $                     y_ij_fks_ev,fx_s,ret_amp_split,
     $                     real_amp_split,born_amp_split,born_ans_cnt,
     $                     born_amp_split_cnt,born_saveamp,
     $                     coll_amp_split,coll_ans_cnt,
     $                     coll_amp_split_cnt,coll_saveamp)
                      call compute_soft_counter_term_buffered(0d0,
     $                     ret_amp_split,fx_s)
                      call set_cms_stuff(itwo)
                      call refresh_born_cache()
                      call sborn_amp_frame(p_born,born_amp2,
     $                     born_jamp2,born_amp_split,
     $                     born_amp_split_cnt,wgt_born,born_ans_cnt,
     $                     born_saveamp)

                      call refresh_born_cache()
                      call sborn_amp_frame(p_born_coll,coll_amp2,
     $                     coll_jamp2,coll_amp_split,
     $                     coll_amp_split_cnt,wgt_coll,coll_ans_cnt,
     $                     coll_saveamp)
                      call sreal_deg_buffered(p1_cnt(0,1,2),zero,one,
     $                     deg_xi_sc,deg_lxi_sc,
     $                     amp_split_wgtdegrem_xi,
     $                     amp_split_wgtdegrem_lxi,
     $                     amp_split_wgtdegrem_muF,
     $                     amp_split_wgtpsch_p,
     $                     amp_split_wgtpsch_l,
     $                     amp_split_wgtpsch_d,born_ans_cnt,
     $                     born_amp_split_cnt,coll_ans_cnt,
     $                     coll_amp_split_cnt)
                      p_born_used(:,:)=p_born(:,:)
c Ordinary sreal_deg_buffered consumes copies of these Born arrays. An extra
c counterterm hook may modify model/cache state, so retain its refresh.
                      if (iextra_cnt.gt.0) then
                      call refresh_born_cache()
                      call sborn_amp_frame(p_born,born_amp2,
     $                     born_jamp2,born_amp_split,
     $                     born_amp_split_cnt,wgt_born,born_ans_cnt,
     $                     born_saveamp)
                      call refresh_born_cache()
                      call sborn_amp_frame(p_born_coll,coll_amp2,
     $                     coll_jamp2,coll_amp_split,
     $                     coll_amp_split_cnt,wgt_coll,coll_ans_cnt,
     $                     coll_saveamp)
                      endif
                      call sreal_store_buffered(p1_cnt(0,1,2),zero,one,
     $                     fx_sc,ret_amp_split,real_amp_split,
     $                     born_amp_split,born_ans_cnt,born_amp_split_cnt,
     $                     born_saveamp,coll_amp_split,coll_ans_cnt,
     $                     coll_amp_split_cnt,coll_saveamp)
                      call compute_soft_collinear_counter_term_buffered(0d0,
     $                     ret_amp_split,fx_sc,
     $                     amp_split_wgtdegrem_xi,
     $                     amp_split_wgtdegrem_lxi,
     $                     amp_split_wgtdegrem_muF,
     $                     amp_split_wgtpsch_p,
     $                     amp_split_wgtpsch_l,
     $                     amp_split_wgtpsch_d)
                  endif
                  if (passcuts_coll .and. abrv.ne.'real') then
                     if (ickkw.eq.3)
     $                  call set_FxFx_scale(-2,p1_cnt(0,1,0))
                     call set_alphaS(p1_cnt(0,1,1))
                     call set_cms_stuff(ione)
                      storeCalculatedBorn=calculatedBorn
                      call refresh_born_cache()
                      call sborn_amp_frame(p_born,born_amp2,
     $                     born_jamp2,born_amp_split,
     $                     born_amp_split_cnt,wgt_born,born_ans_cnt,
     $                     born_saveamp)
                      call refresh_born_cache()
                      call sborn_amp_frame(p_born_coll,coll_amp2,
     $                     coll_jamp2,coll_amp_split,
     $                     coll_amp_split_cnt,wgt_coll,coll_ans_cnt,
     $                     coll_saveamp)
                      call sreal_deg_buffered(p1_cnt(0,1,1),xi_i_fks_cnt(1),
     $                     one,deg_xi_c,deg_lxi_c,
     $                     amp_split_wgtdegrem_xi,
     $                     amp_split_wgtdegrem_lxi,
     $                     amp_split_wgtdegrem_muF,
     $                     amp_split_wgtpsch_p,
     $                     amp_split_wgtpsch_l,
     $                     amp_split_wgtpsch_d,born_ans_cnt,
     $                     born_amp_split_cnt,coll_ans_cnt,
     $                     coll_amp_split_cnt)
                      p_born_used(:,:)=p_born(:,:)
c Ordinary sreal_deg_buffered consumes copies of these Born arrays. An extra
c counterterm hook may modify model/cache state, so retain its refresh.
                      if (iextra_cnt.gt.0) then
                      call refresh_born_cache()
                      call sborn_amp_frame(p_born,born_amp2,
     $                     born_jamp2,born_amp_split,
     $                     born_amp_split_cnt,wgt_born,born_ans_cnt,
     $                     born_saveamp)
                      call refresh_born_cache()
                      call sborn_amp_frame(p_born_coll,coll_amp2,
     $                     coll_jamp2,coll_amp_split,
     $                     coll_amp_split_cnt,wgt_coll,coll_ans_cnt,
     $                     coll_saveamp)
                      endif
                      call sreal_store_buffered(p1_cnt(0,1,1),
     $                     xi_i_fks_cnt(1),one,fx_c,ret_amp_split,
     $                     real_amp_split,born_amp_split,born_ans_cnt,
     $                     born_amp_split_cnt,born_saveamp,
     $                     coll_amp_split,coll_ans_cnt,
     $                     coll_amp_split_cnt,coll_saveamp)
                      call compute_collinear_counter_term_buffered(0d0,
     $                     ret_amp_split,fx_c,
     $                     amp_split_wgtdegrem_xi,
     $                     amp_split_wgtdegrem_lxi,
     $                     amp_split_wgtdegrem_muF,
     $                     amp_split_wgtpsch_p,
     $                     amp_split_wgtpsch_l,
     $                     amp_split_wgtpsch_d)
                  endif
                  if (passcuts_n1body) then
                     pass_cuts_check=.true.
                      call fo_real_event_scale(p,.true.)
                      call refresh_born_cache()
                      call sborn_amp_frame(p_born,born_amp2,
     $                     born_jamp2,born_amp_split,
     $                     born_amp_split_cnt,wgt_born,born_ans_cnt,
     $                     born_saveamp)
                      ev_amp2(:)=0d0
                      norad_amp2(:)=0d0
                      if (p_born_ev(0,1).gt.0d0) then
                         call refresh_born_cache()
                      projection_scale=0d0
                      projection_scale(:,1:nexternal-1)=p_born_ev
                      call set_alphaS(projection_scale)
                         call sborn_amp_frame(p_born_ev,ev_amp2,
     $                        coll_jamp2,coll_amp_split,
     $                        coll_amp_split_cnt,wgt_coll,
     $                        coll_ans_cnt,coll_saveamp)
                      call set_alphaS(p)
                      endif
                      if (p_born_norad(0,1).gt.0d0) then
                         call refresh_born_cache()
                      projection_scale=0d0
                      projection_scale(:,1:nexternal-1)=p_born_norad
                      call set_alphaS(projection_scale)
                         call sborn_amp_frame(p_born_norad,norad_amp2,
     $                        coll_jamp2,coll_amp_split,
     $                        coll_amp_split_cnt,wgt_coll,
     $                        coll_ans_cnt,coll_saveamp)
                      call set_alphaS(p)
                      endif
                      call include_multichannel_enhance_buffered(2,born_amp2,
     $                     ev_amp2,norad_amp2)
                      storeCalculatedBorn=calculatedBorn
                      p_born_used(:,:)=p_born(:,:)
                      call refresh_born_cache()
                      call sborn_amp_frame(p_born_coll,coll_amp2,
     $                     coll_jamp2,coll_amp_split,
     $                     coll_amp_split_cnt,wgt_coll,coll_ans_cnt,
     $                     coll_saveamp)
c sreal_store_buffered takes the real matrix element as an input (event
c generation evaluates it in amplitudes_vec): evaluate it here.
                      if(timing_sampled)call timing_enter(timing_real)
                      call smatrix_real_amp_frame(p,real_amp_split,fx_ev)
                      if(timing_sampled)call timing_leave(timing_real)
                      call sreal_store_buffered(p,xi_i_fks_ev,y_ij_fks_ev,
     $                     fx_ev,ret_amp_split,real_amp_split,
     $                     born_amp_split,born_ans_cnt,born_amp_split_cnt,
     $                     born_saveamp,coll_amp_split,coll_ans_cnt,
     $                     coll_amp_split_cnt,coll_saveamp)
                      call compute_real_emission_buffered(p,1d0,
     $                     ret_amp_split,fx_ev)
                  endif
                  endif
               enddo
            enddo

            call finalize_fixed_order_born_class(vegas_wgt,f_class,sig,
     $           class_rejected)
            rejected=rejected.or.class_rejected
            sig_no_nbody=sig_no_nbody+sig
            do i=2,nintegrals
               if (i.ne.4.and.i.ne.5) f(i)=f(i)+f_class(i)
            enddo
         enddo

         f(1)=abs(f(2))
         f(5)=abs(f(3))
         if (rejected.and.f(1).eq.0d0) pass_cuts_check=.false.
         if (sum) then
            call fill_MC_integer(max(nFKS_sector,1),iran_picked,
     $           abs(sig_no_nbody))
         else
            call fill_MC_integer(max(nFKS_sector,1),iran_picked,
     $           abs(sig_no_nbody)*vol)
         endif
         return
      endif

      call fo_MC_integer(max(nFKS_sector,1)
     $     ,ini_fin_fks_map(nFKS_sector,0),iran_picked,vol)
      nFKS_picked=ini_fin_fks_map(nFKS_sector,iran_picked)
c The nbody contributions
      if (abrv.eq.'real') goto 11
      nbody=.true.
      virtual_class=1
      call get_born_nFKSprocess(nFKS_picked,nFKS_born)
      call update_fks_dir_FO(nFKS_born)
      if (ini_fin_fks(ichan).eq.0) then
         jac=1d0
      else
         jac=0.5d0
      endif
      call generate_born_contribution(nndim,iconfig,jac,x,
     $     phase_space)
      p=phase_space%p
      if (p_born(0,1).lt.0d0) goto 12
      call compute_prefactors_nbody(vegas_wgt)
      call set_cms_stuff(izero)
      if (ickkw.eq.3) call set_FxFx_scale(1,p1_cnt(0,1,0))
      passcuts_nbody=passcuts(p1_cnt(0,1,0),rwgt)
      if (passcuts_nbody) then
         pass_cuts_check=.true.
         call set_alphaS(p1_cnt(0,1,0))
         call sborn_amp_frame(p_born,born_amp2,born_jamp2,
     $        born_amp_split,born_amp_split_cnt,wgt_born,
     $        born_ans_cnt,born_saveamp)
         call include_multichannel_enhance_buffered(1,born_amp2,ev_amp2,
     $        norad_amp2)
         if (abrv(1:2).ne.'vi') then
            call compute_born_buffered(born_amp_split,wgt_born)
            if(abrv.ne.'born'.and.abrv.ne.'bovi')
     $           call compute_ewsudakov_buffered(p_born,wgt_born,born_saveamp)
         endif
         if (abrv.ne.'born'.and.abrv.ne.'bosk') then
                      born_bsv_output=born_amp_split
            call bornsoftvirtual_buffered(p1_cnt(0,1,0),p_born,bsv_wgt,
     $     virt_wgt,born_wgt
     $     ,amp_split_virt,amp_split_born_for_virt,amp_split_avv
     $     ,amp_split_wgtnstmp,amp_split_wgtwnstmpmuf,
     $     amp_split_wgtwnstmpmur,wgt_born,born_ans_cnt,
     $     born_amp_split_cnt,born_saveamp,born_bsv_output,bsv_virt_cache)
            call compute_nbody_noborn_buffered(p1_cnt(0,1,0),bsv_wgt,virt_wgt,born_wgt
     $     ,amp_split_virt,amp_split_born_for_virt,amp_split_avv
     $     ,amp_split_wgtnstmp,amp_split_wgtwnstmpmuf,amp_split_wgtwnstmpmur
     $     ,born_amp_split,wgt_born)
         endif
      endif

 11   continue
c The n+1-body contributions (including counter terms)
      if ( abrv(1:4).eq.'born' .or.
     $     abrv(1:4).eq.'bovi' .or.
     $     abrv(1:4).eq.'bosk' .or.
     $     abrv(1:2).eq.'vi' ) goto 12
      nbody=.false.
      if (sum) then
         nFKS_min=1
         nFKS_max=ini_fin_fks_map(ini_fin_fks(ichan),0)
         MC_int_wgt=1d0
      else
         nFKS_min=iran_picked
         nFKS_max=iran_picked
         MC_int_wgt=1d0/vol
      endif

      do i=nFKS_min,nFKS_max
         iFKS=ini_fin_fks_map(ini_fin_fks(ichan),i)
         ! MZ this is a temporary fix for processes without
         ! soft singularities associated to the initial state
         ! DO NOT extend this fix to event generation
c         wgt_me_born=0d0
c         wgt_me_real=0d0
         jac=MC_int_wgt
c The prefetch pass (fo_prefetch_draw) repeats this selection.
         call fo_real_kinematics(iFKS,.false.,jac,x,vegas_wgt,
     $        phase_space,p,valid,passcuts_nbody,passcuts_coll,
     $        passcuts_n1body)
         if (.not.valid) cycle
         if ((passcuts_nbody.or.passcuts_coll) .and. abrv.ne.'real') then
            pass_cuts_check=.true.
            call set_cms_stuff(izero)
c Clustering the real event above overwrites the active FxFx scales.
c Counterevents keep the scales of their underlying Born state.
            if (ickkw.eq.3) call set_FxFx_scale(-2,p1_cnt(0,1,0))
            call set_alphaS(p1_cnt(0,1,0))
            call sborn_amp_frame(p_born,born_amp2,born_jamp2,real_amp_split
     $                    ,born_amp_split_cnt,wgt_born,born_ans_cnt,born_saveamp)
c The multi-channel enhancement factor multiplies the prefactors of all
c the counterterms (soft, collinear, soft-collinear, PDF-scheme and
c ISR-resonance terms). Without event projection the collinear
c counterevent can pass the cuts when the soft one does not (e.g. with
c rapidity cuts), so it must be included also in that case.
            call include_multichannel_enhance_buffered(3,born_amp2,ev_amp2,
     $           norad_amp2)
         endif
         if (passcuts_nbody .and. abrv.ne.'real') then
            call sreal_store_buffered(p1_cnt(0,1,0),0d0,y_ij_fks_ev,fx_s,
     $              ret_amp_split,real_amp_split,born_amp_split,
     $              born_ans_cnt,born_amp_split_cnt,born_saveamp
     $              ,coll_amp_split,coll_ans_cnt,coll_amp_split_cnt,coll_saveamp)
            call compute_soft_counter_term_buffered(0d0,ret_amp_split,fx_s)
            call set_cms_stuff(itwo)
            call refresh_born_cache()
            call sborn_amp_frame(p_born,born_amp2,born_jamp2,born_amp_split
     $                    ,born_amp_split_cnt,wgt_born,born_ans_cnt,born_saveamp)
            call refresh_born_cache()
            call sborn_amp_frame(p_born_coll,coll_amp2,coll_jamp2,coll_amp_split
     $                    ,coll_amp_split_cnt,wgt_coll,coll_ans_cnt,coll_saveamp)
            call sreal_deg_buffered(p1_cnt(0,1,2),zero,one, deg_xi_sc,deg_lxi_sc,
     $    amp_split_wgtdegrem_xi,amp_split_wgtdegrem_lxi,amp_split_wgtdegrem_muF,
     $    amp_split_wgtpsch_p, amp_split_wgtpsch_l, amp_split_wgtpsch_d,
     $    born_ans_cnt,born_amp_split_cnt,coll_ans_cnt,coll_amp_split_cnt)
               p_born_used(:,:) = p_born(:,:)
c Ordinary sreal_deg_buffered consumes copies of these Born arrays. An extra
c counterterm hook may modify model/cache state, so retain its refresh.
               if (iextra_cnt.gt.0) then
               call refresh_born_cache()
               call sborn_amp_frame(p_born,born_amp2,born_jamp2,born_amp_split
     $                    ,born_amp_split_cnt,wgt_born,born_ans_cnt,born_saveamp)
               call refresh_born_cache()
               call sborn_amp_frame(p_born_coll,coll_amp2,coll_jamp2,coll_amp_split
     $                    ,coll_amp_split_cnt,wgt_coll,coll_ans_cnt,coll_saveamp)
               endif
               call sreal_store_buffered(p1_cnt(0,1,2),zero,one,fx_sc,
     $              ret_amp_split,real_amp_split,born_amp_split,
     $              born_ans_cnt,born_amp_split_cnt,born_saveamp
     $              ,coll_amp_split,coll_ans_cnt,coll_amp_split_cnt,coll_saveamp)
            call compute_soft_collinear_counter_term_buffered(0d0,ret_amp_split,fx_sc,
     &    amp_split_wgtdegrem_xi,amp_split_wgtdegrem_lxi,
     &    amp_split_wgtdegrem_muF,
     &    amp_split_wgtpsch_p, amp_split_wgtpsch_l,
     &    amp_split_wgtpsch_d)
         endif
         if (passcuts_coll .and. abrv.ne.'real') then
           if (ickkw.eq.3) call set_FxFx_scale(-2,p1_cnt(0,1,0))
           call set_alphaS(p1_cnt(0,1,1))
           call set_cms_stuff(ione)
               storeCalculatedBorn=calculatedBorn
               call refresh_born_cache()
               call sborn_amp_frame(p_born,born_amp2,born_jamp2,born_amp_split
     $                    ,born_amp_split_cnt,wgt_born,born_ans_cnt,born_saveamp)
               call refresh_born_cache()
               call sborn_amp_frame(p_born_coll,coll_amp2,coll_jamp2,coll_amp_split
     $                    ,coll_amp_split_cnt,wgt_coll,coll_ans_cnt,coll_saveamp)
               call sreal_deg_buffered(p1_cnt(0,1,1),xi_i_fks_cnt(1),one,deg_xi_c,deg_lxi_c,
     $    amp_split_wgtdegrem_xi,amp_split_wgtdegrem_lxi,amp_split_wgtdegrem_muF,
     $    amp_split_wgtpsch_p, amp_split_wgtpsch_l, amp_split_wgtpsch_d,
     $    born_ans_cnt,born_amp_split_cnt,coll_ans_cnt,coll_amp_split_cnt)
               p_born_used(:,:) = p_born(:,:)
c Ordinary sreal_deg_buffered consumes copies of these Born arrays. An extra
c counterterm hook may modify model/cache state, so retain its refresh.
               if (iextra_cnt.gt.0) then
               call refresh_born_cache()
               call sborn_amp_frame(p_born,born_amp2,born_jamp2,born_amp_split
     $                    ,born_amp_split_cnt,wgt_born,born_ans_cnt,born_saveamp)
               call refresh_born_cache()
               call sborn_amp_frame(p_born_coll,coll_amp2,coll_jamp2,coll_amp_split
     $                    ,coll_amp_split_cnt,wgt_coll,coll_ans_cnt,coll_saveamp)
               endif
               call sreal_store_buffered(p1_cnt(0,1,1),xi_i_fks_cnt(1),one,fx_c,
     $              ret_amp_split,real_amp_split,born_amp_split,
     $              born_ans_cnt,born_amp_split_cnt,born_saveamp
     $              ,coll_amp_split,coll_ans_cnt,coll_amp_split_cnt,coll_saveamp)
            call compute_collinear_counter_term_buffered(0d0,ret_amp_split,fx_c,
     &    amp_split_wgtdegrem_xi,amp_split_wgtdegrem_lxi,
     &    amp_split_wgtdegrem_muF,
     &    amp_split_wgtpsch_p, amp_split_wgtpsch_l,
     &    amp_split_wgtpsch_d)
         endif
         if (passcuts_n1body) then
            pass_cuts_check=.true.
            call fo_real_event_scale(p,.false.)
            call refresh_born_cache()
            call sborn_amp_frame(p_born,born_amp2,born_jamp2,
     $           born_amp_split,born_amp_split_cnt,wgt_born,
     $           born_ans_cnt,born_saveamp)
   !          storeCalculatedBorn=calculatedBorn
   !          p_born_used(:,:) = p_born(:,:)
   !          calculatedBorn=.false.
   !          call sborn_amp(p_born_used,born_amp2,born_jamp2,born_amp_split
   !   $                    ,born_amp_split_cnt,wgt_born,born_ans_cnt,born_saveamp)
   !          calculatedBorn=storeCalculatedBorn
            ev_amp2(:)=0d0
            norad_amp2(:)=0d0
            if (p_born_ev(0,1).gt.0d0) then
               call refresh_born_cache()
                      projection_scale=0d0
                      projection_scale(:,1:nexternal-1)=p_born_ev
                      call set_alphaS(projection_scale)
               call sborn_amp_frame(p_born_ev,ev_amp2,coll_jamp2,
     $              coll_amp_split,coll_amp_split_cnt,wgt_coll,
     $              coll_ans_cnt,coll_saveamp)
                      call set_alphaS(p)
            endif
            if (p_born_norad(0,1).gt.0d0) then
               call refresh_born_cache()
                      projection_scale=0d0
                      projection_scale(:,1:nexternal-1)=p_born_norad
                      call set_alphaS(projection_scale)
               call sborn_amp_frame(p_born_norad,norad_amp2,
     $              coll_jamp2,coll_amp_split,coll_amp_split_cnt,
     $              wgt_coll,coll_ans_cnt,coll_saveamp)
                      call set_alphaS(p)
            endif
            call include_multichannel_enhance_buffered(2,born_amp2,ev_amp2,
     $           norad_amp2)
               storeCalculatedBorn=calculatedBorn
               p_born_used(:,:) = p_born(:,:)
               call refresh_born_cache()
               call sborn_amp_frame(p_born_coll,coll_amp2,coll_jamp2,coll_amp_split
     $                    ,coll_amp_split_cnt,wgt_coll,coll_ans_cnt,coll_saveamp)
               call refresh_born_cache()
               call sborn_amp_frame(p_born,born_amp2,born_jamp2,born_amp_split
     $                    ,born_amp_split_cnt,wgt_born,born_ans_cnt,born_saveamp)
c sreal_store_buffered takes the real matrix element as an input: evaluate it.
               if(timing_sampled)call timing_enter(timing_real)
               call smatrix_real_amp_frame(p,real_amp_split,fx_ev)
               if(timing_sampled)call timing_leave(timing_real)
               call sreal_store_buffered(p,xi_i_fks_ev,y_ij_fks_ev,fx_ev,
     $              ret_amp_split,real_amp_split,born_amp_split,
     $              born_ans_cnt,born_amp_split_cnt,born_saveamp
     $              ,coll_amp_split,coll_ans_cnt,coll_amp_split_cnt,coll_saveamp)
            call compute_real_emission_buffered(p,1d0,ret_amp_split,fx_ev)
         endif
      enddo
      
 12   continue
c Include PDFs and alpha_S and reweight to include the uncertainties
      call include_PDF_and_alphas

c Include the bias weight specified in the bias_weight_function
      call include_bias_wgt
      call fill_mint_function(f)

c Drop the point if one of its weights is not finite. It counts as a
c point outside the cuts, so that a channel in which no point survives
c stops the run instead of contributing zero.
      call reject_nonfinite_point(f,rejected)
      if (rejected) then
         pass_cuts_check=.false.
         if (real_channel_type.ne.1) call fill_MC_integer(
     $        max(ini_fin_fks(ichan),1),iran_picked,0d0)
         return
      endif
c Fit the virtual surrogate after the PDF and bias factors are included.
      call virt_surrogate_fit_point

      if (doreweight) then
         if (do_rwgt_scale) call reweight_scale
         if (do_rwgt_pdf) call reweight_pdf
      endif
      
      if (pineappl) then
         if (sum) then
            write (*,*) 'ERROR: PineAPPL only possible '/
     &           /'with MC over FKS directories',pineappl,sum
            stop 1
         endif
         call fill_pineappl_weights(vegas_wgt)
      endif

c Importance sampling for FKS configurations
      if (real_channel_type.eq.1) then
c There is no sampled FKS integer in the hard contribution.
         continue
      elseif (sum) then
         call get_wgt_nbody(sig)
         call fill_MC_integer(max(ini_fin_fks(ichan),1),iran_picked
     $        ,abs(sig))
      else
         call get_wgt_no_nbody(sig)
         call fill_MC_integer(max(ini_fin_fks(ichan),1),iran_picked
     $        ,abs(sig)*vol)
      endif

c Finalize PS point
      call fill_plots
      return
      end

      subroutine reject_nonfinite_point(f,rejected)
c A partial subtraction is not valid. When a contribution to the point
c (see add_wgt), a weight including PDFs, alpha_S and bias, or a virtual
c weight for MINT is NaN or infinite, drop the complete point: it counts
c as zero in the integral 'f' and may not enter the grids, the fits and
c the analysis. This is the treatment of the NLO+PS driver. A grouped
c process calls this for each physical Born class: the classes are
c complete subtractions, independent of each other.
      use mc_born_types, only: born_is_finite
      use weight_lines
      use mint_module
      implicit none
      double precision f(nintegrals)
      logical rejected
      integer i
      integer(8) next_report
      data next_report/10/
      save next_report
      double precision virtual_over_born
      common/c_vob/virtual_over_born

      rejected=nonfinite_contribution.or..not.all(born_is_finite(f))
      if (rejected.or.icontr.gt.0)
     $     contributing_points=contributing_points+1
      if (.not.rejected) return

      if (.not.nonfinite_contribution) then
c All the contributions were finite before the PDFs and the bias.
         nonfinite_type=0
         nonfinite_sector=0
         nonfinite_history=0
         do i=1,icontr
            if (born_is_finite(wgts(1,i))) cycle
            nonfinite_type=itype(i)
            nonfinite_sector=nFKS(i)
            nonfinite_history=native_ids(3,i)
            exit
         enddo
      endif
      rejected_nonfinite_points=rejected_nonfinite_points+1
      if (rejected_nonfinite_points.eq.1) first_nonfinite=
     $     (/nonfinite_type,nonfinite_sector,nonfinite_history/)
c Report the first five points, then one point per decade.
      if (rejected_nonfinite_points.le.5.or.
     $     rejected_nonfinite_points.eq.next_report) then
         write(*,*) 'Rejecting phase-space point: nonfinite weight',
     $        '; count =',rejected_nonfinite_points
         write(*,*) 'Contribution type, sector, native history:',
     $        nonfinite_type,nonfinite_sector,nonfinite_history
         if (rejected_nonfinite_points.eq.next_report)
     $        next_report=10*next_report
      endif

      call vs_begin_point
      icontr=0
      virt_wgt_mint=0d0
      born_wgt_mint=0d0
      virtual_over_born=0d0
      f=0d0
      return
      end

      subroutine finalize_fixed_order_born_class(vegas_wgt,f,sig,
     $     rejected)
c Apply PDFs, reweighting and analysis to one physical Born class. Keeping
c this local is needed because virtual-trick weights have no flavour index
c and must receive exactly one luminosity.
      use weight_lines
      use extra_weights
      use mint_module
      implicit none
      include 'nexternal.inc'
      include 'run.inc'
      double precision vegas_wgt,f(nintegrals),sig
      logical rejected
      logical pineappl
      common /for_pineappl/ pineappl

      call include_PDF_and_alphas
      call include_bias_wgt
      call fill_mint_function(f)
      call reject_nonfinite_point(f,rejected)
      if (rejected) then
         sig=0d0
         return
      endif

      if (doreweight) then
         if (do_rwgt_scale) call reweight_scale
         if (do_rwgt_pdf) call reweight_pdf
      endif

      if (pineappl) call fill_pineappl_weights(vegas_wgt)
      call get_wgt_no_nbody(sig)
      call fill_plots
      return
      end


      subroutine fo_setup_fks_maps()
c The FKS-sector maps sampled by sigint and by its prefetch pass.
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      integer ini_fin_fks_map(0:2,0:fks_configs)
      integer physical_fks_group_count(0:2)
      integer physical_fks_group_size(fks_configs,0:2)
      integer physical_fks_group_offset(fks_configs,0:2)
      integer physical_fks_members(fks_configs,0:2)
      common /c_fo_fks_maps/ini_fin_fks_map,physical_fks_group_count,
     $     physical_fks_group_size,physical_fks_group_offset,
     $     physical_fks_members
      logical firsttime
      data firsttime/.true./
      save firsttime
      if (.not.firsttime) return
      firsttime=.false.
      call setup_ini_fin_fks_map(ini_fin_fks_map)
      if (HAS_PHYSICAL_FKS_CLASSES) then
         call setup_physical_fks_map(physical_fks_group_count,
     $        physical_fks_group_size,physical_fks_group_offset,
     $        physical_fks_members)
      endif
      write (*,*) 'initial-final FKS maps:'
      write (*,*) 0 ,':',ini_fin_fks_map(0,:)
      write (*,*) 1 ,':',ini_fin_fks_map(1,:)
      write (*,*) 2 ,':',ini_fin_fks_map(2,:)
      end


      subroutine fo_real_kinematics(iFKS,grouped,jac,x,vegas_wgt,
     $     phase_space,p,valid,passcuts_nbody,passcuts_coll,
     $     passcuts_n1body)
c The real-emission kinematics and cuts of FKS configuration iFKS, used
c by sigint and by its prefetch pass (fo_prefetch_draw), so that both
c reach the real matrix element with the same momenta. In a cohort, sigint
c restores the phase-space point its prefetch pass generated
c (fo_kinematics_reuse) in the way MC@NLO restores its outer point after
c the native histories (driver_mintMC.f): channel, then point. The cuts,
c prefactors and frames are computed again.
      use fks_phase_space_data, only: p1_cnt,p_born
      use fks_phase_space, only: fks_phase_space_point,
     $     generate_real_phase_space,initialize_fks_phase_space,
     $     restore_fks_phase_space
      use mint_module, only: iconfig
      use fo_kinematics_reuse, only: kin_mode,kin_record,kin_replay,
     $     fo_kin_fetch,fo_kin_store
      implicit none
      include 'nexternal.inc'
      include 'run.inc'
      integer iFKS,izero,ione,mohdr,dum
      parameter (izero=0,ione=1,mohdr=-100)
      logical grouped,valid,passcuts_nbody,passcuts_coll,
     $     passcuts_n1body
      double precision jac,x(99),vegas_wgt,p(0:3,nexternal),rwgt
      type(fks_phase_space_point) phase_space
      double precision jac_in,x_in(99)
      logical reused
      logical passcuts
      external passcuts
      integer nndim
      common/tosigint/nndim
      logical use_evpr
      common /to_use_evpr/use_evpr
      call update_fks_dir_FO(iFKS)
      reused=.false.
      if (kin_mode.eq.kin_replay) reused=fo_kin_fetch(iFKS,iconfig,
     $     nndim,x,jac,phase_space)
      if (reused) then
         call initialize_fks_phase_space(iconfig)
         call restore_fks_phase_space(phase_space)
      else
         jac_in=jac
         x_in=x
         call generate_real_phase_space(nndim,iconfig,jac,x,phase_space)
         if (kin_mode.eq.kin_record) call fo_kin_store(iFKS,iconfig,
     $        nndim,x_in,jac_in,jac,phase_space)
      endif
      p=phase_space%p
      valid=p_born(0,1).ge.0d0
      passcuts_nbody=.false.
      passcuts_coll=.false.
      passcuts_n1body=.false.
      if (.not.valid) return
      if (.not.grouped) call init_process_module_n1body_wrapper(dum)
      call compute_prefactors_n1body(vegas_wgt,jac)
      call set_cms_stuff(izero)
c Reset the clustering cache: it compares momenta only, and the rows of a
c grouped output cluster in different ways at the same momenta.
      if (ickkw.eq.3) call set_FxFx_scale(0,p)
      if (ickkw.eq.3) call set_FxFx_scale(2,p1_cnt(0,1,0))
      passcuts_nbody=passcuts(p1_cnt(0,1,0),rwgt)
c Needed for the mapping without event projection
      call set_cms_stuff(ione)
      passcuts_coll=(use_evpr.and.passcuts_nbody).or.
     $     passcuts(p1_cnt(0,1,1),rwgt)
      call set_cms_stuff(mohdr)
      if (ickkw.eq.3) call set_FxFx_scale(3,p)
      passcuts_n1body=passcuts(p,rwgt)
      end


      subroutine fo_real_event_scale(p,grouped)
c The frame and couplings at which sigint and its prefetch pass evaluate
c the real matrix element of an event that passes the cuts.
      implicit none
      include 'nexternal.inc'
      include 'run.inc'
      integer mohdr
      parameter (mohdr=-100)
      logical grouped
      double precision p(0:3,nexternal)
      call set_cms_stuff(mohdr)
      if (ickkw.eq.3) call set_FxFx_scale(-3,p)
      call set_alphaS(p)
      end


      subroutine fo_real_prefetch_hook(stage,lane,x,vol)
c The stages of a fixed-order cohort (mint_module evaluate_fo_cohorts)
c and the real prefetch of the MadMatrix bridge, mode 2 of
c mg7_fo_real_prefetch_mode (dev/notes/nlo_flavour_grouping_validation.md,
c Phase 3b). In mode 1 the draws are batched but only their FKS-sector
c picks are made in advance. In mode 2 sigint also reuses the real
c phase-space points of the prefetch pass (fo_kinematics_reuse).
      use mint_module
      use fo_kinematics_reuse, only: kin_mode,kin_lane,kin_off,
     $     kin_record,kin_replay,fo_kin_enabled,fo_kin_begin
      implicit none
      integer, intent(in) :: stage,lane
      double precision, intent(in) :: x(ndimmax),vol
      integer mode,mg7_fo_real_prefetch_mode
      external mg7_fo_real_prefetch_mode
      logical reuse
      integer*8 t0,t1,rate
c Time of the prefetch passes and of the batched real evaluations
      double precision fo_cohort_time(2)
      common /c_fo_cohort_time/fo_cohort_time
      mode=mg7_fo_real_prefetch_mode()
      reuse=mode.eq.2.and.fo_kin_enabled()
      if (stage.eq.fo_hook_begin) then
         call mg7_fo_real_prefetch_begin()
         call fo_kin_begin()
         call fo_virtual_begin()
      elseif (stage.eq.fo_hook_draw) then
         call system_clock(t0,rate)
c The random numbers of the draw's virtuals, prefetched or not
         call fo_virtual_draws(lane)
         if (mode.eq.2) call mg7_fo_real_prefetch_record(lane)
         if (reuse) then
            kin_mode=kin_record
            kin_lane=lane
         endif
         call fo_prefetch_draw(x,vol,mode.eq.2)
         kin_mode=kin_off
         kin_lane=0
         call mg7_fo_real_prefetch_record(0)
         call system_clock(t1)
         fo_cohort_time(1)=fo_cohort_time(1)+dble(t1-t0)/dble(rate)
      elseif (stage.eq.fo_hook_dispatch) then
         call system_clock(t0,rate)
         if (mode.eq.2) call mg7_fo_real_prefetch_dispatch()
c The virtuals, once the Borns their helicities are picked from are there
         if (mode.eq.2) call fo_virtual_prefetch_dispatch()
         call system_clock(t1)
         fo_cohort_time(2)=fo_cohort_time(2)+dble(t1-t0)/dble(rate)
      elseif (stage.eq.fo_hook_point) then
         call mg7_fo_real_prefetch_consume(lane)
         if (reuse) then
            kin_mode=kin_replay
            kin_lane=lane
         endif
      elseif (stage.eq.fo_hook_end) then
         call mg7_fo_real_prefetch_consume(0)
         kin_mode=kin_off
         kin_lane=0
      endif
      end


      subroutine fo_prefetch_draw(xx,vegas_wgt,collect)
c The prefetch pass of one draw: the FKS-sector pick of sigint and, if
c collect, every real matrix element sigint will evaluate for it, at the
c same momenta and couplings. The bridge records these requests instead
c of evaluating them. This repeats the selection of sigint (sum is always
c false there): a request it misses is evaluated by sigint as before, one
c it adds is wasted. The MadMatrix bridge counts both. The real phase
c space builds the same Born point when it has none. A real-channel job
c (real_channel_type 1) has no FKS-sector pick: its prefetch pass is
c compute_hard_real_channels in record mode.
c The Born requests of sigint are recorded in the same pass, for the
c MadMatrix NLO Born (mc_born_madmatrix, which keys them by momenta and
c flavour, not couplings): the n-body Born of each Born class (and its EW
c Sudakov amplitudes), then for
c each FKS configuration its Born at p_born and p_born_coll, and at the
c projected p_born_ev and p_born_norad of an event that passes the cuts.
c The colour- and charge-linked Borns of sigint are parts of the same
c library result.
      use fks_phase_space, only: fks_phase_space_point,
     $     draw_schannel_order
      use fks_phase_space_data, only: p_born,p_born_coll,p_born_ev,
     $     p_born_norad
      use mint_module
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'orders.inc'
      include 'timing_variables.inc'
      double precision xx(ndimmax),vegas_wgt
      logical collect
      double precision x(99),vol,jac,p(0:3,nexternal),
     $     real_amp_split(amp_split_size),fx_ev,born
      integer nFKS_sector,iran_picked,i,j,n,iFKS,nFKS_born
      logical grouped,valid,passcuts_nbody,passcuts_coll,
     $     passcuts_n1body
      type(fks_phase_space_point) phase_space
      integer ini_fin_fks_map(0:2,0:fks_configs)
      integer physical_fks_group_count(0:2)
      integer physical_fks_group_size(fks_configs,0:2)
      integer physical_fks_group_offset(fks_configs,0:2)
      integer physical_fks_members(fks_configs,0:2)
      common /c_fo_fks_maps/ini_fin_fks_map,physical_fks_group_count,
     $     physical_fks_group_size,physical_fks_group_offset,
     $     physical_fks_members
      integer ini_fin_fks(maxchannels)
      common/fks_channels/ini_fin_fks
      integer nndim
      common/tosigint/nndim
      integer real_channel_type
      common /c_real_channel_type/ real_channel_type
      character*4 abrv
      common /to_abrv/ abrv
      if (real_channel_type.eq.1) then
         if (.not.collect) return
         call update_vegas_x(xx,x)
         call compute_hard_real_channels(nndim,iconfig,x,p,vegas_wgt,
     $        .true.)
         return
      endif
      call fo_setup_fks_maps()
      nFKS_sector=ini_fin_fks(ichan)
      grouped=HAS_PHYSICAL_FKS_CLASSES
      if (grouped) then
         call fo_MC_integer(max(nFKS_sector,1),
     $        physical_fks_group_count(nFKS_sector),iran_picked,vol)
         n=physical_fks_group_size(iran_picked,nFKS_sector)
      else
         call fo_MC_integer(max(nFKS_sector,1),
     $        ini_fin_fks_map(nFKS_sector,0),iran_picked,vol)
         n=1
      endif
c The order of the s-channel masses, whether the requests are recorded or
c not. It stays with the draw, so that sigint samples the same Born.
      call draw_schannel_order(iconfig)
      if (.not.collect) return
      call update_vegas_x(xx,x)
      if (abrv.ne.'real') then
         if (grouped) then
            do i=1,NBORN_FLAVOR_CONFIGS
               call fo_prefetch_born_nbody(BORN_FKS_CONFIG_D(i),i,x,
     $              vegas_wgt)
            enddo
         else
            call get_born_nFKSprocess(
     $           ini_fin_fks_map(nFKS_sector,iran_picked),nFKS_born)
            call fo_prefetch_born_nbody(nFKS_born,1,x,vegas_wgt)
         endif
      endif
c sigint has no n+1-body contributions either (the other modes without
c them have no prefetch pass)
      if (abrv.eq.'bosk') return
      phase_space%born%valid=.false.
c Every FKS configuration of the picked group, whatever its Born class
      do j=1,n
         if (grouped) then
            i=physical_fks_group_offset(iran_picked,nFKS_sector)+j
            iFKS=physical_fks_members(i,nFKS_sector)
         else
            iFKS=ini_fin_fks_map(nFKS_sector,iran_picked)
         endif
         jac=1d0/vol
         call fo_real_kinematics(iFKS,grouped,jac,x,vegas_wgt,
     $        phase_space,p,valid,passcuts_nbody,passcuts_coll,
     $        passcuts_n1body)
         if (.not.valid) cycle
         if (passcuts_n1body.or.(abrv.ne.'real'.and.
     $        (passcuts_nbody.or.passcuts_coll))) then
            call sborn_frame(p_born,born)
            call sborn_frame(p_born_coll,born)
         endif
         if (.not.passcuts_n1body) cycle
         if (p_born_ev(0,1).gt.0d0) call sborn_frame(p_born_ev,born)
         if (p_born_norad(0,1).gt.0d0)
     $        call sborn_frame(p_born_norad,born)
         call fo_real_event_scale(p,grouped)
         if(timing_sampled)call timing_enter(timing_real)
         call smatrix_real_amp_frame(p,real_amp_split,fx_ev)
         if(timing_sampled)call timing_leave(timing_real)
      enddo
      end


      subroutine fo_prefetch_born_nbody(nFKS_born,iclass,x,vegas_wgt)
c The n-body Born request of sigint for the Born of FKS configuration
c nFKS_born, at the Born point it generates for it (its own phase-space
c point: the real phase space of the prefetch pass builds its own Born).
c Its virtual too, if sigint evaluates it (bornsoftvirtual_buffered, with
c the uniform of Born class iclass): its request is made after the Born
c dispatch (fo_virtual_prefetch_dispatch).
      use fks_phase_space, only: fks_phase_space_point,
     $     generate_born_contribution
      use fks_phase_space_data, only: p1_cnt,p_born
      use mint_module, only: iconfig,ichan,virtual_fraction,
     $     virtual_class
      implicit none
      include 'nexternal.inc'
      include 'run.inc'
      integer nFKS_born,iclass,izero
      parameter (izero=0)
      include 'genps.inc'
      include 'born_nhel.inc'
      include 'has_ewsudakov.inc'
      double precision x(99),vegas_wgt,jac,rwgt,born
      double precision virtual_decision_uniform
      external virtual_decision_uniform
      logical fo_virtual_prefetch_on
      external fo_virtual_prefetch_on
      double complex saveamp(ngraphs,max_bhel)
      type(fks_phase_space_point) phase_space
      logical passcuts
      external passcuts
      integer nndim
      common/tosigint/nndim
      integer sud_mod
      common /to_sud_mod/sud_mod
      character*4 abrv
      common /to_abrv/ abrv
      call update_fks_dir_FO(nFKS_born)
      jac=1d0
      call generate_born_contribution(nndim,iconfig,jac,x,phase_space)
      if (p_born(0,1).lt.0d0) return
      call compute_prefactors_nbody(vegas_wgt)
      call set_cms_stuff(izero)
      if (ickkw.eq.3) call set_FxFx_scale(1,p1_cnt(0,1,0))
      if (.not.passcuts(p1_cnt(0,1,0),rwgt)) return
      call sborn_frame(p_born,born)
c The virtual of bornsoftvirtual_buffered, with its decision, at the scale
c and coupling of sigint (set_alphaS)
      if (abrv.ne.'born'.and.abrv.ne.'bosk'.and.
     $     fo_virtual_prefetch_on()) then
         virtual_class=iclass
         if ((virtual_decision_uniform().le.virtual_fraction(ichan).and.
     $        abrv(1:3).ne.'nov').or.abrv(1:4).eq.'virt') then
            call set_alphaS(p1_cnt(0,1,0))
            call fo_virtual_request(nFKS_born,iclass,p_born)
         endif
      endif
c The EW Sudakov amplitudes at the same point (compute_ewsudakov_buffered):
c one evaluation gives both values of sud_mod
      if (has_ewsudakov.and.abrv.ne.'born'.and.abrv.ne.'bovi'.and.
     $     abrv(1:2).ne.'vi') then
         sud_mod=0
         call sudakov_wrapper_frame(p_born,saveamp)
      endif
      end

      module fo_virtual_prefetch
c The virtuals of a fixed-order cohort (Phase 3d, step 5,
c dev/notes/nlo_madmatrix_virtual_phase3d.md): the prefetch pass of each
c draw lists the virtuals its integrand will evaluate (fo_virtual_request),
c with the state BinothLHA.f reads (the Born point, its FKS configuration,
c g, the Ellis-Sexton scale and the scale of the model's UPDATE_AS_PARAM,
c which sets what a running model's virtual reads: GOTHER and the extra
c scale of running.py); after the Born dispatch, the record pass
c (fo_virtual_prefetch_dispatch) calls the integrand's binothlha_amp_frame
c for each, which picks its helicity from the Born and records its call of
c the virtual (mc_virtual_madmatrix) instead of making it.
      implicit none
      private
      integer, public :: nvirtuals=0
      integer, allocatable, public :: v_lane(:),v_class(:),v_fks(:)
      double precision, allocatable, public :: v_p(:,:,:),v_g(:),
     $     v_qes2(:),v_scale(:)
      integer*8, public :: n_virtual_requests=0
      public :: fo_virtual_reserve
      contains
      subroutine fo_virtual_reserve(n,npar)
      integer n,npar,capacity
      integer, allocatable :: i1(:)
      double precision, allocatable :: r1(:),p3(:,:,:)
      capacity=0
      if (allocated(v_lane)) capacity=size(v_lane)
      if (n.le.capacity) return
      capacity=max(64,2*capacity,n)
      allocate(p3(0:3,npar,capacity))
      if (nvirtuals.gt.0) p3(:,:,:nvirtuals)=v_p(:,:,:nvirtuals)
      call move_alloc(p3,v_p)
      allocate(i1(capacity))
      if (nvirtuals.gt.0) i1(:nvirtuals)=v_lane(:nvirtuals)
      call move_alloc(i1,v_lane)
      allocate(i1(capacity))
      if (nvirtuals.gt.0) i1(:nvirtuals)=v_class(:nvirtuals)
      call move_alloc(i1,v_class)
      allocate(i1(capacity))
      if (nvirtuals.gt.0) i1(:nvirtuals)=v_fks(:nvirtuals)
      call move_alloc(i1,v_fks)
      allocate(r1(capacity))
      if (nvirtuals.gt.0) r1(:nvirtuals)=v_g(:nvirtuals)
      call move_alloc(r1,v_g)
      allocate(r1(capacity))
      if (nvirtuals.gt.0) r1(:nvirtuals)=v_qes2(:nvirtuals)
      call move_alloc(r1,v_qes2)
      allocate(r1(capacity))
      if (nvirtuals.gt.0) r1(:nvirtuals)=v_scale(:nvirtuals)
      call move_alloc(r1,v_scale)
      end subroutine fo_virtual_reserve
      end module fo_virtual_prefetch


      logical function fo_virtual_prefetch_on()
c The virtuals of a cohort are prefetched with its reals (mode 2 of
c mg7_fo_real_prefetch_mode), unless MG7_FO_VIRTUAL_PREFETCH is 0 or off
c (the check that the prefetch changes no result) or the P directory has
c no C++ virtual
      implicit none
      integer state,length,status,mg7_fo_real_prefetch_mode
      external mg7_fo_real_prefetch_mode
      logical virtual_prefetchable
      external virtual_prefetchable
      character(len=16) value
      save state
      data state/-1/
      if (state.lt.0) then
         state=0
         if (mg7_fo_real_prefetch_mode().eq.2) state=1
         call get_environment_variable('MG7_FO_VIRTUAL_PREFETCH',value,
     $        length,status)
         if (status.eq.0.and.(trim(value).eq.'0'.or.
     $        trim(value).eq.'off')) state=0
c nor without a C++ virtual (BinothLHA_user.f, BinothLHA_OLP.f)
         if (.not.virtual_prefetchable()) state=0
      endif
      fo_virtual_prefetch_on=state.eq.1
      end


      subroutine fo_virtual_draws(lane)
c The uniforms of the virtuals of draw lane (mint_module draw_virtual_uniforms):
c a pair per Born class whose virtual sigint may evaluate
      use mint_module, only: draw_virtual_uniforms
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      integer lane
      character*4 abrv
      common /to_abrv/ abrv
      integer real_channel_type
      common /c_real_channel_type/ real_channel_type
      if (real_channel_type.eq.1.or.abrv.eq.'real'.or.abrv.eq.'born'
     $     .or.abrv.eq.'bosk') return
      if (HAS_PHYSICAL_FKS_CLASSES) then
         call draw_virtual_uniforms(lane,NBORN_FLAVOR_CONFIGS)
      else
         call draw_virtual_uniforms(lane,1)
      endif
      end


      subroutine fo_virtual_report()
c The virtuals the prefetch passes listed, and those the record passes left
c to the integrand (the set-up of the run or of a flavour, BinothLHA.f);
c mc_virtual_madmatrix reports what became of the requests
      use fo_virtual_prefetch, only: n_virtual_requests
      use mint_module, only: virtual_setup_calls
      implicit none
      if (n_virtual_requests.eq.0) return
      write (*,'(a,i0,a,i0)') 'Fixed-order virtual prefetch: listed ',
     $     n_virtual_requests,', left to the integrand (set-up) ',
     $     virtual_setup_calls
      end


      subroutine fo_virtual_begin()
      use fo_virtual_prefetch, only: nvirtuals
      implicit none
      nvirtuals=0
      end


      subroutine fo_virtual_request(nFKS_born,iclass,p_born)
c A virtual of the prefetch pass of the cohort's current lane
      use fo_virtual_prefetch
      use mint_module, only: fo_cohort_lane
      implicit none
      include 'nexternal.inc'
      include 'coupl.inc'
      integer nFKS_born,iclass
      double precision p_born(0:3,nexternal-1)
      double precision qes2
      common /coupl_es/ qes2
      double precision model_scale
      common /model_scale/ model_scale
      call fo_virtual_reserve(nvirtuals+1,nexternal-1)
      nvirtuals=nvirtuals+1
      v_lane(nvirtuals)=fo_cohort_lane
      v_class(nvirtuals)=iclass
      v_fks(nvirtuals)=nFKS_born
      v_p(:,:,nvirtuals)=p_born
      v_g(nvirtuals)=g
      v_qes2(nvirtuals)=qes2
      v_scale(nvirtuals)=model_scale
      n_virtual_requests=n_virtual_requests+1
      end


      subroutine fo_virtual_prefetch_dispatch()
c The record pass of the cohort's virtuals: for each, the call of
c bornsoftvirtual_buffered (binothlha_amp_frame) in the state it will have
c there, with the uniforms of its draw, records its request of the virtual
c (mc_virtual_madmatrix). The first virtual of the integrand evaluates them.
      use fo_virtual_prefetch
      use mint_module, only: virtual_lane,virtual_class,
     $     virtual_record_pass
      implicit none
      include 'nexternal.inc'
      include 'coupl.inc'
      include 'genps.inc'
      include 'orders.inc'
      include 'born_nhel.inc'
      include 'timing_variables.inc'
      double precision qes2
      common /coupl_es/ qes2
      double precision model_scale
      common /model_scale/ model_scale
      double precision born_wgt,virt_wgt,ret_amp_split(amp_split_size),
     $     finite(amp_split_size)
      double complex ret_saveamp(ngraphs,max_bhel),
     $     ret_amp_split_cnt(amp_split_size,2,nsplitorders)
      integer i
      if (nvirtuals.eq.0) return
      if(timing_sampled)call timing_enter(timing_virtual)
      virtual_record_pass=.true.
      do i=1,nvirtuals
         call update_fks_dir_FO(v_fks(i))
c the model's parameters at the scale of the request (set_ren_scale): a
c running model's GOTHER and extra scale are not those of the last lane
         if (v_g(i).ne.g.or.v_scale(i).ne.model_scale) then
            g=v_g(i)
            model_scale=v_scale(i)
            call update_as_param()
         endif
         qes2=v_qes2(i)
         virtual_lane=v_lane(i)
         virtual_class=v_class(i)
         born_wgt=0d0
         ret_amp_split=0d0
         ret_saveamp=(0d0,0d0)
         ret_amp_split_cnt=(0d0,0d0)
         call binothlha_amp_frame(v_p(:,:,i),born_wgt,virt_wgt,
     $        ret_amp_split,ret_saveamp,finite,ret_amp_split_cnt)
      enddo
      virtual_record_pass=.false.
      virtual_lane=0
      nvirtuals=0
      if(timing_sampled)call timing_leave(timing_virtual)
      end


      subroutine update_fks_dir_FO(nFKS)
c Fixed-order variant of update_fks_dir: unlike the version in
c driver_vec.f (used by the multi-event interface), setfksfactor is
c called with .false. here.
      implicit none
      include 'run.inc'
      integer nFKS
      integer              nFKSprocess
      common/c_nFKSprocess/nFKSprocess
      nFKSprocess=nFKS
      call fks_inc_chooser()
      call leshouche_inc_chooser()
      call setcuts
      call setfksfactor(.false.)
      return
      end
      
      subroutine setup_ini_fin_FKS_map(ini_fin_FKS_map)
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      integer ini_fin_FKS_map(0:2,0:fks_configs),iFKS
      ini_fin_FKS_map(0,0)=0
      ini_fin_FKS_map(1,0)=0
      ini_fin_FKS_map(2,0)=0
      do iFKS=1,fks_integrated
         ini_fin_FKS_map(0,0)=ini_fin_FKS_map(0,0)+1
         ini_fin_FKS_map(0,ini_fin_FKS_map(0,0))=iFKS
         if (fks_j_d(iFKS).le.nincoming .and.
     $       fks_j_d(iFKS).gt.0) then
            ini_fin_FKS_map(2,0)=ini_fin_FKS_map(2,0)+1
            ini_fin_FKS_map(2,ini_fin_FKS_map(2,0))=iFKS
         elseif (fks_j_d(iFKS).gt.nincoming .and.
     $           fks_j_d(iFKS).le.nexternal) then
            ini_fin_FKS_map(1,0)=ini_fin_FKS_map(1,0)+1
            ini_fin_FKS_map(1,ini_fin_FKS_map(1,0))=iFKS
         else
            write (*,*) 'ERROR in setup_ini_fin_FKS_map',fks_j_d(iFKS)
     $           ,nincoming,iFKS
            stop 1
         endif
      enddo
      return
      end

      subroutine setup_physical_fks_map(group_count,group_size,
     $     group_offset,members)
c Collapse physical FKS rows onto the topology that generated them. Keep a
c linear compressed list per initial/final sector: each group's offset and
c size select its contiguous range in members. This avoids storage quadratic
c in the number of physical FKS rows.
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      integer group_count(0:2),group_size(fks_configs,0:2)
      integer group_offset(fks_configs,0:2),members(fks_configs,0:2)
      integer sector,iFKS,igroup,imember,existing_fks,born_class,iborn
      integer topology,topology_group(fks_configs)
      integer group_fill(fks_configs)
      logical belongs,born_class_exists(fks_configs)

      group_count=0
      group_size=0
      group_offset=0
      members=0
      born_class_exists=.false.
      do iborn=1,NBORN_FLAVOR_CONFIGS
         existing_fks=BORN_FKS_CONFIG_D(iborn)
         born_class=BORN_FLAVOR_INDEX_D(existing_fks)
         if (born_class.lt.1.or.born_class.gt.fks_configs) then
            write (*,*) 'Invalid Born flavor class',born_class,
     $           existing_fks
            stop 1
         endif
         born_class_exists(born_class)=.true.
      enddo
      do sector=0,2
         topology_group=0
         do iFKS=1,FKS_INTEGRATED
            belongs=sector.eq.0 .or.
     $           (sector.eq.1.and.FKS_J_D(iFKS).gt.nincoming) .or.
     $           (sector.eq.2.and.FKS_J_D(iFKS).le.nincoming)
            if (.not.belongs) cycle

            topology=FKS_TOPOLOGY_D(iFKS)
            if (topology.lt.1.or.topology.gt.fks_configs) then
               write (*,*) 'Invalid FKS topology',topology,iFKS
               stop 1
            endif
            igroup=topology_group(topology)
            if (igroup.eq.0) then
               group_count(sector)=group_count(sector)+1
               igroup=group_count(sector)
               topology_group(topology)=igroup
            endif

            born_class=BORN_FLAVOR_INDEX_D(iFKS)
            if (born_class.lt.1.or.born_class.gt.fks_configs) then
               write (*,*) 'Invalid Born flavor class for FKS row',
     $              iFKS,born_class
               stop 1
            endif
            if (.not.born_class_exists(born_class)) then
               write (*,*) 'No Born representative for FKS row',
     $              iFKS,born_class
               stop 1
            endif
            group_size(igroup,sector)=group_size(igroup,sector)+1
         enddo

         if (group_count(sector).eq.0) cycle
         do igroup=2,group_count(sector)
            group_offset(igroup,sector)=
     $           group_offset(igroup-1,sector)+
     $           group_size(igroup-1,sector)
         enddo
         group_fill=0
         do iFKS=1,FKS_INTEGRATED
            belongs=sector.eq.0 .or.
     $           (sector.eq.1.and.FKS_J_D(iFKS).gt.nincoming) .or.
     $           (sector.eq.2.and.FKS_J_D(iFKS).le.nincoming)
            if (.not.belongs) cycle
            igroup=topology_group(FKS_TOPOLOGY_D(iFKS))
            group_fill(igroup)=group_fill(igroup)+1
            imember=group_offset(igroup,sector)+group_fill(igroup)
            members(imember,sector)=iFKS
         enddo

         write (*,*) 'Physical FKS topology map for sector',sector
         do igroup=1,group_count(sector)
            write (*,*) igroup,'-->',
     $           (members(group_offset(igroup,sector)+imember,sector),
     $            imember=1,group_size(igroup,sector))
         enddo
      enddo
      return
      end


      subroutine update_vegas_x(xx,x)
      use mint_module
      implicit none
      integer i
      double precision xx(ndimmax),x(99),ran2
      external ran2
      integer         nndim
      common/tosigint/nndim
      character*4      abrv
      common /to_abrv/ abrv
      do i=1,99
         if (abrv.eq.'born'.or.abrv(1:2).eq.'vi') then
            if(i.le.nndim-3)then
               x(i)=xx(i)
            elseif(i.le.nndim) then
               x(i)=ran2()      ! Choose them flat when not including real-emision
            else
               x(i)=0.d0
            endif
         else
            if(i.le.nndim)then
               x(i)=xx(i)
            else
               x(i)=0.d0
            endif
         endif
      enddo
      return
      end

c
      subroutine get_user_params(ncall,nitmax,irestart)
c**********************************************************************
c     Routine to get user specified parameters for run
c**********************************************************************
      use mint_module
      implicit none
c
c     Constants
c
      include 'genps.inc'
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'run.inc'
      include 'orders.inc'
      include 'real_channels.inc'
c
c     Arguments
c
      integer ncall,nitmax
c
c     Local
c
      integer i,kchan
      double precision dconfig(maxchannels)
c
c     Global
c
      integer ini_fin_fks(maxchannels)
      common /fks_channels/ini_fin_fks
      integer real_channel_type
      common /c_real_channel_type/ real_channel_type
      integer           isum_hel
      logical                   multi_channel
      common/to_matrix/isum_hel, multi_channel
      integer           use_cut
      common /to_weight/use_cut

      integer        lbw(0:nexternal)  !Use of B.W.
      common /to_BW/ lbw

      character*5 abrvinput
      character*4 abrv
      common /to_abrv/ abrv

      logical nbody
      common/cnbody/nbody

      include 'has_ewsudakov.inc'

c
c To convert diagram number to configuration
c
      double precision pmass(-nexternal:0,lmaxconfigs,0:fks_configs)
      double precision pwidth(-nexternal:0,lmaxconfigs,0:fks_configs)
      integer iforest(2,-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer sprop(-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer tprid(-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer mapconfig(0:lmaxconfigs,0:fks_configs)
      common /c_configurations/pmass,pwidth,iforest,sprop,tprid
     $     ,mapconfig
c
c Vegas stuff
c
      integer irestart

      logical unwgt
      double precision evtsgn
      common /c_unwgt/evtsgn,unwgt
      logical fillh
      integer mc_hel,ihel
      double precision volh
      common/mc_int2/volh,mc_hel,ihel,fillh
      integer random_offset_split
      common /c_random_offset_split/ random_offset_split
      logical done
      character*4096 buffer
      integer fo_vector_size
      common /c_fo_vector_size/fo_vector_size
c-----
c  Begin Code
c-----
      unwgt=.false.
      fo_vector_size=1
      open (unit=83,file='input_app.txt',status='old')
      done=.false.
      nchans=0
      real_channel_type=0
      do while (.not. done)
         read(83,'(a)',err=222,end=222) buffer
         if (buffer(1:7).eq.'NPOINTS') then
            buffer=buffer(10:100)
            read(buffer,*) ncall
            write (*,*) 'Number of phase-space points per iteration:',ncall
         elseif(buffer(1:11).eq.'NITERATIONS') then
            read(buffer(14:),*) nitmax
            write (*,*) 'Maximum number of iterations is:',nitmax
         elseif(buffer(1:8).eq.'ACCURACY') then
            read(buffer(11:),*) accuracy
            write (*,*) 'Desired accuracy is:',accuracy
         elseif(buffer(1:10).eq.'ADAPT_GRID') then
            read(buffer(13:),*) use_cut
            write (*,*) 'Using adaptive grids:',use_cut
         elseif(buffer(1:12).eq.'MULTICHANNEL') then
            read(buffer(15:),*) i
            if (i.eq.1) then
               multi_channel=.true.
               write (*,*) 'Using Multi-channel integration'
            else
               multi_channel=.false.
               write (*,*) 'Not using Multi-channel integration'
            endif
         elseif(buffer(1:12).eq.'SUM_HELICITY') then
            read(buffer(15:),*) i
            if (nincoming.eq.1) then
               write (*,*) 'Sum over helicities in the virtuals'/
     $              /' for decay process'
               mc_hel=0
c Several virtual rows without a helicity filter for each of them in
c MadLoop (see HELFILTER_PER_VIRTUAL_FLAVOR): sum the helicities.
            elseif (i.eq.0.or.(N_VIRTUAL_FLAVOR_CONFIGS.gt.1.and.
     $          .not.HELFILTER_PER_VIRTUAL_FLAVOR)) then
               mc_hel=0
               write (*,*) 'Explicitly summing over helicities'/
     $              /' for the virtuals'
            else
               mc_hel=1
               write(*,*) 'Do MC over helicities for the virtuals'
            endif
            isum_hel=0
         elseif(buffer(1:6).eq.'NCHANS') then
            read(buffer(9:),*) nchans
            write (*,*) 'Number of channels to integrate together:'
     $           ,nchans
            if (nchans.gt.maxchannels) then
               write (*,*) 'Too many integration channels to be '/
     $              /'integrated together. Increase maxchannels',nchans
     $              ,maxchannels
               stop 1
            endif
         elseif(buffer(1:12).eq.'CHANNEL_TYPE') then
            read(buffer(15:),*) real_channel_type
            if (real_channel_type.ne.0.and.real_channel_type.ne.1) then
               write (*,*) 'Invalid CHANNEL_TYPE',real_channel_type
               stop 1
            endif
            if (real_channel_type.eq.1.and.
     $           .not.(real_channels_x0.gt.0d0.and.
     $                 real_channels_x0.lt.1d0)) then
               write (*,*) 'Hard channels require 0 < real_channels_x0 < 1'
               stop 1
            endif
         elseif(buffer(1:7).eq.'CHANNEL') then
            if (nchans.le.0) then
               write (*,*) '"NCHANS" missing in input files'/
     $              /' (still zero)',nchans
               stop
            endif
            read(buffer(10:),*) (dconfig(kchan),kchan=1,nchans)
            do kchan=1,nchans
               iconfigs(kchan) = int(dconfig(kchan))
               if (real_channel_type.eq.1) then
                  if (dconfig(kchan).ne.dble(iconfigs(kchan)).or.
     $                iconfigs(kchan).lt.1.or.
     $                iconfigs(kchan).gt.n_real_channels) then
                     write (*,*) 'Invalid hard channel',dconfig(kchan)
                     stop 1
                  endif
                  ini_fin_fks(kchan)=0
                  cycle
               endif
               if ( nint(dconfig(kchan)*10)-iconfigs(kchan)*10.eq.0 )
     $              then
                  ini_fin_fks(kchan)=0
               elseif ( nint(dconfig(kchan)*10)-iconfigs(kchan)*10.eq.1
     $                 ) then
                  ini_fin_fks(kchan)=1
               elseif ( nint(dconfig(kchan)*10)-iconfigs(kchan)*10.eq.2
     $                 ) then
                  ini_fin_fks(kchan)=2
               else
                  write (*,*) 'ERROR: invalid configuration number',dconfig
                  stop 1
               endif
               do i=1,mapconfig(0,0)
                  if (iconfigs(kchan).eq.mapconfig(i,0)) then
                     iconfigs(kchan)=i
                     exit
                  endif
               enddo
            enddo
            write(*,*) 'Running Configuration Number(s): '
     $           ,(iconfigs(kchan),kchan=1,nchans)
            write(*,*) 'initial-or-final',(ini_fin_fks(kchan),kchan=1,nchans)
         elseif(buffer(1:5).eq.'SPLIT') then
            read(buffer(8:),*) random_offset_split
            write (*,*) 'Splitting channel:',random_offset_split
         elseif(buffer(1:8).eq.'WGT_MULT') then
            read(buffer(11:),*) wgt_mult
            write (*,*) 'Weight multiplier:',wgt_mult
         elseif(buffer(1:8).eq.'RUN_MODE') then
            read(buffer(11:),*) abrvinput
            if(abrvinput(5:5).eq.'0')then
               nbody=.true.
            else
               nbody=.false.
            endif
            abrv=abrvinput(1:4)
            write (*,*) "doing the ",abrv," of this channel"
            if(nbody)then
               write (*,*) "integration Born/virtual with Sfunction=1"
            else
               write (*,*) "Normal integration (Sfunction != 1)"
            endif
         elseif(buffer(1:11).eq.'VECTOR_SIZE') then
            read(buffer(14:),*) fo_vector_size
            if (fo_vector_size.lt.1) then
               write (*,*) 'Invalid VECTOR_SIZE',fo_vector_size
               stop 1
            endif
            write (*,*) 'Vector size:',fo_vector_size
         elseif(buffer(1:7).eq.'RESTART') then
            read(buffer(10:),*) irestart
            if (irestart.eq.0) then
               write (*,*) 'RESTART: Fresh run'
            elseif(irestart.eq.-1) then
               write (*,*) 'RESTART: Use old grids, but refil plots'
            elseif(irestart.eq.1) then
               write (*,*) 'RESTART: continue with existing run'
            else
               write (*,*) 'RESTART:',irestart
            endif
         endif
         cycle
 222     done=.true.
      enddo
      close(83)
      if (real_channel_type.eq.1) then
         if (ickkw.ne.0.or.abrv.eq.'born'.or.abrv.eq.'bovi'.or.
     $       abrv.eq.'bosk'.or.abrv(1:2).eq.'vi') then
            write (*,*) 'Hard channels require an ordinary real NLO run'
            stop 1
         endif
      endif

      if (fks_integrated.eq.1) then
         if (pdg_type_d(1,fks_i_d(1)).eq.-21.and.abrv.ne.'born') then
C Two cases can occur
C   1) the process has been generated with the LOonly flav
C   2) the process has only virtual corrections, e.g. z > v v [QED]
C   3) the process has been generated in the sudakov Approximation
C the different cases can be distinguished by looking at the values
C  of AMP_SPLIT_SIZE, AMP_SPLIT_SIZE_BORN (if they are ==, it is 1))
C  and with the flag has_ewsudakov
           if (amp_split_size.eq.amp_split_size_born) then
             write (*,*) 'Process generated with [LOonly=QCD]. '/
     $           /'Setting abrv to "born".'
             abrv='born'
             if (ickkw.eq.3) then
               write (*,*) 'FxFx merging not possible with'/
     $              /' [LOonly=QCD] processes'
               stop 1
             endif
           else if (has_ewsudakov) then
             write (*,*) 'Process with sudakov approximation for EWcorr'/
     $           /'Setting abrv to "bosk".'
             abrv='bosk'
           else
             write (*,*) 'Process only with virtual corrections'/
     $           /'Setting abrv to "bovi".'
             abrv='bovi'
           endif
         endif
      endif
c
c     Here I want to set up with B.W. we map and which we don't
c
      lbw(0)=0
      end
c
      subroutine init_process_module_nbody_wrapper()
      use process_module
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'born_nhel.inc'
      integer colour(1:nexternal-1),i,get_color
      external get_color
      double precision mass(1:nexternal-1),get_mass_from_id
      external get_mass_from_id
      logical valid_dipole(1:nexternal-1,1:nexternal-1,1:max_bcol)
      integer idup(nexternal-1,maxproc)
      integer mothup(2,nexternal-1,maxproc)
      integer icolup(2,nexternal-1,max_bcol)
      include 'born_leshouche.inc'
      do i=1,nexternal-1
         mass(i)=get_mass_from_id(idup(i,1))
         colour(i)=get_color(idup(i,1))
      enddo
      valid_dipole=.false.
      call init_process_module_nbody(nexternal-1,mass,colour
     $     ,max_bcol,valid_dipole)
      
      end

      
      subroutine init_process_module_n1body_wrapper(dum)
c Keep the calling convention of the MC wrapper, which selects a Born flow.
      use process_module
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      integer colour(1:nexternal),i,get_color,dum
      double precision mass(1:nexternal),get_mass_from_id
      external get_color
      external get_mass_from_id
      logical valid_dipole(1:nexternal,1:nexternal)
      integer idup(nexternal,maxproc),mothup(2,nexternal,maxproc),
     &     dummy(2,nexternal,maxflow),niprocs
      common /c_leshouche_inc/idup,mothup,dummy,niprocs
      do i=1,nexternal
         mass(i)=get_mass_from_id(idup(i,1))
         colour(i)=get_color(idup(i,1))
      enddo
      valid_dipole=.false.
      call init_process_module_n1body(nexternal,mass,colour
     $     ,maxflow,valid_dipole)
      end

      subroutine compute_hard_real_channels(ndim,id,x,p,vegas_wgt,
     $     record)
c Finite real remainder of MadFKS (6.28). The full real phase space is
c partitioned by real diagram squares. The FKS sum is local to this
c Born subprocess: the same real process can belong to several Borns.
c With record, this is the prefetch pass of a fixed-order cohort
c (fo_prefetch_draw): the MadMatrix bridge records the real requests
c and returns zero, the partition is then uniform, and nothing is
c added. It makes every request sigint makes, at the same momenta and
c couplings; the sector requests of a draw whose fraction is zero in
c sigint stay unused.
      use fks_phase_space, only: generate_momenta_real_channels
      use fks_phase_space_data, only: xi_i_fks_ev,y_ij_fks_ev,
     $     p_i_fks_ev,p_i_fks_cnt,sqrtshat,shat
      use extra_weights
      use mint_module, only: pass_cuts_check
      use mc_born_types, only: born_is_finite
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'run.inc'
      include 'coupl.inc'
      include 'orders.inc'
      include 'fks_info.inc'
      include 'real_channels.inc'
      include 'real_matrix_weights.inc'
      integer ndim,id,ime,iflav,sector,i,j,k,iamp,orders(nsplitorders)
      integer ndiagrams,get_orders_tag
      double precision x(99),p(0:3,nexternal),vegas_wgt,jac
      double precision total,denom,fraction,softvar,hard,sij,wgt1
      double precision rwgt,real_channel_invariant,fks_Sij,raw_split(amp_split_size)
      double precision vi,vj
      integer ids(nexternal),ids_me(nexternal)
      logical passcuts,record
      external real_channel_invariant,fks_Sij,passcuts
      integer i_fks,j_fks
      common /fks_indices/ i_fks,j_fks
      integer fks_j_from_i(nexternal,0:nexternal)
     $     ,particle_type(nexternal),pdg_type(nexternal)
      common /c_fks_inc/ fks_j_from_i,particle_type,pdg_type
      double precision fkssymmetryfactor,fkssymmetryfactorBorn,
     $                 fkssymmetryfactorDeg
      integer ngluons,nquarks(-6:6),nphotons
      common /numberofparticles/ fkssymmetryfactor,fkssymmetryfactorBorn,
     $                 fkssymmetryfactorDeg,ngluons,nquarks,nphotons

      if (.not.record) call initialize_weight_analysis
      ime=real_channel_me(id)
      iflav=REAL_FLAVOR_INDEX_D(real_channel_fks(id))
      call update_fks_dir_FO(real_channel_fks(id))
      call generate_momenta_real_channels(ndim,real_channel_config(id),
     $     real_channel_fks(id),x,p,jac)
      if (jac.le.0d0.or.p(0,1).le.0d0) return
      call set_cms_stuff(-100)
      if (.not.passcuts(p,rwgt)) return
      if (.not.record) pass_cuts_check=.true.
c Exact soft/collinear endpoints have zero measure. Avoid evaluating
c a divergent raw matrix element there, including singular pairs owned
c by a different Born subprocess.
      do i=nincoming+1,nexternal
         if (p(0,i).le.0d0) return
         do j=1,fks_j_from_i(i,0)
            k=fks_j_from_i(i,j)
            if (real_channel_invariant(p,i,k).le.0d0) return
         enddo
      enddo
      call set_alphaS(p)
c Evaluate the real ME in the me_frame, as sreal does (polarised
c processes). The frame mask depends on i_fks: the diagram weights use
c the frame of the representative sector of this ME, which is the same
c for all its channels, so the partition is unchanged.
      get_real_diagram_weights=.true.
      call smatrix_real_frame(p,total)
      get_real_diagram_weights=.false.
      raw_split(1:amp_split_size)=amp_split(1:amp_split_size)
      call get_frame_mask_real(real_channel_fks(id),ids_me)
      denom=0d0
      ndiagrams=0
      do i=1,n_real_channels
         if (real_channel_me(i).ne.ime) cycle
         if (REAL_FLAVOR_INDEX_D(real_channel_fks(i)).ne.iflav) cycle
         ndiagrams=ndiagrams+1
c max(0d0,x) would hide a NaN: only skip the negative values.
         if (real_amp2(real_channel_diagram(i)).le.0d0) cycle
         denom=denom+real_amp2(real_channel_diagram(i))
      enddo
      if (denom.gt.0d0.and.born_is_finite(denom)) then
         fraction=max(0d0,real_amp2(real_channel_diagram(id)))/denom
      else
c A zero diagram sum can occur at an amplitude zero. A uniform
c partition also covers nonzero interference with vanishing weights,
c and lets a nonfinite matrix element reach the check in add_wgt.
         fraction=1d0/dble(ndiagrams)
      endif
      if (fraction.eq.0d0) return
      do sector=1,FKS_INTEGRATED
         if (real_sector_me(sector).ne.ime) cycle
         if (REAL_FLAVOR_INDEX_D(sector).ne.iflav) cycle
c In the prefetch pass only a sector whose me_frame differs from the
c last evaluated one can make a request: skip the others before their
c setup, which costs more than the batched matrix element. The mask
c depends on the sector alone, and ids_me changes only with a request,
c as in sigint.
         if (record) then
            call get_frame_mask_real(sector,ids)
            if (all(ids.eq.ids_me)) cycle
         endif
         call update_fks_dir_FO(sector)
         xi_i_fks_ev=2d0*p(0,i_fks)/sqrtshat
         vi=sqrt(sum(p(1:3,i_fks)**2))
         vj=sqrt(sum(p(1:3,j_fks)**2))
         if (vi.eq.0d0.or.vj.eq.0d0) cycle
         y_ij_fks_ev=sum(p(1:3,i_fks)*p(1:3,j_fks))/(vi*vj)
         y_ij_fks_ev=max(-1d0,min(1d0,y_ij_fks_ev))
         p_i_fks_ev(:)=p(:,i_fks)/xi_i_fks_ev
         do k=-2,2
            p_i_fks_cnt(:,k)=p(:,i_fks)/xi_i_fks_ev
         enddo
         softvar=2d0*real_channel_invariant(p,i_fks,j_fks)/shat
         if (softvar.le.0d0) cycle
         hard=softvar**2/(real_channels_x0**2+softvar**2)
         if (hard.eq.0d0) cycle
         sij=fks_Sij(p,i_fks,j_fks,xi_i_fks_ev,y_ij_fks_ev)
         if (sij.le.0d0) cycle
c A sector whose me_frame differs needs its own evaluation, as in the
c Born channels. Without me_frame all the masks agree: no extra call.
         call get_frame_mask_real(sector,ids)
         if (any(ids.ne.ids_me)) then
            call smatrix_real_frame(p,total)
            raw_split(1:amp_split_size)=amp_split(1:amp_split_size)
            ids_me=ids
         endif
         if (record) cycle
         do iamp=1,amp_split_size
            if (raw_split(iamp).eq.0d0) cycle
            call amp_split_pos_to_orders(iamp,orders)
            QCD_power=orders(qcd_pos)
            wgtcpower=0d0
            if (cpower_pos.gt.0) wgtcpower=dble(orders(cpower_pos))
            orders_tag=get_orders_tag(orders)
            amp_pos=iamp
            wgt1=raw_split(iamp)/g**QCD_power*jac*vegas_wgt*
     $           fkssymmetryfactor*sij*hard*fraction
            call add_wgt_buffered(1,orders,wgt1,0d0,0d0,0d0,total)
         enddo
      enddo
      return
      end

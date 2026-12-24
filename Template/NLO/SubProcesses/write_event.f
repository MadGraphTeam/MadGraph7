      subroutine finalize_event(xx,weight,lunlhe,putonshell,p_label)
      use fks_phase_space_data, only: ybst_til_tolab,p_born
      use fks_phase_space, only: fks_phase_space_point,generate_born_event,
     $     generate_momenta
      use mint_module
      use process_module
      use scale_module
      implicit none
      include 'nexternal.inc'
      include "genps.inc"
      logical Hevents
      common/SHevents/Hevents
      integer i,lunlhe,p_label
      real*8 xx(ndimmax),weight,evnt_wgt
      logical putonshell
      double precision wgt
      double precision x(99),p(0:3,nexternal),p_lab(0:3,nexternal)
     $     ,p_cms(0:3,nexternal)
      integer jpart(7,-nexternal+3:2*nexternal-3)
      double precision pb(0:4,-nexternal+3:2*nexternal-3)
      logical unwgt
      double precision evtsgn
      common /c_unwgt/evtsgn,unwgt
      integer npart
      double precision shower_scale_a(-nexternal+3:2
     $     *nexternal-3,-nexternal+3:2*nexternal-3)
      type(fks_phase_space_point) phase_space

      do i=1,99
        if(i.le.ndim)then
          x(i)=xx(i)
        else
          x(i)=-9d99
        endif
      enddo
      
      wgt=1d0
      evnt_wgt=evtsgn*weight
      if(.not.Hevents)then
c S events need the Born momenta and their beam frame only.
         call generate_born_event(ndim,iconfig,wgt,x,
     $        phase_space)
         p=phase_space%p
         p_lab=phase_space%p_lab
         p_cms=phase_space%p_cms
      else
c H events need real momenta.
         call generate_momenta(ndim,iconfig,wgt,x,p,p_lab,p_cms)
      endif
c
c Get all the info we need for writing the events.
c      
      if (Hevents) then
         call set_cms_stuff(-100)
      else
         call set_cms_stuff(0)
      endif

      call add_write_info(p_born,p,ybst_til_tolab,iconfig,Hevents,
     &     putonshell,ndim,x,jpart,npart,pb,shower_scale_a)
      
c Write-out the events
      call write_events_lhe(pb(0,1),evnt_wgt,jpart(1,1),npart,lunlhe
     $     ,shower_scale_a,p_label)
      
      return
      end

c The event finalizer consumes the active native RNG and colour/scale
c state exactly once. Only the immutable formatted event is queued.
      subroutine capture_event_record(record,x,weight,putonshell,p_label)
      use mc_event_records, only: native_event_record,begin_event_capture,
     $     end_event_capture,event_capture_unit
      implicit none
      type(native_event_record),target,intent(inout) :: record
      double precision,intent(in) :: x(*),weight
      logical,intent(in) :: putonshell
      integer,intent(in) :: p_label
      call begin_event_capture(record)
      call finalize_event(x,weight,event_capture_unit,putonshell,p_label)
      call end_event_capture(record)
      end

      subroutine write_header_init
      use mint_module, only: hard_marker
      implicit none
      integer lunlhe
      character*10 MonteCarlo
      common/cMonteCarloType/MonteCarlo
      integer ifile,ievents
      double precision inter,absint,uncer
      common /to_write_header_init/inter,absint,uncer,ifile,ievents

c Les Houches init block (for the <init> info)
      integer maxpup
      parameter(maxpup=100)
      integer idbmup,pdfgup,pdfsup,idwtup,nprup,lprup
      double precision ebmup,xsecup,xerrup,xmaxup
      common /heprup/ idbmup(2),ebmup(2),pdfgup(2),pdfsup(2),
     &     idwtup,nprup,xsecup(maxpup),xerrup(maxpup),
     &     xmaxup(maxpup),lprup(maxpup)
c Scales
      character*80 muR_id_str,muF1_id_str,muF2_id_str,QES_id_str
      common/cscales_id_string/muR_id_str,muF1_id_str,
     #                         muF2_id_str,QES_id_str
      character*7 event_norm
      common /event_normalisation/event_norm
      integer hard_header(4)
      common /c_hard_header/ hard_header

      lunlhe=ifile
      hard_header=hard_marker
c get info on beam and PDFs
      call setrun
      call write_lhef_header(lunlhe,ievents,MonteCarlo)
      call write_lhef_init(lunlhe,
     #  IDBMUP,EBMUP,PDFGUP,PDFSUP,IDWTUP,NPRUP,
     #  XSECUP,XERRUP,XMAXUP,LPRUP)

      return
      end

      subroutine write_events_lhe(p,wgt,ic,npart,lunlhe
     $     ,shower_scale_a,p_label)
      use extra_weights
      use process_module
      use scale_module
      use weight_lines, only: g_strong,picked_scale_contr,
     $     icontr_picked,iproc_picked,deltar_keep,deltar_ceiling,
     $     first_scale,first_type=>first_kind,first_term,first_label,outer_class
      use deltar_first, only: smallest_kt
      implicit none
      include "nexternal.inc"
      include "coupl.inc"
      double precision p(0:4,2*nexternal-3),wgt
      integer ic(7,2*nexternal-3),npart,lunlhe,kwgtinfo,p_label
      double precision pi,zero
      parameter (pi=3.1415926535897932385d0)
      parameter (zero=0.d0)
      integer izero
      parameter (izero=0)
      double precision aqcd,aqed
      character*1000 buff
      double precision predicted_cap
      integer first_kind,label(4)
      logical deltar_dipoles
      common /c_deltar_dipoles/ deltar_dipoles
      integer deltar_shower_start,maxjetflavor
      common /c_deltar_shower_start/ deltar_shower_start
      common /to_min_max_cuts/ maxjetflavor
      double precision deltar_qcut
      common /c_deltar_qcut/ deltar_qcut
      logical delta_scalar_h
      common /c_delta_scalar_h/ delta_scalar_h
      logical fxfx_delta
      common /c_fxfx_delta/ fxfx_delta
      integer need_matching(nexternal)
      common /c_need_matching_to_write/ need_matching
      INTEGER MAXNUP,i
      PARAMETER (MAXNUP=500)
      INTEGER NUP,IDPRUP,IDUP(MAXNUP),ISTUP(MAXNUP),
     # MOTHUP(2,MAXNUP),ICOLUP(2,MAXNUP)
      DOUBLE PRECISION XWGTUP,AQEDUP,AQCDUP,SCALUP,
     # PUP(5,MAXNUP),VTIMUP(MAXNUP),SPINUP(MAXNUP),
     # SCALUP_a(MAXNUP,MAXNUP)
c Reuse the large event-scale workspace without using the call stack.
      save SCALUP_a
      include 'nFKSconfigs.inc'
      INTEGER NFKSPROCESS
      COMMON/C_NFKSPROCESS/NFKSPROCESS
      integer iSorH_lhe,ifks_lhe(fks_configs) ,jfks_lhe(fks_configs)
     &     ,fksfather_lhe(fks_configs) ,ipartner_lhe(fks_configs)
      double precision scale1_lhe(fks_configs),scale2_lhe(fks_configs)
      common/cto_LHE1/iSorH_lhe,ifks_lhe,jfks_lhe,
     #                fksfather_lhe,ipartner_lhe
      common/cto_LHE2/scale1_lhe,scale2_lhe
      logical firsttime
      data firsttime/.true./
      double precision shower_scale_a(-nexternal+3:2
     $     *nexternal-3,-nexternal+3:2*nexternal-3)
c
      scalup_a=-1d0
      if (iSorH_lhe.eq.1.and.scalar_S_scales()) then
c The scalar is the damped hard scale. The shower applies its dipole
c limits; Delta additionally records the effective directed scales.
         SCALUP=showerscaleS_hard
         if (mcatnlo_delta_mod) scalup_a(1:npart,1:npart)=
     $           shower_scale_a(1:npart,1:npart)
      elseif (.not.mcatnlo_delta_mod) then
         if (iSorH_lhe.eq.1) then ! S-event
            SCALUP=showerscaleS(1,1)
         else
            SCALUP=showerscaleH(1,1)
         endif
         scalup_a(1:npart,1:npart)=-1d0
      else
         ! use array of scale for MC@NLO-Delta
         SCALUP=-1d0
         scalup_a(1:npart,1:npart)=shower_scale_a(1:npart,1:npart)
c Pythia reads the directed entries for Delta. They all hold the
c selected scalar H start in this variation. Also set SCALUP.
         if (delta_scalar_h.and.iSorH_lhe.eq.2) SCALUP=showerscaleH(1,1)
      endif
c
! Mode 3 has already generated the hardest emission (or integrated
! down to the cutoff). Supply a common ceiling as well as the tighter
! directed dipole bounds. The scalar also labels the real events.
! With deltar_shower_start=1 the start of a complement event is not above
! the softest light parton of the event.
      if (allocated(first_scale)) then
         SCALUP=first_scale(icontr_picked)
         if (iSorH_lhe.eq.1) SCALUP=deltar_ceiling(iproc_picked)
c Light flavours as in setcuts. The call of setrun below resets maxjetflavor.
         if (iSorH_lhe.eq.2.and.first_type(icontr_picked).eq.2.and.deltar_shower_start.eq.1)
     $      SCALUP=min(SCALUP,max(deltar_qcut,smallest_kt(p(:,:npart),ic(1,:npart),ic(6,:npart),
     $      max(maxjetflavor,int(Nf)))))
         if (.not.(SCALUP.gt.0d0)) error stop 'DeltaR: missing continuation scale'
         if (deltar_dipoles) then
            scalup_a(:npart,:npart)=min(scalup_a(:npart,:npart),SCALUP)
         else
! A common starting ceiling on existing colour lines only.
            where (scalup_a(:npart,:npart).gt.0d0) scalup_a(:npart,:npart)=SCALUP
         endif
      endif
c The coupling in coupl.inc is that of the last phase-space evaluation
c (and 'setrun' in 'write_header_init' resets it). Use the one stored
c with the picked event's contributions.
      aqcd=g_strong(picked_scale_contr())**2/(4d0*pi)
      aqed=dble(gal(1)**2/(4d0*pi))
c
      if (firsttime) then
         call write_header_init
         firsttime=.false.
      endif
c
      label=[ifks_lhe(nFKSprocess),jfks_lhe(nFKSprocess),fksfather_lhe(nFKSprocess),
     $     ipartner_lhe(nFKSprocess)]
      if (allocated(first_term)) then
         if (first_term(icontr_picked).ne.0) label=[first_label,minval(first_label),0]
      endif
      if(.not.doreweight)then
         write(buff,201)'#aMCatNLO',iSorH_lhe,label,scale1_lhe(nFKSprocess)
     &          ,scale2_lhe(nFKSprocess),izero,izero,izero,zero,zero
     &          ,zero,zero,zero
      else
         if(iwgtinfo.ne.-5)then
            write(*,*)'Error in write_events_lhe'
            write(*,*)'  Inconsistency in reweight parameters'
            write(*,*)doreweight,iwgtinfo
            stop
         endif
         kwgtinfo= iwgtinfo
         write(buff,201)'#aMCatNLO',iSorH_lhe,label,scale1_lhe(nFKSprocess)
     &         ,scale2_lhe(nFKSprocess),kwgtinfo,nexternal,iwgtnumpartn
     &         ,zero,zero,zero,zero,zero
      endif
! DR3 0 = empty, 1 = H plus first S emission, 2 = hard complement.
      if (allocated(first_scale)) then
         first_kind=0
         if (iSorH_lhe.eq.2) first_kind=first_type(icontr_picked)
         if (allocated(outer_class)) then
            i=outer_class(iproc_picked,icontr_picked)
            if (i.lt.1.or.i.gt.merge(4,3,fxfx_delta).or.((i.ge.3).neqv.(first_kind.eq.0)))
     $         error stop 'DeltaR: invalid outer jet class'
            write(buff(len_trim(buff)+1:),'(a,i1)') ' DRJET ',i
         endif
         write(buff(len_trim(buff)+1:),'(a,i1,1x,es22.14)') ' DR3 ',first_kind,SCALUP
      endif
! In closure runs the actual weight and scales stay at their Delta
! values. Append the controlled fraction and a sampled alternative
! S ceiling to the existing LHE comment for paired distribution tests.
! Absent metadata denotes (1,0), including the separate virtual channel.
      if (allocated(deltar_keep)) then
         predicted_cap=0d0
         if (iSorH_lhe.eq.1.and.allocated(deltar_ceiling))
     $        predicted_cap=deltar_ceiling(iproc_picked)
         write(buff(len_trim(buff)+1:),'(a,2(1x,es22.14))')
     $        ' DR1',deltar_keep(iproc_picked,icontr_picked),predicted_cap
      endif
c********************************************************************
c     Writes one event from data file #lun according to LesHouches
c     ic(1,*) = Particle ID
c     ic(2.*) = Mothup(1)
c     ic(3,*) = Mothup(2)
c     ic(4,*) = ICOLUP(1)
c     ic(5,*) = ICOLUP(2)
c     ic(6,*) = ISTUP   -1=initial state +1=final  +2=decayed
c     ic(7,*) = Helicity
c********************************************************************
      NUP=npart
      IDPRUP=p_label
      XWGTUP=wgt
      AQEDUP=aqed
      AQCDUP=aqcd
      do i=1,NUP
         IDUP(i)=ic(1,i)
         ISTUP(i)=ic(6,i)
         MOTHUP(1,i)=ic(2,i)
         MOTHUP(2,i)=ic(3,i)
         ICOLUP(1,i)=ic(4,i)
         ICOLUP(2,i)=ic(5,i)
         PUP(1,i)=p(1,i)
         PUP(2,i)=p(2,i)
         PUP(3,i)=p(3,i)
         PUP(4,i)=p(0,i)
         PUP(5,i)=p(4,i)
         VTIMUP(i)=0.d0
         SPINUP(i)=dfloat(ic(7,i))
      enddo

      if (fxfx_delta) call make_fxfx_delta_scales(nup,icolup,scalup,scalup_a,
     $      need_matching,allocated(first_scale))
      call write_lhef_event(lunlhe,
     #    NUP,IDPRUP,XWGTUP,SCALUP,AQEDUP,AQCDUP,
     #    IDUP,ISTUP,MOTHUP,ICOLUP,PUP,VTIMUP,SPINUP,buff,SCALUP_a)
 201  format(a9,1x,i1,4(1x,i2),2(1x,d14.8),2x,i2,2(1x,i2),5(1x,d14.8))
      return
      end

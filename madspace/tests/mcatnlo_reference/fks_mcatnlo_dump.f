c Writes the MC@NLO integrand of MadFKS (sigintF of driver_mintMC.f) at the
c first points of a run, for make_mcatnlo_reference.py. That script appends
c this file to driver_mintMC.f and calls
c - fks_mcatnlo_dump_fold right after update_vegas_x, for every fold,
c - fks_mcatnlo_dump_point right after fill_mint_function_NLOPS, where
c   sigintF has summed the point,
c - fks_mcatnlo_dump_reject where sigintF drops a point (label 900),
c and puts the hooks of fks_mcatnlo_dump_singular.f into fks_singular.f and
c those of fks_mcatnlo_dump_module.f into the module mc_counterterms of
c montecarlocounter.f, which write the MC subtraction of every history and
c connection as sigintF evaluates it, between the FOLD and END records of
c the point. At the first point it writes SHOWER (the shower,
c MC@NLO-Delta, nexternal, the FKS configurations with the alias sectors
c of other flavours, those sigintF integrates, the number of split-order
c positions) and ORDERS (per position its orders). Per point it writes
c - POINT (the number of the point, ichan, iconfig, the dimension),
c   WEIGHTS (vegas_wgt), XX (the random numbers before update_vegas_x) and
c   per fold FOLD (its index and the random numbers after update_vegas_x),
c - FLOW (the sampled Born colour flow, its sampling weight, the
c   probability of the pick of the group of FKS configurations and sum of
c   setup_proc_map),
c   F (the integrals of the mint function and the n+1-body weight of
c   fill_MC_integer),
c - per contribution of the weight_lines module (CONTR, W, P, PM, PDG, LUM)
c   its type (add_wgt), whether it belongs to an H event, its FKS
c   configuration and that of the event owner, its fold, the power of
c   g_strong, the coefficients wgt(1:3), the central weight wgts(1) with
c   PDFs and couplings, the shower scale, g_strong, the boost to the lab,
c   cpower, the momentum fractions, the scales, the tree-level weights, the
c   bias weight, the momenta (also those with the masses of the shower),
c   the PDG codes (also of the underlying Born) and the luminosity per
c   subprocess,
c - the shower scales of the events per FKS configuration and fold with
c   weight lines (EMSCAS with the hard scale of the S event and its
c   matrix over the dipoles, EMSCAH with the matrix of the H event), the
c   colours of the H events per configuration and fold (ECOLH), the
c   colour connections of the last S and H events (ICOLS, ICOLH) and the
c   Born colour flows with whether they are leading (BFLOW),
c - END.
c The environment variable MADFKS_MCATNLO_DUMP sets the number of points
c (none without it). The first run of a channel (MINT0) writes
c fks_mcatnlo_dump.txt in the channel directory, later runs leave it.
      subroutine fks_mcatnlo_dump_init
      implicit none
      integer mcd_unit,mcd_points,mcd_max
      logical mcd_active
      common /mcnlo_dump/ mcd_unit,mcd_points,mcd_max,mcd_active
      character*20 env
      logical firsttime,exists
      data firsttime/.true./
      save firsttime
      if (.not.firsttime) return
      firsttime=.false.
      mcd_unit=0
      mcd_points=0
      mcd_max=0
      mcd_active=.false.
      call getenv('MADFKS_MCATNLO_DUMP',env)
      if (env.ne.' ') read(env,*) mcd_max
      inquire(file='fks_mcatnlo_dump.txt',exist=exists)
      if (exists) mcd_max=0
      if (mcd_max.gt.0) then
         mcd_unit=97
         open(unit=mcd_unit,file='fks_mcatnlo_dump.txt',status='new')
      endif
      end


      subroutine fks_mcatnlo_dump_fold(xx,x,vegas_wgt,ifl,ifold)
      use mint_module, only: ichan,iconfig,ndimmax
      use process_module, only: shower_mc_mod,mcatnlo_delta_mod
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      include 'nFKSconfigs.inc'
      integer mcd_unit,mcd_points,mcd_max
      logical mcd_active
      common /mcnlo_dump/ mcd_unit,mcd_points,mcd_max,mcd_active
      double precision xx(ndimmax),x(99),vegas_wgt
      integer ifl,ifold,i,k,iamp,orders(nsplitorders)
      integer         nndim
      common/tosigint/nndim
      call fks_mcatnlo_dump_init
      if (mcd_max.le.0) return
      if (ifl.eq.0) then
         mcd_active=mcd_points.lt.mcd_max
         if (.not.mcd_active) return
         if (mcd_points.eq.0) then
            write(mcd_unit,'(a,1x,a,1x,i2,9(1x,i4))') 'SHOWER'
     $           ,trim(shower_mc_mod),merge(1,0,mcatnlo_delta_mod)
     $           ,nexternal,fks_configs,fks_integrated,amp_split_size
            do iamp=1,amp_split_size
               call amp_split_pos_to_orders(iamp,orders)
               write(mcd_unit,'(a,99(1x,i4))') 'ORDERS',iamp,qcd_pos
     $              ,qed_pos,(orders(k),k=1,nsplitorders)
            enddo
         endif
         mcd_points=mcd_points+1
         write(mcd_unit,'(a,9(1x,i8))') 'POINT',mcd_points,ichan
     $        ,iconfig,nndim
         write(mcd_unit,'(a,1x,es24.16e3)') 'WEIGHTS',vegas_wgt
         write(mcd_unit,'(a,99(1x,es24.16e3))') 'XX',(xx(i),i=1,nndim)
      endif
      if (.not.mcd_active) return
      write(mcd_unit,'(a,1x,i4,99(1x,es24.16e3))') 'FOLD',ifold
     $     ,(x(i),i=1,nndim)
      end


      subroutine fks_mcatnlo_dump_point(f,n1body_wgt,vol1
     $     ,born_flow_factor,sum)
      use weight_lines
      use mint_module, only: nintegrals
      use scale_module, only: born_flow_picked,emsca_S,emsca_H
     $     ,emsca_S_hard,event_colour_H
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'born_nhel.inc'
      integer idup(nexternal-1,maxproc)
      integer mothup(2,nexternal-1,maxproc)
      integer icolup(2,nexternal-1,max_bcol)
      include 'born_leshouche.inc'
      logical is_leading_cflow(max_bcol)
      integer num_leading_cflows
      common/c_leading_cflows/is_leading_cflow,num_leading_cflows
      integer mcd_unit,mcd_points,mcd_max
      logical mcd_active
      common /mcnlo_dump/ mcd_unit,mcd_points,mcd_max,mcd_active
      double precision f(nintegrals),n1body_wgt,vol1,born_flow_factor
      integer sum,i,j,k,l,ifks,ifold,iflow
      integer icolup_s(2,nexternal-1),icolup_h(2,nexternal)
      common /colour_connections/ icolup_s,icolup_h
      logical used_S(size(emsca_S,1),size(emsca_S,2))
      logical used_H(size(emsca_H,1),size(emsca_H,2))
      if (.not.mcd_active) return
      write(mcd_unit,'(a,1x,i4,2(1x,es24.16e3),1x,i4)') 'FLOW'
     $     ,born_flow_picked,born_flow_factor,vol1,sum
      write(mcd_unit,'(a,99(1x,es24.16e3))') 'F',(f(i),i=1,nintegrals)
     $     ,n1body_wgt
      write(mcd_unit,'(a,1x,i6)') 'NCONTR',icontr
      do i=1,icontr
         write(mcd_unit,'(a,99(1x,i8))') 'CONTR',i,itype(i)
     $        ,merge(1,0,H_event(i)),nFKS(i),event_nFKS(i),ifold_cnt(i)
     $        ,QCDpower(i),orderstag(i),amppos(i),niproc(i)
         write(mcd_unit,'(a,99(1x,es24.16e3))') 'W',(wgt(k,i),k=1,3)
     $        ,wgts(1,i),shower_scale(i),g_strong(i),y_bst(i)
     $        ,cpower(i),(bjx(k,i),k=1,2),(scales2(k,i),k=1,3)
     $        ,(wgt_ME_tree(k,i),k=1,2),bias_wgt(i)
         write(mcd_unit,'(a,99(1x,es24.16e3))') 'P',((momenta(j,k,i)
     $        ,j=0,3),k=1,nexternal)
         write(mcd_unit,'(a,99(1x,es24.16e3))') 'PM',(((momenta_m(j,k
     $        ,l,i),j=0,3),k=1,nexternal),l=1,2)
         write(mcd_unit,'(a,99(1x,i8))') 'PDG',(pdg(k,i),k=1
     $        ,nexternal),(pdg_uborn(k,i),k=1,nexternal)
         write(mcd_unit,'(a,99(1x,es24.16e3))') 'LUM',(parton_iproc(k
     $        ,i),k=1,niproc(i))
      enddo
c The scales and colours of the events are set only for the FKS
c configurations and folds that have weight lines at this point (the
c others keep earlier or no values), so only those are written.
      used_S=.false.
      used_H=.false.
      do i=1,icontr
         ifold=ifold_cnt(i)
         if (ifold.lt.1 .or. ifold.gt.size(emsca_S,2)) cycle
         do k=1,2
            ifks=merge(nFKS(i),event_nFKS(i),k.eq.1)
            if (ifks.lt.1 .or. ifks.gt.size(emsca_S,1)) cycle
            if (H_event(i)) then
               used_H(ifks,ifold)=.true.
            else
               used_S(ifks,ifold)=.true.
            endif
         enddo
      enddo
      do ifks=1,size(emsca_S,1)
         do ifold=1,size(emsca_S,2)
            if (used_S(ifks,ifold)) then
               write(mcd_unit,'(a,2(1x,i4),99(1x,es24.16e3))') 'EMSCAS'
     $              ,ifks,ifold,emsca_S_hard(ifks,ifold),((emsca_S(ifks
     $              ,ifold,k,l),l=1,size(emsca_S,4)),k=1
     $              ,size(emsca_S,3))
            endif
            if (.not.used_H(ifks,ifold)) cycle
            write(mcd_unit,'(a,2(1x,i4),99(1x,es24.16e3))') 'EMSCAH'
     $           ,ifks,ifold,((emsca_H(ifks,ifold,k,l),l=1
     $           ,size(emsca_H,4)),k=1,size(emsca_H,3))
            write(mcd_unit,'(a,2(1x,i4),99(1x,i6))') 'ECOLH',ifks,ifold
     $           ,((event_colour_H(k,l,ifks,ifold),k=1,2),l=1
     $           ,nexternal)
         enddo
      enddo
      write(mcd_unit,'(a,99(1x,i6))') 'ICOLS',((icolup_s(k,l),k=1,2),l
     $     =1,nexternal-1)
      write(mcd_unit,'(a,99(1x,i6))') 'ICOLH',((icolup_h(k,l),k=1,2),l
     $     =1,nexternal)
      do iflow=1,max_bcol
         write(mcd_unit,'(a,2(1x,i4),99(1x,i6))') 'BFLOW',iflow
     $        ,merge(1,0,is_leading_cflow(iflow)),((icolup(k,l,iflow),k
     $        =1,2),l=1,nexternal-1)
      enddo
      write(mcd_unit,'(a)') 'END'
c MadFKS may end without closing the unit, so every point is flushed
      flush(mcd_unit)
      mcd_active=.false.
      end


      subroutine fks_mcatnlo_dump_reject
      implicit none
      integer mcd_unit,mcd_points,mcd_max
      logical mcd_active
      common /mcnlo_dump/ mcd_unit,mcd_points,mcd_max,mcd_active
      if (.not.mcd_active) return
      write(mcd_unit,'(a)') 'REJECTED'
      write(mcd_unit,'(a)') 'END'
c MadFKS may end without closing the unit, so every point is flushed
      flush(mcd_unit)
      mcd_active=.false.
      end

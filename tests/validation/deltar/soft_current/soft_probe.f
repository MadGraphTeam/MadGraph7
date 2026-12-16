      program soft_probe
c Soft-current probe of the MG7 native MC kernels (MC@NLO-Delta, PYTHIA8)
c against the exact real matrix element at ONE physical real point of a
c 2->2 Born plus one gluon. Every native history of the owner sector is
c evaluated at that same point through MG7's inverse map
c (generate_native_momenta), with the history, recoil-group and colour-flow
c setup of the native H sum. No shower is re-implemented. The kernels are
c MG7's own compute_MCsubtraction_kl with G off, all leading Born flows
c summed and fks_Hij applied.
c
c Built inside a PRIVATE copy of an export (see run_soft_current.py). It
c links the export's existing objects plus its test_soft_col_limits.f,
c whose main program is renamed on extraction and is otherwise unchanged.
c
c stdin:  sqrts  cos(theta_t)
c         ndir ; then ndir lines: cos(theta_g) phi_g   (gluon, partonic CM)
c         nom  ; then nom values. nom>0: gluon energies omega [GeV].
c                nom<0: gluon transverse momenta k_T [GeV].
c stdout: META/HIST/CAS/FLOW lines, then one ROW line per direction and
c         energy (columns in the HDR line). Exit code 1 on a failed check.
      use mint_module
      use process_module
      use scale_module
      use fks_phase_space_data, only: p_born,xi_i_fks_ev,y_ij_fks_ev
      use fks_phase_space, only: generate_native_momenta
      use mc_native_context, only: native_mapping,set_native_history
      use mc_counterterms, only: compute_MCsubtraction_kl,
     $     fill_father_and_ileg,fksfather,mc_shower_scale_mass
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'orders.inc'
      include 'genps.inc'
      include 'born_nhel.inc'
      include 'coupl.inc'
      include 'run.inc'
      include 'mc_histories.inc'
      integer idup(nexternal-1,maxproc)
      integer mothup(2,nexternal-1,maxproc)
      integer icolup(2,nexternal-1,max_bcol)
      include 'born_leshouche.inc'
      integer maxdir,maxh
      parameter (maxdir=5000,maxh=nexternal-1)
      integer ndir,nom,idir,iom,ih,nh,hist(maxh),iflow,ic,n_connect
      integer i,j,k,m,n,nstep,owner,mult,ncol
      double precision sqrts,costt,cg(maxdir),phig(maxdir),om(100)
      double precision preal(0:3,nexternal),p(0:3,nexternal),
     $     p_lab(0:3,nexternal),p_cms(0:3,nexternal),pb0(0:3,nexternal-1)
      double precision jac,rme,hij,z(2),amp(amp_split_size,2),v
      double precision mb(maxh),xib(maxh),wgt1(2),bborn
      double precision cmn(nexternal-1,nexternal-1)
      double precision fl(max_bcol),flsum,eex,elc,elcf,wij,wi,wj,ak(0:3)
      double precision nu,cas(nexternal-1),pmass(nexternal),kt,omg
      logical pass,ktmode,seen(nexternal)
      double precision ZERO
      parameter (ZERO=0d0)
      logical is_leading_cflow(max_bcol)
      integer num_leading_cflows
      common/c_leading_cflows/is_leading_cflow,num_leading_cflows
      integer i_fks,j_fks
      common/fks_indices/i_fks,j_fks
      double precision alsf,besf
      common /cgfunsfp/alsf,besf
      double precision alazi,beazi
      common /cgfunazi/alazi,beazi
      logical        softtest,colltest
      common/sctests/softtest,colltest
      double precision fks_Hij,dotp
      external fks_Hij,dotp
      double precision mc_born_flow_weight
      external mc_born_flow_weight

      read(*,*) sqrts,costt
      read(*,*) ndir
      if (ndir.lt.1 .or. ndir.gt.maxdir) call fail('bad ndir')
      do i=1,ndir
         read(*,*) cg(i),phig(i)
      enddo
      read(*,*) nom
      ktmode=nom.lt.0
      nom=abs(nom)
      if (nom.lt.1 .or. nom.gt.100) call fail('bad nom')
      read(*,*) (om(i),i=1,nom)
c raw kernels: no G replacement, no azimuthal G
      alsf=-1d0
      besf=-1d0
      alazi=1d0
      beazi=1d0
      softtest=.false.
      colltest=.false.
      call init_test_limits(1,nstep)

c ---- process, history and settings validation
      if (nincoming.ne.2 .or. nexternal.ne.5)
     $     call fail('not a 2->2 Born with one real emission')
      owner=0
      do i=1,fks_configs
         if (fks_i_d(i).ne.nexternal) cycle
         if (pdg_type_d(i,nexternal).ne.21) cycle
         if (any(pdg_type_d(i,1:nexternal-1).ne.idup(1:nexternal-1,1)))
     $        cycle
         owner=i
         exit
      enddo
      if (owner.eq.0) call fail('no FKS sector with i_fks = real gluon')
      if (.not.MC_HIST_COMPLETE(owner))
     $     call fail('owner native history set is incomplete')
      nh=MC_HIST_LAST(owner)-MC_HIST_FIRST(owner)+1
      if (nh.lt.1 .or. nh.gt.maxh) call fail('bad history count')
      seen=.false.
      do ih=1,nh
         hist(ih)=MC_HIST_FIRST(owner)+ih-1
         k=MC_HIST_NATIVE(hist(ih))
         if (MC_HIST_I(hist(ih)).ne.nexternal .or.
     $        fks_i_d(k).ne.nexternal .or.
     $        any(pdg_type_d(k,:).ne.pdg_type_d(owner,:)))
     $        call fail('history is not a gluon emission of the owner')
         do m=1,nexternal
            if (MC_HIST_PERM(m,hist(ih)).ne.m)
     $           call fail('non-identity history permutation')
         enddo
         j=MC_HIST_J(hist(ih))
         if (fks_j_d(k).ne.j .or. seen(j))
     $        call fail('history j_fks inconsistent or repeated')
         seen(j)=.true.
      enddo
      include 'pmass.inc'
      ncol=0
      do m=1,nexternal-1
         cas(m)=0d0
         if (abs(idup(m,1)).le.6) cas(m)=4d0/3d0
         if (idup(m,1).eq.21) cas(m)=3d0
         if (cas(m).gt.0d0) ncol=ncol+1
         if ((cas(m).gt.0d0) .neqv. seen(m))
     $        call fail('histories do not cover the coloured Born legs')
      enddo
      if (nh.ne.ncol) call fail('history count differs from coloured legs')
      if (pmass(1).ne.0d0 .or. pmass(2).ne.0d0 .or.
     $     pmass(3).ne.pmass(4)) call fail('unexpected Born masses')
      write(*,'(a,a10,l2,i3,2i3,2f10.2,3i4)') 'META shower_mc ',
     $     shower_mc,mcatnlo_delta,ickkw,lpp(1),lpp(2),ebeam(1),
     $     ebeam(2),owner,nh,fks_configs
      write(*,'(a,5i6,f12.4)') 'META ids_mass ',
     $     (pdg_type_d(owner,m),m=1,nexternal),pmass(3)
      do ih=1,nh
         write(*,'(a,4i4)') 'HIST ',ih,MC_HIST_NATIVE(hist(ih)),
     $        MC_HIST_I(hist(ih)),MC_HIST_J(hist(ih))
      enddo
c the native H sum runs with native_mapping on (driver_mintMC.f)
      native_mapping=.true.
      call select_history(hist(1))

c ---- exact Born at omega=0 and its colour correlations
      call born_point(sqrts,costt,pmass,pb0)
      call sborn_frame(pb0,wgt1)
      bborn=wgt1(1)
      flsum=0d0
      do k=1,max_bcol
         fl(k)=0d0
         if (is_leading_cflow(k)) fl(k)=mc_born_flow_weight(k)
         flsum=flsum+fl(k)
      enddo
      if (.not.(bborn.gt.0d0) .or. .not.(flsum.gt.0d0))
     $     call fail('invalid Born or colour-flow sum')
c colour conservation fixes the normalisation nu of sborn_sf_frame
      do m=1,nexternal-1
         do n=m,nexternal-1
            cmn(m,n)=0d0
            if (cas(m).eq.0d0 .or. cas(n).eq.0d0) cycle
            if (m.ne.n .or. pmass(m).ne.0d0) then
               call sborn_sf_frame(pb0,m,n,cmn(m,n))
            endif
            cmn(n,m)=cmn(m,n)
         enddo
      enddo
      nu=0d0
      do n=2,nexternal-1
         nu=nu+cmn(1,n)
      enddo
      nu=nu/(cas(1)*bborn)
      write(*,'(a,es16.8,a,es16.8,a,f12.8)') 'BORN B=',bborn,
     $     ' nu=',nu,' g=',g
      do m=1,nexternal-1
         if (cas(m).eq.0d0) cycle
         v=0d0
         do n=1,nexternal-1
            if (n.ne.m) v=v+cmn(m,n)
         enddo
         write(*,'(a,i2,3es18.10)') 'CAS ',m,cas(m),v/(nu*bborn),
     $        cmn(m,m)/(nu*bborn)
      enddo
      do k=1,max_bcol
         if (fl(k).gt.0d0) write(*,'(a,i3,f10.6)') 'FLOW ',k,fl(k)/flsum
      enddo
      write(*,'(a,99a)') 'HDR cosg phig omega kt R Eexact ELC ELCF',
     $     (' M'//char(48+ih),ih=1,nh),(' xi'//char(48+ih),ih=1,nh)

      do idir=1,ndir
      do iom=1,nom
         omg=om(iom)
         if (ktmode) omg=om(iom)/sqrt(max(1d-12,1d0-cg(idir)**2))
         if (omg.gt.0.45d0*sqrts) cycle
         if (sqrts**2-2d0*sqrts*omg.le.(2d0*pmass(3))**2*1.0001d0)cycle
         call real_point(sqrts,costt,cg(idir),phig(idir),omg,
     $        pmass,preal)
         ak(0:3)=preal(0:3,nexternal)
         kt=sqrt(ak(1)**2+ak(2)**2)
c ---- soft currents with the omega=0 Born and the actual gluon momentum
         eex=0d0
         do m=1,nexternal-2
            do n=m+1,nexternal-1
               if (cmn(m,n).eq.0d0) cycle
               call wdip(pb0(0,m),pb0(0,n),pmass(m),pmass(n),ak,
     $              wij,wi,wj)
               eex=eex+cmn(m,n)/nu*wij
            enddo
         enddo
         eex=g**2*eex
         elc=0d0
         elcf=0d0
         do k=1,max_bcol
            if (fl(k).le.0d0) cycle
            do m=1,nexternal-2
               do n=m+1,nexternal-1
                  mult=0
                  do i=1,2
                     do j=1,2
                        if (icolup(i,m,k).ne.0 .and.
     $                       icolup(i,m,k).eq.icolup(j,n,k)) mult=mult+1
                     enddo
                  enddo
                  if (mult.eq.0) cycle
                  call wdip(pb0(0,m),pb0(0,n),pmass(m),pmass(n),ak,
     $                 wij,wi,wj)
                  elc=elc+fl(k)/flsum*mult*1.5d0*wij
                  elcf=elcf+fl(k)/flsum*mult*(cend(m)*wi+cend(n)*wj)
               enddo
            enddo
         enddo
         elc=g**2*bborn*elc
         elcf=g**2*bborn*elcf
c ---- real matrix element at the exact real point
         call select_history(hist(1))
         call generate_native_momenta(preal,p,p_lab,p_cms,jac,pass)
         if (.not.pass) call fail('inverse map failed for R')
         call set_cms_stuff(-100)
         call smatrix_real_frame(p,rme)
c ---- every native history at the same real point
         do ih=1,nh
            mb(ih)=0d0
            call select_history(hist(ih))
            call generate_native_momenta(preal,p,p_lab,p_cms,jac,pass)
            xib(ih)=xi_i_fks_ev
            if (.not.pass) then
               xib(ih)=-1d0
               cycle
            endif
            call set_cms_stuff(-100)
            hij=fks_Hij(p,i_fks,j_fks)
            call fill_father_and_ileg(i_fks,j_fks,pmass(j_fks))
            call compute_shower_scale_nbody(p_born,-fksfather,
     $           mc_shower_scale_mass())
            do iflow=1,max_bcol
               if (.not.is_leading_cflow(iflow)) cycle
               born_flow_picked=iflow
               call init_process_module_n1body_wrapper(iflow)
               call set_cms_stuff(-100)
               call compute_MCsubtraction_kl(i_fks,j_fks,xi_i_fks_ev,
     $              y_ij_fks_ev,p,p_cms,p_born,.false.,z,n_connect,amp)
               do ic=1,n_connect
                  mb(ih)=mb(ih)+hij*sum(amp(:,ic))
               enddo
            enddo
         enddo
         write(*,'(a,2f19.15,99es24.15)') 'ROW ',cg(idir),
     $        phig(idir),omg,kt,rme,eex,elc,elcf,(mb(ih),ih=1,nh),
     $        (xib(ih),ih=1,nh)
      enddo
      enddo
      call set_native_history(0)
      write(*,'(a)') 'DONE'

      contains

      double precision function cend(ii)
      integer ii
c Pythia-like end colour: C_F for (anti)triplets, C_A/2 per gluon end
      if (idup(ii,1).eq.21) then
         cend=1.5d0
      else
         cend=4d0/3d0
      endif
      end function

      end

      subroutine fail(msg)
      implicit none
      character*(*) msg
      write(*,'(a,a)') 'FAILED: ',msg
      stop 1
      end

      subroutine select_history(ihist)
c Mirror the per-history setup of the native H sum in driver_mintMC.f:
c sector, native history, n-body process module, colour types, and the
c single native recoil group of a 2->2 Born.
      use process_module
      use mint_module
      use mc_native_context, only: set_native_history
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'run.inc'
      include 'born_nhel.inc'
      include 'genps.inc'
      include 'born_conf.inc'
      include 'coupl.inc'
      include 'leshouche_decl.inc'
      include 'mc_histories.inc'
      integer ihist,ngroups,cfg(lmaxconfigs),grp(lmaxconfigs)
      integer         nndim
      common/tosigint/nndim
      integer            i_fks,j_fks
      common/fks_indices/i_fks,j_fks
      integer              nFKSprocess
      common/c_nFKSprocess/nFKSprocess
      nFKSprocess=MC_HIST_NATIVE(ihist)
      call fks_inc_chooser()
      call leshouche_inc_chooser()
      ndim=3*(nexternal-nincoming)-4
      if (abs(lpp(1)).ge.1) ndim=ndim+1
      if (abs(lpp(2)).ge.1) ndim=ndim+1
      nndim=ndim
c setcuts only: the test helper's set_ebeam would lower the beam energy
      call setcuts
      call init_process_module_global(shower_mc,'all ',nexternal
     $     ,nincoming,mcatnlo_delta,ebeam(1)+ebeam(2),max_bcol
     $     ,maxflow_used,ickkw)
      call set_native_history(ihist)
      call init_process_module_nbody_wrapper()
      iconfig=1
      call init_iconfig_loop(1)
      call update_coltype_and_charge(nFKSprocess,i_fks,j_fks)
      if (i_fks.ne.MC_HIST_I(ihist) .or. j_fks.ne.MC_HIST_J(ihist))
     $     call fail('history FKS legs differ from the sector')
      call native_recoil_groups(ngroups,cfg,grp)
      if (ngroups.ne.1) call fail('more than one native recoil group')
      iconfig=cfg(1)
      call select_native_recoil(iconfig)
      end

      subroutine wdip(pi,pj,mi,mj,k,wij,wi,wj)
c massive eikonal dipole W_ij = 2 pi.pj/(pi.k pj.k) - mi^2/(pi.k)^2
c - mj^2/(pj.k)^2 and its end partition W_i + W_j = W_ij
      implicit none
      double precision pi(0:3),pj(0:3),mi,mj,k(0:3),wij,wi,wj
      double precision pik,pjk,pij,dotp
      external dotp
      pik=dotp(pi,k)
      pjk=dotp(pj,k)
      pij=dotp(pi,pj)
      wi=2d0*pij/(pik*(pik+pjk))-mi**2/pik**2
      wj=2d0*pij/(pjk*(pik+pjk))-mj**2/pjk**2
      wij=wi+wj
      end

      double precision function dotp(a,b)
      implicit none
      double precision a(0:3),b(0:3)
      dotp=a(0)*b(0)-a(1)*b(1)-a(2)*b(2)-a(3)*b(3)
      end

      subroutine born_point(sqrts,costt,pmass,pb)
c Partonic CM: p1,p2 along +-z, final leg 3 at angle theta_t, azimuth 0
      implicit none
      include 'nexternal.inc'
      double precision sqrts,costt,pmass(nexternal),pb(0:3,nexternal-1)
      double precision e,q,st
      e=sqrts/2d0
      pb=0d0
      pb(0,1)=e
      pb(3,1)=e
      pb(0,2)=e
      pb(3,2)=-e
      q=sqrt(e**2-pmass(3)**2)
      st=sqrt(1d0-costt**2)
      pb(0,3)=e
      pb(1,3)=q*st
      pb(3,3)=q*costt
      pb(0,4)=e
      pb(1,4)=-q*st
      pb(3,4)=-q*costt
      end

      subroutine real_point(sqrts,costt,cg,phig,om,pmass,pr)
c Incoming partons fixed at sqrts/2 along +-z. Gluon k = om*(1,n).
c The final pair takes Q = p1+p2-k with leg 3 at angle theta_t
c (azimuth 0) in the Q rest frame, axes parallel to the CM axes.
      implicit none
      include 'nexternal.inc'
      double precision sqrts,costt,cg,phig,om,pmass(nexternal),
     $     pr(0:3,nexternal)
      double precision e,sg,qv(0:3),mq,q,st,pt(0:3),bx(3),gam,b2
      integer i
      e=sqrts/2d0
      pr=0d0
      pr(0,1)=e
      pr(3,1)=e
      pr(0,2)=e
      pr(3,2)=-e
      sg=sqrt(max(0d0,1d0-cg**2))
      pr(0,5)=om
      pr(1,5)=om*sg*cos(phig)
      pr(2,5)=om*sg*sin(phig)
      pr(3,5)=om*cg
      do i=0,3
         qv(i)=pr(i,1)+pr(i,2)-pr(i,5)
      enddo
      mq=sqrt(qv(0)**2-qv(1)**2-qv(2)**2-qv(3)**2)
      q=sqrt(mq**2/4d0-pmass(3)**2)
      st=sqrt(1d0-costt**2)
      pt(0)=mq/2d0
      pt(1)=q*st
      pt(2)=0d0
      pt(3)=q*costt
      do i=1,3
         bx(i)=qv(i)/qv(0)
      enddo
      b2=bx(1)**2+bx(2)**2+bx(3)**2
      gam=1d0/sqrt(1d0-b2)
      call boostv(pt,bx,gam,b2,pr(0,3))
      pt(1)=-pt(1)
      pt(3)=-pt(3)
      call boostv(pt,bx,gam,b2,pr(0,4))
      end

      subroutine boostv(p,b,gam,b2,q)
      implicit none
      double precision p(0:3),b(3),gam,b2,q(0:3),bp
      integer i
      bp=b(1)*p(1)+b(2)*p(2)+b(3)*p(3)
      q(0)=gam*(p(0)+bp)
      do i=1,3
         if (b2.gt.0d0) then
            q(i)=p(i)+((gam-1d0)*bp/b2+gam*p(0))*b(i)
         else
            q(i)=p(i)
         endif
      enddo
      end

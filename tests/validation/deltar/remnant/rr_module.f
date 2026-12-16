! Validation only. replay.py prepends this module to deltar_mint.f in a
! PRIVATE copy of an export. It never calls ran2/ran3 and never writes to
! weight_lines or another physics array. It restores /strong/ and the PDF
! commons (xbk, pd, iproc) after its own calls.
!
! For every S type-5 line with the collinear remnant switched on
! (y > 1-deltaS) it captures the Born, the scales, the coupling and the
! MINT fold geometry. It then re-evaluates the degenerate (MSbar) remnant
! (degrem_xi + degrem_lxi*log(xi) + degrem_muF*log(muF^2/Q^2))*f_dc
! at other values of the MINT xi coordinate x1, at fixed Born. It uses
! the native xi map, Jacobian, AP kernels and luminosity call (dlum).
! At the native x1 the node reproduces the captured remnant bit for bit
! (xi, x_bj, shat, three coefficients) and the luminosity share of the
! row to rounding.
!
! Estimators of the S-row change (off-diagonal lines only, i.e. the
! incoming parton of the real differs from the underlying Born parton):
!   E1  conditional mean over (xi, y, phi) at fixed Born. One carrier
!       line per off-diagonal sector, (1-2 cctiny)*int_0^1 dx1 R(x1),
!       randomised stratified (16 strata) + antithetic in t, with
!       x1=sin^2(pi t/2). Exactly unbiased.
!   E3  conditional mean over xi only (native y, phi), same rule.
!   E4  remnant removed. Deliberately biased control.
      module remnant_rb
      use iso_fortran_env, only: int64
      implicit none
      private
      public rr_set_x,rr_mark,rr_capture,rr_pdf,rr_point,rr_event,
     $     rr_trial,rr_begin
      integer,parameter :: nst=16,nest=3
      double precision,parameter :: oo2pi=1d0/(8d0*3.1415926535897932385d0**2)
      double precision,parameter :: conv=389379660d0
      double precision :: xl(3)=-1d0
      logical :: init=.false.
      integer :: ut=0,ue=0,ui=0,ninfo=0,mark=-1
      integer(int64) :: ntrial=0,salt=0
      integer :: point_done=0,ygap=0
      integer :: id_bitfail=0,id_cmp=0,id_cnt=0,id_cmpx=0
      double precision :: id_cross=0d0,id_self=0d0,id_crossx=0d0
      type rr_line
         logical :: on=.false.,offs=.false.,carrier=.false.
         integer :: sector=0,jf=0,fold=0,kxi=0,nfxi=0,mtype=0,itp=0
         integer :: n=0,cell0=0,nint=0,nintc=0
         double precision :: x1=0d0,x2=0d0,x3=0d0,vxi=0d0,vy=0d0,
     $        vphi=0d0,sy=0d0,cct=0d0,g22=0d0,xi=0d0,
     $        ximin=0d0,ximax=0d0,xinorm=0d0,shatb=0d0,xb(2)=0d0,
     $        qes2=0d0,delta=0d0,iden=0d0,bco=0d0,r1=0d0,w3=0d0,
     $        chm=0d0,chi=0d0,sst=0d0,fdck=0d0,rnd=0d0,gcap=0d0
         logical :: logmap=.false.
         double precision,allocatable :: grid(:),nat(:),es(:),ex(:),
     $        probe(:,:)
         logical,allocatable :: off(:)
      end type
      type(rr_line),allocatable :: ln(:)
      double precision,allocatable :: sraw(:),dnat(:),dnatall(:),de(:,:)
      integer :: nsrow=0,isg=0,ncarrier=0
      contains

      subroutine setup()
      character(len=32) s
      if (init) return
      init=.true.
      call get_environment_variable('RR_SALT',s)
      if (len_trim(s)>0) read(s,*) salt
      open(newunit=ut,file='rr_trials.dat',status='replace',action='write')
      open(newunit=ue,file='rr_events.dat',status='replace',action='write')
      open(newunit=ui,file='rr_info.dat',status='replace',action='write')
      end subroutine

! Counter-based uniform in (0,1): splitmix64 of (salt,trial,key,k).
      double precision function hashu(key,k)
      integer,intent(in) :: key,k
      integer(int64) z
      z=salt*1000003_int64+ntrial*7919_int64+int(key,int64)*104729_int64
     $     +int(k,int64)*15485863_int64
      z=z+(-7046029254386353131_int64)
      z=ieor(z,shiftr(z,30))*(-4658895280553007687_int64)
      z=ieor(z,shiftr(z,27))*(-7723592293110705685_int64)
      z=ieor(z,shiftr(z,31))
      hashu=(dble(shiftr(z,11))+0.5d0)*2d0**(-53)
      end function

      subroutine rr_set_x(x)
      double precision,intent(in) :: x(3)
      xl=x
      end subroutine

      subroutine grow(n)
      integer,intent(in) :: n
      type(rr_line),allocatable :: buf(:)
      if (.not.allocated(ln)) allocate(ln(max(n,64)))
      if (size(ln)>=n) return
      allocate(buf(max(n,2*size(ln))))
      buf(:size(ln))=ln
      call move_alloc(buf,ln)
      end subroutine

! Node function, stripped of the MINT radiation-dimension factors and of
! the y Jacobian 4*x2*(1-cctiny). Replicates the asymmetric ISR xi map
! (counter-event 1), f_dc and sreal_deg. ok=.false. where the native map
! rejects the point.
      subroutine node(l,x1,ok,xi,xbk,shat,dx,dl,dm,fdcs)
      use fks_radiation_maps, only: isr_xi_hat_log
      type(rr_line),intent(in) :: l
      double precision,intent(in) :: x1
      logical,intent(out) :: ok
      double precision,intent(out) :: xi,xbk(2),shat,dx,dl,dm,fdcs
      double precision u,xh,dxh,z,zs,ap(2),app(2),pre,xnorm,jp
      double precision gstr,gall,gsave
      common/strong/gstr,gall
      ok=.false.
      u=l%sst+(1d0-l%sst)*x1**2
      xh=u
      dxh=1d0
      if (l%logmap) call isr_xi_hat_log(u,l%ximin,l%ximax,xh,dxh)
      xi=l%ximin+l%xinorm*xh
      if (xh.ge.0d0.and.xh.le.1d0) xi=min(l%ximax,max(l%ximin,xi))
      if (xi.lt.0d0.or.xi.gt.l%ximax.or.xi.ge.1d0.or.xi.le.0d0) return
      jp=2d0*x1*(1d0-l%sst)*dxh
      z=max(1d0-xi,l%xb(l%jf))
      xbk=l%xb
      xbk(l%jf)=l%xb(l%jf)/z
      shat=l%shatb/z
      zs=1d0-xi
! AP_reduced reads g from /strong/: use the coupling of the native call.
      gsave=gstr
      gstr=l%gcap
      call AP_reduced(l%mtype,l%itp,l%chm,l%chi,1d0,zs,ap)
      call AP_reduced_prime(l%mtype,l%itp,l%chm,l%chi,1d0,zs,app)
      gstr=gsave
      pre=ap(1)*log(shat*l%delta/(2*l%qes2))-app(1)
      xnorm=1.d0/zs*l%iden
      dx=0d0+oo2pi*l%bco*pre*xnorm
      dl=0d0+l%bco*oo2pi*(2*ap(1))*xnorm
      dm=0d0-oo2pi*l%bco*ap(1)*xnorm
      fdcs=l%fdck*(jp/xi)
      ok=.true.
      end subroutine

! Called right before add_wgt(5) in compute_collinear_counter_term.
      subroutine rr_mark()
      use weight_lines, only: icontr
      mark=icontr
      end subroutine

! Called right after add_wgt(5) when y_ij_fks_ev > 1-deltaS. local is
! wgt1 before the remnant was added (MC term plus -f_c*A).
      subroutine rr_capture(iamp,wgt1,wgt3,local,g22)
      use fks_phase_space_data,only: y_ij_fks_ev,xi_i_fks_cnt,xbjrk_cnt,
     $     shat_cnt,tau_cnt,xiimax_cnt,xinorm_cnt
      use fks_radiation_maps, only: get_isr_radiation_bounds
      use weight_lines, only: mc_H_only,icontr
      use mint_module, only: ifold_energy,ifold_yij,ifold_phi,rr_mint_dim
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'orders.inc'
      include 'q_es.inc'
      include 'fks_powers.inc'
      integer,intent(in) :: iamp
      double precision,intent(in) :: wgt1,wgt3,local,g22
      double precision f_r,f_s,f_c,f_dc,f_sc,f_dsc(4)
      common/factor_n1body/f_r,f_s,f_c,f_dc,f_sc,f_dsc
      integer i_fks,j_fks
      common/fks_indices/i_fks,j_fks
      double precision ch_i,ch_j,ch_m
      integer i_type,j_type,m_type,j_pdg
      common/cparticle_types/ch_i,ch_j,ch_m,i_type,j_type,m_type,j_pdg
      double precision delta_used
      common /cdelta_used/delta_used
      double precision iden_comp,iden_comp_FKS(fks_configs)
      common /c_iden_comp/iden_comp,iden_comp_FKS
      double precision amp_split_wgtdegrem_xi(amp_split_size),
     $     amp_split_wgtdegrem_lxi(amp_split_size),
     $     amp_split_wgtdegrem_muF(amp_split_size)
      common /to_amp_split_deg/amp_split_wgtdegrem_xi,
     $     amp_split_wgtdegrem_lxi,amp_split_wgtdegrem_muF
      double precision amp_split_wgtpsch_p(amp_split_size),
     $     amp_split_wgtpsch_l(amp_split_size),
     $     amp_split_wgtpsch_d(amp_split_size)
      common /to_amp_split_dis/amp_split_wgtpsch_p,
     $     amp_split_wgtpsch_l,amp_split_wgtpsch_d
      integer nFKSprocess
      common/c_nFKSprocess/nFKSprocess
      double precision gstr,gall
      common/strong/gstr,gall
      integer fold,ifold_counter
      common /cfl/fold,ifold_counter
      type(rr_line) :: l
      double precision xi,xbk(2),shat,dx,dl,dm,fdcs,xc,r,ximin,ximax,
     $     cand(2),y,r1,ygrid(0:4096),dum1,dum2
      integer ic,il,base,nf,nint,idx
      logical ok,lc(2),found
      call setup()
      idx=icontr
      if (idx==mark) return
      mark=-1
      if (mc_H_only) return
      if (.not.(y_ij_fks_ev.gt.1d0-deltaS)) return
      if (f_dc.eq.0d0) return
      if (any(amp_split_wgtpsch_p.ne.0d0).or.any(amp_split_wgtpsch_l.ne.0d0)
     $     .or.any(amp_split_wgtpsch_d.ne.0d0))
     $     error stop 'rr: PDF scheme terms are not supported'
      if (j_fks.gt.2) error stop 'rr: FSR type-5 remnant unexpected'
      call grow(idx)
      l=rr_line()
      l%sector=nFKSprocess
      l%jf=j_fks
      l%fold=ifold_counter
      l%x1=xl(1)
      l%x2=xl(2)
      l%x3=xl(3)
      allocate(l%grid(0:4096))
      l%grid=0d0
      call rr_mint_dim(ifold_energy,xc,l%vxi,base,r,nf,nint,l%grid)
      if (xc.ne.l%x1) error stop 'rr: xi coordinate mismatch'
      l%cell0=base
      l%rnd=r
      l%nfxi=nf
      l%nint=nint
      l%nintc=nint/nf
      l%kxi=0
      do ic=1,nf
         il=base+(ic-1)*l%nintc
         if (l%grid(il-1)+r*(l%grid(il)-l%grid(il-1)).eq.l%x1) l%kxi=ic
      enddo
      if (l%kxi.eq.0) error stop 'rr: no xi fold'
      call rr_mint_dim(ifold_yij,xc,l%vy,base,dum1,nf,nint,ygrid)
      if (xc.ne.l%x2) error stop 'rr: y coordinate mismatch'
      dum2=ygrid(nint/nf)
      call rr_mint_dim(ifold_phi,xc,l%vphi,base,dum1,nf,nint,ygrid)
      if (xc.ne.l%x3) error stop 'rr: phi coordinate mismatch'
! The y map and its constant: find which ctiny reproduces y bit for bit.
      cand=[5d-7,0d0]
      found=.false.
      do ic=1,2
         y=1d0-2d0*(cand(ic)+(1d0-cand(ic))*l%x2**2)
         if (y.eq.y_ij_fks_ev) then
            l%cct=cand(ic)
            found=.true.
            exit
         endif
      enddo
      if (.not.found) error stop 'rr: y map not reproduced'
! Lower y fold must lie entirely in y>0 (one carrier per sector).
      if (dum2**2.ge.(0.5d0-l%cct)/(1d0-l%cct)) ygap=ygap+1
      l%sy=4d0*l%x2*(1d0-l%cct)
      l%g22=g22
      l%xi=xi_i_fks_cnt(1)
      l%xb=xbjrk_cnt(:,0)
      l%shatb=shat_cnt(0)
      call get_isr_radiation_bounds(j_fks,l%xb,tau_cnt(0),ximin,ximax)
      l%ximin=ximin
      l%ximax=ximax
      l%xinorm=xinorm_cnt(1)
      if (ximax.ne.xiimax_cnt(1).or.ximax-ximin.ne.l%xinorm)
     $     error stop 'rr: xi bounds not reproduced'
      l%qes2=QES2
      l%delta=delta_used
      l%iden=iden_comp
      l%bco=dble(amp_split_cnt(iamp,1,qcd_pos))
      if (dble(amp_split_cnt(iamp,1,qed_pos)).ne.0d0)
     $     error stop 'rr: QED split orders are not supported'
      l%mtype=m_type
      l%gcap=gstr
      l%itp=i_type
      l%chm=ch_m
      l%chi=ch_i
! Which xi map (log or quadratic, stiny or not) reproduces xi exactly.
      found=.false.
      lc=[.true.,.false.]
      do il=1,2
         do ic=1,2
            l%logmap=lc(il)
            l%sst=merge(1d-6,0d0,ic.eq.1)
            l%fdck=1d0
            call node(l,l%x1,ok,xi,xbk,shat,dx,dl,dm,fdcs)
            if (ok.and.xi.eq.l%xi) then
               found=.true.
               exit
            endif
         enddo
         if (found) exit
      enddo
      if (.not.found) error stop 'rr: xi map not reproduced'
      call node(l,l%x1,ok,xi,xbk,shat,dx,dl,dm,fdcs)
! With fdck=1, fdcs=jp/xi at the native node; f_dc fixes the constant.
      l%fdck=f_dc/(l%vxi*l%vy*l%vphi*l%sy)/fdcs
      if (any(xbk.ne.xbjrk_cnt(:,1)).or.shat.ne.shat_cnt(1))
     $     id_bitfail=id_bitfail+1
      if (dx.ne.amp_split_wgtdegrem_xi(iamp).or.
     $    dl.ne.amp_split_wgtdegrem_lxi(iamp).or.
     $    dm.ne.amp_split_wgtdegrem_muF(iamp)) id_bitfail=id_bitfail+1
      r1=(dx+0d0+(dl+0d0)*log(xi_i_fks_cnt(1)))*f_dc/g22
      l%r1=r1
      l%w3=dm*f_dc/g22
      if (local+r1.ne.wgt1.or.l%w3.ne.wgt3) id_bitfail=id_bitfail+1
      id_cnt=id_cnt+1
      l%on=.true.
      ln(idx)=l
      if (ninfo<8) then
         ninfo=ninfo+1
         write(ui,'(a,i0,a,i0,a,l1,a,es12.4,a,es12.4,a,es24.16,a,es24.16)')
     $        'sector ',l%sector,' fold ',l%fold,' logmap ',l%logmap,
     $        ' stiny ',l%sst,' ctiny ',l%cct,' y_fold1_upper_x2 ',
     $        dum2,' x2_star ',sqrt((0.5d0-l%cct)/(1d0-l%cct))
      endif
      end subroutine

! Luminosity rows at node x1 for line l (same row layout as the native).
      subroutine lumnode(l,x1,fac,lf,val,ok)
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'run.inc'
      type(rr_line),intent(in) :: l
      double precision,intent(in) :: x1,fac,lf
      double precision,intent(out) :: val(:)
      logical,intent(out) :: ok
      integer iproc
      double precision pd(0:maxproc)
      common /subproc/ pd,iproc
      double precision xi,xbk2(2),shat,dx,dl,dm,fdcs,w1,w3,dlum,lum
      external dlum
      integer j
      val=0d0
      call node(l,x1,ok,xi,xbk2,shat,dx,dl,dm,fdcs)
      if (.not.ok) return
      w1=(dx+0d0+(dl+0d0)*log(xi))*fdcs/l%g22
      w3=dm*fdcs/l%g22
      xbk(1:2)=xbk2
      lum=dlum()
      if (iproc.ne.l%n) error stop 'rr: luminosity rows changed'
      do j=1,l%n
         val(j)=pd(j)*conv*((w1+w3*lf)*fac)
      enddo
      end subroutine

! Called at the end of each contribution in include_PDF_and_alphas.
      subroutine rr_pdf(i,mu2_r,mu2_f,mu2_q)
      use weight_lines
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'run.inc'
      integer,intent(in) :: i
      double precision,intent(in) :: mu2_r,mu2_f,mu2_q
      integer iproc
      double precision pd(0:maxproc)
      common /subproc/ pd,iproc
      double precision rwgt_muR_dep_fac
      external rwgt_muR_dep_fac
      double precision pdsave(0:maxproc),xsave(2),fac,lf,u,x1,v
      double precision,allocatable :: val(:),acc(:)
      integer isave,j,k,s,c,key,n,kk
      logical ok
      if (.not.allocated(ln)) return
      if (i>size(ln)) return
      if (.not.ln(i)%on) return
      if (itype(i)/=5.or.H_event(i)) error stop 'rr: unexpected line'
      n=iproc
      ln(i)%n=n
      allocate(ln(i)%nat(n),ln(i)%es(n),ln(i)%ex(n),ln(i)%off(n),
     $     ln(i)%probe(n,ln(i)%nfxi))
      ln(i)%es=0d0
      ln(i)%ex=0d0
      ln(i)%probe=0d0
      do j=1,n
         ln(i)%off(j)=any(parton_pdg(1:nincoming,j,i).ne.
     $        parton_pdg_uborn(1:nincoming,j,i))
      enddo
      ln(i)%offs=all(ln(i)%off)
      pdsave(0:iproc)=pd(0:iproc)
      isave=iproc
      xsave=xbk(1:2)
      fac=g_strong(i)**QCDpower(i)
     $     *rwgt_muR_dep_fac(sqrt(mu2_r),sqrt(mu2_r),cpower(i))
      lf=log(mu2_f/mu2_q)
      if (wgt(2,i).ne.0d0) error stop 'rr: unexpected muR log in type 5'
! Native remnant share of parton_iproc(:,i), including the muF log.
      do j=1,n
         ln(i)%nat(j)=pdsave(j)*conv*((ln(i)%r1+ln(i)%w3*lf)*fac)
      enddo
      allocate(val(n),acc(n))
      if (ln(i)%offs) then
! Probe at the x1 of every xi fold of this Born (cross-fold identity).
         do k=1,ln(i)%nfxi
            c=ln(i)%cell0+(k-1)*ln(i)%nintc
            x1=ln(i)%grid(c-1)+ln(i)%rnd*(ln(i)%grid(c)-ln(i)%grid(c-1))
            call lumnode(ln(i),x1,fac,lf,val,ok)
            ln(i)%probe(:,k)=val
         enddo
! int_0^1 dx1 R(x1): x1=sin(pi t/2)**2, stratified + antithetic in t.
         key=ln(i)%sector*64+ln(i)%fold
         acc=0d0
         do s=1,nst
            u=hashu(key+100000,s)
            do kk=1,2
               call tmap((s-1+merge(u,1d0-u,kk.eq.1))/nst,x1,v)
               call lumnode(ln(i),x1,fac,lf,val,ok)
               acc=acc+val*v/(2*nst)
            enddo
         enddo
         ln(i)%es=acc
! xi-only conditional average placed on this line (native y, phi).
         ln(i)%ex=acc*ln(i)%sy*ln(i)%vy*ln(i)%vphi/ln(i)%nfxi
      endif
      xbk(1:2)=xsave
      iproc=isave
      pd(0:iproc)=pdsave(0:iproc)
      end subroutine

      subroutine tmap(tt,x1,v)
      double precision,intent(in) :: tt
      double precision,intent(out) :: x1,v
      double precision,parameter :: pi=3.1415926535897932385d0
      x1=sin(0.5d0*pi*tt)**2
      v=0.5d0*pi*sin(pi*tt)
      end subroutine

! Called at the start of deltar_apply (once per evaluated point, after
! PDFs and grouping, before Delta r). Builds the S-row changes.
      subroutine rr_point()
      use weight_lines
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      integer iproc_save(fks_configs),eto(maxproc,fks_configs),
     $     etoi(maxproc,fks_configs),maxproc_found
      common/cproc_combination/iproc_save,eto,etoi,maxproc_found
      integer i,k,jj,js,is,sec,carrier(fks_configs)
      call setup()
      point_done=1
      isg=0
      do i=1,icontr
         if (H_event(i).or.group_size(i)==0) cycle
         if (isg/=0) error stop 'rr: several S groups'
         isg=i
      enddo
      nsrow=0
      if (isg==0) return
      is=isg
      nsrow=niproc(is)
      if (allocated(sraw)) deallocate(sraw,dnat,dnatall,de)
      allocate(sraw(nsrow),dnat(nsrow),dnatall(nsrow),de(nsrow,nest))
      sraw=unwgt(1:nsrow,is)
      dnat=0d0
      dnatall=0d0
      de=0d0
      carrier=0
      do k=1,group_size(is)
         i=group_member(k,is)
         if (itype(i)/=5) cycle
         if (.not.allocated(ln)) exit
         if (i>size(ln)) cycle
         if (.not.ln(i)%on.or..not.allocated(ln(i)%nat)) cycle
         sec=nFKS(i)
         if (ln(i)%offs.and.carrier(sec)==0) then
            carrier(sec)=i
            ln(i)%carrier=.true.
         endif
         do jj=1,ln(i)%n
            js=eto(jj,sec)
            if (js<1.or.js>nsrow) cycle
            dnatall(js)=dnatall(js)+ln(i)%nat(jj)
            if (.not.ln(i)%off(jj)) cycle
            dnat(js)=dnat(js)+ln(i)%nat(jj)
            de(js,2)=de(js,2)+ln(i)%ex(jj)
         enddo
         call crossfold(i,is)
      enddo
      ncarrier=count(carrier>0)
      do sec=1,fks_configs
         i=carrier(sec)
         if (i==0) cycle
         do jj=1,ln(i)%n
            js=eto(jj,sec)
            if (js<1.or.js>nsrow.or..not.ln(i)%off(jj)) cycle
            de(js,1)=de(js,1)+ln(i)%es(jj)*(1d0-2d0*ln(i)%cct)
         enddo
      enddo
      do js=1,nsrow
         de(js,1:2)=de(js,1:2)-dnat(js)
         de(js,3)=-dnat(js)
      enddo
      end subroutine

      subroutine crossfold(i,is)
      use weight_lines
      integer,intent(in) :: i,is
      integer k,m,jj,kb
      double precision a,b,sc
      if (.not.ln(i)%offs) return
      do jj=1,ln(i)%n
         a=ln(i)%probe(jj,ln(i)%kxi)
         b=ln(i)%nat(jj)/(ln(i)%vxi*ln(i)%vy*ln(i)%vphi*ln(i)%sy)
         sc=max(abs(a),abs(b),1d-300)
         id_self=max(id_self,abs(a-b)/sc)
      enddo
      do k=1,group_size(is)
         m=group_member(k,is)
         if (m<=i.or.m>size(ln)) cycle
         if (itype(m)/=5.or.nFKS(m)/=nFKS(i)) cycle
         if (.not.ln(m)%on.or..not.allocated(ln(m)%nat)) cycle
         if (.not.ln(m)%offs) cycle
         kb=ln(m)%kxi
         do jj=1,ln(i)%n
            a=ln(i)%probe(jj,kb)
            b=ln(m)%nat(jj)/(ln(m)%vxi*ln(m)%vy*ln(m)%vphi*ln(m)%sy)
            sc=max(abs(a),abs(b),1d-300)
            id_cross=max(id_cross,abs(a-b)/sc)
            id_cmp=id_cmp+1
            if (kb/=ln(i)%kxi) then
               id_cmpx=id_cmpx+1
               id_crossx=max(id_crossx,abs(a-b)/sc)
            endif
         enddo
      enddo
      end subroutine

! Called right after select_native_event for the written event.
      subroutine rr_event(vn)
      use weight_lines
      use mint_module, only: ifold,ndim
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      integer,intent(in) :: vn
      integer row,lead,e,nf
      double precision raw,q(3),tv(3)
      call setup()
      lead=icontr_picked
      row=iproc_picked
      nf=product(ifold(:ndim))
      if (H_event(lead)) then
         write(ue,'(i0,1x,i0,1x,i0,1x,i0)') ntrial,vn,2,row
         return
      endif
      if (lead/=isg.or.row<1.or.row>nsrow) error stop 'rr: event not in S rows'
      raw=unwgt(row,lead)
      if (raw.ne.sraw(row)) error stop 'rr: S row changed before event'
      q=0d0
      tv=0d0
      if (vn==2) call owner(nf,q,tv)
      write(ue,'(i0,1x,i0,1x,i0,1x,i0,*(1x,es24.16e3))') ntrial,vn,1,row,
     $     raw,dnat(row),dnatall(row),(de(row,e),e=1,nest),q,tv(2:3)
      end subroutine

! Expected S shower start of pick_S_scale_owner(nonvirtual=.true.) for
! the native weights (1), with E1 (2) and with E3 (3), and the total
! variation distance of the (sector, fold) owner law from the native one.
      subroutine owner(nf,q,tv)
      use weight_lines
      use scale_module, only: emsca_S_hard
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      integer,intent(in) :: nf
      double precision,intent(out) :: q(3),tv(3)
      double precision w(fks_configs,nf,3),wb(fks_configs,nf,3),
     $     p(fks_configs,nf,3),wf(nf,3),add,s,sb
      integer k,ict,f,sec,e,jj
      w=0d0
      wb=0d0
      do k=1,group_size(isg)
         ict=group_member(k,isg)
         if (itype(ict)==14) cycle
         f=ifold_cnt(ict)
         sec=nFKS(ict)
         if (itype(ict)/=2.and.itype(ict)/=3.and.itype(ict)/=15) then
            w(sec,f,:)=w(sec,f,:)+wgts(1,ict)
            if (itype(ict)==5.and.ict<=size(ln)) then
               if (ln(ict)%on.and.allocated(ln(ict)%nat)) then
                  do jj=1,ln(ict)%n
                     if (.not.ln(ict)%off(jj)) cycle
                     w(sec,f,2)=w(sec,f,2)-ln(ict)%nat(jj)
                     w(sec,f,3)=w(sec,f,3)-ln(ict)%nat(jj)+ln(ict)%ex(jj)
                     if (ln(ict)%carrier) then
                        add=ln(ict)%es(jj)*(1d0-2d0*ln(ict)%cct)/nf
                        w(sec,1:nf,2)=w(sec,1:nf,2)+add
                     endif
                  enddo
               endif
            endif
         else
            wb(sec,f,:)=wb(sec,f,:)+wgts(1,ict)
         endif
      enddo
      do e=1,3
         wf(:,e)=sum(w(:,:,e),1)+sum(wb(:,:,e),1)
         s=sum(abs(wf(:,e)))
         p(:,:,e)=0d0
         if (s<=0d0) cycle
         do f=1,nf
            sb=sum(abs(w(:,f,e)))
            if (sb>0d0) then
               p(:,f,e)=abs(wf(f,e))/s*abs(w(:,f,e))/sb
            else
               sb=sum(abs(wb(:,f,e)))
               if (sb>0d0) p(:,f,e)=abs(wf(f,e))/s*abs(wb(:,f,e))/sb
            endif
         enddo
         q(e)=sum(p(:,:,e)*emsca_S_hard(1:fks_configs,1:nf))
         tv(e)=0.5d0*sum(abs(p(:,:,e)-p(:,:,1)))
      enddo
      end subroutine

! Called by MINT gen after each trial point, accepted or rejected.
! Columns (0-based), see README: 0 trial, 1 vn, 2 point_done, 3 nsrow,
! 4 bit failures, 5 type-5 lines, 6 cross comparisons, 7 of them across
! xi folds, 8 carriers, 9 y-fold violations, 10 bound, 11 f1,
! 12-14 H (abs, signed, neg), 15-26 S (abs, signed, neg) for native,
! E1, E3, E4, 27-32 (pos->neg, neg->pos) native |S| mass for E1, E3, E4,
! 33-35 max relative self, cross, cross-xi-fold node deviation.
      subroutine rr_trial(vn,bound,f1)
      use weight_lines, only: icontr,group_size,H_event,niproc,unwgt
      integer,intent(in) :: vn
      double precision,intent(in) :: bound,f1
      double precision a,a2,o(3,0:nest),t(2,nest),h(3)
      integer js,e,i
      call setup()
      o=0d0
      t=0d0
      h=0d0
      if (point_done==1.and.nsrow>0) then
         do js=1,nsrow
            a=sraw(js)
            o(1,0)=o(1,0)+abs(a)
            o(2,0)=o(2,0)+a
            if (a<0d0) o(3,0)=o(3,0)-a
            do e=1,nest
               a2=a+de(js,e)
               o(1,e)=o(1,e)+abs(a2)
               o(2,e)=o(2,e)+a2
               if (a2<0d0) o(3,e)=o(3,e)-a2
               if (a>0d0.and.a2<0d0) t(1,e)=t(1,e)+abs(a)
               if (a<0d0.and.a2>0d0) t(2,e)=t(2,e)+abs(a)
            enddo
         enddo
      endif
      if (point_done==1) then
         do i=1,icontr
            if (group_size(i)==0.or..not.H_event(i)) cycle
            do js=1,niproc(i)
               a=unwgt(js,i)
               h(1)=h(1)+abs(a)
               h(2)=h(2)+a
               if (a.lt.0d0) h(3)=h(3)-a
            enddo
         enddo
      endif
      if (abs(o(1,0)+h(1)-f1).gt.1d-10*max(abs(f1),1d-30)) then
         write(*,*) 'rr trial closure ',ntrial,vn,o(1,0),h(1),f1
         error stop 'rr: abs sum mismatch'
      endif
      write(ut,'(10(i0,1x),*(1x,es24.16e3))')
     $     ntrial,vn,point_done,nsrow,id_bitfail,id_cnt,id_cmp,id_cmpx,
     $     ncarrier,ygap,bound,f1,h,o,t,id_self,id_cross,id_crossx
      flush(ut)
      flush(ue)
      flush(ui)
      ygap=0
      end subroutine

! Called by MINT gen before each trial point: forget the previous point.
      subroutine rr_begin()
      call setup()
      ntrial=ntrial+1
      point_done=0
      nsrow=0
      ncarrier=0
      isg=0
      id_bitfail=0
      id_cmp=0
      id_cmpx=0
      id_crossx=0d0
      id_cnt=0
      id_self=0d0
      id_cross=0d0
      ygap=0
      if (allocated(ln)) ln=rr_line()
      end subroutine
      end module remnant_rb

      subroutine rr_trial_hook(vn,bound,f1)
      use remnant_rb, only: rr_trial
      integer vn
      double precision bound,f1
      call rr_trial(vn,bound,f1)
      end subroutine

      subroutine rr_begin_hook()
      use remnant_rb, only: rr_begin
      call rr_begin()
      end subroutine

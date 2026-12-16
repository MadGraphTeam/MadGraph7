! Validation only. Inserted into a private copy of the generated code
! by trace_signs.py. No random numbers or writes to the physics state.
      module sign_trace
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      implicit none
      private
      public remember_point,remember_start,remember_trial,record_sign,remember_checked
      public reset_trace,remember_native,remember_collinear,remember_pdf,remember_cuts
      public remember_move
      integer,allocatable :: moves(:,:)
      integer :: nmoves=0
      logical,public :: jet_failed=.false.,real_failed_jet=.false.
      double precision,allocatable :: prior(:,:),trial(:),original_pt(:)
      double precision,allocatable :: lab(:,:)
      integer,allocatable :: ids_saved(:,:),colour_saved(:,:),seed_saved(:)
      double precision :: start
      integer :: soft,unit=0,probe=0,pairs=0,event_index=0,profile=0
      type line_info
         double precision :: delta=-1d0,local=0d0
         integer :: cuts=0
         logical :: failed_jet=.false.
         double precision,allocatable :: collinear(:)
      end type
      type(line_info),allocatable :: lines(:)
      logical,allocatable :: censored(:,:)
      contains

      subroutine reset_trace(nsector,nfold)
      integer,intent(in) :: nsector,nfold
      nmoves=0
      if (allocated(censored)) deallocate(censored)
      allocate(censored(nsector,nfold))
      censored=.false.
      if (allocated(lines)) lines=line_info()
      end subroutine

! combine_history_rows sends a source to an earlier group leader and
! clears the source row. Earlier leaders cannot be moved again. Store
! the actual destinations to recover the original sums in insertion order.
      subroutine remember_move(src,srow,dst,drow)
      integer,intent(in) :: src,srow,dst,drow
      integer,allocatable :: temp(:,:)
      if (src<=dst) error stop 'unexpected history row ordering'
      if (.not.allocated(moves)) allocate(moves(4,16))
      if (nmoves==size(moves,2)) then
         allocate(temp(4,2*nmoves))
         temp(:,1:nmoves)=moves
         call move_alloc(temp,moves)
      endif
      nmoves=nmoves+1
      moves(:,nmoves)=[src,srow,dst,drow]
      end subroutine

      logical function source_group(m,leader,row,src,srow)
      integer,intent(in) :: m,leader,row
      integer,intent(out) :: src,srow
      source_group=.true.
      src=leader
      srow=row
      if (m==0) return
      source_group=moves(3,m)==leader.and.moves(4,m)==row
      src=moves(1,m)
      srow=moves(2,m)
      end function

      subroutine grow(n)
      integer,intent(in) :: n
      type(line_info),allocatable :: buf(:)
      if (.not.allocated(lines)) allocate(lines(max(n,64)))
      if (size(lines)>=n) return
      allocate(buf(max(n,2*size(lines))))
      buf(:size(lines))=lines
      call move_alloc(buf,lines)
      end subroutine

! Read the actual cuts at the event and counterevent of each sector.
! Keep native and outer projections separate even at one real point.
      subroutine remember_cuts(first,last,born,real_event)
      integer,intent(in) :: first,last
      logical,intent(in) :: born,real_event
      if (last<first) return
      call grow(last)
      lines(first:last)%cuts=merge(1,0,born)+merge(2,0,real_event)
      if (real_event.and.real_failed_jet) error stop 'inconsistent jet cut on real event'
      lines(first:last)%failed_jet=real_failed_jet
      end subroutine

! All H terms produced by one native history carry its Delta. Record
! even a zero-probability visit (which can leave no lines at all).
      subroutine remember_native(owner,fold,first,last,prob)
      integer,intent(in) :: owner,fold,first,last
      double precision,intent(in) :: prob
      if (.not.ieee_is_finite(prob).or.prob<0d0.or.prob>1d0)
     $     error stop 'invalid history probability'
      if (prob<=0d0) censored(owner,fold)=.true.
      if (last<first) return
      call grow(last)
      lines(first:last)%delta=prob
      end subroutine

! Store the type-5 coefficient before adding the degenerate remnant
! and its factorization log. The ordinary QCD runs use the nominal
! coupling factor. Check that assumption against the full coefficient.
      subroutine remember_collinear(idx,local)
      integer,intent(in) :: idx
      double precision,intent(in) :: local
      call grow(idx)
      lines(idx)%local=local
      end subroutine

      subroutine remember_pdf(i,n,lum,full)
      use weight_lines,only: wgt,scales2,g_strong,qcdpower
      integer,intent(in) :: i,n
      double precision,intent(in) :: lum(:),full
      double precision factor,expected
      factor=g_strong(i)**qcdpower(i)
      expected=(wgt(1,i)+wgt(3,i)*log(scales2(3,i)/scales2(1,i)))*factor
      if (wgt(2,i)/=0d0.or.expected/=full) error stop 'unexpected type-5 scale law'
      lines(i)%collinear=lum(:n)*(lines(i)%local*factor)
      end subroutine

      subroutine remember_point(requested)
      use weight_lines
      implicit none
      integer,intent(in),optional :: requested
      integer m,i
      profile=0
      if (present(requested)) profile=requested
      soft=0
      start=-1d0
      if (allocated(prior)) deallocate(prior,trial,original_pt)
      if (allocated(lab)) deallocate(lab,ids_saved,colour_saved,seed_saved)
      if (icontr==0) return
      m=maxval(niproc(:icontr))
      allocate(prior(m,icontr),trial(m),original_pt(m))
      trial=-1d0
      do i=1,icontr
         prior(:niproc(i),i)=unwgt(:niproc(i),i)
      enddo
      end subroutine

      subroutine remember_start(is,q)
      integer,intent(in) :: is
      double precision,intent(in) :: q
      soft=is
      start=q
      end subroutine

      subroutine remember_trial(js,rc,pt,ids,col,p,seed)
      integer,intent(in) :: js,rc,ids(:),col(:,:),seed
      double precision,intent(in) :: pt(:),p(:,:)
      if (size(pt)/=1) error stop 'sign trace needs one trial'
      if (rc==0) then
         trial(js)=pt(1)
         original_pt(js)=pt(1)
         if (.not.allocated(lab)) then
            lab=p
            allocate(ids_saved(size(ids),size(trial)),seed_saved(size(trial)),
     $               colour_saved(2,size(ids)))
            colour_saved=col
         endif
         ids_saved(:,js)=ids
         seed_saved(js)=seed
      else
         trial(js)=-2d0
      endif
      end subroutine

      subroutine remember_checked(js,pt)
      integer,intent(in) :: js
      double precision,intent(in) :: pt(:)
      trial(js)=pt(1)
      end subroutine

      subroutine record_sign(vn)
      use weight_lines
      use mc_native_context,only: history_flavours
      use deltar_pairing,only: resolution
      use scale_module,only: scaleMCcut
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      include 'mc_histories.inc'
      include 'run.inc'
      integer,intent(in) :: vn
      integer iproc_save(fks_configs),eto(maxproc,fks_configs),
     $     etoi(maxproc,fks_configs),maxproc_found
      common/cproc_combination/iproc_save,eto,etoi,maxproc_found
      integer lead,row,js,jj,i,j,k,t,sect,tag,owner,other,kind,lo,hi
      integer m,src,srow
      double precision subtotal
      double precision terms(15),initial(15),raw,total,emitted,
     $     kept,loss(0:8),part,amount,xi,kt,q,s,base,d,marked,
     $     pool,pt,setaside,budget_scale,offdiag,remnant,changed_remnant,
     $     flat,flat_size,rem,delta
      double precision,allocatable :: folds(:)
      double precision born_sum
      double precision by_cut(3),absolute_by_cut(3),cut_real,cut_mc
      double precision jet_loss,abs_jet_loss
      integer cut
      logical hard,opposite,eligible,censor
      if (deltar_mode<1.or.deltar_mode>2.or.deltar_trials/=1.or.
     $    deltar_cap/=0d0.or.deltar_strength/=1d0)
     $   error stop 'trace requires mode 1 or 2, one trial, full strength, no cap'
      lead=icontr_picked
      event_index=event_index+1
      row=iproc_picked
      hard=H_event(lead)
      kind=merge(2,1,hard)
      owner=event_owner(lead)
      raw=prior(row,lead)
      if (raw==0d0) error stop 'zero prior on selected event'

! Repeat the grouped luminosity sum for precisely the selected row.
! Native KL groups carry their own FKS indices. The event owner is
! used only for the observable kinematics and the pairing, never to
! assign the ISR/FSR origin of a native counterterm.
      terms=0d0
      initial=0d0
      total=0d0
      offdiag=0d0
      remnant=0d0
      changed_remnant=0d0
      flat=0d0
      flat_size=0d0
      by_cut=0d0
      absolute_by_cut=0d0
      cut_real=0d0
      cut_mc=0d0
      jet_loss=0d0
      abs_jet_loss=0d0
      censor=.false.
      allocate(folds(max(1,maxval(ifold_cnt(:icontr)))))
      folds=0d0
      do m=0,nmoves
       if (.not.source_group(m,lead,row,src,srow)) cycle
       if (m>0.and..not.hard) error stop 'unexpected S row transfer'
       subtotal=0d0
       do k=1,group_size(src)
         i=group_member(k,src)
         t=itype(i)
         if (t<1.or.t>15.or.(H_event(i).neqv.hard)) error stop 'invalid QCD group'
         lo=srow
         hi=srow
         if (.not.hard) then
! A g-Born can receive several qg luminosities. Follow the forward
! map for every member, including sectors with no matching row.
            lo=1
            hi=iproc_save(nFKS(i))
         endif
         do jj=lo,hi
            if (.not.hard.and.eto(jj,nFKS(i))/=row) cycle
            part=parton_iproc(jj,i)
            subtotal=subtotal+part
            terms(t)=terms(t)+part
            if (part/=0d0.and.(hard.or.(t>=4.and.t<=6).or.t==11.or.t==12)) then
               cut=lines(i)%cuts
               if (cut<1.or.cut>3) error stop 'missing cut decision on radiation record'
               by_cut(cut)=by_cut(cut)+part
               absolute_by_cut(cut)=absolute_by_cut(cut)+abs(part)
               if (cut==1.and.t==1) cut_real=cut_real+part
               if (cut==1.and.t==13) cut_mc=cut_mc+part
               if (lines(i)%failed_jet) then
                  jet_loss=jet_loss+part
                  abs_jet_loss=abs_jet_loss+abs(part)
               endif
            endif
            if (hard) then
               tag=native_ids(3,i)
               if (part==0d0) cycle
               if (tag<=0) error stop 'missing native H history'
               if (mc_hist_native(tag)/=nFKS(i)) error stop 'wrong native sector'
               other=mc_hist_j(tag)
               if (other<=nincoming) initial(t)=initial(t)+part
               censor=censor.or.censored(event_owner(i),ifold_cnt(i))
               delta=lines(i)%delta
               if (delta<=0d0) error stop 'nonzero H with missing or zero Delta'
               flat=flat+part/delta
               flat_size=flat_size+abs(part/delta)
            else
               j=ifold_cnt(i)
               if (j<1.or.j>size(folds)) error stop 'invalid fold'
               folds(j)=folds(j)+part
               if ((t>=4.and.t<=6).or.t==11.or.t==12) then
                  rem=0d0
                  if (t==5) rem=part-lines(i)%collinear(jj)
                  remnant=remnant+rem
                  if (any(parton_pdg(:nincoming,jj,i)/=
     $                parton_pdg_uborn(:nincoming,jj,i))) then
                     offdiag=offdiag+part
                     changed_remnant=changed_remnant+rem
                  endif
               endif
            endif
         enddo
       enddo
       total=total+subtotal
      enddo
      if (.not.ieee_is_finite(total).or.total/=raw)
     $     error stop 'group does not reproduce pre-transfer weight'
      if ((vn==1).neqv.(terms(14)/=0d0))
     $     error stop 'virtual stream mismatch'
      kept=unwgt(row,lead)/raw
      if (deltar_mode==1.and.allocated(deltar_keep)) kept=deltar_keep(row,lead)

! Fractions of |raw|. One fixed accounting order: support, shared
! capacity, native mark, unresolved damping. No theory variation here.
! 0 moved, 1 virtual, 2 unsupported, 3 no opposite sign, 4 above start,
! 5 insufficient capacity, 6 unmarked, 7 damping, 8 declined trial.
      loss=0d0
      kt=-1d0
      pt=-1d0
      emitted=-1d0
      if (hard) then
         kt=resolution(momenta(:,:,lead),fks_i_d(owner),fks_j_d(owner))
         emitted=norm2(momenta(1:2,fks_i_d(owner),lead))
      endif
      if (vn==1) then
         loss(1)=1d0
         goto 900
      endif
      loss(2)=1d0
      if (soft==0.or.start<=0d0) goto 900
      js=row
      if (hard) then
         if (owner>FKS_INTEGRATED.or.kt<=0d0) goto 900
         if (HAS_PHYSICAL_FKS_CLASSES.and.
     $       BORN_FLAVOR_INDEX_D(owner)/=born_flavor_class(soft)) goto 900
         js=eto(event_flavour(lead,row,history_flavours),owner)
      endif
      if (js<=0.or.js>niproc(soft)) error stop 'invalid projected Born row'
      s=prior(js,soft)
      pt=trial(js)
      loss(2)=0d0
      if (hard.and.sign(1d0,raw)*s>=0d0) then
         loss(3)=1d0
         goto 900
      endif
! Accumulate the full set for the S row. A hard record claims just
! its own share. Sum in production order before computing the ratio.
      opposite=.false.
      eligible=.false.
      pool=0d0
      base=0d0
      marked=0d0
      setaside=0d0
      do i=1,icontr
         if (.not.H_event(i).or.group_size(i)==0) cycle
         sect=event_owner(i)
         if (sect>FKS_INTEGRATED) cycle
         if (HAS_PHYSICAL_FKS_CLASSES.and.
     $       BORN_FLAVOR_INDEX_D(sect)/=born_flavor_class(soft)) cycle
         xi=resolution(momenta(:,:,i),fks_i_d(sect),fks_j_d(sect))
         if (xi<=0d0) cycle
         q=max(scaleMCcut,deltar_qfactor*xi)
         do j=1,niproc(i)
            if (sign(1d0,s)*prior(j,i)>=0d0) cycle
            if (eto(event_flavour(i,j,history_flavours),sect)/=js) cycle
            opposite=.true.
            if (q>=start) cycle
            amount=abs(prior(j,i))
            pool=pool+amount
            if (hard.and.(i/=lead.or.j/=row)) cycle
            eligible=.true.
            base=base+amount
! A selected S event can have many H partners. Keep every eligible
! partner in the validation file, even when its trial was empty.
            if (deltar_mode==1.and.pt>=0d0) then
               if (pairs==0) open(newunit=pairs,file='sign_pairs.dat',status='replace',action='write')
               write(pairs,'(i0,3(1x,es25.16e3))') event_index,xi,q,amount
            endif
            if (pt<=q) cycle
            d=1d0
            if (deltar_damping) then
               d=min(1d0,xi/start)
               if (profile==1) d=2*d/(1+d)
            endif
            marked=marked+amount*d
            setaside=setaside+amount*(1d0-d)
         enddo
      enddo
      if (.not.opposite) then
         loss(3)=1d0
      elseif (.not.eligible) then
         loss(4)=1d0
      elseif (pt==-2d0) then
         loss(8)=1d0
      else
         if (pt<0d0.or.pool<=0d0) error stop 'missing native trial'
         budget_scale=(min(pool,abs(s))/pool)/abs(raw)
         loss(5)=max(0d0,1d0-base*budget_scale)
         loss(6)=max(0d0,(base-marked-setaside)*budget_scale)
         loss(7)=setaside*budget_scale
         loss(0)=marked*budget_scale
! Conditional weak-coupling check. Keep every eligible H,
! including all the trials that failed the mark or were empty.
         if (deltar_mode==1.and.hard) then
            born_sum=0d0
            do k=1,group_size(soft)
               i=group_member(k,soft)
               if (itype(i)/=2) cycle
               do jj=1,iproc_save(nFKS(i))
                  if (eto(jj,nFKS(i))==js) born_sum=born_sum+parton_iproc(jj,i)
               enddo
            enddo
            if (probe==0) open(newunit=probe,file='sign_borns.dat',status='replace',action='write')
            write(probe,'(3(i0,1x),8(es25.16e3,1x),*(3(i0,1x),4(es25.16e3,1x)))')
     $           event_index,size(lab,2),seed_saved(js),ebeam,start,kt,
     $           max(scaleMCcut,deltar_qfactor*kt),original_pt(js),s/pool,born_sum/pool,
     $           (ids_saved(j,js),colour_saved(:,j),lab(:,j),j=1,size(lab,2))
         endif
      endif
 900  continue
      if (.not.all(ieee_is_finite(loss)).or.abs(sum(loss)-1d0)>1d-11.or.
     $    abs(sum(loss(1:))-kept)>1d-11)
     $    error stop 'trace does not reproduce retained weight'
      if (unit==0) open(newunit=unit,file='sign_trace.dat',status='replace',action='write')
      write(unit,'(5(i0,1x),*(es25.16e3,1x))') deltar_mode,vn,kind,owner,
     $  fks_j_d(owner),raw,kept,start,kt,emitted,pt,loss,terms,
     $  initial(1),sum(initial(8:10)),initial(13),offdiag,
     $  minval(folds),maxval(folds),dble(count(folds<0d0)),
     $  remnant,changed_remnant,flat,flat_size,merge(1d0,0d0,censor),
     $  by_cut,absolute_by_cut,cut_real,cut_mc,jet_loss,abs_jet_loss
      end subroutine
      end module sign_trace

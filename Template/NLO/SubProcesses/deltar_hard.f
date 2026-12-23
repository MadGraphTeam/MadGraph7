! Native first emission with one summed hard remainder (hard_law=1).
! Every labelled history b of a real point keeps its own branching
! T_b = U_b Gamma_b A_b. Only the complete hard remainder
!    Hhat_b = U_b (R_b-D_b-a_b m_b) + U_b**2 psi_b D_b
! is summed over the histories and shared among the eligible labels,
!    delta_a = St_a sum_b Hhat_b - Hhat_a,   St_a = S_a/sum_elig S_c.
! The Sudakov factors of a foreign history are not evaluated. A draw of
! a uses a deterministic reference Ht_b (the same expression with a
! reference survival u_b and without the hazard cap) and exports the
! exact rest: with probability weights S_c/(sum_elig S-S_a) label c
! gets (1-St_a)(Hhat_a-Ht_a). The sum over a of both parts is delta.
! Own rows are the native outer rows. No row of another history enters
! a hazard, a survival factor, a cap or the budget A_a.
! All weights below are in units of the outer real row S_a K_a R.
      module deltar_hard
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'genps.inc'
      private :: grow
! Settings: reference survival 0, 1 or 2 = analytic. Start: 0 = the
! native W share of the label, 1 = all in F, 2 = all in W on its support.
      logical :: hard_active=.false.
      integer :: hard_u=0,hard_phi=0
! For validation only: also evaluate the counterterm of the own history.
      logical :: hard_own_rows=.false.
      double precision :: hard_ratio=1.5d0
      logical :: hard_restore=.false.
! One labelled history at one real point. i and j are outer labels.
! Everything after born depends on the real flavour. The weights m are
! filled when the PDFs are known. A row without counterterm stays.
      type hard_row
         integer :: ihist,i,j,flow,colours(2,nexternal)
! born: the physical Born passes the generation cuts. endpoint: its
! soft limit exists. Without one there is no counterterm (m = 0).
         logical :: isr,born,endpoint
         double precision :: s,q,start(2),rho,u
         logical :: exists(maxproc),positive(maxproc),open(maxproc)
         double precision :: q0(maxproc),psi(maxproc),m(maxproc)
      end type
      type hard_cell
         integer :: owner,fold,first,last,own,icontr
         logical :: valid
      end type
! One real carrier of one label: its native hard term, split into the
! part with U and the part with U**2.
      type hard_unit
         integer :: cell,flavour,carrier,mark,site
         double precision :: r,m,q,q0,psi,once,twice,e1,e2,cf,phi
         logical :: born,open
      end type
      type(hard_row),allocatable,target :: rows(:)
      type(hard_cell),allocatable :: cells(:)
      integer,allocatable :: cell_of(:,:)
      double precision,allocatable :: exported(:,:),real_weight(:,:)
! Native value, import and native debit of every row, for the audit.
      double precision,allocatable :: hard_split(:,:,:)
      integer :: nrow=0,ncell=0
! Running sum of the transported weight over all draws, including
! rejected ones: number, sum, sum of squares, sum of absolute values.
      double precision :: hard_total(4)=0d0
      double precision :: hard_change=0d0,hard_size=0d0
! Initial-state histories without soft limit, all below the cuts.
      integer(8) :: hard_uncut=0
      contains

      subroutine hard_reset()
      use mint_module, only: max_fold
      integer,parameter :: start_rows=256,start_cells=64
      hard_change=0d0
      hard_size=0d0
      if (.not.hard_active) return
      if (.not.allocated(rows)) allocate(rows(start_rows),cells(start_cells))
      if (.not.allocated(cell_of)) then
         allocate(cell_of(fks_integrated,max_fold))
         cell_of=0
      elseif (ncell.gt.0) then
         cell_of=0
      endif
      nrow=0
      ncell=0
      end subroutine

      subroutine grow(n)
      integer,intent(in) :: n
      type(hard_row),allocatable :: r(:)
      type(hard_cell),allocatable :: c(:)
      if (n.gt.size(rows)) then
         allocate(r(2*n))
         r(:nrow)=rows(:nrow)
         call move_alloc(r,rows)
      endif
      if (ncell.ge.size(cells)) then
         allocate(c(2*size(cells)))
         c(:ncell)=cells(:ncell)
         call move_alloc(c,cells)
      endif
      end subroutine

! A cell is one outer sector at one fold or list site.
      subroutine hard_open(owner,fold,icontr)
      use mint_module, only: hard_counts
      integer,intent(in) :: owner,fold,icontr
      if (owner.lt.1.or.owner.gt.fks_integrated) error stop 'Hard sum: invalid owner'
      if (cell_of(owner,fold).ne.0) error stop 'Hard sum: point visited twice'
      call grow(nrow+1)
      ncell=ncell+1
      cell_of(owner,fold)=ncell
      cells(ncell)=hard_cell(owner,fold,nrow+1,nrow,0,icontr,.true.)
      hard_counts(1)=hard_counts(1)+1
      end subroutine

! An invalid inverse removes the complete transport of this real point.
! Every owner visits the same labelled histories, its own included, so
! the other owners reach the same decision at the same real point.
      integer function hard_invalidate(owner,fold)
      use mint_module, only: hard_counts
      integer,intent(in) :: owner,fold
      associate(c=>cells(cell_of(owner,fold)))
      c%valid=.false.
      nrow=c%first-1
      c%last=nrow
      hard_invalidate=c%icontr
      end associate
      hard_counts(2)=hard_counts(2)+1
      end function

      subroutine hard_append(row,own)
      type(hard_row),intent(in) :: row
      logical,intent(in) :: own
      call grow(nrow+1)
      nrow=nrow+1
      rows(nrow)=row
      cells(ncell)%last=nrow
      if (own) cells(ncell)%own=nrow
      end subroutine

      subroutine hard_counterterm(owner,fold,ihist,flavour,w)
      integer,intent(in) :: owner,fold,ihist,flavour
      double precision,intent(in) :: w
      integer c,b
      c=cell_of(owner,fold)
      if (c.gt.0) then
         do b=cells(c)%first,cells(c)%last
            if (rows(b)%ihist.ne.ihist) cycle
            rows(b)%m(flavour)=rows(b)%m(flavour)+w
            return
         enddo
      endif
      error stop 'Hard sum: counterterm without history'
      end subroutine

! Frozen analytic survival of the Born of a history down to q. Double
! logarithms per colour charge with the hard-collinear constants, the
! coupling at the geometric mean. Any function of (K_b,q_b) is allowed.
      double precision function reference_survival(q,energy,quarks,gluons)
      double precision,intent(in) :: q,energy
      integer,intent(in) :: quarks,gluons
      double precision,external :: alphas
      double precision l
      reference_survival=1d0
      if (hard_u.eq.0) reference_survival=0d0
      if (hard_u.ne.2.or.q.le.0d0.or.q.ge.energy) return
      l=log(energy/q)
      reference_survival=exp(-alphas(max(2d0,sqrt(q*energy)))/acos(-1d0)*l*
     $     (quarks*4d0/3*max(0d0,l-0.75d0)+gluons*3d0*max(0d0,l-0.64d0)))
      end function

! Hard remainder with survival u, no cap. A negative or vanishing real
! has no branching. A missing Born keeps the complete real.
      double precision function reference_hard(r,m,born,q,q0,rho,open,psi,u)
      double precision,intent(in) :: r,m,q,q0,rho,psi,u
      logical,intent(in) :: born,open
      double precision d,a,mc
      reference_hard=r
      if (.not.born) return
      reference_hard=0d0
      if (q.le.q0) return
      reference_hard=u*r
      if (r.le.0d0) return
      mc=max(0d0,m)
      d=0d0
      if (hard_restore) d=(1d0-rho)*min(r,hard_ratio*mc)
      a=0d0
      if (open) a=rho*mc
      reference_hard=u*((r-d)-a)+u*u*psi*d
      end function

! Share of the label's own W rate. It vanishes where T does.
      double precision function start_share(r,m,born,q,q0,rho,open)
      double precision,intent(in) :: r,m,q,q0,rho
      logical,intent(in) :: born,open
      start_share=0d0
      if (hard_phi.eq.1.or..not.born.or..not.open.or.q.le.q0.or.r.le.0d0.or.m.le.0d0) return
      start_share=1d0
      if (hard_phi.eq.0) start_share=rho*min(r,hard_ratio*m)/r
      end function

! Survival of the own Born above every unit, from the native hazards on
! the lists. With averaged labels all sites form one union, as in
! deltar_label. A list unit excludes its own site, with the same
! convention for equal scales as the native competition.
      subroutine hard_survival(units,t,k,ends,averaged)
      type(hard_unit),intent(inout) :: units(:)
      double precision,intent(in) :: t(:,:),k(:,:)
      integer,intent(in) :: ends(0:2)
      logical,intent(in) :: averaged
      integer n,p,l
      double precision a,half,one(2)
      do n=1,size(units)
         if (.not.units(n)%born) cycle
         half=1d0
         one=1d0
         do p=1,size(k,2)
            if (p.eq.units(n)%mark) cycle
            if (p.lt.units(n)%mark) then
               a=max(0d0,1d0-sum(k(:,p),mask=t(:,p).ge.units(n)%q))
            else
               a=max(0d0,1d0-sum(k(:,p),mask=t(:,p).gt.units(n)%q))
            endif
            half=half*(0.5d0*(1d0+a))
            l=merge(1,2,p.le.ends(1))
            one(l)=one(l)*a
         enddo
         units(n)%e2=one(1)*one(2)
         if (averaged) then
            units(n)%e1=half
         elseif (units(n)%mark.eq.0) then
            units(n)%e1=0.5d0*(one(1)+one(2))
         else
            units(n)%e1=one(merge(1,2,units(n)%mark.le.ends(1)))
         endif
      enddo
      end subroutine

! Weights of one unit: import, debit of the native hard term, export.
! check is their sum, St_a sum_b Ht_b - Ht_a, formed independently.
      subroutine hard_transport(x,w,check)
      type(hard_unit),intent(in) :: x
      double precision,intent(out) :: w(3),check
      integer b
      double precision s,others,total,h,mine,native,share,sum_h
      logical eligible,own_born
      w=0d0
      check=0d0
      associate(c=>cells(x%cell))
      if (.not.c%valid) return
      if (c%own.eq.0) error stop 'Hard sum: own history missing'
      others=0d0
      total=0d0
      do b=c%first,c%last
         associate(y=>rows(b))
         if (b.eq.c%own.or..not.y%exists(x%flavour)) cycle
         own_born=y%born.and.y%positive(x%flavour)
         eligible=.not.own_born.or.y%q.gt.y%q0(x%flavour)
         if (.not.eligible) cycle
         others=others+y%s
         total=total+reference_hard(y%s*x%r,y%m(x%flavour),own_born,y%q,y%q0(x%flavour),
     $        y%rho,y%open(x%flavour),y%psi(x%flavour),y%u)
         end associate
      enddo
      s=rows(c%own)%s+others
      if (.not.(s.gt.0d0)) error stop 'Hard sum: no eligible history'
      native=x%e1*x%once+x%e2*x%psi*x%twice
      mine=reference_hard(x%r,x%m,x%born,x%q,x%q0,rows(c%own)%rho,x%open,x%psi,rows(c%own)%u)
      share=x%cf*merge(1d0-x%phi,x%phi,x%mark.eq.0)
      w=share*[total/s,-(others/s)*native,(others/s)*(native-mine)]
      sum_h=total/s+(rows(c%own)%s/s)*mine
      check=share*(sum_h-mine)
      end associate
      if (.not.all(ieee_is_finite(w))) error stop 'Hard sum: invalid weight'
      end subroutine

! Label and state of a selected exported record. The private stream
! must be active. state 1 continues from q, 2 from the hard start.
      subroutine hard_label(cell,flavour,uniform,row,state)
      integer,intent(in) :: cell,flavour
      double precision,external :: uniform
      integer,intent(out) :: row,state
      double precision target,s,phi
      integer b,pass
      logical ok
      row=0
      s=0d0
      target=0d0
      search: do pass=1,2
         if (pass.eq.2) target=uniform()*s
         s=0d0
         do b=cells(cell)%first,cells(cell)%last
            associate(y=>rows(b))
            if (b.eq.cells(cell)%own.or..not.y%exists(flavour)) cycle
            ok=y%born.and.y%positive(flavour)
            if (ok.and.y%q.le.y%q0(flavour)) cycle
            if (y%s.le.0d0) cycle
            s=s+y%s
            if (pass.eq.2) then
               row=b
               if (s.gt.target) exit search
            endif
            end associate
         enddo
      enddo search
      if (row.eq.0) error stop 'Hard sum: exported weight without label'
      associate(y=>rows(row))
      phi=start_share(y%s*real_weight(flavour,cell),y%m(flavour),y%born.and.y%positive(flavour),
     $     y%q,y%q0(flavour),y%rho,y%open(flavour))
      end associate
      state=merge(1,2,uniform().lt.phi)
      end subroutine

! Once per draw, also for a rejected one.
      subroutine hard_tally()
      if (.not.hard_active) return
      hard_total=hard_total+[1d0,hard_change,hard_change**2,hard_size]
      end subroutine

! Native, import, native debit and export (part 1-4) by sign, kind
! (W, F) and outer class (1 passes, 2 fails; 1 without outer cut).
      subroutine hard_audit(term,flavour,row,kind,class,w)
      use mint_module, only: hard_norms
      integer,intent(in) :: term,flavour,row,kind,class
      double precision,intent(in) :: w
      integer part
      if (term.eq.1) then
         call add(4,w)
      else
         do part=1,3
            call add(part,hard_split(part,flavour,row))
         enddo
      endif
      contains
      subroutine add(part,v)
      integer,intent(in) :: part
      double precision,intent(in) :: v
      hard_norms(1,kind,class,part)=hard_norms(1,kind,class,part)+max(v,0d0)
      hard_norms(2,kind,class,part)=hard_norms(2,kind,class,part)+max(-v,0d0)
      end subroutine
      end subroutine

! Counts of this job. Step 0 trains the ordinary integrand: the law is
! not evaluated there and its counts are zero. In step 2 the cells follow
! the event envelope, so only step 1 estimates the transported integral.
      subroutine hard_report(file,integral)
      use mint_module, only: hard_counts
      use FKSParams, only: hard_law
      character(*),intent(in) :: file
      logical,intent(in) :: integral
      integer u
      double precision n,mean,error
      if (hard_law.eq.0) return
      open(newunit=u,file=file,status='replace',action='write')
      if (integral) then
         n=max(1d0,hard_total(1))
         mean=hard_total(2)/n
         error=sqrt(max(0d0,hard_total(3)/n-mean**2)/max(1d0,n-1d0))
         write(u,'(a)') '# hard_law survival start draws transported error absolute cells invalid uncovered'
         write(u,'(3(i0,1x),i0,3(1x,es24.16e3),3(1x,i0))') hard_law,hard_u,hard_phi,nint(hard_total(1),8),
     $        mean,error,hard_total(4)/n,hard_counts
         write(*,*) 'Hard sum: transported integral, error, absolute:',mean,error,hard_total(4)/n
      else
         write(u,'(a)') '# hard_law survival start draws cells invalid uncovered'
         write(u,'(6(i0,1x),i0)') hard_law,hard_u,hard_phi,nint(hard_total(1),8),hard_counts
      endif
      close(u)
      write(*,*) 'Hard sum: real points, with invalid history, uncovered:',hard_counts
      write(*,*) 'Hard sum: initial-state histories no_endpoint_uncut:',hard_uncut
      if (hard_counts(2).gt.0) write(*,*) 'WARNING: hard sum: no transport at real points with an invalid history'
      if (hard_counts(3).gt.0) write(*,*) 'WARNING: hard sum: uncovered native terms take their share in F'
      end subroutine
      end module

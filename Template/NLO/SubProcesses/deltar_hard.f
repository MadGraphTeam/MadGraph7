! Sum over the histories of a real point in MC@NLO-rho (MCExplicitKLSum
! with deltar_mode=3). A history is an FKS sector (label) that can lead to
! this point. Every history b keeps its own first emission. The rest of
! its H weight, the hard term
!    H_b = U_b (R_b-D_b-a_b M_b) + U_b**2 psi_b D_b,
! with U the Sudakov factor and D the part removed by pT0, is summed over
! the histories and shared between the labels in proportion to the FKS
! functions S:
!    delta_a = s_a sum_b H_b - H_a,   s_a = S_a/sum_c S_c.
! The Sudakov factors of the other histories are not known in a draw of a.
! They are replaced by a reference survival u, which gives T_b. The rest
! goes to the other labels: label c gets the share S_c/(sum S - S_a) of
! (1-s_a)(H_a-T_a). The sum over the draws gives delta for any u.
! Weights are in units of the real row S_a R of the drawn label.
      module deltar_hard
      use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'genps.inc'
      private :: grow
! hard_law_survival: reference survival 0, 1 or 2 = analytic.
! hard_law_start: the shared term starts the shower 0 like W and F of its
! label, 1 like F, 2 like W where the label has a first emission.
      logical :: hard_active=.false.
      integer :: hard_u=0,hard_phi=0
      double precision :: hard_ratio=1.5d0
      logical :: hard_restore=.false.
! One history of a real point, with the labels i and j of the event. The
! arrays depend on the flavour of the real process. The counterterms m
! are filled when the parton densities are known.
      type hard_row
         integer :: ihist,i,j,flow,colours(2,nexternal)
! born: the Born passes the cuts. endpoint: it has a soft limit, without
! which there is no counterterm.
         logical :: isr,born,endpoint
         double precision :: s,q,start(2),rho,u
         logical :: exists(maxproc),positive(maxproc),open(maxproc)
         double precision :: q0(maxproc),psi(maxproc),m(maxproc)
      end type
      type hard_cell
         integer :: owner,fold,first,last,own,icontr
         logical :: valid
      end type
! One real row: its hard term in two parts, times U (once) and times U**2
! (twice).
      type hard_unit
         integer :: cell,flavour,carrier,mark,site
         double precision :: r,m,q,q0,psi,once,twice,e1,e2,cf,phi
         logical :: born,open
      end type
      type(hard_row),allocatable,target :: rows(:)
      type(hard_cell),allocatable :: cells(:)
      integer,allocatable :: cell_of(:,:)
      double precision,allocatable :: exported(:,:),real_weight(:,:)
      integer :: nrow=0,ncell=0
      contains

      subroutine hard_reset()
      use mint_module, only: max_fold
      integer,parameter :: start_rows=256,start_cells=64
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

! A cell is one sector at one fold or site.
      subroutine hard_open(owner,fold,icontr)
      use mint_module, only: hard_counts
      integer,intent(in) :: owner,fold,icontr
      if (owner.lt.1.or.owner.gt.fks_integrated) error stop 'MCExplicitKLSum: invalid owner'
      if (cell_of(owner,fold).ne.0) error stop 'MCExplicitKLSum: point visited twice'
      call grow(nrow+1)
      ncell=ncell+1
      cell_of(owner,fold)=ncell
      cells(ncell)=hard_cell(owner,fold,nrow+1,nrow,0,icontr,.true.)
      hard_counts(1)=hard_counts(1)+1
      end subroutine

! If one history of a real point is numerically invalid there is no
! sharing at this point. All sectors visit the same histories and reach
! the same decision.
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
      error stop 'MCExplicitKLSum: counterterm without history'
      end subroutine

! Reference survival u: Sudakov factor with the double logarithm and the
! hard-collinear constant of each leg and the coupling at sqrt(q*energy).
! Any function of the history alone is allowed.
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

! Hard term with survival u and kappa=1. Without a Born it is the real
! weight r. A negative real weight has no first emission.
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

! Part of the hard term that starts the shower like W.
      double precision function start_share(r,m,born,q,q0,rho,open)
      double precision,intent(in) :: r,m,q,q0,rho
      logical,intent(in) :: born,open
      start_share=0d0
      if (hard_phi.eq.1.or..not.born.or..not.open.or.q.le.q0.or.r.le.0d0.or.m.le.0d0) return
      start_share=1d0
      if (hard_phi.eq.0) start_share=rho*min(r,hard_ratio*m)/r
      end function

! Estimates of U and U**2 for every unit from the two lists t, k. With
! deltar_label_average the sites form one list, as in deltar_label. A
! unit at a site excludes this site, for equal scales as in compete.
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

! Weights of one unit: share of the sum, subtraction of its own hard
! term, part for the other labels. check is their sum,
! s_a sum_b T_b - T_a, computed directly.
      subroutine hard_transport(x,w,check)
      type(hard_unit),intent(in) :: x
      double precision,intent(out) :: w(3),check
      integer b
      double precision s,others,total,mine,native,share,sum_h
      logical eligible,own_born
      w=0d0
      check=0d0
      associate(c=>cells(x%cell))
      if (.not.c%valid) return
      if (c%own.eq.0) error stop 'MCExplicitKLSum: history of the sector itself missing'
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
      if (.not.(s.gt.0d0)) error stop 'MCExplicitKLSum: no history with a positive weight'
      native=x%e1*x%once+x%e2*x%psi*x%twice
      mine=reference_hard(x%r,x%m,x%born,x%q,x%q0,rows(c%own)%rho,x%open,x%psi,rows(c%own)%u)
      share=x%cf*merge(1d0-x%phi,x%phi,x%mark.eq.0)
      w=share*[total/s,-(others/s)*native,(others/s)*(native-mine)]
      sum_h=total/s+(rows(c%own)%s/s)*mine
      check=share*(sum_h-mine)
      end associate
      if (.not.all(ieee_is_finite(w))) error stop 'MCExplicitKLSum: invalid weight'
      end subroutine

! Choose the label of a selected event that belongs to another sector.
! state 1 starts the shower like W, 2 like F.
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
      if (row.eq.0) error stop 'MCExplicitKLSum: no label for the event'
      associate(y=>rows(row))
      phi=start_share(y%s*real_weight(flavour,cell),y%m(flavour),y%born.and.y%positive(flavour),
     $     y%q,y%q0(flavour),y%rho,y%open(flavour))
      end associate
      state=merge(1,2,uniform().lt.phi)
      end subroutine

! Real points at which the sum could not be done completely.
      subroutine hard_report()
      use mint_module, only: hard_counts
      if (.not.hard_active) return
      write(*,*) 'MCExplicitKLSum: real points, with invalid history, without a site:',hard_counts
      if (hard_counts(2).gt.0) write(*,*) 'WARNING: MCExplicitKLSum: not applied at real points with an invalid history'
      if (hard_counts(3).gt.0) write(*,*) 'WARNING: MCExplicitKLSum: terms without a site start the shower like F'
      end subroutine
      end module

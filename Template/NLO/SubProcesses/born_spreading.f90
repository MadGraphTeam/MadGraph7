module born_spreading
! Born spreading for MC@NLO S events, learned during MINT step 0.
!
! At fixed underlying Born kinematics, a grouped S-event weight is
!    S = b f(u,v) + c,
! where b collects the S terms with the Born radiation measure (the Born
! and, optionally, the soft-virtual terms: integrated counterterms, the
! approximate virtual and EW Sudakov records), c the remaining S terms and
! (u,v) in [0,1]^2 are radiation coordinates uniform in that measure. Any
! f >= 0 with int f du dv = 1 preserves all integrals. The one-loop residual
! (type 14) is never spread: event generation unweights it separately.
! With born_spread_sv_tables (FKS_params #BornSpreadingVirtual) a third
! spread mode gives the soft-virtual terms s a table of their own,
!    S = b f(u,v) + s g(u,v) + c,   int f = int g = 1,
! on the same grid; f and g are fitted alternately, each exactly by the
! water filling below with the other one fixed, starting from the table
! that spreads both with one factor.
!
! f is constant on the cells of a rectilinear grid with edges
!    u_k=(k/n_u)**q,  v_l=(l/n_v)**q,
! finer towards the soft (u=0) and collinear (v=0) boundaries. Every table
! minimises the sampled negative S mass sum_i max(0,-(b_i f+c_i)), a
! separable convex piecewise-linear problem with one linear constraint,
! solved exactly by water filling.
!
! Rows (b,c,u,v) are taken from the ordinary MINT0 points; no separate
! calibration points are thrown. At the end of every iteration the candidate
! tables (grid sizes, edge powers, spread modes) fitted to the earlier
! iterations are scored on the points of the new iteration, which they have
! not seen. The best one (the coarsest within one standard error) is refitted
! to all points and used in the next iteration, so the resolution grows with
! the data. The table of the last iteration is written for MINT step 1 and
! event generation.
  implicit none
  private

  integer, parameter, public :: born_spread_max_fold=512
  integer, parameter, public :: born_spread_version=4
  ! Candidate families: grid sizes, edge powers and spread modes
  ! (0: Born only, 1: Born and soft-virtual terms with one table,
  ! 2: Born and soft-virtual terms with separate tables, only when
  ! born_spread_sv_tables).
  integer, parameter :: nsize=7
  integer, parameter :: sizes(nsize)=[1,2,4,8,16,32,64]
  integer, parameter :: npower=2
  double precision, parameter :: powers(npower)=[2d0,3d0]
  integer, parameter :: nmode=3
  ! Alternating fits of the two tables of mode 2 (each step is exact and
  ! cannot increase the sampled negative mass); stop earlier when a round
  ! gains less than sv_tol of it.
  integer, parameter :: sv_rounds=3
  double precision, parameter :: sv_tol=1d-3
  integer :: nmode_used=2
  ! While learning, a small admixture of the unit table keeps every applied
  ! factor positive, so the unspread Born can be recovered from each fold.
  double precision, parameter :: learning_floor=1d-3
  ! Bound on the number of stored rows; beyond it rows are thinned (and
  ! reweighted), keeping all estimates unbiased.
  integer, parameter :: max_rows=2000000
  ! Largest factor of a table. Beyond about this value the sampled negative
  ! mass hardly decreases any further, while the rare, very large S weights
  ! in small cells degrade the integration and the unweighting.
  double precision, parameter :: max_factor=100d0
  ! Relative zero for slopes that cancel up to rounding.
  double precision, parameter :: slope_eps=1d-12

  type bs_table
     integer :: nu=1,nv=1,ipow=1,mode=0
     ! f: Born factors; g: soft-virtual factors (used in mode 2 only)
     double precision, allocatable :: eu(:),ev(:),f(:),g(:)
  end type bs_table

! Public state used by the integrand.
  logical, public :: born_spread_active=.false.   ! spreading enabled for this run
  logical, public :: born_spread_ready=.false.    ! a normalised table is applied
  logical, public :: born_spread_learning=.false. ! rows are collected (MINT0)
  ! Try separate soft-virtual tables (spread mode 2); set before configure.
  logical, public :: born_spread_sv_tables=.false.
  integer, public :: born_spread_sector_fold(born_spread_max_fold)=1
  double precision, public :: born_spread_u_fold(born_spread_max_fold)=0d0
  double precision, public :: born_spread_v_fold(born_spread_max_fold)=0d0
  ! Factors applied to the Born and to the soft-virtual terms of each fold.
  double precision, public :: born_spread_applied_b(born_spread_max_fold)=1d0
  double precision, public :: born_spread_applied_sv(born_spread_max_fold)=1d0

! Process signature.
  integer :: sig_nexternal=0,sig_nincoming=0,sig_nfks=0,sig_ndim=0

! Applied tables (one per Born FKS sector) and their learning history.
  type(bs_table), allocatable :: active(:)
  type(bs_table), allocatable :: previous(:)     ! table applied one iteration earlier
  type(bs_table), allocatable :: cand(:,:)       ! (ncand,nfks) fitted to all rows
  logical, allocatable :: have_cand(:)
  integer, allocatable :: chosen(:)
  integer :: ncand=0
  integer, allocatable :: cand_nu(:),cand_nv(:),cand_ipow(:),cand_mode(:)

! Rows of the sampled S events (one per fold and grouped subprocess).
  integer :: nrows=0,row_capacity=0
  integer, allocatable :: row_sector(:),row_iter(:)
  ! The MINT point of each row: rows of one point (its folds and grouped
  ! subprocesses) are correlated, so errors are summed per point.
  integer(kind=8), allocatable :: row_point(:)
  integer(kind=8) :: point_counter=0
  double precision, allocatable :: row_u(:),row_v(:),row_b(:),row_s(:),row_c(:)
  integer :: thin_level=0,thin_counter=0
  ! Rows grouped by sector (rebuilt at every iteration end).
  integer, allocatable :: sec_start(:),sec_rows(:)
  ! Rows are labelled by learning iteration (MINT may restart its own count).
  integer :: learn_iter=1,iterations_learned=0
  integer(kind=8) :: rows_seen=0
  ! Rows kept when learning finished (written to born_spreading.dat).
  integer :: rows_learned=0

! Learning summary of the last iteration, reported and written to file.
  double precision :: last_unit_neg=0d0,last_active_neg=0d0,last_best_neg=0d0
  double precision :: last_previous_neg=0d0,last_gain_err=0d0

  public :: born_spread_configure,born_spread_set_point,born_spread_set_sector
  public :: born_spread_factor,born_spread_factor_sv,born_spread_spreads_sv
  public :: born_spread_observe,born_spread_end_iteration
  public :: born_spread_finish_learning
  public :: born_spread_load_table,born_spread_write_table
  public :: born_spread_normalization,born_spread_table_cells
  public :: born_spread_install_table,born_spread_fit_sector
  public :: born_spread_table_values
  public :: born_spread_nrows

contains

!-----------------------------------------------------------------------
! Set-up and per-point interface
!-----------------------------------------------------------------------
  subroutine born_spread_configure(enabled,nexternal,nincoming,nfks,ndim_in)
    logical, intent(in) :: enabled
    integer, intent(in) :: nexternal,nincoming,nfks,ndim_in
    integer :: is,ip,im,iu,iv,k
    if (nfks.lt.1) call table_error('Invalid Born-spreading sector count')
    born_spread_active=enabled
    born_spread_ready=.false.
    born_spread_learning=.false.
    sig_nexternal=nexternal
    sig_nincoming=nincoming
    sig_nfks=nfks
    sig_ndim=ndim_in
    born_spread_sector_fold=1
    born_spread_u_fold=0d0
    born_spread_v_fold=0d0
    born_spread_applied_b=1d0
    born_spread_applied_sv=1d0
    if (allocated(active)) deallocate(active)
    if (allocated(previous)) deallocate(previous)
    if (allocated(cand)) deallocate(cand)
    if (allocated(have_cand)) deallocate(have_cand)
    if (allocated(chosen)) deallocate(chosen)
    allocate(active(nfks),previous(nfks),have_cand(nfks),chosen(nfks))
    do is=1,nfks
       call unit_table(active(is))
       call unit_table(previous(is))
    enddo
    have_cand=.false.
    chosen=1
! Candidate 1 is the unit table. All other candidates: square grids and
! grids with aspect ratio two, for every edge power and spread mode.
    if (allocated(cand_nu)) deallocate(cand_nu,cand_nv,cand_ipow,cand_mode)
    nmode_used=2
    if (born_spread_sv_tables) nmode_used=3
    k=1+nmode*npower*(3*nsize-3)
    allocate(cand_nu(k),cand_nv(k),cand_ipow(k),cand_mode(k))
    ncand=1
    cand_nu(1)=1
    cand_nv(1)=1
    cand_ipow(1)=1
    cand_mode(1)=0
    do im=0,nmode_used-1
       do ip=1,npower
          do iu=1,nsize
             do iv=max(1,iu-1),min(nsize,iu+1)
                if (iu.eq.1.and.iv.eq.1) cycle
                ncand=ncand+1
                cand_nu(ncand)=sizes(iu)
                cand_nv(ncand)=sizes(iv)
                cand_ipow(ncand)=ip
                cand_mode(ncand)=im
             enddo
          enddo
       enddo
    enddo
    allocate(cand(ncand,nfks))
    call reset_rows
    iterations_learned=0
    learn_iter=1
    last_unit_neg=0d0
    last_active_neg=0d0
    last_best_neg=0d0
    last_previous_neg=0d0
    last_gain_err=0d0
    if (enabled) call self_test
  end subroutine born_spread_configure

  subroutine born_spread_set_point(ifl,u,v)
! Radiation coordinates of fold ifl, uniform in the Born radiation measure.
! Nothing has been applied to the fold's weights yet.
    integer, intent(in) :: ifl
    double precision, intent(in) :: u,v
    call check_fold(ifl)
    born_spread_u_fold(ifl)=max(0d0,min(u,1d0))
    born_spread_v_fold(ifl)=max(0d0,min(v,1d0))
    born_spread_applied_b(ifl)=1d0
    born_spread_applied_sv(ifl)=1d0
  end subroutine born_spread_set_point

  subroutine born_spread_set_sector(ifl,isector)
    integer, intent(in) :: ifl,isector
    call check_fold(ifl)
    if (isector.lt.1.or.isector.gt.sig_nfks) &
         call table_error('Born-spreading sector out of range')
    born_spread_sector_fold(ifl)=isector
  end subroutine born_spread_set_sector

  double precision function born_spread_factor(ifl)
! Factor applied to the Born of fold ifl. While learning it is mixed with
! the unit table so that it never vanishes.
    integer, intent(in) :: ifl
    integer :: is
    call check_fold(ifl)
    born_spread_factor=1d0
    if (.not.(born_spread_active.and.born_spread_ready)) return
    is=born_spread_sector_fold(ifl)
    born_spread_factor=table_value(active(is),born_spread_u_fold(ifl), &
         born_spread_v_fold(ifl))
    if (born_spread_learning) born_spread_factor= &
         (1d0-learning_floor)*born_spread_factor+learning_floor
  end function born_spread_factor

  double precision function born_spread_factor_sv(ifl)
! Factor applied to the soft-virtual terms of fold ifl: 1 (mode 0), the
! Born factor (mode 1) or the separate soft-virtual table (mode 2), mixed
! with the unit table while learning as the Born factor.
    integer, intent(in) :: ifl
    integer :: is
    call check_fold(ifl)
    born_spread_factor_sv=1d0
    if (.not.(born_spread_active.and.born_spread_ready)) return
    is=born_spread_sector_fold(ifl)
    select case (active(is)%mode)
    case (1)
       born_spread_factor_sv=born_spread_factor(ifl)
    case (2)
       born_spread_factor_sv=active(is)%g(table_cell(active(is), &
            born_spread_u_fold(ifl),born_spread_v_fold(ifl)))
       if (born_spread_learning) born_spread_factor_sv= &
            (1d0-learning_floor)*born_spread_factor_sv+learning_floor
    end select
  end function born_spread_factor_sv

  logical function born_spread_spreads_sv(ifl)
! Whether the soft-virtual terms of fold ifl are spread (with the Born
! table in mode 1, with their own in mode 2).
    integer, intent(in) :: ifl
    call check_fold(ifl)
    born_spread_spreads_sv=.false.
    if (.not.(born_spread_active.and.born_spread_ready)) return
    born_spread_spreads_sv=active(born_spread_sector_fold(ifl))%mode.ge.1
  end function born_spread_spreads_sv

  subroutine born_spread_observe(ifl,bvals,svals,cvals,nvals)
! Record the S event of fold ifl for every grouped subprocess. bvals are
! the Born, svals the soft-virtual and cvals the remaining (non-virtual)
! S terms, as entered in the S event, i.e. with the applied factors.
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    integer, intent(in) :: ifl,nvals
    double precision, intent(in) :: bvals(*),svals(*),cvals(*)
    integer :: j
    double precision :: b,s,c,fb,fs
    if (.not.born_spread_learning) return
    call check_fold(ifl)
    if (ifl.eq.1) point_counter=point_counter+1
    fb=born_spread_applied_b(ifl)
    fs=born_spread_applied_sv(ifl)
    if (fb.le.0d0.or.fs.le.0d0) &
         call table_error('Born-spreading learning needs positive applied factors')
    do j=1,nvals
       b=bvals(j)/fb
       s=svals(j)/fs
       c=cvals(j)
       if (.not.(ieee_is_finite(b).and.ieee_is_finite(s).and.ieee_is_finite(c))) cycle
       rows_seen=rows_seen+1
       ! Rows that cannot become negative for any f >= 0 (and g >= 0 with
       ! separate soft-virtual tables) do not affect any fit or score.
       if (.not.(relevant(b,s+c).or.relevant(b+s,c).or. &
            (born_spread_sv_tables.and.relevant(s,b+c)))) cycle
       if (thin_level.gt.0) then
          thin_counter=thin_counter+1
          if (mod(thin_counter,2**thin_level).ne.0) cycle
          b=b*2**thin_level
          s=s*2**thin_level
          c=c*2**thin_level
       endif
       call append_row(born_spread_sector_fold(ifl),born_spread_u_fold(ifl), &
            born_spread_v_fold(ifl),b,s,c)
    enddo
  end subroutine born_spread_observe

  pure logical function relevant(b,c)
    double precision, intent(in) :: b,c
    relevant=b.ne.0d0.and.(c.lt.0d0.or.b.lt.0d0)
  end function relevant

  integer function born_spread_nrows()
    born_spread_nrows=nrows
  end function born_spread_nrows

!-----------------------------------------------------------------------
! Learning across MINT0 iterations
!-----------------------------------------------------------------------
  subroutine born_spread_end_iteration(iteration,npoints,abs_per_point, &
       gain_threshold,more_wanted)
! Score the candidates fitted to the earlier iterations on this one's rows,
! choose a table per sector, refit all candidates to every row and apply
! the chosen ones in the next iteration. more_wanted reports whether the
! last doubling of the data still reduced the negative S mass by more than
! gain_threshold times the absolute integral, which may justify extra
! iterations.
    integer, intent(in) :: iteration
    integer(kind=8), intent(in) :: npoints
    double precision, intent(in) :: abs_per_point,gain_threshold
    logical, intent(out) :: more_wanted
    integer :: is,k
    double precision :: unit_neg,best_neg,active_neg,prev_neg,gain,gain_err
    double precision :: tot_unit,tot_best,tot_active,tot_prev,tot_gain,tot_gain_err2
    logical :: scored
    more_wanted=.false.
    if (.not.(born_spread_active.and.born_spread_learning)) return
    tot_unit=0d0
    tot_best=0d0
    tot_active=0d0
    tot_prev=0d0
    tot_gain=0d0
    tot_gain_err2=0d0
    scored=.false.
    call group_rows_by_sector
    do is=1,sig_nfks
       if (.not.have_cand(is)) cycle
       call score_sector(is,learn_iter,k,unit_neg,best_neg,active_neg,prev_neg, &
            gain,gain_err)
       if (k.lt.1) cycle
       scored=.true.
       chosen(is)=k
       tot_unit=tot_unit+unit_neg
       tot_best=tot_best+best_neg
       tot_active=tot_active+active_neg
       tot_prev=tot_prev+prev_neg
       tot_gain=tot_gain+gain
       tot_gain_err2=tot_gain_err2+gain_err**2
    enddo
    ! Keep the table applied in this iteration to measure the next gain.
    do is=1,sig_nfks
       call copy_table(active(is),previous(is))
    enddo
    ! Refit every candidate to all rows and apply the chosen tables.
    do is=1,sig_nfks
       if (sec_start(is+1).eq.sec_start(is)) cycle
       call fit_all_candidates(is)
       have_cand(is)=.true.
    enddo
    if (scored) then
       do is=1,sig_nfks
          if (have_cand(is)) call copy_table(cand(chosen(is),is),active(is))
       enddo
       born_spread_ready=.true.
    endif
    iterations_learned=iterations_learned+1
    learn_iter=learn_iter+1
    if (scored) then
       last_unit_neg=tot_unit
       last_best_neg=tot_best
       last_active_neg=tot_active
       last_previous_neg=tot_prev
       last_gain_err=sqrt(tot_gain_err2)
       call report_iteration(iteration,npoints,abs_per_point)
       ! The table refitted to twice the data is expected to gain at most
       ! about as much again. Ask for more data only while the last doubling
       ! still reduced the negative mass noticeably (and by more than two
       ! standard errors).
       if (npoints.gt.0.and.abs_per_point.gt.0d0) then
          more_wanted=tot_gain.gt.gain_threshold*abs_per_point*dble(npoints) &
               .and.tot_gain.gt.2d0*sqrt(tot_gain_err2)
       endif
    else
       write(*,'(a,i3,a,i9,a)') ' Born spreading: iteration',iteration, &
            ', ',nrows,' rows; tables are scored from the next iteration on'
    endif
  end subroutine born_spread_end_iteration

  subroutine born_spread_finish_learning
! Stop collecting rows; the table of the last iteration is the final one.
    integer :: is
    if (.not.born_spread_active) return
    if (born_spread_learning) then
       ! Use the final fit to all rows, without the learning admixture.
       if (.not.born_spread_ready) then
          do is=1,sig_nfks
             call unit_table(active(is))
          enddo
       endif
       born_spread_learning=.false.
       born_spread_ready=.true.
       call report_final
       rows_learned=nrows
    endif
    call release_rows
  end subroutine born_spread_finish_learning

  subroutine score_sector(is,iteration,kbest,unit_neg,best_neg,active_neg, &
       prev_neg,gain,gain_err)
! Score the candidates of sector is on the rows of this iteration. kbest is
! the applied table while it stays within one standard error of the best
! score, otherwise the coarsest candidate within one standard error. The
! errors sum the differences of all rows of a MINT point before squaring.
    integer, intent(in) :: is,iteration
    integer, intent(out) :: kbest
    double precision, intent(out) :: unit_neg,best_neg,active_neg,prev_neg
    double precision, intent(out) :: gain,gain_err
    double precision, allocatable :: score(:),dev2(:),point_diff(:)
    double precision :: nb,np,point_gain
    integer :: i,j,k,kmin,kact,cells_k,cells_best
    integer(kind=8) :: point
    logical :: any_row
    allocate(score(ncand),dev2(ncand),point_diff(ncand))
    score=0d0
    dev2=0d0
    kbest=0
    unit_neg=0d0
    best_neg=0d0
    active_neg=0d0
    prev_neg=0d0
    gain=0d0
    gain_err=0d0
    any_row=.false.
    do j=sec_start(is),sec_start(is+1)-1
       i=sec_rows(j)
       if (row_iter(i).ne.iteration) cycle
       any_row=.true.
       do k=1,ncand
          score(k)=score(k)+row_neg(i,cand(k,is))
       enddo
    enddo
    if (.not.any_row) then
       deallocate(score,dev2,point_diff)
       return
    endif
    kmin=minloc(score,dim=1)
    ! Paired standard errors of the differences with the best candidate.
    kact=chosen(is)
    gain=0d0
    gain_err=0d0
    ! The rows of a point are contiguous (grouping keeps their order).
    point=-1
    point_diff=0d0
    point_gain=0d0
    do j=sec_start(is),sec_start(is+1)-1
       i=sec_rows(j)
       if (row_iter(i).ne.iteration) cycle
       if (row_point(i).ne.point) then
          dev2=dev2+point_diff**2
          gain_err=gain_err+point_gain**2
          point_diff=0d0
          point_gain=0d0
          point=row_point(i)
       endif
       nb=row_neg(i,cand(kmin,is))
       do k=1,ncand
          point_diff(k)=point_diff(k)+row_neg(i,cand(k,is))-nb
       enddo
       ! Gain of the last doubling of the data: the table applied one
       ! iteration earlier against the best candidate fitted to more rows.
       np=row_neg(i,previous(is))
       point_gain=point_gain+np-nb
       gain=gain+np-nb
       prev_neg=prev_neg+np
    enddo
    dev2=dev2+point_diff**2
    gain_err=gain_err+point_gain**2
    gain_err=sqrt(gain_err)
    kbest=kmin
    cells_best=cand_nu(kmin)*cand_nv(kmin)
    do k=1,ncand
       cells_k=cand_nu(k)*cand_nv(k)
       if (score(k).gt.score(kmin)+sqrt(dev2(k))) cycle
       if (cells_k.lt.cells_best.or. &
            (cells_k.eq.cells_best.and.score(k).lt.score(kbest))) then
          kbest=k
          cells_best=cells_k
       endif
    enddo
    ! MINT0 adapts its grids to the applied table: replacing it by a table
    ! that is not significantly better would only cost unweighting
    ! efficiency in the later steps, which use the final table.
    if (kact.ge.1.and.kact.le.ncand) then
       if (score(kact).le.score(kmin)+sqrt(dev2(kact))) kbest=kact
    endif
    unit_neg=score(1)
    best_neg=score(kbest)
    active_neg=score(kact)
    deallocate(score,dev2,point_diff)
  end subroutine score_sector

  double precision function row_neg(i,tab)
    integer, intent(in) :: i
    type(bs_table), intent(in) :: tab
    double precision :: f,b,c
    integer :: k
    if (tab%mode.eq.2) then
       k=table_cell(tab,row_u(i),row_v(i))
       row_neg=max(0d0,-(row_b(i)*tab%f(k)+row_s(i)*tab%g(k)+row_c(i)))
       return
    endif
    f=table_value(tab,row_u(i),row_v(i))
    if (tab%mode.eq.1) then
       b=row_b(i)+row_s(i)
       c=row_c(i)
    else
       b=row_b(i)
       c=row_s(i)+row_c(i)
    endif
    row_neg=max(0d0,-(b*f+c))
  end function row_neg

  subroutine group_rows_by_sector
    integer :: i,is
    integer, allocatable :: fill(:)
    if (allocated(sec_start)) deallocate(sec_start,sec_rows)
    allocate(sec_start(sig_nfks+1),sec_rows(max(1,nrows)),fill(sig_nfks))
    fill=0
    do i=1,nrows
       fill(row_sector(i))=fill(row_sector(i))+1
    enddo
    sec_start(1)=1
    do is=1,sig_nfks
       sec_start(is+1)=sec_start(is)+fill(is)
    enddo
    fill=0
    do i=1,nrows
       is=row_sector(i)
       sec_rows(sec_start(is)+fill(is))=i
       fill(is)=fill(is)+1
    enddo
    deallocate(fill)
  end subroutine group_rows_by_sector

  subroutine fit_all_candidates(is)
    integer, intent(in) :: is
    integer :: k,n,im,i
    integer, allocatable :: idx(:),order(:)
    double precision, allocatable :: u(:),v(:),b(:),c(:),key(:)
    n=sec_start(is+1)-sec_start(is)
    allocate(idx(n),u(n),v(n),b(n),c(n),order(n),key(n))
    idx=sec_rows(sec_start(is):sec_start(is+1)-1)
    u=row_u(idx)
    v=row_v(idx)
    do im=0,nmode_used-1
       if (im.eq.2) then
          ! Separate tables: start from the one-table fit (mode 1) of the
          ! same grid, then alternate exact fits of g and f. To keep the cost
          ! small only grids next to the applied one (same edge power, at
          ! most twice finer or coarser per axis) are fitted; the others
          ! keep the one-table fit (g=f), which scores as mode 1.
          do k=2,ncand
             if (cand_mode(k).ne.2) cycle
             if (near_active(k,is)) then
                call fit_sv_tables(n,u,v,row_b(idx),row_s(idx),row_c(idx), &
                     one_table_candidate(k,is),cand(k,is))
             else
                call copy_table(one_table_candidate(k,is),cand(k,is))
                cand(k,is)%mode=2
                cand(k,is)%g=cand(k,is)%f
             endif
          enddo
          cycle
       endif
       if (im.eq.1) then
          b=row_b(idx)+row_s(idx)
          c=row_c(idx)
       else
          b=row_b(idx)
          c=row_s(idx)+row_c(idx)
       endif
       do i=1,n
          key(i)=huge(1d0)
          if (b(i).ne.0d0) key(i)=-c(i)/b(i)
       enddo
       call sort_index(n,key,order)
       do k=1,ncand
          if (cand_mode(k).ne.im.and.k.ne.1) cycle
          if (k.eq.1.and.im.ne.0) cycle
          call grid_table(cand_nu(k),cand_nv(k),cand_ipow(k),im,cand(k,is))
          call born_spread_fit_rows(n,u,v,b,c,cand(k,is),order)
       enddo
    enddo
    deallocate(idx,u,v,b,c,order,key)
  end subroutine fit_all_candidates

  logical function near_active(k,is)
! Whether candidate k's grid is next to the table applied in sector is:
! same edge power (any power while the unit table is applied) and at most a
! factor two finer or coarser in each direction.
    integer, intent(in) :: k,is
    integer :: nua,nva
    nua=active(is)%nu
    nva=active(is)%nv
    near_active=cand_nu(k).le.2*nua.and.2*cand_nu(k).ge.nua.and. &
         cand_nv(k).le.2*nva.and.2*cand_nv(k).ge.nva
    if (nua*nva.gt.1) near_active=near_active.and.cand_ipow(k).eq.active(is)%ipow
  end function near_active

  type(bs_table) function one_table_candidate(k,is) result(tab)
! The mode-1 candidate on the grid of mode-2 candidate k (already fitted).
    integer, intent(in) :: k,is
    integer :: j
    do j=2,ncand
       if (cand_mode(j).eq.1.and.cand_nu(j).eq.cand_nu(k).and. &
            cand_nv(j).eq.cand_nv(k).and.cand_ipow(j).eq.cand_ipow(k)) then
          call copy_table(cand(j,is),tab)
          return
       endif
    enddo
    call table_error('Born-spreading: no one-table candidate for a two-table grid')
  end function one_table_candidate

  subroutine fit_sv_tables(n,u,v,b,s,c,start,tab)
! Mode 2: minimise sum_i max(0,-(b_i f+s_i g+c_i)) over two normalised
! tables f (Born) and g (soft-virtual) on the grid of start, alternating
! exact fits of g (f fixed) and f (g fixed), from f=g=start%f.
    integer, intent(in) :: n
    double precision, intent(in) :: u(n),v(n),b(n),s(n),c(n)
    type(bs_table), intent(in) :: start
    type(bs_table), intent(inout) :: tab
    type(bs_table) :: work
    integer, allocatable :: cell(:)
    double precision, allocatable :: cc(:)
    double precision :: neg,neg_old
    integer :: i,round
    call grid_table(start%nu,start%nv,start%ipow,2,tab)
    tab%eu=start%eu
    tab%ev=start%ev
    tab%f=start%f
    tab%g=start%f
    call grid_table(start%nu,start%nv,start%ipow,0,work)
    work%eu=start%eu
    work%ev=start%ev
    allocate(cell(n),cc(n))
    do i=1,n
       cell(i)=table_cell(tab,u(i),v(i))
    enddo
    neg_old=two_table_neg()
    do round=1,sv_rounds
       ! g with f fixed
       do i=1,n
          cc(i)=b(i)*tab%f(cell(i))+c(i)
       enddo
       call born_spread_fit_rows(n,u,v,s,cc,work)
       tab%g=work%f
       ! f with g fixed
       do i=1,n
          cc(i)=s(i)*tab%g(cell(i))+c(i)
       enddo
       call born_spread_fit_rows(n,u,v,b,cc,work)
       tab%f=work%f
       neg=two_table_neg()
       if (neg_old-neg.le.sv_tol*neg_old) exit
       neg_old=neg
    enddo
    deallocate(cell,cc)
  contains
    double precision function two_table_neg()
      integer :: j
      two_table_neg=0d0
      do j=1,n
         two_table_neg=two_table_neg+max(0d0,-(b(j)*tab%f(cell(j))+ &
              s(j)*tab%g(cell(j))+c(j)))
      enddo
    end function two_table_neg
  end subroutine fit_sv_tables

  subroutine report_iteration(iteration,npoints,abs_per_point)
    integer, intent(in) :: iteration
    integer(kind=8), intent(in) :: npoints
    double precision, intent(in) :: abs_per_point
    integer :: is
    double precision :: norm
    norm=1d0
    if (npoints.gt.0) norm=1d0/dble(npoints)
    write(*,'(a,i3,a,i9,a)') ' Born spreading: iteration',iteration,', ', &
         nrows,' rows'
    write(*,'(a,3(1x,es10.3))') '   negative S mass per point, unit/applied/chosen table:', &
         last_unit_neg*norm,last_active_neg*norm,last_best_neg*norm
    if (abs_per_point.gt.0d0) write(*,'(a,f8.3,a,f8.3,a)') &
         '   relative to the ABS integral: ',100d0*last_unit_neg*norm/abs_per_point, &
         '% (unit), ',100d0*last_best_neg*norm/abs_per_point,'% (chosen)'
    write(*,'(a,es10.3,a,es10.3)') '   gain of the last refit:', &
         (last_previous_neg-last_best_neg)*norm,' +/- ',last_gain_err*norm
    do is=1,sig_nfks
       if (.not.have_cand(is)) cycle
       write(*,'(a,i4,a,i3,a,i3,a,f4.1,a,a)') '   sector',is,': ', &
            active(is)%nu,' x',active(is)%nv,' cells, edge power', &
            powers(active(is)%ipow),', spreads ',trim(mode_label(active(is)%mode))
    enddo
  end subroutine report_iteration

  function mode_label(mode) result(label)
    integer, intent(in) :: mode
    character(len=48) :: label
    select case (mode)
    case (1)
       label='Born and soft-virtual'
    case (2)
       label='Born and soft-virtual, separate tables'
    case default
       label='Born only'
    end select
  end function mode_label

  subroutine report_final
    integer :: is
    write(*,'(a,i3,a,i9,a)') ' Born spreading: final tables after',iterations_learned, &
         ' iterations (',nrows,' rows)'
    do is=1,sig_nfks
       if (.not.have_cand(is)) cycle
       write(*,'(a,i4,a,i3,a,i3,a,f4.1,a,es10.3)') '   sector',is,': ', &
            active(is)%nu,' x',active(is)%nv,' cells, edge power', &
            powers(active(is)%ipow),', largest factor',maxval(active(is)%f)
       if (active(is)%mode.eq.2) write(*,'(a,es10.3)') &
            '         separate soft-virtual table, largest factor',maxval(active(is)%g)
    enddo
  end subroutine report_final

!-----------------------------------------------------------------------
! Tables
!-----------------------------------------------------------------------
  subroutine unit_table(tab)
    type(bs_table), intent(inout) :: tab
    call grid_table(1,1,1,0,tab)
    tab%f=1d0
  end subroutine unit_table

  subroutine grid_table(nu,nv,ipow,mode,tab)
    integer, intent(in) :: nu,nv,ipow,mode
    type(bs_table), intent(inout) :: tab
    integer :: k
    if (allocated(tab%eu)) deallocate(tab%eu)
    if (allocated(tab%ev)) deallocate(tab%ev)
    if (allocated(tab%f)) deallocate(tab%f)
    if (allocated(tab%g)) deallocate(tab%g)
    tab%nu=nu
    tab%nv=nv
    tab%ipow=ipow
    tab%mode=mode
    allocate(tab%eu(0:nu),tab%ev(0:nv),tab%f(nu*nv),tab%g(nu*nv))
    do k=0,nu
       tab%eu(k)=(dble(k)/dble(nu))**powers(ipow)
    enddo
    do k=0,nv
       tab%ev(k)=(dble(k)/dble(nv))**powers(ipow)
    enddo
    tab%eu(nu)=1d0
    tab%ev(nv)=1d0
    tab%f=1d0
    tab%g=1d0
  end subroutine grid_table

  subroutine copy_table(from,to)
    type(bs_table), intent(in) :: from
    type(bs_table), intent(inout) :: to
    call grid_table(from%nu,from%nv,from%ipow,from%mode,to)
    to%eu=from%eu
    to%ev=from%ev
    to%f=from%f
    to%g=from%g
  end subroutine copy_table

  pure integer function find_bin(edges,n,x)
! Bin k (1..n) with edges(k-1) <= x < edges(k); x=1 is in the last bin.
    integer, intent(in) :: n
    double precision, intent(in) :: edges(0:n),x
    integer :: lo,hi,mid
    lo=0
    hi=n
    do while (hi-lo.gt.1)
       mid=(lo+hi)/2
       if (x.lt.edges(mid)) then
          hi=mid
       else
          lo=mid
       endif
    enddo
    find_bin=lo+1
  end function find_bin

  pure integer function table_cell(tab,u,v)
    type(bs_table), intent(in) :: tab
    double precision, intent(in) :: u,v
    table_cell=(find_bin(tab%eu,tab%nu,u)-1)*tab%nv+find_bin(tab%ev,tab%nv,v)
  end function table_cell

  pure double precision function table_value(tab,u,v)
    type(bs_table), intent(in) :: tab
    double precision, intent(in) :: u,v
    table_value=tab%f(table_cell(tab,u,v))
  end function table_value

  pure double precision function cell_area(tab,k)
    type(bs_table), intent(in) :: tab
    integer, intent(in) :: k
    integer :: iu,iv
    iu=(k-1)/tab%nv+1
    iv=k-(iu-1)*tab%nv
    cell_area=(tab%eu(iu)-tab%eu(iu-1))*(tab%ev(iv)-tab%ev(iv-1))
  end function cell_area

  double precision function born_spread_normalization(isector)
    integer, intent(in) :: isector
    integer :: k
    born_spread_normalization=0d0
    do k=1,active(isector)%nu*active(isector)%nv
       born_spread_normalization=born_spread_normalization+ &
            cell_area(active(isector),k)*active(isector)%f(k)
    enddo
  end function born_spread_normalization

  subroutine born_spread_table_cells(isector,nu,nv,mode)
    integer, intent(in) :: isector
    integer, intent(out) :: nu,nv,mode
    nu=active(isector)%nu
    nv=active(isector)%nv
    mode=active(isector)%mode
  end subroutine born_spread_table_cells

  subroutine born_spread_fit_sector(isector,n,u,v,b,c)
! Refit the applied table of a sector, on its own grid, to the given rows.
    integer, intent(in) :: isector,n
    double precision, intent(in) :: u(n),v(n),b(n),c(n)
    call born_spread_fit_rows(n,u,v,b,c,active(isector))
  end subroutine born_spread_fit_sector

  subroutine born_spread_table_values(isector,values)
    integer, intent(in) :: isector
    double precision, intent(out) :: values(*)
    values(1:active(isector)%nu*active(isector)%nv)=active(isector)%f
  end subroutine born_spread_table_values

  subroutine born_spread_install_table(isector,nu,nv,ipow,mode,values)
! Install a table directly (used by the tests).
    integer, intent(in) :: isector,nu,nv,ipow,mode
    double precision, intent(in) :: values(nu*nv)
    call grid_table(nu,nv,ipow,mode,active(isector))
    active(isector)%f=values
    born_spread_ready=.true.
  end subroutine born_spread_install_table

!-----------------------------------------------------------------------
! Exact minimiser of the sampled negative mass on one grid
!-----------------------------------------------------------------------
  subroutine born_spread_fit_rows(n,u,v,b,c,tab,presorted)
! Minimise sum_i max(0,-(b_i f(cell_i)+c_i)) subject to sum_k a_k f_k = 1,
! 0 <= f_k <= min(1/a_k,max_factor). Each cell's objective is convex and
! piecewise linear in f_k, with slope changes |b_i| at f=-c_i/b_i. Mass is
! allocated to the segments with the most negative slope per unit area
! first (bisection on that marginal cost); flat segments are filled to a
! common level as close to one as possible.
    integer, intent(in) :: n
    double precision, intent(in) :: u(n),v(n),b(n),c(n)
    type(bs_table), intent(inout) :: tab
    ! Optional row order by increasing -c/b, shared by all grids of a mode.
    integer, intent(in), optional :: presorted(n)
    integer :: ncell,i,k,nb,j,jj,p,ii
    integer, allocatable :: cell(:),bcell(:),order(:),start(:),cnt(:)
    integer, allocatable :: sstart(:),scount(:)
    double precision, allocatable :: t(:),jump(:),d0(:),area(:),cap(:)
    double precision, allocatable :: spos(:),srate(:),scale(:)
    double precision :: tt,slope,mass,remaining,lo,hi,mid,level
    integer :: nseg,iter
    ncell=tab%nu*tab%nv
    allocate(cell(n),d0(ncell),area(ncell),cap(ncell),scale(ncell))
    do k=1,ncell
       area(k)=cell_area(tab,k)
       cap(k)=min(1d0/area(k),max_factor)
    enddo
    d0=0d0
    scale=0d0
    nb=0
    do i=1,n
       cell(i)=table_cell(tab,u(i),v(i))
    enddo
    ! Breakpoints and initial slopes.
    allocate(t(n),jump(n),bcell(n))
    do ii=1,n
       i=ii
       if (present(presorted)) i=presorted(ii)
       if (b(i).eq.0d0) cycle
       k=cell(i)
       tt=-c(i)/b(i)
       if (b(i).gt.0d0) then
          if (.not.(tt.gt.0d0)) cycle          ! never negative for f >= 0
          d0(k)=d0(k)-b(i)
          scale(k)=scale(k)+b(i)
          if (tt.lt.cap(k)) then
             nb=nb+1
             t(nb)=tt
             jump(nb)=b(i)
             bcell(nb)=k
          endif
       else
          scale(k)=scale(k)-b(i)
          if (.not.(tt.gt.0d0)) then
             d0(k)=d0(k)-b(i)                  ! negative for every f > 0
          elseif (tt.lt.cap(k)) then
             nb=nb+1
             t(nb)=tt
             jump(nb)=-b(i)
             bcell(nb)=k
          endif
       endif
    enddo
    ! Sort the breakpoints by cell and position.
    allocate(order(nb))
    if (present(presorted)) then
       do j=1,nb
          order(j)=j
       enddo
    else
       call sort_index(nb,t,order)
    endif
    allocate(start(ncell+1),cnt(ncell))
    cnt=0
    do j=1,nb
       cnt(bcell(j))=cnt(bcell(j))+1
    enddo
    start(1)=1
    do k=1,ncell
       start(k+1)=start(k)+cnt(k)
    enddo
    allocate(spos(nb+ncell),srate(nb+ncell),sstart(ncell),scount(ncell))
    ! Stable placement of the t-sorted breakpoints into their cells.
    cnt=0
    block
      integer, allocatable :: placed(:)
      allocate(placed(nb))
      do jj=1,nb
         j=order(jj)
         k=bcell(j)
         placed(start(k)+cnt(k))=j
         cnt(k)=cnt(k)+1
      enddo
      ! Segments per cell: positions (segment starts) and marginal costs.
      nseg=0
      do k=1,ncell
         sstart(k)=nseg+1
         slope=d0(k)
         nseg=nseg+1
         spos(nseg)=0d0
         srate(nseg)=clean_slope(slope,scale(k))/area(k)
         p=start(k)
         do while (p.lt.start(k+1))
            tt=t(placed(p))
            do while (p.lt.start(k+1))
               if (t(placed(p)).ne.tt) exit
               slope=slope+jump(placed(p))
               p=p+1
            enddo
            nseg=nseg+1
            spos(nseg)=tt
            srate(nseg)=clean_slope(slope,scale(k))/area(k)
         enddo
         scount(k)=nseg-sstart(k)+1
      enddo
      deallocate(placed)
    end block
    ! Allocate the unit mass: first the strictly negative marginal costs.
    tab%f=0d0
    remaining=1d0
    mass=filled_mass(0d0)
    if (mass.ge.1d0) then
       lo=minval(srate(1:nseg))-1d0
       hi=0d0
       do iter=1,200
          mid=0.5d0*(lo+hi)
          if (mid.le.lo.or.mid.ge.hi) exit
          if (filled_mass(mid).ge.1d0) then
             hi=mid
          else
             lo=mid
          endif
       enddo
       call fill_to(lo,hi)
       remaining=0d0
    else
       call fill_to(0d0,0d0)
       remaining=1d0-mass
    endif
    ! Flat segments: raise them to a common level, closest to one.
    if (remaining.gt.0d0) then
       if (flat_mass(huge(1d0)).ge.remaining) then
          lo=0d0
          hi=maxval(cap)
          do iter=1,200
             mid=0.5d0*(lo+hi)
             if (mid.le.lo.or.mid.ge.hi) exit
             if (flat_mass(mid).ge.remaining) then
                hi=mid
             else
                lo=mid
             endif
          enddo
          level=hi
          call fill_flat(level)
          remaining=0d0
       else
          call fill_flat(huge(1d0))
          remaining=remaining-flat_mass(0d0)
       endif
    endif
    ! Positive marginal costs (only when negative slopes cannot take it all).
    if (remaining.gt.1d-15) then
       call fill_positive
    endif
    mass=0d0
    do k=1,ncell
       mass=mass+area(k)*tab%f(k)
    enddo
    if (.not.(mass.gt.0d0)) call table_error('Born-spreading fit lost its normalization')
    tab%f=tab%f/mass
    deallocate(cell,d0,area,cap,scale,t,jump,bcell,order,start,cnt)
    deallocate(spos,srate,sstart,scount)
  contains
    double precision function seg_end(k,s)
! End of segment s (1-based within cell k).
      integer, intent(in) :: k,s
      if (s.lt.scount(k)) then
         seg_end=spos(sstart(k)+s)
      else
         seg_end=cap(k)
      endif
    end function seg_end

    integer function nfilled(k,mu)
! Number of leading segments of cell k with marginal cost below mu.
      integer, intent(in) :: k
      double precision, intent(in) :: mu
      integer :: l,h,m
      l=0
      h=scount(k)
      do while (l.lt.h)
         m=(l+h+1)/2
         if (srate(sstart(k)+m-1).lt.mu) then
            l=m
         else
            h=m-1
         endif
      enddo
      nfilled=l
    end function nfilled

    double precision function filled_mass(mu)
      double precision, intent(in) :: mu
      integer :: kk,s
      filled_mass=0d0
      do kk=1,ncell
         s=nfilled(kk,mu)
         if (s.gt.0) filled_mass=filled_mass+area(kk)*seg_end(kk,s)
      enddo
    end function filled_mass

    subroutine fill_to(mlo,mhi)
! Fill every segment cheaper than mlo; distribute what is left of the unit
! mass over the segments with costs in [mlo,mhi) in proportion.
      double precision, intent(in) :: mlo,mhi
      integer :: kk,slo,shi
      double precision :: base,extra,frac,flo,fhi
      base=0d0
      extra=0d0
      do kk=1,ncell
         slo=nfilled(kk,mlo)
         shi=nfilled(kk,mhi)
         flo=0d0
         if (slo.gt.0) flo=seg_end(kk,slo)
         fhi=flo
         if (shi.gt.0) fhi=seg_end(kk,shi)
         base=base+area(kk)*flo
         extra=extra+area(kk)*(fhi-flo)
         tab%f(kk)=flo
      enddo
      if (mhi.gt.mlo.and.extra.gt.0d0) then
         frac=max(0d0,min(1d0,(1d0-base)/extra))
         do kk=1,ncell
            slo=nfilled(kk,mlo)
            shi=nfilled(kk,mhi)
            if (shi.le.slo) cycle
            fhi=seg_end(kk,shi)
            tab%f(kk)=tab%f(kk)+frac*(fhi-tab%f(kk))
         enddo
      endif
    end subroutine fill_to

    double precision function flat_top(kk)
! End of the flat segment of cell kk that starts at its current factor.
      integer, intent(in) :: kk
      integer :: s
      flat_top=tab%f(kk)
      s=nfilled(kk,0d0)
      if (s.ge.scount(kk)) return
      if (srate(sstart(kk)+s).ne.0d0) return
      flat_top=seg_end(kk,s+1)
    end function flat_top

    double precision function flat_mass(lev)
      double precision, intent(in) :: lev
      integer :: kk
      flat_mass=0d0
      do kk=1,ncell
         flat_mass=flat_mass+area(kk)*max(0d0,min(lev,flat_top(kk))-tab%f(kk))
      enddo
    end function flat_mass

    subroutine fill_flat(lev)
      double precision, intent(in) :: lev
      integer :: kk
      double precision :: top
      do kk=1,ncell
         top=flat_top(kk)
         tab%f(kk)=max(tab%f(kk),min(lev,top))
      enddo
    end subroutine fill_flat

    subroutine fill_positive
! Cheapest positive marginal costs first, by bisection on the cost.
      double precision :: plo,phi,pmid,m0
      integer :: it
      double precision, allocatable :: f0(:)
      allocate(f0(ncell))
      f0=tab%f
      m0=sum(area*f0)
      plo=0d0
      phi=maxval(srate(1:nseg))+1d0
      do it=1,200
         pmid=0.5d0*(plo+phi)
         if (pmid.le.plo.or.pmid.ge.phi) exit
         if (pos_mass(pmid,f0).ge.1d0) then
            phi=pmid
         else
            plo=pmid
         endif
      enddo
      call pos_fill(plo,phi,f0)
      deallocate(f0)
    end subroutine fill_positive

    double precision function pos_mass(mu,f0)
      double precision, intent(in) :: mu,f0(:)
      integer :: kk,s
      pos_mass=0d0
      do kk=1,ncell
         s=nfilled(kk,mu)
         if (s.gt.0) then
            pos_mass=pos_mass+area(kk)*max(f0(kk),seg_end(kk,s))
         else
            pos_mass=pos_mass+area(kk)*f0(kk)
         endif
      enddo
    end function pos_mass

    subroutine pos_fill(mlo,mhi,f0)
      double precision, intent(in) :: mlo,mhi,f0(:)
      integer :: kk,slo,shi
      double precision :: base,extra,frac,flo,fhi
      base=0d0
      extra=0d0
      do kk=1,ncell
         slo=nfilled(kk,mlo)
         shi=nfilled(kk,mhi)
         flo=f0(kk)
         if (slo.gt.0) flo=max(flo,seg_end(kk,slo))
         fhi=flo
         if (shi.gt.0) fhi=max(flo,seg_end(kk,shi))
         base=base+area(kk)*flo
         extra=extra+area(kk)*(fhi-flo)
         tab%f(kk)=flo
      enddo
      if (extra.gt.0d0) then
         frac=max(0d0,min(1d0,(1d0-base)/extra))
         do kk=1,ncell
            slo=nfilled(kk,mlo)
            shi=nfilled(kk,mhi)
            if (shi.le.slo) cycle
            fhi=max(f0(kk),seg_end(kk,shi))
            tab%f(kk)=tab%f(kk)+frac*(fhi-tab%f(kk))
         enddo
      endif
    end subroutine pos_fill
  end subroutine born_spread_fit_rows

  pure double precision function clean_slope(slope,scale)
! Slopes that cancel up to rounding are flat: they must take part in the
! closest-to-one levelling, not attract a sector's entire mass.
    double precision, intent(in) :: slope,scale
    clean_slope=slope
    if (abs(slope).le.slope_eps*scale) clean_slope=0d0
  end function clean_slope

  subroutine sort_index(n,key,idx)
! Heap sort: idx such that key(idx) is non-decreasing.
    integer, intent(in) :: n
    double precision, intent(in) :: key(*)
    integer, intent(out) :: idx(*)
    integer :: i,heap,tmp
    do i=1,n
       idx(i)=i
    enddo
    if (n.lt.2) return
    do i=n/2,1,-1
       call sift(i,n)
    enddo
    do heap=n,2,-1
       tmp=idx(1)
       idx(1)=idx(heap)
       idx(heap)=tmp
       call sift(1,heap-1)
    enddo
  contains
    subroutine sift(root,last)
      integer, intent(in) :: root,last
      integer :: r,child,t
      r=root
      do
         child=2*r
         if (child.gt.last) exit
         if (child.lt.last) then
            if (key(idx(child+1)).gt.key(idx(child))) child=child+1
         endif
         if (key(idx(child)).gt.key(idx(r))) then
            t=idx(r)
            idx(r)=idx(child)
            idx(child)=t
            r=child
         else
            exit
         endif
      enddo
    end subroutine sift
  end subroutine sort_index

!-----------------------------------------------------------------------
! Row storage
!-----------------------------------------------------------------------
  subroutine reset_rows
    call release_rows
    nrows=0
    thin_level=0
    thin_counter=0
    rows_seen=0
    point_counter=0
    rows_learned=0
  end subroutine reset_rows

  subroutine release_rows
    if (allocated(row_sector)) deallocate(row_sector,row_iter,row_point,row_u, &
         row_v,row_b,row_s,row_c)
    if (allocated(sec_start)) deallocate(sec_start,sec_rows)
    row_capacity=0
    nrows=0
  end subroutine release_rows

  subroutine append_row(is,u,v,b,s,c)
    integer, intent(in) :: is
    double precision, intent(in) :: u,v,b,s,c
    if (nrows.ge.max_rows) call thin_rows
    if (nrows.ge.row_capacity) call grow_rows(max(4096,min(max_rows,2*row_capacity)))
    nrows=nrows+1
    row_sector(nrows)=is
    row_iter(nrows)=learn_iter
    row_point(nrows)=point_counter
    row_u(nrows)=u
    row_v(nrows)=v
    row_b(nrows)=b
    row_s(nrows)=s
    row_c(nrows)=c
  end subroutine append_row

  subroutine grow_rows(newcap)
    integer, intent(in) :: newcap
    integer, allocatable :: itmp(:)
    integer(kind=8), allocatable :: ltmp(:)
    double precision, allocatable :: dtmp(:)
    if (newcap.le.row_capacity) return
    if (row_capacity.eq.0) then
       allocate(row_sector(newcap),row_iter(newcap),row_point(newcap),row_u(newcap), &
            row_v(newcap),row_b(newcap),row_s(newcap),row_c(newcap))
       row_capacity=newcap
       return
    endif
    allocate(ltmp(newcap)); ltmp(1:nrows)=row_point(1:nrows); call move_alloc(ltmp,row_point)
    allocate(itmp(newcap)); itmp(1:nrows)=row_sector(1:nrows); call move_alloc(itmp,row_sector)
    allocate(itmp(newcap)); itmp(1:nrows)=row_iter(1:nrows); call move_alloc(itmp,row_iter)
    allocate(dtmp(newcap)); dtmp(1:nrows)=row_u(1:nrows); call move_alloc(dtmp,row_u)
    allocate(dtmp(newcap)); dtmp(1:nrows)=row_v(1:nrows); call move_alloc(dtmp,row_v)
    allocate(dtmp(newcap)); dtmp(1:nrows)=row_b(1:nrows); call move_alloc(dtmp,row_b)
    allocate(dtmp(newcap)); dtmp(1:nrows)=row_s(1:nrows); call move_alloc(dtmp,row_s)
    allocate(dtmp(newcap)); dtmp(1:nrows)=row_c(1:nrows); call move_alloc(dtmp,row_c)
    row_capacity=newcap
  end subroutine grow_rows

  subroutine thin_rows
! Keep every second row with twice its weight; later rows are thinned alike.
    integer :: i,k
    k=0
    do i=2,nrows,2
       k=k+1
       row_sector(k)=row_sector(i)
       row_iter(k)=row_iter(i)
       row_point(k)=row_point(i)
       row_u(k)=row_u(i)
       row_v(k)=row_v(i)
       row_b(k)=2d0*row_b(i)
       row_s(k)=2d0*row_s(i)
       row_c(k)=2d0*row_c(i)
    enddo
    nrows=k
    thin_level=thin_level+1
    thin_counter=0
  end subroutine thin_rows

!-----------------------------------------------------------------------
! Table file
!-----------------------------------------------------------------------
  subroutine born_spread_write_table
    integer :: ios,is,k
    integer, parameter :: lun=72
    open(unit=lun,file='born_spreading.dat',status='replace',iostat=ios)
    if (ios.ne.0) then
       write(*,*) 'ERROR: cannot write born_spreading.dat'
       stop 1
    endif
    write(lun,'(a,1x,i3)') 'BORN_SPREAD',born_spread_version
    write(lun,*) sig_nexternal,sig_nincoming,sig_nfks,sig_ndim
    write(lun,*) iterations_learned,max(nrows,rows_learned),rows_seen
    do is=1,sig_nfks
       write(lun,*) is,active(is)%nu,active(is)%nv,active(is)%mode
       write(lun,'(65(1x,es24.16))') (active(is)%eu(k),k=0,active(is)%nu)
       write(lun,'(65(1x,es24.16))') (active(is)%ev(k),k=0,active(is)%nv)
       do k=1,active(is)%nu
          write(lun,'(64(1x,es24.16))') active(is)%f((k-1)*active(is)%nv+1:k*active(is)%nv)
       enddo
       ! Mode 2: the soft-virtual table follows, in the same layout.
       if (active(is)%mode.eq.2) then
          do k=1,active(is)%nu
             write(lun,'(64(1x,es24.16))') active(is)%g((k-1)*active(is)%nv+1:k*active(is)%nv)
          enddo
       endif
    enddo
    close(lun)
  end subroutine born_spread_write_table

  subroutine born_spread_load_table
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    integer :: ios,version,nexternal,nincoming,nfks,ndim_in,is,js,nu,nv,mode,k
    integer :: nit_in,nrows_in
    integer(kind=8) :: seen_in
    character(len=32) :: tag
    integer, parameter :: lun=71
    open(unit=lun,file='born_spreading.dat',status='old',iostat=ios)
    if (ios.ne.0) call table_error( &
         'Cannot open born_spreading.dat; rerun integration step 0 or set negweight_reduction = 0')
    read(lun,*,iostat=ios) tag,version
    if (ios.ne.0) call table_error('Unsupported born_spreading.dat format; rerun integration step 0')
    if (trim(tag).ne.'BORN_SPREAD'.or.version.ne.born_spread_version) &
         call table_error('Unsupported born_spreading.dat format; rerun integration step 0')
    read(lun,*,iostat=ios) nexternal,nincoming,nfks,ndim_in
    if (ios.ne.0) call table_error('Corrupt born_spreading.dat signature')
    if (nexternal.ne.sig_nexternal.or.nincoming.ne.sig_nincoming.or. &
         nfks.ne.sig_nfks.or.ndim_in.ne.sig_ndim) call table_error( &
         'born_spreading.dat belongs to an incompatible process; rerun step 0')
    read(lun,*,iostat=ios) nit_in,nrows_in,seen_in
    if (ios.ne.0) call table_error('Corrupt born_spreading.dat statistics')
    do is=1,sig_nfks
       read(lun,*,iostat=ios) js,nu,nv,mode
       if (ios.ne.0.or.js.ne.is.or.nu.lt.1.or.nv.lt.1.or.nu.gt.4096.or.nv.gt.4096 &
            .or.mode.lt.0.or.mode.ge.nmode) &
            call table_error('Corrupt born_spreading.dat table header')
       call grid_table(nu,nv,1,mode,active(is))
       read(lun,*,iostat=ios) (active(is)%eu(k),k=0,nu)
       if (ios.ne.0) call table_error('Corrupt born_spreading.dat edges')
       read(lun,*,iostat=ios) (active(is)%ev(k),k=0,nv)
       if (ios.ne.0) call table_error('Corrupt born_spreading.dat edges')
       read(lun,*,iostat=ios) (active(is)%f(k),k=1,nu*nv)
       if (ios.ne.0) call table_error('Corrupt born_spreading.dat table')
       call match_power(active(is))
       if (active(is)%eu(0).ne.0d0.or.active(is)%ev(0).ne.0d0.or. &
            active(is)%eu(nu).ne.1d0.or.active(is)%ev(nv).ne.1d0.or. &
            any(active(is)%eu(1:nu).le.active(is)%eu(0:nu-1)).or. &
            any(active(is)%ev(1:nv).le.active(is)%ev(0:nv-1))) &
            call table_error('born_spreading.dat has invalid cell edges')
       if (any(.not.ieee_is_finite(active(is)%f)).or.any(active(is)%f.lt.0d0)) &
            call table_error('born_spreading.dat contains invalid factors')
       if (abs(born_spread_normalization(is)-1d0).gt.1d-7) &
            call table_error('born_spreading.dat violates a sector normalization constraint')
       if (mode.eq.2) then
          read(lun,*,iostat=ios) (active(is)%g(k),k=1,nu*nv)
          if (ios.ne.0) call table_error('Corrupt born_spreading.dat soft-virtual table')
          if (any(.not.ieee_is_finite(active(is)%g)).or.any(active(is)%g.lt.0d0)) &
               call table_error('born_spreading.dat contains invalid soft-virtual factors')
          if (abs(sum([(cell_area(active(is),k)*active(is)%g(k),k=1,nu*nv)])-1d0) &
               .gt.1d-7) call table_error( &
               'born_spreading.dat violates a soft-virtual normalization constraint')
       endif
    enddo
    close(lun)
    iterations_learned=nit_in
    born_spread_ready=.true.
    born_spread_learning=.false.
    write(*,'(a,i3,a)') ' Loaded normalized born-spreading tables (learned in', &
         nit_in,' MINT0 iterations) from born_spreading.dat'
  end subroutine born_spread_load_table

  subroutine match_power(tab)
! Identify the edge power for the log (the edges themselves are used as read).
    type(bs_table), intent(inout) :: tab
    integer :: ip
    tab%ipow=1
    if (tab%nu.lt.2) return
    do ip=1,npower
       if (abs(tab%eu(1)-(1d0/tab%nu)**powers(ip)).le.1d-12) tab%ipow=ip
    enddo
  end subroutine match_power

!-----------------------------------------------------------------------
! Checks
!-----------------------------------------------------------------------
  subroutine check_fold(ifl)
    integer, intent(in) :: ifl
    if (ifl.lt.1.or.ifl.gt.born_spread_max_fold) &
         call table_error('Born-spreading fold out of range')
  end subroutine check_fold

  subroutine table_error(message)
    character(len=*), intent(in) :: message
    write(*,*) 'ERROR: ',trim(message)
    stop 1
  end subroutine table_error

  subroutine self_test
! The solver must reproduce two known optima on a 2x1 grid with edges
! u=0,1/4,1: every first-cell row needs f=4 and no second-cell row can
! become negative, so the whole unit mass goes to the first cell; without
! any row that can become negative the unit table is kept.
    type(bs_table) :: tab
    integer, parameter :: n=8
    double precision :: u(n),v(n),b(n),c(n)
    integer :: i
    call grid_table(2,1,1,0,tab)
    do i=1,n
       v(i)=0.5d0
       b(i)=1d0+i
       if (i.le.n/2) then
          u(i)=0.1d0
          c(i)=-4d0*b(i)
       else
          u(i)=0.6d0
          c(i)=0d0
       endif
    enddo
    call born_spread_fit_rows(n,u,v,b,c,tab)
    if (abs(tab%f(1)-4d0).gt.1d-10.or.abs(tab%f(2)).gt.1d-10) &
         call table_error('Born-spreading optimizer self-test failed')
    c=1d0
    call born_spread_fit_rows(n,u,v,b,c,tab)
    if (maxval(abs(tab%f-1d0)).gt.1d-10) &
         call table_error('Born-spreading tie-break self-test failed')
  end subroutine self_test

end module born_spreading

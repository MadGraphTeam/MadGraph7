module fold_tiling
! Tiled folding of the S events (MINT), and the automatic choice of the
! number of folds (the run_card's negweight_reduction, docs/fold_tiling.md).
!
! Folding with n=n_xi*n_y*n_phi folds evaluates an S event at n radiation
! points of the same Born point and sums them. MINT draws the flat
! (adaptive-grid cell) coordinates of xi, y and phi in the first 1/n_xi,
! 1/n_y and 1/n_phi of their ranges; the standard folding shifts them by
! 1/n_xi, 1/n_y and 1/n_phi. Split each of the three coordinates in 4 tiles:
! a point is then evaluated at the same relative position in the n tiles of
! an orbit, and the orbits are a partition of the 64 tiles. Any partition in
! orbits of n tiles is an unbiased folding, whichever tile of the drawing
! region labels an orbit; the standard one is the partition in shifted tiles.
!
! MINT0 runs unfolded and does not know the folding of the later steps. At
! its end, stencil probes evaluate Born points in all 64 tiles (S weights
! only, with the final grids and Born-spreading tables), and for every number
! of folds n=2,...,32 the partition of each channel that minimises the
! negative weight of the folded S events is learned. A partition in orbits
! of n serves every folding with n folds, so on the half of the probes it was
! not fitted to, the learned partition competes with the standard ones of
! all foldings with n folds, and the best is used by all of them (n_xi, n_y,
! n_phi in {1,2,4}). MINT1 and event generation read the partition of their
! folding from mint_grids.
!
! With negweight_reduction auto (fold_auto_max > 1), the probes also choose
! the job's folding for MINT1 and event generation: n folds make its events
! (sigma/|sigma|)^2 = (1-2f)^2 more efficient, f the fraction of negative
! weight, and the job takes the fewest folds (up to fold_auto_max) that no
! more folds beat by the gains their doublings require: as many folds as
! still help. A doubling from n to 2n folds adds n evaluations of the S
! event per point, so it must gain 2% per added evaluation, and at least 5%
! (5%, 5%, 8%, 16%, 32%, 64% for the doublings up to 64 folds). The job's
! absolute and negative weight come from the ordinary points of the last
! MINT0 iteration; the negative weight of its S events with n folds, from
! the held-out probes (which see neither the virtual residual, never
! folded, nor the H events). A job whose S events cannot gain 5% even if
! all their negative weight cancelled is not probed.
!
! Born-dependent folding (FKS_params #FoldBornDependent, with
! negweight_reduction auto and vector_size 1): the job may fold only the
! points whose Born hardness h=2 max(pT)/sqrt(s) (final-state Born
! particles, partonic c.m. energy) lies below or above a decile of the h
! of its probes. Every point evaluates first a member of its orbit drawn at
! random; where the Born is not to be folded, that fold alone, times n, is
! the point (the other folds are skipped). Both the decision (a function
! of the Born only) and the random member keep the folding unbiased. Among
! all foldings with up to fold_auto_max folds and these regions, the
! held-out probes choose the one with the largest efficiency gain over the
! gain required for its average number of added S evaluations per point
! (the requirement of the automatic folding, interpolated linearly in it),
! and at least the gain the automatic folding requires of its first
! doubling (5%), however few points it folds.
! The rule is written to mint_grids (FTB record) for MINT1 and generation.
  implicit none
  private
  integer, parameter, public :: ft_axis=4                         ! tiles per coordinate
  integer, parameter, public :: ft_tiles=ft_axis**3               ! 64
  integer, parameter :: ncfg=26                                   ! foldings with tiles
  integer, parameter :: nsizes=5                                  ! n=2,4,8,16,32
  ! The foldings (n_xi,n_y,n_phi), each in {1,2,4}, with more than one fold
  integer :: cfg_n(3,ncfg)=0
  logical, public :: fold_tiling_active=.false.                   ! tiled folding in this run
  logical, public :: fold_tiling_ready=.false.                    ! partitions in use
  integer, public :: ft_n=1                                       ! folds of the run
  integer :: ft_fold(3)=1,ft_cfg=0,ft_maxchan=0
  integer, public :: ft_probes=0                                  ! stencil probes per job
  ! Automatic folding: the most folds a job may choose (0: none to choose),
  ! whether learned partitions are used, and the chosen folding
  ! (n_xi,n_y,n_phi).
  integer, public :: ft_auto_max=0
  logical :: ft_learn=.true.
  integer, public :: ft_choice(3)=1
  ! The gain that a doubling of the folds from n to 2n must bring to the
  ! automatic folding: at least ft_auto_gain, and ft_auto_gain_per_fold for
  ! each of the n evaluations it adds per point (fold_tiling_doubling_gain).
  ! An explicit folding learns its partitions where folding could gain
  ! ft_explicit_gain.
  double precision, parameter :: ft_auto_gain=0.05d0,ft_auto_gain_per_fold=0.02d0
  double precision, parameter :: ft_explicit_gain=0.03d0
  double precision :: ft_gain_per_doubling=ft_explicit_gain,ft_gain_per_fold=0d0
  integer, parameter :: ft_min_odd_probes=25
  ! The layout of 2**k folds that a job chooses (with tiling only the number
  ! matters; without, the best standard foldings found for W+jet).
  integer, parameter :: auto_layout(3,0:6)=reshape([1,1,1, 1,2,1, 2,2,1, &
       2,2,2, 4,2,2, 4,4,2, 4,4,4],[3,7])
  ! Absolute and negative weight of the S and H events (A_S,N_S,A_H,N_H)
  ! of the ordinary points of the current MINT0 iteration.
  logical, public :: ft_collect_masses=.false.
  double precision, public :: ft_mass(4)=0d0
  ! tiles(i,cfg,ch), i=m+n*o: tile (16*ixi+4*iy+iphi, 0..63) of member m
  ! (0..n-1) of orbit o (0..64/n-1); learned(cfg,ch): not the standard one.
  integer, allocatable :: tiles(:,:,:)
  logical, allocatable :: learned(:,:)
  ! heldout(is,ch): negative S weight on the odd probes of the partition
  ! with 2**is folds that the fit chose, before it was refined on all
  ! probes (the automatic folding needs it out of sample); -1: not fitted.
  double precision, allocatable :: heldout(:,:)
  ! Probe bank: S weights of each probe in its 64 tiles, per flavour.
  integer :: nprobe=0,nvals=0,probe_channel_now=0
  integer, allocatable :: probe_chan(:),probe_nfl(:),probe_ptr(:)
  double precision, allocatable :: probe_val(:)
  ! Values of the probes selected for a fit, sel(k,t): k runs over the
  ! (probe,flavour) pairs, t over the tiles.
  integer :: nsel=0
  double precision, allocatable :: sel(:,:)
  ! Born-dependent folding: whether the option is on in this step, the rule
  ! (dir 0: no rule; 1: fold where h < thr; -1: fold where h > thr; with
  ! ft_rule_n folds), and per point its hardness h (-1: unknown, folded),
  ! the orbit member evaluated first, and whether the other folds are
  ! skipped. probe_h: hardness of each probe; probe_neg(p,k): negative S
  ! weight of probe p folded with 2**k folds, out of sample (k=0: unfolded).
  logical, public :: ft_born_on=.false.
  integer :: ft_rule_dir=0,ft_rule_n=0
  double precision :: ft_rule_thr=0d0
  double precision :: ft_point_h=-1d0
  integer :: ft_shift=0
  logical, public :: ft_skip=.false.
  integer(kind=8) :: ft_points=0,ft_skipped=0
  double precision, allocatable :: probe_h(:),probe_neg(:,:)
  public :: fold_tiling_configure,fold_tiling_set_folding,fold_tiling_cells
  public :: fold_tiling_standard,fold_tiling_begin_probe,fold_tiling_record_probe
  public :: fold_tiling_fit,fold_tiling_write,fold_tiling_read,fold_tiling_tile
  public :: fold_tiling_partition_cost,fold_tiling_install,fold_tiling_nprobe
  public :: fold_tiling_set_mode,fold_tiling_reset_masses,fold_tiling_worth_probing
  public :: fold_tiling_decide,fold_tiling_write_choice,fold_tiling_clear_probes
  public :: fold_tiling_heldout,fold_tiling_doubling_gain
  public :: fold_tiling_set_born,fold_tiling_rule_applies,fold_tiling_begin_point
  public :: fold_tiling_set_point_h,fold_tiling_after_first_fold,fold_tiling_born_hardness
  public :: fold_tiling_report_born
contains

  subroutine set_configs
    integer :: a,b,c,i
    integer, parameter :: v(3)=[1,2,4]
    i=0
    do a=1,3
       do b=1,3
          do c=1,3
             if (v(a)*v(b)*v(c).lt.2) cycle
             i=i+1
             cfg_n(:,i)=[v(a),v(b),v(c)]
          enddo
       enddo
    enddo
  end subroutine set_configs

  integer function config_index(nf)
    integer, intent(in) :: nf(3)
    integer :: c
    if (cfg_n(1,1).eq.0) call set_configs
    config_index=0
    do c=1,ncfg
       if (all(cfg_n(:,c).eq.nf)) config_index=c
    enddo
  end function config_index

  subroutine fold_tiling_configure(enabled,maxchan,nprobes)
    logical, intent(in) :: enabled
    integer, intent(in) :: maxchan,nprobes
    integer :: ch,c
    if (cfg_n(1,1).eq.0) call set_configs
    fold_tiling_active=enabled
    ft_probes=nprobes
    fold_tiling_ready=.false.
    nprobe=0
    nvals=0
    ft_maxchan=maxchan
    if (allocated(tiles)) deallocate(tiles,learned)
    if (allocated(heldout)) deallocate(heldout)
    if (.not.enabled) return
    allocate(tiles(0:ft_tiles-1,ncfg,maxchan),learned(ncfg,maxchan))
    allocate(heldout(nsizes,maxchan))
    heldout=-1d0
    do ch=1,maxchan
       do c=1,ncfg
          call standard_tiles(cfg_n(:,c),.false.,tiles(:,c,ch))
       enddo
    enddo
    learned=.false.
  end subroutine fold_tiling_configure

  subroutine fold_tiling_set_folding(nxi,ny,nphi)
! The folding of this step. Unfolded steps (MINT0) use no partition.
    integer, intent(in) :: nxi,ny,nphi
    ft_fold=[nxi,ny,nphi]
    ft_n=nxi*ny*nphi
    ft_cfg=0
    if (.not.fold_tiling_active.or.ft_n.lt.2) return
    ft_cfg=config_index(ft_fold)
    if (ft_cfg.eq.0) then
       write(*,*) 'Tiled folding needs a folding of 1, 2 or 4 in xi, y and phi:',ft_fold
       stop 1
    endif
  end subroutine fold_tiling_set_folding

  subroutine standard_tiles(nf,quarter,t)
! The standard folding nf=(n_xi,n_y,n_phi): the orbit of tile (b1,b2,b3) of
! the first 4/n_xi x 4/n_y x 4/n_phi tiles has its members shifted by 4/n_xi,
! 4/n_y and 4/n_phi tiles. With quarter (n_phi=2), the phi tiles are paired
! as (0,1) and (2,3) instead of (0,2) and (1,3) (quarter-shift phi).
    integer, intent(in) :: nf(3)
    logical, intent(in) :: quarter
    integer, intent(out) :: t(0:ft_tiles-1)
    integer :: b1,b2,b3,a1,a2,a3,o,m,n,s(3),p
    n=product(nf)
    s=ft_axis/nf
    do b1=0,s(1)-1
       do b2=0,s(2)-1
          do b3=0,s(3)-1
             o=(b1*s(2)+b2)*s(3)+b3
             do a1=0,nf(1)-1
                do a2=0,nf(2)-1
                   do a3=0,nf(3)-1
                      m=(a1*nf(2)+a2)*nf(3)+a3
                      p=b3+a3*s(3)
                      if (quarter.and.nf(3).eq.2) p=2*b3+a3
                      t(m+n*o)=ft_axis*(ft_axis*(b1+a1*s(1))+b2+a2*s(2))+p
                   enddo
                enddo
             enddo
          enddo
       enddo
    enddo
  end subroutine standard_tiles

  subroutine fold_tiling_standard(nxi,ny,nphi,t)
    integer, intent(in) :: nxi,ny,nphi
    integer, intent(out) :: t(0:ft_tiles-1)
    call standard_tiles([nxi,ny,nphi],.false.,t)
  end subroutine fold_tiling_standard

  integer function fold_tiling_tile(i,ch)
! Tile i (=m+n*o) of the partition of the run's folding in channel ch.
    integer, intent(in) :: i,ch
    fold_tiling_tile=tiles(i,ft_cfg,ch)
  end function fold_tiling_tile

  subroutine fold_tiling_install(nxi,ny,nphi,ch,t,is_learned)
! Set a partition (tests and mint_grids).
    integer, intent(in) :: nxi,ny,nphi,ch,t(0:ft_tiles-1)
    logical, intent(in) :: is_learned
    integer :: c
    c=config_index([nxi,ny,nphi])
    if (c.eq.0) stop 'Tiled folding: no such folding'
    tiles(:,c,ch)=t
    learned(c,ch)=is_learned
  end subroutine fold_tiling_install

  subroutine fold_tiling_cells(ch,nint,ncell,kfold,icell)
! Cells of fold kfold(1:3) of a point drawn in cells ncell(1:3) of the first
! 1/n_xi, 1/n_y and 1/n_phi of the nint cells of xi, y and phi: the tile of
! the draw labels the orbit, the fold its member, and the position in the
! tile is kept.
    integer, intent(in) :: ch,nint,ncell(3),kfold(3)
    integer, intent(out) :: icell(3)
    integer :: q,o,m,t,s(3),b(3),k
    q=nint/ft_axis
    s=ft_axis/ft_fold
    b=(ncell-1)/q
    o=(b(1)*s(2)+b(2))*s(3)+b(3)
    m=((kfold(1)-1)*ft_fold(2)+kfold(2)-1)*ft_fold(3)+kfold(3)-1
    ! Born-dependent folding starts at a random member of the orbit.
    if (ft_shift.ne.0) m=mod(m+ft_shift,ft_n)
    t=tiles(m+ft_n*o,ft_cfg,ch)
    b=[t/(ft_axis*ft_axis),mod(t/ft_axis,ft_axis),mod(t,ft_axis)]
    do k=1,3
       icell(k)=b(k)*q+mod(ncell(k)-1,q)+1
    enddo
  end subroutine fold_tiling_cells

!-----------------------------------------------------------------------
! Probes
!-----------------------------------------------------------------------
  subroutine fold_tiling_begin_probe(ch)
    integer, intent(in) :: ch
    probe_channel_now=ch
  end subroutine fold_tiling_begin_probe

  integer function fold_tiling_nprobe()
    fold_tiling_nprobe=nprobe
  end function fold_tiling_nprobe

  subroutine fold_tiling_record_probe(nfl,nfolds,values)
! values(j,k): S weight of flavour j in fold k of a (4,4,4) stencil, whose
! fold k lies in tile k-1 (phi runs fastest, then y, as the folds).
    integer, intent(in) :: nfl,nfolds
    double precision, intent(in) :: values(nfl,nfolds)
    integer :: k,j
    if (.not.fold_tiling_active.or.nfl.lt.1) return
    if (nfolds.ne.ft_tiles) stop 'Fold tiling probe without 64 folds'
    call grow(nprobe+1,nvals+nfl*ft_tiles)
    nprobe=nprobe+1
    probe_chan(nprobe)=probe_channel_now
    probe_nfl(nprobe)=nfl
    probe_ptr(nprobe)=nvals
    probe_h(nprobe)=ft_point_h
    do k=1,ft_tiles
       do j=1,nfl
          probe_val(nvals+(k-1)*nfl+j)=values(j,k)
       enddo
    enddo
    nvals=nvals+nfl*ft_tiles
  end subroutine fold_tiling_record_probe

  subroutine grow(np,nv)
    integer, intent(in) :: np,nv
    integer, allocatable :: itmp(:)
    double precision, allocatable :: dtmp(:)
    integer :: cap
    if (.not.allocated(probe_chan)) then
       allocate(probe_chan(256),probe_nfl(256),probe_ptr(256),probe_val(65536),probe_h(256))
    endif
    if (np.gt.size(probe_chan)) then
       cap=2*size(probe_chan)
       allocate(itmp(cap)); itmp(1:nprobe)=probe_chan(1:nprobe); call move_alloc(itmp,probe_chan)
       allocate(itmp(cap)); itmp(1:nprobe)=probe_nfl(1:nprobe); call move_alloc(itmp,probe_nfl)
       allocate(itmp(cap)); itmp(1:nprobe)=probe_ptr(1:nprobe); call move_alloc(itmp,probe_ptr)
       allocate(dtmp(cap)); dtmp(1:nprobe)=probe_h(1:nprobe); call move_alloc(dtmp,probe_h)
    endif
    if (nv.gt.size(probe_val)) then
       cap=max(2*size(probe_val),nv)
       allocate(dtmp(cap)); dtmp(1:nvals)=probe_val(1:nvals); call move_alloc(dtmp,probe_val)
    endif
  end subroutine grow

!-----------------------------------------------------------------------
! Fit
!-----------------------------------------------------------------------
  logical function probe_in(np,parity)
! Whether the np-th probe of a channel is in the set: parity 0 the even
! probes, 1 the odd ones, 2 all, 3 and 4 the two halves of the odd ones
! (np = 1 and 3 mod 4).
    integer, intent(in) :: np,parity
    select case(parity)
    case(0,1)
       probe_in=mod(np,2).eq.parity
    case(3)
       probe_in=mod(np,4).eq.1
    case(4)
       probe_in=mod(np,4).eq.3
    case default
       probe_in=.true.
    end select
  end function probe_in

  subroutine select_probes(ch,parity)
! sel(k,t) for the probes of channel ch in the set parity (probe_in).
    integer, intent(in) :: ch,parity
    integer :: p,np,k,j,t
    nsel=0
    np=0
    do p=1,nprobe
       if (probe_chan(p).ne.ch) cycle
       np=np+1
       if (.not.probe_in(np,parity)) cycle
       nsel=nsel+probe_nfl(p)
    enddo
    if (allocated(sel)) deallocate(sel)
    allocate(sel(max(nsel,1),0:ft_tiles-1))
    k=0
    np=0
    do p=1,nprobe
       if (probe_chan(p).ne.ch) cycle
       np=np+1
       if (.not.probe_in(np,parity)) cycle
       do j=1,probe_nfl(p)
          k=k+1
          do t=0,ft_tiles-1
             sel(k,t)=probe_val(probe_ptr(p)+t*probe_nfl(p)+j)
          enddo
       enddo
    enddo
  end subroutine select_probes

  double precision function selected_cost(n,t)
! Negative S weight of the folded events of the selected probes with the
! partition t in orbits of n tiles.
    integer, intent(in) :: n,t(0:ft_tiles-1)
    integer :: o,m,k
    double precision :: s
    selected_cost=0d0
    do o=0,ft_tiles/n-1
       do k=1,nsel
          s=0d0
          do m=0,n-1
             s=s+sel(k,t(m+n*o))
          enddo
          selected_cost=selected_cost+max(0d0,-s)
       enddo
    enddo
  end function selected_cost

  double precision function fold_tiling_partition_cost(n,t,ch,parity)
! Negative S weight of the folded events of the probes of channel ch
! (parity 0: even probes, 1: odd ones, 2: all) with the partition t in
! orbits of n tiles.
    integer, intent(in) :: n,t(0:ft_tiles-1),ch,parity
    call select_probes(ch,parity)
    fold_tiling_partition_cost=selected_cost(n,t)
  end function fold_tiling_partition_cost

  subroutine fold_tiling_fit(min_probes)
! Learn, per channel and number of folds n, the partition with the least
! negative S weight on the even probes: local search by swaps of tiles
! between orbits, from the standard partitions of all foldings with n folds
! (and their quarter-shift phi variants) and from random ones. On the odd
! probes it competes with those standard partitions; the best is used by
! every folding with n folds (a learned winner is then refined on all
! probes).
    integer, intent(in) :: min_probes
    integer, parameter :: nstart=4
    integer :: ch,np,is,n,c,start,ihalf
    integer :: best(0:ft_tiles-1),trial(0:ft_tiles-1),std(0:ft_tiles-1)
    integer :: learned_t(0:ft_tiles-1)
    double precision :: cbest,cost,learned_odd,best_std,win_cost,cv_cost
    integer :: best_cfg
    logical :: win_learned,best_q
    integer(kind=8) :: seed
    if (.not.(fold_tiling_active.and.ft_learn)) return
    if (ft_born_on) call reset_probe_neg
    do ch=1,ft_maxchan
       np=0
       if (nprobe.gt.0) np=count(probe_chan(1:nprobe).eq.ch)
       if (np.eq.0) cycle
       if (np.lt.min_probes) then
          write(*,'(a,i3,a,i6,a)') ' Fold tiling: channel',ch,':',np, &
               ' probes, standard folding'
          cycle
       endif
       do is=1,nsizes
          n=2**is
          ! Fit on the even probes.
          call select_probes(ch,0)
          cbest=huge(1d0)
          do c=1,ncfg
             if (product(cfg_n(:,c)).ne.n) cycle
             call standard_tiles(cfg_n(:,c),.false.,trial)
             call local_search(n,trial,cost)
             if (cost.lt.cbest) then
                best=trial
                cbest=cost
             endif
             if (cfg_n(3,c).ne.2) cycle
             call standard_tiles(cfg_n(:,c),.true.,trial)
             call local_search(n,trial,cost)
             if (cost.lt.cbest) then
                best=trial
                cbest=cost
             endif
          enddo
          seed=12345_8+977_8*ch+31_8*n
          do start=1,nstart
             call random_partition(trial,seed)
             call local_search(n,trial,cost)
             if (cost.lt.cbest) then
                best=trial
                cbest=cost
             endif
          enddo
          ! Validate on the odd probes: the learned partition against the
          ! standard ones of all foldings with n folds (and their quarter-
          ! shift phi variants). Any of them serves every folding with n
          ! folds, so the one with the least negative weight is used by all.
          ! The negative weight that this choice leaves, for the automatic
          ! folding, is cross-validated: the winner on one half of the odd
          ! probes is measured on the other half, both ways (the minimum
          ! over the candidates on the probes that measure it would be
          ! biased low).
          learned_t=best
          cv_cost=0d0
          do ihalf=3,4
             call select_probes(ch,ihalf)
             call compete(n,learned_t,trial,win_cost,win_learned,best_std,best_cfg,best_q)
             call select_probes(ch,7-ihalf)
             cv_cost=cv_cost+selected_cost(n,trial)
             ! The same out-of-sample weights, probe by probe.
             if (ft_born_on) call store_probe_neg(ch,7-ihalf,is,n,trial)
          enddo
          call select_probes(ch,1)
          learned_odd=selected_cost(n,learned_t)
          call compete(n,learned_t,best,win_cost,win_learned,best_std,best_cfg,best_q)
          heldout(is,ch)=cv_cost
          if (win_learned) then
             call select_probes(ch,2)
             call local_search(n,best,cost)
          endif
          do c=1,ncfg
             if (product(cfg_n(:,c)).ne.n) cycle
             tiles(:,c,ch)=best
             call standard_tiles(cfg_n(:,c),.false.,std)
             learned(c,ch)=any(best.ne.std)
          enddo
          write(*,'(a,i3,a,i3,a,i6,a,es10.3,a,3i2,a,a,es10.3,a,a)') &
               ' Fold tiling: channel',ch,',',n,' folds:',np, &
               ' probes; held-out negative S weight, learned',learned_odd, &
               ', best standard (',cfg_n(:,best_cfg),merge('q',' ',best_q),')',best_std, &
               '; using the ',trim(merge('learned partition','best standard one',win_learned))
       enddo
    enddo
    fold_tiling_ready=.true.
  end subroutine fold_tiling_fit

  subroutine compete(n,learned_t,winner,win_cost,win_learned,best_std,best_cfg,best_q)
! On the selected probes, the learned partition learned_t against the
! standard ones of all foldings with n folds and their quarter-shift phi
! variants: the one with the least negative weight wins (winner, its cost
! win_cost, whether it is the learned one), and the best standard one
! (best_std, of folding best_cfg, quarter-shift if best_q).
    integer, intent(in) :: n,learned_t(0:ft_tiles-1)
    integer, intent(out) :: winner(0:ft_tiles-1),best_cfg
    double precision, intent(out) :: win_cost,best_std
    logical, intent(out) :: win_learned,best_q
    integer :: c,iq,std(0:ft_tiles-1)
    double precision :: std_cost
    winner=learned_t
    win_cost=selected_cost(n,learned_t)
    win_learned=.true.
    best_std=huge(1d0)
    best_cfg=0
    best_q=.false.
    do c=1,ncfg
       if (product(cfg_n(:,c)).ne.n) cycle
       do iq=0,merge(1,0,cfg_n(3,c).eq.2)
          call standard_tiles(cfg_n(:,c),iq.eq.1,std)
          std_cost=selected_cost(n,std)
          if (std_cost.lt.best_std) then
             best_std=std_cost
             best_cfg=c
             best_q=iq.eq.1
          endif
          if (std_cost.lt.win_cost) then
             win_cost=std_cost
             win_learned=.false.
             winner=std
          endif
       enddo
    enddo
  end subroutine compete

  subroutine fold_tiling_clear_probes
! The probes are not needed after the fit and the folding choice.
    nprobe=0
    nvals=0
    if (allocated(sel)) deallocate(sel)
  end subroutine fold_tiling_clear_probes

  subroutine fold_tiling_set_mode(learn,auto_max,collect)
! learn: tile partitions are learned and used; auto_max: with
! negweight_reduction auto in MINT0, the most folds this job may choose
! (else 0); collect: this step records the S and H weight of its points
! (MINT0).
    logical, intent(in) :: learn,collect
    integer, intent(in) :: auto_max
    ft_learn=learn
    ft_auto_max=auto_max
    ! The automatic folding doubles the folds from n to 2n while that makes
    ! the job's events at least max(5%, 2% n) more efficient; an explicit
    ! folding learns its partitions where folding could gain 3%.
    ft_gain_per_doubling=ft_explicit_gain
    ft_gain_per_fold=0d0
    if (auto_max.ge.2) then
       ft_gain_per_doubling=ft_auto_gain
       ft_gain_per_fold=ft_auto_gain_per_fold
    endif
    ft_choice=1
    ft_collect_masses=collect.and.fold_tiling_active
    ft_mass=0d0
  end subroutine fold_tiling_set_mode

  subroutine fold_tiling_reset_masses
! A new MINT0 iteration: its points replace the earlier ones (the
! Born-spreading tables change between iterations).
    ft_mass=0d0
  end subroutine fold_tiling_reset_masses

  logical function fold_tiling_worth_probing()
! Could folding gain ft_gain_per_doubling even if all negative S weight
! cancelled? (sigma/|sigma|)^2 grows by (A/(A-2N_S))^2 then.
    double precision :: a
    a=ft_mass(1)+ft_mass(3)
    fold_tiling_worth_probing=.false.
    if (a.le.0d0) return
    fold_tiling_worth_probing=(a/max(a-2d0*ft_mass(2),1d-300*a))**2.ge. &
         1d0+ft_gain_per_doubling
  end function fold_tiling_worth_probing

  subroutine fold_tiling_decide(npoints,nattempted)
! The folding of MINT1 and event generation (negweight_reduction auto): see the
! module header. npoints: the points of the last MINT0 iteration (those of
! ft_mass); nattempted: the probes evaluated (those without S events are
! not recorded). Per point, A and N are the job's absolute and negative
! weight; the held-out probes give the negative weight that the S events
! keep with 2**k folds, nfold(k): the virtual residual and the H events
! are not folded. ratio(k): (sigma/|sigma|)^2 with 2**k folds over its
! value unfolded.
    integer, intent(in) :: npoints,nattempted
    integer :: ch,k,kmax,kbest,m,c,t(0:ft_tiles-1),i,nodd,nrec
    double precision :: neg(0:6),a,n,an,ratio(0:6),fneg(0:6),nfold(0:6),removed,need
    logical :: better
    character(len=200) :: line
    ft_choice=1
    if (ft_auto_max.lt.2) return
    if (ft_born_on) then
       call decide_born(npoints,nattempted)
       return
    endif
    kmax=0
    do while (2**(kmax+1).le.min(ft_auto_max,ft_tiles))
       kmax=kmax+1
    enddo
    neg=0d0
    nodd=0
    do ch=1,ft_maxchan
       call select_probes(ch,1)
       if (nsel.eq.0) cycle
       nodd=nodd+count_probes(ch,1)
       do i=0,ft_tiles-1
          t(i)=i
       enddo
       neg(0)=neg(0)+selected_cost(1,t)
       do k=1,kmax
          ! A fitted partition was refined on all probes: use its cost on
          ! the odd probes from before (out of sample).
          if (ft_learn.and.k.le.nsizes) then
             if (heldout(k,ch).ge.0d0) then
                neg(k)=neg(k)+heldout(k,ch)
                cycle
             endif
          endif
          c=config_index(auto_layout(:,k))
          if (ft_learn) then
             t=tiles(:,c,ch)
          else
             call standard_tiles(auto_layout(:,k),auto_layout(3,k).eq.2,t)
          endif
          neg(k)=neg(k)+selected_cost(2**k,t)
       enddo
    enddo
    nrec=nprobe
    a=(ft_mass(1)+ft_mass(3))/max(npoints,1)
    n=(ft_mass(2)+ft_mass(4))/max(npoints,1)
    if (nodd.lt.ft_min_odd_probes.or.neg(0).le.0d0.or.a.le.0d0.or.n.le.0d0 &
         .or.nattempted.le.0) then
       write(*,'(a,i5,a)') ' Fold tiling: automatic folding: 1 fold (',nodd, &
            ' held-out probes, no negative S weight to fold away)'
       return
    endif
    do k=0,kmax
       ! per point: the held-out sum scaled to all recorded probes, over the
       ! probes evaluated
       nfold(k)=neg(k)*dble(nrec)/dble(nodd)/dble(nattempted)
    enddo
    ! (sigma/|sigma|)^2 measures no gain for a job whose signed integral is
    ! not positive: it is not folded.
    if (a.le.2d0*n) then
       write(*,'(a)') ' Fold tiling: automatic folding: 1 fold (signed integral not positive)'
       return
    endif
    do k=0,kmax
       ! folding cannot remove more negative weight than the job has, nor
       ! more than its positive weight
       removed=min(nfold(0)-nfold(k),n,a-n)
       an=a-2d0*removed
       ratio(k)=(a/an)**2
       fneg(k)=(n-removed)/an
    enddo
    ! The fewest folds that no more folds beat by the gains their doublings
    ! require.
    kbest=kmax
    do k=0,kmax
       better=.false.
       need=ratio(k)
       do m=k+1,kmax
          need=need*(1d0+fold_tiling_doubling_gain(m-1))
          if (ratio(m).ge.need) better=.true.
       enddo
       if (.not.better) then
          kbest=k
          exit
       endif
    enddo
    ft_choice=auto_layout(:,kbest)
    write(line,'(a,f7.4,a,f6.3,a,f6.3,a)') ' Fold tiling: automatic folding: foldable negative S weight', &
         min(nfold(0)/n,9.9999d0),' of the negative weight; a doubling n -> 2n must gain max(', &
         ft_gain_per_doubling,',',ft_gain_per_fold,' n)'
    write(*,'(a)') trim(line)
    do k=0,kmax
       write(line,'(a,i3,a,f7.4,a,f8.5)') ' Fold tiling: automatic folding:',2**k, &
            ' folds, negative fraction',fneg(k),', relative efficiency',ratio(k)
       write(*,'(a)') trim(line)
    enddo
    write(*,'(a,3i2,a,i3,a)') ' Fold tiling: automatic folding chooses',ft_choice, &
         ' (',2**kbest,' folds)'
  end subroutine fold_tiling_decide

!-----------------------------------------------------------------------
! Born-dependent folding
!-----------------------------------------------------------------------
  subroutine fold_tiling_set_born(on)
! Whether Born-dependent folding is on in this step (the driver checks the
! conditions: negweight_reduction auto, vector_size 1).
    logical, intent(in) :: on
    ft_born_on=on
    ft_rule_dir=0
    ft_rule_n=0
    ft_rule_thr=0d0
    ft_shift=0
    ft_skip=.false.
  end subroutine fold_tiling_set_born

  logical function fold_tiling_rule_applies()
! A Born-dependent rule is in force for the folding of this step.
    fold_tiling_rule_applies=ft_born_on.and.ft_rule_dir.ne.0.and.ft_n.ge.2.and. &
         ft_rule_n.eq.ft_n.and.ft_cfg.gt.0.and.fold_tiling_ready
  end function fold_tiling_rule_applies

  subroutine fold_tiling_begin_point(shift)
! A new point: its hardness is not known yet, all its folds are evaluated,
! and its first fold is member shift (0..ft_n-1) of its orbit.
    integer, intent(in) :: shift
    ft_point_h=-1d0
    ft_skip=.false.
    ft_shift=shift
  end subroutine fold_tiling_begin_point

  subroutine fold_tiling_set_point_h(h)
! Hardness of the Born of the current point (the driver, at its first fold).
    double precision, intent(in) :: h
    ft_point_h=h
  end subroutine fold_tiling_set_point_h

  subroutine fold_tiling_after_first_fold(enabled)
! After the first fold: skip the others if the point's Born lies outside
! the folded region (enabled: a step and point to which the rule applies).
    logical, intent(in) :: enabled
    ft_skip=.false.
    if (.not.(enabled.and.fold_tiling_rule_applies())) return
    ft_points=ft_points+1
    if (ft_point_h.lt.0d0) return
    ft_skip=.not.in_region(ft_point_h,ft_rule_dir,ft_rule_thr)
    if (ft_skip) ft_skipped=ft_skipped+1
  end subroutine fold_tiling_after_first_fold

  pure logical function in_region(h,dir,thr)
! Whether a Born of hardness h is folded (unknown hardness: folded).
    double precision, intent(in) :: h,thr
    integer, intent(in) :: dir
    in_region=.true.
    if (h.lt.0d0) return
    if (dir.eq.1) in_region=h.lt.thr
    if (dir.eq.-1) in_region=h.gt.thr
  end function in_region

  double precision function fold_tiling_born_hardness(p,nb,nincoming)
! 2 max(pT)/sqrt(s) of the final-state Born particles, s the partonic c.m.
! energy squared; -1 if s is not positive.
    integer, intent(in) :: nb,nincoming
    double precision, intent(in) :: p(0:3,nb)
    double precision :: s,ptmax
    integer :: i
    fold_tiling_born_hardness=-1d0
    s=(p(0,1)+p(0,2))**2-(p(1,1)+p(1,2))**2-(p(2,1)+p(2,2))**2-(p(3,1)+p(3,2))**2
    if (nincoming.lt.2) s=p(0,1)**2-p(1,1)**2-p(2,1)**2-p(3,1)**2
    if (.not.(s.gt.0d0)) return
    ptmax=0d0
    do i=nincoming+1,nb
       ptmax=max(ptmax,sqrt(p(1,i)**2+p(2,i)**2))
    enddo
    fold_tiling_born_hardness=2d0*ptmax/sqrt(s)
  end function fold_tiling_born_hardness

  subroutine fold_tiling_report_born
! Points folded so far under the Born-dependent rule (MINT1: when the grids
! are written; event generation: at its end).
    if (ft_points.gt.0) write(*,'(a,i12,a,i12,a)') &
         ' Fold tiling: Born-dependent folding: folded',ft_points-ft_skipped, &
         ' of',ft_points,' points'
  end subroutine fold_tiling_report_born

  subroutine reset_probe_neg
    if (allocated(probe_neg)) deallocate(probe_neg)
    allocate(probe_neg(max(nprobe,1),0:6))
    probe_neg=-1d0
  end subroutine reset_probe_neg

  double precision function probe_folded_neg(p,n,t)
! Negative S weight of probe p (all flavours) folded with the partition t
! in orbits of n tiles.
    integer, intent(in) :: p,n,t(0:ft_tiles-1)
    integer :: j,o,m
    double precision :: s
    probe_folded_neg=0d0
    do j=1,probe_nfl(p)
       do o=0,ft_tiles/n-1
          s=0d0
          do m=0,n-1
             s=s+probe_val(probe_ptr(p)+t(m+n*o)*probe_nfl(p)+j)
          enddo
          probe_folded_neg=probe_folded_neg+max(0d0,-s)
       enddo
    enddo
  end function probe_folded_neg

  subroutine store_probe_neg(ch,parity,k,n,t)
! probe_neg(p,k) of the probes of channel ch in the set parity.
    integer, intent(in) :: ch,parity,k,n,t(0:ft_tiles-1)
    integer :: p,np
    if (.not.allocated(probe_neg)) call reset_probe_neg
    np=0
    do p=1,nprobe
       if (probe_chan(p).ne.ch) cycle
       np=np+1
       if (.not.probe_in(np,parity)) cycle
       probe_neg(p,k)=probe_folded_neg(p,n,t)
    enddo
  end subroutine store_probe_neg

  double precision function required_gain(e,kmax)
! The efficiency gain the automatic folding requires for e added S
! evaluations per point: the product of the gains of the doublings up to
! 2**k folds at e=2**k-1, linear in between.
    double precision, intent(in) :: e
    integer, intent(in) :: kmax
    double precision :: r0,r1,e0,e1
    integer :: k
    r0=1d0
    e0=0d0
    do k=1,max(kmax,1)
       r1=r0*(1d0+fold_tiling_doubling_gain(k-1))
       e1=2d0**k-1d0
       if (e.le.e1.or.k.eq.max(kmax,1)) exit
       r0=r1
       e0=e1
    enddo
    required_gain=r0+(r1-r0)*(e-e0)/(e1-e0)
  end function required_gain

  subroutine decide_born(npoints,nattempted)
! Born-dependent automatic folding (module header): among 2**k folds
! (k=1..kmax) in all points or in the points with h below or above a
! decile of the probes' h, the choice with the largest efficiency gain
! over its required gain; out-of-sample negative weights of the odd probes.
    integer, intent(in) :: npoints,nattempted
    integer :: kmax,k,ch,p,np,c,i,nodd,nh,iq,idir,kbest,dbest,nin,ndirs
    integer :: t(0:ft_tiles-1)
    double precision :: a,n,neg0,negp,frac,ratio,removed,an,e,score,best,thrbest
    double precision :: norm,q(9),thr,kscore,kratio,kfrac,kthr
    integer :: kdir
    double precision, allocatable :: hs(:)
    logical, allocatable :: odd(:)
    character(len=200) :: line
    character(len=2), parameter :: dname(-1:1)=['> ','  ','< ']
    kdir=0; kthr=0d0; kratio=1d0; kfrac=1d0
    ft_choice=1
    ft_rule_dir=0
    ft_rule_n=0
    kmax=0
    do while (2**(kmax+1).le.min(ft_auto_max,ft_tiles))
       kmax=kmax+1
    enddo
    if (nprobe.eq.0.or.kmax.lt.1) then
       write(*,'(a)') ' Fold tiling: Born-dependent folding: no probes, 1 fold'
       return
    endif
    if (.not.allocated(probe_neg)) call reset_probe_neg
    if (size(probe_neg,1).lt.nprobe) call reset_probe_neg
    ! The odd probes of every channel, and their missing folded weights
    ! (partitions not fitted: standard or as installed, never on them).
    allocate(odd(nprobe))
    odd=.false.
    nodd=0
    do ch=1,ft_maxchan
       np=0
       do p=1,nprobe
          if (probe_chan(p).ne.ch) cycle
          np=np+1
          if (.not.probe_in(np,1)) cycle
          odd(p)=.true.
          nodd=nodd+1
          do k=0,kmax
             if (probe_neg(p,k).ge.0d0) cycle
             if (k.eq.0) then
                do i=0,ft_tiles-1
                   t(i)=i
                enddo
             else
                c=config_index(auto_layout(:,k))
                t=tiles(:,c,ch)
             endif
             probe_neg(p,k)=probe_folded_neg(p,2**k,t)
          enddo
       enddo
    enddo
    a=(ft_mass(1)+ft_mass(3))/max(npoints,1)
    n=(ft_mass(2)+ft_mass(4))/max(npoints,1)
    neg0=0d0
    do p=1,nprobe
       if (odd(p)) neg0=neg0+probe_neg(p,0)
    enddo
    if (nodd.lt.ft_min_odd_probes.or.neg0.le.0d0.or.a.le.0d0.or.n.le.0d0 &
         .or.nattempted.le.0) then
       write(*,'(a,i5,a)') ' Fold tiling: Born-dependent folding: 1 fold (',nodd, &
            ' held-out probes, no negative S weight to fold away)'
       return
    endif
    if (a.le.2d0*n) then
       write(*,'(a)') ' Fold tiling: Born-dependent folding: 1 fold (signed integral not positive)'
       return
    endif
    norm=dble(nprobe)/dble(nodd)/dble(nattempted)
    ! Deciles of the hardness of all probes (regions need 20 with h >= 0).
    nh=count(probe_h(1:nprobe).ge.0d0)
    ndirs=0
    if (nh.ge.20) then
       allocate(hs(nh))
       hs=pack(probe_h(1:nprobe),probe_h(1:nprobe).ge.0d0)
       call sort_reals(hs,nh)
       do iq=1,9
          q(iq)=hs(max(1,min(nh,nint(0.1d0*iq*nh))))
       enddo
       deallocate(hs)
       ndirs=1
    endif
    best=1d0
    kbest=0
    dbest=0
    thrbest=0d0
    write(*,'(a,f7.4,a,i6,a)') ' Fold tiling: Born-dependent folding: foldable negative S weight', &
         min(neg0*norm/n,9.9999d0),' of the negative weight;',nh,' probes with a Born hardness'
    do k=1,kmax
       kscore=0d0
       do idir=-ndirs,ndirs
          do iq=1,merge(1,9,idir.eq.0)
             thr=0d0
             if (idir.ne.0) thr=q(iq)
             negp=0d0
             nin=0
             do p=1,nprobe
                if (.not.odd(p)) cycle
                if (in_region(probe_h(p),idir,thr)) then
                   negp=negp+probe_neg(p,k)
                   nin=nin+1
                else
                   negp=negp+probe_neg(p,0)
                endif
             enddo
             frac=dble(nin)/dble(nodd)
             removed=min((neg0-negp)*norm,n,a-n)
             an=a-2d0*removed
             ratio=(a/an)**2
             e=(2d0**k-1d0)*frac
             score=ratio/required_gain(e,kmax)
             if (score.gt.kscore) then
                kscore=score
                kratio=ratio
                kfrac=frac
                kdir=idir
                kthr=thr
             endif
             ! As the automatic folding: no folding gaining less than its
             ! first doubling must (5%), however few points it folds.
             if (score.gt.best*(1d0+1d-9).and. &
                  ratio.ge.1d0+fold_tiling_doubling_gain(0)) then
                best=score
                kbest=k
                dbest=idir
                thrbest=thr
             endif
          enddo
       enddo
       if (kdir.eq.0) then
          write(line,'(a,i3,a,f8.5,a,f8.5)') ' Fold tiling: Born-dependent folding:', &
               2**k,' folds everywhere: relative efficiency',kratio,', over required',kscore
       else
          write(line,'(a,i3,a,a,es11.4,a,f5.1,a,f8.5,a,f8.5)') ' Fold tiling: Born-dependent folding:', &
               2**k,' folds, best where h ',dname(kdir),kthr,' (',100d0*kfrac, &
               '% of the points): relative efficiency',kratio,', over required',kscore
       endif
       write(*,'(a)') trim(line)
    enddo
    if (kbest.eq.0) then
       write(*,'(a)') ' Fold tiling: Born-dependent folding chooses 1 fold'
       return
    endif
    ft_choice=auto_layout(:,kbest)
    ft_rule_n=2**kbest
    ft_rule_dir=dbest
    ft_rule_thr=thrbest
    if (dbest.eq.0) then
       write(*,'(a,3i2,a,i3,a)') ' Fold tiling: Born-dependent folding chooses',ft_choice, &
            ' (',2**kbest,' folds everywhere)'
    else
       write(*,'(a,3i2,a,i3,a,a,es12.5)') ' Fold tiling: Born-dependent folding chooses',ft_choice, &
            ' (',2**kbest,' folds where h ',dname(dbest),thrbest
    endif
  end subroutine decide_born

  subroutine sort_reals(a,n)
! Insertion sort for a few thousand values.
    integer, intent(in) :: n
    double precision, intent(inout) :: a(n)
    integer :: i,j
    double precision :: v
    do i=2,n
       v=a(i)
       j=i-1
       do while (j.ge.1)
          if (a(j).le.v) exit
          a(j+1)=a(j)
          j=j-1
       enddo
       a(j+1)=v
    enddo
  end subroutine sort_reals

  double precision function fold_tiling_doubling_gain(k)
! The gain in efficiency that the automatic folding requires of the
! doubling from 2**k to 2**(k+1) folds, which adds 2**k evaluations of the
! S event per point: at least ft_gain_per_doubling, and ft_gain_per_fold
! per added evaluation.
    integer, intent(in) :: k
    fold_tiling_doubling_gain=max(ft_gain_per_doubling,ft_gain_per_fold*2**k)
  end function fold_tiling_doubling_gain

  double precision function fold_tiling_heldout(is,ch)
! The out-of-sample negative S weight of the fitted partition with 2**is
! folds of channel ch (-1: not fitted).
    integer, intent(in) :: is,ch
    fold_tiling_heldout=heldout(is,ch)
  end function fold_tiling_heldout

  integer function count_probes(ch,parity)
    integer, intent(in) :: ch,parity
    integer :: p,np
    count_probes=0
    np=0
    do p=1,nprobe
       if (probe_chan(p).ne.ch) cycle
       np=np+1
       if (.not.probe_in(np,parity)) cycle
       count_probes=count_probes+1
    enddo
  end function count_probes

  subroutine fold_tiling_write_choice(filename)
! The folding chosen for MINT1 and event generation (the run interface
! passes it on).
    character(len=*), intent(in) :: filename
    integer :: unit
    open(newunit=unit,file=filename,status='replace')
    write(unit,'(3i2)') ft_choice
    close(unit)
  end subroutine fold_tiling_write_choice

  subroutine local_search(n,t,cost)
! Swaps of tiles between orbits while they lower the negative S weight of
! the selected probes; only the two orbits of a swap change.
    integer, intent(in) :: n
    integer, intent(inout) :: t(0:ft_tiles-1)
    double precision, intent(out) :: cost
    integer :: a,b,ma,mb,ia,ib,s,sweep,norb,k,m
    double precision, allocatable :: g(:,:),d(:)
    double precision :: oc(0:ft_tiles-1),ca,cb,va,vb
    logical :: improved
    norb=ft_tiles/n
    allocate(g(max(nsel,1),0:norb-1),d(max(nsel,1)))
    g=0d0
    do a=0,norb-1
       do m=0,n-1
          g(1:nsel,a)=g(1:nsel,a)+sel(1:nsel,t(m+n*a))
       enddo
       oc(a)=sum(max(0d0,-g(1:nsel,a)))
    enddo
    do sweep=1,50
       improved=.false.
       do a=0,norb-2
          do b=a+1,norb-1
             do ma=0,n-1
                do mb=0,n-1
                   ia=ma+n*a
                   ib=mb+n*b
                   d(1:nsel)=sel(1:nsel,t(ib))-sel(1:nsel,t(ia))
                   ca=0d0
                   cb=0d0
                   do k=1,nsel
                      va=g(k,a)+d(k)
                      vb=g(k,b)-d(k)
                      if (va.lt.0d0) ca=ca-va
                      if (vb.lt.0d0) cb=cb-vb
                   enddo
                   if (ca+cb.lt.(oc(a)+oc(b))*(1d0-1d-12)) then
                      g(1:nsel,a)=g(1:nsel,a)+d(1:nsel)
                      g(1:nsel,b)=g(1:nsel,b)-d(1:nsel)
                      oc(a)=ca
                      oc(b)=cb
                      s=t(ia); t(ia)=t(ib); t(ib)=s
                      improved=.true.
                   endif
                enddo
             enddo
          enddo
       enddo
       if (.not.improved) exit
    enddo
    cost=sum(oc(0:norb-1))
    deallocate(g,d)
  end subroutine local_search

  subroutine random_partition(t,seed)
! A pseudo-random partition (deterministic: the run's tables follow its seed).
    integer, intent(out) :: t(0:ft_tiles-1)
    integer(kind=8), intent(inout) :: seed
    integer :: i,j,s
    do i=0,ft_tiles-1
       t(i)=i
    enddo
    do i=ft_tiles-1,1,-1
       seed=mod(48271_8*seed,2147483647_8)
       j=int(mod(seed,int(i+1,8)))
       s=t(i); t(i)=t(j); t(j)=s
    enddo
  end subroutine random_partition

!-----------------------------------------------------------------------
! mint_grids records: 'FTL ch n_xi n_y n_phi learned tiles(0:63)'
!-----------------------------------------------------------------------
  subroutine fold_tiling_write(unit,nchans)
    integer, intent(in) :: unit,nchans
    integer :: ch,c
    ! Born-dependent folding rule: 'FTB dir threshold n'.
    if (fold_tiling_active.and.ft_born_on.and.ft_rule_dir.ne.0) &
         write(unit,'(a,i3,es24.16,i4)') 'FTB',ft_rule_dir,ft_rule_thr,ft_rule_n
    call fold_tiling_report_born
    if (.not.(fold_tiling_active.and.fold_tiling_ready.and.ft_learn)) return
    do ch=1,nchans
       do c=1,ncfg
          write(unit,'(a,i4,4i3,64(1x,i2))') 'FTL',ch,cfg_n(:,c), &
               merge(1,0,learned(c,ch)),tiles(:,c,ch)
       enddo
    enddo
  end subroutine fold_tiling_write

  subroutine fold_tiling_read(unit,nchans)
! Read the FTL records from mint_grids (from the current position to the
! end of the file). All foldings are kept, so that mint_grids written by a
! later step still has them; the run's folding must be there for every
! channel.
    integer, intent(in) :: unit,nchans
    character(len=1024) :: line
    character(len=3) :: tag
    integer :: ios,ch,nf(3),il,t(0:ft_tiles-1),i,c,nread
    logical :: seen(0:ft_tiles-1),got(ft_maxchan)
    if (.not.fold_tiling_active.or.ft_cfg.eq.0) return
    got=.false.
    do
       read(unit,'(a)',iostat=ios) line
       if (ios.ne.0) exit
       line=adjustl(line)
       if (line(1:3).eq.'FTB') then
          read(line,*,iostat=ios) tag,ft_rule_dir,ft_rule_thr,ft_rule_n
          if (ios.ne.0.or.abs(ft_rule_dir).gt.1) &
               stop 'Malformed Born-dependent folding record in mint_grids'
          if (.not.ft_born_on) ft_rule_dir=0
          cycle
       endif
       if (line(1:3).ne.'FTL') cycle
       read(line,*,iostat=ios) tag,ch,nf,il,t
       if (ios.ne.0.or.ch.lt.1.or.ch.gt.min(nchans,ft_maxchan)) &
            stop 'Malformed fold tiling record in mint_grids'
       seen=.false.
       do i=0,ft_tiles-1
          if (t(i).lt.0.or.t(i).ge.ft_tiles) stop 'Malformed fold tiling record in mint_grids'
          if (seen(t(i))) stop 'Fold tiling record in mint_grids is not a partition'
          seen(t(i))=.true.
       enddo
       c=config_index(nf)
       if (c.eq.0) stop 'Malformed fold tiling record in mint_grids'
       tiles(:,c,ch)=t
       learned(c,ch)=il.eq.1
       if (c.eq.ft_cfg) got(ch)=.true.
    enddo
    nread=count(got(1:nchans))
    if (nread.ne.nchans) then
       write(*,*) 'Tiled folding: mint_grids has no tile tables; rerun step 0 (MINT0).'
       stop 1
    endif
    fold_tiling_ready=.true.
  end subroutine fold_tiling_read
end module fold_tiling

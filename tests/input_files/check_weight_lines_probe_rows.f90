program check_weight_lines_probe_rows
  ! Fixture for test_fold_tiling.py: the Born-spreading rows of the weight
  ! lines (unwgt_B, unwgt_SV, unwgt_noB) after the native cohorts of MINT0
  ! have parked their stores, as the scalar fold-tiling probes then find
  ! them. Compiled with bounds checking: every access must stay in bounds.
  use weight_lines
  use mc_context_memory
  use iso_fortran_env, only: int64
  implicit none
  integer, parameter :: nexternal=5, width=4
  type(native_weight_lines) :: lanes(width)
  integer :: i,k
  call configure_context_memory(width,100000_int64)
  ! The first point of the job (setfksfactor).
  call weight_lines_allocated(nexternal,max_contr,max_wgt,max_iproc)
  ! One cohort of MINT0 lanes, parked and recycled at its end.
  do i=1,width
     call enter_context(i)
     if (.not.allocated(itype)) then
        if (.not.adopt_spare_weight_lines(nexternal)) call weight_lines_allocated(nexternal,1,1,1)
     endif
     icontr=1
     call weight_lines_allocated(nexternal,icontr,max_wgt,max_iproc)
     call weight_lines_allocated(nexternal,max_contr,1,3)
     call allocate_born_spread_lines(1)
     call park_weight_lines(lanes(i))
  enddo
  do i=1,width
     call recycle_weight_lines(lanes(i))
  enddo
  call release_contexts()
  if (max_iproc.ne.0 .or. allocated(unwgt_B)) stop 'FAIL the store was not parked'
  ! A probe that sized its rows without contributions (no subprocess yet).
  call allocate_born_spread_lines(64)
  if (any(shape(unwgt_B).ne.[0,64])) stop 'FAIL rows without contributions'
  ! The next probe has a single-flavour contribution: its rows regrow.
  icontr=1
  call weight_lines_allocated(nexternal,icontr,max_wgt,max_iproc)
  call allocate_born_spread_lines(64)
  if (any(shape(unwgt_B).ne.[max_iproc,64]) .or. max_iproc.lt.1) stop 'FAIL rows not regrown'
  do k=1,64
     unwgt_B(1,k)=-dble(k)
     unwgt_SV(1,k)=0.5d0
     unwgt_noB(1,k)=0.25d0
  enddo
  if (abs(sum(unwgt_B(1,:)+unwgt_SV(1,:)+unwgt_noB(1,:))+2032d0).gt.1d-9) &
       stop 'FAIL single-flavour rows'
  ! A later contribution with three subprocesses grows the rows, keeping
  ! those it had, and the next closing zeroes them.
  call weight_lines_allocated(nexternal,max_contr,1,3)
  if (any(shape(unwgt_B).ne.[3,64]) .or. unwgt_B(1,64).ne.-64d0 .or. unwgt_B(3,64).ne.0d0) &
       stop 'FAIL grown rows'
  call allocate_born_spread_lines(64)
  if (any(unwgt_B.ne.0d0) .or. any(unwgt_SV.ne.0d0) .or. any(unwgt_noB.ne.0d0)) &
       stop 'FAIL rows not zeroed'
  write(*,*) 'PASS probe rows'
end program check_weight_lines_probe_rows

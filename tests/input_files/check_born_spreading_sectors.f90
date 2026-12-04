! S-event grouping for the Born-spreading rows and application of the
! per-sector tables to the weights of each fold.
program check_born_sectors
  use mint_module
  use weight_lines
  implicit none
  integer :: pdg_type_d(3,5),fks_i_d(3)
  common/test_fks_info/pdg_type_d,fks_i_d
  integer :: iproc_save(3),eto(2,3),etoi(2,3),maxproc_found
  common/cproc_combination/iproc_save,eto,etoi,maxproc_found
  integer :: i,types(7)
  double precision :: b(2),s(2),c(2),v(2),expected
  character(len=16) :: arg
  logical :: sv_type
  double precision, parameter :: born_only(2)=[4d0,0d0],with_sv(2)=[0d0,4d0/3d0]

  call born_spread_configure(.true.,5,2,3,7)
  call get_command_argument(1,arg)
  if (trim(arg).eq.'load') then
     call born_spread_load_table
     write(*,*) 'PASS load'
     stop
  endif
  ndim=7
  ifold=1
  imode=0
  only_virt=.false.
  iproc_save=2
  eto(1,:)=1
  eto(2,:)=2
  pdg_type_d=21
  fks_i_d=5

! Grouping: the Born, the soft-virtual terms with the Born radiation measure
! (3, 15 and 20-22) and the remaining S terms. The one-loop residual (14)
! enters the S event in step 0 but neither part of the rows.
  call weight_lines_allocated(5,8,1,2)
  types=[2,3,14,15,20,4,12]
  icontr=7
  niproc=2
  H_event=.false.
  ifold_cnt=1
  itype(1:7)=types
  nFKS=1
  parton_iproc(1:2,1)=[1d0,0.5d0]
  parton_iproc(1:2,2)=[-0.2d0,-0.1d0]
  parton_iproc(1:2,3)=[100d0,-50d0]
  parton_iproc(1:2,4)=[0.15d0,0.075d0]
  parton_iproc(1:2,5)=[0.01d0,0.02d0]
  parton_iproc(1:2,6)=[-3d0,-1d0]
  parton_iproc(1:2,7)=[0.5d0,0.25d0]
  born_spread_learning=.true.
  call sum_identical_contributions
  b=parton_iproc(1:2,1)
  s=parton_iproc(1:2,2)+parton_iproc(1:2,4)+parton_iproc(1:2,5)
  c=parton_iproc(1:2,6)+parton_iproc(1:2,7)
  v=parton_iproc(1:2,3)
  if (any(unwgt_B(1:2,1).ne.b)) stop 1
  if (maxval(abs(unwgt_SV(1:2,1)-s)).gt.1d-15) stop 2
  if (maxval(abs(unwgt_noB(1:2,1)-c)).gt.1d-15) stop 3
  if (maxval(abs(unwgt(1:2,1)-(b+s+c+v))).gt.1d-12) stop 4
  ! Step 1 drops the residual: it is unweighted as separate events.
  imode=1
  born_spread_learning=.false.
  call sum_identical_contributions
  if (maxval(abs(unwgt(1:2,1)-(b+s+c))).gt.1d-12) stop 5

! Application. Sector 1 spreads the Born only and sector 2 also its
! soft-virtual terms, both on a 2x1 grid with u edges 0, 1/4 and 1. Sector 3
! keeps the unit table. Fold 1 (sector 1) lies in the first u cell, fold 2
! (sector 2) in the second.
  call born_spread_install_table(1,2,1,1,0,born_only)
  call born_spread_install_table(2,2,1,1,1,with_sv)
  do i=1,3
     if (abs(born_spread_normalization(i)-1d0).gt.1d-14) stop 6
  enddo
  call weight_lines_allocated(5,16,1,2)
  icontr=15
  H_event=.false.
  itype(1:7)=types
  itype(8:14)=types
  itype(15)=2
  H_event(15)=.true.
  ifold_cnt(1:7)=1
  ifold_cnt(8:14)=2
  ifold_cnt(15)=1
  wgt=1d0
  call born_spread_set_point(1,0.1d0,0.7d0)
  call born_spread_set_sector(1,1)
  call born_spread_set_point(2,0.5d0,0.2d0)
  call born_spread_set_sector(2,2)
  call apply_born_spread_weight(1)
  call apply_born_spread_weight(2)
  do i=1,15
     expected=1d0
     if (.not.H_event(i)) then
        sv_type=itype(i).eq.3.or.itype(i).eq.15.or.itype(i).eq.20
        if (ifold_cnt(i).eq.1.and.itype(i).eq.2) expected=4d0
        if (ifold_cnt(i).eq.2.and.(itype(i).eq.2.or.sv_type)) expected=4d0/3d0
     endif
     if (maxval(abs(wgt(1:3,i)-expected)).gt.1d-14) then
        write(*,*) 'FAIL applied factor',i,itype(i),ifold_cnt(i),wgt(1,i),expected
        stop 7
     endif
  enddo
  if (born_spread_applied_b(1).ne.4d0.or.born_spread_applied_sv(1).ne.1d0) stop 8
  if (abs(born_spread_applied_b(2)-4d0/3d0).gt.1d-15.or. &
       abs(born_spread_applied_sv(2)-4d0/3d0).gt.1d-15) stop 9
  ! A sector without its own table is not spread.
  call born_spread_set_point(3,0.1d0,0.1d0)
  call born_spread_set_sector(3,3)
  if (born_spread_factor(3).ne.1d0.or.born_spread_spreads_sv(3)) stop 10
  ! While learning, an applied factor never vanishes, so that the Born of
  ! every fold can be recovered for the rows.
  born_spread_learning=.true.
  call born_spread_set_point(2,0.1d0,0.2d0)
  call born_spread_set_sector(2,2)
  if (.not.(born_spread_factor(2).gt.0d0.and.born_spread_factor(2).lt.1d-2)) stop 11
  born_spread_learning=.false.
  call born_spread_write_table
  write(*,*) 'PASS sector grouping and application'
end program check_born_sectors

double precision function ran2()
  stop 99
end function ran2

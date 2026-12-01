program check_fold_tiling
  ! Fixture for test_fold_tiling.py: cells, unbiasedness, fit, decide and records.
  use fold_tiling
  implicit none
  integer, parameter :: nint=16, vv(3)=[1,2,4]
  integer :: a1,a2,a3,i,p,k1,k2,k3,b1,b2,b3
  integer :: nf(3),ic(3),t(0:63),std(0:63),hits(nint,nint,nint)
  double precision :: vals(1,64),cost_std,cost_fit
  character(len=32) :: mode
  call get_command_argument(1,mode)
  ! a scrambled grouping (37 is coprime with 64)
  do i=0,63
     t(i)=mod(37*i+11,64)
  enddo
  select case(trim(mode))
  case('cells')
     ! The standard grouping is MINT's standard folding, cell by cell; any
     ! grouping visits every cell exactly once over the draws and folds.
     call fold_tiling_configure(.true.,1,0)
     do a1=1,3
        do a2=1,3
           do a3=1,3
              nf=[vv(a1),vv(a2),vv(a3)]
              if (product(nf).lt.2) cycle
              call fold_tiling_set_folding(nf(1),nf(2),nf(3))
              call fold_tiling_standard(nf(1),nf(2),nf(3),std)
              call fold_tiling_install(nf(1),nf(2),nf(3),1,std,.false.)
              call visit(.true.)
              call fold_tiling_install(nf(1),nf(2),nf(3),1,t,.true.)
              call visit(.false.)
           enddo
        enddo
     enddo
     write(*,*) 'PASS cells'
  case('fit')
     ! Tiles with ixi=0 are negative, the others positive: folding (1,2,1)
     ! pairs negative tiles, a learned grouping need not.
     call fold_tiling_configure(.true.,1,0)
     call record_probes
     call fold_tiling_standard(1,2,1,std)
     cost_std=fold_tiling_partition_cost(2,std,1,2)
     call fold_tiling_fit(50)
     call fold_tiling_set_folding(1,2,1)
     do i=0,63
        t(i)=fold_tiling_tile(i,1)
     enddo
     call fold_tiling_configure(.true.,1,0)   ! reload the probes for the cost
     call record_probes
     cost_fit=fold_tiling_partition_cost(2,t,1,2)
     if (.not.(cost_std.gt.100d0.and.cost_fit.eq.0d0)) then
        write(*,*) 'FAIL fit',cost_std,cost_fit
        stop 1
     endif
     write(*,*) 'PASS fit',cost_std,cost_fit
  case('decide')
     ! Automatic folding (negweight_reduction auto: up to 64 folds, while a
     ! doubling gains 5%). Per point (one point here), the job has |weight|
     ! 300 of which 80 negative; the probes (all 200 recorded) hold its
     ! foldable negative S weight.
     call decide(64,[200d0,60d0,100d0,20d0],.false.,[1,2,1],'two folds')
     ! 2 folds cancel a third, 4 folds all of the foldable negative weight:
     ! more folds gain nothing.
     call decide(64,[200d0,60d0,100d0,20d0],.true.,[2,2,1],'four folds')
     ! A job with much negative S weight that is not foldable (as the
     ! virtual residual) is probed, but gains 2% (no); with at most 2 folds,
     ! a small one gains 25% (yes).
     call decide(64,[2000d0,400d0,1000d0,20d0],.true.,[1,1,1],'small gain')
     call decide(2,[200d0,60d0,100d0,20d0],.false.,[1,2,1],'capped, large gain')
     ! A job whose signed integral is not positive (|weight| 120, 70
     ! negative) is not folded, although its probes could cancel weight.
     call decide(64,[100d0,60d0,20d0,10d0],.false.,[1,1,1],'signed integral not positive')
     ! A doubling from n to 2n folds must gain max(5%, 2% n).
     do i=0,5
        if (abs(fold_tiling_doubling_gain(i)-max(0.05d0,0.02d0*2**i)).gt.1d-12) &
             stop 'FAIL doubling gain'
     enddo
     ! Too little negative S weight to gain 5% even if it all cancelled.
     ft_mass=[100d0,0.3d0,80d0,18d0]
     if (fold_tiling_worth_probing()) stop 'FAIL not worth probing'
     ! Without probes, and without the automatic folding: one fold.
     call fold_tiling_configure(.true.,1,0)
     call fold_tiling_set_mode(.true.,64,.true.)
     ft_mass=[200d0,60d0,100d0,20d0]
     call fold_tiling_fit(50)
     call fold_tiling_decide(1,200)
     if (any(ft_choice.ne.1)) stop 'FAIL no probes'
     call fold_tiling_set_mode(.true.,0,.true.)
     call fold_tiling_decide(1,200)
     if (any(ft_choice.ne.1)) stop 'FAIL not automatic'
     write(*,*) 'PASS decide'
  case('records')
     ! Write all groupings, read them back with another folding.
     call fold_tiling_configure(.true.,2,0)
     call fold_tiling_set_folding(2,2,1)
     call fold_tiling_fit(50)   ! no probes: standard groupings, now ready
     call fold_tiling_install(2,2,1,2,t,.true.)
     call fold_tiling_install(1,1,4,1,t(63:0:-1),.true.)
     open(11,file='grids.txt',status='replace')
     write(11,'(a)') 'AVE 1 2 3'
     call fold_tiling_write(11,2)
     close(11)
     call fold_tiling_configure(.true.,2,0)
     call fold_tiling_set_folding(2,2,1)
     open(11,file='grids.txt',status='old')
     call fold_tiling_read(11,2)
     close(11)
     if (.not.fold_tiling_ready) stop 'FAIL not ready after reading'
     call fold_tiling_standard(2,2,1,std)
     do i=0,63
        if (fold_tiling_tile(i,2).ne.t(i).or.fold_tiling_tile(i,1).ne.std(i)) then
           write(*,*) 'FAIL record',i
           stop 1
        endif
     enddo
     ! the other foldings are kept too (mint_grids of later steps)
     call fold_tiling_set_folding(1,1,4)
     do i=0,63
        if (fold_tiling_tile(i,1).ne.t(63-i)) then
           write(*,*) 'FAIL other folding record',i
           stop 1
        endif
     enddo
     write(*,*) 'PASS records'
  end select
contains
  subroutine visit(standard)
    ! Draws in the first 1/nf of the cells and all their folds.
    logical, intent(in) :: standard
    hits=0
    do b1=1,nint/nf(1)
       do b2=1,nint/nf(2)
          do b3=1,nint/nf(3)
             do k1=1,nf(1)
                do k2=1,nf(2)
                   do k3=1,nf(3)
                      call fold_tiling_cells(1,nint,[b1,b2,b3],[k1,k2,k3],ic)
                      if (standard.and.any(ic.ne.[b1,b2,b3]+([k1,k2,k3]-1)*(nint/nf))) then
                         write(*,*) 'FAIL standard cells',nf,b1,b2,b3,k1,k2,k3,ic
                         stop 1
                      endif
                      hits(ic(1),ic(2),ic(3))=hits(ic(1),ic(2),ic(3))+1
                   enddo
                enddo
             enddo
          enddo
       enddo
    enddo
    if (any(hits.ne.1)) then
       write(*,*) 'FAIL cells not visited once',nf,minval(hits),maxval(hits)
       stop 1
    endif
  end subroutine visit

  subroutine decide(auto_max,mass,graded,expected,label)
    integer, intent(in) :: auto_max,expected(3)
    double precision, intent(in) :: mass(4)
    logical, intent(in) :: graded
    character(len=*), intent(in) :: label
    call fold_tiling_configure(.true.,1,0)
    call fold_tiling_set_mode(.true.,auto_max,.true.)
    ft_mass=mass
    if (.not.fold_tiling_worth_probing()) then
       write(*,*) 'FAIL not probed: ',label
       stop 1
    endif
    if (graded) then
       call record_graded_probes
    else
       call record_probes
    endif
    call fold_tiling_fit(50)
    call fold_tiling_decide(1,200)
    call fold_tiling_clear_probes
    if (any(ft_choice.ne.expected)) then
       write(*,*) 'FAIL ',label,ft_choice
       stop 1
    endif
  end subroutine decide

  subroutine record_graded_probes
    ! 16 tiles (ixi=0) at -3, 48 at +1: pairs leave -2 for every negative
    ! tile, groups of 4 with one negative tile cancel.
    call fold_tiling_begin_probe(1)
    do p=1,200
       do i=0,63
          if (i/16.eq.0) then
             vals(1,i+1)=-3d0-1d-3*mod(p*7+i,5)
          else
             vals(1,i+1)=1d0+1d-2+1d-3*mod(p*3+i,7)
          endif
       enddo
       call fold_tiling_record_probe(1,64,vals)
    enddo
  end subroutine record_graded_probes

  subroutine record_probes
    call fold_tiling_begin_probe(1)
    do p=1,200
       do i=0,63
          if (i/16.eq.0) then
             vals(1,i+1)=-1d0-1d-3*mod(p*7+i,5)
          else
             vals(1,i+1)=2d0+1d-3*mod(p*3+i,7)
          endif
       enddo
       call fold_tiling_record_probe(1,64,vals)
    enddo
  end subroutine record_probes
end program check_fold_tiling

program check_rwgt_momenta_labels
  ! fill_rwgt_lines stores every distinct set of momenta of the picked
  ! event once and labels each contribution with the momenta of its
  ! Born-type (k=1) and real-emission (k=2) slot. A real-emission slot
  ! without valid momenta (also NaN) gets the label 0; a Born-type slot is
  ! always stored, because lhe_parser.py reads the non-real contributions
  ! from it. One S event, four contributions sharing the Born, a fifth
  ! without any momenta (special_check_SoftSing after a rejected last
  ! phase-space point; add_wgt then builds the Born-type slot from
  ! p_born=-99) and a sixth with NaN real-emission momenta:
  !   1: real R1   2: real R2   3: no real momenta   4: real R1 again
  !   5: no momenta at all   6: NaN real momenta
  ! The blocks written for test_rwgt_momenta_labels.py to read back with
  ! lhe_parser.py are this event and a second S event: four flavours of
  ! (1-P)R at a real emission exactly collinear to particle 4.
  use, intrinsic :: ieee_arithmetic, only: ieee_value,ieee_quiet_nan
  use weight_lines
  use extra_weights, only: n_ctr_found,n_ctr_str,n_mom_conf,momenta_str,wgtref
  implicit none
  include 'nexternal.inc'
  include 'genps.inc'
  include 'nFKSconfigs.inc'
  integer iproc_save(fks_configs),eto(maxproc,fks_configs), &
       etoi(maxproc,fks_configs),maxproc_found
  common/cproc_combination/iproc_save,eto,etoi,maxproc_found
  logical Hevents
  common/SHevents/Hevents
  logical,external :: momenta_equal
  ! position of the two momenta labels in a line of n_ctr_str: 5 weights,
  ! nexternal, nexternal PDG codes, orders tag, QCD power, 6 doubles
  integer,parameter :: ilabel=5+1+nexternal+2+6+1
  integer,parameter :: expected(2,6)=reshape([1,2, 1,3, 1,0, 1,2, 4,0, 1,0],[2,6])
  double precision born(0:3,nexternal),real1(0:3,nexternal),real2(0:3,nexternal), &
       empty(0:3,nexternal),nanset(0:3,nexternal),coll(0:3,nexternal)
  double precision fields(ilabel+1)
  integer i,j,labels(2,6)

  born=reshape([ 50d0,0d0,0d0, 50d0,  50d0,0d0,0d0,-50d0, &
                 40d0,10d0,0d0, 38d0,  40d0,-10d0,0d0,-38d0, 20d0,0d0,0d0,0d0], &
               [4,nexternal])
  real1=born
  real1(:,5)=[22d0,1d0,2d0,3d0]
  real2=born
  real2(:,5)=[24d0,2d0,1d0,4d0]
  empty=0d0
  empty(0,1)=-99d0
  nanset=ieee_value(1d0,ieee_quiet_nan)

  ! momenta that are not finite never equal finite ones, only themselves
  coll=born
  coll(0,3)=nanset(0,3)
  if (momenta_equal(coll,born) .or. momenta_equal(born,coll)) &
       error stop 'NaN momenta equal finite ones'
  if (.not.momenta_equal(coll,coll)) error stop 'NaN momenta differ from themselves'

  call allocate_weight_lines(nexternal)
  call weight_lines_allocated(nexternal,6,1,1)
  icontr=6
  do i=1,icontr
    momenta_m(:,:,1,i)=born
    itype(i)=11
    nFKS(i)=1
    event_nFKS(i)=0
    native_ids(:,i)=0
    wgt(:,i)=[dble(i),0d0,0d0]
    wgt_ME_tree(:,i)=0d0
    bjx(:,i)=0.1d0
    scales2(:,i)=1d4
    g_strong(i)=1.2d0
    orderstag(i)=1
    QCDpower(i)=2
    parton_pdg(:,1,i)=[2,-2,11,-11,21]
    parton_pdg_uborn(:,1,i)=[2,-2,11,-11,21]
    parton_iproc(1,i)=1d0
    bias_wgt(i)=1d0
    unwgt(1,i)=1d0
  enddo
  momenta_m(:,:,2,1)=real1
  momenta_m(:,:,2,2)=real2
  momenta_m(:,:,2,3)=-99d0
  itype(3)=2
  momenta_m(:,:,2,4)=real1
  momenta_m(:,:,1,5)=empty
  momenta_m(:,:,2,5)=empty
  itype(5)=2
  momenta_m(:,:,2,6)=nanset
  itype(6)=2
  call group_all

  icontr_picked=1
  iproc_picked=1
  iproc_save(1)=1
  eto(1,1)=1
  etoi(1,1)=1
  Hevents=.false.
  call fill_rwgt_lines

  if (n_ctr_found.ne.6) error stop 'wrong number of reweighting lines'
  do i=1,6
    read(n_ctr_str(i),*) (fields(j),j=1,ilabel+1)
    labels(:,i)=nint(fields(ilabel:ilabel+1))
  enddo
  do i=1,6
    if (any(labels(:,i).ne.expected(:,i))) then
      write(*,*) 'contribution',i,'labels',labels(:,i),'expected',expected(:,i)
      error stop 'wrong momenta labels'
    endif
  enddo
  if (n_mom_conf.ne.4) error stop 'momenta stored more than once or missing'
  if (maxval(abs(momenta_str(:,:,1)-born)).ne.0d0 .or. &
      maxval(abs(momenta_str(:,:,2)-real1)).ne.0d0 .or. &
      maxval(abs(momenta_str(:,:,3)-real2)).ne.0d0 .or. &
      maxval(abs(momenta_str(:,:,4)-empty)).ne.0d0) error stop 'wrong stored momenta'
  call write_block

  ! particles 4 and 5 massless and collinear: (p4+p5)^2=0
  coll=born
  coll(:,4)=[30d0,-18d0,0d0,-24d0]
  coll(:,5)=0.25d0*coll(:,4)
  icontr=4
  do i=1,icontr
    momenta_m(:,:,1,i)=born
    momenta_m(:,:,2,i)=coll
    itype(i)=11
    parton_pdg(:,1,i)=[i,-i,11,-11,21]
    parton_pdg_uborn(:,1,i)=[i,-i,11,-11,21]
  enddo
  call group_all
  call fill_rwgt_lines
  call write_block
  write(*,*) 'PASS rwgt momenta labels'

contains

  subroutine group_all
    ! all contributions of the S event in one group, as for the event
    integer i
    group_size(:)=0
    do i=1,icontr
      call add_group_member(1,i)
    enddo
    call pack_contribution_groups
  end subroutine group_all

  subroutine write_block
    ! the block as handling_lhe_events.f writes it into the event file
    integer i,j,k
    write(*,'(a)') '<mgrwgt>'
    write(*,'(1x,d16.10,3(1x,i4))') wgtref,n_ctr_found,n_mom_conf,2
    do i=1,n_mom_conf
      do j=1,nexternal
        write(*,'(4(1x,d21.15))') (momenta_str(k,j,i),k=0,3)
      enddo
    enddo
    do i=1,n_ctr_found
      write(*,'(a)') trim(adjustl(n_ctr_str(i)))
    enddo
    write(*,'(a)') '</mgrwgt>'
  end subroutine write_block

end program

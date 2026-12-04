program check_rwgt_momenta_labels
  ! fill_rwgt_lines stores every distinct set of momenta of the picked
  ! event once and labels each contribution with the momenta of its
  ! Born-type (k=1) and real-emission (k=2) slot; a slot without momenta
  ! gets the label 0. One S event, four contributions sharing the Born:
  !   1: real R1   2: real R2   3: no real momenta   4: real R1 again
  use weight_lines
  use extra_weights, only: n_ctr_found,n_ctr_str,n_mom_conf,momenta_str
  implicit none
  include 'nexternal.inc'
  include 'genps.inc'
  include 'nFKSconfigs.inc'
  integer iproc_save(fks_configs),eto(maxproc,fks_configs), &
       etoi(maxproc,fks_configs),maxproc_found
  common/cproc_combination/iproc_save,eto,etoi,maxproc_found
  logical Hevents
  common/SHevents/Hevents
  ! position of the two momenta labels in a line of n_ctr_str: 5 weights,
  ! nexternal, nexternal PDG codes, orders tag, QCD power, 6 doubles
  integer,parameter :: ilabel=5+1+nexternal+2+6+1
  integer,parameter :: expected(2,4)=reshape([1,2, 1,3, 1,0, 1,2],[2,4])
  double precision born(0:3,nexternal),real1(0:3,nexternal),real2(0:3,nexternal)
  double precision fields(ilabel+1)
  integer i,j,labels(2,4)

  born=reshape([ 50d0,0d0,0d0, 50d0,  50d0,0d0,0d0,-50d0, &
                 40d0,10d0,0d0, 38d0,  40d0,-10d0,0d0,-38d0, 20d0,0d0,0d0,0d0], &
               [4,nexternal])
  real1=born
  real1(:,5)=[22d0,1d0,2d0,3d0]
  real2=born
  real2(:,5)=[24d0,2d0,1d0,4d0]

  call allocate_weight_lines(nexternal)
  call weight_lines_allocated(nexternal,4,1,1)
  icontr=4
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
    call add_group_member(1,i)
  enddo
  momenta_m(:,:,2,1)=real1
  momenta_m(:,:,2,2)=real2
  momenta_m(:,:,2,3)=-99d0
  itype(3)=2
  momenta_m(:,:,2,4)=real1
  call pack_contribution_groups

  icontr_picked=1
  iproc_picked=1
  iproc_save(1)=1
  eto(1,1)=1
  etoi(1,1)=1
  Hevents=.false.
  call fill_rwgt_lines

  if (n_ctr_found.ne.4) error stop 'wrong number of reweighting lines'
  do i=1,4
    read(n_ctr_str(i),*) (fields(j),j=1,ilabel+1)
    labels(:,i)=nint(fields(ilabel:ilabel+1))
  enddo
  do i=1,4
    if (any(labels(:,i).ne.expected(:,i))) then
      write(*,*) 'contribution',i,'labels',labels(:,i),'expected',expected(:,i)
      error stop 'wrong momenta labels'
    endif
  enddo
  if (n_mom_conf.ne.3) error stop 'momenta stored more than once or missing'
  if (maxval(abs(momenta_str(:,:,1)-born)).ne.0d0 .or. &
      maxval(abs(momenta_str(:,:,2)-real1)).ne.0d0 .or. &
      maxval(abs(momenta_str(:,:,3)-real2)).ne.0d0) error stop 'wrong stored momenta'
  write(*,*) 'PASS rwgt momenta labels'
end program

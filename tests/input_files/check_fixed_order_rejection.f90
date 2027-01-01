! Points with a nonfinite weight, through the routines of driver_mintFO.f.
module mint_module
  implicit none
  integer,parameter :: ndimmax=5,max_fold=8,nintegrals=8
  double precision :: virt_wgt_mint(0:1)=0d0,born_wgt_mint(0:1)=0d0
end module

module extra_weights
  logical :: doreweight=.false.
end module

module test_state
  double precision :: lum=2d0
  integer :: plots=0
end module

program check_fixed_order_rejection
  use weight_lines
  use mint_module
  use test_state
  implicit none
  double precision :: f(nintegrals),valid(nintegrals),sig,nan,inf
  logical :: rejected
  nan=transfer(int(z'7ff8000000000000',8),1d0)
  inf=transfer(int(z'7ff0000000000000',8),1d0)

  call point
  call finalize_fixed_order_born_class(1d0,f,sig,rejected)
  valid=f
  if(rejected.or.f(2).ne.12d0.or.sig.ne.10d0.or.plots.ne.1)error stop 'valid point'
  if(contributing_points.ne.1.or.rejected_nonfinite_points.ne.0)error stop 'valid count'

  ! add_wgt dropped one piece of the subtraction and set the flag.
  call point
  nonfinite_contribution=.true.
  nonfinite_type=4
  nonfinite_sector=2
  nonfinite_history=0
  call check_rejected(1)
  if(any(first_nonfinite.ne.[4,2,0]))error stop 'first source'

  ! The product with the PDFs is not finite: the source is the weight line.
  call point
  lum=nan
  call check_rejected(2)
  if(nonfinite_type.ne.2.or.nonfinite_sector.ne.1)error stop 'PDF source'
  lum=2d0

  ! Only a virtual weight for MINT is infinite.
  call point
  virt_wgt_mint(1)=inf
  call check_rejected(3)
  if(nonfinite_type.ne.0)error stop 'virtual source'
  if(any(first_nonfinite.ne.[4,2,0]))error stop 'first source replaced'

  ! The next point is unaffected, and an empty point is not counted.
  call point
  call finalize_fixed_order_born_class(1d0,f,sig,rejected)
  if(rejected.or.any(f.ne.valid).or.plots.ne.2)error stop 'no recovery'
  call point
  icontr=0
  virt_wgt_mint=0d0
  call finalize_fixed_order_born_class(1d0,f,sig,rejected)
  if(rejected.or.contributing_points.ne.5)error stop 'empty point'
  print *,'PASS fixed-order rejection'
contains
  subroutine point
    nonfinite_contribution=.false.
    icontr=2
    call weight_lines_allocated(5,icontr,1,1)
    itype(1:2)=[2,1]
    nFKS(1:2)=[1,3]
    native_ids(:,1:2)=0
    wgt(1,1:2)=[1d0,5d0]
    virt_wgt_mint=3d0
    born_wgt_mint=4d0
  end subroutine
  subroutine check_rejected(count)
    integer,intent(in) :: count
    call finalize_fixed_order_born_class(1d0,f,sig,rejected)
    if(.not.rejected.or.any(f.ne.0d0).or.sig.ne.0d0)error stop 'kept a partial point'
    if(icontr.ne.0.or.any(virt_wgt_mint.ne.0d0).or.any(born_wgt_mint.ne.0d0)) &
         error stop 'kept weights'
    if(plots.ne.1)error stop 'plotted a rejected point'
    if(rejected_nonfinite_points.ne.count.or.contributing_points.ne.count+1) &
         error stop 'wrong count'
  end subroutine
end program

subroutine include_PDF_and_alphas
  use weight_lines
  use test_state
  if(icontr.gt.0)wgts(1,1:icontr)=wgt(1,1:icontr)*lum
end subroutine

subroutine fill_plots
  use weight_lines, only: icontr
  use test_state
  if(icontr.gt.0)plots=plots+1
end subroutine

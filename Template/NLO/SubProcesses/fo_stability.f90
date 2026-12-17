! Fixed-order MINT callback. Evaluate every correlated Born class before
! publishing any part of the draw. Each orientation owns reusable weight
! stores, including the independent scale/PDF and analysis contributions.
module fo_stability
  use fo_replay
  use mint_module, only: ndimmax,nintegrals,maxchannels,ichan,iconfig,ndim,fo_points,fo_frozen, &
       fo_checked,fo_rescued,fo_unstable,fo_bad_point,new_point,pass_cuts_check
  use virt_surrogate, only: surrogate_point,capture_surrogate_point,restore_surrogate_point
  use weight_lines, only: native_weight_lines,park_weight_lines,activate_weight_lines, &
       fo_lines_agree,fo_original_kinematics,icontr,wgts,momenta,momenta_m
  implicit none
  private
  include 'nexternal.inc'
  public :: checked_sigint,fo_finish,fo_start_class,fo_stage_grid,fo_prepare_weights
  public :: fo_passcuts,fo_set_alphas,fo_set_fxfx_scale
  type :: trial
     type(native_weight_lines), allocatable :: lines(:)
     type(surrogate_point) :: surrogate
     integer :: nclass=0,used=0,grid=0,choice=0
     double precision :: grid_weight=0d0,absolute=0d0,f(nintegrals)=0d0
     logical :: passed=.false.,valid=.true.,mismatch=.false.,fit=.false.
  end type
  type(trial), target :: results(3)
  type(trial), pointer :: current
  ! A relative error of 1e-10 on the terms can become 1e-5 on the
  ! subtracted weight once their absolute sum exceeds 1e5 times it.
  double precision, parameter :: rtol=1d-5, cancellation=1d5
  double precision :: mean_square(maxchannels)=0d0
  integer(8) :: samples(maxchannels)=0, mismatches=0
  logical :: initialized=.false.,force_check=.false.,disable_check=.false.,diagnostic=.false.
contains
  subroutine fo_finish()
    integer :: k
    if (mismatches>0) write(*,*) 'FO draws with a divergent replay',mismatches
    nullify(current)
    do k=1,size(results)
       if (allocated(results(k)%lines)) deallocate(results(k)%lines)
       results(k)%used=0
    enddo
    call fo_release_replay()
  end subroutine

  subroutine fo_start_class(k,nclass)
    integer, intent(in) :: k,nclass
    if (.not.allocated(current%lines)) allocate(current%lines(nclass))
    if (k>1) call finish_class()
    if (k<=current%used) call activate_weight_lines(current%lines(k))
    current%used=max(current%used,k)
    current%nclass=k
    icontr=0
    fo_bad_point=.false.
  end subroutine

  subroutine finish_class()
    double precision :: a,s
    if (fo_bad_point) then
       current%valid=.false.
       icontr=0
    else if (icontr>0) then
       a=sum(abs(wgts(1,:icontr)))
       s=abs(sum(wgts(1,:icontr)))
       current%absolute=current%absolute+a
       if (a>cancellation*s) fo_suspect=.true.
    endif
    call park_weight_lines(current%lines(current%nclass))
  end subroutine

  subroutine fo_stage_grid(dim,choice,weight)
    integer, intent(in) :: dim,choice
    double precision, intent(in) :: weight
    current%grid=dim
    current%choice=choice
    current%grid_weight=weight
  end subroutine

  subroutine fo_prepare_weights(fit)
    logical, intent(in) :: fit
    integer :: i
    current%fit=fit
    if (fo_mode/=fo_replay_mode.or.icontr==0) return
    if (fo_original_kinematics(results(1)%lines(current%nclass))) return
    do i=1,icontr
       call fo_unrotate(momenta(:,:,i))
       call fo_unrotate(momenta_m(:,:,1,i))
       call fo_unrotate(momenta_m(:,:,2,i))
    enddo
  end subroutine

  logical function fo_passcuts(p,rwgt)
    double precision :: p(0:3,nexternal),q(0:3,nexternal),rwgt
    logical, external :: passcuts
    call fo_reference(1,p,q)
    fo_passcuts=passcuts(q,rwgt)
  end function

  subroutine fo_set_alphas(p)
    double precision :: p(0:3,nexternal),q(0:3,nexternal)
    call fo_reference(2,p,q)
    call set_alphas(q)
  end subroutine

  subroutine fo_set_fxfx_scale(iterm,p)
    integer :: iterm
    double precision :: p(0:3,nexternal),q(0:3,nexternal)
    if (iterm==0) then
       call set_fxfx_scale(iterm,p)
    else
       call fo_reference(10+iterm,p,q)
       call set_fxfx_scale(iterm,q)
    endif
  end subroutine

  subroutine evaluate(k,x,vol,ifl)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    integer, intent(in) :: k,ifl
    double precision :: x(ndimmax),vol,dummy
    double precision, external :: sigint
    double precision, parameter :: shifts(2)=[atan2(4d0,3d0),atan2(12d0,-5d0)]/(2d0*acos(-1d0))
    current=>results(k)
    current%nclass=0
    current%grid=0
    current%fit=.false.
    current%absolute=0d0
    current%valid=.true.
    if (k==1) then
       call fo_begin_record()
    else
       call fo_begin_replay(shifts(k-1))
    endif
    ! In particular, sChan_order must replay the original random choices
    ! instead of reusing the ordering cached by the preceding evaluation.
    new_point=.true.
    dummy=sigint(x,vol,ifl,current%f)
    call finish_class()
    call fo_end_pass()
    current%passed=pass_cuts_check
    current%mismatch=fo_mismatch
    current%valid=current%valid.and.all(ieee_is_finite(current%f))
    call capture_surrogate_point(current%surrogate)
  end subroutine

  logical function agrees(i,j,atol)
    integer, intent(in) :: i,j
    double precision, intent(in) :: atol
    agrees=.false.
    associate(a=>results(i),b=>results(j))
      if (.not.a%valid.or..not.b%valid.or.a%mismatch.or.b%mismatch) return
      if (a%nclass/=b%nclass.or.(a%passed.neqv.b%passed)) return
      if (abs(a%f(2)-b%f(2))>atol+rtol*max(abs(a%f(2)),abs(b%f(2)))) return
      if (.not.fo_lines_agree(a%lines(:a%nclass),b%lines(:b%nclass),atol,rtol)) return
    end associate
    agrees=.true.
  end function

  subroutine commit(k,vol,f)
    integer, intent(in) :: k
    double precision :: vol,f(nintegrals)
    logical :: pineappl
    common /for_pineappl/ pineappl
    integer :: c
    current=>results(k)
    f=current%f
    pass_cuts_check=current%passed
    fo_bad_point=.false.
    call restore_surrogate_point(current%surrogate)
    do c=1,current%nclass
       call activate_weight_lines(current%lines(c))
       if (current%fit.and..not.fo_frozen) call virt_surrogate_fit_point
       if (pineappl) call fill_pineappl_weights(vol)
       call fill_plots
       call park_weight_lines(current%lines(c))
    enddo
    if (current%grid/=0) call fill_MC_integer(current%grid,current%choice,current%grid_weight)
    samples(ichan)=samples(ichan)+1
    mean_square(ichan)=mean_square(ichan)+(f(2)**2-mean_square(ichan))/samples(ichan)
  end subroutine

  double precision function checked_sigint(x,vol,ifl,f)
    integer :: ifl,k
    double precision :: x(ndimmax),vol,f(nintegrals),rms,atol
    logical :: check
    character(16) :: mode
    if (.not.initialized) then
       call get_environment_variable('MG7_FO_ROTATION',mode)
       diagnostic=mode=='diagnostic'
       force_check=mode=='all'.or.diagnostic
       disable_check=mode=='off'
       initialized=.true.
    endif
    checked_sigint=0d0
    call evaluate(1,x,vol,ifl)
    rms=sqrt(max(0d0,mean_square(ichan)))
    check=force_check.or.fo_suspect.or..not.current%valid.or.mod(fo_points,4096_8)==0
    if (current%valid) then
       check=check.or.current%absolute>cancellation*abs(current%f(2))
       check=check.or.abs(current%f(2))>10d0*rms
    endif
    k=1
    if (check.and..not.disable_check) then
       fo_checked=fo_checked+1
       ! Apply the same tolerance on the channel scale near zero.
       ! Scaling to the large cancelling terms can hide an unstable residual.
       atol=rtol*rms
       call evaluate(2,x,vol,ifl)
       if (.not.agrees(1,2,atol)) then
          call evaluate(3,x,vol,ifl)
          if (results(2)%mismatch.or.results(3)%mismatch) then
             ! An incomparable replay cannot establish numerical failure.
             mismatches=mismatches+1
             if (mismatches<=5) write(*,*) 'Inconclusive FO replay at draw/channel',fo_points+1,ichan
          else if (agrees(1,3,atol)) then
             k=1
          else if (agrees(2,3,atol)) then
             k=2
          else
             k=0
          endif
          if (diagnostic.and.results(1)%valid) then
             if (k/=1) write(*,*) 'FO diagnostic draw/channel, signed weights', &
                  fo_points+1,ichan,results(1)%f(2),results(2)%f(2),results(3)%f(2)
             k=1
          endif
          if (k==2) then
             fo_rescued=fo_rescued+1
             if (fo_rescued<=5) write(*,*) 'Rescued FO draw/channel, signed weights', &
                  fo_points+1,ichan,results(1)%f(2),results(2)%f(2),results(3)%f(2)
          endif
       endif
    endif
    if (k==1.and..not.results(1)%valid) k=0
    if (k/=0) then
       call commit(k,vol,f)
    else
       fo_unstable=fo_unstable+1
       if (fo_unstable<=5) then
          write(*,*) 'Excluded unstable FO draw/channel/config',fo_points+1,ichan,iconfig
          write(*,*) 'Coordinates',x(:ndim)
          if (.not.disable_check) write(*,*) 'Signed weights',results(1)%f(2),results(2)%f(2),results(3)%f(2)
       endif
       f=0d0
       pass_cuts_check=results(1)%passed
       fo_bad_point=.true.
    endif
  end function
end module fo_stability

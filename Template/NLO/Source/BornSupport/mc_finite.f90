! The finiteness test of the NLO code: use is_finite instead of
! ieee_is_finite. gfortran saves and restores the floating-point environment
! on every call of a routine that uses ieee_arithmetic or ieee_exceptions
! (about 0.2 microseconds), and of a routine that uses a module which does so
! in its specification part. This module keeps its IEEE use inside the
! fallback routine, so that its users pay nothing.
module mc_finite
  implicit none
  private
  public :: is_finite
contains

  elemental logical function is_finite(x) result(finite)
    use, intrinsic :: iso_fortran_env, only: int64
    real(8), intent(in) :: x
    integer(int64), parameter :: exponent_mask=int(z'7ff0000000000000',int64)
    ! Check the representation at compile time, including mixed-endian
    ! layouts. Integer classification leaves exception flags untouched and
    ! needs no floating-point state; ieee_is_finite is kept for other
    ! representations, in a routine of its own.
    logical, parameter :: binary64=storage_size(0d0).eq.64.and. &
         radix(0d0).eq.2.and.digits(0d0).eq.53.and. &
         transfer(1d0,0_int64).eq.int(z'3ff0000000000000',int64).and. &
         transfer(-1d0,0_int64).eq.int(z'bff0000000000000',int64).and. &
         transfer(huge(0d0),0_int64).eq.int(z'7fefffffffffffff',int64)
    if (binary64) then
      finite=iand(transfer(x,0_int64),exponent_mask).ne.exponent_mask
    else
      finite=is_finite_standard(x)
    endif
  end function

  elemental logical function is_finite_standard(x) result(finite)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    real(8), intent(in) :: x
    finite=ieee_is_finite(x)
  end function

end module mc_finite

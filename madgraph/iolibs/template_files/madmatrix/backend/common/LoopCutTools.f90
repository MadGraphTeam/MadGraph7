! Copyright (C) 2026 UCLouvain.
! Licensed under the GNU Lesser General Public License (version 3 or later).
!
! CutTools for the one-loop virtual of LoopVirtual.cc: MadLoop's CTLOOP and INITCT
! (madgraph/iolibs/template_files/loop_optimized/CT_interface.inc), with the numerators of
! loop_num.inc, LOOPNUM and MPLOOPNUM: MadLoop's EVAL_POLY of the coefficients of one integral at
! -q. The C++ hands in the coefficients and the powers of q0 to q3 of each coefficient, in
! MadLoop's order (LoopVirtual.h, coefficient_powers), with the momenta of the denominators as
! CTLOOP builds them.
!
! In double precision (CTMode 1 and 2) CutTools calls only the double numerator: its own switch
! to multiple precision is its mode 0, which MadLoop's stability test does not use. The quadruple
! numerator evaluates double-double coefficients in real*16 (CTMode 4 and 5, the rescue).
!
! This needs CutTools' quadruple-precision build, whose multiple-precision type is real*16 (its
! cts_mpc.h: COMPLEX(KIND=16)), as the HEPTools and vendor builds of MadLoop are.

module madmatrix_loop_cuttools
  use iso_c_binding
  implicit none
  private
  logical, save :: initialised = .false.
  ! the integral being reduced: its rank, coefficients and their powers of q
  integer, save :: num_rank = 0, num_ncoefs = 0
  integer(c_int), pointer, save :: num_powers(:, :) => null()       ! (4, ncoefs)
  complex(c_double_complex), pointer, save :: num_coefs(:) => null() ! (ncoefs)
  real(c_double), pointer, save :: num_dd(:, :) => null()            ! (4, ncoefs): re hi, re lo, im hi, im lo
  integer, parameter :: maxlines = 16

contains

  integer function ncoef(r)
    integer, intent(in) :: r
    ncoef = (r + 1) * (r + 2) * (r + 3) * (r + 4) / 24
  end function ncoef

  ! CutTools initialised by another caller of the same CutTools (MadLoop, in a test that links
  ! both): madmatrix_cuttools_init then skips CTSINIT, which allocates CutTools' arrays and stops
  ! when they are already allocated
  subroutine mm_cuttools_initialised() bind(C, name='madmatrix_cuttools_initialised')
    initialised = .true.
  end subroutine mm_cuttools_initialised

  ! INITCT: CTSINIT once for the whole program, as MadLoop's CTINIT (REDUCTIONCODEINIT)
  subroutine mm_cuttools_init(thres, looplib) bind(C, name='madmatrix_cuttools_init')
    real(c_double), value :: thres
    integer(c_int), value :: looplib
    real(kind=8) :: limit
    integer :: lib
    if (initialised) return
    initialised = .true.
    limit = thres
    lib = looplib
    call ctsinit(limit, lib, .true.)
  end subroutine mm_cuttools_init

  ! CTLOOP's call of CTSXCUT for one integral of rank rank with n denominators: pct(0:3, 0:n-1) the
  ! momenta of the denominators (pct(:, 0) the sum of all lines), m2 their squared masses, coefs
  ! the ncoef(rank) coefficients (double precision; null when dd is not), dd the double-double
  ! ones (CTMode 4 and 5), powers(4, *) the powers of q of each. res: CutTools' amp(0:2), the
  ! finite part and the single and double poles, before MadLoop's normalisation
  subroutine mm_cuttools_loop(ctmode, lscale, mu_r, n, rank, pct, m2, coefs, dd, powers, res) &
      bind(C, name='madmatrix_cuttools_loop')
    integer(c_int), value :: ctmode, n, rank
    real(c_double), value :: lscale, mu_r
    real(c_double), intent(in) :: pct(0:3, 0:n - 1)
    complex(c_double_complex), intent(in) :: m2(0:n - 1)
    type(c_ptr), value :: coefs, dd, powers
    complex(c_double_complex), intent(out) :: res(3)
    real(kind=8) :: p(0:3, 0:maxlines - 1), scale, mur
    complex(kind=8) :: m2ct(0:maxlines - 1), amp(0:2), ampcc, ampr1
    logical :: stable
    integer :: mode, nprop, rnk
    if (n > maxlines) stop 'madmatrix_cuttools_loop: more loop lines than 16'
    num_rank = rank
    num_ncoefs = ncoef(rank)
    call c_f_pointer(powers, num_powers, [4, num_ncoefs])
    num_coefs => null()
    num_dd => null()
    if (c_associated(coefs)) call c_f_pointer(coefs, num_coefs, [num_ncoefs])
    if (c_associated(dd)) call c_f_pointer(dd, num_dd, [4, num_ncoefs])
    p(:, 0:n - 1) = pct(:, 0:n - 1)
    m2ct(0:n - 1) = m2(0:n - 1)
    mode = ctmode
    scale = lscale
    mur = mu_r
    nprop = n
    rnk = rank
    call ctsxcut(mode, scale, mur, nprop, numerator, mp_numerator, rnk, p, m2ct, amp, ampcc, ampr1, stable)
    res(1) = amp(0)
    res(2) = amp(1)
    res(3) = amp(2)
  end subroutine mm_cuttools_loop

  ! LOOPNUM: EVAL_POLY at -q, rank by rank, each term c(j) q(a) q(b) ... from the left
  subroutine numerator(q, res)
    complex(kind=8), intent(in) :: q(0:3)
    complex(kind=8), intent(out) :: res
    complex(kind=8) :: mq(0:3), term
    integer :: j, k, m
    if (.not. associated(num_coefs)) stop 'madmatrix_cuttools: no double-precision coefficients'
    mq = -q
    res = num_coefs(1)
    do j = 2, num_ncoefs
      term = num_coefs(j)
      do k = 0, 3
        do m = 1, num_powers(k + 1, j)
          term = term * mq(k)
        end do
      end do
      res = res + term
    end do
  end subroutine numerator

  ! MPLOOPNUM: the same in real*16, of the double-double coefficients (each the sum of its two
  ! doubles, exact in real*16)
  subroutine mp_numerator(q, res)
    complex(kind=16), intent(in) :: q(0:3)
    complex(kind=16), intent(out) :: res
    complex(kind=16) :: mq(0:3), term
    integer :: j, k, m
    if (.not. associated(num_dd)) stop 'madmatrix_cuttools: no double-double coefficients'
    mq = -q
    res = coef16(1)
    do j = 2, num_ncoefs
      term = coef16(j)
      do k = 0, 3
        do m = 1, num_powers(k + 1, j)
          term = term * mq(k)
        end do
      end do
      res = res + term
    end do
  contains
    complex(kind=16) function coef16(j)
      integer, intent(in) :: j
      coef16 = cmplx(real(num_dd(1, j), 16) + real(num_dd(2, j), 16), real(num_dd(3, j), 16) + real(num_dd(4, j), 16), 16)
    end function coef16
  end subroutine mp_numerator

end module madmatrix_loop_cuttools

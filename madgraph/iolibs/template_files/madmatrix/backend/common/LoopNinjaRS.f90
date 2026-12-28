! Copyright (C) 2026 UCLouvain.
! Licensed under the GNU Lesser General Public License (version 3 or later).
!
! NinjaRS for the one-loop virtual of LoopVirtual.cc, through its mninjars module (the module
! MadLoop uses, with its one context): MadLoop's NINJARS_LOOP and MP_NINJARS_LOOP
! (madgraph/iolibs/template_files/loop_optimized/NINJARS_interface.inc).
!
! In double precision the C++ builds NINJARS_LOOP's inputs (the momenta of the denominators, the
! kinematic matrix and the coefficients for q -> -q, as for Ninja) and this calls the reduction,
! the plain one for a batch of them, or the compensated one (MadLoop's retry). In quadruple
! precision this does all of MP_NINJARS_LOOP in real*16, from the double-double loop momenta and
! coefficients of the rescue's page.

module madmatrix_loop_ninjars
  use iso_c_binding
  use mninjars
  implicit none
  private
  integer, parameter :: qk = KI_QNRS

contains

  include 'LoopQuadKinematics.inc'

  ! NINJARS_LOOP's call of NINJARS_TENSOR_EVALUATE_COMPENSATED (MadLoop's retry) for n lines and
  ! rank rank: coefs the ncoef(rank) coefficients for q -> -q, s the real kinematic matrix (n, n),
  ! p(0:3, n) the momenta of the denominators, m2 the squared masses, mur2 the squared scale,
  ! pole_mode MAX(0, LoopPoleMode). res: NinjaRS's finite part and poles; status: NinjaRS's
  subroutine mm_ninjars_dp_compensated(n, rank, coefs, s, p, m2, mur2, pole_mode, res, status) &
      bind(C, name='madmatrix_ninjars_dp_compensated')
    integer(c_int), value :: n, rank, pole_mode
    complex(c_double_complex), intent(in) :: coefs(*), m2(n)
    real(c_double), intent(in) :: s(n, n), p(0:3, n)
    real(c_double), value :: mur2
    complex(c_double_complex), intent(out) :: res(0:2)
    integer(c_int), intent(out) :: status
    complex(KI_NRS) :: nrs_res(0:2), r1
    integer :: nc, st
    nc = (rank + 1) * (rank + 2) * (rank + 3) * (rank + 4) / 24
    call ninjars_tensor_evaluate_compensated(coefs(1:nc), n, rank, s, p, m2, mur2, nrs_res, r1, st, pole_mode)
    res = nrs_res
    status = st
  end subroutine mm_ninjars_dp_compensated

  ! The plain reduction for lanes integrals with the same n and rank: the last dimension of every
  ! argument, each as for mm_ninjars_dp_compensated. direction is 1 or 2, the loop direction of all
  ! of them: the masters that its loops share are evaluated once (ninjars.h). Each has the results
  ! and status of a batch of its own, to the bit
  subroutine mm_ninjars_dp_batch(n, rank, lanes, coefs, s, p, m2, mur2, pole_mode, direction, res, statuses) &
      bind(C, name='madmatrix_ninjars_dp_batch')
    integer(c_int), value :: n, rank, lanes, pole_mode, direction
    complex(c_double_complex), intent(in) :: coefs((rank + 1) * (rank + 2) * (rank + 3) * (rank + 4) / 24, lanes), m2(n, lanes)
    real(c_double), intent(in) :: s(n, n, lanes), p(0:3, n, lanes), mur2(lanes)
    complex(c_double_complex), intent(out) :: res(0:2, lanes)
    integer(c_int), intent(out) :: statuses(lanes)
    complex(KI_NRS) :: r1(lanes)
    call ninjars_tensor_evaluate_batch(coefs, n, rank, lanes, s, p, m2, mur2, res, r1, statuses, pole_mode, direction)
  end subroutine mm_ninjars_dp_batch

  ! MP_NINJARS_LOOP for the integral of group g in CTMode ctmode (4 or 5): n lines, rank rank,
  ! wdd(1:2, 0:3, *) the double-double momenta of the wavefunctions, mothers and pairing the
  ! group's, m2l the squared masses (double precision, MadLoop's M2L), dd(4, *) the ncoef(rank)
  ! double-double coefficients, mu_r the scale, osthres MadLoop's OSThres, pole_mode
  ! MAX(0, LoopPoleMode). res: 2 Re(.) / (16 pi^2) of NinjaRS's results rounded to double, as
  ! MadLoop; stable: false where MadLoop sets FPE_IN_QP_REDUCTION (res then zero)
  subroutine mm_ninjars_qp(ctmode, n, rank, wdd, mothers, pairing, m2l, dd, mu_r, osthres, pole_mode, res, stable) &
      bind(C, name='madmatrix_ninjars_qp')
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    integer(c_int), value :: ctmode, n, rank, pole_mode
    real(c_double), intent(in) :: wdd(2, 0:3, *)
    integer(c_int), intent(in) :: mothers(*), pairing(*)
    complex(c_double_complex), intent(in) :: m2l(n)
    real(c_double), intent(in) :: dd(4, *)
    real(c_double), value :: mu_r, osthres
    real(c_double), intent(out) :: res(3)
    integer(c_int), intent(out) :: stable
    real(kind=8), parameter :: normalization = 1.d0 / (16.d0 * 3.14159265358979323846d0**2)
    real(qk) :: pl(0:3, n), p_nrs(0:3, n), p_s_mat(n, 0:3), real_s_mat(n, n), nrs_scale
    complex(qk) :: masses(n), s_mat(n, n), tensor((rank + 1) * (rank + 2) * (rank + 3) * (rank + 4) / 24)
    complex(qk) :: nrs_res(0:2), r1
    logical :: ok
    integer :: i, j, r, c, nc, nrs_status
    res = 0.d0
    stable = 0
    call quad_loop_momenta(n, wdd, mothers, pairing, pl)
    masses = cmplx(m2l, kind=qk)
    call quad_switch_order(ctmode, n, pl, masses)
    if (.not. quad_denominators(n, pl, p_nrs)) return
    do j = 1, n
      do i = 0, 3
        p_s_mat(j, i) = p_nrs(i, j)
      end do
    end do
    call quad_kinematic_matrix(n, p_s_mat, masses, osthres, s_mat)
    do j = 1, n
      do i = 1, n
        real_s_mat(i, j) = real(s_mat(i, j) + masses(i) + masses(j), kind=qk)
      end do
    end do
    ! the coefficients, for q -> -q in NinjaRS's denominator convention
    c = 0
    do r = 0, rank
      nc = (r + 1) * (r + 2) * (r + 3) * (r + 4) / 24
      do while (c < nc)
        tensor(c + 1) = quad_complex(dd(:, c + 1))
        if (mod(r, 2) == 1) tensor(c + 1) = -tensor(c + 1)
        c = c + 1
      end do
    end do
    nrs_scale = real(mu_r**2, kind=qk)
    call ninjars_tensor_evaluate(tensor, n, rank, real_s_mat, p_nrs, masses, nrs_scale, nrs_res, r1, nrs_status, pole_mode)
    ok = nrs_status == NINJARS_SUCCESS
    do i = 0, 2
      ok = ok .and. ieee_is_finite(real(nrs_res(i), kind=qk))
      ok = ok .and. ieee_is_finite(aimag(nrs_res(i)))
    end do
    if (.not. ok) return
    do i = 0, 2
      res(i + 1) = normalization * 2.d0 * dble(nrs_res(i))
    end do
    do i = 1, 3
      ok = ok .and. ieee_is_finite(res(i))
    end do
    if (.not. ok) then
      res = 0.d0
      return
    end if
    stable = 1
  end subroutine mm_ninjars_qp

end module madmatrix_loop_ninjars

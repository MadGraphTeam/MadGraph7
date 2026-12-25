! Copyright (C) 2026 UCLouvain.
! Licensed under the GNU Lesser General Public License (version 3 or later).
!
! Ninja in quadruple precision for the rescue of LoopVirtual.cc: MadLoop's MP_NINJA_LOOP
! (madgraph/iolibs/template_files/loop_optimized/CT_interface.inc), in real*16 from the
! double-double loop momenta and coefficients of the rescue's page. This needs a Ninja built with
! its quadruple-precision library (configure --enable-quadninja), whose mninja module has the
! real(KI_QNIN) form of ninja_tensor_evaluate.

module madmatrix_loop_ninja_quad
  use iso_c_binding
  use mninja
  implicit none
  private
  integer, parameter :: qk = 16

contains

  include 'LoopQuadKinematics.inc'

  ! MP_NINJA_LOOP for the integral of group g in CTMode ctmode (4 or 5): n lines, rank rank,
  ! wdd(1:2, 0:3, *) the double-double momenta of the wavefunctions, mothers and pairing the
  ! group's (as LoopVirtual.cc's reduce reads them), m2l the squared masses of the lines (double
  ! precision, as MadLoop's M2L), dd(4, *) the ncoef(rank) coefficients (re hi, re lo, im hi, im lo),
  ! mu_r the renormalisation scale. res: the finite part and the poles, 2 Re(.) / (16 pi^2) of
  ! Ninja's results rounded to double, as MadLoop. flag: 0, or 1 for NINJA_UNSTABLE_KINEMATICS
  ! (FPE_IN_QP_REDUCTION, res kept), or 2 for a loop that does not conserve momentum (MadLoop's
  ! flag CT968, where it stops; res zero)
  subroutine mm_ninja_qp(ctmode, n, rank, wdd, mothers, pairing, m2l, dd, mu_r, osthres, res, flag) &
      bind(C, name='madmatrix_ninja_qp')
    integer(c_int), value :: ctmode, n, rank
    real(c_double), intent(in) :: wdd(2, 0:3, *)
    integer(c_int), intent(in) :: mothers(*), pairing(*)
    complex(c_double_complex), intent(in) :: m2l(n)
    real(c_double), intent(in) :: dd(4, *)
    real(c_double), value :: mu_r, osthres
    real(c_double), intent(out) :: res(3)
    integer(c_int), intent(out) :: flag
    real(kind=8), parameter :: normalization = 1.d0 / (16.d0 * 3.14159265358979323846d0**2)
    real(qk) :: pl(0:3, n), p_tmp(0:3, 0:n - 1), absp_tmp(0:3), mp_p(0:3, n), p_s_mat(n, 0:3)
    real(qk) :: mp_real_s_mat(n, n), ninja_scale
    complex(qk) :: mp_m2l(n), mp_s_mat(n, n), tensor(0:(rank + 1) * (rank + 2) * (rank + 3) * (rank + 4) / 24 - 1)
    complex(qk) :: ninja_res(0:2), ninja_r1
    real(kind=8) :: ref_p
    integer :: i, j, k, r, c, nc
    integer(c_int) :: ninja_status
    res = 0.d0
    flag = 0
    call quad_loop_momenta(n, wdd, mothers, pairing, pl)
    do i = 1, n
      mp_m2l(i) = cmplx(m2l(i), kind=16)
    end do
    call quad_switch_order(ctmode, n, pl, mp_m2l)
    do i = 0, 3
      absp_tmp(i) = 0.0_qk
      do j = 0, n - 1
        p_tmp(i, j) = 0.0_qk
      end do
    end do
    do i = 0, 3
      do j = 1, n
        p_tmp(i, 0) = p_tmp(i, 0) + pl(i, j)
        absp_tmp(i) = absp_tmp(i) + abs(pl(i, j))
      end do
    end do
    ! (MadLoop's REF_P is real*8 and its 1e-6 a default real)
    ref_p = max(absp_tmp(0), absp_tmp(1), absp_tmp(2), absp_tmp(3))
    do i = 0, 3
      absp_tmp(i) = max(real(ref_p * real(1e-6, 8), qk), absp_tmp(i))
    end do
    if (ref_p > 1.e-8_16) then
      do i = 0, 3
        if ((p_tmp(i, 0) / absp_tmp(i)) > 1.e-6_16) then
          flag = 2
          return
        end if
      end do
    end if
    do i = 0, 3
      do j = 1, n - 1
        do k = 1, j
          p_tmp(i, j) = p_tmp(i, j) + pl(i, k)
        end do
      end do
    end do
    do i = 0, n - 1
      do k = 0, 3
        mp_p(k, i + 1) = p_tmp(k, i)
      end do
    end do
    ! the coefficients, for q -> -q (MP_INVERT_MOMENTA_IN_POLYNOMIAL)
    c = 0
    do r = 0, rank
      nc = (r + 1) * (r + 2) * (r + 3) * (r + 4) / 24
      do while (c < nc)
        tensor(c) = quad_complex(dd(:, c + 1))
        if (mod(r, 2) == 1) tensor(c) = -tensor(c)
        c = c + 1
      end do
    end do
    do j = 1, n
      do i = 0, 3
        p_s_mat(j, i) = mp_p(i, j)
      end do
    end do
    call quad_kinematic_matrix(n, p_s_mat, mp_m2l, osthres, mp_s_mat)
    do i = 1, n
      do j = 1, n
        mp_real_s_mat(i, j) = real(mp_s_mat(i, j) + mp_m2l(i) + mp_m2l(j), kind=16)
      end do
    end do
    ninja_scale = real(mu_r**2, kind=16)
    call ninja_tensor_evaluate(tensor, n, rank, mp_real_s_mat, mp_p, mp_m2l, ninja_scale, ninja_res, ninja_r1, ninja_status)
    if (ninja_status == NINJA_UNSTABLE_KINEMATICS) flag = 1
    do i = 0, 2
      res(i + 1) = normalization * 2.0d0 * dble(dcmplx(ninja_res(i)))
    end do
  end subroutine mm_ninja_qp

end module madmatrix_loop_ninja_quad

! Copyright (C) 2026 UCLouvain.
! Licensed under the GNU Lesser General Public License (version 3 or later).
!
! The quadruple-precision kinematics of MadLoop's MP reductions (MP_NINJA_LOOP, MP_NINJARS_LOOP,
! MP_TIRUST_TENSOR_DIAGNOSTIC): the loop momenta, MP_SWITCH_ORDER and MP_BUILD_KINEMATIC_MATRIX,
! in real*16 as MadLoop computes them. Included in the CONTAINS part of the modules of
! LoopNinjaQuad.f90, LoopNinjaRS.f90 and LoopTIRust.f90, which define the kind qk (real*16).

  ! The loop momenta of helas_loop_amplitude.inc in quadruple precision (MP_PL): line j minus the
  ! sum of the momenta of its pairing(j) tree wavefunctions, mothers (0-based) in the order of the
  ! lines; wdd(1:2, 0:3, w) the double-double momenta (hi, lo) of wavefunction w, taken to real*16
  subroutine quad_loop_momenta(n, wdd, mothers, pairing, pl)
    integer, intent(in) :: n
    real(c_double), intent(in) :: wdd(2, 0:3, *)
    integer(c_int), intent(in) :: mothers(*), pairing(*)
    real(qk), intent(out) :: pl(0:3, n)
    integer :: i, j, k, m
    do i = 0, 3
      m = 1
      do j = 1, n
        pl(i, j) = 0.0_qk
        do k = m, m + pairing(j) - 1
          pl(i, j) = pl(i, j) - (real(wdd(1, i, mothers(k) + 1), qk) + real(wdd(2, i, mothers(k) + 1), qk))
        end do
        m = m + pairing(j)
      end do
    end do
  end subroutine quad_loop_momenta

  ! A double-double complex (re hi, re lo, im hi, im lo) in real*16
  complex(qk) function quad_complex(dd)
    real(c_double), intent(in) :: dd(4)
    quad_complex = cmplx(real(dd(1), qk) + real(dd(2), qk), real(dd(3), qk) + real(dd(4), qk), kind=qk)
  end function quad_complex

  ! MP_SWITCH_ORDER (TIR_interface.inc) without its PDEN: the loop read the other way, for the
  ! loop-direction test (CTMode 2 and 5)
  subroutine quad_switch_order(ctmode, n, pl, m2l)
    integer, intent(in) :: ctmode, n
    real(qk), intent(inout) :: pl(0:3, n)
    complex(qk), intent(inout) :: m2l(n)
    real(qk) :: new_pl(0:3, n)
    complex(qk) :: new_m2l(n)
    integer :: i, j
    if (ctmode /= 2 .and. ctmode /= 5) return
    if (n <= 2) return
    do i = 2, n
      new_m2l(i) = m2l(n - i + 2)
    end do
    do i = 2, n
      m2l(i) = new_m2l(i)
    end do
    do i = 1, n
      do j = 0, 3
        new_pl(j, i) = -pl(j, n + 1 - i)
      end do
    end do
    do i = 1, n
      do j = 0, 3
        pl(j, i) = new_pl(j, i)
      end do
    end do
  end subroutine quad_switch_order

  ! MP_BUILD_KINEMATIC_MATRIX (CT_interface.inc): the kinematic matrix with MadLoop's on-shell
  ! thresholds (OSThres)
  subroutine quad_kinematic_matrix(n, p_loop, m2l, osthres, s_mat)
    integer, intent(in) :: n
    real(qk), intent(in) :: p_loop(n, 0:3)
    complex(qk), intent(in) :: m2l(n)
    real(c_double), intent(in) :: osthres
    complex(qk), intent(out) :: s_mat(n, n)
    complex(qk) :: diffsq
    real(qk) :: ref_normalization
    integer :: i, j, k
    do i = 1, n
      do j = 1, n
        if (i == j) then
          s_mat(i, j) = -(m2l(i) + m2l(j))
        else
          diffsq = (cmplx(p_loop(i, 0), 0.0_qk, kind=qk) - cmplx(p_loop(j, 0), 0.0_qk, kind=qk))**2
          do k = 1, 3
            diffsq = diffsq - (cmplx(p_loop(i, k), 0.0_qk, kind=qk) - cmplx(p_loop(j, k), 0.0_qk, kind=qk))**2
          end do
          s_mat(i, j) = diffsq - m2l(i) - m2l(j)
          if (abs(m2l(i)) /= 0.0_qk) then
            if (abs((diffsq - m2l(i)) / m2l(i)) < osthres) s_mat(i, j) = -m2l(j)
          end if
          if (abs(m2l(j)) /= 0.0_qk) then
            if (abs((diffsq - m2l(j)) / m2l(j)) < osthres) s_mat(i, j) = -m2l(i)
          end if
          ref_normalization = 0.0_qk
          ref_normalization = ref_normalization + abs(p_loop(i, 0)) + abs(p_loop(j, 0))
          ref_normalization = (ref_normalization / 2.0_qk)**2
          if (ref_normalization /= 0.0_qk) then
            if (abs(diffsq / ref_normalization) < osthres) s_mat(i, j) = -(m2l(i) + m2l(j))
          end if
        end if
      end do
    end do
  end subroutine quad_kinematic_matrix

  ! The momentum check and the momenta of the denominators of MP_NINJARS_LOOP and
  ! MP_TIRUST_TENSOR_DIAGNOSTIC: false when the loop does not conserve momentum; else p(:, 1) the
  ! sum of all lines (zero up to rounding) and p(:, j) the sum of lines 1 to j - 1, accumulated in
  ! order from zero
  logical function quad_denominators(n, pl, p)
    integer, intent(in) :: n
    real(qk), intent(in) :: pl(0:3, n)
    real(qk), intent(out) :: p(0:3, n)
    real(qk) :: ptot(0:3), absp(0:3), ref_p, sum
    integer :: i, j
    quad_denominators = .false.
    ptot = 0.0_qk
    absp = 0.0_qk
    do i = 0, 3
      do j = 1, n
        ptot(i) = ptot(i) + pl(i, j)
        absp(i) = absp(i) + abs(pl(i, j))
      end do
    end do
    ref_p = maxval(absp)
    if (ref_p > 1.d-8) then
      do i = 0, 3
        if (abs(ptot(i)) / max(ref_p * 1.d-6, absp(i)) > 1.d-6) return
      end do
    end if
    do i = 0, 3
      p(i, 1) = ptot(i)
      sum = 0.0_qk
      do j = 1, n - 1
        sum = sum + pl(i, j)
        p(i, j + 1) = sum
      end do
    end do
    quad_denominators = .true.
  end function quad_denominators

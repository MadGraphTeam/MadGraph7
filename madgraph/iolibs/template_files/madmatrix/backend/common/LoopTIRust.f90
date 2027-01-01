! Copyright (C) 2026 UCLouvain.
! Licensed under the GNU Lesser General Public License (version 3 or later).
!
! TIRust for the one-loop virtual of LoopVirtual.cc, through its mtirust module (the module
! MadLoop uses, with its one context): MadLoop's TIRUST_TENSOR_DIAGNOSTIC, MP_TIRUST_LOOP,
! INITIALIZE_TIRUST and CLEAR_TIRUST_CACHE
! (madgraph/iolibs/template_files/loop_optimized/TIRUST_interface.inc).
!
! In double precision the C++ builds the inputs of TIRUST_TENSOR_DIAGNOSTIC (the shifts, the
! invariants and the masses) and contracts the tensor with the coefficients, as MadLoop's TIRLOOP;
! this calls the reduction. In quadruple precision this does all of MP_TIRUST_LOOP in real*16,
! from the double-double loop momenta and coefficients of the rescue's page. Each process keeps
! the context generation of its plans (INITIALIZE_TIRUST's LAST_GENERATION) itself.

module madmatrix_loop_tirust
  use iso_c_binding
  use mtirust
  implicit none
  private
  integer, parameter :: qk = KI_QTIR

contains

  include 'LoopQuadKinematics.inc'

  ! TIRUST_SUPPORTS for the finite part and the poles (the C++ refuses TIRustComputeFinite false)
  integer(c_int) function mm_tirust_supports(n, rank) bind(C, name='madmatrix_tirust_supports')
    integer(c_int), value :: n, rank
    mm_tirust_supports = merge(1, 0, tirust_supports(n, rank, .true.))
  end function mm_tirust_supports

  ! TIRUST_CONTEXT_GENERATION: negative before the module has a context
  integer(c_int) function mm_tirust_generation() bind(C, name='madmatrix_tirust_generation')
    mm_tirust_generation = tirust_context_generation()
  end function mm_tirust_generation

  ! INITIALIZE_TIRUST's TIRUST_REGISTER_PLAN, for one plan
  integer(c_int) function mm_tirust_register_plan(n, rank) bind(C, name='madmatrix_tirust_register_plan')
    integer(c_int), value :: n, rank
    integer :: status
    call tirust_register_plan(n, rank, status)
    mm_tirust_register_plan = status
  end function mm_tirust_register_plan

  ! TIRUST_SET_CACHE_BUDGET (TIRustCacheMaxBytes)
  integer(c_int) function mm_tirust_set_cache_budget(bytes) bind(C, name='madmatrix_tirust_set_cache_budget')
    integer(c_int64_t), value :: bytes
    integer :: status
    call tirust_set_cache_budget(bytes, status)
    mm_tirust_set_cache_budget = status
  end function mm_tirust_set_cache_budget

  ! CLEAR_TIRUST_CACHE: only a context that exists
  subroutine mm_tirust_clear_cache() bind(C, name='madmatrix_tirust_clear_cache')
    if (tirust_context_generation() >= 0) call tirust_clear_cache()
  end subroutine mm_tirust_clear_cache

  ! TIRUST_TENSOR_DIAGNOSTIC's call of TIRUST_TENSOR_EVALUATE in double precision, for n lines and
  ! rank rank: shifts(0:3, n), invariants(n, n), masses(n), scale mu_R^2, pole_mode
  ! MAX(0, LoopPoleMode), check_pass and cache_enabled as MadLoop's. raw(nc, 4): TIRust's slots
  ! [UV1, IR1, IR2, finite] in its own order of the coefficients; status: TIRust's
  subroutine mm_tirust_dp(n, rank, shifts, invariants, masses, scale, pole_mode, check_pass, cache_enabled, raw, status) &
      bind(C, name='madmatrix_tirust_dp')
    integer(c_int), value :: n, rank, pole_mode, check_pass, cache_enabled
    real(c_double), intent(in) :: shifts(0:3, n), invariants(n, n)
    complex(c_double_complex), intent(in) :: masses(n)
    real(c_double), value :: scale
    complex(c_double_complex), intent(out) :: raw((rank + 1) * (rank + 2) * (rank + 3) * (rank + 4) / 24, 4)
    integer(c_int), intent(out) :: status
    integer :: st
    call tirust_tensor_evaluate(n, rank, shifts, invariants, masses, scale, raw, st, pole_mode, .true., &
                                check_pass /= 0, cache_enabled /= 0)
    status = st
  end subroutine mm_tirust_dp

  ! MP_TIRUST_LOOP with its MP_TIRUST_TENSOR_DIAGNOSTIC, after the checks the C++ makes first (the
  ! rank, TIRUST_SUPPORTS, the plans and the cache budget): the integral of group g in CTMode
  ! ctmode (4 or 5), n lines, rank rank, wdd(1:2, 0:3, *) the double-double momenta of the
  ! wavefunctions, mothers and pairing the group's, m2l the squared masses (double precision,
  ! MadLoop's M2L), dd(4, *) the ncoef(rank) double-double coefficients, mu_r the scale, osthres
  ! MadLoop's OSThres, pole_mode MAX(0, LoopPoleMode), global_cache TIRustGlobalCache, map(*) the
  ! position (1-based) in TIRust's order of each coefficient in MadLoop's (TIRUST_MAP). res: the
  ! contraction, 2 Re(.) / (16 pi^2) in real*16 rounded to double, as MadLoop; stable: false where
  ! MadLoop sets FPE_IN_QP_REDUCTION (res then zero)
  subroutine mm_tirust_qp(ctmode, n, rank, wdd, mothers, pairing, m2l, dd, mu_r, osthres, pole_mode, global_cache, map, &
                          res, stable) bind(C, name='madmatrix_tirust_qp')
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    integer(c_int), value :: ctmode, n, rank, pole_mode, global_cache
    real(c_double), intent(in) :: wdd(2, 0:3, *)
    integer(c_int), intent(in) :: mothers(*), pairing(*), map(*)
    complex(c_double_complex), intent(in) :: m2l(n)
    real(c_double), intent(in) :: dd(4, *)
    real(c_double), value :: mu_r, osthres
    real(c_double), intent(out) :: res(3)
    integer(c_int), intent(out) :: stable
    ! integer exponent classification of the invariants, as MadLoop's (it does not quiet a sNaN)
    integer, parameter :: ik = selected_int_kind(33)
    integer(ik), parameter :: exponent_mask = int(z'7FFF0000000000000000000000000000', ik)
    real(qk), parameter :: normalization = 1.0e0_16 / (16.0e0_16 * 3.141592653589793238462643383279502884e0_16**2)
    integer(ik) :: bits(n * n)
    real(qk) :: pl(0:3, n), shifts(0:3, n), p_s_mat(n, 0:3), invariants(n, n), scale
    complex(qk) :: masses(n), s_mat(n, n)
    complex(qk) :: raw((rank + 1) * (rank + 2) * (rank + 3) * (rank + 4) / 24, 4)
    complex(qk) :: coefs(0:(rank + 1) * (rank + 2) * (rank + 3) * (rank + 4) / 24 - 1, 3), result(3)
    complex(kind=8) :: resd(3)
    logical :: ok, cache_enabled, check_pass
    integer :: i, j, k, nc, status
    res = 0.d0
    stable = 0
    call quad_loop_momenta(n, wdd, mothers, pairing, pl)
    masses = cmplx(m2l, kind=qk)
    call quad_switch_order(ctmode, n, pl, masses)
    if (.not. quad_denominators(n, pl, shifts)) return
    do j = 1, n
      do i = 0, 3
        p_s_mat(j, i) = shifts(i, j)
      end do
    end do
    call quad_kinematic_matrix(n, p_s_mat, masses, osthres, s_mat)
    do j = 1, n
      do i = 1, n
        invariants(i, j) = real(s_mat(i, j) + masses(i) + masses(j), kind=qk)
      end do
    end do
    ! the ABI reads the upper triangle (i < j): the lower one takes its values when all are finite
    bits = transfer(invariants, bits, n * n)
    if (all(iand(bits, exponent_mask) /= exponent_mask)) then
      do j = 2, n
        do i = 1, j - 1
          if (invariants(j, i) /= invariants(i, j)) invariants(j, i) = invariants(i, j)
        end do
      end do
    end if
    scale = real(mu_r, kind=qk)**2
    nc = (rank + 1) * (rank + 2) * (rank + 3) * (rank + 4) / 24
    cache_enabled = global_cache == -1 .or. n <= global_cache
    check_pass = ctmode == 2 .or. ctmode == 5
    call tirust_tensor_evaluate(n, rank, shifts, invariants, masses, scale, raw, status, pole_mode, .true., check_pass, &
                                cache_enabled)
    if (status /= TIRUST_SUCCESS) return
    do i = 0, nc - 1
      k = map(i + 1)
      do j = 1, 4
        if (.not. ieee_is_finite(real(raw(k, j), kind=qk)) .or. .not. ieee_is_finite(aimag(raw(k, j)))) return
      end do
      coefs(i, 1) = raw(k, 4)
      coefs(i, 2) = raw(k, 1) + raw(k, 2)
      coefs(i, 3) = raw(k, 3)
    end do
    ! MP_TIRUST_LOOP: the contraction with the coefficients, in real*16
    ok = .true.
    result = 0
    do i = 1, 3
      do j = 0, nc - 1
        result(i) = result(i) + quad_complex(dd(:, j + 1)) * coefs(j, i)
      end do
      result(i) = 2.0e0_16 * normalization * real(result(i), kind=qk)
      resd(i) = cmplx(result(i), kind=kind(0d0))
      ok = ok .and. ieee_is_finite(dble(resd(i))) .and. ieee_is_finite(aimag(resd(i)))
    end do
    if (.not. ok) return
    do i = 1, 3
      res(i) = dble(resd(i))
    end do
    stable = 1
  end subroutine mm_tirust_qp

end module madmatrix_loop_tirust

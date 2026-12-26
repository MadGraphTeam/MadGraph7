! Copyright (C) 2026 UCLouvain.
! Licensed under the GNU Lesser General Public License (version 3 or later).
!
! The C entry points to COLLIER (a Fortran module) that LoopVirtual.cc calls with
! MADMATRIX_LOOP_COLLIER: one per COLLIER routine that MadLoop's COLLIER_interface.inc and
! INITCOLLIER (Template/loop_material/StandAlone/SubProcesses/MadLoopCommons.inc) call, with
! the same arguments. No logic: the order of the calls and their arguments are LoopVirtual.cc's.
!
! Compile with the include directory of COLLIER's modules (-I<COLLIER>/include, where
! collier.mod is) and link with -lcollier.

module madmatrix_loop_collier
  use, intrinsic :: iso_c_binding
  use collier
  implicit none
contains

  ! Init_cll(Nmax, rmax, folder, noreset): MadLoop's INITCOLLIER, without the output folder
  ! unless COLLIERCanOutput
  subroutine mm_init(nmax, rmax, canoutput) bind(C, name='madmatrix_collier_init')
    integer(c_int), value :: nmax, rmax, canoutput
    if (canoutput .ne. 0) then
      call Init_cll(int(nmax), int(rmax), 'COLLIER_output', .false.)
    else
      call Init_cll(int(nmax), int(rmax), '', .false.)
    end if
  end subroutine mm_init

  subroutine mm_set_req_acc(acc) bind(C, name='madmatrix_collier_set_req_acc')
    real(c_double), value :: acc
    double precision :: a
    a = acc
    call SetReqAcc_cll(a)
  end subroutine mm_set_req_acc

  subroutine mm_set_mode(mode) bind(C, name='madmatrix_collier_set_mode')
    integer(c_int), value :: mode
    call SetMode_cll(int(mode))
  end subroutine mm_set_mode

  subroutine mm_init_cache_system(ncaches, nmax) bind(C, name='madmatrix_collier_init_cache_system')
    integer(c_int), value :: ncaches, nmax
    call InitCacheSystem_cll(int(ncaches), int(nmax))
  end subroutine mm_init_cache_system

  subroutine mm_switch_off_cache_system() bind(C, name='madmatrix_collier_switch_off_cache_system')
    call SwitchOffCacheSystem_cll()
  end subroutine mm_switch_off_cache_system

  subroutine mm_switch_on_cache(cache) bind(C, name='madmatrix_collier_switch_on_cache')
    integer(c_int), value :: cache
    call SwitchOnCache_cll(int(cache))
  end subroutine mm_switch_on_cache

  subroutine mm_switch_off_cache(cache) bind(C, name='madmatrix_collier_switch_off_cache')
    integer(c_int), value :: cache
    call SwitchOffCache_cll(int(cache))
  end subroutine mm_switch_off_cache

  subroutine mm_switch_off_err_stop() bind(C, name='madmatrix_collier_switch_off_err_stop')
    call SwitchOffErrStop_cll()
  end subroutine mm_switch_off_err_stop

  ! The address of a variable of COLLIER's cache module, to tell which loaded image holds this
  ! COLLIER: LoopVirtual.cc keeps COLLIER's state in its own image, so COLLIER must be in that image
  ! too (linked statically, with hidden symbols), not shared with another library. LOC is an
  ! extension of gfortran and the other Fortran compilers MadLoop supports.
  function mm_data_address() bind(C, name='madmatrix_collier_data_address') result(address)
    use cache, only: ncache_max
    integer(c_intptr_t) :: address
    address = loc(ncache_max)
  end function mm_data_address

  ! InitEvent_cll(cache), or InitEvent_cll() for cache 0 (no global cache)
  subroutine mm_init_event(cache) bind(C, name='madmatrix_collier_init_event')
    integer(c_int), value :: cache
    if (cache .gt. 0) then
      call InitEvent_cll(int(cache))
    else
      call InitEvent_cll()
    end if
  end subroutine mm_init_event

  subroutine mm_set_delta_uv(delta) bind(C, name='madmatrix_collier_set_delta_uv')
    real(c_double), value :: delta
    double precision :: d
    d = delta
    call SetDeltaUV_cll(d)
  end subroutine mm_set_delta_uv

  subroutine mm_set_delta_ir(delta1, delta2) bind(C, name='madmatrix_collier_set_delta_ir')
    real(c_double), value :: delta1, delta2
    double precision :: d1, d2
    d1 = delta1
    d2 = delta2
    call SetDeltaIR_cll(d1, d2)
  end subroutine mm_set_delta_ir

  subroutine mm_set_mu_uv2(mu2) bind(C, name='madmatrix_collier_set_mu_uv2')
    real(c_double), value :: mu2
    double precision :: m
    m = mu2
    call SetMuUV2_cll(m)
  end subroutine mm_set_mu_uv2

  subroutine mm_set_mu_ir2(mu2) bind(C, name='madmatrix_collier_set_mu_ir2')
    real(c_double), value :: mu2
    double precision :: m
    m = mu2
    call SetMuIR2_cll(m)
  end subroutine mm_set_mu_ir2

  ! TNten_cll(TN, TNuv, MomVec, MomInv, masses2, N, rank, TNerr) for N >= 2 and
  ! TNten_cll(TN, TNuv, masses2, N, rank, TNerr) for N = 1, as COLLIERLOOP calls it.
  ! tn(0:rank,0:rank,0:rank,0:rank) (Fortran order), momvec(0:3,N-1), mominv(N(N-1)/2),
  ! masses2(0:N-1), tnerr(0:rank). TNuv is not returned: MadLoop does not use it.
  subroutine mm_tnten(tn, momvec, mominv, masses2, n, rank, tnerr) bind(C, name='madmatrix_collier_tnten')
    integer(c_int), value :: n, rank
    complex(c_double_complex), intent(out) :: tn(0:rank, 0:rank, 0:rank, 0:rank)
    complex(c_double_complex), intent(in) :: momvec(0:3, max(n - 1, 1)), mominv(max((n * (n - 1)) / 2, 1))
    complex(c_double_complex), intent(in) :: masses2(0:n - 1)
    real(c_double), intent(out) :: tnerr(0:rank)
    double complex :: t(0:rank, 0:rank, 0:rank, 0:rank), tuv(0:rank, 0:rank, 0:rank, 0:rank)
    double complex :: mv(0:3, max(n - 1, 1)), mi((n * (n - 1)) / 2), m2(0:n - 1)
    double precision :: err(0:rank)
    m2(:) = masses2(:)
    if (n .ne. 1) then
      mv(:, 1:n - 1) = momvec(:, 1:n - 1)
      mi(:) = mominv(1:(n * (n - 1)) / 2)
      call TNten_cll(t, tuv, mv, mi, m2, int(n), int(rank), err)
    else
      call TNten_cll(t, tuv, m2, int(n), int(rank), err)
    end if
    tn(:, :, :, :) = t(:, :, :, :)
    tnerr(:) = err(:)
  end subroutine mm_tnten

end module madmatrix_loop_collier

program smoke
  use mtirust
  use, intrinsic :: iso_c_binding, only: c_int64_t
  use, intrinsic :: ieee_arithmetic
  implicit none
  real(KI_TIR) :: p(0:3,1),s(1,1),bp(0:3,2),bs(2,2),plo(0:3,1),slo(1,1)
  complex(KI_TIR) :: m(1),r(1,4),reference(1,4),bm(2),rlo(1,4)
  real(KI_QTIR) :: qp(0:3,1),qs(1,1),mass_qp
  complex(KI_QTIR) :: qm(1),qr(1,4),qreference(1,4)
  integer(c_int64_t) :: counts(9),qp_counts(6),qp_before(6),route_counts(20)
  integer :: status,pole_mode,first_generation,route
  character(len=512) :: message
  character(len=32) :: option

  call get_command_argument(1,option)
  if (tirust_context_generation() /= -1) stop 25
  if (trim(option) == '--require-poles' .and. .not.tirust_supports(1,0,.false.)) stop 24
  if (tirust_context_generation() /= -1) stop 26

  call tirust_dp_route_statistics(route_counts,status)
  call require_success('unused tensor-route statistics')
  if (any(route_counts /= 0_c_int64_t) .or. tirust_context_generation() /= -1) stop 42

  call check_rounding()
  p = 0
  s = 0
  m = cmplx(4,0,kind=KI_TIR)
  call tirust_register_plan(1,0,status)
  call require_success('register tadpole')
  first_generation = tirust_context_generation()
  if (first_generation < 1) stop 27
  call tirust_register_plan(2,0,status)
  call require_success('register bubble')
  if (tirust_context_generation() /= first_generation) stop 28
  if (.not.tirust_supports(1,0,.true.)) stop 22
  if (.not. tirust_supports(7,7,.true.) .or. tirust_supports(8,0,.true.) .or. tirust_supports(1,8,.true.)) stop 23
  call tirust_tensor_evaluate(1,0,p,s,m,4.0_KI_TIR,r,status)
  call require_success('DP tadpole')
  call tirust_dp_route_statistics(route_counts,status)
  call require_success('primary tensor-route statistics')
  if (route_counts(1) /= 1_c_int64_t .or. sum(route_counts) /= 1_c_int64_t) stop 43
  if (abs(r(1,1)-4)>1e-12_KI_TIR .or. any(abs(r(1,2:3))>1e-12_KI_TIR) .or. &
      abs(r(1,4)-4)>1e-12_KI_TIR) stop 2
  reference = r
  call tirust_tensor_evaluate(1,0,p,s,m,4.0_KI_TIR,r,status)
  call require_success('cached DP tadpole')
  if (any(abs(r-reference)>1e-12_KI_TIR)) stop 3
  call tirust_tensor_evaluate(1,0,p,s,m,4.0_KI_TIR,r,status,check_pass=.true.)
  call require_success('independent check pass')
  call tirust_dp_route_statistics(route_counts,status)
  call require_success('independent tensor-route statistics')
  ! The exact repeat returned the stored complete tensor: not an execution.
  if (route_counts(1) /= 1_c_int64_t .or. route_counts(11) /= 1_c_int64_t .or. &
      sum(route_counts) /= 2_c_int64_t) stop 44
  if (any(abs(r-reference)>1e-12_KI_TIR)) stop 4
  call tirust_tensor_evaluate(1,0,p,s,m,4.0_KI_TIR,r,status,cache_enabled=.false.)
  call require_success('uncached DP tadpole')
  if (any(abs(r-reference)>1e-12_KI_TIR)) stop 5
  call tirust_cache_statistics(counts,status)
  call require_success('cache statistics')
  if (any(counts<0_c_int64_t)) stop 6
  call tirust_clear_cache(status)
  call require_success('clear cache')
  call tirust_dp_route_statistics(route_counts,status)
  call require_success('tensor routes survive event cache clear')
  if (route_counts(1) /= 2_c_int64_t .or. route_counts(11) /= 1_c_int64_t .or. &
      sum(route_counts) /= 3_c_int64_t) stop 45
  if (tirust_context_generation() /= first_generation) stop 29
  call tirust_set_cache_budget(0_c_int64_t,status)
  call require_success('disable cache insertion')
  call tirust_tensor_evaluate(1,0,p,s,m,4.0_KI_TIR,r,status)
  call require_success('zero-budget DP tadpole')
  if (any(abs(r-reference)>1e-12_KI_TIR)) stop 7
  call tirust_set_cache_budget(268435456_c_int64_t,status)
  call require_success('restore cache budget')

  ! Exact last binary128 bit: this cannot survive a double or DD transport.
  mass_qp = 4.0_KI_QTIR*(1.0_KI_QTIR+2.0_KI_QTIR**(-112))
  qm = cmplx(mass_qp,-0.0_KI_QTIR,kind=KI_QTIR)
  qp = 0
  qs = 0
  call tirust_tensor_evaluate(1,0,qp,qs,qm,mass_qp,qr,status)
  call require_success('binary128 tadpole')
  if (real(qr(1,1),kind=KI_QTIR) /= mass_qp .or. real(qr(1,1),kind=KI_QTIR) == 4.0_KI_QTIR) stop 8
  if (abs(aimag(qr(1,1)))>1e-32_KI_QTIR .or. any(abs(qr(1,2:3))>1e-32_KI_QTIR)) stop 9
  if (abs(qr(1,4)-mass_qp)>1e-31_KI_QTIR) stop 10
  qreference = qr
  call tirust_qp_cache_statistics(qp_before,status)
  call require_success('initial QP cache statistics')
  call tirust_tensor_evaluate(1,0,qp,qs,qm,mass_qp,qr,status)
  call require_success('cached binary128 tadpole')
  if (any(abs(qr-qreference)>0.0_KI_QTIR)) stop 36
  call tirust_qp_cache_statistics(qp_counts,status)
  call require_success('repeated QP cache statistics')
  if (qp_counts(1)<=qp_before(1) .or. qp_counts(1)<=0_c_int64_t) stop 37
  if (any(qp_counts(2:6)/=qp_before(2:6))) stop 38
  qp_before = qp_counts
  call tirust_tensor_evaluate(1,0,qp,qs,qm,mass_qp,qr,status,check_pass=.true.)
  call require_success('independent binary128 check pass')
  if (any(abs(qr-qreference)>0.0_KI_QTIR)) stop 39
  call tirust_qp_cache_statistics(qp_counts,status)
  call require_success('independent QP cache statistics')
  ! The check pass has its own QP cache: its first request misses there (never
  ! a hit on the primary entry), is stored, and bypasses nothing.
  if (qp_counts(1)/=qp_before(1) .or. qp_counts(2)/=qp_before(2)+1_c_int64_t) stop 40
  if (qp_counts(3)/=qp_before(3)+1_c_int64_t .or. qp_counts(4)<=qp_before(4)) stop 41
  if (qp_counts(5)/=qp_before(5) .or. qp_counts(6)/=qp_before(6)) stop 46
  qp_before = qp_counts
  call tirust_tensor_evaluate(1,0,qp,qs,qm,mass_qp,qr,status,check_pass=.true.)
  call require_success('repeated binary128 check pass')
  if (any(abs(qr-qreference)>0.0_KI_QTIR)) stop 47
  call tirust_qp_cache_statistics(qp_counts,status)
  call require_success('repeated check QP cache statistics')
  if (qp_counts(1)/=qp_before(1)+1_c_int64_t .or. any(qp_counts(2:6)/=qp_before(2:6))) stop 48

  ! A lightlike scaleless bubble has UV=+1 and IR=-1 separately.
  bp = 0
  bp(0,2) = 2
  bp(3,2) = 2
  bs = 0
  bm = cmplx(0,0,kind=KI_TIR)
  do pole_mode=TIRUST_POLES_BOTH,TIRUST_POLES_NONE
    call tirust_tensor_evaluate(2,0,bp,bs,bm,4.0_KI_TIR,r,status,pole_mode=pole_mode)
    call require_success('separate scaleless bubble poles')
    if (any(abs(r(1,3:4))>1e-12_KI_TIR)) stop 11
    if (pole_mode == TIRUST_POLES_BOTH .or. pole_mode == TIRUST_POLES_UV) then
      if (abs(r(1,1)-1)>1e-12_KI_TIR) stop 12
    else
      if (abs(r(1,1))>1e-12_KI_TIR) stop 13
    endif
    if (pole_mode == TIRUST_POLES_BOTH .or. pole_mode == TIRUST_POLES_IR) then
      if (abs(r(1,2)+1)>1e-12_KI_TIR) stop 14
    else
      if (abs(r(1,2))>1e-12_KI_TIR) stop 15
    endif
  enddo
  call tirust_tensor_evaluate(1,0,p,s,m,4.0_KI_TIR,r,status,compute_finite=.false.)
  if (tirust_supports(1,0,.false.)) then
    call require_success('poles-only tadpole')
    if (abs(r(1,1)-4)>1e-12_KI_TIR .or. any(abs(r(1,2:4))>1e-12_KI_TIR)) stop 16
    print *, 'TIRust poles-only evaluation passed'
  else
    if (status /= TIRUST_UNSUPPORTED .or. any(abs(r)>0.0_KI_TIR)) stop 24
    print *, 'TIRust poles-only evaluation is unavailable in this build'
  endif
  call tirust_tensor_evaluate(1,0,p,s,m,4.0_KI_TIR,r,status)
  call require_success('restore finite terms')
  if (any(abs(r-reference)>1e-12_KI_TIR)) stop 17
  call tirust_tensor_evaluate(1,0,p,s,m,4.0_KI_TIR,r,status,pole_mode=99)
  if (status == TIRUST_SUCCESS .or. any(abs(r)>0.0_KI_TIR)) stop 18
  call tirust_error_message(message)
  if (len_trim(message) == 0) stop 19

  ! Raised propagator powers: unit powers repeat the original call; the
  ! doubled tadpole is dA0/dm^2 = 1/eps_UV - ln(m^2/mu^2), here m^2 = mu^2;
  ! the pole-only evaluation refuses a raised power.
  if (.not.tirust_supports_powers(1,0,[2],.true.) .or. tirust_supports_powers(1,0,[2],.false.)) stop 49
  call tirust_tensor_evaluate_powers(1,0,[1],p,s,m,4.0_KI_TIR,r,status)
  call require_success('unit powers')
  if (any(abs(r-reference)>0.0_KI_TIR)) stop 50
  call tirust_tensor_evaluate_powers(1,0,[2],p,s,m,4.0_KI_TIR,r,status)
  call require_success('doubled tadpole')
  if (abs(r(1,1)-1)>1e-12_KI_TIR .or. any(abs(r(1,2:4))>1e-12_KI_TIR)) stop 51
  call tirust_tensor_evaluate_powers(1,0,[2],qp,qs,qm,mass_qp,qr,status)
  call require_success('binary128 doubled tadpole')
  if (abs(qr(1,1)-1)>1e-31_KI_QTIR .or. any(abs(qr(1,2:4))>1e-31_KI_QTIR)) stop 52
  call tirust_tensor_evaluate_powers(1,0,[2],p,s,m,4.0_KI_TIR,r,status,compute_finite=.false.)
  if (status /= TIRUST_UNSUPPORTED .or. any(abs(r)>0.0_KI_TIR)) stop 53
  ! Low words: the doubled tadpole (a binary64 result, here from the DP
  ! cache) has the route of the binary64 pass and zero low words; a
  ! low-word array of another shape is refused.
  call tirust_tensor_evaluate_powers_dd(1,0,[2],p,s,m,4.0_KI_TIR,r,rlo,route,status)
  call require_success('doubled tadpole with low words')
  if (abs(r(1,1)-1)>1e-12_KI_TIR .or. any(abs(r(1,2:4))>1e-12_KI_TIR)) stop 54
  if (route /= TIRUST_ROUTE_BINARY64 .or. any(abs(rlo)>0.0_KI_TIR)) stop 55
  call tirust_tensor_evaluate_powers_dd(1,0,[2],p,s,m,4.0_KI_TIR,r,rlo(:,1:3),route,status)
  if (status /= TIRUST_ERROR .or. route /= TIRUST_ROUTE_NONE) stop 56
  ! Inputs as hi + lo words: zero low words repeat the call above; input_bits
  ! outside 54 to 106 is refused.
  plo = 0
  slo = 0
  call tirust_tensor_evaluate_powers_ext(1,0,[2],p,plo,s,slo,64,m,4.0_KI_TIR,r,rlo,route,status)
  call require_success('doubled tadpole with zero input low words')
  if (abs(r(1,1)-1)>1e-12_KI_TIR .or. any(abs(r(1,2:4))>1e-12_KI_TIR)) stop 57
  if (route /= TIRUST_ROUTE_BINARY64 .or. any(abs(rlo)>0.0_KI_TIR)) stop 58
  call tirust_tensor_evaluate_powers_ext(1,0,[2],p,plo,s,slo,53,m,4.0_KI_TIR,r,rlo,route,status)
  if (status /= TIRUST_ERROR .or. route /= TIRUST_ROUTE_NONE) stop 59
  print *, 'TIRust raised propagator powers passed'
  call check_seven()
  print *, 'TIRust seven propagators and rank seven passed'
  if (tirust_context_generation() /= first_generation) stop 30
  call tirust_finalize(status)
  call require_success('finalize')
  if (tirust_context_generation() /= -1) stop 31
  call tirust_finalize(status)
  call require_success('repeated finalize')
  if (tirust_context_generation() /= -1) stop 32
  if (.not.tirust_supports(1,0,.true.)) stop 22
  if (tirust_context_generation() /= -1) stop 33
  call tirust_tensor_evaluate(1,0,p,s,m,4.0_KI_TIR,r,status)
  call require_success('recreate context')
  if (tirust_context_generation() <= first_generation) stop 34
  if (any(abs(r-reference)>1e-12_KI_TIR)) stop 20
  call tirust_finalize(status)
  call require_success('final teardown')
  if (tirust_context_generation() /= -1) stop 35
  call check_rounding()
  print *, 'TIRust tensor-route statistics passed'
  print *, 'TIRust ABI1: DP, binary128 input, UV/IR poles and cache checks passed'
contains
  subroutine require_success(label)
    character(len=*), intent(in) :: label
    if (status == TIRUST_SUCCESS) return
    call tirust_error_message(message)
    print *, trim(label), ': ', trim(message), ' (status=',status,')'
    stop 1
  end subroutine

  subroutine check_seven()
    ! Seven propagators (MadLoop's heptagons) and rank seven (raised powers)
    ! reach TIRust through every DP entry, binary128 included, and the
    ! domain still ends there: n = 8 and rank 8 are unsupported.
    real(KI_TIR) :: hp(0:3,7),hs(7,7),lo7(0:3,5),slo(5,5)
    complex(KI_TIR) :: hm(7),h5(126,4),h5p(126,4),h0(1,4),t7(330,4),t7p(330,4),t7lo(330,4),t0(1,4)
    real(KI_QTIR) :: qhp(0:3,7),qhs(7,7)
    complex(KI_QTIR) :: qhm(7),qh0(1,4)
    integer :: i,j,route7
    integer, parameter :: raised(5) = [1,1,1,1,3]
    hp = reshape([real(KI_TIR) :: 0,0,0,0, 1.3,0.2,-0.4,0.5, 2.1,-0.7,0.3,1.1, 0.4,1.2,0.9,-0.6, &
                  -1.5,0.8,-0.2,0.7, 0.9,-1.1,1.4,0.3, -0.6,-0.5,-1.3,-0.9],[4,7])
    hm = [(cmplx(0.8_KI_TIR+0.35_KI_TIR*i,0,kind=KI_TIR), i=1,7)]
    qhp = real(hp,KI_QTIR)
    qhm = cmplx(hm,kind=KI_QTIR)
    do j = 1,7
      do i = 1,7
        hs(i,j) = minkowski(hp(:,i)-hp(:,j))
        qhs(i,j) = qminkowski(qhp(:,i)-qhp(:,j))
      enddo
    enddo
    if (.not.tirust_supports(7,5,.true.) .or. .not.tirust_supports_powers(5,7,raised,.true.)) stop 60
    call tirust_tensor_evaluate(7,5,hp,hs,hm,4.0_KI_TIR,h5,status)
    call require_success('heptagon at rank 5')
    if (.not.all(ieee_is_finite(real(h5))) .or. .not.all(ieee_is_finite(aimag(h5))) .or. abs(h5(1,4)) == 0) stop 61
    call tirust_tensor_evaluate_powers(7,5,[1,1,1,1,1,1,1],hp,hs,hm,4.0_KI_TIR,h5p,status)
    call require_success('heptagon at unit powers')
    if (any(h5p /= h5)) stop 62
    call tirust_tensor_evaluate(7,0,hp,hs,hm,4.0_KI_TIR,h0,status)
    call require_success('scalar heptagon')
    if (abs(h0(1,4)-h5(1,4)) > 1e-10_KI_TIR*abs(h0(1,4))) stop 63
    call tirust_tensor_evaluate(7,0,qhp,qhs,qhm,4.0_KI_QTIR,qh0,status)
    call require_success('binary128 scalar heptagon')
    if (abs(cmplx(qh0(1,4),kind=KI_TIR)-h0(1,4)) > 1e-10_KI_TIR*abs(h0(1,4))) stop 64
    ! A pentagon with a tripled line at rank seven: the low-word and
    ! extended-input entries repeat the plain one.
    call tirust_tensor_evaluate_powers(5,7,raised,hp(:,1:5),hs(1:5,1:5),hm(1:5),4.0_KI_TIR,t7,status)
    call require_success('tripled pentagon at rank 7')
    if (.not.all(ieee_is_finite(real(t7))) .or. .not.all(ieee_is_finite(aimag(t7))) .or. abs(t7(1,4)) == 0) stop 65
    call tirust_tensor_evaluate_powers(5,0,raised,hp(:,1:5),hs(1:5,1:5),hm(1:5),4.0_KI_TIR,t0,status)
    call require_success('tripled scalar pentagon')
    if (abs(t0(1,4)-t7(1,4)) > 1e-10_KI_TIR*abs(t0(1,4))) stop 66
    call tirust_tensor_evaluate_powers_dd(5,7,raised,hp(:,1:5),hs(1:5,1:5),hm(1:5),4.0_KI_TIR,t7p,t7lo,route7,status)
    call require_success('tripled pentagon at rank 7 with low words')
    if (any(t7p /= t7) .or. route7 == TIRUST_ROUTE_NONE) stop 67
    lo7 = 0
    slo = 0
    call tirust_tensor_evaluate_powers_ext(5,7,raised,hp(:,1:5),lo7,hs(1:5,1:5),slo,64,hm(1:5),4.0_KI_TIR, &
                                           t7p,t7lo,route7,status)
    call require_success('tripled pentagon at rank 7 with zero input low words')
    if (maxval(abs(t7p-t7)) > 1e-12_KI_TIR*maxval(abs(t7)) .or. route7 == TIRUST_ROUTE_NONE) stop 68
    call tirust_tensor_evaluate(8,0,hp,hs,hm,4.0_KI_TIR,h0,status)
    if (status /= TIRUST_UNSUPPORTED .or. any(abs(h0)>0.0_KI_TIR)) stop 69
    call tirust_tensor_evaluate_powers(5,8,raised,hp(:,1:5),hs(1:5,1:5),hm(1:5),4.0_KI_TIR,t7,status)
    if (status /= TIRUST_UNSUPPORTED .or. any(abs(t7)>0.0_KI_TIR)) stop 70
  end subroutine

  pure real(KI_TIR) function minkowski(d) result(square)
    real(KI_TIR), intent(in) :: d(0:3)
    square = d(0)**2-d(1)**2-d(2)**2-d(3)**2
  end function

  pure real(KI_QTIR) function qminkowski(d) result(square)
    real(KI_QTIR), intent(in) :: d(0:3)
    square = d(0)**2-d(1)**2-d(2)**2-d(3)**2
  end function

  subroutine check_rounding()
    real(KI_QTIR), volatile :: x,y,total
    type(ieee_round_type) :: original
    call ieee_get_rounding_mode(original)
    x = 1.0_KI_QTIR
    y = 2.0_KI_QTIR**(-114)
    call ieee_set_rounding_mode(ieee_up)
    total = x+y
    call ieee_set_rounding_mode(original)
    if (total /= nearest(1.0_KI_QTIR,1.0_KI_QTIR)) stop 21
  end subroutine
end program smoke

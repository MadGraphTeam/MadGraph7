! Driver for test_first.py: unit and statistical checks of the real
! Template/NLO/SubProcesses/deltar_first.f90, compiled together with it.
! Usage: first_test CASE [ARGS]. Prints "name value error" lines; error is
! the standard error of a Monte Carlo mean and 0 for deterministic values.
! All references and tolerances live in test_first.py.
module first_test_tools
  use iso_fortran_env, only: dp => real64, i8 => int64, output_unit
  implicit none
  integer(i8), parameter :: m1 = 4294967087_i8, m2 = 4294944443_i8
  integer(i8) :: s1(3) = 12345, s2(3) = 12345
contains
  subroutine seed(n)
    integer, intent(in) :: n
    s1 = [12345_i8 + n, 12345_i8, 12345_i8]
    s2 = [12345_i8, 12345_i8, 12345_i8 + 3*n]
  end subroutine

  ! MRG32k3a (L'Ecuyer 1999) on the open interval (0,1): portable and
  ! exact in 64-bit integers, independent of the compiler's generator.
  function uniform() result(x)
    real(dp) :: x
    integer(i8) :: p1, p2
    p1 = modulo(1403580_i8*s1(2) - 810728_i8*s1(1), m1)
    s1 = [s1(2), s1(3), p1]
    p2 = modulo(527612_i8*s2(3) - 1370589_i8*s2(1), m2)
    s2 = [s2(2), s2(3), p2]
    x = (p1 - p2 + merge(0_i8, m1, p1 > p2))*2.328306549295728e-10_dp
  end function

  function arg(i) result(x)
    integer, intent(in) :: i
    real(dp) :: x
    character(64) :: text
    call get_command_argument(i, text)
    read (text, *) x
  end function

  subroutine show(name, value, error)
    character(*), intent(in) :: name
    real(dp), intent(in) :: value
    real(dp), intent(in), optional :: error
    real(dp) :: e
    e = 0
    if (present(error)) e = error
    write (output_unit, '(a,2(1x,es25.16e3))') name, value, e
  end subroutine

  subroutine show_indexed(name, i, value)
    character(*), intent(in) :: name
    integer, intent(in) :: i
    real(dp), intent(in) :: value
    character(32) :: label
    write (label, '(a,"_",i0)') name, i
    call show(trim(label), value)
  end subroutine

  ! Means and standard errors of per-sample observables (acc: sums, squares).
  subroutine summary(names, acc, n)
    character(*), intent(in) :: names(:)
    real(dp), intent(in) :: acc(:,:)
    integer, intent(in) :: n
    integer :: i
    real(dp) :: mean
    do i = 1, size(names)
       mean = acc(i,1)/n
       call show(trim(names(i)), mean, sqrt(max(0._dp, acc(i,2)/n - mean**2)/(n - 1)))
    end do
  end subroutine

  ! Brute force: every site emits at most one of its marks (or nothing);
  ! the hardest emission wins, equal scales go to the smaller site index.
  subroutine enumerate(q, k, prob, empty)
    real(dp), intent(in) :: q(:,:), k(:,:)
    real(dp), intent(out) :: prob(:,:), empty
    integer :: c(size(k,2)), code, rest, p, best, m
    real(dp) :: weight
    m = size(k,1)
    prob = 0
    empty = 0
    do code = 0, (m + 1)**size(k,2) - 1
       rest = code
       weight = 1
       best = 0
       do p = 1, size(k,2)
          c(p) = mod(rest, m + 1)
          rest = rest/(m + 1)
          if (c(p) == 0) then
             weight = weight*(1 - sum(k(:,p)))
          else
             weight = weight*k(c(p),p)
             if (best == 0) then
                best = p
             else if (q(c(p),p) > q(c(best),best)) then
                best = p
             end if
          end if
       end do
       if (best == 0) then
          empty = empty + weight
       else
          prob(c(best),best) = prob(c(best),best) + weight
       end if
    end do
  end subroutine
end module

program first_test
  use deltar_first
  use first_test_tools
  use, intrinsic :: ieee_arithmetic, only: ieee_value, ieee_positive_inf
  implicit none
  character(32) :: which
  call get_command_argument(1, which)
  select case (which)
  case ('proposal'); call proposal_law()
  case ('compete'); call order_competition()
  case ('lists'); call marked_lists()
  case ('eq49'); call first_order()
  case ('limits'); call limits()
  case ('native'); call native_case()
  case ('debit'); call debit_case()
  case ('profile'); call profile_case()
  case ('restore'); call restore_case()
  case ('controls'); call controls()
  case ('cuts'); call generation_cuts()
  case ('stop_folds', 'stop_negative', 'stop_infinite', 'stop_rate', 'stop_chart', 'stop_lists'); call guards()
  case default; error stop 'first_test: unknown case'
  end select
contains
  ! ARGS: c L lists seed [beam_log xi_min angle_min]. Campbell sums over one
  ! Poisson list per sample; logx, logy are -log of the chart variables
  ! x = xi_min + (1-xi_min) u^2 and y = angle_min + (1-angle_min) v^2.
  subroutine proposal_law()
    integer, parameter :: nobs = 9
    type(proposal) :: g
    real(dp) :: z(3,64), acc(nobs,2), x(nobs), l
    integer :: it, n, p, nl
    g = proposal(length=arg(3), coefficient=arg(2))
    if (command_argument_count() >= 8) then
       g%beam_log = arg(6)
       g%xi_min = arg(7)
       g%angle_min = arg(8)
       if (command_argument_count() >= 9) g%beam_band = arg(9)
       if (command_argument_count() >= 10) g%mass_angle = arg(10)
    end if
    nl = nint(arg(4))
    call seed(nint(arg(5)))
    acc = 0
    do it = 1, nl
       call g%draw(uniform, z, n)
       x = 0
       x(1) = n
       if (n == 0) x(2) = 1
       do p = 1, n
          if (any(z(1:2,p) <= 0) .or. any(z(1:2,p) > 1) .or. z(3,p) < 0 .or. z(3,p) >= 1) &
               error stop 'first_test: point outside the cube'
          x(3) = x(3) + 1/g%density(z(:,p))
          x(4) = x(4) + z(1,p)
          x(5) = x(5) + z(2,p)
          if (z(3,p) < 0.3_dp) x(6) = x(6) + 1
          l = -log(z(1,p)**2*z(2,p))
          if (l < g%length/2) x(7) = x(7) + 1
          x(8) = x(8) - log(g%xi_min + (1 - g%xi_min)*z(1,p)**2)
          x(9) = x(9) - log(g%angle_min + (1 - g%angle_min)*z(2,p)**2)
       end do
       acc(:,1) = acc(:,1) + x
       acc(:,2) = acc(:,2) + x**2
    end do
    call summary([character(16) :: 'n', 'empty', 'inverse_density', 'u', 'v', &
         'phi_below_0.3', 'inner_triangle', 'logx', 'logy'], acc, nl)
    call show('n_var', acc(1,2)/nl - (acc(1,1)/nl)**2)
    call show('density_phi', g%density([0.5_dp, 0.5_dp, 0.9_dp]) - g%density([0.5_dp, 0.5_dp, 0.1_dp]))
    call show('density_inside', g%density([0.5_dp, 0.5_dp, 0.1_dp])*0.25_dp/g%coefficient)
    call show('density_outside', g%density([0.5_dp*exp(-g%length/4), exp(-g%length/2), 0.5_dp]))
  end subroutine

  ! Exact order competition: hand examples and brute-force enumeration.
  subroutine order_competition()
    real(dp) :: q(2,2), k(2,2), s(2,2), e, qt(1,3), kt(1,3), st(1,3), dev
    real(dp) :: q0s(2,0), k0s(2,0), s0s(2,0)
    real(dp), allocatable :: qr(:,:), kr(:,:), sr(:,:), exact(:,:)
    real(dp) :: total, ee
    integer :: trial, m, n, p, i
    logical :: outside
    ! Same-site alternatives: site 1 has a hard and a soft mark.
    q = reshape([0.9_dp, 0.1_dp, 0.5_dp, 0._dp], [2,2])
    k = reshape([0.3_dp, 0.4_dp, 0.5_dp, 0._dp], [2,2])
    call compete(q, k, s, e)
    call show('same_site_hard', s(1,1)*k(1,1))
    call show('same_site_soft', s(2,1)*k(2,1))
    call show('same_site_other', s(1,2)*k(1,2))
    call show('same_site_empty', e)
    ! Three sites with equal scales.
    qt = 0.5_dp
    kt = 0.5_dp
    call compete(qt, kt, st, e)
    do i = 1, 3
       call show_indexed('tie', i, st(1,i)*kt(1,i))
    end do
    call show('tie_empty', e)
    call compete(q0s, k0s, s0s, e)
    call show('no_sites_empty', e)
    ! Random lists: quantized scales force ties within and across sites,
    ! zero rates and saturated sites (sum k = 1) occur often.
    call seed(3)
    dev = 0
    outside = .false.
    do trial = 1, 600
       m = 1 + int(3*uniform())
       n = 1 + int(5*uniform())
       allocate (qr(m,n), kr(m,n), sr(m,n), exact(m,n))
       do p = 1, n
          do i = 1, m
             qr(i,p) = uniform()
             if (mod(trial, 2) == 0) qr(i,p) = 0.25_dp*(1 + int(3*uniform()))
             kr(i,p) = uniform()
             if (uniform() < 0.25_dp) kr(i,p) = 0
          end do
          total = uniform()
          if (uniform() < 0.25_dp) total = 1
          if (sum(kr(:,p)) > 0) kr(:,p) = kr(:,p)*(total/sum(kr(:,p)))
       end do
       call compete(qr, kr, sr, e)
       call enumerate(qr, kr, exact, ee)
       dev = max(dev, maxval(abs(sr*kr - exact)), abs(e - ee))
       outside = outside .or. any(sr < 0 .or. sr > 1)
       deallocate (qr, kr, sr, exact)
    end do
    call show('enumeration_dev', dev)
    call show('survival_outside', merge(1._dp, 0._dp, outside))
  end subroutine

  ! ARGS: c L k1 kappa2 q0 tau1 tau2 born base pairs seed x1 x2 x3.
  ! Two independent lists per sample at a common Born. Marks per site:
  ! q1 = u^2 v with k1, q2 = v with kappa2*phi; k = 0 for q <= q0;
  ! target = tau*k, i.e. R_s - B K = B K (tau - 1).
  subroutine marked_lists()
    integer, parameter :: nobs = 16, cap = 64
    type(proposal) :: g
    real(dp) :: k1, kappa2, q0, tau(2), born, base, x(3)
    real(dp), dimension(2,2*cap) :: q, k, t, w, h, s
    real(dp) :: z(3,2*cap), w0, empty(2), debit(2), e0(2), obs(nobs), acc(nobs,2)
    integer :: it, nl, n1, n2, n, last(0:2), l, p, i, j
    g = proposal(length=arg(3), coefficient=arg(2))
    k1 = arg(4)
    kappa2 = arg(5)
    q0 = arg(6)
    tau = [arg(7), arg(8)]
    born = arg(9)
    base = arg(10)
    nl = nint(arg(11))
    call seed(nint(arg(12)))
    x = [arg(13), arg(14), arg(15)]
    acc = 0
    do it = 1, nl
       call g%draw(uniform, z(:,1:cap), n1)
       call g%draw(uniform, z(:,n1+1:n1+cap), n2)
       n = n1 + n2
       last = [0, n1, n]
       do p = 1, n
          q(:,p) = [z(1,p)**2*z(2,p), z(2,p)]
          k(:,p) = [k1, kappa2*z(3,p)]
          where (q(:,p) <= q0) k(:,p) = 0
          t(:,p) = tau*k(:,p)
       end do
       call combine_first(born, base, last, q(:,:n), k(:,:n), t(:,:n), w(:,:n), w0, h(:,:n), empty, debit)
       do l = 1, 2
          call compete(q(:,last(l-1)+1:last(l)), k(:,last(l-1)+1:last(l)), s(:,last(l-1)+1:last(l)), e0(l))
       end do
       if (any(e0 /= empty)) error stop 'first_test: compete and combine_first disagree'
       obs(1) = sum(e0)/2
       do i = 1, 2
          do j = 1, 3
             obs(1+3*(i-1)+j) = 0.5_dp*sum(s(i,:n)*k(i,:n), mask=q(i,:n) > x(j))
             obs(7+3*(i-1)+j) = sum(w(i,:n), mask=q(i,:n) > x(j))
          end do
       end do
       obs(14) = w0
       ! Same-list debit: the S weight of list L pays its OWN hard integral.
       obs(15) = 0.5_dp*sum(e0*(base - debit))
       obs(16) = sum(debit)/2
       acc(:,1) = acc(:,1) + obs
       acc(:,2) = acc(:,2) + obs**2
    end do
    call summary([character(16) :: 'E0', 'P1_1', 'P1_2', 'P1_3', 'P2_1', 'P2_2', 'P2_3', &
         'W1_1', 'W1_2', 'W1_3', 'W2_1', 'W2_2', 'W2_3', 'w0', 'w0_same', 'debit'], acc, nl)
  end subroutine

  ! split_real -> combine_first at fixed lists, real and MC scaled by a.
  ! Row 1 has M > R (negative H*), row 2 a negative G-replaced M, row 3
  ! is unresolved, a failed real (R = 0 < M) or ordinary.
  subroutine first_order()
    integer, parameter :: m = 3, n = 5
    real(dp), parameter :: q0 = 1, hard = 20, ratio = 1.5_dp, g = 2.5_dp, born = 0.8_dp
    real(dp), dimension(m,n) :: q, rh, mh, prob, target, remnant, w, h, s, other
    real(dp) :: a, base, w0, empty(2), debit(2), e0, running(m)
    integer :: last(0:2), ia, l, p, i, j
    logical :: dead(m,n)
    last = [0, 2, 5]
    q = reshape([3._dp, 12._dp, 0.5_dp, 40._dp, 7._dp, 25._dp, 2._dp, 60._dp, 9._dp, &
         15._dp, 1.5_dp, 4._dp, 8._dp, 30._dp, 18._dp], [m,n])
    rh = reshape([1._dp, 0.6_dp, 0.8_dp, 0.7_dp, 1.2_dp, 0._dp, 1.5_dp, 0.4_dp, 0.9_dp, &
         0.9_dp, 1.1_dp, 0._dp, 1.2_dp, 0.8_dp, 0.5_dp], [m,n])
    mh(1,:) = 1.4_dp*rh(1,:)
    mh(2,:) = -0.5_dp
    mh(3,:) = [2._dp, 0.9_dp, 0.45_dp, 0.6_dp, 0.3_dp]
    running = 1
    dead = rh <= 0 .or. q <= q0
    do ia = 1, 4
       a = 10._dp**(-ia)
       base = born + 0.1_dp*a
       do p = 1, n
          call split_real(born, a*rh(:,p), a*mh(:,p), q(:,p), q0, hard, ratio, running, g, &
               prob(:,p), target(:,p), remnant(:,p))
       end do
       call combine_first(born, base, last, q, prob, target, w, w0, h, empty, debit)
       do l = 1, 2
          i = last(l-1) + 1
          j = last(l)
          call compete(q(:,i:j), prob(:,i:j), s(:,i:j), e0)
          other(:,i:j) = base - debit(3-l)
       end do
       call show_indexed('a', ia, a)
       ! two_lists.md closed form: w = E/2 [B target + k (A_other - B)].
       call show_indexed('formula', ia, maxval(abs(w - 0.5_dp*s*(born*target + prob*(other - born)))) &
            /maxval(abs(w)))
       call show_indexed('resid', ia, maxval(abs(w - 0.5_dp*born*target))/a**2)
       call show_indexed('hdev', ia, maxval(abs(0.5_dp*h - 0.5_dp*born*target))/a)
       call show_indexed('h_row1', ia, maxval(h(1,:), mask=.not.dead(1,:))/a)
       call show_indexed('w_row1', ia, minval(w(1,:), mask=.not.dead(1,:))/a)
       call show_indexed('neg_h', ia, real(count(h < 0), dp))
       call show_indexed('neg_w', ia, real(count(w < 0), dp))
       call show_indexed('dead', ia, sum(abs(w), mask=dead) + sum(abs(h), mask=dead))
       call show_indexed('sum_rule', ia, abs(w0 + sum(w) - base))
    end do
    ! r = 1: the hazard is the screened real itself, H* vanishes identically.
    do p = 1, n
       call split_real(born, 0.1_dp*rh(:,p), 0.1_dp*mh(:,p), q(:,p), q0, hard, 1._dp, running, g, &
            prob(:,p), target(:,p), remnant(:,p))
    end do
    call combine_first(born, born, last, q, prob, target, w, w0, h, empty, debit)
    call show('h_ratio_one', maxval(abs(h)))
  end subroutine

  subroutine generation_cuts()
    use deltar_label, only: label_average
    real(dp) :: q(3,2), r(3), m(3), l(3), k(3,2), y(3,2), f(3), c(3), shortfall
    real(dp) :: base, w(3,2), w0, fin(3), wprev, prev0
    integer :: i
    ! One site has a failed real, a radiating mark and an F-only mark.
    ! Even a large positive MC term at the failed mark must neither enter
    ! the screen nor require a valid evolution factor. The second site
    ! fails on every mark. Use the same three inputs for an X row test.
    q(:,1) = [50, 2, 4]
    q(:,2) = [90, 3, 1]
    r = [0._dp, 1._dp, 0.25_dp]
    m = [100._dp, 2._dp, 0._dp]
    l = [0._dp, 1.2_dp, 1._dp]
    do i=2,1,-1
       call split_real(2._dp, merge(r,0._dp,i==1), m, q(:,i), 1._dp, 100._dp, 1.5_dp, l, 1._dp, &
            k(:,i), y(:,i), f, 2, .false., 1, 2._dp, .true., shortfall, projected=c)
       if (i==2) call show('failed_site',sum(abs(k(:,i))+abs(y(:,i))+abs(f)+abs(c))+abs(shortfall))
    end do
    call show('failed_mark',abs(k(1,1))+abs(y(1,1))+abs(f(1))+abs(c(1))+abs(shortfall))
    call show('active_hazard',k(2,1))
    call show('active_target',y(2,1))
    call show('active_projection',c(2))
    ! A projected term on a failed real can still enter the NLO anchor.
    ! Vary only this term and follow its response through both lists.
    do i=0,1
       base = 2._dp-0.25_dp*i
       call label_average(2._dp,base,q,k,y,[0._dp,0._dp],q(:,1),f,c,w,w0,fin)
       call show_indexed('rejected',i,abs(fin(1))+abs(w(1,1))+sum(abs(w(:,2))))
       call show_indexed('complement',i,fin(3))
       if (i==0) then
          wprev = w(2,1)
          prev0 = w0
       else
          call show('projected_w',w(2,1)-wprev)
          call show('projected_empty',w0-prev0)
       endif
    end do
    ! Conversely, a failed Born with a passing real retains its full
    ! remnant, including the mark at the resolution threshold.
    call split_real(0._dp,r,m,q(:,2),1._dp,100._dp,1.5_dp,l,1._dp,k(:,2),y(:,2),f, &
         2,.false.,1,2._dp,.true.,shortfall,projected=c)
    call show('real_only',sum(abs(k(:,2))+abs(y(:,2))+abs(f-r)+abs(c))+abs(shortfall))
  end subroutine

  subroutine controls()
    real(dp) :: q(2), r(2), m(2), l(2), pr(2), y(2), f(2), x, rho(2), capdiff
    real(dp) :: t(1,3), k(1,3), w(1,3), h(1,3), empty(2), debit(2), w0, neg, c
    real(dp) :: p(0:3,4), b(0:3,4), a, z, qpy, restored(2)
    integer :: cap
    type(proposal) :: g
    q=[2,4]
    r=[1,2]
    m=[1.2_dp,2.2_dp]
    l=1
    rho=[0.5_dp,0.8_dp]
    call split_real(5._dp,r,m,q,1._dp,100._dp,1.5_dp,l,1._dp,pr,y,f,1,.false.,1,2._dp,.false.,capdiff)
    call show('kept',maxval(abs(f+5*y-r)))
    call show('regulator',maxval(abs(5*pr-m*rho)))
    call show('kept_hard',maxval(abs(5*(y-pr)-rho*(r-m))))
    call split_real(5._dp,r,m,q,1._dp,100._dp,1.5_dp,l,1._dp,pr,y,f,1,.false.,1,2._dp,.true.)
    call show('projected',maxval(abs(f+5*y-r*rho)))
    ! The excluded history cannot set the cap for the other one.
    ! Its transport factor may be undefined at the flavour threshold.
    call split_real(5._dp,r,m,q,1._dp,100._dp,1.5_dp,[1._dp,0._dp],.2_dp,pr,y,f,2,.false., &
         1,2._dp,.true.,capdiff,[.false.,.true.],restored)
    call show('masked_hazard',abs(pr(1)-m(1)*rho(1))+abs(pr(2))+abs(y(2))+abs(capdiff))
    call show('masked_restore',maxval(abs(f+y+restored-r))+maxval(abs(restored-(1-rho)*r)))
    call split_real(5._dp,r,m,q,1._dp,100._dp,1.5_dp,l,.2_dp,pr,y,f,2,.false., &
         1,2._dp,.false.,capdiff,[.true.,.true.],restored)
    call show('blocked',sum(abs(pr)+abs(y)+abs(f-r)+abs(restored))+abs(capdiff))
    call split_real(5._dp,r,m,q,1._dp,100._dp,1.5_dp,l,.2_dp,pr,y,f,2,.false., &
         1,2._dp,.true.,capdiff,projected=restored)
    call show('restore_before_cap',abs(sum(pr)-1)+abs(capdiff-(sum(rho*m)-1)) &
         +maxval(abs(f+y+restored-r))+maxval(abs(restored-(1-rho)*r)))
    call split_real(0._dp,r,m,q,1._dp,100._dp,1.5_dp,l,.2_dp,pr,y,f,2,.false., &
         1,2._dp,.true.,capdiff,projected=restored)
    call show('restore_no_born',sum(abs(pr)+abs(y)+abs(f-r)+abs(restored))+abs(capdiff))
    call split_real(5._dp,r,m,q,5._dp,100._dp,1.5_dp,l,.2_dp,pr,y,f,2,.false., &
         1,2._dp,.true.,capdiff,projected=restored)
    call show('restore_subcut',sum(abs(pr)+abs(y)+abs(f)+abs(restored))+abs(capdiff))
    t(1,:) = [2,4,8]
    do cap=0,2
       call split_real(1._dp,r,m,q,1._dp,100._dp,1.5_dp,l,1._dp,pr,y,f,1,.false.,cap,0._dp,.false.,capdiff)
       c=merge(sum(m),real(cap,dp),cap==0)
       call show_indexed('cap',cap,abs(sum(pr)-c)+abs(sum(m)-c-capdiff))
       call show_indexed('screen_identity',cap,maxval(abs(f+y-r)))
       k(1,:)=[.4_dp,c,.5_dp]
       x=survival_above(3._dp,t(:,:2),k(:,:2),cap)
       call show_indexed('survival',cap,abs(x-(1-c)))
       call combine_first(1._dp,1._dp,[0,2,3],t,k,k,w,w0,h,empty,debit,screen=cap,signed_loss=neg)
       call show_indexed('unit',cap,abs(sum(w)+w0-1)+abs(empty(1)-.6_dp*(1-c)))
       call show_indexed('signed_loss',cap,abs(neg-.2_dp*(c-1)))
    end do
    p(:,1)=[100,0,0,100]
    p(:,2)=[100,0,0,-100]
    p(:,3)=[10,6,0,8]
    p(:,4)=[30,0,-24,0]
    ! ISR: z=0.9, virtuality 400 or 3600. FSR: sister mass 18,
    ! parent virtuality above its mass shell = 600. Compare an
    ! independent expression using the rest-frame energy fractions.
    call show('isr',abs(resolution(p,3,1,1)-sqrt(40._dp))+abs(resolution(p,3,2,1)-sqrt(360._dp)))
    ! Forward configurations where E - |pz| rounds to zero. Include
    ! a longitudinal boost and cover both beam directions.
    b=p
    b(:,1)=[5000._dp,0._dp,0._dp,5000._dp]
    b(:,2)=[50._dp,0._dp,0._dp,-50._dp]
    b(:,3)=[4000._dp,1.e-5_dp,0._dp,4000._dp]
    call show('forward',abs(resolution(b,3,1,1)/1.e-5_dp-1))
    call show('far_beam',abs(resolution(b,3,2,1)/800._dp-1))
    b(:,3)=[40._dp,1.e-7_dp,0._dp,-40._dp]
    call show('backward',abs(resolution(b,3,2,1)/1.e-7_dp-1))
    b(:,3)=0
    call show('null_isr',resolution(b,3,1,1))
    b(:,3)=[10._dp,0._dp,0._dp,-10._dp]
    call show('aligned',resolution(b,3,2,1))
    call show('opposite',abs(resolution(b,3,1,1)-200._dp))
    ! Mode 2 changes only the F handoff, never the ordering or W scale.
    call show('f_beam',abs(continuation_pt(p,3,2,2,.true.,resolution(p,3,2,2))-6._dp))
    call show('w_evol',abs(continuation_pt(p,3,2,2,.false.,resolution(p,3,2,2))-sqrt(360._dp)))
    call show('f_evol',abs(continuation_pt(p,3,2,1,.true.,resolution(p,3,2,1))-sqrt(360._dp)))
    call show('f_lower',abs(continuation_pt(p,3,2,2,.true.,4._dp)-4._dp))
    call show('f_final',abs(continuation_pt(p,3,4,2,.true.,resolution(p,3,4,2))-resolution(p,3,4,1)))
    z=(.75_dp-324._dp/924)/(1-324._dp/924)
    qpy=sqrt(z*(1-z)*600)
    call show('massive',abs(resolution(p,3,4,1)-qpy))
    call show('ptorig',abs(shower_ptorig(p,3,4)-qpy*600/924)+abs(shower_ptorig(p,3,1)-sqrt(40._dp)))
    b=p
    a=0.65_dp
    b(0,:)=cosh(a)*p(0,:)+sinh(a)*p(3,:)
    b(3,:)=sinh(a)*p(0,:)+cosh(a)*p(3,:)
    call show('boost',abs(resolution(b,3,4,1)-qpy)+abs(resolution(b,3,1,1)-sqrt(40._dp)))
    p(:,4)=[30,0,-30,0]
    call show('massless',abs(resolution(p,3,4,1)-sqrt(.75_dp*.25_dp*600)))
    call show('ptorig_light',abs(shower_ptorig(p,3,4)-resolution(p,3,4,1)))
    g=proposal(length=log(100._dp),coefficient=1._dp,beam_log=tiny(1._dp), &
       xi_min=1.e-6_dp,angle_min=5.e-7_dp,mass_angle=.05_dp)
    call show('durham_out',g%density([.012_dp,.04_dp,.1_dp]))
    g%evolution_order=.true.
    call show('evolution_in',g%density([.012_dp,.04_dp,.1_dp]))
  end subroutine

  subroutine profile_case()
    ! Expose the production function directly, including exact endpoints.
    call show('profile',restoration_profile(arg(2),arg(3),arg(4),arg(5), &
         [int(arg(6)),int(arg(7))],arg(8),int(arg(9))))
  end subroutine

  subroutine restore_case()
    ! Cross two different survivals. Marks tie at the resolution of
    ! the X real, other marks in the same site lie on either side.
    real(dp), parameter :: b=2._dp, cut=1.35_dp, n=0.215_dp
    real(dp) :: t(2,4), k(2,4), y(2,4), w(2,4), h(2,4), debit(2), empty(2), w0
    real(dp) :: d, raw, e(2), delta, credit, wref(2,4), w0ref, surv(2,4), zero
    real(dp) :: expected(2,4), expected0, absnorm, lambda
    integer :: cap, shape, l, i, j
    type(ordered_debit) :: adjust
    shape=int(arg(2))
    cap=int(arg(3))
    lambda=arg(4)
    t = reshape([1.1_dp,1.6_dp,cut,1.8_dp,cut,4._dp,1.2_dp,1.1_dp],[2,4])
    k = reshape([.2_dp,.15_dp,.5_dp,.25_dp,.1_dp,.3_dp,.4_dp,.5_dp],[2,4])
    if (cap/=1) k(2,3)=1.3_dp
    k = lambda*k
    y = .75_dp*k
    d = restoration_profile(cut,1._dp,2._dp,lambda*.24_dp,[2,-2],90._dp,shape)
    raw = lambda*.35_dp*d
    call combine_first(b,n,[0,2,4],t,k,y,wref,w0ref,h,empty,debit,screen=cap)
    do l=1,2
       i=2*l-1
       j=2*l
       e(l)=survival_above(cut,t(:,i:j),k(:,i:j),cap)
       call compete(t(:,i:j),k(:,i:j),surv(:,i:j),zero,cap)
    end do
    call adjust%reset(2,4)
    delta=0
    call adjust%restore(t,2,cut,raw,e(1),e(2),credit,delta)
    call combine_first(b,n-credit,[0,2,4],t,k,y,w,w0,h,empty,debit,delta,cap,ordered=adjust)
    expected=wref
    expected0=w0ref
    do l=1,2
       i=2*l-1
       j=2*l
       where (t(:,i:j)<=cut) expected(:,i:j)=expected(:,i:j)-.5_dp*raw*e(3-l)*surv(:,i:j)*k(:,i:j)
       expected0=expected0-.5_dp*raw*e(3-l)*empty(l)
    end do
    absnorm=abs(w0)+sum(abs(w))+abs(credit)
    call show('credit',credit)
    call show('empty',w0)
    call show('marks',sum(w))
    call show('absolute',absnorm)
    call show('higher',maxval(abs(w-wref),mask=t>cut))
    call show('local',maxval(abs(w-expected))+abs(w0-expected0))
    call show('sum',abs(w0+sum(w)+credit-n))
  end subroutine

  subroutine debit_case()
    real(dp), parameter :: b=2, n=2.5_dp, delta=.025_dp, raw(2)=[.45_dp,-.08_dp], cut(2)=[3._dp,5._dp]
    real(dp) :: t(2,3), k(2,3), y(2,3), w(2,3), h(2,3), debit(2), empty(2), w0, credited, f, err, a
    real(dp) :: wref(2,3), w0ref, p(2,3), e, p0
    integer :: cap, i, l, a_loop, last(0:2), first, final
    type(ordered_debit) :: adjust
    ! Scale ties at 3 and 5, a signed remnant, a crossed correction
    ! delta unrelated to F, and an empty second list in the last test.
    t = reshape([2,4,5,6,3,7],[2,3])
    do cap=0,2
       last=[0,2,3]
       if (cap==2) last(1)=3
       k = reshape([0.1_dp,0.2_dp,0.15_dp,0.3_dp,0.5_dp,0.25_dp],[2,3])
       if (cap/=1) k(2,2)=1.3_dp
       y = 0.8_dp*k
       call combine_first(b,n,last,t,k,y,wref,w0ref,h,empty,debit,delta,cap)
       call adjust%reset(2,3)
       credited=0
       do i=1,2
          f=.5_dp*raw(i)*(survival_above(cut(i),t(:,:last(1)),k(:,:last(1)),cap) + &
                         survival_above(cut(i),t(:,last(1)+1:),k(:,last(1)+1:),cap))
          call adjust%add(t,cut(i),raw(i),f)
          credited=credited+f
       end do
       call combine_first(b,n-credited,last,t,k,y,w,w0,h,empty,debit,delta,cap,ordered=adjust)
       call show_indexed('above',cap,maxval(abs(w-wref),mask=t>maxval(cut)))
       call show_indexed('empty',cap,abs(w0-w0ref+.5_dp*sum(empty)*sum(raw)))
       call show_indexed('sum',cap,abs(w0+sum(w)+credited-n))
       ! Compare each mark to the raw debit on the theta-supported
       ! region. The probability of marks includes their own k.
       err=0
       do l=1,2
          first=last(l-1)+1
          final=last(l)
          call compete(t(:,first:final),k(:,first:final),p(:,first:final),e,cap)
          do i=first,final
             do a_loop=1,2
                a=sum(raw,mask=cut>=t(a_loop,i))
                p0=p(a_loop,i)*k(a_loop,i)
                err=max(err,abs(w(a_loop,i)-wref(a_loop,i)+.5_dp*p0*a))
             end do
          end do
       end do
       call show_indexed('points',cap,err)
    end do
    call adjust%reset(2,0)
    call adjust%add(t(:,:0),3._dp,raw(1),raw(1))
    call combine_first(b,n-raw(1),[0,0,0],t(:,:0),k(:,:0),y(:,:0),w(:,:0),w0,h(:,:0),empty,debit,ordered=adjust)
    call show('no_mark',abs(w0+raw(1)-n))
  end subroutine

  subroutine native_case()
    real(dp), parameter :: b=2, g=2, ratio=1.5_dp
    integer, parameter :: last(0:2)=[0,2,3]
    real(dp) :: q(6), rw(6), mw(6), fac(6), prob(6), target(6), rem(6), rs(6), mc(6)
    real(dp) :: t(2,3), k(2,3), y(2,3), w(2,3), h(2,3), debit(2), empty(2), w0, f1, f2, base, a1, a2
    integer :: choice
    ! The last three entries are an absent MC history, a negative G
    ! contribution, and a failed cut. All belong to the complement.
    q = [2,3,4,5,6,7]
    rw = [0.1_dp,0.1_dp,0.1_dp,0.1_dp,0.1_dp,0._dp]
    mw = [0.12_dp,0.02_dp,0.2_dp,0._dp,-0.01_dp,0.03_dp]
    fac = [0.7_dp,1.3_dp,1.4_dp,1._dp,1._dp,1._dp]
    do choice=1,2
       mc = [0.12_dp,0.02_dp,merge(0.15_dp,0.2_dp,choice==1),0._dp,0._dp,0._dp]
       rs = [0.1_dp,0.03_dp,0.1_dp,0._dp,0._dp,0._dp]
       call split_real(b,rw,mw,q,1._dp,100._dp,ratio,fac,g,prob,target,rem,choice,.false.)
       call show_indexed('rate',choice,maxval(abs(b*g*prob-fac*mc)))
       call show_indexed('fixed',choice,maxval(abs(b*g*(target-prob)-(rs-mc))))
       call show_indexed('remnant',choice,maxval(abs(rem-(rw-rs))))
       call split_real(b,rw,mw,q,1._dp,100._dp,ratio,fac,g,prob,target,rem,choice,.true.)
       call show_indexed('running',choice,maxval(abs(b*g*(target-prob)-fac*(rs-mc))))
    end do
    ! X cut=3. In list 1 the first site has one strictly harder mark
    ! and the second has two. List 2 has one mark exactly on the cut.
    t = reshape([2,4,5,6,3,7],[2,3])
    k = reshape([0.1_dp,0.2_dp,0.15_dp,0.3_dp,0.5_dp,0.25_dp],[2,3])
    y = 0.8_dp*k
    f1 = survival_above(3._dp,t(:,:2),k(:,:2))
    f2 = survival_above(3._dp,t(:,3:),k(:,3:))
    call show('f1',f1)
    call show('f2',f2)
    call show('no_list',survival_above(0._dp,t(:,:0),k(:,:0)))
    base = 2.5_dp-0.5_dp*(f1+f2)
    call combine_first(b,base,last,t,k,y,w,w0,h,empty,debit,0.5_dp*(f1-f2))
    a1 = 2.5_dp-f2-debit(2)
    a2 = 2.5_dp-f1-debit(1)
    call show('cross_empty',abs(w0-0.5_dp*(a1*empty(1)+a2*empty(2))))
    call show('cross_one',abs(2*w(1,1)-h(1,1)-a1*k(1,1)*0.55_dp))
    call show('cross_two',abs(2*w(2,3)-h(2,3)-a2*k(2,3)))
    call show('cross_total',abs(w0+sum(w)+0.5_dp*(f1+f2)-2.5_dp))
  end subroutine

  subroutine limits()
    real(dp), parameter :: q0 = 1, hard = 10
    integer, parameter :: rows = 4
    real(dp) :: rw(6), mw(6), qw(6), one(6), prob(6), target(6), remnant(6), dev
    real(dp) :: r4(rows), m4(rows), q4(rows), run4(rows), p4(rows), t4(rows), f4(rows)
    real(dp) :: b, g, r, rho, c, devs(6)
    real(dp) :: q0s(2,0), k0s(2,0), t0s(2,0), w0s(2,0), h0s(2,0), w0, empty(2), debit(2), e0
    real(dp), dimension(2,3) :: q3, k3, t3, w3, h3, f3, s3
    real(dp) :: p(0:3,7)
    integer :: trial, i
    rw = [1._dp, 2._dp, 3._dp, 0._dp, -1._dp, -0.5_dp]
    mw = [1._dp, 3._dp, -2._dp, 4._dp, 1._dp, 1._dp]
    qw = [0.5_dp, 5._dp, 50._dp, 5._dp, 5._dp, 0.5_dp]
    one = 1
    ! Zero or negative Born: the full real (also below q0) stays hard.
    dev = 0
    do i = 0, 1
       call split_real(-real(i, dp), rw, mw, qw, q0, hard, 1.5_dp, one, 2._dp, prob, target, remnant)
       dev = max(dev, maxval(abs(prob)), maxval(abs(target)), maxval(abs(remnant - rw)))
    end do
    call show('zero_born', dev)
    call split_real(1._dp, rw, mw, qw, q0, hard, 1.5_dp, one, 0._dp, prob, target, remnant)
    call show('no_screen', max(maxval(abs(prob)), maxval(abs(target)), &
         maxval(abs(remnant - merge(0._dp, rw, qw <= q0)))))
    call split_real(1._dp, rw, mw, qw, q0, hard, 1.5_dp, one, 2._dp, prob, target, remnant)
    call show('real_fails', abs(prob(4)) + abs(target(4)) + abs(remnant(4)))
    call show('negative_real', abs(prob(5)) + abs(target(5)) + abs(remnant(5) - rw(5)))
    call show('unresolved', sum(abs(prob([1,6]))) + sum(abs(target([1,6]))) + sum(abs(remnant([1,6]))))
    call show('complement', maxval(abs(remnant(2:3) + 2*target(2:3) - rw(2:3))))
    call show('resolved_min_prob', minval(prob(2:3)))
    ! Random rows: sum rule, positivity, R = F + R_s, window and |H*| bound.
    call seed(5)
    devs = 0
    do trial = 1, 3000
       b = 2*uniform()
       g = 5*uniform()
       r = 1 + 2*uniform()
       do i = 1, rows
          q4(i) = 0.1_dp*10**(4*uniform())
          c = uniform()
          r4(i) = uniform()
          if (c < 0.25_dp) r4(i) = -uniform()
          if (c < 0.15_dp) r4(i) = 0
          m4(i) = (6*uniform() - 2)*abs(r4(i))
          if (r4(i) == 0) m4(i) = uniform()
          run4(i) = 0.5_dp + uniform()
       end do
       call split_real(b, r4, m4, q4, q0, hard, r, run4, g, p4, t4, f4)
       devs(1) = max(devs(1), sum(p4) - 1)
       devs(2) = max(devs(2), -minval(p4), -minval(t4))
       do i = 1, rows
          if (q4(i) <= q0) then
             devs(3) = max(devs(3), abs(f4(i)), abs(p4(i)), abs(t4(i)))
          else if (r4(i) <= 0) then
             devs(3) = max(devs(3), abs(f4(i) - r4(i)), abs(p4(i)), abs(t4(i)))
          else
             devs(3) = max(devs(3), abs(f4(i) + b*g*t4(i)/run4(i) - r4(i))/r4(i))
             devs(4) = max(devs(4), -f4(i)/r4(i), f4(i)/r4(i) - 1)
             rho = p4(i)/t4(i)
             c = min(r, max(m4(i)/r4(i), 1/r))
             devs(5) = max(devs(5), min(1._dp, c) - rho, rho - max(1._dp, c))
             devs(6) = max(devs(6), (abs(t4(i) - p4(i)) - (r - 1)*p4(i))/p4(i))
          end if
       end do
    end do
    call show('prob_sum_excess', devs(1))
    call show('negative_prob', devs(2))
    call show('complement_dev', devs(3))
    call show('remnant_range', devs(4))
    call show('window_dev', devs(5))
    call show('hstar_bound_dev', devs(6))
    ! Saturated screen (B g << sum m): unit total rate at the site.
    r4 = [1._dp, 2._dp, 0.5_dp, 3._dp]
    q4 = [2._dp, 5._dp, 30._dp, 3._dp]
    call split_real(1._dp, r4, 1.2_dp*r4, q4, q0, hard, 1.5_dp, run4, 1.e-4_dp, p4, t4, f4)
    call show('saturated_sum', abs(sum(p4) - 1))
    ! Soft-collinear limit q << hard: the hazard tends to the real (m/R -> 1).
    q4 = 1.e-9_dp
    call split_real(1._dp, r4, [1.45_dp, -3._dp, 1.e3_dp, 0.1_dp]*r4, q4, 1.e-12_dp, hard, 1.5_dp, &
         run4, 2._dp, p4, t4, f4)
    call show('soft_ratio_dev', maxval(abs(p4/t4 - 1)))
    ! combine_first: both lists empty.
    call combine_first(1._dp, 1.3_dp, [0,0,0], q0s, k0s, t0s, w0s, w0, h0s, empty, debit)
    call show('empty_lists', abs(w0 - 1.3_dp) + sum(abs(empty - 1)) + sum(abs(debit)))
    ! Zero Born through the pipeline: no emission, everything empty.
    q3 = reshape([3._dp, 5._dp, 7._dp, 2._dp, 4._dp, 9._dp], [2,3])
    do i = 1, 3
       call split_real(0._dp, [1._dp, 1._dp], [1.2_dp, 1.2_dp], q3(:,i), q0, hard, 1.5_dp, one(1:2), &
            2._dp, k3(:,i), t3(:,i), f3(:,i))
    end do
    call combine_first(0._dp, 0.9_dp, [0,1,3], q3, k3, t3, w3, w0, h3, empty, debit)
    call show('zero_born_pipeline', maxval(abs(w3)) + maxval(abs(h3)) + abs(w0 - 0.9_dp) &
         + maxval(abs(f3 - 1)))
    ! Signed base with list 2 empty: closed form and genuinely negative weights.
    do i = 1, 3
       call split_real(1._dp, [2._dp, 1.5_dp], [2.8_dp, 0.5_dp], q3(:,i), q0, hard, 1.5_dp, one(1:2), &
            1._dp, k3(:,i), t3(:,i), f3(:,i))
    end do
    call combine_first(1._dp, -0.7_dp, [0,3,3], q3, k3, t3, w3, w0, h3, empty, debit)
    call compete(q3, k3, s3, e0)
    call show('signed_formula', maxval(abs(w3 - 0.5_dp*s3*((t3 - k3) + k3*(-0.7_dp)))) &
         + abs(w0 - 0.5_dp*(e0*(-0.7_dp) + (-0.7_dp - debit(1)))))
    call show('signed_negative', real(count(w3 < 0), dp))
    ! resolution: beam kT, Durham scale, massive daughter at rest.
    p = 0
    p(:,1) = [100._dp, 0._dp, 0._dp, 100._dp]
    p(:,2) = [100._dp, 0._dp, 0._dp, -100._dp]
    p(:,3) = [5._dp, 3._dp, 0._dp, 4._dp]
    p(:,4) = [3._dp, -1.8_dp, 0._dp, -2.4_dp]
    p(:,5) = [10._dp, 6._dp, 0._dp, 8._dp]
    p(:,6) = [2._dp, 0._dp, 0._dp, 0._dp]
    call show('res_beam', max(abs(resolution(p, 3, 1) - 3), abs(resolution(p, 3, 2) - 3)))
    call show('res_back_to_back', abs(resolution(p, 3, 4) - 6))
    call show('res_symmetric', abs(resolution(p, 3, 4) - resolution(p, 4, 3)))
    call show('res_collinear', resolution(p, 3, 5))
    call show('res_massive_rest', abs(resolution(p, 3, 6) - 2*sqrt(2._dp)))
    call show('res_zero_energy', resolution(p, 3, 7))
  end subroutine

  ! Each case must end in an ERROR STOP of the module, never truncate.
  subroutine guards()
    type(proposal) :: g
    real(dp) :: z(3,4), s(2,1), e, k(2,1), w(2,1), d(2), empty(2)
    integer :: n
    select case (which)
    case ('stop_folds')
       g = proposal(length=6._dp, coefficient=50._dp)
       call seed(1)
       call g%draw(uniform, z, n)
    case ('stop_chart')
       g = proposal(length=5._dp, coefficient=1._dp, beam_log=4._dp, angle_min=1.e-6_dp)
       call g%draw(uniform, z, n)
    case ('stop_lists')
       k = 0.25_dp
       call combine_first(1._dp, 1._dp, [0,0,0], k, k, k, w, e, s, empty, d)
    case ('stop_negative')
       call compete(reshape([0.5_dp, 0.2_dp], [2,1]), reshape([-0.1_dp, 0.2_dp], [2,1]), s, e)
    case ('stop_infinite')
       call compete(reshape([0.5_dp, 0.2_dp], [2,1]), &
            reshape([ieee_value(1._dp, ieee_positive_inf), 0._dp], [2,1]), s, e)
    case ('stop_rate')
       call compete(reshape([0.5_dp, 0.6_dp], [2,1]), reshape([0.7_dp, 0.4_dp], [2,1]), s, e)
    end select
    print '(a)', 'first_test: guard did not stop'
  end subroutine
end program

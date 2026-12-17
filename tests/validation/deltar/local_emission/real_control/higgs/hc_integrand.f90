! Independent real-emission reference integrand for gluon-fusion Higgs in
! the heavy-top EFT: p p > x0 + parton at tree level (2 -> 2, x0 on shell,
! MX0 = 125 GeV, stable). Only the pure real density R above a lower cut on
! pT(x0) = pT(parton) is integrated. No FKS sectors, counterterms, MC terms
! or Sudakovs.
!
! Hadronic variables (phi of the parton fixed, its 2 pi included):
!   dx1 dx2 dPhi_2(p1+p2; k, P_H) = pT dpT dy_k dy_H / (4 pi S)
! with y_H = eta + dy/2, y_k = eta - dy/2 (unit Jacobian), so that
!   x1 sqrt(S) = e^eta (mT e^{dy/2} + pT e^{-dy/2}),
!   x2 sqrt(S) = e^-eta (mT e^{-dy/2} + pT e^{dy/2}),
! and the (eta, dy) ranges are exactly x1, x2 <= 1.
! sigma = sum_ab int f_a(x1) f_b(x2) |M_ab|^2/(2 shat) dx1 dx2 dPhi_2 * conv
!
! Two matrix-element evaluations per point:
!  (a) stock MG5 v3.7.0 standalone from the HC_NLO_X0 UFO (hc_me.f);
!  (b) textbook heavy-top EFT formulae (Ellis, Hinchliffe, Soldate,
!      van der Bij, NPB 297 (1988) 221), L = -(A/4) H G^a G^a with
!      A = alpha_s/(3 pi v), v = (sqrt(2) G_F)^(-1/2), coded here without
!      any UFO input except the cosa*kHgg factor (= 1 for this card).
module hc_mod
  use iso_c_binding
  implicit none
  integer, parameter :: dp = kind(1d0)
  real(dp), parameter :: pi = 3.14159265358979323846_dp
  ! Same GeV^-2 -> pb factor as MG7 fks_singular.f (conv=389379660d0)
  real(dp), parameter :: conv = 389379660._dp
  real(dp), parameter :: alpha_fix = 0.118_dp
  real(dp), parameter :: gfermi = 1.16639e-5_dp
  real(dp) :: sqrts = 13000._dp, shad
  real(dp) :: mh = 125._dp
  real(dp) :: ckappa = 1._dp   ! cosa*kHgg for the analytic ME
  integer, parameter :: nqcd = 3  ! alpha_s^3: g_s * (A ~ alpha_s), squared
  logical :: initialised = .false.
end module hc_mod

subroutine opendata(tablefile)
  ! Replaces MG's Pdfdata search: tablefile is the full grid path here.
  implicit none
  character*(*) tablefile
  integer iu
  common/iu/iu
  iu = 47
  open(unit=iu, file=tablefile, status='old', action='read')
end subroutine opendata

subroutine hc_init(mx0, cka, card, grid) bind(C, name='hc_init')
  use hc_mod
  implicit none
  real(c_double), value :: mx0, cka
  character(kind=c_char), dimension(*) :: card, grid
  character(len=512) :: fcard, fgrid
  integer :: i
  integer nloop7
  real(dp) asmz7
  common/rc7_ablock/asmz7, nloop7
  fcard = ' '; fgrid = ' '
  i = 1
  do while (card(i) /= c_null_char .and. i < 512)
     fcard(i:i) = card(i); i = i + 1
  end do
  i = 1
  do while (grid(i) /= c_null_char .and. i < 512)
     fgrid(i:i) = grid(i); i = i + 1
  end do
  shad = sqrts**2
  mh = mx0
  ckappa = cka
  ! PDFs exactly as MG7 pdlabel=nn23nlo (pdfwrap.f): NNPDFDriver, replica 0
  call nnpdfdriver(trim(fgrid))
  call nninitpdf(0)
  ! alpha_s running as MG7 for nn23nlo: asmz=0.119, nloop=2 (pdfwrap.f)
  asmz7 = 0.119_dp
  nloop7 = 2
  call hc_me_init(trim(fcard), alpha_fix)
  initialised = .true.
end subroutine hc_init

subroutine hc_params(par) bind(C, name='hc_params')
  use iso_c_binding
  implicit none
  real(c_double), intent(out) :: par(8)
  call hc_me_params(par)
end subroutine hc_params

subroutine hc_pdf(x, q, f)
  ! f(-5:5) = f_i(x,q) (not x f), PDG ordering, 0 = gluon; as MG7 fdist
  use hc_mod, only: dp
  implicit none
  real(dp), intent(in) :: x, q
  real(dp), intent(out) :: f(-5:5)
  real(dp) :: xf(-6:7)
  integer :: i
  f = 0
  if (x >= 1._dp .or. x <= 0._dp) return
  call nnevolvepdf(x, q, xf)
  do i = -5, 5
     f(i) = xf(i)/x
  end do
end subroutine hc_pdf

function mdot(a, b)
  use hc_mod, only: dp
  implicit none
  real(dp) :: mdot, a(0:3), b(0:3)
  mdot = a(0)*b(0) - a(1)*b(1) - a(2)*b(2) - a(3)*b(3)
end function mdot

subroutine hc_analytic(p, alpha, me)
  ! Textbook averaged |M|^2, same slots as hc_me_raw:
  ! 1 gg>Hg, 2 gq>Hq, 3 qg>Hq, 4 gq~>Hq~, 5 q~g>Hq~, 6 qq~>Hg, 7 q~q>Hg
  use hc_mod
  implicit none
  real(dp), intent(in) :: p(0:3, 4), alpha
  real(dp), intent(out) :: me(7)
  real(dp) :: s, t, u, aa, g2, v, mdot, c, t2, t1
  external mdot
  v = 1/sqrt(sqrt(2._dp)*gfermi)
  aa = ckappa*alpha/(3*pi*v)
  g2 = 4*pi*alpha
  c = g2*aa**2
  s = 2*mdot(p(:, 1), p(:, 2))
  t = -2*mdot(p(:, 1), p(:, 4))   ! (p1 - k)^2, k massless
  u = -2*mdot(p(:, 2), p(:, 4))   ! (p2 - k)^2
  ! gg -> Hg: N(N^2-1) = 24, average 1/256
  me(1) = 24*c*(mh**8 + s**4 + t**4 + u**4)/(s*t*u)/256
  ! q qbar -> Hg: (N^2-1)/2 = 4, average 1/36
  me(6) = 4*c*(t**2 + u**2)/s/36
  me(7) = me(6)
  ! q g -> H q (crossed qq~>Hg): -4 (s^2+u'^2)/t', t' = (q_in - q_out)^2
  t2 = u                           ! quark is beam 2
  t1 = t                           ! quark is beam 1
  me(2) = -4*c*(s**2 + t**2)/t2/96
  me(3) = -4*c*(s**2 + u**2)/t1/96
  me(4) = me(2)
  me(5) = me(3)
end subroutine hc_analytic

subroutine hc_kin(x, ptmin, ptmax, p, x1, x2, wps, pt, yh, ok)
  ! Unit cube x(3) -> lab momenta (b1, b2, x0, parton) and dLIPS weight
  ! (dx1 dx2 dPhi_2 in GeV^-2 times 1/(2 shat), cube Jacobian included)
  use hc_mod
  implicit none
  real(dp), intent(in) :: x(3), ptmin, ptmax
  real(dp), intent(out) :: p(0:3, 4), x1, x2, wps, pt, yh
  logical, intent(out) :: ok
  real(dp) :: rts, ptlo, pthi, a, b, inv, jpt, mth, chmax, dmax, dy, aa, bb
  real(dp) :: leta, eta, shat, yk
  ok = .false.
  p = 0; x1 = 0; x2 = 0; wps = 0; pt = 0; yh = 0
  rts = sqrts
  ptlo = ptmin
  pthi = (shad - mh**2)/(2*rts)
  if (ptmax > 0 .and. ptmax < pthi) pthi = ptmax
  if (pthi <= ptlo) return
  a = 1/ptlo**2; b = 1/pthi**2
  inv = a - x(1)*(a - b)
  pt = 1/sqrt(inv)
  jpt = (a - b)*pt**3/2
  mth = sqrt(mh**2 + pt**2)
  chmax = (shad - mth**2 - pt**2)/(2*mth*pt)
  if (chmax <= 1) return
  dmax = acosh(chmax)
  dy = (2*x(2) - 1)*dmax
  aa = mth*exp(dy/2) + pt*exp(-dy/2)
  bb = mth*exp(-dy/2) + pt*exp(dy/2)
  leta = log(shad/(aa*bb))
  if (leta <= 0) return
  eta = log(bb/rts) + x(3)*leta
  x1 = exp(eta)*aa/rts
  x2 = exp(-eta)*bb/rts
  if (x1 >= 1 .or. x2 >= 1) return
  shat = x1*x2*shad
  yh = eta + dy/2
  yk = eta - dy/2
  p(:, 1) = (/ x1*rts/2, 0._dp, 0._dp, x1*rts/2 /)
  p(:, 2) = (/ x2*rts/2, 0._dp, 0._dp, -x2*rts/2 /)
  p(:, 3) = (/ mth*cosh(yh), -pt, 0._dp, mth*sinh(yh) /)
  p(:, 4) = (/ pt*cosh(yk), pt, 0._dp, pt*sinh(yk) /)
  wps = pt*jpt/(4*pi*shad)*(2*dmax)*leta/(2*shat)
  ok = .true.
end subroutine hc_kin

subroutine hc_eval(n, x, ptmin, ptmax, nout, out) bind(C, name='hc_eval')
  ! x(3,n) in the unit cube; out(nout,n) with nout >= 13:
  !  1 fixed alpha_s=0.118, all channels [pb], times the cube Jacobian
  !  2 running alpha_s(mu_R)^3, all channels, same point
  !  3 pT(x0) = pT(parton)   4 mu_R = mu_F   5 rapidity of x0
  !  6 gg  7 q qbar (both orderings)  8 q g (all four)   [fixed alpha_s]
  !  9 b-initiated  10 c-initiated
  ! 11 fixed, all channels, analytic textbook ME instead of MG5
  ! 12 fixed, MG7 real set (gg + qg, no q qbar)
  ! 13 running, MG7 real set
  use hc_mod
  implicit none
  integer(c_int), value :: n, nout
  real(c_double), intent(in) :: x(3, n)
  real(c_double), value :: ptmin, ptmax
  real(c_double), intent(out) :: out(nout, n)
  integer :: ip, iq
  real(dp) :: p(0:3, 4), x1, x2, wps, pt, yh, f1(-5:5), f2(-5:5)
  real(dp) :: res(0:5), mu, ht, as_run, rc7_alphas, w, me(7), ana, fr
  logical :: ok
  external rc7_alphas
  if (.not. initialised) stop 'hc_eval before hc_init'
  if (nout < 13) stop 'hc_eval: nout < 13'
  out = 0
  do ip = 1, n
     call hc_kin(x(:, ip), ptmin, ptmax, p, x1, x2, wps, pt, yh, ok)
     if (.not. ok) cycle
     ! dynamical scale as MG7 setscales.f (dynamical_scale_choice=-1,
     ! H_T/2 = sum_i mT_i/2 over final-state particles of the real
     ! kinematics, then max(2 GeV, .) for both mu_R and mu_F)
     ht = sqrt(max((p(0,3)+p(3,3))*(p(0,3)-p(3,3)), 0._dp)) &
        + sqrt(max((p(0,4)+p(3,4))*(p(0,4)-p(3,4)), 0._dp))
     mu = max(2._dp, ht/2)
     call hc_pdf(x1, mu, f1)
     call hc_pdf(x2, mu, f2)
     call hc_me_lumi(p, f1, f2, res)
     call hc_analytic(p, alpha_fix, me)
     ana = f1(0)*f2(0)*me(1)
     do iq = 1, 5
        ana = ana + f1(iq)*f2(-iq)*me(6) + f1(-iq)*f2(iq)*me(7) &
            + f1(0)*f2(iq)*me(2) + f1(iq)*f2(0)*me(3) &
            + f1(0)*f2(-iq)*me(4) + f1(-iq)*f2(0)*me(5)
     end do
     w = conv*wps
     as_run = rc7_alphas(mu)
     fr = (as_run/alpha_fix)**nqcd
     out(1, ip) = w*res(0)
     out(2, ip) = w*res(0)*fr
     out(3, ip) = pt
     out(4, ip) = mu
     out(5, ip) = yh
     out(6, ip) = w*res(1)
     out(7, ip) = w*res(2)
     out(8, ip) = w*res(3)
     out(9, ip) = w*res(4)
     out(10, ip) = w*res(5)
     out(11, ip) = w*ana
     out(12, ip) = w*(res(1) + res(3))
     out(13, ip) = w*(res(1) + res(3))*fr
  end do
end subroutine hc_eval

subroutine hc_alphas(q, a7) bind(C, name='hc_alphas')
  use iso_c_binding
  use hc_mod, only: dp
  implicit none
  real(c_double), value :: q
  real(c_double), intent(out) :: a7
  real(dp) :: rc7_alphas
  external rc7_alphas
  a7 = rc7_alphas(q)
end subroutine hc_alphas

subroutine hc_pdfs(x, q, f) bind(C, name='hc_pdfs')
  use iso_c_binding
  use hc_mod, only: dp
  implicit none
  real(c_double), value :: x, q
  real(c_double), intent(out) :: f(11)
  call hc_pdf(x, q, f)
end subroutine hc_pdfs

subroutine hc_me_point(p, mg, ana) bind(C, name='hc_me_point')
  ! Raw averaged |M|^2 at fixed alpha_s: MG5 standalone vs analytic (7 slots)
  use iso_c_binding
  use hc_mod
  implicit none
  real(c_double), intent(in) :: p(0:3, 4)
  real(c_double), intent(out) :: mg(7), ana(7)
  call hc_me_raw(p, mg)
  call hc_analytic(p, alpha_fix, ana)
end subroutine hc_me_point

subroutine hc_me_batch(n, p, mu, x1, x2, res) bind(C, name='hc_me_batch')
  ! For the independent phase-space check: lab momenta p(0:3,4,n) in the
  ! external order (b1, b2, x0, parton), PDFs at (x1, x2, mu).
  ! res(0:5,n) = luminosity-weighted MG5 |M|^2 as hc_me_lumi, fixed alpha_s.
  use iso_c_binding
  use hc_mod, only: dp
  implicit none
  integer(c_int), value :: n
  real(c_double), intent(in) :: p(0:3, 4, n), mu(n), x1(n), x2(n)
  real(c_double), intent(out) :: res(0:5, n)
  real(dp) :: f1(-5:5), f2(-5:5)
  integer :: i
  do i = 1, n
     call hc_pdf(x1(i), mu(i), f1)
     call hc_pdf(x2(i), mu(i), f2)
     call hc_me_lumi(p(:, :, i), f1, f2, res(:, i))
  end do
end subroutine hc_me_batch

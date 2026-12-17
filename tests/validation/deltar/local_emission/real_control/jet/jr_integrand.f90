! Independent pure-real reference integrand for the REAL term of
! p p > e+ e- j [QCD]:  p p > e+ e- k1 k2 (two massless partons), tree level,
! alpha_s^2 (QCD^2=4, QED^2=4), gamma*/Z -> e+ e-, m_ll > mllmin.
! No FKS sectors, counterterms, MC terms or Sudakovs.
!
! Acceptance built into the parametrisation (the observable of
! tests/validation/deltar/shower.cc at parton level with two partons):
!   pT(k1), pT(k2) > ptmin,  |y(k1)|, |y(k2)| < ymax,  and the two partons are
!   resolved as two anti-kT jets: Delta R(k1,k2) = sqrt(dy^2 + dphi^2) > rjet.
!   Then pT(j2) = min(pT(k1), pT(k2)).
!
! Hadronic variables (9): pT1, pT2 (flat in 1/pT^2 on [ptmin, sqrt(S)/2]),
! y1, y2 (flat on [-ymax, ymax]), phi2 (phi1 = 0, its 2 pi included),
! M^2 (Breit-Wigner map on [mllmin^2, M2max]), y_V (exact range), and the
! V -> e+ e- decay angles (cos theta*, phi*) in the V rest frame (lab axes).
!   dx1 dx2 dPhi_4 = (2pi)^4 (2/S) prod_{k1,k2,V} [d^2pT dy / (2 (2pi)^3)]
!                    delta^2(pT sum) dM^2/(2pi) dOmega*/(32 pi^2)
! x1 sqrt(S) = sum_i mT_i e^{y_i},  x2 sqrt(S) = sum_i mT_i e^{-y_i}, so
! x1, x2 <= 1 is exactly  M2 <= M2max = (rS - A+)(rS - A-) - pT(V)^2 with
! A+- = sum_k pT_k e^{+-y_k}, and y_V in [ln(mTV/(rS-A-)), ln((rS-A+)/mTV)].
! sigma = sum_ab int f_a f_b |M_ab|^2/(2 shat) dx1 dx2 dPhi_4 * conv
module jr_mod
  use iso_c_binding
  implicit none
  integer, parameter :: dp = kind(1d0)
  real(dp), parameter :: pi = 3.14159265358979323846_dp
  real(dp), parameter :: conv = 389379660._dp   ! GeV^-2 -> pb, as MG7 fks_singular.f
  real(dp), parameter :: alpha_fix = 0.118_dp
  real(dp) :: sqrts = 13000._dp, shad
  real(dp) :: mmin2, mzb, wzb, ymax = 5._dp, rjet = 0.4_dp
  logical :: initialised = .false.
end module jr_mod

subroutine opendata(tablefile)
  implicit none
  character*(*) tablefile
  integer iu
  common/iu/iu
  iu = 47
  open(unit=iu, file=tablefile, status='old', action='read')
end subroutine opendata

subroutine jr_init(mz, wz, mllmin, yjmax, rj, card, grid) bind(C, name='jr_init')
  use jr_mod
  implicit none
  real(c_double), value :: mz, wz, mllmin, yjmax, rj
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
  mmin2 = mllmin**2
  mzb = mz; wzb = wz
  ymax = yjmax; rjet = rj
  call nnpdfdriver(trim(fgrid))   ! as MG7 pdlabel=nn23nlo (pdfwrap.f)
  call nninitpdf(0)
  asmz7 = 0.119_dp                ! MG7 nn23nlo running: asmz=0.119, 2 loops
  nloop7 = 2
  call rc_me_init(trim(fcard), alpha_fix)
  initialised = .true.
end subroutine jr_init

subroutine jr_pdf(x, q, f)
  use jr_mod, only: dp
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
end subroutine jr_pdf

subroutine jr_boost(pv, q, p)
  use jr_mod, only: dp
  implicit none
  real(dp), intent(in) :: pv(0:3), q(0:3)
  real(dp), intent(out) :: p(0:3)
  real(dp) :: m, fac
  m = sqrt(max(pv(0)**2 - pv(1)**2 - pv(2)**2 - pv(3)**2, 0._dp))
  p(0) = (pv(0)*q(0) + pv(1)*q(1) + pv(2)*q(2) + pv(3)*q(3))/m
  fac = (q(0) + p(0))/(pv(0) + m)
  p(1:3) = q(1:3) + fac*pv(1:3)
end subroutine jr_boost

subroutine jr_eval(n, x, ptmin, nout, out) bind(C, name='jr_eval')
  ! x(9,n) in the unit cube; out(nout,n), nout >= 14:
  !  1 fixed alpha_s=0.118 weight [pb] incl. cube Jacobian
  !  2 running alpha_s(mu_R)^2 weight, same point
  !  3 pT(j2) = min(pT1,pT2)   4 mu_R = mu_F   5 m_ll   6 pT(j1)
  !  7 gg  8 q qbar  9 q g  10 q q (same-sign pairs)  11 b-init  12 c-init  [fixed]
  !  13 Delta R(k1,k2)   14 max |y_k|
  use jr_mod
  implicit none
  integer(c_int), value :: n, nout
  real(c_double), intent(in) :: x(9, n)
  real(c_double), value :: ptmin
  real(c_double), intent(out) :: out(nout, n)
  integer :: ip
  real(dp) :: rts, a, b, pt1, pt2, j1, j2, y1, y2, phi2, dphi, dr
  real(dp) :: ap, am, pvx, pvy, pvt2, m2max, th1, th2, th, m2, jm2, mtv
  real(dp) :: ylo, yhi, yv, x1, x2, shat, m, cth, sth, phs, wps, w, mu, ht
  real(dp) :: pv(0:3), qa(0:3), qb(0:3), p(0:3, 6), f1(-5:5), f2(-5:5), res(0:6)
  real(dp) :: as_run, rc7_alphas
  external rc7_alphas
  if (.not. initialised) stop 'jr_eval before jr_init'
  if (nout < 14) stop 'jr_eval: nout < 14'
  rts = sqrts
  out = 0
  do ip = 1, n
     a = 1/ptmin**2; b = 1/(rts/2)**2
     pt1 = 1/sqrt(a - x(1, ip)*(a - b)); j1 = (a - b)*pt1**3/2
     pt2 = 1/sqrt(a - x(2, ip)*(a - b)); j2 = (a - b)*pt2**3/2
     y1 = ymax*(2*x(3, ip) - 1)
     y2 = ymax*(2*x(4, ip) - 1)
     phi2 = 2*pi*x(5, ip)
     dphi = min(phi2, 2*pi - phi2)
     dr = sqrt((y1 - y2)**2 + dphi**2)
     if (dr <= rjet) cycle
     ap = pt1*exp(y1) + pt2*exp(y2)
     am = pt1*exp(-y1) + pt2*exp(-y2)
     if (ap >= rts .or. am >= rts) cycle
     pvx = -(pt1 + pt2*cos(phi2))
     pvy = -pt2*sin(phi2)
     pvt2 = pvx**2 + pvy**2
     m2max = (rts - ap)*(rts - am) - pvt2
     if (m2max <= mmin2) cycle
     th1 = atan((mmin2 - mzb**2)/(mzb*wzb))
     th2 = atan((m2max - mzb**2)/(mzb*wzb))
     th = th1 + x(6, ip)*(th2 - th1)
     m2 = mzb**2 + mzb*wzb*tan(th)
     jm2 = (th2 - th1)*((m2 - mzb**2)**2 + (mzb*wzb)**2)/(mzb*wzb)
     if (m2 <= mmin2 .or. m2 >= m2max) cycle
     mtv = sqrt(m2 + pvt2)
     ylo = log(mtv/(rts - am))
     yhi = log((rts - ap)/mtv)
     if (yhi <= ylo) cycle
     yv = ylo + x(7, ip)*(yhi - ylo)
     x1 = (ap + mtv*exp(yv))/rts
     x2 = (am + mtv*exp(-yv))/rts
     if (x1 >= 1 .or. x2 >= 1) cycle
     shat = x1*x2*shad
     p(:, 1) = (/ x1*rts/2, 0._dp, 0._dp, x1*rts/2 /)
     p(:, 2) = (/ x2*rts/2, 0._dp, 0._dp, -x2*rts/2 /)
     p(:, 5) = (/ pt1*cosh(y1), pt1, 0._dp, pt1*sinh(y1) /)
     p(:, 6) = (/ pt2*cosh(y2), pt2*cos(phi2), pt2*sin(phi2), pt2*sinh(y2) /)
     pv = (/ mtv*cosh(yv), pvx, pvy, mtv*sinh(yv) /)
     m = sqrt(m2)
     cth = 2*x(8, ip) - 1
     sth = sqrt(max(1 - cth**2, 0._dp))
     phs = 2*pi*x(9, ip)
     qa = (/ m/2, m/2*sth*cos(phs), m/2*sth*sin(phs), m/2*cth /)
     qb = (/ m/2, -qa(1), -qa(2), -qa(3) /)
     call jr_boost(pv, qa, p(:, 3))   ! e+
     call jr_boost(pv, qb, p(:, 4))   ! e-
     ! mu_R = mu_F = H_T/2 = sum_i mT_i / 2 over all final-state particles of
     ! the real kinematics (MG7 dynamical_scale_choice=-1 / MG5 LO choice 3)
     ht = sqrt(max((p(0,3)+p(3,3))*(p(0,3)-p(3,3)), 0._dp)) &
        + sqrt(max((p(0,4)+p(3,4))*(p(0,4)-p(3,4)), 0._dp)) + pt1 + pt2
     mu = max(2._dp, ht/2)
     call jr_pdf(x1, mu, f1)
     call jr_pdf(x2, mu, f2)
     call jr_lumi(p, f1, f2, res)
     ! measure: (2pi)^4 (2/S) [pT1 dpT1 2pi dy1][pT2 dpT2 dphi2 dy2][dyV]/(2(2pi)^3)^3
     !          * dM^2/(2pi) * dOmega*/(32 pi^2), dOmega* = 4 pi on the cube
     wps = (2*pi)**4*(2/shad) &
         * (pt1*j1*2*pi*2*ymax)*(pt2*j2*2*pi*2*ymax)*(yhi - ylo)/(2*(2*pi)**3)**3 &
         * jm2/(2*pi) * 4*pi/(32*pi**2)
     w = conv*wps/(2*shat)
     as_run = rc7_alphas(mu)
     out(1, ip) = w*res(0)
     out(2, ip) = w*res(0)*(as_run/alpha_fix)**2
     out(3, ip) = min(pt1, pt2)
     out(4, ip) = mu
     out(5, ip) = m
     out(6, ip) = max(pt1, pt2)
     out(7:12, ip) = w*res(1:6)
     out(13, ip) = dr
     out(14, ip) = max(abs(y1), abs(y2))
  end do
end subroutine jr_eval

subroutine jr_alphas(q, a7) bind(C, name='jr_alphas')
  use iso_c_binding
  use jr_mod, only: dp
  implicit none
  real(c_double), value :: q
  real(c_double), intent(out) :: a7
  real(dp) :: rc7_alphas
  external rc7_alphas
  a7 = rc7_alphas(q)
end subroutine jr_alphas

subroutine jr_me_point(p, f1, f2, res) bind(C, name='jr_me_point')
  ! p(0:3,6) = (beam1, beam2, e+, e-, k1, k2), PDFs (-5:5) -> res(0:6)
  use iso_c_binding
  use jr_mod, only: dp
  implicit none
  real(c_double), intent(in) :: p(0:3, 6), f1(-5:5), f2(-5:5)
  real(c_double), intent(out) :: res(0:6)
  call jr_lumi(p, f1, f2, res)
end subroutine jr_me_point

subroutine jr_pdfs(x, q, f) bind(C, name='jr_pdfs')
  use iso_c_binding
  use jr_mod, only: dp
  implicit none
  real(c_double), value :: x, q
  real(c_double), intent(out) :: f(11)
  call jr_pdf(x, q, f)
end subroutine jr_pdfs

subroutine jr_me_batch(n, p, mu, x1, x2, res) bind(C, name='jr_me_batch')
  ! For the independent phase-space check (jr_check_ps.py): lab momenta
  ! p(0:3,6,n) = (beam1, beam2, e+, e-, k1, k2), PDFs at (x1, x2, mu).
  ! res(0:6,n) = PDF-weighted |M|^2 as jr_lumi, fixed alpha_s = 0.118.
  use iso_c_binding
  use jr_mod, only: dp
  implicit none
  integer(c_int), value :: n
  real(c_double), intent(in) :: p(0:3, 6, n), mu(n), x1(n), x2(n)
  real(c_double), intent(out) :: res(0:6, n)
  real(dp) :: f1(-5:5), f2(-5:5)
  integer :: i
  do i = 1, n
     call jr_pdf(x1(i), mu(i), f1)
     call jr_pdf(x2(i), mu(i), f2)
     call jr_lumi(p(:, :, i), f1, f2, res(:, i))
  end do
end subroutine jr_me_batch

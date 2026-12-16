! Independent real-emission reference integrand: p p > V + parton at tree
! level, V = t t~ (stable, massive) or e+ e- (gamma*/Z). Only the pure real
! density R above a lower cut on pT(V) = pT(parton) is integrated. There are
! no FKS sectors, counterterms, MC terms or Sudakovs here.
!
! Hadronic variables (phi of the parton fixed, its 2 pi included):
!   dx1 dx2 dPhi_2(p1+p2; k, P_V) = pT dpT dy_k dy_V / (4 pi S)
!   dPhi_3 = dPhi_2(p1+p2; k, P_V) dM^2/(2 pi) dPhi_2(P_V; a, b)
!   dPhi_2(P_V; a, b) = beta dOmega*/(32 pi^2)   (V rest frame)
! with y_V = eta + dy/2, y_k = eta - dy/2 (unit Jacobian), so that
!   x1 sqrt(S) = e^eta (mT e^{dy/2} + pT e^{-dy/2}),
!   x2 sqrt(S) = e^-eta (mT e^{-dy/2} + pT e^{dy/2}),
! and the (eta, dy) ranges are exactly x1, x2 <= 1.
! sigma = sum_ab int f_a(x1) f_b(x2) |M_ab|^2/(2 shat) dx1 dx2 dPhi_3 * conv
module rc_mod
  use iso_c_binding
  implicit none
  integer, parameter :: dp = kind(1d0)
  real(dp), parameter :: pi = 3.14159265358979323846_dp
  ! Same GeV^-2 -> pb factor as MG7 fks_singular.f (conv=389379660d0)
  real(dp), parameter :: conv = 389379660._dp
  real(dp), parameter :: alpha_fix = 0.118_dp
  real(dp) :: sqrts = 13000._dp, shad
  real(dp) :: mmin2       ! minimum pair mass squared
  real(dp) :: mdec        ! mass of each pair particle (mt or 0)
  real(dp) :: mzb, wzb    ! Breit-Wigner mapping parameters (DY only)
  integer :: iproc = 0    ! 1 top, 2 dy
  integer :: nqcd = 0     ! power of alpha_s in R
  logical :: initialised = .false.
end module rc_mod

subroutine opendata(tablefile)
  ! Replaces MG's Pdfdata search: tablefile is the full grid path here.
  implicit none
  character*(*) tablefile
  integer iu
  common/iu/iu
  iu = 47
  open(unit=iu, file=tablefile, status='old', action='read')
end subroutine opendata

subroutine rc_init(proc, mt, mz, wz, mllmin, card, grid) bind(C, name='rc_init')
  use rc_mod
  implicit none
  integer(c_int), value :: proc
  real(c_double), value :: mt, mz, wz, mllmin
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
  iproc = proc
  shad = sqrts**2
  if (iproc == 1) then
     nqcd = 3
     mdec = mt
     mmin2 = (2*mt)**2
  else if (iproc == 2) then
     nqcd = 1
     mdec = 0
     mmin2 = mllmin**2
     mzb = mz
     wzb = wz
  else
     stop 'rc_init: unknown process'
  end if
  ! PDFs exactly as MG7 pdlabel=nn23nlo (pdfwrap.f): NNPDFDriver, replica 0
  call nnpdfdriver(trim(fgrid))
  call nninitpdf(0)
  ! alpha_s running as MG7 for nn23nlo: asmz=0.119, nloop=2 (pdfwrap.f)
  asmz7 = 0.119_dp
  nloop7 = 2
  call rc_me_init(trim(fcard), alpha_fix)
  initialised = .true.
end subroutine rc_init

subroutine rc_pdf(x, q, f)
  ! f(-5:5) = f_i(x,q) (not x f), PDG ordering, 0 = gluon; as MG7 fdist
  use rc_mod, only: dp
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
end subroutine rc_pdf

subroutine rc_boost(pv, q, p)
  ! boost q (given in the rest frame of pv) to the frame of pv
  use rc_mod, only: dp
  implicit none
  real(dp), intent(in) :: pv(0:3), q(0:3)
  real(dp), intent(out) :: p(0:3)
  real(dp) :: m, bq, fac
  m = sqrt(max(pv(0)**2 - pv(1)**2 - pv(2)**2 - pv(3)**2, 0._dp))
  bq = (pv(1)*q(1) + pv(2)*q(2) + pv(3)*q(3))/m
  p(0) = (pv(0)*q(0) + pv(1)*q(1) + pv(2)*q(2) + pv(3)*q(3))/m
  fac = (q(0) + p(0))/(pv(0) + m)
  p(1:3) = q(1:3) + fac*pv(1:3)
  if (bq /= bq) p = 0  ! guard
end subroutine rc_boost

subroutine rc_eval(n, x, ptmin, ptmax, nout, out) bind(C, name='rc_eval')
  ! x(6,n) in the unit cube; out(nout,n) with nout >= 11:
  !  1 fixed alpha_s=0.118 weight [pb], times the cube Jacobian
  !  2 running alpha_s(mu_R)^nqcd weight [pb], same point
  !  3 pT(V) = pT(parton)   4 mu_R = mu_F   5 M(V)
  !  6 gg  7 q qbar (both orderings)  8 q g (all four)   [fixed alpha_s]
  !  9 b-initiated (b or b~ in the initial state)  10 c-initiated
  !  11 rapidity of V
  use rc_mod
  implicit none
  integer(c_int), value :: n, nout
  real(c_double), intent(in) :: x(6, n)
  real(c_double), value :: ptmin, ptmax
  real(c_double), intent(out) :: out(nout, n)
  integer :: ip
  real(dp) :: rts, ptlo, pthi, a, b, inv, pt, jpt, m2max, m2, jm2
  real(dp) :: th1, th2, th, mtv, chmax, dmax, dy, eta, aa, bb, leta
  real(dp) :: x1, x2, shat, m, beta, qq, cth, sth, phi, yv, yk
  real(dp) :: pv(0:3), qa(0:3), qb(0:3), p(0:3, 5), f1(-5:5), f2(-5:5)
  real(dp) :: res(0:5), wps, mu, ht, as_run, rc7_alphas, w
  external rc7_alphas
  if (.not. initialised) stop 'rc_eval before rc_init'
  if (nout < 11) stop 'rc_eval: nout < 11'
  rts = sqrts
  out = 0
  do ip = 1, n
     ! pT, flat in 1/pT^2 between ptmin and min(ptmax, kinematic maximum)
     ptlo = ptmin
     pthi = (shad - mmin2)/(2*rts)
     if (ptmax > 0 .and. ptmax < pthi) pthi = ptmax
     if (pthi <= ptlo) cycle
     a = 1/ptlo**2; b = 1/pthi**2
     inv = a - x(1, ip)*(a - b)
     pt = 1/sqrt(inv)
     jpt = (a - b)*pt**3/2
     ! pair mass squared: M^2 <= S - 2 sqrt(S) pT
     m2max = shad - 2*rts*pt
     if (m2max <= mmin2) cycle
     if (iproc == 2) then
        th1 = atan((mmin2 - mzb**2)/(mzb*wzb))
        th2 = atan((m2max - mzb**2)/(mzb*wzb))
        th = th1 + x(2, ip)*(th2 - th1)
        m2 = mzb**2 + mzb*wzb*tan(th)
        jm2 = (th2 - th1)*((m2 - mzb**2)**2 + (mzb*wzb)**2)/(mzb*wzb)
     else
        m2 = mmin2*(m2max/mmin2)**x(2, ip)
        jm2 = m2*log(m2max/mmin2)
     end if
     if (m2 <= mmin2 .or. m2 >= m2max) cycle
     m = sqrt(m2)
     mtv = sqrt(m2 + pt**2)
     chmax = (shad - mtv**2 - pt**2)/(2*mtv*pt)
     if (chmax <= 1) cycle
     dmax = acosh(chmax)
     dy = (2*x(3, ip) - 1)*dmax
     aa = mtv*exp(dy/2) + pt*exp(-dy/2)
     bb = mtv*exp(-dy/2) + pt*exp(dy/2)
     leta = log(shad/(aa*bb))
     if (leta <= 0) cycle
     eta = log(bb/rts) + x(4, ip)*leta
     x1 = exp(eta)*aa/rts
     x2 = exp(-eta)*bb/rts
     if (x1 >= 1 .or. x2 >= 1) cycle
     shat = x1*x2*shad
     yv = eta + dy/2
     yk = eta - dy/2
     ! momenta: beams along +-z, parton along +x
     p(:, 1) = (/ x1*rts/2, 0._dp, 0._dp, x1*rts/2 /)
     p(:, 2) = (/ x2*rts/2, 0._dp, 0._dp, -x2*rts/2 /)
     p(:, 5) = (/ pt*cosh(yk), pt, 0._dp, pt*sinh(yk) /)
     pv = (/ mtv*cosh(yv), -pt, 0._dp, mtv*sinh(yv) /)
     ! decay V -> a b in the V rest frame (axes parallel to the lab)
     beta = sqrt(max(1 - 4*mdec**2/m2, 0._dp))
     qq = m*beta/2
     cth = 2*x(5, ip) - 1
     sth = sqrt(max(1 - cth**2, 0._dp))
     phi = 2*pi*x(6, ip)
     qa = (/ m/2, qq*sth*cos(phi), qq*sth*sin(phi), qq*cth /)
     qb = (/ m/2, -qa(1), -qa(2), -qa(3) /)
     call rc_boost(pv, qa, p(:, 3))
     call rc_boost(pv, qb, p(:, 4))
     ! dynamical scale as MG7 setscales.f (dynamical_scale_choice=-1,
     ! H_T/2 = sum_i mT_i/2 over final-state particles of the real
     ! kinematics, then max(2 GeV, .) for both mu_R and mu_F)
     ht = sqrt(max((p(0,3)+p(3,3))*(p(0,3)-p(3,3)), 0._dp)) &
        + sqrt(max((p(0,4)+p(3,4))*(p(0,4)-p(3,4)), 0._dp)) &
        + sqrt(max((p(0,5)+p(3,5))*(p(0,5)-p(3,5)), 0._dp))
     mu = max(2._dp, ht/2)
     call rc_pdf(x1, mu, f1)
     call rc_pdf(x2, mu, f2)
     call rc_me_lumi(p, f1, f2, res)
     wps = pt*jpt/(4*pi*shad) * jm2/(2*pi) * (2*dmax) * leta &
         * beta/(32*pi**2) * (4*pi)
     w = conv*wps/(2*shat)
     as_run = rc7_alphas(mu)
     out(1, ip) = w*res(0)
     out(2, ip) = w*res(0)*(as_run/alpha_fix)**nqcd
     out(3, ip) = pt
     out(4, ip) = mu
     out(5, ip) = m
     out(6, ip) = w*res(1)
     out(7, ip) = w*res(2)
     out(8, ip) = w*res(3)
     out(9, ip) = w*res(4)
     out(10, ip) = w*res(5)
     out(11, ip) = yv
  end do
end subroutine rc_eval

subroutine rc_alphas(q, a7) bind(C, name='rc_alphas')
  use iso_c_binding
  use rc_mod, only: dp
  implicit none
  real(c_double), value :: q
  real(c_double), intent(out) :: a7
  real(dp) :: rc7_alphas
  external rc7_alphas
  a7 = rc7_alphas(q)
end subroutine rc_alphas

subroutine rc_pdfs(x, q, f) bind(C, name='rc_pdfs')
  use iso_c_binding
  use rc_mod, only: dp
  implicit none
  real(c_double), value :: x, q
  real(c_double), intent(out) :: f(11)
  call rc_pdf(x, q, f)
end subroutine rc_pdfs

subroutine rc_me_point(p, f1, f2, res) bind(C, name='rc_me_point')
  ! Direct access for tests: p(0:3,5), PDFs (-5:5) per beam -> res(0:5)
  use iso_c_binding
  use rc_mod, only: dp
  implicit none
  real(c_double), intent(in) :: p(0:3, 5), f1(-5:5), f2(-5:5)
  real(c_double), intent(out) :: res(0:5)
  call rc_me_lumi(p, f1, f2, res)
end subroutine rc_me_point

subroutine rc_me_batch(n, p, mu, x1, x2, res) bind(C, name='rc_me_batch')
  ! For the independent phase-space check: lab momenta p(0:3,5,n) in the
  ! external order (beam1, beam2, a, b, parton), PDFs at (x1, x2, mu).
  ! res(1:6,n) = luminosity-weighted |M|^2 as rc_me_lumi, fixed alpha_s.
  use iso_c_binding
  use rc_mod, only: dp
  implicit none
  integer(c_int), value :: n
  real(c_double), intent(in) :: p(0:3, 5, n), mu(n), x1(n), x2(n)
  real(c_double), intent(out) :: res(0:5, n)
  real(dp) :: f1(-5:5), f2(-5:5)
  integer :: i
  do i = 1, n
     call rc_pdf(x1(i), mu(i), f1)
     call rc_pdf(x2(i), mu(i), f2)
     call rc_me_lumi(p(:, :, i), f1, f2, res(:, i))
  end do
end subroutine rc_me_batch

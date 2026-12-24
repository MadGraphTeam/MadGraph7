! Continuous, globally ordered first emission. Each Poisson site proposes
! one common point in the radiation cube. Its marks (sectors and real
! flavours) are mutually exclusive, with different possible ordering scales.
! No knowledge of a PDF library, FKS implementation or shower is needed.
module deltar_first
  use iso_fortran_env, only: dp => real64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: proposal, compete, split_real, combine_first, resolution, survival_above, shower_ptorig, continuation_pt

  public :: restoration_profile, smallest_kt

  ! Optional debit of a hard complement only from outcomes at or
  ! below its scale. Offsets are relative to the mean F already in base.
  type, public :: ordered_debit
     real(dp) :: no_emission = 0
     real(dp), allocatable :: emission(:,:)
   contains
     procedure :: reset => reset_debit
     procedure :: add => add_debit
     procedure :: restore => restore_debit
  end type

  type proposal
     real(dp) :: length = 0, coefficient = 0
     ! Optional asymmetric ISR map and the endpoints of the FKS charts.
     real(dp) :: beam_log = 0, xi_min = 0, angle_min = 0
     real(dp) :: beam_band = 0
     real(dp) :: mass_angle = 0
     logical :: evolution_order = .false.
   contains
     procedure :: density
     procedure :: draw
  end type
contains
  ! Optional endpoint profile for the ISR restoration C only. The
  ! proposal, competing marks and both ordinary survival factors stay
  ! unchanged. Integrate 2[log(1/u)+H(1-u)] du/u from x to 1. H=0
  ! for shape 1. The exponent and its slope vanish at t = pt0.
  pure function restoration_profile(t, q0, pt0, alpha, incoming, energy, shape) result(d)
    real(dp), intent(in) :: t, q0, pt0, alpha, energy
    integer, intent(in) :: incoming(:), shape
    real(dp) :: d, colour, x, ell, area, h
    integer :: j
    d = 1
    if (shape == 0 .or. q0 >= pt0 .or. t >= pt0) return
    if (t <= q0) then
       d = 0
       return
    end if
    colour = 0
    do j = 1,size(incoming)
       select case (abs(incoming(j)))
       case (1:6)
          colour = colour+4._dp/3
       case (21)
          colour = colour+3
       end select
    end do
    x = (t-q0)/(pt0-q0)
    ell = -log(x)
    area = ell**2
    if (shape == 2) then
       h = max(0._dp,log(energy/(pt0-q0)))
       area = area+2*h*max(0._dp,ell-(1-x))
    end if
    d = exp(-alpha*colour*area/acos(-1._dp))
  end function

  ! u,v are the generator's radiation random numbers before the FKS map.
  ! On the triangle 2 log(1/u) + log(1/v) < L the density is c/(u v)
  ! per du dv dphi (phi uniform on [0,1]). Its integral is c L^2 / 4.
  ! The backward g -> gg kernel also has a small-z pole. In the
  ! asymmetric chart dz/z = -beam_log dx. Add sites flat in x (not
  ! log x), restricted smoothly to the low transverse scales where the
  ! running PDF ratio can be large. This changes the proposal, and the
  ! screen only where it was active. Both X and Y use the same g.
  pure function collinear_band(self, x, y) result(weight)
    class(proposal), intent(in) :: self
    real(dp), intent(in) :: x, y
    real(dp) :: weight
    weight = 1/(1+y*(2*sinh(0.5_dp*self%beam_log*x)/self%beam_band)**2)
  end function

  pure function density(self, z) result(g)
    class(proposal), intent(in) :: self
    real(dp), intent(in) :: z(3)
    real(dp) :: g, x, y
    g = 0
    if (self%coefficient == 0) return
    if (self%beam_log <= 0) then
       if (z(1)**2*z(2) > exp(-self%length)) g = self%coefficient/(z(1)*z(2))
       return
    end if
    ! The actual charts regulate x = u^2 and y = (1-cos theta)/2.
    ! In the ISR chart 1-xi = exp(-ell*x) and kT/sqrt(s_B) is
    ! 2 sinh(ell*x/2) sqrt(y(1-y)). For massless FSR the Durham
    ! distance in the Born frame is bounded above by sqrt(s_B)*x*sqrt(y).
    ! Outside the proposal, any resolved real is kept in the complement.
    x = self%xi_min + (1-self%xi_min)*z(1)**2
    y = self%angle_min + (1-self%angle_min)*z(2)**2
    if (self%mass_angle > 0) then
       ! For a massive FKS sister q is nonzero at y=0. On the first
       ! branch xi <= x/rat_xi**2 <= 4 x as rat_xi >= 1/2. On the
       ! second branch u >= 1/2 and xi <= 1. In both cases q <= xi Q.
       if (self%evolution_order) then
          ! t^2 = z(1-z) 2 pi.pj <= Ei Ej <= xi Q^2/2 for a
          ! massless emitted parton. The old linear bound on q is
          ! insufficient here, since 1-z need not vanish for soft i.
          if (4*x <= exp(-2*self%length)) return
       else
          if (4*x <= exp(-self%length)) return
       end if
    else
       if (max(x,2*sinh(0.5_dp*self%beam_log*x))*sqrt(y) <= exp(-self%length)) return
    end if
    g = self%coefficient*((1-self%xi_min)*z(1)/x)*((1-self%angle_min)*z(2)/(y+self%mass_angle))
    if (self%beam_band > 0) g = g*(1+self%beam_log*x*collinear_band(self,x,y))
  end function

  subroutine draw(self, uniform, z, n)
    class(proposal), intent(in) :: self
    real(dp), external :: uniform
    real(dp), intent(out) :: z(:,:)
    integer, intent(out) :: n
    real(dp) :: remaining, l, x, y, site(3), ylo
    integer :: channel
    n = 0
    if (self%beam_log > 0) then
       if (.not.(self%xi_min > 0.and.self%xi_min < 1.and.self%angle_min > 0.and.self%angle_min < 1)) &
            error stop 'DeltaR: invalid radiation chart endpoints'
       ! Start with the whole regulated log rectangle and thin cheaply,
       ! before any map, matrix element or PDF needs to be evaluated.
       ! The massive-leg proposal is logarithmic in y + m^2/(4 E^2).
       ! This regularizes only the sampling density, never the matrix element.
       ylo = (self%angle_min+self%mass_angle)/(1+self%mass_angle)
       do channel = 1,merge(2,1,self%beam_band > 0)
          remaining = -self%coefficient*log(ylo)/4
          if (channel == 1) then
             remaining = -remaining*log(self%xi_min)
          else
             remaining = remaining*self%beam_log*(1-self%xi_min)
          end if
          do while (remaining > 0)
             remaining = remaining + log(uniform())
             if (remaining <= 0) exit
             if (channel == 1) then
                x = self%xi_min**uniform()
             else
                x = self%xi_min+(1-self%xi_min)*uniform()
             end if
             y = (1+self%mass_angle)*ylo**uniform()-self%mass_angle
             if (channel == 2) then
                if (uniform() > collinear_band(self,x,y)) cycle
             end if
             site(1) = sqrt(max(0._dp,(x-self%xi_min)/(1-self%xi_min)))
             site(2) = sqrt(max(0._dp,(y-self%angle_min)/(1-self%angle_min)))
             site(3) = 0
             if (self%density(site) <= 0) cycle
             n = n+1
             if (n > size(z,2)) error stop 'DeltaR: Poisson list exceeds available folds'
             site(3) = uniform()
             z(:,n) = site
          end do
       end do
       return
    end if
    remaining = self%coefficient*self%length**2/4
    do while (remaining > 0)
       remaining = remaining + log(uniform())
       if (remaining <= 0) exit
       n = n+1
       ! Never truncate a Poisson tail or silently reject a busy point.
       if (n > size(z,2)) error stop 'DeltaR: Poisson list exceeds available folds'
       l = self%length*sqrt(uniform())
       z(1,n) = exp(-0.5_dp*l*uniform())
       z(2,n) = exp(-l)/z(1,n)**2
       z(3,n) = uniform()
       if (self%density(z(:,n)) <= 0) error stop 'DeltaR: emission proposal outside its support'
    end do
  end subroutine

  ! Beam kT for initial-state radiation and the Durham scale for FSR.
  ! With a massive daughter the four-vector dot product keeps a finite
  ! mass term, including for a vanishing three-momentum.
  pure function resolution(p, i, j, ordering) result(q)
    real(dp), intent(in) :: p(0:,:)
    integer, intent(in) :: i, j
    integer, intent(in), optional :: ordering
    real(dp) :: q, ei, ej, angle
    if (present(ordering)) then
       if (ordering == 1 .or. ordering == 2) then
          q = evolution_pt(p,i,j)
          return
       end if
    end if
    q = norm2(p(1:2,i))
    if (j <= 2) return
    ei = p(0,i)
    ej = p(0,j)
    q = 0
    if (min(ei,ej) <= 0) return
    angle = 1-dot_product(p(1:3,i),p(1:3,j))/(ei*ej)
    q = min(ei,ej)*sqrt(max(0._dp, 2*angle))
  end function

  ! A pure continuation variation. Keep the first-step ordering, matching
  ! subtraction and survival at t. An explicit ISR complement need not
  ! have a shower history on its assigned FKS beam. Bound its next
  ! emission also by the beam transverse momentum of the resolved parton.
  ! Use the real momenta before the optional LHE mass adjustment.
  pure function continuation_pt(p, i, j, ordering, complement, t) result(q)
    real(dp), intent(in) :: p(0:,:), t
    integer, intent(in) :: i, j, ordering
    logical, intent(in) :: complement
    real(dp) :: q
    q = t
    if (ordering == 2 .and. complement .and. j <= 2) q = min(t, norm2(p(1:2,i)))
  end function

  ! Smallest transverse momentum of the light final partons with respect to
  ! the beams and to each other, min(pT_i,pT_j) sqrt(dy^2+dphi^2), similar
  ! to section 4 of arXiv:1303.3922. p(0:4,:) contains the momenta and masses,
  ! status is 1 for final particles. A quark is light for |id| <= flavours.
  ! With fewer than two such partons the result is huge (no limit).
  pure function smallest_kt(p, id, status, flavours) result(q)
    real(dp), intent(in) :: p(0:,:)
    integer, intent(in) :: id(:), status(:), flavours
    real(dp) :: q, pt(size(id)), y(size(id)), dphi
    logical :: light(size(id))
    integer :: i, j
    q = huge(q)
    light = status == 1 .and. (id == 21 .or. (id /= 0 .and. abs(id) <= flavours))
    if (count(light) < 2) return
    do i = 1,size(id)
       if (.not.light(i)) cycle
       pt(i) = hypot(p(1,i), p(2,i))
       q = min(q, pt(i))
       if (q <= 0) return
       y(i) = asinh(p(3,i)/hypot(pt(i), p(4,i)))
       do j = 1,i-1
          if (.not.light(j)) cycle
          dphi = atan2(p(1,i)*p(2,j)-p(2,i)*p(1,j), p(1,i)*p(1,j)+p(2,i)*p(2,j))
          q = min(q, min(pt(i), pt(j))*hypot(y(i)-y(j), dphi))
       end do
    end do
  end function

  ! PYTHIA 8 SimpleShower first step, non-dipole ISR or global FSR.
  ! Input i is the massless FKS parton, j the beam or the sister.
  ! Use invariant energies in the partonic CM. The stored momenta
  ! can be longitudinally boosted. Keep the mass of the FSR sister
  ! both before and after Q -> Qg. Massless q qbar has a gluon parent.
  pure function evolution_pt(p,i,j) result(q)
    real(dp), intent(in) :: p(0:,:)
    integer, intent(in) :: i,j
    real(dp) :: q, t(0:3), s, di, dj, mij, mj2, z, omz, pt, pl, lc
    q = 0
    if (j <= 2) then
       ! For two massless collinear beams, 2 P.pi (2 pj.pi)/s
       ! equals pt**2 + (E_j/E_other)*(E_i-sign(pz_j)*pz_i)**2.
       ! The FKS parton i is massless. Use its transverse momentum
       ! for the small light-cone component in the forward limit.
       if (all(p(1:2,1:2) == 0).and.p(3,1)*p(3,2) < 0.and.minval(p(0,1:2)) > 0.and. &
           all(abs(abs(p(3,1:2))-p(0,1:2)) <= 1.e-10_dp*p(0,1:2))) then
          if (p(0,i) <= 0) return
          pt = norm2(p(1:2,i))
          pl = sign(1._dp,p(3,j))*p(3,i)
          lc = p(0,i)-pl
          if (pl > 0) lc = pt*(pt/(p(0,i)+pl))
          q = hypot(pt, sqrt(p(0,j)/p(0,3-j))*lc)
          return
       end if
    end if
    t = p(0:3,1)+p(0:3,2)
    s = t(0)**2-sum(t(1:3)**2)
    di = t(0)*p(0,i)-dot_product(t(1:3),p(1:3,i))
    mj2 = max(0._dp, p(0,j)**2-sum(p(1:3,j)**2))
    mij = 2*(p(0,i)*p(0,j)-dot_product(p(1:3,i),p(1:3,j)))
    if (mij <= 0.or.di <= 0.or.s <= 0) return
    if (j <= 2) then
       ! 1-z = 2 P.pi/P^2, virtuality = -(pj-pi)^2.
       q = sqrt(2*di/s*mij)
    else
       ! z is the energy fraction after removing the daughter's
       ! mass fraction from the pre-branching invariant. Compute
       ! 1-z independently for a soft gluon.
       dj = t(0)*p(0,j)-dot_product(t(1:3),p(1:3,j))
       if (dj <= 0) return
       if (mj2 < 64*epsilon(1._dp)*p(0,j)**2) mj2 = 0
       omz = (di + mj2*di/mij)/(di+dj)
       z = (dj - mj2*di/mij)/(di+dj)
       q = sqrt(max(0._dp,z*omz*mij))
    end if
  end function

  ! Pythia's lower gluon resolution for a massive Q -> Q g branching.
  ! The caller checks flavours. The daughter's squared mass is used
  ! only here, never to change the evolution variable of a kept mark.
  pure function shower_ptorig(p,i,j) result(pt)
    real(dp), intent(in) :: p(0:,:)
    integer, intent(in) :: i,j
    real(dp) :: pt, mij, mj2
    pt = evolution_pt(p,i,j)
    if (j <= 2) return
    mj2 = max(0._dp,p(0,j)**2-sum(p(1:3,j)**2))
    if (mj2 <= 64*epsilon(1._dp)*p(0,j)**2) return
    mij = 2*(p(0,i)*p(0,j)-dot_product(p(1:3,i),p(1:3,j)))
    if (mij > 0) pt = pt*mij/(mij+mj2)
  end function

  ! Partition the real measure into a singular part and a complementary
  ! hard sample. Return proposed intensities in units of the Born times g.
  ! Rows of a site must be screened TOGETHER for each underlying flavour.
  ! Input weights include the radiation Jacobian. Kernel 0 follows R
  ! in singular limits. Kernels 1 and 2 start from the positive native
  ! counterterm, retaining its dead zones. Kernel 1 caps M at ratio*R.
  ! Kernel 2 keeps M uncapped. Both use min(R,ratio*M) as the real
  ! target. The benchmark combines kernel 2 with the independent
  ! positive rate screen (screen = 1) applied to the whole site.
  ! The running factor always enters the hazard. Optionally leave the
  ! hard difference at its native fixed-order scales.
  ! A positive pt0 regulates the ISR hazard only. Unless project is
  ! requested, return ALL removed real weight in the hard complement.
  ! screen = 0 (unbounded) and 2 (bounded signed) allow signed survival.
  subroutine split_real(born, real_w, mc, q, q0, hard, ratio, running, g, prob, target, remnant, kernel, run_hard, &
       screen, pt0, project, shortfall, unavailable, projected)
    real(dp), intent(in) :: born, real_w(:), mc(:), q(:), q0, hard, ratio, running(:), g
    real(dp), intent(out) :: prob(:), target(:), remnant(:)
    integer, intent(in), optional :: kernel, screen
    logical, intent(in), optional :: run_hard, project
    real(dp), intent(in), optional :: pt0
    real(dp), intent(out), optional :: shortfall, projected(size(q))
    logical, intent(in), optional :: unavailable(size(q))
    real(dp) :: mass, scale, profile, m, native, subtraction(size(q)), regulator, rho, norm
    integer :: i, choice, cap
    logical :: dress, smooth
    cap = 1
    if (present(screen)) cap = screen
    if (cap < 0.or.cap > 2) error stop 'DeltaR: invalid hazard screen'
    if (present(shortfall)) shortfall = 0
    if (present(projected)) projected = 0
    regulator = 0
    if (present(pt0)) regulator = pt0
    if (.not.ieee_is_finite(regulator).or.regulator < 0) error stop 'DeltaR: invalid ISR regulator'
    smooth = .false.
    if (present(project)) smooth = project
    choice = 0
    if (present(kernel)) choice = kernel
    dress = .true.
    if (present(run_hard)) dress = run_hard
    if (choice < 0.or.choice > 2) error stop 'DeltaR: invalid first-emission kernel'
    subtraction = 0
    prob = 0
    target = 0
    remnant = real_w
    if (born <= 0) return
    ! Project unresolved radiation on a passing Born. A failed Born cut
    ! has no such projection and keeps the whole real, including below q0.
    where (q <= q0) remnant = 0
    if (g <= 0) return
    do i = 1,size(q)
       if (real_w(i) <= 0 .or. q(i) <= q0) cycle
       if (choice == 0) then
          profile = 1/(1+(q(i)/hard)**2)
          native = min(1._dp, sqrt(q(i)/hard))
          m = real_w(i) + native*(min(ratio*real_w(i),max(mc(i),real_w(i)/ratio))-real_w(i))
          target(i) = profile*real_w(i)
          subtraction(i) = profile*m
       else
          ! Include G-replacement lines in mc. A signed or inaccessible
          ! history has no positive hazard and stays entirely in F.
          m = max(0._dp,mc(i))
          if (choice == 1) m = min(m,ratio*real_w(i))
          target(i) = min(real_w(i),ratio*m)
          subtraction(i) = m
       end if
       if (regulator > 0) then
          rho = (q(i)/hypot(q(i),regulator))**2
          if (smooth) then
             remnant(i) = (remnant(i)-target(i)) + rho*target(i)
             ! Evaluate 1-rho without cancellation. This removes the
             ! projection before the rate cap, independently of K.
             if (present(projected)) projected(i) = (regulator/hypot(q(i),regulator))**2*target(i)
          end if
          target(i) = rho*target(i)
          subtraction(i) = rho*subtraction(i)
       end if
       ! An unavailable history has no first-emission probability. Leave
       ! the full resolved real in F and omit it from the common screen.
       if (present(unavailable)) then
          if (unavailable(i)) then
             target(i) = 0
             subtraction(i) = 0
             cycle
          end if
       end if
       if (.not.(running(i) > 0.and.ieee_is_finite(running(i)))) error stop 'DeltaR: invalid evolution factor'
       prob(i) = subtraction(i)*running(i)
    end do
    mass = sum(prob)
    if (mass == 0) return
    norm = born*g
    scale = 1
    if (cap > 0) then
       scale = min(1._dp,cap*norm/mass)
       norm = max(norm,mass/cap)
    end if
    if (present(shortfall)) shortfall = (1-scale)*mass
    remnant = remnant-scale*target
    prob = prob/norm
    if (dress) then
       target = target*running/norm
    else
       ! target - prob = d (R_s - M)/(b g), while prob = d L M/(b g).
       ! Evaluating the difference before dividing avoids loss of
       ! precision in the soft limit and makes R_s = M an exact null.
       target = prob + (target-subtraction)/norm
    end if
  end subroutine

  ! An independent X point has no self-site to exclude. Veto every
  ! strictly harder mark, summing within each mutually exclusive site.
  pure function survival_above(cut, q, k, screen) result(probability)
    real(dp), intent(in) :: cut, q(:,:), k(:,:)
    integer, intent(in), optional :: screen
    logical :: signed
    real(dp) :: probability, total
    integer :: p
    signed = .false.
    if (present(screen)) signed = screen /= 1
    probability = 1
    do p = 1,size(k,2)
       total = sum(k(:,p),mask=q(:,p)>cut)
       if (.not.signed) total = min(1._dp,total)
       probability = probability*(1-total)
    end do
  end function

  subroutine reset_debit(self, nmark, nsite)
    class(ordered_debit), intent(out) :: self
    integer, intent(in) :: nmark, nsite
    allocate(self%emission(nmark,nsite), source=0._dp)
  end subroutine

  ! For each list, P(empty) + P(first scale <= cut) = survival_above(cut).
  ! The strict comparison in survival_above fixes the convention for ties.
  ! The two lists share the mean credited F, including any signed survival.
  subroutine add_debit(self, q, cut, raw, credited)
    class(ordered_debit), intent(inout) :: self
    real(dp), intent(in) :: q(:,:), cut, raw, credited
    self%no_emission = self%no_emission+(credited-raw)
    self%emission = self%emission+merge(credited-raw,credited,q<=cut)
  end subroutine

  ! Restore a resolved ISR term C at the original real point. Conditional
  ! on the other list, debit C times its survival from the empty outcome
  ! and each outcome no harder than cut. P(q <= cut) = E on each list.
  ! Thus both lists pay the same C*E1*E2 before the factor of one half.
  subroutine restore_debit(self, q, edge, cut, raw, e1, e2, credit, half_diff)
    class(ordered_debit), intent(inout) :: self
    real(dp), intent(in) :: q(:,:), cut, raw, e1, e2
    integer, intent(in) :: edge
    real(dp), intent(out) :: credit
    real(dp), intent(inout) :: half_diff
    real(dp) :: diff
    credit = raw*e1*e2
    diff = 0.5_dp*raw*(e1-e2)
    call self%add(q,cut,0.5_dp*raw*(e1+e2),credit)
    ! half_diff supplies opposite shifts for the two lists. Cancel
    ! them for all outcomes harder than the restored real point.
    half_diff = half_diff+diff
    where (q(:,:edge) > cut) self%emission(:,:edge) = self%emission(:,:edge)-diff
    where (q(:,edge+1:) > cut) self%emission(:,edge+1:) = self%emission(:,edge+1:)+diff
  end subroutine

  ! Conditional survival against every OTHER site in the same list.
  ! Summing mutually exclusive marks precedes multiplying independent
  ! sites. For equal scales the smaller site index wins deterministically.
  subroutine compete(q, k, survive, empty, screen)
    integer, intent(in), optional :: screen
    real(dp), intent(in) :: q(:,:), k(:,:)
    real(dp), intent(out) :: survive(:,:), empty
    integer :: a, p, i, j, n, cap
    real(dp) :: veto, remaining(size(k,2)), error
    n = size(k,2)
    cap = 1
    if (present(screen)) cap = screen
    if (cap < 0.or.cap > 2) error stop 'DeltaR: invalid hazard screen'
    if (any(k < 0).or..not.all(ieee_is_finite(k))) error stop 'DeltaR: invalid proposal probability'
    remaining = 1-sum(k,dim=1)
    if (cap > 0.and.any(remaining < (1-cap)-1.e-12_dp)) error stop 'DeltaR: invalid total rate at a Poisson site'
    ! Signed thinning is the Poisson product estimator. Replacing a
    ! negative factor by zero would silently change the exponent.
    if (cap == 1) remaining = max(0._dp,remaining)
    empty = product(remaining)
    survive = 0
    do p = 1,n
       do i = 1,size(k,1)
          if (k(i,p) == 0) cycle
          remaining = 1
          do a = 1,n
             if (a == p) cycle
             veto = 0
             do j = 1,size(k,1)
                if (q(j,a) > q(i,p).or.(q(j,a) == q(i,p).and.a < p)) veto = veto+k(j,a)
             end do
             remaining(a) = 1-veto
             if (cap == 1) remaining(a) = max(0._dp,remaining(a))
          end do
          survive(i,p) = product(remaining)
       end do
    end do
    error = empty + sum(survive*k) - 1
    if (.not.ieee_is_finite(error).or.abs(error) > 1.e-10_dp*max(1._dp,abs(empty),sum(abs(survive*k)))) &
         error stop 'DeltaR: first-step unitarity'
  end subroutine

  ! Given TWO independent lists at one Born, use the complementary
  ! hard integral of one as the debit in the S weight of the other.
  ! Input k = K/g, target - k = H*/(Pi b g), base = NLO_X - (F1+F2)/2.
  ! With a crossed complement, half_diff = (F1-F2)/2 makes the base
  ! for list l use only the opposite list for F. For an ordered debit
  ! this term is absent. Further crossed corrections can use half_diff
  ! in either case.
  ! The only output measures are W and W0 (plus the mean F at the caller).
  subroutine combine_first(born, base, last, q, k, target, w, w0, h, empty, debit, half_diff, screen, signed_loss, ordered)
    type(ordered_debit), intent(in), optional :: ordered
    integer, intent(in), optional :: screen
    real(dp), intent(out), optional :: signed_loss
    real(dp), intent(in) :: born, base, q(:,:), k(:,:), target(:,:)
    integer, intent(in) :: last(0:2)
    real(dp), intent(out) :: w(:,:), w0, h(:,:), empty(2), debit(2)
    real(dp), intent(in), optional :: half_diff
    real(dp) :: survival(size(k,1),size(k,2)), a, norm, delta
    integer :: l, i, j
    logical :: by_scale
    by_scale = .false.
    if (present(ordered)) by_scale = allocated(ordered%emission)
    if (by_scale) then
       if (any(shape(ordered%emission) /= shape(k))) error stop 'DeltaR: invalid ordered debit size'
    end if
    if (last(0) /= 0.or.last(1) < 0.or.last(1) > last(2).or.last(2) /= size(k,2)) &
         error stop 'DeltaR: invalid first-emission list sizes'
    do l = 1,2
       i = last(l-1)+1
       j = last(l)
       call compete(q(:,i:j), k(:,i:j), survival(:,i:j), empty(l), screen)
       h(:,i:j) = born*survival(:,i:j)*(target(:,i:j)-k(:,i:j))
       debit(l) = sum(h(:,i:j))
    end do
    w0 = 0
    delta = 0
    if (present(half_diff)) delta = half_diff
    do l = 1,2
       i = last(l-1)+1
       j = last(l)
       a = base-debit(3-l)+merge(delta,-delta,l==1)
       ! H + first S emission, added at identical kinematics BEFORE abs.
       if (by_scale) then
          w(:,i:j) = 0.5_dp*(h(:,i:j)+survival(:,i:j)*k(:,i:j)*(a+ordered%emission(:,i:j)))
          w0 = w0+0.5_dp*empty(l)*(a+ordered%no_emission)
       else
          w(:,i:j) = 0.5_dp*(h(:,i:j)+survival(:,i:j)*k(:,i:j)*a)
          w0 = w0+0.5_dp*empty(l)*a
       end if
    end do
    if (present(signed_loss)) signed_loss = sum(max(-w,0._dp),mask=survival < 0)
    norm = max(abs(born),abs(base),abs(delta),sum(abs(h)),sum(abs(w)),abs(w0),tiny(1._dp))
    if (.not.ieee_is_finite(w0).or..not.all(ieee_is_finite(w)).or. &
        abs(w0+sum(w)-base) > 1.e-10_dp*norm) error stop 'DeltaR: first-emission sum rule'
  end subroutine
end module

! Rao-Blackwellised (label-averaged) first emission for the D2 path of
! deltar_local: screen=1, ordered=.false., sudakov_remnant=.true.,
! isr_restore on or off, shared folding arbitrary (sigma may be zero).
!
! The two iid Poisson lists of one Born are re-expressed as their union U
! (per leg a Poisson process of intensity 2g) plus independent fair-coin
! labels per WHOLE site. Every event weight of local_combine is replaced
! by its exact conditional expectation over the 2^n labelings given U and
! X. The conditioning forgets both the labels and the site draw order.
! Only weights change. Different sites tie with probability zero in the
! continuous law. The same fold order breaks ties for all labelings. Since E[E[w|U]] = E[w] the estimator is unbiased, and
! |E[w|U]| <= E[|w| |U] event by event.
!
! Notation (union sites s=1..n in fold order; marks (a,s) with scale q,
! hazard k = K/(b g), strength y). Key order: (a,s) is harder than (b,r),
! r /= s, iff q(a,s) > q(b,r) or (q equal and s < r). This is the compete
! tie rule; a labeling keeps the global order on each list.
!   H_s(a,p)   = sum of k(j,s) over marks of s harder than (a,p)
!   alpha_s(ap)= max(0, 1-H_s(a,p))        (compete, screen 1)
!   beta_s(c)  = 1-min(1, sum_{q(j,s)>c} k) (survival_above, screen 1)
!   eps_s      = max(0, 1-sum_j k(j,s))     (empty)
! Conditional on p in list 1 (the other case is its mirror image):
!   E[S]           = prod_{s/=p} (1+alpha_s)/2
!   E[S v_2(c)]    = prod_{s/=p} (alpha_s+beta_s(c))/2
!   E[S sh_2]      = E[S] sum_{s/=p} sigma_s/(1+alpha_s)
!   E[S S2(b,r)]   = 1/2 prod_{s/=p,r} (alpha_s(ap)+alpha_s(rb))/2
!   E[e1 e2]       = prod_s beta_s(c)  (label invariant)
! Per draw, sum(w)+w0+sum(fin) = base0 + sum(sigma)/2 exactly as before.
module deltar_label
  use iso_fortran_env, only: dp => real64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: label_average

  ! Product of nonnegative factors with a count of exact zeros, so that
  ! one factor can be removed exactly; the binary exponent is kept apart
  ! to avoid underflow in long products of small survival factors.
  type :: zprod
     real(dp) :: v = 1
     integer :: z = 0, e = 0
  end type
  integer, parameter :: shift = 400
contains
  pure subroutine zmul(p, f)
    type(zprod), intent(inout) :: p
    real(dp), intent(in) :: f
    if (f == 0) then
       p%z = p%z+1
    else
       p%v = p%v*f
       if (p%v < scale(1._dp,-shift)) then
          p%v = scale(p%v,shift)
          p%e = p%e-shift
       end if
    end if
  end subroutine

  pure subroutine zdiv(p, f)
    type(zprod), intent(inout) :: p
    real(dp), intent(in) :: f
    if (f == 0) then
       p%z = p%z-1
    else
       p%v = p%v/f
       if (p%v > scale(1._dp,shift)) then
          p%v = scale(p%v,-shift)
          p%e = p%e+shift
       end if
    end if
  end subroutine

  ! Product with one present factor f removed.
  pure function zexcl(p, f) result(x)
    type(zprod), intent(in) :: p
    real(dp), intent(in) :: f
    real(dp) :: x
    x = 0
    if (f == 0) then
       if (p%z == 1) x = scale(p%v,p%e)
    else if (p%z == 0) then
       x = scale(p%v/f,p%e)
    end if
  end function

  ! born  : Born of this projected flavour (b in K/(b g))
  ! base0 : nlo(ib)+shift (X part of the anchor, before any F, C, debit)
  ! q,k,y : (na, n) union site marks in fold order (y = strength)
  ! sigma : (n) shared estimate deposit*a*u/g of each site (0 without sharing)
  ! cut,fraw,craw : (nc) X rows: resolution, raw complement F, projected C
  ! w(na,n), w0, fin(nc) : label-averaged radiative, empty and X weights.
  ! Optional mean_empty = E[empty_l], mean_h = E[h] (diagnostics).
  subroutine label_average(born, base0, q, k, y, sigma, cut, fraw, craw, w, w0, fin, mean_empty, mean_h, empty_debit)
    real(dp), intent(in) :: born, base0, q(:,:), k(:,:), y(:,:), sigma(:), cut(:), fraw(:), craw(:)
    real(dp), intent(out) :: w(:,:), w0, fin(:)
    real(dp), intent(out), optional :: mean_empty, mean_h(:,:), empty_debit
    real(dp) :: corr
    integer :: na, n, nc, nm, i, ii, a, p, s, c
    integer, allocatable :: ma(:), ms(:), order(:)
    real(dp), allocatable :: h(:), al(:), be(:,:), ep(:), pf(:), fix(:)
    type(zprod), allocatable :: pc(:)
    type(zprod) :: p1
    real(dp) :: e0, tsig, t, pi1, x, norm
    na = size(k,1)
    n = size(k,2)
    nc = size(cut)
    if (any(shape(q) /= shape(k)).or.any(shape(y) /= shape(k)).or.any(shape(w) /= shape(k)).or. &
        size(sigma) /= n.or.size(fraw) /= nc.or.size(craw) /= nc.or.size(fin) /= nc) &
        error stop 'DeltaR label: inconsistent sizes'
    if (present(mean_h)) then
       if (any(shape(mean_h) /= shape(k))) error stop 'DeltaR label: incorrect hard remainder shape'
    end if
    if (any(k < 0).or..not.all(ieee_is_finite(k)).or.any(sum(k,dim=1) > 1+1.e-12_dp)) &
        error stop 'DeltaR label: invalid proposal probability'
    w = 0
    if (present(mean_h)) mean_h = 0
    ! Active marks, hardest first. compete gives survival 0, hence h = 0,
    ! to a mark with k = 0: it carries no event and no debit.
    nm = count(k /= 0)
    allocate(ma(nm), ms(nm), order(nm))
    i = 0
    do s = 1,n
       do a = 1,na
          if (k(a,s) == 0) cycle
          i = i+1
          ma(i) = a
          ms(i) = s
       end do
    end do
    call sort_marks(q, ma, ms, order)
    ! Opposite-list survival above each X cut, and the empty factors.
    allocate(be(n,nc), ep(n))
    do c = 1,nc
       do s = 1,n
          be(s,c) = 1-min(1._dp, sum(k(:,s), mask=q(:,s) > cut(c)))
       end do
    end do
    do s = 1,n
       ep(s) = max(0._dp, 1-sum(k(:,s)))
    end do
    ! X events: 1/2 F (v1+v2) + C e1 e2.
    do c = 1,nc
       fin(c) = fraw(c)*product(0.5_dp*(1+be(:,c))) + craw(c)*product(be(:,c))
    end do
    ! Empty (S0) event: E[empty_1 A_1(-inf)], both halves together.
    e0 = product(0.5_dp*(1+ep))
    corr = 0
    w0 = base0*e0 + e0*sum(sigma/(1+ep))
    do c = 1,nc
       t = product(0.5_dp*(ep+be(:,c)))
       w0 = w0 - (fraw(c)+craw(c))*t
       ! The empty-event audit also averages E[empty * no_emission].
       ! eps_1*v_1 uses the same list twice, eps_1*v_2 opposite lists.
       if (craw(c) /= 0) corr = corr+craw(c)*(e0*product(be(:,c)) &
            -0.5_dp*(product(0.5_dp*(1+ep*be(:,c)))+t))
    end do
    if (present(empty_debit)) empty_debit = corr
    allocate(h(n), al(n), fix(n))
    w0 = w0 - opposite_debit(0, ep)
    if (present(mean_empty)) mean_empty = e0
    ! Radiative events. Sweep marks hardest first: h holds, for every
    ! site, the hazard of its marks strictly harder than the current one.
    allocate(pc(nc), pf(nc))
    h = 0
    al = 1
    p1 = zprod()
    do s = 1,n
       call zmul(p1, 1._dp)
    end do
    tsig = sum(sigma*0.5_dp)
    do c = 1,nc
       pc(c) = zprod()
       do s = 1,n
          call zmul(pc(c), 0.5_dp*(1+be(s,c)))
       end do
    end do
    do ii = 1,nm
       i = order(ii)
       a = ma(i)
       p = ms(i)
       pi1 = zexcl(p1, 0.5_dp*(1+al(p)))
       t = born*(y(a,p)-k(a,p))*pi1
       if (present(mean_h)) mean_h(a,p) = t
       if (k(a,p) /= 0) then
          x = base0*pi1 + pi1*(tsig-sigma(p)/(1+al(p)))
          do c = 1,nc
             pf(c) = zexcl(pc(c), 0.5_dp*(al(p)+be(p,c)))
             x = x - (fraw(c)+merge(craw(c),0._dp,q(a,p) <= cut(c)))*pf(c)
          end do
          fix = al
          x = x - opposite_debit(p, fix)
          t = t + k(a,p)*x
       end if
       w(a,p) = 0.5_dp*t
       ! Mark (a,p) now vetoes everything softer at other sites.
       if (k(a,p) /= 0) then
          call zdiv(p1, 0.5_dp*(1+al(p)))
          do c = 1,nc
             call zdiv(pc(c), 0.5_dp*(al(p)+be(p,c)))
          end do
          tsig = tsig - sigma(p)/(1+al(p))
          h(p) = h(p)+k(a,p)
          al(p) = max(0._dp, 1-h(p))
          call zmul(p1, 0.5_dp*(1+al(p)))
          do c = 1,nc
             call zmul(pc(c), 0.5_dp*(al(p)+be(p,c)))
          end do
          tsig = tsig + sigma(p)/(1+al(p))
       end if
    end do
    norm = max(abs(base0),abs(w0),sum(abs(w)),sum(abs(fin)),sum(abs(sigma)), &
               sum(abs(fraw)),sum(abs(craw)),tiny(1._dp))
    if (.not.ieee_is_finite(w0).or..not.all(ieee_is_finite(w)).or..not.all(ieee_is_finite(fin))) &
         error stop 'DeltaR label: non-finite weight'
    if (abs(w0+sum(w)+sum(fin)-base0-0.5_dp*sum(sigma)) > 1.e-10_dp*norm) &
         error stop 'DeltaR label: sum rule'
  contains
    ! E[S_1(event) * debit_2] for an event of site p (p=0: empty event)
    ! whose own-list survival factor at site s is fixed(s). The debit of
    ! list 2 is born * sum over its marks of S_2 (y-k). Sweep the marks
    ! (b,r) hardest first with a zero-safe product over s /= p, r.
    function opposite_debit(p, fixed) result(total)
      integer, intent(in) :: p
      real(dp), intent(in) :: fixed(:)
      real(dp) :: total, hin(size(fixed)), ain(size(fixed)), f
      type(zprod) :: z
      integer :: jj, j, bb, rr
      total = 0
      hin = 0
      ain = 1
      z = zprod()
      do rr = 1,n
         if (rr /= p) call zmul(z, 0.5_dp*(fixed(rr)+1))
      end do
      do jj = 1,nm
         j = order(jj)
         bb = ma(j)
         rr = ms(j)
         if (rr == p) cycle
         f = 0.5_dp*(fixed(rr)+ain(rr))
         if (y(bb,rr) /= k(bb,rr)) total = total + 0.5_dp*born*(y(bb,rr)-k(bb,rr))*zexcl(z, f)
         if (k(bb,rr) /= 0) then
            call zdiv(z, f)
            hin(rr) = hin(rr)+k(bb,rr)
            ain(rr) = max(0._dp, 1-hin(rr))
            call zmul(z, 0.5_dp*(fixed(rr)+ain(rr)))
         end if
      end do
    end function
  end subroutine

  ! Hardest first: larger q, then smaller site. Insertion into a merge
  ! sort keeps it O(m log m) and stable.
  subroutine sort_marks(q, ma, ms, order)
    real(dp), intent(in) :: q(:,:)
    integer, intent(in) :: ma(:), ms(:)
    integer, intent(out) :: order(:)
    integer :: tmp(size(order)), i
    order = [(i, i=1,size(order))]
    call msort(1, size(order))
  contains
    logical function harder(i, j)
      integer, intent(in) :: i, j
      harder = q(ma(i),ms(i)) > q(ma(j),ms(j)) .or. &
           (q(ma(i),ms(i)) == q(ma(j),ms(j)) .and. ms(i) < ms(j))
    end function
    recursive subroutine msort(lo, hi)
      integer, intent(in) :: lo, hi
      integer :: mid, i, j, o
      if (hi <= lo) return
      mid = (lo+hi)/2
      call msort(lo, mid)
      call msort(mid+1, hi)
      i = lo
      j = mid+1
      o = lo
      do while (i <= mid .or. j <= hi)
         if (j > hi) then
            tmp(o) = order(i); i = i+1
         else if (i > mid) then
            tmp(o) = order(j); j = j+1
         else if (harder(order(j), order(i))) then
            tmp(o) = order(j); j = j+1
         else
            tmp(o) = order(i); i = i+1
         end if
         o = o+1
      end do
      order(lo:hi) = tmp(lo:hi)
    end subroutine
  end subroutine
end module

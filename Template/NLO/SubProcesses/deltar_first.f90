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

  public :: restoration_profile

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
  ! counterterm, retaining its dead zones. Kernel 2 removes the upper
  ! bound on M/R to diagnose oversubtraction and large signed weights.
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

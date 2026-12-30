! First emission of MC@NLO-rho (deltar_mode=3).
! S. Frixione and V. Hirschi, arXiv:2612.46139. Equation numbers are those
! of this paper (version 1).
!
! At a fixed Born B the first emission has the rate
!    Gamma = a lambda M/B,   a = kappa omega,
! Eqs. (7.18) to (7.22), where M is the MC counterterm, q the scale of the
! emission, omega = q^2/(q^2+pT0^2) for ISR and 1 for FSR, lambda the ratio
! of the coupling and parton densities at q to those in M, and kappa <= 1
! the largest factor for which the total rate does not exceed the density
! g of the sites below. The Sudakov factor is
!    Delta(t) = exp( - int_{q>t} Gamma ),  Eq. (7.23).
! The code never evaluates this exponential. A Poisson list of radiation
! sites with density g and the acceptance probability Gamma/g of each
! site gives it on average (thinning). Two independent lists are used,
! because the weights contain products of two Sudakov factors:
!    S0   no emission above the resolution scale q0,
!    W    the hardest emission of a list, Eq. (7.24),
!    F    the rest of the real emission, times Delta(q), Eq. (7.25).
! The S weight is NLO minus F, Eq. (7.26), so that the sum of the three is
! the NLO weight for every draw.
!
! A site is one point of the radiation cube. Its marks are the FKS sectors
! and real flavours at this point. They exclude each other and may have
! different scales.
module deltar_first
  use iso_fortran_env, only: dp => real64
  use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
  implicit none
  private
  public :: proposal, compete, split_real, combine_first, resolution, survival_above, shower_ptorig, continuation_pt
  public :: restoration_profile, smallest_kt

  ! Subtraction of F from the S weights, separately for the empty event
  ! and for each mark. Offsets are relative to the mean F in base.
  type, public :: ordered_debit
     real(dp) :: no_emission = 0
     real(dp), allocatable :: emission(:,:)
   contains
     procedure :: reset => reset_debit
     procedure :: add => add_debit
     procedure :: restore => restore_debit
  end type

  ! Density g of the sites of one Born leg.
  type proposal
     ! length = log(sqrt(s)/q0), coefficient = strength of the density.
     real(dp) :: length = 0, coefficient = 0
     ! Logarithm of the ISR map and lower limits of the FKS variables.
     real(dp) :: beam_log = 0, xi_min = 0, angle_min = 0
     ! Width of the additional sites at small z (0 = none).
     real(dp) :: beam_band = 0
     ! (m/(2E))^2 of a massive leg.
     real(dp) :: mass_angle = 0
     ! .true. for deltar_ordering 1 and 2.
     logical :: evolution_order = .false.
   contains
     procedure :: density
     procedure :: draw
  end type
contains
  ! Profile psi of the restored ISR term, Eq. (7.33):
  !    psi = exp[ -alpha C/pi (l^2 + 2 H max(0, l-(1-x))) ],
  ! x = (t-q0)/(pt0-q0), l = log(1/x), C = sum of the colour factors of
  ! the incoming partons. H = log(energy/(pt0-q0)) for shape 2, H = 0
  ! for shape 1. psi and its slope are continuous at t = pt0.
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

  ! The splitting g -> gg of the initial state also has a pole at small
  ! z, with dz/z = -beam_log dx. Additional sites flat in x cover it. They
  ! are restricted smoothly to low transverse momenta, where the ratio of
  ! the parton densities can be large.
  pure function collinear_band(self, x, y) result(weight)
    class(proposal), intent(in) :: self
    real(dp), intent(in) :: x, y
    real(dp) :: weight
    weight = 1/(1+y*(2*sinh(0.5_dp*self%beam_log*x)/self%beam_band)**2)
  end function

  ! Density g(z) of the sites per dz1 dz2 dz3, where z are the random
  ! numbers of the radiation before the FKS map. Without a map (beam_log=0)
  ! g = c/(z1 z2) for 2 log(1/z1) + log(1/z2) < L, with integral c L^2/4.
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
    ! The FKS maps use x = z1^2 and y = (1-cos theta)/2 = z2^2 with lower
    ! cutoffs. In the ISR map 1-xi = exp(-ell*x) and kT/sqrt(s) is
    ! 2 sinh(ell*x/2) sqrt(y(1-y)). For massless FSR the Durham distance is
    ! at most sqrt(s)*x*sqrt(y). There are no sites where these bounds are
    ! below q0. Resolved real emission without a site stays in F.
    x = self%xi_min + (1-self%xi_min)*z(1)**2
    y = self%angle_min + (1-self%angle_min)*z(2)**2
    if (self%mass_angle > 0) then
       ! For a massive emitter q does not vanish at y=0, but xi <= 4 x.
       if (self%evolution_order) then
          ! q^2 = z(1-z) 2 pi.pj <= Ei Ej <= xi s/2.
          if (4*x <= exp(-2*self%length)) return
       else
          ! q <= xi sqrt(s).
          if (4*x <= exp(-self%length)) return
       end if
    else
       if (max(x,2*sinh(0.5_dp*self%beam_log*x))*sqrt(y) <= exp(-self%length)) return
    end if
    g = self%coefficient*((1-self%xi_min)*z(1)/x)*((1-self%angle_min)*z(2)/(y+self%mass_angle))
    if (self%beam_band > 0) g = g*(1+self%beam_log*x*collinear_band(self,x,y))
  end function

  ! Draw a Poisson list of n sites with density g.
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
            error stop 'deltar_mode=3: invalid limits of the radiation map'
       ! Draw in the whole logarithmic rectangle above the cutoffs and drop
       ! the sites outside the support of g. The density of a massive leg
       ! is logarithmic in y + m^2/(4 E^2). Channel 2 adds the sites at
       ! small z.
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
             if (n > size(z,2)) error stop &
                  'deltar_mode=3: too many radiation sites, use fewer folds or a smaller deltar_density'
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
       if (n > size(z,2)) error stop &
            'deltar_mode=3: too many radiation sites, use fewer folds or a smaller deltar_density'
       l = self%length*sqrt(uniform())
       z(1,n) = exp(-0.5_dp*l*uniform())
       z(2,n) = exp(-l)/z(1,n)**2
       z(3,n) = uniform()
       if (self%density(z(:,n)) <= 0) error stop 'deltar_mode=3: radiation site outside its support'
    end do
  end subroutine

  ! Scale q of the emission of the FKS parton i from j. Ordering 0: pT with
  ! respect to the beam for ISR and the Durham distance for FSR. Ordering 1
  ! and 2: evolution_pt.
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

  ! Start of the shower after an emission at scale t, Eq. (7.34). It is t,
  ! except for ISR in F (complement) with ordering 2, where the transverse
  ! momentum of the emitted parton is an additional upper limit.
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

  ! Evolution pT of the simple shower of PYTHIA 8 for global recoil,
  !    ISR: q^2 = (1-z) Q^2,   FSR: q^2 = z(1-z) Q^2,
  ! with the virtuality Q^2 and the momentum fraction z of the branching.
  ! i is the massless FKS parton, j the beam or the other daughter. The
  ! momenta may be boosted along the beam.
  pure function evolution_pt(p,i,j) result(q)
    real(dp), intent(in) :: p(0:,:)
    integer, intent(in) :: i,j
    real(dp) :: q, t(0:3), s, di, dj, mij, mj2, z, omz, pt, pl, lc
    q = 0
    if (j <= 2) then
       ! For two massless collinear beams, 2 P.pi (2 pj.pi)/s
       ! equals pt**2 + (E_j/E_other)*(E_i-sign(pz_j)*pz_i)**2.
       ! In the forward limit compute the small light-cone component from
       ! the transverse momentum.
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
       ! z is the energy fraction without the part due to the mass of the
       ! daughter. Compute 1-z directly for a soft gluon.
       dj = t(0)*p(0,j)-dot_product(t(1:3),p(1:3,j))
       if (dj <= 0) return
       if (mj2 < 64*epsilon(1._dp)*p(0,j)**2) mj2 = 0
       omz = (di + mj2*di/mij)/(di+dj)
       z = (dj - mj2*di/mij)/(di+dj)
       q = sqrt(max(0._dp,z*omz*mij))
    end if
  end function

  ! The pT that PYTHIA compares with its lower cutoff in the branching
  ! Q -> Q g of a massive quark (deltar_fsr_ptmin). The caller checks the
  ! flavours.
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

  ! Split the real emission R (real_w) at one site into the part that is
  ! showered from the first emission and the rest F (remnant):
  !    Rbar = min(R, r M),   F = R - a Rbar,   a = kappa omega.
  ! All weights contain the radiation Jacobian. Return for each mark the
  ! probability prob = Gamma/g and the strength target, such that
  !    target - prob = a (Rbar - M)/(B g)
  ! is the finite difference of real emission and counterterm in W.
  ! kernel (deltar_kernel) 2: M is the positive MC counterterm. 1: M is
  ! at most r R. 0: a function that follows R in the singular limits.
  ! run_hard: apply lambda (running) also to the finite difference.
  ! screen (deltar_screen) 1: kappa limits the sum of prob over the marks
  ! to one. 2: to two. 0: kappa=1, no limit. project: put the part
  ! (1-omega) Rbar removed by pt0 into projected and not into F.
  subroutine split_real(born, real_w, mc, q, q0, hard, ratio, running, g, prob, target, remnant, kernel, run_hard, &
       screen, pt0, project, unavailable, projected)
    real(dp), intent(in) :: born, real_w(:), mc(:), q(:), q0, hard, ratio, running(:), g
    real(dp), intent(out) :: prob(:), target(:), remnant(:)
    integer, intent(in), optional :: kernel, screen
    logical, intent(in), optional :: run_hard, project
    real(dp), intent(in), optional :: pt0
    real(dp), intent(out), optional :: projected(size(q))
    logical, intent(in), optional :: unavailable(size(q))
    real(dp) :: mass, scale, profile, m, native, subtraction(size(q)), regulator, rho, norm
    integer :: i, choice, cap
    logical :: dress, smooth
    cap = 1
    if (present(screen)) cap = screen
    if (cap < 0.or.cap > 2) error stop 'invalid deltar_screen'
    if (present(projected)) projected = 0
    regulator = 0
    if (present(pt0)) regulator = pt0
    if (.not.ieee_is_finite(regulator).or.regulator < 0) error stop 'invalid deltar_pt0'
    smooth = .false.
    if (present(project)) smooth = project
    choice = 0
    if (present(kernel)) choice = kernel
    dress = .true.
    if (present(run_hard)) dress = run_hard
    if (choice < 0.or.choice > 2) error stop 'invalid deltar_kernel'
    subtraction = 0
    prob = 0
    target = 0
    remnant = real_w
    if (born <= 0) return
    ! Radiation below q0 is projected onto the Born. If the Born fails the
    ! cuts there is no projection and the whole real emission stays in F.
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
          ! A mark with a negative or vanishing counterterm has no rate and
          ! stays in F.
          m = max(0._dp,mc(i))
          if (choice == 1) m = min(m,ratio*real_w(i))
          target(i) = min(real_w(i),ratio*m)
          subtraction(i) = m
       end if
       if (regulator > 0) then
          rho = (q(i)/hypot(q(i),regulator))**2
          if (smooth) then
             remnant(i) = (remnant(i)-target(i)) + rho*target(i)
             ! 1-rho = pt0^2/(q^2+pt0^2), without cancellation.
             if (present(projected)) projected(i) = (regulator/hypot(q(i),regulator))**2*target(i)
          end if
          target(i) = rho*target(i)
          subtraction(i) = rho*subtraction(i)
       end if
       ! No first emission of this kind in the shower: all of it is in F.
       if (present(unavailable)) then
          if (unavailable(i)) then
             target(i) = 0
             subtraction(i) = 0
             cycle
          end if
       end if
       if (.not.(running(i) > 0.and.ieee_is_finite(running(i)))) error stop &
            'deltar_running: invalid ratio of couplings or parton densities'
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
    remnant = remnant-scale*target
    prob = prob/norm
    if (dress) then
       target = target*running/norm
    else
       ! Take the difference before dividing: this keeps the precision in
       ! the soft limit and gives exactly zero for Rbar = M.
       target = prob + (target-subtraction)/norm
    end if
  end subroutine

  ! Estimate of Delta(cut) from a list q, k: no accepted mark above cut.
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

  ! Subtract a term F at scale cut only from the outcomes at or below this
  ! scale. For each list, P(empty) + P(first scale <= cut) equals
  ! survival_above(cut). raw is F without, credited with this factor.
  subroutine add_debit(self, q, cut, raw, credited)
    class(ordered_debit), intent(inout) :: self
    real(dp), intent(in) :: q(:,:), cut, raw, credited
    self%no_emission = self%no_emission+(credited-raw)
    self%emission = self%emission+merge(credited-raw,credited,q<=cut)
  end subroutine

  ! Restored ISR term C (raw) at scale cut, Eqs. (7.30) to (7.32). The real
  ! event gets the weight C*E1*E2, where E1 and E2 are the estimates of
  ! Delta(cut) from the two lists. Each list subtracts C times the survival
  ! of the other list from its outcomes at or below cut.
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
    ! half_diff shifts the two lists in opposite directions. Undo this for
    ! the outcomes above cut.
    half_diff = half_diff+diff
    where (q(:,:edge) > cut) self%emission(:,:edge) = self%emission(:,:edge)-diff
    where (q(:,edge+1:) > cut) self%emission(:,edge+1:) = self%emission(:,edge+1:)+diff
  end subroutine

  ! For each mark the probability that no other site of its list has an
  ! accepted mark at a higher scale: the marks of a site add, the sites
  ! multiply. For equal scales the lower site index is the harder one.
  ! empty is the probability that no mark of the list is accepted.
  subroutine compete(q, k, survive, empty, screen)
    integer, intent(in), optional :: screen
    real(dp), intent(in) :: q(:,:), k(:,:)
    real(dp), intent(out) :: survive(:,:), empty
    integer :: a, p, i, j, n, cap
    real(dp) :: veto, remaining(size(k,2)), error
    n = size(k,2)
    cap = 1
    if (present(screen)) cap = screen
    if (cap < 0.or.cap > 2) error stop 'invalid deltar_screen'
    if (any(k < 0).or..not.all(ieee_is_finite(k))) error stop 'deltar_mode=3: invalid emission probability'
    remaining = 1-sum(k,dim=1)
    if (cap > 0.and.any(remaining < (1-cap)-1.e-12_dp)) error stop 'deltar_mode=3: emission probability too large'
    ! With screen 0 and 2 the factors may be negative. Setting them to zero
    ! would change the exponent.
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
         error stop 'deltar_mode=3: probabilities of the first emission do not add up to one'
  end subroutine

  ! Weights w of the radiative events W and w0 of the empty event S0 from
  ! the two lists, Eqs. (7.24) and (7.26):
  !    w  = 1/2 S [ B (target-k) + k A_l ],   w0 = 1/2 sum_l empty_l A_l,
  ! where S is the survival of the mark in its own list l and
  !    A_l = base - sum_{other list} B S (target-k)
  ! the S weight. k is prob and target the strength of split_real. base
  ! is the NLO weight minus the mean of F, half_diff half the difference
  ! of F from the two lists. The two parts of w have the same kinematics
  ! and are added before the absolute value is taken.
  subroutine combine_first(born, base, last, q, k, target, w, w0, half_diff, screen, ordered)
    type(ordered_debit), intent(in), optional :: ordered
    integer, intent(in), optional :: screen
    real(dp), intent(in) :: born, base, q(:,:), k(:,:), target(:,:)
    integer, intent(in) :: last(0:2)
    real(dp), intent(out) :: w(:,:), w0
    real(dp), intent(in), optional :: half_diff
    real(dp) :: survival(size(k,1),size(k,2)), h(size(k,1),size(k,2)), empty(2), debit(2), a, norm, delta
    integer :: l, i, j
    logical :: by_scale
    by_scale = .false.
    if (present(ordered)) by_scale = allocated(ordered%emission)
    if (by_scale) then
       if (any(shape(ordered%emission) /= shape(k))) error stop 'deltar_mode=3: inconsistent sizes'
    end if
    if (last(0) /= 0.or.last(1) < 0.or.last(1) > last(2).or.last(2) /= size(k,2)) &
         error stop 'deltar_mode=3: inconsistent list sizes'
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
       if (by_scale) then
          w(:,i:j) = 0.5_dp*(h(:,i:j)+survival(:,i:j)*k(:,i:j)*(a+ordered%emission(:,i:j)))
          w0 = w0+0.5_dp*empty(l)*(a+ordered%no_emission)
       else
          w(:,i:j) = 0.5_dp*(h(:,i:j)+survival(:,i:j)*k(:,i:j)*a)
          w0 = w0+0.5_dp*empty(l)*a
       end if
    end do
    norm = max(abs(born),abs(base),abs(delta),sum(abs(h)),sum(abs(w)),abs(w0),tiny(1._dp))
    if (.not.ieee_is_finite(w0).or..not.all(ieee_is_finite(w)).or. &
        abs(w0+sum(w)-base) > 1.e-10_dp*norm) error stop 'deltar_mode=3: the weights do not add up to the NLO weight'
  end subroutine
end module

! Average over the assignment of the sites to the two lists
! (deltar_label_average), see the text below Eq. (7.43).
!
! The union U of the two lists is a Poisson list of density 2g, and each
! site belongs to list 1 or 2 with probability 1/2. This module replaces
! the weights of combine_first by their mean over the 2^n assignments of
! the n sites. The expectation does not change and
! |E[w|U]| <= E[|w| |U]. It needs screen=1.
!
! Notation: marks (a,s) of the sites s=1..n with scale q, probability k
! and strength y. (a,s) is harder than (b,r) if q(a,s) > q(b,r), or if the
! scales are equal and s < r.
!   H_s(a,p)    = sum of k(j,s) over the marks of s harder than (a,p)
!   alpha_s(ap) = max(0, 1-H_s(a,p))
!   beta_s(c)   = 1-min(1, sum_{q(j,s)>c} k)
!   eps_s       = max(0, 1-sum_j k(j,s))
! The means with p in list 1 (S = survival of the event in its list,
! v_2(c) = survival above c, S2(b,r) = survival of a mark, sh_2 = shared
! estimate, all of list 2, e1 e2 = survival above c of both lists):
!   E[S]           = prod_{s/=p} (1+alpha_s)/2
!   E[S v_2(c)]    = prod_{s/=p} (alpha_s+beta_s(c))/2
!   E[S sh_2]      = E[S] sum_{s/=p} sigma_s/(1+alpha_s)
!   E[S S2(b,r)]   = 1/2 prod_{s/=p,r} (alpha_s(ap)+alpha_s(rb))/2
!   E[e1 e2]       = prod_s beta_s(c)
! For every draw sum(w)+w0+sum(fin) = base0 + sum(sigma)/2.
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

  ! born  : Born weight B
  ! base0 : NLO weight, before F and C are subtracted
  ! q,k,y : (na, n) scale, probability and strength of the marks
  ! sigma : (n) estimate from the sites with deltar_shared, otherwise 0
  ! cut,fraw,craw : (nc) scale, F and restored C of the real rows
  ! w(na,n), w0, fin(nc) : averaged weights of W, S0 and the real rows
  subroutine label_average(born, base0, q, k, y, sigma, cut, fraw, craw, w, w0, fin)
    real(dp), intent(in) :: born, base0, q(:,:), k(:,:), y(:,:), sigma(:), cut(:), fraw(:), craw(:)
    real(dp), intent(out) :: w(:,:), w0, fin(:)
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
        error stop 'deltar_label_average: inconsistent sizes'
    if (any(k < 0).or..not.all(ieee_is_finite(k)).or.any(sum(k,dim=1) > 1+1.e-12_dp)) &
        error stop 'deltar_label_average: invalid emission probability'
    w = 0
    ! Marks with a nonzero probability, hardest first.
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
    ! beta_s(c) and eps_s.
    allocate(be(n,nc), ep(n))
    do c = 1,nc
       do s = 1,n
          be(s,c) = 1-min(1._dp, sum(k(:,s), mask=q(:,s) > cut(c)))
       end do
    end do
    do s = 1,n
       ep(s) = max(0._dp, 1-sum(k(:,s)))
    end do
    ! Real rows: 1/2 F (v1+v2) + C e1 e2.
    do c = 1,nc
       fin(c) = fraw(c)*product(0.5_dp*(1+be(:,c))) + craw(c)*product(be(:,c))
    end do
    ! Empty event S0.
    e0 = product(0.5_dp*(1+ep))
    w0 = base0*e0 + e0*sum(sigma/(1+ep))
    do c = 1,nc
       t = product(0.5_dp*(ep+be(:,c)))
       w0 = w0 - (fraw(c)+craw(c))*t
    end do
    allocate(h(n), al(n), fix(n))
    w0 = w0 - opposite_debit(0, ep)
    ! Radiative events W, from the hardest mark down. h holds for every
    ! site the probability of its marks harder than the current one.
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
       ! All following marks of other sites are softer than (a,p).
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
         error stop 'deltar_label_average: weight is not finite'
    if (abs(w0+sum(w)+sum(fin)-base0-0.5_dp*sum(sigma)) > 1.e-10_dp*norm) &
         error stop 'deltar_label_average: the weights do not add up to the NLO weight'
  contains
    ! Mean of S times the sum of B S2 (y-k) over the marks of list 2, for
    ! an event of site p in list 1 (p=0: empty event) with the survival
    ! factor fixed(s) at site s.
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

  ! Merge sort: larger q first, then the lower site index.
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

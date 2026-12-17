# Drell–Yan recoil at the Δr shower handoff

This study concerns the transverse momentum $p$ of the complete $e^+e^-$ system in unmerged $pp$ collisions at 13 TeV. It separates a large low-recoil deficit, a much smaller feature tied to the generator cutoff, and a residual dependence on the parton densities. All cross sections are **signed**. The infrared prescription is opt-in.

## What to use

For the regulated Drell–Yan setup described below, use `deltar_isr_shape = 2` to smooth the onset of the restored ISR weight. This changes only that weight and its compensating subtraction on the same underlying Born state. It leaves the no-emission probability, the shower, and the ordering of emissions intact. Shape 1 is a weaker variation. Shape 0 keeps the unprofiled restoration and remains the default. The profile requires `deltar_isr_restore = True`. The bare first-emission law in the original comparison needs the ISR regulator too.

On independent physical samples the change of the Δr/Δ ratio across 1 GeV falls from **9.2 ± 2.4 to 2.5 ± 2.2 percentage points**. With a common PDF grid it falls from **10.7 ± 2.4 to 2.1 ± 2.3 points**. A finite-bin shoulder and a difference in the amount of weight reaching the shower are distinct effects. The second survives the profile.

The [replay instructions and compact data](../../tests/validation/deltar/local_emission/dy_lowpt/README.md) include the inputs for the interactive recoil, no-emission and profile plots. The [first-emission module](../../Template/NLO/SubProcesses/deltar_first.f90) defines the factor and the two-list debit. The [generator](../../Template/NLO/SubProcesses/deltar_local.f) applies it at the original real-emission point.

## What crossed the boundary

For an ISR branching with massless kinematics write $t$ for the Pythia transverse evolution momentum, $z$ for the splitting fraction and $y$ for the emission angle cosine in the emitting-beam frame. At one emission

$$
 t^2=(1-z)2p_{\rm in}\cdot p_i,\qquad
 p^2=k_T^2=t^2(1+y)/2 .
$$

At several emissions the pair recoil also depends on azimuths and recoil maps. A step in a density in $t$ need not give a mathematical discontinuity at $p=t$. A fixed fraction of events has exactly zero recoil at this parton level. It is included in cumulative rates and excluded from positive-$p$ bins. Treating the zero as a bin of a continuous density obscures the effect.

We used $m_{ee}>60$ GeV, the hard nn23nlo grid, dynamic $H_T/2$ scales with the generator floor, explicit FKS sums, the exact virtual in S and $2\times2\times1$ folding. The shower uses Pythia 8.318, set 13 and one-loop $\alpha_s(M_Z)=0.118$ unless a control is identified. Radiation off the hard process is enabled. Hadronization, MPI, QED radiation and primordial transverse momentum are off. One paired control turns on primordial transverse momentum only. The observable is a generator diagnostic, especially below a few GeV.

### Why the initial deficit is large

The original implementation emitted down to $q_0=1$ GeV with no Pythia-like ISR screening. The shower suppresses the ISR rate by $\rho(t)=t^2/(t^2+p_0^2)$ and evaluates its coupling at $\sqrt{t^2+p_0^2}$. Here $p_0=2$ GeV as initialized. At 1 GeV the rate factor is 0.2. Omitting it removes a large fraction of the weight that would otherwise reach the low-scale shower.

| Independent signed runs | Exactly zero [pb] | $p<1$ [pb] | $p<2$ [pb] | $p<5$ [pb] |
|---|---:|---:|---:|---:|
| Δ | 107.51 ± 0.47 | 152.17 ± 0.56 | 241.52 ± 0.70 | 533.48 ± 1.01 |
| Initial Δr prescription | 29.39 ± 0.46 | 48.64 ± 0.60 | 162.64 ± 1.08 | 512.00 ± 1.85 |
| Regulate and project | 125.29 ± 0.95 | 165.90 ± 1.09 | 258.95 ± 1.35 | 550.81 ± 1.91 |
| Regulate and restore | 110.28 ± 0.90 | 148.48 ± 1.04 | 244.97 ± 1.32 | 539.85 ± 1.90 |
| Also use the evolution scale and common ceiling | 103.03 ± 0.87 | 146.74 ± 1.03 | 248.04 ± 1.33 | 547.69 ± 1.91 |
| Regulated benchmark before smoothing | 109.52 ± 0.51 | 153.50 ± 0.60 | 251.19 ± 0.75 | 548.24 ± 1.06 |
| Weaker profile D1 | 110.90 ± 0.67 | 155.10 ± 0.79 | 251.28 ± 1.00 | 548.46 ± 1.42 |
| Compact profile D2 | 112.54 ± 0.47 | 157.22 ± 0.56 | 252.65 ± 0.70 | 550.53 ± 1.00 |

The initial, projection and restoration controls keep the same capped kernel and beam $k_T$ ordering. The next row changes the ordering and the ceiling together. The regulated benchmark uses the positive native MC kernel without the upper clamp, complete ISR proposal support, a heavy-flavour guard and the initialized shower coupling and PDF evolution. It keeps the fixed-order hard difference. This last change bundles several settings. The two profile rows change only the profile relative to the regulated benchmark, with independent seeds and different sample sizes.

Two tests locate the effect more directly.

* A passive shower hook on the original 100k + 100k comparison records the pair as evolution crosses 1 GeV. For $p<2$ GeV the Δr minus Δ difference is $-78.28\pm2.65$ pb at crossing and $-78.37\pm2.64$ pb at the end. The signed change from later evolution is $-0.09\pm0.58$ pb with the paired errors. The hook reproduces the ordinary final-event output.
* A deliberately generous bound keeps harder histories fixed and permits arbitrary redistribution of events with ceilings at or below 1 GeV, preserving their signed integral without increasing their absolute integral. Even placing every positive contribution inside $p<1$ and every negative one outside can recover only $0.26\pm0.04$ pb of the original deficit of about 104 pb. This bound does not constrain the descendants of harder histories. The crossing test directly measures those descendants as well.

### No-emission probabilities on identical underlying events

On 13,790 light incoming Born configurations the survival fraction at 1 GeV rises from 2.33% for the unregulated evolution-scale kernel to 9.96% with ISR damping and 10.39% for the regulated benchmark. Pythia gives 9.17%. For a cutoff at 2 GeV the latter two probabilities are 15.28% and 13.72%. The bare curve here is evaluated in the common evolution variable, whereas the initial event sample above used beam $k_T$.

Below the cutoff the generator probability is constant. Multiplying by the conditional shower survival gives 8.38% at zero for Δr, compared with 7.41% for Pythia from the hard scale. Of that difference, $+0.975\pm0.052$ percentage points come from reaching the cutoff and $-0.006\pm0.010$ points from the conditional restart. These are **probabilities** on fixed Born inputs. Signed cross sections also depend on the hard remainder, the NLO weight and the compensating debits. None of the three profile choices alters these probabilities.

## What the profile changes

Let $R$ and $M$ denote corresponding real and native MC contributions with the same local measure. For positive accessible marks in the regulated benchmark, $m=\max(M,0)$, $T=\min(R,1.5m)$ and $C=(1-\rho)T$. The first emission uses the hazard $K=d\rho m L/b$, where $b$ is the Born density, $L$ transports one emission coupling and the backward PDF ratio, and $d$ is the common site cap. For clarity the following equations omit the proposal Jacobian and the two-list average. The radiative weight at fixed hard scales is

$$
 W=E\left[d\rho(T-m)+K A\right]
  = E\,d\rho \left[T+m(L A/b-1)\right].
$$

The two terms combine before taking the absolute value. $E$ is survival down to the mark and $A$ is the signed projected weight after subtracting the contributions already assigned elsewhere. The remaining real pieces are $R-T+(1-d)\rho T$ and $C$. The former gets the ordinary remnant survival. In the latter, the two independent proposal lists give a credit $C E_1(t)E_2(t)$ at the original real point. The product is specific to the restoration. It is already present before profiling.

At the light-quark floor $q_B=1$ GeV, the regulated survival can be finite and sizeable, while the restoration switches on abruptly. This contributes an endpoint feature to the emission rate. For incoming charm or bottom the effective floor is raised to at least $\sqrt{2}m_Q$. In this test both heavy floors are above $p_0$.

### A compact analytic prescription

For $q_B<t<p_0$ let

$$
 w=p_0-q_B,\qquad x=(t-q_B)/w,\qquad \ell=-\ln x,\qquad
 H=\max(0,\ln(Q/w)),\qquad a=\alpha_*(C_1+C_2)/\pi .
$$

Here $Q=\sqrt{\hat{s}_B}$, and $C_1,C_2$ are the incoming Casimirs. The benchmark freezes the profile coupling at the upper endpoint using the shower ISR coupling there. With hard running it uses $\alpha_s(\max(2\,{\rm GeV},\sqrt{2}p_0))$ and in the fixed-coupling test it uses the event coupling. The factor multiplying **only** $C$ is

$$
 D_1=\exp[-a\ell^2],\qquad
 D_2=\exp\!\left[-a\left(\ell^2+2H(\ell-1+x)\right)\right].
$$

D2 integrates $2a[\ln(1/u)+H(1-u)]\,du/u$ from $x$ to one in its negative exponent. The first term models a soft and collinear interval measured from the cutoff. The second allows a rapidity range set by the Born energy and tapers it to zero at the upper endpoint. This is a model for unresolved radiation. There is no fit to the Δ distribution and no identification of this exponent with the Pythia Sudakov. Both profiles approach zero at $q_B$ and one at $p_0$, with zero slope at both ends. At and above $p_0$, or if $q_B\ge p_0$, the weight is unchanged. Below $q_B$ the existing unresolved projection applies. The modified interval in this benchmark is **1 to 2 GeV in $t$**, just above the generator cutoff. No below-cutoff shower law was changed.

### Cancellation, signed sums and logarithmic scope

Write $P_j$ for the empty or first-emission measure on list $j$. By construction $P_j(\mathrm{empty})+\sum_{u\le t}P_j(u)=E_j(t)$, including ties. When the credit is reduced by $(1-D)C E_1 E_2$, the added weight on outcome $u$ of list $j$ is

$$
 \tfrac12(1-D)C E_{3-j}(t)P_j(u)
 \,\mathbf{1}_{\{u=\mathrm{empty}\ \mathrm{or}\ u\le t\}} .
$$

Summing over outcomes and lists returns exactly the amount removed. The identity holds at every draw. It needs the same factor on the credit and the debit. The ordinary positive screen makes every returned term nonnegative. Removing a positive term from its nonnegative F record and adding that mass to possibly signed records cannot increase the absolute sum by the triangle inequality. The sign argument requires a nonnegative screen. The signed identity also holds with signed survival factors.

At fixed resolution and common coupling counting, $L=1+O(\alpha_s)$ and $A=b+O(\alpha_s b)$. The leading local coefficient is $d\rho T$, including where $T-m<0$. Adding the two real pieces gives $R$ at first order. Simply projecting $C$ would remove it at first order from resolved observables. Profiling keeps it because $D=1+O(\alpha_s)$ at fixed $x>0$. Even though the pointwise expansion is nonuniform at zero, $0\le1-D\le a[\ell^2+2H(\ell-1+x)]$ for D2. The right side has an integrable logarithmic singularity in $x$, at fixed positive $q_B$ with a regular local density. Thus the change to F and the empty weight starts at relative order $\alpha_s^2$ in Born units, and the addition to a softer W carries another emission probability.

For a fixed low-scale interval, the correction acts only on outcomes with no harder emission. At a fixed upper edge of order $p_0$, $C$ samples a bounded interval in $\ln t$ and can contain a single large rapidity logarithm. Each insertion of the extra exponent brings at most one more such logarithm. It cannot produce the leading double-log tower in the global Sudakov. This argument concerns the change to this prescription. It does not prove NLL accuracy, a common collinear evolution for unequal PDF sets, or equality of the two generators. It does not cover taking $q_B$ to zero at fixed $p_0$. A limit in which the logarithm of their ratio grows requires separate analysis.


## Continuity tests

The measured quantity in each positive recoil bin $i$ is $r_i=\sigma_i(\Delta_r)/\sigma_i(\Delta)$. In the table, $J_q$ is 100 times the right ratio minus the left ratio, in percentage points. The two bins have edges $2^{-1/3}q,q,2^{1/3}q$. The ratios use absolute signed cross sections. They are never normalized to a common shape. The finite step measures how quickly the ratio changes and includes a smooth slope.

We fixed this contrast and the independent one-sided check before seeing the 900k shaped events. A 120k pilot had already been inspected. At 1 GeV the conditional calculation using earlier records predicted a step change of $-7.69\pm0.66$ points, a gain of $3.22\pm0.16$ pb at exactly zero and a loss of $3.12\pm0.11$ pb between 1 and 2 GeV. It predicted almost no net transfer across 2 GeV. The held-out estimate of the change is $-6.72\pm2.32$ points. The shared Δ sample enters only once in that error.

| Configuration | $r_\mathrm{left}$ | $r_\mathrm{right}$ | $J_q$ [points] |
|---|---:|---:|---:|
| Initial Δr, 1 GeV | 0.471 | 1.243 | +77.2 ± 2.9 |
| Regulate and project, 1 GeV | 0.835 | 1.071 | +23.6 ± 3.2 |
| Regulate and restore, 1 GeV | 0.779 | 1.094 | +31.5 ± 3.2 |
| Also use the evolution scale and ceiling, 1 GeV | 0.995 | 1.222 | +22.7 ± 3.5 |
| Regulated benchmark, 1 GeV | 1.027 | 1.118 | +9.2 ± 2.4 |
| D1, 1 GeV | 0.998 | 1.075 | +7.8 ± 2.8 |
| D2, 1 GeV | 1.015 | 1.039 | +2.5 ± 2.2 |
| Regulated benchmark, 0.5 GeV | 1.027 | 1.411 | +38.4 ± 6.6 |
| D2, 0.5 GeV | 0.915 | 1.031 | +11.6 ± 4.6 |

These checks also reproduce the original plot. In the original pair of 100,000-event samples the signed cross sections below 1 GeV were $48.83\pm0.94$ pb for Δr and $152.70\pm1.65$ pb for Δ. Their ratio was $0.320\pm0.007$. Across the cutoff the two positive-bin ratios were 0.506 and 1.222, a step of $71.6\pm5.8$ points. The independent repeat above shows the same defect. With the regulator alone, the integral below the cutoff moves much closer to Δ, while the adjacent positive bins still disagree strongly.

### Which records produce the shoulder?

For each class, divide its signed cross section in each bin by the **inclusive** Δ cross section in that bin. The right-minus-left differences below add to $J_q$ including all class and shared-reference correlations. $S_0$ includes its later shower, W combines a resolved Born emission with the local hard difference, and F includes both the ordinary real complement and the restoration.

| Contributions to $J_q$ [points] | $S_0$ | W | F | Total |
|---|---:|---:|---:|---:|
| Initial prescription | −11.4 | +88.1 | +0.5 | +77.2 |
| Regulated, 1 GeV | −41.1 | +42.8 | +7.5 | +9.2 |
| D2, 1 GeV | −41.6 | +42.6 | +1.5 | +2.5 |
| Change, 1 GeV | −0.5 ± 1.3 | −0.2 ± 1.9 | −6.0 ± 0.7 | −6.7 ± 2.3 |
| Regulated, 0.5 GeV | −41.3 | +49.7 | +30.0 | +38.4 |
| D2, 0.5 GeV | −37.4 | +44.8 | +4.3 | +11.6 |
| Change, 0.5 GeV | +3.9 ± 3.4 | −4.9 ± 5.1 | −25.8 ± 3.0 | −26.7 ± 6.8 |

At 1 GeV the large W and $S_0$ terms already nearly cancel once the ISR rate is regulated. The onset of F accounts for most of the smaller step. Its measured change is $-6.03\pm0.65$ points with nominal inputs and $-5.12\pm0.76$ points with the common grid. An independent shower of just the weight moved by D2 tests this attribution below.

Lowering the light-quark floor to 0.5 GeV makes the effect larger. The unprofiled weight restored near threshold is enhanced relative to the regulated emission by $(1-\rho)/\rho=p_0^2/t^2$, a factor of 16 at 0.5 GeV and 4 at 1 GeV before the other matching and survival factors. The reduction of $26.7\pm6.8$ points agrees with a conditional estimate of $24.7\pm3.4$ points from the unprofiled sample. These estimates share inputs. A residual remains. With D2 the integrated positive spectrum agrees to $-0.01\pm1.18$% on $0<p<1$ GeV through compensation between a $12.26\pm2.02$% deficit below 0.5 and a $4.93\pm1.44$% excess from 0.5 to 1. The smaller floor is a stress test. We retain the 1 GeV handoff.

### Does the density itself jump?

On each side of $q$ we estimated the endpoint of the **signed density** using the unbinned events. Within distance $h$ of the boundary an event contributes its signed weight times $(4-6u)/h$, where $u=|p-q|/h$. The kernel has unit zeroth moment and vanishing first moment. It therefore removes the slope of a locally linear density. The two limits are divided separately by the corresponding Δ limits. The estimator remains sensitive to curvature, particularly over large intervals.

| Local half-width at 1 GeV | Initial Δr | Regulated | D2 |
|---|---:|---:|---:|
| 0.10 GeV | +79.7 ± 9.3 | +5.1 ± 7.4 | +6.5 ± 6.7 |
| 0.20 GeV | +68.2 ± 6.5 | +7.1 ± 5.2 | +1.9 ± 4.7 |
| 0.40 GeV | +70.6 ± 4.6 | +9.3 ± 3.6 | +0.4 ± 3.3 |

The entries are the extrapolated jumps in ratio points. At the lower 0.5 GeV handoff, the linear estimate over 20% of the scale changes from $+26.0\pm14.5$ to $+9.0\pm10.2$ points. The original jump is well resolved. The regulated version shows a finite-bin shoulder. Its limiting discontinuity is less certain. At the upper end of the D2 window the 20% fit gives $-3.9\pm3.1$ points. The finite log-bin step there changes by $+1.31\pm1.45$ points relative to the unprofiled law. These tests find no significant new jump, with several points of uncertainty still allowed. The data archive includes constant, linear and quadratic fits. They use the same events and cannot be counted as independent trials.

A separate calculation examines the density in **evolution scale** at the light-quark threshold. It subtracts the shower rate on the same sites and extrapolates with a linear kernel over 0.4 GeV. Per 100 light Born configurations per GeV, the inferred step falls from $1.097\pm0.029$ to $0.084\pm0.012$. With D2 the ordinary rate difference contributes $-0.076$, the hard difference $-0.008$ and the explicit remainder $+0.168$. This uses a coarse conditional normalization by Born flavour and rapidity. It estimates the first transition before later recoil. Its small positive residual in $t$ need not be a visible jump in $p$.

### One recoil at the boundary

For the first backward branching of a massless Drell–Yan Born system of mass $M_{ee}$, the kinematic relation is

$$
 p^2=t^2\left[1-\frac{z\,t^2}{M_{ee}^2(1-z)^2}\right].
$$

It follows by substituting $1-z$ for the radiated energy fraction in the beam relation above. The ordinary Pythia map also subtracts $z[1+t^2/(M_{ee}^2(1-z))]m_i^2$ for an emitted mass $m_i$. This correspondence is specific to the first emission with global ISR recoil. For massless radiation the minimum scale separation at fixed $t$ is bounded below by approximately $t^3/(2s)$ since $z\ge M_{ee}^2/s$. At 13 TeV and $t=1$ GeV that bound is only $3\times10^{-9}$ GeV. A change of law can produce a very sharp shoulder even though a range of $z$ values smears the boundary.

An independent integration checks the light-flavour **evolution** density in pb/GeV. Above $q_B$ it extrapolates the smooth terms using twice the mean over the first 5% minus the mean over the first 10%. D2 gives zero for the endpoint of the restoration. Below the cutoff we integrate the shower intensity at the boundary for each light $S_0$ event and normalize by flavour group. The above-minus-below difference at 1 GeV changes from $10.95\pm1.80$ to $1.37\pm0.65$ pb/GeV. Halving both widths gives $0.07\pm0.85$ with D2. At the 0.5 GeV stress point the corresponding changes are $21.04\pm2.80$ to $2.08\pm0.47$ pb/GeV, with $2.55\pm0.64$ in the narrower D2 estimate. The $qg$ channel accounts for $1.93\pm0.35$ in the wider D2 estimate. At this lower floor we still resolve a mismatch in $t$.

For **physical recoil** the sharpest contribution is expected when a light $S_0$ event has exactly one ISR or a light W or F event has no further ISR. We used 32 showers per light empty event and 128 per radiative event close to the boundary (3,116 radiative events at 1 GeV and 1,467 at 0.5 GeV). The first replica reproduced each archived event. For a bin with pre-shower indicator $I$ and measured conditional probability $P$ of landing in it without further ISR, the W and F estimates combine an integrated $cI$ with an event estimate of $P-cI$. The coefficients 0.65 and 0.90 respectively at the two floors approximate the no-ISR fractions. The subtraction retains the dependence on the particular event. We group replicas of the same event together in the error and include integration fluctuations.

| Light single-recoil contribution to the ratio step [points] | Before | D2 |
|---|---:|---:|
| 1 GeV, adjacent log bins | +5.40 ± 1.27 | −1.44 ± 1.15 |
| 1 GeV, extrapolated from 10% and 5% | +5.12 ± 4.32 | +1.20 ± 3.79 |
| 0.5 GeV, adjacent log bins | +32.57 ± 3.03 | +8.60 ± 2.19 |
| 0.5 GeV, extrapolated from 10% and 5% | +26.43 ± 11.25 | +2.20 ± 7.52 |

The ratios divide the conditional contributions by the inclusive Δ spectrum. These profile estimates reuse generated draws, with paired corrections for the changes in W and F. They isolate a subset of the full events and provide no proof that the limiting jump vanishes. They support the interpretation of the small visible step at 1 GeV despite the much larger separate contributions on either side.

### Where the weight goes

The generator test pairs the unprofiled and profiled calculation at the same ordinary folds, Poisson sites and Born state. For D2 at 1 GeV with 230,400 fresh integration draws, F loses $4.185\pm0.126$ pb, the empty branch gains $3.827\pm0.120$ pb and W gains $0.357\pm0.012$ pb. The integrated absolute weight falls by $2.002\pm0.164$ pb. The total absolute change carried by marks at $t\ge 2$ GeV is below $2\times10^{-14}$ pb. A second, independent 208,000-draw calculation gives $3.950\pm0.127$ pb for the transfer. The D1 transfer is $2.171\pm0.074$ pb. Lowering the D2 floor to 0.5 GeV opens a larger interval and gives $9.31\pm0.35$ pb.

The ordering condition in this check concerns the **first evolution scale**. The final pair momentum is free to cross the interval boundaries. For W the shower starts at the evolution scale. For the explicit ISR complement the chosen continuation also enforces the transverse recoil bound, with the configured floor. This does not change the survival calculation at the original $t$.

### Showering the transferred weight directly

We generated an independent sample containing **only** the weight moved by D2 and showered it with the physical continuation. The sampling density is the sum of the two positive measures, removed F and returned $S_0+W$. Their integrated masses are equal by construction. The contribution to the observable is the second minus the first. The 16,000 generated records are an importance sample for that difference. They cannot be used as a physical cross section.

The private run accelerated event acceptance by a factor of 16. For an original MINT acceptance ratio $y$, the acceptance is $\min(1,16y)$. We recover the desired distribution with weights $\max(1,16y)$ from the event-by-event audit, normalized within each MINT channel. Of 16,000 records, 3,171 required a correction, with a maximum of 15.47 and an effective count of 11,820. Before imposing equal normalization, the estimated returned fraction was $0.5031\pm0.0046$. We normalize each side to half the separately integrated absolute measure and propagate the joint covariance of the channel estimates, both conditional means and that integral. These are first-order statistical errors on ratio estimators. They cannot bound an unseen tail.

| D2 minus unprofiled | Signed change [pb] |
|---|---:|
| Removed F | −4.187 ± 0.031 |
| Returned to $S_0$ | +3.835 ± 0.032 |
| Returned to W | +0.351 ± 0.015 |
| Final $p=0$ | +3.089 ± 0.033 |
| $0<p<1$ GeV | −0.005 ± 0.030 |
| $1\le p<2$ GeV | −2.935 ± 0.034 |
| $2\le p<5$ GeV | −0.149 ± 0.011 |
| $p\ge5$ GeV | No entries |
| $p<2$ GeV, forward | +0.033 ± 0.034 |

The first three rows partition the change before showering. The next five partition it by final recoil. The last is a subset. The total signed change is fixed to zero. The net inward migration across 2 GeV is $0.149\pm0.011$ pb. There were 360 records at 2–5 GeV, and the sample supplies no bound on rarer tails beyond 5 GeV.

The signed changes in the two adjacent bins are $-0.243\pm0.020$ and $-1.630\pm0.032$ pb. They predict $\delta J_1=-6.16\pm0.24$ points using the same Δ denominator as the physical runs. A 2,400-event control with the ordinary acceptance rule gives $-6.18\pm0.54$ points. The main result agrees with the independent full Δr samples. It is about two quoted errors smaller in magnitude than the earlier conditional estimate. The direct shower avoids modelling the recoil response conditional on a coarse bin. In particular, the integrated gain below 1 GeV goes almost entirely to the atom at zero. It would be incorrect to infer the change of the positive spectrum from that integral alone.

### Negative weights and the unweighting bound

The independent 770k and 900k physical runs have 1,497 and 1,310 negative events, respectively (0.194% and 0.146%). The latter are 238 empty and 1,072 W records. None of the 107,609 F records in that sample is negative. Before unweighting the generation-trial estimate for D2 is $0.14334\pm0.00052$%. All these rates use the complete measure, including empty records, the finite virtual and both radiative classes. In the unprofiled and D2 runs the total recorded unweighting excess bounds the effect of reweighting every accepted overweight proposal on any single integrated bin by 0.033 and 0.008 pb, respectively. This is a bound for the recorded proposals. It cannot exclude an unsampled tail.

### Fixed-coupling check

The test sets $\alpha_s=0.118\lambda$ with the hard PDFs held fixed and turns off running transport. It uses the full generated point, including the cap, survival factors and both compensating subtractions. At each coupling we take 182,400 integration draws. The table divides out the predicted power. $L_F$ is the loss from F and $G_W$ is the gain in W. The last column compares the loss with the leading coefficient evaluated on the very same marks, before either survival factor.

| $\lambda$ | $L_F/\lambda^2$ [pb] | $G_W/\lambda^3$ [pb] | $L_F/(\lambda^2 L_F^{(2)})$ |
|---:|---:|---:|---:|
| 1/4 | 172.44 | 4.61 | 0.387 |
| 1/8 | 263.69 | 6.92 | 0.611 |
| 1/32 | 421.36 | 9.46 | 0.876 |
| 1/128 | 473.23 | 9.59 | 0.968 |
| 1/512 | 454.43 | 9.84 | 0.992 |

The first-order coefficient also tests two different integration measures. The resolved W coefficient on Poisson sites plus the leading real complement on the ordinary folds reproduces the full resolved real coefficient on the folds with $\chi^2=27.52$ for 40 degrees of freedom over the five levels. This tests the generated process and the resolved support. It does not validate identical all-order shower laws. The enhanced endpoint logarithms make the leading approximation to the transfer poor at the larger couplings.

## Why the broader shift survives

### The zero-recoil population

With nominal PDFs and the compact profile, the difference from Δ below 1 GeV is $+5.06\pm0.79$ pb. The part at exactly zero contributes $+5.03\pm0.67$ pb. The continuous part $0<p<1$ contributes $+0.03\pm0.43$ pb, or $+0.07\pm0.96$%. The differences in the next two intervals are $+6.78\pm0.71$% between 1 and 2 GeV and $+2.03\pm0.37$% between 2 and 5 GeV. For $p<2$ GeV at $|y_{ee}|\ge3.5$ the residual is $+15.36\pm1.31$%. The low-recoil spectrum is statistically distinguishable from Δ. The smoothing mainly removes the abrupt change in the ratio near the floor.

In paired replays, adding Pythia's primordial transverse momentum removes the point mass at zero. With that switch on, $J_1$ is $+0.1\pm2.2$ points before smoothing and $+1.1\pm2.2$ after it. The D2 excess below 2 GeV is still $4.77\pm0.54$%. No other nonperturbative settings were turned on. This control tests sensitivity to the treatment of unresolved recoil. It cannot establish agreement with hadron-level data.

### First-emission inputs and numerical controls

The following runs keep the physical continuation fixed and leave the profile off. The first four rows vary the coupling and backward PDF evolution in the Δr first-emission rate independently. The generator uses the MG inputs with a 2 GeV scale floor for the components left unchanged. Every step uses the same nominal Δ denominator. The $p<1$ column includes zero.

| First emission | $p<1$ [pb] | $1\le p<2$ [pb] | $J_1$ [points] |
|---|---:|---:|---:|
| MG coupling and PDF evolution | 146.24 ± 1.16 | 98.66 ± 0.95 | +11.7 ± 3.8 |
| Shower coupling only | 164.88 ± 1.16 | 101.70 ± 0.91 | +9.8 ± 3.8 |
| Shower PDF evolution only | 137.14 ± 1.06 | 95.33 ± 0.88 | +6.2 ± 3.6 |
| Both shower inputs | 153.50 ± 0.60 | 97.70 ± 0.48 | +9.2 ± 2.4 |
| Both, with transport to Born scales | 157.39 ± 1.13 | 99.64 ± 0.90 | +12.7 ± 3.7 |
| Both, twice the proposal density | 152.38 ± 1.11 | 97.76 ± 0.89 | +11.7 ± 3.6 |
| Both, four times the proposal density | 154.13 ± 1.12 | 97.26 ± 0.89 | +5.0 ± 3.6 |
| Both, one ordinary fold | 152.40 ± 1.17 | 96.76 ± 0.92 | +12.2 ± 3.6 |

The two input changes act in opposite directions. Agreement of one cumulative bin can therefore hide large differences in how that bin was populated. The last three rows test whether the cap on the sampled rate or fluctuations of the ordinary folds account for the shape. For the ten signed bins up to 5 GeV including zero, the comparisons with the fourth row give $\chi^2=13.14,5.50,10.57$ for ten degrees of freedom ($p=0.216,0.855,0.392$). We include the multinomial covariance and the common uncertainty on each sample's absolute integral. These checks find no measurable change from the two density variations or from unfolding here. They do not imply that changing the cap is an identity.

### Test of the PDF convention

The hard event always uses nn23nlo in the following comparison. The nominal generator transports the hard-scale backward ratio with the *change* of set 13 between the hard scale and the emission. Schematically, for an emitting leg with luminosity ratio $U=f_{\rm parent}/f_{\rm child}$ and equal hard scales this gives

$$
 U_{\mathrm{hard}}(\mu)\,\frac{U_{13}(t)}{U_{13}(\mu)}
 =U_{13}(t)\,\frac{U_{\mathrm{hard}}(\mu)}{U_{13}(\mu)}.
$$

The factor on the right depends on flavour and momentum fraction. In particular it need not be close to one for a gluon parent and a sea-quark daughter at small $x$. In a fixed-Born comparison on 1,460 forward light pairs, the excess of the survival probability above a 2 GeV threshold is $4.435\pm0.310$ percentage points. Replacing just the high-scale emitter ratio accounts for $3.709\pm0.039$ points, of which $3.581\pm0.037$ come from the small-$x$ gluon channel. Direct replacement in the physical hazard would change the first-order coefficient if the hard subtraction were kept as is. It is a diagnostic only.

An independent calculation of *signed* rates tests that interpretation. It replays the projected weight $A$ with a Born shower on the same underlying state. With 966,211 integration draws, 220k accepted Δr events and repeated showers of both samples, the forward excess below 2 GeV is $4.758\pm0.310$ pb. Changing the radiation of $A$ contributes $+6.391\pm0.253$ pb, restoring $C$ contributes $-1.881\pm0.064$ pb, and the remainder is $+0.248\pm0.250$ pb. This check uses the regulated *unprofiled* prescription, independent of the 770k and 900k comparisons. The fixed-Born test selects on the Born rapidity. The signed test includes migration into and out of the measured rapidity bin.

For a second control, the **same numerical grid and interpolation routine** supply both MG and the shower. This is a diagnostic export. Its generation prescription also transports the spectator to the Born scale, uses the grid's own low-scale limit and puts histories with nonpositive running densities into the complement. The shower coupling and regulator are kept fixed. We cross both generation prescriptions with both continuation PDFs. Each shower change uses identical LHE events and event seeds. The generation samples are independent. We average the two orders of changing generation and continuation and retain the covariance from the shared events.

| D2, integrated [pb] | $p<1$ | $p<2$ | $p<2$, forward |
|---|---:|---:|---:|
| Nominal Δr minus Δ | +5.06 ± 0.79 | +11.12 ± 0.99 | +4.63 ± 0.37 |
| Change in Δr generation | +15.28 ± 0.96 | +19.41 ± 1.19 | +3.72 ± 0.46 |
| Change in Δr continuation | −0.54 ± 0.15 | −1.67 ± 0.25 | −0.24 ± 0.08 |
| Change in Δ to subtract | +32.40 ± 0.54 | +42.65 ± 0.66 | +10.50 ± 0.25 |
| Common grid, Δr minus Δ | −12.61 ± 1.01 | −13.79 ± 1.24 | −2.38 ± 0.48 |

The two totals differ by $-17.66\pm1.11$ pb below 1 GeV. The Δ response is larger because the PDF change acts on its first S emission as well as subsequent radiation. In Δr most events already have a first emission before the continuation begins. The generator row includes all three extra choices above. Attributing the entire row to a change of PDF set would overstate what this comparison measures.

The 1–2 GeV interval is especially sensitive to this choice. The D2 excess there changes from $+6.06\pm0.62$ pb to $-1.18\pm0.76$ pb. Regenerating Δr contributes $+4.13\pm0.71$ pb, changing its continuation contributes $-1.13\pm0.25$ pb, and changing the Δ reference adds $10.24\pm0.51$ pb to the **denominator** spectrum. The net shift of the difference is $-7.24\pm0.91$ pb. This sensitivity persists with the same endpoint shape. With nominal inputs, $5.18\pm0.61$ pb of the excess comes from histories outside the empty class. Changing how light empty events shower below 1 GeV has little leverage there.

With the common grid, the unprofiled ratio below 1 GeV is $0.9042\pm0.0053$ and the D2 ratio is $0.9317\pm0.0053$. Their finite steps are $+10.7\pm2.4$ and $+2.1\pm2.3$ points. The D2 residual is $-5.20\pm0.64$% at zero, $-10.90\pm0.98$% on $0<p<1$, $-1.19\pm0.76$% on $1<p<2$ and $-0.18\pm0.43$% on $2<p<5$. The small step replicates under a large change of input convention. Agreement in the first positive bin depends on the convention.

### Could the shower veto warnings cause it?

In a private build of Pythia, we multiply the QCD ISR proposal integrals by a constant and divide the acceptance weight by it. This reduces the frequency of trial weights exceeding one. The physical splitting kernel, LHE file and input settings are unchanged. The unit multiplier reproduces every final row and every continuation record of the first 12,000 events of each input. The wider proposal changes the random stream. Each difference below uses the same input events on the two sides.

| Shift below 1 GeV [pb] | Proposal rate ×4 | Proposal rate ×8 |
|---|---:|---:|
| Nominal Δ | +0.59 ± 0.76 | — |
| Nominal Δr, D2 | −0.19 ± 0.24 | — |
| Common grid, Δ | +1.43 ± 0.82 | +0.60 ± 0.83 |
| Common grid, Δr unprofiled | −0.53 ± 0.33 | −0.33 ± 0.33 |
| Common grid, Δr with D2 | −0.35 ± 0.32 | — |

The changes are too small to account for the observed separation. Some proposals still exceed unity. This scan checks sensitivity to that limitation and does not assume the last multiplier is exact.

### How much light-flavour weight reaches the shower?

We measured the debits at the level of the actual Born rows. In each input convention there are 528,000 fresh MINT draws. Let $e$ be the average of the two empty survival weights, $N_X$ the folded NLO total and $H^\Delta_X$ the hard contribution obtained by evaluating the reference matching probability at those same ordinary folds. A diagnostic quantity is $P=e(N_X-H^\Delta_X)$. It propagates the reference S normalization with the Δr first-emission survival. The difference from the generated empty weight obeys

$$
 S_0=P+\underbrace{e H^\Delta_X-B_{H^*}-B_F}_{\text{direct difference}}-B_C .
$$

Here $B_{H^*},B_F,B_C$ denote the **parts of the debits paid by the empty outcomes**. The two list choices and their survival factors are included. $B_F$ excludes the restoration. $P$ uses the generator survival, so its comparison with the observed Δ arrival weight also probes the starting-scale distribution and the radiation law. We checked the identity at each point. The diagnostic evaluation of $H^\Delta_X$ leaves the original MINT grids and integrals unchanged in all eight channels.

| Incoming $u,d,s$ only, signed pb | Nominal | Common grid |
|---|---:|---:|
| Observed Δ S reaching the light floor | 133.15 ± 0.52 | 163.21 ± 0.58 |
| $P$ | 151.03 ± 0.26 | 168.44 ± 0.29 |
| Direct difference | −0.061 ± 0.024 | −0.145 ± 0.026 |
| Unprofiled $B_C$, subtracted | 15.46 ± 0.14 | 18.82 ± 0.17 |
| Part of $B_C$ from $t\ge2$ GeV | 8.33 ± 0.07 | 9.97 ± 0.08 |
| Returned to $S_0$ by D2 | 3.80 ± 0.08 | 4.76 ± 0.09 |
| D2 prediction for $S_0$ | 139.30 ± 0.24 | 154.24 ± 0.26 |
| Observed $S_0$, D2 | 139.69 ± 0.53 | 153.90 ± 0.76 |
| Prediction with all $C$ projected | 150.97 ± 0.26 | 168.29 ± 0.29 |
| Observed $S_0$, all $C$ projected | 149.54 ± 0.96 | 165.82 ± 0.87 |

For the last common-grid control, the observed light yield is 2.7 statistical errors below the calculation. We checked all flavours using every generation trial before the random selection of an event class. This directly tests whether the deficit is already present in the integrand.

| All flavours, signed $S_0$ [pb] | Independent Born draws | Generation trials | Written events |
|---|---:|---:|---:|
| Nominal, unprofiled | 143.78 ± 0.25 | 143.72 ± 0.13 | 143.59 ± 0.58 |
| Nominal, D2 | 147.57 ± 0.25 | 147.93 ± 0.13 | 148.09 ± 0.54 |
| Nominal, projected | 159.45 ± 0.28 | 159.46 ± 0.29 | 157.92 ± 0.98 |
| Common grid, unprofiled | 160.32 ± 0.27 | 160.18 ± 0.20 | 158.69 ± 0.78 |
| Common grid, D2 | 165.08 ± 0.27 | 164.36 ± 0.21 | 164.87 ± 0.78 |
| Common grid, projected | 179.47 ± 0.30 | 179.22 ± 0.23 | 177.31 ± 0.90 |

The trial estimates use the integrated absolute weight of each channel and its signed class fraction. In the common-grid projection control the all-flavour deficit appears in event selection. The accepted proposals predict $37\,726\pm180$ positive empty events conditional on those proposals, and the file contains $37\,323$ (a $-2.24$ standard-error fluctuation). The largest difference between the first two columns is 2.1 statistical errors for D2 on the common grid. These comparisons share inputs and the trial and written samples share events. They provide a scale for fluctuations in the controls. They do not resolve a separate light-flavour integrator bias.

The large positive difference of survival weights in the nominal calculation partly compensates the restoration debit. With a common grid that compensation is smaller. Even assigning all the restoration in $1<t<2$ to the softer outcomes leaves the empty weight $10.118\pm0.084$ pb below $P$ in the common-grid calculation. The rest of that debit comes from larger scales. Projecting all of $C$ changes the first-order resolved measure and is included solely as a control.

A paired intervention on 180,000 additional draws per convention removes the native soft and collinear replacement terms from the **proposal-list MC density alone** while preserving the ordinary folds and $H^\Delta_X$. Their inclusion raises $P$ by $3.491\pm0.035$ pb with nominal inputs and $3.406\pm0.038$ pb with the shared grid. The residual between the latter modified $P$ and the reference arrival is $1.32\pm0.76$ pb. This test measures the effect of the replacement on a survival integral. It is insufficient grounds for removing the terms in the generator.

### From the floor to the observed recoil

For Δ we identify S events whose first shower ISR is at or below the flavour floor, including events with no ISR. For Δr this class is exactly $S_0$. For each flavour group write $s$ for the signed weight reaching its floor and $f$ for its signed fraction ending in the bin. With a difference $\delta$ and the two-method arithmetic mean denoted by a bar, $\delta(sf)=\bar f\,\delta s+\bar s\,\delta f$. These two contributions separate the amount arriving at the floor and the conditional outcome, including any change in the mixture of Born states. All other histories enter a separate additive term. This partition uses the complete final events and propagates the covariance of the disjoint signed counts.

| D2 minus Δ [pb] | Light arrival | Light conditional | Heavy arrival and conditional | Other histories | Total |
|---|---:|---:|---:|---:|---:|
| Nominal, $p<1$ | +6.49 ± 0.74 | +0.00 ± 0.07 | +0.58 ± 0.07 | −2.02 ± 0.28 | +5.06 ± 0.79 |
| Common grid, $p<1$ | −9.24 ± 0.94 | +0.03 ± 0.08 | +0.22 ± 0.11 | −3.62 ± 0.33 | −12.61 ± 1.01 |
| Nominal, $0<p<1$ | +1.21 ± 0.14 | +0.26 ± 0.29 | +0.58 ± 0.07 | −2.02 ± 0.28 | +0.03 ± 0.43 |
| Common grid, $0<p<1$ | −1.70 ± 0.17 | −0.64 ± 0.38 | +0.22 ± 0.11 | −3.62 ± 0.33 | −5.74 ± 0.54 |

The conditional evolution of the light empty class changes the rate below 1 GeV very little. Within that interval, part of its effect moves weight between zero and positive recoil. In the common-grid sample the biggest contribution to the *positive* low-recoil discrepancy comes from events outside the empty class. A model that merely smears empty events cannot directly change those histories.

We also read the pair momentum at the instant the shower crosses an evolution scale $q$ with a passive Pythia callback. Every included final-event file and emission audit is reproduced exactly. For each method we use the event-by-event difference of indicators for $p<q$ at the end and at the crossing. Subtracting the two methods gives the **net effect of evolution below $q$ on the gap**, including descendants of higher emissions.

| D2 minus Δ [pb] | Gap at crossing | Gap at end | Change below $q$ |
|---|---:|---:|---:|
| Nominal, 1 GeV | +4.92 | +5.06 | +0.14 ± 0.15 |
| Common grid, 1 GeV | −12.70 | −12.61 | +0.10 ± 0.18 |
| Nominal, 2 GeV | +10.69 | +11.12 | +0.44 ± 0.38 |
| Common grid, 2 GeV | −13.51 | −13.79 | −0.28 ± 0.45 |

The small changes are differences of signed migrations. In the nominal sample later evolution takes about 27 pb out of the D2 zero-recoil point alone. It has little effect on the gap after integrating to 1 GeV. This comparison tests removing the actual sub-cut evolution. A different nonperturbative model could change the allocation within the interval.

### Why a local profile cannot force agreement

The starting-scale bound above limits what can be obtained by redistributing the fixed event weights below the cutoff. In the common-grid unprofiled sample it permits an increase of at most $3.06\pm0.11$ pb for a deficit of $17.67\pm1.00$ pb. A second bound applies to changes in the generator itself. For a positive survival law, any factor between zero and one multiplying the restoration in the window can move at most its entire unprofiled credit. The difference in the expectation of any bin indicator, including an arbitrary fixed continuation, is bounded by
$$
 \left|\delta\sigma_{\rm bin}\right|\le
 \int_{q_B<t<p_0} C\,E_1(t)E_2(t) .
$$

The proof is pointwise. For each credit, the loss and compensating gain have equal nonnegative magnitude. The two probabilities of ending in the bin each lie in $[0,1]$. The bound uses their maximum possible separation. It assumes no change of hazard or of the shower for the unaffected histories.

With the common grid, 216,000 fresh draws give $10.30\pm0.24$ pb for the entire credit in the window, of which D2 already moves $5.22\pm0.17$ pb. Even the full credit is short by $7.38\pm1.03$ pb relative to the original common-grid deficit. With nominal inputs the window carries only $8.58\pm0.20$ pb. The direction of the shift required for agreement reverses between the two PDF conventions. This is why we did not tune an endpoint to a cumulative rate.

### What is fixed by perturbation theory?

At fixed coupling the independent leading-real test above 1 GeV gives $R_{\rm res}=2706\pm22$ pb after stripping the coupling multiplier. The leading W plus F estimate is $2716$ pb, with a paired difference of $9.4\pm10.1$ pb. Omitting the restoration would instead remove $688\pm12$ pb. These are coefficients of the expansion. The all-orders low-recoil rates are much smaller.

There is also an important qualification when comparing with Δ. To first order, the reference supplies $R-M+bK_{\mathrm{PS}}$ on the common resolved support where the matching probability tends to one. If histories have zero support for that probability, the corresponding hard term must be treated separately. A finite shower regulator and a fixed choice of PDF evolution can make $bK_{\mathrm{PS}}$ differ from $M$ already in the one-emission coefficient. A real-only coefficient and equality with the reference near the shower cutoff are therefore distinct tests.

A separate Born-shower measurement records ordinary would-be emissions on 400k true Born events. It excludes forced heavy conversions and their lower-scale descendants. Here the comparison uses a common Born PDF scale, frozen set 15, a uniform starting-scale variate and the ordinary backward support. The hard integrator uses the corresponding underlying Born floor. Above 1 GeV the undamped $M_B$ is $2387.03\pm3.05$ pb. Integrating the damping at the *evolution* scale gives $1712.71\pm1.70$ pb. The shower gives $1723.88\pm3.15$ pb, leaving $11.17\pm3.57$ pb. Above 2 GeV that residual is $4.42\pm3.17$ pb. Removing the regulator by reweighting separate low-regulator showers gives a residual against $M_B$ of $4.03\pm4.52$ pb above 1 GeV. The first residual is about three statistical standard errors. These controlled inputs differ from the production shower. The calculation establishes the dominant effect of the regulator and leaves room for smaller differences in mappings, support and shower rates.

## Assessment

The large suppression in the initial calculation is explained by the missing ISR infrared regulator. The later shoulder is associated with the finite onset of the real weight restored at the handoff. A smooth restoration and its matching debit reduce that feature with the stated fixed-order, signed-weight and localization checks. The low-scale Sudakov itself stays finite. There is no indication that an instability of its continuation below the floor is required to explain the step.

The residual depends on the first-emission law, its normalization and the PDF convention. A universal agreement with Δ in this region is unsupported. The generator profile is a controlled infrared variation with its own uncertainty. It does not supply a nonperturbative model for the measured dilepton spectrum. We keep it optional and keep the broader radiation prescription unchanged.

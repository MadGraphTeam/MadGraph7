"""Unit and statistical tests of the first-emission module deltar_first.f90.

The real Template/NLO/SubProcesses/deltar_first.f90 (or $DELTAR_FIRST_SOURCE)
is compiled with the driver first_test.f90 using gfortran -std=f2008
-fcheck=all, IEEE traps on invalid/zero/overflow and signalling-NaN locals.
Each driver case prints "name value error" lines (error = Monte Carlo
standard error, 0 if deterministic); every reference below is analytic.
All samples use fixed seeds, statistical checks allow 5 sigma.

Notation as in local_radiation/two_lists.md: k = K/g, target = R_s/(B g),
h = B E (target - k) is the H* weight, A_L = base - debit(other list), and
w = [h + E k A_L]/2, w0 = sum_L E0_L A_L / 2. The Eq. (49) analogue of
MCatNLO_Delta_toy_model_v009.pdf is w = R_s/(2g) + O(a^2) per list although
H* = R_s - B K is O(a) and may be negative.

Run (from the workspace root, after `source env.sh`):
  pytest -p no:cacheprovider --basetemp=<scratch> <this file>
"""
import math
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
SOURCE = Path(os.environ.get('DELTAR_FIRST_SOURCE',
                             HERE.parents[3] / 'Template' / 'NLO' / 'SubProcesses' / 'deltar_first.f90'))
DRIVER = HERE / 'first_test.f90'
FLAGS = ['-std=f2008', '-fcheck=all', '-ffpe-trap=invalid,zero,overflow',
         '-finit-real=snan', '-g', '-fbacktrace', '-O0']
SIGMAS = 5.0


@pytest.fixture(scope='module')
def driver(tmp_path_factory):
    compiler = shutil.which(os.environ.get('FC', 'gfortran'))
    if compiler is None:
        pytest.skip('gfortran not found (source env.sh)')
    build = tmp_path_factory.mktemp('first_build')
    exe = build / 'first_test'
    result = subprocess.run([compiler, *FLAGS, '-J', str(build), str(SOURCE), str(DRIVER), '-o', str(exe)],
                            capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    return exe


def run(exe, case, *args):
    result = subprocess.run([str(exe), case, *map(str, args)], capture_output=True, text=True, timeout=600)
    assert result.returncode == 0, result.stdout + result.stderr
    values = {}
    for line in result.stdout.splitlines():
        name, value, error = line.split()
        values[name] = (float(value), float(error))
    return values


def agree(values, name, expected, sigmas=SIGMAS, atol=1e-12):
    value, error = values[name]
    assert abs(value - expected) <= sigmas * error + atol, f'{name}: {value} +- {error}, expected {expected}'


def integral(f, a, b, nodes=200):
    x, w = np.polynomial.legendre.leggauss(nodes)
    t = 0.5 * (b - a) * x + 0.5 * (b + a)
    return 0.5 * (b - a) * float(np.dot(w, f(t)))


def trapezoid(y, x):
    return float(np.sum(0.5 * (y[1:] + y[:-1]) * np.diff(x)))


# ------------------------------------------------------------ proposal ---

def test_massive_proposal_law(driver):
    """No hole at y=0 for a massive sister. Compare the independent
    analytic volume and the Poisson mean including both xi branches."""
    c, length, mass, xmin, ymin = .68, 6.5, .13, 1e-6, 5e-7
    out = run(driver, 'proposal', c, length, 120_000, 53, 1e-25, xmin, ymin, 0, mass)
    xlo = math.exp(-length) / 4
    mu = c / 4 * math.log(1 / xlo) * math.log((1 + mass) / (ymin + mass))
    agree(out, 'n', mu)
    agree(out, 'empty', math.exp(-mu))
    agree(out, 'inverse_density', 1 - math.sqrt((xlo - xmin) / (1 - xmin)))
    agree(out, 'logx', -mu * math.log(xlo) / 2)
    agree(out, 'phi_below_0.3', .3 * mu)


def test_ordered_complement_preserves_harder_emissions_and_signed_rate(driver):
    out = run(driver, 'debit')
    for screen in (0, 1, 2):
        for part in ('points', 'empty', 'above', 'sum'):
            agree(out, f'{part}_{screen}', 0)
    agree(out, 'no_mark', 0)


@pytest.mark.parametrize("shape", [1, 2])
@pytest.mark.parametrize("beams,colour", [
    ((2, -2), 8 / 3), ((-1, 21), 13 / 3), ((21, 4), 13 / 3),
    ((21, 21), 6), ((22, -5), 4 / 3)])
def test_profile_integral_and_limits(driver, shape, beams, colour):
    q, p0, alpha = 1.0, 2.0, .23920589

    def profile(t, b=beams, cut=q, hard=90., choice=shape):
        return run(driver, 'profile', t, cut, p0, alpha, *b, hard, choice)['profile'][0]

    assert profile(q - .1) == profile(q) == 0
    assert profile(p0) == profile(2.01) == profile(25.) == 1
    assert profile(q, cut=p0) == profile(1.7, cut=2.1213) == 1
    assert profile(q, choice=0) == profile(1.1, choice=0) == 1
    # Direct quadrature of the positive rate, independently of its primitive.
    for cut, hard in ((q, 90.), (.5, 600.), (1.85, .1)):
        h = max(0., math.log(hard / (p0 - cut))) if shape == 2 else 0.
        def rate(t):
            u = (t - cut) / (p0 - cut)
            return 2 * alpha * colour / math.pi * (-np.log(u) + h * (1-u)) / (t - cut)
        last = 0
        for x in (.02, .25, .7, .95):
            t = cut + x * (p0 - cut)
            result = profile(t, cut=cut, hard=hard)
            assert last < result < 1
            assert result == profile(t, beams[::-1], cut=cut, hard=hard)
            assert result == pytest.approx(math.exp(-integral(rate, t, p0, 64)), abs=1e-12)
            last = result
    # For positive coloured incoming legs both end slopes are zero.
    assert profile(q + 1e-8) / 1e-8 < 1e-6
    assert (1 - profile(p0 - 1e-7)) / 1e-7 < 1e-6


@pytest.mark.parametrize("screen", [0, 1, 2])
def test_restoration_opposite_list_debit_at_ties(driver, screen):
    trials = [run(driver, 'restore', d, screen, 1.) for d in (0, 1, 2)]
    for v in trials:
        for key in ('higher', 'local', 'sum'):
            agree(v, key, 0.)
    # Only the hard marks strictly above the real veto it in each list.
    agree(trials[0], 'credit', .35 * .85 * .75 * (.7 if screen == 1 else -.3))
    if screen == 1:
        for key in ('credit', 'absolute'):
            assert trials[0][key][0] > trials[1][key][0] > trials[2][key][0]


@pytest.mark.parametrize("shape", [1, 2])
def test_profile_coupling_power(driver, shape):
    # The removed credit is second order. Its redistribution to a W
    # needs a further emission, so starts one power later.
    def diff(scale):
        v = run(driver, 'restore', shape, 1, scale)
        u = run(driver, 'restore', 0, 1, scale)
        return np.array([v[key][0] - u[key][0] for key in ('credit', 'empty', 'marks')])
    x, y = diff(1 / 512), diff(1 / 1024)
    assert x[0] < 0 < min(x[1:])
    np.testing.assert_allclose(x/y, [4, 4, 8], rtol=.008)


def test_native_split_and_crossed_complement(driver):
    out = run(driver, 'native')
    for choice in (1, 2):
        for part in ('rate', 'fixed', 'running', 'remnant'):
            agree(out, f'{part}_{choice}', 0)
    agree(out, 'no_list', 1)
    agree(out, 'f1', .8 * .55)
    agree(out, 'f2', .75)
    for part in ('empty', 'one', 'two', 'total'):
        agree(out, f'cross_{part}', 0)


def test_triangle_proposal_law(driver):
    """Poisson count and Campbell sums for density c/(u v) on 2s + t < L."""
    c, length, lists = 0.7, 5.0, 100_000
    v = run(driver, 'proposal', c, length, lists, 11)
    mu = c * length**2 / 4
    agree(v, 'n', mu)
    agree(v, 'empty', math.exp(-mu))
    assert abs(v['n_var'][0] - mu) < SIGMAS * math.sqrt((mu + 2 * mu**2) / lists)
    # Lebesgue measure of the support {u^2 v > e^-L}: proposal and density agree.
    agree(v, 'inverse_density', (1 - math.exp(-length / 2))**2)
    agree(v, 'u', c * (length - 2 + 2 * math.exp(-length / 2)))
    agree(v, 'v', c * (length - 1 + math.exp(-length)) / 2)
    agree(v, 'phi_below_0.3', 0.3 * mu)
    agree(v, 'inner_triangle', mu / 4)
    agree(v, 'logx', c * length**3 / 12)
    agree(v, 'logy', c * length**3 / 6)
    assert v['density_inside'][0] == pytest.approx(1, rel=1e-14)
    assert v['density_outside'][0] == 0 and v['density_phi'][0] == 0


@pytest.mark.parametrize('c, length, ell, xi_min, angle_min, seed', [
    (0.5, 4.0, 3.0, 1e-3, 1e-4, 12),
    (0.68, 6.5, 2.0, 1e-6, 5e-7, 13),       # deltar_local.f regulators, sqrt(s)/qcut ~ 700
])
def test_isr_chart_proposal_law(driver, c, length, ell, xi_min, angle_min, seed):
    """Chart branch used in production: density c/4 per dlog x dlog y, thinned
    to max(x, 2 sinh(ell x/2)) sqrt(y) > e^-L inside the regulated rectangle."""
    lists = 100_000
    v = run(driver, 'proposal', c, length, lists, seed, ell, xi_min, angle_min)
    big_y = -math.log(angle_min)

    def cut(big_x):
        x = np.exp(-big_x)
        return np.clip(2 * (length + np.log(np.maximum(x, 2 * np.sinh(0.5 * ell * x)))), 0, big_y)

    big_x = np.linspace(0, -math.log(xi_min), 400_001)
    y = cut(big_x)
    mu = c / 4 * trapezoid(y, big_x)
    agree(v, 'n', mu)
    agree(v, 'empty', math.exp(-mu))
    assert abs(v['n_var'][0] - mu) < SIGMAS * math.sqrt((mu + 2 * mu**2) / lists)
    agree(v, 'phi_below_0.3', 0.3 * mu)
    agree(v, 'logx', c / 4 * trapezoid(big_x * y, big_x))
    agree(v, 'logy', c / 4 * trapezoid(y**2 / 2, big_x))
    agree(v, 'u', c / 4 * trapezoid(np.sqrt((np.exp(-big_x) - xi_min) / (1 - xi_min)) * y, big_x))
    # Lebesgue measure of the support in the (u, v) cube.
    u = np.linspace(0, 1, 400_001)
    y_cut = np.exp(-cut(-np.log(xi_min + (1 - xi_min) * u**2)))
    agree(v, 'inverse_density', trapezoid(1 - np.sqrt((y_cut - angle_min) / (1 - angle_min)), u))
    assert v['density_phi'][0] == 0 and v['density_outside'][0] == 0


def test_backward_collinear_proposal(driver):
    """Integrate both intensity channels over log y, then log x.
    The extra channel is uniform in x, with its own transverse profile.
    A wrong mixture can get the counts right and still bias 1/g.
    """
    c, length, ell, band = 0.52, math.log(125), 6., 5./125
    xi, angle = 1.e-6, 5.e-7
    v = run(driver, 'proposal', c, length, 80_000, 7781, ell, xi, angle, band)
    xlog = np.linspace(0, -math.log(xi), 200_001)
    x = np.exp(-xlog)
    tau = 2*np.sinh(ell*x/2)
    ylog = np.clip(2*(length+np.log(np.maximum(x, tau))), 0, -math.log(angle))
    a = (tau/band)**2
    band_integral = ylog + np.log1p(a*np.exp(-ylog)) - np.log1p(a)
    intensity = c/4*(ylog + ell*x*band_integral)
    mu = trapezoid(intensity, xlog)
    agree(v, 'n', mu)
    agree(v, 'logx', trapezoid(xlog*intensity, xlog))
    agree(v, 'u', trapezoid(np.sqrt(np.maximum(x-xi, 0)/(1-xi))*intensity, xlog))
    u = np.sqrt(np.maximum(x-xi, 0)/(1-xi))
    vmin = np.sqrt(np.maximum(np.exp(-ylog)-angle, 0)/(1-angle))
    agree(v, 'inverse_density', -trapezoid(1-vmin, u))
    agree(v, 'phi_below_0.3', 0.3*mu)


# ----------------------------------------------------- order competition ---

def test_order_competition_is_exact(driver):
    """Same-site marks exclude each other, ties go to the smaller site, and
    survive*k and empty equal a brute-force enumeration of all emissions."""
    v = run(driver, 'compete')
    expected = {'same_site_hard': 0.3, 'same_site_soft': 0.4 * 0.5, 'same_site_other': 0.5 * 0.7,
                'same_site_empty': 0.3 * 0.5, 'tie_1': 0.5, 'tie_2': 0.25, 'tie_3': 0.125,
                'tie_empty': 0.125, 'no_sites_empty': 1.0}
    for name, value in expected.items():
        assert v[name][0] == pytest.approx(value, abs=1e-15), name
    assert v['enumeration_dev'][0] < 1e-13
    assert v['survival_outside'][0] == 0


# ------------------------------------------------- two-list estimator ---

LISTS = dict(c=0.5, length=6.0, k1=0.3, kappa2=0.6, q0=0.01, born=1.0, base=1.25)
THRESHOLDS = (0.01, 0.05, 0.3)
RUNS = {'mixed': ((1.4, 0.5), 101), 'negative': ((0.4, 0.4), 202)}
PAIRS = 200_000


class Lists:
    """Analytic toy model of first_test.f90 'lists'. With s = log 1/u,
    t = log 1/v, l = 2s + t the proposal is c ds dt dphi on l < L. Mark 1:
    q = e^-l, k1; mark 2: q = e^-t, kappa2 phi; no hazard for q <= q0. The
    Sudakov is Pi(e^-lam) = exp(-Lam(lam)) for lam <= lam0 = log 1/q0."""

    def __init__(self, c, length, k1, kappa2, q0, born, base, tau):
        self.c, self.length, self.k1, self.kappa2, self.born, self.tau = c, length, k1, kappa2, born, tau
        self.lam0 = min(-math.log(q0), length)
        self.pi0 = math.exp(-self.lam(self.lam0))
        self.debit = born * sum((t - 1) * self.prob(i, q0) for i, t in enumerate(tau))
        self.a = base - self.debit
        assert self.prob(0, q0) + self.prob(1, q0) + self.pi0 == pytest.approx(1, abs=1e-13)

    def lam(self, x):
        c, length = self.c, self.length
        return c * (self.k1 * x**2 / 4 + self.kappa2 / 2 * (length * x - x**2 / 2) / 2)

    def prob(self, mark, x):
        """Probability that the hardest emission is `mark` with q > x >= q0."""
        top = min(-math.log(x), self.lam0)
        if mark == 0:
            return self.c * self.k1 * integral(lambda l: np.exp(-self.lam(l)) * l / 2, 0, top)
        return self.c * self.kappa2 / 2 * integral(lambda t: np.exp(-self.lam(t)) * (self.length - t) / 2, 0, top)

    def same_list_w0(self, base):
        """E[sum_L E0_L (base - debit_L)]/2 for a common tau: the debit of a
        list is B (tau-1)(1-E0_L), so E[E0^2] = exp(-int g (1-(1-k)^2)) enters."""
        tau, = set(self.tau)
        c, k1, kappa2, lam0 = self.c, self.k1, self.kappa2, self.lam0
        a1, a2 = lam0**2 / 4, (self.length * lam0 - lam0**2 / 2) / 2   # areas, a1 inside a2
        e0_squared = math.exp(-c * (2 * k1 * a1 + kappa2 * a2 - k1**2 * a1 - k1 * kappa2 * a1 - kappa2**2 / 3 * a2))
        return self.pi0 * (base - self.born * (tau - 1)) + self.born * (tau - 1) * e0_squared


@pytest.fixture(scope='module')
def lists(driver):
    out = {}
    for name, (tau, seed) in RUNS.items():
        p = LISTS
        out[name] = (Lists(**p, tau=tau),
                     run(driver, 'lists', p['c'], p['length'], p['k1'], p['kappa2'], p['q0'], *tau,
                         p['born'], p['base'], PAIRS, seed, *THRESHOLDS))
    return out


@pytest.mark.parametrize('name', RUNS)
def test_marked_poisson_matches_sudakov(lists, name):
    """Continuous marked Poisson list + compete: E[E0] = Pi(q0) and the
    hardest emission per mark above x has the exact Sudakov law."""
    model, v = lists[name]
    agree(v, 'E0', model.pi0)
    for i in range(2):
        for j, x in enumerate(THRESHOLDS):
            agree(v, f'P{i+1}_{j+1}', model.prob(i, x))


@pytest.mark.parametrize('name', RUNS)
def test_cross_list_estimator_is_unbiased(lists, name):
    """E[w] = Pi [R_s - B K + K A] and E[w0] = Pi(q0) A with A = base - int H*,
    for positive (tau > 1) and negative (tau < 1) H* marks."""
    model, v = lists[name]
    agree(v, 'debit', model.debit)
    agree(v, 'w0', model.pi0 * model.a)
    for i, tau in enumerate(model.tau):
        for j, x in enumerate(THRESHOLDS):
            agree(v, f'W{i+1}_{j+1}', model.prob(i, x) * (model.born * (tau - 1) + model.a))


def test_same_list_debit_is_biased(lists):
    """Debiting a list's OWN hard integral correlates it with E0: the sum rule
    survives but the empty (S0) weight shifts by B (tau-1) Var(E0)."""
    model, v = lists['negative']
    biased = model.same_list_w0(LISTS['base'])
    unbiased = model.pi0 * model.a
    agree(v, 'w0_same', biased)
    assert abs(biased - unbiased) > 10 * v['w0_same'][1]
    _, mixed = lists['mixed']
    assert abs(mixed['w0_same'][0] - mixed['w0'][0]) > 10 * (mixed['w0_same'][1] + mixed['w0'][1])


# ------------------------------------------------------- Eq. (49) etc. ---

def test_first_order_cancellation_before_abs(driver):
    """split_real -> combine_first at fixed lists with R, M = O(a): H* < 0 at
    O(a) where M > R, yet w - B target/2 = O(a^2) and w > 0 before abs."""
    v = run(driver, 'eq49')
    for k in range(1, 5):
        a = v[f'a_{k}'][0]
        assert v[f'formula_{k}'][0] < 1e-13          # two_lists.md closed form
        assert v[f'sum_rule_{k}'][0] < 1e-14
        assert v[f'dead_{k}'][0] == 0                 # failed real, unresolved rows
        assert v[f'h_row1_{k}'][0] < -1e-3            # negative H*, order a
        assert v[f'neg_h_{k}'][0] > 0
        assert 1e-2 < v[f'hdev_{k}'][0] < 10          # H alone misses R_s at O(a)
        assert v[f'resid_{k}'][0] < 10                # combined: O(a^2)
        if a <= 1e-2:
            assert v[f'w_row1_{k}'][0] > 0 and v[f'neg_w_{k}'][0] == 0
    # Coefficients converge: genuinely first order in h, second order in w - R_s.
    assert v['resid_4'][0] == pytest.approx(v['resid_3'][0], rel=1e-2)
    assert v['hdev_4'][0] == pytest.approx(v['hdev_3'][0], rel=1e-2)
    assert v['h_ratio_one'][0] == 0


@pytest.fixture(scope='module')
def limits(driver):
    return {k: value for k, (value, _) in run(driver, 'limits').items()}


def test_split_real_limits(limits):
    """Zero Born, failed or negative reals, projection below q0, hard
    complement F = R - R_s, screen, M window, |H*| <= (r-1) B K, soft limit."""
    for name in ('zero_born', 'no_screen', 'real_fails', 'negative_real', 'unresolved',
                 'negative_prob', 'remnant_range', 'saturated_sum'):
        assert limits[name] == 0, name
    for name in ('complement', 'prob_sum_excess', 'complement_dev', 'window_dev', 'hstar_bound_dev'):
        assert limits[name] < 1e-13, name
    assert limits['resolved_min_prob'] > 0
    assert limits['soft_ratio_dev'] < 1e-4


def test_combine_and_resolution_limits(limits):
    for name in ('empty_lists', 'zero_born_pipeline', 'res_beam', 'res_back_to_back', 'res_symmetric',
                 'res_collinear', 'res_zero_energy'):
        assert limits[name] < 1e-12, name
    assert limits['res_massive_rest'] < 1e-12
    assert limits['signed_formula'] < 1e-14
    assert limits['signed_negative'] > 0       # signed weights are reported, not hidden


@pytest.mark.parametrize('case, message', [
    ('stop_folds', r'Poisson list exceeds'),
    ('stop_chart', r'invalid radiation chart endpoints'),
    ('stop_lists', r'invalid first-emission list sizes'),
    ('stop_negative', r'invalid proposal probability'),
    ('stop_infinite', r'invalid proposal probability'),
    ('stop_rate', r'invalid total rate'),
])
def test_guards_stop(driver, case, message):
    result = subprocess.run([str(driver), case], capture_output=True, text=True, timeout=60)
    assert result.returncode != 0 and 'guard did not stop' not in result.stdout
    assert re.search(r'DeltaR:.*' + message, result.stderr), result.stderr


def test_generation_cut_support_and_projected_weight(driver):
    """A missing real carrier excludes a radiative row, not its projection.

    With B = 2, g = 1, q = pT0 = 2 and M = 2 the sole active mark
    has regulator 1/2, K/g = 1.2/2 and strength K/g + (1 - 2)/4.
    Its label-averaged response is K/(2g) times the change of the
    anchor. The empty event absorbs the balance. No sum over signs
    is used when checking the failed rows.
    """
    values = run(driver, 'cuts')
    for name in ('failed_site', 'failed_mark', 'rejected_0', 'rejected_1', 'real_only'):
        agree(values, name, 0, atol=0)
    agree(values, 'active_hazard', 0.6)
    agree(values, 'active_target', 0.35)
    agree(values, 'active_projection', 0.5)
    for i in (0, 1):
        agree(values, f'complement_{i}', 0.25)
    agree(values, 'projected_w', -0.25 * 0.3)
    agree(values, 'projected_empty', -0.25 * 0.7)


def test_signed_thinning_projection_and_evolution_order(driver):
    """A nonzero regulator preserves the full real unless explicitly projected.
    Signed survival is required above unit intensity, including in F."""
    result = {k: v for k, (v, _) in run(driver, 'controls').items()}
    assert result.pop('evolution_in') > 0
    expected = {'kept', 'regulator', 'kept_hard', 'projected', 'isr', 'massive',
                'masked_hazard', 'masked_restore', 'blocked', 'restore_before_cap',
                'restore_no_born', 'restore_subcut',
                'ptorig', 'boost', 'massless', 'ptorig_light', 'durham_out',
                'forward', 'far_beam', 'backward', 'null_isr', 'aligned', 'opposite',
                'f_beam', 'w_evol', 'f_evol', 'f_lower', 'f_final'}
    expected.update(f'{k}_{cap}' for k in ('cap', 'screen_identity', 'survival', 'unit', 'signed_loss')
                    for cap in (0, 1, 2))
    assert set(result) == expected
    for name, diff in result.items():
        assert abs(diff) < 2e-12, (name, diff)

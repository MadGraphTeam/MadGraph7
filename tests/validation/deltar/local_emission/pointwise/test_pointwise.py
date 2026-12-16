"""Pointwise Eq. (49) checks of the CURRENT v6 deltar_mode=3 code on actual
QCD points: deltar_kernel=1, deltar_sudakov_remnant=T, deltar_run_hard=F,
MadGraph7 09e7045f0d (deltar_local.f / deltar_first.f90 hashes in
instrument.KNOWN_V6 and evidence/v6/<chan>/PROVENANCE.txt).

Evidence per channel in evidence/v6/<chan>/ (README.md says how to remake it):
  PROVENANCE.txt     export, P dir, grids, hashes, settings, commands
  identity.txt       ref/off/on byte comparison of events and audits
  summary.json       pointwise.py over every point of the private run (+ mirror)
  xy_imode1.json     X folds against Poisson lists on imode-1 points
  audit_classes.json pointwise.py --audit first_audit.dat (integrand-level classes)
  tables.md          pointwise.py --tables summary.json xy_imode1.json audit_classes.json
  head.dat.gz        selected points of the observed run (re-analysed here)
  mirror_head.dat.gz selected points with the Poisson sites put on X points

Run: OPENBLAS_NUM_THREADS=1 pytest -p no:cacheprovider <this dir>
(numpy only, no compiler; test_legacy_v3.py covers the v3 evidence.)
"""
import os

os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import copy  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
from functools import lru_cache  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

import instrument  # noqa: E402
import pointwise as pw  # noqa: E402

EVIDENCE = Path(__file__).resolve().parent / 'evidence' / 'v6'
CHANNELS = sorted(p.name for p in EVIDENCE.iterdir() if (p / 'summary.json').exists()) if EVIDENCE.exists() else []
EXACT = 1e-13
Y_TYPES = {1, 8, 9, 10, 13}     # real and H-side MC/G lines only on Poisson sites


@lru_cache(None)
def full(chan):
    return json.loads((EVIDENCE / chan / 'summary.json').read_text())


@lru_cache(None)
def head(chan):
    return pw.report(pw.analyse(EVIDENCE / chan / 'head.dat.gz'))


@lru_cache(None)
def xy(chan):
    p = EVIDENCE / chan / 'xy_imode1.json'
    return json.loads(p.read_text()) if p.exists() else None


@pytest.fixture(params=CHANNELS)
def chan(request):
    return request.param


def test_priority_channels_present():
    assert {'top', 'dy'} <= set(CHANNELS)


def test_provenance_is_the_v6_anchor_code(chan):
    prov = (EVIDENCE / chan / 'PROVENANCE.txt').read_text()
    for name, digest in instrument.KNOWN_V6.items():
        assert f'{digest}  {name}' in prov, name
    h = full(chan)['header']
    assert (h['version'], h['kernel'], h['remnant'], h['run_hard'], h['running']) == ('v6', 1, True, False, True)
    assert (h['qcut'], h['ratio'], h['density']) == (1.0, 1.5, 1.0)


def test_observation_leaves_events_and_audits_unchanged(chan):
    lines = [l for l in (EVIDENCE / chan / 'identity.txt').read_text().splitlines() if ' ref vs ' in l]
    assert len(lines) == 6
    assert all(' identical ' in l for l in lines), lines


@lru_cache(None)
def audit(chan):
    return json.loads((EVIDENCE / chan / 'audit_classes.json').read_text())


def test_tables_are_regenerated_from_the_json(chan):
    """tables.md is exactly pointwise.tables(summary, xy_imode1, audit_classes)."""
    assert pw.tables(full(chan), xy(chan), audit(chan)) == (EVIDENCE / chan / 'tables.md').read_text()


def test_readme_overview_is_current():
    """README.md carries pointwise.overview() of evidence/v6 verbatim."""
    text = (EVIDENCE.parent.parent / 'README.md').read_text()
    block = text.split('<!-- overview start -->\n')[1].split('<!-- overview end -->')[0]
    assert block == pw.overview(pw.load_evidence(EVIDENCE))


def test_integrand_level_classes(chan):
    """first_audit.dat of the same run: exact ratios of integrals before
    unweighting; they must agree in sign structure with the point sums."""
    a, s = audit(chan), full(chan)
    assert a['all']['closure'] < 1e-12 and a['trials'] >= s['points']
    assert a['w']['neg_fraction'] < s['negative_fraction']['h']   # H* alone is more negative than W
    assert a['f']['neg_fraction'] < 1e-9


@pytest.mark.parametrize('source', ['head', 'full'])
def test_replay_identities_before_abs(chan, source):
    s = head(chan) if source == 'head' else full(chan)
    v = s['v6']
    assert s['points'] > 0 and v['n_w'] > 0
    assert s['replay'] < EXACT          # replica == production k, y, F, F^(l), base, half_diff, W, H*, S0, E0, debits
    assert s['native'] < EXACT          # r and C (types 8,9,10,13 incl. G) from the raw weight lines
    assert s['sum_rule'] < EXACT        # S0 + sum W = N_X - sum F_dep at every point
    assert s['cancel'] < 1e-12          # W = E[B y + k (A - B)]/2
    assert v['explicit_cancel'] < 1e-12  # W = E/(2D)[B Rs + m (run A - B)]: -B E m/D of H* cancelled
    assert v['crossed'] < EXACT and v['crossed_rows'] > 0   # A_l = N - F^(3-l) - debit_(3-l)
    assert set(s['y_types']) <= Y_TYPES
    assert {1, 2, 13} <= set(s['x_types'])


LAMS = [2.0 ** -j for j in range(0, 31, 2)]
POWERS = {'order_w1': 1, 'order_h1': 1, 'order_w2': 3, 'order_s0': 2, 'order_wf': 2}


def tail_power(res, lams=LAMS, floor=1e-14):
    """Local power of the residual between the last two lam (going down)
    where it is still above the rounding floor."""
    pairs = [(a, b, la, lb) for a, b, la, lb in zip(res, res[1:], lams, lams[1:]) if a > floor and b > floor]
    a, b, la, lb = pairs[-1]
    return math.log(a / b) / math.log(la / lb)


@pytest.mark.parametrize('source', ['head', 'full'])
def test_eq49_coupling_expansion(chan, source):
    """W/lam - W1 = O(lam), H*/lam - H1 = O(lam), W - lam W1 - lam^2 W2 = O(lam^3),
    S0 - B - lam W0_1 = O(lam^2), 2 g W flat/B + F - lam R = O(lam^2): the power
    measured on lam in [2^-20, 2^-14] (moved up past the rounding floor) is within
    0.03 of the order on every row but at most 3 per residual, and those few
    (listed in tables.md) still fall as lam^order once the window is past the
    higher-order terms (small leading coefficient)."""
    s = head(chan) if source == 'head' else full(chan)
    assert s['n_W1_neg'] == 0                                  # leading W = B Rs/(2 flat g) >= 0
    assert s['n_H1_neg'] > 0                                   # while H* is first-order negative
    for k, e in POWERS.items():
        p, off = s[k]['power'], s[k]['outside_0.03']
        assert p['n'] > 0 and abs(p['median'] - e) < 0.01, (k, p)
        assert off <= len(s[k]['worst']) <= 3, (k, off)
        for w in s[k]['worst']:
            assert abs(tail_power(w['residual_vs_lam']) - e) < 0.03, (k, w)


def test_negative_weights_versus_coupling(chan):
    """Negative H* is O(lam); negative W, the sum of H and S origins, is O(lam^2)."""
    rows = sorted(((float(k), v) for k, v in full(chan)['negatives_vs_lam'].items()), reverse=True)
    small = [v for lam, v in rows if lam < 1e-3]
    assert all(v['neg_w'] == 0 for v in small)
    first = [v['neg_h'] for v in small]          # lam = 2^-10 ... 2^-30
    assert min(first) > 0
    dev = [abs(x / first[-1] - 1) for x in first[:-1]]
    assert dev[0] < 1e-2                          # approaches its limit linearly in lam
    assert all(b <= max(0.3 * a, 1e-9) for a, b in zip(dev, dev[1:])), dev
    assert all(v['neg_native'] > 0 for v in small)


def test_kernel_anchored_to_native_counterterm(chan):
    """Kernel 1: m = min(max(0, C), r R); H* < 0 exactly where the native R - C < 0
    (up to marks with zero survival); W < 0 needs run A < (1 - 1/r) B."""
    v = full(chan)['v6']
    assert v['n_h_neg'] <= v['n_nat_neg'] and v['n_nat_neg'] > 0
    assert v['n_w_neg'] < v['n_h_neg']
    assert v['bound_violations'] == 0
    assert v['m_over_C']['max'] <= 1.0 + 1e-15
    my = v['marks']['Y']
    assert my['native'] > 0 and my['kernel_clamp'] > 0 and my['target_clamp'] > 0


def test_all_classes_are_accounted(chan):
    s = full(chan)
    n = s['negative_fraction']
    for k in ['W', 'S0', 'F', 'all_classes']:
        assert 0 <= n[k] < 1, k
    assert n['W'] < n['h'] < 1                       # the S origin removes most of the negative H*
    assert s['v6']['n_S0'] > 0 and s['v6']['n_F'] > 0


def test_x_and_y_carry_the_same_real(chan):
    m = pw.mirror_check(EVIDENCE / chan / 'mirror_head.dat.gz')
    assert m['pairs'] > 0 and m['resolved_pairs'] > 0
    for key in ['r', 'r_over_b', 'm', 'm13', 'q', 'res', 'flat', 'g', 'fac', 'sum_rule']:
        assert m[key] < 1e-12, key
    assert m['other_legs_zero']
    f = full(chan)['mirror']
    for key in ['r', 'r_over_b', 'm', 'm13', 'q', 'res', 'flat', 'g', 'fac']:
        assert f[key] < 1e-12, key
    e = xy(chan)
    if e is not None:   # stochastic, imode-1 (integration measure) points
        for k, val in e.items():
            if val['x_mean'] or val['y_mean']:
                assert val['points'] > 100 and abs(val['pull']) < 4, (k, val)


def test_branch_coverage_over_channels():
    """Every split_real branch is met on actual points of some channel."""
    tot = {}
    for c in CHANNELS:
        for side in ('X', 'Y'):
            for k, val in full(c)['v6']['marks'][side].items():
                tot[k] = tot.get(k, 0) + val
    absent = {k for k, val in tot.items() if val == 0}
    assert absent <= {'real_negative', 'C_negative', 'born_fail', 'floor', 'outside_g', 'C_without_R'}, absent


# ------------------------------------- v6 branches on modified head rows ---

def first_point(chan='top'):
    for hdr, pt in pw.parse(EVIDENCE / chan / 'head.dat.gz', 1):
        return hdr, pt


def expansion_ok(pt, row, hdr):
    """Sum rule at every lam; measured powers of the residuals."""
    co = pw.coefficients(pt, row, hdr)
    for lam in LAMS:
        ev = pw.evaluate(pt, row, hdr, lam)
        assert abs(ev['w0'] + ev['w'].sum() - ev['base']) <= 1e-13 * max(abs(ev['base']), abs(row.born), 1)
    if pt.ny and row.born:
        scan = pw.lam_scan(pt, row, hdr, co, LAMS)
        for key, p in [('w1', 1), ('h1', 1), ('w2', 3), ('s0', 2), ('wf', 2)]:
            o = pw.robust_order(scan, key)
            assert o == math.inf or abs(o - p) < 0.03, (key, o)
    return pw.evaluate(pt, row, hdr, 1.0), co


@pytest.mark.parametrize('c', ['top', 'dy'])
def test_replica_crossed_remnant(c):
    """F^(l) carries the survival against list l only; A_1 uses F^(2)."""
    hdr, pt = first_point(c)
    row = pt.rows[0]
    ev = pw.evaluate(pt, row, hdr, 1.0)
    nx = pt.naux
    F1, F2 = ev['fx'][:nx, 0].sum(), ev['fx'][:nx, 1].sum()
    raw = ev['fin'][:nx].sum()
    assert F1 <= raw + 1e-15 * abs(raw) and F2 <= raw + 1e-15 * abs(raw)
    assert ev['A'][0] == pytest.approx(row.nlo - F2 - ev['debit'][1], rel=1e-13, abs=1e-13 * abs(row.born))
    assert ev['A'][1] == pytest.approx(row.nlo - F1 - ev['debit'][0], rel=1e-13, abs=1e-13 * abs(row.born))
    # without the remnant both copies are the raw F and half_diff vanishes
    plain = dict(hdr, remnant=False)
    ev0 = pw.evaluate(pt, row, plain, 1.0)
    assert ev0['half_diff'] == 0 and np.array_equal(ev0['fx'][:nx, 0], ev0['fin'][:nx])


def test_replica_running_factor_breaks_cancellation_only_beyond_first_order():
    """run_hard F: W = E/(2D)[B Rs + m (run A - B)]. With run -> 0 the
    Born part of the S emission vanishes and the -B E m/D of H* survives;
    at fixed run it is O(lam^2), since run(lam) = 1 + O(lam)."""
    hdr, pt = first_point('top')
    row = copy.deepcopy(pt.rows[0])
    row.data['fac'] = row.data['fac'] * 0 + 1e-14
    row.data['rho'] = row.data['rho'] * 0 + 1.0
    ev = pw.evaluate(pt, row, hdr, 1.0)
    nx = pt.naux
    w, h = ev['w'].T, ev['h'].T
    assert np.allclose(w, 0.5 * h, rtol=1e-6, atol=1e-12 * np.abs(h).max())
    assert (h < 0).any() and (w < 0).sum() == (h < 0).sum()
    expansion_ok(pt, row, hdr)


def test_replica_born_cut_failure_and_empty_lists():
    hdr, pt = first_point('dy')
    row = copy.deepcopy(pt.rows[0])
    row.born, row.flat[:] = 0.0, 0.0
    ev, co = expansion_ok(pt, row, hdr)
    nx = pt.naux
    assert not ev['w'].any() and not ev['k'].any()
    assert np.allclose(ev['fin'][:nx], row.data['r'][:nx], rtol=0, atol=0)   # whole real, even below q0
    assert np.allclose(ev['fx'][:nx, 0], ev['fin'][:nx], rtol=0, atol=0)      # nothing to survive
    hdr, pt = first_point('top')
    for e1 in (0, pt.ny):            # one list empty: its survival is one, its F^(l) is the raw F
        p2, row = copy.deepcopy(pt), copy.deepcopy(pt.rows[0])
        row.ends = (e1, pt.ny)
        ev, co = expansion_ok(p2, row, hdr)
        empty_list = 0 if e1 == 0 else 1
        assert np.allclose(ev['fx'][:pt.naux, empty_list], ev['fin'][:pt.naux], rtol=0, atol=0)
        assert ev['empty'][empty_list] == 1.0


def test_replica_signed_and_clamped_counterterm():
    hdr, pt = first_point('top')
    nx = pt.naux
    row = copy.deepcopy(pt.rows[0])
    row.data['m'] = -np.abs(row.data['m'])          # signed C everywhere: no hazard, all R to F
    ev = pw.evaluate(pt, row, hdr, 1.0)
    keep = row.rec & (row.data['res'] > row.q0)
    assert not ev['k'].any() and not ev['w'].any()
    assert np.array_equal(ev['fin'][keep], row.data['r'][keep])
    big = copy.deepcopy(pt.rows[0])
    big.data['m'] = 10 * np.abs(big.data['r']) + np.abs(big.data['m'])   # C > r R: kernel clamped to r R
    ev = pw.evaluate(pt, big, hdr, 1.0)
    res = ev['rs'] > 0
    assert np.allclose(ev['mk'][res], hdr['ratio'] * big.data['r'][res])
    sat = copy.deepcopy(pt.rows[0])
    sat.data['r'] = sat.data['r'] * 1e4              # saturated screen, sum rule still exact
    sat.data['m'] = sat.data['m'] * 1e4
    ev = pw.evaluate(pt, sat, hdr, 1.0)
    assert ev['scale'].min() < 1
    assert abs(ev['w0'] + ev['w'].sum() - ev['base']) <= 1e-12 * max(abs(ev['base']), abs(sat.born))
    assert nx > 0

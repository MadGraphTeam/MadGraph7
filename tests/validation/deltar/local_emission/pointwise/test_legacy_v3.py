"""LEGACY v3 pointwise Eq. (49) checks (v3 smoke and 20:24 Template, kernel 0).

Evidence per channel in evidence/<channel>/ (README.md says how to remake it):
  identity.txt          ref/off/on byte comparison of events and audits
  summary.json          pointwise.py over every point of the private run
  xy_imode1.json        X folds against Poisson lists on imode-1 points
  pointwise_head.dat.gz selected points of the observed run (re-analysed here)
  mirror_head.dat.gz    selected points with the Poisson sites put on X points

Run: pytest -p no:cacheprovider <this dir>   (numpy only, no compiler)
"""
import copy
import json
import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest

import pointwise as pw

EVIDENCE = Path(__file__).resolve().parent / 'evidence' / 'legacy_v3'
CHANNELS = sorted(p.name for p in EVIDENCE.iterdir() if (p / 'summary.json').exists())
EXACT = 1e-13
Y_TYPES = {1, 8, 9, 10, 13}     # real and H-side MC/G lines only on Poisson sites


@lru_cache(None)
def head(chan):
    return pw.report(pw.analyse(EVIDENCE / chan / 'pointwise_head.dat.gz'))


@lru_cache(None)
def full(chan):
    return json.loads((EVIDENCE / chan / 'summary.json').read_text())


@pytest.fixture(params=CHANNELS)
def chan(request):
    return request.param


def test_channels_present():
    assert {'dtop', 'ddy', 'jet'} <= set(CHANNELS)


def test_observation_leaves_events_and_audits_unchanged(chan):
    lines = [l for l in (EVIDENCE / chan / 'identity.txt').read_text().splitlines() if ' ref vs ' in l]
    assert len(lines) == 6
    assert all(' identical ' in l for l in lines), lines


@pytest.mark.parametrize('source', ['head', 'full'])
def test_replay_native_rows_and_sum_rule(chan, source):
    s = head(chan) if source == 'head' else full(chan)
    assert s['points'] > 0
    assert s['replay'] < EXACT          # offline replica == production W, h, S0, F, E, debits
    assert s['native'] < EXACT          # r and m (types 8,9,10,13 incl. G) from the raw lines
    assert s['sum_rule'] < EXACT        # S0 + sum W = N_X - F_X at every point
    assert s['cancel'] < 1e-12          # W = E[B y + k (A - B)]/2: the B k terms cancel before abs
    assert set(s['y_types']) <= Y_TYPES
    assert {1, 2, 13} <= set(s['x_types'])


@pytest.mark.parametrize('source', ['head', 'full'])
def test_eq49_coupling_expansion(chan, source):
    s = head(chan) if source == 'head' else full(chan)
    assert s['n_W1_neg'] == 0                                  # leading W = B R_s/(2 b g) >= 0
    assert s['n_H1_neg'] > 0                                   # while H* is first order negative
    p = {k: s[k]['power'] for k in ['order_w1', 'order_h1', 'order_w2', 'order_s0', 'order_wf']}
    assert 0.99 < p['order_w1']['min'] and p['order_w1']['max'] < 1.01   # W/lam - W1 = O(lam)
    assert 0.99 < p['order_h1']['min'] and p['order_h1']['max'] < 1.01   # h/lam - H1 = O(lam)
    assert 2.98 < p['order_w2']['min'] and p['order_w2']['max'] < 3.02   # W - lam W1 - lam^2 W2 = O(lam^3)
    assert 1.97 < p['order_s0']['min'] and p['order_s0']['max'] < 2.03   # S0 - B - lam W0_1 = O(lam^2)
    assert 1.98 < p['order_wf']['min'] and p['order_wf']['max'] < 2.02   # 2gW b/B + F - lam R = O(lam^2)


def test_negative_weights_versus_coupling(chan):
    """Negative H* is O(lam); negative W, the sum of H and S origins, is O(lam^2)."""
    rows = sorted(((float(k), v) for k, v in full(chan)['negatives_vs_lam'].items()), reverse=True)
    small = [v for lam, v in rows if lam < 1e-3]
    assert all(v['neg_w'] == 0 for v in small)
    first = [v['neg_h'] for v in small]
    assert min(first) > 0 and (max(first) - min(first)) < 1e-3 * max(first)
    assert all(v['neg_native'] > 0 for v in small)


def test_x_and_y_carry_the_same_real(chan):
    m = pw.mirror_check(EVIDENCE / chan / 'mirror_head.dat.gz')
    assert m['pairs'] > 0 and m['resolved_pairs'] > 0
    for key in ['r', 'r_over_b', 'm', 'm13', 'q', 'res', 'flat', 'g', 'fac', 'sum_rule']:
        assert m[key] < 1e-12, key
    assert m['other_legs_zero']
    f = full(chan)['mirror']
    for key in ['r', 'r_over_b', 'm', 'm13', 'q', 'res', 'flat', 'g', 'fac']:
        assert f[key] < 1e-12, key
    # stochastic, on integration-measure (imode 1) points: X folds and both
    # Poisson lists estimate the same leading R_s integral, per emitter leg
    xy = EVIDENCE / chan / 'xy_imode1.json'
    if xy.exists():
        for leg, v in json.loads(xy.read_text()).items():
            assert v['points'] > 100 and abs(v['pull']) < 4, (leg, v)


def test_all_classes_are_accounted(chan):
    """Physical coupling. W = E[B y + k (A - B)]/2 with y, k, E >= 0: the
    negative part of H* is gone and W < 0 needs A = N_X - F_X - debit < B_X
    (in the jet almost only A < 0, i.e. rows with negative N_X). Magnitudes at
    lam = 1 are reported, not bounded: they are second order (see above)."""
    s = full(chan)
    n = s['negative_fraction']
    assert s['negative_W_origin']['A_ge_B'] == 0
    assert 0 < n['h'] < n['native_H_at_Y']          # screen/clamp already reduce the native R - M
    for k in ['W', 'S0', 'all_classes']:
        assert 0 <= n[k] < 1, k
    assert n['F'] < 1e-9                             # F = R - R_s >= 0 up to rounding
    c = s['categories']
    assert c['sub_cut'] > 0 and c['clamp_low'] > 0 and c['native'] > 0 and c['mc_zero'] > 0
    assert s['empty_sites'] > 0


def test_coverage_over_channels():
    """Every special branch is met on actual points of some channel."""
    tot = {}
    for chan in CHANNELS:
        s = full(chan)
        for k, v in s['categories'].items():
            tot[k] = tot.get(k, 0) + v
        for k in ['saturated', 'empty_sites', 'empty_lists', 'no_site_points']:
            tot[k] = tot.get(k, 0) + s[k]
    absent = {k for k, v in tot.items() if v == 0}
    assert absent <= {'mc_negative'}, absent       # clamped MC is never negative


# ------------------------------------------- branches rare in production ---

def first_point(chan='ddy'):
    for hdr, pt in pw.parse(EVIDENCE / chan / 'pointwise_head.dat.gz', 1):
        return hdr, pt


def keep_sites(pt, row, n1, n2):
    """Keep the first n1 sites of list 1 and n2 of list 2 (marks untouched)."""
    pt, row = copy.deepcopy(pt), copy.deepcopy(row)
    nx, e1 = pt.naux, row.ends[0]
    ys = list(range(min(n1, e1))) + list(range(e1, min(e1 + n2, pt.ny)))
    folds = list(range(nx)) + [nx + p for p in ys]
    for name in pw.RFIELDS:
        row.data[name] = row.data[name][folds]
    row.rec, row.flat = row.rec[folds], row.flat[folds]
    row.gleg = {(folds.index(f), leg): g for (f, leg), g in row.gleg.items() if f in folds}
    pt.emitter, pt.volume, pt.z = pt.emitter[folds], pt.volume[folds], pt.z[folds]
    pt.ny, pt.nfold = len(ys), len(folds)
    row.ends = (min(n1, e1), len(ys))
    return pt, row


LAMS = [2.0 ** -j for j in range(0, 31, 2)]


def expansion_ok(pt, row, hdr):
    """Sum rule at every lam; with sites and a Born, the measured powers of
    the W, h, S0 and W + F residuals, as on production points. Returns the
    replica at lam = 1."""
    co = pw.coefficients(pt, row, hdr)
    for lam in LAMS:
        ev = pw.evaluate(pt, row, hdr, lam)
        assert abs(ev['w0'] + ev['w'].sum() - ev['base']) <= 1e-13 * max(abs(ev['base']), abs(row.born), 1)
    if pt.ny and row.born:
        scan = pw.lam_scan(pt, row, hdr, co, LAMS)
        for key, p in [('w1', 1), ('h1', 1), ('w2', 3), ('s0', 2), ('wf', 2)]:
            o = pw.order(scan, key, 2.0 ** -20, 2.0 ** -14)
            assert o == math.inf or abs(o - p) < 0.03, (key, o)
    return pw.evaluate(pt, row, hdr, 1.0), co


def test_replica_born_cut_failure():
    hdr, pt = first_point()
    row = copy.deepcopy(pt.rows[0])
    row.born, row.flat[:] = 0.0, 0.0
    ev, co = expansion_ok(pt, row, hdr)
    assert not ev['w'].any() and not ev['k'].any()
    nx = pt.naux
    assert np.allclose(ev['fin'][:nx], row.data['r'][:nx], rtol=0, atol=0)   # whole real, even below q0
    assert ev['w0'] == pytest.approx(ev['base'], rel=1e-15)


def test_replica_empty_lists_and_no_sites():
    hdr, pt = first_point()
    for n1, n2 in [(10 ** 6, 0), (0, 10 ** 6), (0, 0), (1, 1)]:
        p2, row = keep_sites(pt, pt.rows[0], n1, n2)
        ev, co = expansion_ok(p2, row, hdr)
        if p2.ny == 0:
            assert ev['empty'] == [1.0, 1.0] and ev['w0'] == pytest.approx(ev['base'], rel=1e-15)
        if row.ends[0] == 0 or row.ends[1] == row.ends[0]:
            assert 1.0 in ev['empty']


def test_replica_outside_proposal_and_screen():
    hdr, pt = first_point('dtop')
    row = copy.deepcopy(pt.rows[0])
    for key in list(row.gleg):
        if key[0] == 0:
            row.gleg[key] = 0.0     # X fold 1 outside the proposal support: R to F
    ev, co = expansion_ok(pt, row, hdr)
    res = row.data['res'][0]
    keep = row.rec[0] & (res > row.q0)
    assert np.array_equal(ev['fin'][0][keep], row.data['r'][0][keep])
    big = copy.deepcopy(pt.rows[0])
    big.data['r'] = big.data['r'] * 1e3                # force a saturated screen
    big.data['m'] = big.data['m'] * 1e3
    ev = pw.evaluate(pt, big, hdr, 1.0)
    assert ev['scale'].min() < 1
    assert abs(ev['w0'] + ev['w'].sum() - ev['base']) <= 1e-13 * max(abs(ev['base']), abs(big.born))

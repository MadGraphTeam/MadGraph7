"""Tests of the v9 pointwise evidence (evidence/v9) and of the v9 replica.

numpy and pytest only; a few tens of seconds. The v6 tests (test_pointwise.py)
and the legacy v3 tests are unchanged and independent of this file.
"""
import gzip
import hashlib
import json
import math
import re
from pathlib import Path

import numpy as np
import pytest

import instrument9
import pointwise as pw
import pointwise9 as p9

HERE = Path(__file__).resolve().parent
EV = HERE / 'evidence' / 'v9'
TEMPLATE = HERE.parents[4] / 'Template' / 'NLO' / 'SubProcesses'
RUNS = sorted(p.parent for p in EV.glob('*/*/summary.json'))
NAMES = [f'{r.parent.name}/{r.name}' for r in RUNS]


def load(run):
    return json.loads((run / 'summary.json').read_text())


# ---------------------------------------------------------- instrument9 ---

def test_known_hashes_are_not_v6():
    assert set(instrument9.KNOWN_V9.values()).isdisjoint(set(__import__('instrument').KNOWN_V6.values()))


def test_instrument9_anchors_on_the_exact_v9_source():
    src = TEMPLATE / 'deltar_local.f'
    if hashlib.sha256(src.read_bytes()).hexdigest() != instrument9.KNOWN_V9['deltar_local.f']:
        pytest.skip('live Template moved on; the evidence holds for the v9 hashes only')
    out = pw_instrument(src.read_text())
    assert out.count('! POINTWISE (validation only)') == 1
    # the dump never writes weights or calls ran2
    added = [l for l in out.splitlines() if l not in set(src.read_text().splitlines())]
    assert not any(re.search(r'\b(unwgt|wgts|ran2)\s*\(', l) and '=' in l.split('!')[0].split('write')[0]
                   for l in added)


def pw_instrument(text):
    return instrument9.v6.instrument(text, instrument9.EDITS_V9)


def test_instrument9_refuses_other_sources(tmp_path):
    (tmp_path / 'deltar_local.f').write_text('x')
    (tmp_path / 'deltar_first.f90').write_text('y')
    with pytest.raises(SystemExit):
        instrument9.check(tmp_path / 'deltar_local.f')


# ---------------------------------------------------- synthetic replica ---

def _toy(seed=1, ordered=False, na=3, ny=6, ends=(3, 6)):
    rng = np.random.default_rng(seed)
    q = rng.uniform(1, 50, (na, ny))
    k = rng.uniform(0, 0.2, (na, ny))
    k[:, 1] = 0
    target = k + rng.normal(0, 0.05, (na, ny))
    born, base = 2.0, 1.7
    oem = rng.normal(0, 0.1, (na, ny)) if ordered else None
    return born, base, ends, q, k, target, oem


@pytest.mark.parametrize('ordered', [False, True])
def test_combine_sum_rule_and_form(ordered):
    born, base, ends, q, k, target, oem = _toy(ordered=ordered)
    # an ordered offset that is consistent with the sum rule: sum_l [E0 no_em + sum S k O] = 0
    if ordered:
        cut, raw, cred = 20.0, 0.3, None
        surv = []
        for sl in (slice(0, 3), slice(3, 6)):
            surv.append(pw.survival_above(cut, q[:, sl], k[:, sl]))
        cred = raw * 0.5 * sum(surv)
        oem = np.where(q <= cut, cred - raw, cred)
        no_em = cred - raw
    else:
        no_em = 0.0
    out = p9.combine(born, base, ends, q, k, target, 0.1, oem, no_em)
    assert abs(out['w0'] + out['w'].sum() - base) < 1e-13
    # W = [h + S k A_mark]/2 and the Born part of S k A_mark cancels -B S k in h
    lhs = out['w']
    rhs = 0.5 * out['surv'] * (born * target + k * (out['amark'] - born))
    assert np.allclose(lhs, rhs, atol=1e-15)


def test_ordered_offset_reconstructs_harder_raw_F():
    """O(q) = sum_a [cred_a - raw_a 1(q <= q_a)]  =>  A(q) = A_l - sum_{q_a >= q} raw_a + sum cred."""
    rng = np.random.default_rng(3)
    q = rng.uniform(1, 50, (2, 5))
    cuts, raws, creds = rng.uniform(1, 50, 4), rng.normal(0, 1, 4), rng.normal(0, 1, 4)
    oem = sum(np.where(q <= c, cr - r, cr) for c, r, cr in zip(cuts, raws, creds))
    expect = creds.sum() - np.array([[raws[cuts >= x].sum() for x in rowq] for rowq in q])
    assert np.allclose(oem, expect)


# ------------------------------------------------------------- evidence ---

@pytest.fixture(scope='module', params=RUNS, ids=NAMES)
def run(request):
    return request.param


def test_evidence_present():
    assert {'jet/c0', 'jet/c1', 'jet/c2', 'jet/c3', 'top/c0', 'top/c3', 'top/t1', 'top/t2', 'top/t3'} <= set(NAMES)


def test_identity(run):
    text = (run / 'identity.txt').read_text()
    assert 'DIFFERENT' not in text and text.count('identical') >= 8


def test_header_matches_configuration(run):
    h = load(run)['header']
    cfg = run.name
    want = dict(c0=(0, 0.0, False, 0.0), c1=(0, 0.0, True, 0.0), c2=(0, 1.0, False, 0.0),
                c3=(0, 1.0, True, 0.0), t1=(1, 0.0, False, 0.0), t2=(1, 0.0, False, 0.5),
                t3=(1, 1.0, True, 0.5))[cfg]
    assert (h['ordering'], h['shared'], h['ordered'], h['fsr_ptmin']) == want
    assert (h['kernel'], h['remnant'], h['run_hard'], h['screen'], h['imode']) == (1, True, False, 1, 1)


def test_exact_replay_and_cancellation(run):
    s = load(run)
    assert s['native'] < 1e-12
    for k in ('replay', 'replay_fx', 'sum_rule', 'cancel'):
        assert s[k] < 1e-12, k
    assert s['empty'] < 1e-12
    if s['header']['ordered']:
        assert s['ordered_identity'] < 1e-12
    assert s['cancelled_born_part'] > 0


def test_leading_order(run):
    sc = load(run)['scan']
    assert sc['rows'] >= 50 and sc['marks'] > 1000
    assert sc['W1_neg'] == 0 and sc['H1_neg'] > 0.1 * sc['marks']
    for k in ('power_w1', 'power_h1', 'power_s0', 'power_A'):
        assert abs(sc[k]['median'] - 1) < 0.01, k
        assert sc[k]['off'] <= 3, k
    lams = sc['lams']
    assert sc['neg_w_zero_below'] >= 2.0 ** -6
    i10 = lams.index(2.0 ** -10)
    assert sc['neg_w_over_lam'][i10] == 0 and sc['neg_h_over_lam'][i10] > 0
    # neg(H*)/lam tends to a constant: first-order negativity of H* alone
    tail = sc['neg_h_over_lam'][-4:]
    assert max(tail) / min(tail) < 1.01


def test_sharing_unbiased_and_mirror(run):
    s = load(run)
    if s['header']['shared'] == 0:
        assert 'sharing' not in s
        return
    sh = s['sharing']
    assert abs(sh['pull']) < 4
    assert all(abs(v['pull']) < 4 for v in sh['per_leg'].values())


def test_mirror_runs():
    for chan, cfg in (('jet', 'c3_mirror'), ('top', 't3_mirror')):
        m = json.loads((EV / chan / cfg / 'mirror.json').read_text())
        # per record type and for the net value relative to its terms: rounding only;
        # the net R - C_FKS itself cancels in soft limits (relative 1e-8 there)
        assert m['rmc_nonzero'] > 1000 and m['by_type'] < 1e-12 and m['rmc'] < 1e-12 and m['r'] < 1e-12
        assert m['rmc_rel_net'] < 1e-6
        assert m['x_only'] == 0 and m['y_only'] == 0
        assert 'DIFFERENT' not in (EV / chan / cfg / 'identity.txt').read_text()


def test_band_only_with_fsr_ptmin(run):
    s = load(run)
    assert s['band_W_F'] == 0.0
    if s['header']['fsr_ptmin'] > 0:
        assert s['band_marks_X'] > 0 and s['band_marks_Y'] > 0
    else:
        assert s['band_marks_X'] == 0 and s['band_marks_Y'] == 0


def test_same_draw_counterfactuals_consistent(run):
    """The dump configuration equals its own counterfactual entry."""
    s = load(run)
    h = s['header']
    tag = ('ordered' if h['ordered'] else 'crossed') + ('+shared' if h['shared'] > 0 else '')
    a, b = s['classes']['dump'], s['classes'][tag]
    for c in ('S0', 'W', 'F'):
        assert a[c]['neg_fraction'] == pytest.approx(b[c]['neg_fraction'], rel=1e-9, abs=1e-15)
    # ordering never changes the signed total of a draw; sharing moves it by the
    # zero-mean sum of moved (identical for crossed and ordered)
    cl = s['classes']
    assert cl['ordered']['all']['signed'] == pytest.approx(cl['crossed']['all']['signed'], rel=1e-12)
    if 'ordered+shared' in cl:
        assert cl['ordered+shared']['all']['signed'] == pytest.approx(cl['crossed+shared']['all']['signed'], rel=1e-12)


def test_cross_checks():
    """The replica of one dump with the controls of another build reproduces that
    build's weights on identical MINT draws (independent check of the replica)."""
    files = sorted(EV.glob('*/cross_*.json'))
    assert len(files) >= 5
    for f in files:
        c = json.loads(f.read_text())
        assert c['same_draws'] and c['points'] >= 1400 and c['inputs'] == 0.0, f.name
        assert max(c['w'], c['w0'], c['base']) < 1e-12, f.name


def test_grid_guard():
    t = (EV / 'grid_guard.txt').read_text()
    assert 'Unsupported DeltaR mode 3 (IDE 18) schema version' in t
    assert 'DeltaR mode 3 settings differ from mint_grids' in t
    assert re.search(r'c3 grids, c3 binary: rc=0, 20 events', t)


def test_heads_replay(run):
    """Re-analyse the committed head points from scratch."""
    head = run / 'head.dat.gz'
    s = p9.analyse(head, scan=3)
    for k in ('replay', 'replay_fx', 'sum_rule', 'cancel', 'ordered_identity'):
        assert s[k] < 1e-12, k
    assert s['scan']['W1_neg'] == 0
    assert abs(s['scan']['power_w1']['median'] - 1) < 0.01


def test_overview_current():
    readme = (HERE / 'README_v9.md').read_text()
    block = readme.split('<!-- overview9 start -->\n')[1].split('<!-- overview9 end -->')[0]
    assert block == p9.overview(EV)


@pytest.mark.parametrize('chan', ['jet', 'top'])
def test_defaults_are_v6_arithmetic(chan):
    """With all v9 controls off (c0) the unchanged v6 replica replays the live code."""
    s = pw.analyse(EV / chan / 'c0' / 'head.dat.gz', scan=False)
    assert s['points'] >= 1 and s['replay'] < 1e-12 and s['cancel'] < 1e-12 and s['sum_rule'] < 1e-12


def test_sharing_variance_record():
    t = (EV / 'sharing_variance.txt').read_text()
    ratios = [float(x) for x in re.findall(r'var ratio ([0-9.]+)', t)]
    assert len(ratios) == 3 and ratios[0] < 1 and max(ratios[1:]) > 1   # jet reduced, top increased

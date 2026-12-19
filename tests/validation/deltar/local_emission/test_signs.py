"""Tests of signs.py on synthetic MG7 exports with a known composition.

A synthetic export mimics the files of a deltar_mode 3 run. In every job,
first_audit.dat holds trials drawn from a fixed model. These include rejects,
zero-mass trials and rare F/W cancellation trials (+c in F, -c in W) that
exceed the bound U = 1. Generation stops at the requested number of hits, as
MINT does, and each accepted trial writes one event whose class and sign are
drawn with probability |mass|/f1. The same stream also writes mint_audit.dat,
the channel and merged LHE files, res_1.dat/res_1.txt, nevents_unweighted,
mint_grids (IDE 18), the counters in log.txt and the run banner. Expectations
are analytic, seeds are fixed, and statistical checks allow 4-4.5 sigma.

Run (from the workspace root, after `source env.sh`):
  pytest -p no:cacheprovider --basetemp=<scratch> <this file>
"""
import os

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')

import csv  # noqa: E402
import gzip  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import sys  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pytest  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import grid18_tools  # noqa: E402
import signs  # noqa: E402

QCUT = 1.0
# Bulk masses are uniform on [0, 2 mean], so a bulk trial stays below the bound.
# Negative W and S0 parts occur with probabilities p_w and p_s0. A cancellation
# trial (rate p_c) adds +c to F and -c to W and is always saturated.
MODEL = dict(w_pos=0.25, w_neg=0.15, s0=0.01, f=0.05, p_w=0.1, p_s0=0.05, p_c=0.002, c=1.0,
             p_zero=0.2)


def truth(m=MODEL):
    """Exact negative share and |I| shares per class of the model."""
    s0 = m['s0'] * (1 + m['p_s0'])
    w = m['w_pos'] + m['p_w'] * m['w_neg'] + m['p_c'] * m['c']
    f = m['f'] + m['p_c'] * m['c']
    total = s0 + w + f
    neg = m['p_w'] * m['w_neg'] + m['p_s0'] * m['s0'] + m['p_c'] * m['c']
    return neg / total, dict(S0=s0 / total, W=w / total, F=f / total)


TRUE_NEG, TRUE_SHARE = truth()


def draw(rng, n, m=MODEL, extra=0):
    """n first_audit rows (U = 1): vn, acc, f1, f2, first_norms(1:14), extras."""
    u = lambda mean: rng.uniform(0, 2 * mean, n)                        # noqa: E731
    live = rng.random(n) >= m['p_zero']
    cancel = (rng.random(n) < m['p_c']) * m['c']
    s0p, s0n = u(m['s0']), u(m['s0']) * (rng.random(n) < m['p_s0'])
    wp, wn = u(m['w_pos']), u(m['w_neg']) * (rng.random(n) < m['p_w']) + cancel
    fp = u(m['f']) + cancel
    born = rng.uniform(0.2, 1.0, n)
    hneg = 0.2 * wn + 0.01 * born
    norms = np.column_stack([s0p - s0n, s0p + s0n, wp - wn, wp + wn, fp, fp, born,
                             s0p - s0n + wp - wn + fp, 0.1 * born, 0 * born, hneg, 0.2 * wn,
                             0.02 * born, 0.05 * born - hneg]) * live[:, None]
    y = norms[:, 1] + norms[:, 3] + norms[:, 5]
    acc = (y >= 1) | (rng.random(n) < y)
    return np.column_stack([np.full(n, 2.0), acc, y, norms[:, 7], norms,
                            rng.normal(size=(n, extra)) * live[:, None]])


def event(rng, row, abs_total):
    """Event of an accepted trial: class/sign with probability |mass|/f1."""
    n = dict(zip(signs.FIELDS, row[4:18]))
    cells = [(kind, sgn, max(0.5 * (n[ab] + sgn * n[sg]), 0.0))
             for kind, (sg, ab) in enumerate(signs.SIGNED.values()) for sgn in (1, -1)]
    p = np.array([c[2] for c in cells])
    kind, sign, _ = cells[rng.choice(len(cells), p=p / p.sum())]
    floor = QCUT if rng.random() < 0.9 else 1.5 * 2 ** 0.5   # S0: max(qcut, flavour floor)
    scale = (floor, QCUT * (1 + rng.exponential(5)), max(QCUT, rng.exponential(10)))[kind]
    parts = '\n'.join(f'{pid:9d} {st:2d} 0 0 0 0 {0.0:.17E} {0.0:.17E} '
                      f'{rng.normal() * 100:.17E} {abs(rng.normal()) * 100:.17E} 0.0 0.0 9.0'
                      for pid, st in ((2, -1), (-2, -1), (11, 1), (-11, 1), (21, 1)))
    return (f'<event>\n  5      0 {sign * abs_total:.8E} {scale:.8E} 0.75E-02 0.13E+00\n{parts}\n'
            f'#aMCatNLO {1 if kind == 0 else 2}  0  0 DR3 {kind} {scale:22.14E}\n</event>\n')


def write_lhe(path, events, compress=False):
    text = ('<LesHouchesEvents version="3.0">\n<init>\n 2212 2212 6500 6500\n'
            ' 1.0 0.1 1.0 0\n</init>\n' + ''.join(events) + '</LesHouchesEvents>\n')
    with (gzip.open(path, 'wt') if compress else path.open('w')) as f:
        f.write(text)


JOBS = (('P0_a/GF1.0_1', 300), ('P0_a/GF1.0_2', 300), ('P0_b/GF2.0', 200), ('P0_c/GF3.0', 3))
INTEGRALS = {'P0_a/GF1.0': 100.0, 'P0_b/GF2.0': 40.0, 'P0_c/GF3.0': 0.5}


def make_export(root, seed=1, mode=3, extra=0, model=MODEL, jobs=JOBS, integrals=INTEGRALS):
    """Write a synthetic export whose step-1 integrals agree with the model."""
    rng = np.random.default_rng(seed)
    sub = root / 'SubProcesses'
    neg, _ = truth(model)
    abs_total = sum(integrals.values())
    signed = {c: v * (1 - 2 * neg) for c, v in integrals.items()}
    grid = ('SUM 1.0 0.9 0 0 0\nQSM 0.1 0.1 0 0 0\nIDE 18 '
            + ' '.join(map(str, grid18_tools.encode(grid18_tools.SETTINGS))) + '\n')
    listing, merged = [], []
    for rel, n in jobs:
        channel = re.sub(r'_\d+$', '', rel)
        splits = sum(re.sub(r'_\d+$', '', r) == channel for r, _ in jobs)
        d = sub / rel
        d.mkdir(parents=True)
        a = draw(rng, 0, model, extra)
        while a[:, 1].sum() < n:
            a = np.vstack([a, draw(rng, 2000, model, extra)])
        a = a[:np.flatnonzero(a[:, 1])[n - 1] + 1]          # stop at the n-th hit
        events = [event(rng, row, abs_total) for row in a[a[:, 1] == 1]]
        merged += events
        if mode == 3:
            np.savetxt(d / 'first_audit.dat', a, fmt=['%d', '%d'] + ['%.17E'] * (a.shape[1] - 2))
        np.savetxt(d / 'mint_audit.dat', a[a[:, 1] == 1][:, [0, 2]], fmt=['%d', '%.17E'])
        write_lhe(d / 'events.lhe', events)
        (d / 'mint_grids').write_text(grid)
        (d / 'log.txt').write_text(f' another call to the function:  {len(a)}\n'
                                   f' upper bound failure, novi:  {int((a[:, 2] > 1).sum())}\n'
                                   f' vetoed calls in inclusive cross section:  {len(a) - n}\n')
        listing.append(f' {rel}/events.lhe {n} {integrals[channel]:.6e} {1 / splits:.6e}')
        (sub / channel).mkdir(exist_ok=True)
        (sub / channel / 'res_1.dat').write_text(
            f'{integrals[channel]} {0.002 * integrals[channel]} {signed[channel]} '
            f'{0.002 * integrals[channel]} 2 1000 1\n')
    (sub / 'nevents_unweighted').write_text('\n'.join(listing) + '\n')
    run = root / 'Events' / 'run_01'
    run.mkdir(parents=True)
    rng.shuffle(merged)
    write_lhe(run / 'events.lhe.gz', merged, compress=True)
    j, i = abs_total, sum(signed.values())
    (run / 'res_1.txt').write_text(f'Total ABS and \nTotal: \n {j:.8e} +- {0.002 * j:.4e} (0%)\n'
                                   f' {i:.8e} +- {0.002 * j:.4e} (0%)\n')
    card = f'  {mode} = deltar_mode ! x\n  {QCUT} = deltar_qcut ! x\n  2, 2, 1 = folding ! x\n'
    (run / 'run_01_tag_1_banner.txt').write_text('generate p p > e+ e- [QCD]\n' + card)
    (root / 'Cards').mkdir()
    (root / 'Cards/run_card.dat').write_text(card)
    (root / 'SubProcesses/deltar_local.f').write_text('      end\n')    # code fingerprint
    (root / 'Cards/FKS_params.dat').write_text('#MCVirtualInS\n.true.\n#MCExplicitKLSum\n.false.\n')
    return root


def run(tmp_path, *specs, args=()):
    out = tmp_path / 'out'
    code = signs.main([*specs, '--out', str(out), *args])
    tables = {}
    for f in out.glob('*.csv'):
        with f.open() as stream:
            tables[f.stem] = list(csv.DictReader(stream))
    return code, tables


def pick(rows, **kw):
    return [r for r in rows if all(r.get(k) == v for k, v in kw.items())]


def value(rows, **kw):
    (row,) = pick(rows, **kw)
    return float(row['value']), float(row['error'])


def checks(tables, state):
    return {r['check'] for r in tables['checks'] if r['status'] == state}


# ---------------------------------------------------------------------------
@pytest.fixture(scope='module')
def good(tmp_path_factory):
    tmp = tmp_path_factory.mktemp('good')
    root = make_export(tmp / 'exp')
    return (*run(tmp, f'syn={root}'), root)


def test_integrity_checks_pass(good):
    code, t, _ = good
    assert code == 0, checks(t, 'fail')
    for name in ('closure_signed', 'closure_abs', 'closure_nlo', 'trigger_flags',
                 'trigger_impossible_events', 'merged_matches_channels', 'dr3_tags_present',
                 'dr3_isorh_consistent', 'dr3_scale_s0', 'dr3_scale_w', 'split_grids_identical',
                 'ide18_valid', 'log_counters', 'mint_audit_match', 'accepted_vs_nevents',
                 'lhe_total_matches_nevents', 'sum_rule', 'acceptance_rate',
                 'negfrac_step2_vs_step1', 'channel_signed_over_abs', 'lhe_signed_vs_step1'):
        assert name in checks(t, 'ok'), name


def test_no_overweight_gives_exact_zero_shift(tmp_path):
    root = make_export(tmp_path / 'no_clip', model=dict(MODEL, p_c=0.))
    _, t = run(tmp_path, f'unclipped={root}')
    assert 'saturation_impact' not in checks(t, 'alert')
    for mix in ('fixed', 'realized'):
        kw = dict(scope='total', mixture=mix)
        assert value(t['diagnostics'], quantity='saturation_mass_frac', **kw) == (0., 0.)
        for cls in signs.GROUPS:
            assert value(t['classes'], cls=cls, quantity='saturation_shift_neg_share', **kw) == (0., 0.)


def test_step2_recovers_true_composition(good):
    _, t, _ = good
    for mix in ('fixed', 'realized'):
        kw = dict(scope='total', mixture=mix)
        v, e = value(t['classes'], cls='all', quantity='neg_share', **kw)
        assert abs(v - TRUE_NEG) < 4.5 * e, (mix, v, e, TRUE_NEG)
        for c, share in TRUE_SHARE.items():
            v, e = value(t['classes'], cls=c, quantity='abs_share', **kw)
            assert abs(v - share) < 4.5 * e, (mix, c, v, e, share)
        assert value(t['classes'], cls='F', quantity='neg_share', **kw)[0] == 0
        # identities of the synthetic H* fields hold exactly
        assert value(t['diagnostics'], quantity='w_neg_from_hstar', **kw)[0] == pytest.approx(0.2)
        assert value(t['diagnostics'], quantity='empty_fraction', **kw)[0] == pytest.approx(0.02)


def test_event_counts_match_predictions(good):
    _, t, _ = good
    rows = pick(t['events'], source='prediction')
    assert len(rows) == 6
    for r in rows:
        assert abs(float(r['z_trigger'])) < 4.5 and abs(float(r['z_proposal'])) < 4.5, r
    merged = {(r['cls'], r['sign']): int(r['observed']) for r in pick(t['events'], source='merged')}
    chans = {(r['cls'], r['sign']): int(r['observed']) for r in pick(t['events'], source='channels')}
    assert merged == chans and merged['all', 'pos'] + merged['all', 'neg'] == 803


def test_step1_and_lhe_negative_fractions(good):
    _, t, _ = good
    assert float(pick(t['step1'], scope='total')[0]['neg_frac']) == pytest.approx(TRUE_NEG)
    s = t['compare'][0]
    assert int(s['events']) == 803
    diff = float(s['negfrac_lhe']) - float(s['negfrac_accepted_realized'])
    assert abs(diff) < 4.5 * math.hypot(float(s['dnegfrac_lhe']),
                                        float(s['dnegfrac_accepted_realized']))


def test_splits_pool_and_rare_strata_are_flagged(good):
    _, t, _ = good
    assert pick(t['strata'], channel='P0_c/GF3.0')[0]['status'] == 'rare'
    big = pick(t['strata'], channel='P0_a/GF1.0')[0]
    assert big['status'] == 'ok' and int(big['accepted']) == 600
    assert len(pick(t['jobs'], channel='P0_a/GF1.0')) == 2


def test_saturation_accounting(tmp_path):
    model = dict(MODEL, p_c=0.03, c=3.0)
    root = make_export(tmp_path / 'exp', seed=11, model=model)
    _, t = run(tmp_path, f'x={root}')
    a = np.vstack([np.loadtxt(f) for f in (root / 'SubProcesses').rglob('first_audit.dat')])
    y = a[:, 2]
    clip = np.minimum(1, 1 / np.maximum(y, 1e-300))
    neg = 0.5 * ((a[:, 5] - a[:, 4]) + (a[:, 7] - a[:, 6]) + (a[:, 9] - a[:, 8]))
    # all strata share one model, so the pooled ratio equals the mixture
    kw = dict(scope='total', mixture='realized')
    v, e = value(t['diagnostics'], quantity='saturation_mass_frac', **kw)
    assert abs(v - np.maximum(y - 1, 0).sum() / y.sum()) < 4 * e
    v, e = value(t['classes'], cls='all', quantity='saturation_shift_neg_share', **kw)
    assert abs(v - ((neg * clip).sum() / (y * clip).sum() - neg.sum() / y.sum())) < 4 * e
    assert v < 0 and 'saturation_impact' in checks(t, 'alert')
    assert (a[y > 2, 1] == 1).all()                 # saturated trials are always accepted
    sat = pick(t['events'], source='saturated')
    assert sum(int(r['observed']) for r in sat) == int((a[:, 1] == 1).sum() - (y[a[:, 1] == 1] <= 1).sum())


# ---------------------------------------------------------------------------
def rebuild_merged(root):
    events = []
    for f in sorted((root / 'SubProcesses').glob('P*/G*/events.lhe')):
        events += ['<event>' + e.split('</event>')[0] + '</event>\n'
                   for e in f.read_text().split('<event>')[1:]]
    write_lhe(root / 'Events/run_01/events.lhe.gz', events, compress=True)


def test_impossible_event_class_is_detected(tmp_path):
    root = make_export(tmp_path / 'exp', seed=3)
    f = root / 'SubProcesses/P0_a/GF1.0_1/events.lhe'

    def negative_f(m):      # the first W event becomes a negative F: F has no negative mass
        head = m[1].split()
        head[2] = f'{-abs(float(head[2])):.8E}'
        return '<event>\n  ' + ' '.join(head) + '\n' + m[2].replace('DR3 1', 'DR3 2')
    f.write_text(re.sub(r'<event>\n(.*?)\n((?:(?!</event>).)*?DR3 1)', negative_f, f.read_text(),
                        count=1, flags=re.S))
    rebuild_merged(root)
    code, t = run(tmp_path, f'x={root}')
    assert code == 1 and 'trigger_impossible_events' in checks(t, 'fail')


def test_closure_violation_is_detected(tmp_path):
    root = make_export(tmp_path / 'exp', seed=4)
    f = root / 'SubProcesses/P0_b/GF2.0/first_audit.dat'
    a = np.loadtxt(f)
    a[int(np.argmax(a[:, 2])), 3] += 0.1                 # f2 no longer equals S0+W+F
    np.savetxt(f, a, fmt=['%d', '%d'] + ['%.17E'] * (a.shape[1] - 2))
    code, t = run(tmp_path, f'x={root}')
    assert code == 1 and {'closure_signed', 'closure_nlo'} <= checks(t, 'fail')


def test_stale_channels_are_ignored(tmp_path):
    root = make_export(tmp_path / 'exp', seed=5)
    other = make_export(tmp_path / 'other', seed=6)
    shutil.copy(other / 'Events/run_01/events.lhe.gz', root / 'Events/run_01/events.lhe.gz')
    code, t = run(tmp_path, f'x={root}')
    assert code == 1 and 'merged_matches_channels' in checks(t, 'fail')
    assert 'strata' not in t and pick(t['events'], source='merged')


def test_mode0_reference_gives_like_for_like_rows(tmp_path):
    ref = make_export(tmp_path / 'ref', seed=7, mode=0)
    new = make_export(tmp_path / 'new', seed=8)
    code, t = run(tmp_path, f'new={new}', f'ref={ref}', args=['--reference', 'ref'])
    assert code == 0, checks(t, 'fail')
    rows = {r['export']: r for r in t['compare']}
    assert rows['ref']['mode'] == '0' and rows['ref'].get('negfrac_step2_fixed', '') == ''
    assert float(rows['new']['negfrac_ratio_ref']) == pytest.approx(1.0)
    assert (rows['new']['best_source'], rows['ref']['best_source']) == ('step2', 'lhe')
    assert float(rows['new']['negfrac_ratio_best']) > 0 and rows['ref']['negfrac_ratio_best'] == ''
    assert pick(t['events'], export='ref', source='merged', cls='S')
    assert {'like_for_like_settings', 'like_for_like_code'} <= checks(t, 'ok')
    (new / 'SubProcesses/deltar_local.f').write_text('c changed\n      end\n')
    code, t = run(tmp_path / 'changed', f'new={new}', f'ref={ref}', args=['--reference', 'ref'])
    (row,) = pick(t['checks'], export='new', check='like_for_like_code')
    assert row['status'] == 'warn' and row['detail'].startswith('deltar_local.f')


def test_s0_scale_floor(tmp_path):
    root = make_export(tmp_path / 'exp', seed=11)
    code, t = run(tmp_path / 'a', f'x={root}')
    (row,) = pick(t['checks'], check='dr3_scale_s0')
    assert row['status'] == 'ok' and ' at 2.1213' in row['detail']
    path = root / 'Events/run_01/events.lhe.gz'
    with gzip.open(path, 'rt') as f:
        text = f.read()

    def below(m):           # the first S0 event starts below qcut
        head = m[1].split()
        head[3] = f'{0.5 * QCUT:.8E}'
        return '<event>\n  ' + ' '.join(head) + '\n' + m[2]
    with gzip.open(path, 'wt') as f:
        f.write(re.sub(r'<event>\n(.*?)\n((?:(?!</event>).)*?DR3 0)', below, text, count=1,
                       flags=re.S))
    code, t = run(tmp_path / 'b', f'x={root}')
    assert code == 1 and 'dr3_scale_s0' in checks(t, 'fail')


def test_appended_fields_are_reported(tmp_path):
    root = make_export(tmp_path / 'exp', seed=9, extra=2)
    code, t = run(tmp_path, f'x={root}')
    assert code == 0, checks(t, 'fail')
    assert pick(t['diagnostics'], quantity='x16_over_abs', scope='total', mixture='fixed')
    assert 'audit_columns' in checks(t, 'warn')


def test_trial_ledger_checks_signed_control_variates():
    from collections import defaultdict
    sample = draw(np.random.default_rng(492), 40, extra=7)
    sample[:, 18:] = 0
    sample[:, 20] = abs(sample[:, 16])
    sample[:, 21] = -.4
    sample[:, 22] = .5
    sample[:, 23] = 1.
    sample[:, 24] = -.6
    old = signs.Layout(3)
    full = signs.Layout(7)
    assert old.extra == full.extra[:3] == ['capped_hazard', 'negative_survival_w', 'empty_born_abs']
    assert full.extra[3:] == ['shared_shift', 'shared_abs', 'fsr_projected', 'ordered_empty_shift']
    np.testing.assert_array_equal(full.matrix(sample)[:, full.index['shared_shift']], sample[:, 21])
    counts = defaultdict(lambda: [0, 0, ''])
    signs.trial_checks(sample, counts, 'toy')
    assert not {k for k, v in counts.items() if v[0]}
    sample[0, 21] = -.51
    sample[1, 23] = -.1
    signs.trial_checks(sample, counts, 'toy')
    assert {k: v[0] for k, v in counts.items() if v[0]} == {'shared_magnitude': 1, 'fsr_projected': 1}


def test_pilot_without_listing_or_step1(tmp_path):
    root = make_export(tmp_path / 'exp', seed=10)
    for f in (root / 'SubProcesses').rglob('res_1.dat'):
        f.unlink()
    (root / 'SubProcesses/nevents_unweighted').unlink()
    shutil.rmtree(root / 'Events')
    code, t = run(tmp_path, f'x={root}#P0_b/*')
    assert code == 0, checks(t, 'fail')
    assert {r['channel'] for r in t['strata']} == {'P0_b/GF2.0'}
    assert 'absolute_scale' in checks(t, 'warn')


# ---------------------------------------------------------------------------
def test_moments_merge_equals_direct():
    x = np.random.default_rng(0).normal(size=(500, 4)) * [1, 10, 0.1, 3]
    m = signs.Moments(4)
    for part in np.array_split(x, 7):
        m.add(part, 0)
    assert np.allclose(m.mean, x.mean(0))
    assert np.allclose(m.cov_mean(), np.cov(x, rowvar=False) / len(x))


@pytest.mark.parametrize('n, p_c', [(5000, 0.002), (5000, 0.0005)])
def test_delta_method_error_is_calibrated(n, p_c):
    """Pulls of the integrand negative share over 300 replicas of n trials."""
    rng = np.random.default_rng(2)
    model = dict(MODEL, p_c=p_c)
    lay = signs.Layout(0)
    k = lay.entries.index('A:neg')
    pulls = []
    for _ in range(300):
        a = draw(rng, n, model)
        m = signs.Moments(len(lay.columns))
        m.add(lay.matrix(a), int((a[:, 2] > 0).sum()))
        r, c = signs.ratio_vector(m, lay.ratio)
        pulls.append((r[k] - truth(model)[0]) / math.sqrt(c[k, k]))
    assert abs(np.mean(pulls)) < 0.2 and 0.85 < np.std(pulls) < 1.2


def test_negative_fraction_formula():
    f, df = signs.neg_fraction(90.0, 1.0, 100.0, 1.0)
    assert f == pytest.approx(0.05)
    assert df == pytest.approx(math.hypot(1.0, 0.9) / 200)
    assert all(math.isnan(x) for x in signs.quotient(1.0, 0.1, 0.0, 0.1))
    assert signs.quotient(0.0, 0.1, 2.0, 0.1) == (0.0, pytest.approx(0.05))
    assert signs.percent(0.000886, 1.47e-5) == '0.0886% ± 0.0015%'
    assert signs.percent(0.0458, 0.0017) == '4.58% ± 0.17%'
    best = signs.best_negfrac(dict(negfrac_lhe=0.0, dnegfrac_lhe=0.0, negfrac_step1=0.01,
                                   dnegfrac_step1=0.002))
    assert best == (0.01, 0.002, 'step1')         # zero LHE counts carry no error


def test_lhe_keys_ignore_number_formatting(tmp_path):
    body = ' 2 -1 0 0 0 0 0 0 {a} {b} 0 0 9\n'
    for name, a, b in (('x.lhe', '0.1E+01', '2.5E+00'), ('y.lhe', '1.000000000000E+00', '2.5')):
        write_lhe(tmp_path / name, ['<event>\n 1 0 -1.0 1.0 0 0\n' + body.format(a=a, b=b)
                                    + '#aMCatNLO 2 0 DR3 1 1.5\n</event>\n'])
    x, y = signs.read_lhe(tmp_path / 'x.lhe'), signs.read_lhe(tmp_path / 'y.lhe')
    assert x.keys == y.keys and x.kind[0] == 1 and x.sign[0] == -1 and x.isorh[0] == 2


def test_lattice_grids_are_analysed(tmp_path):
    """deltar_lattice is a reference setting and part of the IDE 18 summary.
    Version 9 rows with and without the lattice and version 8 rows (which
    imply it off) analyse; a lattice row with an unsupported tuple is invalid."""
    from types import SimpleNamespace
    assert 'deltar_lattice' in signs.RUN_KEYS and 'deltar_lattice' in signs.EXPECTED_DIFFERENCES
    base = 'SUM 1.0 0.9 0 0 0\nQSM 0.1 0.1 0 0 0\n'
    lattice = {**grid18_tools.SETTINGS, 'lattice': True, 'folds': (4, 4, 2)}
    rows = [(grid18_tools.encode(lattice), 'ok', 'lattice=True'),
            (grid18_tools.encode({**lattice, 'lattice': False}), 'ok', 'lattice=False'),
            (grid18_tools.encode(lattice, version=8), 'ok', 'folds=(4, 4, 2)'),
            (grid18_tools.encode({**lattice, 'folds': (4, 2, 1)}), 'fail', 'lattice=True')]
    for k, (values, state, shown) in enumerate(rows):
        path = tmp_path / f'grid{k}'
        path.write_text(base + 'IDE 18 ' + ' '.join(map(str, values)) + '\n')
        grid = signs.read_grid(path)
        assert grid['marker'] == values
        checks = []
        ex = SimpleNamespace(jobs=[SimpleNamespace(rel='P0/GF1.0', channel='P0/GF1.0')],
                             grids={'P0/GF1.0': grid}, mode=3,
                             check=lambda scope, name, st, value='', detail='':
                                 checks.append((name, st, value, detail)))
        signs.grid_checks(ex)
        valid = [c for c in checks if c[0] == 'ide18_valid']
        assert [c[1] for c in valid] == [state], checks
        assert shown in valid[0][2]
        if state == 'fail':
            assert valid[0][3] == 'lattice requires folds 4 4 2, 4 4 4, 8 4 4, 8 8 4'


def test_label_average_grids_are_analysed(tmp_path):
    """deltar_label_average is a reference setting and part of the IDE 18
    summary. Version 10 rows with and without it (including with the
    lattice, sharing and ISR restoration) and version 9 rows (which imply it
    off) analyse; a label average row without screen 1, the remnant or with
    the ordered debit is invalid."""
    from types import SimpleNamespace
    assert 'deltar_label_average' in signs.RUN_KEYS
    assert 'deltar_label_average' in signs.EXPECTED_DIFFERENCES
    base = 'SUM 1.0 0.9 0 0 0\nQSM 0.1 0.1 0 0 0\n'
    average = {**grid18_tools.SETTINGS, 'label_average': True}
    combined = {**average, 'lattice': True, 'folds': (4, 4, 2), 'shared': 0.25, 'pt0': 1.75,
                'isr_restore': True, 'isr_shape': 1}
    rule = 'label_average requires screen=1, sudakov_remnant, not ordered'
    rows = [(grid18_tools.encode(average), 'ok', 'label_average=True', ''),
            (grid18_tools.encode(combined), 'ok', 'label_average=True', ''),
            (grid18_tools.encode({**average, 'label_average': False}), 'ok',
             'label_average=False', ''),
            (grid18_tools.encode(average, version=9), 'ok', 'lattice=False', ''),
            (grid18_tools.encode({**average, 'screen': 2}), 'fail', 'label_average=True', rule),
            (grid18_tools.encode({**average, 'sudakov_remnant': False}), 'fail',
             'label_average=True', rule),
            (grid18_tools.encode({**average, 'ordered': True}), 'fail', 'label_average=True',
             rule)]
    for k, (values, state, shown, detail) in enumerate(rows):
        path = tmp_path / f'grid{k}'
        path.write_text(base + 'IDE 18 ' + ' '.join(map(str, values)) + '\n')
        grid = signs.read_grid(path)
        assert grid['marker'] == values
        checks = []
        ex = SimpleNamespace(jobs=[SimpleNamespace(rel='P0/GF1.0', channel='P0/GF1.0')],
                             grids={'P0/GF1.0': grid}, mode=3,
                             check=lambda scope, name, st, value='', detail='':
                                 checks.append((name, st, value, detail)))
        signs.grid_checks(ex)
        valid = [c for c in checks if c[0] == 'ide18_valid']
        assert [c[1] for c in valid] == [state], checks
        assert shown in valid[0][2] and valid[0][3] == detail
        assert ('label_average=' in valid[0][2]) is (values[0] >= 10)


def test_isr_control_and_kl_sum_grids_are_analysed(tmp_path):
    """deltar_isr_control is a reference setting and, with kl_sum, part of
    the IDE 18 summary. Version 11 rows of every control with either KL sum
    (with the label average on the lattice) analyse; a control without its
    needs is invalid; version 10 rows imply the control off and still need
    kl_sum off."""
    from types import SimpleNamespace
    assert 'deltar_isr_control' in signs.RUN_KEYS
    assert 'deltar_isr_control' in signs.EXPECTED_DIFFERENCES
    assert 'MCExplicitKLSum' in signs.FKS_KEYS
    base = 'SUM 1.0 0.9 0 0 0\nQSM 0.1 0.1 0 0 0\n'
    control = {**grid18_tools.SETTINGS, 'kernel': 2, 'isr_cover': True, 'isr_shape': 2,
               'isr_restore': True, 'pt0': 1.75, 'label_average': True, 'lattice': True,
               'folds': (4, 4, 2)}
    rule = grid18_tools.CONTROL_RULE
    rows = [(grid18_tools.encode({**control, 'isr_control': c, 'kl_sum': kl}), 'ok',
             f'isr_control={c}', f'kl_sum={kl}', '')
            for c in (0, 1, 2, 3) for kl in (False, True)]
    rows += [(grid18_tools.encode({**control, 'isr_control': 3, **broken}), 'fail',
              'isr_control=3', 'kl_sum=False', rule)
             for broken in ({'kernel': 1}, {'shared': 0.25}, {'isr_cover': False},
                            {'isr_shape': 1})]
    rows += [(grid18_tools.encode(control, version=10), 'ok', 'label_average=True',
              'kl_sum=False', ''),
             (grid18_tools.encode({**control, 'kl_sum': True}, version=10), 'fail',
              'label_average=True', 'kl_sum=True', 'deltar_mode=3 requires kl_sum=False')]
    for k, (values, state, shown, kl, detail) in enumerate(rows):
        path = tmp_path / f'grid{k}'
        path.write_text(base + 'IDE 18 ' + ' '.join(map(str, values)) + '\n')
        grid = signs.read_grid(path)
        assert grid['marker'] == values
        checks = []
        ex = SimpleNamespace(jobs=[SimpleNamespace(rel='P0/GF1.0', channel='P0/GF1.0')],
                             grids={'P0/GF1.0': grid}, mode=3,
                             check=lambda scope, name, st, value='', detail='':
                                 checks.append((name, st, value, detail)))
        signs.grid_checks(ex)
        valid = [c for c in checks if c[0] == 'ide18_valid']
        assert [c[1] for c in valid] == [state], checks
        assert shown in valid[0][2] and kl in valid[0][2] and valid[0][3] == detail
        assert ('isr_control=' in valid[0][2]) is (values[0] >= 11)
        if values[0] < 11:
            assert grid18_tools.implied(values)['isr_control'] == 0

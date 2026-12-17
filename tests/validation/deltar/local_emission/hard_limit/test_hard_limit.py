"""Consistency tests of the stored hard-limit evidence (numpy/csv only, < 1 s)."""
import csv
import math
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent


def table(name):
    return list(csv.DictReader(open(HERE / name)))


def summary():
    d = defaultdict(dict)
    for r in table('summary.csv'):
        d[(r['proc'], int(r['cut']))][r['quantity']] = (float(r['value']), float(r['err']))
    return d


def test_all_checks_pass():
    bad = [r for r in table('checks.csv') if r['ok'] != 'PASS']
    assert not bad, bad


def test_both_processes_present():
    procs = {r['proc'] for r in table('summary.csv')}
    assert procs == {'top', 'dy'}


def test_h_is_r_minus_m():
    for (p, c), q in summary().items():
        R, M, H = q['R'][0], q['M'][0], q['H'][0]
        assert abs(R - M - H) <= 1e-4 * max(1., abs(R)), (p, c)


def test_precision_target():
    # MC error on H1 below 0.5 % of R at the primary cuts
    for p in ('top', 'dy'):
        for c in (30, 50):
            q = summary()[(p, c)]
            assert q['H'][1] < 5e-3 * q['R_indep'][0], (p, c, q['H'])


def test_support_irrelevant_above_10():
    for (p, c), q in summary().items():
        if c >= 10:
            assert abs(q['H1_zero'][0]) < 1e-6 * q['R'][0]
            assert abs(q['H1_sup'][0] - q['H'][0]) < 1e-6 * q['R'][0]


def test_mc_mg_split():
    for (p, c), q in summary().items():
        assert abs(q['MC'][0] + q['MG'][0] - q['M'][0]) <= 1e-4 * max(1., abs(q['M'][0]))


def test_report_compare_consistent():
    s = summary()
    for r in table('report_compare.csv'):
        if r['channel'] != 'all':
            continue
        q = s[(r['proc'], int(r['cut']))]
        assert math.isclose(float(r['M_direct']), q['M'][0], rel_tol=1e-4, abs_tol=1e-6)


def test_independent_m_runs_agree():
    # M of the independent E runs (probe v2) agrees with M of the A runs (probe v1)
    for (p, c), q in summary().items():
        if c >= 10:
            (a, ea), (b, eb) = q['M'], q['M_Erun']
            assert abs(a - b) < 4 * math.hypot(ea, eb), (p, c, a, b)


def test_scale_matched_columns():
    rows = [r for r in table('report_compare.csv') if r['channel'] in ('all', 'gg', 'qg')]
    assert rows
    for r in rows:
        shift = float(r['muB_shift_over_R_pct'])
        new = float(r['new_BKmM_over_R_pct'])
        matched = float(r['scale_matched_BKmM_over_R_pct'])
        assert abs(new - shift - matched) < 2e-3, r
        assert float(r['scale_matched_err_pct']) >= 0

#!/usr/bin/env python3
"""Rates and checks for a replay.py run: python3 rates.py RUN [--csv FILE].

Rates use every step-2 MINT proposal of the ordinary stream (vn=2),
accepted or rejected. MINT proposes points with density proportional to its
bounding envelope, so for any per-point quantity g, E[g/bound]/E[f1/bound]
estimates int g / int f1 within one channel. Each split job is scaled to its
share (events requested) of the step-1 ordinary absolute integral ans(1) of
its grid (SUM line of mint_grids). The separate virtual stream (vn=1) is
added from the same grid as an explicit, unchanged component: abs ans(5),
signed ans(3), negative (ans(5)-ans(3))/2; its trials must carry no type-5
line. H rows are never modified.

Errors: delta method on ratios of trial means, trials i.i.d. within a split
job, grids fixed ("err"). "err_full" adds the step-1 QSM errors of ans(1),
ans(3), ans(5) (taken as independent). The E1/E3 noise from the inner
randomised quadrature is part of the trial variance.
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

CASES = ('native', 'E1_full_mean', 'E3_xi_mean', 'E4_drop')
# per-trial vector (divided by bound): S abs/signed/neg per case, H abs/signed/neg,
# pos->neg / neg->pos native mass for E1, E3, E4, then the denominator f1.
NX = 12 + 3 + 6 + 1


def rt(v):
    """sqrt of a variance; rounding can make an exactly zero one slightly negative."""
    return float(np.sqrt(max(v, 0.0)))


def trial_vectors(t):
    S = t[:, 15:27]
    H = t[:, 12:15]
    T = t[:, 27:33]
    den = t[:, 15:16] + t[:, 12:13]
    return np.hstack([S, H, T, den]) / t[:, 10:11]


def grid_line(path, tag):
    rows = [l.split() for l in path.read_text().splitlines() if l.split()[:1] == [tag]]
    if len(rows) != 1:
        raise AssertionError(f'{path}: expected one {tag} line')
    return np.array([float(x) for x in rows[0][1:]])


def load(run):
    sub = run / 'replay' / 'SubProcesses'
    chans = [l.split() for l in (run / 'channels.txt').read_text().splitlines()]
    req = {}
    for l in (sub / 'nevents_unweighted').read_text().splitlines():
        p, n, x, *_ = l.split()
        req[str(Path(p).parent)] = (int(n), float(x))
    out = []
    for c, n in chans:
        d = sub / c
        t = np.loadtxt(d / 'rr_trials.dat', ndmin=2)
        ev = [l.split() for l in (d / 'rr_events.dat').read_text().splitlines()]
        assert t.shape[1] == 36 and np.isfinite(t).all() and len(ev) == int(n)
        out.append(dict(c=c, base=c.split('/')[0] + '/' + c.split('/')[1].split('_')[0], n=int(n), t=t, ev=ev,
                        SUM=grid_line(d / 'mint_grids', 'SUM'), QSM=grid_line(d / 'mint_grids', 'QSM'),
                        xsec=req[c][1]))
    return out


class Totals:
    """Linear totals T_k = sum_c norm_c m_ck/m_c,den + const_k with covariance."""

    def __init__(self, chans):
        nsplit = defaultdict(int)
        for ch in chans:
            nsplit[ch['base']] += ch['n']
        K = 12 + 3 + 6 + 3 + 1          # + V abs/signed/neg + native J
        self.T = np.zeros(K)
        self.C = np.zeros((K, K))        # conditional on grids
        self.Cn = np.zeros((K, K))       # step-1 normalisation part
        dnorm = defaultdict(lambda: np.zeros(K))
        for ch in chans:
            a = ch['t'][ch['t'][:, 1] == 2]
            X = trial_vectors(a)
            m = X.mean(0)
            r = m[:-1] / m[-1]
            w = ch['n'] / nsplit[ch['base']]
            norm = ch['SUM'][0] * w
            if abs(ch['xsec'] - (ch['SUM'][0] + ch['SUM'][4]) * w) > 2e-6 * ch['xsec']:
                raise AssertionError(f"{ch['c']}: split normalisation differs from nevents_unweighted")
            G = np.zeros((K, NX))
            G[:NX - 1, :NX - 1] = np.eye(NX - 1)
            G[:NX - 1, -1] = -r
            G *= norm / m[-1]
            G[-1] = 0
            self.T[:NX - 1] += norm * r
            self.T[-1] += norm
            self.C += G @ np.cov(X.T) @ G.T / len(X)
            dnorm[(ch['base'], 1)][:NX - 1] += w * r
            dnorm[(ch['base'], 1)][-1] += w
        bases = {}
        for ch in chans:
            bases[ch['base']] = ch
        for b, ch in bases.items():
            v5, v3 = ch['SUM'][4], ch['SUM'][2]
            self.T[NX - 1:NX + 2] += [v5, v3, 0.5 * (v5 - v3)]
            dnorm[(b, 5)][NX - 1:NX + 2] += [1, 0, 0.5]
            dnorm[(b, 3)][NX - 1:NX + 2] += [0, 1, -0.5]
            for (bb, i), g in dnorm.items():
                if bb == b:
                    s = ch['QSM'][i - 1]
                    self.Cn += np.outer(g, g) * s * s

    def idx(self, name, e=0):
        S = {'S_abs': 0, 'S_signed': 1, 'S_neg': 2}
        if name in S:
            return 3 * e + S[name]
        return {'H_abs': 12, 'H_signed': 13, 'H_neg': 14, 'V_abs': 21, 'V_signed': 22,
                'V_neg': 23, 'J': 24, 'pn': 15 + 2 * (e - 1), 'np': 16 + 2 * (e - 1)}[name]

    def vec(self, terms):
        v = np.zeros(len(self.T))
        for k, s in terms:
            v[k] += s
        return v

    def ratio(self, a, b, offset=0.0):
        """(a.T)/(b.T) - offset with conditional and full errors."""
        A, B = a @ self.T, b @ self.T
        g = (a - A / B * b) / B
        return A / B - offset, rt(g @ self.C @ g), rt(g @ (self.C + self.Cn) @ g)

    def case(self, e):
        i = self.idx
        absv = self.vec([(i('S_abs', e), 1), (i('H_abs'), 1), (i('V_abs'), 1)])
        sig = self.vec([(i('S_signed', e), 1), (i('H_signed'), 1), (i('V_signed'), 1)])
        neg = self.vec([(i('S_neg', e), 1), (i('H_neg'), 1), (i('V_neg'), 1)])
        return absv, sig, neg


def rate_rows(scope, chans):
    T = Totals(chans)
    one = np.zeros(len(T.T))
    one_abs0, sig0, _ = T.case(0)
    rows = []
    ntr = sum(int((c['t'][:, 1] == 2).sum()) for c in chans)
    nv = sum(int((c['t'][:, 1] == 1).sum()) for c in chans)
    for e, name in enumerate(CASES):
        absv, sig, neg = T.case(e)
        i = T.idx
        row = dict(scope=scope, case=name, n_trials_ordinary=ntr, n_trials_virtual=nv)
        unit = one.copy()
        unit[-1] = 0

        def put(key, val):
            row[key], row[key + '_err'], row[key + '_err_full'] = val

        # absolute pb totals: ratio with a constant denominator of 1 is the total itself
        A = absv @ T.T
        put('sigma_abs_pb', (A, rt(absv @ T.C @ absv), rt(absv @ (T.C + T.Cn) @ absv)))
        put('sigma_signed_pb', (sig @ T.T, rt(sig @ T.C @ sig), rt(sig @ (T.C + T.Cn) @ sig)))
        put('signed_change_rel', T.ratio(sig, sig0, 1.0))
        put('abs_ratio', T.ratio(absv, one_abs0))
        put('neg_fraction', T.ratio(neg, absv))
        for k in ('S_neg', 'H_neg', 'V_neg'):
            put(k + '_frac', T.ratio(T.vec([(i(k, e) if k == 'S_neg' else i(k), 1)]), one_abs0))
        put('dS_signed_frac', T.ratio(T.vec([(i('S_signed', e), 1), (i('S_signed', 0), -1)]), one_abs0))
        put('dS_signed_over_S_signed', T.ratio(T.vec([(i('S_signed', e), 1), (i('S_signed', 0), -1)]),
                                               T.vec([(i('S_signed', 0), 1)])))
        for k in ('pn', 'np'):
            put(k + '_mass_frac', T.ratio(T.vec([(i(k, e), 1)]), one_abs0) if e else (0.0, 0.0, 0.0))
        rows.append(row)
    step1_signed = sum({c['base']: c['SUM'][1] for c in chans}.values())
    return rows, T, step1_signed


def checks(chans, run):
    allT = np.vstack([c['t'] for c in chans])
    vn2, vn1 = allT[:, 1] == 2, allT[:, 1] == 1
    S2 = vn2 & (allT[:, 3] > 0)
    out = dict(
        trial_points=int(len(allT)), trials_ordinary=int(vn2.sum()), trials_virtual=int(vn1.sum()),
        type5_lines_captured=int(allT[:, 5].sum()),
        bit_identity_failures=int(allT[:, 4].sum()),
        self_node_max_rel=float(allT[:, 33].max()),
        crossfold_comparisons=int(allT[:, 6].sum()),
        crossfold_comparisons_other_xi_fold=int(allT[:, 7].sum()),
        crossfold_max_rel=float(allT[:, 34].max()),
        crossfold_other_xi_fold_max_rel=float(allT[:, 35].max()),
        y_fold_violations=int(allT[:, 9].sum()),
        ordinary_S_points=int(S2.sum()),
        carriers_per_ordinary_S_point={str(int(k)): int(v) for k, v in
                                       zip(*np.unique(allT[S2, 8], return_counts=True))},
        virtual_trials_with_type5_lines=int((allT[vn1, 5] > 0).sum()),
        virtual_trials_with_carriers=int((allT[vn1, 8] > 0).sum()),
        virtual_trials_S_change=float(np.abs(allT[vn1][:, 18:27] - np.tile(allT[vn1][:, 15:18], 3)).max())
        if vn1.any() else 0.0,
        upper_bound_failures_f1_gt_bound=int((allT[:, 11] > allT[:, 10]).sum()),
    )
    # event level
    ev = [e for c in chans for e in c['ev']]
    kind = np.array([int(e[2]) for e in ev])
    vn = np.array([int(e[1]) for e in ev])
    S = kind == 1
    f = np.array([[float(x) for x in e[4:]] for e in ev if e[2] == '1'])
    raw, dnat, dall, de, q, tv = f[:, 0], f[:, 1], f[:, 2], f[:, 3:6], f[:, 6:9], f[:, 9:11]
    lhe = np.load(run / 'lhe.npz')
    w = lhe['xwgtup']
    out['fingerprint'] = (run / 'fingerprint.txt').read_text().split()[0]
    out['events'] = dict(total=int(len(ev)), S=int(S.sum()), H=int((~S).sum()),
                         S_virtual_stream=int((S & (vn == 1)).sum()),
                         S_raw_negative=int((raw < 0).sum()))
    ordn = vn[S] == 2
    out['event_sign_transitions_on_written_S'] = {
        name: dict(pos_to_neg=int(((raw > 0) & (raw + de[:, k] < 0)).sum()),
                   neg_to_pos=int(((raw < 0) & (raw + de[:, k] > 0)).sum()),
                   negative_after=int((raw + de[:, k] < 0).sum()))
        for k, name in enumerate(CASES[1:])}
    qn = q[ordn]
    out['scale_owner_proxy_ordinary_S'] = {
        name: dict(tv_median=float(np.median(tv[ordn, k])), tv_p90=float(np.quantile(tv[ordn, k], .9)),
                   tv_max=float(tv[ordn, k].max()),
                   mean_start_shift_median=float(np.median(np.abs(qn[:, k + 1] / qn[:, 0] - 1))),
                   mean_start_shift_p99=float(np.quantile(np.abs(qn[:, k + 1] / qn[:, 0] - 1), .99)),
                   signed_weighted_start_shift=float(np.sum(np.sign(raw[ordn]) * qn[:, k + 1])
                                                     / np.sum(np.sign(raw[ordn]) * qn[:, 0]) - 1))
        for k, name in enumerate(('E1_full_mean', 'E3_xi_mean'))}
    # native Δr acts after these rows: written sign versus pre-Δr raw sign
    out['native_deltar'] = dict(S_written_sign_differs_from_raw=int((np.sign(w[S]) != np.sign(raw)).sum()),
                                H_written_negative=int((w[~S] < 0).sum()),
                                S_written_negative=int((w[S] < 0).sum()))
    tr = run / 'trace.npz'
    if tr.exists():
        t = np.load(tr)
        if not np.array_equal(t['digest'], lhe['digest']):
            raise AssertionError('trace digests differ')
        if not np.array_equal(t['kind'] == 1, S) or not np.array_equal(t['raw'][S], raw):
            raise AssertionError('trace kind/raw differ from rr events')
        out['trace_cross_check'] = dict(
            changed_remnant_max_abs_diff_over_abs_raw=float(np.max(np.abs(dnat - t['changed_remnant'][S]) / np.abs(raw))),
            remnant_max_abs_diff_over_abs_raw=float(np.max(np.abs(dall - t['remnant'][S]) / np.abs(raw))),
            trace_raw_minus_changed_remnant_negative=int((raw - t['changed_remnant'][S] < 0).sum()))
        cut = [k for k in t.files if k in ('born_only', 'real_only', 'both_pass', 'abs_born_only',
                                           'abs_real_only', 'abs_both_pass', 'real_when_cut',
                                           'mc_when_cut', 'jet_loss', 'abs_jet_loss')]
        out['trace_jet_cut_fields_preserved'] = {k: float(np.abs(t[k]).sum()) for k in cut}
        keep = t['keep'][S]
        out['native_deltar'].update(S_events_keep_below_1=int((keep < 1).sum()),
                                    S_keep_mean=float(keep.mean()),
                                    S_moved_fraction_mean=float(t['moved'][S].mean()),
                                    S_raw_negative_with_keep_below_1=int(((keep < 1) & (raw < 0)).sum()))
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('run', type=Path)
    ap.add_argument('--csv', type=Path)
    args = ap.parse_args()
    run = args.run.resolve()
    chans = load(run)
    rows, T, step1_signed = rate_rows('total', chans)
    for b in sorted({c['base'] for c in chans}):
        rows += rate_rows(b, [c for c in chans if c['base'] == b])[0]
    ev = checks(chans, run)
    nat = rows[0]
    ev['closure_native'] = dict(
        sigma_abs_trials_pb=nat['sigma_abs_pb'], sigma_abs_step1_pb=float(T.T[-1] + T.T[21]),
        sigma_signed_trials_pb=nat['sigma_signed_pb'], sigma_signed_err_full=nat['sigma_signed_pb_err_full'],
        sigma_signed_step1_pb=step1_signed)
    path = args.csv or run / 'results.csv'
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=rows[0], lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    (run / 'checks.json').write_text(json.dumps(ev, indent=1) + '\n')
    print(json.dumps(ev, indent=1))
    for r in rows:
        if r['scope'] != 'total':
            continue
        print(r['case'], *(f"{k}={100 * r[k]:+.4f}±{100 * r[k + '_err']:.4f}%" for k in
                           ('signed_change_rel', 'abs_ratio', 'neg_fraction', 'S_neg_frac', 'dS_signed_over_S_signed')))


if __name__ == '__main__':
    main()

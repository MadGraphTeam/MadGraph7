#!/usr/bin/env python3
"""Weak auxiliary-coupling response of the signed Delta-r showered shifts.

Hard events, weights, S capacity, partners, damping profile, guard,
denominators and the output shower are held fixed. Only the coupling of the
auxiliary mark shower is varied (lambda: alpha_s = 0.118 lambda, fixed). One
hard event is one statistical unit. See README.md.

  prepare TRACE OUT              closure of every eligible S/H event -> OUT/probes.dat
  analyse OUT MARKS RUNS PROC TAG [--replicas DIR --replica-source LHE --replica-seed S]
                                 shifts, log-slopes, fits, key figures -> OUT/*.csv
  seeds   OUT MARKS              paired test of independent seed blocks
  guard-probes OUT MARKS         probes with forcedPtMax > 0 -> OUT/guard/probes.dat
  guard   OUT                    paired guard / no-guard control (OUT/guard/{guard,noguard})
"""
import argparse
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from analyse import OTHER, PT, index, sample  # noqa: E402
from analyse_histories import records  # noqa: E402
from analyse_sources import marks  # noqa: E402

FIT_MAX = 1/8        # lambda * Phi_eff <~ 0.36 here: quadratic truncation adequate
FIT_MAX_CHECK = 1/16  # stability of A against the fit window
HEAD = ('row', 'hash', 'kind', 'nlegs', 'seed', 'profile', 'ea', 'eb', 'start', 'raw', 's',
        'pool', 'base', 'opt', 'gpt', 'moved', 'loss_capacity', 'loss_damping')
# Key bins reported in key_figures.csv: (observable, bin label, description).
KEY = (('tt_pt', '150', 'pT(t tbar) > 150 GeV'), ('j1_pt', '-1', 'zero jets (no jet pT > 10 GeV)'),
       ('veto30', 'pass', 'jet veto 30 GeV pass'), ('veto30', 'fail', 'jet veto 30 GeV fail'),
       ('total', 'abs', 'all events |rate| moved'), ('total', 'signed', 'all events signed'))


def write(path, rows):
    with path.open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)
    print('wrote', path, len(rows), flush=True)


# ----------------------------------------------------------------- prepare
def load_borns(path):
    rows = []
    for line in path.read_text().splitlines():
        f = line.split()
        n = int(f[3])
        head = dict(zip(HEAD, f[:len(HEAD)]))
        legs = f[len(HEAD):]
        if len(legs) != 7*n:
            raise ValueError('bad weak Born record')
        rows.append((head, legs))
    return rows


def profile(x, kind):
    return 2*x/(1+x) if kind == 1 else x


def prepare(trace, out, qcut, qfactor):
    """Rebuild the production transfer (redistribute) from the trace and write probes."""
    borns = load_borns(trace/'weak_borns.dat')
    with np.load(trace/'weak_pairs.npz') as z:
        pairs = {k: z[k] for k in z.files}
    with np.load(trace/'trace.npz') as t:
        tr = {k: t[k] for k in t.files}
    order = np.argsort(pairs['row'], kind='stable')
    rows, starts = np.unique(pairs['row'][order], return_index=True)
    groups = dict(zip(rows, np.split(order, starts[1:])))
    probes, stat = [], dict(S=0, H=0, retry=0, partners=0, max_closure=0., events=len(tr['raw']))
    seen = set()
    for head, legs in borns:
        r = int(head['row'])
        if r in seen:
            raise ValueError('duplicate event')
        seen.add(r)
        if tr['digest'][r].tobytes().hex() != head['hash']:
            raise ValueError('event identity mismatch between trace and Born record')
        g = groups.pop(r)
        kind = int(head['kind'])
        if not (pairs['kind'][g] == kind).all() or (kind == 2 and len(g) != 1):
            raise ValueError('partner bookkeeping')
        start, raw, s, pool, base = (float(head[k]) for k in ('start', 'raw', 's', 'pool', 'base'))
        amount, kt, q = pairs['amount'][g], pairs['kt'][g], pairs['q'][g]
        if (not np.isclose(amount.sum(), base, rtol=1e-12) or np.any(q >= start)
                or np.any(q != np.maximum(qcut, qfactor*kt)) or raw != tr['raw'][r]
                or (kind == 1 and raw != s) or (kind == 2 and amount[0] != abs(raw))
                or (kind == 2 and np.sign(raw)*s >= 0)):
            raise ValueError(f'partner or denominator mismatch at {r}')
        # Production: allocation by the shared S capacity, profile-damped share.
        budget = min(pool, abs(s))/pool/abs(raw)
        a = amount*budget*profile(np.minimum(1., kt/start), int(head['profile']))
        gpt = float(head['gpt'])
        moved = a[gpt > q].sum() if gpt >= 0 else 0.
        err = abs(moved - float(head['moved'])) + abs(moved - tr['moved'][r])
        if err > 1e-12 or abs(max(0., 1-base*budget) - float(head['loss_capacity'])) > 1e-12:
            raise ValueError(f'transfer closure failed at {r}: {err}')
        stat['max_closure'] = max(stat['max_closure'], err)
        stat['S' if kind == 1 else 'H'] += 1
        stat['retry'] += gpt == -2
        stat['partners'] += len(g)
        probes.append(' '.join([head['row'], head['seed'], head['ea'], head['eb'], head['start'],
                                head['opt'], head['nlegs'], str(len(g)), *legs,
                                *(f'{x:.17g} {y:.17g}' for x, y in zip(q, a))]))
    if groups:
        raise ValueError('partners without Born record')
    noprobe = np.setdiff1d(np.flatnonzero(tr['moved'] > 0), sorted(seen))
    if len(noprobe):
        raise ValueError(f'{len(noprobe)} moved events without probe')
    out.mkdir(parents=True, exist_ok=True)
    (out/'probes.dat').write_text('\n'.join(probes)+'\n')
    stat = {k: (float(v) if isinstance(v, (float, np.floating)) else int(v)) for k, v in stat.items()}
    (out/'prepare.json').write_text(json.dumps(stat, indent=1)+'\n')
    print(stat)


# ------------------------------------------------------------------- marks
def mark_rows(paths):
    raw = {}
    for path in paths:
        block = int(re.match(r'marks_b(\d+)_', path.name)[1])
        with path.open() as f:
            for row in csv.DictReader(f):
                key = (block, int(row['row']), int(row['variant']))
                if key in raw:
                    raise ValueError('duplicate mark row')
                raw[key] = row
    if not raw:
        raise ValueError('no mark tables')
    return raw


def read_marks(paths, n):
    """Combine seed blocks marks_b{block}_{shard}.csv. g0 (original seed) comes
    from block 0; seed sums, squares and counts add up over blocks whose seed
    index ranges [b R, b R + R) are disjoint."""
    raw = mark_rows(paths)
    blocks = sorted({b for b, _, _ in raw})
    variants = sorted({v for _, _, v in raw})
    rows = sorted({r for _, r, _ in raw})
    cover = {b: sorted({v for bb, _, v in raw if bb == b}) for b in blocks}
    if (blocks[0] != 0 or cover[0] != variants
            or len(raw) != len(rows)*sum(len(c) for c in cover.values())):
        raise ValueError('incomplete mark table')
    m = {}
    for v in variants:
        out = dict(lam=float(raw[(0, rows[0], v)]['lambda']), R=0.,
                   blocks=sum(v in c for c in cover.values()), seeds=[])
        for key in ('g0', 'sum_g', 'sum_g2', 'n_marked', 'n_retry', 'n_empty', 'forced'):
            out[key] = np.zeros(n)
        for b in blocks:
            if v not in cover[b]:
                continue
            rr = [raw[(b, r, v)] for r in rows]
            R = {int(x['R']) for x in rr}
            if len(R) != 1:
                raise ValueError('mixed seed counts')
            R = R.pop()
            lo = b*R
            if any(lo < hi and l2 < lo + R for l2, hi in out['seeds']):
                raise ValueError(f'overlapping seed ranges at variant {v}, block {b}')
            out['seeds'].append((lo, lo + R))
            out['R'] += R
            for key in ('sum_g', 'sum_g2', 'n_marked', 'n_retry', 'n_empty'):
                out[key][rows] += [float(x[key]) for x in rr]
            forced = np.array([float(x['forced']) for x in rr])
            if b == 0:
                out['g0'][rows] = [float(x['g0']) for x in rr]
                out['forced'][rows] = forced
            elif not np.array_equal(out['forced'][rows], forced):
                raise ValueError('forced bound changed between blocks')
        R = out['R']
        out['mean'] = out['sum_g']/R
        # Variance of the R-seed mean of one event (mark noise only).
        out['noise'] = np.maximum(0., out['sum_g2']/R - out['mean']**2)/(R-1)
        m[v] = out
    return m, np.array(rows)


# ---------------------------------------------------------------- analysis
def observables(proc):
    name, edges = PT[proc]
    return {name: edges, **{k: v for k, v in OTHER.get(proc, {}).items() if not k.endswith('_y')},
            'j1_pt': [-1, 10, 15, 20, 30, 40, 60, 100]}


def bins(data, obs):
    """Per-event one-hot bin matrices from the showered output (rows = events)."""
    mats = {}
    for var, edges in obs.items():
        idx = index(data[var], edges)
        mats[var] = (np.arange(len(edges)) == idx[:, None]).astype(float), [str(e) for e in edges]
    j = np.where(np.isnan(data['j1_pt']), -1., data['j1_pt'])
    for v in (20, 30):
        mats[f'veto{v}'] = np.stack([j < v, j >= v], axis=1).astype(float), ['pass', 'fail']
    # Totals: signed (zero in expectation) and absolute (= -|w| m).
    mats['total'] = np.stack([np.ones(len(j)), np.sign(data['w_lhe'])], axis=1), ['signed', 'abs']
    return mats


def stats(x, rel):
    """Mean, iid error over hard events and the common normalisation error."""
    mean = x.mean(axis=0)
    var = x.var(axis=0, ddof=1)/len(x) + (rel*mean)**2
    return mean, np.sqrt(var)


def power(x1, x2, l1, l2):
    """Paired log-slope d ln Delta / d ln lambda between couplings l1 > l2."""
    a, b = x1.mean(axis=0), x2.mean(axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        p = np.log(a/b)/np.log(l1/l2)
        infl = (x1/a - x2/b)/np.log(l1/l2)
        return p, infl.std(axis=0, ddof=1)/np.sqrt(len(x1))


def gls(X, D):
    """GLS of the mean of X (events, k) on D (k, p) with the event-level
    covariance (common hard events and common seeds across couplings).
    Also returns M with beta = M mean(X), so M x_e is the per-event influence."""
    n = X.shape[0]
    y = X.mean(axis=0)
    Ci = np.linalg.pinv(np.cov(X, rowvar=False)/n, rcond=1e-14)
    cov = np.linalg.inv(D.T @ Ci @ D)
    M = cov @ D.T @ Ci
    beta = M @ y
    r = y - D @ beta
    sd = np.sqrt(np.diag(cov))
    return beta, cov, float(r @ Ci @ r), np.linalg.cond(cov/np.outer(sd, sd)), M


def fit(X, lams, powers):
    """Per-bin fit Delta(lambda) = sum_k c_k lambda^k. X: events, bins, couplings."""
    D = np.array([[l**k for k in powers] for l in lams])
    res = []
    for b in range(X.shape[1]):
        try:
            res.append(gls(X[:, b, :], D))
        except np.linalg.LinAlgError:
            k = len(powers)
            res.append((np.full(k, np.nan), np.full((k, k), np.nan), np.nan, np.inf,
                        np.full((k, len(lams)), np.nan)))
    return res


def joint(X, lams, powers):
    """All bins of one observable: chi2 and a Wald test of vanishing lambda^0 terms."""
    n, nb, nl = X.shape
    d = np.array([[l**k for k in powers] for l in lams])
    D = np.kron(np.eye(nb), d)
    flat = X.reshape(n, -1)
    keep = flat.std(axis=0) > 0
    beta, cov, chi2, _, _ = gls(flat[:, keep], D[keep])
    out = dict(chi2=chi2, ndf=int(keep.sum()) - D.shape[1])
    if 0 in powers:
        i = np.arange(nb)*len(powers) + list(powers).index(0)
        c = beta[i]
        out['wald_c0'] = float(c @ np.linalg.pinv(cov[np.ix_(i, i)]) @ c)
        out['wald_ndf'] = nb
    return out


def mean_err(c):
    return float(c.mean()), float(c.std(ddof=1)/np.sqrt(len(c)))


def replica_bins(args, info, lhe, obs, data):
    from replicas import read
    from analyse_profiles import inspect_match
    # Replicas showered a file with the same ordered hard events (DR1 may differ).
    inspect_match(args.replica_source, lhe)
    summ = args.replica_source.with_suffix('.summary.txt').read_text()
    rinfo = dict(info, hash=re.search('lhe_fnv1a64 = (.*)', summ)[1])
    # Same shower configuration apart from input file, seeds and DR flags.
    ignore = ('lhe_file', 'lhe_bytes', 'lhe_fnv1a64', 'header_delta_flags', 'seed', 'event_seeds',
              'Random:seed')

    def config(path):
        return [ln for ln in path.read_text().splitlines()
                if not ln.strip().startswith(ignore) and not re.search(r'(time|date|elapsed|cpu)', ln, re.I)]
    ref = config(args.runs/'observables'/f'{args.proc}_{args.tag}.summary.txt')
    rep = {}
    for i in range(1, args.nrep+1):
        prefix = args.replicas/f'{args.replica_source.stem}_{i}'
        if config(prefix.with_suffix('.summary.txt')) != ref:
            raise ValueError(f'{prefix}: shower configuration differs from the original output')
        d = read(prefix, rinfo, args.replica_seed + i, list(obs))
        if d['status'].any() or not np.array_equal(d['w_lhe'], data['w_lhe']):
            raise ValueError('replica mismatch')
        d['w'] = d['w_lhe']
        for k, (mat, _) in bins(d, obs).items():
            rep[k] = rep.get(k, 0.) + mat/args.nrep
    return rep


def analyse(args):
    out, proc = args.out, args.proc
    with np.load(args.trace/'trace.npz') as t:
        digest, moved_trace, kind_trace = t['digest'], t['moved'], t['kind']
    lhe = args.runs/'observables'/f'{proc}_{args.tag}.lhe'
    keys = {d.tobytes(): i for i, d in enumerate(digest)}
    order = np.array([keys.pop(k) for k in records(lhe)])  # LHE position -> trace row
    if keys:
        raise ValueError('trace and output file contain different events')
    obs = observables(proc)
    data, info = sample(args.runs, proc, args.tag, list(obs),
                        directory=args.runs/f'{proc}_{args.tag}'/'Events'/args.tag)
    summary = (args.runs/'observables'/f'{proc}_{args.tag}.summary.txt').read_text()
    if 'pTmin=10' not in re.search(r'jets = .*', summary)[0]:
        raise ValueError('j1_pt binning assumes jets with pT > 10 GeV')
    if info['failed'] or info['flagged']:
        raise ValueError('failed showers in output file')
    keep, _ = marks(lhe, data)
    if not np.allclose(1-keep, moved_trace[order], rtol=0, atol=2e-14):
        raise ValueError('output-file DR1 does not reproduce the traced transfer')
    if not (kind_trace[order] == data['isorh']).all():
        raise ValueError('S/H mismatch')
    rel = info['dJ']/info['J']
    n = len(order)
    if not np.allclose(np.abs(data['w']), info['J'], rtol=1e-6):
        raise ValueError('expected equal-magnitude weights')
    tab, _ = read_marks(sorted(args.marks.glob('marks_b*_*.csv')), len(digest))
    m = {v: {k: (val[order] if isinstance(val, np.ndarray) else val) for k, val in d.items()}
         for v, d in tab.items()}
    close = np.abs(m[0]['g0'] - moved_trace[order]).max()
    if close > 1e-12:
        raise ValueError(f'original-seed public-API transfer fails closure {close}')
    w = data['w']
    mats = bins(data, obs)
    rep = replica_bins(args, info, lhe, obs, data) if args.replicas else None
    variants = sorted(m)
    fixed = [v for v in variants if v > 0]
    small = [v for v in fixed if m[v]['lam'] <= FIT_MAX]
    check = [v for v in small if m[v]['lam'] <= FIT_MAX_CHECK]
    ls, lc = [m[v]['lam'] for v in small], [m[v]['lam'] for v in check]
    rows, prow, frows, grows, jrows, krows = [], [], [], [], [], []
    for v in variants:
        for label, mm in (('seed0', m[v]['g0']), ('multiseed', m[v]['mean'])):
            tot, tot_e = stats((-w*mm)[:, None], rel)
            ab, ab_e = stats((-abs(w)*mm)[:, None], rel)
            noise = np.sqrt((w**2*m[v]['noise']).sum())/n if label == 'multiseed' else np.nan
            grows.append(dict(process=proc, variant=v, lam=m[v]['lam'], estimator=label,
                              R=m[v]['R'], signed_total_pb=tot[0], signed_total_err=tot_e[0],
                              abs_total_pb=ab[0], abs_total_err=ab_e[0],
                              abs_total_mark_noise=noise,
                              moved_S_pb=np.sum(np.where(data['isorh'] == 1, w*mm, 0))/n,
                              moved_H_pb=np.sum(np.where(data['isorh'] == 2, w*mm, 0))/n,
                              mark_rate=(m[v]['n_marked']/m[v]['R']).mean(),
                              retries=int(m[v]['n_retry'].sum()),
                              guarded_events=int((m[v]['forced'] > 0).sum())))
    for obsname, (mat, labels) in mats.items():
        sets = [('original', mat)] + ([('replicas', rep[obsname])] if rep else [])
        for src, H in sets:
            xs = {}
            base = (w[:, None]*H).mean(axis=0)
            for v in variants:
                for label, mm in (('seed0', m[v]['g0']), ('multiseed', m[v]['mean'])):
                    x = -(w*mm)[:, None]*H
                    xs[(v, label)] = x
                    d, e = stats(x, rel)
                    noise = (np.sqrt(((w**2*m[v]['noise'])[:, None]*H**2).sum(axis=0))/n
                             if label == 'multiseed' else np.full(len(d), np.nan))
                    ax = np.abs(x)
                    with np.errstate(divide='ignore', invalid='ignore'):
                        neff = ax.sum(axis=0)**2/(x**2).sum(axis=0)
                        top = ax.max(axis=0)/ax.sum(axis=0)
                    for j, lab in enumerate(labels):
                        rows.append(dict(process=proc, observable=obsname, bin=lab, output=src,
                                         variant=v, lam=m[v]['lam'], estimator=label,
                                         rate_pb=base[j], delta_pb=d[j], error_pb=e[j],
                                         mark_noise_pb=noise[j], pull=d[j]/e[j] if e[j] else np.nan,
                                         slope_pb=d[j]/m[v]['lam'] if v else np.nan,
                                         neff=neff[j], max_share=top[j]))
            for label in ('multiseed', 'seed0'):
                for v1, v2 in zip(fixed[:-1], fixed[1:]):
                    a, b = xs[(v1, label)], xs[(v2, label)]
                    p, pe = power(a, b, m[v1]['lam'], m[v2]['lam'])
                    da, ea = stats(a, rel)
                    db, eb = stats(b, rel)
                    for j, lab in enumerate(labels):
                        prow.append(dict(process=proc, observable=obsname, bin=lab, output=src,
                                         estimator=label, lam_hi=m[v1]['lam'], lam_lo=m[v2]['lam'],
                                         power=p[j], power_error=pe[j],
                                         resolved=int(abs(da[j]) > 3*ea[j] and abs(db[j]) > 3*eb[j]),
                                         pull_hi=da[j]/ea[j], pull_lo=db[j]/eb[j]))
                X = np.stack([xs[(v, label)] for v in small], axis=-1)
                f2, f3 = fit(X, ls, (1, 2)), fit(X, ls, (0, 1, 2))
                fc = fit(np.stack([xs[(v, label)] for v in check], axis=-1), lc, (1, 2))
                nom, l1 = xs[(0, label)], xs[(fixed[0], label)]
                for j, lab in enumerate(labels):
                    beta, cov, chi2, cond, M = f2[j]
                    b3, cov3, chi3, cond3, _ = f3[j]
                    bc, covc = fc[j][0], fc[j][1]
                    be, e3 = np.sqrt(np.diag(cov)), np.sqrt(np.diag(cov3))
                    # Per-event influences: nominal shift, A, A+B (all paired).
                    Ae, ABe = X[:, j, :] @ M[0], X[:, j, :] @ (M[0] + M[1])
                    ne = nom[:, j]
                    nm, ne_err = mean_err(ne)
                    A = beta[0]
                    with np.errstate(divide='ignore', invalid='ignore'):
                        ratio = nm/A
                        ratio_err = abs(ratio)*mean_err(ne/nm - Ae/A)[1]
                    dq, dq_err = mean_err(ne - ABe)
                    dl, dl_err = mean_err(ne - Ae)
                    sm = X[:, j, -1]/ls[-1]
                    frows.append(dict(process=proc, observable=obsname, bin=lab, output=src,
                                      estimator=label, rate_pb=base[j], A_pb=A, A_err=be[0],
                                      B_pb=beta[1], B_err=be[1], chi2=chi2, ndf=len(small)-2,
                                      cond=cond, corr_AB=cov[0, 1]/(be[0]*be[1]), fit_max=FIT_MAX,
                                      C0_pb=b3[0], C0_err=e3[0], A3_pb=b3[1], A3_err=e3[1],
                                      chi2_3=chi3, cond_3=cond3,
                                      A_le16_pb=bc[0], A_le16_err=np.sqrt(covc[0, 0]),
                                      slope_smallest=sm.mean(), slope_smallest_err=mean_err(sm)[1],
                                      nominal_pb=nm, nominal_err=ne_err,
                                      lam1_pb=l1[:, j].mean(), lam1_err=mean_err(l1[:, j])[1],
                                      nominal_over_A=ratio, nominal_over_A_err=ratio_err,
                                      nominal_minus_A_pb=dl, nominal_minus_A_err=dl_err,
                                      nominal_minus_AB_pb=dq, nominal_minus_AB_err=dq_err))
                j2, j3 = joint(X, ls, (1, 2)), joint(X, ls, (0, 1, 2))
                jrows.append(dict(process=proc, observable=obsname, output=src, estimator=label,
                                  fit_max=FIT_MAX, chi2_linear_quadratic=j2['chi2'], ndf=j2['ndf'],
                                  chi2_with_constant=j3['chi2'], ndf_3=j3['ndf'],
                                  wald_constant=j3['wald_c0'], wald_ndf=j3['wald_ndf']))
    for obsname, lab, desc in KEY:
        for f in frows:
            if (f['observable'], f['bin'], f['estimator']) == (obsname, lab, 'multiseed'):
                krows.append(dict(key=desc, observable=obsname, bin=lab, output=f['output'],
                                  **{k: f[k] for k in (
                                      'rate_pb', 'nominal_pb', 'nominal_err', 'lam1_pb', 'lam1_err',
                                      'A_pb', 'A_err', 'B_pb', 'B_err', 'chi2', 'ndf', 'C0_pb',
                                      'C0_err', 'A_le16_pb', 'A_le16_err', 'slope_smallest',
                                      'slope_smallest_err', 'nominal_over_A', 'nominal_over_A_err',
                                      'nominal_minus_AB_pb', 'nominal_minus_AB_err')}))
    out.mkdir(parents=True, exist_ok=True)
    for name, table in (('bins', rows), ('powers', prow), ('fits', frows), ('global', grows),
                        ('joint', jrows), ('key_figures', krows)):
        write(out/f'{proc}_{name}.csv', table)
    (out/'norm.json').write_text(json.dumps(dict(J=info['J'], dJ=info['dJ'], N=n,
                                                 fit_couplings=ls), indent=1)+'\n')


# ------------------------------------------------------------- controls
def seeds(out, marks_dir):
    """Block 0 against blocks >= 1, PAIRED per event (the hard-event spread is
    common and cancels). noise_ratio = sum d^2 / sum (var0 + var1) ~ 1 checks
    the per-event mark-noise estimate."""
    raw = mark_rows(sorted(marks_dir.glob('marks_b*_*.csv')))
    norm = json.loads((out/'norm.json').read_text())
    unit = norm['J']/norm['N']
    table = {}
    for (b, r, v), x in raw.items():
        t = table.setdefault((v, 'b0' if b == 0 else 'more'), {})
        s = t.setdefault(r, [0., 0., 0.])
        s[0] += float(x['sum_g'])
        s[1] += float(x['sum_g2'])
        s[2] += float(x['R'])
    res = []
    for v in sorted({v for v, k in table if k == 'more'}):
        a, b = table[(v, 'b0')], table[(v, 'more')]
        if a.keys() != b.keys():
            raise ValueError('seed blocks cover different events')
        r = sorted(a)
        A, B = np.array([a[k] for k in r]), np.array([b[k] for k in r])
        ma, mb = A[:, 0]/A[:, 2], B[:, 0]/B[:, 2]
        va = np.maximum(0., A[:, 1]/A[:, 2] - ma**2)/(A[:, 2]-1)
        vb = np.maximum(0., B[:, 1]/B[:, 2] - mb**2)/(B[:, 2]-1)
        d = ma - mb
        nev = norm['N']   # events without a probe contribute exactly zero
        lam = float(next(x['lambda'] for (bb, rr, vv), x in raw.items() if vv == v))
        res.append(dict(variant=v, lam=lam, R_block0=A[0, 2], R_more=B[0, 2],
                        moved_block0_pb=unit*ma.sum(), moved_more_pb=unit*mb.sum(),
                        diff_pb=unit*d.sum(), diff_err_paired_pb=unit*np.sqrt((d**2).sum()),
                        diff_err_expected_pb=unit*np.sqrt((va+vb).sum()),
                        pull_paired=d.sum()/np.sqrt((d**2).sum()),
                        noise_ratio=(d**2).sum()/(va+vb).sum(),
                        err_unpaired_pb=unit*np.hypot(ma.std(ddof=1), mb.std(ddof=1))*np.sqrt(nev),
                        per_lambda_block0_pb=unit*ma.sum()/lam, per_lambda_more_pb=unit*mb.sum()/lam))
    write(out/'seed_blocks.csv', res)
    return res


def guard_probes(out, marks_dir):
    raw = mark_rows(sorted(marks_dir.glob('marks_b0_*.csv')))
    forced = {r for (b, r, v), x in raw.items() if v == 0 and float(x['forced']) > 0}
    lines = [ln for ln in (out/'probes.dat').read_text().splitlines()
             if int(ln.split(maxsplit=1)[0]) in forced]
    if len(lines) != len(forced):
        raise ValueError('forced rows without probe')
    (out/'guard').mkdir(parents=True, exist_ok=True)
    (out/'guard'/'probes.dat').write_text('\n'.join(lines)+'\n')
    print(len(lines), 'guard probes')


def guard(out):
    norm = json.loads((out/'norm.json').read_text())
    unit = 1e3*norm['J']/norm['N']    # fb per event and unit moved fraction
    flav = {int(ln.split()[0]): tuple(sorted(map(int, ln.split()[8:16:7])))
            for ln in (out/'guard'/'probes.dat').read_text().splitlines()}
    mean = {}
    res, diff = [], []
    for mode in ('guard', 'noguard'):
        raw = mark_rows(sorted((out/'guard'/mode).glob('marks_b0_*.csv')))
        for v in sorted({v for _, _, v in raw}):
            rr = {r: x for (b, r, vv), x in raw.items() if vv == v}
            rows = sorted(rr)
            mm = np.array([float(rr[r]['sum_g'])/float(rr[r]['R']) for r in rows])
            mean[(mode, v)] = dict(zip(rows, mm))
            lam = float(rr[rows[0]]['lambda'])
            marked = sum(float(x['n_marked']) for x in rr.values())/sum(float(x['R']) for x in rr.values())
            res.append(dict(mode=mode, variant=v, lam=lam, events=len(mm), R=int(rr[rows[0]]['R']),
                            abs_moved_fb=unit*mm.sum(), err_fb=unit*mm.std(ddof=1)*np.sqrt(len(mm)),
                            per_lambda_fb=unit*mm.sum()/lam if v else np.nan, mark_rate=marked))
    for v in sorted({v for _, v in mean}):
        g, ng = mean[('guard', v)], mean[('noguard', v)]
        if g.keys() != ng.keys():
            raise ValueError('guard and no-guard runs cover different events')
        rows = sorted(g)
        d = np.array([ng[r] - g[r] for r in rows])
        hit = [flav[r] for r, x in zip(rows, d) if x != 0]
        kinds = sorted(set(hit))
        diff.append(dict(variant=v, lam=float(next(x['lam'] for x in res if x['variant'] == v)),
                         noguard_minus_guard_fb=unit*d.sum(),
                         err_fb=unit*d.std(ddof=1)*np.sqrt(len(d)),
                         pull=d.sum()/(d.std(ddof=1)*np.sqrt(len(d))),
                         events_with_difference=len(hit),
                         initial_states=' '.join(f'{a}/{b}:{hit.count((a, b))}' for a, b in kinds)))
    write(out/'guard_control.csv', res)
    write(out/'guard_difference.csv', diff)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    s = p.add_subparsers(dest='cmd', required=True)
    a = s.add_parser('prepare')
    a.add_argument('trace', type=Path)
    a.add_argument('out', type=Path)
    a.add_argument('--qcut', type=float, default=3., help='scaleMCcut of the sample [GeV]')
    a.add_argument('--qfactor', type=float, default=1.)
    b = s.add_parser('analyse')
    b.add_argument('out', type=Path)
    b.add_argument('marks', type=Path)
    b.add_argument('runs', type=Path)
    b.add_argument('proc')
    b.add_argument('tag')
    b.add_argument('--trace', type=Path, help='directory of trace.npz (default: MARKS)')
    b.add_argument('--replicas', type=Path)
    b.add_argument('--replica-source', type=Path, help='LHE file the replicas showered')
    b.add_argument('--replica-seed', type=int, help='replica i used seed REPLICA_SEED + i')
    b.add_argument('--nrep', type=int, default=12)
    c = s.add_parser('seeds')
    c.add_argument('out', type=Path)
    c.add_argument('marks', type=Path)
    d = s.add_parser('guard-probes')
    d.add_argument('out', type=Path)
    d.add_argument('marks', type=Path)
    e = s.add_parser('guard')
    e.add_argument('out', type=Path)
    args = p.parse_args()
    if args.cmd == 'prepare':
        prepare(args.trace, args.out, args.qcut, args.qfactor)
    elif args.cmd == 'analyse':
        args.trace = args.trace or args.marks
        if args.replicas and (args.replica_source is None or args.replica_seed is None):
            p.error('--replicas needs --replica-source and --replica-seed')
        analyse(args)
    elif args.cmd == 'seeds':
        seeds(args.out, args.marks)
    elif args.cmd == 'guard-probes':
        guard_probes(args.out, args.marks)
    else:
        guard(args.out)


if __name__ == '__main__':
    main()

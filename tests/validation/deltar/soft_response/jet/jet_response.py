#!/usr/bin/env python3
"""DY+jet: response of every recorded step-2 MINT proposal to a soft-angular MC factor.

DIAGNOSTIC ONLY (pre-Delta-r, mode 1, frozen grids and bounds, shower unchanged).
Every type-12 (S, every fold) and type-13 (H, every history) line created by one
native MC map b is linear in M_b, so with M_b -> f_b M_b
    new_row = rest + sum_b f_b c_b
holds exactly on every trial, accepted or rejected. rest (real, Born, virtual,
G, Delta factors, quark-emission maps) is unchanged. f_b uses map b's own Born
and gluon in that Born's CM (jet_soft.py).

Rates use renewal blocks (a run of proposals ending at a hit) as independent
units, strata = (job with split suffix removed, stream), as analyse_proposals.py.
Two stratum mixtures are reported: 'hits' (observed hits per stratum, the
analyse_proposals ideal b -> inf estimate) and 'A' (frozen step-1 integral of
the stream). Single-block strata get a 100% guard on their contribution; for
'A', unsampled strata are counted positive with a 100% guard on their
negative mass.

Inputs (read only): --export, --recorded (record.py output), --trace (guard
trace of the export), optional --ideal (analyse_proposals.py CSV, --run tag).
Outputs: --work (per-job npz caches) and --out (rates.csv, results.md,
checks.txt, details.json).

  python3 -I -B jet_response.py --export E --recorded R --trace T --work W --out O \
      [--ideal proposals_jet.csv --run symminspect] [--jobs 2] [--reuse]
"""
import argparse
import csv
import hashlib
import json
import re
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent.parent)]
import jet_soft as js                                        # noqa: E402
from analyse_histories import records                        # noqa: E402
from record import AUDITS, channels_of, tree_digest           # noqa: E402
from run_soft_response import Checks, load_text, tag          # noqa: E402

ICOLS = ('trial', 'call', 'nfks', 'ifks', 'jfks', 'pdg', 'n12', 'n13', 'flag', 'ijet',
         *(f'pdg{i}' for i in range(1, 7)), *(f'col{i}' for i in range(1, 7)))
FCOLS = ('sqrts', 'xi', 'y', 'k0', 'k1', 'k2', 'k3', 'j0', 'j1', 'j2', 'j3', 'e1', 'pz1', 'cons')
TCOLS = ('trial', 'vn', 'acc', 'ok', 'ncall', 'nrows', 'ntagbad', 'bound', 'f1', 'rabs', 'maxid')
NH = 11              # row header: trial grp j kind nc nreal raw rest real1 real11 g810
# (c, lambda); lambda = inf drops the radiator: first order in alpha_s, a sensitivity check only
GATES = {'gate_c0.05': (.05, 1.), 'gate_c0.025': (.025, 1.), 'powergate_c0.05': (.05, np.inf)}
VARIANTS = ('native', *GATES, 'veto', 'lcf')
QUANT = ('S_abs', 'S_sig', 'S_neg', 'H_abs', 'H_sig', 'H_neg', 'Hc_abs', 'Hc_neg',
         'Sn_neg', 'dS', 'dH', 'S_pn', 'S_np', 'H_pn', 'H_np', 'Hc_np')
NEAR_CUT = 35.       # GeV: S rows whose Born jet pT is below this are 'near the 30 GeV generation cut'
QQ = ('uux', 'uxu', 'ddx', 'dxd')
NV, NQ = len(VARIANTS), len(QUANT)


def parse_rows(path):
    tok = np.fromstring(path.read_text(), sep=' ')
    n, i, starts = len(tok), 0, []
    while i < n:
        starts.append(i)
        i += NH + 2 * int(tok[i + 4])
    if i != n:
        raise ValueError(f'{path}: ragged rows file')
    s = np.array(starts)
    hdr = tok[s[:, None] + np.arange(NH)]
    ncs = hdr[:, 4].astype(int)
    re_ = np.repeat(np.arange(len(s)), ncs)
    off = np.repeat(s + NH, ncs) + 2 * (np.arange(ncs.sum()) - np.repeat(np.cumsum(ncs) - ncs, ncs))
    return hdr, re_, tok[off].astype(int), tok[off + 1]


# ------------------------------------------------------------------ per map call
def call_factors(c):
    """Status, rho, x and the factor of every variant for every map call."""
    n = len(c['trial'])
    k = np.column_stack([c['k0'], c['k1'], c['k2'], c['k3']])
    pj = np.column_stack([c['j0'], c['j1'], c['j2'], c['j3']])
    ptype = np.column_stack([c[f'col{i}'] for i in range(1, 7)]).astype(int)
    gluon = c['pdg'] == 21
    ijet = c['ijet'].astype(int)
    cols = js.born_colours(ptype, c['ifks'].astype(int), ijet)
    rho, _, _, ok = js.soft_ratio(c['sqrts'], k, pj, c['e1'], c['pz1'], cols)
    sup = gluon & (ijet > 0) & ok
    st = np.where(~gluon, js.QUARK, np.where(sup, js.EVAL, js.UNSUP))
    rho = np.where(sup, rho, 1.)
    ptj = np.hypot(pj[:, 1], pj[:, 2])                    # Q: Born-jet pT (Born CM = lab up to a z boost)
    x = np.where(sup & (ptj > 0), js.resolution(k, pj) / np.where(ptj > 0, ptj, 1.), np.inf)
    colour = js.casimir(cols[0]) + js.casimir(cols[1])
    F = {'native': np.ones(n), 'veto': np.where(sup, np.clip(rho, 0., 1.), 1.), 'lcf': rho}
    for name, (cut, lam) in GATES.items():
        F[name] = js.gate_factor(rho, x, colour, ptj, sup, cut, lam)
    fac = np.array([F[v] for v in VARIANTS])
    if not np.isfinite(fac).all():
        raise ValueError('non-finite factor')
    return dict(status=st, rho=rho, x=x, ptj=ptj, fac=fac)


def frame_diag(c, st):
    """Born-CM kinematics and the recorded FKS y against the Born-CM angle of the map's gluon."""
    e = st == js.EVAL
    k3 = np.column_stack([c['k1'], c['k2'], c['k3']])
    j3 = np.column_stack([c['j1'], c['j2'], c['j3']])
    om, nj = np.linalg.norm(k3, axis=1), np.linalg.norm(j3, axis=1)
    sq = c['sqrts']
    d = dict(cons_max=float(c['cons'].max()),
             beam_max=float(np.max(np.abs(c['e1'] - sq / 2) / sq + np.abs(np.abs(c['pz1']) - c['e1']) / sq)),
             gluon_mass_max=float(np.max(np.abs(c['k0'] - om) / np.maximum(c['k0'], 1e-300))),
             jet_mass_max=float(np.max(np.where(e, np.abs(c['j0'] - nj) / np.maximum(c['j0'], 1e-300), 0.))))
    jf, ij = c['jfks'].astype(int), c['ijet'].astype(int)
    cosj = np.einsum('ij,ij->i', k3, j3) / np.maximum(om * nj, 1e-300)
    sgn = np.sign(c['pz1'])
    yb = np.where(jf == 1, sgn * c['k3'] / om, np.where(jf == 2, -sgn * c['k3'] / om, cosj))
    good = e & ((jf <= 2) | (jf == ij))
    m = good & (c['xi'] >= .01) & (c['xi'] < .1)
    d['dy_median_xi_0.01_0.1'] = float(np.median(np.abs(yb[m] - c['y'][m]))) if m.any() else 0.
    d['n_xi_below_0.01'] = int(np.sum(good & (c['xi'] < .01)))
    d['fsr_j_not_jet'] = int(np.sum(e & (jf > 2) & (jf != ij)))
    return d


# ------------------------------------------------------------------ per job
def job_rows(args):
    rec, work, job = args
    sub = rec / 'replay' / 'SubProcesses' / job
    a = load_text(sub / 'so_calls.dat', len(ICOLS) + len(FCOLS))
    c = {k: a[:, i] for i, k in enumerate(ICOLS + FCOLS)}
    cf = call_factors(c)
    fac = cf['fac']
    T = dict(zip(TCOLS, load_text(sub / 'so_trials.dat', len(TCOLS)).T))
    nt = len(T['trial'])
    info = dict(job=job, trials=nt, calls=len(c['trial']))
    if not np.array_equal(T['trial'], np.arange(1, nt + 1)) or (T['ok'] != 1).any() or (T['ntagbad'] != 0).any():
        raise ValueError(f'{job}: trial closure flags')
    ctr, ccl = c['trial'].astype(int), c['call'].astype(int)
    first = np.full(nt + 2, -1)
    u, i0 = np.unique(ctr, return_index=True)
    first[u] = i0
    if np.any(np.diff(ctr) < 0) or not np.array_equal(ccl, np.arange(len(ccl)) - first[ctr] + 1) or \
            not np.array_equal(np.bincount(ctr, minlength=nt + 1)[1:], T['ncall'].astype(int)):
        raise ValueError(f'{job}: call numbering')
    hdr, re_, code, amt = parse_rows(sub / 'so_rows.dat')
    rtr, rgrp, rrow, rkind = (hdr[:, i].astype(int) for i in range(4))
    nreal, raw, rest, real1 = hdr[:, 5].astype(int), hdr[:, 6], hdr[:, 7], hdr[:, 8]
    if not np.array_equal(np.bincount(rtr, minlength=nt + 1)[1:], T['nrows'].astype(int)):
        raise ValueError(f'{job}: row count')
    cid, ctyp = code // 100, code % 100
    cidx = first[rtr[re_]] + cid - 1
    if (cidx < 0).any() or (ctr[cidx] != rtr[re_]).any() or (ccl[cidx] != cid).any():
        raise ValueError(f'{job}: bad call reference')
    if np.any((ctyp == 12) & (rkind[re_] != 1)) or np.any((ctyp == 13) & (rkind[re_] != 2)) or \
            np.any((ctyp != 12) & (ctyp != 13)):
        raise ValueError(f'{job}: MC line type / event kind')
    nr = len(raw)
    w12 = np.bincount(re_, weights=np.where(ctyp == 12, amt, 0.), minlength=nr)
    w13 = np.bincount(re_, weights=np.where(ctyp == 13, amt, 0.), minlength=nr)
    scale = np.maximum(np.abs(raw) + np.abs(rest) + np.bincount(re_, weights=np.abs(amt), minlength=nr), 1e-300)
    info['row_closure_max'] = float((np.abs(rest + w12 + w13 - raw) / scale).max())
    info['rows'], info['entries'] = nr, len(amt)
    S, H = rkind == 1, rkind == 2
    Hc = H & (nreal == 0)                  # real emission failed the generation cut: no type-1 line
    ptj_row = np.full(nr, np.nan)           # Born jet pT of an S row, from its type-12 maps
    m12 = ctyp == 12
    np.fmax.at(ptj_row, re_[m12], cf['ptj'][cidx[m12]])
    Sn = S & (ptj_row < NEAR_CUT)
    acc = np.zeros((NV, NQ, nt))
    newv = np.empty((NV, nr))
    for v in range(NV):
        new = rest + np.bincount(re_, weights=amt * fac[v, cidx], minlength=nr)
        if v == 0:
            info['native_rebuild_max'] = float((np.abs(new - raw) / scale).max())
            new = raw.copy()
        newv[v] = new
        d, neg = new - raw, np.where(new < 0, -new, 0.)
        q = dict(S_abs=S * np.abs(new), S_sig=S * new, S_neg=S * neg, H_abs=H * np.abs(new), H_sig=H * new,
                 H_neg=H * neg, Hc_abs=Hc * np.abs(new), Hc_neg=Hc * neg, Sn_neg=Sn * neg, dS=S * d, dH=H * d,
                 S_pn=S * (raw > 0) * neg, S_np=S * (raw < 0) * np.maximum(new, 0.),
                 H_pn=H * (raw > 0) * neg, H_np=H * (raw < 0) * np.maximum(new, 0.),
                 Hc_np=Hc * (raw < 0) * np.maximum(new, 0.))
        for k, name in enumerate(QUANT):
            acc[v, k] = np.bincount(rtr, weights=q[name], minlength=nt + 1)[1:]
    absf = acc[:, 0] + acc[:, 3]
    info['f1_closure_max'] = float(np.abs(absf[0] - T['f1']).max() / max(T['f1'].max(), 1e-300))
    st = cf['status'][cidx]
    info['status_counts'] = np.bincount(cf['status'], minlength=3).tolist()
    info['mc_abs_status'] = [float(np.abs(amt[st == s]).sum()) for s in range(3)]
    mneg = (H & (raw < 0))[re_]
    wneg = np.abs(amt[mneg])
    info['negH_mc_abs'] = float(wneg.sum())
    info['negH_mc_abs_x'] = [float(wneg[cf['x'][cidx[mneg]] < e].sum()) for e in (.03, .1, .3, 1.)]
    for v in range(1, NV):
        info[f'negH_meanfac_{VARIANTS[v]}'] = float((fac[v, cidx[mneg]] * wneg).sum())
        info[f'negH_cured_{VARIANTS[v]}'] = int(np.sum(H & (raw < 0) & (newv[v] >= 0)))
    info['negH_rows'] = int(np.sum(H & (raw < 0)))
    info.update(frame_diag(c, cf['status']))
    ev = load_text(sub / 'so_events.dat', 4).astype(int)
    key = {(x, y, z): i for i, (x, y, z) in enumerate(zip(rtr, rgrp, rrow))}
    sel = np.array([key[(x, y, z)] for x, y, z, _ in ev], dtype=int)
    if not np.array_equal(rkind[sel], ev[:, 3]) or not np.array_equal(np.flatnonzero(T['acc'] == 1) + 1, ev[:, 0]):
        raise ValueError(f'{job}: written rows / accepted trials')
    np.savez_compressed(work / f'{tag(job)}.npz', **{k: T[k] for k in ('vn', 'acc', 'bound', 'f1')},
                        variants=np.array(VARIANTS), quant=np.array(QUANT), acc_q=acc, ev_trial=ev[:, 0],
                        ev_kind=ev[:, 3], ev_raw=raw[sel], ev_w12=w12[sel], ev_w13=w13[sel], ev_real1=real1[sel],
                        ev_nreal=nreal[sel], ev_new=newv[:, sel], info=json.dumps(info))
    return job, info


# ------------------------------------------------------------------ strata
K = NV * NQ          # per-stream block of the estimate vector; streams 1 (virtual) and 2 (ordinary)


class Stratum:
    """Renewal blocks of one (base job, stream): ratio R = sum Y / sum X per column and the
    covariance of R from block influences (analyse_proposals.estimates)."""

    def __init__(self, base, stream, Y, X, A):
        self.base, self.stream, self.n, self.A = base, stream, len(X), A
        self.R = Y.sum(0) / X.sum()
        if self.n > 1:
            U = (Y - X[:, None] * self.R) / X.mean()
            self.cov, self.guard = np.cov(U, rowvar=False) / self.n, 0.
        else:                                # one block: no variance estimate, 100% guard
            self.cov, self.guard = 0., np.outer(self.R, self.R)


class Mix:
    """z = sum_s w_s R_s (per stream block) with w_s = hits ('hits') or frozen step-1 A ('A')."""

    def __init__(self, strata, mode, unsampled=()):
        self.z, self.cov, self.guard = np.zeros(2 * K), np.zeros((2 * K, 2 * K)), np.zeros((2 * K, 2 * K))
        for s in strata:
            w, sl = (s.n if mode == 'hits' else s.A), slice((s.stream - 1) * K, s.stream * K)
            self.z[sl] += w * s.R
            self.cov[sl, sl] += w ** 2 * s.cov
            self.guard[sl, sl] += w ** 2 * s.guard
        if mode == 'A':                      # A > 0 but no trial: positive S; its |neg| guarded at 100%
            for stream, A in unsampled:
                g = np.zeros(2 * K)
                for v in range(NV):
                    self.z += A * vec(v, 'S_abs', 'S_sig', stream=stream)
                    g += A * vec(v, 'S_neg', stream=stream)
                self.guard += np.outer(g, g)

    def err(self, g, guard=True):
        return float(np.sqrt(max(0., g @ (self.cov + self.guard if guard else self.cov) @ g)))

    def ratio(self, num, den):
        r = (num @ self.z) / (den @ self.z)
        return float(r), (num - r * den) / (den @ self.z)


def vec(v, *terms, stream=None):
    """Selector of +/- quantities of variant v in one stream or both, e.g. vec(0, 'S_neg', '-Hc_neg')."""
    x = np.zeros(2 * K)
    for s in ((1, 2) if stream is None else (stream,)):
        for t in terms:
            x[(s - 1) * K + v * NQ + QUANT.index(t.lstrip('-'))] += -1. if t.startswith('-') else 1.
    return x


ABS, NEG = ('S_abs', 'H_abs'), ('S_neg', 'H_neg')
# quantity -> numerator, denominator of the same variant (None: native sigma_abs), stream, unit
QUANTITIES = {
    'f_neg': (NEG, ABS, None, "fraction of the variant's own sigma_abs"),
    'f_neg_excl_cutfail_H': (('S_neg', 'H_neg', '-Hc_neg'), ('S_abs', 'H_abs', '-Hc_abs'), None,
                             'fraction; cut-fail H rows removed from numerator and denominator'),
    'f_neg_ordinary_stream': (NEG, ABS, 2, 'fraction within the ordinary stream'),
    'sigma_abs_ratio': (ABS, None, None, 'native sigma_abs'),
    'neg_total': (NEG, None, None, 'native sigma_abs'),
    'neg_H': (('H_neg',), None, None, 'native sigma_abs'),
    'neg_H_cutfail': (('Hc_neg',), None, None, 'native sigma_abs'),
    'neg_H_withreal': (('H_neg', '-Hc_neg'), None, None, 'native sigma_abs'),
    'neg_S': (('S_neg',), None, None, 'native sigma_abs'),
    'neg_S_ordinary': (('S_neg',), None, 2, 'native sigma_abs'),
    'neg_S_virtual': (('S_neg',), None, 1, 'native sigma_abs'),
    'neg_S_nearcut': (('Sn_neg',), None, None, 'native sigma_abs'),
    'dH': (('dH',), None, None, 'native sigma_abs'),
    'dS': (('dS',), None, None, 'native sigma_abs'),
    'dH_plus_dS': (('dH', 'dS'), None, None, 'native sigma_abs'),
    'H_pos_to_neg': (('H_pn',), None, None, 'native sigma_abs'),
    'H_neg_to_pos': (('H_np',), None, None, 'native sigma_abs'),
    'Hcut_neg_to_pos': (('Hc_np',), None, None, 'native sigma_abs'),
    'S_pos_to_neg': (('S_pn',), None, None, 'native sigma_abs'),
    'S_neg_to_pos': (('S_np',), None, None, 'native sigma_abs'),
}


def evaluate(M, mixture, channel):
    """Tidy rows: value, error (with guards), stat_error and the paired shift against native."""
    rows, f = [], {}

    def row(var, name, r, g, r0, g0, unit):
        rows.append(dict(mixture=mixture, channel=channel, variant=var, quantity=name, value=r, error=M.err(g),
                         stat_error=M.err(g, guard=False), shift=r - r0, shift_error=M.err(g - g0), unit=unit))

    for name, (num, den, stream, unit) in QUANTITIES.items():
        def q(v):
            d = vec(v, *den, stream=stream) if den else vec(0, *ABS)
            return M.ratio(vec(v, *num, stream=stream), d)
        r0, g0 = q(0)
        for v, var in enumerate(VARIANTS):
            r, g = q(v)
            f[var, name] = r, g
            row(var, name, r, g, r0, g0, unit)
    f0, g0 = f['native', 'f_neg']
    for var in VARIANTS:                         # events needed for the same error: (1-2f0)^2/(1-2f)^2
        r, g = f[var, 'f_neg']
        c = ((1 - 2 * f0) / (1 - 2 * r)) ** 2
        row(var, 'events_needed_ratio', c, c * (4 / (1 - 2 * r) * g - 4 / (1 - 2 * f0) * g0), 1., 0., 'native = 1')
    if mixture == 'A':
        for name, terms in (('sigma_abs_pb', ABS), ('sigma_pb', ('S_sig', 'H_sig'))):
            for v, var in enumerate(VARIANTS):
                row(var, name, float(vec(v, *terms) @ M.z), vec(v, *terms),
                    float(vec(0, *terms) @ M.z), vec(0, *terms), 'pb')
    return rows


def channel_of(job):
    p = job.split('/')[0]
    return p, ('qqbar' if any(p.startswith(f'P0_{x}_') for x in QQ) else 'qg')


def build_strata(a, jobs, ck):
    """Pool split jobs into (base, stream) strata of renewal blocks (blocks end at a hit)."""
    grids, pieces, A, mint = {}, defaultdict(list), {}, []
    trials = hits = over = 0
    for job in jobs:
        d = np.load(a.work / f'{tag(job)}.npz')
        if tuple(d['variants']) != VARIANTS or tuple(d['quant']) != QUANT:
            raise ValueError('incompatible cached trial table; rerun without --reuse')
        base = re.sub(r'_\d+$', '', job)
        text = (a.export / 'SubProcesses' / job / 'mint_grids').read_text()
        if grids.setdefault(base, text) != text:
            raise ValueError(f'{base}: incompatible split grids')
        g = next(l.split() for l in text.splitlines() if l.split()[:1] == ['SUM'])
        A[base, 2], A[base, 1] = float(g[1]), float(g[5])
        vn, hit, b, f1 = d['vn'].astype(int), d['acc'] == 1, d['bound'], d['f1']
        if len(hit) and (not hit[-1] or np.any((vn[:-1] != vn[1:]) & ~hit[:-1])):
            raise ValueError(f'{job}: MINT switched streams inside a renewal block')
        trials, hits, over = trials + len(hit), hits + int(hit.sum()), over + int(np.sum(f1 > b))
        for s in (1, 2):
            m = vn == s
            if m.any():
                Y = (d['acc_q'][:, :, m] / b[m]).reshape(K, -1).T
                starts = np.r_[0, np.flatnonzero(hit[m])[:-1] + 1]
                pieces[base, s].append((np.add.reduceat(Y, starts, 0), np.add.reduceat(f1[m] / b[m], starts)))
                pr = np.minimum(1., f1[m] / b[m])
                mint.append((int(hit[m].sum()), float(pr.sum()), float(np.sqrt((pr * (1 - pr)).sum()))))
    strata = [Stratum(k[0], k[1], np.concatenate([p[0] for p in v]), np.concatenate([p[1] for p in v]), A[k])
              for k, v in pieces.items()]
    unsampled = [(k[0], k[1], x) for k, x in A.items() if x > 0 and k not in pieces]
    pulls = np.array([(n - e) / sd for n, e, sd in mint if sd > 0])
    ck(np.abs(pulls).max() < 4.5, 'MINT acceptance closure: hits vs sum min(1, f/b) per stratum',
       f'{len(pulls)} strata, chi2 {np.sum(pulls ** 2):.1f}, max |pull| {np.abs(pulls).max():.2f}', fatal=False)
    stats = dict(attempts=trials, hits=hits, strata=len(strata), singletons=sum(s.n == 1 for s in strata),
                 overshoots=over, unsampled=unsampled, sum_A=sum(A.values()),
                 small_strata_hit_share=sum(s.n for s in strata if s.n < 5) / hits,
                 unsampled_A_share=sum(x for *_, x in unsampled) / sum(A.values()))
    return strata, stats


def all_rates(strata, stats, jobs):
    """Tidy rows for both mixtures, all channels, every P directory and the qqbar / qg families."""
    groups = {'all': None, **{c: c for j in jobs for c in channel_of(j)}}
    rows = []
    for mix in ('hits', 'A'):
        for name, ch in sorted(groups.items(), key=lambda x: x[0] != 'all'):
            keep = (lambda base: True) if ch is None else (lambda base, ch=ch: ch in channel_of(base))
            M = Mix([s for s in strata if keep(s.base)], mix,
                    [(s, x) for b, s, x in stats['unsampled'] if keep(b)])
            rows += evaluate(M, mix, name)
    return rows


# ------------------------------------------------------------------ external checks
def check_replay(a, jobs, ck):
    """The recorded replay reproduces the export: LHE records, audits, fingerprint."""
    sub, orig = a.recorded / 'replay' / 'SubProcesses', a.export / 'SubProcesses'
    want = channels_of(a.export)
    bad, hashes = [], []
    for job in jobs:
        new = list(records(sub / job / 'events.lhe'))
        if new != list(records(orig / job / 'events.lhe')) or len(new) != want.get(job) or \
                any((sub / job / f).read_bytes() != (orig / job / f).read_bytes() for f in AUDITS):
            bad.append(job)
        hashes += new
    fp = hashlib.sha256(b''.join(hashes)).hexdigest()
    ref = (a.recorded / 'fingerprint.txt').read_text().split()[0]
    ck(not bad and fp == ref and set(jobs) == set(want), 'recorded replay = export',
       f'{len(jobs)} jobs, {len(hashes)} LHE records and {"/".join(AUDITS)} identical, fingerprint {fp[:16]}; '
       f'differing {bad}')
    return hashes


def check_trace(a, jobs, ck):
    tr = np.load(a.trace)
    tix = {bytes(x): i for i, x in enumerate(tr['digest'])}
    sub = a.recorded / 'replay' / 'SubProcesses'
    dev, nmatch, cls, lab = defaultdict(float), 0, np.zeros((2, 2), int), 0
    for job in jobs:
        d = np.load(a.work / f'{tag(job)}.npz')
        idx = np.array([tix[h] for h in records(sub / job / 'events.lhe')])
        nmatch += len(idx)
        n = np.abs(tr['raw'][idx])
        for k, f in (('raw', 'ev_raw'), ('w12', 'ev_w12'), ('w13', 'ev_w13')):
            dev[k] = max(dev[k], float(np.max(np.abs(d[f] - tr[k][idx]) / n)))
        H = d['ev_kind'] == 2
        dev['w1_on_H'] = max(dev['w1_on_H'], float(np.max(np.abs(d['ev_real1'][H] - tr['w1'][idx][H]) / n[H],
                                                           initial=0.)))
        np.add.at(cls, ((tr['w1'][idx][H] == 0).astype(int), (d['ev_nreal'][H] == 0).astype(int)), 1)
        lab += not (np.array_equal(d['ev_kind'], tr['kind'][idx]) and
                    np.array_equal(d['vn'][d['ev_trial'] - 1], tr['stream'][idx]))
    ck(nmatch == len(tr['digest']) and max(dev.values()) < 1e-10 and not lab,
       'written rows = guard trace (raw, w12, w13, H real, kind, stream)',
       f'{nmatch}/{len(tr["digest"])} events; ' + ', '.join(f'{k} {v:.1e}' for k, v in dev.items()))
    ck(cls[0, 1] == 0 and cls[1, 0] == 0, 'cut-fail H label (no type-1 line) = trace w1 == 0',
       f'written H: real {cls[0, 0]}, cut-fail {cls[1, 1]}, mismatches {cls[0, 1]}/{cls[1, 0]}')


def check_ideal(a, hits_rows, stats, ck):
    """Native 'hits' mixture against the archived analyse_proposals.py ideal row of the same run."""
    rows = [r for r in csv.DictReader(a.ideal.open()) if r['run'] == a.run and r['bound'] == 'ideal']
    if len(rows) != 1:
        raise SystemExit(f'{a.ideal}: no unique ideal row for run {a.run}')
    r = {k: float(v) for k, v in rows[0].items() if k not in ('process', 'run', 'bound') and v != ''}
    for k in ('attempts', 'strata', 'singletons', 'overshoots'):
        ck(int(r[k]) == stats[k], f'proposal counts = archive: {k}', f'{stats[k]} vs {int(r[k])}')
    ck(int(r['n']) == stats['hits'], 'proposal counts = archive: hits', f'{stats["hits"]} vs {int(r["n"])}')
    get = {(x['variant'], x['quantity']): x for x in hits_rows}
    f = get['native', 'f_neg']
    ck(abs(f['value'] - r['neg']) < 1e-9 and abs(f['stat_error'] / r['error'] - 1) < 1e-6,
       'native ideal negative fraction = archived analyse_proposals ideal (same proposals)',
       f'{f["value"]:.12f} ± {f["stat_error"]:.10f} vs {r["neg"]:.12f} ± {r["error"]:.10f}')
    parts = (('neg_H', r['cut_H'] + r['other_H']), ('neg_S', r['cut_pivotal_S'] + r['other_S'] + r['V']),
             ('neg_S_virtual', r['V']))
    worst = max(abs(get['native', q]['value'] - x) for q, x in parts)
    ck(worst < 1e-9, 'native H / S / virtual negative masses = archive',
       ', '.join(f'{q} {get["native", q]["value"]:.8f} vs {x:.8f}' for q, x in parts))
    ck(abs(get['native', 'neg_H_cutfail']['value'] - r['cut_H']) < 3 * r['cut_H_error'],
       'cut-fail H (no real line) vs archived cut_H (all H terms jet-fail)',
       f'{get["native", "neg_H_cutfail"]["value"]:.6f} vs {r["cut_H"]:.6f} ± {r["cut_H_error"]:.6f} '
       '(definitions differ slightly)', fatal=False)


# ------------------------------------------------------------------ report
def pct(x, e, d=2):
    return f'{100 * x:.{d}f} ± {100 * e:.{d}f}'


def report(rows, stats, infos):
    get = {(r['mixture'], r['channel'], r['variant'], r['quantity']): r for r in rows}
    tot = lambda k: sum(i[k] for i in infos.values())
    L = ['# DY+jet soft-angular response on all recorded step-2 proposals', '',
         'Diagnostic: pre-Δr mode-1 proposals, frozen grids and bounds, native shower. Every variant uses',
         'the same proposals (paired shifts). Masses in % of the native σ_abs; f_neg in % of the variant σ_abs.',
         f'Strata {stats["strata"]} ({stats["singletons"]} single-block, guarded at 100%), hits {stats["hits"]}, '
         f'attempts {stats["attempts"]}, unsampled A>0 streams {len(stats["unsampled"])} '
         f'({100 * stats["unsampled_A_share"]:.3f}% of ΣA).', '']
    for mix in ('hits', 'A'):
        L += [f'## Mixture `{mix}`, all channels', '',
              '| variant | f_neg % | Δf_neg pp | neg H | cut-fail H | H with real | neg S | events needed |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
        for v in VARIANTS:
            g = lambda q: get[mix, 'all', v, q]
            L.append(f'| {v} | {pct(g("f_neg")["value"], g("f_neg")["error"])} | '
                     f'{pct(g("f_neg")["shift"], g("f_neg")["shift_error"])} | '
                     + ' | '.join(pct(g(q)['value'], g(q)['error']) for q in
                                  ('neg_H', 'neg_H_cutfail', 'neg_H_withreal', 'neg_S'))
                     + f' | {g("events_needed_ratio")["value"]:.3f} |')
        L.append('')
    L += ['## Channels (mixture `hits`, Δf_neg pp)', '', '| channel | native f_neg % | ' + ' | '.join(VARIANTS[1:])
          + ' |', '|---|---:|' + '---:|' * (NV - 1)]
    for ch in sorted({r['channel'] for r in rows if r['channel'] != 'all'}):
        g = lambda v: get['hits', ch, v, 'f_neg']
        L.append(f'| {ch} | {pct(g("native")["value"], g("native")["error"])} | '
                 + ' | '.join(pct(g(v)['shift'], g(v)['shift_error']) for v in VARIANTS[1:]) + ' |')
    x = np.sum([i['negH_mc_abs_x'] for i in infos.values()], 0) / tot('negH_mc_abs')
    L += ['', f'|MC| on negative H rows with x < 0.03 / 0.1 / 0.3 / 1: ' + ' / '.join(f'{v:.3f}' for v in x),
          'Negative H rows cured row by row: ' + ', '.join(f'{v} {tot(f"negH_cured_{v}")}' for v in VARIANTS[1:])
          + f' of {tot("negH_rows")}',
          '|MC|-weighted mean factor on negative-H maps: ' +
          ', '.join(f'{v} {tot(f"negH_meanfac_{v}") / tot("negH_mc_abs"):.3f}' for v in VARIANTS[1:])]
    return '\n'.join(L) + '\n'


def written(jobs, work):
    """Accepted events reweighted by new/|raw| (accepted law frozen; not a regenerated sample)."""
    d = [np.load(work / f'{tag(j)}.npz') for j in jobs]
    raw = np.concatenate([x['ev_raw'] for x in d])
    new = np.concatenate([x['ev_new'] for x in d], 1) / np.abs(raw)
    rows, base = [], None
    for v, var in enumerate(VARIANTS):
        n, ab = np.maximum(-new[v], 0.), np.abs(new[v])
        f = n.sum() / ab.sum()
        u = (n - f * ab) / ab.sum()             # per-event influence of the ratio
        base = base if base is not None else (f, u)
        e, de = np.sqrt(u @ u), np.sqrt((u - base[1]) @ (u - base[1]))
        rows.append(dict(mixture='written', channel='all', variant=var, quantity='f_neg', value=f, error=e,
                         stat_error=e, shift=f - base[0], shift_error=de,
                         unit='fraction of reweighted sum |w| of the accepted events'))
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for k in ('export', 'recorded', 'trace', 'work', 'out'):
        ap.add_argument('--' + k, type=Path, required=True)
    ap.add_argument('--ideal', type=Path, help='analyse_proposals.py CSV of the same export')
    ap.add_argument('--run', default='symminspect', help='run tag of the --ideal row')
    ap.add_argument('--jobs', type=int, default=2)
    ap.add_argument('--reuse', action='store_true', help='reuse work/*.npz')
    a = ap.parse_args()
    for k in ('export', 'recorded', 'trace', 'work', 'out'):
        setattr(a, k, getattr(a, k).resolve())
    a.work.mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    ck = Checks()
    d0 = tree_digest(a.export)
    jobs = [l.split()[0] for l in (a.recorded / 'channels.txt').read_text().splitlines()]
    check_replay(a, jobs, ck)
    if a.reuse:
        infos = {j: json.loads(str(np.load(a.work / f'{tag(j)}.npz')['info'])) for j in jobs}
    else:
        with ProcessPoolExecutor(max_workers=max(1, a.jobs)) as ex:
            infos = dict(ex.map(job_rows, [(a.recorded, a.work, j) for j in jobs]))
    mx = lambda k: max(i[k] for i in infos.values())
    tot = lambda k: sum(i[k] for i in infos.values())
    ck(mx('row_closure_max') < 1e-12 and mx('native_rebuild_max') < 1e-12, 'row closure rest + sum c = raw',
       f'{tot("rows")} rows, {tot("entries")} MC entries, {mx("row_closure_max"):.1e}; '
       f'f = 1 rebuild {mx("native_rebuild_max"):.1e}')
    ck(mx('f1_closure_max') < 1e-9, 'trial closure sum |rows| = MINT f(1)',
       f'{tot("trials")} trials, max rel {mx("f1_closure_max"):.1e}')
    sc = np.sum([i['status_counts'] for i in infos.values()], 0)
    mc = np.sum([i['mc_abs_status'] for i in infos.values()], 0)
    ck(True, 'map classes', f'{tot("calls")} calls: ' + ', '.join(
        f'{n} {x} (|MC| share {y / mc.sum():.4f})' for n, x, y in zip(js.STATUS, sc, mc)), fatal=False)
    ck(mx('cons_max') < 1e-8 and mx('beam_max') < 1e-8 and mx('gluon_mass_max') < 1e-6 and mx('jet_mass_max') < 1e-6,
       'Born CM kinematics', f'momentum conservation {mx("cons_max"):.1e}, beams {mx("beam_max"):.1e}, '
       f'massless gluon {mx("gluon_mass_max"):.1e} and jet {mx("jet_mass_max"):.1e}')
    ck(tot('fsr_j_not_jet') == 0, 'every evaluated FSR map has j_fks = Born jet',
       f'{tot("fsr_j_not_jet")} exceptions; worst job median |y_FKS - cos| at xi in [0.01, 0.1): '
       f'{mx("dy_median_xi_0.01_0.1"):.3f}; maps with xi < 0.01: {tot("n_xi_below_0.01")}', fatal=False)
    check_trace(a, jobs, ck)
    strata, stats = build_strata(a, jobs, ck)
    sig = Mix(strata, 'A', [(s, x) for _, s, x in stats['unsampled']]).z @ vec(0, *ABS)
    ck(abs(sig / stats['sum_A'] - 1) < 1e-9, 'A mixture: native sigma_abs = sum of frozen A', f'{sig:.4f} pb')
    ck(not stats['unsampled'] and not stats['singletons'], 'every stratum sampled with more than one block',
       f'{stats["singletons"]} single-block strata ({stats["small_strata_hit_share"]:.4f} of hits in strata with '
       f'< 5 blocks); unsampled A > 0 streams {len(stats["unsampled"])} ({100 * stats["unsampled_A_share"]:.3f}% '
       'of sum A): guarded at 100%, errors are approximate', fatal=False)
    rows = all_rates(strata, stats, jobs)
    rows += written(jobs, a.work)
    if a.ideal:
        check_ideal(a, [r for r in rows if r['mixture'] == 'hits' and r['channel'] == 'all'], stats, ck)
    get = {(r['mixture'], r['channel'], r['variant'], r['quantity']): r for r in rows}
    for v in VARIANTS:
        b = get['hits', 'all', v, 'dH_plus_dS']
        ck(abs(b['value']) < 4 * b['error'] + 1e-12, f'signed H/S balance {v}',
           f'dH {100 * get["hits", "all", v, "dH"]["value"]:+.3f}%, dS {100 * get["hits", "all", v, "dS"]["value"]:+.3f}%,'
           f' sum {100 * b["value"]:+.4f} ± {100 * b["error"]:.4f}%', fatal=False)
    sv = [get['hits', 'all', v, 'neg_S_virtual']['value'] for v in VARIANTS]
    ck(len(set(sv)) == 1, 'virtual stream untouched', f'neg S (virtual) {100 * sv[0]:.3f}% in every variant')
    fa, fh = get['A', 'all', 'native', 'f_neg'], get['hits', 'all', 'native', 'f_neg']
    ck(True, 'mixtures A vs hits (same proposals, different stratum weights)',
       f'native f_neg {pct(fa["value"], fa["error"], 3)} vs {pct(fh["value"], fh["error"], 3)}%; '
       f'gate_c0.05 shift {100 * get["A", "all", "gate_c0.05", "f_neg"]["shift"]:.3f} vs '
       f'{100 * get["hits", "all", "gate_c0.05", "f_neg"]["shift"]:.3f} pp', fatal=False)
    ck(tree_digest(a.export) == d0, 'export unchanged during analysis', d0[:16])
    keys = ('mixture', 'channel', 'variant', 'quantity', 'value', 'error', 'stat_error', 'shift',
            'shift_error', 'unit')
    with (a.out / 'rates.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(keys)
        for r in rows:
            w.writerow([f'{r[k]:.8g}' if isinstance(r[k], float) else r[k] for k in keys])
    text = report(rows, stats, infos)
    (a.out / 'results.md').write_text(text)
    (a.out / 'details.json').write_text(json.dumps(dict(stats=stats, infos=infos), indent=1, default=float))
    (a.out / 'checks.txt').write_text('\n'.join(ck.lines) + f'\n{ck.nfail} fatal failures\n')
    print(text)
    sys.exit(1 if ck.nfail else 0)


if __name__ == '__main__':
    main()

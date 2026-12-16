#!/usr/bin/env python3
"""Soft-angular response of the native MC counterterm on recorded MINT trials.

DIAGNOSTIC ONLY. Every type-12 (S) and type-13 (H) line created by one native
MC map b is linear in that map's kernel M_b, so the integrand with
M_b -> rho_b M_b (the same rho_b on the S and H lines of the map) is
    new_row = rest + sum_b rho_b c_b
exactly, at every recorded step-2 trial, including rejections. The clipped
ratio alone leaves an unmatched first-order change. The gated variants use an
extra coupling factor and an infrared profile. This replay only tests the
weight response. See README.md for the separate generation and shower tests.

Inputs (read only):
  --export    the scalar export the trials were recorded from (fingerprinted)
  --recorded  replay_observer.py output directory containing
              channels.txt, fingerprint.txt, replay/SubProcesses/<job>/so_*.dat
  --trace     guard trace of the same export (written-event weights)
Outputs: --work (probe copy, npz tables; scratch) and --out (summary.csv,
checks.txt, results.md, manifest.txt; portable).

  python -I run_soft_response.py --export E --recorded R --trace T \
      --work W --out O [--jobs 4] [--nice 16]
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import soft_batch as sb                  # noqa: E402
from soft_batch import rsc               # noqa: E402
from analyse_histories import records    # noqa: E402

CCOLS = ('trial', 'call', 'nfks', 'ifks', 'jfks', 'pdg', 'n12', 'n13', 'flag',
         'sqrts', 'costt', 'cosg', 'phig', 'omega', 'kt', 'xi', 'y')
TCOLS = ('trial', 'vn', 'acc', 'ok', 'ncall', 'nrows', 'ntagbad', 'bound', 'f1', 'rabs', 'maxid')
PCOLS = ('cosg_p', 'phig_p', 'omega_p', 'kt_p', 'R', 'Eexact', 'ELC', 'ELCF',
         'M1', 'M2', 'M3', 'M4', 'xi1', 'xi2', 'xi3', 'xi4')
SMOOTH_C = (0.025, 0.05, 0.1)
GATES = {**{f'gate_c{c:g}': (c, 1.) for c in (.025, .05, .1, .2)},
         **{f'weak_{j}': (.05, 2.**-j) for j in range(1, 8)}}
VARIANTS = ('native', 'veto', 'lcf', *(f'smooth_c{c:g}' for c in SMOOTH_C),
            'smooth_c0.05_kt', *GATES)
QUANT = ('S_abs', 'S_sig', 'S_neg', 'H_abs', 'H_sig', 'H_neg', 'dS', 'dH',
         'S_pn', 'S_np', 'H_pn', 'H_np')
# status of a call: 0 rho evaluated, 1 quark emission (rho=1), 2 sum M=0, 3 below threshold
STATUS = ('evaluated', 'quark_emission', 'sum_M_zero', 'threshold_skip')
XI_GUARD = 2e-6 * (1 - 1e-9)       # soft_current: smallest probe xi above MG7's 1e-6 cut
CHAN = {'P0_gg_ttx': ('P0_gg_ttx', 1.), 'P0_uux_ttx': ('P0_uux_ttx', 1.), 'P0_uxu_ttx': ('P0_uux_ttx', -1.)}


class Checks:
    def __init__(self):
        self.lines, self.nfail = [], 0

    def __call__(self, ok, name, detail, fatal=True):
        tag = 'PASS' if ok else ('FAIL' if fatal else 'NOTE')
        self.nfail += (not ok) and fatal
        self.lines.append(f'{tag:4s} {name}: {detail}')
        print(self.lines[-1], flush=True)


def load_text(path, ncol):
    a = np.fromstring(path.read_text(), sep=' ')
    if a.size % ncol:
        raise ValueError(f'{path}: ragged table')
    return a.reshape(-1, ncol)


def sha256(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda: f.read(1 << 24), b''):
            h.update(b)
    return h.hexdigest()


def jobs_of(rec):
    return [l.split()[0] for l in (rec / 'channels.txt').read_text().splitlines()]


def tag(job):
    return job.replace('/', '__')


# ------------------------------------------------------------------ verify
def verify(a, ck, manifest):
    rec, sub = a.recorded, a.recorded / 'replay' / 'SubProcesses'
    orig = a.export / 'SubProcesses'
    jobs = jobs_of(rec)
    hashes = []
    for job in jobs:
        new = list(records(sub / job / 'events.lhe'))
        old = list(records(orig / job / 'events.lhe'))
        if new != old:
            ck(False, 'recorded replay events', f'{job} differs from the export')
        hashes += new
        for f in ('so_calls.dat', 'so_rows.dat', 'so_trials.dat', 'so_events.dat', 'events.lhe'):
            manifest.append(f'{sha256(sub / job / f)}  recorded/{job}/{f}')
        for f in ('mint_grids', 'events.lhe'):
            manifest.append(f'{sha256(orig / job / f)}  export/{job}/{f}')
    fp = hashlib.sha256(b''.join(hashes)).hexdigest()
    ref = (rec / 'fingerprint.txt').read_text().split()[0]
    ck(fp == ref, 'recorded replay = current export', f'{len(hashes)} LHE records, fingerprint {fp[:16]}')
    return jobs


def verify_inputs(a, ck, manifest):
    if a.manifest:
        want = dict(l.split()[::-1] for l in Path(a.manifest).read_text().splitlines() if l.strip())
        got = dict(l.split()[::-1] for l in manifest)
        bad = [k for k in set(got) | set(want) if want.get(k) != got.get(k)]
        ck(not bad, 'input checksums = reference manifest', f'{len(want)} files, {len(bad)} differ')


# ------------------------------------------------------------------ probe
def probe_all(a, jobs, pdirs):
    sub = a.recorded / 'replay' / 'SubProcesses'
    tasks, meta, tables = [], [], {}
    for job in jobs:
        c = load_text(sub / job / 'so_calls.dat', len(CCOLS))
        tables[job] = c
        pdir, sgn = CHAN[job.split('/')[0]]
        g = np.flatnonzero(c[:, CCOLS.index('pdg')] == 21)
        cc = {k: c[:, i] for i, k in enumerate(CCOLS)}
        recs = np.column_stack([cc['sqrts'], sgn * cc['costt'], sgn * cc['cosg'], cc['phig']])[g]
        for s in range(0, len(g), a.chunk):
            tasks.append((pdirs[pdir], recs[s:s + a.chunk]))
            meta.append((job, g[s:s + a.chunk]))
    res = {job: np.full((len(t), len(PCOLS)), np.nan) for job, t in tables.items()}
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for (job, idx), r in zip(meta, ex.map(lambda t: sb.run_probe(t[0], t[1], nice=a.nice), tasks)):
            res[job][idx] = r
    for job in jobs:
        np.savez_compressed(a.work / 'data' / f'{tag(job)}.probe.npz', calls=tables[job], probe=res[job])
        print('probed', job, len(tables[job]), flush=True)


def call_table(a, job):
    with np.load(a.work / 'data' / f'{tag(job)}.probe.npz') as data:
        calls, probe = data['calls'], data['probe']
    c = dict(zip(CCOLS, calls.T, strict=True))
    p = dict(zip(PCOLS, probe.T, strict=True))
    g = c['pdg'] == 21
    M = np.column_stack([p[f'M{i}'] for i in range(1, 5)])
    msum = M.sum(1)
    st = np.zeros(len(g), int)
    st[~g] = 1
    st[g & np.isnan(p['R'])] = 3
    st[g & ~np.isnan(p['R']) & ~(msum > 0)] = 2
    c.update(p, status=st, msum=msum)
    return c


def gated_factor(lcf, status, kt, mass, incoming, cutoff, lam):
    """Diagnostic for a bounded extra-order correction on stable top pairs."""
    colour = {'P0_gg_ttx': 6., 'P0_uux_ttx': 8/3, 'P0_uxu_ttx': 8/3}[incoming]
    if not (np.isfinite(cutoff) and np.isfinite(lam) and cutoff > 0 and lam >= 0):
        raise ValueError('invalid cutoff or coupling multiplier')
    use = (status == 0) & (kt > 0) & (kt < mass)
    x = np.where(use, kt/np.where(use, mass, 1.), 1.)
    scale = np.where(use, mass, 91.1876)
    # This factor alone uses one-loop nf=5 running with alpha_s(mZ)=0.118.
    alpha = .118/(1 + 2*.118*23/(12*np.pi)*np.log(scale/91.1876))
    radiator = alpha*colour/np.pi*np.log(x)**2
    f = 1 - (1-np.clip(lcf, 0., 1.))*x**2/(x**2+cutoff**2)*(-np.expm1(-lam*radiator))
    if not (np.all(np.isfinite(f)) and np.all((0 <= f) & (f <= 1.))
            and np.all(f[~use] == 1.)):
        raise ValueError('invalid angular suppression')
    return f


def rho_table(c, job):
    ok = c['status'] == 0
    with np.errstate(divide='ignore', invalid='ignore'):
        lcf = np.where(ok, c['ELCF'] / c['msum'], 1.)
    veto = np.clip(lcf, 0., 1.)
    w2, kt2, q2 = c['omega'] ** 2, c['kt'] ** 2, c['sqrts'] ** 2
    R = {'native': np.ones_like(lcf), 'veto': veto, 'lcf': lcf}
    for cc in SMOOTH_C:
        R[f'smooth_c{cc:g}'] = 1 + (lcf - 1) * w2 / (w2 + cc ** 2 * q2)
    R['smooth_c0.05_kt'] = 1 + (lcf - 1) * kt2 / (kt2 + 0.05 ** 2 * q2)
    for name, (cutoff, lam) in GATES.items():
        R[name] = gated_factor(lcf, c['status'], c['kt'], c['sqrts'], job.split('/')[0], cutoff, lam)
    for k, v in R.items():
        if not np.isfinite(v).all():
            raise ValueError(f'non-finite rho in {k}')
    return np.array([R[k] for k in VARIANTS])


# ------------------------------------------------------------------ scaling
def scaling(a, jobs, pdirs, ck, out):
    """Re-probe a stratified subset at omega_ref x {1, 2, 10}: soft scaling and guard."""
    rng = np.random.default_rng(20261216)
    sel = []
    for job in jobs[:3]:                         # one job per channel
        c = call_table(a, job)
        for lo, hi in ((0, 500), (500, 1000), (1000, 2000), (2000, 1e9)):
            idx = np.flatnonzero((c['status'] == 0) & (c['sqrts'] >= lo) & (c['sqrts'] < hi))
            idx = rng.choice(idx, min(len(idx), a.nscale), replace=False)
            sel.append((job, idx, c))
    rows = []
    for fac in (1., 2., 10.):
        tasks = []
        for job, idx, c in sel:
            pdir, sgn = CHAN[job.split('/')[0]]
            recs = np.column_stack([c['sqrts'], sgn * c['costt'], sgn * c['cosg'], c['phig']])[idx]
            tasks.append((pdirs[pdir], recs))
        with ThreadPoolExecutor(max_workers=a.jobs) as ex:
            rows.append(list(ex.map(lambda t: sb.run_probe(t[0], t[1], omega_ref=fac * sb.OMEGA_REF,
                                                           nice=a.nice), tasks)))
    lines = ['sqrts_bin,n,omega_ref_GeV,max_abs_drho_lcf,max_rel_dw2M,max_RE_dev,min_xi_over_2e-6,zero_kernels']
    worst = defaultdict(float)
    for i, (job, idx, c) in enumerate(sel):
        base = rows[0][i]
        r0 = base[:, 7] / base[:, 8:12].sum(1)
        same = np.abs(base[:, 7] - c['ELCF'][idx]) <= 0
        worst['repro'] = max(worst['repro'], float((~same).sum()))
        for fac, rf in zip((1., 2., 10.), rows):
            r = rf[i]
            rr = r[:, 7] / r[:, 8:12].sum(1)
            w2m = (r[:, 2:3] ** 2 * r[:, 8:12]) / (base[:, 2:3] ** 2 * base[:, 8:12])
            dev = np.nanmax(np.abs(w2m - 1)) if fac > 1 else 0.
            re = np.nanmax(np.abs(r[:, 4] / r[:, 5] - 1))
            xi = np.nanmin(r[:, 12:16] / (2e-6 * fac))
            nz = int((r[:, 8:12] == 0).sum())
            d = float(np.max(np.abs(rr - r0)))
            s = c['sqrts'][idx]
            lines.append(f'{job}:{s.min():.0f}-{s.max():.0f},{len(idx)},{fac * sb.OMEGA_REF:g},'
                         f'{d:.3e},{dev:.3e},{re:.3e},{xi:.9f},{nz}')
            if fac == 2.:
                worst['drho2'] = max(worst['drho2'], d)
                worst['w2m2'] = max(worst['w2m2'], dev)
            if fac == 1.:
                worst['re1'] = max(worst['re1'], re)
            worst['xi'] = min(worst.get('xi', 9.), xi)
            worst['zero'] += nz
    (out / 'scaling.csv').write_text('\n'.join(lines) + '\n')
    n = sum(len(x[1]) for x in sel)
    ck(worst['repro'] == 0, 'scaling subset reproduces the full probe', f'{n} calls bit-identical at omega_ref')
    ck(worst['drho2'] < 1e-3, 'rho_lcf omega-independent (x2)', f'max |drho| {worst["drho2"]:.2e} < 1e-3')
    ck(worst['w2m2'] < rsc.TOL_MSCALE, 'kernel soft scaling omega^2 M_b (x2)',
       f'max dev {worst["w2m2"]:.2e} < {rsc.TOL_MSCALE:g} (soft_current TOL_MSCALE)')
    ck(worst['re1'] < rsc.TOL_SOFT, 'strict soft R/E_exact at omega_ref',
       f'max |R/E-1| {worst["re1"]:.2e} < {rsc.TOL_SOFT:g} (soft_current TOL_SOFT)')
    ck(worst['xi'] >= 1 - 1e-9 and worst['zero'] == 0, 'scaling probes above MG7 nonsoft cut',
       f'min xi/(2e-6 fac) {worst["xi"]:.12f}, zero kernels {worst["zero"]}')


# ------------------------------------------------------------------ rows
def parse_rows(path):
    tok = np.fromstring(path.read_text(), sep=' ')
    n, i, starts = len(tok), 0, []
    while i < n:
        starts.append(i)
        i += 7 + 2 * int(tok[i + 4])
    if i != n:
        raise ValueError(f'{path}: ragged rows file')
    s = np.array(starts)
    hdr = tok[s[:, None] + np.arange(7)]
    ncs = hdr[:, 4].astype(int)
    re = np.repeat(np.arange(len(s)), ncs)
    off = np.repeat(s + 7, ncs) + 2 * (np.arange(ncs.sum()) - np.repeat(np.cumsum(ncs) - ncs, ncs))
    return hdr, re, tok[off].astype(int), tok[off + 1]


def rows_job(args):
    a, job = args
    sub = a.recorded / 'replay' / 'SubProcesses' / job
    c = call_table(a, job)
    rho = rho_table(c, job)
    ctr, ccl = c['trial'].astype(int), c['call'].astype(int)
    tr = load_text(sub / 'so_trials.dat', len(TCOLS))
    T = {k: tr[:, i] for i, k in enumerate(TCOLS)}
    nt = len(tr)
    info = {}
    if not np.array_equal(T['trial'], np.arange(1, nt + 1)) or (T['ok'] != 1).any() or (T['ntagbad'] != 0).any():
        raise ValueError(f'{job}: trial table closure flags')
    if np.any(np.diff(ctr) < 0):
        raise ValueError('calls not ordered')
    first = np.full(nt + 2, -1)
    u, i0 = np.unique(ctr, return_index=True)
    first[u] = i0
    if not np.array_equal(ccl, np.arange(len(ccl)) - first[ctr] + 1) or \
            not np.array_equal(np.bincount(ctr, minlength=nt + 1)[1:], T['ncall'].astype(int)):
        raise ValueError(f'{job}: call numbering')
    hdr, re, code, amt = parse_rows(sub / 'so_rows.dat')
    rtr, rgrp, rrow, rkind, raw, rest = (hdr[:, 0].astype(int), hdr[:, 1].astype(int), hdr[:, 2].astype(int),
                                         hdr[:, 3].astype(int), hdr[:, 5], hdr[:, 6])
    if not np.array_equal(np.bincount(rtr, minlength=nt + 1)[1:], T['nrows'].astype(int)):
        raise ValueError('row count mismatch')
    cid, ctyp = code // 100, code % 100
    et = rtr[re]
    cidx = first[et] + cid - 1
    if (cidx < 0).any() or (ctr[cidx] != et).any() or (ccl[cidx] != cid).any():
        raise ValueError('bad call reference')
    if np.any((ctyp == 12) & (rkind[re] != 1)) or np.any((ctyp == 13) & (rkind[re] != 2)) or \
            np.any((ctyp != 12) & (ctyp != 13)):
        raise ValueError('MC line type / event kind mismatch')
    nr = len(raw)
    w12 = np.bincount(re, weights=np.where(ctyp == 12, amt, 0.), minlength=nr)
    w13 = np.bincount(re, weights=np.where(ctyp == 13, amt, 0.), minlength=nr)
    scale = np.abs(raw) + np.abs(rest) + np.bincount(re, weights=np.abs(amt), minlength=nr)
    rel = np.abs(rest + w12 + w13 - raw) / np.maximum(scale, 1e-300)
    info['row_closure_max'] = float(rel.max())
    info['rows'], info['entries'], info['trials'] = nr, len(amt), nt
    S = rkind == 1
    acc = np.zeros((len(VARIANTS), len(QUANT), nt))
    newv = np.empty((len(VARIANTS), nr))
    for v in range(len(VARIANTS)):
        new = rest + np.bincount(re, weights=amt * rho[v, cidx], minlength=nr)
        if VARIANTS[v] == 'native':
            info['native_rebuild_max'] = float((np.abs(new - raw) / np.maximum(scale, 1e-300)).max())
            new = raw.copy()
        newv[v] = new
        d = new - raw
        q = (np.where(S, np.abs(new), 0.), np.where(S, new, 0.), np.where(S & (new < 0), -new, 0.),
             np.where(~S, np.abs(new), 0.), np.where(~S, new, 0.), np.where(~S & (new < 0), -new, 0.),
             np.where(S, d, 0.), np.where(~S, d, 0.),
             np.where(S & (raw > 0) & (new < 0), -new, 0.), np.where(S & (raw < 0) & (new > 0), new, 0.),
             np.where(~S & (raw > 0) & (new < 0), -new, 0.), np.where(~S & (raw < 0) & (new > 0), new, 0.))
        for k in range(len(QUANT)):
            acc[v, k] = np.bincount(rtr, weights=q[k], minlength=nt + 1)[1:]
    info['f1_closure_max'] = float(np.abs(acc[0, 0] + acc[0, 3] - T['f1']).max() / max(T['f1'].max(), 1e-300))
    # per-trial |MC| by call class: status 0..3
    st = c['status'][cidx]
    mc_cls = [np.bincount(et, weights=np.where(st == s, np.abs(amt), 0.), minlength=nt + 1)[1:] for s in range(4)]
    # written rows
    ev = load_text(sub / 'so_events.dat', 4).astype(int)
    key = {(x, y, z): i for i, (x, y, z) in enumerate(zip(rtr, rgrp, rrow))}
    sel = np.array([key[(x, y, z)] for x, y, z, _ in ev])
    if not np.array_equal(rkind[sel], ev[:, 3]) or not np.array_equal(np.flatnonzero(T['acc'] == 1) + 1, ev[:, 0]):
        raise ValueError('written rows / accepted trials')
    # outliers weighted by the |c| of each map (call-level domain checks: call_diag)
    g = c['status'] == 0
    lcf = rho[VARIANTS.index('lcf')]
    w = np.bincount(cidx, weights=np.abs(amt), minlength=len(lcf))
    info['rho_lcf_min'], info['rho_lcf_max'] = float(lcf[g].min()), float(lcf[g].max())
    info['rho_gt2_weight'] = float(w[g & (lcf > 2)].sum() / w.sum())
    info['rho_lt0'] = int((lcf[g] < 0).sum())
    top = np.argsort(-np.abs(lcf - 1) * w)[:5]
    info['top_calls'] = [dict(trial=int(ctr[i]), call=int(ccl[i]), jfks=int(c['jfks'][i]),
                              sqrts=float(c['sqrts'][i]), omega=float(c['omega'][i]), rho=float(lcf[i]),
                              absc=float(w[i])) for i in top]
    out = dict(T, variants=np.array(VARIANTS), acc_q=acc, mc_cls=np.array(mc_cls), ev_trial=ev[:, 0], ev_kind=ev[:, 3], ev_raw=raw[sel],
               ev_w12=w12[sel], ev_w13=w13[sel], ev_new=newv[:, sel], info=json.dumps(info))
    np.savez_compressed(a.work / 'data' / f'{tag(job)}.trials.npz', **out)
    return job, info



def call_diag(a, job):
    """Call-level probe domain checks (probe tables only)."""
    c = call_table(a, job)
    rho = rho_table(c, job)
    lcf = rho[VARIANTS.index('lcf')]
    gl = c['pdg'] == 21
    st = c['status']
    ok = st == 0
    xi = np.column_stack([c[f'xi{i}'] for i in range(1, 5)])[ok]
    M = np.column_stack([c[f'M{i}'] for i in range(1, 5)])[ok]
    re = np.abs(c['R'] / c['Eexact'] - 1)
    beta = np.sqrt(np.maximum(0., 1 - (2 * 173.0) ** 2 / c['sqrts'] ** 2))   # Born top velocity, m_t = 173 GeV
    dom = ok & (np.abs(c['cosg']) <= np.tanh(3.)) & (beta >= 0.1)            # soft_current scan domain
    i = dict(calls=int(len(st)), gluon_calls=int(gl.sum()), status_counts=np.bincount(st, minlength=4).tolist(),
             skip_sqrts_max=float(c['sqrts'][st == 3].max()) if (st == 3).any() else 0.,
             high_mass_calls=int((gl & (c['sqrts'] >= 2000.)).sum()),
             xi_min=float(xi.min()), xi_fail=int((xi < XI_GUARD).sum()), map_fail=int((xi < 0).sum()),
             xi_min_over_guard=float((xi / (2 * c['omega_p'][ok, None] / c['sqrts'][ok, None])).min()),
             zero_kernel=int((M == 0).sum()), RE_dev_max=float(re[ok].max()),
             RE_dev_q999=float(np.quantile(re[ok], 0.999)), RE_n_over=int((re[ok] > rsc.TOL_SOFT).sum()),
             RE_dom_max=float(re[dom].max()), RE_dom_n=int(dom.sum()),
             RE_over_beamcoll=int((ok & (re > rsc.TOL_SOFT) & (np.abs(c['cosg']) > np.tanh(3.))).sum()),
             RE_over_threshold=int((ok & (re > rsc.TOL_SOFT) & (beta < 0.1)
                                    & (np.abs(c['cosg']) <= np.tanh(3.))).sum()),
             rho_lcf_min=float(lcf[ok].min()), rho_lcf_max=float(lcf[ok].max()), rho_lt0=int((lcf[ok] < 0).sum()),
             sqrts_max=float(c['sqrts'].max()))
    return job, i


# ------------------------------------------------------------------ rates
class Est:
    """Stratified ratio estimates: per (job, stream) I = A * sum q/b / sum f/b,
    A frozen step-1 absolute integral, delta-method covariance over trials,
    same trials for every variant (paired)."""

    def __init__(self, nv, nq):
        self.shape = (2, nv, nq)
        self.z = np.zeros(int(np.prod(self.shape)))
        self.cov = np.zeros((self.z.size, self.z.size))

    def add(self, s, Y, X, A, w):
        n = len(X)
        if n < 2:
            raise ValueError('stratum with <2 trials')
        sl = slice(s * Y.shape[1], (s + 1) * Y.shape[1])
        R = Y.sum(0) / X.sum()
        self.z[sl] += w * A * R
        U = w * A * (Y - X[:, None] * R) / X.mean()
        self.cov[sl, sl] += U.T @ U / (n * (n - 1))

    def lin(self, v):
        return float(v @ self.z), float(np.sqrt(max(0., v @ self.cov @ v)))

    def ratio(self, num, den):
        r = (num @ self.z) / (den @ self.z)
        g = (num - r * den) / (den @ self.z)
        return float(r), float(np.sqrt(max(0., g @ self.cov @ g))), g


def rates(a, jobs, ck, infos):
    sub = a.recorded / 'replay' / 'SubProcesses'
    unw = {str(Path(l.split()[0]).parent): (int(l.split()[1]), float(l.split()[2]))
           for l in (a.export / 'SubProcesses' / 'nevents_unweighted').read_text().splitlines()}
    D = {}
    base = defaultdict(int)
    for job in jobs:
        d = dict(np.load(a.work / 'data' / f'{tag(job)}.trials.npz'))
        if tuple(d['variants']) != VARIANTS:
            raise ValueError('incompatible cached trial table')
        g = [l.split() for l in (a.export / 'SubProcesses' / job / 'mint_grids').read_text().splitlines()
             if l.split()[:1] == ['SUM']]
        d['A'] = {2: float(g[0][1]), 1: float(g[0][5])}
        d['n'] = unw[job][0]
        d['base'] = job.rsplit('_', 1)[0] if job.count('_') > 2 else job
        base[d['base']] += d['n']
        D[job] = d
    for d in D.values():
        d['w'] = d['n'] / base[d['base']]
    nv, nq = len(VARIANTS), len(QUANT)
    E, Ech = Est(nv, nq), defaultdict(lambda: Est(nv, nq))
    mint = []
    bstat = np.zeros((nv, 2))
    mcw = np.zeros(len(STATUS))
    for job, d in D.items():
        b = d['bound']
        nacc = {}
        for s in (1, 2):
            m = d['vn'] == s
            X = d['f1'][m] / b[m]
            Y = (d['acc_q'][:, :, m] / b[m]).reshape(nv * nq, -1).T
            E.add(s - 1, Y, X, d['A'][s], d['w'])
            Ech[job.split('/')[0]].add(s - 1, Y, X, d['A'][s], d['w'])
            p = np.minimum(1., X)
            nacc[s] = int(d['acc'][m].sum())
            mint.append((job, s, int(m.sum()), nacc[s], float(p.sum()), float(np.sqrt((p * (1 - p)).sum()))))
            fv = d['acc_q'][:, 0, m] + d['acc_q'][:, 3, m]
            bstat[:, 0] += (fv > b[m]).sum(1)
            bstat[:, 1] += (np.maximum(fv - b[m], 0) / b[m]).sum(1) * d['A'][s] * d['w'] / X.sum()
            mcw += (d['mc_cls'][:, m] / b[m]).sum(1) * d['A'][s] * d['w'] / X.sum()
        # stream choice: accepted virtual share vs A_1/(A_1+A_2)
        pv = d['A'][1] / (d['A'][1] + d['A'][2])
        ntot = nacc[1] + nacc[2]
        mint.append((job, 'stream', ntot, nacc[1], ntot * pv, float(np.sqrt(ntot * pv * (1 - pv)))))

    def I(v, q, s=None):
        x = np.zeros(E.z.size)
        for ss in ((0, 1) if s is None else (s,)):
            x[np.ravel_multi_index((ss, VARIANTS.index(v), QUANT.index(q)), E.shape)] = 1
        return x
    ab = lambda v, s=None: I(v, 'S_abs', s) + I(v, 'H_abs', s)
    ng = lambda v, s=None: I(v, 'S_neg', s) + I(v, 'H_neg', s)
    sg = lambda v, s=None: I(v, 'S_sig', s) + I(v, 'H_sig', s)
    A0 = ab('native')
    sabs0 = E.lin(A0)[0]
    tot_unw = sum(x[1] for x in unw.values())
    # ---- MINT closure
    pulls = [(n_acc - e) / sd for _, _, _, n_acc, e, sd in mint if sd > 0]
    chi2 = float(np.sum(np.square(pulls)))
    worst = max(np.abs(pulls))
    ck(abs(sabs0 / tot_unw - 1) < 1e-6, 'MINT closure: sigma_abs = sum of frozen A',
       f'{sabs0:.4f} pb vs nevents_unweighted {tot_unw:.4f} pb')
    ck(sum(d['n'] for d in D.values()) == sum(int(d['acc'].sum()) for d in D.values()),
       'MINT closure: accepted trials = written events', f'{sum(d["n"] for d in D.values())}')
    ck(worst < 4.5, 'MINT closure: accepted counts vs sum min(1,f/b) and stream shares',
       f'{len(pulls)} strata/streams, chi2 {chi2:.1f}, max |pull| {worst:.2f}', fatal=False)
    # ---- written events vs guard trace
    tr = np.load(a.trace)
    tix = {bytes(x): i for i, x in enumerate(tr['digest'])}
    dev = defaultdict(float)
    for job, d in D.items():
        idx = np.array([tix[h] for h in records(sub / job / 'events.lhe')])
        for k, f in (('raw', 'ev_raw'), ('w12', 'ev_w12'), ('w13', 'ev_w13')):
            dev[k] = max(dev[k], float(np.max(np.abs(d[f] - tr[k][idx]) / np.abs(tr['raw'][idx]))))
    ck(max(dev.values()) < 1e-10, 'written rows = guard trace (raw, w12, w13)',
       ', '.join(f'{k} {v:.1e}' for k, v in dev.items()))
    # ---- table
    f0 = E.ratio(ng('native'), A0)
    res, rows = {}, []
    for v in VARIANTS:
        r = {k: E.ratio(x, A0)[:2] for k, x in (
            ('sigma_abs_ratio', ab(v)), ('dH', I(v, 'dH')), ('dS', I(v, 'dS')),
            ('balance_dH_plus_dS', I(v, 'dH') + I(v, 'dS')), ('S_neg', I(v, 'S_neg')), ('H_neg', I(v, 'H_neg')),
            ('S_neg_ordinary', I(v, 'S_neg', 1)), ('S_neg_virtual', I(v, 'S_neg', 0)),
            ('S_abs_virtual', I(v, 'S_abs', 0)), ('H_pos_to_neg', I(v, 'H_pn')), ('H_neg_to_pos', I(v, 'H_np')),
            ('S_pos_to_neg', I(v, 'S_pn')))}
        r['signed_shift'] = E.ratio(sg(v) - sg('native'), sg('native'))[:2]
        fv = E.ratio(ng(v), ab(v))
        r['f_neg'] = fv[:2]
        r['f_neg_minus_native'] = (fv[0] - f0[0], float(np.sqrt(max(0., (fv[2] - f0[2]) @ E.cov @ (fv[2] - f0[2])))))
        r['f_neg_ordinary'] = E.ratio(ng(v, 1), ab(v, 1))[:2]
        r['f_neg_virtual_stream'] = E.ratio(ng(v, 0), ab(v, 0))[:2]
        for ch, Ec in Ech.items():
            r[f'f_neg_{ch}'] = Ec.ratio(ng(v), ab(v))[:2]
        r['cost_1_over_1m2f_sq'] = (1 / (1 - 2 * fv[0]) ** 2, 4*fv[1]/(1 - 2*fv[0])**3)
        i = VARIANTS.index(v)
        r['trials_over_bound'] = (bstat[i, 0], 0.)
        r['excess_over_bound'] = (bstat[i, 1] / sabs0, 0.)
        res[v] = r
    cols = list(res['native'])
    with (a.out / 'summary.csv').open('w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(['variant'] + [x for k in cols for x in (k, k + '_err')])
        for v in VARIANTS:

            w.writerow([v] + [f'{x:.6g}' for k in cols for x in res[v][k]])
    # ---- checks on the result
    for v in VARIANTS:

        b = res[v]['balance_dH_plus_dS']
        ck(abs(b[0]) < 4 * b[1] + 1e-12, f'signed H/S balance {v}',
           f'dH {100 * res[v]["dH"][0]:+.3f}%, dS {100 * res[v]["dS"][0]:+.3f}%, '
           f'dH+dS {100 * b[0]:+.4f} +- {100 * b[1]:.4f}% of sigma_abs', fatal=False)
    sv = res['native']['S_neg_virtual']
    ck(all(res[v]['S_neg_virtual'][0] == sv[0] for v in VARIANTS), 'virtual stream untouched',
       f'S_neg(virtual) {100 * sv[0]:.3f} +- {100 * sv[1]:.3f}% in every variant')
    sm = [res[f'smooth_c{c:g}']['f_neg'][0] for c in SMOOTH_C]
    ck(res['lcf']['f_neg'][0] <= sm[0] <= sm[1] <= sm[2] <= res['native']['f_neg'][0],
       'smooth profiles ordered lcf <= c0.025 <= c0.05 <= c0.1 <= native',
       ' / '.join(f'{100 * x:.3f}%' for x in [res['lcf']['f_neg'][0], *sm, res['native']['f_neg'][0]]), fatal=False)
    return dict(res=res, mcw=mcw / sabs0, sabs0=sabs0, f0=f0[:2], mint=mint, chi2=chi2, trace_dev=dict(dev))


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--export', type=Path, required=True)
    ap.add_argument('--recorded', type=Path, required=True)
    ap.add_argument('--trace', type=Path, required=True)
    ap.add_argument('--work', type=Path, required=True)
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--manifest', help='reference manifest.txt to compare input checksums with')
    ap.add_argument('--jobs', type=int, default=4)
    ap.add_argument('--nice', type=int, default=16)
    ap.add_argument('--chunk', type=int, default=100000)
    ap.add_argument('--nscale', type=int, default=400)
    ap.add_argument('--skip-probe', action='store_true', help='reuse work/data/*.probe.npz')
    ap.add_argument('--reuse-rows', action='store_true', help='reuse work/data/*.trials.npz (implies --skip-probe)')
    a = ap.parse_args()
    for k in ('export', 'recorded', 'trace', 'work', 'out'):
        if getattr(a, k) is not None:
            setattr(a, k, getattr(a, k).resolve())
    a.jobs = min(a.jobs, 4)
    os.nice(max(0, a.nice - os.nice(0)))     # the driver and its row workers run niced too
    (a.work / 'data').mkdir(parents=True, exist_ok=True)
    a.out.mkdir(parents=True, exist_ok=True)
    ck, manifest = Checks(), []
    fp0 = rsc.fingerprint(str(a.export))
    jobs = verify(a, ck, manifest)
    pdirs = sb.build_probe(a.export, a.work / 'probe', nice=a.nice)
    if not (a.skip_probe or a.reuse_rows):
        probe_all(a, jobs, pdirs)
    for job in jobs:
        manifest.append(f'{sha256(a.work / "data" / (tag(job) + ".probe.npz"))}  work/data/{tag(job)}.probe.npz')
    verify_inputs(a, ck, manifest)
    scaling(a, jobs, pdirs, ck, a.out)
    with ProcessPoolExecutor(max_workers=min(a.jobs, 3)) as ex:
        if a.reuse_rows:
            infos = {j: json.loads(str(np.load(a.work / 'data' / f'{tag(j)}.trials.npz')['info'])) for j in jobs}
        else:
            infos = dict(ex.map(rows_job, [(a, j) for j in jobs]))
        for j, i in ex.map(call_diag, [a] * len(jobs), jobs):
            infos[j].update(i)
    tot = lambda k: sum(i[k] for i in infos.values())
    mx = lambda k: max(i[k] for i in infos.values())
    ck(mx('row_closure_max') < 1e-12 and mx('native_rebuild_max') < 1e-12, 'native-row closure',
       f'{tot("rows")} rows: rest + sum c = raw to {mx("row_closure_max"):.1e}; '
       f'rho=1 rebuild {mx("native_rebuild_max"):.1e}')
    ck(mx('f1_closure_max') < 1e-9, 'trial closure sum|rows| = MINT f(1)',
       f'{tot("trials")} trials, max rel {mx("f1_closure_max"):.1e}')
    sc = np.sum([i['status_counts'] for i in infos.values()], 0)
    ck(sc[2] == 0 and mx('skip_sqrts_max') < 2 * 173.0 + 0.1, 'every gluon map probed (no sum M=0; skips only at tt threshold)',
       f'status counts {dict(zip(STATUS, sc.tolist()))}, skipped maps at sqrts <= {mx("skip_sqrts_max"):.3f} GeV (rho=1)')
    ck(tot('xi_fail') == 0 and tot('map_fail') == 0 and tot('zero_kernel') == 0,
       'domain guard: all probe xi >= 2e-6, no map failure, no zero kernel',
       f'min xi {min(i["xi_min"] for i in infos.values()):.6e}, min xi/(2 omega/sqrts) '
       f'{min(i["xi_min_over_guard"] for i in infos.values()):.12f}, zero kernels {tot("zero_kernel")}')
    ck(mx('RE_dom_max') < rsc.TOL_SOFT, 'strict soft R/E_exact on probed maps in the soft_current domain',
       f'{tot("RE_dom_n")} maps with |eta_g| <= 3 and beta_t >= 0.1: max {mx("RE_dom_max"):.2e} (tol {rsc.TOL_SOFT:g})')
    ck(tot('RE_n_over') == tot('RE_over_beamcoll') + tot('RE_over_threshold'),
       'strict soft R/E_exact on all probed maps',
       f'max {mx("RE_dev_max"):.2e}, q99.9 {mx("RE_dev_q999"):.2e}; {tot("RE_n_over")} maps above tol, '
       f'{tot("RE_over_beamcoll")} with |eta_g| > 3 (rho -> 1, beam-collinear), '
       f'{tot("RE_over_threshold")} remaining with beta_t < 0.1. R does not enter rho', fatal=False)
    ck(True, 'rho_lcf outliers', f'range [{min(i["rho_lcf_min"] for i in infos.values()):.3f}, '
       f'{mx("rho_lcf_max"):.3f}], rho<0 maps {tot("rho_lt0")}, |c| weight with rho>2 '
       f'{max(i["rho_gt2_weight"] for i in infos.values()):.2e} (max over jobs)', fatal=False)
    R = rates(a, jobs, ck, infos)
    ck(rsc.fingerprint(str(a.export)) == fp0, 'export unchanged', fp0[:16])
    write_report(a, R, infos, sc)
    (a.out / 'checks.txt').write_text('\n'.join(ck.lines) + f'\n{ck.nfail} fatal failures\n')
    (a.out / 'manifest.txt').write_text('\n'.join(manifest) + '\n')
    sys.exit(1 if ck.nfail else 0)


def write_report(a, R, infos, sc):
    res, mcw = R['res'], R['mcw']
    L = ['# soft_response results (diagnostic; native shower unchanged)', '',
         f'native sigma_abs {R["sabs0"]:.3f} pb, f_neg {100 * R["f0"][0]:.3f} +- {100 * R["f0"][1]:.3f} %', '',
         '|MC| weight of type-12/13 lines by map class (fraction of native sigma_abs):',
         *(f'- {n}: {x:.5f}' for n, x in zip(STATUS, mcw, strict=True)), '',
         '| variant | f_neg | paired shift | sigma_abs ratio | dH | dS | dH+dS | H_neg | S_neg (ord / virt) |',
         '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    p = lambda x, d=3: f'{100 * x[0]:.{d}f} ± {100 * x[1]:.{d}f}'
    for v, r in res.items():

        L.append(f'| {v} | {p(r["f_neg"])} % | {p(r["f_neg_minus_native"])} % | {r["sigma_abs_ratio"][0]:.4f} | '
                 f'{p(r["dH"], 2)} % | {p(r["dS"], 2)} % | {p(r["balance_dH_plus_dS"], 4)} % | {p(r["H_neg"])} % | '
                 f'{100 * r["S_neg_ordinary"][0]:.3f} / {100 * r["S_neg_virtual"][0]:.3f} % |')
    L += ['', 'Largest |rho-1| x |c| maps per job:', '']
    for job, i in infos.items():
        t = i['top_calls'][0]
        L.append(f'- {job}: trial {t["trial"]} call {t["call"]} j_fks {t["jfks"]} sqrts {t["sqrts"]:.0f} '
                 f'omega {t["omega"]:.1f} rho {t["rho"]:.3f}')
    (a.out / 'results.md').write_text('\n'.join(L) + '\n')
    (a.out / 'details.json').write_text(json.dumps(dict(infos=infos, mint=R['mint'], chi2=R['chi2'],
                                                        trace_dev=R['trace_dev']), indent=1, default=float))


if __name__ == '__main__':
    main()

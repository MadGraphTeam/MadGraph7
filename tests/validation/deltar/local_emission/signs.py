#!/usr/bin/env python3
"""Sign accounting of MG7 MC@NLO-Delta exports by event class (S0, W, F).

Reads finished exports only; never generates. Each EXPORT is an MG7 process
directory, optionally labelled (LABEL=PATH). Three independent estimates:

1. Step 1: signed (I) and absolute (J) integrals with their MINT errors, per
   channel (res_1.dat) and in total (Events/<run>/res_1.txt). The negative
   fraction is f = (J - I)/(2J).
2. Step 2 (deltar_mode 3 run with MG7_MINT_AUDIT=1). first_audit.dat has one
   row per MINT trial, rejects included: vn, accepted, f(1:2)/U and
   first_norms(1:14)/U from deltar_local.f, where U is the bound before the
   hit. Trials are drawn proportionally to U, so the column means over every
   trial of a stream are integrals over its envelope. Their ratios to f(1)/U
   are therefore exact compositions of the absolute integrand. Strata
   (channel, stream) pool the job splits and are combined with weights equal
   to the step-1 integrals ("fixed") or to the realized event counts
   ("realized").
3. Events: the DR3 classes and weight signs actually found in the channel and
   merged LHE files. They are compared with the expectation given the
   accepted trials ("trigger") and with the proposal expectation, which
   includes MINT saturation ("proposal").

Other modes (e.g. the deltar_mode 0 reference) get step 1, the mint_audit.dat
saturation and the LHE S/H counts, so that one like-for-like table covers all
runs. SIGNS.md documents the estimators, checks and limitations.

Example (from the workspace root, after `source env.sh`):
  python MadGraph7/tests/validation/deltar/local_emission/signs.py \\
      dy3=local_radiation/runs/dy dy0=local_radiation/runs/dy_ref \\
      --reference dy0 --out local_radiation/first_signs/out
"""
import os

for _var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_var, '1')      # small matrices; never fan out

import argparse  # noqa: E402
import csv  # noqa: E402
import fnmatch  # noqa: E402
import gzip  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import tarfile  # noqa: E402
import warnings  # noqa: E402
from collections import Counter, defaultdict  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from hashlib import blake2b  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import grid18_tools  # noqa: E402  (IDE 18 marker of mint_grids, same directory)

# first_norms(1:14) of deltar_local.f in order. Appended fields become x15, ...
FIELDS = ('s0', 's0_abs', 'w', 'w_abs', 'f', 'f_abs', 'born', 'nlo', 'mc_excess',
          'mc_noreal', 'hstar_neg', 'w_neg_hstar', 'empty_born', 'hstar')
CLASSES = ('S0', 'W', 'F')
SIGNED = {'S0': ('s0', 's0_abs'), 'W': ('w', 'w_abs'), 'F': ('f', 'f_abs')}
GROUPS = {'S0': ('S0',), 'W': ('W',), 'F': ('F',), 'H': ('W', 'F'), 'all': CLASSES}
DR3 = {0: 'S0', 1: 'W', 2: 'F'}
MASSES = [c + s for c in CLASSES for s in ('_pos', '_neg')]
# Per trial, base = nlo - f = sum over Born flavours of N_X - F_X (= S0 + W).
BASE = ['base', 'base_neg', 'born_negbase', 'neg_negbase', 'f_negbase']
TOL = 1e-9          # relative tolerance of exact per-trial identities
# Settings compared against the reference (run_card, then FKS_params.dat).
RUN_KEYS = ('deltar_mode', 'deltar_qcut', 'deltar_ratio', 'deltar_density', 'deltar_running',
            'deltar_kernel', 'deltar_sudakov_remnant', 'deltar_run_hard',
            'deltar_screen', 'deltar_pt0', 'deltar_project', 'deltar_dipoles', 'deltar_pdf', 'deltar_ordering',
            'deltar_shared', 'deltar_ordered', 'deltar_fsr_ptmin', 'deltar_isr_cover',
            'deltar_isr_restore', 'deltar_hf_guard', 'deltar_born_scales', 'deltar_evolution', 'deltar_isr_shape',
            'deltar_lattice', 'deltar_label_average', 'deltar_isr_control', 'mcatnlo_delta', 'parton_shower', 'folding', 'pdlabel', 'lhaid', 'ebeam1', 'ebeam2',
            'mll_sf', 'ptj', 'shower_scale_factor', 'born_spreading', 'nevents', 'nevt_job')
FKS_KEYS = ('MCVirtualInS', 'FKSExplicitSum', 'MCExplicitKLSum', 'MCSumVirtualHelicities',
            'MCSubtractionAtFixedFlow', 'MCSFoldCopies', 'MCGroupHistoryRows',
            'MCOrdinaryEnvelopeFactor', 'MCVirtualEnvelopeFactor', 'separate_flavour_configs')
# Top-level SubProcesses sources (copied from the template at output) as the
# code fingerprint; only coupl.f90 depends on the process.
SOURCES = ('.f', '.f90', '.F', '.F90', '.c', '.cc', '.cpp')
EXPECTED_DIFFERENCES = {'deltar_mode', 'deltar_qcut', 'deltar_ratio', 'deltar_density',
                        'deltar_running', 'deltar_kernel', 'deltar_sudakov_remnant', 'deltar_run_hard',
                        'deltar_screen', 'deltar_pt0', 'deltar_project', 'deltar_dipoles',
                        'deltar_pdf', 'deltar_ordering', 'deltar_shared', 'deltar_ordered',
                        'deltar_fsr_ptmin', 'deltar_isr_cover', 'deltar_isr_restore',
                        'deltar_hf_guard', 'deltar_born_scales', 'deltar_evolution', 'deltar_isr_shape',
                        'deltar_lattice', 'deltar_label_average', 'deltar_isr_control',
                        'nevents', 'nevt_job'}


# ----------------------------------------------------------------------------
# Numerics
# ----------------------------------------------------------------------------
class Moments:
    """Count, mean and scatter matrix of trial vectors; mergeable (Chan et al.)."""

    def __init__(self, k):
        self.n, self.hits, self.mean, self.m2 = 0, 0, np.zeros(k), np.zeros((k, k))

    def add(self, x, hits):
        if len(x):
            d = x - x.mean(0)
            self.merge(len(x), hits, x.mean(0), d.T @ d)

    def merge(self, n, hits, mean, m2):
        total = self.n + n
        delta = mean - self.mean
        self.m2 = self.m2 + m2 + np.outer(delta, delta) * self.n * n / total
        self.mean = self.mean + delta * n / total
        self.n, self.hits = total, self.hits + hits

    def cov_mean(self):
        return self.m2 / (self.n - 1) / self.n if self.n > 1 else np.zeros_like(self.m2)


def ratio_vector(m, layout):
    """R_r = mean[num_r]/mean[den_r] and its delta-method covariance."""
    num, den = layout
    mu = m.mean
    if m.n == 0 or np.any(mu[den] == 0):
        return None, None
    r = mu[num] / mu[den]
    rows = np.arange(len(num))
    jac = np.zeros((len(num), len(mu)))
    jac[rows, num] += 1 / mu[den]
    jac[rows, den] -= r / mu[den]
    return r, jac @ m.cov_mean() @ jac.T


@dataclass
class Totals:
    """T = sum_s W_s R_s over strata, for named entries, with covariance."""
    names: list
    value: np.ndarray
    cov: np.ndarray

    def vec(self, spec):
        v = np.zeros(len(self.names))
        for name, coef in (spec.items() if isinstance(spec, dict) else [(spec, 1.0)]):
            v[self.names.index(name)] += coef
        return v

    def linear(self, spec):
        a = self.vec(spec)
        return a @ self.value, math.sqrt(max(a @ self.cov @ a, 0.0))

    def ratio(self, num, den):
        a, b = self.vec(num), self.vec(den)
        d = b @ self.value
        if d == 0:
            return math.nan, math.nan
        r = a @ self.value / d
        g = (a - r * b) / d
        return r, math.sqrt(max(g @ self.cov @ g, 0.0))


def neg_fraction(i, di, j, dj):
    """f = (J-I)/(2J) with I, J uncorrelated (conservative for rho(I,J) > 0)."""
    if not j:
        return math.nan, math.nan
    return (j - i) / (2 * j), math.hypot(di, i * dj / j) / (2 * j)


def zscore(obs, pred, var):
    if var > 0:
        return (obs - pred) / math.sqrt(var)
    return 0.0 if obs == pred else math.inf


def quotient(a, da, b, db):
    """a/b with uncorrelated errors."""
    if not b:
        return math.nan, math.nan
    return a / b, math.hypot(da, a / b * db) / abs(b)


def percent(v, d=None):
    """v ± d in percent, with two significant digits of the error."""
    if v is None or not math.isfinite(v):
        return 'n/a'
    if d is None or not math.isfinite(d):
        return f'{100 * v:.2f}%'
    dec = min(max(2, 1 - math.floor(math.log10(100 * d))), 8) if d > 0 else 2
    return f'{100 * v:.{dec}f}% ± {100 * d:.{dec}f}%'


BEST = (('negfrac_step2_fixed', 'step2'), ('negfrac_lhe', 'lhe'), ('negfrac_step1', 'step1'))


def best_negfrac(s):
    """Most precise negative fraction of an export summary: step 2 (exact
    integrand composition), else the LHE count, else step 1."""
    for key, source in BEST:
        v, d = s.get(key, math.nan), s.get('d' + key, math.nan)
        if math.isfinite(v) and d > 0:
            return v, d, source
    return None


def status(z, limit):
    return 'fail' if not abs(z) <= limit else ('warn' if abs(z) > 3 else 'ok')


# ----------------------------------------------------------------------------
# Inputs
# ----------------------------------------------------------------------------
def card_value(text, key, default=None):
    m = re.search(rf'^\s*(\S+)\s*=\s*{key}\b', text, re.M)
    return m[1] if m else default


def run_settings(root, run_dir, banner=''):
    """run_card and FKS_params of the run (RunMaterial.tar.gz, then its banner),
    else those of Cards/ (which may have changed since the run)."""
    texts, source = {}, 'Cards'
    if banner:
        texts['run_card.dat'], source = banner, 'banner'
    material = run_dir / 'RunMaterial.tar.gz' if run_dir else None
    if material and material.is_file():
        with tarfile.open(material) as tar:
            for member in tar.getmembers():
                name = Path(member.name).name
                if name in ('run_card.dat', 'FKS_params.dat'):
                    texts[name] = tar.extractfile(member).read().decode(errors='replace')
                    source = 'RunMaterial'
    if 'FKS_params.dat' not in texts and (root / 'Cards/FKS_params.dat').is_file():
        source += '+Cards'
    for name in ('run_card.dat', 'FKS_params.dat'):
        if name not in texts and (root / 'Cards' / name).is_file():
            texts[name] = (root / 'Cards' / name).read_text(errors='replace')
    out = {k: card_value(texts.get('run_card.dat', ''), k) for k in RUN_KEYS}
    m = re.search(r'^\s*(.+?)\s*=\s*folding\b', texts.get('run_card.dat', ''), re.M)
    out['folding'] = re.sub(r'[\s,]+', ' ', m[1]).strip() if m else None
    lines = [ln.strip() for ln in texts.get('FKS_params.dat', '').splitlines()]
    for k in FKS_KEYS:
        if '#' + k in lines:
            i = lines.index('#' + k) + 1
            while i < len(lines) and (not lines[i] or lines[i].startswith('!')):
                i += 1
            out[k] = lines[i].split()[0] if i < len(lines) else None
        else:
            out[k] = None
    out['settings_source'] = source
    return {k: v for k, v in out.items() if v is not None}


def read_res(path):
    """Channel res_1.dat: |I| err I err ..."""
    if not path.is_file():
        return None
    v = [float(x) for x in path.read_text().split()[:4]]
    return dict(abs=v[0], dabs=v[1], signed=v[2], dsigned=v[3])


def read_total(path):
    """Events/<run>/res_1.txt: the two rows after 'Total:' are ABS and signed."""
    if not path.is_file():
        return None
    rows = re.findall(r'([+\-0-9.eE]+)\s+\+-\s+([+\-0-9.eE]+)',
                      path.read_text().split('Total:')[-1])
    (j, dj), (i, di) = [tuple(map(float, r)) for r in rows[:2]]
    return dict(abs=j, dabs=dj, signed=i, dsigned=di)


def read_grid(path):
    """Summed SUM rows (ans(1..5) over channels of the job) and IDE 18 marker."""
    if not path.is_file():
        return None
    text = path.read_text()
    ans = np.zeros(5)
    for line in text.splitlines():
        t = line.split()
        if t[:1] == ['SUM']:
            ans += np.array([float(x) for x in t[1:6]])
    try:
        marker = grid18_tools.read_marker(text)
    except ValueError as err:
        marker = str(err)
    return dict(ans=ans, marker=marker, digest=blake2b(text.encode(), digest_size=8).hexdigest())


def read_counters(job):
    """print_gen_counters output of the generation step, if a log is kept."""
    for name in ('log_MINT2.txt', 'log.txt'):
        path = job / name
        text = path.read_text(errors='replace') if path.is_file() else ''
        if 'another call to the function' in text:
            def count(key):
                return sum(int(v) for v in re.findall(re.escape(key) + r':\s+(\d+)', text))
            return dict(trials=count('another call to the function'),
                        over_novi=count('upper bound failure, novi'),
                        over_virt=count('upper bound failure, virt'),
                        vetoed=count('vetoed calls in inclusive cross section'))
    return None


def load_table(path, width):
    if not path.is_file():
        return None
    if path.stat().st_size == 0:
        return np.zeros((0, width))
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        return np.loadtxt(path, ndmin=2)


@dataclass
class LHE:
    isorh: np.ndarray       # 1 = S, 2 = H (from the #aMCatNLO line)
    kind: np.ndarray        # DR3 class 0/1/2, -1 if absent
    sign: np.ndarray        # +1/-1
    scale: np.ndarray       # SCALUP
    weight: np.ndarray
    keys: list              # digests of the particle records


def read_lhe(path):
    """Stream an LHE file (plain or gzip)."""
    opener = gzip.open if path.suffix == '.gz' else open
    rows, keys = [], []
    with opener(path, 'rt') as stream:
        lines = iter(stream)
        for line in lines:
            if not line.lstrip().startswith('<event'):
                continue
            head = next(lines).split()
            nup, weight, scale = int(head[0]), float(head[2]), float(head[3])
            digest = blake2b(digest_size=12)
            for _ in range(nup):
                t = next(lines).split()
                digest.update(' '.join(t[:2] + [f'{float(x):.9e}' for x in t[6:10]]).encode())
            isorh, kind = 0, -1
            for line in lines:
                if line.lstrip().startswith('</event>'):
                    break
                if line.startswith('#aMCatNLO'):
                    t = line.split()
                    isorh = int(t[1])
                    if 'DR3' in t:
                        kind = int(t[t.index('DR3') + 1])
            rows.append((isorh, kind, 1 if weight >= 0 else -1, scale, weight))
            keys.append(digest.digest())
    a = np.array(rows, dtype=float).reshape(-1, 5)
    return LHE(a[:, 0].astype(int), a[:, 1].astype(int), a[:, 2].astype(int), a[:, 3], a[:, 4], keys)


def concat(files):
    return LHE(*(np.concatenate([getattr(x, k) for x in files]) for k in
                 ('isorh', 'kind', 'sign', 'scale', 'weight')), [k for x in files for k in x.keys])


# ----------------------------------------------------------------------------
# Export structure
# ----------------------------------------------------------------------------
@dataclass
class Job:
    rel: str                 # e.g. P0_uux_emep/GF2.0_3
    channel: str             # without the split suffix
    path: Path
    events: int | None       # nevents_unweighted request
    abs_listed: float | None


@dataclass
class Export:
    label: str
    root: Path
    run: str | None
    card: str
    process: str
    mode: int
    jobs: list
    step1: dict              # channel -> res dict or None
    total: dict | None
    grids: dict              # job rel -> read_grid()
    settings: dict
    latest: bool = True      # the chosen run is the newest one with events
    sources: dict = field(default_factory=dict)   # SubProcesses/*.f* -> digest
    checks: list = field(default_factory=list)

    @property
    def code(self):
        text = ' '.join(f'{k}:{v}' for k, v in sorted(self.sources.items()))
        return blake2b(text.encode(), digest_size=4).hexdigest() if self.sources else ''

    @property
    def qcut(self):
        return float(card_value(self.card, 'deltar_qcut', 'nan').lower().replace('d', 'e'))

    def check(self, scope, name, state, value='', detail=''):
        self.checks.append(dict(export=self.label, scope=scope, check=name, status=state,
                                value=value, detail=detail))


def discover(spec, run=None):
    label, _, path = spec.rpartition('=')
    path, _, pattern = path.partition('#')
    path, _, run = path.partition('@') if '@' in path else (path, '', run)
    root = Path(path).resolve()
    sub = root / 'SubProcesses'
    if not sub.is_dir() and not (root / 'Events').is_dir():
        raise SystemExit(f'{root}: not an MG7 export (no SubProcesses or Events)')
    runs = sorted((d for d in (root / 'Events').glob('*') if (d / 'events.lhe.gz').is_file()),
                  key=lambda d: (d / 'events.lhe.gz').stat().st_mtime)
    chosen = runs[-1] if runs else None
    if run:
        chosen = root / 'Events' / run
        if not (chosen / 'events.lhe.gz').is_file():
            raise SystemExit(f'{chosen}: no events.lhe.gz')
    banners = sorted(chosen.glob('*banner.txt')) if chosen else []
    if banners:     # the run's own card; keys it lacks take their defaults
        card = banners[0].read_text(errors='replace')
    else:
        card = (root / 'Cards/run_card.dat').read_text() if (root / 'Cards/run_card.dat').is_file() \
            else ''
    procs = root / 'Cards/proc_card_mg5.dat'
    text = card if banners else (procs.read_text() if procs.is_file() else '')
    process = '; '.join(re.findall(r'^\s*generate\s+(.*?)\s*$', text, re.M))
    jobs = []
    listing = sub / 'nevents_unweighted'
    if listing.is_file():
        for line in listing.read_text().splitlines():
            t = line.split()
            if len(t) >= 3:
                rel = str(Path(t[0]).parent)
                jobs.append(Job(rel, re.sub(r'_\d+$', '', rel), sub / rel, int(t[1]), float(t[2])))
    elif sub.is_dir():   # pilots: each job directory with output is its own channel
        for d in sorted(sub.glob('P*/G*')):
            if any((d / n).is_file() for n in ('first_audit.dat', 'mint_audit.dat', 'events.lhe')):
                rel = str(d.relative_to(sub))
                jobs.append(Job(rel, rel, d, None, None))
    if pattern:
        jobs = [j for j in jobs if fnmatch.fnmatch(j.rel, pattern)]
        if not jobs:
            raise SystemExit(f'{root}: no job matches {pattern}')
    step1, grids = {}, {}
    for job in jobs:
        if job.channel not in step1:
            res = read_res(sub / job.channel / 'res_1.dat') or read_res(job.path / 'res_1.dat')
            if res is None and job.abs_listed:
                res = dict(abs=job.abs_listed, dabs=0.0, signed=math.nan, dsigned=math.nan)
            step1[job.channel] = res
        grids[job.rel] = read_grid(job.path / 'mint_grids')
    settings = run_settings(root, chosen, card if banners else '')
    mode = int(settings.get('deltar_mode', '0'))
    total = read_total(chosen / 'res_1.txt') if chosen else None
    if pattern:
        total = None      # a job subset is not the run total
    sources = {f.name: blake2b(f.read_bytes(), digest_size=8).hexdigest()
               for f in sorted(sub.glob('*')) if f.suffix in SOURCES and f.is_file()}
    return Export(label or root.name, root, chosen.name if chosen else None, card, process,
                  mode, jobs, step1, total, grids, settings, not runs or chosen == runs[-1], sources)


# ----------------------------------------------------------------------------
# Step 2: trial audit (deltar_mode 3)
# ----------------------------------------------------------------------------
class Layout:
    """Per-trial columns and the two ratio families.

    'A:' entries are compositions of the absolute integrand (ratio to f1/U).
    'B:' entries are compositions of the accepted sample, i.e. weights
    min(f1/U, 1), ratio to min(f1/U, 1). B - A is the effect of saturation.
    """

    def __init__(self, extra):
        # The screen and the ordered/shared controls appended two groups
        # of diagnostics. They do not add any event class.
        known = ('capped_hazard', 'negative_survival_w', 'empty_born_abs')
        if extra >= 7:
            known += ('shared_shift', 'shared_abs', 'fsr_projected', 'ordered_empty_shift')
        self.extra = [known[k] if extra >= len(known) and k < len(known)
                      else f'x{15 + k}' for k in range(extra)]
        base = ['y', 's', 'yc', 'excess', 'sat'] + list(FIELDS) + MASSES + ['neg'] + BASE + self.extra
        clipped = MASSES + ['neg']
        self.columns = base + [m + '_c' for m in clipped]
        self.index = {c: i for i, c in enumerate(self.columns)}
        self.entries = ['A:' + c for c in base] + ['B:' + c for c in clipped]
        num = [self.index[c] for c in base] + [self.index[c + '_c'] for c in clipped]
        den = [self.index['y']] * len(base) + [self.index['yc']] * len(clipped)
        self.ratio = (np.array(num), np.array(den))

    def matrix(self, a):
        y, s = a[:, 2], a[:, 3]
        n = dict(zip(FIELDS, a[:, 4:18].T))
        clip = np.where(y > 1, 1 / np.maximum(y, 1), 1.0)
        col = dict(y=y, s=s, yc=y * clip, excess=np.maximum(y - 1, 0), sat=(y > 1) * 1.0, **n)
        for c, (sg, ab) in SIGNED.items():
            col[c + '_pos'], col[c + '_neg'] = 0.5 * (n[ab] + n[sg]), 0.5 * (n[ab] - n[sg])
        col['neg'] = sum(col[c + '_neg'] for c in CLASSES)
        base = n['nlo'] - n['f']
        low = base < 0
        col.update(base=base, base_neg=np.maximum(-base, 0), born_negbase=n['born'] * low,
                   neg_negbase=col['neg'] * low, f_negbase=n['f'] * low)
        for k, name in enumerate(self.extra):
            col[name] = a[:, 18 + k]
        for m in MASSES + ['neg']:
            col[m + '_c'] = col[m] * clip
        return np.column_stack([col[c] for c in self.columns])


def trial_checks(a, tally, where, screen=1):
    """Exact per-trial identities of local_combine and of the MINT hit test."""
    vn, acc, y, s = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    n = dict(zip(FIELDS, a[:, 4:18].T))
    tol = TOL * np.maximum(np.abs(y), np.finfo(float).tiny)
    tests = {
        'closure_signed': np.abs(s - n['s0'] - n['w'] - n['f']) > tol,
        'closure_abs': np.abs(y - n['s0_abs'] - n['w_abs'] - n['f_abs']) > tol,
        'closure_nlo': np.abs(s - n['nlo']) > tol,
        'class_abs_ge_signed': np.any([np.abs(n[sg]) > n[ab] + tol for sg, ab in SIGNED.values()],
                                      axis=0),
        'nonnegative_diagnostics': np.any([n[k] < -tol for k in ('mc_excess', 'mc_noreal',
                                           'hstar_neg', 'w_neg_hstar')], axis=0),
        'empty_within_born': (n['born'] >= 0) & ((n['empty_born'] < -tol) |
                                                 (n['empty_born'] > n['born'] * (1 + TOL) + tol)),
        'hstar_part_within_w_neg': n['w_neg_hstar'] > 0.5 * (n['w_abs'] - n['w']) + tol,
        'trigger_flags': ~np.isin(acc, (0, 1)) | ((y >= 1) & (acc != 1)) | ((y <= 0) & (acc != 0)),
        'stream_ids': ~np.isin(vn, (1, 2, 3)),
    }
    if screen in (0, 2):
        # Signed Poisson products can be negative. With cap 2 their
        # magnitude is bounded by one per underlying Born flavour.
        del tests['empty_within_born']
    if a.shape[1] >= 21:
        tests['cap_mass'] = (a[:, 18] < -tol) | ((screen == 0) & (a[:, 18] > tol))
        tests['signed_W_subset'] = ((a[:, 19] < -tol) |
                                    (a[:, 19] > .5 * (n['w_abs'] - n['w']) + tol) |
                                    ((screen == 1) & (a[:, 19] > tol)))
        tests['empty_absolute'] = np.abs(n['empty_born']) > a[:, 20] + tol
    if a.shape[1] >= 25:
        tests['shared_magnitude'] = np.abs(a[:, 21]) > a[:, 22] + tol
        tests['fsr_projected'] = a[:, 23] < -tol
    for name, bad in tests.items():
        tally[name][0] += int(bad.sum())
        tally[name][1] += len(a)
        if bad.any() and not tally[name][2]:
            tally[name][2] = f'{where} trial {int(np.argmax(bad))}'


@dataclass
class Stratum:
    moments: Moments
    accepted: int = 0
    max_y: float = 0.0       # largest single-trial |f1|/U
    max_neg: float = 0.0     # largest single-trial negative mass


def read_audits(ex):
    """first_audit.dat of every job -> strata, per-job data and the pool."""
    tables = {}
    for job in ex.jobs:
        a = load_table(job.path / 'first_audit.dat', 18)
        if a is None:
            continue
        if a.shape[1] < 18:
            ex.check(job.rel, 'audit_columns', 'fail', a.shape[1], 'first_audit.dat needs >= 18')
        else:
            tables[job.rel] = a
    if not tables:
        return None
    widths = {a.shape[1] for a in tables.values()}
    if len(widths) > 1:
        ex.check('export', 'audit_columns', 'fail', str(sorted(widths)),
                 'jobs have different numbers of fields; using the common ones')
    layout = Layout(min(widths) - 18)
    unknown = [key for key in layout.extra if key.startswith('x')]
    if unknown:
        ex.check('export', 'audit_columns', 'warn', min(widths),
                 f'uninterpreted fields {unknown} reported as ratios to the absolute integral')
    tally = defaultdict(lambda: [0, 0, ''])
    strata, jobs, pool = {}, {}, Moments(len(layout.columns))
    for job in ex.jobs:
        if job.rel not in tables:
            continue
        a = tables[job.rel][:, :18 + len(layout.extra)]
        trial_checks(a, tally, job.rel, int(ex.settings.get('deltar_screen', 1)))
        x = layout.matrix(a)
        hit = a[:, 2] > 0
        jm = Moments(x.shape[1])
        jm.add(x, int(hit.sum()))
        jobs[job.rel] = dict(job=job, a=a, moments=jm)
        pool.merge(jm.n, jm.hits, jm.mean, jm.m2)
        for vn in np.unique(a[:, 0]).astype(int):
            sel = a[:, 0] == vn
            st = strata.setdefault((job.channel, vn), Stratum(Moments(x.shape[1])))
            st.moments.add(x[sel], int((sel & hit).sum()))
            st.accepted += int(a[sel, 1].sum())
            st.max_y = max(st.max_y, float(x[sel, layout.index['y']].max()))
            st.max_neg = max(st.max_neg, float(x[sel, layout.index['neg']].max()))
    for name, (bad, total, where) in tally.items():
        ex.check('trials', name, 'fail' if bad else 'ok', f'{bad}/{total}', where)
    low = [(a[:, 2][a[:, 10] < 0].sum(), (a[:, 10] < 0).sum(), a[:, 2].sum()) for a in
           (tables[j.rel] for j in ex.jobs if j.rel in tables)]
    count, mass = sum(x[1] for x in low), sum(x[0] for x in low) / max(sum(x[2] for x in low), 1e-300)
    if count:
        ex.check('trials', 'negative_born', 'warn', f'{count} trials, {mass:.2e} of |I|',
                 'B < 0 (negative PDFs?): no projection, the real stays in F with its sign')
    return dict(layout=layout, strata=strata, jobs=jobs, pool=pool)


def stratum_ratios(audit, n0):
    """Per stratum R and Cov(R). The per-hit covariance is shrunk towards the
    export-wide pool with n0 pseudo-hits (heavy tails, rare strata). Strata
    without mass are imputed from the pool with one pseudo-hit."""
    layout, pool = audit['layout'], audit['pool']
    r_pool, c_pool = ratio_vector(pool, layout.ratio)
    per_hit = c_pool * max(pool.hits, 1)
    out = {}
    for key, st in audit['strata'].items():
        r, c = ratio_vector(st.moments, layout.ratio)
        h = st.moments.hits
        if r is None:
            out[key] = (r_pool, per_hit, 'imputed')
        else:
            c = (h * h * c + n0 * per_hit) / ((h + n0) * max(h, 1))
            out[key] = (r, c, 'rare' if h < n0 else 'ok')
    return out, (r_pool, per_hit)


def stream_shares(ex, channel, vns, accepted):
    """Fixed split of a channel integral between MINT streams (ans(1), ans(5))."""
    if len(vns) == 1:
        return {vns[0]: 1.0}
    if set(vns) == {1, 2}:
        grid = next((ex.grids[j.rel] for j in ex.jobs if j.channel == channel and ex.grids[j.rel]),
                    None)
        if grid and grid['ans'][0] + grid['ans'][4] > 0:
            t = grid['ans'][0] + grid['ans'][4]
            return {1: grid['ans'][4] / t, 2: grid['ans'][0] / t}
    ex.check(channel, 'stream_shares', 'warn', str(vns), 'no grid split; realized stream mixture')
    total = sum(accepted[v] for v in vns) or 1
    return {v: accepted[v] / total for v in vns}


def mixtures(ex, audit, ratios, pooled):
    """Fixed (step-1 integral) and realized (event count) totals per scope."""
    layout, strata = audit['layout'], audit['strata']
    k = len(layout.entries)
    channels = sorted({j.channel for j in ex.jobs})
    events = {c: sum(st.accepted for (cc, _), st in strata.items() if cc == c) for c in channels}
    n_total = sum(events.values())
    j_total = ex.total['abs'] if ex.total else sum(r['abs'] for r in ex.step1.values() if r)
    if not j_total > 0:
        j_total = float(n_total)
        ex.check('strata', 'absolute_scale', 'warn', '', 'no step-1 integral: realized mixture '
                 'only, *_pb values are in units of events')
    parts = {'fixed': defaultdict(list), 'realized': defaultdict(list)}
    flagged = Counter()
    for c in channels:
        vns = sorted(vn for (cc, vn) in strata if cc == c)
        res = ex.step1.get(c)
        if res and res['abs'] > 0:
            if not vns:
                parts['fixed'][c].append((res['abs'], res['dabs']) + pooled)
                flagged['imputed'] += res['abs']
            for vn, p in (stream_shares(ex, c, vns, {v: strata[c, v].accepted for v in vns})
                          if vns else {}).items():
                r, cov, state = ratios[c, vn]
                parts['fixed'][c].append((p * res['abs'], p * res['dabs'], r, cov))
                flagged[state] += p * res['abs']
        for vn in vns:
            r, cov, _ = ratios[c, vn]
            if strata[c, vn].accepted and n_total:
                parts['realized'][c].append((j_total * strata[c, vn].accepted / n_total, 0.0, r, cov))
    totals = {}
    for mix, by_channel in parts.items():
        for scope in ['total'] + channels:
            items = [it for c, lst in by_channel.items() if scope in ('total', c) for it in lst]
            if items:
                value, cov = np.zeros(k), np.zeros((k, k))
                for w, dw, r, c in items:
                    value += w * r
                    cov += w * w * c + dw * dw * np.outer(r, r)
                totals[mix, scope] = Totals(layout.entries, value, cov)
    return totals, flagged, events


def class_spec(prefix, group, kind):
    """Linear form of the pos, neg, abs or signed mass of a class group."""
    parts = {'pos': [('_pos', 1)], 'neg': [('_neg', 1)], 'abs': [('_pos', 1), ('_neg', 1)],
             'signed': [('_pos', 1), ('_neg', -1)]}[kind]
    return {f'{prefix}:{c}{p}': coef for c in GROUPS[group] for p, coef in parts}


DIAGNOSTICS = [
    # (quantity, numerator, denominator); see SIGNS.md for interpretation
    ('signed_over_abs', 'A:s', 'A:y'), ('born_over_abs', 'A:born', 'A:y'),
    ('nlo_over_born', 'A:nlo', 'A:born'), ('s0_over_born', 'A:s0', 'A:born'),
    ('w_over_born', 'A:w', 'A:born'), ('f_over_born', 'A:f', 'A:born'),
    ('hstar_over_born', 'A:hstar', 'A:born'), ('hstar_neg_over_born', 'A:hstar_neg', 'A:born'),
    ('hstar_pos_over_born', {'A:hstar': 1, 'A:hstar_neg': 1}, 'A:born'),
    ('transfer_over_born', {'A:w': 1, 'A:hstar': -1}, 'A:born'),
    ('hstar_neg_surviving', 'A:w_neg_hstar', 'A:hstar_neg'),
    ('w_neg_from_hstar', 'A:w_neg_hstar', 'A:W_neg'),
    ('w_neg_from_negative_A', {'A:W_neg': 1, 'A:w_neg_hstar': -1}, 'A:W_neg'),
    ('empty_fraction', 'A:empty_born', 'A:born'),
    ('s0_over_empty_born', 'A:s0', 'A:empty_born'),
    ('native_mc_excess_over_born', 'A:mc_excess', 'A:born'),
    ('native_mc_noreal_over_born', 'A:mc_noreal', 'A:born'),
    ('neg_on_negative_base', 'A:neg_negbase', 'A:neg'),
    ('born_frac_negative_base', 'A:born_negbase', 'A:born'),
    ('negative_base_over_born', 'A:base_neg', 'A:born'),
    ('f_on_negative_base_over_abs', 'A:f_negbase', 'A:y'),
    ('sum_rule_residual', {'A:s0': 1, 'A:w': 1, 'A:f': 1, 'A:nlo': -1}, 'A:y'),
    ('saturation_mass_frac', 'A:excess', 'A:y'), ('accepted_mass_frac', 'A:yc', 'A:y'),
    ('saturated_trial_mass_frac', 'A:sat', 'A:y')]


def saturation_shift(t, group):
    # With no clipped trials the two estimators are identical. Subtracting
    # their separately accumulated moments can give a residual at roundoff
    # with exactly zero variance and hence an infinite pull.
    if t.linear('A:excess')[0] == 0:
        return 0., 0.
    shift = {**{k: -v for k, v in class_spec('A', group, 'neg').items()},
             **class_spec('B', group, 'neg')}
    return t.ratio(shift, 'A:y')


def class_rows(t):
    for group in GROUPS:
        for prefix, tag in (('A', ''), ('B', '_accepted')):
            for q, kind in (('abs_share', 'abs'), ('signed_share', 'signed'),
                            ('neg_share', 'neg')):
                yield (q + tag, group) + t.ratio(class_spec(prefix, group, kind), 'A:y')
            yield ('neg_frac_in_class' + tag, group) + t.ratio(
                class_spec(prefix, group, 'neg'), class_spec(prefix, group, 'abs'))
        yield ('saturation_shift_neg_share', group) + saturation_shift(t, group)
        for kind in ('abs', 'signed', 'neg'):
            yield (kind + '_pb', group) + t.linear(class_spec('A', group, kind))


def step2(ex, opt, tables, summary, lhe_by_job):
    audit = read_audits(ex)
    if audit is None:
        ex.check('export', 'first_audit', 'warn', '', 'mode 3 without first_audit.dat '
                 '(generate with MG7_MINT_AUDIT=1 and vector_size=1)')
        return
    layout = audit['layout']
    ratios, pooled = stratum_ratios(audit, opt.rare)
    mixes, flagged, events = mixtures(ex, audit, ratios, pooled)
    lbl = dict(export=ex.label, mode=ex.mode)
    neg = layout.entries.index('A:neg')
    ia, iy, ic = layout.index['excess'], layout.index['y'], layout.index['yc']
    neg_col = layout.index['neg']
    # strata ------------------------------------------------------------
    worst, dominated = 0.0, []
    for (c, vn), st in sorted(audit['strata'].items()):
        m, (r, cov, state) = st.moments, ratios[c, vn]
        p_sum = m.mean[ic] * m.n
        p2_sum = m.m2[ic, ic] + m.n * m.mean[ic] ** 2
        z = zscore(st.accepted, p_sum, p_sum - p2_sum)
        worst = max(worst, abs(z))
        top_y = st.max_y / (m.mean[iy] * m.n) if m.mean[iy] else math.nan
        top_neg = st.max_neg / (m.mean[neg_col] * m.n) if m.mean[neg_col] > 0 else 0.0
        if top_y > 0.05 or top_neg > 0.5:
            dominated.append(f'{c}:{vn} ({top_y:.2f} of |I|, {top_neg:.2f} of negative)')
        tables['strata'].append(dict(
            lbl, channel=c, vn=vn, trials=m.n, hits=m.hits, accepted=st.accepted,
            expected_accepted=p_sum, z_accepted=z,
            saturated=int(round(m.mean[layout.index['sat']] * m.n)),
            saturation_mass_frac=m.mean[ia] / m.mean[iy] if m.mean[iy] else math.nan,
            max_y=st.max_y, max_trial_abs_share=top_y, max_trial_neg_share=top_neg,
            neg_frac=r[neg], dneg_frac=math.sqrt(cov[neg, neg]), status=state,
            step1_abs=(ex.step1.get(c) or {}).get('abs', math.nan)))
    ex.check('trials', 'acceptance_rate', status(worst, opt.z), f'max|z|={worst:.2f}',
             'accepted trials vs sum of min(f1/U,1) per stratum')
    ex.check('strata', 'single_trial_dominance', 'warn' if dominated else 'ok', len(dominated),
             'one trial > 5% of a stratum |I| or > 50% of its negative mass (errors unreliable): '
             + '; '.join(dominated) if dominated else '')
    total_w = sum(flagged.values())
    for state in ('rare', 'imputed'):
        share = flagged[state] / total_w if total_w else 0.0
        ex.check('strata', f'{state}_share', 'ok' if share < 0.01 else 'warn', f'{share:.3g}',
                 f'|I| share of strata with < {opt.rare} hits' if state == 'rare'
                 else '|I| share of channels with an integral but no trials')
    # jobs: counters, mint_audit, splits ---------------------------------
    bad = Counter()
    for rel, d in audit['jobs'].items():
        a, job = d['a'], d['job']
        acc = int(a[:, 1].sum())
        log = read_counters(job.path)
        if log and (log['trials'] != len(a) or log['vetoed'] != len(a) - acc or
                    log['over_novi'] != int(((a[:, 2] > 1) & (a[:, 0] == 2)).sum()) or
                    log['over_virt'] != int(((a[:, 2] > 1) & (a[:, 0] == 1)).sum())):
            bad['log_counters'] += 1
            ex.check(rel, 'log_counters', 'fail', f'trials {len(a)} accepted {acc}', str(log))
        if job.events is not None and acc != job.events:
            bad['accepted_vs_nevents'] += 1
            ex.check(rel, 'accepted_vs_nevents', 'fail', f'{acc} vs {job.events}')
        ma = load_table(job.path / 'mint_audit.dat', 2)
        sel = a[a[:, 1] == 1]
        if ma is not None and not (ma.shape[0] == len(sel) and np.array_equal(ma[:, 0], sel[:, 0])
                                   and np.allclose(ma[:, 1], sel[:, 2], rtol=1e-12, atol=0)):
            bad['mint_audit_match'] += 1
            ex.check(rel, 'mint_audit_match', 'fail', f'{ma.shape[0]} vs {len(sel)} rows')
        r, cov = ratio_vector(d['moments'], layout.ratio)
        if r is not None:
            tables['jobs'].append(dict(lbl, job=rel, channel=job.channel, trials=len(a),
                                       accepted=acc, neg_frac=r[neg],
                                       dneg_frac=math.sqrt(cov[neg, neg])))
    for name in ('log_counters', 'accepted_vs_nevents', 'mint_audit_match'):
        if not bad[name]:
            ex.check('jobs', name, 'ok', f'{len(audit["jobs"])} jobs')
    chi = []
    rows = [r for r in tables['jobs'] if r['export'] == ex.label and r['dneg_frac'] > 0]
    for c in sorted({r['channel'] for r in rows}):
        sub = [r for r in rows if r['channel'] == c]
        if len(sub) > 1:
            w = np.array([r['dneg_frac'] ** -2 for r in sub])
            v = np.array([r['neg_frac'] for r in sub])
            chi.append((((v - (w * v).sum() / w.sum()) ** 2 * w).sum(), len(sub) - 1))
    if chi:
        p = stats.chi2.sf(sum(x for x, _ in chi), sum(d for _, d in chi))
        ex.check('jobs', 'split_homogeneity', 'ok' if p > 1e-3 else 'warn', f'p={p:.3g}',
                 f'negative fraction across splits of {len(chi)} channels (unshrunk errors)')
    # quantities ---------------------------------------------------------
    for (mix, scope), t in sorted(mixes.items()):
        for q, g, v, e in class_rows(t):
            tables['classes'].append(dict(lbl, scope=scope, mixture=mix, cls=g, quantity=q,
                                          value=v, error=e))
        for q, num, den in DIAGNOSTICS + [(x + '_over_abs', 'A:' + x, 'A:y') for x in layout.extra]:
            v, e = t.ratio(num, den)
            tables['diagnostics'].append(dict(lbl, scope=scope, mixture=mix, quantity=q,
                                              value=v, error=e))
    for mix in ('fixed', 'realized'):
        t = mixes.get((mix, 'total'))
        if t is None:
            continue
        summary[f'negfrac_step2_{mix}'], summary[f'dnegfrac_step2_{mix}'] = t.ratio('A:neg', 'A:y')
        summary[f'negfrac_accepted_{mix}'], summary[f'dnegfrac_accepted_{mix}'] = \
            t.ratio('B:neg', 'A:y')
        for c in CLASSES:
            summary[f'{c}_share_{mix}'] = t.ratio(class_spec('A', c, 'abs'), 'A:y')[0]
            summary[f'{c}_negfrac_{mix}'] = t.ratio(class_spec('A', c, 'neg'),
                                                     class_spec('A', c, 'abs'))[0]
        for q in ('saturation_mass_frac', 'hstar_neg_surviving', 'w_neg_from_hstar',
                  'neg_on_negative_base'):
            num, den = next((n, d) for name, n, d in DIAGNOSTICS if name == q)
            summary[f'{q}_{mix}'] = t.ratio(num, den)[0]
    main = mixes.get(('fixed', 'total')) or mixes.get(('realized', 'total'))
    if main is None:
        return
    # closure ------------------------------------------------------------
    v, _ = main.ratio({'A:s0': 1, 'A:w': 1, 'A:f': 1, 'A:nlo': -1}, 'A:y')
    ex.check('closure', 'sum_rule', 'ok' if abs(v) < 1e-8 else 'fail', f'{v:.2e}',
             'S0 + W + F = N_X summed over trials')
    if not np.isfinite(main.value).all():
        ex.check('closure', 'finite_totals', 'fail', '', 'non-finite step-2 totals')
        return
    if 'negfrac_step1' in summary and ('fixed', 'total') in mixes:
        f, df = mixes['fixed', 'total'].ratio('A:neg', 'A:y')
        z = zscore(f, summary['negfrac_step1'], df ** 2 + summary['dnegfrac_step1'] ** 2)
        ex.check('closure', 'negfrac_step2_vs_step1', status(z, opt.z), f'z={z:.2f}',
                 'independent trials; both use the step-1 weights (mildly correlated)')
    zs = []
    for c, res in sorted(ex.step1.items()):
        t = mixes.get(('fixed', c))
        if t is None or not res or not math.isfinite(res['signed']):
            continue
        r, dr = t.ratio('A:s', 'A:y')
        q = res['signed'] / res['abs']
        dq = math.hypot(res['dsigned'], q * res['dabs']) / res['abs']
        zs.append((abs(zscore(r, q, dr ** 2 + dq ** 2)), c))
    if zs:
        z, c = max(zs)
        ex.check('closure', 'channel_signed_over_abs', status(z, opt.z), f'max|z|={z:.2f}',
                 f'step 2 vs step 1 per channel; worst {c}')
    f_neg, _ = main.ratio(class_spec('A', 'F', 'neg'), 'A:y')
    if f_neg > 1e-9:
        ex.check('classes', 'negative_F', 'warn', f'{f_neg:.3g}',
                 'F is the hard real: negative only where the real weight is (negative PDFs?)')
    share, err = main.ratio('A:neg_negbase', 'A:neg')
    if share > 0.5:
        ex.check('classes', 'negative_base', 'alert', f'{share:.3f} ± {err:.3f}',
                 'most negative mass sits on trials with N_X - F_X < 0 (F cancelled by W/S0)')
    sat, dsat = main.ratio('A:excess', 'A:y')
    d, dd = saturation_shift(main, 'all')
    if sat > 0.01 or abs(zscore(d, 0, dd ** 2)) > 3:
        ex.check('classes', 'saturation_impact', 'alert', f'mass {sat:.4f} ± {dsat:.4f}',
                 f'accepted-sample minus integrand negative share {d:+.4f} ± {dd:.4f}')
    surviving, _ = main.ratio('A:w_neg_hstar', 'A:hstar_neg')
    if surviving > 1:
        ex.check('classes', 'hstar_neg_surviving', 'alert', f'{surviving:.3f}',
                 'more negative W than negative H* at H*<0 sites: A_L < 0 there')
    # events ---------------------------------------------------------------
    if lhe_by_job:
        events_vs_trials(ex, opt, tables, audit, lhe_by_job, mixes.get(('realized', 'total')))


def events_vs_trials(ex, opt, tables, audit, lhe_by_job, real):
    """Join accepted trials with channel events (same order) and predict counts."""
    pred, var, obs = Counter(), Counter(), Counter()
    impossible = joined = 0
    for rel, d in audit['jobs'].items():
        lhe = lhe_by_job.get(rel)
        if lhe is None:
            continue
        acc = d['a'][d['a'][:, 1] == 1]
        if len(acc) != len(lhe.sign):
            ex.check(rel, 'trigger_join', 'fail', f'{len(acc)} accepted vs {len(lhe.sign)} events')
            continue
        joined += len(acc)
        y, n = acc[:, 2], dict(zip(FIELDS, acc[:, 4:18].T))
        phi = {}
        for c, (sg, ab) in SIGNED.items():
            phi[c, 1] = 0.5 * (n[ab] + n[sg]) / y
            phi[c, -1] = 0.5 * (n[ab] - n[sg]) / y
        for key, p in phi.items():
            pred[key] += p.sum()
            var[key] += (p * (1 - p)).sum()
        for i, (k, s) in enumerate(zip(lhe.kind, lhe.sign)):
            key = (DR3.get(k, '?'), s)
            obs[key] += 1
            impossible += key not in phi or phi[key][i] <= 1e-14
    ex.check('events', 'trigger_impossible_events', 'fail' if impossible else 'ok',
             f'{impossible}/{joined}', 'class/sign with no mass in the accepted trial')
    n = joined
    worst = 0.0
    for c in CLASSES:
        for s, tag in ((1, 'pos'), (-1, 'neg')):
            o = obs[c, s]
            zt = zscore(o, pred[c, s], var[c, s])
            row = dict(export=ex.label, scope='joined', source='prediction', cls=c, sign=tag,
                       observed=o, pred_trigger=pred[c, s], err_trigger=math.sqrt(var[c, s]),
                       z_trigger=zt)
            ex.check('events', f'trigger_{c}_{tag}', status(zt, opt.z), f'z={zt:.2f}')
            if real is not None:
                p, dp = real.ratio(f'B:{c}_{tag}', 'A:y')
                v = n * p * (1 - p) + (n * dp) ** 2
                row.update(pred_proposal=n * p, err_proposal=math.sqrt(v),
                           z_proposal=zscore(o, n * p, v))
                worst = max(worst, abs(row['z_proposal']))
            tables['events'].append(row)
    if real is not None:
        ex.check('events', 'proposal_counts', status(worst, opt.z), f'max|z|={worst:.2f}',
                 'joined LHE counts vs accepted-sample composition (realized mixture)')


# ----------------------------------------------------------------------------
# Events common to all modes
# ----------------------------------------------------------------------------
def event_class(ex, lhe):
    if ex.mode == 3:
        return np.array([DR3.get(k, '?') for k in lhe.kind])
    return np.where(lhe.isorh == 1, 'S', np.where(lhe.isorh == 2, 'H', '?'))


def lhe_checks(ex, scope, lhe):
    n = len(lhe.sign)
    if not n:
        return
    w = np.abs(lhe.weight)
    ex.check(scope, 'unweighted_weights', 'ok' if np.ptp(w) <= 1e-6 * w.max() else 'fail',
             f'{w.min():.6g}..{w.max():.6g}')
    if ex.mode != 3:
        return
    missing = int((lhe.kind < 0).sum())
    ex.check(scope, 'dr3_tags_present', 'fail' if missing else 'ok', f'{missing}/{n} missing')
    bad = int(((lhe.kind == 0) & (lhe.isorh != 1)).sum() + ((lhe.kind > 0) & (lhe.isorh != 2)).sum()
              + (~np.isin(lhe.kind, (0, 1, 2))).sum())
    ex.check(scope, 'dr3_isorh_consistent', 'fail' if bad else 'ok', f'{bad}/{n}',
             'S0 must be an S event, W and F H events')
    q = ex.qcut
    if math.isfinite(q):
        k = lhe.kind
        s0 = lhe.scale[k == 0]
        low = int((s0 < q * (1 - 1e-6)).sum())
        above = Counter(float(f'{x:.5g}') for x in s0[s0 > q * (1 + 1e-6)])
        parts = [f'{len(s0) - low - above.total()} at qcut'] + [f'{n} at {v:g}'
                                                          for v, n in above.most_common(5)]
        ex.check(scope, 'dr3_scale_s0', 'fail' if low else 'ok', f'{low}/{len(s0)}',
                 f'S0 starts at max(qcut={q:g}, flavour shower floor): ' + ', '.join(parts))
        low = int(((k == 1) & (lhe.scale <= q * (1 + 1e-9))).sum())
        ex.check(scope, 'dr3_scale_w', 'fail' if low else 'ok', f'{low}/{int((k == 1).sum())}',
                 'W starts above qcut')
        low = int(((k == 2) & (lhe.scale < q * (1 - 1e-6))).sum())
        at = int(((k == 2) & (np.abs(lhe.scale - q) <= 1e-6 * q)).sum())
        ex.check(scope, 'dr3_scale_f', 'fail' if low else 'ok', f'{low}/{int((k == 2).sum())}',
                 f'F starts at or above qcut ({at} exactly at qcut)')


def count_rows(ex, scope, lhe, source):
    cls = event_class(ex, lhe)
    groups = ({'S0': ('S0',), 'W': ('W',), 'F': ('F',), 'H': ('W', 'F'), 'all': CLASSES}
              if ex.mode == 3 else {'S': ('S',), 'H': ('H',), 'all': ('S', 'H')})
    unknown = int((~np.isin(cls, groups['all'])).sum())
    if unknown:
        ex.check(scope, 'unknown_event_class', 'fail', unknown)
    for g, members in groups.items():
        sel = np.isin(cls, members)
        for sgn, tag in ((1, 'pos'), (-1, 'neg')):
            yield dict(export=ex.label, scope=scope, source=source, cls=g, sign=tag,
                       observed=int((sel & (lhe.sign == sgn)).sum()))


def mint_audit_summary(ex, lhe_by_job):
    """Accepted rows of mint_audit.dat (all modes): saturation per job/stream."""
    rows, by_class = [], Counter()
    for job in ex.jobs:
        a = load_table(job.path / 'mint_audit.dat', 2)
        if a is None:
            continue
        for vn in (1, 2, 3):
            r = a[a[:, 0] == vn, 1]
            if len(r):
                rows.append(dict(export=ex.label, job=job.rel, vn=vn, accepted=len(r),
                                 saturated=int((r > 1).sum()), max_ratio=float(r.max()),
                                 excess=float(np.maximum(r - 1, 0).sum())))
        log = read_counters(job.path)
        if log:
            over = int((a[:, 1] > 1).sum())
            logged = log['over_novi'] + log['over_virt']
            if over != logged:
                ex.check(job.rel, 'log_saturation', 'fail', f'{over} vs log {logged}')
        lhe = lhe_by_job.get(job.rel)
        if lhe is not None and len(lhe.sign) == len(a):
            hot = a[:, 1] > 1
            by_class.update(zip(event_class(ex, lhe)[hot], lhe.sign[hot]))
    return rows, by_class


# ----------------------------------------------------------------------------
# Driver
# ----------------------------------------------------------------------------
def read_events(ex, opt, tables):
    """Channel and merged LHE files. Channel data are dropped if they do not
    reproduce the merged sample (SubProcesses written by another run)."""
    lhe_by_job, merged, linked = {}, None, True
    if opt.no_lhe:
        return lhe_by_job, merged, linked
    for job in ex.jobs:
        if (job.path / 'events.lhe').is_file():
            lhe_by_job[job.rel] = read_lhe(job.path / 'events.lhe')
    if ex.run:
        merged = read_lhe(ex.root / 'Events' / ex.run / 'events.lhe.gz')
        lhe_checks(ex, 'merged', merged)
        tables['events'] += count_rows(ex, 'total', merged, 'merged')
    if lhe_by_job and merged is not None:
        union = concat(list(lhe_by_job.values()))
        linked = Counter(merged.keys) == Counter(union.keys)
        ex.check('events', 'merged_matches_channels',
                 'ok' if linked else ('fail' if ex.latest else 'warn'),
                 f'{len(merged.keys)} vs {len(union.keys)}', '' if linked else
                 'SubProcesses belong to another run: channel-level data ignored')
        if not linked:
            lhe_by_job = {}
    elif lhe_by_job:
        lhe_checks(ex, 'channels', concat(list(lhe_by_job.values())))
    elif merged is not None and ex.jobs:
        ex.check('events', 'merged_matches_channels', 'warn', '', 'no channel events.lhe: '
                 'cannot verify that SubProcesses belong to this run')
    for job in ex.jobs:
        lhe = lhe_by_job.get(job.rel)
        if lhe is not None and job.events is not None and len(lhe.sign) != job.events:
            ex.check(job.rel, 'lhe_counts_match_nevents', 'fail', f'{len(lhe.sign)} vs {job.events}')
    if lhe_by_job:
        tables['events'] += count_rows(ex, 'total', concat(list(lhe_by_job.values())), 'channels')
    return lhe_by_job, merged, linked


def step1(ex, tables, summary, channels):
    lbl = dict(export=ex.label, mode=ex.mode)
    have = [r for r in ex.step1.values() if r] if channels else []
    for c, res in sorted(ex.step1.items()) if channels else []:
        if res is None:
            ex.check(c, 'step1_available', 'warn', '', 'no res_1.dat or listed integral')
            continue
        f, df = neg_fraction(res['signed'], res['dsigned'], res['abs'], res['dabs'])
        tables['step1'].append(dict(lbl, scope=c, **res, neg_frac=f, dneg_frac=df))
    total = ex.total
    if have:
        summed = dict(abs=sum(r['abs'] for r in have), dabs=math.hypot(*[r['dabs'] for r in have]),
                      signed=sum(r['signed'] for r in have),
                      dsigned=math.hypot(*[r['dsigned'] for r in have]))
        if total:
            rel = abs(summed['abs'] - total['abs']) / total['abs']
            ex.check('step1', 'channel_sum_abs', 'ok' if rel < 1e-4 else 'warn', f'{rel:.2e}',
                     'channel res_1.dat against Events/<run>/res_1.txt')
        elif math.isfinite(summed['signed']):
            total = summed
    if total:
        f, df = neg_fraction(total['signed'], total['dsigned'], total['abs'], total['dabs'])
        tables['step1'].append(dict(lbl, scope='total', **total, neg_frac=f, dneg_frac=df))
        summary.update(abs=total['abs'], dabs=total['dabs'], signed=total['signed'],
                       dsigned=total['dsigned'], negfrac_step1=f, dnegfrac_step1=df,
                       cost_step1=(1 - 2 * f) ** -2)
    return total


def grid_checks(ex):
    digests, markers = defaultdict(set), set()
    for job in ex.jobs:
        g = ex.grids.get(job.rel)
        if g:
            digests[job.channel].add(g['digest'])
            if isinstance(g['marker'], list):
                markers.add(tuple(g['marker']))
            elif g['marker']:
                ex.check(job.rel, 'ide18_marker', 'fail', '', g['marker'])
    if not digests:
        return
    split = [c for c, d in digests.items() if len(d) > 1]
    ex.check('grids', 'split_grids_identical', 'fail' if split else 'ok', len(split), ' '.join(split))
    if ex.mode == 3:
        if len(markers) != 1:
            ex.check('grids', 'ide18_consistent', 'fail', len(markers), 'expect one IDE 18 row')
        else:
            values = list(markers.pop())
            problem = grid18_tools.problem(values)
            ex.check('grids', 'ide18_valid', 'fail' if problem else 'ok',
                     ' '.join(f'{k}={v}' for k, v in grid18_tools.decode(values).items()
                              if k in ('qcut', 'ratio', 'density', 'running', 'kl_sum', 'folds',
                                       'kernel',
                                       'sudakov_remnant', 'run_hard', 'screen', 'pt0', 'project',
                                       'dipoles', 'pdf', 'ordering', 'shared', 'ordered', 'fsr_ptmin', 'isr_cover',
                                       'isr_restore', 'hf_guard', 'born_scales', 'evolution', 'isr_shape',
                                       'lattice', 'label_average', 'isr_control')), problem)


def analyse(ex, opt, tables):
    summary = dict(export=ex.label, process=ex.process, mode=ex.mode, run=ex.run or '',
                   code=ex.code, events=0)
    lhe_by_job, merged, linked = read_events(ex, opt, tables)
    total = step1(ex, tables, summary, linked)
    sample = merged if merged is not None else (concat(list(lhe_by_job.values()))
                                                if lhe_by_job else None)
    if sample is not None and len(sample.sign):
        n = len(sample.sign)
        f = float((sample.sign < 0).mean())
        if not f:
            # One-sided exact binomial bound. Heterogeneous independent
            # hits have P(no negatives) <= (1 - mean p)**n by AM-GM.
            summary['zero_count_upper95'] = -math.expm1(math.log(.05) / n)
        summary.update(events=n, negfrac_lhe=f, dnegfrac_lhe=math.sqrt(f * (1 - f) / n))
        cls = event_class(ex, sample)
        for g, members in (('S', ('S0', 'S')), ('H', ('W', 'F', 'H'))):
            sel = np.isin(cls, members)
            summary[f'{g}_share_lhe'] = float(sel.mean())
            summary[f'{g}_negfrac_lhe'] = float((sample.sign[sel] < 0).mean()) if sel.any() else math.nan
        if total:
            r = 1 - 2 * f
            z = zscore(r * total['abs'], total['signed'], (2 * total['abs']) ** 2 * f * (1 - f) / n
                       + total['dsigned'] ** 2 + (r * total['dabs']) ** 2)
            ex.check('events', 'lhe_signed_vs_step1', status(z, opt.z), f'z={z:.2f}',
                     '(N+ - N-)/N |I| against the step-1 signed integral')
        if linked and ex.jobs and all(j.events is not None for j in ex.jobs):
            listed = sum(j.events for j in ex.jobs)
            ex.check('events', 'lhe_total_matches_nevents', 'ok' if listed == n else 'fail',
                     f'{n} vs {listed}')
    if not linked:
        return summary
    grid_checks(ex)
    rows, by_class = mint_audit_summary(ex, lhe_by_job)
    tables['mint_audit'] += rows
    if rows:
        acc, exc = sum(r['accepted'] for r in rows), sum(r['excess'] for r in rows)
        summary.update(saturated_events=sum(r['saturated'] for r in rows),
                       saturation_mass_mint_audit=exc / (acc + exc))
        for (c, s), k in sorted(by_class.items()):
            tables['events'].append(dict(export=ex.label, scope='channels', source='saturated',
                                         cls=c, sign='pos' if s > 0 else 'neg', observed=k))
    if ex.mode == 3:
        step2(ex, opt, tables, summary, lhe_by_job)
    elif any((j.path / 'first_audit.dat').is_file() for j in ex.jobs):
        ex.check('export', 'mode', 'warn', ex.mode, 'first_audit.dat outside deltar_mode 3 ignored')
    return summary


def verdict(ex, s):
    def pct(key):
        if key == 'negfrac_lhe' and 'zero_count_upper95' in s:
            return f"0/{s['events']} (95% upper bound {100*s['zero_count_upper95']:.4g}%, independent hits)"
        return percent(s.get(key), s.get('d' + key))
    count = Counter(c['status'] for c in ex.checks)
    lines = [f"## {ex.label}: mode {ex.mode}, run {ex.run or '-'}, {s.get('events', 0)} events"
             + (f", code {ex.code}" if ex.code else ''),
             f"- process: {ex.process or '?'}",
             f"- negative fraction: step 1 {pct('negfrac_step1')}, LHE {pct('negfrac_lhe')}"
             + (f", cost (1-2f)^-2 = {s['cost_step1']:.3f}" if 'cost_step1' in s else '')]
    marker = next((c['value'] for c in ex.checks if c['check'] == 'ide18_valid'), None)
    if marker:
        lines.append(f'- IDE 18 settings: {marker}')
    if 'ref_label' in s:
        parts = [f"x{s[k]:.3g} ± {s['d' + k]:.2g} ({source})" for k, source in (
            ('negfrac_ratio_best', f"{s.get('best_source')}/{s.get('ref_best_source')}"),
            ('negfrac_ratio_ref', 'step 1')) if k in s]
        cost = s.get('cost_ratio_best', s.get('cost_ratio_ref'))
        lines.append(f"- vs {s['ref_label']}: negative fraction {', '.join(parts) or 'n/a'}"
                     + (f"; cost x{cost:.3g}" if cost is not None else ''))
    if 'negfrac_step2_fixed' in s or 'negfrac_step2_realized' in s:
        mix = 'fixed' if 'negfrac_step2_fixed' in s else 'realized'
        lines.append(f"- step-2 integrand {pct('negfrac_step2_' + mix)} ({mix}); accepted sample "
                     f"{pct('negfrac_accepted_realized')} (realized, with saturation)")
        lines.append('- |I| share / negative fraction in class: ' + ', '.join(
            f"{c} {100 * s[f'{c}_share_{mix}']:.1f}% / {100 * s[f'{c}_negfrac_{mix}']:.2f}%"
            for c in CLASSES))
        lines.append(f"- negative mass on trials with N_X - F_X < 0: "
                     f"{100 * s[f'neg_on_negative_base_{mix}']:.1f}%; negative W at H*<0 sites: "
                     f"{100 * s[f'w_neg_from_hstar_{mix}']:.1f}%; saturation mass "
                     f"{100 * s[f'saturation_mass_frac_{mix}']:.3f}%")
    elif 'saturation_mass_mint_audit' in s:
        lines.append(f"- saturation (mint_audit): {s['saturated_events']} events, mass ≈ "
                     f"{100 * s['saturation_mass_mint_audit']:.3f}%")
    lines.append(f"- checks: {count['ok']} ok, {count['warn']} warn, {count['alert']} alert, "
                 f"{count['fail']} FAIL")
    for state, tag in (('fail', 'FAIL'), ('alert', 'ALERT'), ('warn', 'warn')):
        lines += [f"  - {tag} {c['scope']}/{c['check']}: {c['value']} {c['detail']}".rstrip()
                  for c in ex.checks if c['status'] == state]
    return '\n'.join(lines)


def write(path, rows):
    if rows:
        keys = list(dict.fromkeys(k for r in rows for k in r))
        with path.open('w', newline='') as stream:
            w = csv.DictWriter(stream, fieldnames=keys, lineterminator='\n')
            w.writeheader()
            w.writerows({k: f'{v:.10g}' if isinstance(v, float) else v for k, v in r.items()}
                        for r in rows)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('exports', nargs='+',
                   help='[LABEL=]PATH[@RUN][#GLOB]: export, optional Events run, job glob')
    p.add_argument('--out', type=Path, required=True, help='directory for CSVs and verdicts.md')
    p.add_argument('--run', help='Events/<run> to use (default: newest with events.lhe.gz)')
    p.add_argument('--reference', action='append', default=[],
                   help='label of a reference export (repeatable); each export is compared '
                        'with the reference of the same process')
    p.add_argument('--rare', type=int, default=30,
                   help='pseudo-hits of the pooled spread; strata with fewer hits are "rare"')
    p.add_argument('--z', type=float, default=4.0, help='|z| above which a statistical test fails')
    p.add_argument('--no-lhe', action='store_true', help='do not read any LHE file')
    opt = p.parse_intermixed_args(argv)
    opt.out.mkdir(parents=True, exist_ok=True)
    tables, done = defaultdict(list), []
    for spec in opt.exports:
        ex = discover(spec, opt.run)
        done.append((ex, analyse(ex, opt, tables)))
        tables['checks'] += ex.checks
    refs = {ex.label: (ex, s) for ex, s in done if ex.label in opt.reference}
    if set(opt.reference) - set(refs):
        raise SystemExit(f'--reference: unknown labels {sorted(set(opt.reference) - set(refs))}')
    match = {}
    for ex, _ in done:
        same = [r for r in refs.values() if r[0].process == ex.process and r[0] is not ex]
        if same and ex.label not in refs:
            match[ex.label] = same[0]
    for ex, _ in done:
        tables['settings'] += [dict(export=ex.label, key=k, value=v) for k, v in ex.settings.items()]
        ref_ex = match.get(ex.label, (None,))[0]
        if ref_ex is not None:
            ignored = ({'nevents', 'nevt_job'} if ex.mode == ref_ex.mode == 3
                       else EXPECTED_DIFFERENCES)
            keys = sorted((set(ex.settings) & set(ref_ex.settings)) - ignored - {'settings_source'})
            diff = [f'{k}: {ref_ex.settings[k]} -> {ex.settings[k]}' for k in keys
                    if ex.settings[k] != ref_ex.settings[k]]
            unset = sorted((set(ex.settings) ^ set(ref_ex.settings)) - ignored)
            ex.check('reference', 'like_for_like_settings', 'warn' if diff else 'ok', len(diff),
                     '; '.join(diff) + (f' (set on one side only: {", ".join(unset)})'
                                        if unset else ''))
            tables['checks'].append(ex.checks[-1])
            if ex.sources and ref_ex.sources:
                changed = sorted(k for k in set(ex.sources) | set(ref_ex.sources)
                                 if ex.sources.get(k) != ref_ex.sources.get(k))
                ex.check('reference', 'like_for_like_code', 'warn' if changed else 'ok',
                         len(changed), ' '.join(changed) + (' (SubProcesses sources as they are '
                                                            'now)' if changed else ''))
                tables['checks'].append(ex.checks[-1])
    text = []
    for ex, s in done:
        best = best_negfrac(s)
        if best:
            s.update(negfrac_best=best[0], dnegfrac_best=best[1], best_source=best[2],
                     cost_best=(1 - 2 * best[0]) ** -2)
    for ex, s in done:
        ref = match.get(ex.label, (None, None))[1]
        if ref is not None:
            s['ref_label'] = ref['export']
        if ref is not None and 'negfrac_best' in s and 'negfrac_best' in ref:
            r, dr = quotient(s['negfrac_best'], s['dnegfrac_best'],
                             ref['negfrac_best'], ref['dnegfrac_best'])
            s.update(ref_best_source=ref['best_source'], negfrac_ratio_best=r,
                     dnegfrac_ratio_best=dr, cost_ratio_best=s['cost_best'] / ref['cost_best'])
        if ref is not None and 'negfrac_step1' in s and 'negfrac_step1' in ref:
            r, dr = quotient(s['negfrac_step1'], s['dnegfrac_step1'],
                             ref['negfrac_step1'], ref['dnegfrac_step1'])
            s.update(negfrac_ratio_ref=r, dnegfrac_ratio_ref=dr,
                     cost_ratio_ref=s['cost_step1'] / ref['cost_step1'])
        tables['compare'].append(s)
        text.append(verdict(ex, s))
        print(text[-1] + '\n', flush=True)
    for name, rows in tables.items():
        write(opt.out / f'{name}.csv', rows)
    (opt.out / 'verdicts.md').write_text('\n\n'.join(text) + '\n')
    return 1 if any(c['status'] == 'fail' for c in tables['checks']) else 0


if __name__ == '__main__':
    sys.exit(main())

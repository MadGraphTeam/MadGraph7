"""Pointwise Eq. (49) analysis of deltar_mode=3 dumps (see instrument.py).

Notation (MCatNLO_Delta_toy_model_v009.pdf Eqs. 43-54, local_radiation/
two_lists.md). Per MINT point, Born flavour row ib with deposited Born
B = B_X and projected NLO N = N_X, fold/site f, mark a (FKS sector and real
flavour row): r = native real R (type 1), C = full native MC counterterm
= -(types 8, 9, 10, 13, G replacements included), run = running factor
(alpha ratio times, on the emitting beam, the PDF evolution), q its
ordering scale, g the Poisson intensity of the emitter leg, flat = B vol/dep.

The replica follows deltar_first.f90 operation by operation and supports
  v3:  kernel 0 (profiled blend of C and R), dressed target, no remnant
  v6:  deltar_kernel 0/1/2, deltar_run_hard, deltar_sudakov_remnant
       (09e7045f0d). The anchor run is kernel 1, remnant T, run_hard F:
       m  = min(max(0, C), ratio r)        positive kernel anchored to C
       Rs = min(r, ratio m)                 singular target, F = r - d Rs
       D  = max(sum m run, flat g),  d = min(1, flat g / sum m run)
       k  = m run / D,  y - k = (Rs - m)/D  (run_hard F)
       H* = B E (Rs - m)/D,  W = [H* + E k A]/2 = E/(2D) [B Rs + m (run A - B)]
  The -B E m/D of H* and the Born part +B E m/D of the first S emission
  E k A cancel identically BEFORE abs; the leading W is B E Rs/(2D) >= 0.
  Remnant: X-fold F is weighted by the survival against each list,
  F^(l) = F survival_above(q, list l); F deposited = (F^(1) + F^(2))/2 and
  A_l = N - F^(3-l) - debit_(3-l)  (crossed: list l never sees its own F).
  S0 = sum_l E0_l A_l / 2,  S0 + sum W + sum F_dep = N exactly.

Coupling expansion at fixed Born and fixed draws: r -> lam r, C -> lam C,
N - B -> lam (N - B), alpha ratio -> 1/(1 + lam (1/rho - 1)), PDF ratio ->
ratio**lam. Screen, both survivals, both debits and the remnant survivals
are recomputed at every lam. Analytic coefficients (screen unsaturated):
  T1 = Rs/(flat g), K1 = m/(flat g), F1 = r - Rs  (kernel 0: profiled)
  W  = lam W1 + lam^2 W2 + O(lam^3),  W1 = B T1/2 >= 0
  W2 = [B T1 (phi - e1) + K1 a1]/2        (dressed target, v3)
  W2 = [B (K1 phi - T1 e1) + K1 a1]/2     (run_hard F, v6)
  phi = d run/d lam, e1 = d(1-E)/d lam,
  a1 = (N - B) - sum_X F1 - sum_{other list} H1
  h  = lam H1 + O(lam^2),  H1 = B (T1 - K1)  (negative where m > Rs)
  S0 = B + lam W0_1 + O(lam^2)
Run: python3 pointwise.py <dump> [--mirror <mirror dump>] [--json out] [--limit n]
     python3 pointwise.py <imode-1 dump or FIFO> --xy      (X folds vs Poisson lists)
     python3 pointwise.py <dump> --extract 1,2,3 --out head.dat.gz
     python3 pointwise.py --audit first_audit.dat         (integrand-level classes, JSON)
     python3 pointwise.py --tables <summary.json> [<xy.json>|-] [<audit.json>]   (markdown)
     python3 pointwise.py --overview evidence/v6        (cross-channel markdown table)
"""
import argparse
import gzip
import json
import math
import os
import sys
from pathlib import Path
from dataclasses import dataclass, field

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')     # the analysis must stay on one core
import numpy as np  # noqa: E402


PROGRESS = int(os.environ.get('POINTWISE_PROGRESS', '0') or 0)   # print every n points to stderr


def _open(path):
    return gzip.open(path, 'rt') if str(path).endswith('.gz') else open(path)


@dataclass
class Row:
    ib: int
    na: int
    jb: int
    born: float
    nlo: float
    q0: float
    allreal: bool = False
    sec: np.ndarray = None
    row: np.ndarray = None
    leg: np.ndarray = None
    ij: np.ndarray = None
    data: dict = None          # name -> (nfold, na) arrays
    rec: np.ndarray = None     # (nfold, na) record present
    flat: np.ndarray = None    # (nfold,)
    gleg: dict = None          # (f, leg) -> g
    fx: np.ndarray = None      # (nfold, 2, na) Sudakov-weighted F (v6 D records)
    frec: np.ndarray = None    # (nfold, na)
    ends: tuple = (0, 0)
    base: float = 0.0
    w0: float = 0.0
    empty: tuple = (1.0, 1.0)
    debit: tuple = (0.0, 0.0)
    half_diff: float = 0.0
    w: np.ndarray = None       # (ny, na)
    h: np.ndarray = None


@dataclass
class Point:
    pid: int
    naux: int
    nfold: int
    ny: int
    nr: int
    icontr: int
    hard: float
    deposit: float
    emitter: np.ndarray = None
    volume: np.ndarray = None
    z: np.ndarray = None
    eto: dict = field(default_factory=dict)
    lines: list = field(default_factory=list)
    rows: list = field(default_factory=list)


RFIELDS = ['active', 'r', 'm', 'm13', 'qraw', 'res', 'fac', 'rho', 'flat', 'g', 'k', 'y', 'fin', 'floor']


def parse(path, limit=None, keep_lines=True):
    """Yield (header, Point) for every local_combine call in the dump."""
    header = None
    pt = None
    row = None
    with _open(path) as fh:
        for line in fh:
            tag = line[0]
            if tag == 'R':
                t = line.split()
                ib, f, a = int(t[1]), int(t[2]) - 1, int(t[3]) - 1
                row = pt.rows[ib - 1]
                row.rec[f, a] = True
                vals = [float(x) for x in t[4:]]
                for name, v in zip(RFIELDS, vals):
                    row.data[name][f, a] = v
                row.flat[f] = row.data['flat'][f, a]
                row.gleg[(f, int(row.leg[a]))] = row.data['g'][f, a]
            elif tag == 'L':
                if keep_lines:
                    t = line.split()
                    n = int(t[6])
                    pt.lines.append((int(t[2]), int(t[3]), int(t[4]), int(t[5]), float(t[7]),
                                     np.array([float(x) for x in t[8:8 + n]])))
            elif tag == 'W':
                t = line.split()
                row = pt.rows[int(t[1]) - 1]
                p, a = int(t[2]) - 1, int(t[3]) - 1
                row.w[p, a] = float(t[4])
                row.h[p, a] = float(t[5])
            elif tag == 'D':
                t = line.split()
                row = pt.rows[int(t[1]) - 1]
                f, a = int(t[2]) - 1, int(t[3]) - 1
                row.fx[f, :, a] = float(t[4]), float(t[5])
                row.frec[f, a] = True
            elif tag == 'S':
                t = line.split()
                f = int(t[1]) - 1
                pt.emitter[f] = int(t[2])
                pt.volume[f] = float(t[3])
                pt.z[f] = [float(x) for x in t[4:7]]
            elif tag == 'A':
                t = line.split()
                row = pt.rows[int(t[1]) - 1]
                a = int(t[2]) - 1
                row.sec[a], row.row[a], row.leg[a], row.ij[a] = map(int, t[3:7])
            elif tag == 'B':
                t = line.split()
                ib, na = int(t[1]), int(t[2])
                row = Row(ib, na, int(t[3]), float(t[4]), float(t[5]), float(t[6]))
                row.allreal = len(t) > 7 and t[7] == '1'
                row.sec, row.row, row.leg, row.ij = (np.zeros(na, int) for _ in range(4))
                row.data = {n: np.zeros((pt.nfold, na)) for n in RFIELDS}
                row.data['fac'][:] = 1.0
                row.data['rho'][:] = 1.0
                row.rec = np.zeros((pt.nfold, na), bool)
                row.flat = np.full(pt.nfold, np.nan)
                row.gleg = {}
                row.fx = np.zeros((pt.nfold, 2, na))
                row.frec = np.zeros((pt.nfold, na), bool)
                row.w = np.zeros((pt.ny, na))
                row.h = np.zeros((pt.ny, na))
                pt.rows.append(row)
            elif tag == 'C':
                t = line.split()
                row = pt.rows[int(t[1]) - 1]
                row.ends = (int(t[2]), int(t[3]))
                v = [float(x) for x in t[4:]]
                row.base, row.w0, row.empty, row.debit = v[0], v[1], (v[2], v[3]), (v[4], v[5])
                row.half_diff = v[6] if len(v) > 6 else 0.0
            elif tag == 'E':
                t = [int(x) for x in line.split()[1:]]
                pt.eto[t[0]] = np.array(t[2:2 + t[1]])
            elif tag == 'P':
                if pt is not None:
                    yield header, pt
                    if limit is not None and pt.pid >= limit:
                        return
                t = line.split()
                pt = Point(*map(int, t[1:7]), float(t[7]), float(t[8]))
                pt.emitter = np.zeros(pt.nfold, int)
                pt.volume = np.zeros(pt.nfold)
                pt.z = np.zeros((pt.nfold, 3))
            elif tag == 'H':
                t = line.split()
                header = dict(imode=int(t[1]), mirror=int(t[2]), qcut=float(t[3]), ratio=float(t[4]),
                              density=float(t[5]), running=float(t[6]) != 0,
                              version='v3', kernel=0, remnant=False, run_hard=True)
                if len(t) > 7:
                    header.update(version='v6', kernel=int(t[7]), remnant=t[8] == '1', run_hard=t[9] == '1')
    if pt is not None:
        yield header, pt


# ------------------------------------------------- replica of deltar_first ---

def split_real(flat, r, mc, q, q0, hard, ratio, fac, g, kernel=0, run_hard=True, full=False):
    """deltar_first.f90 split_real, operation by operation. Returns
    k, target, remnant, screen (and with full=True m, Rs, D, mass)."""
    n = len(r)
    prob = np.zeros(n)
    target = np.zeros(n)
    sub = np.zeros(n)
    remnant = r.copy()
    extra = dict(m=np.zeros(n), Rs=np.zeros(n), D=0.0, mass=0.0)

    def out(scale=1.0):
        return (prob, target, remnant, scale, extra) if full else (prob, target, remnant, scale)

    if flat <= 0:
        return out()
    remnant[q <= q0] = 0.0
    if g <= 0:
        return out()
    for i in range(n):
        if r[i] <= 0 or q[i] <= q0:
            continue
        if not (fac[i] > 0 and math.isfinite(fac[i])):
            raise ValueError('invalid evolution factor')
        if kernel == 0:
            profile = 1.0 / (1.0 + (q[i] / hard) ** 2)
            native = min(1.0, math.sqrt(q[i] / hard))
            mm = r[i] + native * (min(ratio * r[i], max(mc[i], r[i] / ratio)) - r[i])
            target[i] = profile * r[i]
            sub[i] = profile * mm
        else:
            mm = max(0.0, mc[i])
            if kernel == 1:
                mm = min(mm, ratio * r[i])
            target[i] = min(r[i], ratio * mm)
            sub[i] = mm
        prob[i] = sub[i] * fac[i]
    extra['m'], extra['Rs'] = sub.copy(), target.copy()
    mass = 0.0
    for v in prob:
        mass += v
    extra['mass'] = mass
    if mass == 0:
        return out()
    scale = min(1.0, flat * g / mass)
    remnant = remnant - scale * target
    d = max(mass, flat * g)
    extra['D'] = d
    prob = prob / d
    if run_hard:
        target = target * fac / d
    else:
        target = prob + (target - sub) / d
    return out(scale)


def survival_above(cut, q, k):
    """deltar_first.f90 survival_above: q, k of shape (marks, sites)."""
    tot = np.where(q > cut, k, 0.0).sum(axis=0)
    return float(np.prod(np.maximum(0.0, 1.0 - tot)))


def compete(q, k):
    """deltar_first.f90 compete: q, k of shape (marks, sites)."""
    n = k.shape[1]
    if np.any(k < 0) or not np.all(np.isfinite(k)):
        raise ValueError('invalid proposal probability')
    remaining = 1.0 - k.sum(axis=0)
    empty = float(np.prod(np.maximum(0.0, remaining)))
    survive = np.zeros_like(k)
    idx = np.arange(n)
    for p, i in zip(*np.nonzero(k.T)):
        before = (q > q[i, p]) | ((q == q[i, p]) & (idx[None, :] < p))
        veto = np.where(before, k, 0.0).sum(axis=0)
        rem = np.maximum(0.0, 1.0 - veto)
        rem[p] = 1.0
        survive[i, p] = np.prod(rem)
    err = empty + float(np.sum(survive * k)) - 1.0
    if abs(err) > 1e-10:
        raise ValueError(f'first-step unitarity {err}')
    return survive, empty


def combine_first(born, base, ends, q, k, target, half_diff=0.0):
    """deltar_first.f90 combine_first (two lists), returns all pieces."""
    na, ny = k.shape
    last = (0, ends[0], ends[1])
    surv = np.zeros_like(k)
    h = np.zeros_like(k)
    empty, debit = [1.0, 1.0], [0.0, 0.0]
    for l in range(2):
        sl = slice(last[l], last[l + 1])
        surv[:, sl], empty[l] = compete(q[:, sl], k[:, sl])
        h[:, sl] = born * surv[:, sl] * (target[:, sl] - k[:, sl])
        debit[l] = float(h[:, sl].sum())
    w = np.zeros_like(k)
    w0 = 0.0
    A = [0.0, 0.0]
    for l in range(2):
        sl = slice(last[l], last[l + 1])
        A[l] = base - debit[1 - l] + (half_diff if l == 0 else -half_diff)
        w[:, sl] = 0.5 * (h[:, sl] + surv[:, sl] * k[:, sl] * A[l])
        w0 += 0.5 * empty[l] * A[l]
    return dict(w=w, w0=w0, h=h, surv=surv, empty=empty, debit=debit, A=A)


def list_of(row, ny):
    """List index (0/1) of each Poisson site."""
    lst = np.zeros(ny, int)
    lst[row.ends[0]:] = 1
    return lst


def scaled_fac(row, lam):
    """Running ratio evolved towards 1: alpha part at one loop, PDF part as a power."""
    rho = row.data['rho']
    fac = row.data['fac']
    with np.errstate(divide='ignore', invalid='ignore'):
        pdf = np.where(rho != 0, fac / rho, 1.0)
    alpha = 1.0 / (1.0 + lam * (1.0 / rho - 1.0))
    return alpha * pdf ** lam


def fac_slope(row):
    """d fac(lam)/d lam at lam = 0."""
    rho = row.data['rho']
    fac = row.data['fac']
    pdf = np.where(rho != 0, fac / rho, 1.0)
    with np.errstate(divide='ignore'):
        return (1.0 - 1.0 / rho) + np.log(pdf)


def evaluate(pt, row, hdr, lam=1.0):
    """Recompute every mode-3 quantity at coupling scale lam."""
    d = row.data
    nf, na, nx = pt.nfold, row.na, pt.naux
    kernel, run_hard, remnant = hdr.get('kernel', 0), hdr.get('run_hard', True), hdr.get('remnant', False)
    r, m, res = lam * d['r'], lam * d['m'], d['res']
    fac = d['fac'] if lam == 1.0 else scaled_fac(row, lam)
    born = row.born
    nlo = row.nlo if lam == 1.0 else born + lam * (row.nlo - born)
    k = np.zeros((nf, na))
    y = np.zeros((nf, na))
    fin = np.zeros((nf, na))
    scale = np.ones((nf, na))
    mk = np.zeros((nf, na))       # kernel m actually used (clamped C)
    rs = np.zeros((nf, na))       # singular target Rs (before the screen)
    dd = np.zeros((nf, na))       # D = max(mass, flat g) of the mark's (fold, leg)
    legs = np.unique(row.leg)
    for f in range(nf):
        for leg in legs:
            if f >= nx and pt.emitter[f] != leg:
                continue
            sel = np.nonzero(row.leg == leg)[0]
            if not np.any(row.rec[f, sel]):
                continue
            g = row.gleg.get((f, int(leg)), 0.0)
            k[f, sel], y[f, sel], fin[f, sel], s, ex = split_real(
                row.flat[f], r[f, sel], m[f, sel], res[f, sel], row.q0, pt.hard, hdr['ratio'], fac[f, sel], g,
                kernel, run_hard, full=True)
            scale[f, sel] = s
            mk[f, sel], rs[f, sel], dd[f, sel] = ex['m'], ex['Rs'], ex['D']
    qY, kY = res[nx:].T, k[nx:].T
    ends = row.ends
    fx = np.zeros((nf, 2, na))
    half_diff = 0.0
    base = nlo
    for f in range(nx):
        fd = fin[f].copy()
        if remnant:
            for a in range(na):
                if fin[f, a] == 0.0:
                    continue
                fx[f, 0, a] = fin[f, a] * survival_above(res[f, a], qY[:, :ends[0]], kY[:, :ends[0]])
                fx[f, 1, a] = fin[f, a] * survival_above(res[f, a], qY[:, ends[0]:], kY[:, ends[0]:])
                half_diff += 0.5 * (fx[f, 0, a] - fx[f, 1, a])
                fd[a] = 0.5 * (fx[f, 0, a] + fx[f, 1, a])
        else:
            fx[f, 0], fx[f, 1] = fin[f], fin[f]
        base = base - fd.sum()
    if hdr.get('version') == 'v6' and row.jb == 0 and row.allreal:
        base = 0.0
    out = combine_first(born, base, ends, qY, kY, y[nx:].T, half_diff)
    out.update(k=k, y=y, fin=fin, base=base, scale=scale, fac=fac, fx=fx, half_diff=half_diff,
               mk=mk, rs=rs, D=dd, fdep=0.5 * (fx[:, 0] + fx[:, 1]))
    return out


# --------------------------------------------------- first/second order ---

def coefficients(pt, row, hdr):
    """Analytic lam -> 0 coefficients W1, W2, H1, F1, W0_1 (see module doc)."""
    d = row.data
    nf, na, nx, ny = pt.nfold, row.na, pt.naux, pt.ny
    ratio, q0, hard = hdr['ratio'], row.q0, pt.hard
    kernel, run_hard = hdr.get('kernel', 0), hdr.get('run_hard', True)
    T1 = np.zeros((nf, na))
    K1 = np.zeros((nf, na))
    F1 = np.zeros((nf, na))
    for f in range(nf):
        for a in range(na):
            if not row.rec[f, a] or (f >= nx and pt.emitter[f] != row.leg[a]):
                continue
            r, m, q = d['r'][f, a], d['m'][f, a], d['res'][f, a]
            flat = row.flat[f]
            g = row.gleg.get((f, int(row.leg[a])), 0.0)
            if flat <= 0:
                F1[f, a] = r
                continue
            if q <= q0:
                continue
            if g <= 0 or r <= 0:
                F1[f, a] = r
                continue
            if kernel == 0:
                profile = 1.0 / (1.0 + (q / hard) ** 2)
                native = min(1.0, math.sqrt(q / hard))
                mm = r + native * (min(ratio * r, max(m, r / ratio)) - r)
                rs, mm = profile * r, profile * mm
            else:
                mm = max(0.0, m)
                if kernel == 1:
                    mm = min(mm, ratio * r)
                rs = min(r, ratio * mm)
            T1[f, a] = rs / (flat * g)
            K1[f, a] = mm / (flat * g)
            F1[f, a] = r - rs
    B = row.born
    H1 = B * (T1 - K1)
    W1 = 0.5 * B * T1
    lst = list_of(row, ny)
    res = d['res']
    phi = fac_slope(row)
    e1 = np.zeros((nf, na))
    for p in range(ny):
        f = nx + p
        same = np.nonzero(lst == lst[p])[0]
        for a in np.nonzero(K1[f])[0]:
            tot = 0.0
            for b in same:
                if b == p:
                    continue
                fb = nx + b
                before = (res[fb] > res[f, a]) | ((res[fb] == res[f, a]) & (b < p))
                tot += K1[fb][before].sum()
            e1[f, a] = tot
    sumF1 = F1[:nx].sum()
    debit1 = [H1[nx:][lst == l].sum() for l in (0, 1)]
    a1 = np.array([(row.nlo - B) - sumF1 - debit1[1 - l] for l in (0, 1)])
    a1m = a1[np.r_[np.zeros(nx, int), lst]][:, None]
    if run_hard:
        W2 = 0.5 * (B * T1 * (phi - e1) + K1 * a1m)
    else:
        W2 = 0.5 * (B * (K1 * phi - T1 * e1) + K1 * a1m)
    kappa = [K1[nx:][lst == l].sum() for l in (0, 1)]
    W0_1 = 0.5 * sum(a1[l] - B * kappa[l] for l in (0, 1))
    return dict(T1=T1, K1=K1, F1=F1, H1=H1, W1=W1, W2=W2, W0_1=W0_1, a1=a1, e1=e1)


# ------------------------------------------------------------- checks ----

def rel(a, b, scale):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b)), initial=0.0) / max(scale, 1e-300))


def native_lines(pt, row):
    """Rebuild r, C, C13, born and nlo of this row from the raw weight lines."""
    nf = pt.nfold
    r = np.zeros((nf, row.na))
    m = np.zeros((nf, row.na))
    m13 = np.zeros((nf, row.na))
    born = nlo = 0.0
    index = {(int(s), int(j)): a for a, (s, j) in enumerate(zip(row.sec, row.row))}
    types = {'X': set(), 'Y': set()}
    for itype, s, f, H, wgt, part in pt.lines:
        types['X' if f <= pt.naux else 'Y'].add(itype)
        if f <= pt.naux:
            for j, v in enumerate(part, 1):
                if pt.eto[s][j - 1] == row.ib:
                    nlo += v
                    if itype == 2:
                        born += v
        if not H:
            continue
        for j, v in enumerate(part, 1):
            a = index.get((s, j))
            if a is None:
                continue
            if itype == 1:
                r[f - 1, a] += v
            elif itype in (8, 9, 10, 13):
                m[f - 1, a] -= v
                if itype == 13:
                    m13[f - 1, a] -= v
    return dict(r=r, m=m, m13=m13, born=born, nlo=nlo, types=types)


CATS3 = ['born_fail', 'no_real', 'sub_cut', 'dead_zone', 'outside_g', 'mc_zero',
         'mc_negative', 'clamp_low', 'clamp_high', 'native', 'm_without_r']
# v6, kernel 1: one class per mark, in the order split_real decides
CATS6 = ['born_fail', 'sub_cut', 'floor', 'real_negative', 'C_without_R', 'outside_g',
         'C_negative', 'C_zero', 'target_clamp', 'native', 'kernel_clamp']


def categories(pt, row, hdr):
    """Which of the special branches each X fold and active Y mark takes (v3)."""
    d = row.data
    c = dict.fromkeys(CATS3, 0)
    for f in range(pt.nfold):
        for a in range(row.na):
            if not row.rec[f, a] or (f >= pt.naux and pt.emitter[f] != row.leg[a]):
                continue
            r, m, q, qr = d['r'][f, a], d['m'][f, a], d['res'][f, a], d['qraw'][f, a]
            if row.flat[f] <= 0:
                c['born_fail'] += 1
            elif r <= 0:
                c['no_real'] += 1
                c['m_without_r'] += int(m != 0)
            elif qr <= row.q0:
                c['sub_cut'] += 1
            elif q <= row.q0:
                c['dead_zone'] += 1
            elif d['g'][f, a] <= 0:
                c['outside_g'] += 1
            else:
                c['mc_zero'] += int(m == 0)
                c['mc_negative'] += int(m < 0)
                ratio = hdr['ratio']
                if m < r / ratio:
                    c['clamp_low'] += 1
                elif m > ratio * r:
                    c['clamp_high'] += 1
                else:
                    c['native'] += 1
    return c


def mark_classes(pt, row, hdr):
    """v6 class of every recorded, evaluated mark: (nfold, na) array of
    indices into CATS6, -1 where not evaluated (other legs at a site)."""
    d = row.data
    nx = pt.naux
    r, C, q = d['r'], d['m'], d['res']
    ratio, qcut = hdr['ratio'], hdr['qcut']
    act = row.rec.copy()
    act[nx:] &= row.leg[None, :] == pt.emitter[nx:, None]
    flat = np.nan_to_num(row.flat, nan=0.0)[:, None] * np.ones_like(r)
    g = row.gleg_matrix(pt)
    cls = np.full(r.shape, -1)
    conds = [flat <= 0, q <= qcut, q <= row.q0, r < 0, r == 0, g <= 0, C < 0, C == 0,
             C < r / ratio, C <= ratio * r, np.ones_like(act)]
    todo = act.copy()
    for i, cnd in enumerate(conds):
        hit = todo & cnd
        cls[hit] = i
        todo &= ~hit
    return cls


def lam_scan(pt, row, hdr, co, lams):
    """Residuals of W, h, S0 and W+F against the analytic coefficients."""
    nx = pt.naux
    act = np.zeros((pt.ny, row.na), bool)
    for p in range(pt.ny):
        act[p] = row.leg == pt.emitter[nx + p]
    W1, W2, H1 = co['W1'][nx:], co['W2'][nx:], co['H1'][nx:]
    scale = np.abs(W1) + np.abs(H1)
    flat = row.flat[nx:]
    g = row.data['g'][nx:]
    rY = row.data['r'][nx:]
    # resolved, projectable marks: below q0 (or in a dead zone) R is projected
    # onto the Born and lives in S0 through N_X, not in W + F
    resolved = act & (rY > 0) & (row.data['res'][nx:] > row.q0) & (g > 0) & (flat > 0)[:, None]
    rows = []
    for lam in lams:
        ev = evaluate(pt, row, hdr, lam)
        w, h = ev['w'].T, ev['h'].T
        rows.append(dict(
            lam=lam,
            sum_rule=abs(ev['w0'] + w.sum() - ev['base']) / max(abs(ev['base']), abs(row.born), 1e-300),
            w1=float(np.max(np.abs(w / lam - W1)) / max(scale.max(), 1e-300)),
            w2=float(np.max(np.abs(w - lam * W1 - lam ** 2 * W2)) / max(scale.max(), 1e-300)),
            h1=float(np.max(np.abs(h / lam - H1)) / max(scale.max(), 1e-300)),
            s0=abs(ev['w0'] - row.born - lam * co['W0_1']) / max(abs(row.born), 1e-300),
            neg_h=float(np.maximum(-h, 0).sum()), neg_w=float(np.maximum(-w, 0).sum()),
            abs_w=float(np.abs(w).sum()),
            neg_native=float(np.maximum(-(lam * (rY - row.data['m'][nx:])), 0)[act].sum()),
            neg_s0=max(-ev['w0'], 0.0),
            neg_f=float(np.maximum(-ev['fdep'][:nx], 0).sum()),
            wf=float(np.max(np.abs(np.where(resolved,
                                            2 * g * w * np.where(flat > 0, flat, 0)[:, None] / row.born
                                            + ev['fin'][nx:] - lam * rY, 0))) / max(np.abs(rY).max(), 1e-300)),
            screen_min=float(ev['scale'].min()),
        ))
    return rows


def order(rows, key, lo, hi):
    """Effective power of key(lam) between lam=lo and lam=hi."""
    a = next(r[key] for r in rows if r['lam'] == lo)
    b = next(r[key] for r in rows if r['lam'] == hi)
    if a == 0 or b == 0:
        return math.inf
    return math.log(b / a) / math.log(hi / lo)


def robust_order(rows, key, lo=2.0 ** -20, hi=2.0 ** -14, floor=1e-13):
    """order() on the (lo, hi) window, moved up in steps of 4 while the
    residual at its lower end is at the rounding floor (relative 1e-13)."""
    lams = {r['lam'] for r in rows}
    while hi * 4 in lams and next(r[key] for r in rows if r['lam'] == lo) < floor:
        lo, hi = lo * 4, hi * 4
    return order(rows, key, lo, hi)


def tail_power(res, lams=None, floor=1e-14):
    """Local power of a residual between the last two lam (going down) at
    which it is still above the rounding floor; res[j] belongs to 2^(-2j)."""
    lams = lams or [2.0 ** -j for j in range(0, 2 * len(res), 2)]
    pairs = [(a, b, la, lb) for a, b, la, lb in zip(res, res[1:], lams, lams[1:]) if a > floor and b > floor]
    if not pairs:
        return math.nan
    a, b, la, lb = pairs[-1]
    return math.log(a / b) / math.log(la / lb)


def _acc(s, key, v):
    s[key] = s.get(key, 0.0) + v


def analyse(path, limit=None, lams=None, keep_lines=True, scan=True):
    lams = lams or [2.0 ** -j for j in range(0, 31, 2)]
    summary = dict(points=0, rows=0, replay=0.0, native=0.0, sum_rule=0.0, cancel=0.0,
                   y_types=set(), x_types=set(), categories={}, empty_lists=0, empty_sites=0,
                   no_site_points=0, no_site_with_born=0, neg_h=0.0, abs_h=0.0, neg_w=0.0, abs_w=0.0, neg_w_where_h_neg=0.0,
                   neg_F=0.0, abs_F=0.0, neg_S0=0.0, abs_S0=0.0, neg_native=0.0, abs_native=0.0,
                   n_h=0, n_h_neg=0, n_w_neg=0, n_w_nz=0, n_W1_neg=0, n_H1_neg=0, n_H1=0,
                   neg_w_A_ge_B=0.0, neg_w_A_lt_0=0.0,
                   order_w1=[], order_w2=[], order_h1=[], order_s0=[], order_wf=[],
                   lam_neg=None, delta_A=[], survival=[], xest=[], yest=[], real_only_base=[], saturated=0,
                   v6=None, outliers={})
    neg_by_lam = None
    hdr = None
    for hdr, pt in parse(path, limit, keep_lines):
        v6 = hdr.get('version') == 'v6'
        if v6 and summary['v6'] is None:
            summary['v6'] = _v6_init()
        summary['points'] += 1
        if PROGRESS and summary['points'] % PROGRESS == 0:
            print(f"{path}: {summary['points']} points", file=sys.stderr, flush=True)
        if pt.ny == 0:
            summary['no_site_points'] += 1
            summary['no_site_with_born'] += int(any(r.born != 0 for r in pt.rows))
        for row in pt.rows:
            summary['rows'] += 1
            d = row.data
            nx = pt.naux
            # 1. replay at lam = 1 against the dumped production values
            ev = evaluate(pt, row, hdr, 1.0)
            norm = max(abs(row.born), abs(row.nlo), float(np.abs(d['r']).max(initial=0)), 1e-300)
            rp = max(rel(ev['k'][row.rec], d['k'][row.rec], 1.0),
                     rel(ev['y'][row.rec], d['y'][row.rec], 1.0),
                     rel(ev['fin'][row.rec], d['fin'][row.rec], norm),
                     rel(ev['k'][~row.rec], 0, 1.0) + rel(ev['fin'][~row.rec], 0, norm),
                     rel(ev['base'], row.base, norm), rel(ev['w0'], row.w0, norm),
                     rel(ev['w'].T, row.w, norm), rel(ev['h'].T, row.h, norm),
                     rel(ev['empty'], row.empty, 1.0), rel(ev['debit'], row.debit, norm),
                     rel(ev['half_diff'], row.half_diff, norm))
            if v6 and hdr['remnant']:
                rp = max(rp, rel(ev['fx'][:nx].transpose(0, 2, 1)[row.frec[:nx]],
                                 row.fx[:nx].transpose(0, 2, 1)[row.frec[:nx]], norm),
                         rel(ev['fx'][:nx].transpose(0, 2, 1)[~row.frec[:nx]], 0, norm))
            summary['replay'] = max(summary['replay'], rp)
            # 2. native lines: r, C (types 8,9,10,13 incl. G), born and nlo
            if keep_lines and pt.lines:
                nat = native_lines(pt, row)
                summary['native'] = max(summary['native'], rel(nat['r'], d['r'], norm),
                                        rel(nat['m'], d['m'], norm), rel(nat['m13'], d['m13'], norm),
                                        rel(nat['born'], row.born, norm), rel(nat['nlo'], row.nlo, norm))
                summary['x_types'] |= nat['types']['X']
                summary['y_types'] |= nat['types']['Y']
            # 3. sum rule and the algebraic B k cancellation before abs
            w, h, E, k, y = row.w.T, row.h.T, ev['surv'], d['k'][nx:].T, d['y'][nx:].T
            summary['sum_rule'] = max(summary['sum_rule'], abs(row.w0 + w.sum() - row.base) / norm)
            lst = list_of(row, pt.ny)
            Al = [row.base - row.debit[1] + row.half_diff, row.base - row.debit[0] - row.half_diff]
            A = np.array([Al[l] for l in lst])
            cancelled = 0.5 * E * (row.born * y + k * (A - row.born))
            big = float(np.max(row.born * E * k, initial=0.0))
            summary['cancel'] = max(summary['cancel'], rel(cancelled, w, max(big, 1e-300)))
            # 4. sign monitoring of every class, production coupling
            summary['n_h'] += int(np.count_nonzero(h))
            summary['n_h_neg'] += int(np.count_nonzero(h < 0))
            summary['n_w_neg'] += int(np.count_nonzero(w < 0))
            summary['n_w_nz'] += int(np.count_nonzero(w))
            summary['neg_h'] += float(np.maximum(-h, 0).sum())
            summary['abs_h'] += float(np.abs(h).sum())
            summary['neg_w'] += float(np.maximum(-w, 0).sum())
            summary['abs_w'] += float(np.abs(w).sum())
            summary['neg_w_where_h_neg'] += float(np.maximum(-w, 0)[h < 0].sum())
            # W < 0 needs k (A - B) < -B y <= 0, i.e. A = N_X - F_X - debit < B_X
            Ab = np.broadcast_to(A, w.shape)
            summary['neg_w_A_ge_B'] += float(np.maximum(-w, 0)[Ab >= row.born].sum())
            summary['neg_w_A_lt_0'] += float(np.maximum(-w, 0)[Ab < 0].sum())
            F = ev['fdep'][:nx] if v6 else d['fin'][:nx]
            summary['neg_F'] += float(np.maximum(-F, 0).sum())
            summary['abs_F'] += float(np.abs(F).sum())
            summary['neg_S0'] += max(-row.w0, 0.0)
            summary['abs_S0'] += abs(row.w0)
            act = np.array([[row.leg[a] == pt.emitter[nx + p] for a in range(row.na)] for p in range(pt.ny)],
                           bool).reshape(pt.ny, row.na)
            nat_h = (d['r'][nx:] - d['m'][nx:])[act]
            summary['neg_native'] += float(np.maximum(-nat_h, 0).sum())
            summary['abs_native'] += float(np.abs(nat_h).sum())
            summary['saturated'] += int(np.count_nonzero(ev['scale'] < 1))
            if row.jb == 0 and row.base != 0:
                summary['real_only_base'].append((pt.pid, row.base, row.born))
            # 5. coverage of the special branches and empty lists
            if not v6:
                for kk, v in categories(pt, row, hdr).items():
                    summary['categories'][kk] = summary['categories'].get(kk, 0) + v
            summary['empty_lists'] += (row.ends[0] == 0) + (row.ends[1] == row.ends[0])
            summary['empty_sites'] += int(np.count_nonzero(~(k > 0).any(axis=0)))
            # 6. coupling expansion with recomputed screen, survivals, debits
            co = coefficients(pt, row, hdr)
            W1, H1 = co['W1'][nx:], co['H1'][nx:]
            summary['n_W1_neg'] += int(np.count_nonzero(W1 < 0))
            summary['n_H1_neg'] += int(np.count_nonzero(H1 < 0))
            summary['n_H1'] += int(np.count_nonzero(H1))
            gm = row.gleg_matrix(pt)
            summary['xest'].append(float((co['T1'][:nx] * np.nan_to_num(row.flat[:nx])[:, None] * gm[:nx]).sum()))
            summary['yest'].append(float(co['W1'][nx:].sum()))
            if v6:
                _v6_row(summary['v6'], pt, row, hdr, ev, co, A, act, norm)
            if pt.ny == 0 or not scan:
                continue
            sc = lam_scan(pt, row, hdr, co, lams)
            if neg_by_lam is None:
                neg_by_lam = {r['lam']: dict(neg_h=0.0, neg_w=0.0, abs_w=0.0, neg_native=0.0, neg_s0=0.0, neg_f=0.0)
                              for r in sc}
            for r in sc:
                for kk in neg_by_lam[r['lam']]:
                    neg_by_lam[r['lam']][kk] += r[kk]
            for l in (0, 1):
                if row.born != 0:
                    summary['delta_A'].append(Al[l] / row.born - 1)
            resolvedY = act & (d['r'][nx:] > 0) & (d['res'][nx:] > row.q0) & (d['g'][nx:] > 0)
            summary['survival'].extend(E.T[resolvedY].tolist())
            lo, hi = 2.0 ** -20, 2.0 ** -14
            for key, name, e in [('w1', 'order_w1', 1), ('w2', 'order_w2', 3), ('h1', 'order_h1', 1),
                                 ('s0', 'order_s0', 2), ('wf', 'order_wf', 2)]:
                o = robust_order(sc, key, lo, hi)
                summary[name].append((o, next(r[key] for r in sc if r['lam'] == hi)))
                if abs(o - e) > 0.03:
                    summary['outliers'].setdefault(name, []).append(
                        (abs(o - e), pt.pid, row.ib, o, [r[key] for r in sc]))
    summary['lam_neg'] = neg_by_lam
    summary['header'] = hdr
    return summary


# ------------------------------------------------------------- v6 blocks ---

def _v6_init():
    return dict(
        marks={side: dict.fromkeys(CATS6, 0) for side in ('X', 'Y')},
        marks_total={'X': 0, 'Y': 0},
        mass={side: {} for side in ('X', 'Y')},
        m_over_C=[], crossed=0.0, crossed_rows=0, crossed_skipped=0, fx_replay=0.0,
        explicit=0.0, explicit_scale=0.0, bound_violations=0, n_w=0, n_w_neg=0, n_h=0, n_h_neg=0,
        n_nat=0, n_nat_neg=0, n_resY=0,
        screens=0, screens_saturated=0, screen_min=1.0,
        sums={}, debit_over_B=[], A_over_B=[], half_over_B=[], runA_over_B_negW=[],
        S0_over_B=[], f_supp=[], run_resolved=[], n_w_neg_run_lt=0, rows_nlo_le_0=0, lists_A_lt_0=0,
        n_w_neg_heavy=0, n_heavy=0, n_S0=0, n_S0_neg=0, n_F=0, n_F_neg=0, rows_born_pos=0,
        rows_neg_born=0, rows_allreal_zeroed=0)


def _v6_row(v, pt, row, hdr, ev, co, A, act, norm):
    """Accumulate the v6-specific pointwise statements of one Born row."""
    d = row.data
    nx, ny = pt.naux, pt.ny
    B = row.born
    ratio = hdr['ratio']
    sm = v['sums']
    cls = mark_classes(pt, row, hdr)
    for side, sl in (('X', slice(0, nx)), ('Y', slice(nx, None))):
        c = cls[sl]
        v['marks_total'][side] += int(np.count_nonzero(c >= 0))
        for i, name in enumerate(CATS6):
            sel = c == i
            v['marks'][side][name] += int(np.count_nonzero(sel))
            ms = v['mass'][side].setdefault(name, dict(r=0.0, C=0.0, m=0.0, Rs=0.0, F=0.0))
            ms['r'] += float(d['r'][sl][sel].sum())
            ms['C'] += float(d['m'][sl][sel].sum())
            ms['m'] += float(ev['mk'][sl][sel].sum())
            ms['Rs'] += float(ev['rs'][sl][sel].sum())
            ms['F'] += float(ev['fin'][sl][sel].sum())
    pos = (cls >= CATS6.index('target_clamp')) & (d['m'] > 0)
    if pos.any():
        v['m_over_C'].extend((ev['mk'][pos] / d['m'][pos]).tolist())
    # screen: one per (fold, leg) with a positive kernel mass
    for f in range(pt.nfold):
        for leg in np.unique(row.leg):
            if f >= nx and pt.emitter[f] != leg:
                continue
            sel = row.leg == leg
            if np.any(ev['mk'][f, sel] > 0):
                v['screens'] += 1
                s = float(ev['scale'][f, sel].min())
                v['screens_saturated'] += int(s < 1)
                v['screen_min'] = min(v['screen_min'], s)
    if B <= 0:
        v['rows_neg_born'] += int(B < 0)
        return
    v['rows_born_pos'] += 1
    v['rows_nlo_le_0'] += int(row.nlo <= 0)
    Al2 = [row.base - row.debit[1] + row.half_diff, row.base - row.debit[0] - row.half_diff]
    v['lists_A_lt_0'] += sum(int(a < 0) for a in Al2)
    # remnant: crossed identity A_l = N - F^(3-l) - debit_(3-l)
    if hdr['remnant']:
        F1, F2 = row.fx[:nx, 0].sum(), row.fx[:nx, 1].sum()
        if row.jb == 0 and row.allreal:
            v['rows_allreal_zeroed'] += 1
        else:
            A1 = row.base - row.debit[1] + row.half_diff
            A2 = row.base - row.debit[0] - row.half_diff
            e = max(abs(A1 - (row.nlo - F2 - row.debit[1])), abs(A2 - (row.nlo - F1 - row.debit[0])))
            v['crossed'] = max(v['crossed'], e / norm)
            v['crossed_rows'] += 1
        raw = float(d['fin'][:nx][row.frec[:nx]].sum())
        if raw != 0:
            v['f_supp'].append(0.5 * (F1 + F2) / raw)
        _acc(sm, 'F_raw', float(np.abs(d['fin'][:nx]).sum()))
        _acc(sm, 'F_dep', float(np.abs(ev['fdep'][:nx]).sum()))
        _acc(sm, 'F1_minus_F2', abs(F1 - F2))
    # explicit native cancellation at every Y mark of the emitter leg
    if ny:
        E = ev['surv']                          # (na, ny)
        mk, rs, D = ev['mk'][nx:].T, ev['rs'][nx:].T, ev['D'][nx:].T
        run = d['fac'][nx:].T
        sc = ev['scale'][nx:].T
        w, h = row.w.T, row.h.T
        with np.errstate(divide='ignore', invalid='ignore'):
            if hdr['run_hard']:
                lead = np.where(D > 0, 0.5 * E * B * rs * run / D, 0.0)
                rest = np.where(D > 0, 0.5 * E * mk * run * (A - B) / D, 0.0)
            else:
                lead = np.where(D > 0, 0.5 * E * B * rs / D, 0.0)
                rest = np.where(D > 0, 0.5 * E * mk * (run * A - B) / D, 0.0)
            born_part = np.where(D > 0, 0.5 * E * B * mk / D, 0.0)   # = -(Born-scaled subtraction in H*/2)
        v['explicit'] = max(v['explicit'], float(np.max(np.abs(w - lead - rest), initial=0.0)))
        v['explicit_scale'] = max(v['explicit_scale'], float(np.max(born_part + np.abs(lead), initial=0.0)))
        flat = row.flat[nx:]
        g = d['g'][nx:].T
        res = (act.T & (d['r'][nx:].T > 0) & (d['res'][nx:].T > row.q0) & (g > 0) & (flat > 0)[None, :])
        v['n_resY'] += int(res.sum())
        with np.errstate(divide='ignore', invalid='ignore'):
            unit = np.where(res, 0.5 * B / (np.where(flat > 0, flat, 1)[None, :] * np.where(g > 0, g, 1)), 0.0)
        nat = unit * (d['r'][nx:].T - d['m'][nx:].T)          # undamped native H at the same point
        v['n_nat'] += int(np.count_nonzero(res))
        v['n_nat_neg'] += int(np.count_nonzero(res & (nat < 0)))
        v['n_h'] += int(np.count_nonzero(res))
        v['n_h_neg'] += int(np.count_nonzero(res & (h < 0)))
        v['n_w'] += int(np.count_nonzero(res))
        v['n_w_neg'] += int(np.count_nonzero(res & (w < 0)))
        for name, arr in (('native', nat), ('hstar', 0.5 * h), ('W', w), ('lead', lead), ('rest', rest),
                          ('born_part', born_part)):
            _acc(sm, name + '_pos', float(np.maximum(arr, 0).sum()))
            _acc(sm, name + '_neg', float(np.maximum(-arr, 0).sum()))
        _acc(sm, 'W_all_pos', float(np.maximum(w, 0).sum()))
        _acc(sm, 'W_all_neg', float(np.maximum(-w, 0).sum()))
        neg = w < 0
        nw = np.maximum(-w, 0)
        Ab = np.broadcast_to(A, w.shape)
        _acc(sm, 'negW_A_lt_0', float(nw[Ab < 0].sum()))
        _acc(sm, 'negW_A_0_B', float(nw[(Ab >= 0) & (Ab < B)].sum()))
        _acc(sm, 'negW_A_ge_B', float(nw[Ab >= B].sum()))
        _acc(sm, 'negW_run_lt', float(nw[run < 1 - 1 / ratio].sum()))
        if row.nlo <= 0:
            _acc(sm, 'negW_nlo_le_0', float(nw.sum()))
            _acc(sm, 'S0_neg_nlo_le_0', max(-row.w0, 0.0))
        # incoming c/b real flavour below its forced-branching floor (q < floor)
        heavy = res & (d['floor'][nx:].T > d['res'][nx:].T)
        v['n_heavy'] += int(np.count_nonzero(heavy))
        v['n_w_neg_heavy'] += int(np.count_nonzero(heavy & neg))
        _acc(sm, 'negW_heavy', float(nw[heavy].sum()))
        v['n_w_neg_run_lt'] += int(np.count_nonzero(neg & (run < 1 - 1 / ratio)))
        v['run_resolved'].extend(run[res].tolist())
        if neg.any():
            runA = (run * A)[neg] / B
            v['runA_over_B_negW'].extend(runA.tolist())
            # kernel 1, run_hard F: W < 0 => run A < (1 - 1/ratio) B
            if hdr['kernel'] == 1 and not hdr['run_hard']:
                v['bound_violations'] += int(np.count_nonzero(runA >= 1 - 1 / ratio))
        _acc(sm, 'saturated_Y_marks', float(np.count_nonzero(res & (sc < 1))))
    for l in (0, 1):
        v['debit_over_B'].append(row.debit[l] / B)
    v['A_over_B'].extend([(row.base - row.debit[1] + row.half_diff) / B, (row.base - row.debit[0] - row.half_diff) / B])
    v['half_over_B'].append(row.half_diff / B)
    v['S0_over_B'].append(row.w0 / B)
    v['n_S0'] += 1
    v['n_S0_neg'] += int(row.w0 < 0)
    Fd = ev['fdep'][:nx]
    v['n_F'] += int(np.count_nonzero(Fd))
    v['n_F_neg'] += int(np.count_nonzero(Fd < 0))
    for name, val in (('S0', row.w0), ('F', None)):
        if name == 'S0':
            _acc(sm, 'S0_pos', max(val, 0.0))
            _acc(sm, 'S0_neg', max(-val, 0.0))
        else:
            _acc(sm, 'F_pos', float(np.maximum(Fd, 0).sum()))
            _acc(sm, 'F_neg', float(np.maximum(-Fd, 0).sum()))


def _gleg_matrix(self, pt):
    g = np.zeros((pt.nfold, self.na))
    for (f, leg), v in self.gleg.items():
        g[f, self.leg == leg] = v
    return g


Row.gleg_matrix = _gleg_matrix


def mirror_check(path, limit=None):
    """X folds against Y sites placed at the same radiation point."""
    worst = dict(points=0, pairs=0, r=0.0, m=0.0, m13=0.0, q=0.0, flat=0.0, g=0.0, fac=0.0, sum_rule=0.0,
                 resolved_pairs=0)
    hdr = None
    for hdr, pt in parse(path, limit, keep_lines=False):
        worst['points'] += 1
        nx = pt.naux
        for row in pt.rows:
            d = row.data
            worst['sum_rule'] = max(worst['sum_rule'], abs(row.w0 + row.w.sum() - row.base)
                                    / max(abs(row.base), abs(row.born), 1e-300))
            for p in range(pt.ny):
                f = nx + p
                src = [x for x in range(nx) if np.array_equal(pt.z[x], pt.z[f])]
                if len(src) != 1:
                    raise ValueError(f'mirror site {f} has {len(src)} X sources')
                x = src[0]
                v = pt.volume[x]
                # a Poisson site evaluates only the FKS sectors of its emitter leg
                act = row.leg == pt.emitter[f]
                worst['pairs'] += 1
                worst['other_legs_zero'] = worst.get('other_legs_zero', True) and not np.any(d['r'][f][~act])
                worst['resolved_pairs'] += int(np.count_nonzero(act & (d['r'][x] > 0) & (d['res'][x] > row.q0)))
                rx = max(float(np.abs(d['r'][x][act]).max(initial=0)), 1e-300)
                mx = max(float(np.abs(d['m'][x][act]).max(initial=0)), 1e-300)
                worst['r'] = max(worst['r'], rel(d['r'][f][act] * v, d['r'][x][act], rx))
                worst['r_over_b'] = max(worst.get('r_over_b', 0.0), rel(d['r'][f][act] / row.flat[f],
                                        d['r'][x][act] / row.flat[x], rx / abs(row.flat[x])))
                worst['m'] = max(worst['m'], rel(d['m'][f][act] * v, d['m'][x][act], mx))
                worst['m13'] = max(worst['m13'], rel(d['m13'][f][act] * v, d['m13'][x][act], mx))
                worst['q'] = max(worst['q'], rel(d['qraw'][f][act], d['qraw'][x][act],
                                                 max(d['qraw'][x][act].max(initial=0), 1)))
                worst['res'] = max(worst.get('res', 0.0), rel(d['res'][f][act], d['res'][x][act],
                                                              max(d['res'][x][act].max(initial=0), 1)))
                worst['fac'] = max(worst['fac'], rel(d['fac'][f][act], d['fac'][x][act], 1.0))
                rec = row.rec[f] & row.rec[x] & act
                if rec.any():
                    worst['flat'] = max(worst['flat'], rel(row.flat[f] * v, row.flat[x], abs(row.flat[x])))
                    worst['g'] = max(worst['g'], rel(d['g'][f][rec], d['g'][x][rec],
                                                     max(float(np.abs(d['g'][x][rec]).max()), 1e-300)))
    worst['header'] = hdr
    return worst


def singular_target(pt, row, hdr):
    """Unscreened Rs per (fold, mark) on the resolved support, vectorised."""
    d = row.data
    r, C, q = d['r'], d['m'], d['res']
    ratio = hdr['ratio']
    gm = row.gleg_matrix(pt)
    ok = row.rec & (r > 0) & (q > row.q0) & (gm > 0) & (np.nan_to_num(row.flat) > 0)[:, None]
    if hdr.get('kernel', 0) == 0:
        rs = r / (1.0 + (q / pt.hard) ** 2)
    else:
        m = np.maximum(0.0, C)
        if hdr.get('kernel') == 1:
            m = np.minimum(m, ratio * r)
        rs = np.minimum(r, ratio * m)
    return np.where(ok, rs, 0.0), ok, gm


def xy_estimates(path, limit=None, edges=(1, 3, 10, 30, 100, 300, 1e9)):
    """Leading-order integral of the singular target Rs over the proposal
    support, per MINT point: X folds (MINT weights) against both Poisson
    lists (sum of W1 = B Rs/(2 b g)), in total, per emitter leg and in bins
    of the resolution q. Equal expectations if the Poisson intensity is
    exactly g and X, Y share Jacobian and Born projection. Use
    integration-measure (imode 1) points: imode 2 draws cells from the
    unweighting envelope."""
    edges = np.asarray(edges, float)
    rows = []
    keys = None
    for hdr, pt in parse(path, limit, keep_lines=False):
        nx = pt.naux
        acc = {}
        for row in pt.rows:
            d = row.data
            rs, ok, gm = singular_target(pt, row, hdr)
            act = np.zeros_like(ok)
            act[:nx] = True
            act[nx:] = row.leg[None, :] == pt.emitter[nx:, None]
            with np.errstate(divide='ignore', invalid='ignore'):
                ys = np.where(ok & act, 0.5 * row.born * rs / (row.flat[:, None] * gm), 0.0)
            ys[:nx] = 0.0
            xs = rs.copy()
            xs[nx:] = 0.0
            qb = np.digitize(d['res'], edges) - 1
            for name, mask in [('all', np.ones_like(ok))] + \
                    [(f'leg{int(l)}', np.broadcast_to(row.leg == l, ok.shape)) for l in np.unique(row.leg)] + \
                    [(f'q[{edges[b]:g},{edges[b + 1]:g})', qb == b) for b in range(len(edges) - 1)]:
                a = acc.setdefault(name, [0.0, 0.0])
                a[0] += float(xs[mask].sum())
                a[1] += float(ys[mask].sum())
        rows.append(acc)
        keys = keys or list(acc)
    out = {}
    for k in keys:
        a = np.array([r.get(k, [0.0, 0.0]) for r in rows])
        dlt = a[:, 1] - a[:, 0]
        sd = dlt.std(ddof=1) / math.sqrt(len(a))
        out[k] = dict(points=len(a), x_mean=float(a[:, 0].mean()), y_mean=float(a[:, 1].mean()),
                      pull=float(dlt.mean() / sd) if sd > 0 else 0.0,
                      ratio=float(a[:, 1].mean() / a[:, 0].mean()) if a[:, 0].mean() else None)
    return out


AUDIT = ['s0', 's0_abs', 'w', 'w_abs', 'f', 'f_abs', 'born', 'nlo', 'mc_excess', 'mc_noreal',
         'hstar_neg', 'w_neg_hstar', 'empty_born', 'hstar']


def audit_classes(path):
    """Integrand-level class composition of one imode-2 run from
    first_audit.dat (vn acc f1/U f2/U first_norms(1:14)/U per MINT trial,
    rejects included). MINT draws trials with density proportional to U,
    so sums of x/U over all trials are exact ratios of integrals: the
    negative fractions before unweighting, independent of the envelope."""
    a = np.loadtxt(path, ndmin=2)
    tot = dict(zip(['f1', 'f2'] + AUDIT, a[:, 2:].sum(axis=0)))
    out = dict(trials=int(len(a)), accepted=int(a[:, 1].sum()))
    neg = 0.0
    for c in ('s0', 'w', 'f'):
        n = 0.5 * (tot[c + '_abs'] - tot[c])
        out[c] = dict(abs_share=tot[c + '_abs'] / tot['f1'], neg_fraction=n / tot[c + '_abs'] if tot[c + '_abs'] else 0.0)
        neg += n
    out['all'] = dict(neg_fraction=neg / tot['f1'], cost=(1 - 2 * neg / tot['f1']) ** -2,
                      closure=abs(tot['f1'] - tot['s0_abs'] - tot['w_abs'] - tot['f_abs']) / tot['f1'])
    # H*/2 alone (before the S origin is added) relative to |W|
    out['hstar_neg_over_w_abs'] = tot['hstar_neg'] / tot['w_abs']
    out['w_neg_where_hstar_neg_over_w_abs'] = tot['w_neg_hstar'] / tot['w_abs']
    return out


def extract(path, ids, out):
    """Copy the header and the records of the listed point ids."""
    ids, keep = set(ids), False
    with _open(path) as fh, gzip.open(out, 'wt') as fo:
        for line in fh:
            if line[0] == 'P':
                keep = int(line.split()[1]) in ids
            if line[0] == 'H' or keep:
                fo.write(line)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('dump', nargs='?')
    ap.add_argument('--mirror')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--json')
    ap.add_argument('--xy', action='store_true', help='only the X/Y leading-order R_s estimates')
    ap.add_argument('--extract', help='comma separated point ids to copy into --out')
    ap.add_argument('--out')
    ap.add_argument('--tables', nargs='+', help='summary.json [xy_imode1.json [audit_classes.json]]: markdown')
    ap.add_argument('--audit', help='first_audit.dat of the observed run: integrand-level classes (JSON)')
    ap.add_argument('--overview', help='evidence dir with <chan>/{summary,xy_imode1,audit_classes}.json: one markdown table')
    args = ap.parse_args(argv)
    if args.overview:
        print(overview(load_evidence(args.overview)), end='')
        return
    if args.tables:
        js = [json.loads(open(f).read()) if f and f != '-' else None for f in args.tables]
        s, xy, au = (js + [None, None])[:3]
        print(tables(s, xy, au), end='')
        return
    if args.audit:
        print(json.dumps(audit_classes(args.audit), indent=1))
        return
    if args.extract:
        extract(args.dump, [int(x) for x in args.extract.split(',')], args.out)
        return
    if args.xy:
        print(json.dumps(xy_estimates(args.dump, args.limit), indent=1))
        return
    s = analyse(args.dump, args.limit)
    out = report(s)
    if args.mirror:
        out['mirror'] = mirror_check(args.mirror, args.limit)
    text = json.dumps(out, indent=1, default=lambda o: sorted(o) if isinstance(o, set) else str(o))
    if args.json:
        open(args.json, 'w').write(text + '\n')
    print(text)


def stats(v):
    v = np.array([x for x in v if np.isfinite(x)])
    return dict(n=len(v), min=float(v.min()), median=float(np.median(v)), max=float(v.max())) if len(v) else {}


def report(s):
    x, y = np.array(s['xest']), np.array(s['yest'])
    out = {k: s[k] for k in ['points', 'rows', 'replay', 'native', 'sum_rule', 'cancel', 'x_types', 'y_types',
                             'categories', 'empty_lists', 'empty_sites', 'no_site_points', 'no_site_with_born', 'saturated',
                             'n_h', 'n_h_neg', 'n_w_neg', 'n_w_nz', 'n_W1_neg', 'n_H1', 'n_H1_neg', 'real_only_base',
                             'header']}
    out['negative_fraction'] = dict(
        h=s['neg_h'] / max(s['abs_h'], 1e-300), W=s['neg_w'] / max(s['abs_w'], 1e-300),
        W_where_h_negative=s['neg_w_where_h_neg'] / max(s['abs_w'], 1e-300),
        native_H_at_Y=s['neg_native'] / max(s['abs_native'], 1e-300),
        F=s['neg_F'] / max(s['abs_F'], 1e-300), S0=s['neg_S0'] / max(s['abs_S0'], 1e-300),
        all_classes=(s['neg_w'] + s['neg_F'] + s['neg_S0']) / max(s['abs_w'] + s['abs_F'] + s['abs_S0'], 1e-300))
    out['class_mass'] = dict(W=[s['abs_w'], s['neg_w']], F=[s['abs_F'], s['neg_F']], S0=[s['abs_S0'], s['neg_S0']])
    # shares of the negative W mass: A >= B is algebraically impossible
    out['negative_W_origin'] = dict(A_ge_B=s['neg_w_A_ge_B'] / max(s['neg_w'], 1e-300),
                                    A_lt_0=s['neg_w_A_lt_0'] / max(s['neg_w'], 1e-300))
    for k in ['order_w1', 'order_w2', 'order_h1', 'order_s0', 'order_wf']:
        out[k] = {'power': stats([a for a, b in s[k]]), 'size_at_2^-14': stats([b for a, b in s[k]])}
        ol = sorted(s['outliers'].get(k, []), reverse=True)
        out[k]['outside_0.03'] = len(ol)
        out[k]['worst'] = [dict(point=p, row=ib, power=o, residual_vs_lam=[float(f'{x:.3e}') for x in res])
                           for _, p, ib, o, res in ol[:3]]
    out['A_over_B_minus_1'] = stats(s['delta_A'])
    out['survival_resolved'] = stats(s['survival'])
    if s['lam_neg']:
        out['negatives_vs_lam'] = {f'{lam:.3e}': {k: v / lam for k, v in d.items()} for lam, d in
                                   sorted(s['lam_neg'].items(), reverse=True)}
    n = len(x)
    if n > 1:
        dlt = y - x
        # imode 2 draws MINT cells from the unweighting envelope (get_weighted_cell),
        # which biases the X-fold average but not the Poisson lists: NOT a test.
        # The unbiased comparison uses imode-1 points (--xy, xy_imode1.json).
        out['xy_imode2_envelope_biased'] = dict(x_mean=float(x.mean()), y_mean=float(y.mean()),
                                    pull=float(dlt.mean() / (dlt.std(ddof=1) / math.sqrt(n))))
    if s.get('v6'):
        v = s['v6']
        o = {k: v[k] for k in ['marks', 'marks_total', 'mass', 'crossed', 'crossed_rows', 'rows_allreal_zeroed',
                               'bound_violations', 'n_w', 'n_w_neg', 'n_h', 'n_h_neg', 'n_nat', 'n_nat_neg',
                               'screens', 'screens_saturated', 'screen_min', 'sums', 'n_S0', 'n_S0_neg',
                               'n_F', 'n_F_neg', 'rows_born_pos', 'rows_neg_born', 'n_w_neg_run_lt',
                               'rows_nlo_le_0', 'lists_A_lt_0', 'n_heavy', 'n_w_neg_heavy']}
        rr = np.array(v['run_resolved'])
        o['run_resolved'] = dict(stats(rr), n_lt=int(np.count_nonzero(rr < 1 - 1 / s['header']['ratio'])),
                                 q01=float(np.quantile(rr, 0.01)) if len(rr) else None,
                                 q99=float(np.quantile(rr, 0.99)) if len(rr) else None)
        o['explicit_cancel'] = v['explicit'] / max(v['explicit_scale'], 1e-300)
        o['m_over_C'] = stats(v['m_over_C'])
        o['m_over_C_lt1'] = int(np.count_nonzero(np.array(v['m_over_C']) < 1 - 1e-15))
        for k in ['debit_over_B', 'A_over_B', 'half_over_B', 'runA_over_B_negW', 'S0_over_B', 'f_supp']:
            o[k] = stats(v[k])
        out['v6'] = o
    return out


# ------------------------------------------------------------- tables ----

def _pct(a, b):
    return f'{100 * a / b:.3g}%' if b else 'n/a'


def _cnt(a, b):
    return f'{a} of {b}' + (f' ({_pct(a, b)})' if b else '')


def _g(x, p=3):
    return f'{x:.{p}g}' if isinstance(x, (int, float)) and math.isfinite(x) else str(x)


def tables(s, xy=None, audit=None):
    """Small markdown tables of one v6 summary (report() output with --mirror)."""
    v = s['v6']
    sm = v['sums']
    out = []
    h = s['header']
    out.append(f"settings: kernel {h['kernel']}, sudakov_remnant {h['remnant']}, run_hard {h['run_hard']}, "
               f"running {h['running']}, qcut {h['qcut']:g}, ratio {h['ratio']:g}, density {h['density']:g}, "
               f"imode {h['imode']}")
    out.append(f"points {s['points']}, Born rows {s['rows']} (B > 0: {v['rows_born_pos']}, B < 0: {v['rows_neg_born']}), "
               f"points without sites {s['no_site_points']}")
    out.append('\n**1. Replay and identities (max relative deviation)**\n')
    out.append('| check | value |\n|---|---|')
    out.append(f"| NumPy replica vs production k, y, F, F^(1), F^(2), base, half_diff, W, H*, S0, E0, debits | {_g(s['replay'], 2)} |")
    out.append(f"| r, C, C13, B, N rebuilt from the raw weight lines | {_g(s['native'], 2)} |")
    out.append(f"| sum rule S0 + sum W = N - sum F_dep | {_g(s['sum_rule'], 2)} |")
    out.append(f"| W = E[B y + k (A - B)]/2 (B k cancels before abs) | {_g(s['cancel'], 2)} |")
    out.append(f"| W = E/(2D)[B Rs + m (run A - B)] from native r, C (scale: max B E m/(2D)) | {_g(v['explicit_cancel'], 2)} |")
    out.append(f"| crossed: A_l = N - F^(3-l) - debit_(3-l), rows | {_g(v['crossed'], 2)} ({v['crossed_rows']} rows, "
               f"{v['rows_allreal_zeroed']} real-only rows with base 0 excluded) |")
    out.append('\n**2. Marks by branch of split_real (count of evaluated marks)**\n')
    out.append('| branch | X folds | Y sites (emitter leg) | share of F on X | what happens |\n|---|---|---|---|---|')
    fx = {n: v['mass']['X'].get(n, {}).get('F', 0.0) for n in CATS6}
    ftot = sum(abs(x) for x in fx.values())
    what = dict(born_fail='Born cut failed: all R to F (even below q0)', real_negative='R < 0: R to F (signed)',
                C_without_R='R = 0, C != 0: nothing (C only in N)', sub_cut='q <= qcut: projected on Born (F = 0)',
                floor='qcut < q <= q0 (c/b floor): projected', outside_g='g = 0: all R to F',
                C_negative='C < 0: m = 0, R to F', C_zero='C = 0 (MC dead zone): m = 0, R to F',
                target_clamp='0 < C < R/r: m = C, Rs = r C < R', native='R/r <= C <= r R: m = C, Rs = R',
                kernel_clamp='C > r R: m = r R < C, Rs = R')
    tx, ty = v['marks_total']['X'], v['marks_total']['Y']
    for name in CATS6:
        out.append(f"| {name} | {_cnt(v['marks']['X'][name], tx)} | {_cnt(v['marks']['Y'][name], ty)} | "
                   f"{_pct(fx[name], ftot)} | {what[name]} |")
    out.append(f"| total | {tx} | {ty} | {_g(ftot)} (raw, before the remnant weight) | |")
    my = v['mass']['Y']
    pos = [n for n in ('target_clamp', 'native', 'kernel_clamp')]
    Cp = sum(my[n]['C'] for n in pos if n in my)
    mm = sum(my[n]['m'] for n in pos if n in my)
    rr = sum(my[n]['r'] for n in CATS6[5:] if n in my)
    rs = sum(my[n]['Rs'] for n in pos if n in my)
    mc = v['m_over_C']
    out.append(f"\nY marks with C > 0 (resolved): sum m / sum C = {_g(mm / Cp if Cp else float('nan'))}; "
               f"m/C < 1 on {v['m_over_C_lt1']} of {mc.get('n', 0)} (X and Y), min m/C {_g(mc.get('min', float('nan')))}; "
               f"resolved Y real in Rs: sum Rs / sum R = {_g(rs / rr if rr else float('nan'))}")
    out.append(f"screens (fold, leg with m > 0): {_cnt(v['screens_saturated'], v['screens'])} saturated, "
               f"min d = {_g(v['screen_min'])}")
    out.append('\n**3. Same Y point, before abs: native R - C, H*, W (units of the Y estimator, B/(2 flat g))**\n')
    out.append('| quantity at resolved Y marks | negative marks | negative mass / abs mass |\n|---|---|---|')
    for name, n, lab in (('native', 'n_nat_neg', 'native undamped H = R - C'),
                         ('hstar', 'n_h_neg', 'H*/2 = B E (Rs - m)/(2D)'),
                         ('W', 'n_w_neg', 'W = H*/2 + E k A/2')):
        p, q = sm.get(name + '_pos', 0.0), sm.get(name + '_neg', 0.0)
        out.append(f"| {lab} | {_cnt(v[n], v['n_w'])} | {_g(q / (p + q) if p + q else float('nan'))} |")
    bp = sm.get('born_part_pos', 0.0)
    out.append(f"\ncancelled term sum B E m/(2D) = {_g(bp)}, against sum |W| = {_g(sm.get('W_pos', 0) + sm.get('W_neg', 0))}; "
               f"leading B E Rs/(2D): {_g(sm.get('lead_pos', 0))} (negative part {_g(sm.get('lead_neg', 0))}); "
               f"remainder E m (run A - B)/(2D): +{_g(sm.get('rest_pos', 0))} / -{_g(sm.get('rest_neg', 0))}")
    ra = v['runA_over_B_negW']
    out.append(f"W < 0 needs run A < (1 - 1/r) B: violations {v['bound_violations']}; run A/B at negative W: "
               f"median {_g(ra.get('median', float('nan')))}, max {_g(ra.get('max', float('nan')))} (n = {ra.get('n', 0)})")
    nw = sm.get('W_neg', 0.0)
    out.append(f"negative W mass at resolved Y marks by origin: A < 0 {_pct(sm.get('negW_A_lt_0', 0), nw)}, "
               f"0 <= A < B {_pct(sm.get('negW_A_0_B', 0), nw)}, A >= B {_pct(sm.get('negW_A_ge_B', 0), nw)}; "
               f"with run < 1 - 1/r: {_pct(sm.get('negW_run_lt', 0), nw)} ({_cnt(v['n_w_neg_run_lt'], v['n_w_neg'])} negative marks)")
    out.append(f"incoming c/b real below its shower floor (q < floor, kept resolved): {_cnt(v['n_heavy'], v['n_w'])} "
               f"resolved Y marks, {_cnt(v['n_w_neg_heavy'], v['n_w_neg'])} negative W marks, "
               f"{_pct(sm.get('negW_heavy', 0), nw)} of the negative W mass")
    out.append(f"Born rows with N <= 0: {_cnt(v['rows_nlo_le_0'], v['rows_born_pos'])}; lists with A_l < 0: "
               f"{_cnt(v['lists_A_lt_0'], 2 * v['rows_born_pos'])}; negative W mass on rows with N <= 0: "
               f"{_pct(sm.get('negW_nlo_le_0', 0), nw)}, negative S0 mass on them: "
               f"{_pct(sm.get('S0_neg_nlo_le_0', 0), sm.get('S0_neg', 0))}")
    rr = v['run_resolved']
    if rr.get('n'):
        out.append(f"running factor run at resolved Y marks: median {_g(rr['median'])}, 1% {_g(rr['q01'])}, 99% {_g(rr['q99'])}, "
                   f"min {_g(rr['min'])}, max {_g(rr['max'])}; run < 1 - 1/r on {_cnt(rr['n_lt'], rr['n'])}")
    out.append('\n**4. Debit, crossed remnant and S0 (per Born row with B > 0)**\n')
    out.append('| quantity | median | min | max |\n|---|---|---|---|')
    for k, lab in (('debit_over_B', 'debit_l / B'), ('A_over_B', 'A_l / B'), ('half_over_B', 'half_diff / B'),
                   ('f_supp', 'F_dep / F_raw (Sudakov weight of F)'), ('S0_over_B', 'S0 / B')):
        st = v[k]
        if st:
            out.append(f"| {lab} | {_g(st['median'])} | {_g(st['min'])} | {_g(st['max'])} |")
    out.append(f"\nF^(1) vs F^(2): sum |F^(1) - F^(2)| / sum |F_raw| = {_g(sm.get('F1_minus_F2', 0) / max(sm.get('F_raw', 0), 1e-300))}")
    out.append('\n**5. Classes at the physical coupling (all rows)**\n')
    cm = s['class_mass']
    tot_abs = sum(a for a, _ in cm.values())
    tot_neg = sum(b for _, b in cm.values())
    out.append('| class | negative entries | negative mass / abs mass | abs mass share |\n|---|---|---|---|')
    out.append(f"| S0 | {_cnt(v['n_S0_neg'], v['n_S0'])} rows | {_g(cm['S0'][1] / max(cm['S0'][0], 1e-300))} | {_pct(cm['S0'][0], tot_abs)} |")
    out.append(f"| W | {_cnt(s['n_w_neg'], s['n_w_nz'])} marks | {_g(cm['W'][1] / max(cm['W'][0], 1e-300))} | {_pct(cm['W'][0], tot_abs)} |")
    out.append(f"| F (deposited) | {_cnt(v['n_F_neg'], v['n_F'])} marks | {_g(cm['F'][1] / max(cm['F'][0], 1e-300))} | {_pct(cm['F'][0], tot_abs)} |")
    out.append(f"| all | | {_g(tot_neg / max(tot_abs, 1e-300))} | 100% |")
    out.append(f"\nnegative W mass from A < 0: {_g(s['negative_W_origin']['A_lt_0'])}, from A >= B: {_g(s['negative_W_origin']['A_ge_B'])}")
    out.append('(sums over the sampled imode-2 points, not divided by the envelope: composition of the sample)')
    if audit:
        out.append(f"\nintegrand level, first_audit.dat of the same run ({audit['trials']} trials, {audit['accepted']} accepted; "
                   f"ratios of integrals, before unweighting):\n")
        out.append('| class | share of abs integral | negative fraction |\n|---|---|---|')
        for c, lab in (('s0', 'S0'), ('w', 'W'), ('f', 'F')):
            out.append(f"| {lab} | {_pct(audit[c]['abs_share'], 1)} | {_g(audit[c]['neg_fraction'])} |")
        al = audit['all']
        out.append(f"| all | 100% | {_g(al['neg_fraction'])} (cost (1-2f)^-2 = {_g(al['cost'], 4)}) |")
        out.append(f"\nnegative H*/2 alone over abs W: {_g(audit['hstar_neg_over_w_abs'])}; negative W where H* < 0 over abs W: "
                   f"{_g(audit['w_neg_where_hstar_neg_over_w_abs'])}")
    out.append('\n**6. Coupling scaling at fixed Born and draws (power between lam = 2^-20 and 2^-14; window moved up by 4 while the residual is at the 1e-13 rounding floor)**\n')
    out.append('| residual | expected | min | median | max | rows off by > 0.03 |\n|---|---|---|---|---|---|')
    for k, e, lab in (('order_w1', 1, 'W/lam - W1'), ('order_h1', 1, 'H*/lam - H1'), ('order_w2', 3, 'W - lam W1 - lam^2 W2'),
                      ('order_s0', 2, 'S0 - B - lam W0_1'), ('order_wf', 2, '2 g W flat/B + F - lam R (resolved Y)')):
        p = s[k]['power']
        if p:
            out.append(f"| {lab} | {e} | {p['min']:.4f} | {p['median']:.4f} | {p['max']:.4f} | "
                       f"{s[k].get('outside_0.03', 'n/a')} of {p['n']} |")
    for k, e, lab in (('order_w1', 1, 'W/lam - W1'), ('order_h1', 1, 'H*/lam - H1'), ('order_w2', 3, 'W - lam W1 - lam^2 W2'),
                      ('order_s0', 2, 'S0 - B - lam W0_1'), ('order_wf', 2, '2 g W flat/B + F - lam R')):
        for w in s[k].get('worst', []):
            r = w['residual_vs_lam']
            out.append(f"\noff by > 0.03: {lab} at point {w['point']} row {w['row']}: window power {w['power']:.4f}, "
                       f"local power at the last two lam above 1e-14: {tail_power(r):.4f} "
                       f"(residual at lam = 1, 2^-10, 2^-20: {_g(r[0])}, {_g(r[5])}, {_g(r[10])})")
    out.append(f"\nY marks with H1 < 0: {_cnt(s['n_H1_neg'], s['n_H1'])}; with W1 < 0: {s['n_W1_neg']}")
    nl = s.get('negatives_vs_lam')
    if nl:
        out.append('\n| lam | neg(H*)/lam | neg(W)/lam | neg(S0)/lam | neg(F)/lam |\n|---|---|---|---|---|')
        for j, (lam, d) in enumerate(nl.items()):
            if j in (0, 1, 2, 5, 10, len(nl) - 1):
                out.append(f"| {float(lam):.3g} | {_g(d['neg_h'])} | {_g(d['neg_w'])} | {_g(d.get('neg_s0', 0))} | {_g(d.get('neg_f', 0))} |")
    mi = s.get('mirror')
    out.append('\n**7. X and Y evaluate the same real**\n')
    if mi:
        out.append(f"mirror (Y sites on the X points): {mi['pairs']} pairs ({mi['resolved_pairs']} resolved marks); max rel. "
                   f"r vol {_g(mi['r'], 2)}, r/flat {_g(mi['r_over_b'], 2)}, C {_g(mi['m'], 2)}, C13 {_g(mi['m13'], 2)}, "
                   f"q {_g(mi['q'], 2)}, g {_g(mi['g'], 2)}, run {_g(mi['fac'], 2)}, flat vol {_g(mi['flat'], 2)}; "
                   f"other legs zero: {mi.get('other_legs_zero')}")
    if xy:
        out.append('\n| imode-1 points: int Rs | points | X | Y | Y/X | pull |\n|---|---|---|---|---|---|')
        for k, e in xy.items():
            out.append(f"| {k} | {e['points']} | {_g(e['x_mean'], 4)} | {_g(e['y_mean'], 4)} | "
                       f"{_g(e['ratio'], 4) if e['ratio'] is not None else 'n/a'} | {e['pull']:+.2f} |")
    return '\n'.join(out) + '\n'


ORDER = ['top', 'dy', 'higgs', 'jet']


def load_evidence(root):
    """{chan: (summary, xy or None, audit)} for the channel dirs under root, in ORDER."""
    root = Path(root)
    names = sorted((p.name for p in root.iterdir() if (p / 'summary.json').exists()),
                   key=lambda n: (ORDER.index(n) if n in ORDER else len(ORDER), n))
    load = lambda p: json.loads(p.read_text()) if p.exists() else None   # noqa: E731
    return {n: (load(root / n / 'summary.json'), load(root / n / 'xy_imode1.json'), load(root / n / 'audit_classes.json'))
            for n in names}


def overview(chans):
    """One cross-channel markdown table; chans = {name: (summary, xy or None, audit)}."""
    names = list(chans)
    rows = []

    def row(label, f):
        cells = []
        for n in names:
            try:
                cells.append(f(*chans[n]))
            except (KeyError, TypeError, ZeroDivisionError):
                cells.append('n/a')
        rows.append(f"| {label} | " + ' | '.join(cells) + ' |')

    def neg(name):
        def f(s, x, a):
            sm = s['v6']['sums']
            p, q = sm.get(name + '_pos', 0.0), sm.get(name + '_neg', 0.0)
            return _g(q / (p + q))
        return f

    def pw(k, e):
        def f(s, x, a):
            p = s[k]['power']
            return f"{p['median']:.4f} ({s[k]['outside_0.03']})"
        return f

    row('events accepted / imode-2 trials', lambda s, x, a: f"{a['accepted']} / {a['trials']}")
    row('points (without sites)', lambda s, x, a: f"{s['points']} ({s['no_site_points']})")
    row('Born rows with B > 0', lambda s, x, a: str(s['v6']['rows_born_pos']))
    row('replay / sum rule / crossed (max rel.)', lambda s, x, a: f"{_g(s['replay'], 1)} / {_g(s['sum_rule'], 1)} / {_g(s['v6']['crossed'], 1)}")
    row('explicit cancellation W = E/(2D)[B Rs + m(run A - B)]', lambda s, x, a: _g(s['v6']['explicit_cancel'], 2))
    row('X marks: C = 0 (dead zone) / target clamp / native / kernel clamp',
        lambda s, x, a: ' / '.join(_pct(s['v6']['marks']['X'][k], s['v6']['marks_total']['X'])
                                   for k in ('C_zero', 'target_clamp', 'native', 'kernel_clamp')))
    row('resolved Y marks', lambda s, x, a: str(s['v6']['n_w']))
    row('negative at the same Y marks: R - C / H* / W', lambda s, x, a: ' / '.join(
        _pct(s['v6'][k], s['v6']['n_w']) for k in ('n_nat_neg', 'n_h_neg', 'n_w_neg')))
    row('negative mass fraction there: R - C / H* / W', lambda s, x, a: ' / '.join(
        neg(k)(s, x, a) for k in ('native', 'hstar', 'W')))
    row('Y marks with W1 < 0 / with H1 < 0', lambda s, x, a: f"{s['n_W1_neg']} / {_cnt(s['n_H1_neg'], s['n_H1'])}")
    row('negative W mass (resolved Y): A < 0 / 0 <= A < B / A >= B; with run < 1 - 1/r', lambda s, x, a: ' / '.join(
        _pct(s['v6']['sums'].get(k, 0.0), s['v6']['sums']['W_neg']) for k in ('negW_A_lt_0', 'negW_A_0_B', 'negW_A_ge_B'))
        + '; ' + _pct(s['v6']['sums'].get('negW_run_lt', 0.0), s['v6']['sums']['W_neg']))
    row('rows with N <= 0; lists with A_l < 0', lambda s, x, a: f"{s['v6']['rows_nlo_le_0']}; {s['v6']['lists_A_lt_0']}")
    def mc(s, x, a):
        my = s['v6']['mass']['Y']
        pos = ('target_clamp', 'native', 'kernel_clamp')
        return (f"{_g(sum(my[n]['m'] for n in pos) / sum(my[n]['C'] for n in pos), 4)}; "
                f"{_cnt(s['v6']['m_over_C_lt1'], s['v6']['m_over_C']['n'])}")
    row('Y marks with C > 0: sum m / sum C; marks with m/C < 1 (X and Y)', mc)
    row('screens saturated', lambda s, x, a: f"{_cnt(s['v6']['screens_saturated'], s['v6']['screens'])}, min d {_g(s['v6']['screen_min'])}")
    row('F_dep / F_raw median; sum abs(F1 - F2) / sum abs(F_raw)', lambda s, x, a: f"{_g(s['v6']['f_supp']['median'])}; "
        f"{_g(s['v6']['sums']['F1_minus_F2'] / s['v6']['sums']['F_raw'])}")
    row('S0 / B median', lambda s, x, a: _g(s['v6']['S0_over_B']['median']))
    row('integrand level neg. fraction S0 / W / F', lambda s, x, a: ' / '.join(_g(a[c]['neg_fraction'], 2) for c in ('s0', 'w', 'f')))
    row('integrand level share S0 / W / F', lambda s, x, a: ' / '.join(_pct(a[c]['abs_share'], 1) for c in ('s0', 'w', 'f')))
    row('integrand level all classes: neg. fraction (cost)', lambda s, x, a: f"{_g(a['all']['neg_fraction'], 3)} ({_g(a['all']['cost'], 4)})")
    row('negative H*/2 alone over abs W (integrand level)', lambda s, x, a: _g(a['hstar_neg_over_w_abs']))
    for k, e, lab in (('order_w1', 1, 'W/lam - W1'), ('order_h1', 1, 'H*/lam - H1'), ('order_w2', 3, 'W - lam W1 - lam^2 W2'),
                      ('order_s0', 2, 'S0 - B - lam W0_1'), ('order_wf', 2, '2 g W flat/B + F - lam R')):
        row(f"power of {lab} (expected {e}): median (rows off > 0.03)", pw(k, e))
    row('neg(W)/lam at lam = 2^-10; neg(H*)/lam there', lambda s, x, a: (lambda d: f"{_g(d['neg_w'])}; {_g(d['neg_h'])}")(
        s['negatives_vs_lam']['9.766e-04']))
    row('mirror max rel. r/flat, C (pairs)', lambda s, x, a: f"{_g(s['mirror']['r_over_b'], 2)}, {_g(s['mirror']['m'], 2)} ({s['mirror']['pairs']})")
    row('X/Y imode-1, all legs: Y/X (pull)', lambda s, x, a: f"{_g(x['all']['ratio'], 4)} ({x['all']['pull']:+.2f})")
    return ('| quantity | ' + ' | '.join(names) + ' |\n|---|' + '---|' * len(names) + '\n' + '\n'.join(rows) + '\n')


if __name__ == '__main__':
    sys.exit(main())

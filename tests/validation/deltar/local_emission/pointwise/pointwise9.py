"""Pointwise Eq. (49) analysis of the v9 live Template (instrument9.py dumps).

v9 = MadGraph7 HEAD e5d753a9ea plus the uncommitted Template of 2026-12-16
22:46 UTC (deltar_local.f 33855709..., deltar_first.f90 a7c402bd...), with
three optional mode-3 controls on top of the v6 arithmetic (pointwise.py):

ordered (deltar_ordered T): the raw hard complement F_a of every X fold mark
  is debited only from the empty event and from first emissions at or below
  its scale q_a; the credited F is (F^(1)+F^(2))/2 as before. In combine_first
  the S part of the radiative weight of a mark at scale q of list l becomes
      A(q) = N - debit_(3-l) - sum_{a: q_a >= q} F_a + sharing_(3-l)
  (identity checked here), and the empty weight uses A0 = N - debit - sum F.
shared (deltar_shared = rho > 0): for every coloured leg l the subtracted
  real u = (R - C_FKS) - F of a fold or site is shared with weight
  a = g_l/(g_l + rho): the X estimate sum_X a u is removed from N
  (shift) and replaced by the Campbell estimate on the sites of the OTHER
  list, sum_p deposit a u / g_l. The draw's signed sum moves by
  moved = shift + (shared1 + shared2)/2 (zero mean).
fsr_ptmin (> 0, ordering 1): marks of massive-triplet FSR gluon sectors with
  Pythia pTorig below it get res = 0: no hazard, no H*, no F; R and C stay in
  N (Born projected).

W = [h + S k (A_l + O_mark)]/2 with h = B S (target - k), O = ordered offset.
Explicit cancellation (kernel 1, run_hard F):
      W = S/(2D) [B Rs + m (run A_mark - B)],      A_mark = B + O(lam).

Checks (all from the dump; nothing here edits code):
  replay    the replica reproduces base, half_diff, shift, shared, debits,
            empties, w0, the ordered offsets, h and W at every mark
  identity  W = S/(2D)[B Rs + m (run A_mark - B)] at every resolved mark;
            ordered: A_mark = N + shift + shared_(3-l) - debit_(3-l)
            - sum_{q_a >= q} F_a explicitly
  scan      coupling expansion lam -> 0 of the whole replica (r, C, N - B,
            R - C_FKS -> lam x, running towards 1): W/lam -> W1 = B T1/2 >= 0
            with residual power 1, neg(W)/lam -> 0, h/lam -> H1, S0 -> B
  same draws counterfactuals (ordered on/off, sharing on/off where the dump
            holds site S records) of all negative masses
  sharing   per point X estimate vs site estimate of int a u (zero mean of
            moved, per leg), mirror: site S records = X S records
  band      fsr_ptmin marks: count, R mass, W = F = 0 there

Run: python3 pointwise9.py <dump> [--mirror <mirror dump>] [--scan N] [--json out]
     python3 pointwise9.py --overview <evidence/v9 dir>
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

for _v in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ.setdefault(_v, '1')
import numpy as np  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pointwise as pw  # noqa: E402

SHARE_TYPES = (1, 4, 5, 6, 8, 9, 10, 12, 13)


# ------------------------------------------------------------- parsing ---

def parse(path, limit=None):
    """Yield (header, Point) of a v9 dump. Rows carry the v6 fields plus
    shift, shared, no_em, moved and oem (ny, na); points carry g[(f, leg)]."""
    header = None
    pt = None
    with pw._open(path) as fh:
        for line in fh:
            tag = line[0]
            if tag == 'R':
                t = line.split()
                row = pt.rows[int(t[1]) - 1]
                f, a = int(t[2]) - 1, int(t[3]) - 1
                row.rec[f, a] = True
                for name, v in zip(pw.RFIELDS, t[4:]):
                    row.data[name][f, a] = float(v)
                row.flat[f] = row.data['flat'][f, a]
                row.gleg[(f, int(row.leg[a]))] = row.data['g'][f, a]
            elif tag == 'L':
                t = line.split()
                n = int(t[6])
                pt.lines.append((int(t[2]), int(t[3]), int(t[4]), int(t[5]), float(t[7]),
                                 np.array([float(x) for x in t[8:8 + n]])))
            elif tag == 'W':
                t = line.split()
                row = pt.rows[int(t[1]) - 1]
                p, a = int(t[2]) - 1, int(t[3]) - 1
                row.w[p, a], row.h[p, a], row.oem[p, a] = float(t[4]), float(t[5]), float(t[6])
                row.wrec[p, a] = True
            elif tag == 'D':
                t = line.split()
                row = pt.rows[int(t[1]) - 1]
                f, a = int(t[2]) - 1, int(t[3]) - 1
                row.fx[f, :, a] = float(t[4]), float(t[5])
                row.frec[f, a] = True
            elif tag == 'G':
                t = line.split()
                pt.g[(int(t[1]) - 1, int(t[2]))] = float(t[3])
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
                row = pw.Row(ib, na, int(t[3]), float(t[4]), float(t[5]), float(t[6]))
                row.allreal = t[7] == '1'
                row.sec, row.row, row.leg, row.ij = (np.zeros(na, int) for _ in range(4))
                row.data = {n: np.zeros((pt.nfold, na)) for n in pw.RFIELDS}
                row.data['fac'][:] = 1.0
                row.data['rho'][:] = 1.0
                row.rec = np.zeros((pt.nfold, na), bool)
                row.flat = np.full(pt.nfold, np.nan)
                row.gleg = {}
                row.fx = np.zeros((pt.nfold, 2, na))
                row.frec = np.zeros((pt.nfold, na), bool)
                row.w = np.zeros((pt.ny, na))
                row.h = np.zeros((pt.ny, na))
                row.oem = np.zeros((pt.ny, na))
                row.wrec = np.zeros((pt.ny, na), bool)
                pt.rows.append(row)
            elif tag == 'C':
                t = line.split()
                row = pt.rows[int(t[1]) - 1]
                row.ends = (int(t[2]), int(t[3]))
                v = [float(x) for x in t[4:]]
                row.base, row.w0, row.empty, row.debit = v[0], v[1], (v[2], v[3]), (v[4], v[5])
                row.half_diff, row.shift, row.shared = v[6], v[7], (v[8], v[9])
                row.no_em, row.moved = v[10], v[11]
            elif tag == 'E':
                t = [int(x) for x in line.split()[1:]]
                pt.eto[t[0]] = np.array(t[2:2 + t[1]])
            elif tag == 'P':
                if pt is not None:
                    yield header, pt
                    if limit is not None and pt.pid >= limit:
                        return
                t = line.split()
                pt = pw.Point(*map(int, t[1:7]), float(t[7]), float(t[8]))
                pt.emitter = np.zeros(pt.nfold, int)
                pt.volume = np.zeros(pt.nfold)
                pt.z = np.zeros((pt.nfold, 3))
                pt.g = {}
            elif tag == 'H':
                t = line.split()
                header = dict(imode=int(t[1]), mirror=int(t[2]), qcut=float(t[3]), ratio=float(t[4]),
                              density=float(t[5]), running=float(t[6]) != 0, version='v9',
                              kernel=int(t[7]), remnant=t[8] == '1', run_hard=t[9] == '1',
                              screen=int(t[10]), pt0=float(t[11]), project=t[12] == '1',
                              dipoles=t[13] == '1', pdf=t[14] == '1', ordering=int(t[15]),
                              shared=float(t[16]), ordered=t[17] == '1', fsr_ptmin=float(t[18]))
    if pt is not None:
        yield header, pt


def rmc_of(pt, row):
    """R - C_FKS (types 1, 4-6, 8-10, 12, 13; MC and G cancel) per (fold, leg)
    of this Born flavour row, from the raw weight lines."""
    nleg = int(max([k[1] for k in pt.g] + [int(row.leg.max(initial=0))])) + 1
    out = np.zeros((pt.nfold, nleg))
    leg_of = {int(s): int(l) for s, l in zip(row.sec, row.leg)}
    for itype, s, f, H, wgt, part in pt.lines:
        if itype not in SHARE_TYPES:
            continue
        sel = pt.eto[s] == row.ib
        if not np.any(sel):
            continue
        if s not in leg_of:
            raise ValueError(f'sector {s} has no mark in row {row.ib}')
        out[f - 1, leg_of[s]] += part[sel].sum()
    return out


# ------------------------------------------------------------- replica ---

def evaluate(pt, row, hdr, lam=1.0, ordered=None, shared=None, rmc=None):
    """The v9 local_combine for one Born row at coupling scale lam.
    ordered/shared override the dump's configuration (same draws)."""
    if hdr['screen'] != 1 or hdr['pt0'] != 0 or hdr['project'] or hdr['kernel'] == 0:
        raise ValueError('replica covers screen 1, pt0 0, project F, kernel 1/2')
    ordered = hdr['ordered'] if ordered is None else ordered
    rho = hdr['shared'] if shared is None else shared
    d = row.data
    nf, na, nx = pt.nfold, row.na, pt.naux
    r, m, res = lam * d['r'], lam * d['m'], d['res']
    fac = d['fac'] if lam == 1.0 else pw.scaled_fac(row, lam)
    born = row.born
    nlo = row.nlo if lam == 1.0 else born + lam * (row.nlo - born)
    k = np.zeros((nf, na))
    y = np.zeros((nf, na))
    fin = np.zeros((nf, na))
    mk = np.zeros((nf, na))
    rs = np.zeros((nf, na))
    dd = np.zeros((nf, na))
    fsite = {}
    for f in range(nf):
        for leg in np.unique(row.leg):
            if f >= nx and pt.emitter[f] != leg:
                continue
            sel = np.nonzero(row.leg == leg)[0]
            if not np.any(row.rec[f, sel]):
                continue
            g = row.gleg.get((f, int(leg)), 0.0)
            k[f, sel], y[f, sel], fin[f, sel], s, ex = pw.split_real(
                row.flat[f], r[f, sel], m[f, sel], res[f, sel], row.q0, pt.hard, hdr['ratio'], fac[f, sel], g,
                hdr['kernel'], hdr['run_hard'], full=True)
            mk[f, sel], rs[f, sel], dd[f, sel] = ex['m'], ex['Rs'], ex['D']
            fsite[(f, int(leg))] = float(fin[f, sel].sum())
    qY, kY = res[nx:].T, k[nx:].T
    ends = row.ends
    half_diff = 0.0
    base = nlo
    no_em = 0.0
    oem = np.zeros((na, pt.ny))
    fdep = fin.copy()
    for f in range(nx):
        for a in range(na):
            if fin[f, a] == 0.0 or not hdr['remnant']:
                continue
            f1 = fin[f, a] * pw.survival_above(res[f, a], qY[:, :ends[0]], kY[:, :ends[0]])
            f2 = fin[f, a] * pw.survival_above(res[f, a], qY[:, ends[0]:], kY[:, ends[0]:])
            cred = 0.5 * (f1 + f2)
            if ordered:
                no_em += cred - fin[f, a]
                oem += np.where(qY <= res[f, a], cred - fin[f, a], cred)
            else:
                half_diff += 0.5 * (f1 - f2)
            fdep[f, a] = cred
        base = base - fdep[f].sum()
    if row.jb == 0 and row.allreal:
        base = 0.0
    shift, sh = 0.0, [0.0, 0.0]
    if rho > 0 and row.jb != 0 and born > 0:
        if rmc is None:
            rmc = rmc_of(pt, row)
        for (f, lg), gl in pt.g.items():
            if f >= nx and pt.emitter[f] != lg:
                continue
            if not gl > 0:
                continue
            bal = gl / (gl + rho)
            u = lam * rmc[f, lg] - fsite.get((f, lg), 0.0)
            if f < nx:
                shift -= bal * u
            else:
                sh[0 if f - nx < ends[0] else 1] += pt.deposit * bal * u / gl
        base += shift + 0.5 * (sh[0] + sh[1])
        half_diff += 0.5 * (sh[1] - sh[0])
    out = combine(born, base, ends, qY, kY, y[nx:].T, half_diff, oem if ordered else None, no_em)
    out.update(k=k, y=y, fin=fin, fdep=fdep, base=base, half_diff=half_diff, shift=shift, shared=tuple(sh),
               no_em=no_em, oem=oem, mk=mk, rs=rs, D=dd, fac=fac, moved=shift + 0.5 * (sh[0] + sh[1]))
    return out


def combine(born, base, ends, q, k, target, half_diff, oem, no_em):
    """deltar_first.f90 combine_first with the optional ordered debit."""
    last = (0, ends[0], ends[1])
    surv = np.zeros_like(k)
    h = np.zeros_like(k)
    empty, debit = [1.0, 1.0], [0.0, 0.0]
    for l in range(2):
        sl = slice(last[l], last[l + 1])
        surv[:, sl], empty[l] = pw.compete(q[:, sl], k[:, sl])
        h[:, sl] = born * surv[:, sl] * (target[:, sl] - k[:, sl])
        debit[l] = float(h[:, sl].sum())
    w = np.zeros_like(k)
    amark = np.zeros_like(k)
    w0 = 0.0
    A = [0.0, 0.0]
    for l in range(2):
        sl = slice(last[l], last[l + 1])
        A[l] = base - debit[1 - l] + (half_diff if l == 0 else -half_diff)
        amark[:, sl] = A[l] + (oem[:, sl] if oem is not None else 0.0)
        w[:, sl] = 0.5 * (h[:, sl] + surv[:, sl] * k[:, sl] * amark[:, sl])
        w0 += 0.5 * empty[l] * (A[l] + (no_em if oem is not None else 0.0))
    err = abs(w0 + w.sum() - base)
    if err > 1e-10 * max(abs(born), abs(base), np.abs(w).sum(), np.abs(h).sum(), abs(w0), 1e-300):
        raise ValueError(f'first-emission sum rule {err}')
    return dict(w=w, w0=w0, h=h, surv=surv, empty=empty, debit=debit, A=A, amark=amark)


# -------------------------------------------------------------- checks ---

def active_marks(pt, row):
    """(ny, na) mask of marks evaluated at each Poisson site."""
    return row.leg[None, :] == pt.emitter[pt.naux:, None]


def band_marks(pt, row):
    """(nfold, na) fsr_ptmin band: res set to 0 although the raw scale is resolved."""
    d = row.data
    return row.rec & (d['res'] == 0) & (d['qraw'] > row.q0) & (d['r'] > 0) & (row.born > 0)


class Acc(dict):
    def add(self, key, v):
        self[key] = self.get(key, 0.0) + float(v)

    def mx(self, key, v):
        self[key] = max(self.get(key, 0.0), float(v))


def event_masses(pt, row, ev, acc, tag):
    """Event-level signed and absolute masses per class. One event per weight
    line: W and F of all flavours of a (sector, fold) are summed, as in
    wgts(1,i) = sum_j unwgt(j,i); S0 is one line per point (summed later)."""
    nx = pt.naux
    lines = acc.setdefault(tag + ':lines', {})
    for p in range(pt.ny):
        for a in np.nonzero(ev['w'][:, p])[0]:
            key = ('W', int(row.sec[a]), nx + p)
            lines[key] = lines.get(key, 0.0) + ev['w'][a, p]
    for f in range(nx):
        for a in np.nonzero(ev['fdep'][f])[0]:
            key = ('F', int(row.sec[a]), f)
            lines[key] = lines.get(key, 0.0) + ev['fdep'][f, a]
    lines[('S0',)] = lines.get(('S0',), 0.0) + ev['w0']


def flush_events(acc, tag):
    lines = acc.pop(tag + ':lines', {})
    for key, v in lines.items():
        c = key[0]
        acc.add(f'{tag}:{c}:abs', abs(v))
        acc.add(f'{tag}:{c}:neg', max(-v, 0.0))
        acc.add(f'{tag}:{c}:n', 1)
        acc.add(f'{tag}:{c}:nneg', v < 0)


VARIANTS = {'crossed': (False, 0.0), 'ordered': (True, 0.0), 'crossed+shared': (False, None),
            'ordered+shared': (True, None)}


def analyse(path, limit=None, scan=0, lams=None):
    lams = lams or [2.0 ** -j for j in range(0, 31, 2)]
    acc = Acc()
    hdr = None
    scan_rows = []
    per_point = []
    nscan = 0
    for hdr, pt in parse(path, limit):
        acc.add('points', 1)
        nx = pt.naux
        variants = {k: v for k, v in VARIANTS.items() if v[1] is not None or hdr['shared'] > 0}
        moved_x = moved_y = 0.0
        moved_leg = {}
        for row in pt.rows:
            acc.add('rows', 1)
            nat = pw.native_lines(pt, row)
            sc = max(abs(row.born), abs(row.nlo), 1e-300)
            acc.mx('native', max(pw.rel(nat['r'], row.data['r'], max(np.abs(row.data['r']).max(initial=0), 1e-300)),
                                 pw.rel(nat['m'], row.data['m'], max(np.abs(row.data['m']).max(initial=0), 1e-300)),
                                 abs(nat['born'] - row.born) / sc, abs(nat['nlo'] - row.nlo) / sc))
            rmc = rmc_of(pt, row) if hdr['shared'] > 0 else None
            ev = evaluate(pt, row, hdr, rmc=rmc)
            norm = max(abs(row.born), abs(row.nlo), np.abs(ev['w']).sum(), np.abs(ev['h']).sum(),
                       abs(ev['w0']), 1e-300)
            act = active_marks(pt, row)
            # replay against the dump
            rep = max(abs(ev['base'] - row.base), abs(ev['w0'] - row.w0), abs(ev['half_diff'] - row.half_diff),
                      abs(ev['shift'] - row.shift), abs(ev['shared'][0] - row.shared[0]),
                      abs(ev['shared'][1] - row.shared[1]), abs(ev['no_em'] - row.no_em),
                      abs(ev['moved'] - row.moved),
                      abs(ev['debit'][0] - row.debit[0]), abs(ev['debit'][1] - row.debit[1]),
                      float(np.max(np.abs(ev['w'].T - row.w), initial=0)),
                      float(np.max(np.abs(ev['h'].T - row.h), initial=0))) / norm
            if hdr['ordered']:
                rep = max(rep, float(np.max(np.abs(np.where(row.wrec, ev['oem'].T - row.oem, 0)), initial=0)) / norm)
            acc.mx('replay', rep)
            acc.mx('empty', max(abs(ev['empty'][0] - row.empty[0]), abs(ev['empty'][1] - row.empty[1])))
            fx_rep = float(np.max(np.abs(np.where(row.frec[:, None, :], pw_fx(pt, row, ev) - row.fx, 0)), initial=0))
            acc.mx('replay_fx', fx_rep / norm)
            # sum rule S0 + W + F = N + moved (per row)
            acc.mx('sum_rule', abs(ev['w0'] + ev['w'].sum() + ev['fdep'][:nx].sum() - row.nlo - ev['moved']) / norm
                   if not (row.jb == 0 and row.allreal) else 0.0)
            # explicit cancellation and ordered identity at resolved marks
            Y = slice(nx, None)
            B = row.born
            kk, mm, Rs, D, run = ev['k'][Y].T, ev['mk'][Y].T, ev['rs'][Y].T, ev['D'][Y].T, ev['fac'][Y].T
            res_mask = (kk > 0)
            with np.errstate(divide='ignore', invalid='ignore'):
                wexp = np.where(res_mask, ev['surv'] / (2 * D) * (B * Rs + mm * (run * ev['amark'] - B)), ev['w'])
            acc.mx('cancel', float(np.max(np.abs(wexp - ev['w']), initial=0)) / norm)
            acc.add('cancelled_born_part', float((ev['surv'] * B * mm / (2 * np.where(D > 0, D, 1)))[res_mask].sum()))
            if hdr['ordered'] and row.jb != 0:
                qY = row.data['res'][Y].T
                Fraw = ev['fin'][:nx]
                resX = row.data['res'][:nx]
                lst = np.zeros(pt.ny, int)
                lst[row.ends[0]:] = 1
                for p, a in zip(*np.nonzero(res_mask.T)):
                    l = lst[p]
                    exp = (row.nlo + ev['shift'] + ev['shared'][1 - l] - ev['debit'][1 - l]
                           - Fraw[resX >= qY[a, p]].sum())
                    acc.mx('ordered_identity', abs(exp - ev['amark'][a, p]) / norm)
            # negative masses at the same marks
            hY = ev['h']
            wY = ev['w']
            native = (row.data['r'][Y] - row.data['m'][Y]).T
            acc.add('n_marks', res_mask.sum())
            acc.add('n_neg_native', ((native < 0) & res_mask).sum())
            acc.add('n_neg_h', ((hY < 0) & res_mask).sum())
            acc.add('n_neg_w', ((wY < 0) & res_mask).sum())
            acc.add('neg_h_half', np.maximum(-hY / 2, 0).sum())
            acc.add('neg_w', np.maximum(-wY, 0).sum())
            acc.add('abs_w', np.abs(wY).sum())
            am = ev['amark']
            negw = np.maximum(-wY, 0)
            acc.add('negw_A_lt_0', negw[am < 0].sum())
            acc.add('negw_A_0_B', negw[(am >= 0) & (am < B)].sum())
            acc.add('negw_A_ge_B', negw[am >= B].sum())
            acc.add('n_rows_N_le_0', row.nlo <= 0)
            # band (fsr_ptmin)
            band = band_marks(pt, row)
            acc.add('band_marks_X', band[:nx].sum())
            acc.add('band_marks_Y', (band[nx:] & act).sum())
            acc.add('band_R_X', row.data['r'][:nx][band[:nx]].sum())
            acc.add('resolved_R_X', row.data['r'][:nx][(row.data['res'][:nx] > row.q0) & (row.data['r'][:nx] > 0)
                                                     & (row.born > 0)].sum())
            acc.mx('band_W_F', max(float(np.abs(ev['w'].T[band[nx:]]).max(initial=0)),
                                   float(np.abs(ev['fin'][:nx][band[:nx]]).max(initial=0))) / norm)
            # sharing estimates
            if hdr['shared'] > 0 and row.jb != 0 and B > 0:
                moved_x += ev['shift']
                moved_y += 0.5 * (ev['shared'][0] + ev['shared'][1])
                for (f, lg), gl in pt.g.items():
                    if not gl > 0 or (f >= nx and pt.emitter[f] != lg):
                        continue
                    bal = gl / (gl + hdr['shared'])
                    u = rmc[f, lg] - fsite_of(ev, row, f, lg)
                    xy = moved_leg.setdefault(lg, [0.0, 0.0])
                    if f < nx:
                        xy[0] += bal * u
                    else:
                        xy[1] += 0.5 * pt.deposit * bal * u / gl
            # event-level class masses: dump configuration and counterfactuals
            event_masses(pt, row, ev, acc, 'dump')
            acc.add('dump:negW_at_marks', np.maximum(-ev['w'], 0).sum())
            acc.add('dump:absW_at_marks', np.abs(ev['w']).sum())
            for tag, (o, s) in variants.items():
                s = hdr['shared'] if s is None else s
                if o == hdr['ordered'] and s == hdr['shared']:
                    evv = ev
                else:
                    evv = evaluate(pt, row, hdr, ordered=o, shared=s, rmc=rmc)
                event_masses(pt, row, evv, acc, tag)
                acc.add(f'{tag}:negW_at_marks', np.maximum(-evv['w'], 0).sum())
                acc.add(f'{tag}:absW_at_marks', np.abs(evv['w']).sum())
            if scan and nscan < scan and row.jb != 0 and B > 0 and res_mask.any():
                scan_rows.append(lam_scan(pt, row, hdr, lams, rmc))
        nscan += 1
        flush_events(acc, 'dump')
        for tag in variants:
            flush_events(acc, tag)
        if hdr['shared'] > 0:
            per_point.append((moved_x, moved_y, {k: tuple(v) for k, v in moved_leg.items()}))
    return summarise(acc, hdr, scan_rows, per_point, lams)


def pw_fx(pt, row, ev):
    """Sudakov-weighted copies F^(1), F^(2) of the X marks (D records)."""
    nx, na = pt.naux, row.na
    out = np.zeros((pt.nfold, 2, na))
    qY, kY = row.data['res'][nx:].T, ev['k'][nx:].T
    e = row.ends[0]
    for f in range(nx):
        for a in np.nonzero(ev['fin'][f])[0]:
            out[f, 0, a] = ev['fin'][f, a] * pw.survival_above(row.data['res'][f, a], qY[:, :e], kY[:, :e])
            out[f, 1, a] = ev['fin'][f, a] * pw.survival_above(row.data['res'][f, a], qY[:, e:], kY[:, e:])
    return out


def fsite_of(ev, row, f, lg):
    sel = row.leg == lg
    return float(ev['fin'][f, sel].sum())


def lam_scan(pt, row, hdr, lams, rmc):
    """W/lam -> W1 = B Rs/(2 flat g) (screen and survivals -> 1), h/lam -> H1,
    S0 -> B; residuals and negative masses at every lam."""
    nx = pt.naux
    Y = slice(nx, None)
    ev1 = evaluate(pt, row, hdr, 2.0 ** -40, rmc=rmc)   # Rs, m at any lam are lam x (lam = 1 values)
    ev = evaluate(pt, row, hdr, 1.0, rmc=rmc)
    flat = row.flat[Y]
    g = np.where(active_marks(pt, row), row.data['g'][Y], 0.0).T
    with np.errstate(divide='ignore', invalid='ignore'):
        T1 = np.where(ev['k'][Y].T > 0, ev['rs'][Y].T / (flat[None, :] * g), 0.0)
        K1 = np.where(ev['k'][Y].T > 0, ev['mk'][Y].T / (flat[None, :] * g), 0.0)
    T1 = np.nan_to_num(T1)
    K1 = np.nan_to_num(K1)
    B = row.born
    W1, H1 = 0.5 * B * T1, B * (T1 - K1)
    scale = max(float((np.abs(W1) + np.abs(H1)).max(initial=0)), 1e-300)
    out = dict(W1_neg=int((W1 < 0).sum()), H1_neg=int((H1 < 0).sum()), marks=int((K1 > 0).sum()),
               lam=[], w1=[], h1=[], s0=[], neg_w=[], neg_h=[], neg_s0=[], A_minus_B=[])
    del ev1
    for lam in lams:
        e = evaluate(pt, row, hdr, lam, rmc=rmc)
        out['lam'].append(lam)
        out['w1'].append(float(np.abs(e['w'] / lam - W1).max(initial=0)) / scale)
        out['h1'].append(float(np.abs(e['h'] / lam - H1).max(initial=0)) / scale)
        out['s0'].append(abs(e['w0'] - B) / abs(B))
        out['neg_w'].append(float(np.maximum(-e['w'], 0).sum()) / (lam * scale))
        out['neg_h'].append(float(np.maximum(-e['h'], 0).sum()) / (lam * scale))
        out['neg_s0'].append(max(-e['w0'], 0.0) / abs(B))
        act = e['k'][Y].T > 0
        out['A_minus_B'].append(float(np.abs(e['amark'][act] - B).max(initial=0)) / abs(B))
    return out


def power(lams, res, lo=2.0 ** -20, hi=2.0 ** -14, floor=1e-13):
    lams = list(lams)
    while hi * 4 in lams and res[lams.index(lo)] < floor:
        lo, hi = lo * 4, hi * 4
    a, b = res[lams.index(lo)], res[lams.index(hi)]
    if a <= 0 or b <= 0:
        return math.inf
    return math.log(b / a) / math.log(hi / lo)


def summarise(acc, hdr, scan_rows, per_point, lams):
    s = dict(header=hdr, points=int(acc.get('points', 0)), rows=int(acc.get('rows', 0)))
    for k in ('native', 'replay', 'replay_fx', 'empty', 'sum_rule', 'cancel', 'ordered_identity', 'band_W_F'):
        s[k] = acc.get(k, 0.0)
    for k in ('n_marks', 'n_neg_native', 'n_neg_h', 'n_neg_w', 'neg_h_half', 'neg_w', 'abs_w',
              'negw_A_lt_0', 'negw_A_0_B', 'negw_A_ge_B', 'n_rows_N_le_0', 'band_marks_X', 'band_marks_Y',
              'band_R_X', 'resolved_R_X', 'cancelled_born_part'):
        s[k] = acc.get(k, 0.0)
    cls = {}
    for tag in ['dump'] + list(VARIANTS):
        if f'{tag}:S0:abs' not in acc:
            continue
        tot_abs = sum(acc.get(f'{tag}:{c}:abs', 0.0) for c in ('S0', 'W', 'F'))
        tot_neg = sum(acc.get(f'{tag}:{c}:neg', 0.0) for c in ('S0', 'W', 'F'))
        cls[tag] = dict(
            {c: dict(abs_share=acc.get(f'{tag}:{c}:abs', 0.0) / tot_abs,
                     neg_fraction=acc.get(f'{tag}:{c}:neg', 0.0) / max(acc.get(f'{tag}:{c}:abs', 0.0), 1e-300),
                     events=int(acc.get(f'{tag}:{c}:n', 0)), neg_events=int(acc.get(f'{tag}:{c}:nneg', 0)))
             for c in ('S0', 'W', 'F')},
            all=dict(neg_fraction=tot_neg / tot_abs, cost=(1 - 2 * tot_neg / tot_abs) ** -2,
                     signed=tot_abs - 2 * tot_neg, abs=tot_abs),
            negW_over_absW_marks=acc.get(f'{tag}:negW_at_marks', 0.0) / max(acc.get(f'{tag}:absW_at_marks', 0.0), 1e-300))
    s['classes'] = cls
    if per_point:
        mx = np.array([p[0] for p in per_point])
        my = np.array([p[1] for p in per_point])
        n = len(mx)
        d = mx + my                          # = moved (shift is -X estimate)
        se = d.std(ddof=1) / math.sqrt(n) if n > 1 else math.inf
        s['sharing'] = dict(points=n, X_estimate=float(-mx.mean()), site_estimate=float(my.mean()),
                            moved_mean=float(d.mean()), moved_se=float(se), pull=float(d.mean() / se) if se > 0 else 0.0,
                            var_ratio_moved_over_X=float(d.var() / max(mx.var(), 1e-300)))
        legs = sorted({k for p in per_point for k in p[2]})
        per_leg = {}
        for lg in legs:
            x = np.array([p[2].get(lg, (0.0, 0.0))[0] for p in per_point])
            y = np.array([p[2].get(lg, (0.0, 0.0))[1] for p in per_point])
            dd = y - x
            se = dd.std(ddof=1) / math.sqrt(n) if n > 1 else math.inf
            per_leg[str(lg)] = dict(X=float(x.mean()), Y=float(y.mean()), diff=float(dd.mean()), se=float(se),
                                    pull=float(dd.mean() / se) if se > 0 else 0.0)
        s['sharing']['per_leg'] = per_leg
    if scan_rows:
        def med(key):
            v = [power(lams, r[key]) for r in scan_rows]
            v = [x for x in v if math.isfinite(x)]
            return dict(median=float(np.median(v)) if v else math.nan, n=len(v),
                        off=int(sum(abs(x - 1) > 0.03 for x in v)))
        i10 = lams.index(2.0 ** -10)
        s['scan'] = dict(rows=len(scan_rows), lams=lams,
                         W1_neg=sum(r['W1_neg'] for r in scan_rows), H1_neg=sum(r['H1_neg'] for r in scan_rows),
                         marks=sum(r['marks'] for r in scan_rows),
                         power_w1=med('w1'), power_h1=med('h1'), power_s0=med('s0'), power_A=med('A_minus_B'),
                         neg_w_over_lam=[float(sum(r['neg_w'][i] for r in scan_rows)) for i in range(len(lams))],
                         neg_h_over_lam=[float(sum(r['neg_h'][i] for r in scan_rows)) for i in range(len(lams))],
                         neg_w_zero_below=max([lam for i, lam in enumerate(lams)
                                               if all(sum(r['neg_w'][j] for r in scan_rows) == 0
                                                      for j in range(i, len(lams)))] or [math.nan]),
                         neg_w_lam10=float(sum(r['neg_w'][i10] for r in scan_rows)),
                         neg_h_lam10=float(sum(r['neg_h'][i10] for r in scan_rows)))
    return s


# -------------------------------------------------------------- mirror ---

def rmc_by_type(pt, row):
    """Per (fold, leg, type) sums of the shared-folding records of a row."""
    nleg = int(max([k[1] for k in pt.g] + [int(row.leg.max(initial=0))])) + 1
    out = np.zeros((pt.nfold, nleg, 14))
    leg_of = {int(s): int(l) for s, l in zip(row.sec, row.leg)}
    for itype, s, f, H, wgt, part in pt.lines:
        if itype not in SHARE_TYPES:
            continue
        sel = pt.eto[s] == row.ib
        if np.any(sel):
            out[f - 1, leg_of[s], itype] += part[sel].sum()
    return out


def mirror_check(path, limit=None):
    """Sites on the X points: the site S records (shared folding) must equal
    the X S records per unit radiation volume (u/vol at fixed Born row).
    Compared per record type, and the net R - C_FKS relative to the sum of
    the absolute values of its terms (R and C_FKS cancel in soft limits)."""
    worst = dict(r=0.0, rmc=0.0, by_type=0.0, rmc_rel_net=0.0, pairs=0, rmc_nonzero=0, x_only=0, y_only=0)
    for hdr, pt in parse(path, limit):
        if not hdr['mirror']:
            raise ValueError('not a mirror dump')
        nx = pt.naux
        for row in pt.rows:
            if row.jb == 0 or row.born <= 0:
                continue
            bt = rmc_by_type(pt, row)
            for p in range(pt.ny):
                f = nx + p
                fx = p % nx            # MIRROR copies sites(:,1:naux) in order per leg
                lg = pt.emitter[f]
                tx, ty = bt[fx, lg] / pt.volume[fx], bt[f, lg] / pt.volume[f]
                if not np.any(tx) and not np.any(ty):
                    continue
                worst['pairs'] += 1
                if not np.any(ty):
                    worst['y_only'] += 1
                    continue
                if not np.any(tx):
                    worst['x_only'] += 1
                    continue
                worst['rmc_nonzero'] += 1
                terms = max(np.abs(tx).sum(), np.abs(ty).sum())
                worst['by_type'] = max(worst['by_type'], float(np.abs(tx - ty).max()) / terms)
                worst['rmc'] = max(worst['rmc'], abs(tx.sum() - ty.sum()) / terms)
                worst['rmc_rel_net'] = max(worst['rmc_rel_net'],
                                           abs(tx.sum() - ty.sum()) / max(abs(tx.sum()), abs(ty.sum()), 1e-300))
                sel = row.leg == lg
                ra, rb = row.data['r'][fx, sel] / pt.volume[fx], row.data['r'][f, sel] / pt.volume[f]
                if np.any(ra) and np.any(rb):
                    worst['r'] = max(worst['r'], float(np.max(np.abs(ra - rb)) / max(np.abs(ra).max(), 1e-300)))
    return worst


def select_head(path, need_band=False, need_shared=False, min_w=30):
    """Smallest point (in dump lines) with at least min_w W records, a
    resolved scan row and, if asked, a band mark or a nonzero sharing shift."""
    best = None
    for hdr, pt in parse(path):
        nw = sum(int(r.wrec.sum()) for r in pt.rows)
        if nw < min_w or not any(r.jb != 0 and r.born > 0 for r in pt.rows):
            continue
        if need_band and not any(band_marks(pt, r).any() for r in pt.rows):
            continue
        if need_shared and not any(r.shift != 0 for r in pt.rows):
            continue
        size = len(pt.lines) + nw + sum(int(r.rec.sum()) for r in pt.rows)
        if best is None or size < best[0]:
            best = (size, pt.pid)
    return best[1]


# ---------------------------------------------------- same-draw cross check ---

def cross_check(path_a, path_b, limit=None):
    """Two dumps of the same MINT draws with different v9 controls: the
    radiation points, sites and native inputs must agree, and the replica of
    dump A run with the controls of B must reproduce B's W, h, w0 and base."""
    out = dict(points=0, rows=0, same_draws=True, inputs=0.0, w=0.0, w0=0.0, base=0.0)
    ga, gb = parse(path_a, limit), parse(path_b, limit)
    for (ha, pa), (hb, pb) in zip(ga, gb):
        out['points'] += 1
        if pa.pid != pb.pid or pa.nfold != pb.nfold or not np.array_equal(pa.z, pb.z) \
                or not np.array_equal(pa.emitter, pb.emitter):
            out['same_draws'] = False
            break
        for ra, rb in zip(pa.rows, pb.rows):
            out['rows'] += 1
            sc = max(abs(ra.born), abs(ra.nlo), 1e-300)
            for k in ('r', 'm', 'res', 'fac'):
                d = np.abs(ra.data[k] - rb.data[k]).max(initial=0)
                out['inputs'] = max(out['inputs'], float(d) / max(np.abs(ra.data[k]).max(initial=0), 1e-300))
            out['inputs'] = max(out['inputs'], abs(ra.nlo - rb.nlo) / sc, abs(ra.born - rb.born) / sc)
            ev = evaluate(pa, ra, ha, ordered=hb['ordered'], shared=hb['shared'])
            norm = max(sc, float(np.abs(rb.w).sum()), float(np.abs(rb.h).sum()), abs(rb.w0))
            out['w'] = max(out['w'], float(np.abs(ev['w'].T - rb.w).max(initial=0)) / norm)
            out['w0'] = max(out['w0'], abs(ev['w0'] - rb.w0) / norm)
            out['base'] = max(out['base'], abs(ev['base'] - rb.base) / norm)
    return out


# ------------------------------------------------------------ overview ---

def _g(x, p=3):
    return f'{x:.{p}g}' if isinstance(x, (int, float)) and math.isfinite(x) else str(x)


def overview(root):
    root = Path(root)
    runs = sorted(p.parent for p in root.glob('*/*/summary.json'))
    if not runs:
        return ''
    S = {f'{r.parent.name}/{r.name}': json.loads((r / 'summary.json').read_text()) for r in runs}
    for r in runs:
        m = r.parent / f'{r.name}_mirror' / 'mirror.json'
        if m.exists():
            S[f'{r.parent.name}/{r.name}']['mirror'] = json.loads(m.read_text())
    cols = list(S)
    out = ['| quantity | ' + ' | '.join(cols) + ' |', '|---|' + '---|' * len(cols)]

    def row(label, f):
        vals = []
        for c in cols:
            try:
                vals.append(f(S[c]))
            except (KeyError, TypeError, ZeroDivisionError, ValueError):
                vals.append('-')
        out.append(f'| {label} | ' + ' | '.join(vals) + ' |')

    def hd(s):
        h = s['header']
        return f"ord {h['ordering']}, shared {_g(h['shared'])}, ordered {'T' if h['ordered'] else 'F'}, ptmin {_g(h['fsr_ptmin'])}"
    row('settings', hd)
    row('imode-1 points / Born rows', lambda s: f"{s['points']} / {s['rows']}")
    row('replay / fx / sum rule (max rel.)', lambda s: f"{_g(s['replay'], 2)} / {_g(s['replay_fx'], 2)} / {_g(s['sum_rule'], 2)}")
    row('W = S/(2D)[B Rs + m(run A_mark - B)] (max rel.)', lambda s: _g(s['cancel'], 2))
    row('ordered: A_mark = N + shift + shared - debit - sum_{q_a>=q} F_a', lambda s: _g(s['ordered_identity'], 2) if s['header']['ordered'] else 'n/a')
    row('resolved Y marks; negative R-C / H* / W there', lambda s: f"{int(s['n_marks'])}; {_g(100*s['n_neg_native']/s['n_marks'])}% / {_g(100*s['n_neg_h']/s['n_marks'])}% / {_g(100*s['n_neg_w']/s['n_marks'])}%")
    row('neg H*/2 over abs W; neg W over abs W (marks)', lambda s: f"{_g(s['neg_h_half']/s['abs_w'])}; {_g(s['neg_w']/s['abs_w'])}")
    row('neg W mass: A_mark < 0 / 0..B / >= B', lambda s: '%s%% / %s%% / %s%%' % tuple(
        _g(100 * s[k] / max(s['neg_w'], 1e-300)) for k in ('negw_A_lt_0', 'negw_A_0_B', 'negw_A_ge_B')))
    row('scan: W1 < 0 / H1 < 0 of marks', lambda s: f"{s['scan']['W1_neg']} / {s['scan']['H1_neg']} of {s['scan']['marks']}")
    row('scan power W/lam - W1 (off); H/lam - H1', lambda s: f"{_g(s['scan']['power_w1']['median'], 5)} ({s['scan']['power_w1']['off']}); {_g(s['scan']['power_h1']['median'], 5)}")
    row('scan power S0 - B; A_mark - B', lambda s: f"{_g(s['scan']['power_s0']['median'], 5)}; {_g(s['scan']['power_A']['median'], 5)}")
    row('scan neg(W)/lam = 0 for lam <=; neg(W)/lam, neg(H)/lam at 2^-10', lambda s: f"{_g(s['scan']['neg_w_zero_below'])}; {_g(s['scan']['neg_w_lam10'])}, {_g(s['scan']['neg_h_lam10'])}")
    for tag in ['dump'] + list(VARIANTS):
        row(f'[{tag}] neg fraction S0 / W / F; all (cost)', lambda s, t=tag: '%s / %s / %s; %s (%s)' % (
            _g(s['classes'][t]['S0']['neg_fraction']), _g(s['classes'][t]['W']['neg_fraction']),
            _g(s['classes'][t]['F']['neg_fraction']), _g(s['classes'][t]['all']['neg_fraction']),
            _g(s['classes'][t]['all']['cost'])))
    row('[dump] share S0 / W / F', lambda s: ' / '.join(_g(s['classes']['dump'][c]['abs_share']) for c in ('S0', 'W', 'F')))
    row('sharing: X vs site estimate of int a u (pull); var(moved)/var(X)', lambda s: f"{_g(s['sharing']['X_estimate'])} vs {_g(s['sharing']['site_estimate'])} ({s['sharing']['pull']:+.2f}); {_g(s['sharing']['var_ratio_moved_over_X'])}")
    row('sharing per leg pulls', lambda s: ', '.join(f"{k}:{v['pull']:+.1f}" for k, v in s['sharing']['per_leg'].items()))
    row('mirror (300 pts): site vs X per volume: R; S records per type; net R-C_FKS (pairs)', lambda s: f"{_g(s['mirror']['r'], 2)}; {_g(s['mirror']['by_type'], 2)}; {_g(s['mirror']['rmc_rel_net'], 2)} ({s['mirror']['rmc_nonzero']}; x-only {s['mirror']['x_only']}, y-only {s['mirror']['y_only']})")
    row('fsr band: X / Y marks; R share of resolved X R; max W,F there', lambda s: f"{int(s['band_marks_X'])} / {int(s['band_marks_Y'])}; {_g(s['band_R_X']/max(s['resolved_R_X'],1e-300))}; {_g(s['band_W_F'], 2)}")
    return '\n'.join(out) + '\n'


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('dump', nargs='?')
    ap.add_argument('--mirror')
    ap.add_argument('--limit', type=int)
    ap.add_argument('--scan', type=int, default=0, help='points with a lam scan')
    ap.add_argument('--json')
    ap.add_argument('--overview')
    ap.add_argument('--select', action='store_true', help='print the id of a small head point')
    ap.add_argument('--cross', help='second dump of the same draws: replica of <dump> with its controls')
    a = ap.parse_args(argv)
    if a.overview:
        print(overview(a.overview), end='')
        return
    if a.select:
        hdr = next(parse(a.dump, 1))[0]
        print(select_head(a.dump, hdr['fsr_ptmin'] > 0, hdr['shared'] > 0))
        return
    if a.cross:
        print(json.dumps(cross_check(a.dump, a.cross, a.limit), indent=1))
        return
    s = analyse(a.dump, a.limit, a.scan)
    if a.mirror:
        s['mirror'] = mirror_check(a.mirror, a.limit)
    text = json.dumps(s, indent=1, default=str)
    if a.json:
        Path(a.json).write_text(text + '\n')
    print(text)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""Leading-order shower response B*K_PY from veto-all first-emission records.

Inputs (written by run.sh / the private driver for one TAG):
  TAG.csv      driver event table (ievt, isorh, w_lhe, observables)
  TAG.evt.csv  per Born event: channel, mu_F, ref, smin, smax, u, Q, ...
  TAG.rec.csv  per vetoed ISR/FSR first-emission candidate

The coefficient of sigma(pT(pair) > c) at O(alpha_s^{b+1}), in units of the
alpha_s = 0.118 term (pb, the normalisation of R and M in ref_limit), is

  BK(c) = 1/N sum_events  w/lambda^b * 0.118/alpha_PY * sum_rec omega theta(pT > c)

omega = 1 when the start scale was drawn per event (BR_SCALE native/keep/lheu)
and omega = P(Q(u) > t) = 1 - x^2/(x^2 + (1-x)^2), x = (t - smin)/(smax - smin)
clipped to [0, 1], when the shower started at Q = smax (BR_SCALE max, u = 1):
the analytic average over the native damping variate u.

Errors: the event is the independent unit (records of one event are summed
before the variance is taken). Forced heavy-quark conversions are not
first-emission records and are excluded (and counted).
"""
import argparse
import csv
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from scale_law import damping_survival, damping_survival_law, native_scale  # noqa: F401

CUTS = np.array([10, 20, 30, 50, 75, 100, 150, 200], float)
EDGES = np.array([10, 20, 30, 40, 50, 75, 100, 150, 200, 300, 1e9], float)
BORN_POWER = dict(top=2, dy=0, higgs=2)


def channel(a, b):
    ga, gb = a == 21, b == 21
    if ga and gb:
        return 'gg'
    if ga or gb:
        return 'qg'
    return 'qq'


def read_columns(path, names):
    with open(path) as f:
        head = f.readline().strip().split(',')
    idx = [head.index(n) for n in names]
    arr = np.loadtxt(path, delimiter=',', skiprows=1, usecols=idx, ndmin=2)
    return {n: arr[:, k] for k, n in enumerate(names)}


class Sample:
    def __init__(self, out, tag, proc, level, alpha):
        self.tag, self.proc = tag, proc
        main = read_columns(out / f'{tag}.csv', ['ievt', 'isorh', 'w_lhe'])
        evt = read_columns(out / f'{tag}.evt.csv',
                           ['ievt', 'id1', 'id2', 'muf', 'ref', 'smin', 'smax', 'u', 'q', 'mpair', 'ypair'])
        self.n = len(main['ievt'])
        if not np.array_equal(main['ievt'], evt['ievt']):
            raise SystemExit(f'{tag}: event tables do not align')
        lam = 2. ** -level
        self.lam = lam
        # Born weight in alpha_s = 0.118 units, times 0.118/alpha_PY for K.
        self.w = np.where(main['isorh'] == 1, main['w_lhe'], 0.) / lam ** BORN_POWER[proc]
        self.kscale = 0.118 / alpha
        self.evt = evt
        rec = read_columns(out / f'{tag}.rec.csv',
                           ['ievt', 'kind', 't', 'ptpair', 'in1', 'in2', 'a', 'b', 'ptemit', 'global', 'forced'])
        forced = rec['forced'] > 0
        self.nforced = int(forced.sum())
        rec = {k: v[~forced] for k, v in rec.items()}
        self.rec = rec
        ie = rec['ievt'].astype(int)
        self.ie = ie
        self.pt = rec['ptpair'] if proc == 'top' else rec['ptemit']
        u = evt['u'][ie]
        rb = u >= 1.
        self.rb = bool(rb.all())
        if rb.any() and not rb.all():
            raise SystemExit('mixed scale modes in one sample')
        self.omega = (damping_survival(rec['t'], evt['smin'][ie], evt['smax'][ie])
                      if self.rb else np.ones(len(ie)))
        b1, b2 = evt['id1'].astype(int), evt['id2'].astype(int)
        self.bornch = np.array([channel(x, y) for x, y in zip(b1, b2)])
        self.bornb = (np.abs(b1) == 5) | (np.abs(b2) == 5)
        r1, r2 = rec['in1'].astype(int), rec['in2'].astype(int)
        self.realch = np.array([channel(x, y) for x, y in zip(r1, r2)])

    def selections(self):
        k = self.rec['kind'].astype(int)
        bc = self.bornch[self.ie]
        bb = self.bornb[self.ie]
        rc = self.realch
        sel = {'all': np.ones(len(k), bool), 'ISR': k == 1, 'FSR': k == 2,
               'born_gg': bc == 'gg', 'born_qq': (bc == 'qq') & ~bb, 'born_bb': bb,
               'real_gg': rc == 'gg', 'real_qg': rc == 'qg', 'real_qq': rc == 'qq',
               'ISR_gg->gg': (k == 1) & (bc == 'gg') & (rc == 'gg'),
               'ISR_gg->qg': (k == 1) & (bc == 'gg') & (rc == 'qg'),
               'ISR_qq->qq': (k == 1) & (bc == 'qq') & (rc == 'qq'),
               'ISR_qq->qg': (k == 1) & (bc == 'qq') & (rc == 'qg'),
               'FSR_born_gg': (k == 2) & (bc == 'gg'), 'FSR_born_qq': (k == 2) & (bc == 'qq'),
               'FSR_global': (k == 2) & (self.rec['global'] > 0),
               'FSR_local': (k == 2) & (self.rec['global'] == 0)}
        return {n: s for n, s in sel.items() if s.any() or n == 'all'}

    def omega_alt(self, variable):
        """Damping weights with another scale in place of the evolution pT
        (only for analytic-u samples): 'none' (no damping, Q = smax),
        'ptemit' (kinematic pT of the emitted parton) or 't'."""
        if not self.rb:
            raise SystemExit('omega_alt needs a BR_SCALE=max sample')
        if variable == 'none':
            return np.ones(len(self.ie))
        x = self.rec['ptemit'] if variable == 'ptemit' else self.rec['t']
        x = np.where(x > 0, x, self.rec['t'])
        return damping_survival(x, self.evt['smin'][self.ie], self.evt['smax'][self.ie])

    def omega_law(self, law):
        """Analytic-u weights for a non-uniform start-scale law: law maps a
        Born channel (gg, qq, bb) to Legendre coefficients of p(u)
        (scale_law.legendre_coefficients; ulaw.py). Needs BR_SCALE=max."""
        if not self.rb:
            raise SystemExit('omega_law needs a BR_SCALE=max sample')
        bch = np.where(self.bornb, 'bb', self.bornch)[self.ie]
        om = np.empty(len(self.ie))
        smin, smax = self.evt['smin'][self.ie], self.evt['smax'][self.ie]
        for ch in set(bch):
            m = bch == ch
            coef = law.get(ch, law.get('all', []))
            om[m] = damping_survival_law(self.rec['t'][m], smin[m], smax[m], coef)
        return om

    def per_event(self, mask, lo, hi=np.inf, extra=None, omega=None):
        """Per-event sum of omega*theta(lo < pT <= hi) over selected records."""
        s = mask & (self.pt > lo) & (self.pt <= hi)
        y = np.zeros(self.n)
        om = self.omega if omega is None else omega
        wt = om[s] if extra is None else om[s] * extra[s]
        np.add.at(y, self.ie[s], wt)
        return y * self.w * self.kscale

    def coef(self, mask, lo, hi=np.inf, extra=None, omega=None):
        y = self.per_event(mask, lo, hi, extra, omega)
        return y.mean(), y.std(ddof=1) / np.sqrt(self.n)

    def born(self):
        return self.w.mean(), self.w.std(ddof=1) / np.sqrt(self.n)


def write_tables(smp, path):
    sel = smp.selections()
    with open(path, 'w') as f:
        f.write('label,lo,hi,coef,se\n')
        for lab, s in sel.items():
            for c in CUTS:
                m, e = smp.coef(s, c)
                f.write(f'{lab},{c:g},inf,{m:.7g},{e:.4g}\n')
            for lo, hi in zip(EDGES[:-1], EDGES[1:]):
                m, e = smp.coef(s, lo, hi)
                f.write(f'{lab},{lo:g},{hi:g},{m:.7g},{e:.4g}\n')
        m, e = smp.born()
        f.write(f'born_sigma,0,inf,{m:.7g},{e:.4g}\n')


def print_table(smp, labels=('all', 'ISR', 'FSR')):
    sel = smp.selections()
    m, e = smp.born()
    print(f'{smp.tag}: N={smp.n} B={m:.3f}+-{e:.3f} pb  RB={smp.rb} forced={smp.nforced}')
    print('  %-12s' % 'cut' + ''.join('%15d' % c for c in CUTS))
    for lab in labels:
        if lab not in sel:
            continue
        r = [smp.coef(sel[lab], c) for c in CUTS]
        print('  %-12s' % lab + ''.join('%9.2f+-%4.2f' % x for x in r))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('tags', nargs='+')
    ap.add_argument('--proc', choices=tuple(BORN_POWER), required=True)
    ap.add_argument('--level', type=int, default=4)
    ap.add_argument('--alpha', type=float, default=0.118)
    ap.add_argument('--out', type=Path, default=Path('out'))
    ap.add_argument('--all-labels', action='store_true')
    a = ap.parse_args()
    for tag in a.tags:
        smp = Sample(a.out, tag, a.proc, a.level, a.alpha)
        write_tables(smp, a.out / f'{tag}.coef.csv')
        print_table(smp, list(smp.selections()) if a.all_labels else ('all', 'ISR', 'FSR'))


if __name__ == '__main__':
    main()


def plain_coef(out, tag, proc, level, alpha):
    """Ordinary (non-vetoed) shower at small alpha_PY: coefficient of
    sigma(pT(pair) > c) * 0.118/alpha_PY from the driver's event table."""
    key = dict(top='tt_pt', dy='ll_pt', higgs='h_pt')[proc]
    d = read_columns(out / f'{tag}.csv', ['isorh', 'w_lhe', key])
    w = np.where(d['isorh'] == 1, d['w_lhe'], 0.) / (2. ** -level) ** BORN_POWER[proc]
    y = (d[key][:, None] > CUTS) * w[:, None] * 0.118 / alpha
    n = len(w)
    return y.mean(0), y.std(0, ddof=1) / np.sqrt(n), n

#!/usr/bin/env python3
"""Combine hl_iter.dat files of instrumented MINT imode-0 jobs.

Each MINT iteration j of a job is an unbiased estimate (with the grid of
iterations < j), I_j = S1_j/N_j, var_j = (S2_j - S1_j^2/N_j)/(N_j (N_j-1)),
N_j = ncalls*kp_j points (zero points included). I_j equals MINT's own
"Integral =" line of that iteration for the H total (checked in checks.csv). Iterations with index <= --skip are burn-in. Within a job the
kept iterations are averaged with equal weights; channels/P-dirs of one process
are summed (independent jobs); all kept iterations of all seeds of one channel
are equal-weight blocks. Two errors are reported: from the within-iteration variances
('var') and from the scatter of the iteration estimates ('scat', the block error).
"""
import argparse, json, math, re, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

CUTS = [0, 5, 10, 20, 30, 50, 75, 100, 150, 200, 300]
CATS = ['R', 'MC', 'Gs', 'Gc', 'Gsc', 'H', 'MG', 'M'] + [f'H_l{l}' for l in ('1/16', '1/8', '1/4', '1/2', '1')] + [f'R_l{l}' for l in ('1/16', '1/8', '1/4', '1/2', '1')] + ['M_muB', 'MC_muB']
ZS = ['sup', 'zero', 'all']
CHS = ['gg', 'qqbar', 'qg', 'qq', 'all']


def read(path):
    its = []
    cur = None
    dims = None
    for line in open(path):
        if line.startswith('# dims'):
            dims = tuple(int(x) for x in line.split()[-4:])
        elif line.startswith('IT'):
            w = line.split()
            cur = dict(it=int(w[1]), kp=int(w[2]), ncalls=int(w[3]), nnz=int(w[4]),
                       ndelta=int(w[5]), nzero=int(w[6]), nunit=int(w[7]), nmis=int(w[8]),
                       nother=int(w[9]) if len(w) > 10 else 0,
                       s1=np.zeros(dims), s2=np.zeros(dims))
            its.append(cur)
        elif line.startswith('AS'):
            w = line.split()
            cur['as'] = (float(w[1]), float(w[2]), int(w[3]), int(w[4]), int(w[5]))
        elif cur is not None and not line.startswith('#'):
            c, z, ch, k, a, b = line.split()
            idx = (int(c) - 1, int(z) - 1, int(ch) - 1, int(k) - 1)
            cur['s1'][idx] = float(a)
            cur['s2'][idx] = float(b)
    return its


def job_estimate(its, skip):
    keep = [it for it in its if it['it'] > skip]
    if not keep:
        raise ValueError('no iterations kept')
    I, V = [], []
    for it in keep:
        N = it['ncalls'] * it['kp']
        I.append(it['s1'] / N)
        V.append((it['s2'] - it['s1'] ** 2 / N) / (N * (N - 1)))
    I = np.array(I); V = np.array(V)
    n = len(keep)
    mean = I.mean(0)
    var = V.sum(0) / n ** 2
    scat = I.var(0, ddof=1) / n if n > 1 else np.full(mean.shape, np.nan)
    stats = dict(n_it=n, npoints=sum(it['ncalls'] * it['kp'] for it in keep),
                 nmis=sum(it['nmis'] for it in its), nother=sum(it['nother'] for it in its),
                 zero_frac=its[-1]['nzero'] / max(1, its[-1]['ndelta']),
                 unit_frac=its[-1]['nunit'] / max(1, its[-1]['ndelta']),
                 alphas_pow_nlog=its[-1].get('as'))
    return mean, var, scat, stats, I


def combine(files, skip, scale):
    """files: list of (channel_key, path). All kept iterations of all seeds of
    one channel are equal-weight blocks (same ncalls); channels are summed."""
    bych = defaultdict(list)
    for key, p in files:
        bych[key].append(p)
    tot = tvar = tscat = None
    info = {}
    for key, paths in sorted(bych.items()):
        blocks, vs = [], []
        for p in paths:
            its = read(p)
            m, v, s, st, I = job_estimate(its, skip)
            keep = [it for it in its if it['it'] > skip]
            for it, Ij in zip(keep, I):
                N = it['ncalls'] * it['kp']
                blocks.append(Ij)
                vs.append((it['s2'] - it['s1'] ** 2 / N) / (N * (N - 1)))
            info[str(p)] = st
        B = np.array(blocks); n = len(B)
        m = B.mean(0)
        v = np.array(vs).sum(0) / n ** 2
        s = B.var(0, ddof=1) / n if n > 1 else np.full(m.shape, np.nan)
        info[key] = dict(n_blocks=n)
        tot = m if tot is None else tot + m
        tvar = v if tvar is None else tvar + v
        tscat = s if tscat is None else tscat + s
    return tot * scale, np.sqrt(tvar) * scale, np.sqrt(tscat) * scale, info


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--skip', type=int, default=2)
    ap.add_argument('--scale', type=float, default=1.0, help='e.g. 16**3 to strip lambda^(b+1)')
    ap.add_argument('--json')
    ap.add_argument('files', nargs='+', help='KEY=path/hl_iter.dat')
    a = ap.parse_args()
    files = [tuple(f.split('=', 1)) for f in a.files]
    m, e, s, info = combine(files, a.skip, a.scale)
    print(f'{"cut":>4} ' + ' '.join(f'{c:>22}' for c in ['R', 'M', 'H', 'H_sup', 'R_zero', 'M_zero']))
    for k, cut in enumerate(CUTS):
        row = [(0, 2), (7, 2), (5, 2), (5, 0), (0, 1), (7, 1)]
        print(f'{cut:>4} ' + ' '.join(f'{m[c, z, 4, k]:11.4g}±{max(e[c, z, 4, k], s[c, z, 4, k]):<10.3g}' for c, z in row))
    if a.json:
        json.dump(dict(mean=m.tolist(), err_var=e.tolist(), err_scat=s.tolist(), info=info,
                       cuts=CUTS, cats=CATS, zs=ZS, chs=CHS, skip=a.skip, scale=a.scale),
                  open(a.json, 'w'))


if __name__ == '__main__':
    main()

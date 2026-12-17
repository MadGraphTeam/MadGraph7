#!/usr/bin/env python3
"""Measure the S-event start-scale law of an ordinary MC@NLO-Delta LHE file.

For every S event (#aMCatNLO tag 1) the damping variate is recovered from
SCALUP: u = emscafun((Q - smin)/(smax - smin)) with smin, smax from the
reference scale (top: sum of final-state m_T / 2; dy: final-state invariant
mass; both equal MG7's global_ref_scale, see test_born_response.py). The
signed-weighted density of u is expanded in Legendre polynomials per Born
channel (gg, qq, bb) and written as JSON:

  {"<label>": {"<channel>": {"c": [...], "e": [...], "n": N, "mean_u": .., ...}}}

usage: ulaw.py OUT.json PROC LABEL=FILE.lhe[.gz] [LABEL=FILE ...] [--kmax 4]
"""
import argparse
import gzip
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scale_law as sl  # noqa: E402


def s_events(path):
    op = gzip.open if str(path).endswith('.gz') else open
    with op(path, 'rt') as f:
        for line in f:
            if line.strip() != '<event>':
                continue
            h = next(f).split()
            w, q = float(h[2]), float(h[3])
            parts = [next(f).split() for _ in range(int(h[0]))]
            tag = 0
            for l2 in f:
                if l2.startswith('#aMCatNLO'):
                    tag = int(l2.split()[1])
                if l2.strip() == '</event>':
                    break
            if tag == 1:
                yield w, q, parts


def channel(i1, i2):
    if i1 == 21 and i2 == 21:
        return 'gg'
    if abs(i1) == 5 or abs(i2) == 5:
        return 'bb'
    return 'qq'


def measure(path, proc):
    U, W, CH = [], [], []
    for w, q, parts in s_events(path):
        fin = np.array([[float(x) for x in p[6:11]] for p in parts if int(p[1]) == 1])
        if proc == 'top':
            ref = np.sqrt(fin[:, 0] ** 2 + fin[:, 1] ** 2 + fin[:, 4] ** 2).sum() / 2
        else:
            t = fin[:, :4].sum(0)
            ref = np.sqrt(max(0., t[3] ** 2 - t[0] ** 2 - t[1] ** 2 - t[2] ** 2))
        smin, smax = sl.scale_bounds(ref)
        U.append(float(sl.recover_u(q, smin, smax)))
        W.append(w)
        CH.append(channel(int(parts[0][0]), int(parts[1][0])))
    return np.array(U), np.array(W), np.array(CH)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', type=Path)
    ap.add_argument('proc', choices=('top', 'dy', 'higgs'))
    ap.add_argument('samples', nargs='+')
    ap.add_argument('--kmax', type=int, default=4)
    a = ap.parse_args()
    res = json.loads(a.out.read_text()) if a.out.exists() else {}
    for item in a.samples:
        label, path = item.split('=', 1)
        U, W, CH = measure(path, a.proc)
        entry = {}
        for ch in ['all'] + sorted(set(CH)):
            s = np.ones(len(U), bool) if ch == 'all' else CH == ch
            c, e = sl.legendre_coefficients(U[s], W[s], a.kmax)
            hist = np.histogram(U[s], np.linspace(0, 1, 11), weights=W[s])[0] / W[s].sum() * 10
            entry[ch] = dict(c=c.tolist(), e=e.tolist(), n=int(s.sum()),
                             mean_u=float((U[s] * W[s]).sum() / W[s].sum()),
                             neg_frac=float((W[s] < 0).mean()), hist10=hist.round(4).tolist(),
                             umin=float(U[s].min()), umax=float(U[s].max()))
            print(f'{label} {ch:3s} n={s.sum():7d} <u>={entry[ch]["mean_u"]:.4f} c=' +
                  ' '.join(f'{x:+.4f}({y:.4f})' for x, y in zip(c, e)))
        res[f'{a.proc}:{label}'] = entry
    a.out.write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

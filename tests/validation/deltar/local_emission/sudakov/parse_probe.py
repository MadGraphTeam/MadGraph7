#!/usr/bin/env python3
"""Pair the Born-probe LHE events with their two-list mode-3 records.

Usage: python3 parse_probe.py <data/proc_run> <production_variant>
  reads  <data/proc_run>.lhe.gz and <data/proc_run>.drp.gz
  writes <data/proc_run>.npz  (compact per-event arrays)
         <data/proc_run>_checks.json

production_variant: 1 (ordering 0, pt0 0) or 2 (ordering 1, pt0 0): the
variant equal to the run card, whose t=0 survival must equal the empty
probability computed by the production compete().

Every check below is a hard failure (SystemExit) except the reported
statistics.  Survival is recomputed from the raw marks exactly as
deltar_first.f90:survival_above (strict q > t, marks of a site summed,
min(1, .) for screen 1, product over the sites of one list).
"""
import os
for _k in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_k] = '1'
import gzip
import json
import math
import sys

import numpy as np

NV = 3
VARIANTS = ['ord0_pt0', 'ord1_pt0', 'ord1_pt2']


def read_lhe(path):
    events = []
    with gzip.open(path, 'rt') as f:
        inev = False
        for line in f:
            s = line.strip()
            if s.startswith('<event'):
                inev, block = True, []
                continue
            if s.startswith('</event>'):
                inev = False
                events.append(parse_event(block))
                continue
            if inev:
                block.append(s)
    return events


def parse_event(block):
    head = block[0].split()
    nup = int(head[0])
    ev = {'weight': float(head[2]), 'scalup': float(head[3])}
    parts = []
    for i in range(nup):
        x = block[1 + i].split()
        parts.append((int(x[0]), int(x[1]), int(x[4]), int(x[5]),
                      [float(v) for v in x[6:11]]))
    ev['parts'] = parts
    ev['drp'] = None
    ev['scales'] = {}
    ev['isorh'] = None
    for s in block[1 + nup:]:
        if s.startswith('#aMCatNLO'):
            ev['isorh'] = int(s.split()[1])
            if ' DRP ' in s:
                ev['drp'] = s.split(' DRP ')[1].split()[0]
        if s.startswith('<scales'):
            for tok in s.replace('<scales', '').replace('>', '').split():
                if '=' in tok:
                    k, v = tok.split('=')
                    ev['scales'][k] = float(v.strip("'\""))
    return ev


def read_drp(path):
    recs = {}
    tgrid = None
    cfg = None
    cur = None
    with gzip.open(path, 'rt') as f:
        for line in f:
            x = line.split()
            if not x:
                continue
            tag = x[0]
            if tag == 'TGRID':
                g = [float(v) for v in x[1:]]
                if tgrid is not None and g != tgrid:
                    raise SystemExit('inconsistent TGRID')
                tgrid = g
            elif tag == 'CFG':
                c = x[1:]
                if cfg is not None and c != cfg:
                    raise SystemExit('inconsistent CFG between jobs')
                cfg = c
            elif tag == 'EV':
                cur = {'id': x[1], 'ib': int(x[2]), 'nr': int(x[3]), 'na': int(x[4]),
                       'ny': int(x[5]), 'ends1': int(x[6]), 'naux': int(x[7]),
                       'q0': float(x[8]), 'born': float(x[9]), 'hard': float(x[10]),
                       'empty': [float(x[11])], 'map': {}, 'sv': {}, 'ex': {}, 'mk': []}
            elif tag == 'EM2':
                cur['empty'].append(float(x[1]))
            elif tag == 'PB':
                v = np.array([float(t) for t in x[1:]])
                cur['pb'] = v.reshape(-1, 4)
            elif tag == 'MAP':
                cur['map'][int(x[1])] = tuple(int(t) for t in x[2:6])
            elif tag == 'SV':
                cur['sv'][(int(x[1]), int(x[2]))] = np.array([float(t) for t in x[3:]])
            elif tag == 'EX':
                cur['ex'][(int(x[1]), int(x[2]))] = np.array([float(t) for t in x[3:]])
            elif tag == 'MK':
                cur['mk'].append((int(x[1]), int(x[2]), int(x[3]), int(x[4]), int(x[5]),
                                  float(x[6]), float(x[7]), float(x[8])))
            elif tag == 'END':
                if cur['id'] in recs:
                    raise SystemExit('duplicate probe id %s' % cur['id'])
                recs[cur['id']] = cur
                cur = None
    return recs, np.array(tgrid), cfg


def survival(t, marks):
    """marks: list of (site, q, k) of ONE list. Returns survival_above(t)."""
    tot = {}
    for p, q, k in marks:
        if q > t:
            tot[p] = tot.get(p, 0.0) + k
    out = 1.0
    for p in sorted(tot):
        out *= 1.0 - min(1.0, tot[p])
    return out


def minv(p):
    return p[0] ** 2 - p[1] ** 2 - p[2] ** 2 - p[3] ** 2


def main():
    base, vprod = sys.argv[1], int(sys.argv[2])
    events = read_lhe(base + '.lhe.gz')
    recs, tgrid, cfg = read_drp(base + '.drp.gz')
    nt = len(tgrid)
    n = len(events)
    checks = {'n_lhe': n, 'n_records': len(recs), 'cfg': cfg, 'production_variant': vprod}
    ids = [e['drp'] for e in events]
    if any(i is None for i in ids):
        raise SystemExit('LHE event without DRP tag')
    if len(set(ids)) != n:
        raise SystemExit('duplicate DRP ids in LHE')
    if any(e['isorh'] != 1 for e in events):
        raise SystemExit('non-S event in probe file')
    missing = [i for i in ids if i not in recs]
    if missing:
        raise SystemExit('%d LHE events without record' % len(missing))
    checks['unused_records'] = len(recs) - n

    SV = np.zeros((n, NV, 2, nt))
    EX = np.zeros((n, NV, 2, nt))
    SVI = np.zeros((n, NV, 2, nt))   # ISR legs only (leg <= 2)
    SVF = np.zeros((n, NV, 2, nt))   # FSR legs only
    nmk = np.zeros((n, NV, 2), dtype=np.int32)
    nsite = np.zeros((n, 2), dtype=np.int32)
    kmax = np.zeros((n, NV, 2))
    q0 = np.zeros(n)
    born = np.zeros(n)
    hard = np.zeros(n)
    empty = np.zeros((n, 2))
    scalup = np.zeros(n)
    shat = np.zeros(n)
    idin = np.zeros((n, 2), dtype=np.int32)
    ib = np.zeros(n, dtype=np.int32)
    weight = np.zeros(n)
    nfinal_col = np.zeros(n, dtype=np.int32)
    ptmax_col = np.zeros(n)   # largest pT of a coloured final-state Born parton
    yx = np.zeros(n)          # rapidity of the colour-neutral / heavy system
    mx = np.zeros(n)
    dscal_min = np.zeros(n)   # smallest positive directed scalup_i_j
    dscal_max = np.zeros(n)
    mk_all = []                      # raw marks (event, v, l, site, leg, q, k)
    max_sv_err = max_ex_err = max_empty_err = 0.0
    max_shat_rel = max_pt_abs = 0.0
    nonmono = 0
    top_not_one = 0
    for e_i, ev in enumerate(events):
        r = recs[ev['drp']]
        ins = [p for p in ev['parts'] if p[1] == -1]
        outs = [p for p in ev['parts'] if p[1] == 1]
        idin[e_i] = [ins[0][0], ins[1][0]]
        P = np.array(ins[0][4][:4]) + np.array(ins[1][4][:4])
        # LHE order px py pz E; build (E,px,py,pz)
        sh_lhe = minv([P[3], P[0], P[1], P[2]])
        pb = r['pb']
        Pb = pb[0] + pb[1]
        sh_pb = minv(Pb)
        max_shat_rel = max(max_shat_rel, abs(sh_lhe - sh_pb) / sh_lhe)
        pt_lhe = sorted(math.hypot(p[4][0], p[4][1]) for p in outs)
        pt_pb = sorted(math.hypot(v[1], v[2]) for v in pb[2:] if v[0] > 0)
        if len(pt_lhe) != len(pt_pb):
            raise SystemExit('Born multiplicity mismatch at event %d' % e_i)
        max_pt_abs = max(max_pt_abs, max(abs(a - b) for a, b in zip(pt_lhe, pt_pb)))
        shat[e_i] = sh_lhe
        cols = [p for p in outs if p[2] != 0 or p[3] != 0]
        nfinal_col[e_i] = len(cols)
        ptmax_col[e_i] = max([math.hypot(p[4][0], p[4][1]) for p in cols], default=0.0)
        neutral = [p for p in outs if abs(p[0]) not in (1, 2, 3, 4, 5, 21)]
        X = np.sum([p[4][:4] for p in neutral], axis=0) if neutral else np.zeros(4)
        if neutral:
            mx[e_i] = math.sqrt(max(0.0, X[3] ** 2 - X[0] ** 2 - X[1] ** 2 - X[2] ** 2))
            yx[e_i] = 0.5 * math.log((X[3] + X[2]) / (X[3] - X[2]))
        ds = [v for k, v in ev['scales'].items() if k.startswith('scalup_') and v > 0]
        dscal_min[e_i] = min(ds) if ds else -1
        dscal_max[e_i] = max(ds) if ds else -1
        scalup[e_i] = ev['scalup']
        weight[e_i] = ev['weight']
        q0[e_i], born[e_i], hard[e_i], ib[e_i] = r['q0'], r['born'], r['hard'], r['ib']
        empty[e_i] = r['empty']
        nsite[e_i] = [r['ends1'], r['ny'] - r['ends1']]
        bylist = {}
        for (v, l, p, leg, a, q, k, g) in r['mk']:
            bylist.setdefault((v, l), []).append((p, q, k, leg))
            mk_all.append((e_i, v, l, p, leg, q, k))
        for v in range(1, NV + 1):
            for l in (1, 2):
                mk = bylist.get((v, l), [])
                nmk[e_i, v - 1, l - 1] = len(mk)
                kmax[e_i, v - 1, l - 1] = max([m[2] for m in mk], default=0.0)
                sv_f = r['sv'][(v, l)]
                ex_f = r['ex'][(v, l)]
                for it, t in enumerate(tgrid):
                    s_all = survival(t, [(p, q, k) for p, q, k, leg in mk])
                    SVI[e_i, v - 1, l - 1, it] = survival(t, [(p, q, k) for p, q, k, leg in mk if leg <= 2])
                    SVF[e_i, v - 1, l - 1, it] = survival(t, [(p, q, k) for p, q, k, leg in mk if leg > 2])
                    exv = sum(k for p, q, k, leg in mk if q > t)
                    max_sv_err = max(max_sv_err, abs(s_all - sv_f[it]))
                    max_ex_err = max(max_ex_err, abs(exv - ex_f[it]) / max(1.0, abs(exv)))
                SV[e_i, v - 1, l - 1] = sv_f
                EX[e_i, v - 1, l - 1] = ex_f
                if np.any(np.diff(sv_f) < -1e-15):
                    nonmono += 1
                if abs(sv_f[-1] - 1.0) > 1e-15:
                    top_not_one += 1
                if v == vprod:
                    max_empty_err = max(max_empty_err, abs(sv_f[0] - r['empty'][l - 1]))
    checks.update(max_survival_recompute_err=max_sv_err, max_exponent_recompute_relerr=max_ex_err,
                  max_t0_vs_empty_err=max_empty_err, max_shat_relerr=max_shat_rel,
                  max_born_pt_abs_err=max_pt_abs, nonmonotone_lists=nonmono,
                  lists_not_one_at_6500=top_not_one,
                  weights_equal=bool(np.allclose(weight, weight[0], rtol=1e-6)),
                  all_positive=bool(np.all(weight > 0)))
    tol = {'max_survival_recompute_err': 1e-13, 'max_exponent_recompute_relerr': 1e-12,
           'max_t0_vs_empty_err': 1e-14,
           'max_shat_relerr': 1e-6, 'max_born_pt_abs_err': 1e-5}
    bad = {k: checks[k] for k, v in tol.items() if not checks[k] <= v}
    if bad or nonmono or top_not_one or not (checks['weights_equal'] and checks['all_positive']):
        print(json.dumps(checks, indent=1))
        raise SystemExit('FAILED checks: %s' % bad)
    np.savez_compressed(base + '.npz', tgrid=tgrid, SV=SV, EX=EX, SVI=SVI, SVF=SVF, nmk=nmk,
                        nsite=nsite, kmax=kmax, q0=q0, born=born, hard=hard, empty=empty,
                        scalup=scalup, shat=shat, idin=idin, ib=ib, nfinal_col=nfinal_col,
                        ptmax_col=ptmax_col, yx=yx, mx=mx, dscal_min=dscal_min,
                        dscal_max=dscal_max, ids=np.array(ids),
                        mk=np.array(mk_all, dtype=float).reshape(-1, 7))
    with open(base + '_checks.json', 'w') as f:
        json.dump(checks, f, indent=1)
    print(json.dumps(checks, indent=1))


if __name__ == '__main__':
    main()

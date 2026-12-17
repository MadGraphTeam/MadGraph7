#!/usr/bin/env python3
"""Audit and analyse stock-MG5 madevent LHE files of p p > e+ e- j j.

  jr_lhe.py WORK RUN_DIR [RUN_DIR ...] --cut PTJ [--json OUT]

For every event: parton-level replica of the tests/validation/deltar/shower.cc
analysis (anti-kT R=0.4 on the coloured final-state partons, jets with
|y| < 5, second jet pT), checks of the generation cuts (m_ll > 60, both
partons pT >= PTJ, |eta| <= 5, Delta R >= 0.4), of SCALUP against
H_T/2 = sum_i mT_i/2 over all final-state particles, and of AQCDUP = 0.118.
Running coupling: <(alpha_s(SCALUP)/0.118)^2> with MG7's nn23nlo running
(libjr.so in WORK).  Channel shares by initial state.
"""
import argparse, ctypes, gzip, json, math, re, sys
from pathlib import Path
import numpy as np

CUTS = [30, 50, 75, 100, 150, 200]


def read_events(path):
    with gzip.open(path, 'rt') as f:
        txt = f.read()
    m = re.search(r'Integrated weight \(pb\)\s*:\s*([0-9.eE+-]+)', txt)
    xsec = float(m.group(1))
    m = re.search(r'<init>\s*\n[^\n]*\n\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)', txt)
    if not m:
        raise ValueError(f'missing init record in {path}')
    init, xerr = map(float, m.groups())
    evs = []
    for blk in re.finditer(r'<event>\s*\n(.*?)</event>', txt, re.S):
        lines = [l for l in blk.group(1).split('\n') if l.strip() and not l.lstrip().startswith('<')
                 and not l.lstrip().startswith('#')]
        head = lines[0].split()
        nup = int(head[0])
        w, scal, aqcd = float(head[2]), float(head[3]), float(head[5])
        parts = [l.split() for l in lines[1:1 + nup]]
        evs.append((w, scal, aqcd, parts))
    return xsec, init, xerr, evs


def rap(p):
    e, pz = p[3], p[2]
    return 0.5 * math.log((e + pz) / (e - pz))


def antikt2(partons, R):
    """anti-kT on <= 2 massless partons: merged iff Delta R < R (E-scheme)."""
    if len(partons) == 2:
        a, b = partons
        dphi = abs(math.atan2(a[1], a[0]) - math.atan2(b[1], b[0]))
        dphi = min(dphi, 2 * math.pi - dphi)
        dr = math.hypot(rap(a) - rap(b), dphi)
        if dr < R:
            return [[a[i] + b[i] for i in range(4)]], dr
        return [a, b], dr
    return partons, float('nan')


def analyse(xsec, evs, cut, alphas):
    n = len(evs)
    bad = dict(nparton=0, mll=0, gen_pt=0, gen_eta=0, gen_dr=0, aqcd=0)
    j2 = np.zeros(n)
    ratio = np.zeros(n)
    scale_dev = 0.0
    chan = dict(gg=0, qqbar=0, qg=0, qq=0, b_init=0, c_init=0)
    wsum = 0.0
    for i, (w, scal, aqcd, parts) in enumerate(evs):
        wsum += w
        ini = [int(p[0]) for p in parts if p[1] == '-1']
        fin = [(int(p[0]), [float(v) for v in p[6:10]]) for p in parts if p[1] == '1']
        lep = [q for pid, q in fin if abs(pid) == 11]
        par = [q for pid, q in fin if abs(pid) <= 5 or pid == 21]
        if len(par) != 2 or len(lep) != 2 or len(fin) != 4:
            bad['nparton'] += 1
            continue
        ll = [lep[0][k] + lep[1][k] for k in range(4)]
        if ll[3] ** 2 - ll[0] ** 2 - ll[1] ** 2 - ll[2] ** 2 <= 3600.0:
            bad['mll'] += 1
        pts = [math.hypot(q[0], q[1]) for q in par]
        if min(pts) < cut * (1 - 1e-7):
            bad['gen_pt'] += 1
        if max(abs(rap(q)) for q in par) > 5.0 + 1e-7:
            bad['gen_eta'] += 1
        jets, dr = antikt2(par, 0.4)
        if dr < 0.4 - 1e-7:
            bad['gen_dr'] += 1
        sel = sorted([math.hypot(q[0], q[1]) for q in jets if abs(rap(q)) < 5.0], reverse=True)
        j2[i] = sel[1] if len(sel) > 1 else 0.0
        ht = sum(math.sqrt(max((q[3] + q[2]) * (q[3] - q[2]), 0.0)) for pid, q in fin)
        scale_dev = max(scale_dev, abs(scal / max(2.0, ht / 2) - 1))
        if abs(aqcd - 0.118) > 1e-9:
            bad['aqcd'] += 1
        ratio[i] = (alphas(scal) / 0.118) ** 2
        a, b = ini
        k = 'gg' if a == b == 21 else 'qg' if 21 in (a, b) else 'qqbar' if a * b < 0 else 'qq'
        chan[k] += 1
        if 5 in (abs(a), abs(b)):
            chan['b_init'] += 1
        if 4 in (abs(a), abs(b)):
            chan['c_init'] += 1
    res = dict(n_events=n, xsec_banner=xsec, mean_weight_over_xsec=wsum / n / xsec, bad=bad,
               max_scale_rel_dev=scale_dev,
               channels={k: v / n for k, v in chan.items()},
               running_ratio_mean=float(ratio.mean()), running_ratio_err=float(ratio.std(ddof=1) / math.sqrt(n)))
    res['frac_j2_above'] = {}
    for c in CUTS:
        if c >= cut:
            f = float(np.mean(j2 > c))
            res['frac_j2_above'][str(c)] = dict(frac=f, err=math.sqrt(f * (1 - f) / n))
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('runs', nargs='+', type=Path)
    ap.add_argument('--cut', type=float, required=True)
    ap.add_argument('--json', type=Path)
    a = ap.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import jr_vegas
    F = jr_vegas.Integrand(a.work)
    out = {}
    for r in a.runs:
        xsec, init, xerr, evs = read_events(r / 'unweighted_events.lhe.gz')
        res = analyse(xsec, evs, a.cut, F.alphas)
        res['xsec_init'] = init
        res['xsec_err_init'] = xerr
        out[r.name] = res
        print(r.name, json.dumps({k: res[k] for k in ('n_events', 'xsec_banner', 'bad', 'max_scale_rel_dev',
                                                       'running_ratio_mean', 'frac_j2_above')}))
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == '__main__':
    main()

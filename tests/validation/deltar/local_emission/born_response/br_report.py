#!/usr/bin/env python3
"""Summary tables of the born-response campaign (campaign.sh A-D).

usage: br_report.py [--out DIR] [--ref DIR] [--dest DIR]
  --out  recorder outputs (default local_radiation/born_response/out)
  --ref  local_radiation/ref_limit/out (R, H, M = R - H per real channel;
         read only, used for context columns, never for B*K)
  --dest where tables are written (default: this directory/results)

All B*K numbers are coefficients of sigma(pT(pair) > c) at O(alpha_s^{b+1})
in pb at alpha_s = 0.118 (the units of R). Differences between configurations
on the same Born sample are paired event by event.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from br_analyse import CUTS, EDGES, Sample, plain_coef  # noqa: E402

ROOT = HERE.parents[5]
MAIN = {'top': ['p13', 'p15', 'p13fz', 'p15fz'], 'dy': ['p13', 'p15', 'p13fz', 'p15fz']}
CONTROLS = {
    'top': [('nat_p13', 'max_p13', 'random u vs analytic u (pSet 13)'),
            ('nat_p15fz', 'max_p15fz', 'random u vs analytic u (pSet 15 frozen)'),
            ('max_p15w', 'max_p15', 'wrapper pSet 15 running vs internal pSet 15'),
            ('max_p15', 'max_p13', 'PDF set 15 vs 13 (running)'),
            ('max_p15fz', 'max_p13fz', 'PDF set 15 vs 13 (frozen)'),
            ('max_p13fz', 'max_p13', 'frozen vs running (pSet 13)'),
            ('max_p15fz', 'max_p15', 'frozen vs running (pSet 15)'),
            ('max_p15fz11', 'max_p15fz', 'frozen at 1.1 mu_F vs mu_F'),
            ('max_p15fz_nomec', 'max_p15fz', 'TimeShower:MEcorrections off vs on'),
            ('max_p15fz_nobal', 'max_p15fz', 'no counter-40 compensation (global recoil lost)'),
            ('max_p15fz_nocap', 'max_p15fz', 'FSR dipole scales not capped by the dipole bound')],
    'dy': [('nat_p13', 'max_p13', 'random u vs analytic u (pSet 13)'),
           ('nat_p15fz', 'max_p15fz', 'random u vs analytic u (pSet 15 frozen)'),
           ('max_p15w', 'max_p15', 'wrapper pSet 15 running vs internal pSet 15'),
           ('max_p15', 'max_p13', 'PDF set 15 vs 13 (running)'),
           ('max_p15fz', 'max_p13fz', 'PDF set 15 vs 13 (frozen)'),
           ('max_p13fz', 'max_p13', 'frozen vs running (pSet 13)'),
           ('max_p15fz', 'max_p15', 'frozen vs running (pSet 15)'),
           ('max_p15fz11', 'max_p15fz', 'frozen at 1.1 mu_F vs mu_F')]}
CHANNELS = {'top': ['real_gg', 'real_qg', 'real_qq'], 'dy': ['real_qg', 'real_qq']}


def ref_table(ref, proc):
    """R, H, M per (cut, channel) from ref_limit/out/compare_<proc>.csv."""
    out = {}
    p = ref / f'compare_{proc}.csv'
    if not p.exists():
        return out
    for r in csv.DictReader(open(p)):
        out[(float(r['cut']), r['channel'])] = (float(r['R']), float(r['H']), float(r['H_se']), float(r['M']))
    return out


class Cache:
    def __init__(self, out, proc):
        self.out, self.proc, self.s = out, proc, {}
        st = out / 'status.txt'  # only completed runs (run.sh appends 'TAG 0')
        self.done = {l.split()[0] for l in st.read_text().split('\n') if l.endswith(' 0')} if st.exists() else set()

    def get(self, tag, level=4):
        key = f'{self.proc}_{tag}'
        if key not in self.s:
            if not (self.out / f'{key}.rec.csv').exists() or key not in self.done:
                return None
            self.s[key] = Sample(self.out, key, self.proc, level, 0.118)
        return self.s[key]


def sel(smp, label):
    return smp.selections().get(label, np.zeros(len(smp.ie), bool))


def fmt(m, e, nd=2):
    return f'{m:.{nd}f} ± {e:.{nd}f}'


def main_table(c, proc, ref, lines, rows):
    lines.append(f'\n### {proc}: B·K_PY on the true Born sample (analytic-u start scale)\n')
    hdr = '| cut | R | M (ref_limit) |' + ''.join(f' B·K {t} |' for t in MAIN[proc]) \
        + ''.join(f' (B·K−M)/R {t} |' for t in MAIN[proc])
    lines.append(hdr)
    lines.append('|' + '---|' * (3 + 2 * len(MAIN[proc])))
    for cut in CUTS:
        R, H, Hse, M = ref.get((cut, 'all'), (np.nan,) * 4)
        cells, rel = [], []
        for t in MAIN[proc]:
            smp = c.get('max_' + t)
            if smp is None:
                cells.append('—'); rel.append('—'); continue
            m, e = smp.coef(sel(smp, 'all'), cut)
            cells.append(fmt(m, e))
            rel.append(f'{100 * (m - M) / R:+.2f}% ± {100 * np.hypot(e, Hse) / R:.2f}')
            rows.append(dict(proc=proc, table='main', config=t, label='all', lo=cut, hi='inf', coef=m, se=e,
                             R=R, M_ref=M, H_ref=H, H_ref_se=Hse))
        lines.append(f'| >{cut:g} | {R:.1f} | {M:.1f} | ' + ' | '.join(cells) + ' | ' + ' | '.join(rel) + ' |')


def load_law(path, proc, label):
    """Legendre start-scale law per Born channel from ulaw.py output."""
    import json
    if path is None or not Path(path).exists():
        return None
    d = json.loads(Path(path).read_text()).get(f'{proc}:{label}')
    if d is None:
        return None
    law = {ch: v['c'] for ch, v in d.items() if ch != 'all' and v['n'] >= 2000}
    law['all'] = d['all']['c']
    return law


def law_table(c, proc, ref, lines, rows, law, label):
    """B*K with the measured native S-start law (instead of uniform u)."""
    if law is None:
        return
    lines.append(f'\n### {proc}: B·K_PY with the measured native S-start law ({label}), recommended values\n')
    lines.append('Law: Legendre density of u per Born channel, c_k = ' +
                 '; '.join(f'{ch}: ' + ', '.join(f'{x:+.4f}' for x in v) for ch, v in law.items()) + '\n')
    cfgs = [t for t in MAIN[proc] if c.get('max_' + t) is not None]
    lines.append('| cut | R | M (ref_limit) |' + ''.join(f' B·K {t} |' for t in cfgs) + ' law − uniform (p15fz) |'
                 + ''.join(f' (B·K−M)/R {t} |' for t in cfgs))
    lines.append('|' + '---|' * (4 + 2 * len(cfgs)))
    for cut in CUTS:
        R, H, Hse, M = ref.get((cut, 'all'), (np.nan,) * 4)
        cells, rel, shift = [], [], ''
        for t in cfgs:
            smp = c.get('max_' + t)
            om = smp.omega_law(law)
            m, e = smp.coef(sel(smp, 'all'), cut, omega=om)
            cells.append(fmt(m, e))
            rel.append(f'{100 * (m - M) / R:+.2f}% ± {100 * np.hypot(e, Hse) / R:.2f}')
            rows.append(dict(proc=proc, table='native_law', config=t, label='all', lo=cut, hi='inf', coef=m, se=e,
                             R=R, M_ref=M, H_ref=H, H_ref_se=Hse, law=label))
            if t == 'p15fz':
                d = smp.per_event(sel(smp, 'all'), cut, omega=om) - smp.per_event(sel(smp, 'all'), cut)
                shift = f'{d.mean():+.2f} ({100 * d.mean() / R:+.2f}%)'
        lines.append(f'| >{cut:g} | {R:.1f} | {M:.1f} | ' + ' | '.join(cells) + f' | {shift} | ' + ' | '.join(rel) + ' |')
    lines.append('\n| bin [GeV] |' + ''.join(f' {t} |' for t in cfgs))
    lines.append('|' + '---|' * (1 + len(cfgs)))
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        cells = []
        for t in cfgs:
            smp = c.get('max_' + t)
            m, e = smp.coef(sel(smp, 'all'), lo, hi, omega=smp.omega_law(law))
            cells.append(fmt(m, e))
            rows.append(dict(proc=proc, table='native_law_diff', config=t, label='all', lo=lo, hi=hi, coef=m, se=e,
                             law=label))
        lines.append(f'| {lo:g}–{hi:g} | ' + ' | '.join(cells) + ' |')


def paired(a, b, mask_a, mask_b, lo, hi=np.inf):
    ya, yb = a.per_event(mask_a, lo, hi), b.per_event(mask_b, lo, hi)
    d = ya - yb
    return d.mean(), d.std(ddof=1) / np.sqrt(len(d))


def control_table(c, proc, ref, lines, rows):
    lines.append(f'\n### {proc}: paired controls (same Born events), difference in pb and in % of R\n')
    lines.append('| A − B | what | ' + ' | '.join(f'>{x:g}' for x in CUTS[:6]) + ' |')
    lines.append('|' + '---|' * 8)
    for ta, tb, what in CONTROLS[proc]:
        a, b = c.get(ta), c.get(tb)
        if a is None or b is None:
            continue
        cells = []
        for cut in CUTS[:6]:
            R = ref.get((cut, 'all'), (np.nan,))[0]
            m, e = paired(a, b, sel(a, 'all'), sel(b, 'all'), cut)
            cells.append(f'{m:+.2f}±{e:.2f} ({100 * m / R:+.2f}%)')
            rows.append(dict(proc=proc, table='control', config=f'{ta}-{tb}', label='all', lo=cut, hi='inf',
                             coef=m, se=e, R=R))
        lines.append(f'| {ta} − {tb} | {what} | ' + ' | '.join(cells) + ' |')


def damping_table(c, proc, ref, lines, rows, cfg='max_p15fz'):
    """Sensitivity to the damping law: the shower records of the Q = smax run
    re-weighted with no damping, or with the damping evaluated at the
    emitted parton's kinematic pT instead of the evolution pT."""
    smp = c.get(cfg)
    if smp is None:
        return
    lines.append(f'\n### {proc}: damping sensitivity ({cfg}, same records, paired), change in pb and % of R\n')
    lines.append('| variant | ' + ' | '.join(f'>{x:g}' for x in CUTS[:6]) + ' |')
    lines.append('|' + '---|' * 7)
    for var, what in (('none', 'no damping (start at smax)'), ('ptemit', 'damping at kinematic pT of emission')):
        om = smp.omega_alt(var)
        cells = []
        for cut in CUTS[:6]:
            R = ref.get((cut, 'all'), (np.nan,))[0]
            d = smp.per_event(sel(smp, 'all'), cut, omega=om) - smp.per_event(sel(smp, 'all'), cut)
            m, e = d.mean(), d.std(ddof=1) / np.sqrt(len(d))
            cells.append(f'{m:+.2f}±{e:.2f} ({100 * m / R:+.2f}%)')
            rows.append(dict(proc=proc, table='damping', config=f'{cfg}:{var}', label='all', lo=cut, hi='inf',
                             coef=m, se=e, R=R))
        lines.append(f'| {what} | ' + ' | '.join(cells) + ' |')


def channel_table(c, proc, ref, lines, rows, cfg='p15fz'):
    lines.append(f'\n### {proc}: real-channel and ISR/FSR split, {cfg} vs production p13\n')
    labs = CHANNELS[proc] + (['ISR', 'FSR', 'born_bb'] if proc == 'top' else ['born_bb'])
    lines.append('| cut | label | M (ref_limit) | B·K p13 | B·K ' + cfg + ' | (B·K−M)/R ' + cfg + ' |')
    lines.append('|---|---|---|---|---|---|')
    a, b = c.get('max_p13'), c.get('max_' + cfg)
    for cut in (10, 20, 30, 50, 100):
        for lab in labs:
            ch = lab.replace('real_', '')
            R, H, Hse, M = ref.get((float(cut), ch), (np.nan,) * 4)
            m1, e1 = a.coef(sel(a, lab), cut)
            m2, e2 = b.coef(sel(b, lab), cut)
            Rall = ref.get((float(cut), 'all'), (np.nan,))[0]
            rel = f'{100 * (m2 - M) / Rall:+.2f}%' if np.isfinite(M) else '—'
            lines.append(f'| >{cut} | {lab} | {M:.1f} | {fmt(m1, e1)} | {fmt(m2, e2)} | {rel} |')
            for t, m, e in (('p13', m1, e1), (cfg, m2, e2)):
                rows.append(dict(proc=proc, table='channel', config=t, label=lab, lo=cut, hi='inf', coef=m, se=e,
                                 R=R, M_ref=M))


def diff_table(c, proc, lines, rows):
    lines.append(f'\n### {proc}: differential B·K_PY (pb per bin)\n')
    cfgs = [t for t in MAIN[proc] if c.get('max_' + t) is not None]
    lines.append('| bin [GeV] | ' + ' | '.join(cfgs) + ' |')
    lines.append('|' + '---|' * (1 + len(cfgs)))
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        cells = []
        for t in cfgs:
            smp = c.get('max_' + t)
            m, e = smp.coef(sel(smp, 'all'), lo, hi)
            cells.append(fmt(m, e))
            rows.append(dict(proc=proc, table='differential', config=t, label='all', lo=lo, hi=hi, coef=m, se=e))
        lines.append(f'| {lo:g}–{hi:g} | ' + ' | '.join(cells) + ' |')


def born_channels(smp):
    return {'gg': smp.bornch == 'gg', 'qq': (smp.bornch == 'qq') & ~smp.bornb, 'bb': smp.bornb}


def lambda_table(c, proc, lines, rows, laws=None):
    """S-sample estimates at lambda = 1/4, 1/8, 1/16 corrected by the exact
    per-Born-channel S/B (from the true Born sample) vs the true Born B*K."""
    born = c.get('max_p13')
    if born is None:
        return
    lines.append(f'\n### {proc}: λ→0 check, S samples (pSet 13, LHE start scales) vs true Born\n')
    lines.append('Each S estimate divides every event by the S/B of its Born channel (S sample vs true Born '
                 'cross sections). Δu: minus the true Born with uniform u; Δlaw: minus the true Born '
                 'reweighted to the start-scale law measured on that same S sample (ulaw.py), which is '
                 'the law the S events actually carry. Errors of Δ combine both samples.\n')
    lines.append('| sample | S/B (gg, qq, bb) | ' + ' | '.join(f'>{x:g}' for x in (10, 20, 30, 50, 75)) + ' |')
    lines.append('|' + '---|' * 7)
    bw = {k: born.w[m].sum() / born.n for k, m in born_channels(born).items()}
    ref_cells = []
    for cut in (10, 20, 30, 50, 75):
        m, e = born.coef(sel(born, 'all'), cut)
        ref_cells.append(fmt(m, e))
    lines.append('| true Born (max_p13) | 1 | ' + ' | '.join(ref_cells) + ' |')
    for lev in (2, 3, 4, 8):
        s = c.get(f'd{lev}keep_p13', level=lev)
        if s is None:
            continue
        sw = {k: s.w[m].sum() / s.n for k, m in born_channels(s).items()}
        ratios = {k: sw[k] / bw[k] for k in bw if bw[k] > 0}
        cells = []
        for cut in (10, 20, 30, 50, 75):
            y = np.zeros(s.n)
            for k, m in born_channels(s).items():
                if k not in ratios:
                    continue
                y += s.per_event(m[s.ie], cut) / ratios[k]
            m_, e_ = y.mean(), y.std(ddof=1) / np.sqrt(s.n)
            mb, eb = born.coef(sel(born, 'all'), cut)
            cells.append(f'{m_:.2f}±{e_:.2f} (Δu {m_ - mb:+.2f}±{np.hypot(e_, eb):.2f})')
            rows.append(dict(proc=proc, table='lambda', config=f'd{lev}', label='all', lo=cut, hi='inf',
                             coef=m_, se=e_, born=mb, born_se=eb))
        rs = ', '.join(f'{ratios[k]:.4f}' for k in ('gg', 'qq', 'bb') if k in ratios)
        law = (laws or {}).get(lev)
        if law is not None:
            om = born.omega_law(law)
            for j, cut in enumerate((10, 20, 30, 50, 75)):
                ml, el = born.coef(sel(born, 'all'), cut, omega=om)
                r = rows[-5 + j]
                cells[j] = cells[j].replace(')', f'; Δlaw {r["coef"] - ml:+.2f}±{np.hypot(r["se"], el):.2f})')
                r.update(born_law=ml, born_law_se=el)
        lines.append(f'| S λ=2^-{lev} | {rs} | ' + ' | '.join(cells) + ' |')


def plain_table(out, c, proc, lines, rows):
    tags = sorted(out.glob(f'{proc}_plain*_s*.csv'))
    tags = [t for t in tags if not t.name.endswith(('evt.csv', 'coef.csv', 'rec.csv')) and t.stem in c.done]
    if len({p.stem.split('plain')[1].split('_')[0] for p in tags}) < 3:
        return
    lines.append(f'\n### {proc}: direct weak shower (no veto) vs veto-all recorder, pSet 13 running\n')
    lines.append('Coefficient = σ(pT>c)·0.118/α_PY. Fit c(α) = c0 + c1·(α/0.118) + c2·(α/0.118)² '
                 '(weighted least squares over all seeds); c0 must equal B·K.\n')
    data = {}
    for p in tags:
        k = int(p.stem.split('plain')[1].split('_')[0])
        m, e, n = plain_coef(out, p.stem, proc, 4, 0.118 / k)
        data.setdefault(k, []).append((m, e))
    rec = c.get('nat_p13')
    lines.append('| cut | ' + ' | '.join(f'α/{k}' for k in sorted(data)) + ' | fit c0 | recorder (native u) | c0 − rec |')
    lines.append('|' + '---|' * (4 + len(data)))
    for j, cut in enumerate(CUTS[:6]):
        xs, ys, es, cells = [], [], [], []
        for k in sorted(data):
            ms = np.array([d[0][j] for d in data[k]]); ee = np.array([d[1][j] for d in data[k]])
            w = 1 / ee ** 2
            mm, me = (ms * w).sum() / w.sum(), 1 / np.sqrt(w.sum())
            cells.append(fmt(mm, me))
            xs.append(1. / k); ys.append(mm); es.append(me)
        xs, ys, es = map(np.array, (xs, ys, es))
        A = np.vstack([np.ones_like(xs), xs, xs ** 2]).T / es[:, None]
        cov = np.linalg.inv(A.T @ A)
        par = cov @ A.T @ (ys / es)
        mr, er = rec.coef(sel(rec, 'all'), cut)
        lines.append(f'| >{cut:g} | ' + ' | '.join(cells) + f' | {fmt(par[0], np.sqrt(cov[0, 0]))} | {fmt(mr, er)} | '
                     f'{par[0] - mr:+.2f}±{np.hypot(np.sqrt(cov[0, 0]), er):.2f} |')
        rows.append(dict(proc=proc, table='plain', config='fit_c0', label='all', lo=cut, hi='inf', coef=par[0],
                         se=np.sqrt(cov[0, 0]), rec=mr, rec_se=er))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', type=Path, default=ROOT / 'local_radiation/born_response/out')
    ap.add_argument('--ref', type=Path, default=HERE / 'inputs')
    ap.add_argument('--dest', type=Path, default=HERE / 'results')
    ap.add_argument('--proc', nargs='+', default=['top', 'dy'])
    ap.add_argument('--ulaw', type=Path, default=ROOT / 'local_radiation/born_response/ulaw.json',
                    help='ulaw.py output holding "<proc>:<label>" entries')
    ap.add_argument('--ulaw-label', default='d8')
    a = ap.parse_args()
    a.dest.mkdir(parents=True, exist_ok=True)
    lines, rows = ['# Born-response summary tables (generated by br_report.py)'], []
    for proc in a.proc:
        c = Cache(a.out, proc)
        ref = ref_table(a.ref, proc)
        b = c.get('max_p13')
        if b is not None:
            m, e = b.born()
            lines.append(f'\n## {proc}\n\nTrue Born sample: N = {b.n}, σ_B/λ^b = {m:.3f} pb '
                         f'(MG LO integration uncertainty ±0.12%, a common normalisation of every B·K).')
        main_table(c, proc, ref, lines, rows)
        law_table(c, proc, ref, lines, rows, load_law(a.ulaw, proc, a.ulaw_label), a.ulaw_label)
        control_table(c, proc, ref, lines, rows)
        damping_table(c, proc, ref, lines, rows)
        channel_table(c, proc, ref, lines, rows)
        diff_table(c, proc, lines, rows)
        lambda_table(c, proc, lines, rows, {lev: load_law(a.ulaw, proc, f'd{lev}') for lev in (2, 3, 4, 8)})
        plain_table(a.out, c, proc, lines, rows)
    (a.dest / 'summary.md').write_text('\n'.join(lines) + '\n')
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('proc', 'table', 'config', 'label', 'lo', 'hi'), k))
    with open(a.dest / 'summary.csv', 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        w.writeheader()
        for r in rows:
            w.writerow({k: (f'{v:.6g}' if isinstance(v, float) else v) for k, v in r.items()})
    print('\n'.join(lines))


if __name__ == '__main__':
    main()

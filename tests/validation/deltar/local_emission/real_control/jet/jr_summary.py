#!/usr/bin/env python3
"""Combine the madevent production (4 independent seeds per cut) and the
independent VEGAS cross-check into the reference table.

  jr_summary.py JET_REAL_DIR [--out-csv results_prod.csv --out-json summary.json --out-md summary.md]

JET_REAL_DIR (local_radiation/jet_real) holds me_eejj/Events/c{CUT}_s{SEED}/,
lhe_audit.json (jr_lhe.py) and xcheck/results/jet_pt{CUT}_prod.json.
Use --archive with the checked-in results/ for a replay from compact records.
"""
import argparse, json, math, re
from pathlib import Path
import numpy as np

CUTS = [30, 50, 75, 100, 150, 200]
SEEDS = [1, 2, 3, 4]


def banner_xsec(run):
    txt = next(run.glob('*_banner.txt')).read_text()
    m = re.search(r'<init>\s*\n[^\n]*\n\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)', txt)
    if not m:
        import gzip
        with gzip.open(run / 'unweighted_events.lhe.gz', 'rt') as f:
            head = f.read(200000)
        m = re.search(r'<init>\s*\n[^\n]*\n\s*([0-9.eE+-]+)\s+([0-9.eE+-]+)', head)
    return float(m.group(1)), float(m.group(2))


def combine(vals, errs):
    v, e = np.array(vals), np.array(errs)
    w = 1 / e ** 2
    mean = float((w * v).sum() / w.sum())
    quoted = float(1 / math.sqrt(w.sum()))
    scatter = float(v.std(ddof=1) / math.sqrt(len(v))) if len(v) > 1 else 0.0
    chi2 = float((((v - mean) / e) ** 2).sum())
    return dict(value=mean, err_quoted=quoted, err_scatter=scatter, err=max(quoted, scatter),
                chi2=chi2, ndf=len(v) - 1)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('dir', type=Path)
    ap.add_argument('--archive', action='store_true', help='read rates and errors from the LHE audit')
    ap.add_argument('--out-csv', type=Path)
    ap.add_argument('--out-json', type=Path)
    ap.add_argument('--out-md', type=Path)
    a = ap.parse_args()
    audit = json.loads((a.dir / 'lhe_audit.json').read_text())
    folder = a.dir if a.archive else a.dir / 'xcheck' / 'results'

    def available(run):
        return run.name in audit if a.archive else (run / 'unweighted_events.lhe.gz').is_file()

    def cross_section(run):
        if not a.archive:
            return banner_xsec(run)
        row = audit[run.name]
        return row['xsec_init'], row['xsec_err_init']

    out, md = {}, []
    for c in CUTS:
        runs = [a.dir / 'me_eejj' / 'Events' / f'c{c}_s{s}' for s in SEEDS]
        if not all(available(r) for r in runs):
            raise ValueError(f'incomplete madevent series at {c} GeV')
        fx, fe, rx, re_ = [], [], [], []
        per = []
        for r in runs:
            x, e = cross_section(r)
            au = audit[r.name]
            ratio, rerr = au['running_ratio_mean'], au['running_ratio_err']
            fx.append(x); fe.append(e)
            rx.append(x * ratio); re_.append(x * ratio * math.hypot(e / x, rerr / ratio))
            per.append(dict(run=r.name, fixed=x, err=e, running=x * ratio, n=au['n_events'],
                            bad=sum(au['bad'].values()), channels=au['channels']))
        me = dict(fixed=combine(fx, fe), running=combine(rx, re_), runs=per)
        # channel shares averaged over seeds
        me['channels'] = {k: float(np.mean([p['channels'][k] for p in per])) for k in per[0]['channels']}
        # VEGAS: dedicated runs at this cut (prod, prod2: independent adaptations)
        vruns = []
        for tag in ('prod', 'prod2'):
            vf = folder / f'jet_pt{c}_{tag}.json'
            if vf.exists():
                r = json.loads(vf.read_text())['results'][str(c)]
                vruns.append({k: dict(value=v['value'], err=max(v['err_batches'], v['err_within']))
                              for k, v in r.items()})
        vg = None
        if vruns:
            vg = {}
            for k in vruns[0]:
                cmb = combine([v[k]['value'] for v in vruns], [v[k]['err'] for v in vruns])
                # with two runs, inflate by sqrt(chi2/ndf) if > 1 instead of using a 2-point scatter
                infl = math.sqrt(cmb['chi2'] / cmb['ndf']) if cmb['ndf'] > 0 else 1.0
                vg[k] = dict(value=cmb['value'], err=cmb['err_quoted'] * max(1.0, infl), nruns=len(vruns),
                             runs=[v[k] for v in vruns])
        # extra madevent checks
        extra = {}
        for name in (f'c{c}_hi', f'c{c}_sde2'):
            r = a.dir / 'me_eejj' / 'Events' / name
            if available(r):
                x, e = cross_section(r)
                extra[name] = dict(value=x, err=e)
        me['extra_runs'] = extra
        # independent-Jacobian check (jr_check_ps.py): dedicated run at this cut or a lower-cut run
        cps = None
        for lo in CUTS:
            f = folder / f'checkps_pt{lo}.json'
            if lo <= c and f.exists():
                r = json.loads(f.read_text())['results'].get(str(c))
                if r and (cps is None or r['err'] < cps['err']):
                    cps = dict(value=r['value'], err=r['err'], run_cut=lo)
        me['checkps'] = cps
        rec = dict(madevent=me, vegas=vg)
        # recommended reference: VEGAS (unbiased frozen-grid estimator); madevent is the cross-check
        for key in ('fixed', 'running'):
            if vg:
                g, m = vg[key], me[key]
                rec[key] = dict(value=g['value'], err=g['err'], source='vegas',
                                pull_vegas_minus_madevent=(g['value'] - m['value']) / math.hypot(g['err'], m['err']))
            else:
                rec[key] = dict(value=me[key]['value'], err=me[key]['err'], source='madevent',
                                pull_vegas_minus_madevent=None)
        out[str(c)] = rec
        f, rn = rec['fixed'], rec['running']
        mf = me['fixed']
        ex = '; '.join(f"{k.split('_', 1)[1]}: {v['value']:.5g} ± {v['err']:.2g}" for k, v in extra.items())
        md.append(f"| {c} | {f['value']:.5g} ± {f['err']:.2g} | {100 * f['err'] / f['value']:.2f}% | "
                  f"{rn['value']:.5g} ± {rn['err']:.2g} | {f['source']}"
                  + (f" ({vg['fixed']['nruns']} run{'s' if vg['fixed']['nruns'] > 1 else ''})" if vg else '')
                  + f" | {mf['value']:.5g} ± {mf['err']:.2g} (χ²={mf['chi2']:.1f}/{mf['ndf']}) | "
                  + (f"{f['pull_vegas_minus_madevent']:+.1f} |" if vg else '— |') + f" {ex} | "
                  + (f"{me['checkps']['value']:.5g} ± {me['checkps']['err']:.2g} (run at {me['checkps']['run_cut']}) |" if me['checkps'] else '— |'))
    # consistency: higher cuts estimated from the events of lower-cut madevent runs
    xc = []
    for i, lo in enumerate(CUTS):
        mlo = out[str(lo)]['madevent']['fixed']
        for hi in CUTS[i + 1:]:
            fr = [audit[f'c{lo}_s{s}']['frac_j2_above'][str(hi)]['frac'] for s in SEEDS
                  if f'c{lo}_s{s}' in audit]
            f = float(np.mean(fr))
            ferr = max(float(np.std(fr, ddof=1) / math.sqrt(len(fr))),
                       math.sqrt(f * (1 - f) / (20000 * len(fr))))
            est = f * mlo['value']
            eerr = math.hypot(ferr * mlo['value'], f * mlo['err'])
            ref = out[str(hi)]['madevent']['fixed']
            pull = (est - ref['value']) / math.hypot(eerr, ref['err'])
            xc.append(dict(lo=lo, hi=hi, estimate=est, err=eerr, dedicated=ref['value'], pull=pull))
            out[str(hi)].setdefault('from_lower_cut_runs', []).append(xc[-1])
    pulls = np.array([x['pull'] for x in xc])
    md.append('')
    md.append(f'Lower-cut madevent runs evaluated at higher cuts: {len(xc)} pairs, '
              f'mean pull {pulls.mean():+.2f}, rms {math.sqrt((pulls ** 2).mean()):.2f}, max |pull| {abs(pulls).max():.2f}')
    head = ['| pT(j2) > [GeV] | fixed α_s = 0.118, reference [pb] | rel. | running α_s(μ_R) [pb] | source | madevent 4×20k seeds (sde 1) | pull VEGAS−madevent | extra madevent runs | independent-Jacobian check |',
            '|---|---|---|---|---|---|---|---|---|']
    text = '\n'.join(head + md)
    print(text)
    if a.out_md:
        a.out_md.write_text(text + '\n')
    if a.out_json:
        a.out_json.write_text(json.dumps(out, indent=1))
    if a.out_csv:
        lines = ['proc,cut_GeV,lambda_power,sigma_fixed_pb,err_pb,sigma_running_pb,err_running_pb']
        for c in CUTS:
            r = out[str(c)]
            lines.append(f"jet,{c},2,{r['fixed']['value']:.8g},{r['fixed']['err']:.3g},"
                         f"{r['running']['value']:.8g},{r['running']['err']:.3g}")
        a.out_csv.write_text('\n'.join(lines) + '\n')


if __name__ == '__main__':
    main()

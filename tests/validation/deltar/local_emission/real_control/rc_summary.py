#!/usr/bin/env python3
"""Collect rc_vegas.py production results into tables.

  rc_summary.py WORK [--tag prod]

For each process and cut the quoted value is the dedicated run (lower cut =
that cut). Its error is max(pooled within-batch, batch-scatter) error. Every
run with a lower cut also estimates the higher cuts from independent points;
those estimates are listed as pulls against the dedicated value. Writes
WORK/results/summary_TAG.{md,csv,json}.
"""
import argparse
import json
from pathlib import Path

import numpy as np

CUTS = [10, 20, 30, 50, 75, 100, 150, 200]
NQCD = {'top': 3, 'dy': 1}


def load(work, tag):
    runs = {}
    for f in sorted((work / 'results').glob(f'*_{tag}.json')):
        if f.name.startswith('summary_'):
            continue
        d = json.loads(f.read_text())
        runs[(d['meta']['proc'], int(d['meta']['ptmin']))] = d
    return runs


def err(r):
    return max(r['err_within'], r['err_batches'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('--tag', default='prod')
    a = ap.parse_args()
    runs = load(a.work, a.tag)
    rows = []
    md = []
    for proc in ('top', 'dy'):
        md.append(f'\n### {proc}: sigma_R(pT(pair) > cut) [pb], lambda=1\n')
        md.append('| cut [GeV] | fixed alpha_s=0.118 | rel. err | running alpha_s(mu_R) | rel. err '
                  '| gg | qqbar | qg | b-init. | c-init. | pulls of lower-cut runs |')
        md.append('|---|---|---|---|---|---|---|---|---|---|---|')
        for c in CUTS:
            d = runs.get((proc, c))
            if d is None:
                md.append(f'| {c} | missing | | | | | | | | | |')
                continue
            r = d['results'][str(c)]
            fx, rn = r['fixed'], r['running']
            ef, er = err(fx), err(rn)
            fr = {k: r[k]['value'] / fx['value'] for k in ('gg', 'qqbar', 'qg', 'b_init', 'c_init')}
            pulls = []
            for c0 in CUTS:
                if c0 >= c or (proc, c0) not in runs:
                    continue
                o = runs[(proc, c0)]['results'][str(c)]['fixed']
                pulls.append((o['value'] - fx['value']) / np.hypot(err(o), ef))
            ps = ' '.join(f'{p:+.1f}' for p in pulls)
            md.append(f'| {c} | {fx["value"]:.5f} ± {ef:.5f} | {100 * ef / fx["value"]:.3f}% '
                      f'| {rn["value"]:.5f} ± {er:.5f} | {100 * er / rn["value"]:.3f}% '
                      f'| {fr["gg"]:.4f} | {fr["qqbar"]:.4f} | {fr["qg"]:.4f} | {fr["b_init"]:.4f} '
                      f'| {fr["c_init"]:.4f} | {ps} |')
            rows.append(dict(proc=proc, cut=c, fixed=fx['value'], fixed_err=ef,
                             fixed_err_within=fx['err_within'], fixed_err_batches=fx['err_batches'],
                             running=rn['value'], running_err=er, lambda_power=NQCD[proc],
                             points=d['meta']['points'] * d['meta']['batches'],
                             **{f'frac_{k}': v for k, v in fr.items()}, pulls=pulls))
    out = a.work / 'results' / f'summary_{a.tag}'
    out.with_suffix('.md').write_text('\n'.join(md) + '\n')
    out.with_suffix('.json').write_text(json.dumps(rows, indent=1))
    with out.with_suffix('.csv').open('w') as f:
        f.write('proc,cut_GeV,lambda_power,sigma_fixed_pb,err_pb,sigma_running_pb,err_running_pb\n')
        for r in rows:
            f.write(f"{r['proc']},{r['cut']},{r['lambda_power']},{r['fixed']:.8g},{r['fixed_err']:.3g},"
                    f"{r['running']:.8g},{r['running_err']:.3g}\n")
    print('\n'.join(md))


if __name__ == '__main__':
    main()

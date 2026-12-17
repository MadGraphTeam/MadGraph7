#!/usr/bin/env python3
"""Collect hc_vegas.py production results into tables.

  hc_summary.py WORK [--tag prod]

For each cut the quoted value is the dedicated run (lower cut = that cut),
error = max(pooled within-batch, batch scatter). Lower-cut runs estimate the
higher cuts from independent points; they are listed as pulls. Writes
WORK/results/summary_TAG.{md,json} and two CSVs in the real_control schema,
both with proc='higgs':
  summary_TAG.csv            MG7's real channel set (gg -> Hg, qg/gq/q~g/gq~ -> Hq),
                             i.e. the weak-coupling target of an MG7 matched run;
  summary_TAG_full_qqbar.csv all tree 2->2 channels, adding q q~ -> H g, which
                             MG7's aMC@NLO export of p p > x0 [QCD] does not contain.
"""
import argparse
import json
from pathlib import Path

import numpy as np

CUTS = [10, 20, 30, 50, 75, 100, 150, 200]
POWER = 3  # alpha_s^3: one g_s at the emission and alpha_s in the Wilson coefficient, squared


def load(work, tag):
    runs = {}
    for f in sorted((work / 'results').glob(f'higgs_pt*_{tag}.json')):
        d = json.loads(f.read_text())
        runs[int(d['meta']['ptmin'])] = d
    return runs


def err(r):
    return max(r['err_within'], r['err_batches'])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('--tag', default='prod')
    a = ap.parse_args()
    runs = load(a.work, a.tag)
    rows, md = [], []
    md.append('| pT(H) > [GeV] | MG7 set, fixed 0.118 | rel. | MG7 set, running | rel. '
              '| full (+ q qbar), fixed | rel. | full, running | q qbar share | gg | qg | b-init | c-init '
              '| analytic/MG5 - 1 | pulls of lower-cut runs (MG7 set) |')
    md.append('|' + '---|' * 15)
    for c in CUTS:
        d = runs.get(c)
        if d is None:
            md.append(f'| {c} | missing |' + ' |' * 13)
            continue
        r = d['results'][str(c)]
        m, mr, f, fr = r['mg7'], r['mg7_running'], r['full'], r['full_running']
        sh = {k: r[k]['value'] / f['value'] for k in ('gg', 'qqbar', 'qg', 'b_init', 'c_init')}
        ana = r['full_analytic']['value'] / f['value'] - 1
        pulls = []
        for c0 in CUTS:
            if c0 >= c or c0 not in runs:
                continue
            o = runs[c0]['results'][str(c)]['mg7']
            pulls.append((o['value'] - m['value']) / np.hypot(err(o), err(m)))
        md.append(f'| {c} | {m["value"]:.5f} ± {err(m):.5f} | {100 * err(m) / m["value"]:.3f}% '
                  f'| {mr["value"]:.5f} ± {err(mr):.5f} | {100 * err(mr) / mr["value"]:.3f}% '
                  f'| {f["value"]:.5f} ± {err(f):.5f} | {100 * err(f) / f["value"]:.3f}% '
                  f'| {fr["value"]:.5f} ± {err(fr):.5f} '
                  f'| {sh["qqbar"]:.4f} | {sh["gg"]:.4f} | {sh["qg"]:.4f} | {sh["b_init"]:.4f} | {sh["c_init"]:.4f} '
                  f'| {ana:.1e} | {" ".join(f"{p:+.1f}" for p in pulls)} |')
        pts = d['meta']['points'] * d['meta']['batches']
        for proc, fx, rn in (('higgs', m, mr), ('higgs_full', f, fr)):
            rows.append(dict(proc=proc, cut=c, fixed=fx['value'], fixed_err=err(fx),
                             fixed_err_within=fx['err_within'], fixed_err_batches=fx['err_batches'],
                             running=rn['value'], running_err=err(rn), lambda_power=POWER, points=pts,
                             **{f'frac_{k}': v for k, v in sh.items()}, analytic_minus_1=ana,
                             pulls=pulls if proc == 'higgs' else []))
    out = a.work / 'results' / f'summary_{a.tag}'
    out.with_suffix('.md').write_text('\n'.join(md) + '\n')
    out.with_suffix('.json').write_text(json.dumps(rows, indent=1))
    # weak_limit.py --benchmark accepts only known process names, so the two
    # channel sets go to separate files, both with proc='higgs' (passing both
    # at once is refused there as a duplicate).
    for suffix, proc in (('', 'higgs'), ('_full_qqbar', 'higgs_full')):
        with out.with_name(out.name + suffix).with_suffix('.csv').open('w') as fcsv:
            fcsv.write('proc,cut_GeV,lambda_power,sigma_fixed_pb,err_pb,sigma_running_pb,err_running_pb\n')
            for r in rows:
                if r['proc'] == proc:
                    fcsv.write(f"higgs,{r['cut']},{r['lambda_power']},{r['fixed']:.8g},{r['fixed_err']:.3g},"
                               f"{r['running']:.8g},{r['running_err']:.3g}\n")
    print('\n'.join(md))


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""A first-order null observable from the multiplicity of extra jets.

The inclusive count and the probability for at least one jet agree at
first order. Subtract the two *on each event*, keeping their covariance.
See DISTRIBUTIONS.md for selections, limits and the interpretation.
"""
import argparse
from collections import defaultdict
import gzip
import json
from pathlib import Path
import re
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
from analyse import moments, sample
from distributions import sha, write_csv
from spectra import validate_scales
from weak_limit import POWER, fit, read, variation


def project(data, proc):
    """Return the inclusive count, event count and further-jet observables."""
    count = data['nj']
    if (not np.isfinite(count).all() or np.any(count < 0)
            or not np.all(count == np.floor(count))):
        raise ValueError('invalid multiplicity')
    lead, second = data['j1_pt'], data['j2_pt']
    for rank, x in enumerate((lead, second), 1):
        if not np.array_equal(np.isfinite(x), count >= rank):
            raise ValueError('jet rank disagrees with multiplicity')
    if np.any(second > lead):
        raise ValueError('jets out of order')
    if proc == 'jet':
        count = np.where(lead > 30, np.maximum(count - 1., 0.), 0.)
    out = dict(inclusive=count, at_least_one=(count >= 1), further=np.maximum(count - 1., 0.),
               at_least_two=(count >= 2))
    if proc != 'jet':
        for cut in (20, 30, 50):
            out['second_'+str(cut)] = (second > cut)
    return {k: data['w']*v for k, v in out.items()}


def measurement(work, cfg, summary):
    proc, tag = cfg['process'], cfg['tag']
    level, mode = int(cfg['level']), int(cfg['mode'])
    if (level < 0 or int(summary['level']) != level or int(summary['mode']) != mode
            or cfg.get('standard') == 'True' or mode not in (0, 3)
            or int(cfg['folds']) != 2 or (proc == 'jet' and float(cfg['ptj']) != 30)
            or (mode == 3 and (variation(cfg) is not None or int(cfg['kernel']) != 1
                               or cfg['sudakov_remnant'] != 'True' or cfg['fixed_hard'] != 'True'))):
        raise ValueError(f'{tag}: mismatched sample')
    src, = (work/'runs'/tag/'Events').glob('*/events.lhe.gz')
    prefix = work/'observables'/tag
    report = json.loads(prefix.with_suffix('.report.json').read_text())
    header = prefix.with_suffix('.summary.txt').read_text()
    if (not report['checks'] or not all(r['ok'] for r in report['checks'])
            or cfg['lhe'] != report['input_sha256'] or cfg['lhe'] != sha(src)
            or int(re.search(r'^seed = (\d+)', header, re.M)[1]) != int(summary['seed'])
            or 'jets = anti-kT R=0.4 pTmin=10 |y|<5\n' not in header):
        raise ValueError(f'{tag}: original run does not match the archive')
    with gzip.open(src, 'rt') as lhe:
        alpha = np.fromiter((float(next(lhe).split()[5]) for line in lhe
                             if line.strip() == '<event>'), dtype=float)
    if len(alpha) != int(summary['n']):
        raise ValueError(f'{tag}: missing LHE event')
    validate_scales(prefix, header, alpha, level)
    data, info = sample(work, proc, cfg['tag'].split('_', 1)[1], ['nj', 'j1_pt', 'j2_pt'],
                        directory=src.parent)
    if (info['n'] != int(summary['n']) or info['hash'] != summary['hash']
            or info['failed'] or info['flagged']
            or not np.isclose(info['shower_pb'], float(summary['shower_pb']), rtol=1.e-10)):
        raise ValueError(f'{tag}: event or normalization mismatch')
    projected = project(data, proc)
    lam = 2.**-level
    unit = lam**POWER[proc]
    mu, cov = moments(np.column_stack(list(projected.values()))/unit, info['dJ']/info['J'])
    if (not np.isclose(mu[0]-mu[1], mu[2], rtol=1.e-9, atol=1.e-9)
            or not np.isclose(cov[2, 2], cov[0, 0]+cov[1, 1]-2*cov[0, 1],
                              rtol=1.e-9, atol=1.e-9)):
        raise ValueError('eventwise jet identity failed')
    digest = sha(prefix.with_suffix('.csv'))
    for n, (name, v) in enumerate(projected.items()):
        yield dict(tag=tag, process=proc, mode=mode, level=level, lam=lam, observable=name,
                   count=np.count_nonzero(v), negative=np.count_nonzero(v<0),
                   signed_pb=mu[n]*unit, se_pb=np.sqrt(cov[n,n])*unit,
                   scaled_pb=mu[n], scaled_se_pb=np.sqrt(cov[n,n]), shower_sha256=digest)


def extrapolate(rows):
    """Test for a surviving first-order component, including in the difference."""
    groups = defaultdict(dict)
    for r in rows:
        key = (r['process'], r['observable'], str(r['mode']))
        lam = float(r['lam'])
        if lam in groups[key]:
            raise ValueError('duplicate level')
        groups[key][lam] = r
    for proc, obs in sorted({k[:2] for k in groups}):
        methods = {}
        for mode in ('0', '3'):
            d = groups[proc, obs, mode]
            methods[mode] = {x: (float(r['scaled_pb']), float(r['scaled_se_pb']))
                             for x, r in d.items() if int(r['count']) >= 25}
        a, b = methods['0'], methods['3']
        methods['3-0'] = {x: (b[x][0]-a[x][0], np.hypot(a[x][1], b[x][1]))
                          for x in a.keys() & b.keys()}
        for mode, points in methods.items():
            if mode != '3-0' and obs in ('inclusive', 'at_least_one'):
                continue
            for degree in (1, 2):
                if len(points) < degree+2:
                    continue
                info = fit(points, 0., 0., degree)
                yield dict(process=proc, observable=obs, mode=mode, **info)


def run(work, archive, name):
    cfgs = list(read(archive/(name+'_inputs.csv')))
    summaries = {r['tag']: r for r in read(archive/(name+'_summary.csv'))}
    for records, key in ((cfgs, 'lhe'), (cfgs, 'seed'), (summaries.values(), 'seed')):
        if len({r[key] for r in records}) != len(cfgs):
            raise ValueError('reused sample or random seed')
    rows = [r for c in cfgs for r in measurement(work, c, summaries[c['tag']])]
    tests = list(extrapolate(rows))
    write_csv(archive/(name+'_extra.csv'), rows)
    write_csv(archive/(name+'_extra_tests.csv'), tests)


if __name__ == '__main__':
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument('work', type=Path)
    cli.add_argument('archive', type=Path)
    cli.add_argument('--name', default='first_weak')
    opts = cli.parse_args()
    run(opts.work, opts.archive, opts.name)

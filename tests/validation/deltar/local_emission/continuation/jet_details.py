#!/usr/bin/env python3
"""Add jet observables to a seeded shower with a strict event-by-event replay."""
import argparse
import gzip
import itertools
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from handoff import inputs, load_table, sha

EXTRA = 'llj1_pt,llj1_dphi,j3_pt,jet_ht,nj20,nj30,nj50,nj100'


def check_data(d):
    """Kinematic identities independent of the counterterm or shower model."""
    one = d['nj'] > 0
    two = d['nj'] > 1
    three = d['nj'] > 2
    pair = one & np.isfinite(d['ll_pt'])
    if (np.any(d['status']) or not np.isfinite(d['nj']).all()
            or np.any((d['nj'] < 0) | (d['nj'] != np.floor(d['nj'])))
            or not np.isfinite(d['jet_ht']).all() or np.any(d['jet_ht'] < 0) or not np.array_equal(d['ievt'], np.arange(len(one)))
            or not np.array_equal(np.isfinite(d['j1_pt']), one)
            or not np.array_equal(np.isfinite(d['j2_pt']), two)
            or not np.array_equal(np.isfinite(d['j3_pt']), three)
            or not np.array_equal(np.isfinite(d['llj1_pt']), pair)):
        raise ValueError('inconsistent flags, multiplicities or missing values')
    if (np.any(d['j2_pt'][two] > d['j1_pt'][two]) or np.any(d['j3_pt'][three] > d['j2_pt'][three]) or
            np.any(d['jet_ht'] + 1e-5 < sum(np.nan_to_num(d[k]) for k in ('j1_pt', 'j2_pt', 'j3_pt')))):
        raise ValueError('inconsistent jet ordering or scalar sum')
    high = d['nj']
    for cut in (20, 30, 50, 100):
        count = d['nj'+str(cut)]
        if np.any((count < 0) | (count > high) | (count != np.floor(count))):
            raise ValueError('inconsistent jet multiplicity')
        for j in (1, 2, 3):
            pt = d[f'j{j}_pt']
            if np.any(((count >= j) != (pt > cut)) & (pt != cut)):
                raise ValueError('multiplicity disagrees with jet pT')
        high = count
    available = pair & (d['ll_pt'] > 1.e-9)
    if not np.array_equal(np.isfinite(d['llj1_dphi']), available):
        raise ValueError('missing or spurious azimuth')
    a = d['ll_pt'][available]
    b = d['j1_pt'][available]
    phi = d['llj1_dphi'][available]
    # Check squared pT with a tolerance for printed nine-digit momenta.
    resid = d['llj1_pt'][available]**2 - (a*a + b*b + 2*a*b*np.cos(phi))
    if not np.all((phi >= 0.) & (phi < np.pi + 1e-8) & (np.abs(resid) < 4e-8*(a+b)**2)):
        raise ValueError('dilepton plus jet vector sum failed')


def verify(old, new):
    # The first campaign predates the optional FSR veto counter. That
    # campaign never vetoes. Require every existing field to replay exactly.
    with old.with_suffix('.ceiling.csv').open() as a, new.with_suffix('.ceiling.csv').open() as b:
        h1, h2 = next(a).strip(), next(b).strip()
        if h2 not in (h1, h1 + ',n_veto'):
            raise ValueError('incompatible emission audit')
        extra = ',0' if h1 != h2 else ''
        for j, (x, y) in enumerate(itertools.zip_longest(a, b)):
            if x is None or y is None or x.rstrip() + extra != y.rstrip():
                raise ValueError(f'emission audit changed in replay at event {j}')
    with old.with_suffix('.csv').open() as a, new.with_suffix('.csv').open() as b:
        if next(b).strip() != next(a).strip() + ',' + EXTRA:
            raise ValueError('unexpected extra columns')
        for j, (x, y) in enumerate(itertools.zip_longest(a, b)):
            if x is None or y is None or not y.startswith(x.rstrip() + ','):
                raise ValueError(f'event {j} changed in replay')
    names = ['ievt', 'status', 'nj', 'll_pt', 'j1_pt', 'j2_pt'] + EXTRA.split(',')
    d = load_table(new.with_suffix('.csv'), names)
    check_data(d)
    return len(d['ievt'])


def main(work, out, driver, tag):
    src, old, meta, _, _, params, header = inputs(work, tag)
    if 'jets = anti-kT R=0.4 pTmin=10 |y|<5\n' not in header:
        raise ValueError('wrong jet definition')
    new = out/tag
    if old.resolve() == new.resolve():
        raise ValueError('choose a separate replay directory')
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        temp = Path(tmp)/'events.lhe'
        with gzip.open(src, 'rb') as a, temp.open('wb') as b:
            shutil.copyfileobj(a, b)
        cmd = [str(driver), '--lhe', str(temp), '--out', str(new), *params, '--jet-details']
        with new.with_suffix('.log').open('w') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
    n = verify(old, new)
    record = dict(tag=tag, n=n, settings=params, driver_sha256=sha(driver),
                  lhe_sha256=meta['input_sha256'], original_sha256=sha(old.with_suffix('.csv')),
                  audit_sha256=sha(new.with_suffix('.ceiling.csv')), csv_sha256=sha(new.with_suffix('.csv')))
    new.with_suffix('.jet.json').write_text(json.dumps(record, indent=2)+'\n')
    print(tag, n, 'exact replays with additional jet observables', flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('work', type=Path)
    p.add_argument('tags', nargs='+')
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--driver', type=Path, required=True)
    args = p.parse_args()
    for tag in args.tags:
        main(args.work, args.out, args.driver, tag)

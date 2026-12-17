#!/usr/bin/env python3
"""Signed spectra and sign-resolved parton-level records for the four benchmarks.

Extract *unnormalized* bin integrals, including underflows, overflows and
events outside an analysis selection. The same total event count is used
for all classes, signs and analysis selections. See DISTRIBUTIONS.md.
"""
import argparse
import csv
import gzip
import json
import math
from pathlib import Path
import re
import shutil
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE/'continuation')]
from spectra import class_labels, validate_scales, lhe_columns
from analyse import load_table, matrix, moments, sample, PT
from analyse_histories import audit, conditional_shift
from analyse_sources import compare
from handoff import sha

COLOURLESS = {
    'dy': [0, 1, 2, 3, 4, 6, 8, 10, 15, 20, 30, 40, 50, 65, 80, 100, 130, 170, 230],
    'higgs': [0, 2, 4, 5, 8, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 130, 170, 220, 300],
    'top': [0, 5, 10, 15, 20, 25, 30, 40, 50, 60, 80, 100, 125, 150, 200, 250, 320, 400, 550],
    'jet': [0, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 130, 170, 230],
}
# -1 is a separate bin for a missing object or failed analysis cut.
JET = [-1, 10, 15, 20, 25, 30, 35, 40, 50, 60, 80, 100, 130, 170, 230]
RECOIL = [-1, 0, 2, 4, 6, 8, 10, 15, 20, 25, 30, 40, 50, 65, 80, 100, 130, 170]
MULT = [0, 1, 2, 3, 4, 5]
LLM = [0, 60, 70, 76, 80, 84, 86, 88, 89, 90, 91, 92, 93, 94, 96, 98, 102, 106, 120, 150]
TOPM = [346, 360, 380, 400, 420, 450, 480, 520, 560, 600, 700, 800, 950, 1200, 1500]
RAPIDITY = [0, .25, .5, .75, 1., 1.25, 1.5, 1.75, 2., 2.25, 2.5, 3., 3.5, 4.]
# Equal log(pT) intervals, with additional rows below 250 MeV and
# above 512 GeV. For V+j, -1 also records a missing analysis jet.
LOG_BINS = [0.] + [.25*2**(i/3) for i in range(34)]
JET_EXTRAS = ['llj1_pt', 'llj1_dphi', 'j3_pt', 'jet_ht', 'nj20', 'nj30', 'nj50', 'nj100']


def axes(proc, jets):
    """Names and lower edges. The final bin includes overflow."""
    key = PT[proc][0]
    result = {key: COLOURLESS[proc], key[:-2]+'absy': RAPIDITY,
              'j1_pt': JET, 'j2_pt': JET, 'nj': MULT, 'j1_absy': [-1, 0, .5, 1, 1.5, 2, 2.5, 3, 3.5, 4]}
    if proc != 'jet':
        result['born_pt'] = LOG_BINS
    elif jets:
        result['born_pt'] = [-1] + LOG_BINS
    if proc in ('dy', 'jet'):
        result['ll_m'] = LLM
        result['cos_cs'] = [i/10 for i in range(-10, 10)]
    if proc == 'top':
        result['tt_m'] = TOPM
        result['t_pt'] = [0, 20, 40, 60, 80, 100, 120, 150, 180, 210, 250, 300, 350, 400, 500]
    if jets:
        if proc in ('dy', 'jet'):
            result['llj1_pt'] = RECOIL
            result['llj1_dphi'] = [-1, 0, 1, 1.5, 2, 2.25, 2.5, 2.7, 2.8, 2.9, 3., 3.05, 3.1, 3.12]
        result.update(j3_pt=JET, jet_ht=[0, 10, 20, 30, 40, 60, 80, 100, 140, 200, 300, 500])
        result.update({f'nj{cut}': MULT for cut in (20, 30, 50, 100)})
    return result


def add_jets(data, tag, old, jetdir, source):
    path = jetdir / tag
    report = json.loads(path.with_suffix('.jet.json').read_text())
    if (report['tag'] != tag or report['n'] != len(data['w']) or report['lhe_sha256'] != source
            or report['audit_sha256'] != sha(path.with_suffix('.ceiling.csv'))
            or report['original_sha256'] != sha(old.with_suffix('.csv'))
            or report['csv_sha256'] != sha(path.with_suffix('.csv'))):
        raise ValueError(f'{tag}: additional jet data differ from the verified replay')
    data.update(load_table(path.with_suffix('.csv'), JET_EXTRAS))
    for key in ['llj1_pt', 'llj1_dphi']:
        data[key] = np.where(data['j1_pt'] > 30., data[key], np.nan)
    return report['csv_sha256']


def extra_moments(data, proc, tag, rel, group, bound):
    """Signed cross sections inclusive in every extra jet or in events with one.

    For Z+j require the analysis jet at pT > 30 GeV at every threshold.
    For thresholds above 30 the leading jet has to pass that threshold too.
    """
    for cut in (10, 20, 30, 50, 100):
        key = 'nj' if cut == 10 else f'nj{cut}'
        if key not in data:
            continue
        jets = data[key]
        if proc == 'jet':
            jets = np.where(data['j1_pt'] > 30., np.maximum(jets-1, 0), 0)
        w = data['w']
        values = w[:, None]*np.column_stack((jets, jets >= 1, np.maximum(jets-1, 0), jets >= 2))
        mu, cov = moments(values, rel)
        if not np.allclose(mu[0], mu[1]+mu[2], rtol=2.e-10, atol=1.e-10):
            raise ValueError('extra-jet sum failed')
        shift, _ = conditional_shift(values, group, bound, rel)
        for j, obs in enumerate(('inclusive', 'at_least_one', 'further', 'at_least_two')):
            yield dict(tag=tag, pt=cut, observable=obs, pb=mu[j],
                       se_pb=math.sqrt(max(0., cov[j,j])), mint_change_pb=shift[j])


def bin_sample(tag, stage, data, settings, cls, limits, group, bound, rel):
    bins, signs, covs = [], [], {}
    w = data['w']
    # Correcting clipping can change the signed total as well as its shape.
    total_shift = conditional_shift(w[:, None], group, bound, rel)[0][0]
    for var, edges in settings.items():
        if var not in data:
            continue
        # The first visible bin must not silently take flow, e.g. an absent
        # jet or a Born event in a rapidity bin. For m_tt and m_ll allow
        # the small roundoff of the hard lower edge.
        x = data[var]
        if (edges[0] != -1 or var == 'cos_cs') and (not np.isfinite(x).all() or np.min(x) < edges[0]-1.e-5):
            raise ValueError(f'{tag}: unexpected underflow in {stage} {var}, min={np.min(x)}')
        if np.isinf(x).any():
            raise ValueError(f'{tag}: infinite {var}')
        scores = matrix(data, var, edges)
        mean, cov = moments(scores, rel)
        shift, err = conditional_shift(scores, group, bound, rel)
        if not np.isclose(mean.sum(), w.mean()) or not np.isclose(shift.sum(), total_shift, atol=1e-8):
            raise ValueError('inclusive rate changed')
        covs[stage, var] = (mean, cov)
        for k, lo in enumerate(edges):
            high = edges[k+1] if k+1 < len(edges) else 'inf'
            base = dict(tag=tag, stage=stage, var=var, low=lo, high=high)
            hit = scores[:, k] != 0.
            n, neg = int(hit.sum()), int((hit & (w < 0.)).sum())
            bins.append(dict(base, n=n, neg=neg, pb=mean[k], se_pb=math.sqrt(max(0., cov[k,k])),
                             mint_change_pb=shift[k], mint_se_pb=err[k]))
            if stage == 'LHE' or var in ('tt_pt', 'h_pt', 'll_pt', 'llj1_pt', 'j2_pt', 'tt_m'):
                for name in limits:
                    chosen = hit & (cls == name)
                    for direction in (1, -1):
                        count = int((chosen & (w*direction > 0)).sum())
                        signs.append(dict(base, cls=name, sign=direction, n=count,
                                          pb=direction*count*abs(w[0])/len(w)))
    return bins, signs, covs


def scan(work, tag, jetdir=None):
    proc, label = tag.split('_', 1)
    export = work/'runs'/tag
    src, = (export/'Events').glob('*/events.lhe.gz')
    old = work/'observables'/tag
    report = json.loads(old.with_suffix('.report.json').read_text())
    digest = sha(src)
    if (not report['checks'] or not all(c['ok'] for c in report['checks'])
            or digest != report['input_sha256']):
        raise ValueError(f'{tag}: source or audit failed')
    header = old.with_suffix('.summary.txt').read_text()
    mode = int(re.search(r'\bdeltar_mode=(\d+)', header)[1])
    seed = int(re.search(r'^seed = (\d+)', header, re.M)[1])
    settings = axes(proc, jetdir is not None)
    names = [k.replace('_absy', '_y') for k in settings if k not in JET_EXTRAS and k != 'born_pt']
    d, meta = sample(work, proc, label, names, directory=src.parent)
    if mode not in (0, 3) or meta['failed'] or meta['flagged']:
        raise ValueError(f'{tag}: incomplete run or failed shower')
    classes, allowed = class_labels(old, mode, d)
    jets_hash = add_jets(d, tag, old, jetdir, digest) if jetdir is not None else ''
    key = PT[proc][0]
    name = key[:-2]
    if 'born_pt' in settings:
        d['born_pt'] = d['llj1_pt'] if proc == 'jet' else d[key]
    d[name+'absy'] = np.abs(d[name+'y'])
    d['j1_absy'] = np.abs(d['j1_y'])
    with tempfile.TemporaryDirectory(dir=work) as tmp:
        plain = Path(tmp)/'events.lhe'
        with gzip.open(src, 'rb') as a, plain.open('wb') as b:
            shutil.copyfileobj(a, b)
        weight, alpha, pt, mass, rap, j2 = np.array(list(lhe_columns(plain, proc))).T
        group, bound = audit(export, plain, meta, virtual=0)
    if not np.array_equal(weight, d['w']):
        raise ValueError('unpaired LHE weights')
    validate_scales(old, header, alpha, None)
    hard = {'w': weight, key: pt, name+'m': mass, name+'absy': np.abs(rap)}
    if proc == 'jet':
        hard['j2_pt'] = j2
    else:
        hard['born_pt'] = pt
    rel = meta['dJ']/meta['J']
    bins, signs, covs = [], [], {}
    for stage, data in [('LHE', hard), ('PS', d)]:
        b, s, c = bin_sample(tag, stage, data, settings, classes, allowed, group, bound, rel)
        bins.extend(b)
        signs.extend(s)
        covs.update(c)
    extras = list(extra_moments(d, proc, tag, rel, group, bound))
    delta = re.search(r'^mode_header = (\w+)', header, flags=re.M)[1]
    info = dict(tag=tag, process=proc, method=delta, n=meta['n'], neg=int((weight < 0.).sum()),
                seed=seed, J=meta['J'], dJ=meta['dJ'], I=meta['I'], dI=meta['dI'],
                signed=weight.mean(), signed_se=moments(weight[:,None], rel)[1][0,0]**.5,
                lhe_sha256=digest, ps_sha256=sha(old.with_suffix('.csv')), jet_sha256=jets_hash)
    return info, bins, signs, extras, covs


def compare_observables(ref, other):
    a, b = ref[0], other[0]
    if (a['process'] != b['process'] or a['seed'] == b['seed']
            or a['lhe_sha256'] == b['lhe_sha256']):
        raise ValueError('need independent samples for the same process')
    if a['tag'] == b['tag']:
        raise ValueError('a tag cannot be its own reference')
    for (stage, variable), (mean, cov) in other[-1].items():
        if stage != 'PS' or (stage, variable) not in ref[-1]:
            continue
        m0, c0 = ref[-1][stage, variable]
        # A missing object never fills a finite bin. Exclude it from the
        # test of the absolute fiducial distribution, but retain all passing
        # bins, including overflow. No rate has been divided out.
        edges = axes(a['process'], True)[variable]
        start = int(edges[0] == -1 and variable != 'cos_cs')
        def sub(m, c):
            return m[start:], c[start:, start:]
        test = compare(sub(m0, c0), sub(mean, cov))
        yield dict(reference=a['tag'], tag=b['tag'], var=variable, **test)


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        if not rows:
            raise ValueError(f'empty output {path}')
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)


def export(work, out, groups, jets, prefix='first_dist', benchmarks=None, all_jets=False):
    """Process one or more lists of samples. The first tag is the reference."""
    dest = dict(runs=[], bins=[], signs=[], extra=[], tests=[])
    used = set()
    if benchmarks:
        with benchmarks.open() as f:
            bench = {r['tag']: r for r in csv.DictReader(f)}
    for tags in groups:
        ref = None
        for tag in tags:
            if tag in used:
                raise ValueError(f'duplicate tag {tag}')
            used.add(tag)
            sample_data = scan(work, tag, jets if jets and
                               (tag.startswith('jet_') or all_jets) else None)
            info, bins, signs, extras, _ = sample_data
            if benchmarks:
                r = bench[tag]
                if (r['sha256'] != info['lhe_sha256'] or int(r['all_events']) != info['n']
                        or int(r['all_neg']) != info['neg']):
                    raise ValueError(f'benchmark diverged at {tag}')
            dest['runs'].append(info)
            dest['bins'].extend(bins)
            dest['signs'].extend(signs)
            dest['extra'].extend(extras)
            if ref:
                dest['tests'].extend(compare_observables(ref, sample_data))
            else:
                ref = sample_data
            print(tag, info['n'], 'validated', len(bins), 'bins', flush=True)
    out.mkdir(parents=True, exist_ok=True)
    for key, rows in dest.items():
        if rows:
            write_csv(out/f'{prefix}_{key}.csv', rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('--group', nargs='+', action='append', required=True)
    parser.add_argument('--jets', type=Path, help='output of continuation/jet_details.py')
    parser.add_argument('--all-jets', action='store_true', help='require extended jet replays for every sample')
    parser.add_argument('--prefix', default='first_dist')
    parser.add_argument('--benchmarks', type=Path, help='verified page-one sign table')
    a = parser.parse_args()
    if a.all_jets and not a.jets:
        parser.error('--all-jets requires --jets')
    export(a.work, a.out, a.group, a.jets, a.prefix, a.benchmarks, a.all_jets)

#!/usr/bin/env python3
"""Diagnose the generation jet cut separately from the output jet selection.

A different generation cut defines a different event ensemble. Compare
signed cross sections only after the same shower and output selection.
Use the unmodified, fully folded mode-1 Δ samples for the sign attribution.
"""
import argparse
from pathlib import Path
import re

import numpy as np

from analyse import moments, write
from analyse_guarded import get_run
from analyse_histories import conditional_shift
from analyse_paired import transfer_drop
from analyse_signs import composition, jet_migration, pure_jet_loss, read_run
from replicas import JET_SEEDS, SCALES, read
from sources import boundary_cases, profile_cases

EDGES = (0, 10, 20, 30, 40, 50, 60, 80, 100, 150)


def check_cuts(header, summary, case):
    for key, value in [('ptj', case.generation_pt), ('jetradius', case.generation_radius),
                       ('jetalgo', 1.)]:
        matches = re.findall(r'(?im)^\s*([-+0-9.eEdD]+)\s*=\s*' + key + r'\b', header)
        if len(matches) != 1 or float(matches[0].lower().replace('d', 'e')) != value:
            raise ValueError(f'{case.name}: wrong {key}')
    if 'jets = anti-kT R=0.4 pTmin=10 |y|<5\n' not in summary:
        raise ValueError('inconsistent analysis jets')


def selections(pt, w, keep, failed, strata, ratio, rel):
    """Cumulative signed rates, with all LHE rows in each denominator."""
    if not np.isfinite(w).all() or np.any(np.isinf(pt)) or not len(w):
        raise ValueError('invalid input')
    for edge in EDGES:
        mask = (pt >= edge) if edge else np.ones_like(w, dtype=bool)
        y = (w * mask)[:, None]
        mean, cov = moments(y, rel)
        pred, pred_cov = moments(y * keep[:, None], rel)
        diff, diff_cov = moments(y * (keep - 1)[:, None], rel)
        audit, audit_se = conditional_shift(y, strata, ratio, rel)
        yield dict(output_ptmin=edge, n=mask.sum(), neg=np.count_nonzero(mask & (w < 0)),
                   negative_cut_H=np.count_nonzero(mask & failed & (w < 0)),
                   signed_pb=mean[0], error_pb=cov[0, 0]**.5,
                   paired_pb=pred[0], paired_error_pb=pred_cov[0, 0]**.5,
                   shift_pb=diff[0], shift_error_pb=diff_cov[0, 0]**.5,
                   mint_estimate_pb=audit[0], mint_error_pb=audit_se[0])


def repeated_selections(pt, nominal, w, keep, failed, strata, ratio, rel):
    """Average shower replicas within each hard event before taking errors."""
    if (pt.ndim != 2 or not len(pt) or pt.shape != nominal.shape or pt.shape[1] != len(w)
            or np.isinf(pt).any() or np.isinf(nominal).any()):
        raise ValueError('invalid shower arrays')
    for edge in EDGES:
        prob = (pt >= edge).mean(0) if edge else np.ones_like(w)
        ref = (nominal >= edge).mean(0) if edge else np.ones_like(w)
        y = w*prob
        diff = w*(prob-ref)
        cols = [y, diff]
        if keep is not None:
            cols.extend((y*keep, y*(keep-1)))
        mean, cov = moments(np.column_stack(cols), rel)
        err = np.sqrt(cov.diagonal())
        # Compare with the untruncated weights at fixed observed stream
        # and channel counts. Preserve covariance for the paired change.
        audit, audit_se = conditional_shift(np.column_stack(cols), strata, ratio, rel)
        removed, _ = conditional_shift(np.column_stack((prob, prob*(w < 0))), strata, ratio)
        denom = prob.mean() + removed[0]
        corrected = ((prob[w < 0].sum()/len(w) + removed[1]) / denom if denom > 0 else '')
        yield dict(output_ptmin=edge, replicas=len(pt), n_mean=prob.sum(),
                   neg_mean=prob[w < 0].sum(), cut_H_neg_mean=prob[(w < 0) & failed].sum(),
                   signed_pb=mean[0], error_pb=err[0], shower_delta_pb=mean[1],
                   shower_delta_error_pb=err[1],
                   paired_pb=mean[2] if keep is not None else '',
                   paired_error_pb=err[2] if keep is not None else '',
                   shift_pb=mean[3] if keep is not None else '',
                   shift_error_pb=err[3] if keep is not None else '',
                   mint_estimate_pb=audit[0], mint_error_pb=audit_se[0],
                   mint_transfer_pb=audit[3] if keep is not None else '',
                   mint_transfer_error_pb=audit_se[3] if keep is not None else '',
                   mint_unclipped_fraction=corrected)


def replica_pt(folder, case, info, data, scale, count):
    tag = case.name
    label = tag if scale == 'nominal' else f'{tag}_{scale}'
    pt = []
    for i in range(1, count+1):
        prefix = folder/f'jet_{label}_{i}'
        result = read(prefix, info, JET_SEEDS[tag]+i, ['j1_pt'])
        if result['status'].any() or any(not np.array_equal(data[key], result[key])
                                        for key in ('ievt', 'w_lhe', 'isorh')):
            raise ValueError(f'{prefix}: invalid shower or event order')
        config = prefix.with_suffix('.summary.txt').read_text()
        factors = re.findall(r'(Time|Space)Shower:renormMultFac\s*=\s*(\S+)', config)
        if scale == 'nominal':
            if any(float(factor) != 1 for _, factor in factors):
                raise ValueError(f'{prefix}: non-nominal shower')
        elif {kind: float(value) for kind, value in factors} != dict.fromkeys(
                ('Time', 'Space'), SCALES[scale]):
            raise ValueError(f'{prefix}: wrong scale variation')
        pt.append(result['j1_pt'])
    return np.stack(pt)


def examine(work, traces, case, out, replicas=None, count=12):
    tag = case.name
    data, info, groups, ratio, lhe = get_run(work, 'jet', case, ['j1_pt'])
    trace, obs, digest, summary = read_run(traces/f'jet_{tag}'/'trace.npz',
                                           work/'observables', 'jet', tag, case.mode, profile=1)
    with lhe.open() as stream:
        check_cuts(stream.read(262144).split('</header>', 1)[0], summary, case)
    parts = composition('jet', tag, trace)
    if (info['negV'] != parts['negV'] or info['negH']+info['negS'] != parts['neg']
            or not np.array_equal(obs[0], data['w'])):
        raise ValueError('audit and trace disagree')
    keep = trace['keep']
    settings = dict(run=tag, generation_pt=case.generation_pt, generation_R=case.generation_radius)
    failed = (trace['kind'] == 2) & pure_jet_loss(trace)
    if (failed & (data['w'] < 0)).sum() != parts['h_jet_cut']:
        raise ValueError('jet-cut count mismatch')
    rel = info['dJ']/info['J']
    if case.mode == 1:
        drop, error = transfer_drop(data['w'] < 0, keep)
        out['samples'].append(dict(info, **settings, drop=drop, drop_error=error, fingerprint=digest))
        out['composition'].append(parts)
        out['migration'].extend(jet_migration(tag, trace))
        for item in selections(data['j1_pt'], data['w'], keep, failed, groups, ratio, rel):
            out['cumulative'].append(dict(**settings, **item))
    if replicas:
        baseline = replica_pt(replicas, case, info, data, 'nominal', count)
        for scale in (['nominal', *SCALES] if tag == 'symminspect' else ['nominal']):
            pt = baseline if scale == 'nominal' else replica_pt(replicas, case, info, data, scale, count)
            # Mode 2 is already transferred. Its keep must never be applied again.
            k = keep if case.mode == 1 else None
            for item in repeated_selections(pt, baseline, data['w'], k, failed, groups, ratio, rel):
                out['replicas'].append(dict(**settings, mode=case.mode, scale=scale, **item))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('controls', type=Path, help='profile exports')
    p.add_argument('traces', type=Path, help='profile traces')
    p.add_argument('work', type=Path, help='boundary exports with traces/ subdirectory')
    p.add_argument('out', type=Path)
    p.add_argument('--cases', nargs='+', choices=[c.name for c in boundary_cases()])
    p.add_argument('--replicas', type=Path, help='jet-cut outputs of replicas.py')
    p.add_argument('--count', type=int, default=12)
    opt = p.parse_args()
    out = {key: [] for key in ('samples', 'composition', 'migration', 'cumulative')}
    if opt.replicas:
        out['replicas'] = []
    for case in profile_cases('jet'):
        if case.name == 'symminspect' or (opt.replicas and case.name == 'symmetric'):
            examine(opt.controls, opt.traces, case, out, opt.replicas, opt.count)
    for case in boundary_cases():
        if not opt.cases or case.name in opt.cases:
            examine(opt.work, opt.work/'traces', case, out, opt.replicas, opt.count)
    opt.out.mkdir(parents=True, exist_ok=True)
    for key, rows in out.items():
        write(opt.out/f'boundary_{key}.csv', rows)


if __name__ == '__main__':
    main()

#!/usr/bin/env python3
"""The bare first-step Sudakov, its continuation, and the ISR restoration.

Use the paired DY Born probe, the transport replay on precisely its two
lists, and independent Pythia replicas on the same states. Select u,d,s
Born events so the floor is always 1 GeV. These are conditional no-emission
probabilities. None of the signed weights of the final prediction enter.
"""
import argparse
import csv
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent/'sudakov'))
from response_analysis import read_replay
from survival import sha, validate, read_trials, average, cdf
from transport_analysis import verify_resolution
from transport_probe import NAMES


def bridge(t, pi, py, continuation, floor):
    """Separate the difference in reaching the floor from the restart.

    The probabilities are conditional on the individual Born record.
    The product of two separate sample averages would lose this dependence.
    """
    idx = np.flatnonzero(t==floor)
    if (len(idx)!=1 or np.any(np.diff(t)<=0) or pi.shape!=py.shape
            or continuation.shape!=py.shape or py.ndim!=2 or py.shape[1]!=len(t)
            or not np.isfinite([pi,py,continuation]).all()
            or np.any(continuation[:,t>=floor]!=1)
            or not np.allclose(pi[:,t<=floor],pi[:,idx],rtol=0.,atol=1.e-13)):
        raise ValueError('incompatible handoff')
    native = np.maximum(py,py[:,idx])
    full = pi*continuation
    rate = (pi-native)*continuation
    restart = native*continuation-py
    if not np.allclose(rate+restart,full-py,rtol=0.,atol=1.e-13):
        raise ValueError('nonclosing decomposition')
    return dict(generator=pi, reference=py, continued=full, conditional=continuation,
                gap=full-py, rate=rate, restart=restart)


def make(work, out):
    base = work/'paired_check/extended'
    raw = base/'data/dy_probe.npz'
    checks = json.loads((base/'data/dy_probe_checks.json').read_text())
    with np.load(raw) as z:
        grid,sv,q0,ids,fl,ex,y = [z[k] for k in ('tgrid','SV','q0','ids','idin','EX','yx')]
        validate(checks,sv,q0,z['empty'],grid,ids)
        if np.any(z['nfinal_col']):
            raise ValueError('expected a colourless final state')
    light = (abs(fl)<=3).all(axis=1)
    if not np.all(q0[light]==1.) or not np.all(fl[light,0]==-fl[light,1]):
        raise ValueError('invalid light Born sample')
    replay = work/'transport/dy'
    use = grid<=50.
    t = grid[use]
    table,used,info = read_replay(replay,ids,grid,use,False,sv,ex)
    if not used.all() or np.any(table[:,:,:,1]):
        raise ValueError('missing input or unexpected Born FSR')
    verify_resolution(table,t,q0)
    profile = json.loads((replay/'profile.json').read_text())
    if (profile['deltar_local.f'] != sha(replay/'SubProcesses/deltar_local.f')
            or profile['transport_pdf.cc'] != sha(HERE.parent/'sudakov/transport_pdf.cc')):
        raise ValueError('unrecognized transport replay')
    info.update(profile=profile, born=sha(raw))
    def trials(kind, seed, n):
        ts, _, _, digest = read_trials(base/'work/dy_probe/py',kind,len(ids),seed,n)
        info[kind]=dict(sha=digest,replicas=n)
        return cdf(t,ts)
    py = trials('ref',1001,120)
    cont = trials('cont_common',3001,60)
    p05 = trials('p05',6001,48)
    cont_min = trials('cont_min',2001,60)
    def mg(law):
        return 1.-table[:,NAMES.index(law),:,0]
    pi = mg('transport13')
    result = []
    for subset, mask in [('light',light), ('central',light & (abs(y)<.5)),
                         ('forward',light & (abs(y)>=3.5))]:
        n = int(mask.sum())
        view = bridge(t,pi[mask],py[mask],cont[mask],1.)
        # The benchmark orders in beam kT. All other abscissae are t.
        view.update(benchmark_kt=mg('benchmark')[mask], bare_t=mg('evolution')[mask],
                    damped_t=mg('damped')[mask], p05=p05[mask],
                    restart_choice=((cont-cont_min)*pi)[mask])
        means = {}
        for label, series in view.items():
            means[label],means[label+'_se'] = average(series)
        for j,scale in enumerate(t):
            result.append(dict(subset=subset,n=n,t=scale,**{k:v[j] for k,v in means.items()}))
    out.mkdir(parents=True,exist_ok=True)
    with (out/'survival.csv').open('w') as f:
        wr = csv.DictWriter(f,fieldnames=result[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(result)
    (out/'survival.json').write_text(json.dumps(info,indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work',type=Path)
    parser.add_argument('out',type=Path)
    opts = parser.parse_args()
    make(opts.work,opts.out)

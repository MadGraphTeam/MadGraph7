#!/usr/bin/env python3
"""One-sided recoil density estimates using the unbinned, signed events.

Report rates per GeV. The two extrapolations evaluate limits on either
side of the same nonzero scale. A finite-width contrast is a local probe,
not a proof of a discontinuity. It has bias from unresolved curvature.
"""
import argparse
import csv
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_dy as cmp
import edge_test as edge
import recoil


def kernel(u, order):
    """Least-squares endpoint kernels for uniform integration in distance."""
    if order == 0:
        return np.ones_like(u)
    if order == 1:
        return 4 - 6*u
    if order == 2:
        return 9 - 36*u + 30*u*u
    raise ValueError("unknown order")


def estimate(p, weight, n, rel, q, width, order):
    """Do not condition away the other N - len(p) records."""
    if n < max(2, len(p)) or q <= width or width <= 0 or not np.all(np.isfinite(p)):
        raise ValueError("invalid recoil limits or count")
    sums, seconds = [], []
    for side in ((p >= q-width) & (p < q), (p >= q) & (p < q+width)):
        v = weight[side] * kernel(np.abs(p[side]-q)/width,order) / width
        sums.append(v.sum())
        seconds.append(v@v)
    mu = np.array(sums)/n
    sq = np.outer(mu,mu)
    return mu, (np.diag(seconds)/n - sq)/(n-1) + rel**2 * sq


def sample(work, tag):
    # The checked histograms pin the entire raw observable input.
    meta = cmp.Sample.from_disk(work/'dy_deep/core', tag)
    path = work/'obs'/f'dy_{tag}.csv'
    if recoil.sha(path) != meta.meta['source']['obs']:
        raise ValueError('input changed')
    keys = ['ievt','w_lhe','ll_pt','ll_y']
    x = recoil.load_table(path, keys)
    if (not np.array_equal(x['ievt'], np.arange(meta.meta['n']))
            or not np.all(np.abs(x['w_lhe']) == meta.meta['J'])):
        raise ValueError("wrong event list")
    return meta, x


def limits(meta, data, scale):
    p, y, w = (data[key] for key in ('ll_pt','ll_y','w_lhe'))
    for name, mask in [('all', np.ones(len(p),bool)), ('central', abs(y)<.5), ('forward', abs(y)>=3.5)]:
        # Three nested bandwidths in units of the scale. The second is
        # the nominal linear check. Preserve all widths and both sides.
        take = mask & (p >= .59*scale) & (p <= 1.41*scale)
        x, v = p[take], w[take]
        for fraction in (.1,.2,.4):
            for order in range(3):
                k = name, float(scale), scale*fraction, order
                yield k, estimate(x, v, len(p), meta.meta['rel'], scale, scale*fraction, order)


def describe(a, ca, b, cb):
    result = {}
    for name, val, cov in [('pb', a, ca), ('ref_pb', b, cb), ('diff_pb', a-b, ca+cb)]:
        result['left_'+name], result['right_'+name] = val
        result['delta_'+name], result['se_'+name] = edge.observable(val, cov, [-1,1])
    # A side with nonpositive signed reference has no useful ratio.
    result.update(delta_ratio=None,se_ratio=None)
    if np.min(b) > 0:
        r, c = edge.ratio(a,ca,b,cb)
        result['delta_ratio'],result['se_ratio'] = edge.observable(r,c,[-1,1])
    return result


def measure(work, tag, scales):
    meta, data = sample(work,tag)
    return meta,{k:v for s in scales for k,v in limits(meta, data, s)}


def run(work, out, reference, tags, scales, base=None):
    ref, denom = measure(work,reference,scales)
    if base is not None:
        initial, source = measure(work,base,scales)
    rows = []
    for tag in tags:
        new, estimates = measure(work,tag,scales)
        use_base = base is not None and tag != base
        edge.check_independent([ref, new] + ([initial] if use_base else []))
        for (reg,q,h,degree),(a,ca) in estimates.items():
            key = reg,q,h,degree
            b, cb = denom[key]
            record = dict(tag=tag, ref=reference, region=reg, q=q, width=h, order=degree,
                          **describe(a,ca,b,cb), base='', change=None, change_se=None)
            if use_base and np.min(b)>0:
                a0, ca0 = source[key]
                r, c = edge.ratio(a-a0, ca+ca0, b, cb)
                record['base'] = base
                record['change'],record['change_se'] = edge.observable(r,c,[-1,1])
            rows.append(record)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open('w',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=rows[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)
    for r in rows:
        if r['region']=='all' and r['order']==1 and r['width']==.2*r['q']:
            print('{tag} {q:g} GeV  {delta_pb:+.2f} +- {se_pb:.2f} pb/GeV  '
                  'ratio {delta_ratio:+.4f} +- {se_ratio:.4f}'.format(**r))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('work', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('ref')
    parser.add_argument('tags', nargs='+')
    parser.add_argument('--base')
    parser.add_argument('--scales', type=float, nargs='+', default=[.5,1.,2.])
    args = parser.parse_args()
    run(args.work,args.out,args.ref,args.tags,args.scales,args.base)

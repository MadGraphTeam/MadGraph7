#!/usr/bin/env python3
"""Independent paired response of post-veto rates to the generation bound.

The only event information needed is the sign, joint veto mask and moments
of hit excesses by channel. Run without arguments on the distributed CSVs.
Supply --archive PATH to verify and import the standalone study.
"""
from argparse import ArgumentParser
from collections import defaultdict
from hashlib import sha256
from math import fsum, hypot, isclose, isfinite, sqrt
from pathlib import Path
from first_folding import DATA, read, write, require

METHODS = ('df', 'rb')
LEVELS = ('f8', 'uncapped')
CUTS = (0, 20, 30, 45)
KEYS = ('signed_pb', 'negative_pct')
COUNTS = (100000, 50000, 16000)


def selected(mask, q):
    return q == 0 or bool(mask & (1 << (CUTS.index(q)-1)))


def close(a, b):
    require(isclose(float(a), float(b), rel_tol=2.e-9, abs_tol=2.e-8), a, b)


def prepare(hard, cells, rates, physical=True):
    h = {(r['method'], int(r['njets'])): r for r in hard}
    require(len(hard) == len(h) == 6)
    r = {(a['method'], int(a['njets']), int(a['cut_GeV'])): a for a in rates}
    require(len(rates) == len(r) == 18)
    groups = defaultdict(lambda: defaultdict(dict))
    for line in cells:
        key = line['method'], int(line['njets'])
        c, s, mask, n, over, big = (int(line[k]) for k in
                         ('channel', 'sign', 'mask', 'hits', 'over', 'over8'))
        require(key in h and 0 <= mask < 8 and abs(s) == 1 and c >= 0)
        row = groups[key][c]
        require(n > 0 and 0 <= big <= over <= n and (s, mask) not in row)
        moments = {}
        for level in LEVELS:
            a, b = (float(line[level+k]) for k in ('', '_sq'))
            require(isfinite(a+b) and a >= 0 and b >= 0)
            require((over == 0) == (a == 0) and b <= a*a*(1+2.e-10))
            require(a*a <= over*b*(1+2.e-10))
            moments[level] = a, b
        a, b = moments['f8']
        u, v = moments['uncapped']
        require(3*big-1.e-8 <= a <= 3*over+1.e-8 and b <= 3*a+1.e-8)
        require(u >= a-1.e-8 and v >= b+6*(u-a)-1.e-8)
        if not big:
            close(a, u)
            close(b, v)
        row[s, mask] = n, moments, over, big
    require(set(h) == set(groups) == {(m, n) for m in METHODS for n in range(3)})
    for key, bychannel in groups.items():
        sample = h[key]
        require(set(bychannel) == set(range(int(sample['channels']))))
        entries = [(s, mask, *x) for ch in bychannel.values() for (s, mask), x in ch.items()]
        for k, field in ((2, 'events'), (4, 'above'), (5, 'above8')):
            require(sum(t[k] for t in entries) == int(sample[field]))
        require(sum(sum(v[0] for v in ch.values()) == 1 for ch in bychannel.values())
                == int(sample['singletons']))
        if physical:
            require(int(sample['events']) == COUNTS[key[1]])
        for q in CUTS[1:]:
            src = r[key+(q,)]
            require(src['sha256'] == sample['sha256'] and int(src['lost']) == 0)
            for name in ('events', 'J_pb', 'dJ_pb'):
                close(sample[name], src[name])
            for sign, col in ((1, 'positive'), (-1, 'negative')):
                require(int(src[col]) == sum(t[2] for t in entries if t[0] == sign))
                require(int(src['accepted_'+col]) ==
                        sum(t[2] for t in entries if t[0] == sign and selected(t[1], q)))
    return h, groups


def summary(h, groups, method, q, level):
    # Each pair is (signed, absolute). First sum the three hard samples.
    contributions, influence = [], []
    for nj in range(3):
        key = method, nj
        J, dJ, N = (float(h[key][s]) for s in ('J_pb', 'dJ_pb', 'events'))
        require(J > 0 and dJ >= 0 and N > 1)
        terms = []
        for ch in groups[key].values():
            raw = [(int(selected(mask, q)), sign, n, *mom[level])
                   for (sign, mask), (n, mom, _, _) in ch.items()]
            count = sum(t[2] for t in raw)
            z = 1 + fsum(t[3] for t in raw)/count
            def avg(b, signed):
                return fsum(v*(s if signed else 1)*(n+a if b else n)
                            for v,s,n,a,_ in raw)/(count*(z if b else 1))
            base, new = [(avg(k, True), avg(k, False)) for k in (0, 1)]
            terms.append([count*t for t in base+new])
            if count > 1:
                influence.append((J/N, count, z, raw, base, new))
        contributions.append((J, dJ, [fsum(row[i] for row in terms)/N for i in range(4)]))
    x = [fsum(j*u[k] for j,_,u in contributions) for k in range(4)]
    out = {}
    for observable in KEYS:
        def f(s, a):
            require(a > 0)
            if observable == 'signed_pb':
                return s, (1., 0.)
            return 50*(1-s/a), (-50/a, 50*s/a**2)
        def dot(g, y):
            return g[0]*y[0]+g[1]*y[1]
        y, g = f(*x[:2])
        t, k = f(*x[2:])
        # The change uses the same J, event signs and vetoes twice.
        integral = hypot(*(e*(dot(k,u[2:])-dot(g,u[:2])) for _,e,u in contributions))
        variances = []
        for factor, count, z, raw, base, new in influence:
            def score(v, s, grad, mean):
                return dot(grad, (s*v-mean[0], v-mean[1]))
            for v,s,n,a,b in raw:
                left = score(v,s,g,base)
                right = score(v,s,k,new)/z
                # Sum [right*(1+excess)-left]^2 without subtracting two large norms.
                spread = b-a*a/n
                if abs(spread) <= 3.e-11*b:
                    spread = 0.
                require(spread >= 0.)
                square = n*(right-left+right*a/n)**2 + right*right*spread
                variances.append(factor**2*count/(count-1)*square)
        stat = sqrt(fsum(variances))
        out[observable] = dict(nominal=y, changed=t, move=t-y, event_se=stat,
                               norm_se=integral, paired_se=hypot(stat,integral))
    return out


def calculate(hard, cells, rates, physical=True):
    h, groups = prepare(hard,cells,rates,physical)
    tab = []
    for level in LEVELS:
        for q in CUTS:
            by = {m:summary(h,groups,m,q,level) for m in METHODS}
            for obs in KEYS:
                key = dict(level=level,scale=q,quantity=obs)
                for m in METHODS:
                    tab.append(dict(method=m, **key, **by[m][obs]))
                comparison = {k:(hypot(by['rb'][obs][k],by['df'][obs][k]) if k.endswith('_se') else
                                 by['rb'][obs][k]-by['df'][obs][k]) for k in by['rb'][obs]}
                tab.append(dict(method='difference', **key, **comparison))
    return tab


def compare(tab, moves, contrasts):
    source = {}
    for row in moves + contrasts:
        if row.get('njets','all') != 'all' or int(row['minus']) or row['quantity'] not in KEYS:
            continue
        key = row.get('method','difference'), row['level'], int(row['scale']), row['quantity']
        require(key not in source)
        source[key] = row
    for row in tab:
        check = source.pop(tuple(row[k] for k in ('method','level','scale','quantity')))
        for metric in ('nominal','changed','move','event_se','norm_se','paired_se'):
            close(row[metric],check[metric])
    require(not source)


def main():
    p=ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path)
    archive=p.parse_args().archive
    files=[DATA/('first_fx_bound_'+name+'.csv') for name in ('hard','cells')]
    if archive:
        root=archive/'studies/fx_bound'
        for line in (root/'SHA256SUMS').read_text().splitlines():
            h,path=line.split('  ',1)
            require(Path(path).name==path and sha256((root/path).read_bytes()).hexdigest()==h,path)
        hard,cells=read(root/'hard.csv'),read(root/'cells.csv')
        parent=archive/'studies/fxfx/MANIFEST.sha256'
        require({t['parent'] for t in hard}=={sha256(parent.read_bytes()).hexdigest()})
    else:
        hard,cells=map(read,files)
    tab=calculate(hard,cells,read(DATA/'first_fx_rates.csv'))
    if archive:
        compare(tab,read(root/'changes.csv'),read(root/'contrasts.csv'))
        for filename,records in zip(files,(hard,cells)):
            write(filename,records)
    write(DATA/'first_fx_bound.csv',tab)
    for row in tab:
        if row['method']=='difference' and row['level']=='f8' and row['scale']==30:
            print(row['quantity'],row['move'],row['paired_se'])


if __name__=='__main__':
    main()

#!/usr/bin/env python3
"""Rebuild paired changes of the merged rate and verify the post hoc spectrum summary."""
import csv
import hashlib
import io
import math
from pathlib import Path

CUTS = (20, 30, 45)
METHODS = ('df', 'rb')
POLICIES = ('f8', 'uncapped', 'global')
CLIPPING = '57b158ca49a956f0ba08e7e71dd0b660a108a1b4cf6c4a989b2338dae91085ea'


def need(ok, *detail):
    if not ok:
        raise ValueError(detail)


def rows(path):
    with path.open(encoding='utf-8', newline='') as src:
        return list(csv.DictReader(src))


def emit(values):
    out = io.StringIO()
    writer = csv.DictWriter(out, fieldnames=list(values[0]), lineterminator='\n')
    writer.writeheader()
    writer.writerows(values)
    return out.getvalue().encode('utf-8')


def index(values, *keys):
    result = {tuple(row[k] for k in keys): row for row in values}
    need(len(result) == len(values), 'duplicate keys', keys)
    return result


def channel(rates, pairs, method, jets):
    """Covariance for the three accepted signed rates of a fixed hard file."""
    key = (method, str(jets))
    series = [rates[key + (str(q),)] for q in CUTS]
    for field in ('sha256', 'events', 'J_pb', 'dJ_pb'):
        need(len({r[field] for r in series}) == 1, 'hard input differs', key, field)
    need(len({r['shower_seed'] for r in series}) == 3, 'repeated seed', key)
    r = series[0]
    count = int(r['events'])
    j, dj = float(r['J_pb']), float(r['dJ_pb'])
    need(count > 1 and j > 0 and 0 <= dj < j, 'normalisation', key)
    kept = [int(a['accepted']) for a in series]
    signed = []
    for i, a in enumerate(series):
        p, n = int(a['accepted_positive']), int(a['accepted_negative'])
        need(min(p, n) >= 0 and p+n == kept[i] <= count and int(a['lost']) == 0, 'count', key)
        signed.append(p-n)
    def covariance(i, k):
        if i > k:
            return covariance(k, i)
        shared = kept[i]
        if i != k:
            pair = pairs[key + (str(CUTS[i]), str(CUTS[k]))]
            shared = 0
            for sign in ('positive', 'negative'):
                both = int(pair['both_'+sign])
                a, b = (int(series[h]['accepted_'+sign]) for h in (i, k))
                need(max(0, a+b-int(r[sign])) <= both <= min(a, b), 'pair', key, sign, i, k)
                shared += both
        prod = signed[i]*signed[k]
        return ((j/count)**2*(count*shared-prod)/(count-1) + (dj/count)**2*prod)
    return [j*x/count for x in signed], [[covariance(i,k) for k in range(3)] for i in range(3)]


def response(rate_rows, pair_rows):
    rates = index(rate_rows, 'method', 'njets', 'cut_GeV')
    pairs = index([r for r in pair_rows if r['observable']=='inclusive' and r['bin']=='0'],
                  'method', 'njets', 'cut_a', 'cut_b')
    need(len(rates) == len(pairs) == 18, 'coverage')
    need(len({r['sha256'] for r in rate_rows}) == 6, 'hard files')
    need(len({r['shower_seed'] for r in rate_rows}) == 18, 'shower seeds')
    samples = {(m,n): channel(rates, pairs, m, n) for m in METHODS for n in range(3)}
    result = []
    for label in (0, 1, 2, 'all'):
        jets = (label,) if label != 'all' else range(3)
        def gap(i):
            return math.fsum(samples['rb',n][0][i] - samples['df',n][0][i] for n in jets)
        def V(i, k):
            return math.fsum(samples[m,n][1][i][k] for n in jets for m in METHODS)
        def change(i, k):
            return math.fsum((V(i,k), -V(i,1), -V(1,k), V(1,1)))
        x, y = gap(0)-gap(1), gap(2)-gap(1)
        a, b, c = change(0,0), change(0,2), change(2,2)
        det = a*c-b*b
        need(a > 0 and c > 0 and det > 0, 'singular paired covariance', label)
        stat = (c*x*x-2*b*x*y+a*y*y)/det
        result.append(dict(njets=label, delta20_pb=x, se20_pb=math.sqrt(a),
                           delta45_pb=y, se45_pb=math.sqrt(c), cov_pb2=b,
                           correlation=b/math.sqrt(a*c), chi2=stat, df=2,
                           p=math.exp(-stat/2)))
    return result


def sensitivity(path, tests):
    """Match all masks and nominal tests to the independent paired-weight audit."""
    need(hashlib.sha256(path.read_bytes()).hexdigest() == CLIPPING, 'changed clipping summary')
    values = rows(path)
    tab = index(values, 'policy', 'cut', 'observable')
    ref = index(tests, 'cut_GeV', 'observable')
    need(len(ref) == 33 and len(tab) == 99, 'test family size')
    for key, base in ref.items():
        for pol in POLICIES:
            r = tab[(pol,)+key]
            need(int(base['tested_bins']) == int(r['eligible']), 'test mask', key)
            for k in ('chi2', 'holm'):
                need(math.isclose(float(base[k]),float(r['raw_'+k]),rel_tol=1.e-7,abs_tol=1.e-270),
                     key, k)
            for which in ('raw','changed'):
                need(int(r[which+'_flag']) == int(float(r[which+'_holm']) <= .05), 'flag', key, pol)
            need(float(r['max_move_over_raw_error']) >= 0, 'shift', key, pol)
    return values


def main():
    data = Path(__file__).resolve().parent / 'data'
    def file(tag):
        return data / ('first_fx_' + tag + '.csv')
    result = response(rows(file('rates')), rows(file('pairs')))
    clip = sensitivity(file('clipping'), rows(file('tests')))
    file('response').write_bytes(emit(result))
    print('Paired scale responses', len(result), 'spectrum sensitivities',len(clip))


if __name__ == '__main__':
    main()

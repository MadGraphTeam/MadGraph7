#!/usr/bin/env python3
"""Isolate recoils with only threshold conversions at very small shower coupling."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from reco_repeat import classify
from reco_statistics import CUTS, POWER, load, moments, unique_streams, write_csv


def check_pair(base, detail):
    """The extra columns are passive. All previous classifications must match."""
    for key, value in base.items():
        if key not in detail or not np.array_equal(value, detail[key]):
            raise ValueError(f'replay changed the {key} field')


def identify(data):
    ic, fc, oc, forced = (data[k] for k in ('n_isr', 'n_fsr', 'n_other', 'n_forced'))
    if (np.any(oc) or any(np.any((v < 0) | (v != np.floor(v))) for v in (ic, fc, forced))
            or np.any(ic < forced)
            or not np.array_equal(forced > 0, data['forced'])
            or not np.array_equal(ic > 0, data['isr'])
            or not np.array_equal(fc > 0, data['fsr'])
            or not np.array_equal(classify(data['pt']), data['bin'])
            or not np.isfinite(data['pt']).all()):
        raise ValueError('invalid shower counters or histogram')
    empty = ic+fc == 0
    pure = (forced > 0) & (ic == forced) & (fc == 0)
    mass = np.zeros(len(pure))
    sides = np.zeros(len(pure))
    for leg, side in (('heavy1', 'forced1_a'), ('heavy2', 'forced1_b')):
        tag = data[side] == 1
        flavour = np.floor_divide(data[leg], 10)
        if np.any(pure & tag & ~np.isin(flavour, (4, 5))):
            raise ValueError('unexpected threshold flavour')
        mass += tag*np.where(flavour == 4, 1.5, 4.8)
        sides += tag
    if (np.any(pure & (sides != forced)) or np.any(pure & (mass <= 0.))
            or np.any(pure & (data['tmax'] > np.sqrt(2.)*4.8+1.e-6))):
        raise ValueError('threshold histories do not account for all emissions')
    return pure, mass, empty


def analyse(base, detail, count):
    record = json.loads((base/'settings.json').read_text())
    if json.loads((detail/'settings.json').read_text()) != dict(record, details=True):
        raise ValueError('incompatible shower metadata')
    if record['proc'] not in ('dy', 'top', 'higgs') or record['cuts'] != list(CUTS):
        raise ValueError('need a hard-system recoil scan')
    hard = load(detail/'events.npz')
    check_pair(load(base/'events.npz'), hard)
    pt = hard['before_pt']
    if not np.array_equal(hard['x'], classify(pt)) or not np.isfinite(pt).all():
        raise ValueError('invalid input recoil')
    common = dict(process=record['proc'], tag=base.name, level=record['hard'], n=len(pt),
                  replicas=count, beta=2.**-15, seed=record['seed'],
                  input=record['lhe'], driver=record['driver'])
    fields = ('up', 'down', 'net', 'absolute')
    nb = len(CUTS)
    sw = hard['w']*2.**(record['hard']*POWER[record['proc']])
    data = np.zeros((len(sw), nb, len(fields)))
    crossed = np.zeros((3, nb), dtype=int)
    dist, ratio = [], []
    max0 = 0.
    for i in range(count):
        f = f'ps15_{i}.npz'
        replay = load(detail/f)
        check_pair(load(base/f), replay)
        pure, mass, empty = identify(replay)
        delta = abs(replay['pt']-pt)
        dist.append(delta[pure])
        ratio.append(delta[pure]/mass[pure])
        max0 = max(max0, delta[empty].max(initial=0.))
        for k in range(nb):
            move = (replay['bin'] > k).astype('i1') - (hard['x'] > k)
            if np.any(move[empty]):
                raise ValueError('threshold changed without a shower')
            up, down = pure & (move == 1), pure & (move == -1)
            crossed[:, k] += [np.count_nonzero(move), np.count_nonzero(move*replay['forced']),
                              np.count_nonzero(move*pure)]
            data[:, k, 0] += up*sw
            data[:, k, 1] += down*sw
            data[:, k, 2] += move*pure*sw
            data[:, k, 3] += abs(move*sw)*pure
    d = np.concatenate(dist)
    if len(d) < 2:
        raise ValueError('insufficient threshold data')
    summary = dict(common, pure_showers=len(d), no_emission_max=max0, q50=np.median(d),
                   q99=np.quantile(d, .99), qmax=d.max(), max_over_mass=np.max(np.concatenate(ratio)))
    rows = []
    for j, cut in enumerate(CUTS):
        value, cov = moments(data[:, j, :]/count, record['dj']/record['j'])
        result = dict(process=common['process'], cut=cut, transitions=crossed[0, j],
                      any_threshold=crossed[1, j], only_threshold=crossed[2, j])
        for k, name in enumerate(fields):
            result[name] = value[k]
            result[name+'_se'] = np.sqrt(max(0., cov[k, k]))
        if not np.isclose(result['up']-result['down'], result['net'], atol=1.e-11, rtol=0):
            raise ValueError('migration decomposition failed')
        rows.append(result)
    return summary, rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    parser.add_argument('out', type=Path)
    parser.add_argument('tags', nargs='+', help='TAG:REPLICAS')
    arg = parser.parse_args()
    figures, tables, seeds = [], [], []
    for name in arg.tags:
        tag, count = name.split(':')
        row, spectra = analyse(arg.root/'migration_replays'/tag,
                               arg.root/'migration_details'/tag, int(count))
        seeds.append((row['seed'], row['n'], row['replicas']))
        figures.append(row)
        tables.extend(spectra)
        print(tag, row['pure_showers'], row['max_over_mass'], flush=True)
    unique_streams(seeds)
    arg.out.mkdir(parents=True, exist_ok=True)
    write_csv(arg.out/'first_threshold_motion.csv', tables)
    write_csv(arg.out/'first_threshold_starts.csv', figures)


if __name__ == '__main__':
    main()

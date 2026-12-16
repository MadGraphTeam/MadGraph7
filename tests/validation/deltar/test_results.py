"""Algebraic checks on the published tables, independent of statistical noise."""
from collections import defaultdict
import csv
import math
from pathlib import Path


DATA = Path(__file__).resolve().parents[3] / 'dev/notes/amcatnlo_deltar/data'


def records(table):
    with (DATA / table).open(newline='') as stream:
        yield from csv.DictReader(stream)


def test_unweighted_rates_and_inclusive_bins():
    rates = {}
    for row in records('samples.csv'):
        key = row['process'], row['run']
        assert key not in rates
        n = int(row['n'])
        fraction = (int(row['negS']) + int(row['negH'])) / n
        assert fraction == float(row['fraction'])
        assert int(row['failed']) == int(row['flagged']) == 0
        rates[key] = float(row['shower_pb'])
        # The normalization J in the text integration log is rounded.
        assert math.isclose(rates[key], float(row['J']) * (1 - 2*fraction), rel_tol=1e-6)

    bins = defaultdict(list)
    for row in records('bins.csv'):
        key = row['process'], row['run']
        if key in rates:
            bins[key, row['observable']].append(float(row['pb']))
    assert {key for key, _ in bins} == rates.keys()
    for (key, observable), values in bins.items():
        assert math.isclose(math.fsum(values), rates[key], rel_tol=1e-10), (key, observable)


def test_independent_variations():
    bins = defaultdict(dict)
    for row in records('bins.csv'):
        key = row['process'], row['observable'], row['low']
        assert row['run'] not in bins[key]
        bins[key][row['run']] = float(row['pb'])

    ceiling = defaultdict(list)
    for (process, observable, low), b in bins.items():
        if 'closure' not in b:
            continue
        ref, transfer, cap = b['closure'], b['delta_transfer'], b['delta_ceiling']
        expected = {'pred_half': ref + transfer/2, 'pred_full': ref + transfer,
                    'pred_caponly': ref + cap, 'pred_ceiling': ref + transfer + cap,
                    'delta_both': transfer + cap}
        for name, value in expected.items():
            assert math.isclose(b[name], value, rel_tol=1e-10, abs_tol=1e-10), (
                process, observable, low, name)
        ceiling[process, observable].append(cap)
    # A ceiling can move events between bins, but the inclusive weight
    # must agree exactly for the two showers of each diagnostic event.
    assert ceiling
    for key, values in ceiling.items():
        assert abs(math.fsum(values)) < 1e-10, key

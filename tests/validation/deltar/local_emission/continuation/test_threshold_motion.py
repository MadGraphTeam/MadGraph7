"""Guards for per-emission forced flavour identification."""
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from threshold_motion import check_pair, classify, identify


def sample():
    # No shower, c only, b+b, conversion plus ISR, conversion plus FSR, ordinary ISR.
    data = dict(n_isr=[0, 1, 2, 2, 1, 1], n_forced=[0, 1, 2, 1, 1, 0],
                n_fsr=[0, 0, 0, 0, 1, 0], n_other=[0]*6,
                pt=[30., 29., 30.01, 10., 31., 32.],
                tmax=[0., 2., 6., 8., 7., 18.],
                heavy1=[0, 41, 51, 42, 52, 0], heavy2=[0, 0, 52, 0, 0, 0],
                forced1_a=[-1, 1, 1, 0, 1, 0], forced1_b=[-1, -1, 1, -1, -1, -1])
    data = {k: np.array(v, dtype=float) for k, v in data.items()}
    for key in ('forced', 'isr', 'fsr'):
        data[key] = data['n_'+key] > 0
    data['bin'] = classify(data['pt'])
    return data


def test_identification():
    pure, mass, empty = identify(sample())
    np.testing.assert_array_equal(pure, [0, 1, 1, 0, 0, 0])
    np.testing.assert_array_equal(empty, [1, 0, 0, 0, 0, 0])
    np.testing.assert_allclose(mass[pure], [1.5, 9.6])


@pytest.mark.parametrize('key,i,bad', [('n_other', 0, 1), ('n_isr', 1, 0), ('n_forced', 1, .5),
                                       ('n_fsr', 4, -1), ('forced', 2, False), ('heavy2', 2, 0),
                                       ('forced1_b', 2, 0), ('pt', 2, 30.), ('tmax', 2, 6.9)])
def test_bad_events(key, i, bad):
    data = sample()
    data[key][i] = bad
    with pytest.raises(ValueError):
        identify(data)


def test_replica_exact_match():
    data = sample()
    check_pair({k: data[k] for k in ('forced', 'isr', 'fsr', 'bin')}, data)
    with pytest.raises(ValueError, match='bin'):
        check_pair({'bin': data['bin'][::-1]}, data)

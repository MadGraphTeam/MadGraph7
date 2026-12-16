"""Checks of the all-proposal measure and of the independent sign observer."""
from pathlib import Path
import importlib.util

import numpy as np
import pytest

spec = importlib.util.spec_from_file_location('owner_limits', Path(__file__).with_name('owner_limits.py'))
owner = importlib.util.module_from_spec(spec)
spec.loader.exec_module(owner)


def draws():
    # counter, stream, hit, absolute weight, signed weight, sampled bound
    return np.array([[1, 2, 0, 2., -1., 8.],
                     [2, 2, 1, 3., 1., 2.],
                     [3, 1, 1, 1., 1., 3.],
                     [4, 2, 0, 0., 0., 5.],
                     [5, 2, 1, 1., 0., 4.]])


def test_bound_and_mixture():
    p = draws()
    w = owner.proposal_coefficients(p, 5., 3)
    # Two ordinary hits contribute 10 pb. Sum of ordinary F/U is 2.
    np.testing.assert_allclose(w, [5/8, 5/2, 0, 1., 5/4])
    assert w @ p[:, 3] == pytest.approx(10.)
    # Over-bound points enter at full weight and rejected proposals count.
    assert w[0]*p[0, 3] == pytest.approx(1.25)
    assert w[1]*p[1, 3] == pytest.approx(7.5)
    assert owner.proposal_coefficients(p[2:3], 5., 1).sum() == 0


@pytest.mark.parametrize('value', ['missing', 'empty', 'bad_hit', 'changed_stream', 'zero_bound'])
def test_invalid_draw(value):
    p = draws()
    if value == 'missing':
        p = p[:, :-1]
    elif value == 'empty':
        p = p[:0]
    elif value == 'bad_hit':
        p[0, 3] = 8.
    elif value == 'changed_stream':
        p[0, 1] = 1
    else:
        p[0, 5] = 0
    with pytest.raises(ValueError):
        owner.proposal_coefficients(p, 5., 3)


def test_transfer_identity():
    p = draws()
    h = np.array([.25, .5, 0., 0., .25])
    check = np.column_stack((p[:, 1:3], p[:, 3:5]/p[:, 5, None], (p[:, 3]-2*h)/p[:, 5]))
    assert owner.crosscheck_transfers(p, h, check) == pytest.approx(0.)
    with pytest.raises(ValueError, match='twice'):
        owner.crosscheck_transfers(p, h/2, check)
    with pytest.raises(ValueError, match='different proposals'):
        owner.crosscheck_transfers(p, h, check[::-1])


def test_fks_partition_directed_gluon_halves():
    z = np.linspace(0., 1., 101)
    h = owner.h_damp(z, 1., .01)
    assert h[0] == 1 and h[-1] == 0
    np.testing.assert_allclose(h + owner.h_damp(1-z, 1., .01), 1.)

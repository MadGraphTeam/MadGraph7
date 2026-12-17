"""Independent checks of competing ISR and FSR marks and their paired controls."""
import itertools
from pathlib import Path
import sys

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import competition as cp
from response_analysis import NAMES, contrasts, parse, summarise


def enumerate_sites(site, q, k):
    """Sum over categorical outcomes, one independent choice per site."""
    sites = []
    for s in np.unique(site):
        j = np.flatnonzero(site == s)
        sites.append([(None, 1.-sum(k[j]))] + [(i, k[i]) for i in j])
    result = np.zeros_like(k)
    empty = 0.
    for draw in itertools.product(*sites):
        prob = np.prod([p for i, p in draw])
        visible = [i for i, p in draw if i is not None]
        if not visible:
            empty += prob
        else:
            first = min(visible, key=lambda i: (-q[i], site[i]))
            result[first] += prob
    return result, empty


@pytest.mark.parametrize('seed', range(8))
def test_saturated_sites_and_ties(seed):
    rnd = np.random.default_rng(seed)
    for _ in range(8):
        idx = rnd.permutation(9)
        site = np.repeat([2, 4, 7], 3)[idx]
        k = (rnd.dirichlet(np.ones(3), size=3)*np.array([[1.], [.8], [.25]])).ravel()[idx]
        q = rnd.choice([2., 5., 9.], size=len(k))
        w, empty = enumerate_sites(site, q, k)
        answer = cp.winners(site, np.where(site == 7, 3, 1), q, k)
        np.testing.assert_allclose(answer, w, rtol=0, atol=4.e-15)
        assert abs(answer.sum()+empty-1.) < 3.e-15


def test_cut_order_empty_and_equal_scale():
    rows = np.array([[0, 1, 1, 1, 1, 10, 1.],
                     [1, 2, 1, 1, 1, 20, .2], [1, 2, 1, 2, 3, 20, .7],
                     [1, 2, 1, 1, 1, 30, .5], [1, 2, 2, 3, 4, 10, .9]])
    p, k = cp.scan_lists(rows, 2, np.array([[0., 10., 20.], [19., 20., 31.]]))
    np.testing.assert_allclose(p[0], 0)
    np.testing.assert_allclose(p[1, 0], [[.7, .21], [.5, 0.], [0., 0.]])
    np.testing.assert_allclose(k[1, 0], [[.7, .7], [.5, 0.], [0., 0.]])
    np.testing.assert_allclose(p[1, 1], 0.)


@pytest.mark.parametrize('idx,v', [(0, -1), (0, .25), (0, 2), (1, 0), (2, 3),
                                   (3, 0), (4, np.nan), (5, -.1), (6, -.01), (6, 1.1)])
def test_bad_mark(idx, v):
    row = np.array([[0., 1., 1., 1., 1., 2., .6]])
    row[0, idx] = v
    with pytest.raises(ValueError):
        cp.scan_lists(row, 1, np.array([[0., 2.]]))


def test_summed_weight_not_per_mark():
    with pytest.raises(ValueError, match='signed'):
        cp.winners(*np.array([[1., 1.], [3., 3.], [1., 2.], [.51, .5]]))
    with pytest.raises(ValueError, match='two legs'):
        cp.winners(*np.array([[1., 1.], [2., 3.], [1., 2.], [.5, .5]]))


def test_shower():
    t = np.array([[0., 1., 2., 3.]])
    kind = np.array([[0, 1, 2, 1]])
    cuts = np.array([[0., 1., 2.]])
    np.testing.assert_allclose(cp.shower(t, kind, cuts), [[[.5, .25], [.25, .25], [.25, 0.]]])
    with pytest.raises(ValueError):
        cp.shower(t, 0*kind, cuts)


def example():
    return ['TGRID 0 10 20', 'EV an-id 1 2 3'] + [
        f'CP {i+1} {l} 0 0 0 0 .4 .5 .6 .8 .2 0 .24 0'
        for i in range(len(NAMES)) for l in (1, 2)] + ['END']


def unpack(src):
    return list(parse(src, ['an-id'], np.array([0., 10., 20.]), np.array([False, True, True])))


def test_parser():
    record, = unpack(example())
    assert record.shape == (len(NAMES), 2, 2, 4)
    np.testing.assert_array_equal(record[2, 0, 1], [.2, 0., .24, 0.])


@pytest.mark.parametrize('old,new', [('an-id', 'new'), ('0 10 20', '0 11 20'), ('.4', '.51'),
                                    ('.2 ', 'nan '), ('.6 ', '.1 '), ('CP 2 2', 'CP 1 2'),
                                    ('.2 0', '.4 .6'), ('END', ''), (' 0 .24 ', ' .24 ')])
def test_parser_rejects_damage(old, new):
    src = '\n'.join(example()).replace(old, new, 1)
    with pytest.raises(ValueError):
        unpack(src.splitlines())


def test_correlated_isr_fsr_and_path():
    rnd = np.random.default_rng(19)
    a = rnd.uniform(size=(31, 2, 2))
    a[:, :, 1] = 1.-a[:, :, 0]
    rows = list(summarise('top', 'any', np.ones(31, bool), [10., 30.], {'a': a}, 'probability'))
    assert all(r['total_se'] < 1.e-12 and r['isr_se'] > .01 for r in rows)
    p = {k: rnd.uniform(size=20) for k in ('ref', 'nlo', 'pdf15', 'p05')}
    m = {pre+k: rnd.uniform(size=20) for pre in ('', 'noG_') for k in NAMES}
    d = dict(contrasts(m, p))
    np.testing.assert_allclose(d['initial']+d['damped_to_unbound']+d['unbound_to_both_unbound']
                               +d['pdf15_to_ref']-d['pdf15_to_nlo']+d['remove_G_both_unbound'],
                               m['noG_both_unbound']-p['nlo'], atol=1.e-15)

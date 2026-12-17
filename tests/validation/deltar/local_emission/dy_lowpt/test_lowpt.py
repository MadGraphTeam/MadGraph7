"""Regression tests for signed Drell–Yan recoil and boundary measurements."""
import csv
import json
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import compare_dy as compare
import edge_test as edge
import recoil


def test_signed_rates_and_covariance():
    # One event is in none of the selected bins. It still enters N.
    rows = np.array([[3., 0], [3., 0], [-3., 0], [0, 3.], [0, 0], [0, 3.]])
    mean, cov = compare.cov_signed(len(rows), 3., .02, [3, 2], [1, 0])
    np.testing.assert_allclose(mean, rows.mean(0))
    np.testing.assert_allclose(cov, np.cov(rows.T) / len(rows) + np.outer(mean, mean) * .02**2)
    for invalid in (([3, 4], [1, 1]), ([1, 2], [-1, 0]), ([2, 1], [1, 2]), ([1.2], [1])):
        with pytest.raises(ValueError, match='invalid disjoint'):
            compare.cov_signed(6, 3., .02, *invalid)


def test_exact_zero_and_strict_cumulants():
    p = np.array([0., compare.POS, 0.5, 1., 1.1, 2., 3.])
    w = np.array([1., -1., 1., -1., 1., 1., 1.])
    grp = np.zeros(len(w), dtype=int)
    for cumul, edges, expected in (
            (False, [0., compare.POS, 1., 2.], [1, 2, 2, 2]),
            (True, [compare.POS, 1., 2., np.inf], [1, 3, 5, 7])):
        n, neg, pb, err = recoil.hist(p, w, grp, edges, 1, p >= 0, .01, cumul)
        np.testing.assert_array_equal(n[:, -1], expected)
        for i, q in enumerate(edges):
            mask = p < q if cumul else (p >= q) & (p < (edges[i+1] if i+1 < len(edges) else np.inf))
            z = w * mask
            assert neg[i, -1] == np.sum(z < 0)
            assert pb[i, -1] == pytest.approx(z.mean())
            assert err[i, -1]**2 == pytest.approx(np.var(z, ddof=1)/len(z) + (.01*z.mean())**2)
    with pytest.raises(ValueError, match="unweighted"):
        recoil.hist(p, 1+p, grp, [0., 1.], 1, p >= 0, .01)


def tiny():
    p = np.array([0., .3, 1., 1.5, 1.99, 2., 5., 21.])
    s = np.array(['S0', 'S0', 'W', 'W', 'H', 'H', 'F', 'F'])
    h = dict(ll_pt=p, ll_y=np.arange(8)/2, w_lhe=np.array([2., 2., -2., 2., -2., 2., 2., 2.]))
    shower = dict(n_isr=np.array([0, 1, 0, 2, 0, 1, 0, 1]), kind1=np.ones(8), t1=p.copy())
    meta = dict(tag='dy_synthetic', n=8, negative=2, J=2., rel=.01, cfg=dict(process='dy'))
    return meta, h, shower, s


def test_classification():
    _, h, shower, s = tiny()
    p = h['ll_pt']
    np.testing.assert_array_equal(recoil.classify(p, s, shower), np.arange(8))
    np.testing.assert_array_equal(recoil.classify(p+.2, s, shower, primordial=True), np.arange(8))
    with pytest.raises(ValueError, match='zero-recoil'):
        recoil.classify(p, s, shower, primordial=True)
    s[:4] = 'S'
    shower['n_isr'][2] = 1
    np.testing.assert_array_equal(recoil.classify(p, s, shower), np.arange(8))
    shower['kind1'][1] = 2
    with pytest.raises(ValueError, match='ISR'):
        recoil.classify(p, s, shower)
    with pytest.raises(ValueError, match='zero-recoil'):
        recoil.classify(p+.01, s, shower)


def test_archive_integrity(tmp_path):
    args = tiny()
    rows = list(recoil.results(*args))
    f = tmp_path / 'dy_synthetic.csv'
    (tmp_path / 'dy_synthetic.json').write_text(json.dumps(args[0]))
    def load():
        with f.open('w', newline='') as out:
            writer = csv.DictWriter(out, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        return compare.Sample.from_disk(tmp_path, 'synthetic')
    sample = load()
    np.testing.assert_array_equal(sample.bin('all', 1., 2.), [3, 2])
    np.testing.assert_array_equal(sample.bin('forward', 0., np.inf), [1, 0])
    with pytest.raises(ValueError, match='overlapping'):
        sample.disjoint([('all', 0., 1.), ('all', .5, 2.)])
    with pytest.raises(ValueError, match='overlapping'):
        sample.disjoint([('all', 0., 2.), ('central', 0., 2.)])
    with pytest.raises(ValueError, match='unaligned'):
        sample.bin('all', .123, .451)
    rows[-1]['pb'] += .1
    with pytest.raises(ValueError, match='bad bin'):
        load()


class StraightLine:
    """An independent numerator with two slopes and a known step at 1."""
    def __init__(self, seed, slope=0., jump=0.):
        self.meta = dict(tag=str(seed), seed=seed, cfg=dict(seed=seed), source=dict(lhe=str(seed)))
        self.slope, self.jump = slope, jump

    def disjoint(self, keys):
        centre = np.array([(lo+hi)/2 for _, lo, hi in keys])
        val = 1 + self.slope*(centre-1) + self.jump*(centre >= 1)
        return val, .01*np.eye(len(keys))


@pytest.mark.parametrize("jump", [0, .25, -.16])
def test_edge_is_not_a_slope(jump):
    ref = StraightLine(1)
    s = StraightLine(2, .5, jump)
    for x in edge.scan(s, ref):
        if x['q'] == 1:
            assert x['edge'] == pytest.approx(jump)
            assert x['step'] > jump
    for x in edge.scan(s, ref, StraightLine(3, -.3, .1)):
        if x['q'] == 1:
            assert x['edge'] == pytest.approx(jump-.1)
            assert x['step_se'] > 0
    with pytest.raises(ValueError, match='reused'):
        list(edge.scan(s, ref, s))


def test_common_denominator_error():
    # For (A-B)/reference, the common denominator cancels at A=B.
    result, cov = edge.ratio(np.zeros(2), 2*np.eye(2), np.ones(2), np.ones((2, 2)))
    np.testing.assert_array_equal(result, [0, 0])
    np.testing.assert_allclose(cov, 2*np.eye(2))
    with pytest.raises(ValueError, match='nonpositive'):
        edge.ratio(np.ones(2), cov, np.zeros(2), cov)

@pytest.mark.parametrize("order", [0, 1, 2])
def test_unbinned_endpoint_projection(order):
    import boundary_fit as bf
    # Legendre quadrature of two known polynomial densities in [1-h,1+h].
    # Both have nonzero slope when order >= 1 and different left/right limits.
    x, w = np.polynomial.legendre.leggauss(8)
    u, w = (1+x)/2, w/2
    p = np.r_[1-.2*u,1+.2*u]
    shape = (u if order else 0.) - (.5*u*u if order==2 else 0.)
    y = len(p)*.2*np.r_[w*(.7+shape),w*(1.3-shape)]
    v, c = bf.estimate(p,y,len(p),.001,1.,.2,order)
    np.testing.assert_allclose(v, [.7,1.3], atol=1.e-12)
    assert min(np.linalg.eigvalsh(c)) > 0
    errors = bf.describe(v,c,v,c)
    assert errors['delta_ratio'] == 0
    assert errors['se_diff_pb'] == pytest.approx(np.sqrt(2.)*errors['se_pb'])


def test_crossing_archive_matches_every_field(tmp_path):
    from cut_snapshot import check_audit
    original, rerun = tmp_path/'before.csv', tmp_path/'after.csv'
    original.write_bytes(b'ievt,t1\n0,1.23\n')
    rerun.write_bytes(original.read_bytes())
    assert check_audit(original,rerun,1) == 'identical'
    rerun.write_bytes(b'ievt,t1,n_veto\n0,1.23,0\n')
    check_audit(original,rerun,1)
    for bad in (b'0,1.23,1\n', b'1,1.23,0\n', b'0,1.24,0\n', b'', b'0,1.23,0\n1,1,0\n'):
        rerun.write_bytes(b'ievt,t1,n_veto\n'+bad)
        with pytest.raises(ValueError):
            check_audit(original,rerun,1)


def test_same_grid_one_time_only():
    import same_grid
    raw = (HERE.parents[4]/'Template/NLO/SubProcesses/deltar_local.f').read_text()
    changed = same_grid.change(raw)
    for rule in ('real_run=pdg2pdf(lpp(beam),fr,beam,xr,q)',
                 'born_run=pdg2pdf(lpp(beam),fb,beam,xb,q)',
                 'veto=min(real_run,born_run).le.0d0'):
        assert rule in changed
    with pytest.raises(ValueError):
        same_grid.change(changed)


def test_primordial_signed_pair_and_rapidity_migration():
    import primordial

    w = np.array([3., 3., -3., 3., 3.])
    pt = np.array([0., .2, 0., 1., 3.])
    new = np.array([1., .2, .5, 1., .1])
    y = np.array([3.6, 0., 4.1, -4., 2.])
    yk = np.array([3.4, 0., 4.2, -4., 3.51])
    rows = list(primordial.moments(w, .1, pt, y, new, yk))
    below = next(r for r in rows if r['region']=='forward' and r['high']==1. and r['low']==0.)
    assert below['from_zero_pb'] == pytest.approx(-.6)
    assert below['before_pb'] == 0. == below['after_pb']
    delta = np.array([-3., 0., 0., 0., 3.])
    assert below['migration_se'] == pytest.approx(np.std(delta, ddof=1)/np.sqrt(5))
    for row in primordial.moments(w, .1, pt, y, pt, y):
        assert row['migration_pb'] == row['migration_se'] == 0


def test_ceiling_bound_against_all_signed_assignments():
    from budget import capacity
    from itertools import product

    q = np.array([.5,1.,.8, 1.+1.e-8, 1.4,2.])
    p = np.array([.9,1.,1., .6,.7,.5])
    w = np.array([3.,3.,-3.,-3.,3.,-3.])
    d = capacity(q,p,w,1.,1.)
    assert d['available'] == 4
    allowed = [np.mean(w*np.r_[x,p[4:]<1]) for x in product([0,1], repeat=4)]
    assert (d['min'],d['max']) == (min(allowed),max(allowed))
    assert d['gain'] == d['loss'] == 1.
    assert d['gain_se'] == pytest.approx(np.std([0.,3.,0.,3.,0.,0.],ddof=1)/np.sqrt(6))
    with pytest.raises(ValueError):
        capacity(q,p,-w,-1.,1.)


def test_restart_must_be_conditioned_on_the_born_state():
    from survival_slice import bridge

    t = np.array([0.,1.,2.])
    pi = np.array([[.25,.25,.75],[.75,.75,1.]])
    py = np.array([[.1,.3,.7],[.6,.8,1.]])
    cont = np.array([[.2,1.,1.],[.9,1.,1.]])
    r = bridge(t,pi,py,cont,1.)
    np.testing.assert_allclose(r['restart'][:,1:],0.)
    np.testing.assert_allclose(r['restart'] + r['rate'], r['gap'])
    assert r['continued'][:,0].mean() == pytest.approx(.3625)
    assert r['continued'][:,0].mean() != pytest.approx(pi[:,0].mean()*cont[:,0].mean())
    pi[0,0] += .001
    with pytest.raises(ValueError,match='incompatible'):
        bridge(t,pi,py,cont,1.)

"""Unit checks for paired counterfactuals and isolated shower changes."""
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import headroom
import paired_grid as pg
import soft_balance


def test_soft_change_on_identical_x():
    a = np.arange(48.,dtype=float).reshape(3,4,4)
    b = a.copy()
    b[:,1,2] -= 2.
    b[0,0,3] += .5
    diff = soft_balance.pairs(a,b)
    assert diff.shape==(3,4,3)
    np.testing.assert_array_equal(diff[:,1,2],2.)
    assert diff[0,0,2]==.5
    np.testing.assert_array_equal(diff[:,:,0]-diff[:,:,1],diff[:,:,2])
    with pytest.raises(ValueError,match='ordinary fold'):
        soft_balance.pairs(a,b[::-1])
    b[:,:,-1]=np.nan
    with pytest.raises(ValueError,match='invalid draw'):
        soft_balance.pairs(a,b)


def test_grid_covariance_with_common_weights():
    weights = np.array([4.,4.,4.,-4.,4.,-4.])
    acceptance = np.array([[1,0],[1,1],[0,1],[1,1],[0,0],[0,1]])
    x=weights[:,None]*acceptance
    key=('all',0.,1.)
    samples=[]
    for i,mode in enumerate(('nominal','mggrid')):
        meta=dict(variant=mode,source={'lhe':'abc'},n=len(weights),negative=2,seed=222,
                  cfg={'run':13},J=4.,rel=.023)
        hist={('all','cumul',0.,1.):np.array([acceptance[:,i].sum(),(x[:,i]<0).sum()])}
        samples.append(pg.Sample(meta,hist))
    mean,cov=pg.paired(*samples,key,2,1)
    np.testing.assert_allclose(mean,x.mean(axis=0))
    np.testing.assert_allclose(cov,np.cov(x.T)/len(x)+.023**2*np.outer(mean,mean))
    for total,neg in ((1,0),(2,2),(3,0),(4,1)):
        with pytest.raises(ValueError,match='invalid overlap'):
            pg.paired(*samples,key,total,neg)
    samples[0].meta['seed']+=1
    with pytest.raises(ValueError,match='unpaired'):
        pg.paired(*samples,key,2,1)


def test_paired_decomposition():
    cov=np.array([[2.,1.25],[1.25,3.]])
    data=[(np.array(m),cov) for m in [(10,14),(9,8),(14,16)]]
    parts={r['term']:r for r in pg.compare(data,'none',('forward',0.,2.))}
    assert parts['change']['pb']==3.
    assert parts['generation']['pb']==6.5
    assert parts['continuation']['pb']==.5
    assert parts['reference']['pb']==4.
    assert parts['interaction']['pb']==3.
    assert parts['change']['se_pb']**2==pytest.approx(7.5)
    assert parts['reference']['se_pb']**2==pytest.approx(2.5)


def test_headroom_response_tracks_rapidity_and_sign():
    p=np.array([0., .78, 1.0, 1.25, .4])
    changed=np.array([0.,.65, 1.1, .7,1.])
    y=np.array([0.,3.6,0.,3.7,-3.5])
    moved=np.array([-3.51,0.,0.,3.6,3.55])
    w=np.array([2.,-2.,2.,-2.,2.])
    record,=[r for r in headroom.paired_rows(w,p,y,changed,moved,0.)
             if (r['region'],r['lo'],r['hi'])==('forward',0.,1.)]
    # 0 and 3 enter, 1 and 4 leave. The signed shift cancels.
    assert record['change_pb']==0.
    assert record['in_count']==record['out_count']==2
    assert record['se_pb']==pytest.approx(np.sqrt(16/20))


def test_headroom_counters_and_guards():
    msg='DY_ISR_HEADROOM 4 200 306 7 4\n'
    assert headroom.counts(msg,4)['below2']==4
    for bad in ('',msg+msg,msg.replace('7 4','3 7'),msg.replace('4 200','2 200')):
        with pytest.raises(ValueError):
            headroom.counts(bad,4)
    with pytest.raises(ValueError):
        headroom.widen('void f() {}')

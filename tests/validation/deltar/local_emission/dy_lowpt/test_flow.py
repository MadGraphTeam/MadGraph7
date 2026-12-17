"""Synthetic role and normalization checks for the signed transfer test."""
from pathlib import Path
import sys

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import flow_analysis as flow
import transfer_events as gen


def test_conditional_estimator():
    cls = np.array([0,1,0,0,1,0,1,0])
    r = np.array([1,2,3,4,1,5,1,1],dtype=float)
    x = np.arange(16.).reshape(8,2)**2
    mean, cov, w = flow.estimate(cls,r,x)
    assert np.isclose(w.sum(),len(w))
    assert np.allclose(w@x/len(w),mean)
    assert all(np.isclose(w[cls==k].mean(),1) for k in (0,1))
    assert not np.allclose(mean, np.average(x,weights=r,axis=0))
    # Compare with a direct numerical derivative of the mixture on
    # observation multiplicities. Nuisance normalization is part of it.
    def plug(n):
        return sum(n[cls==k].sum()/n.sum()*np.average(x[cls==k],
                   weights=(n*r)[cls==k],axis=0) for k in (0,1))
    eps=1e-5
    grad=np.array([(plug(1+eps*d)-plug(1-eps*d))/(2*eps) for d in np.eye(len(cls))])
    assert np.allclose(cov,grad.T@grad*len(cls)/(len(cls)-1))
    direct, err, _ = flow.estimate(cls,np.ones_like(r),x)
    assert np.allclose(direct,x.mean(axis=0))
    assert np.allclose(err,np.cov(x.T)/len(cls))
    with pytest.raises(ValueError):
        flow.estimate(cls,r*.9,x)


def test_transfer_covariance_and_bin_sums():
    # 30 positives and 70 negatives sampled before imposing the known
    # equal totals. Bin probabilities differ within each side.
    a = (np.arange(100)<30)
    b = (np.arange(100)%5==0)&a | ((np.arange(100)%2==0)&~a)
    raw=np.column_stack((a,~a,b&a,~b&a,b&~a,~b&~a))
    m,c,_ = flow.estimate(np.zeros(len(a)),np.ones(len(a)),raw)
    v,cov = flow.contrast(m,c,10.,.05)
    assert np.allclose(v,[-1.5,1.5])
    stat=25*(.2*.8/30+.5*.5/70)*100/99
    assert np.isclose(cov[0,0],stat+(.3*.05/2)**2)
    assert np.allclose(cov.sum(axis=0),0.)
    with pytest.raises(ValueError):
        flow.contrast(np.zeros_like(m),c,10.,.05)


def test_signed_prediction():
    class Reference:
        meta = dict(tag='ref',cfg=dict(seed=123),seed=789)

        def disjoint(self,bins):
            assert bins == [('all',.25*2**(5/3),1.),('all',1.,.25*2**(7/3))]
            return np.array([20.,30.]),np.zeros((2,2))

    x=np.array([0.,0.,.85,1.05,1.1,1.35])
    side=np.array(['S0','S0','W','F','F','F'])
    meta=dict(cfg=dict(cut=1.,seed=124),seed=790,mint=dict(J=6.,dJ=.01))
    table,summary,c=flow.transfer(meta,np.zeros(6),np.ones(6),x,x,side,Reference())
    d={r['outcome']:r['diff_pb'] for r in table}
    assert np.allclose([d[k] for k in ('S0','W','F','zero','below1','below2','all')],
                       [2,1,-3,2,3,0,0])
    assert np.isclose(summary['step'],-1/20-2/30)
    assert np.allclose(c[-1],0)


def test_inject_and_boost_confined_to_private_test():
    sp = gen.MG/'Template/NLO/SubProcesses'
    local = (sp/'deltar_local.f').read_text()
    mint = (sp/'mint_module.f90').read_text()
    assert 'projected(a)-plain' in gen.inject(local)
    with pytest.raises(ValueError):
        gen.inject(local*2)
    assert gen.accelerate(mint,1)==mint
    assert gen.accelerate(mint,16).replace('    upper_bound=upper_bound/16d0\n','')==mint
    with pytest.raises(ValueError):
        gen.accelerate(mint,0)

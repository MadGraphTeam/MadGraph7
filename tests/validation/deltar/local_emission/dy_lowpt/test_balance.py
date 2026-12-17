"""Independent fixtures for the signed empty-state accounting."""
import gzip
from pathlib import Path
import sys

import numpy as np
import pytest

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import floor_balance as ledger
import balance_events


def test_contrasts_and_tail_packing():
    cells=np.zeros((7,9))
    var=np.zeros((7,9))
    group=(0,1,2,5)
    for j,k in enumerate(group):
        a=j+1
        # Pressure on the signs: last group has a negative ordinary F,
        # second has a negative H. No C profile for a heavy Born.
        h=-5 if j==1 else 5
        f=-.2 if j==3 else .2
        cd=1.3 if j==3 else 2.5
        s0=7.-.3-f-1.3
        cells[k,:]=a*np.array([30.,h,7.,h/5,.3,f,cd,1.3,s0])
        cells[3,1+j]=1.2*a
        cells[3,5+j]=1.*a
        cells[4,1+j]=.8*a
        cells[4,5+j]=.4*a
        cells[6,0]+=a*s0
        var[k,6]=a
        var[k,7]=a
    # Identical statistical noise on C and C_D2 cancels in their difference.
    cov=np.diag(var.flatten())
    for k in group:
        cov[9*k+6,9*k+7]=cov[9*k+7,9*k+6]=var[k,6]
    result=ledger.project(cells.ravel(),cov)
    table={(r['group'],r['term']):r for r in result}
    def val(key,g='light'):
        return table[g,key]['pb']
    assert val('C_return')==pytest.approx(7.2)
    assert val('C_return','heavy')==pytest.approx(0.)
    assert table['all','C_return']['se_pb']==pytest.approx(0.)
    assert val('C_1_2')==pytest.approx(7.8)
    assert val('C_1_2_D2')==pytest.approx(.6)
    assert val('C_2_3')==pytest.approx(1.2)
    assert val('C_3_5','forward')==pytest.approx(.6)
    assert val('C_5_10','all')==pytest.approx(4.)
    assert val('C_ge10','heavy')==pytest.approx(1.6)
    assert val('S0_D2')-val('S0_unprofiled')==pytest.approx(7.2)
    assert val('gap_full_IR')==pytest.approx(val('gap_D2')+.6)
    assert val('gap_unprofiled')==pytest.approx(val('direct')-15.)
    cells[6,0]+=.01
    with pytest.raises(ValueError,match='disagrees'):
        ledger.project(cells.ravel(),cov)
    cells[6,0]-=.01
    cells[0,6:9]=[2.,.8,cells[0,8]]
    with pytest.raises(ValueError,match='balance'):
        ledger.project(cells.ravel(),cov)


def test_incoming_signed_and_class_selected(tmp_path):
    path=tmp_path/'born.lhe.gz'
    def beam(a,e):
        return f"{a} -1 0 0 501 0 0 0 {np.sign(a)*e} {e} 0 0 0\n"
    with gzip.open(path,'wt') as f:
        f.write('<event>\n4 1 -1 18 0 0\n'+beam(1,25)+beam(-1,100)+'</event>\n')
        f.write('  <event>\n5 1 1 28 0 0\n</event>\n')
    f,y=balance_events.incoming(path,np.array([True,False]),[-1.,1.])
    assert f.tolist()==[1,0]
    assert np.isnan(y[1]) and y[0]==pytest.approx(np.log(2))
    with pytest.raises(ValueError,match='sign'):
        balance_events.incoming(path,np.array([True,False]),[1.,1.])

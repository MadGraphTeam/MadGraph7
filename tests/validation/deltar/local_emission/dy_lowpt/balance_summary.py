#!/usr/bin/env python3
"""Read back the integrated Drell-Yan handoff and the independent LHE shower.

For each PDF prescription, use a single MINT observation to predict
the means of three run variants. Only the pre-shower S0 count is predicted
this way. All statements about final pair recoil use the shower files.
"""
import argparse
import csv
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_dy import save

FILES = {
    'nominal': ('livedeep','shape2','psproj'),
    'mggrid': ('mgexact','mgshaped','mgproj')
}
CLASSES = ('light','central','middle','forward','heavy','all')


def read(path, column):
    result={}
    with path.open() as f:
        for row in csv.DictReader(f):
            key=(row['group'],row[column])
            value,err=float(row['pb']),float(row['se_pb'])
            if (key in result or key[0] not in CLASSES or not math.isfinite(value)
                    or not math.isfinite(err) or err<0):
                raise ValueError(f'invalid {key} in {path}')
            result[key]=(value,err)
    return result


def validate(balance,events):
    def check(a,b):
        if not math.isclose(a,b,rel_tol=1e-10,abs_tol=1e-8):
            raise ValueError(f'failed identity {a} vs {b}')

    for group in CLASSES:
        def b(k):
            return balance[group,k][0]

        check(b('N'), b('S_Delta')+b('H_Delta'))
        check(b('S_Delta_empty'), b('N_empty')-b('H_Delta_empty'))
        check(b('direct'), b('H_Delta_empty')-b('hard_debit')-b('remnant_debit'))
        check(b('C_debit'), b('C_ge2')+b('C_1_2'))
        check(b('C_ge2'), b('C_2_3')+b('C_3_5')+b('C_5_10')+b('C_ge10'))
        check(b('C_return'), b('C_1_2')-b('C_1_2_D2'))
        check(b('S0_D2'), b('S0_unprofiled')+b('C_return'))
        check(b('S0_projected'), b('S0_unprofiled')+b('C_debit'))
        check(b('gap_D2'), b('S0_D2')-b('S_Delta_empty'))
        check(b('gap_full_IR'), b('direct')-b('C_ge2'))
        check(b('gap_unprofiled'), b('direct')-b('C_debit'))
        if b('C_1_2_D2') < -1e-8 or b('C_return') < -1e-8:
            raise ValueError('profile enhanced a positive credit')
        for i,sample in enumerate(events):
            def event(k):
                return sample[group,k][0]

            check(event('floor'),event('zero')+event('floor_nonzero'))
            check(event('floor'),event('floor_below1')+event('floor_above1'))
            if i>0:
                check(event('Born'),event('floor'))
            if group=='all':
                for scale in ('1','2'):
                    check(event('total_below'+scale),
                          event('floor_below'+scale)+event('rest_below'+scale))
                for k in ('Born','floor','zero','floor_above1','floor_below1'):
                    check(event(k),sample['light',k][0]+sample['heavy',k][0])
    check(balance['heavy','C_return'][0],0.)


def measure(source, mode):
    a,d,p=FILES[mode]
    tags=('refdeep',a,d,p)
    b=read(source/(mode+'_integrals.csv'),'term')
    e=[read(source/(t+'_'+mode+'.csv'),'outcome') for t in tags]
    validate(b,e)
    rows=[]

    def compare(group,tag,name,x,y):
        gap=x[0]-y[0]
        error=math.hypot(x[1],y[1])
        rows.append(dict(mode=mode,group=group,tag=tag,contrast=name,left=x[0],
                         left_se=x[1],right=y[0],right_se=y[1],diff_pb=gap,
                         se_pb=error,pull=gap/error if error else ''))

    for group in CLASSES:
        # The Delta reference differs from the surrogate by both the
        # distribution of starting scales and the actual first-emission law.
        compare(group,tags[0],'S normalization',e[0][group,'Born'],b[group,'S_Delta'])
        if group=='all':
            compare(group,tags[0],'H normalization',e[0][group,'other'],b[group,'H_Delta'])
        compare(group,tags[0],'proxy minus Delta floor',
                b[group,'S_Delta_empty'],e[0][group,'floor'])
        for i,key in enumerate(('S0_unprofiled','S0_D2','S0_projected'),1):
            compare(group,tags[i],'S0 minus integral',e[i][group,'floor'],b[group,key])
            terms=['floor','zero','floor_nonzero','floor_above1','floor_below1']
            if group=='all':
                terms+=['rest_below1','total_below1','floor_below2','rest_below2','total_below2']
            for k in terms:
                compare(group,tags[i],k+' minus Delta',e[i][group,k],e[0][group,k])
        compare(group,d,'S0 change minus prediction',
                (e[2][group,'floor'][0]-e[1][group,'floor'][0],
                 math.hypot(e[2][group,'floor'][1],e[1][group,'floor'][1])),
                b[group,'C_return'])
    return rows


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('output',type=Path)
    ap.add_argument('--source',type=Path,default=HERE/'evidence'/'handoff')
    ap.add_argument('--modes',nargs='+',choices=FILES,default=list(FILES))
    args=ap.parse_args()
    save(args.output,[r for m in args.modes for r in measure(args.source,m)])

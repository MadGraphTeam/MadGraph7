#!/usr/bin/env python3
"""Check how far Pythia's ISR trial envelope affects the signed DY spectrum.

Build a private SimpleSpaceShower in a separate executable. Its existing
overFac multiplies every QCD proposal integral and divides the acceptance.
No tune, physical kernel, MG weight or production executable is changed.
The unit-factor replay must agree event by event before the wider trial.
"""
import argparse
import gzip
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import grid_replay as grid
import paired_grid as paired
import recoil
from compare_dy import Sample, save

SOURCE='79b9f2334af443005b7c4722dc629ca4facdce6663b73815c1fa0278aacfa789'
HOOK=r"""
namespace {
struct TrialCounts {
  long long calls = 0, tests = 0, above = 0, low = 0;
  int factor = std::getenv("DY_ISR_HEADROOM") ? std::atoi(std::getenv("DY_ISR_HEADROOM")) : 0;
  ~TrialCounts() {
    std::cerr << "DY_ISR_HEADROOM " << factor << " " << calls << " "
              << tests << " " << above << " " << low << std::endl;
  }
};
TrialCounts dyTrials;
}
"""


def widen(text):
    """Use the same safety factor machinery as the ISR uncertainty weights."""
    edits = [
        ('namespace Pythia8 {','namespace Pythia8 {\n'+HOOK),
        ('  double overFac        = doUncertaintiesNow ? overFactor : 1.0;',
         '''  if (doUncertaintiesNow || dyTrials.factor < 1) std::abort();
  ++dyTrials.calls;
  double overFac = dyTrials.factor;'''),
        ('    wt *= xPDFmotherNew / xPDFdaughterNew;\n\n    // If doing uncertainty variations',
         '''    wt *= xPDFmotherNew / xPDFdaughterNew;
    ++dyTrials.tests;
    if (wt > 1.) { ++dyTrials.above; if (pT2 < 4.) ++dyTrials.low; }

    // If doing uncertainty variations''')]
    for old,new in edits:
        if text.count(old)!=1:
            raise ValueError('unrecognized proposal source '+old[:50])
        text=text.replace(old,new)
    if 'wt /= overFac;' not in text:
        raise ValueError('missing proposal correction')
    return text


def build(work):
    py=Path(os.environ['PYTHIA8'])
    src=py/'src/SimpleSpaceShower.cc'
    grid.require(src,SOURCE)
    grid.require(grid.DRIVER_SRC,grid.DRIVER)
    instrumented=widen(src.read_text())
    data=work/'dy_deep/external/bin'
    grid.require(data/'grid.cc',json.loads((data/'build.json').read_text())['grid.cc'])
    if grid.instrument(grid.DRIVER_SRC.read_text())!=(data/'grid.cc').read_text():
        raise ValueError('unknown driver')
    folder=work/'dy_deep/headroom/bin'
    folder.mkdir(parents=True,exist_ok=False)
    patched=folder/'SimpleSpaceShower.cc'
    patched.write_text(instrumented)
    def call(*args):
        subprocess.run(['g++','-O2','-std=c++17','-I'+str(py/'include'),
                        '-I'+str(grid.FJ),'-I'+str(HERE),'-pthread',*args],check=True,cwd=folder)
    call('-fPIC','-c',patched)
    # Link the private object ahead of the static archive to replace
    # only SimpleSpaceShower.o. All original libraries stay untouched.
    lib=py/'lib/libpythia8.a'
    call(grid.DRIVER_SRC,'SimpleSpaceShower.o',data/'fjcore.o',lib,'-ldl','-o','nominal')
    call(data/'grid.cc','SimpleSpaceShower.o',data/'interface.o',data/'grid.o',data/'fjcore.o',
         lib,'-lgfortran','-lquadmath','-ldl','-o','mggrid')
    pins={f.name:recoil.sha(f) for f in (lib,folder/'nominal',folder/'mggrid',patched,
                                         data/'grid.cc',grid.DRIVER_SRC)}
    pins['input']=SOURCE
    (folder/'build.json').write_text(json.dumps(pins,indent=2)+'\n')


def counts(log, factor):
    markers=re.findall(r'^DY_ISR_HEADROOM (\d+) (\d+) (\d+) (\d+) (\d+)$',log,re.M)
    if len(markers)!=1:
        raise ValueError('no private trial counter')
    nums=list(map(int,markers[0]))
    if nums[0]!=factor or min(nums[1:3])<=0 or not 0<=nums[4]<=nums[3]<=nums[2]:
        raise ValueError('invalid counters')
    return dict(zip(('factor','calls','tested','above','below2'),nums))


def paired_rows(w,p,y,pt,yt,rel):
    for region in paired.REGIONS:
        for lo,hi in paired.BINS:
            a=paired.mask(p,y,region,lo,hi)
            b=paired.mask(pt,yt,region,lo,hi)
            z=w*(b.astype(int)-a.astype(int))
            mean=z.mean()
            yield dict(region=region,lo=lo,hi=hi,before=(w*a).mean(),after=(w*b).mean(),
                       change_pb=mean,se_pb=np.hypot(z.std(ddof=1)/np.sqrt(len(z)),mean*rel),
                       in_count=int((~a & b).sum()),out_count=int((a & ~b).sum()))


def exact(old,new,n):
    for suffix in ('.csv','.ceiling.csv'):
        with old.with_suffix(suffix).open() as a,new.with_suffix(suffix).open() as b:
            header=next(a).rstrip()
            h=next(b).rstrip()
            extra=h==header+',n_veto'
            if h!=header and not extra:
                raise ValueError('incompatible columns')
            for i in range(n):
                if next(a).rstrip()+(',0' if extra else '')!=next(b).rstrip():
                    raise ValueError(f'unit headroom differs in {suffix} event {i}')
            if next(b,None) is not None:
                raise ValueError('unexpected event count')


def run(work,name,variant,factor,check_n):
    folder=work/'dy_deep/headroom'
    tag='dy_'+name
    event,old,info,mode,_,params,_=grid.hf.inputs(work,tag)
    label=name if variant=='nominal' else name+'_mggrid'
    sample=Sample.from_disk(work/'dy_deep/core',label)
    if variant=='mggrid':
        old=grid.checked(work,tag)
    meta=sample.meta
    grid.require(event,meta['source']['lhe'])
    grid.require(old.with_suffix('.csv'),meta['source']['obs'])
    grid.require(old.with_suffix('.ceiling.csv'),meta['source']['shower'])
    n=meta['n']
    check_n=min(n,check_n)
    driver=folder/'bin'/variant
    pins=json.loads((folder/'bin/build.json').read_text())
    grid.require(driver,pins[variant])
    out=folder/(label+'_x'+str(factor))
    if out.with_suffix('.json').exists():
        raise FileExistsError(out)
    with tempfile.TemporaryDirectory(dir=folder) as tmp:
        lhe=Path(tmp)/'events.lhe'
        with gzip.open(event,'rb') as f,lhe.open('wb') as g:
            shutil.copyfileobj(f,g)
        logs=[]
        for fac,target,nreq in [(1,Path(tmp)/'control',check_n),(factor,out,n)]:
            cmd=[driver,'--lhe',lhe,'--out',target,*params,'--nevents',str(nreq)]
            log=target.with_suffix('.log')
            with log.open('w') as f:
                subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,
                               env=dict(os.environ,DY_ISR_HEADROOM=str(fac),
                                        MG_NN23_GRID=str(work/'runs'/tag/grid.TAB)))
            logs.append(counts(log.read_text(),fac))
            summary=target.with_suffix('.summary.txt').read_text()
            if grid.hf.check_inputs(summary,'nominal')!=grid.hf.check_inputs(old.with_suffix('.summary.txt').read_text(),'nominal'):
                raise ValueError('changed shower settings')
            if fac==1:
                exact(old,target,nreq)
                print(label,'exact',nreq,logs[-1],flush=True)
    grid.verify_join(old,out,n,mode)
    c=[]
    for path in (old,out):
        x=recoil.load_table(path.with_suffix('.csv'),['ievt','status','w_lhe','ll_pt','ll_y'])
        if x['status'].any() or not np.array_equal(x['ievt'],np.arange(n)):
            raise ValueError('missing or reordered events')
        c.append(x)
    if not np.array_equal(c[0]['w_lhe'],c[1]['w_lhe']):
        raise ValueError('weight changed')
    a,b=c
    rows=list(paired_rows(a['w_lhe'],a['ll_pt'],a['ll_y'],b['ll_pt'],b['ll_y'],meta['rel']))
    for r in rows:
        value,err=sample.disjoint([(r['region'],r['lo'],r['hi'])])
        if not np.isclose(value.item(),r['before'],rtol=1e-9,atol=1e-9):
            raise ValueError('different signed rate')
        if r['region']=='all' and r['lo']==0 and r['hi'] in (1.,2.):
            print(label,r)
    save(out.with_suffix('.paired.csv'),rows)
    proof=dict(run=label,n=n,check_n=check_n,counters=logs,driver=pins[variant],
               changes=recoil.sha(out.with_suffix('.paired.csv')),lhe=meta['source']['lhe'],
               original=meta['source']['obs'],after=recoil.sha(out.with_suffix('.csv')))
    out.with_suffix('.json').write_text(json.dumps(proof,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work',type=Path)
    ap.add_argument('tags',nargs='*')
    ap.add_argument('--build',action='store_true')
    ap.add_argument('--grid',choices=['nominal','mggrid'],default='mggrid')
    ap.add_argument('--factor',type=int,choices=(2,4,8),default=4)
    ap.add_argument('--check',type=int,default=12000)
    args=ap.parse_args()
    if args.check<=0:
        ap.error('a positive number of control records is required')
    if args.build:
        build(args.work.resolve())
    for tag in args.tags:
        run(args.work.resolve(),tag,args.grid,args.factor,args.check)

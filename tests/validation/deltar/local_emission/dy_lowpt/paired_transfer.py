#!/usr/bin/env python3
"""Test the local change of the signed event measure in a finished DY export.

Copy all eight channels privately, train new grids and take fresh draws.
At each draw recompute the unprofiled weights on exactly
the same lists as the profiled weights. No generation job is rerun or edited.
"""
import argparse
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent), str(HERE.parent/'integrand')]
from shape_power import BASE, CHECK, DECLARE, SAVE
from restoration_replay import copy_channel, execute, sha, TEMPLATE
from restored_moments import KINDS, PIN
from weighted_moments import read_moments
import grid18_check as grid
import probe
import shape_power
import same_grid


EDGES = (.25,.5,.75,1.,1.25,1.5,2.,5.)
LOSS = """
                        if (projected(a).ne.plain) then
                           if (res(a).le.q0.or.res(a).ge.deltar_pt0.or.q0.ne.deltar_qcut)
     $                          error stop 'escaped restoration window'
                           call undone%restore(t,ends(1),res(a),plain-projected(a),v1,v2,unit_credit,sub_shift)
                           removed=removed+unit_credit
                           i=leader(sec(a),f)
                           ptcheck=norm2(momenta(1:2,fks_i_d(sec(a)),i))
                           if (ptcheck.gt.res(a)*(1d0+1d-9)) error stop 'recoil above t'
                           irbin=1+count(ptcheck.ge.drw_edges)
                           drw(irbin,1)=drw(irbin,1)-unit_credit
                           drw(4,6)=drw(4,6)+plain-projected(a)
                           drw(5,6)=drw(5,6)+plain*v1*v2
                           drw(6,6)=drw(6,6)+plain
                        endif
"""
W_CHECK = """
         if (any(before.lt.-1d-10*max(1d-24,abs(base),sum(abs(radiative)),abs(removed))))
     $        error stop 'negative shift of W with positive thinning'
         drw(9,6)=drw(9,6)+abs(w0)+sum(abs(radiative))
"""
Y = """
               i=leader(sec(a),p+naux)
               if (i.ne.0) then
                  ptcheck=norm2(momenta(1:2,fks_i_d(sec(a)),i))
                  irbin=1+count(ptcheck.ge.drw_edges)
                  drw(irbin,2)=drw(irbin,2)+before(a,p)
                  drw(irbin,3)=drw(irbin,3)+max(0d0,before(a,p)-radiative(a,p))-max(0d0,-radiative(a,p))
                  drw(irbin,5)=drw(irbin,5)+radiative(a,p)
               endif
"""
LABELS = ('credit_removed', 'S0_gain', 'W_gain', 'raw_reduction', 'C_before',
          'C_raw', 'abs_reduction','abs_moved_above', 'absolute')



def fixed_coupling(root, level):
    """Apply the same fixed strong-coupling NLO convention as generate.py."""
    import generate
    generate.fix_coupling(root, level)
    card = root / 'Source/run_card.inc'
    text = card.read_text()
    text = probe.replace(text,'DELTAR_RUNNING = .TRUE.','DELTAR_RUNNING = .FALSE.')
    text = probe.replace(text,'DELTAR_EVOLUTION = 3','DELTAR_EVOLUTION = 0')
    card.write_text(text)
    execute(root/'Source',['make','-j1','../lib/libgeneric.a'],'rebuild.log')
    return dict(level=level, coupling=sha(root/'Source/alfas_functions.f'),card=sha(card))


def observe(sp, level=None):
    if level is not None and not 2 <= level <= 9:
        raise ValueError('use levels 2 through 9')
    weak = level is not None
    edges = shape_power.EDGES if weak else EDGES
    pins = {name:sha(TEMPLATE/'SubProcesses'/name) for name in PIN}
    card = grid.run_card_settings((sp.parent/'Source/run_card.inc').read_text())
    if card['evolution'] == 1 and card['born_scales'] and not weak:
        # Diagnostic with the driver's own PDF grid on both sides.
        src = TEMPLATE / 'SubProcesses' / 'deltar_local.f'
        pins['deltar_local.f'] = hashlib.sha256(same_grid.change(src.read_text()).encode()).hexdigest()
    elif card['evolution'] != 3 or card['born_scales']:
        raise ValueError('unknown evolution inputs')
    probe.instrument(sp, pins=pins, restored=weak)
    source = sp/'deltar_local.f'
    txt = source.read_text()
    changes = [
        ('[10d0,20d0,30d0,50d0,75d0,100d0,150d0,200d0]', '['+','.join(f'{q:g}d0' for q in edges)+']'),
        ('      integer irbin', DECLARE.replace('LEVEL',str(level or 0))+'      integer irbin'),
        ('         half_diff=0d0', SAVE+'         half_diff=0d0'),
        ('                        if (deltar_isr_shape.ne.0',
         '                        plain=projected(a)\n                        if (deltar_isr_shape.ne.0'),
        ('                        call ordered%restore(',
         (shape_power.LOSS if weak else LOSS)+'                        call ordered%restore('),
        ('         call combine_first(born(ib),base,', BASE+'         call combine_first(born(ib),base,'),
    ]
    if weak:
        changes += [
            ('                  drw(irbin,1)=drw(irbin,1)+r(a)',
             '                  if (born(ib).le.0d0.or.res(a).gt.q0) drw(irbin,1)=drw(irbin,1)+r(a)'),
            ('                  drw(irbin,6)=drw(irbin,6)+0.5d0*h(a,p)', ''),
            ('         first_norms(16)=', CHECK+'         first_norms(16)='),
        ]
    else:
        changes += [
            (probe.X, ''), (probe.Y, Y),
            (probe.F, probe.F+'                  drw(9,6)=drw(9,6)+abs(fin(a))\n'),
            ('         first_norms(16)=', CHECK.replace('         deallocate(before)',W_CHECK)+'         first_norms(16)='),
            ('         deallocate(unavailable,projected)', '         deallocate(before,unavailable,projected)'),
        ]
    for old,new in changes:
        txt = probe.replace(txt,old,new)
    if max(map(len,txt.splitlines()))>132:
        raise ValueError('long line in fixed form observer')
    source.write_text(txt)
    return dict(native=pins, observer=sha(source), procedure=sha(probe.PROCEDURE),
                measurement=sha(Path(shape_power.__file__)), driver=sha(Path(__file__)))


def train(src, out, seed, points, iters, level=None, *, observer=observe):
    src, out = src.resolve(), out.resolve()
    if (out.is_relative_to(src) or out.exists() or min(points,seed)<100 or iters<2):
        raise ValueError('need a fresh destination, points and seed >= 100, >= 2 iterations')
    sp = src/'SubProcesses'
    card = grid.run_card_settings((src/'Source/run_card.inc').read_text())
    if (card['mode']!=3 or not card['isr_restore'] or card['isr_shape'] not in (1,2)
            or card['screen']!=1 or card['pt0']!=2. or card['qcut'] not in (.5,1.)
            or card['ordering']!=2 or card['kernel']!=2 or card['shared']!=0.):
        raise ValueError("requires the profiled DY benchmark")
    if level is not None and (card['evolution'] != 3 or not card['running'] or card['qcut'] != 1.):
        raise ValueError('the fixed-coupling test needs the 1 GeV nominal sample')
    groups = [Path(k)/f'GF{i}.0' for k in KINDS['dy'] for i in (1,2)]
    dst = out/'copy'
    manifest = dict(input=src.name,card=card,points=points,iterations=iters,records=[])
    for idx,group in enumerate(groups):
        origin = sp/group
        original = (origin/'mint_grids').read_text()
        request = (origin/'input_app.txt').read_text()
        if (grid.request_folds(request)!=(2,2,1)
                or grid.g.read_marker(original) != grid.expected_marker(card,(2,2,1))):
            raise ValueError(f'wrong grid at {group}')
        if idx==0:
            gf = copy_channel(src,sp,dst,group)
            if level is not None:
                manifest['fixed'] = fixed_coupling(dst, level)
            manifest['sources'] = observer(dst/'SubProcesses', level)
        else:
            gf = dst/'SubProcesses'/group
            gf.mkdir()
            for item in origin.iterdir():
                if item.is_symlink() and item.name!='randinit':
                    target = gf/item.name
                    target.symlink_to(item.readlink())
                    if not target.resolve().is_relative_to(dst):
                        raise ValueError(f'external link in {group}')
            for f in ('mint_grids','grid.MC_integer'):
                (gf/f).write_bytes((origin/f).read_bytes())
        if not (gf.parent/'madevent_mintMC').is_file():
            execute(gf.parent,['make','-j1','madevent_mintMC'],'rebuild.log')
        lines = request.splitlines()[:11]
        if lines[7].split()[0] not in ('1','2') or lines[9].split()[0]!='all':
            raise ValueError('expected a completed unmerged DY channel')
        # Generation grids contain an extra envelope block and cannot
        # seed an integration. Regenerate step zero in the private copy.
        for name in ('mint_grids','grid.MC_integer'):
            (gf/name).unlink()
        base = lines.copy()
        base[:2] = ['3000 3', '0.00000001']
        base[7:9] = ['0','1 1 1']
        (gf/'randinit').write_text(f'r={seed+20+idx}\n')
        execute(gf,['../madevent_mintMC'],'training.log','\n'.join(base)+'\n')
        training = sha(gf/'mint_grids')
        lines[:2] = [f'{points} {iters}', '0.00000001']
        lines[7] = '1'
        (gf/'randinit').write_text(f'r={seed+idx}\n')
        execute(gf,['../madevent_mintMC'],'paired.log','\n'.join(lines)+'\n')
        raw = gf/'integrands.dat'
        archived = out/f'c{idx}.dat.gz'
        archived.write_bytes(gzip.compress(raw.read_bytes(),mtime=0))
        m = read_moments(archived.with_suffix(''),iters)
        print(group,m.n,m.mean[45:48],flush=True)
        manifest['records'].append(dict(channel=str(group),n=m.n,seed=seed+idx,file=archived.name,
                                        grid=sha(origin/'mint_grids'),training=training,sha256=sha(archived)))
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def project(m,c):
    mat = np.eye(63).reshape(7,9,63)
    total = mat[[3,4,6]].sum(axis=(0,1))
    records = dict(zip(LABELS,mat[5]))
    records.update(signed=total, before_abs=mat[5,8]+mat[5,6],
                   F_delta=mat[0].sum(axis=0), W_delta=mat[1].sum(axis=0),
                   W_neg_reduction=mat[2].sum(axis=0), S0_delta=mat[5,1])
    for col,label in enumerate(('F_delta','W_delta','W_neg_reduction','F','W')):
        for i in range(9):
            records[f'{label}_{i}'] = mat[col,i]
    if (abs((records['F_delta']+records['W_delta']+records['S0_delta']) @ m)>1.e-7
            or records['abs_moved_above'] @ m > 1.e-7
            or np.sum(abs((mat[:2,7:] @ m)))>1.e-7):
        raise ValueError('failed conservation or support check')
    output = []
    for name,vec in records.items():
        value = vec @ m
        output.append(dict(name=name,value=value,se=np.sqrt(max(0.,vec@c@vec)),unit='pb'))
    for label in ['absolute','before_abs']:
        v = records[label]
        j, sig = v @ m, total @ m
        grad = -.5*(total-v*sig/j)/j
        output.append(dict(name='negative_'+label,value=.5*(1.-sig/j),
                           se=np.sqrt(max(0.,grad@c@grad)),unit='fraction'))
    return output


def analyze(out):
    meta = json.loads((out/'manifest.json').read_text())
    if 'fixed' in meta:
        raise ValueError('use analyse_power on fixed-coupling output')
    rows = []
    seen = set()
    if len(meta['records'])!=8:
        raise ValueError('missing channels')
    for i,r in enumerate(meta['records']):
        f = out/f'c{i}.dat.gz'
        if r['file']!=f.name or sha(f)!=r['sha256'] or r['seed'] in seen or f.with_suffix('').exists():
            raise ValueError('invalid paired archive')
        seen.add(r['seed'])
        rows.append(read_moments(f.with_suffix(''),meta['iterations']))
    results = project(sum(r.mean for r in rows), sum(r.covariance for r in rows))
    with (out/'transfer.csv').open('w') as f:
        wr = csv.DictWriter(f,fieldnames=results[0],lineterminator='\n')
        wr.writeheader()
        wr.writerows(results)


def analyse_power(out, used):
    """Read the corresponding eight-channel weak test with the original observer."""
    m = json.loads((out/'manifest.json').read_text())
    run = dict(iterations=m['iterations'], procedure=m['sources']['procedure'],
               pins=dict(shape=m['card']['isr_shape'], k=m['fixed']['level'],
                         measurement=m['sources']['measurement']),
               channels=[dict(name=r['channel'],data=r['file'],digest=r['sha256'],seed=r['seed'])
                         for r in m['records']])
    (out/'run.json').write_text(json.dumps(run,indent=2)+'\n')
    return shape_power.analyse(out, used)


if __name__=='__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('src',type=Path)
    parser.add_argument('out',type=Path)
    parser.add_argument('--points',type=int,default=6000)
    parser.add_argument('--iterations',type=int,default=3)
    parser.add_argument('--seed',type=int,required=True)
    parser.add_argument('--levels',type=int,choices=range(2,10),nargs='+',
                        help='retrain at fixed alpha_s = 0.118 times 2^(-level)')
    args = parser.parse_args()
    os.environ.update(OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
    if args.levels:
        if len(set(args.levels)) != len(args.levels):
            parser.error("duplicate level")
        args.out.mkdir(parents=True,exist_ok=False)
        seen = set()
        for j,k in enumerate(args.levels):
            dest = args.out / f'L{k}'
            train(args.src,dest,args.seed+50*k,args.points,args.iterations,k)
            row = analyse_power(dest, seen)
            with (args.out/'power.csv').open('a',newline='') as f:
                wr = csv.DictWriter(f,fieldnames=row,lineterminator='\n')
                if not j:
                    wr.writeheader()
                wr.writerow(row)
    else:
        train(args.src,args.out,args.seed,args.points,args.iterations)
        analyze(args.out)

#!/usr/bin/env python3
"""Collect small, numeric Drell-Yan controls alongside the count archive.

Use a completed local validation workspace. Copy aggregate tables and
hashes, never generated events, machine paths or private exports.
"""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from compare_dy import save
import study
import balance_summary as balance
import paired_grid
import handoff_steps

RUNS = ('refdeep', 'igo', 'igp', 'igr', 'igc', 'qhalf', 'livedeep', 'shape1',
        'shape2', 'shapehalf', 'psproj', 'mgexact', 'mgshaped', 'mgproj')
PROBES = ('phys','hold','d1_ir','half_ir','mg_total')
HEADROOM = {
    4: ('refdeep', 'shape2', 'refdeep_mggrid', 'mgexact_mggrid', 'mgshaped_mggrid'),
    8: ('refdeep_mggrid', 'mgexact_mggrid'),
}


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def counts(root, tag, sample):
    base = root/'measurements'/('deep_'+tag)
    label = 'dy_'+tag
    result = [x for x in read(base/'step1.csv') if x['scope']=='total']
    if len(result)!=1 or result[0]['export']!=label:
        raise ValueError(f'missing integral for {label}')
    cfg = sample.meta['cfg']
    mode = int(result[0]['mode'])
    signed, absolute = map(float, (result[0]['signed'], result[0]['abs']))
    if (mode!=cfg['mode'] or not math.isclose(absolute,sample.meta['J'],rel_tol=1e-6)
            or not math.isclose(signed,sample.meta['mint']['I'],rel_tol=1e-6)):
        raise ValueError(f'wrong integrals for {tag}')
    jobs = read(base/'mint_audit.csv')
    n = sum(int(x['accepted']) for x in jobs)
    if n!=sample.meta['n'] or any(x['export']!=label for x in jobs):
        raise ValueError(f'wrong MINT totals in {tag}')
    excess = sum(float(x['excess']) for x in jobs)
    events = {(x['cls'],x['sign']):int(x['observed']) for x in read(base/'events.csv')
              if x['scope']=='total' and x['source']=='merged' and x['export']==label}
    classes = ('S0','W','F') if mode==3 else ('S','H')
    for sign in ('pos','neg'):
        if sum(events[c,sign] for c in classes)!=events['all',sign]:
            raise ValueError('inconsistent class totals')
    if events['all','neg']!=sample.meta['negative'] or sum(events['all',s] for s in ('pos','neg'))!=n:
        raise ValueError('sign counts disagree')
    info = {}
    if mode==3:
        for x in read(base/'classes.csv'):
            if x['scope']=='total' and x['mixture']=='fixed' and x['export']==label:
                info[x['cls'],x['quantity']]=(float(x['value']),float(x['error']))
        if not math.isclose(sum(info[c,'neg_share'][0] for c in classes),
                            info['all','neg_share'][0],rel_tol=1e-7,abs_tol=1e-12):
            raise ValueError('pre-unweighting signs disagree')
    alerts = [r['check'] for r in read(base/'checks.csv') if r['status']!='ok']
    header = dict(result[0], n=n, clipped=sum(int(x['saturated']) for x in jobs),
                  excess=excess, rate_bound_pb=2*absolute*excess/n,
                  alerts=' '.join(sorted(set(alerts))))
    # Conditional on the accepted proposals, the class choice has a
    # separate Poisson-binomial error. Keep it apart from the error on
    # the trial integral (all proposals, including rejected ones).
    trigger = {(r['cls'],r['sign']):r for r in read(base/'events.csv')
               if r['scope']=='joined' and r['source']=='prediction' and r['export']==label}
    rows = []
    for c in (*classes,'all'):
        row = dict(export=label,cls=c,pos=events[c,'pos'],neg=events[c,'neg'])
        for sign in ('pos','neg'):
            r = trigger[c,sign] if mode==3 and c!='all' else None
            if r and int(r['observed'])!=row[sign]:
                raise ValueError(f'wrong trigger count for {tag} {c} {sign}')
            row[sign+'_expected']=r['pred_trigger'] if r else ''
            row[sign+'_conditional_se']=r['err_trigger'] if r else ''
        for q in ('signed_pb','abs_share','neg_share','neg_share_accepted','saturation_shift_neg_share'):
            row[q], row[q+'_se'] = info[c,q] if mode==3 else ('','')
        rows.append(row)
    return header,rows


def validate_signs(source,samples):
    rates = {r['export']: r for r in read(source/'rates.csv')}
    rows = read(source/'signs.csv')
    if set(rates)!={'dy_'+tag for tag in RUNS}:
        raise ValueError('missing or extra run')
    for tag in RUNS:
        label='dy_'+tag
        meta=samples[tag if tag in samples else tag+'_mggrid'].meta
        r=rates[label]
        classes={x['cls']:x for x in rows if x['export']==label}
        wanted={'S0','W','F'} if int(r['mode'])==3 else {'S','H'}
        if (set(classes)!=wanted|{'all'} or int(r['n'])!=meta['n'] or
                int(classes['all']['neg'])!=meta['negative'] or
                int(classes['all']['pos'])+meta['negative']!=meta['n'] or
                not math.isclose(float(r['abs']),meta['J'],rel_tol=1e-6) or
                not math.isclose(2*float(r['abs'])*float(r['excess'])/meta['n'],
                                 float(r['rate_bound_pb']))):
            raise ValueError(f'bad totals for {tag}')
        for key in ('pos','neg'):
            if sum(int(classes[c][key]) for c in wanted)!=int(classes['all'][key]):
                raise ValueError(f'invalid signed sum for {tag}')
        if 'S0' in wanted:
            for row in classes.values():
                signed = (float(row['abs_share'])-2*float(row['neg_share']))*float(r['abs'])
                if not math.isclose(float(row['signed_pb']),signed,rel_tol=2e-7,abs_tol=1e-7):
                    raise ValueError(f'inconsistent signed trial integral in {tag}')
            # Class selection can also change the sign. Only the sum is fixed.
            conditional=sum(float(classes[c][s+'_expected']) for c in wanted for s in ('pos','neg'))
            if not math.isclose(conditional,meta['n'],abs_tol=0.05):
                raise ValueError(f'bad conditional count in {tag}')
            for key in ('abs_share','neg_share','neg_share_accepted'):
                if not math.isclose(sum(float(classes[c][key]) for c in wanted),
                                    float(classes['all'][key]), rel_tol=1e-7,abs_tol=1e-12):
                    raise ValueError(f'invalid pre-unweighting sum for {tag}')


def compact(root, dest):
    study.archive(root/'dy_deep/core',dest)
    samples=study.read(dest)
    rates,signs=[],[]
    for name in RUNS:
        meta=samples[name if name in samples else name+'_mggrid']
        header,rows=counts(root,name,meta)
        rates.append(header)
        signs+=rows
    save(dest/'rates.csv',rates)
    save(dest/'signs.csv',signs)
    validate_signs(dest,samples)
    overlaps=[row for tag in paired_grid.RUNS for row in paired_grid.intersections(root,tag)]
    list(paired_grid.analyze(samples,overlaps))
    save(dest/'intersections.csv',overlaps)
    src=root/'dy_deep'

    def take(rel, target=None):
        path=dest/(target or rel)
        path.parent.mkdir(parents=True, exist_ok=True)
        value=(src/rel).read_text().rstrip()+'\n'
        if any(prefix in value for prefix in ('/shared/','/home/','/tmp/')):
            raise ValueError(f'non-portable data in {rel}')
        path.write_text(value)

    for ext in ('csv','json'):
        take('survival/survival.'+ext,'survival.'+ext)
    for folder,mode in [('prod_safe','nominal'),('mg_tail','mggrid')]:
        for tag in ('refdeep',*balance.FILES[mode]):
            key=tag+'_'+mode+'.csv'
            take('ledger/events/'+key,'handoff/'+key)
        take('ledger/'+folder+'/balance.csv','handoff/'+mode+'_integrals.csv')
        take('ledger/'+folder+'/manifest.json','handoff/'+mode+'_integrals.json')
        balance.measure(dest/'handoff',mode)
    for folder in ('soft_nominal','soft_grid'):
        take('ledger/'+folder+'/soft.csv','handoff/'+folder+'.csv')
        for sample in ('reference','without'):
            take(f'ledger/{folder}/{sample}/manifest.json',f'handoff/{folder}_{sample}.json')
    take('ledger/identity.json','handoff/observer.json')
    for tag in ('anchor','match','livedeep','shape2','refdeep'):
        take('crossings/1/dy_'+tag+'.csv','crossing/'+tag+'.csv')
        take('crossings/1/dy_'+tag+'.json','crossing/'+tag+'.json')
        take('primordial/dy_'+tag+'.paired.csv','primordial/'+tag+'.csv')
    for tag in ('livedeep','shape2','refdeep'):
        for ext in ('csv','json'):
            take(f'crossings/2/dy_{tag}.{ext}',f'crossing/{tag}_2.{ext}')
    for q in (1,2):
        for tag in ('mgexact','mgshaped','refdeep'):
            for ext in ('csv','json'):
                take(f'crossings_grid/{q}/dy_{tag}.{ext}',f'crossing/{tag}_mggrid_{q}.{ext}')
    for k in PROBES:
        take('transfer_'+k+'/transfer.csv','transfer/'+k+'.csv')
        take('transfer_'+k+'/manifest.json','transfer/'+k+'.json')
    for prefix in ('weak','linear'):
        for f in (src/prefix).glob('*.csv'):
            take(str(f.relative_to(src)))
    take('weak_v8_full/power.csv','weak/profile.csv')
    for level in (2,3,5,7,9):
        take(f'weak_v8_full/L{level}/manifest.json',f'weak/profile_L{level}.json')
    take('proof8_2/verified.json','checks/compatibility.json')
    for key in ('shape2','lower'):
        take('limit/'+key+'.csv','boundary/'+key+'.csv')
    groups=handoff_steps.extract(src/'core')
    list(handoff_steps.analyze(groups,samples))
    save(dest/'boundary/classes.csv',groups)
    for key in ('main','extra'):
        take('budget_'+key+'.csv','boundary/budget_'+key+'.csv')
    for tag in ('dy_flowtest','dy_flowfull'):
        for ext in ('csv','json'):
            take('response_gen/results/'+tag+'.'+ext,'transfer/'+tag+'.'+ext)
    # Independent first-step studies. Retain the pre-specified light,
    # central and forward rows and the two terms entering the PDF control.
    aux=dest/'diagnostic'
    aux.mkdir(exist_ok=True)
    regions={'light','central','forward'}
    save(aux/'born.csv', [r for r in read(src/'rate/survival.csv')
                          if r['subset'] in regions and r['law1']=='transport13'
                          and r['law2'] in ('py','direct13')])
    save(aux/'pdf.csv', [r for r in read(src/'rate/influence.csv')
                         if r['model1']=='transport13' and r['model2']=='direct13'
                         and r['subset'] in regions and r['slice'] in ('all','low-x','high-x')
                         and r['variable']=='t'])
    save(aux/'endpoint.csv', [r for r in read(src/'rate/shape/paired.csv')
                              if r['group']=='light' and r['est']=='linear'])
    for tag in ('live','qhalf'):
        take(f'floor/fixed/{tag}_handoff.csv',f'diagnostic/{tag}_handoff.csv')
        take(f'floor/fixed/{tag}_jumps.csv',f'diagnostic/{tag}_jumps.csv')
        # The light single-recoil component is measured with repeated
        # showers per event. Keep the alternatives for estimating the
        # conditional response separate from independent event samples.
        fields = ('tag','mode','c','group','form','unit','nominal','nominal_se','D2','D2_se')
        mode = 'exact' if tag=='live' else 'paired'
        save(aux/(tag+'_single.csv'), [
            {k: row[k] for k in fields}
            for row in read(src/'floor/fixed/rep'/(tag+'_edge.csv'))
            if row['mode']==mode and row['unit']=='ratio' and
            row['form'] in ('log','near','fine','narrow','limit10')])
    take('reference/shape_grid_precise_weighted.csv','diagnostic/signed.csv')
    take('holdout.md')
    take('headroom/bin/build.json','headroom/build.json')
    for factor,labels in HEADROOM.items():
        for label in labels:
            for ext in ('paired.csv','json'):
                take(f'headroom/{label}_x{factor}.{ext}')
    hashes = {str(p.relative_to(dest)):hashlib.sha256(p.read_bytes()).hexdigest()
              for p in sorted(dest.rglob('*')) if p.is_file() and p.name!='sha256.json'}
    (dest/'sha256.json').write_text(json.dumps(hashes,indent=2)+'\n')


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('work',type=Path)
    ap.add_argument('out',type=Path)
    args=ap.parse_args()
    compact(args.work,args.out)

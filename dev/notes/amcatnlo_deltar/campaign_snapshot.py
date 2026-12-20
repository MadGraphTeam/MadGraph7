"""Derive the current implementation note's small public tables from a release."""
from pathlib import Path
from hashlib import sha256
from datetime import datetime, timezone
import argparse
import csv
import json
import math
import re

HERE = Path(__file__).resolve().parent
TARGET = HERE / 'data/buffered_benchmark.json'
JETS = ('wpj','zj','hj','ttj','wwj','zzj','wpjj','zjj','hjj')
OTHER = {'wp','z','h','tt','ww','zz','bb','wwz','zzz','bbz','ttz','wwbb'}
TAGS = ('mc','d','df','r','rf','rb','rho')
NAMES = ('MC@NLO','Δ','Δ folded','Δr','Δr folded','Δr best','Δρ')


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def encode(record):
    return (json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(',',':'))+'\n').encode()


def release(folder):
    meta=json.loads((folder/'report.json').read_bytes())
    rev=meta.pop('revision')
    fingerprint=sha256(encode(meta))
    for path in sorted(folder.rglob('*')):
        if not path.is_file() or path==folder/'report.json' or (path.suffix=='.gz' and not path.name.endswith('.tar.gz')):
            continue
        fingerprint.update(path.relative_to(folder).as_posix().encode()+sha256(path.read_bytes()).digest())
    check(meta['replacement'] and fingerprint.hexdigest()[:18]==rev, 'Incomplete or changed replacement stage')
    check(meta['pdf_hash']==sha256((folder/'deltar_benchmark.pdf').read_bytes()).hexdigest(), 'PDF digest')
    check([m['tag'] for m in meta['methods']]==list(TAGS),'Method order')
    return rev,meta


def table(path):
    with path.open(encoding='utf-8',newline='') as source:
        return list(csv.DictReader(source))


def pretty(v, n=0):
    return f'{float(v):,.{n}f}'.replace('-','−')


def measurement(r, v='pb', e='se_pb'):
    n=max(0,1-math.floor(math.log10(float(r[e])))) if float(r[e])>0 else 2
    return pretty(r[v],n)+' ± '+pretty(r[e],n)


POLICY='fo-guarded-1'
PINS=dict(fix_commit='0dab4e71217ca5755647e371ba9f7dd90c29d5d4',
          corrected_mint_sha256='95f902c57262c8d214a989a45f01f0c63fe97217150bf77574002d044d39653a',
          driver_fix_commit='816ddab0b87dd7510047e502d681c4a9c0e86b60',
          guarded_driver_sha256='5987cec756fcdbcae563c069594bad8d89a3bcc6c5d7c3eb141efbacab130bf9')


def guarded_manifest(root):
    raw=(root/'manifest.json').read_bytes()
    m=json.loads(raw)
    check(m['schema']==1 and m.get('policy')==POLICY,'Requires fo-guarded-1 (both source fixes)')
    pin=sha256(raw).hexdigest()
    check((root.parent/'fo-snapshot.sha256').read_text().strip()==pin,'FO snapshot digest')
    files={}
    for path in root.rglob('*'):
        check(not path.is_symlink(),'Linked FO input')
        if path.is_file() and path!=root/'manifest.json':
            files[path.relative_to(root).as_posix()]=sha256(path.read_bytes()).hexdigest()
    check(files==m['files'] and m['allow']==sorted(m['processes'])==sorted(x.name for x in (root/'combined').iterdir()),
          'FO inventory mismatch')
    return m,pin


def guarded_rate(root,files,key,entry,f):
    def read(name):return json.loads((root/name).read_bytes())
    def match(record,expected):
        check(all(record.get(k)==v for k,v in expected.items()),key+' certificate mismatch')
    folder='combined/'+key+'/'
    proof=read(folder+'combine.json')
    target=files[folder+'aggregate.json']
    aggregate=read(folder+'aggregate.json')
    check(target==entry['aggregate']==f['aggregate_sha256'] and
          entry['combination']==files[folder+'combine.json'],'Stale FO rate '+key)
    cert='certificates/'+key+'.json'
    side='kinematic/'+key+'.json'
    check(files[side]==entry['kinematic'] and read(side)['aggregate_sha']==target,key+' support labels')
    c=read(cert)
    expected=dict(status='PASS',process=key,aggregate_sha256=target,combine_sha256=entry['combination'],
                  **{k:v for k,v in PINS.items() if k!='fix_commit'})
    match(c,dict(expected,schema=POLICY,fix_commit=PINS['fix_commit']))
    evidence={}
    for name,schema in [('analysis','fo-observer-monitor-1'),('scales','fo-scale-verification-1')]:
        path='certificates/'+name+'/'+key+'.json'
        check(files[path]==c['independent'][name],key+' independent '+name)
        evidence[name]=read(path)
        match(evidence[name],dict(expected,schema=schema))
    correction=dict(schema=POLICY,certificate_sha256=files[cert],kinematic_sha256=files[side],
                    independent=c['independent'],**PINS)
    check(entry['correction']==f['correction']==correction,key+' published correction')
    arms=['y','d'] if key in ('wpj','wpjj','ttj','wwj') else ['a','b']
    match(evidence['analysis'],dict(issues=[],kinematic_sha256=files[side]))
    match(evidence['scales'],dict(fix_commit=PINS['fix_commit'],inputs=entry['replicas']))
    check(entry['arms']==arms and entry['promoted']==(arms==['y','d']) and
          len(set(entry['seeds']))==2 and len(entry['seeds'])==2 and
          sorted(x['arm'] for x in c['arms'])==sorted(arms)==sorted(x['tag'] for x in entry['sampling']),
          key+' replica pair')
    if entry['promoted']:
        match(read(folder+'promotion.json'),dict(central=target,primary=arms,coefficients=[.5,.5]))
    pair=[]
    for arm,seed in zip(arms,entry['seeds']):
        prefix=arm+'/'+key+'/'
        member=next(x for x in c['arms'] if x['arm']==arm)
        for n in ('aggregate','parent','source','compiled','plan','step0','step1','fo-observer'):
            check(member[n.replace('-','_')+'_sha256']==files[prefix+n+'.json'],key+' '+n)
        check(proof[arm]==entry['replicas'][arm]==member['aggregate_sha256'],key+' replica digest')
        match(read(prefix+'parent.json'),dict(arm=key+'_'+arm,**PINS))
        match(read(prefix+'source.json'),{k:v for k,v in PINS.items() if k.endswith('commit')})
        card=read(prefix+'compiled.json')
        match(card,dict(key=key,fixed_order=True,matching=False,shower=False))
        match(card['plan'],dict(seed=seed,ptj=entry['ptj']))
        match(card['inputs'],{'SubProcesses/driver_mintFO.f':PINS['guarded_driver_sha256'],
                              'SubProcesses/mint_module.f90':PINS['corrected_mint_sha256']})
        match(next(x for x in entry['sampling'] if x['tag']==arm),
              dict(process=key,aggregate_sha=target,compiled_sha=member['compiled_sha256'],
                   mint_source_sha=PINS['corrected_mint_sha256'],affected='False',warning=''))
        match(evidence['analysis']['arms'][arm],dict(aggregate_sha256=member['aggregate_sha256'],
              compiled_sha256=member['compiled_sha256'],parent_sha256=member['parent_sha256'],
              observer_sha256=member['fo_observer_sha256']))
        pair.append(read(prefix+'aggregate.json'))
    check(aggregate['process']==key and len(aggregate['weights'])==10 and aggregate['seven']==[0,2,3,4,5,7,9],
          key+' scale weights')
    def close(a,b):return math.isclose(a,b,rel_tol=1.e-9,abs_tol=1.e-11)
    for field in ('total','fiducial'):
        row=aggregate[field]
        a,b=[item[field] for item in pair]
        check(close(row['value'][0],(a['value'][0]+b['value'][0])/2) and
              close(row['cov'][0][0],(a['cov'][0][0]+b['cov'][0][0])/4) and
              close(row['err'][0],math.sqrt(row['cov'][0][0])) and
              close(row['value'][0],f[field+'_pb']) and close(row['err'][0],f[field+'_se_pb']),
              key+' weighted '+field)
        v=[x[0] for x in row['variations']]
        check(len(v)==10 and all(math.isfinite(x) and close(x,(a['variations'][i][0]+b['variations'][i][0])/2)
                            for i,x in enumerate(v)),key+' scale pooling')
    scale=[v[i] for i in aggregate['seven']]
    check(close(min(scale),f['scale_low_pb']) and close(max(scale),f['scale_high_pb']),key+' scale range')
    check(key not in JETS or entry['ptj']==f['inner']==5,key+' jet cut')
    digits=min(7,max(2,1-math.floor(math.log10(f['fiducial_se_pb'])))) if f['fiducial_se_pb']>0 else 3
    return ['+'.join(arms),pretty(f['fiducial_pb'],digits)+' ± '+pretty(f['fiducial_se_pb'],digits),
            pretty(min(scale),digits)+' to '+pretty(max(scale),digits)]


def concentration(root,folder,files,key):
    name=key+'-fo-concentration.csv'
    path=folder/'tables'/name
    check(files['diagnostics/'+name]==sha256(path.read_bytes()).hexdigest(),key+' concentration digest')
    bins={}
    outcomes=('single_draw_dominates','few_effective_points','unresolved_signed_rate','unvisited',
              'zero_recorded_contribution','no_flag','not_applicable')
    counts={x:0 for x in outcomes}
    for r in table(path):
        if not r['bin']:continue
        tag=(r['id'],int(r['bin']))
        label=r['diagnostic']
        check(r['process']==key and tag not in bins and tag[1]>0 and label in counts,key+' bin identity')
        bins[tag]=label
        counts[label]+=1
        check((label=='single_draw_dominates')==(r['dominant']=='True'),key+' dominance flag')
        if label=='single_draw_dominates':
            check(float(r['largest_square_share_lower_pct'])>=50,key+' concentration bound')
    check(bins,key+' missing FO bins')
    return [str(len(bins)-counts['not_applicable']),str(counts['single_draw_dominates']),
            str(counts['few_effective_points']),str(counts['unresolved_signed_rate']),
            str(counts['unvisited']+counts['zero_recorded_contribution'])]


def guarded_fo(root,folder,meta,receipt):
    m,pin=guarded_manifest(root)
    active=m['processes']
    flags=[]
    check(meta['fo_ready']==len(active) and
          receipt['sources']['fo']=={k:x['aggregate'] for k,x in active.items()},'FO cache')
    rows=[]
    for k,p in meta['processes'].items():
        if k in active:
            check(bool(p['fo']) and all(p['fo'].get(n)==v for n,v in p['fo_metadata'].items()),k+' FO metadata')
            cols=guarded_rate(root,m['files'],k,active[k],p['fo'])
            rows.append([p['label'],*cols])
            flags.append([p['label'],*concentration(root,folder,m['files'],k)])
        else:
            check(p['fo'] is None and 'fo' not in p['drawn'] and 'withheld' in p['pending'].get('fo','').lower()
                  and not (p.get('fo_metadata') or {}).get('aggregate_sha256'),k+' withheld FO entry')
            check(not list((folder/'tables').glob(k+'-fo-*.csv')) and not (folder/'hwu'/(k+'-fo.HwU')).exists(),
                  k+' unapproved download')
        for suffix in ('display','thresholds'):
            path=folder/'tables'/(k+'-'+suffix+'.csv')
            if path.exists() and (k in JETS or suffix=='display'):
                check(any(r.get('method')=='fo' for r in table(path))==(k in active),k+' FO table')
    check(len(rows)==len(active),'Unknown FO process')
    return pin,rows,flags,{k:dict(aggregate=v['aggregate'],correction=v['correction']) for k,v in active.items()}


def migration_ledger(folder,wp):
    rows=[x for x in table(folder/'tables/wpj-migration.csv') if x['method']=='mc']
    count=wp['rows']['mc']['all_events']
    check(rows and all(r['process']=='wpj' and float(r['internal_GeV'])==5 and not r['outer_GeV']
         and r['jet_rank']=='1' and int(r['events'])==int(r['replayed'])==count for r in rows),'Incomplete MC replay')
    data={(r['measure'],r['contribution']):r for r in rows}
    check(len(data)==len(rows),'Repeated allocation')
    def val(m,k):return float(data[m,k]['pb'])
    def fmt(m,k):
        r=data[m,k]
        y,s=float(r['pb']),float(r['se'])
        check(math.isfinite(y) and math.isfinite(s) and s>=0 and
              math.isclose(s,math.hypot(*(float(r[c]) for c in ('se_event','se_split','se_J'))),abs_tol=1.e-8),
              'Allocation uncertainty')
        return pretty(y,2)+' ± '+pretty(s,2)
    display=table(folder/'tables/wpj-display.csv')
    b,=[r for r in display if r['id']==wp['generation']['primary_id'] and r['method']=='mc' and float(r['low'])==20]
    cols=[]
    for name,expected in [('inclusive_20',wp['rows']['mc']['fiducial_pb']),('bin_20',float(b['pb']))]:
        m=name+'_ledger'
        components=[t+'_B'+str(i)+'R'+str(j) for t in ('S','H') for i in (0,1) for j in (0,1)]
        cross=[k for k in components if k.endswith(('B0R1','B1R0'))]
        check(math.isclose(val(name,'total'),expected) and
              math.isclose(val(m,'anchor')+math.fsum(val(m,k) for k in components),expected)
              and math.isclose(val(m,'straddling'),math.fsum(val(m,k) for k in cross),abs_tol=1.e-8),
              'Signed allocation closure')
        check(math.isclose(val(name,'pre_below'),val(name,'pre_below_S')+val(name,'pre_below_H')),
              'Signed pre-mass classes')
        cols.append([fmt(m,k) for k in ['anchor','S_B1R1','H_B1R1',*cross,'straddling']]+
                    [fmt(name,k) for k in ('total','pre_below','pre_below_S','pre_below_H')])
    names=['Anchor','S, both pass','H, both pass','S, real only','S, Born only','H, real only','H, Born only',
           'All crossings','Showered total','Below 20 before masses','Of which S','Of which H']
    return list(zip(names,*cols))


def matched_windows(folder,wp):
    methods=('mc','df','rb','rho')
    check(set(methods)<=set(wp['rows']),'Missing W+j matched example')
    bulk=table(folder/'tables/wpj-display.csv')
    near={(r['method'],int(float(r['low']))):r for r in bulk if r['id']==wp['generation']['primary_id']
          and r['method'] in methods and 20<=float(r['low'])<45}
    sums={(r['method'],int(float(r['threshold']))):r for r in table(folder/'tables/wpj-thresholds.csv')}
    result=[]
    for low in range(20,45,5):
        bins=[near[m,low] for m in methods]
        for b in bins:
            check(float(b['high'])==low+5 and math.isclose(float(b['central'])*5,float(b['pb'])),'Bin width')
        result.append([f'{low}–{low+5}',*[measurement(b) for b in bins]])
    for t in (20,25,30,45):
        entries=[]
        for m in methods:
            b=sums[m,t]
            expected=float(sums[m,45]['fiducial_pb'])+sum(float(near[m,i]['pb']) for i in range(t,45,5))
            check(math.isclose(expected,float(b['fiducial_pb']),rel_tol=1e-9),'Threshold closure')
            if t==20:
                check(math.isclose(expected,wp['rows'][m]['fiducial_pb'],rel_tol=1e-9),'Fiducial sum')
            entries.append(measurement(b,'fiducial_pb','fiducial_se_pb'))
        result.append([f'≥ {t}',*entries])
    return result


def merged_results(folder,meta):
    """Use the native weak labels and the complete post-veto phase space."""
    process=meta['merged_process']
    archive=json.loads((folder/'fxfx.json').read_bytes())
    views={}
    receipts={}
    ordinary=process.get('vanilla') or {}
    joint=process.get('rho') or {}
    if ordinary.get('corrected') is True:
        check(not process.get('vanilla_pending'),'Inconsistent ordinary sample status')
        check(re.fullmatch('[0-9a-f]{64}',ordinary['manifest']) and
              ordinary['manifest']!='f6984430e25c7f7e5cc9fa351e7bad992d8b1b04f080ef9089e52da600dce06f',
              'Missing corrected generation receipt')
        views['mc']=ordinary
        receipts['mc']=ordinary['manifest']
        check(re.fullmatch('[0-9a-f]{64}',ordinary['phase_space_sha256']),'Missing phase-space proof')
        receipts['phase_space']=ordinary['phase_space_sha256']
    else:
        check(process.get('vanilla_pending') and 'vanilla' not in meta['fxfx_pdf'] and not ordinary,
              'Use an interim or corrected merged release')
    views.update(df=archive,rb=archive)
    if joint.get('state')=='complete':
        check(joint['shared_zero'] and joint['settings']['inner']==5 and joint['settings']['outer']==10,
              'Review joint generation')
        views['rho']=joint
        receipts['rho']=joint['manifest']
    check(not receipts or set(meta['fxfx_pdf']['primary']['methods'])==set(views),'Stale merged PDF')
    rows=[]
    for q in ('20','30','45'):
        for method,view in views.items():
            r=view['totals'][q][method]
            slices=r['slices']
            check(len(slices)==3 and all(s['lost']==0 for s in slices),'Merged veto outcomes')
            if method=='mc':
                check(all(s['sha256'] not in {'41425c49a8aed27c8bc3f70fc4b39dded44a055e1a41feaefd14c17a5c8318b9',
                        '54c3b409f4af0a5f322c1a6998da2211909ac6e5da4c3839329cdd947f69be88'} for s in slices[1:]),
                      'Retired hard sample')
            if method=='rho':
                check(all(math.isclose(x,y,rel_tol=1e-8,abs_tol=1e-8) for x,y in
                          zip(r['components'][0],archive['totals'][q]['rb']['components'][0],strict=True)),
                      'Shared zero-jet mismatch')
            weight=[s['pre_abs'][0]/s['events'] for s in slices]
            total=math.fsum(w*(s['accepted']-2*s['negative']) for w,s in zip(weight,slices))
            absolute=math.fsum(w*s['accepted'] for w,s in zip(weight,slices))
            effective=total**2/math.fsum(w*w*s['accepted'] for w,s in zip(weight,slices))
            check(math.isclose(total,r['post'][0]) and math.isclose(effective,r['effective']) and
                  math.isclose(50*(1-total/absolute),r['post_neg_pct'][0],abs_tol=1e-9),'Merged signed normalization')
            if method in ('df','rb'):
                check(math.isclose(total,process['rows'][q][method]['signed'][0]),'Merged page mismatch')
            def pm(triple,unit,dec):
                v,a,b=triple
                return pretty(v/unit,dec)+' ± '+pretty(math.hypot(a,b)/unit,dec)
            rows.append([NAMES[TAGS.index(method)],q,pm(r['post'],1000,3),pm(r['post_neg_pct'],1,3),pretty(effective)])
    return dict(rows=rows,receipts=receipts,ordinary='mc' in views,joint='rho' in views)


def synopsis(g):
    # Keep the historic comparison separate from the current precision tests.
    text=g['diagnosis']
    prefix=re.split(r' (?=\d+ of \d+ planned full-event comparisons)',text,maxsplit=1)[0]
    check(len(prefix)<300,'Inspect revised generation diagnosis')
    return prefix


def coverage(g):
    if 'planned' not in g:return ''
    n,total=g['available'],g['planned']
    check(0<=n<=total and n+len(g['pending_comparisons'])==total,'Incomplete plan')
    return f'{n} of {total} planned full-event comparisons are available. Missing comparisons remain untested.'


def snapshot(folder,fo_checks,cache):
    rev,meta=release(folder)
    receipt=json.loads((cache/(rev+'.json')).read_bytes())
    check(receipt['release']==rev,'Wrong release receipt')
    pin,fo_rows,flags,fo_proofs=guarded_fo(fo_checks,folder,meta,receipt)
    processes=meta['processes']
    check(set(processes)==OTHER|set(JETS),'Process set')
    for k in OTHER:
        p=processes[k]
        check(not p['fiducial'] and p['aliases']=={'rho':'rb'} and set(p['rows'])==set(TAGS),'Missing shared sample')
        for key in ('fiducial_pb','fiducial_se_pb','all_events','all_neg','selected','selected_neg'):
            check(p['rows']['rb'][key]==p['rows']['rho'][key],'Shared sample mismatch')
    jet_count=0
    ready=[]
    details=[]
    for k in JETS:
        p=processes[k]
        check(p['fiducial']==dict(rank=k.count('j'),threshold=20,algorithm='kt',radius=.7),'Fiducial mismatch')
        rows=p['rows']
        check(set(rows)==set(receipt['inputs'][k]),'Missing production record')
        for m in rows:
            origin=receipt['inputs'][k][m]
            check(origin['arm']==('c5h10' if m=='rho' else 'g5') and origin['proof'] and origin['jobs'],
                  'Unrecognized campaign arm')

        jet_count+=len(rows)
        check(set(rows)<=set(TAGS) and not p['aliases'],'Wrong prediction for '+k)
        ready.append([p['label']]+['yes' if value else '—' for value in [rows.get(m) for m in TAGS]])
        if not rows:
            continue
        items=[]
        for name,m in zip(NAMES,TAGS):
            if m not in rows:
                continue
            r=rows[m]
            check(r['inner']==5 and ((r['outer']==10) if m=='rho' else not r['outer']),'Review changed production cuts')
            sel=r['selected']
            neg=r['selected_neg']
            check(0<=neg<=sel<=r['all_events'] and math.isclose(r['fiducial_pb'],
                r['J_pb']*(sel-2*neg)/r['all_events'],rel_tol=1e-10,abs_tol=1.e-10),'Selection normalization')
            items.append([name,'5 → 10' if m=='rho' else '5',measurement(r,'fiducial_pb','fiducial_se_pb'),
                          pretty(r['all_rate_pct'],3),pretty(r['selected_neg_pct'],3) if sel else '—',
                          pretty(r['cpu_per_effective_s'],3) if r.get('cpu_per_effective_s') is not None else '—'])
        controls_jet=p['generation'].get('rates',[])
        check(all(r['kind'] in ('internal','outer','conventional','filter','closure','regulator','radius') for r in controls_jet),
              'Non-current comparison')
        check(all(r['status'] in ('stable','sensitive','inconclusive') for r in controls_jet),k+' status')
        evidence=[]
        for kind in ('conventional','radius','internal','outer','filter','regulator','closure'):
            tests=[r for r in controls_jet if r['kind']==kind and r['window'] in ('>=20','[20,25)')]
            if not tests:continue
            evidence.append([kind,str(len(tests))]+[str(sum(r['status']==s for r in tests))
                            for s in ('sensitive','stable','inconclusive')])
        details.append(dict(key=k,label=p['label'],rates=items,diagnosis=synopsis(p['generation']),coverage=coverage(p['generation']),tests=evidence))
    check(meta['unique']==72+jet_count,'Coverage mismatch')
    wp=processes['wpj']
    mc=wp['rows']['mc']
    bins=matched_windows(folder,wp)
    moves=[r for r in table(folder/'studies/generation/wpj-migration.csv') if r['sample']=='g5:mc'
           and r['cls']=='all' and r['study']=='threshold' and float(r['threshold'])==20]
    check(len(moves)==4 and sum(int(r['count']) for r in moves)==mc['all_events'],'Migration closure')
    check(math.isclose(sum(float(r['pb']) for r in moves if r['direction'] in ('in','pass')),mc['fiducial_pb']),'Migration rate')
    labels={'in':'Fail → pass','out':'Pass → fail','pass':'Pass → pass','fail':'Fail → fail'}
    migration=[[labels[r['direction']],pretty(r['count']),pretty(r['negative']),measurement(r)] for r in moves]
    filters=[]
    internal=[]
    for key in ('wpj','zj'):
        p=processes[key]
        for r in p['generation']['rates']:
            if r['kind'] in ('internal','filter') and r['window'] in ('>=20','[20,25)'):
                check(r['ref']==('g5' if r['kind']=='filter' else 'c3h10') and r['method']=='rho','Review filter definition')
                (filters if r['kind']=='filter' else internal).append([p['label'],r['window'].replace('>=','≥'),pretty(r['relative_pct'],2),
                                '['+pretty(r['lo_pct'],2)+', '+pretty(r['hi_pct'],2)+']',r['status']])
    check(len(filters)==len(internal)==4,'Review W+j and Zj controls')
    return dict(ledger=migration_ledger(folder,wp),internal=internal,filters=filters,revision=rev,merged=merged_results(folder,meta),
                fo_state=POLICY,fo_rows=fo_rows,concentration=flags,fo_proofs=fo_proofs,manifest=pin,updated=datetime.fromtimestamp(meta['updated'],timezone.utc).strftime('%d %b %Y, %H:%M UTC'),
                pdf_sha256=meta['pdf_hash'],fo_count=len(fo_rows),jets=jet_count,ready=ready,details=details,
                bins=bins,migration=migration,events=pretty(mc['all_events']),negative=pretty(mc['all_neg']),
                selected=pretty(mc['selected']),selected_neg=pretty(mc['selected_neg']),cpu=pretty(mc['cpu_s']),
                effective=pretty(mc['effective']),diagnosis=synopsis(wp['generation']))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',type=Path)
    cli.add_argument('--fo-snapshot',type=Path,required=True,help='Guarded FO archive with adjacent fo-snapshot.sha256')
    cli.add_argument('--cache',type=Path,help='Private release receipts, defaults to sibling cache')
    cli.add_argument('--check',action='store_true')
    cli.add_argument('--preflight',action='store_true',help='Validate without writing')
    a=cli.parse_args()
    data=snapshot(a.stage,a.fo_snapshot,a.cache or a.stage.parent.parent/"cache")
    blob=(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    check(not re.search(rb'/shared/|/home/|<event>|entry-token',blob),'Private material')
    if a.preflight:
        print('Preflight',data['revision'],data['jets'],'matched jet samples and',data['fo_count'],'guarded FO')
        return
    if a.check:
        check(TARGET.read_bytes()==blob,'Snapshot changed')
    else:
        TARGET.parent.mkdir(exist_ok=True)
        tmp=TARGET.with_suffix('.tmp')
        tmp.write_bytes(blob)
        tmp.replace(TARGET)
    print(data['revision'],data['jets'],'separate matched jet samples and',data['fo_count'],'FO predictions')

if __name__=='__main__':
    main()

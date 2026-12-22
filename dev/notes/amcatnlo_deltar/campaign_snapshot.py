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
    if key=='wpjj' and entry.get('enriched'):
        pin='d2cdc94f9f7505d695c04fd17eaf41411e7a966852cfa7aee14c33074f9467f6'
        reg='fdbd3ce0db5a03896a704c5c1205fc703761c98265b5433b266568a60f881967'
        match(c,dict(expected,schema='fo-enriched-1',registration_sha256=reg,fix_commit=PINS['fix_commit'],
                     balance_sha256=files[folder+'balance.json']))
        check(files[cert]==pin==entry['enriched'] and entry['correction']==f['correction'],key+' certificate')
        match(entry['correction'],dict(schema=c['schema'],certificate_sha256=pin,registration_sha256=reg,
               kinematic_sha256=files[side],independent=c['independent'],**PINS))
        tags=[u+v for u in 'no' for v in 'abcdefgh']
        check(entry['arms']==tags and sorted(entry['replicas'])==tags and len(set(entry['seeds']))==16 and
              sorted(x['arm']for x in c['arms'])==tags and sorted(x['tag']for x in entry['sampling'])==tags,
              key+' physical streams')
        for label,schema in [('analysis','fo-balanced-monitor-1'),('scales','fo-scale-enriched-1')]:
            zname='certificates/'+label+'/'+key+'.json'
            check(c['independent'][label]==files[zname],key+' '+label)
            cert2=read(zname)
            match(cert2,dict(expected,schema=schema,registration_sha256=reg,balance_sha256=c['balance_sha256'],
                             block_hashes=c['block_hashes']))
            if label=='scales':match(cert2,dict(inputs=entry['replicas'],fix_commit=PINS['fix_commit']))
            else:match(cert2,dict(issues=[],kinematic_sha256=files[side]))
        for member in c['arms']:
            tag=member['arm']
            check(member['aggregate_sha256']==entry['replicas'][tag],key+' stream receipt')
            for x in ('aggregate','parent','source','compiled','plan','step0','step1','fo-observer','selection'):
                check(member[x.replace('-','_')+'_sha256']==files[tag+'/wpjj/'+x+'.json'],key+' '+x)
        arms=['n','o'];pair=[]
        for block in arms:
            loc=block+'/wpjj/'
            h=c['block_hashes'][block]
            for x in ('aggregate','combine','balance'):
                check(h[x+'_sha256']==files[loc+x+'.json'],key+' '+block+' '+x)
            check(proof[block]==h['aggregate_sha256'],key+' block proof')
            pair.append(read(loc+'aggregate.json'))
    else:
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
        extra_yd = {
            'zjj': 'e278a51eee5da4286d9b3f9ae01f57e3ab35f5105ea0f4fc9c19b806dabf649f',
            'hjj': '5a952b758afd04931a3c6a8630d10dbcfbb1e5bfd61a14db3a154df8c68a61bb',
            'wwbb': '224e0a820568ae19bf84f7a419835817efbc6f4d6ce8611df64592eb3f239381',
            'hj': '21822e4f7f72f0ae161204ebde78c5373785efcc6e38648fb4784c0dd3139dd1',
        }
        if key in extra_yd:
            check(files[cert] == extra_yd[key], key+' precision certificate')
        arms=['y','d'] if key in ('wpj','wpjj','ttj','wwj') or key in extra_yd else ['a','b']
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


def interval(r,prefix,digits=2):
    lo,hi=(r[prefix+x+'_pct'] for x in ('lo','hi'))
    return '['+pretty(lo,digits)+', '+pretty(hi,digits)+']' if lo and hi else '—'


def consistent(a,b):
    return math.isclose(float(a),float(b),rel_tol=1e-8,abs_tol=1.e-8)


def independent_pair(r,left,right,delta,se,shift):
    x,y=float(r[left]),float(r[right])
    check(consistent(x-y,r[delta]) and consistent(math.hypot(float(r[se[0]]),float(r[se[1]])),r[se[2]]),
          'Independent contrast or uncertainty')
    if r[shift]:
        check(consistent(100*(x-y)/y,r[shift]),'Wrong signed denominator')


def technical(root,folder,meta):
    doc=json.loads((root/'manifest.json').read_bytes())
    check(set(doc['controls'])==set(JETS),'Missing technical coverage')
    result=[]
    plan=[]
    for k in JETS:
        p=meta['processes'][k]
        controls=doc['controls'][k]['rows']
        check([x['id'] for x in controls]==(['g4','r04'] if k in ('wpjj','zjj') else ['g4']),k+' scan design')
        def released(suffix):
            name=k+'-fo-'+suffix+'.csv'
            path=folder/'tables'/name
            check(path.read_bytes()==(root/'controls'/name).read_bytes(),k+' released technical CSV')
            return table(path)
        rows=released('technical')
        check(len(rows)==len(controls),k+' technical row count')
        for item,display in zip(controls,rows):
            tag=item['id']
            status=item['status']
            check(status in ('pending','primary pending','released') and
                  (status=='primary pending')==(p['fo'] is None) and item['process']==k and
                  display['status']==status and display['id']==tag,k+' control state')
            radius=tag=='r04'
            comparison='R 0.4 vs 0.7' if radius else '4 vs 5 GeV'
            plan.append([p['label'],comparison,status])
            if status!='released':continue
            entry=doc['processes'][k]
            check(item['reference_sha256']==entry['aggregate'] and
                  item['reference_certificate_sha256']==entry['correction']['certificate_sha256'] and
                  item['algorithm']=='inclusive kT' and item['eta_cut']=='none' and
                  item['direction']=='control minus primary' and item['threshold_GeV']==20 and
                  item['rank']==k.count('j') and item['R_analysis']==item['R_reference']==.7 and
                  item['R_control']==(.4 if radius else .7) and item['ptj_reference_GeV']==5 and
                  item['ptj_control_GeV']==(5 if radius else 4),k+' technical design')
            check(set(map(int,item['nominal_seeds'].split()))==set(entry['seeds']) and
                  set(item['nominal_seeds'].split()).isdisjoint(item['independent_seeds'].split()),
                  k+' technical seeds')
            base=root/'technical'/k/tag
            for name,field,schema in [('receipt','driver','fo-guarded-control-1'),
                                      ('analysis','analysis','fo-control-monitor-1'),
                                      ('scales','scales','fo-scale-control-1')]:
                if k=='wpjj' and entry.get('enriched'):
                    schema={'receipt':'fo-enriched-control-1','analysis':'fo-balanced-control-monitor-1',
                            'scales':'fo-scale-control-enriched-1'}[name]
                blob=(base/(name+'.json')).read_bytes()
                doc1=json.loads(blob)
                check(sha256(blob).hexdigest()==item[field+'_sha256'] and doc1['process']==k and
                      doc1['schema']==schema and doc1['status']=='PASS',k+' technical proof')
                if name!='analysis':
                    check(all(doc1[t]==v for t,v in PINS.items()),k+' guarded control')
                check(doc1.get('reference_sha256',doc1.get('nominal_aggregate_sha256'))==entry['aggregate'] and
                      doc1.get('control_sha256',doc1.get('control_aggregate_sha256'))==item['control_sha256'],k+' technical binding')
            rates=released(tag+'-windows')
            spectra=released(tag+'-spectra')
            check(rates and spectra,k+' missing assessments')
            values=[]
            for target,label,tolerance in [('fiducial','≥20',2),(item['first_window'],'20–25',5)]:
                row,=[r for r in rates if r['target']==target]
                check(row['process']==k and row['family']==item['family'] and
                      float(row['goal_pct'])==tolerance and row['family_goal'] in ('within','outside','inconclusive'),
                      k+' technical target')
                if target=='fiducial':check(consistent(row['ref_pb'],p['fo']['fiducial_pb']),k+' rate reference')
                else:check(target=='kt'+str(k.count('j'))+'_20_25',k+' required jet')
                independent_pair(row,'value_pb','ref_pb','delta_pb',('error_pb','ref_error_pb','delta_error_pb'),'delta_pct')
                values.append([label,measurement(row,'delta_pb','delta_error_pb'),pretty(row['delta_pct'],2) if row['delta_pct'] else '—',
                               interval(row,'family_'),pretty(row['family_mde80_pct'],2) if row['family_mde80_pct'] else '—',row['family_goal']])
            result.append(dict(label=p['label'],comparison=comparison,rows=values,tag=tag,rank=item['rank'],
                               primary=item['nominal_arms'].replace(' ','+'),control=item['independent_arms'].replace(' ','+'),
                               planned=item['planned_windows'],flagged=item['flagged_windows'],
                               source=item['driver_sha256']))
    return result,plan


def precision(root,folder,meta):
    out=[]
    base=root.parent/'control-view'
    for k in ('wpj','zj'):
        def source(suffix):
            name=k+'-control-'+suffix+'.csv'
            f=folder/'tables'/name
            original=base/name
            check(f.exists()==original.exists(),k+' control coverage')
            if not f.exists():return []
            check(f.read_bytes()==original.read_bytes(),k+' precision CSV')
            return table(f)
        coverage={(r['method'],r['arm']):r for r in source('coverage') if r['status']=='verified'}
        groups={}
        for r in source('independent-rates'):
            check(r['kind'] in ('precision','repeat','closure'),k+' precision kind')
            if r['kind']=='closure' or r['window'] not in ('>=20','[20,25)'):continue
            check(r['process']==k and r['analysis']=='kt',k+' precision selection')
            pair=(r['method'],r['kind'],r['left'],r['reference'])
            groups.setdefault(pair,[]).append(r)
        for (m,kind,a,b),items in groups.items():
            primary=kind=='precision'
            check((a,b) in ([('p5','p3')] if primary else [('p5','g5'),('p3','g3')]),'Precision arms')
            values=[]
            for win,label,tol in [('>=20','≥20',1),('[20,25)','20–25',3)]:
                r,=[q for q in items if q['window']==win]
                for prefix,arm in [('left',a),('reference',b)]:
                    cov=coverage[m,arm]
                    number=int(r[prefix+'_N'])
                    check(int(cov['generated'])==number and (not arm.startswith('p') or number==500000) and
                          float(cov['generator_GeV'])==float(arm[1:]) and float(cov['radius'])==.7 and
                          float(cov['partition'])==0 and consistent(cov['J_pb'],r[prefix+'_J_pb']),k+' arm inputs')
                    net=int(r[prefix+'_selected'])-2*int(r[prefix+'_negative'])
                    check(net==int(r[prefix+'_net']) and consistent(float(cov['J_pb'])*net/number,r[prefix+'_pb']),
                          k+' written denominator')
                    if win=='>=20':check(consistent(cov['fiducial_pb'],r[prefix+'_pb']),k+' fiducial precision')
                check(consistent(r['right_pb'],r['reference_pb']) and float(r['target_pct'])==tol,k+' comparison')
                independent_pair(r,'left_pb','right_pb','delta_pb',('left_se','right_se','se_pb'),'relative_pct')
                status='sensitive' if r['holm'] and float(r['holm'])<.05 else (
                    'stable' if r['lo_pct'] and float(r['lo_pct'])>=-tol and float(r['hi_pct'])<=tol else 'inconclusive')
                check(status==r['status'],k+' precision decision')
                values.append([label,measurement(r,'delta_pb','se_pb'),pretty(r['relative_pct'],3) if r['relative_pct'] else '—',
                               interval(r,'',3),pretty(r['mde80_pct'],2) if r['mde80_pct'] else '—',status])
            out.append(dict(label=meta['processes'][k]['label'],method=NAMES[TAGS.index(m)],kind=kind,
                            comparison='5 vs 3 GeV' if primary else 'Repeat at '+a[1:]+' GeV',
                            left_N=pretty(r['left_N']),right_N=pretty(r['reference_N']),rows=values))
    return out


def guarded_fo(root,folder,meta,receipt):
    m,pin=guarded_manifest(root)
    active=m['processes']
    dominant=[]
    flags=[]
    check(meta['fo_ready']==len(active) and
          receipt['sources']['fo']=={k:x['aggregate'] for k,x in active.items()},'FO cache')
    rows=[]
    for k,p in meta['processes'].items():
        if k in active:
            expected=dict(p['fo_metadata'])
            if k=='wpjj' and active[k].get('enriched'):
                note,*tail=p['fo']['caveats']
                check(sha256(note.encode()).hexdigest()=='81a8f990a96d3f60fada92529e754f3b8ac022cb2cde1cc0c095702bb0150006'
                      and tail==expected['caveats'],'Wjj estimator description')
                expected['caveats']=[note,*tail]
            check(bool(p['fo']) and all(p['fo'].get(n)==v for n,v in expected.items()),k+' FO metadata')
            cols=guarded_rate(root,m['files'],k,active[k],p['fo'])
            rows.append([p['label'],*cols])
            flags.append([p['label'],*concentration(root,folder,m['files'],k)])
            fid,=[r for r in table(folder/'tables'/(k+'-fo-concentration.csv')) if r['id']=='fiducial']
            share=float(fid['largest_square_share_lower_pct'])
            check(math.isclose(float(fid['integral_pb']),p['fo']['fiducial_pb']) and
                  (share>=50)==(fid['dominant']=='True') and 0<=share<=100.00000001,
                  k+' fiducial concentration')
            if share>=50:
                check(math.isclose(share,p['fo_leverage']['fiducial']),k+' fiducial warning')
                dominant.append(dict(label=p['label'],share=f"{math.floor(share*100)/100:.2f}",
                                     lower=f"{math.floor(float(fid['largest_abs_lower_pb'])*100)/100:,.2f}"))
        else:
            check(p['fo'] is None and 'fo' not in p['drawn'] and 'withheld' in p['pending'].get('fo','').lower()
                  and not (p.get('fo_metadata') or {}).get('aggregate_sha256'),k+' withheld FO entry')
            check(not any(f.name!=k+'-fo-technical.csv' for f in (folder/'tables').glob(k+'-fo-*.csv')) and not (folder/'hwu'/(k+'-fo.HwU')).exists(),
                  k+' unapproved download')
        for suffix in ('display','thresholds'):
            path=folder/'tables'/(k+'-'+suffix+'.csv')
            if path.exists() and (k in JETS or suffix=='display'):
                check(any(r.get('method')=='fo' for r in table(path))==(k in active),k+' FO table')
    check(len(rows)==len(active),'Unknown FO process')
    return pin,rows,flags,dominant,{k:dict(aggregate=v['aggregate'],correction=v['correction']) for k,v in active.items()}


def pooled_migration(folder, wp, origin, old_rows):
    """The written-to-shower table uses all events. Only the earlier replay uses the first parent."""
    manifest = folder.parent.parent / 'manifests' / folder.name
    metadata = json.loads((manifest / 'logical-samples.json').read_bytes())['wpj']
    cert_path = Path(metadata['path'])
    cert_data = cert_path.read_bytes()
    check(sha256(cert_data).hexdigest() == metadata['sha256'], 'W+j method certificate')
    certificate = json.loads(cert_data)['contracts']['mc']
    aux = cert_path.parent.parent / 'cross-restored-wpj.json'
    pins = dict(line.split('  ', 1)[::-1] for line in (manifest / 'hs-receipts.sha256').read_text().splitlines())
    check(sha256(aux.read_bytes()).hexdigest() == pins[aux.name], 'Unbound crossing ledger')
    ledger = json.loads(aux.read_bytes())
    row = wp['rows']['mc']
    check(ledger['cert'] == metadata['sha256'] and ledger['key'] == 'wpj'
          and ledger['restored']['mc']['receipt'] == certificate['receipt'] == row['logical_receipt'], 'Wrong crossing ledger')
    parents = ledger['parents']['mc']
    check(set(parents) == {c['shard'] for c in origin['parents']}, 'Missing crossing ledger')
    dirs = ('in', 'out', 'pass', 'fail')
    for child, part in zip(origin['parents'], certificate['parents'], strict=True):
        block = parents[child['shard']]
        check(block['lhe'] == child['lhe_sha256'] == part['lhe_sha256']
              and set(block['cells']) == set(dirs)
              and all(0 <= neg <= count for count, neg in block['cells'].values())
              and sum(x[0] for x in block['cells'].values()) == part['events'] == child['events']
              and sum(x[1] for x in block['cells'].values()) == part['negative'], 'Child migration closure')
    check({r['direction']: [int(r['count']), int(r['negative'])] for r in old_rows}
          == parents['original']['cells'], 'Original four-cell closure')
    n = row['all_events']
    moves = []
    for d in dirs:
        k, neg = (sum(b['cells'][d][j] for b in parents.values()) for j in (0, 1))
        signed = k - 2 * neg
        value = row['J_pb'] * signed / n
        error = math.hypot(row['J_pb'] * math.sqrt((k - signed ** 2 / n) / (n * (n - 1))),
                           row['dJ_pb'] * signed / n)
        moves.append(dict(direction=d, count=k, negative=neg, pb=value, se_pb=error))
    gate = wp['crossing']['rows']['mc']
    cells = {m['direction']: m for m in moves}
    for d, field in (('in', 'entered_pb'), ('out', 'left_pb')):
        check(math.isclose(cells[d]['pb'], gate[field]), 'Wrong shower transfer')
    check(math.isclose(cells['pass']['pb'] + cells['out']['pb'], gate['written_pb'])
          and cells['pass']['count'] + cells['in']['count'] == row['selected']
          and cells['pass']['negative'] + cells['in']['negative'] == row['selected_neg'], 'Selected migration closure')
    return moves



def migration_ledger(folder,wp):
    rows=[x for x in table(folder/'tables/wpj-migration.csv') if x['method']=='mc']
    total=wp['rows']['mc']['all_events']
    subset=wp.get('migration_source',{}).get('mc')
    count=total
    if subset:
        count=subset['events']
        check(subset['first'] and subset['receipt']==wp['rows']['mc']['logical_receipt']
              and 0<count<total==subset['total'], 'Unbound replay')
        check(sha256((folder/'tables/wpj-migration.csv').read_bytes()).hexdigest() ==
              'f913eb672b7ca37da66af04f26c49419bc05aa4070df86971ffe5f467c16aa90', 'Review new W+j replay')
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
        if subset:
            # Independent MC entries in the certified original W+j display (revision d106659777397f8b0d).
            # The enlarged spectrum includes a second contribution absent from the pre-reshuffling replay.
            expected = {'inclusive_20': 27863.12984256, 'bin_20': 6316.70248672}[name]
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


def verify_logical_samples(folder, inputs, processes):
    """Bind each pooled sample to its original and the independently seeded extensions."""
    table = folder / 'tables/logical-sample-parents.csv'
    parents = {}
    if table.exists():
        with table.open(encoding='utf-8', newline='') as source:
            for record in csv.DictReader(source):
                key = record.pop('process'), record.pop('method')
                rows = parents.setdefault(key, [])
                check(int(record.pop('index')) == len(rows), 'Out-of-order contribution')
                rows.append((record.pop('logical_receipt_sha256'), record))

    for k in JETS + tuple(sorted(OTHER)):
        for method, origin in inputs[k].items():
            if not origin.get('logical_receipt'):
                continue
            key = k, method
            row = processes[k]['rows'][method]
            digest = origin['logical_receipt']
            check(origin['schema'] == ('hs87-logical-jet-sample-1' if k in JETS else 'hs87-logical-sample-1')
                  and re.fullmatch('[0-9a-f]{64}', digest) and origin['input'] == 'hs87:' + digest
                  and row['logical_receipt'] == digest, 'Unexpected logical sample')
            children = origin['parents']
            expected = [(digest, {f: str(v) for f, v in child.items()}) for child in children]
            check(len(children) >= 2 and parents.pop(key, []) == expected, 'Inconsistent contribution table')
            check(children[0]['role'] == children[0]['shard'] == 'original'
                  and all(part['role'] == 'extension' for part in children[1:]), 'Contribution role')
            check(all(type(part['events']) is int and part['events'] > 0 for part in children)
                  and sum(part['events'] for part in children) == row['all_events'], 'Double counted exposure')
            for f in ('shard', 'lhe_sha256', 'shower_output_sha256', 'hard_seed', 'shower_seed'):
                check(len({part[f] for part in children}) == len(children), 'Duplicate contribution')
            for label, field in (('seed', 'hard_seed'), ('shower_seed', 'shower_seed')):
                check(origin[label] == '+'.join(str(part[field]) for part in children)
                      and int(origin['parent_' + label]) == children[0][field], 'Seed mismatch')
            check(origin['parent_input'] == children[0]['lhe_sha256'], 'Parent LHE mismatch')
            if k in JETS:
                parent = origin['parent_identity']
                check(all(parent[field] == origin[field] for field in ('arm', 'inner', 'outer'))
                      and parent['input'] == origin['parent_input']
                      and parent['shower'] == children[0]['shower_output_sha256']
                      and parent['jobs'][-2:] == [str(children[0][s]) for s in ('hard_job', 'shower_job')]
                      and parent['proof'], 'Parent setup or proof mismatch')
    check(not parents, 'Unexpected contribution')


def snapshot(folder,fo_checks,cache):
    rev,meta=release(folder)
    receipt=json.loads((cache/(rev+'.json')).read_bytes())
    check(receipt['release']==rev,'Wrong release receipt')
    pin,fo_rows,flags,dominant,fo_proofs=guarded_fo(fo_checks,folder,meta,receipt)
    verify_logical_samples(folder, receipt['inputs'], meta['processes'])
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
            if origin.get('logical_receipt'):
                origin = origin['parent_identity']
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
    if wp.get('migration_source',{}).get('mc'):
        origin = receipt['inputs']['wpj']['mc']
        check(wp['migration_source']['mc']['lhe']==origin['parents'][0]['lhe_sha256'], 'W+j first contribution')
        moves=pooled_migration(folder,wp,origin,moves)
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
    tech,plan=technical(fo_checks,folder,meta)
    comparisons=precision(fo_checks,folder,meta)
    return dict(technical=tech,control_plan=plan,precision=comparisons,ledger=migration_ledger(folder,wp),replayed=pretty(wp.get('migration_source',{}).get('mc',{}).get('events',mc['all_events'])),internal=internal,filters=filters,revision=rev,merged=merged_results(folder,meta),
                fo_state=POLICY,fo_rows=fo_rows,concentration=flags,fo_dominant=dominant,fo_proofs=fo_proofs,manifest=pin,updated=datetime.fromtimestamp(meta['updated'],timezone.utc).strftime('%d %b %Y, %H:%M UTC'),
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

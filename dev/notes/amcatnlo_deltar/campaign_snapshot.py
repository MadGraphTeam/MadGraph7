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


def point(r):
    return (pretty(r['delta_pct'],2),'['+pretty(r['local_lo_pct'],2)+', '+pretty(r['local_hi_pct'],2)+']',
            pretty(r['local_mde80_pct'],2),pretty(r['p_holm'],4))


def pinned(root,folder,sources,processes):
    """Cross-check one release against its frozen integrations and comparison tables."""
    def read(path):
        return json.loads((root/path).read_bytes())
    def digest(path):
        return sha256((root/path).read_bytes()).hexdigest()
    pin=(root.parent/'fo-snapshot.sha256').read_text().strip()
    check(digest('manifest.json')==pin,'FO snapshot changed')
    m=read('manifest.json')
    check(m['schema']==1 and set(m['allow'])==set(m['processes'])==set(sources),'Wrong FO snapshot')
    files=m['files']
    for rel,expected in files.items():
        check((root/rel).resolve().is_relative_to(root.resolve()) and digest(rel)==expected,rel)
        if rel.startswith('diagnostics/') and rel.endswith('.csv'):
            check(sha256((folder/'tables'/Path(rel).name).read_bytes()).hexdigest()==expected,rel+' mismatch')
    rows=[]
    fo_checks={}
    for k,p in processes.items():
        if k not in sources:continue
        proof=m['processes'][k]
        arms=proof['arms']
        stem='combined/'+k+'/'
        check(files[stem+'aggregate.json']==proof['aggregate']==sources[k] and
              files[stem+'combine.json']==proof['combination'],k+' combined receipts')
        if proof.get('kinematic'):
            check(files['kinematic/'+k+'.json']==proof['kinematic'] and
                  read('kinematic/'+k+'.json')['aggregate_sha']==sources[k],k+' support')
        if proof['promoted']:
            promotion=read(stem+'promotion.json')
            check(stem+'promotion.json' in files and promotion['central']==sources[k] and
                  promotion['primary']==arms and promotion['coefficients']==[.5,.5],k+' promotion')
        check(k!='wpj' or (arms==['y','d'] and proof['promoted'] and promotion['control']==['z','m']),
              'Review W+j promotion')
        agg=read(stem+'aggregate.json')
        combine=read(stem+'combine.json')
        check(agg['seven']==[0,2,3,4,5,7,9] and len(arms)==len(set(arms))==len(agg['runs'])==2
              and len(set(proof['seeds']))==2,k+' FO replicas')
        replicas=[]
        for i,arm in enumerate(arms):
            sub=arm+'/'+k+'/'
            check(files[sub+'aggregate.json']==proof['replicas'][arm]==combine[arm],k+' input')
            check(sub+'source.json' in files and sub+'compiled.json' in files,k+' cards')
            card=read(sub+'compiled.json')
            check(card['fixed_order'] and not card['shower'] and not card['matching'] and
                  card['plan']['seed']==proof['seeds'][i] and card['plan']['ptj']==proof['ptj'] and
                  read(sub+'source.json')['mg7'].startswith('f561722ced'),k+' source')
            replica=read(sub+'aggregate.json')
            check(agg['runs'][i]['export']==k+'_'+arm and replica['runs']==[agg['runs'][i]],k+' run')
            replicas.append(replica['fiducial'])
        f=p['fo']
        check(k not in JETS or f['inner']==proof['ptj']==5,k+' FO cut')
        val,err=f['fiducial_pb'],f['fiducial_se_pb']
        check(val==agg['fiducial']['value'][0] and err==agg['fiducial']['err'][0] and
              math.isclose(val,sum(a['value'][0] for a in replicas)/2) and
              math.isclose(err,math.hypot(*(a['err'][0] for a in replicas))/2),k+' pooled rate')
        which='high_precision' if k=='wpj' else 'threshold'
        windows=table(root/'diagnostics'/(k+'-fo-windows.csv'))
        def status(family,target):
            rs=[r for r in windows if r['family']==family and r['target']==target]
            if not rs:return 'pending'
            r,=rs
            if float(r['p_holm'])<.05:return 'flagged'
            return {'within':'within','inconclusive':'open','outside':'outside'}[r['local_goal']]
        repeat='high_repeat_5' if k=='wpj' else 'repeat'
        rows.append([p['label'],pretty(val,2)+' ± '+pretty(err,2),status(repeat,'fiducial'),
                     *([status(which,t) for t in ('fiducial','kt'+str(k.count('j'))+'_20_25')] if k in JETS else ['—','—'])])
        if k in JETS:
            audit=[]
            for family,label in [(repeat,'Repeat'),(which,'Cut')]:
                for target,window in [('fiducial','rate'),('kt'+str(k.count('j'))+'_20_25','bin')]:
                    for r in windows:
                        if r['family']!=family or r['target']!=target:continue
                        if any(not r[f] for f in ('delta_pct','local_lo_pct','local_hi_pct','local_mde80_pct','p_holm')):continue
                        audit.append([label+' '+window,*point(r)])
            change=None
            rejection=root/'diagnostics'/(k+'-fo-rejected.csv')
            if rejection.is_file():
                scenarios=[r for r in table(rejection) if r['tag']=='combined' and r['quantity']=='fiducial']
                if scenarios:
                    trial,=scenarios
                    check(math.isclose(float(trial['nominal_pb']),val),k+' rejected control')
                    change=pretty(trial['shift_pb'],3)
            fo_checks[k]=dict(rows=audit,change=change)
    notes=[]
    for k in ('ttj','wwj'):
        if k not in sources:continue
        msg=read('diagnostics/'+k+'.json')['text']
        label=processes[k]['label']
        if 'provisional' in msg:notes.append(label+' remains provisional pending a higher-statistics check.')
        if 'rejected one high-fluctuation iteration' in msg:
            check((root/'diagnostics'/(k+'-fo-rejected.csv')).exists(),k+' rejection')
            notes.append(label+' has one rejected high-fluctuation iteration in the reference or controls.')
    notes.append('Use accepted iterations only. The earlier printed scale summary could include rejected contributions.')
    return pin,rows,' '.join(notes),fo_checks


def controls(path, fiducial, first):
    def record(suffix,family,target):
        r,=[r for r in table(path/('wpj-fo-'+suffix+'.csv')) if r['process']=='wpj'
             and r['family']==family and r['target']==target]
        return r
    result=[]
    for label,target,ref in [('Fiducial','fiducial',fiducial),('Jet 1, 20–25','kt1_20_25',first),
                             ('Jet 2, 35–40','kt2_35_40',None)]:
        r=record('windows','high_precision',target)
        if ref is not None:check(math.isclose(float(r['ref_pb']),ref,rel_tol=1e-10),'Stale reference')
        check(r['local_goal']==r['family_goal']=='within' and float(r['p_holm'])>=.05 and
              float(r['goal_pct'])==(2 if target=='fiducial' else 5),'Review pooled interpretation')
        result.append((label,*point(r)))
    target='kt2_35_40'
    initial=record('initial-windows','threshold',target)
    repeat=record('holdout','holdout',target)
    final=record('final-primary','final_pair',target)
    check(float(initial['p_holm'])<.05 and float(initial['delta_pct'])<0<float(repeat['delta_pct'])
          and float(final['p'])>.05 and final['primary']=='True','Review follow-up')
    return result,[pretty(r['delta_pct'],2) for r in (initial,repeat,final)]+[pretty(final['p'],3)]


def difference_plot(points):
    """Convert already checked same-bin values to a native vector graphic."""
    extent=5*math.ceil(max(abs(x)+u for x,u in points)/5)
    def X(x):
        return 290+174*x/extent
    out=['<svg xmlns="http://www.w3.org/2000/svg" width="490" height="142" viewBox="0 0 490 142">',
         '<rect width="490" height="142" fill="#f2f7f9"/>']
    def line(x,y,u,v,c,width):
        out.append(f'<path d="M{x:.3f} {y} L{u:.3f} {v}" stroke="{c}" stroke-width="{width}"/>')
    def label(x,y,content,anchor='start'):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" fill="#24465a" font-family="DejaVu Sans" font-size="10.5">{content}</text>')
    label(12,15,'Jet pₜ [GeV]')
    for step in (-1,-.5,0,.5,1):
        x=X(step*extent)
        line(x,22,x,132,'#6a8598' if not step else '#d6e2e8',1)
        label(x,15,f'{step*extent:g}%'.replace('-','−'),'middle')
    for i,(v,e) in enumerate(points):
        y=34+i*22
        label(12,y+3,f'{20+i*5}–{25+i*5}')
        line(X(v-e),y,X(v+e),y,'#007268',2)
        for x in (X(v-e),X(v+e)):
            line(x,y-4,x,y+4,'#007268',1.3)
        out.append(f'<circle cx="{X(v):.3f}" cy="{y}" r="4.1" fill="#00655b" stroke="white" stroke-width="1"/>')
    return ''.join(out)+'</svg>'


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


def snapshot(folder,fo_checks,cache):
    rev,meta=release(folder)
    receipt=json.loads((cache/(rev+'.json')).read_bytes())
    check(receipt['release']==rev,'Wrong release receipt')
    fo_sources=receipt['sources']['fo']
    processes=meta['processes']
    check(set(fo_sources)=={k for k,p in processes.items() if p['fo']},'FO provenance')
    pin,fo_rows,fo_warning,checks_by_key=pinned(fo_checks,folder,fo_sources,processes)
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
        ready.append([p['label']]+['yes' if value else '—' for value in [p.get('fo'),*[rows.get(m) for m in TAGS]]])
        if not rows and not p.get('fo'):
            continue
        items=[]
        if p.get('fo'):
            f=p['fo']
            items.append(['Fixed order',str(f['inner']),measurement(f,'fiducial_pb','fiducial_se_pb'),'—','—','—'])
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
        details.append(dict(key=k,label=p['label'],rates=items,audit=checks_by_key.get(k),diagnosis=p['generation']['diagnosis'],tests=evidence))
    check(meta['unique']==72+jet_count and sum(bool(p['fo']) for p in processes.values())==meta['fo_ready'],'Coverage mismatch')
    wp=processes['wpj']
    fo=wp['fo']
    mc=wp['rows']['mc']
    check(fo['inner']==5,'W+j FO generation selection')
    bulk=table(folder/'tables/wpj-display.csv')
    near={ (r['method'],int(float(r['low']))): r for r in bulk if r['id']==wp['generation']['primary_id'] and
           r['method'] in ('fo','mc') and float(r['low'])<45 }
    sums={(r['method'],int(float(r['threshold']))):r for r in table(folder/'tables/wpj-thresholds.csv')}
    bins=[]
    differences=[]
    for low in range(20,45,5):
        f,r=[near[m,low] for m in ('fo','mc')]
        for b in (f,r):
            check(float(b['high'])==low+5 and math.isclose(float(b['central'])*5,float(b['pb'])),'Bin width')
        x,y=float(r['pb']),float(f['pb'])
        sx,sy=float(r['se_pb']),float(f['se_pb'])
        check(abs(y)>2*sy>0 and f['support'] in {'NLO','LO','edge'} and
              math.isfinite(float(f['minimum_neff'])) and float(f['minimum_neff'])>=20,'Unresolved FO denominator')
        differences.append((100*(x/y-1),100*math.hypot(sx/y,x*sy/y**2)))
        bins.append([f'{low}–{low+5}',measurement(f),pretty(5*float(f['scale_low']))+'–'+pretty(5*float(f['scale_high'])),
                     measurement(r),pretty(100*(float(r['pb'])/float(f['pb'])-1),1)])
    for t in (20,25,30,45):
        f,r=[sums[m,t] for m in ('fo','mc')]
        for m,b in [('fo',f),('mc',r)]:
            expected=float(sums[m,45]['fiducial_pb'])+sum(float(near[m,i]['pb']) for i in range(t,45,5))
            check(math.isclose(expected,float(b['fiducial_pb']),rel_tol=1e-9),'Threshold closure')
        check(abs(float(f['fiducial_pb']))>2*float(f['fiducial_se_pb'])>0,'Unresolved cumulative denominator')
        bins.append([f'≥ {t}',measurement(f,'fiducial_pb','fiducial_se_pb'),
                     pretty(f['scale_low_pb'])+'–'+pretty(f['scale_high_pb']),measurement(r,'fiducial_pb','fiducial_se_pb'),
                     pretty(100*(float(r['fiducial_pb'])/float(f['fiducial_pb'])-1),1)])
    moves=[r for r in table(folder/'studies/generation/wpj-migration.csv') if r['sample']=='g5:mc'
           and r['cls']=='all' and r['study']=='threshold' and float(r['threshold'])==20]
    check(len(moves)==4 and sum(int(r['count']) for r in moves)==mc['all_events'],'Migration closure')
    check(math.isclose(sum(float(r['pb']) for r in moves if r['direction'] in ('in','pass')),mc['fiducial_pb']),'Migration rate')
    labels={'in':'Fail → pass','out':'Pass → fail','pass':'Pass → pass','fail':'Fail → fail'}
    migration=[[labels[r['direction']],pretty(r['count']),pretty(r['negative']),measurement(r)] for r in moves]
    tests,holdout=controls(fo_checks/"diagnostics",fo['fiducial_pb'],float(near['fo',20]['pb']))
    signed=next(r for r in bulk if r['method']=='fo' and r['id']=='wpj-01-1' and float(r['low'])==20)
    check(float(signed['high'])==22,'Recheck W pT bin')
    higgs=None
    if 'h' in fo_sources:
        h=next(r for r in table(folder/'tables/h-display.csv') if r['method']=='fo' and r['id']=='h-01-1' and float(r['low'])==0)
        check(float(h['high'])==2 and h['support']=='edge' and float(h['pb'])<0 and
              math.isclose(float(h['pb']),2*float(h['central'])),'Review H recoil boundary')
        higgs=pretty(h['pb'],2)+' ± '+pretty(h['se_pb'],2)
    filters=[]
    for key in ('wpj','zj'):
        p=processes[key]
        for r in p['generation']['rates']:
            if r['kind']=='filter' and r['window'] in ('>=20','[20,25)'):
                check(r['ref']=='g5' and r['method']=='rho','Review filter definition')
                filters.append([p['label'],r['window'].replace('>=','≥'),pretty(r['relative_pct'],2),
                                '['+pretty(r['lo_pct'],2)+', '+pretty(r['hi_pct'],2)+']',r['status']])
    check(len(filters)==4,'Review W+j and Zj controls')
    return dict(fo_warning=fo_warning,filters=filters,revision=rev,merged=merged_results(folder,meta),fo_sources=fo_sources,h_recoil=higgs,
                manifest=pin,fo_rows=fo_rows,updated=datetime.fromtimestamp(meta['updated'],timezone.utc).strftime('%d %b %Y, %H:%M UTC'),
                pdf_sha256=meta['pdf_hash'],fo_count=meta['fo_ready'],jets=jet_count,ready=ready,details=details,
                bins=bins,differences=difference_plot(differences),migration=migration,events=pretty(mc['all_events']),negative=pretty(mc['all_neg']),
                selected=pretty(mc['selected']),selected_neg=pretty(mc['selected_neg']),cpu=pretty(mc['cpu_s']),
                effective=pretty(mc['effective']),wp_recoil=measurement(signed),checks=tests,holdout=holdout,
                diagnosis=wp['generation']['diagnosis'])


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',type=Path)
    cli.add_argument('--fo-snapshot',type=Path,required=True,help='Frozen FO records with adjacent fo-snapshot.sha256')
    cli.add_argument('--cache',type=Path,help='Private release receipts, defaults to sibling cache')
    cli.add_argument('--check',action='store_true')
    a=cli.parse_args()
    data=snapshot(a.stage,a.fo_snapshot,a.cache or a.stage.parent.parent/"cache")
    blob=(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=2)+'\n').encode()
    check(not re.search(rb'/shared/|/home/|<event>|entry-token',blob),'Private material')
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

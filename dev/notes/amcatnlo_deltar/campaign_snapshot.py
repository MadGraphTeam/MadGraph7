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


def empty_fo(root,folder,meta,receipt):
    """Require a quarantined release. Corrected results need a separate review."""
    check(meta['fo_ready']==0 and receipt['sources']['fo']=={},'FO predictions quarantined')
    for k,p in meta['processes'].items():
        check(p['fo'] is None and 'fo' not in p['drawn'] and 'withheld' in p['pending'].get('fo','').lower(),k+' FO entry')
        for suffix in ('display','thresholds'):
            path=folder/'tables'/(k+'-'+suffix+'.csv')
            if path.exists():
                check(not any(r.get('method')=='fo' for r in table(path)),k+' FO table')
    check(not list((folder/'tables').glob('*-fo-*.csv')) and
          not list((folder/'hwu').glob('*-fo.HwU')),'Withdrawn FO download')
    if root is None:return None
    blob=(root/'manifest.json').read_bytes()
    pin=sha256(blob).hexdigest()
    check((root.parent/'fo-snapshot.sha256').read_text().strip()==pin,'FO snapshot changed')
    m=json.loads(blob)
    check(m['schema']==1 and m.get('policy')=='fo-corrected-1' and m['allow']==[] and m['processes']=={} and not m['files'],'Nonempty FO snapshot')
    return pin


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
    pin=empty_fo(fo_checks,folder,meta,receipt)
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
    return dict(internal=internal,filters=filters,revision=rev,merged=merged_results(folder,meta),
                fo_state='withdrawn',manifest=pin,updated=datetime.fromtimestamp(meta['updated'],timezone.utc).strftime('%d %b %Y, %H:%M UTC'),
                pdf_sha256=meta['pdf_hash'],fo_count=0,jets=jet_count,ready=ready,details=details,
                bins=bins,migration=migration,events=pretty(mc['all_events']),negative=pretty(mc['all_neg']),
                selected=pretty(mc['selected']),selected_neg=pretty(mc['selected_neg']),cpu=pretty(mc['cpu_s']),
                effective=pretty(mc['effective']),diagnosis=synopsis(wp['generation']))


def main():
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('stage',type=Path)
    cli.add_argument('--fo-snapshot',type=Path,help='Empty FO manifest directory with adjacent fo-snapshot.sha256')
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

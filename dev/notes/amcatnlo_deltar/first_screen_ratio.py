#!/usr/bin/env python3
"""Rate removed by the screen on the two history-summed W+2 jet samples."""
from pathlib import Path
import argparse,math,hashlib
from first_folding import DATA,read,write,require
from first_campaign import close
RUNS=('rb:wpjj','double:wpjj')
COLUMNS='run channel proposals events J_pb sum_y sum_L sum_B sum_E'.split()
d=DATA/'first_screen_ratio.csv'
def subset(src):
    proof=src/'SHA256SUMS'
    require(hashlib.sha256(proof.read_bytes()).hexdigest()=='dfb8956eaf08b3777fc8cbe42a5510f11043da6b17b54deee888ab5659ea76b8')
    hashes={k:h for h,k in (r.split('  ',1) for r in proof.read_text().splitlines())}
    require(hashes['channels.csv']==hashlib.sha256((src/'channels.csv').read_bytes()).hexdigest())
    return [{c:r[c] for c in COLUMNS} for r in read(src/'channels.csv') if r['run'] in RUNS]
def check(rows):
    rates=read(DATA/'first_density_rates.csv')
    require(len(rows)==272)
    for run,tag,goal in zip(RUNS,('nominal','double'),(23.437025062144603,4.434122460262532)):
        r,=[q for q in rates if q['sample']==tag]
        all_c=[z for z in rows if z['run']==run]
        require(len(all_c)==len(set(c['channel'] for c in all_c))==136)
        selected=[c for c in all_c if int(c['events'])>0]
        require(sum(int(c['events']) for c in selected)==int(r['events']))
        require(sum(int(c['proposals']) for c in selected)==int(r['trials']))
        require(all(float(c['sum_y'])>0 and float(c['sum_B'])>=float(c['sum_E'])>=0 and float(c['sum_L'])>=0 for c in selected))
        j=math.fsum(float(c['J_pb']) for c in selected)
        tot=math.fsum(float(c['J_pb']) for c in all_c)
        require(math.isclose(tot,float(r['J_pb']),rel_tol=1e-8))
        l,b,e=[math.fsum(float(c['J_pb'])*float(c['sum_'+key])/float(c['sum_y']) for c in selected) for key in 'LBE']
        close(100*l/j,goal)
        print(tag,len(selected),100*l/j,100*(1-j/tot),100*e/b,100*l/(l-b*math.log(e/b)))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--evidence',type=Path)
    a=p.parse_args()
    records=subset(a.evidence) if a.evidence else read(d)
    check(records)
    if a.evidence:write(d,records)

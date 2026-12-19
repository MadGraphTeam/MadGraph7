#!/usr/bin/env python3
"""Reconstruct the paired support changes in the positive-Born bottom sample.

Each row of first_bb_support_blocks.csv has 200 states. The eight columns
s0 to s7 are sums of conditional probabilities in MODES order, and gij is
the sum over states of the i and j probabilities multiplied on each state.
Split populations stay fixed. No signed cross section enters this module.
"""
import argparse,hashlib,itertools,math
from pathlib import Path
import numpy as np
from first_campaign import DATA,close,unique,read,write,save,plt,mpl,require,BLUE,GREEN,RUST
import first_bb_survival as previous
mpl.rcParams['svg.hashsalt']='MG7-bottom-support'
MODES=('nominal','ptorig','own_active','own_ptorig','fsr_active','without_G_active','no_fsr','reference')
LABELS=('Original','Reduced momentum','Emitting leg alone','Leg and momentum',
        'Both outgoing legs','No G replacements','No FSR candidates','Full shower')
OBS=('empty','isr','fsr','end')
N=200
S=52
P=DATA/'first_bb_support_blocks.csv'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def fetch(archive):
    d=archive/'studies/bottom-support'
    sig=(d/'SHA256SUMS').read_text().splitlines()
    signed={f:s for s,f in (v.split('  ',1) for v in sig)}
    require(len(signed)==len(sig)>0 and signed=={w.relative_to(d).as_posix():sha(w)
            for w in d.rglob('*') if w.is_file() and w!=d/'SHA256SUMS' and '__pycache__' not in w.parts},'archive')
    require(sha(d/'parent/MANIFEST.sha256')=='0f86ee811407737a1a3d2bdcd7f5a191de06cdaed625e050de5b5328768ecd19')
    for f in ('blocks.csv','replays.csv'):
        require(sha(d/'parent'/f)==sha(archive/'studies/bottom/conditional-snapshot'/f),'common inputs')
    a=unique(read(d/'moments.csv'),('split','quantity','mode'))
    b=unique(read(d/'pairs.csv'),('split','quantity','first','second'))
    require(len(a)==52*6*8 and len(b)==52*6*36,'rows')
    rows=[]
    for s,q in itertools.product(map(str,range(S)),OBS):
        r={'split':s,'observable':q,'n':N}
        t=[a[s,q,m] for m in MODES]
        for i,x in enumerate(t):
            require(int(x['n'])==N)
            r['s'+str(i)]=x['total']
        for i,j in itertools.combinations_with_replacement(range(8),2):
            v=b[s,q,MODES[i],MODES[j]]
            x=float(v['cross'])
            close(float(t[i]['total'])-float(t[j]['total']),v['difference'])
            close(float(t[i]['square'])+float(t[j]['square'])-2*x,v['square_difference'])
            r[f'g{i}{j}']=v['cross']
        rows.append(r)
    return rows,d

def sample(r):
    require(int(r['n'])==N)
    t=np.array([float(r[f's{i}']) for i in range(8)])
    g=np.array([[float(r[f'g{min(i,j)}{max(i,j)}']) for i in range(8)] for j in range(8)])
    require(np.all((t>=0)&(t<=N)) and np.all(g>=0) and np.all(g<=t+1.e-10),'support')
    v=(g-np.outer(t,t)/N)/(N-1)
    require(np.linalg.eigvalsh(v)[0]>=-1.e-12,'paired covariance')
    return t/N,v
def compute(rows,control,exact=None):
    ix={(int(r['split']),r['observable']):sample(r) for r in rows}
    require(len(rows)==len(ix)==S*len(OBS),'splits')
    outputs=[]
    if exact:
        delta=unique(read(exact/'differences.csv'),('quantity','first','second'))
        shares=unique(read(exact/'relative.csv'),('quantity','mode'))
        interactions=unique(read(exact/'interactions.csv'),('quantity',))
    for s in range(S):
        require(np.allclose(sum(ix[s,q][0] for q in OBS[:3]),1.,rtol=0.,atol=1.e-11))
        close(ix[s,'fsr'][0][6],0.)
        require(ix[s,'fsr'][0][1]<=ix[s,'fsr'][0][0]+1.e-12,'FSR threshold')
        require(ix[s,'end'][0][1]>=ix[s,'end'][0][0]-1.e-12,'endpoint')
    for q in OBS:
        means,variances=zip(*(ix[s,q] for s in range(S)))
        mu=np.mean(means,axis=0)
        V=np.mean(variances,axis=0)/(S*N)
        def sd(vec):return math.sqrt(max(0.,float(vec@V@vec)))
        old=control['q0',q] if q!='end' else control['end','unbranched']
        e=np.eye(8);ref=e[-1]-e[0]
        close(mu[0],old['estimate']);close(mu[-1],old['reference'])
        gap=mu[-1]-mu[0]
        close(sd(ref),old['se'])
        require(abs(gap)>5*sd(ref),'unresolved contrast')
        for j,m in enumerate(MODES):
            vec=e[j]-e[0]
            x=mu[j]-mu[0]
            ratio=x/gap
            se=sd((vec-ratio*ref)/gap)
            rec=dict(quantity=q,mode=m,prob_pct=100*mu[j],prob_se_pct=100*sd(e[j]),
                     delta_pp=100*x,se_pp=100*sd(vec),share_pct=100*ratio,share_se_pct=100*se)
            if exact and j:
                z=delta[q,m,MODES[0]]
                close(z['delta_pp'],rec['delta_pp']);close(z['se_pp'],rec['se_pp'])
                if j<7:
                    w=shares[q,m]
                    close(ratio,w['fraction']);close(se,w['se'])
            outputs.append(rec)
        joint=e[0]-e[1]-e[2]+e[3]
        x=100*(joint@mu);se=100*sd(joint)
        if exact:
            close(x,interactions[q,]['mixed_pp']);close(se,interactions[q,]['se_pp'])
        outputs.append(dict(quantity=q,mode='interaction',prob_pct='',prob_se_pct='',delta_pp=x,se_pp=se,
                            share_pct='',share_se_pct=''))
    return outputs
def plot(records):
    lookup=unique(records,('quantity','mode'))
    order=(1,2,3,4,5,6,7)
    fig,axes=plt.subplots(1,2,figsize=(7.24,2.94))
    fig.subplots_adjust(left=.235,right=.976,bottom=.165,top=.84,wspace=.22)
    for i,(q,title) in enumerate((('fsr','Final-state first branch'),('end','No branch at the end'))):
        ax=axes[i]
        ax.set_title(title,pad=6,fontsize=9.5)
        ax.axvline(0.,color='#9baaad',lw=.75)
        dx=lookup[q,'reference']
        ax.axvspan(dx['delta_pp']-dx['se_pp'],dx['delta_pp']+dx['se_pp'],color=BLUE,alpha=.21)
        ax.axvline(dx['delta_pp'],color=BLUE,lw=.9,ls='--')
        for k,j in enumerate(order):
            r=lookup[q,MODES[j]]
            color=BLUE if j==7 else RUST if j in (1,3) else GREEN
            ax.errorbar(r['delta_pp'],k,xerr=r['se_pp'],color=color,fmt='D' if j==7 else 'o',
                        markersize=4.4,lw=1.25,capsize=2.6)
        ax.set_ylim(len(order)-.45,-.55)
        ax.set_yticks(range(len(order)),[LABELS[j] if i==0 else '' for j in order])
        ax.set_xlabel('Change from Δr  [pp]',labelpad=2.,fontsize=8.65)
        ax.grid(axis='x')
        ax.tick_params(axis='both',labelsize=8.1)
        ax.margins(x=.12)
    save(fig,'first_bb_support')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path)
    path=p.parse_args().archive
    controls=previous.validate(read(DATA/'first_bb_survival.csv'))
    blocks,d=fetch(path) if path else (read(P),None)
    result=compute(blocks,controls,d)
    if path:write(P,blocks)
    write(DATA/'first_bb_support.csv',result)
    plot(result)
    print(len(blocks),'split rows,',len(result),'reconstructed estimates')

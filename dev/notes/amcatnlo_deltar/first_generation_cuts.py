#!/usr/bin/env python3
"""Replay the observable-level consequences of reapplying the jet cut to the event file.

Run without flags in this directory for the committed unmerged samples. To
rebuild the tables, pass --archive /path/to/validation with studies/generation-cuts.
"""
import argparse,math,sys
from pathlib import Path
from first_campaign import unique,close
from first_folding import DATA,require,read,write,plt,np,mpl,save,GREEN,RUST,BLUE,MID,LIGHT
mpl.rcParams['svg.hashsalt']='MG7-projected-real-final'
FILE=DATA/'first_generation_cuts.csv'
FLAGS=DATA/'first_cut_flags.csv'
KEYS=['zj','wpj','hj','ttj','wwj','zzj','zjj','wpjj','hjj']
LABELS=[r'$Zj$',r'$W^+j$',r'$Hj$',r'$t\bar t j$',r'$W^+W^-j$',r'$ZZj$',r'$Zjj$',r'$W^+jj$',r'$Hjj$']
METHODS=['df','rf','rb']
def extract(archive):
    sys.path.insert(0,str(archive/'dashboard'))
    import cut_results
    study=cut_results.read(archive/'studies/generation-cuts',archive)
    return tables(study),study['flags']
def tables(study):
    inputs=unique(study['samples'],['process','method'])
    return [dict(r,J_pb=inputs[r['process'],r['method']]['J_pb'],dJ_pb=inputs[r['process'],r['method']]['dJ_pb'])
            for r in study['summary'] if r['method'] in METHODS and r['generation']=='kt']
def gate(rows):
    require(len(unique(rows,['process','split']))==4)
    for r in rows:
        require(0<=float(r['residual_J'])<1.e-11 and float(r['complement_abs'])==0)
        for i in range(5):
            v,s,h,f,w=[int(r[k+'_'+str(i)]) for k in ('visits','split_calls','carriers','F','W')]
            require(0<=h==f+w<=s and v>=0)
            if i<3:require(h==s==0)
            if i==3:require(f>0 and w==0)
    sums=lambda cols:sum(int(r[col]) for col in cols for r in rows)
    require(sums(['draws'])==14176 and sums(['accepted'])==1032)
    require(sums(['visits_2'])==150463 and sums(['F_3'])==1311552)
    require(sums(['carriers_3','carriers_4'])==13768533)
    print('Four outer replays',sums(['draws']),'draws, real-only finite rows',sums(['F_3']))
def plot(rows,partial=False):
    tab={}
    for r in rows:
        k,m,c,u=r['process'],r['method'],r['post'],int(r['threshold'])
        require(k in KEYS and m in METHODS and c in ('kt','ak') and r['generation']=='kt' and u in [30,40,50,70,100])
        require((k,m,c,u) not in tab)
        n,neg,q,b,f,g,d,h,l,t=[int(r[i]) for i in ('N','negative','radiative','negative_radiative','failed','failed_negative',
            'failed_signed','returned','returned_negative','returned_signed')]
        require(n>1 and 0<=l<=g<=b<=neg<=n and 0<=h-l<=f-g<=q-b<=n-neg)
        require(t==h-2*l and d==f-2*g)
        require(int(r['after'])==h+int(r['after_kept']) and int(r['after_signed'])==t+int(r['after_kept_signed']))
        J,A=float(r['J_pb']),float(r['dJ_pb'])
        require(J>A>=0)
        close(r['veto_sign_shift_pp'],100.*(neg-g)/(n-f)-100.*neg/n)
        close(float(r['retained_pb'])+float(r['complement_pb']),r['original_pb'])
        close(J*t/n,r['complement_pb'])
        err=math.sqrt(max(n*h-t*t,0.)/(n-1))
        close(math.hypot(J*err/n,A*t/n),r['complement_se_pb'])
        tab[k,m,c,u]=r,1.e4*t/n,1.e4*err/n
    for k in KEYS:
        for m in METHODS:
            if partial and m=='rb' and (k,m,'kt',30) not in tab:continue
            for c in ('kt','ak'):
                a=b=math.inf
                for u in [30,40,50,70,100]:
                    r,z,se=tab[k,m,c,u]
                    require(0<=int(r['returned_negative'])<=b and 0<=int(r['returned'])-int(r['returned_negative'])<=a)
                    b=int(r['returned_negative']);a=int(r['returned'])-b
    fig,axes=plt.subplots(1,2,figsize=(7.35,3.09),sharey=True)
    for j,ax in enumerate(axes):
        ax.axvline(0,color=MID,lw=.8)
        ax.set_yticks(range(9),LABELS)
        ax.set_ylim(8.7,-.7)
        ax.spines[['bottom','left']].set_visible(False)
        ax.set_title(('Folded MC@NLO-Δ','Δr on a finer horizontal scale')[j],loc='left')
        ax.grid(axis='x',ls=':')
        for i in np.arange(.5,8):ax.axhline(i,lw=.4,color=LIGHT,zorder=0)
        for m,offset,mark,color,label in ([('df',0,'o',BLUE,'Folded Δ')] if j==0 else [
            ('rf',-.15,'s',RUST,'4 sites'),('rb',.15,'D',GREEN,'32 sites + KL')]):
            vals=[(i+offset,*tab[k,m,'kt',30][1:]) for i,k in enumerate(KEYS) if (k,m,'kt',30) in tab]
            if not vals:continue
            y,x,e=zip(*vals)
            ax.errorbar(x,y,xerr=e,ls='none',marker=mark,ms=4,lw=.9,capthick=.8,capsize=2,color=color,label=label)
    axes[1].legend(loc='lower center',bbox_to_anchor=(.52,-.315),ncol=2)
    fig.text(.093,.028,'Signed return per 10,000 generated events',color=BLUE,fontsize=8)
    fig.subplots_adjust(top=.87,left=.102,right=.988,bottom=.19,wspace=.17)
    save(fig,'first_generation_cuts')
    print(len(rows),'paired contrasts')
    for m in METHODS:
        r=tab['zj',m,'kt',30][0]
        print(m,*(r[x] for x in ['failed','failed_negative','returned_signed','complement_pb','complement_se_pb']))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path);p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    rows,flags=extract(a.archive.resolve()) if a.archive else (read(FILE),read(FLAGS))
    gate(flags);plot(rows,a.partial)
    if a.archive:write(FILE,rows);write(FLAGS,flags)

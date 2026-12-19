#!/usr/bin/env python3
"""Plot the independent reconstruction of signed and absolute rates from stopped trials.

With --archive DIR verify the proposal study against the signed hard samples.
Otherwise reproduce the plot using just the direct integrals alongside this file.
"""
import argparse,math,hashlib,sys
from pathlib import Path
from first_campaign import PROCESSES,TEX,unique,close
from first_folding import DATA,require,write,read,save,plt,np,mpl,GREEN,RUST,BLUE,MID,LIGHT,INK
mpl.rcParams['svg.hashsalt']='MG7-ordinary-proposal-rates'
OUT=DATA/'first_direct.csv'
SIZES=('r','rf','rb')

def export(root):
    study=root/'studies/proposal-rates'
    sys.path.insert(0,str(root/'dashboard'))
    import proposal_results
    table=proposal_results.read(study,root)
    require(len(table)==3*(len(read(root/'data/trial_signs.csv'))))
    return table
def plot(rows,partial):
    data=unique(rows,['process','method','selection'])
    seen={(r['process'],r['method']) for r in rows}
    require(len(data)==3*len(seen) and all((k,m) in seen for k in PROCESSES for m in SIZES[:2]))
    require(all(k in PROCESSES and m in SIZES for k,m in seen))
    require(len(seen)==63 or partial,'all 63 measurements required')
    shift=[];coverage=[];pulls=[];n=0
    for k,m in sorted(seen):
        a,b,c=[data[k,m,x] for x in ('all','aligned','drop-first')]
        for r in (a,b,c):
            i,j,s,t,u,v,x,y,p,w,z=[float(r[f]) for f in (
              'I_pb','J_pb','dI_pb','dJ_pb','stage_I_pb','stage_J_pb','stage_dI_pb','stage_dJ_pb','N_pb','dN_pb','cov_JN_pb2')]
            require(j>=abs(i)-1.e-10*j and j>0 and t>0 and s>0 and 0<float(r['represented_pct'])<=100.00001)
            close(i,j-2*p);close(s,math.sqrt(t*t-4*z+4*w*w))
            close(100*p/j,r['pre_pct'])
            close(100*math.sqrt(w*w+(p/j)**2*t*t-2*p*z/j)/j,r['se_pct'])
            close((i-u)/math.hypot(s,x),r['pull_I']);close((j-v)/math.hypot(t,y),r['pull_J'])
        for field in ('stage_I_pb','stage_J_pb','channels'):close(b[field],c[field])
        shift.append(abs(float(b['pre_pct'])-float(c['pre_pct'])))
        coverage.append(float(a['represented_pct']));pulls.append(float(a['pull_I']))
        n+=int(a['proposals'])
    fig,axes=plt.subplots(1,2,figsize=(7.35,4.65),sharey=True)
    limit=max(3.45,.5+max(abs(float(r[key])) for r in rows for key in ('pull_I','pull_J')))
    for col,(ax,h,label) in enumerate(zip(axes,('I','J'),('Signed rate','Absolute rate'))):
        ax.axvspan(-1,1,color='#e9f5f1',zorder=-5)
        ax.axvline(0,lw=.8,color=MID)
        ax.grid(True,axis='x',ls=':')
        for a in np.arange(.5,20):ax.axhline(a,color=LIGHT,lw=.35,zorder=0)
        for j,(m,color,marker,name) in enumerate(zip(SIZES,[BLUE,RUST,GREEN],['o','s','D'],['1 site','4 sites','32 sites + KL'])):
            ids=[i for i,k in enumerate(PROCESSES) if (k,m) in seen]
            val=[float(data[PROCESSES[i],m,'all']['pull_'+h]) for i in ids]
            ax.scatter(val,np.array(ids)+.21*(j-1),s=16,marker=marker,color=color,edgecolors='white',linewidth=.42,label=name)
        ax.set_title(label+r'  $'+h+'$',loc='left',pad=6)
        ax.set_yticks(range(21),TEX)
        ax.tick_params(axis='y',length=0)
        ax.set_ylim(20.65,-.65);ax.set_xlim(-limit,limit)
        ax.set_xticks(np.arange(-math.floor(limit),math.floor(limit)+1))
        ax.spines[['left','bottom']].set_visible(False)
    fig.legend(*axes[1].get_legend_handles_labels(),loc='lower center',bbox_to_anchor=(.55,-.002),ncol=3)
    fig.subplots_adjust(left=.135,right=.99,top=.925,bottom=.128,wspace=.065)
    save(fig,'first_direct')
    print(len(seen),'samples',n,'proposals; min J coverage',min(coverage),'largest aligned shift',max(shift),
      'I pull extrema',min(pulls),max(pulls),'squared sum',sum(x*x for x in pulls))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path);p.add_argument('--partial',action='store_true')
    a=p.parse_args()
    rows=export(a.archive.resolve()) if a.archive else read(OUT)
    plot(rows,a.partial)
    if a.archive:write(OUT,rows)

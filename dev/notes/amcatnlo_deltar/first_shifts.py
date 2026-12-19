#!/usr/bin/env python3
"""Displacements of showered differences, evaluated at the original five-way edges.

Use --archive PATH for signed, sample-by-sample checks against a validation
release. Otherwise read the small tables saved with the note, recount every
threshold and redraw the figure without event files.
"""
import argparse,math,sys
from pathlib import Path
from collections import Counter,defaultdict
from first_campaign import PROCESSES,TEX
from first_folding import DATA,INK,BLUE,GREEN,RUST,LIGHT,MID,plt,mpl,np,require,read,write,save
mpl.rcParams['svg.hashsalt']='MG7-spectrum-bounds'
FILES={k:DATA/('first_shifts_'+k+'.csv') for k in ('summary','selected','support','normalisation')}
def audit(d):
    rows=d['summary']
    obs=defaultdict(list)
    for b in d['selected']:
        key=tuple(str(b[x]) for x in ('first','reference','level','process'))
        h={k:float(b[k]) for k in ('gap','gap_after','raw_se','first_shift','reference_shift','first_value','ref_value','move_se')}
        h['move']=h['first_shift']-h['reference_shift']
        require(math.isclose(h['gap_after'],h['gap']+h['move'],abs_tol=1.e-11))
        require(math.isclose(h['gap'],h['first_value']-h['ref_value'],abs_tol=1.e-11))
        require(h['raw_se']>0 and (abs(h['move'])>=h['raw_se'] or abs(h['gap'])>=4*h['raw_se'] or abs(h['first_shift'])>=h['raw_se']))
        obs[key].append(h)
        obs[key[:3]+('all',)].append(h)
    keys={}
    pairs=set()
    for t in rows:
        key=tuple(t[x] for x in ('first','reference','level','process'))
        require(key not in keys)
        keys[key]=t;pairs.add(key[:2])
        r=obs[key]
        for x in (1,2,4):
            col='moved'+('' if x==1 else str(x))
            require(int(t[col])==sum(abs(b['move'])>=x*b['raw_se'] for b in r),key,col)
        large=[b for b in r if abs(b['gap'])>=4*b['raw_se']]
        require(len(large)==int(t['initial4']))
        require(sum(b['gap_after']/b['gap']>=.5 for b in large)==int(t['keep_half']))
        require(sum(b['gap_after']*b['gap']>0 for b in large)==int(t['keep_sign']))
        require(int(t['one_side_reclassified'])==sum((abs(b['first_shift'])>=b['raw_se'])!=
            (abs(b['move'])>=b['raw_se']) for b in r))
        require(len(r)<=int(t['eligible'])<=int(t['bins']))
    for pair in pairs:
        for f in ('f8','uncapped'):
            vals=[keys[pair+(f,k)] for k in PROCESSES]
            for key in ('bins','eligible','moved','initial4','keep_half'):
                require(sum(int(z[key]) for z in vals)==int(keys[pair+(f,'all')][key]))
    for f,count,minimum in [('f8',28,.89673053),('uncapped',547,.50514231)]:
        kk='rf','df',f,'all'
        rate=[b['gap_after']/b['gap'] for b in obs[kk] if abs(b['gap'])>=4*b['raw_se']]
        require(int(keys[kk]['moved'])==count and len(rate)==244 and abs(min(rate)-minimum)<1.e-7)
    require(len(d['support']) in (105,126) and len(pairs)==(3 if len(d['support'])==105 else 5))
    require(sum(int(x['events']) for x in d['support'])==771000*len(d['support'])//21)
    large=[b for b in d['normalisation'] if (b['first'],b['reference'])==('rf','df')]
    require(len(large)==244 and sum(float(b['global_ratio'])>=.5 for b in large)==243)
    require(abs(min(float(b['global_ratio']) for b in large)-.424828)<1.e-6)
    return keys
def plot(keys):
    columns=[('rf',BLUE,'o','Δr, 4 sites')]
    if ('rb','df','f8','all') in keys:columns.append(('rb',GREEN,'D','Δr, 32 sites + KL'))
    fig,axes=plt.subplots(2,1,figsize=(7.22,2.82),sharex=True)
    fig.subplots_adjust(left=.088,right=.98,top=.88,bottom=.238,hspace=.36)
    for ax,f,label in zip(axes,['f8','uncapped'],['Factor 8','Uncapped limit']):
        ax.grid(axis='y',zorder=0)
        ax.set_title(label,fontsize=9.5,pad=3)
        ax.spines[['left','bottom']].set_visible(False)
        x=np.arange(21)
        for j in x[::2]:ax.axvspan(j-.5,j+.5,color='#f3f7f7',zorder=-1)
        for index,(m,col,mark,name) in enumerate(columns):
            data=[keys[m,'df',f,k] for k in PROCESSES]
            y=np.array([100*int(t['moved'])/int(t['eligible']) for t in data])
            offset=.23*(index-.5*(len(columns)-1))
            ax.vlines(x+offset,0.,y,colors=col,lw=1.2)
            ax.plot(x+offset,y,mark,color=col,ms=4.,linestyle='none',label=name)
        top=ax.get_ylim()[1]
        ax.set_ylim(-top*.08,top*1.04)
        ax.set_xlim(-.5,20.5)
        ax.tick_params(length=0)
        ax.yaxis.set_major_locator(mpl.ticker.MaxNLocator(nbins=3,min_n_ticks=3,steps=[1,2,2.5,5,10]))
        ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda x,_:f'{x:g}%' if x>=0 else ''))
    axes[1].set_xticks(x,TEX,rotation=44,ha='right',rotation_mode='anchor',fontsize=8.)
    handles,labs=axes[0].get_legend_handles_labels()
    fig.legend(handles,labs,ncol=len(handles),columnspacing=1.2,loc='upper right',
               bbox_to_anchor=(.987,1.012),fontsize=8.65)
    save(fig,'first_shifts')
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--archive',type=Path)
    root=p.parse_args().archive
    if root:
        root=root.resolve();sys.path.insert(0,str(root/'dashboard'))
        import spectrum_bound_results as sb
        d=sb.read(root/'studies/bound_spectra',root)
    else:d={key:read(file) for key,file in FILES.items()}
    keys=audit(d)
    if root:
        for key,file in FILES.items():write(file,d[key])
    plot(keys)
    print(len(d['selected']),'selected comparisons and',len(keys),'count records verified')

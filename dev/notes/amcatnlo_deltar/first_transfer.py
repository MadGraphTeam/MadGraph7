#!/usr/bin/env python3
"""Compare nested radiation rules across the three unmerged W+ jet multiplicities.

Without arguments replay the included tables. Use --archive DIR and --envelopes DIR
to extract the sealed validation studies and the second normalisation calculation.
"""
import argparse,sys,math
from pathlib import Path
from first_folding import DATA,write,read,save,require,mpl,plt,np,BLUE,GREEN,INK,RUST,MID
from first_campaign import unique,close
mpl.rcParams['svg.hashsalt']='MG7-nested-transfer-v1'
POLICY=('all','score64','ladder')
KEYS=('wp','wpj','wpjj')
TABLES={'contrasts':DATA/'first_transfer.csv','levels':DATA/'first_transfer_levels.csv',
        'envelopes':DATA/'first_transfer_envelopes.csv'}

def extract(archive,envelopes):
    sys.path.insert(0,str(archive/'dashboard'))
    import transfer_results,choice_results
    t=transfer_results.read(archive/'studies/transfer',archive)
    a=choice_results.read(archive/'studies/conditional',archive)
    half=unique(t['paired'],['process','sites'])
    levels=[r for r in a['direct'] if r['study']=='transfer']
    fixed=unique(levels,['process','rule'])
    pairs=[r for r in a['paired'] if r['study']=='transfer']
    direct=[]
    for k in KEYS:
        for r in read(envelopes/('paired-transfer-'+k)/'gains.csv'):
            require(r['study']=='transfer' and r['process']==k)
            direct.append(r)
    for r in pairs:
        k=r['process']
        q=half[k,r['step']]
        require(r['proposals']==str(q['proposals']))
        if r['rule']=='all':
            close(q['gain_pp'],r['gain_pp']);close(q['gain_pp_se'],r['gain_pp_se'])
            close(q['cpu_ratio'],fixed[k,'nested'+r['step']]['cpu_ratio'])
        for label in ('channels','missing_J_pct','precision_exceptions'):r[label]=q[label]
    return {'contrasts':pairs,'levels':levels,'envelopes':direct}

def verify(data):
    levels=unique(data['levels'],['process','rule'])
    pairs=unique(data['contrasts'],['process','step','rule'])
    norm=unique(data['envelopes'],['process','mask'])
    require(len(pairs)==len(levels)==18 and len(norm)==9)
    for k in KEYS:
        b=levels[k,'native'];f=levels[k,'score64']
        total=int(b['draws'])
        for idx,n in enumerate(('64','128','256')):
            p=pairs[k,n,'all']
            d=pairs[k,n,'score64' if idx==0 else 'ladder']
            close(p['doubled'],total)
            close(p['parent_pct'],d['parent_pct'])
            close(p['child_pct'],levels[k,'nested'+n]['pre_pct'])
            require(int(p['precision_exceptions'])==0)
            for r in (d,p):
                close(float(r['parent_pct'])-float(r['child_pct']),r['gain_pp'])
                close(r['upgraded_pct'],100*int(r['doubled'])/total)
                require(0<=int(r['doubled'])<=total)
                if float(r['full_gain_pb'])>3*float(r['full_gain_pb_se']):
                    close(100*float(r['mass_gain_pb'])/float(r['full_gain_pb']),r['capture_pct'])
                else:require(r['capture_pct']=='')
            for name in ('native','nested'+n,'score64','ladder'):
                x=levels[k,name]
                require(sum(int(x['n'+str(32<<i)]) for i in range(4))==total)
                close(x['pre_pct'],100*float(x['negative_pb'])/float(x['J_pb']))
                close(x['cpu_ratio'],float(x['cpu_s'])/float(b['cpu_s']))
        close(f['n64'],pairs[k,'64','score64']['doubled'])
        if k=='wp':require(int(f['n64'])==0)
        dn,dc=norm[k,'all'],norm[k,'score64']
        close(dn['delta_N'],float(dc['delta_N'])+float(norm[k,'rest']['delta_N']))
        close(dc['capture'],100*float(dc['delta_N'])/float(dn['delta_N']))
        print(k,total,'upgraded',f['n64'],'direct normalisation (pp)',float(dc['ratio']),float(dc['dratio']))
    return levels,pairs

def plot(data):
    levels,pairs=verify(data)
    fig,axs=plt.subplots(1,2,figsize=(7.35,2.92))
    for i,(ax,key,label) in enumerate(zip(axs,KEYS[1:],(r'$W^+j$',r'$W^+jj$'))):
        xs=np.arange(3);labels=['32 → 64','64 → 128','128 → 256']
        for chosen,color,marker,leg in ((False,BLUE,'o','Every proposal'),(True,GREEN,'D','Selected Born states')):
            rs=[pairs[key,n,('score64' if n=='64' else 'ladder') if chosen else 'all'] for n in ('64','128','256')]
            ax.errorbar(xs+(.095 if chosen else -.095),[float(r['gain_pp']) for r in rs],
                        yerr=[float(r['gain_pp_se']) for r in rs],fmt=marker,capsize=3,ms=5.2,color=color,
                        markeredgewidth=1.25,elinewidth=1.3,label=leg)
        ax.set_title(label,loc='left',pad=6)
        ax.axhline(0,color=MID,lw=.85);ax.set_xlim(-.47,2.47)
        ax.set_ylim(-.012,.227)
        ax.grid(axis='y',ls=':')
        ax.set_xticks(xs,labels)
        if i==0:ax.set_ylabel('Paired gain (percentage points)')
    fig.legend(*axs[0].get_legend_handles_labels(),loc='lower center',ncol=2,bbox_to_anchor=(.53,-.01))
    fig.subplots_adjust(left=.099,right=.991,wspace=.19,top=.875,bottom=.255)
    save(fig,'first_transfer')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for a in ('archive','envelopes'):p.add_argument('--'+a,type=Path)
    args=p.parse_args()
    require(bool(args.archive)==bool(args.envelopes))
    d=extract(args.archive.resolve(),args.envelopes.resolve()) if args.archive else {k:read(v) for k,v in TABLES.items()}
    plot(d)
    if args.archive:
        for k,v in TABLES.items():write(v,d[k])

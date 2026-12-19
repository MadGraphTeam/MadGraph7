#!/usr/bin/env python3
"""Compare random-shift folding rules on independent screening draws."""
from pathlib import Path
import argparse, hashlib, math
from first_folding import mpl, plt, np, save, require, write, read, DATA, INK, BLUE, MID, LIGHT, RUST, GREEN

mpl.rcParams['svg.hashsalt']='MG7-DR-site-screen'
KEYS=('native','swap','polar','nested64','symmetric64','other64','nested128','symmetric128')
ORIGINS=('native','nested64','nested128')
PROCESSES={'bb':(52,5616),'wpj':(59,6372)}
def collect(root):
    for entry in (root/'SHA256SUMS').read_text().splitlines():
        digest,file=entry.split('  ',1)
        require(hashlib.sha256((root/file).read_bytes()).hexdigest()==digest,file)
    table=[]
    for k,(splits,n) in PROCESSES.items():
        d=root/'training'/k
        byrule=lambda name:{r['rule']:r for r in read(d/(name+'.csv'))}
        checks=read(d/'checks.csv')
        require(len(checks)==splits and sum(int(r['proposals']) for r in checks)==n,'draws',k)
        require(not any(int(r['Ydiff']) or float(r['closure'])>1.e-10 for r in checks),'marks',k)
        vals=byrule('summary');stats=byrule('stability');gen=byrule('patterns')
        require(set(vals)==set(stats)==set(gen)==set(KEYS)|{'mate'},k)
        for rule in KEYS:
            pat=gen[rule];row=vals[rule];b=stats[rule]
            require(row['proposals']==b['proposals']==str(n),rule,k)
            require(math.prod(int(pat[s]) for s in ('xi','y','phi'))==int(row['sites']),rule,k)
            for key in ('pre_pct','pre_pct_se','cpu_ratio'):
                require(math.isfinite(float(row[key])),k,rule,key)
            table.append(dict(process=k,rule=rule,sites=row['sites'],g2=pat['g2'],g3=pat['g3'],proposals=n,
                              pre_pct=row['pre_pct'],se_pct=row['pre_pct_se'],cpu_ratio=row['cpu_ratio'],
                              peak=b['peak_negative_share'],eff=b['negative_mass_eff']))
    verdict=read(root/'training/alternatives.csv')
    verify(table,verdict)
    DATA.mkdir(exist_ok=True)
    write(DATA/'lattice_screen.csv',table)
    write(DATA/'lattice_test.csv',verdict)

def verify(rows,test):
    pick={(u['process'],u['rule']):u for u in rows}
    require(len(pick)==len(rows)==len(KEYS)*len(PROCESSES),'samples')
    require(len(test)==5 and {u['candidate'] for u in test}==set(KEYS)-set(ORIGINS),'tests')
    for u in test:
        delta=[]
        for k in PROCESSES:
            c=pick[k,u['candidate']];r=pick[k,u['reference']]
            require(c['sites']==r['sites'] and r['rule'] in ORIGINS,'comparison')
            change=100*(float(c['pre_pct'])-float(r['pre_pct']))/float(pick[k,'native']['pre_pct'])
            require(math.isclose(change,float(u[k+'_pct']),abs_tol=1.e-8),u)
            delta.append(change)
        z=sum(delta)/(2*float(u['se_pct']))
        require(math.isclose(z,float(u['z']),abs_tol=1.e-9) and u['promote']=='0' and
                not (max(delta)<0 and z< -2.5758293035489004),'selection',u)
    require(.836<float(pick['bb','nested64']['peak'])<.838,'tail')
    return pick

def figure(pick):
    fig,axes=plt.subplots(1,2,figsize=(7.15,2.55),sharey=True)
    fig.subplots_adjust(left=.247,right=.972,bottom=.185,top=.83,wspace=.21)
    for col,(k,ax) in enumerate(zip(PROCESSES,axes)):
        ax.set_title((r'$b\bar b$   ·   5,616 draws',r'$W^+j$   ·   6,372 draws')[col],fontsize=10,pad=7)
        ax.grid(axis='x')
        ax.spines['left'].set_visible(False)
        ax.tick_params(axis='y',length=0,pad=5)
        ax.set_ylim(7.6,-.6)
        if col==0:
            ax.set_xscale('log')
            ax.set_xlim(1.e-5,.15)
            ax.set_xticks([1.e-5,1.e-4,1.e-3,1.e-2,1.e-1])
            ax.minorticks_off()
        else:
            ax.set_xlim(1.45,2.9)
            ax.set_xticks([1.5,1.8,2.1,2.4,2.7])
        ax.axvline(float(pick[k,'native']['pre_pct']),color=MID,lw=.8,ls='--',zorder=1)
        labels=[]
        for i,rule in enumerate(KEYS):
            r=pick[k,rule];ref=rule in ORIGINS
            labels.append(f"{r['sites']:>3}    (1,{r['g2']:>3},{r['g3']:>3})")
            color=GREEN if ref else RUST
            if i in (3,6):ax.axhline(i-.5,lw=.65,color=LIGHT,zorder=0)
            ax.errorbar(float(r['pre_pct']),i,xerr=float(r['se_pct']),marker='o' if ref else 's',
                        markersize=4.7,elinewidth=1.05,capsize=2.3,color=color,
                        markerfacecolor=color if ref else 'white',markeredgewidth=1,zorder=3)
        if not col:
            ax.set_yticks(range(len(KEYS)),labels,fontfamily='DejaVu Sans Mono',fontsize=8.2)
            for i,t in enumerate(ax.get_yticklabels()):
                t.set_color(GREEN if KEYS[i] in ORIGINS else INK)
            ax.text(-.607,1.05,'Sites    Generator',transform=ax.transAxes,weight='bold',fontsize=9.1,color=INK)
    save(fig,'first_lattice_scan')

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--study',type=Path,help='Verified higher-folding study root with training data')
    a=p.parse_args()
    if a.study:collect(a.study)
    figure(verify(read(DATA/'lattice_screen.csv'),read(DATA/'lattice_test.csv')))

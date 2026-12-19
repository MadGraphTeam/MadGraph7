#!/usr/bin/env python3
"""Reconstruct the three-switch input study from paired shower counts alone.

Run without flags to regenerate the checked tables and figure. With
--archive PATH first verify the study in PATH/studies/inputs-factorial and
compare every displayed result with its separate implementation. --interim
uses only the first sealed Z comparison.
"""
import argparse,itertools,math,sys
from pathlib import Path
from first_folding import (require,read,write,DATA,mpl,plt,np,save,INK,BLUE,RUST,GREEN,MID,LIGHT)
mpl.rcParams['svg.hashsalt']='MG7-shower-inputs'
FOCUS={'z':('0_6','10_56'),'wpj':('0_10','jj30')}
LABEL={('z','0_6'):r'$Z$   $p_\mathrm{T} < 6$ GeV',
       ('z','10_56'):r'$Z$   $10 \leq p_\mathrm{T} < 56$ GeV',
       ('wpj','0_10'):r'$W^+j$   $d_2 < 10$ GeV',
       ('wpj','jj30'):r'$W^+j$   at least two jets above 30 GeV'}
MOM=DATA/'first_inputs_moments.csv'
DIGITS=tuple(format(i,'03b') for i in range(8))
def near(x,y):
    require(math.isclose(float(x),float(y),rel_tol=2.e-9,abs_tol=5.e-10),x,y)

def load(archive,interim):
    sys.path.insert(0,str(archive/'dashboard'))
    import factorial_results as f
    path=archive/'studies/inputs-factorial'/('snapshot-z' if interim else 'paired')
    result,raw=f.read(path,archive)
    processes=('z',) if interim else ('z','wpj')
    moments=[r for k in processes for r in read(path/k/'moments.csv') if r['region'] in FOCUS[k]]
    require(len(moments)==8*len(processes),'coverage')
    overview,cells=assemble(moments)
    for entry in overview:
        k,g,u=[entry[x] for x in ('process','region','units')]
        def same(r):return (r['process'],r['region'],r['units'])==(k,g,u)
        old,=[r for r in result if same(r)]
        for key in set(entry)-{'process','region','units'}:near(entry[key],old[key])
        for r in filter(same,cells):
            ha=r['HA']
            for p in '01':
                corner,=[x for x in raw['corners'] if same(x) and x['HAP']==ha+p]
                near(r['shift_'+p],100*(float(corner['ratio'])-1))
                near(r['error_'+p],100*float(corner['se']))
            term,=[x for x in raw['components'] if same(x) and x['component']=='P_at_'+ha]
            near(r['diff'],term['value_pp']);near(r['error'],term['se_pp'])
            resp,=[x for x in raw['response'] if same(x) and x['H']+x['A']==ha]
            for m in ('df','rb'):
                near(r[m+'_response'],resp[m+'_shift_pct'])
                near(r[m+'_error'],resp[m+'_shift_se_pct'])
    write(MOM,moments)
def measured(q,unit):
    n=int(q['n']);s=int(q['net']);j=float(q['J']);dj=float(q['dJ'])
    require(n=={'z':100000,'wpj':50000}[q['process']] and 0<s<=n and (n-s)%2==0 and 0<dj<j)
    keys=[i[1:] for i in DIGITS[:4]]
    u=np.array([int(q['sum_'+i]) for i in keys],float)
    t=np.array([[int(q['both_'+i+'_'+l]) for l in keys] for i in keys],float)
    h=t.diagonal()
    require(np.all(t==t.T) and np.all(t>=0) and np.all(t<=h) and np.all(h<=n) and np.all(abs(u)<=h))
    require(np.all((h-u)%2==0) and np.all(h-u<=n-s) and np.all(h+u<=n+s))
    if unit=='pb':
        r=j*u/n;v=j**2*(t-np.outer(u,u)/n)/(n*(n-1))+np.outer(u,u)*(dj/n)**2
    else:
        r=u/s
        v=(t-np.outer(r,h)-np.outer(h,r)+n*np.outer(r,r))*n/((n-1)*s*s)
    require(np.min(np.linalg.eigvalsh(v))>=-1.e-12 and np.all(r>5*np.sqrt(v.diagonal())),'statistics')
    return r,v
def permutation_weights():
    a=np.zeros((3,8))
    for order in itertools.permutations(range(3)):
        z=0
        for k in order:
            x=z|(4>>k);a[k,z]-=1./6;a[k,x]+=1./6;z=x
    np.testing.assert_allclose(a.sum(axis=0),[-1,0,0,0,0,0,0,1],atol=1.e-14)
    return a
def assemble(moments):
    procs=tuple(dict.fromkeys(r['process'] for r in moments))
    require(procs in (('z',),('z','wpj')) and len(moments)==8*len(procs),'processes')
    w=permutation_weights()
    out=[];cells=[]
    for k in procs:
        for g,unit in itertools.product(FOCUS[k],('pb','fraction')):
            parent=dict(process=k,region=g,units=unit)
            d={};c={}
            for m in ('df','rb'):
                d[m]=np.zeros(8);c[m]=np.zeros((8,8))
                for h,sl in enumerate((slice(4),slice(4,8))):
                    r,=[r for r in moments if (r['process'],r['region'],r['method'],r['h'])==(k,g,m,str(h))]
                    d[m][sl],c[m][sl,sl]=measured(r,unit)
            ratio=d['rb']/d['df']
            cov=(c['rb']+np.outer(ratio,ratio)*c['df'])/np.outer(d['df'],d['df'])
            require(np.min(np.linalg.eigvalsh(cov))>=-1.e-12,'ratio covariance')
            shift=100*(ratio-1);err=100*np.sqrt(cov.diagonal())
            def contrast(coef):return float(coef@shift),float(100*np.sqrt(max(0.,coef@cov@coef)))
            base=dict(parent)
            for i in (0,7):
                key='shift_'+DIGITS[i]+'_pct';base[key]=shift[i];base[key+'_se']=err[i]
            for key,coef in zip(('total','average_H','average_A','average_P'),(np.eye(8)[7]-np.eye(8)[0],*w)):
                base[key+'_pp'],base[key+'_pp_se']=contrast(coef)
            near(base['total_pp'],sum(base['average_'+p+'_pp'] for p in 'HAP'))
            out.append(base)
            for i in (0,2,4,6):
                diff,error=contrast(np.eye(8)[i+1]-np.eye(8)[i])
                r=dict(parent,HA=DIGITS[i][:2],shift_0=shift[i],error_0=err[i],shift_1=shift[i+1],
                       error_1=err[i+1],diff=diff,error=error)
                for m in ('df','rb'):
                    q=d[m][i+1]/d[m][i]
                    b=np.array([-q,1.])
                    r[m+'_response']=100*(q-1)
                    r[m+'_error']=100*np.sqrt(b@c[m][i:i+2,i:i+2]@b)/d[m][i]
                near((1+r['shift_0']/100)*(1+r['rb_response']/100)/(1+r['df_response']/100),1+r['shift_1']/100)
                cells.append(r)
    return out,cells
def figure(cells):
    groups=[(k,g) for k,v in FOCUS.items() for g in v if any(r['process']==k for r in cells)]
    rows=len(groups)//2
    fig,axs=plt.subplots(rows,2,squeeze=False,figsize=(7.15,.75+rows*1.93))
    fig.subplots_adjust(left=.077,right=.977,bottom=.49/(.75+rows*1.93),
                        top=1-.32/(.75+rows*1.93),wspace=.21,hspace=.66)
    for j,((k,g),ax) in enumerate(zip(groups,axs.flat)):
        grp=[r for r in cells if (r['process'],r['region'],r['units'])==(k,g,'pb')]
        require(len(grp)==4,'pairs')
        ax.axvline(0.,lw=1.15,color=MID,zorder=-2)
        ax.grid(axis='x')
        for i,r in enumerate(grp):
            ax.plot([r['shift_0'],r['shift_1']],[3-i+.119,3-i-.119],lw=.95,color='#becdd0',zorder=-1)
        for idx,(color,marker,delta,name) in enumerate(((BLUE,'o',.119,'Shower PDF 13'),(RUST,'s',-.119,'Shower PDF 15'))):
            ax.errorbar([r['shift_'+str(idx)] for r in grp],np.arange(3,-1,-1)+delta,
                        xerr=[r['error_'+str(idx)] for r in grp],color=color,fmt=marker,
                        markersize=4.25,capsize=2.4,elinewidth=1.1,label=name)
        ax.set_yticks([3,2,1,0],[r['HA'] for r in grp]);ax.set_ylim(-.48,3.48)
        if j%2==0:ax.set_ylabel('H A',rotation=0,ha='right',va='center',labelpad=2)
        ax.set_title(LABEL[k,g],pad=6,fontsize=9)
        ax.tick_params(axis='x',pad=3)
        ax.margins(x=.10)
    handles,labels=axs[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,ncol=2,loc='lower right',columnspacing=1.,fontsize=8.25,handlelength=1.9)
    fig.text(.078,.05/(.75+rows*1.93),r'$100\,(\sigma_{\Delta_r,32+\mathrm{KL}}/\sigma_{\Delta,4}-1)$  in each region (%)',
             ha='left',va='bottom',fontsize=8.5,color=INK)
    save(fig,'first_inputs')
def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive',type=Path);ap.add_argument('--interim',action='store_true')
    o=ap.parse_args()
    if o.archive:load(o.archive.resolve(),o.interim)
    base,cells=assemble(read(MOM))
    write(DATA/'first_input_effects.csv',base);write(DATA/'first_inputs_pdf.csv',cells);figure(cells)
    for r in base:
        if r['units']=='pb':print(r['process'],r['region'],*(round(float(v),4) for v in list(r.values())[3:]))
if __name__=='__main__':main()

#!/usr/bin/env python3
"""Recompute W+ FxFx predictions from the aggregate event and overlap counts.

Without arguments read data/first_fx_{rates,bins,pairs,cost,support}.csv beside the
note. With --archive PATH validate the underlying release and cross-check
all central values and correlated errors against its independent estimator.
No raw hard event, shower trace or private path is included in the figures.
"""
from pathlib import Path
import argparse,hashlib,math,itertools,json,sys,re,struct
from collections import defaultdict
from first_folding import DATA,INK,GREEN,BLUE,MID,LIGHT,RUST,read,write,save,np,plt,mpl,require
mpl.rcParams['svg.hashsalt']='MadGraph7-W-FxFx'
METHODS=('df','rb')
NAMES={'df':'Folded Δ','rb':'Δr + KL'}
SHADES={'df':BLUE,'rb':GREEN}
CUTS=(20,30,45)
NOM=30
PARTS=(0,1,2)
COUNT=(100000,50000,16000)
OBS=('w_pt','w_y','nj','nj30','nj50','j1_pt','j2_pt','j3_pt','sqrt_d01','sqrt_d12','sqrt_d23')
FORMAT={
    'rates':('rates','method njets cut_GeV sha256 seed shower_seed events positive negative accepted accepted_positive accepted_negative process_veto parton_veto lost I_pb dI_pb J_pb dJ_pb'),
    'bins':('histograms','method njets cut_GeV observable bin flow low high positive negative'),
    'pairs':('paired','method njets cut_a cut_b observable bin both_positive both_negative'),
    'cost':('profile','method njets sha256 folds mint0_cpu_s mint1_cpu_s mint2_cpu_s mint_cpu_s'),
    'support':('support','method njets cut_GeV kind support flavours weak outcome events positive negative zero'),
}
def same(a,b,*why):
    require(np.allclose(a,b,rtol=2.e-9,atol=4.e-8),a,b,*why)
def take(root):
    return {key:[{col:r[col] for col in cols.split()} for r in read(root/'data'/(file+'.csv'))]
            for key,(file,cols) in FORMAT.items()}
def file(name):return DATA/('first_fx_'+name+'.csv')
def signed(pair):return int(pair[0])-int(pair[1])
def unique(rows,make):
    out={make(r):r for r in rows}
    require(len(out)==len(rows),'duplicate inputs')
    return out
def counts(r,prefix=''):
    out=tuple(int(r[prefix+x]) for x in ('positive','negative'))
    require(min(out)>=0,'sign counts')
    return out

class Exposure:
    """One hard file. Each efficiency uses the original hard-event denominator."""
    def __init__(self,data,m,n,physical):
        self.m=m;self.n=n
        def selected(key):return [r for r in data[key] if (r['method'],int(r['njets']))==(m,n)]
        self.r=unique(selected('rates'),lambda r:int(r['cut_GeV']))
        require(set(self.r)==set(CUTS))
        c,=selected('cost')
        r=self.r[NOM];self.sha=r['sha256'];self.N=int(r['events'])
        self.J=float(r['J_pb']);self.dJ=float(r['dJ_pb'])
        self.integral=float(r['I_pb']);self.uncertainty=float(r['dI_pb'])
        self.cpu=float(c['mint_cpu_s']);self.fold=c['folds'];self.seed=int(r['seed'])
        require(c['sha256']==self.sha and re.fullmatch('[a-f0-9]{64}',self.sha))
        require(self.N>1 and self.J>0 and self.cpu>0 and self.dJ>=0 and self.uncertainty>=0 and abs(self.integral)<=self.J)
        same(self.cpu,sum(float(c[f'mint{i}_cpu_s']) for i in PARTS))
        if physical:
            require(self.N==COUNT[n],'incomplete hard file')
            require(self.fold==('4 4 2' if m=='rb' else '2 2 1'),'wrong physical folding',m,n)
        require(self.fold in (('4 4 2','4 4 4','8 4 4','8 8 4') if m=='rb' else ('2 2 1',)),'fold')
        self.before=counts(r)
        self.samples={};self.profile={};self.joint={}
        for q,line in self.r.items():
            for key in ('sha256','seed','events','positive','negative','I_pb','J_pb','dI_pb','dJ_pb'):
                require(r[key]==line[key],'changed input across scales')
            if physical:
                label=f'{self.sha}|qcut={q}'
                random_seed=1+int(hashlib.sha256(label.encode('ascii')).hexdigest()[:14],16)%900000000
                require(int(line['shower_seed'])==random_seed,'shower seed disagrees with compressed input and scale',m,n,q)
            keep=counts(line,'accepted_')
            require(sum(self.before)==self.N and sum(keep)==int(line['accepted']) and
                sum(keep)+int(line['process_veto'])+int(line['parton_veto'])==self.N and int(line['lost'])==0)
            require(all(a<=b for a,b in zip(keep,self.before)))
            self.samples[q,'inclusive',0]=keep
        for row in selected('bins'):
            q=int(row['cut_GeV']);name=row['observable'];b=int(row['bin'])
            require(q in CUTS and name in OBS and (q,name,b) not in self.samples,'unexpected or repeated bin')
            d=tuple(row[x] for x in ('flow','low','high'))
            require(d[0] in ('bin','underflow','overflow','missing') and self.profile.setdefault((name,b),d)==d)
            self.samples[q,name,b]=counts(row)
        for obs in OBS:
            edges=[(i,d) for (name,i),d in self.profile.items() if name==obs]
            ordered=sorted(edges)
            require([i for i,_ in ordered]==list(range(len(ordered))) and
               [d[0] for _,d in ordered]==['underflow']+['bin']*(len(ordered)-3)+['overflow','missing'])
            good=[d for _,d in ordered if d[0]=='bin']
            require(all(float(d[1])<float(d[2]) for d in good) and all(i[2]==j[1] for i,j in zip(good,good[1:])))
            for q in CUTS:
                actual=tuple(sum(self.samples[q,obs,b][i] for b,_ in ordered) for i in (0,1))
                require(actual==self.samples[q,'inclusive',0],'flows',obs)
        for row in selected('pairs'):
            a,b=int(row['cut_a']),int(row['cut_b'])
            obs,i=row['observable'],int(row['bin'])
            key=(a,b,obs,i)
            require(a in CUTS and b in CUTS and b>a and key not in self.joint,'overlap')
            pair=counts(row,'both_')
            for t in (0,1):
                lo=self.samples[a,obs,i][t];hi=self.samples[b,obs,i][t]
                require(max(0,lo+hi-self.before[t])<=pair[t]<=min(lo,hi),'impossible overlap')
            self.joint[key]=pair
        require(len(self.joint)==3*(1+len(self.profile)),'all cut pairs')

    def moments(self,obs,i):
        # Signed counts C, unsigned overlap H. All rejections enter as zeros.
        cells=[self.samples[q,obs,i] for q in CUTS]
        c=np.array([signed(t) for t in cells],float)
        h=np.diag(np.array([sum(t) for t in cells],float))
        for j,k in itertools.combinations(range(3),2):
            h[j,k]=h[k,j]=sum(self.joint[CUTS[j],CUTS[k],obs,i])
        N=self.N
        cov=(self.J/N)**2*(N*h-np.outer(c,c))/(N-1)
        require(np.linalg.eigvalsh(cov)[0]>=-1.e-10*max(1.,np.max(cov)),'nonphysical covariance')
        return self.J*c/N,cov,(self.dJ/N)**2*np.outer(c,c),h.diagonal().astype(int)

def sign_stats(inputs,q=None):
    # The sign classes are mutually exclusive at fixed cut. Keep their
    # multinomial covariance and the common scale error in each file.
    pos=neg=0.;ev=np.zeros((2,2));integ=ev.copy();tot=0.;raw_neg=raw_count=0
    for src in inputs:
        pair=src.before if q is None else src.samples[q,'inclusive',0]
        c=np.array(pair,float)
        rate=src.J*c/src.N
        pos+=rate[0];neg+=rate[1]
        ev+=(src.J/src.N)**2*(src.N*np.diag(c)-np.outer(c,c))/(src.N-1)
        integ+=np.outer(c,c)*(src.dJ/src.N)**2
        tot+=sum(pair)*(src.J/src.N)**2
        raw_neg+=pair[1];raw_count+=sum(pair)
    require(pos+neg>0,'empty sample')
    e=np.array([1.,-1.]);a=np.ones(2)
    d=100.*np.array([-neg,pos])/(pos+neg)**2
    def sd(g,v):
        return math.sqrt(max(0.,float(g@v@g)))
    out=dict(entries=raw_count,negative=raw_neg,signed_pb=pos-neg,abs_pb=pos+neg,
             negative_pct=100*neg/(pos+neg),effective=(pos-neg)**2/tot)
    for key,grad in [('signed',e),('abs',a),('negative',d)]:
        out[key+'_event']=sd(grad,ev);out[key+'_norm']=sd(grad,integ)
        out[key+'_se']=sd(grad,ev+integ)
    # The count fraction uses unit weight, without re-sampling hard multiplicities.
    # Reuse the same positive and negative counts for the covariance of both ratios.
    raw=100.*np.array([-raw_neg,raw_count-raw_neg])/raw_count**2
    covariance=variance=0.
    for src in inputs:
        c=np.array(src.before if q is None else src.samples[q,'inclusive',0],float)
        cv=(src.N*np.diag(c)-np.outer(c,c))/(src.N-1)
        variance+=float(raw@cv@raw)
        covariance+=(src.J/src.N)*float(raw@cv@d)
    out['count_pct']=100.*raw_neg/raw_count
    out['count_se']=math.sqrt(max(0.,variance))
    out['fraction_covariance']=covariance
    out['count_minus_mass']=out['count_pct']-out['negative_pct']
    out['count_minus_mass_se']=math.sqrt(max(0.,variance+out['negative_se']**2-2*covariance))
    if len(inputs)==1:
        require(abs(out['count_minus_mass'])<1e-11 and out['count_minus_mass_se']<1.e-6,'one multiplicity')
    return out

def correlated(v,q):
    mu,ev,norm,entries=v;i=CUTS.index(q);j=CUTS.index(NOM)
    w=np.eye(3)[i]-np.eye(3)[j]
    def sd(g,c):return math.sqrt(max(0.,float(g@c@g)))
    out=dict(entries=int(entries[i]),rate_pb=mu[i],event_se=math.sqrt(max(0.,ev[i,i])),
             norm_se=math.sqrt(max(0.,norm[i,i])),se=math.sqrt(max(0.,ev[i,i]+norm[i,i])),
             cut_move_pb=mu[i]-mu[j],cut_event=sd(w,ev),cut_norm=sd(w,norm),cut_se=sd(w,ev+norm))
    if mu[j]!=0.:
        h=(np.eye(3)[i]-mu[i]/mu[j]*np.eye(3)[j])/mu[j]
        out.update(cut_ratio=mu[i]/mu[j],cut_ratio_event=sd(h,ev),cut_ratio_norm=sd(h,norm))
    else:out.update(cut_ratio='',cut_ratio_event='',cut_ratio_norm='')
    return out


def boundary(data,view=None):
    """Check every flavour partition and count the twelve extra assignments once."""
    inputs=unique(data['support'],lambda r:(r['method'],int(r['njets']),int(r['cut_GeV']),
                                           r['kind'],r['support'],r['weak'],r['outcome']))
    rows=unique(data['rates'],lambda r:(r['method'],int(r['njets']),int(r['cut_GeV'])))
    outcomes=('accepted','parton_veto','process_veto','lost')
    table=[]
    invariant={}
    for m,n,q in itertools.product(METHODS,PARTS,CUTS):
        sel=rows[m,n,q]
        ledger=defaultdict(int)
        for kind in (('S','H') if m=='df' else ('S0','W','F')):
            if kind in ('S','S0'):
                allowed=({'base':4},{'common':12},{'common':102,'born_only':12})[n]
            else:
                allowed=({'common':12},{'common':102},{'highest_real':186})[n]
            for support,w in itertools.product(allowed,('none','mixed','all')):
                series=[]
                for status in outcomes:
                    r=inputs.pop((m,n,q,kind,support,w,status))
                    p,h=counts(r)
                    require(min(p,h)>=0 and int(r['zero'])==0 and int(r['events'])==p+h)
                    require(int(r['flavours'])==allowed[support])
                    series.append((p,h))
                    ledger[status]+=p+h
                    for k,v in (('positive',p),('negative',h)):
                        ledger[k]+=v
                        if status=='accepted':ledger['accepted_'+k]+=v
                        if support=='born_only':
                            ledger[0,k]+=v
                            if status=='accepted':ledger[q,k]+=v
                key=m,n,kind,support,w
                both=tuple(map(sum,zip(*series)))
                require(invariant.setdefault(key,both)==both,'hard support changed',key,q)
        for k in (*outcomes,'positive','negative','accepted_positive','accepted_negative'):
            require(ledger[k]==int(sel[k]),'support ledger',m,n,q,k)
        if n!=2:continue
        N=int(sel['events'])
        J,dJ=map(float,(sel['J_pb'],sel['dJ_pb']))
        for cut in ((0,q) if q==NOM else (q,)):
            p,h=ledger[cut,'positive'],ledger[cut,'negative']
            mean=(p-h)/N
            stat=J*math.sqrt(max(0.,(p+h)-N*mean**2)/(N*(N-1)))
            integ=dJ*abs(mean)
            if view:
                v=view['totals'][str(q)][m]['born_only']
                key='post' if cut else 'pre'
                same(v[key],(J*mean,stat,integ))
                require((v[key+'_events'],v[key+'_negative'])==(p+h,h))
            table.append(dict(method=m,cut=cut,positive=p,negative=h,N=N,
                              signed_pb=J*mean,se_pb=math.hypot(stat,integ) if p+h else ''))
    require(not inputs and len(table)==8,'unexpected support')
    return table


def compute(data,physical=True,view=None):
    for t in data.values():
        require({(r['method'],int(r['njets'])) for r in t}==set(itertools.product(METHODS,PARTS)),'hard files')
    src={m:[Exposure(data,m,n,physical) for n in PARTS] for m in METHODS}
    common=src['df'][0].profile
    flat=[c for v in src.values() for c in v]
    require(all(p.profile==common for p in flat),'bins')
    require(len({p.fold for p in src['rb']})==1,'one selection')
    require(len({p.sha for p in flat})==len({p.seed for p in flat})==6)
    require(len(set(r['shower_seed'] for r in data['rates']))==18)
    total=[];spectrum=[];ratios=[]
    for m in METHODS:
        for j in (*PARTS,'all'):
            c=src[m] if j=='all' else [src[m][j]]
            cpu=math.fsum(t.cpu for t in c)
            for q in (0,*CUTS):
                row=sign_stats(c,q or None)
                out=dict(method=m,njets=j,cut=q,fold=c[0].fold,N=sum(t.N for t in c),
                    cpu=cpu,per_eff=cpu/row['effective'] if row['effective']>0 else '',I_pb=sum(t.integral for t in c),
                    dI_pb=math.hypot(*(t.uncertainty for t in c)),**row)
                total.append(out)
                if view:
                    v=view['totals'][str(q or NOM)][m]
                    if j!='all':v=v['slices'][j]
                    prefix='post' if q else 'pre'
                    for var,key in [('signed',prefix),('abs',prefix+'_abs'),('negative',prefix+'_neg_pct')]:
                        y=var+('_pct' if var=='negative' else '_pb')
                        same(v[key],[out[y],out[var+'_event'],out[var+'_norm']],m,j,q,var)
                    if q:same(v['effective'],out['effective'],m,j,q)
    archive={} if view is None else {v['key']:v['bins'] for v in view['observables']}
    for (name,b),meta in sorted({**common,('inclusive',0):('all','','')}.items()):
        d={}
        for m in METHODS:
            z=[sample.moments(name,b) for sample in src[m]]
            v=tuple(np.add.reduce(u) for u in zip(*z,strict=True))
            for q in CUTS:
                rec=correlated(v,q)
                if name=='inclusive':
                    u,=[t for t in total if (t['method'],t['cut'],t['njets'])==(m,q,'all')]
                    same([u['signed_pb'],u['signed_event'],u['signed_norm']],
                         [rec['rate_pb'],rec['event_se'],rec['norm_se']])
                if view:
                    case=view['totals'][str(q)] if name=='inclusive' else archive[name][b]['scales'][str(q)]
                    saved=case[m]
                    same(saved['total'],[rec['rate_pb'],rec['event_se'],rec['norm_se']])
                    same(saved['cut_difference'],[rec['cut_move_pb'],rec['cut_event'],rec['cut_norm']])
                    if rec['cut_ratio']!='':same(saved['cut_ratio'],[rec['cut_ratio'],rec['cut_ratio_event'],rec['cut_ratio_norm']])
                    else:require(saved['cut_ratio'] is None,'zero ratio')
                d[m,q]=rec
                spectrum.append(dict(method=m,cut=q,obs=name,bin=b,flow=meta[0],lo=meta[1],hi=meta[2],**rec))
        for q in CUTS:
            a,h=d['rb',q],d['df',q]
            x,y=a['rate_pb'],h['rate_pb']
            delta=x-y;u=math.hypot(a['se'],h['se'])
            if y:
                ratio=x/y
                se=math.hypot(a['se'],ratio*h['se'])/abs(y)
            else:ratio=se=''
            if view:
                case=view['totals'][str(q)] if name=='inclusive' else archive[name][b]['scales'][str(q)]
                cmp=case['comparison']
                same([delta,u],[cmp['difference'][0],math.hypot(*cmp['difference'][1:])])
                if y:same([ratio,se],[cmp['ratio'][0],math.hypot(*cmp['ratio'][1:])])
                else:require(cmp['ratio'] is None,'empty reference')
            ok=(min(a['entries'],h['entries'])>=20 and y>2.*h['se'] and u>0)
            ratios.append(dict(cut=q,obs=name,bin=b,flow=meta[0],lo=meta[1],hi=meta[2],tested=int(ok),
                delta=delta,se=u,ratio=ratio,ratio_se=se))
    return dict(totals=total,spectra=spectrum,ratios=ratios,boundary=boundary(data,view))


def spectra(calc,names,stem):
    from matplotlib.ticker import FuncFormatter,MaxNLocator
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    labels={'w_pt':r'$p_{\mathrm{T}}(W^+)$', 'sqrt_d01':r'$\sqrt{d_{01}}$',
            'sqrt_d12':r'$\sqrt{d_{12}}$','sqrt_d23':r'$\sqrt{d_{23}}$'}
    labels.update(w_y=r'$y(W^+)$', **{f'j{i}_pt':r'$p_{\mathrm{T}}(j_'+str(i)+')$' for i in (1,2,3)})
    labels.update({key:f'Jets above {pt} GeV' for key,pt in [('nj',20),('nj30',30),('nj50',50)]})
    curves={(r['obs'],r['method'],r['cut'],r['bin']):r for r in calc['spectra']}
    fig,axes=plt.subplots(2,len(names),figsize=(7.2,3.91),sharex='col',gridspec_kw={'height_ratios':[2.05,1]})
    fig.subplots_adjust(left=.107,right=.982,bottom=.132,top=.85,hspace=.085,wspace=.45 if len(names)==3 else .32)
    for col,name in enumerate(names):
        top,ratio=axes[:,col]
        count=name.startswith('nj')
        dimensional=not count and name!='w_y'
        data={q:[r for r in calc['ratios'] if r['obs']==name and r['cut']==q and
                 (r['flow']=='bin' or (count and r['flow']=='overflow'))] for q in CUTS}
        nominal=data[NOM]
        edges=np.array([float(nominal[0]['lo'])]+[float(z['hi']) if z['flow']=='bin' else 3.5 for z in nominal])
        widths=np.diff(edges)
        centres=edges[:-1]+.5*widths
        limits=np.zeros_like(widths)
        for j,m in enumerate(METHODS):
            color=SHADES[m]
            def values(column,q):
                return np.array([curves[name,m,q,b['bin']][column] for b in nominal])/widths
            allcuts=np.array([values('rate_pb',q) for q in CUTS])
            y=values('rate_pb',NOM);dy=values('se',NOM)
            top.stairs(allcuts.max(0),edges,baseline=allcuts.min(0),fill=True,lw=0.,color=color,alpha=.15,zorder=1)
            top.stairs(y,edges,baseline=None,lw=1.2,color=color,zorder=3)
            top.errorbar(centres+(j-.5)*.17*widths,y,yerr=dy,color=color,fmt='o' if j==0 else 'D',
                         ms=2.55,lw=.8,markeredgecolor='white',mew=.35,zorder=4)
            limits=np.maximum(limits,np.maximum(abs(y)+dy,np.max(abs(allcuts),axis=0)))
        top.set_title(labels[name],pad=4,fontsize=10.4)
        upper=float(limits.max())
        if upper>0.:
            knee=10.**math.floor(math.log10(upper)-2.)
            top.set_yscale('asinh',linear_width=knee)
            top.yaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
        if not count or col==0:
            top.set_ylabel('pb / GeV' if dimensional else ('pb' if count else 'pb per unit rapidity'),labelpad=3,fontsize=8.5)
        r=np.array([[z['ratio'] if z['tested'] else np.nan for z in data[q]] for q in CUTS],float)
        dy=np.array([b['ratio_se'] if b['tested'] else np.nan for b in nominal],float)
        valid=np.isfinite(r[1])
        complete=np.all(np.isfinite(r),axis=0)
        if np.any(complete):
            ratio.bar(centres[complete],np.ptp(r[:,complete],axis=0),bottom=np.min(r[:,complete],axis=0),
                      width=widths[complete],color=GREEN,alpha=.17,lw=0.)
        ratio.axhline(1.,color=MID,lw=.95,zorder=1)
        if np.any(valid):
            ratio.errorbar(centres[valid],r[1,valid],yerr=dy[valid],fmt='D',ms=2.65,color=GREEN,lw=.8)
        else:ratio.text(.5,.75,'No resolved ratios',transform=ratio.transAxes,ha='center',size=8)
        if not count or col==0:ratio.set_ylabel('Δr / Δ',fontsize=8.4)
        ratio.yaxis.set_major_locator(MaxNLocator(nbins=3,min_n_ticks=3))
        ratio.set_xlabel('Jet multiplicity' if count else labels[name]+(' [GeV]' if dimensional else ''),labelpad=1.5,fontsize=8.65)
        for ax in (top,ratio):
            if count:ax.set_xticks([0,1,2,3],['0','1','2','≥ 3'])
            elif name=='w_y':ax.set_xticks(range(-5,6))
            else:
                ax.set_xscale('asinh',linear_width=15)
                ax.set_xticks([0,10,20,40,80,150,300,500])
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v,_:f'{v:g}'))
            ax.set_xlim(edges[0],edges[-1])
            ax.tick_params(axis='both',labelsize=7.7)
            ax.minorticks_off()
            ax.grid(axis='y',color=LIGHT)
    handles=[Line2D([],[],lw=1.4,marker=mark,color=SHADES[m],markersize=3.7,label=NAMES[m])
             for m,mark in zip(METHODS,['o','D'])]
    handles.append(Patch(facecolor=GREEN,alpha=.17,label='Range of the three merging scales'))
    fig.legend(handles=handles,ncol=3,loc='upper center',columnspacing=1.8,fontsize=8.45)
    save(fig,stem)

def accepted(calc):
    from matplotlib.ticker import MaxNLocator,FuncFormatter
    spectra=calc['spectra']
    fig,axes=plt.subplots(1,2,figsize=(7.2,2.64))
    fig.subplots_adjust(top=.78,left=.120,bottom=.2,right=.985,wspace=.43)
    for i,m in enumerate(METHODS):
        color=SHADES[m];mark='o' if m=='df' else 'D'
        for j,(ax,obs) in enumerate(zip(axes,('inclusive','nj30'))):
            if not j:
                values=[r for r in calc['totals'] if r['njets']=='all' and r['method']==m and r['cut'] in CUTS]
                x=np.array(CUTS)+.67*(i-.5)
                y=[r['signed_pb']/1000 for r in values]
                dy=[r['signed_se']/1000 for r in values]
            else:
                values=[r for r in spectra if r['obs']==obs and r['method']==m and r['cut']==NOM and r['flow'] in ('bin','overflow')]
                require(len(values)==4,'jet counts')
                x=np.arange(4)+.17*(i-.5)
                y=[r['rate_pb']/1000 for r in values];dy=[r['se']/1000 for r in values]
            ax.errorbar(x,y,yerr=dy,fmt=mark,color=color,label=NAMES[m],markersize=4,lw=1.15,capsize=2,zorder=2)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=5,min_n_ticks=3))
            ax.grid(axis='y',color=LIGHT)
            ax.set_ylabel('Cross section [nb]',labelpad=3,fontsize=8.45)
    axes[0].set_title('Merged inclusive rate',fontsize=9.6)
    axes[0].set_xticks(CUTS);axes[0].set_xlim(15,50);axes[0].set_xlabel('Merging scale [GeV]',fontsize=8.65)
    axes[1].set_title('Jet multiplicity at 30 GeV',fontsize=9.6)
    axes[1].set_xticks(range(4),['0','1','2','≥ 3']);axes[1].set_xlabel('Number of jets',fontsize=8.65)
    axes[1].set_xlim(-.46,3.46)
    fig.legend(*axes[0].get_legend_handles_labels(),loc="upper center",ncol=2,fontsize=8.4,bbox_to_anchor=(.5,1.01))
    save(fig,'first_fx_accepted')
def figures(calc):
    accepted(calc)
    spectra(calc,('w_pt','sqrt_d01'),'first_fx_recoil')
    spectra(calc,('sqrt_d12','sqrt_d23'),'first_fx_multijet')
    spectra(calc,('w_y','j1_pt'),'first_fx_leading')
    spectra(calc,('j2_pt','j3_pt'),'first_fx_subleading')
    spectra(calc,('nj','nj30','nj50'),'first_fx_counts')

def refresh(archive):
    # The full record hashes, merged settings and sign comparisons have
    # separate release checks. Recheck their ties before an archive refresh.
    study=archive/'studies/fxfx'
    fingerprint=hashlib.sha256((study/'MANIFEST.sha256').read_bytes()).hexdigest()
    review=json.loads((study/'review.json').read_bytes())
    require(review.get('manifest')==fingerprint and review['inputs']==6 and review['streams']==18,'review')
    pins={f:h for h,f in (r.split('  ',1) for r in (study/'MANIFEST.sha256').read_text().splitlines())}
    require(len(pins)==len((study/'MANIFEST.sha256').read_text().splitlines()))
    for f,h in pins.items():
        p=study/f
        require(p.resolve().is_relative_to(study) and not p.is_symlink() and hashlib.sha256(p.read_bytes()).hexdigest()==h,f)
    for f in ('settings','profile','rates','histograms','paired','support'):require('data/'+f+'.csv' in pins,f)
    settings=read(study/'data/settings.csv')
    require(len(settings)==6)
    d=take(study)
    require({(c['method'],int(c['njets'])) for c in settings}==set(itertools.product(METHODS,PARTS)))
    for cfg in settings:
        n=int(cfg['njets'])
        f='records/wp'+'j'*n+'/'+cfg['method']+'/generation_grids.json'
        require(f in pins,'missing joint grid',f)
        meta=json.loads((study/f).read_bytes())
        stamp=meta['markers'][-1]
        require(stamp[:2]==['IDE','19'] and
                list(map(int,stamp[2:]))==[3,int(cfg['mode']),n,*struct.unpack("<ii",struct.pack("<d",10.))]
                and meta['settings']['fxfx_version']==3,'weak-jet support',f)
        row,=[r for r in d['cost'] if all(r[k]==cfg[k] for k in ('method','njets'))]
        require(row['sha256']==cfg['sha256'] and row['folds']==cfg['folding'] and
                (int(cfg['kl_sum']),int(cfg['mode']))==((1,3) if cfg['method']=='rb' else (0,0)))
    return d,json.loads((study/'display.json').read_bytes())

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive',type=Path)
    root=parser.parse_args().archive
    if root:d,view=refresh(root.resolve())
    else:d,view={k:read(file(k)) for k in FORMAT},None
    stats=compute(d,True,view)
    if root:
        for k,values in d.items():write(file(k),values)
    for k,values in stats.items():write(file(k),values)
    figures(stats)
    print('6 hard files and 18 showers checked.',len(stats['spectra']),'merged bin estimates.')
if __name__=='__main__':main()

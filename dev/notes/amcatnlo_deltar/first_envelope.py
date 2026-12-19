#!/usr/bin/env python3
"""Same-proposal envelope comparison and independent-stream check for W+j.

Use --archive to verify the independent production inputs before reducing
them. Otherwise use the published per-channel moments. A channel's quota
is held fixed at the production value for the paired comparison.
"""
import argparse,sys,json,math
from pathlib import Path
from first_campaign import close,unique
from first_folding import plt,mpl,np,read,write,DATA,save,require,BLUE,GREEN,RUST,INK,MID
mpl.rcParams['svg.hashsalt']='MG7-bound-W-plus-jet'
TAG=('nominal','fresh')
SAMPLES=DATA/'first_envelope_moments.csv'
RESULT=DATA/'first_envelope.csv'
def collect(root,label):
    v=json.loads((root/(label+'.json')).read_bytes())
    require(v['factor']==(2 if label=='nominal' else 8))
    for name,cell in sorted(v['channels'].items()):
        row=dict(stream=label,channel=name)
        row.update({f:cell[f] for f in ('nominal','accepted','negative','n','at2','at8','over')})
        for i,mean in enumerate(cell['mean']):
            row[f'x{i}']=mean
            for j in range(i+1):
                row[f'C{i}{j}']=cell['scatter'][i][j]
        yield row

def cond(row):
    t=int(row['n'])
    require(t>=2 and int(row['negative'])<=int(row['accepted'])<=t)
    require(0<=int(row['at8'])<=int(row['at2'])<=t)
    require(row['over']==row['at2' if row['stream']=='nominal' else 'at8'])
    c=np.array([[row['C'+str(max(i,j))+str(min(i,j))] for i in range(6)] for j in range(6)],dtype=float)
    x=np.array([float(row['x'+str(i)]) for i in range(6)])
    require(np.isfinite(c).all() and np.isfinite(x).all())
    require(np.linalg.eigvalsh(c).min()>=-1e-10*max(1.,abs(c).max()))
    require(x[0]>=x[2]>=x[4]>0 and x[2]<=1 and x[2]<=4*x[4]+2e-12)
    # The three sign probabilities and the number of draws per hit at
    # factors 2 and 8. Use one five-dimensional vector per channel.
    z=np.r_[x[1::2]/x[::2],1./x[2],1./x[4]]
    require(np.all((z[:3]>=0)&(z[:3]<=1)))
    g=np.zeros((5,6))
    for i in range(3):
        g[i,2*i:2*i+2]=np.array([-z[i],1.])/x[2*i]
    for i in (3,4):g[i,2*i-4]=-z[i]**2
    return z,g@c@g.T/(t*(t-1))

def reduce(records,st):
    r={line['channel']:line for line in records if line['stream']==st}
    require(len(r)==12 and sum(int(t['nominal']) for t in r.values())==50000)
    z=np.zeros(5);c=np.zeros((5,5));pts={}
    for k,t in sorted(r.items()):
        x,b=cond(t);w=int(t['nominal'])/50000
        z+=x*w;c+=b*w*w
        u=np.array([0,-100,100,0,0])*w
        pts[k]=float(u@x),float(np.sqrt(max(0.,u@b@u)))
    row=dict(stream=st,factor=2 if st=='nominal' else 8,
             events=sum(int(t['accepted']) for t in r.values()),trials=sum(int(t['n']) for t in r.values()),
             negative=sum(int(t['negative']) for t in r.values()),over=sum(int(t['over']) for t in r.values()))
    require(row['events']==(50000 if st=='nominal' else 12500))
    row['raw']=100*row['negative']/row['events']
    for key,a in [('pre',[1,0,0]),('e2',[0,1,0]),('e8',[0,0,1]),('delta',[0,-1,1]),
                  ('clip2',[-1,1,0]),('clip8',[-1,0,1])]:
        g=np.r_[a,0,0]*100
        row[key]=float(g@z);row[key+'_se']=float(np.sqrt(max(0.,g@c@g)))
    close(row['delta'],sum(val for val,err in pts.values()))
    close(row['delta_se'],math.sqrt(sum(err*err for val,err in pts.values())))
    row['cost']=float(z[4]/z[3])
    g=np.r_[0,0,0,-row['cost'],1]/z[3]
    row['cost_se']=float(np.sqrt(max(0.,g@c@g)))
    require(1.-1.e-10<=row['cost']<=4.+1.e-10)
    return row,pts

def draw(points):
    fig,ax=plt.subplots(figsize=(7.15,2.68))
    order=sorted(points[0])
    labels=[r'$\bar d g$',r'$\bar d u$',r'$g\bar d$',r'$gu$',r'$u\bar d$',r'$ug$']
    names=['dxg','dxu','gdx','gu','udx','ug']
    require([s.split('_')[1] for s in order]==[s for s in names for i in range(2)],'channel names')
    ax.axhline(0,color=MID,lw=1)
    for j in range(1,6):ax.axvline(2*j-.5,ls=':',color=MID,lw=.65)
    styles=[('o',BLUE,'Production stream'),('s',GREEN,'Independent stream')]
    for j,(marker,col,caption) in enumerate(styles[:len(points)]):
        vals=[points[j][k] for k in order]
        ax.errorbar(np.arange(12)+(.11 if j else -.11),[x*1000 for x,e in vals],yerr=[e*1000 for x,e in vals],
                    ls='none',lw=1.,capsize=2.,marker=marker,color=col,ms=3.75,label=caption)
    ax.set_xticks(np.arange(12),[str(int(k.split('GF')[1].split('.')[0])) for k in order])
    for i,label in enumerate(labels):ax.text(i*2+.5,-.19,label,ha='center',va='top',transform=ax.get_xaxis_transform(),color=INK)
    ax.set_ylabel(r'Contribution ($10^{-3}$ pp)')
    ax.legend(loc='lower center',bbox_to_anchor=(.5,1.005),ncol=2,fontsize=8.8,handletextpad=.36)
    ax.set_ylim(top=ax.get_ylim()[1]*1.08)
    fig.subplots_adjust(left=.104,right=.977,bottom=.235,top=.80)
    save(fig,'first_envelope')

def verify(v,a):
    for key,k in [('pre','pre_pct'),('e2','e2_pct'),('e8','e8_pct'),
                  ('delta','delta_pp'),('clip2','clip2_pp'),('clip8','clip8_pp'),
                  ('cost','factor_trial_ratio')]:
        close(v[key],a[k])
        close(v[key+'_se'],a['trial_ratio_se' if key=='cost' else k.replace('_pp','_se_pp').replace('_pct','_se_pct')])
    for key,k in [('raw','actual_pct'),('negative','actual_negative'),('trials','trials'),('over','over')]:
        close(v[key],a[k])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--archive',type=Path)
    a=p.parse_args().archive
    if a:
        a=a.resolve()
        sys.path.insert(0,str(a/'dashboard'))
        import fresh_results
        root=a/'studies/fresh_bound'
        data=fresh_results.read(root,a)
        samples=[r for k in TAG for r in collect(root,k)]
    else:samples=read(SAMPLES)
    require(len(samples)==len(unique(samples,('stream','channel')))==24)
    left,right=[reduce(samples,k) for k in TAG]
    for key in left[1]:
        require(len({int(r['nominal']) for r in samples if r['channel']==key})==1)
    x,y=left[0],right[0]
    z=(y['delta']-x['delta'])/math.hypot(y['delta_se'],x['delta_se'])
    if a:
        for row,orig in zip((x,y),data['rates'][:2]):verify(row,orig)
        close(z,next(r for r in data['changes'] if r['variable']=='delta_pp')['z'])
        write(SAMPLES,samples)
    print('Independent difference in units of combined error',z)
    write(RESULT,[x,y]);draw([left[1],right[1]])

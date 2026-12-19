"""Audit a fixed massless pair in a merged W+ + 2 parton integration.

The inputs are two four-vectors at one quadrature point. The scan
changes only their relative angle. No shower data enter this check.
"""
import math
from first_folding import DATA,plt,mpl,read,save,require,BLUE,GREEN,RUST,MID,np

mpl.rcParams['svg.hashsalt']='MG7-W-weak-jet-soft-pair'

def audit():
    first,second=read(DATA/'first_fx_null_pair.csv')
    p,q=[tuple(float(a[v]) for v in ('E','px','py','pz')) for a in (first,second)]
    for v in (p,q):
        require(math.isclose(v[0],math.hypot(*v[1:]),rel_tol=1e-13),'leg on shell')
    require(p==(p[0],0,0,-p[0]) and q[3]<0,'CM beam convention')
    chord=math.dist(
                    [a/math.hypot(*p[1:]) for a in p[1:]],
                    [a/math.hypot(*q[1:]) for a in q[1:]])
    r=chord**2/4
    dot=2*p[0]*q[0]*r
    # Cancellation-free light-cone identity for the negative-z beam.
    exact=p[0]*(q[1]**2+q[2]**2)/(q[0]-q[3])
    require(0<dot<1.e-6 and math.isclose(dot,exact,rel_tol=4.e-14))
    require(math.isclose(dot,4.900774607618268e-7,rel_tol=1.e-14),'observed pair')
    scale=float(first['Q_ES'])
    L=math.log(float(first['xi_cut'])**2*(2*p[0])**2/scale**2)
    require(math.isclose(math.log(2*dot/scale**2),-21.607295544103,rel_tol=0.,abs_tol=2.e-12))
    require(math.isclose(finite(L,r),26.61988900469655,rel_tol=2.e-13))
    return p[0]*q[0],L,r

def finite(L,r):
    # Direct series for Li_2(r), only on this small interval.
    require(np.all(np.asarray(r)>0) and np.all(np.asarray(r)<0.01))
    t=np.log(r)
    return .5*(L+t)**2-sum(r**n/n**2 for n in range(1,12))-np.log1p(-r)*t

def draw():
    product,L,r=audit()
    x=np.linspace(.1,4.,501)
    y=np.sin(np.radians(x)/2)**2
    threshold=math.degrees(2*math.asin(math.sqrt(1e-6/(2*product))))
    theta=math.degrees(2*math.asin(math.sqrt(r)))
    fig,(a,b)=plt.subplots(1,2,figsize=(7.55,2.45))
    a.set_title('A    Scalar product',pad=10)
    b.set_title('B    Integrated soft factor',pad=10)
    for ax in (a,b):
        ax.axvspan(0,threshold,facecolor=RUST,alpha=.10,edgecolor='none')
        ax.axvline(threshold,color=RUST,linestyle=':',lw=1.)
        ax.set(xlim=(0,4),xticks=range(5),xlabel='Opening angle [degrees]')
        ax.grid(axis='y')
    a.set_ylabel('D  [10⁻⁶ GeV²]')
    a.set_ylim(0,4.15)
    a.plot(x,2*product*y*1e6,color=BLUE,lw=1.7)
    a.scatter([theta],[2*product*r*1e6],color=GREEN,s=28,zorder=5)
    a.axhline(1,lw=.95,color=MID,ls='--')
    a.text(.15,3.55,'Rounded to zero',color=RUST,fontsize=8)
    b.plot(x,finite(L,y),color=BLUE,lw=1.7)
    b.scatter([theta],[finite(L,r)],color=GREEN,s=28,zorder=5)
    b.set_ylabel('Finite eikonal')
    fig.subplots_adjust(left=.088,right=.972,bottom=.234,top=.826,wspace=.37)
    save(fig,'first_fx_angle')

if __name__=='__main__':
    draw()

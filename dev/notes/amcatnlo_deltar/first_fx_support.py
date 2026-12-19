#!/usr/bin/env python3
"""Geometric support test for joint FxFx with W+ and weak jet labels.

No cross-section data. Use the partonic centre-of-mass example and the
failing two-jet projection in section 80b. Energies are in GeV.
"""
import math
from first_folding import INK,GREEN,BLUE,MID,LIGHT,RUST,save,np,plt,mpl,require
mpl.rcParams['svg.hashsalt']='MG7-joint-FxFx-threshold'
MW=80.41900244575616
CUT=10.
def minimum(q,n):
    return np.maximum(0.,1.-(q/(MW+n*CUT))**2)
def examples():
    w=np.array([math.sqrt(MW**2+50.01),-1.,-7.,.1])
    d=np.array([1.,1.,0.,0.])
    u=np.array([math.sqrt(49.01),0.,7.,-.1])
    def dot(a,b):return a[0]*b[0]-a[1:]@b[1:]
    p=w+d
    E=(p+u)[0]
    require(np.all((p+u)[1:]==0.) and math.isclose(dot(w,w),MW**2))
    q=math.sqrt(dot(p,p))
    xi=2*u[0]/E
    require(math.isclose(1-xi,(q/E)**2) and minimum(q,0)==0 and 0<xi<minimum(q,1))
    wd=dot(w,d)
    pt=math.hypot(*u[1:3])
    require(math.sqrt(wd)/2<pt<pt*math.sqrt(1+1.e-6))
    require(pt<CUT<math.sqrt(2*wd)<math.sqrt(q*q+pt*pt))
    require((1+1.e-6)*(q*q-MW*MW)/(2*q)<min(CUT,math.sqrt((q*q-MW*MW)/8)))
    two=90.45800796226108
    require(minimum(two,0)==0 and math.isclose(minimum(two,2),.18854912366489984))
    return [(q,xi),(two,0.)]
def plot():
    fig,axes=plt.subplots(1,2,figsize=(7.55,2.32),sharey=True)
    q=np.linspace(MW,103,500)
    for i,(ax,(x,y)) in enumerate(zip(axes,examples()),1):
        old=minimum(q,i)
        ax.grid(axis='y')
        ax.fill_between(q,0.,old,color='#f9e9de')
        ax.plot(q,old,color=RUST,lw=1.6)
        ax.plot(q,minimum(q,0),color=GREEN,lw=1.7)
        ax.plot([x,x],[y,minimum(x,i)],color=BLUE,lw=1,ls='--')
        ax.scatter([x],[y],s=32,facecolor=INK,edgecolor='white',lw=.75,zorder=8)
        ax.annotate('Real emission' if i==1 else 'Soft endpoint',xy=(x,y),
                    arrowprops={'arrowstyle':'-', 'lw':.6, 'color':BLUE} if i==1 else None,xytext=(0 if i==1 else -7,34 if i==1 else 13),ha='left' if i==1 else 'right',textcoords='offset points',fontsize=8.3,weight='bold')
        ax.text(MW+4 if i==1 else MW+8,.207 if i==1 else .29,'Earlier bound',color=RUST,fontsize=8)
        ax.text(102.6,-.045,'Joint bound',ha='right',color=GREEN,fontsize=8)
        ax.set(xlim=(79.9,103.),ylim=(-.063,.385),xticks=[81,85,90,95,100],yticks=[0.,.1,.2,.3],
               xlabel='Born invariant mass [GeV]')
        ax.set_title('A    One Born jet' if i==1 else 'B    Two Born jets',pad=8)
    axes[0].set_ylabel(r'ISR fraction $\xi$')
    fig.subplots_adjust(left=.089,right=.993,bottom=.222,top=.84,wspace=.13)
    save(fig,'first_fx_support')
if __name__=='__main__':plot()

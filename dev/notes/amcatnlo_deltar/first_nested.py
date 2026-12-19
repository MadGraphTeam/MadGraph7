#!/usr/bin/env python3
"""Draw the nested radiation points. Only integer arithmetic determines membership."""
from first_folding import plt, mpl, np, save, require, INK, BLUE, GREEN, RUST, MID

RULES = [(32, (4,4,2), (1,7,9)), (64, (4,4,4), (1,39,9)),
         (128, (8,4,4), (1,39,9)), (256, (8,8,4), (1,167,137))]
mpl.rcParams['svg.hashsalt'] = 'MG7-nested-radiation'

def construct():
    # The absolute flat shift matches the illustration in first_folding.py.
    shift = np.array([6.72,8.56,11.08])
    prev = None
    for n,f,g in RULES:
        require(np.prod(f)==n,n,'fold product')
        j=np.arange(n)
        xyz=(j[:,None]*np.asarray(g)[None,:]*(256//n))%256
        if prev is not None:
            require(np.array_equal(xyz[::2],prev),n,'embedding')
        prev=xyz
        pts=(shift+xyz/8)%32
        for d in range(3):
            require(np.all(np.bincount(pts[:,d].astype(int),minlength=32)==n//32),n,d)
        require(np.all((xyz@np.array([1,-4,3]))%256==0),n,'common Fourier mode')
        yield n,pts

def draw():
    fig,axes=plt.subplots(1,3,figsize=(7.15,2.16))
    fig.subplots_adjust(left=.069,right=.988,bottom=.24,top=.84,wspace=.28)
    for ax,(n,x) in zip(axes,list(construct())[1:],strict=True):
        ax.set_title(f'{n} points',fontsize=10,pad=5)
        ax.set_xticks([0,8,16,24,32])
        ax.set_yticks([0,8,16,24,32])
        ax.set_xlim(-.6,32.6);ax.set_ylim(-.6,32.6)
        ax.grid(True);ax.set_aspect('equal')
        for parity,colour,marker,sz in [(1,RUST,'x',15 if n<256 else 10),
                                        (0,GREEN,'o',13 if n<256 else 9)]:
            sub=x[parity::2]
            ax.scatter(sub[:,0],sub[:,1],c=colour,s=sz,marker=marker,lw=.72,
                       label='Previous point set' if parity==0 else 'Added translation')
        ax.set_xlabel('Energy coordinate')
    axes[0].set_ylabel('Polar coordinate')
    save(fig,'first_nested')

if __name__=='__main__':
    draw()

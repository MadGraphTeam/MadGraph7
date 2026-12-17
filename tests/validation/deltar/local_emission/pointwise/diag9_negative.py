"""v9 diagnostic. Rows with negative W in a shared dump: A components and the share of the
site estimate coming from band sites (fsr_ptmin) vs others."""
import sys, numpy as np, copy
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import pointwise9 as p9
path=sys.argv[1]; out=[]; tot=dict(negW=0.0, negW_bandoff=0.0, negW_bandoff_noshare=0.0, absW=0.0)
for hdr, pt in p9.parse(path):
    nx=pt.naux
    for row in pt.rows:
        if row.jb==0 or row.born<=0: continue
        negw=np.maximum(-row.w,0).sum()
        tot['negW']+=negw; tot['absW']+=np.abs(row.w).sum()
        rmc=p9.rmc_of(pt,row)
        # site contributions to shared from sites whose rmc row includes band marks
        band=p9.band_marks(pt,row)
        r2=copy.copy(row); r2.data=dict(row.data); r2.data['res']=np.where(band,row.data['qraw'],row.data['res'])
        ev=p9.evaluate(pt,r2,hdr,rmc=rmc); ev0=p9.evaluate(pt,r2,hdr,shared=0.0,rmc=rmc)
        tot['negW_bandoff']+=np.maximum(-ev['w'],0).sum(); tot['negW_bandoff_noshare']+=np.maximum(-ev0['w'],0).sum()
        if negw>0:
            # per-site shared terms
            terms=[]
            for (f,lg),gl in pt.g.items():
                if f<nx or pt.emitter[f]!=lg or not gl>0: continue
                bal=gl/(gl+hdr['shared']); sel=row.leg==lg
                u=rmc[f,lg]  # minus fsite, approximately (fin at sites)
                terms.append((pt.deposit*bal*u/gl, f-nx, lg, bool(band[f].any()), gl))
            terms.sort(key=lambda x: x[0])
            out.append((negw, pt.pid, row.ib, row.born, row.nlo, row.shift, row.shared, row.debit, terms[:3]))
out.sort(reverse=True)
print(tot)
for o in out[:8]: print(o)

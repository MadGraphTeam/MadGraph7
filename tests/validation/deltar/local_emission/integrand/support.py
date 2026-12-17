"""Controlled change of heavy-flavour Born support and a trace for very large rates."""
from pathlib import Path

HERE = Path(__file__).resolve().parent
MARK = "! In X units, the hazard removed by the cap."
TRACE_MARK = "                     if (i.eq.0) error stop 'missing derivative carrier'"
TRACE = """
                     if (dr_k.gt.1d5) then
                        block
                        integer,save :: nw=0
                        if (nw.lt.15000) then
                           write(*,'(a,6(1x,i3),15(1x,es19.10e3))') 'EXTREME',dr_kernel,ib,
     $                     parton_pdg_uborn(1:2,jb,is),parton_pdg(1:2,row(a),i),
     $                     bjx(1:2,is),bjx(1:2,i),sqrt(scales2(3,is)),sqrt(scales2(3,i)),
     $                     dr_b,dr_k,dr_a1,dr_t1,t(a,p),norm2(momenta(1:2,fks_i_d(sec(a)),i)),
     $                     mc(row(a),sec(a),p+naux),rw(row(a),sec(a),p+naux),dr_fac(a,p+naux)
                           nw=nw+1
                        endif
                        end block
                     endif"""


def change(source, support, trace=False):
    if trace:
        if source.count(TRACE_MARK) != 1:
            raise ValueError("need paired derivative records")
        source = source.replace(TRACE_MARK, TRACE_MARK+TRACE)
    if support:
        block = (HERE/"support.inc").read_text()
        if source.count(MARK) != 1 or block in source:
            raise ValueError("need an unmodified complement")
        source = source.replace(MARK, block+MARK)
    return source

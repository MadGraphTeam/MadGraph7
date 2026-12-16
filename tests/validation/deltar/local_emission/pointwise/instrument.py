"""Add a read-only pointwise dump to a PRIVATE copy of deltar_local.f.

Usage: python3 instrument.py <private export>/SubProcesses/deltar_local.f

Two sources are known:

  v6  deltar_local.f sha256 2fbe1185..., deltar_first.f90 8a62fa25...
      (MadGraph7 09e7045f0d, deltar_kernel / deltar_sudakov_remnant /
      deltar_run_hard; also unchanged at 431ce106f9 and 9ff0daef56). Accepted only if
      BOTH files of the copy have exactly these hashes.
  v3  the legacy smoke source and the Template of 2026-12-16 20:24
      (runs/jet_local), recognised by its anchors only. Kept so that the
      legacy evidence (evidence/legacy_v3) can be remade.

Any other source stops the script: a later Template needs a new anchor set
and a port of the replica in pointwise.py. The dump is off unless
DELTAR_POINTWISE=<file> is set; it never touches ran2, weights or
unweighting lines, so events and audits must be unchanged (run_pointwise.sh
checks this byte for byte). DELTAR_POINTWISE_MIRROR=1 is an analysis-only
mode that replaces the Poisson sites by the X radiation points; its events
are meaningless and are never compared.

Record types (whitespace separated, parser in pointwise.py; v6 appends
fields at the END of H, B and C, so v3 positions are unchanged):
  H imode mirror qcut ratio density running [kernel remnant run_hard]
  P point naux nfold ny nr icontr hard deposit
  S f emitter volume z1 z2 z3
  E sector niproc eto(1:niproc)
  L i itype nFKS fold H niproc wgt parton_iproc(1:niproc)
  B ib na jb born nlo q0 [allreal]
  A ib a sector row leg 100*i_fks+j_fks
  R ib f a active r C C13 qraw res fac alpha_ratio flat g k target fin floor
  D ib f a fx1 fx2                       (v6, X fold, Sudakov-weighted F)
  C ib end1 end2 base w0 empty1 empty2 debit1 debit2 [half_diff]
  W ib p a w h
C (column m of the R record) is the full native counterterm of the mark,
minus the sum of its H-side type 8, 9, 10 and 13 lines (G included); C13
is its type-13 part. fin in R is the split_real complement BEFORE the
v6 Sudakov weighting; D gives the two weighted copies.
"""
import hashlib
import sys
from pathlib import Path

MARK = '! POINTWISE (validation only)'

KNOWN_V6 = {
    'deltar_local.f': '2fbe11851274a69a34f0928055dc1f0602f076a67f347bff3a1d8d95b365e30d',
    'deltar_first.f90': '8a62fa25c6aef581f612c51e7066a393598d21eefa29189ce90279114fcbf877',
}


def _module_head(h_write):
    return ("""      type(proposal),allocatable :: law(:)
      contains
      subroutine local_setup(capacity,split)""",
            """      type(proposal),allocatable :: law(:)
! POINTWISE (validation only): read-only dump, DELTAR_POINTWISE=<file>.
! DELTAR_POINTWISE_MIRROR=1 replaces the Poisson sites by the X points
! (analysis runs only; those events are not physical).
      logical :: observe=.false.,mirror=.false.
      integer :: obs_unit=-1,obs_point=0
      contains
      subroutine observe_setup()
      include 'run.inc'
      character(len=512) :: path
      integer :: n,st
      call get_environment_variable('DELTAR_POINTWISE',path,n,st)
      if (st.ne.0.or.n.eq.0.or..not.enabled.or.obs_unit.ne.-1) return
      observe=.true.
      open(newunit=obs_unit,file=trim(path),status='replace',action='write')
      call get_environment_variable('DELTAR_POINTWISE_MIRROR',path,n,st)
      mirror=st.eq.0.and.n.gt.0.and.path(1:1).eq.'1'
""" + h_write + """      end subroutine

      subroutine local_setup(capacity,split)""")


H_V3 = """      write(obs_unit,'(a,1x,i0,1x,i0,4(1x,es24.16e3))') 'H',imode,merge(1,0,mirror),
     $     deltar_qcut,deltar_ratio,deltar_density,merge(1d0,0d0,deltar_running)
"""
H_V6 = """      write(obs_unit,'(a,1x,i0,1x,i0,4(1x,es24.16e3),3(1x,i0))') 'H',imode,merge(1,0,mirror),
     $     deltar_qcut,deltar_ratio,deltar_density,merge(1d0,0d0,deltar_running),
     $     deltar_kernel,merge(1,0,deltar_sudakov_remnant),merge(1,0,deltar_run_hard)
"""

SETUP_CALL = ("""      if (naux.ge.max_fold) error stop 'DeltaR mode 3 needs space for radiation proposals'
""", """      if (naux.ge.max_fold) error stop 'DeltaR mode 3 needs space for radiation proposals'
      call observe_setup()
""")

MIRROR = ("""            if (law(leg)%coefficient.le.0d0) cycle
            call law(leg)%draw(ran2,sites(:,nfold+1:),n)""",
          """            if (law(leg)%coefficient.le.0d0) cycle
            if (mirror) then
               if (nfold+naux.ge.max_fold) error stop 'DeltaR: mirror sites exceed folds'
               sites(:,nfold+1:nfold+naux)=sites(:,1:naux)
               local_emitter(nfold+1:nfold+naux)=leg
               nfold=nfold+naux
               cycle
            endif
            call law(leg)%draw(ran2,sites(:,nfold+1:),n)""")

DECL = ("""      double precision,external :: alphas

      if (icontr.eq.0) return""",
        """      double precision,external :: alphas
      double precision,allocatable :: mck(:,:,:)
      integer la
      integer,allocatable :: obs_leg(:)

      if (icontr.eq.0) return""")

MCK_ALLOC = ("""      mc=0d0
""", """      mc=0d0
      if (observe) then
         allocate(mck,mold=mc)
         mck=0d0
      endif
""")

MCK_SUM = ("""            mc(1:niproc(i),s,f)=mc(1:niproc(i),s,f)-parton_iproc(1:niproc(i),i)
""", """            mc(1:niproc(i),s,f)=mc(1:niproc(i),s,f)-parton_iproc(1:niproc(i),i)
            if (observe.and.itype(i).eq.13)
     $         mck(1:niproc(i),s,f)=mck(1:niproc(i),s,f)-parton_iproc(1:niproc(i),i)
""")

LINES = ("""! Replace the unweighting groups only after all signed input lines
""", """      if (observe) then
         obs_point=obs_point+1
         write(obs_unit,'(a,6(1x,i0),2(1x,es24.16e3))') 'P',obs_point,naux,nfold,ny,nr,icontr,hard,deposit
         do f=1,nfold
            write(obs_unit,'(a,1x,i0,1x,i0,4(1x,es24.16e3))') 'S',f,local_emitter(f),volume(f),sites(:,f)
         enddo
         do s=1,fks_configs
            write(obs_unit,'(a,*(1x,i0))') 'E',s,iproc_save(s),eto(1:iproc_save(s),s)
         enddo
         do i=1,icontr
            write(obs_unit,'(a,6(1x,i0),*(1x,es24.16e3))') 'L',i,itype(i),nFKS(i),ifold_cnt(i),
     $           merge(1,0,H_event(i)),niproc(i),wgts(1,i),parton_iproc(1:niproc(i),i)
         enddo
      endif
! Replace the unweighting groups only after all signed input lines
""")


def _born_rows(anchor, b_write):
    return (anchor, anchor + """         if (observe) then
            if (allocated(obs_leg)) deallocate(obs_leg)
            allocate(obs_leg(na))
""" + b_write + """            do leg=1,nexternal-1
               obs_leg(edge(leg-1)+1:edge(leg))=leg
            enddo
            do a=1,na
               write(obs_unit,'(a,6(1x,i0))') 'A',ib,a,sec(a),row(a),obs_leg(a),
     $              100*fks_i_d(sec(a))+fks_j_d(sec(a))
            enddo
         endif
""")


B_V3 = """            write(obs_unit,'(a,3(1x,i0),3(1x,es24.16e3))') 'B',ib,na,jb*merge(1,0,is.ne.0),born(ib),nlo(ib),q0
"""
B_V6 = """            write(obs_unit,'(a,3(1x,i0),3(1x,es24.16e3),1x,i0)') 'B',ib,na,jb*merge(1,0,is.ne.0),
     $           born(ib),nlo(ib),q0,merge(1,0,all(itype(1:icontr).eq.1))
"""

R_WRITE = """            if (observe) then
               do a=1,na
                  if (r(a).eq.0d0.and.m(a).eq.0d0.and.mck(row(a),sec(a),f).eq.0d0
     $                .and.fin(a).eq.0d0.and.k(a).eq.0d0.and.y(a).eq.0d0) cycle
                  la=obs_leg(a)
                  i=leader(sec(a),f)
                  write(obs_unit,'(a,4(1x,i0),14(1x,es24.16e3))') 'R',ib,f,a,
     $                 merge(1,0,f.le.naux.or.local_emitter(f).eq.la),r(a),m(a),
     $                 mck(row(a),sec(a),f),q(sec(a),f),res(a),fac(a),ratio(sec(a),f),flat,
     $                 law(la)%density(sites(:,f)),k(a),y(a),fin(a),
     $                 merge(shower_floor(parton_pdg(1:2,row(a),max(i,1))),-1d0,i.gt.0)
               enddo
            endif
"""

W_WRITE = """            do p=1,ny
               do a=1,na
                  if (radiative(a,p).eq.0d0.and.h(a,p).eq.0d0) cycle
                  write(obs_unit,'(a,3(1x,i0),2(1x,es24.16e3))') 'W',ib,p,a,radiative(a,p),h(a,p)
               enddo
            enddo
         endif
"""

EDITS_V3 = [
    _module_head(H_V3), SETUP_CALL, MIRROR, DECL, MCK_ALLOC, MCK_SUM, LINES,
    _born_rows("""         base=nlo(ib)
""", B_V3),
    ("""     $              k(lo:hi),y(lo:hi),fin(lo:hi))
            enddo
""", """     $              k(lo:hi),y(lo:hi),fin(lo:hi))
            enddo
""" + R_WRITE),
    ("""         call combine_first(born(ib),base,ends,t,hazard,strength,radiative,w0,h,empty,debit)
""", """         call combine_first(born(ib),base,ends,t,hazard,strength,radiative,w0,h,empty,debit)
         if (observe) then
            write(obs_unit,'(a,1x,i0,2(1x,i0),6(1x,es24.16e3))') 'C',ib,ends(1:2),base,w0,empty,debit
""" + W_WRITE),
]

EDITS_V6 = [
    _module_head(H_V6), SETUP_CALL, MIRROR, DECL, MCK_ALLOC, MCK_SUM, LINES,
    _born_rows("""         base=nlo(ib)
         half_diff=0d0
""", B_V6),
    ("""     $              k(lo:hi),y(lo:hi),fin(lo:hi),deltar_kernel,deltar_run_hard)
            enddo
""", """     $              k(lo:hi),y(lo:hi),fin(lo:hi),deltar_kernel,deltar_run_hard)
            enddo
""" + R_WRITE),
    ("""                     fin(a)=0.5d0*(fx1+fx2)
""", """                     fin(a)=0.5d0*(fx1+fx2)
                     if (observe) write(obs_unit,'(a,3(1x,i0),2(1x,es24.16e3))') 'D',ib,f,a,fx1,fx2
"""),
    ("""         call combine_first(born(ib),base,ends,t,hazard,strength,radiative,w0,h,empty,debit,half_diff)
""", """         call combine_first(born(ib),base,ends,t,hazard,strength,radiative,w0,h,empty,debit,half_diff)
         if (observe) then
            write(obs_unit,'(a,1x,i0,2(1x,i0),7(1x,es24.16e3))') 'C',ib,ends(1:2),base,w0,empty,debit,
     $           half_diff
""" + W_WRITE),
]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def version(path):
    """'v6' if both files carry the v6 hashes, 'v3' for the legacy anchors."""
    path = Path(path)
    first = path.with_name('deltar_first.f90')
    if sha(path) == KNOWN_V6['deltar_local.f']:
        if not first.exists() or sha(first) != KNOWN_V6['deltar_first.f90']:
            raise SystemExit(f'{first}: deltar_first.f90 is not the v6 source; port the replica first')
        return 'v6'
    text = path.read_text()
    if 'deltar_sudakov_remnant' in text or 'deltar_kernel' in text:
        raise SystemExit(f'{path}: unknown post-v3 source (sha256 {sha(path)}); '
                         'add its anchors and port pointwise.py first')
    return 'v3'


def instrument(text, edits):
    if MARK in text:
        raise SystemExit('already instrumented')
    for old, new in edits:
        if text.count(old) != 1:
            raise SystemExit(f'anchor not unique or missing:\n{old}')
        text = text.replace(old, new)
    return text


if __name__ == '__main__':
    path = Path(sys.argv[1])
    if '/MadGraph7/Template/' in str(path.resolve()):
        raise SystemExit('refusing to edit the live Template; use a private copy')
    v = version(path)
    path.write_text(instrument(path.read_text(), EDITS_V6 if v == 'v6' else EDITS_V3))
    print(f'instrumented {path} ({v})')

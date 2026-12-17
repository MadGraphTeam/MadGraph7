"""Add the read-only pointwise dump to a PRIVATE copy of the v9 deltar_local.f.

Usage: python3 instrument9.py <private export>/SubProcesses/deltar_local.f

Accepted source: the uncommitted live Template of 2026-12-16 22:46 UTC (on
MadGraph7 HEAD e5d753a9ea) with the optional v9 controls deltar_shared,
deltar_ordered and deltar_fsr_ptmin and schema-4 (IDE 18) grid markers:

  deltar_local.f   sha256 338557099f907f80...  (KNOWN_V9)
  deltar_first.f90 sha256 a7c402bdb69dabb0...

BOTH files of the copy must carry exactly these hashes. The v6 source and
the legacy v3 source are handled by instrument.py (unchanged). The dump is
off unless DELTAR_POINTWISE=<file> is set and never touches ran2, weights or
unweighting lines (run_pointwise9.sh checks byte identity of the outputs).
DELTAR_POINTWISE_MIRROR=1 puts the Poisson sites on the X points (analysis
only).

Records are those of instrument.py (P S E L A W as v6) with these changes:
  H imode mirror qcut ratio density running kernel remnant run_hard
    screen pt0 project dipoles pdf ordering shared ordered fsr_ptmin
  G f leg g                       Poisson intensity of every coloured leg at
                                  every fold and site (shared folding needs
                                  it where no mark is recorded)
  B ib na jb born nlo q0 allreal
  R ib f a active r C C13 qraw res fac alpha_ratio flat g k target fin floor
                                  res = 0 with qraw > 0 marks the optional
                                  massive-FSR pTorig band (fsr_ptmin)
  D ib f a fx1 fx2
  C ib end1 end2 base w0 empty1 empty2 debit1 debit2 half_diff
    shift shared1 shared2 no_emission moved
  W ib p a w h ordered_emission
"""
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import instrument as v6  # noqa: E402

KNOWN_V9 = {
    'deltar_local.f': '338557099f907f80a03119fa75fbede74e67cbbeb5c3090ea6204bbccae37acb',
    'deltar_first.f90': 'a7c402bdb69dabb0d13ecedbcf87533e0f97b6d5f637ce3da7780382741a79de',
}

H_V9 = """      write(obs_unit,'(a,1x,i0,1x,i0,4(1x,es24.16e3),4(1x,i0),1x,es24.16e3,4(1x,i0),
     $     1x,es24.16e3,1x,i0,1x,es24.16e3)') 'H',imode,merge(1,0,mirror),
     $     deltar_qcut,deltar_ratio,deltar_density,merge(1d0,0d0,deltar_running),
     $     deltar_kernel,merge(1,0,deltar_sudakov_remnant),merge(1,0,deltar_run_hard),
     $     deltar_screen,deltar_pt0,merge(1,0,deltar_project),merge(1,0,deltar_dipoles),
     $     merge(1,0,deltar_pdf),deltar_ordering,deltar_shared,merge(1,0,deltar_ordered),
     $     deltar_fsr_ptmin
"""

DECL9 = ("""      double precision,allocatable :: rmc(:,:,:),fsite(:,:,:)

      if (icontr.eq.0) return""",
         """      double precision,allocatable :: rmc(:,:,:),fsite(:,:,:)
      double precision,allocatable :: mck(:,:,:)
      double precision obs_shift,obs_shared(2)
      integer la
      integer,allocatable :: obs_leg(:)

      if (icontr.eq.0) return""")

LINES9 = (v6.LINES[0], v6.LINES[1].replace(
    """         do s=1,fks_configs
            write(obs_unit,'(a,*(1x,i0))') 'E',s,iproc_save(s),eto(1:iproc_save(s),s)""",
    """         do f=1,nfold
            do la=1,nexternal-1
               if (law(la)%coefficient.le.0d0) cycle
               write(obs_unit,'(a,2(1x,i0),1x,es24.16e3)') 'G',f,la,law(la)%density(sites(:,f))
            enddo
         enddo
         do s=1,fks_configs
            write(obs_unit,'(a,*(1x,i0))') 'E',s,iproc_save(s),eto(1:iproc_save(s),s)"""))

R_ANCHOR = """               if (share) fsite(ib,leg,f)=sum(fin(lo:hi))
            enddo
"""

SHARE_RESET = ("""         if (share.and.is.ne.0.and.born(ib).gt.0d0) then
            shift=0d0
""", """         obs_shift=0d0
         obs_shared=0d0
         if (share.and.is.ne.0.and.born(ib).gt.0d0) then
            shift=0d0
""")

SHARE_KEEP = ("""            moved=moved+shift+0.5d0*(shared(1)+shared(2))
""", """            moved=moved+shift+0.5d0*(shared(1)+shared(2))
            obs_shift=shift
            obs_shared=shared
""")

C_ANCHOR = """         call combine_first(born(ib),base,ends,t,hazard,strength,radiative,w0,h,empty,debit,
     $                      half_diff,deltar_screen,neg_survival,ordered)
"""

C_WRITE = """         if (observe) then
            write(obs_unit,'(a,1x,i0,2(1x,i0),12(1x,es24.16e3))') 'C',ib,ends(1:2),base,w0,empty,debit,
     $           half_diff,obs_shift,obs_shared,
     $           merge(ordered%no_emission,0d0,deltar_ordered),obs_shift+0.5d0*sum(obs_shared)
            do p=1,ny
               do a=1,na
                  if (radiative(a,p).eq.0d0.and.h(a,p).eq.0d0) cycle
                  if (deltar_ordered) then
                     write(obs_unit,'(a,3(1x,i0),3(1x,es24.16e3))') 'W',ib,p,a,radiative(a,p),h(a,p),
     $                    ordered%emission(a,p)
                  else
                     write(obs_unit,'(a,3(1x,i0),3(1x,es24.16e3))') 'W',ib,p,a,radiative(a,p),h(a,p),0d0
                  endif
               enddo
            enddo
         endif
"""

EDITS_V9 = [
    v6._module_head(H_V9), v6.SETUP_CALL, v6.MIRROR, DECL9, v6.MCK_ALLOC, v6.MCK_SUM, LINES9,
    v6._born_rows("""         base=nlo(ib)
         half_diff=0d0
""", v6.B_V6),
    (R_ANCHOR, R_ANCHOR + v6.R_WRITE),
    ("""                     fin(a)=0.5d0*(fx1+fx2)
""", """                     fin(a)=0.5d0*(fx1+fx2)
                     if (observe) write(obs_unit,'(a,3(1x,i0),2(1x,es24.16e3))') 'D',ib,f,a,fx1,fx2
"""),
    SHARE_RESET, SHARE_KEEP,
    (C_ANCHOR, C_ANCHOR + C_WRITE),
]


def check(path):
    path = Path(path)
    for name, want in KNOWN_V9.items():
        got = hashlib.sha256(path.with_name(name).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f'{path.with_name(name)}: sha256 {got} is not the v9 source; '
                             'add its anchors and port pointwise9.py first')


if __name__ == '__main__':
    path = Path(sys.argv[1])
    if '/MadGraph7/Template/' in str(path.resolve()):
        raise SystemExit('refusing to edit the live Template; use a private copy')
    check(path)
    path.write_text(v6.instrument(path.read_text(), EDITS_V9))
    print(f'instrumented {path} (v9)')

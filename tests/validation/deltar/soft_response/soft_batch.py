#!/usr/bin/env python3
"""Batch soft probe for many Born points, derived from soft_current/soft_probe.f.

soft_probe.f evaluates one Born point per process. Here the same source is
turned into a record loop by anchored text substitutions (each anchor must
occur exactly once, see trace_signs.insert_once), so the kernels, the history
set-up (select_history), the eikonals and the colour weights are the
soft_current code, not a copy. The probe is then built with soft_current's own
build() inside a private copy of the export.

stdin of the batch probe:  nrec omega_ref s_ref
                           nrec lines: sqrts cos(theta_t) cos(theta_g) phi_g
The gluon energy of a record is omega = omega_ref*max(1, sqrts/s_ref), the
soft_current rule that keeps xi = 2 omega/sqrts >= 2e-6 above MG7's technical
cut xi < 1e-6 (classify_mc_kernel_limits) for omega_ref = 1e-3 GeV, s_ref =
1000 GeV. Output: 'ROW irec cosg phig omega kt R Eexact ELC ELCF M1..Mnh
xi1..xinh' per record; a record below the tt threshold has no ROW.
"""
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parent / 'soft_current')]
import run_soft_current as rsc          # noqa: E402  (build, private_copy, fingerprint, tolerances)
from trace_signs import insert_once     # noqa: E402

OMEGA_REF = 1e-3                        # GeV, soft_current's strict soft energy
S_REF = rsc.SOFT_REF                    # 1000 GeV, soft_current's energy scaling reference
NCOL = 8                                # cosg phig omega kt R Eexact ELC ELCF


def batch_source(text):
    """soft_probe.f -> record-loop probe. Fails if soft_probe.f changed shape."""
    def sub(old, new):
        nonlocal text
        if text.count(old) != 1:
            raise ValueError(f'soft_probe.f anchor not unique: {old!r}')
        text = text.replace(old, new)
    sub("""      read(*,*) sqrts,costt
      read(*,*) ndir
      if (ndir.lt.1 .or. ndir.gt.maxdir) call fail('bad ndir')
      do i=1,ndir
         read(*,*) cg(i),phig(i)
      enddo
      read(*,*) nom
      ktmode=nom.lt.0
      nom=abs(nom)
      if (nom.lt.1 .or. nom.gt.100) call fail('bad nom')
      read(*,*) (om(i),i=1,nom)
""", """      read(*,*) nrec,omref,sref
      ndir=1
      nom=1
      ktmode=.false.
""")
    text = insert_once(text, '      integer i,j,k,m,n,nstep,owner,mult,ncol',
                       '      integer nrec,irec\n      double precision omref,sref')
    text = insert_once(text, '      native_mapping=.true.',
                       '      do irec=1,nrec\n'
                       '      read(*,*) sqrts,costt,cg(1),phig(1)\n'
                       '      om(1)=omref*max(1d0,sqrts/sref)')
    # per-Born diagnostics only for the first record
    sub("      write(*,'(a,es16.8,a,es16.8,a,f12.8)') 'BORN B=',",
        "      if (irec.eq.1) write(*,'(a,es16.8,a,es16.8,a,f12.8)') 'BORN B=',")
    sub("         write(*,'(a,i2,3es18.10)') 'CAS ',",
        "         if (irec.eq.1) write(*,'(a,i2,3es18.10)') 'CAS ',")
    sub("         if (fl(k).gt.0d0) write(*,'(a,i3,f10.6)') 'FLOW '",
        "         if (fl(k).gt.0d0.and.irec.eq.1) write(*,'(a,i3,f10.6)') 'FLOW '")
    sub("      write(*,'(a,99a)') 'HDR cosg",
        "      if (irec.eq.1) write(*,'(a,99a)') 'HDR cosg")
    sub("      write(*,'(a,2f19.15,99es24.15)') 'ROW ',cg(idir),",
        "      write(*,'(a,i9,2f19.15,99es24.15)') 'ROW ',irec,cg(idir),")
    sub("      enddo\n      enddo\n      call set_native_history(0)",
        "      enddo\n      enddo\n      enddo\n      call set_native_history(0)")
    return text


def build_probe(export, work, procs=('P0_gg_ttx', 'P0_uux_ttx'), nice=16):
    """Private copy of the export (soft_current.private_copy) + batch probe build."""
    work = Path(work)
    copy = work / 'copy'
    stage = work / 'stage'
    if not copy.exists():
        rsc.validate_export(str(export), 'top')
        rsc.private_copy(str(export), str(copy))
    stage.mkdir(parents=True, exist_ok=True)
    src = (HERE.parent / 'soft_current' / 'soft_probe.f').read_text()
    (stage / 'soft_probe.f').write_text(batch_source(src))
    # soft_current.build copies HERE/soft_probe.f into the P directory and
    # links it with the export's own objects: point it at the batch source.
    saved, rsc.HERE = rsc.HERE, str(stage)
    try:
        for p in procs:
            rsc.build(str(copy / 'SubProcesses' / p), str(export), nice)
    finally:
        rsc.HERE = saved
    return {p: copy / 'SubProcesses' / p for p in procs}


def run_probe(pdir, recs, omega_ref=OMEGA_REF, s_ref=S_REF, nice=16):
    """recs: (n,4) sqrts costt cosg phig. Returns (n, NCOL+2*nh) array, NaN rows = skipped."""
    inp = f'{len(recs)} {omega_ref!r} {s_ref!r}\n' + ''.join(
        '%.17g %.17g %.17g %.17g\n' % tuple(r) for r in recs)
    env = dict(os.environ, OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1')
    r = subprocess.run(['nice', '-n', str(nice), './soft_probe'], cwd=pdir, input=inp,
                       capture_output=True, text=True, env=env)
    if r.returncode or 'DONE' not in r.stdout:
        raise RuntimeError(f'{pdir}: probe failed\n{r.stdout[-2000:]}\n{r.stderr[-2000:]}')
    rows = [l.split()[1:] for l in r.stdout.splitlines() if l.startswith('ROW ')]
    nh = (len(rows[0]) - 1 - NCOL) // 2 if rows else 4
    out = np.full((len(recs), NCOL + 2 * nh), np.nan)
    if rows:
        a = np.array(rows, float)
        out[a[:, 0].astype(int) - 1] = a[:, 1:]
    return out

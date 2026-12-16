#!/usr/bin/env python3
"""Compare the stock-MG5 real matrix elements used by the reference with an
MG7 standalone export of the same process, point by point.

  rc_check_me.py WORK PROC ST_EXPORT [--points N]

ST_EXPORT is an MG7 `output standalone_fortran` of p p > {t t~|e+ e-} j
generated with --use_crossing=False (flavour-grouped P1_* directories). Each
MG7 subprocess is driven by a small program compiled here, at alpha_s=0.118
and the same param card. MG7 mirror processes are evaluated with the two
incoming momenta swapped. Every MG7 flavour index must equal the MG5 value
of exactly one physical flavour; the up/down assignment is read off the
values (for top all flavours coincide).
"""
import argparse
import ctypes
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from rc_check_ps import kinematics  # noqa: E402
from rc_vegas import Integrand  # noqa: E402

DRIVER = """      PROGRAM RCMG7
      IMPLICIT NONE
      INCLUDE 'coupl.inc'
      INCLUDE 'nexternal.inc'
      DOUBLE PRECISION P(0:3,NEXTERNAL), ANS, PI
      PARAMETER (PI=3.141592653589793D0)
      INTEGER NPT, I, J, IFL, NFL
      CHARACTER*256 CARD, ARG
      CALL GET_COMMAND_ARGUMENT(1, CARD)
      CALL GET_COMMAND_ARGUMENT(2, ARG)
      READ(ARG,*) NFL
      CALL SETPARA(TRIM(CARD))
      G = 2D0*DSQRT(0.118D0*PI)
      CALL UPDATE_AS_PARAM()
      WRITE(*,'(A,4ES16.8)') 'PARAMS', MDL_MT, MDL_WT, MDL_MZ, MDL_WZ
      READ(*,*) NPT
      DO I=1,NPT
        DO J=1,NEXTERNAL
          READ(*,*) P(0,J),P(1,J),P(2,J),P(3,J)
        ENDDO
        DO IFL=1,NFL
          CALL SMATRIX(P, IFL, ANS)
          WRITE(*,'(I8,I4,ES25.16)') I, IFL, ANS
        ENDDO
      ENDDO
      END
"""

# MG7 P-dir -> (beam1, beam2 type, number of flavour indices)
GROUPS = {
    'top': {'P1_gg_ttxg': ('g', 'g', 1), 'P1_QQx_ttxg': ('q', 'qx', 5),
            'P1_gQ_ttxQ': ('g', 'q', 5), 'P1_gQx_ttxQx': ('g', 'qx', 5)},
    'dy': {'P1_QQx_epemg': ('q', 'qx', 5), 'P1_gQ_epemQ': ('g', 'q', 5),
           'P1_gQx_epemQx': ('g', 'qx', 5)},
}


def build_driver(st, pdir, out):
    src = out / f'rcmg7_{pdir}.f'
    src.write_text(DRIVER)
    exe = out / f'rcmg7_{pdir}'
    d = st / 'SubProcesses' / pdir
    subprocess.run(['gfortran', '-O2', '-w', '-ffixed-line-length-132', '-fPIC',
                    '-I', str(d), '-I', str(st / 'Source' / 'MODEL'), '-I', str(st / 'Source' / 'DHELAS'),
                    '-J', str(out),
                    str(src), str(d / 'matrix.f'), '-o', str(exe),
                    '-L', str(st / 'lib'), '-ldhelas', '-lmodel'], check=True)
    return exe


def mg5_me(F, p, a, b):
    """|M|^2 of beam flavours a, b (PDG, 21 -> gluon) from the MG5 glue,
    by feeding unit PDFs to rc_me_point."""
    f1 = np.zeros(11)
    f2 = np.zeros(11)
    f1[(0 if a == 21 else a) + 5] = 1
    f2[(0 if b == 21 else b) + 5] = 1
    res = np.zeros(6)
    pp = np.ascontiguousarray(p)
    F.lib.rc_me_point(pp.ctypes.data_as(ctypes.c_void_p), f1.ctypes.data_as(ctypes.c_void_p),
                      f2.ctypes.data_as(ctypes.c_void_p), res.ctypes.data_as(ctypes.c_void_p))
    return res[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('proc', choices=['top', 'dy'])
    ap.add_argument('st', type=Path)
    ap.add_argument('--points', type=int, default=200)
    ap.add_argument('--cut', type=float, default=10.0)
    a = ap.parse_args()
    work = a.work.resolve()
    out = work / f'mecmp_{a.proc}'
    out.mkdir(exist_ok=True)
    F = Integrand(work, a.proc)
    rng = np.random.default_rng(11)
    u = rng.random((20 * a.points, 6))
    p, mu, x1, x2, shat, jac, ok, pt = kinematics(u, a.proc, a.cut)
    p = p[ok][:a.points]
    n = len(p)
    swap = p[:, [1, 0, 2, 3, 4]]
    # MG7 SMATRIX with mirrored initial states is evaluated on swapped momenta
    lines = [str(2 * n)] + [' '.join(f'{v:.17e}' for v in q) for pt_ in np.concatenate([p, swap]) for q in pt_]
    inp = '\n'.join(lines) + '\n'
    card = work / f'param_card_{a.proc}.dat'
    quarks = [1, 2, 3, 4, 5]
    worst = 0.0
    for pdir, (b1, b2, nfl) in GROUPS[a.proc].items():
        exe = build_driver(a.st.resolve(), pdir, out)
        r = subprocess.run([str(exe), card.name, str(nfl)], input=inp, capture_output=True,
                           text=True, check=True, cwd=work)
        vals = {}
        for line in r.stdout.splitlines():
            if line.startswith('PARAMS'):
                print(pdir, line.strip())
                continue
            i, ifl, v = line.split()
            vals[(int(i) - 1, int(ifl))] = float(v)
        for ifl in range(1, nfl + 1):
            m7 = np.array([vals[(i, ifl)] for i in range(n)])
            m7s = np.array([vals[(n + i, ifl)] for i in range(n)])
            # find the physical flavour that matches
            best = None
            for q in quarks if nfl > 1 else [0]:
                def pdg(t):
                    return {'g': 21, 'q': q, 'qx': -q}[t]
                m5 = np.array([mg5_me(F, p[i], pdg(b1), pdg(b2)) for i in range(n)])
                # mirrored initial state: MG5 glue with swapped beams on the
                # original momenta equals MG7 on swapped momenta
                m5s = np.array([mg5_me(F, p[i], pdg(b2), pdg(b1)) for i in range(n)])
                dev = max(np.max(np.abs(m7 / m5 - 1)), np.max(np.abs(m7s / m5s - 1)))
                if best is None or dev < best[1]:
                    best = (q, dev)
            worst = max(worst, best[1])
            print(f'{a.proc} {pdir} flav_idx {ifl}: best MG5 flavour {best[0]}, '
                  f'max |MG7/MG5-1| over {n} points (direct and mirrored) = {best[1]:.2e}')
    print(f'{a.proc}: worst deviation {worst:.2e}')


if __name__ == '__main__':
    main()

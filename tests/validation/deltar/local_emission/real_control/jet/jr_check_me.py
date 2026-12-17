#!/usr/bin/env python3
"""Point-by-point comparison of the stock-MG5 standalone matrix elements used
by the reference (jr_build.py) with an MG7 standalone export of the same real
process, channel by channel.

  jr_check_me.py WORK ST7_EXPORT [--points N]

ST7_EXPORT: MG7 `output standalone_fortran ... --prefix=int` of
  p p > e+ e- j j QCD^2==4 QED^2==4 --use_crossing=False
(the coupling-order filter of the MG7 FKS reals "[all = QCD QED] QCD^2=4
QED^2=4").  MG7 directories are flavour-grouped (FLAV_IDX); the per-leg
group positions (FA_TABLE in matrix.f) are decoded with the multiparticle
order of the MG7 log (_quark = d u s c b, _lepton = e- mu-); a wrong decoding
cannot survive the value comparison.  Both sides are driven by small
programs at alpha_s = 0.118 and WORK/param_card.dat.  For each of the 175
channels of WORK/channels.json the value compared is
ME(k1 -> leg 5, k2 -> leg 6) + ME(k2 -> leg 5, k1 -> leg 6) so that the order
of the two final partons inside a process definition does not matter.
"""
import argparse, json, re, subprocess, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from jr_build import standalone_table  # noqa: E402

GROUP = {'_quark': [1, 2, 3, 4, 5], '_anti_quark': [-1, -2, -3, -4, -5],
         '_lepton': [11, 13], '_anti_lepton': [-11, -13], 'g': [21]}

DRIVER = """      PROGRAM JRDRV
      IMPLICIT NONE
      INCLUDE 'coupl.inc'
      DOUBLE PRECISION P(0:3,6), PS(0:3,6), V({n}), VS({n}), PI
      PARAMETER (PI=3.141592653589793D0)
      INTEGER NPT, I, J
      CHARACTER*256 CARD
      CALL GET_COMMAND_ARGUMENT(1, CARD)
      CALL SETPARA(TRIM(CARD))
      G = 2D0*DSQRT(0.118D0*PI)
      CALL UPDATE_AS_PARAM()
      WRITE(*,'(A,4ES16.8)') 'PARAMS', MDL_MZ, MDL_WZ, MDL_MW, G**2/(4D0*PI)
      READ(*,*) NPT
      DO I=1,NPT
        DO J=1,6
          READ(*,*) P(0,J),P(1,J),P(2,J),P(3,J)
        ENDDO
        PS=P
        PS(0:3,5)=P(0:3,6)
        PS(0:3,6)=P(0:3,5)
        CALL JR_CHAN(P, V)
        CALL JR_CHAN(PS, VS)
        WRITE(*,'(A,{n}ES25.16)') 'V ', (V(J)+VS(J), J=1,{n})
      ENDDO
      END
"""


def mg7_table(exp):
    tab = {}
    for mf in sorted((exp / 'SubProcesses').glob('P1_*/matrix.f')):
        txt = mf.read_text()
        k = int(re.search(r'SUBROUTINE M(\d+)_SMATRIX\(', txt).group(1))
        proc = re.search(r'C     Process: (.*?) QCD\^2', txt.replace('\nC      ', ' ')).group(1)
        ini, fin = proc.split('>')
        legs = ini.split() + fin.split()
        m = re.search(r'SUBROUTINE M\d+_GET_FLAVOR\(.*?DATA FA_TABLE /(.*?)/', txt, re.S)
        vals = [int(v) for v in re.sub(r'\n\s+\$', ' ', m.group(1)).replace(',', ' ').split()]
        nfl = len(vals) // 6
        for i in range(nfl):
            pos = vals[6 * i:6 * i + 6]
            order = tuple(GROUP[l][p - 1] for l, p in zip(legs, pos))
            key = (order[:2], tuple(sorted(order[2:])))
            if key in tab:
                raise ValueError(f'duplicate MG7 entry {key}')
            tab[key] = (k, i + 1, order)
    return tab


def chan_glue(rows, tab, mg7):
    calls, L = {}, ['      SUBROUTINE JR_CHAN(P, V)', '      IMPLICIT NONE',
                    f'      DOUBLE PRECISION P(0:3,6), PM(0:3,6), V({len(rows)})',
                    '      PM=P', '      PM(0:3,1)=P(0:3,2)', '      PM(0:3,2)=P(0:3,1)']
    for i, r in enumerate(rows):
        ini, fin = tuple(r['ini']), tuple(r['fin'])
        if (ini, fin) in tab:
            ent, mir = tab[(ini, fin)], False
        elif (ini[::-1], fin) in tab:
            ent, mir = tab[(ini[::-1], fin)], True
        else:
            raise ValueError(f'no ME for {ini} > {fin}')
        order = ent[-1]
        if order[2:4] != (-11, 11):
            raise ValueError(f'unexpected lepton positions {order}')
        pp = 'PM' if mir else 'P'
        if mg7:
            L.append(f'      CALL M{ent[0]}_SMATRIX({pp}, {ent[1]}, V({i + 1}))')
        else:
            L.append(f'      CALL M{ent[0]}_SMATRIX({pp}, V({i + 1}))')
    L += ['      END', '']
    return '\n'.join(L)


def kinematics(n, rng, rts=13000.0, ptmin=30.0):
    """Physical 2->4 points: two partons with pT > ptmin, |y| < 5, m_ll ~ M_Z."""
    pts = []
    while len(pts) < n:
        pt1, pt2 = ptmin * np.exp(rng.random(2) * 3)
        y1, y2 = rng.uniform(-3, 3, 2)
        phi2 = rng.uniform(0, 2 * np.pi)
        m = rng.uniform(60, 400)
        yv = rng.uniform(-2, 2)
        k1 = np.array([pt1 * np.cosh(y1), pt1, 0, pt1 * np.sinh(y1)])
        k2 = np.array([pt2 * np.cosh(y2), pt2 * np.cos(phi2), pt2 * np.sin(phi2), pt2 * np.sinh(y2)])
        pvx, pvy = -(k1[1] + k2[1]), -(k1[2] + k2[2])
        mtv = np.sqrt(m * m + pvx ** 2 + pvy ** 2)
        pv = np.array([mtv * np.cosh(yv), pvx, pvy, mtv * np.sinh(yv)])
        c, ph = rng.uniform(-1, 1), rng.uniform(0, 2 * np.pi)
        s = np.sqrt(1 - c * c)
        q = np.array([m / 2, m / 2 * s * np.cos(ph), m / 2 * s * np.sin(ph), m / 2 * c])
        def boost(q):
            e = (pv[0] * q[0] + pv[1:] @ q[1:]) / m
            f = (q[0] + e) / (pv[0] + m)
            return np.concatenate([[e], q[1:] + f * pv[1:]])
        ea, eb = boost(q), boost(np.array([q[0], -q[1], -q[2], -q[3]]))
        tot = k1 + k2 + pv
        x1 = (tot[0] + tot[3]) / rts
        x2 = (tot[0] - tot[3]) / rts
        if x1 >= 1 or x2 >= 1:
            continue
        p1 = np.array([x1 * rts / 2, 0, 0, x1 * rts / 2])
        p2 = np.array([x2 * rts / 2, 0, 0, -x2 * rts / 2])
        pts.append(np.array([p1, p2, ea, eb, k1, k2]))
    return pts


def build_exe(bdir, name, objs_or_libs, glue_src, n, incs):
    bdir.mkdir(exist_ok=True)
    (bdir / f'{name}_glue.f').write_text(glue_src)
    (bdir / f'{name}_drv.f').write_text(DRIVER.format(n=n))
    ff = ['gfortran', '-O2', '-w', '-ffixed-line-length-132', '-fno-automatic']
    subprocess.run(ff + ['-c', f'{name}_glue.f', '-o', f'{name}_glue.o'], cwd=bdir, check=True)
    subprocess.run(ff + incs + ['-c', f'{name}_drv.f', '-o', f'{name}_drv.o'], cwd=bdir, check=True)
    subprocess.run(['gfortran', '-o', name, f'{name}_drv.o', f'{name}_glue.o'] + objs_or_libs, cwd=bdir, check=True)
    return bdir / name


def run(exe, card, pts):
    inp = f'{len(pts)}\n' + ''.join(''.join('%.17e %.17e %.17e %.17e\n' % tuple(v) for v in p) for p in pts)
    out = subprocess.run([str(exe), str(card)], input=inp, capture_output=True, text=True, check=True).stdout
    lines = out.strip().split('\n')
    params = [l for l in lines if l.startswith('PARAMS')]
    vals = np.array([[float(x) for x in l.split()[1:]] for l in lines if l.startswith('V ')])
    return params, vals


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('work', type=Path)
    ap.add_argument('st7', type=Path)
    ap.add_argument('--points', type=int, default=200)
    ap.add_argument('--seed', type=int, default=11)
    a = ap.parse_args()
    work, st7 = a.work.resolve(), a.st7.resolve()
    rows = json.loads((work / 'channels.json').read_text())['channels']
    n = len(rows)
    bdir = work / 'mecmp'
    t5 = standalone_table(work / 's5_eejj')
    t7 = mg7_table(st7)
    mir = lambda s: {(k[0][::-1], k[1]) for k in s}
    print(f'MG5 entries {len(t5)}, MG7 entries {len(t7)}, identical up to initial-state mirroring: '
          f'{set(t5) | mir(set(t5)) == set(t7) | mir(set(t7))}')
    objs5 = sorted(str(p) for p in (work / 'build').glob('*.o')
                   if p.name.startswith(('MODEL_', 'DHELAS_', 'P1_')) or p.name == 'jr_me_common.o')
    objs5 = [o for o in objs5 if not o.endswith('jr_me_common.o')]
    e5 = build_exe(bdir, 'me5', objs5, chan_glue(rows, t5, False), n, ['-I', str(work / 's5_eejj' / 'SubProcesses')])
    objs7 = []
    for mf in sorted((st7 / 'SubProcesses').glob('P1_*/matrix.f')):
        o = bdir / f'mg7_{mf.parent.name}.o'
        subprocess.run(['gfortran', '-O2', '-w', '-ffixed-line-length-132', '-fno-automatic',
                        '-I', str(mf.parent), '-I', str(st7 / 'Source' / 'MODEL'), '-I', str(st7 / 'Source' / 'DHELAS'),
                        '-c', str(mf), '-o', str(o)], check=True, cwd=bdir)
        objs7.append(str(o))
    objs7 += [str(st7 / 'lib' / 'libdhelas.a'), str(st7 / 'lib' / 'libmodel.a')]
    e7 = build_exe(bdir, 'me7', objs7, chan_glue(rows, t7, True), n,
                   ['-I', str(st7 / 'SubProcesses' / 'P1_QQ_epemQQ'), '-I', str(st7 / 'Source' / 'MODEL')])
    pts = kinematics(a.points, np.random.default_rng(a.seed))
    card = work / 'param_card.dat'
    p5, v5 = run(e5, card, pts)
    p7, v7 = run(e7, card, pts)
    print('MG5', p5[0]); print('MG7', p7[0])
    rel = np.abs(v5 - v7) / np.maximum(np.abs(v5), 1e-300)
    worst = np.argmax(rel.max(axis=0))
    res = dict(points=len(pts), channels=n, max_rel_diff=float(rel.max()), median_rel_diff=float(np.median(rel)),
               worst_channel=rows[worst], zero_values=int(np.sum(v5 <= 0)))
    print(json.dumps(res, indent=1))
    (work / 'mecmp' / 'result.json').write_text(json.dumps(res, indent=1))


if __name__ == '__main__':
    main()

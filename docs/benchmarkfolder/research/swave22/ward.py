#!/usr/bin/env python3
"""Gauge (Ward identity) check of the 2 -> 2 S-wave virtuals (the user's
request of 2026-12-03, plan step 7).

MadLoop's virtual is V = sum_hel 2 Re <B|L> (colour-summed), with B the
Born amplitude projected on the bound states and L the renormalised one-loop
amplitude (loops, R2 and UV counterterms) projected in the same way. For an
external gluon or photon of momentum k and polarisation eps, the Ward
identity says L(eps -> k) = 0 (also as a vector in colour space) when every
other external leg is on shell with a physical polarisation, and B(eps -> k)
= 0 at tree level. This script edits a scratch output so that the
polarisation vector of one external vector leg becomes

    eps -> A eps + B |eps| k/|k|      (|.|: Euclidean norm in the frame)

separately where the loop amplitudes and their counterterms are built
(helas_calls_ampb_*.f, mp_helas_calls_ampb_*.f; "loop side") and where the
Born amplitudes of the bound-state projection are built (ONIA_BORN_AMPS and
MP_ONIA_BORN_AMPS of onia_loop.f, from which the effective Born, the Born
and the colour-correlated Borns of ONIA_IR_POLES come; "Born side"). The
coefficients are read from the environment variable SW22_WARD at run time;
without it the output computes what it did before. Modes (per target leg):

  physical   no change;
  tree       Born side k only: the projected Born must vanish (reported as
             sqrt(Born(k)/Born(eps)), an amplitude ratio);
  shift      eps -> eps + k|eps|/|k| on both sides, a gauge transformation
             of the external polarisation: the Born, the virtual, its poles
             and the ONIA_IR_POLES prediction must not change. The change of
             the virtual is 2 Re <B|L(k)>;
  loop       loop side k only, Born side eps: V' = sum 2 Re <B(eps)|L(k)>,
             the one-loop amplitude with eps -> k contracted with the tree,
             must vanish: reported per Born alpha_s/(2 pi) and divided by
             max(1, |c_i|) of the physical virtual (c0, c1, c2). The loop
             side does not depend on the helicity h of the target, so the
             sum over h only probes B(sum_h eps_h), B of the linear
             polarisation e2 normal to the plane of (k, z axis). For an
             outgoing leg of a 2 -> 2 process this is the normal of the
             scattering plane, and the reflection through that plane makes
             <B(e2)|L(k)> vanish diagram by diagram: the mode is trivially
             satisfied there (kept to show it, see loop_h+/-);
  loop_h+    as loop, with the target's helicity on the Born side fixed to
  loop_h-    +1 (-1) for both h: V' = 2 sum 2 Re <B(eps_+-)|L(k)>, the
             non-trivial form of the test (vector targets);
  loop_noct  loop_h+ without the R2 and UV counterterm amplitudes (double
             precision, first point): whether the counterterms are a
             gauge-invariant set of their own;
  loop_half  loop_h+ with every second loop group (the loops MadLoop
             reduces together) left out (double precision, first point): a
             negative control, which must NOT vanish.

With --groups (double precision, first point) the script also evaluates the
contraction loop group by loop group, without the counterterms: per group
the physical contribution V_j and V'_j of loop (h summed) and loop_h+. The
V'_j of loop_h+ do not vanish one by one (the identity needs the sum); their
sum vanishes when the counterterms are a gauge-invariant set of their own
(loop_noct), and otherwise cancels against the counterterms.

The target legs are the external gluons and photons (VXXXXX of a massless
vector) and, for e+ e- processes, the virtual-photon current of the two
leptons (target 0: its current replaced by its momentum q, the conservation
of the hadronic electromagnetic current, q_mu H^mu = 0). Double precision
is CTModeRun 1 (no stability test), quadruple precision CTModeRun 4.

    python3 -I ward.py CASE --work DIR --out OUT.json [--npoints 2] [--qp-points 1] [--groups]

DIR holds the outputs (shared with frames.py; the edit is idempotent and
inactive without SW22_WARD).
"""
import argparse
import glob
import json
import math
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import swave22_lib as lib  # noqa: E402

olc = lib.olc

HELPER = 'helas_calls_zz_sw22.f'
HELPER_SOURCE = """\
C     The Ward check of docs/benchmarkfolder/research/swave22/ward.py,
C     added to a scratch output (not part of MadGraph's output). With
C     the environment variable SW22_WARD = "LEG AL BL AB BB DROP HB" the
C     polarisation vector EPS of the external vector leg LEG
C     (constituent numbering; LEG = 0: the current of legs 1 and 2,
C     e.g. the virtual photon of e+ e-) becomes A*EPS + B*|EPS|*K/|K|,
C     K its momentum (|.|: Euclidean norm of the components in the frame
C     of the point), with (A,B) = (AL,BL) where the loop amplitudes and
C     their counterterms are built (helas_calls_ampb_*.f) and (AB,BB)
C     in the Born amplitudes of the bound-state projection
C     (ONIA_BORN_AMPS of onia_loop.f). DROP = 1 drops the R2 and UV
C     counterterm amplitudes, DROP = 2 every second loop group, DROP =
C     10+J the counterterm amplitudes and every loop group but J (double
C     precision). HB = +1 or -1: in the Born amplitudes, the target's
C     polarisation is that of helicity HB whatever its helicity in the
C     helicity loop (HB = 0: unchanged). Unset: no change.
      MODULE SW22_WARD_MOD
      IMPLICIT NONE
      LOGICAL :: SW22_DONE = .FALSE., SW22_ON = .FALSE.
      INTEGER :: SW22_LEG = -1, SW22_DROP = 0, SW22_HB = 0
      REAL*8 :: SW22_C(2,2) = 0D0
      END MODULE SW22_WARD_MOD

      SUBROUTINE SW22_WARD_INIT()
      USE SW22_WARD_MOD
      IMPLICIT NONE
      CHARACTER*256 VAL
      INTEGER LN, ST
      IF (SW22_DONE) RETURN
      SW22_DONE=.TRUE.
      CALL GET_ENVIRONMENT_VARIABLE('SW22_WARD',VAL,LN,ST)
      IF (ST.NE.0.OR.LN.EQ.0) RETURN
      READ(VAL,*) SW22_LEG,SW22_C(1,1),SW22_C(2,1),SW22_C(1,2),
     & SW22_C(2,2),SW22_DROP,SW22_HB
      SW22_ON=.TRUE.
      WRITE(*,'(A,I3,4F7.2,2I4)') ' SW22_WARD ACTIVE',SW22_LEG,
     & SW22_C(1,1),SW22_C(2,1),SW22_C(1,2),SW22_C(2,2),SW22_DROP,SW22_HB
      END

      SUBROUTINE SW22_WARD_SET(SIDE,K,V)
      USE SW22_WARD_MOD
      IMPLICIT NONE
      INTEGER SIDE, I
      REAL*8 K(0:3), NV, NK, A, B
      COMPLEX*16 V(4)
      A=SW22_C(1,SIDE)
      B=SW22_C(2,SIDE)
      NV=0D0
      NK=0D0
      DO I=1,4
        NV=NV+ABS(V(I))**2
        NK=NK+K(I-1)**2
      ENDDO
      NV=SQRT(NV)
      NK=SQRT(NK)
      DO I=1,4
        V(I)=A*V(I)+B*(NV/NK)*K(I-1)
      ENDDO
      END

      SUBROUTINE SW22_WARD(SIDE,LEG,NSV,P,W)
      USE ALOHA_OBJECT
      USE SW22_WARD_MOD
      IMPLICIT NONE
      INTEGER SIDE, LEG, NSV
      REAL*8 P(0:3)
      TYPE(ALOHA) W
      CALL SW22_WARD_INIT()
      IF (.NOT.SW22_ON.OR.LEG.NE.SW22_LEG) RETURN
      IF (SIDE.EQ.2.AND.SW22_HB.NE.0) CALL VXXXXX(P,0D0,SW22_HB,NSV,W)
      CALL SW22_WARD_SET(SIDE,P,W%W)
      END

      SUBROUTINE SW22_WARDJ(SIDE,W)
      USE ALOHA_OBJECT
      USE SW22_WARD_MOD
      IMPLICIT NONE
      INTEGER SIDE, I
      TYPE(ALOHA) W
      REAL*8 Q(0:3)
      CALL SW22_WARD_INIT()
      IF (.NOT.SW22_ON.OR.SW22_LEG.NE.0) RETURN
      DO I=0,3
        Q(I)=DBLE(W%P(I))
      ENDDO
      CALL SW22_WARD_SET(SIDE,Q,W%W)
      END

      SUBROUTINE SW22_WARD_CT(AMPL,N)
      USE SW22_WARD_MOD
      IMPLICIT NONE
      INTEGER N
      COMPLEX*16 AMPL(N)
      CALL SW22_WARD_INIT()
      IF (SW22_ON.AND.(SW22_DROP.EQ.1.OR.SW22_DROP.GE.10))
     & AMPL(1:N)=(0D0,0D0)
      END

      SUBROUTINE SW22_WARD_LOOPS(LOOPRES,N,NG)
      USE SW22_WARD_MOD
      IMPLICIT NONE
      INTEGER N, NG, I
      COMPLEX*16 LOOPRES(N,NG)
      CALL SW22_WARD_INIT()
      IF (.NOT.SW22_ON) RETURN
      IF (SW22_DROP.EQ.2) THEN
        DO I=2,NG,2
          LOOPRES(1:N,I)=(0D0,0D0)
        ENDDO
      ELSEIF (SW22_DROP.GE.10) THEN
        DO I=1,NG
          IF (I.NE.SW22_DROP-10) LOOPRES(1:N,I)=(0D0,0D0)
        ENDDO
      ENDIF
      END

      SUBROUTINE MP_SW22_WARD_SET(SIDE,K,V)
      USE SW22_WARD_MOD
      IMPLICIT NONE
      INTEGER SIDE, I
      REAL*16 K(0:3), NV, NK, A, B
      COMPLEX*32 V(4)
      A=REAL(SW22_C(1,SIDE),KIND=16)
      B=REAL(SW22_C(2,SIDE),KIND=16)
      NV=0.0E0_16
      NK=0.0E0_16
      DO I=1,4
        NV=NV+ABS(V(I))**2
        NK=NK+K(I-1)**2
      ENDDO
      NV=SQRT(NV)
      NK=SQRT(NK)
      DO I=1,4
        V(I)=A*V(I)+B*(NV/NK)*K(I-1)
      ENDDO
      END

      SUBROUTINE MP_SW22_WARD(SIDE,LEG,NSV,P,W)
      USE ALOHA_OBJECT
      USE SW22_WARD_MOD
      IMPLICIT NONE
      INTEGER SIDE, LEG, NSV
      REAL*16 P(0:3), MPZERO
      PARAMETER (MPZERO=0.0E0_16)
      TYPE(MP_ALOHA) W
      CALL SW22_WARD_INIT()
      IF (.NOT.SW22_ON.OR.LEG.NE.SW22_LEG) RETURN
      IF (SIDE.EQ.2.AND.SW22_HB.NE.0)
     & CALL MP_VXXXXX(P,MPZERO,SW22_HB,NSV,W)
      CALL MP_SW22_WARD_SET(SIDE,P,W%W)
      END

      SUBROUTINE MP_SW22_WARDJ(SIDE,W)
      USE ALOHA_OBJECT
      USE SW22_WARD_MOD
      IMPLICIT NONE
      INTEGER SIDE, I
      TYPE(MP_ALOHA) W
      REAL*16 Q(0:3)
      CALL SW22_WARD_INIT()
      IF (.NOT.SW22_ON.OR.SW22_LEG.NE.0) RETURN
      DO I=0,3
        Q(I)=REAL(W%P(I),KIND=16)
      ENDDO
      CALL MP_SW22_WARD_SET(SIDE,Q,W%W)
      END
"""

VECTOR = re.compile(r'^(\s+)CALL (MP_)?VXXXXX\(P\(0,(\d+)\),ZERO,NHEL\(\d+\),([+-]1),W\((\d+)\)\)\s*$')
CURRENT = re.compile(r'^(\s+)CALL (MP_)?FFV\w*P0_3\(W\(([12])\),W\(([12])\),[^()]*,W\((\d+)\)\)\s*$')
EFFBORN = re.compile(r'^(\s+)CALL \w*ONIA_EFFECTIVE_BORN\(H,AMP\)\s*$')
GROUPSUM = re.compile(r'^(\s+)DO I=1,NLOOPGROUPS\s*$')
SUBR = re.compile(r'^\s+SUBROUTINE (\w+)')
INSERTED = re.compile(r'^\s+CALL (MP_)?SW22_\w+\(.*\)\s*$')
# version of the edit: an output edited by an older version is restored
# (the inserted lines removed) and edited again
PATCH_VERSION = 2


def _patch_lines(lines, side, only_in=None):
    """Insert the SW22 calls after the external vector wavefunctions and
    the lepton currents; only_in: a suffix of the subroutines to edit."""
    out, legs, current, current_sub = [], set(), False, None
    for line in lines:
        out.append(line)
        found = SUBR.match(line)
        if found:
            current_sub = found.group(1)
        if only_in and not (current_sub or '').endswith(only_in):
            continue
        m = VECTOR.match(line)
        if m:
            indent, mp, leg, nsv, wid = (m.group(1), m.group(2) or '', m.group(3),
                                         int(m.group(4)), m.group(5))
            out.append('%sCALL %sSW22_WARD(%d,%s,%d,P(0,%s),W(%s))\n'
                       % (indent, mp, side, leg, nsv, leg, wid))
            legs.add(int(leg))
            continue
        m = CURRENT.match(line)
        if m and {m.group(3), m.group(4)} == {'1', '2'}:
            indent, mp, wid = m.group(1), m.group(2) or '', m.group(5)
            out.append('%sCALL %sSW22_WARDJ(%d,W(%s))\n' % (indent, mp, side, wid))
            current = True
    return out, legs, current


def patch(pdir):
    """Edit the output (once) and return the target legs found on both sides
    (0: the lepton current) and the edited files."""
    record = os.path.join(pdir, 'sw22_ward_targets.json')
    if os.path.isfile(record):
        old = json.load(open(record))
        if old.get('version') == PATCH_VERSION:
            return old
        for name in old['files']:
            path = os.path.join(pdir, name)
            if name == HELPER:
                os.remove(path)
                continue
            lines = open(path).readlines()
            open(path, 'w').writelines(l for l in lines if not INSERTED.match(l))
        os.remove(record)
    loop_legs, born_legs, loop_cur, born_cur, files = set(), set(), False, False, []
    for path in sorted(glob.glob(os.path.join(pdir, 'helas_calls_ampb_*.f')) +
                       glob.glob(os.path.join(pdir, 'mp_helas_calls_ampb_*.f'))):
        lines, legs, cur = _patch_lines(open(path).readlines(), 1)
        open(path, 'w').writelines(lines)
        loop_legs |= legs
        loop_cur |= cur
        files.append(os.path.basename(path))
    path = os.path.join(pdir, 'onia_loop.f')
    lines, born_legs, born_cur = _patch_lines(open(path).readlines(), 2, only_in='ONIA_BORN_AMPS')
    open(path, 'w').writelines(lines)
    files.append('onia_loop.f')
    # the controls (double precision): the counterterm amplitudes dropped
    # before their contraction with the effective Born, and every second
    # loop group before the loop groups are summed
    path = os.path.join(pdir, 'loop_matrix.f')
    old = open(path).readlines()
    lines, n, g = [], 0, 0
    for i, line in enumerate(old):
        m = EFFBORN.match(line)
        if m:
            lines.append('%sCALL SW22_WARD_CT(AMPL,3*NCTAMPS)\n' % m.group(1))
            n += 1
        m = GROUPSUM.match(line)
        if m and i + 1 < len(old) and old[i + 1].strip() == 'LTEMP=.TRUE.':
            lines.append('%sCALL SW22_WARD_LOOPS(LOOPRES,3*NSQUAREDSO,NLOOPGROUPS)\n'
                         % m.group(1))
            g += 1
        lines.append(line)
    if n != 1 or g != 1:
        raise RuntimeError('%s: %d ONIA_EFFECTIVE_BORN calls and %d loop-group sums '
                           '(expected 1 and 1)' % (path, n, g))
    open(path, 'w').writelines(lines)
    files.append('loop_matrix.f')
    with open(os.path.join(pdir, HELPER), 'w') as f:
        f.write(HELPER_SOURCE)
    if loop_legs != born_legs or loop_cur != born_cur:
        raise RuntimeError('loop side %s/%s and Born side %s/%s differ'
                           % (sorted(loop_legs), loop_cur, sorted(born_legs), born_cur))
    targets = dict(legs=sorted(loop_legs), current=loop_cur, files=files + [HELPER],
                   version=PATCH_VERSION)
    json.dump(targets, open(record, 'w'))
    return targets


def constituent_labels(process):
    """{constituent leg: (physical leg, particle)} of a process string."""
    text = process.split('[')[0].split('/')[0]
    names = [t for t in text.split() if t != '>' and '=' not in t]
    labels, k = {}, 0
    for i, name in enumerate(names):
        for _ in range(2 if '(' in name else 1):
            k += 1
            labels[k] = (i + 1, name)
    return labels


LEPTONS = ('e+', 'e-', 'mu+', 'mu-')

# (AL, BL, AB, BB, DROP, HB) per mode, see SW22_WARD in HELPER_SOURCE
MODES_DP = [('tree', (1, 0, 0, 1, 0, 0)), ('shift', (1, 1, 1, 1, 0, 0)),
            ('loop', (0, 1, 1, 0, 0, 0)), ('loop_h+', (0, 1, 1, 0, 0, 1)),
            ('loop_h-', (0, 1, 1, 0, 0, -1)), ('loop_noct', (0, 1, 1, 0, 1, 1)),
            ('loop_half', (0, 1, 1, 0, 2, 1))]
# the modes evaluated at the first point only
FIRST_ONLY = ('loop_noct', 'loop_half')
MODES_QP = [('shift', (1, 1, 1, 1, 0, 0)), ('loop', (0, 1, 1, 0, 0, 0)),
            ('loop_h+', (0, 1, 1, 0, 0, 1)), ('loop_h-', (0, 1, 1, 0, 0, -1))]


def target_modes(modes, leg):
    """The modes of a target: the current (leg 0) has no helicity of its
    own, so no loop_h+/- and HB = 0 in the controls."""
    if leg:
        return modes
    return [(m, c[:5] + (0,)) for m, c in modes if m not in ('loop_h+', 'loop_h-')]


def groups_check(pdir, point, mu, leg, ngroups, pool, timeout):
    """The contraction loop group by loop group (counterterms dropped), double
    precision: the physical contribution V_j of group j and V'_j of loop
    (h summed, HB 0) and loop_h+ (HB +1, vector targets)."""
    from concurrent.futures import ThreadPoolExecutor

    def one(coef, j):
        env = dict(SW22_WARD='%d %g %g %g %g %d %d' % ((leg,) + coef[:4] + (10 + j, coef[4])))
        r, so = lib.run(pdir, [point], mu, env=env, timeout=timeout)
        if 'SW22_WARD ACTIVE' not in so:
            raise RuntimeError('the Ward edit is not active in %s' % pdir)
        return r[0]
    variants = [('physical', (1, 0, 1, 0, 0)), ('loop', (0, 1, 1, 0, 0))]
    if leg:
        variants.append(('loop_h+', (0, 1, 1, 0, 1)))
    out = dict(ngroups=ngroups)
    with ThreadPoolExecutor(pool) as ex:
        vals = {name: list(ex.map(lambda j, c=coef: one(c, j), range(1, ngroups + 1)))
                for name, coef in variants}
    size = [max(abs(r['finite_norm']), abs(r['single_norm'])) for r in vals['physical']]
    vmax = max(size)
    out['physical_max'] = vmax
    for name, _ in variants[1:]:
        w = [max(abs(r['finite_norm']), abs(r['single_norm'])) for r in vals[name]]
        order = sorted(range(ngroups), key=lambda j: -w[j])
        out[name] = dict(
            max=max(w), max_over_physical=max(w) / vmax,
            nonzero=sum(1 for x in w if x > 1e-10 * vmax),
            sum_finite=sum(r['finite_norm'] for r in vals[name]),
            sum_single=sum(r['single_norm'] for r in vals[name]),
            largest=[dict(group=j + 1, finite=vals[name][j]['finite_norm'],
                          single=vals[name][j]['single_norm'],
                          physical_finite=vals['physical'][j]['finite_norm'])
                     for j in order[:5]])
    return out


def measures(mode, phys, r):
    if mode == 'tree':
        return dict(amp_ratio=math.sqrt(abs(r['born'] / phys['born'])))
    if mode == 'shift':
        return dict(d_born=abs(r['born'] / phys['born'] - 1),
                    d_finite=abs(r['finite'] / phys['finite'] - 1),
                    d_single=abs(r['single_norm'] - phys['single_norm'])
                    / max(1., abs(phys['single_norm'])),
                    d_double=abs(r['double_norm'] - phys['double_norm'])
                    / max(1., abs(phys['double_norm'])),
                    d_prediction=max(abs(r['predicted_single_norm'] - phys['predicted_single_norm']),
                                     abs(r['predicted_double_norm'] - phys['predicted_double_norm'])))
    # loop, loop_h+/-, loop_noct, loop_half: the Born of the output is
    # unchanged (same Born, same norm)
    return dict(w_finite=abs(r['finite_norm']) / max(1., abs(phys['finite_norm'])),
                w_single=abs(r['single_norm']) / max(1., abs(phys['single_norm'])),
                w_double=abs(r['double_norm']) / max(1., abs(phys['double_norm'])),
                d_born=abs(r['born'] / phys['born'] - 1))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('case', choices=sorted(lib.CASES))
    ap.add_argument('--work', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--npoints', type=int, default=2, help='points in double precision')
    ap.add_argument('--qp-points', type=int, default=1, help='points in quadruple precision')
    ap.add_argument('--timeout', type=float, default=7200)
    ap.add_argument('--groups', action='store_true',
                    help='the contraction loop group by loop group (DP, first point)')
    ap.add_argument('--pool', type=int, default=4, help='concurrent drivers of --groups')
    args = ap.parse_args(argv)
    outdir, pdir, masses = lib.prepare(args.case, args.work)
    targets = patch(pdir)
    olc.build_driver(pdir)
    base, origin = lib.points(args.case, masses, max(args.npoints, args.qp_points))
    mu = lib.scale(args.case)
    labels = constituent_labels(lib.CASES[args.case]['process'])
    tlist = [(leg, '%s (leg %d)' % (labels[leg][1], labels[leg][0])) for leg in targets['legs']]
    # the current of legs 1 and 2 is a target only for a lepton pair: a quark
    # pair (u u~ > ...) also couples to the loops and emits the gluon, so its
    # s-channel current alone is not a gauge-invariant set
    if targets['current'] and all(labels[leg][1] in LEPTONS for leg in (1, 2)):
        tlist.append((0, 'e+ e- current (gamma*)'))
    result = lib.header(args.case, masses, base, origin)
    result.update(targets=[dict(leg=leg, label=label) for leg, label in tlist],
                  edited_files=targets['files'], modes={})

    def write():
        with open(args.out, 'w') as f:
            json.dump(result, f, indent=1)

    try:
        for prec, ctmode, npts, modes in (('DP', 1, args.npoints, MODES_DP),
                                          ('QP', 4, args.qp_points, MODES_QP)):
            if npts <= 0:
                continue
            lib.set_mode(outdir, ctmode)
            pts = base[:npts]
            t0 = time.time()
            phys, _ = lib.run(pdir, pts, mu, timeout=args.timeout)
            entry = result['modes'].setdefault(prec, dict(physical=phys, seconds=time.time() - t0,
                                                          targets={}))
            write()
            for leg, label in tlist:
                tres = entry['targets'].setdefault(label, {})
                for mode, coef in target_modes(modes, leg):
                    use = pts[:1] if mode in FIRST_ONLY else pts
                    env = dict(SW22_WARD='%d %g %g %g %g %d %d' % ((leg,) + coef))
                    t0 = time.time()
                    out, stdout = lib.run(pdir, use, mu, env=env, timeout=args.timeout)
                    if 'SW22_WARD ACTIVE' not in stdout:
                        raise RuntimeError('the Ward edit is not active in %s' % pdir)
                    rows = []
                    for i, r in enumerate(out):
                        m = measures(mode, phys[i], r)
                        rows.append(dict(point=i, result=r, **m))
                        print('%s %s %-26s %-9s pt %d %s code %d' % (
                            args.case, prec, label, mode, i,
                            ' '.join('%s %.1e' % (k, v) for k, v in m.items()), r['ret_code']),
                            flush=True)
                    tres[mode] = dict(seconds=time.time() - t0, points=rows)
                    write()
        if args.groups:
            lib.set_mode(outdir, 1)
            ngroups = int(re.search(r'NLOOPGROUPS=(\d+)',
                                    open(os.path.join(pdir, 'loop_matrix.f')).read()).group(1))
            result['groups'] = {}
            for leg, label in tlist:
                t0 = time.time()
                g = groups_check(pdir, base[0], mu, leg, ngroups, args.pool, args.timeout)
                g['seconds'] = time.time() - t0
                result['groups'][label] = g
                write()
                print('%s groups %-26s %d groups, max |V_j| %.2e; %s' % (
                    args.case, label, ngroups, g['physical_max'], '; '.join(
                        '%s: max |V\'_j|/max |V_j| %.1e, %d nonzero, sum %.1e %.1e' % (
                            k, g[k]['max_over_physical'], g[k]['nonzero'], g[k]['sum_finite'],
                            g[k]['sum_single']) for k in ('loop', 'loop_h+') if k in g)),
                    flush=True)
    finally:
        lib.set_mode(outdir, -1)
    # the largest value of each measure per precision and mode (the negative
    # control loop_half: the smallest, which must stay large)
    # (results MadLoop reports unstable, return code >= 400, are listed in
    # 'unstable' and left out)
    worst, unstable = {}, []
    for prec, entry in result['modes'].items():
        for label, tres in entry['targets'].items():
            for mode, data in tres.items():
                for row in data['points']:
                    if row['result']['ret_code'] >= 400 or \
                            entry['physical'][row['point']]['ret_code'] >= 400:
                        unstable.append(dict(precision=prec, target=label, mode=mode,
                                             point=row['point'],
                                             ret_code=row['result']['ret_code']))
                        continue
                    for k, v in row.items():
                        if k in ('point', 'result'):
                            continue
                        key = '%s %s %s' % (prec, mode, k)
                        agg = min if mode == 'loop_half' else max
                        worst[key] = agg(worst.get(key, v), v)
    result['worst'], result['unstable'] = worst, unstable
    result['finished'] = True
    write()
    print('%s summary: %s; unstable: %s' % (args.case, json.dumps(worst), json.dumps(unstable)),
          flush=True)


if __name__ == '__main__':
    main()

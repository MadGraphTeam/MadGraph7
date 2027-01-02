"""The instrumented copy of an output: ONIA_PW_SOFT_POLE prints one line per
soft link and can undo the crossing of a decaying state, chosen at run time by
the environment variable BCOV:
  (unset) the template's code
  R       without 'IF (ONIA_IN(ONIA_IPW).EQ.1) R=MQB/MQ'  (R -> 1/R undone)
  K       without 'IF (ONIA_IN(ONIA_IPW).EQ.1) K=-K'      (P -> -P undone)
  RK      without both
Only the copy (<output>_ctl) is edited, never the template or the output."""
import os, shutil
from common import olc, W, build

KLINE = '      IF (ONIA_IN(ONIA_IPW).EQ.1) K(0:3)=-K(0:3)\n'
RLINE = '      IF (ONIA_IN(ONIA_IPW).EQ.1) R=MQB/MQ\n'
DECL = '      REAL*8 MQ, MQB, R, MSUM, VK\n'
LAST = '            CIPI=CIPI+TERM\n          ENDIF\n        ENDIF\n      ENDDO\n      END\n'


def once(s, a, b):
    assert s.count(a) == 1, (s.count(a), a)
    return s.replace(a, b)


def copy(name):
    d, _ = build(name)
    c = d + '_ctl'
    if os.path.isdir(c):
        shutil.rmtree(c)
    shutil.copytree(d, c, symlinks=True)
    p = olc.subprocess_dir(c)
    path = os.path.join(p, 'onia_loop.f')
    s = open(path).read()
    i = s.index('ONIA_PW_SOFT_POLE(P_PHYS,PMASS,CMASS,CONTR')
    head, body = s[:i], s[i:]
    j = body.index(LAST) + len(LAST)
    body, tail = body[:j], body[j:]
    body = once(body, DECL, DECL + '      REAL*8 C0SAV\n      CHARACTER*8 BCOV\n')
    first = '      CONTR=0D0\n'
    body = once(body, first, "      CALL GET_ENVIRONMENT_VARIABLE('BCOV',BCOV)\n      WRITE(*,'(A)') 'PWS0'\n" + first)
    if KLINE in body:      # an output with a decaying state
        body = once(body, KLINE, KLINE.replace('.EQ.1)', ".EQ.1.AND.\n     & INDEX(BCOV,'K').EQ.0)"))
        body = once(body, RLINE, RLINE.replace('.EQ.1)', ".EQ.1.AND.\n     & INDEX(BCOV,'R').EQ.0)"))
    body = once(body, '        VK=-2D0*FAC*F*', '        C0SAV=CONTR\n        VK=-2D0*FAC*F*')
    body = once(body, LAST, LAST.replace('      ENDDO\n',
                "        WRITE(*,'(A,1X,A2,2I3,5ES25.16)') 'PWSL',PWS_LABEL(A),\n"
                "     &   PWS_KIND(L),KL,F,CONTR-C0SAV,R,MQ,MQB\n      ENDDO\n"))
    open(path, 'w').write(head + body + tail)
    olc.build_driver(p)
    return c, p


def evaluate(pdir, points, mu, variant=''):
    """run_points, with the soft links of each ONIA_IR_POLES call (per Born,
    units alpha_s/(2 pi)) as 'links'."""
    import subprocess
    env = dict(os.environ)
    env.pop('BCOV', None)
    if variant:
        env['BCOV'] = variant
    grab, run = [], subprocess.run

    def spy(*a, **k):
        r = run(*a, **dict(k, env=env))
        grab.append(r.stdout)
        return r
    olc.subprocess.run = spy
    try:
        res = olc.run_points(pdir, points, mu=mu)
    finally:
        olc.subprocess.run = run
    allk, buf = [], []
    for l in grab[0].splitlines():
        if l.startswith('PWS0'):      # a call of ONIA_PW_SOFT_POLE
            buf = []
        elif l.startswith('PWSL'):    # (links with F = 0 are skipped)
            f = l.split()
            buf.append(dict(label=f[1], kind={'1': 'D' if f[1] == '88' else 'Delta', '2': 'T'}[f[2]], leg=int(f[3]),
                            F=float(f[4]), contr=float(f[5]), R=float(f[6]), m_Q=float(f[7]), m_Qbar=float(f[8])))
        elif l.startswith('RESULT'):
            allk.append(buf)
            buf = []
    for r, links in zip(res, allk[len(allk) - len(res):]):
        r['links'] = [dict(k, contr=k['contr'] / r['born']) for k in links]
    return res

"""A loop-induced P wave against finite differences of the S wave: the
3PJ amplitudes that MadLoop projects (the dual derivative of every loop
amplitude, with the integrals of a doubled line) against the derivative of
the 3S1 amplitudes of the same constituents, the pair of the P-wave state
with a relative momentum +-h along x, y, z of its rest frame:
   B(3PJ, J_z) = sum_(L_z,S_z) <1 L_z; 1 S_z|J J_z> sum_i eps^i(L_z) dS(S_z)/dq^i,
eps(L_z) the directions of the P-wave output in the rest frame of the pair.
Both outputs have the same constituent process, hence the same loop
amplitudes and colour matrix. The comparison is colour-weighted,
W_I = sum_J CF(I,J) conj(B_J), and of |M|^2: single colour-stripped loop
amplitudes of the S wave grow like 1/q (Coulomb-like terms whose colour
vanishes after the projection), which W removes.

    python3 -I pw_fd.py PWAVE_OUT SWAVE_OUT K H [H ...]

K is the bound state (1-based, in the order of the process) that is the P
wave in PWAVE_OUT and the 3S1 state in SWAVE_OUT. Both outputs (standalone,
built with tools/onia_loop_check.py) are copied (PWAVE_OUT_fd,
SWAVE_OUT_fd<K>) and patched:
- ONIA_LI_COPY writes the projected amplitudes BL/sqrt(FACT) (finite part)
  of each pair IP of a signature of the other helicities and a J_z
  combination, and the P-wave copy its directions EPSLZ;
- in the S-wave copy only bound state K gets the relative momentum
  (ONIA_CONSTITUENT_MOMENTA).
The point: the decaying state at rest (onia_loop_check.decay_points),
CTModeRun 1 (double precision, TIRust).
"""
import math, os, re, shutil, subprocess, sys
REPO = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(REPO, 'tools'))
import onia_loop_check as olc


def cg(lz, sz, j, jz):
    """<1 lz; 1 sz|j jz>, the table of MadGraph's CLEBSCH_GORDAN (Condon-Shortley)"""
    if jz != lz + sz:
        return 0.
    if j == 2:
        if lz == 0 and sz == 0:
            return math.sqrt(2. / 3.)
        if lz == 0 or sz == 0:
            return 1. / math.sqrt(2.)
        return 1. if lz == sz else 1. / math.sqrt(6.)
    if j == 1:
        if lz == 1 or sz == -1:
            return 1. / math.sqrt(2.)
        if lz == -1 or sz == 1:
            return -1. / math.sqrt(2.)
        return 0.
    return -1. / math.sqrt(3.) if lz == 0 else 1. / math.sqrt(3.)


def boost(v, b):
    """the 4-vector v (complex components) boosted with the velocity b"""
    b2 = sum(x * x for x in b)
    if b2 == 0:
        return list(v)
    g = 1. / math.sqrt(1. - b2)
    bp = sum(b[i] * v[i + 1] for i in range(3))
    f = (g - 1.) * bp / b2 + g * v[0]
    return [g * (v[0] + bp)] + [v[i + 1] + f * b[i] for i in range(3)]


def patch(src, dst, pwave, k=None):
    if not os.path.isdir(dst):
        shutil.copytree(src, dst, symlinks=True)
    pdir = olc.subprocess_dir(dst)
    path = os.path.join(pdir, 'onia_loop.f')
    s = open(path).read()
    if 'pw_fd.py' not in s:
        prefix = open(os.path.join(pdir, 'proc_prefix.txt')).read().strip()
        a = s.index('      SUBROUTINE %sONIA_LI_COPY(IP,AMPL)' % prefix)
        b = s.index('\n      END\n', a)
        body = s[a:b]
        dump = ["C     pw_fd.py: the projected amplitudes",
                "      WRITE(*,'(A,I4,ES26.17)') 'BLDF',IP,FACT"]
        if pwave:
            body = body.replace('      INTEGER T, O\n',
                                '      INTEGER T, O, II, JJ\n      COMPLEX*16 EPSLZ(0:3,3)\n'
                                '      COMMON/%sPW_EPS/EPSLZ\n' % prefix, 1)
            dump += ["      IF (IP.EQ.1) THEN",
                     "        DO JJ=1,3",
                     "          WRITE(*,'(A,I3,8ES26.17)') 'EPSD',JJ,(EPSLZ(II,JJ),II=0,3)",
                     "        ENDDO",
                     "      ENDIF"]
        else:
            body = body.replace('      INTEGER T, O\n', '      INTEGER T, O, II\n', 1)
        dump += ["      DO II=1,NLOOPAMPS",
                 "        WRITE(*,'(A,2I5,2ES26.17)') 'BLD',IP,II,AMPL(1,II)/SQRT(FACT)",
                 "      ENDDO"]
        s = s[:a] + body + '\n' + '\n'.join(dump) + s[b:]
        if not pwave:
            for name in ('ONIA_CONSTITUENT_MOMENTA(P_PHYS,P)', 'MP_ONIA_CONSTITUENT_MOMENTA(P_PHYS,P)'):
                a = s.index('      SUBROUTINE %s%s' % (prefix, name))
                b = s.index('\n      END\n', a)
                body = s[a:b]
                body2 = body.replace('DO K=1,ONIA_NONIA', 'DO K=%d,%d' % (k, k), 1)
                assert body2 != body
                s = s[:a] + body2 + s[b:]
        open(path, 'w').write(s)
        if os.path.isfile(os.path.join(pdir, 'ml_points_driver.mk')):
            olc.make(pdir, 'ml_points_driver', 'ml_points_driver.mk')
        else:
            olc.build_driver(pdir)
    olc.set_reduction(dst, [9], {'CTModeRun': 1})
    return pdir


def run(pdir, point, mu, relmom=None):
    lines = ['1', '%.17e' % mu] + [' '.join('%.17e' % c for c in v) for v in point]
    cmd = [os.path.join(pdir, 'ml_points_driver')]
    if relmom is not None:
        cmd += ['--relmom'] + ['%.17e' % q for q in relmom]
    out = subprocess.run(cmd, cwd=pdir, input='\n'.join(lines) + '\n', capture_output=True,
                         text=True, check=True).stdout
    bl, eps, fact = {}, {}, None
    for l in out.splitlines():
        f = l.split()
        if l.startswith('BLD '):
            bl[(int(f[1]), int(f[2]))] = complex(float(f[3]), float(f[4]))
        elif l.startswith('EPSD'):
            eps[int(f[1])] = [complex(float(f[2 + 2 * i]), float(f[3 + 2 * i])) for i in range(4)]
        elif l.startswith('BLDF'):
            fact = float(f[2])
    return bl, eps, fact


def data(pdir):
    text = open(os.path.join(pdir, 'onia_loop_data.inc')).read()
    def ints(name):
        return [int(x) for x in re.search(r'DATA %s/([^/]*)/' % name, text, re.S).group(1)
                .replace('$', ' ').replace('\n', ' ').split(',')]
    nonia = int(re.search(r'ONIA_NONIA=(\d+)', text).group(1))
    jz = ints('ONIA_JZ')
    mapping = ints('ONIA_MAPPING')
    return dict(nothers=int(re.search(r'ONIA_NOTHERS=(\d+)', text).group(1)),
                iden=int(re.search(r'ONIA_IDEN=(\d+)', text).group(1)), j=ints('ONIA_J'),
                phys=[mapping[q - 1] for q in ints('ONIA_Q1')],
                t=[tuple(jz[nonia * t:nonia * t + nonia]) for t in range(len(jz) // nonia)])


def colour_matrix(outdir, prefix):
    res = os.path.join(outdir, 'SubProcesses', 'MadLoop5_resources')
    num = [list(map(int, l.split())) for l in open(os.path.join(res, prefix + 'ColorNumFactors.dat'))
           if l.strip()]
    den = [list(map(int, l.split())) for l in open(os.path.join(res, prefix + 'ColorDenomFactors.dat'))
           if l.strip()]
    return [[(n / abs(d)) * (1j if d < 0 else 1) for n, d in zip(rn, rd)] for rn, rd in zip(num, den)]


def weighted(cf, b, ip, n):
    """W_I = sum_J CF(I,J) conj(B_J) of the pair ip, and Re sum_I B_I W_I"""
    w = [sum(cf[i][j] * b[(ip, j + 1)].conjugate() for j in range(n) if cf[i][j]) for i in range(n)]
    return w, sum((b[(ip, i + 1)] * w[i]).real for i in range(n))


def main(pw_out, sw_out, k, steps):
    ppd = patch(pw_out, pw_out.rstrip('/') + '_fd', True)
    spd = patch(sw_out, sw_out.rstrip('/') + '_fd%d' % k, False, k)
    m = olc.driver_masses(ppd)
    dp, ds = data(ppd), data(spd)
    jp = dp['j'][k - 1]
    point = olc.decay_points(m[1:], m[0], count=1)[0]
    bp, eps, fact = run(ppd, point, m[0])
    nloop = max(i for _, i in bp)
    prefix = open(os.path.join(ppd, 'proc_prefix.txt')).read().strip()
    cf = colour_matrix(pw_out.rstrip('/') + '_fd', prefix)
    nip = dp['nothers'] * len(dp['t'])
    msq_p, wp = 0., {}
    for ip in range(1, nip + 1):
        wp[ip], ms = weighted(cf, bp, ip, nloop)
        msq_p += ms
    me = olc.run_points(ppd, [point], mu=m[0], warmup=0)[0]['finite']
    print('P-wave state %d (J=%d): |M|^2 from its projected amplitudes and CF %.15e, MadLoop %.15e (%.1e)'
          % (k, jp, fact * msq_p / dp['iden'], me, fact * msq_p / dp['iden'] / me - 1), flush=True)
    # the directions in the rest frame of the P-wave state
    kp = point[dp['phys'][k - 1] - 1]
    v = [-kp[i + 1] / kp[0] for i in range(3)]
    erest = {ilz: boost(eps[ilz], v) for ilz in eps}
    mpw = math.sqrt(kp[0] ** 2 - sum(x * x for x in kp[1:]))
    for h in steps:
        # the S-wave pair with the relative momentum has the mass 2 sqrt(m^2+h^2)
        mq = list(m)
        mq[dp['phys'][k - 1] - 1] = 2 * math.sqrt((mpw / 2) ** 2 + h * h)
        pq = olc.decay_points(mq[1:], mq[0], count=1)[0]
        deriv = {}
        for axis in range(3):
            res = []
            for sign in (1., -1.):
                q = [0., 0., 0.]
                q[axis] = sign * h
                res.append(run(spd, pq, m[0], relmom=q)[0])
            for key in res[0]:
                deriv[(axis,) + key] = (res[0][key] - res[1][key]) / (2 * h)
        bfd = {}
        for ip in range(1, nip + 1):
            o = (ip - 1) % dp['nothers'] + 1
            t = dp['t'][(ip - 1) // dp['nothers']]
            for i in range(1, nloop + 1):
                fd = 0j
                for lz in (-1, 0, 1):
                    for sz in (-1, 0, 1):
                        c = cg(lz, sz, jp, t[k - 1])
                        if not c:
                            continue
                        ts = list(t)
                        ts[k - 1] = sz
                        ips = ds['t'].index(tuple(ts)) * ds['nothers'] + o
                        e = erest[lz + 2]
                        fd += c * sum(e[a + 1] * deriv[(a, ips, i)] for a in range(3))
                bfd[(ip, i)] = fd
        num = den = msq_fd = 0.
        for ip in range(1, nip + 1):
            wfd, ms = weighted(cf, bfd, ip, nloop)
            msq_fd += ms
            for i in range(nloop):
                num += abs(wfd[i] - wp[ip][i]) ** 2
                den += abs(wp[ip][i]) ** 2
        print('h = %.1e GeV: colour-weighted amplitudes |W_FD - W_dual|/|W_dual| %.2e;'
              ' |M|^2 FD / dual - 1 %+.2e' % (h, math.sqrt(num / den), msq_fd / msq_p - 1), flush=True)


if __name__ == '__main__':
    main(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]), int(sys.argv[3]),
         [float(x) for x in sys.argv[4:]])

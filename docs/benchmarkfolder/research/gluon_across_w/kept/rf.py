"""rf.py CASE:REPO:GAUGE[:M] ... : generate (copy REPO = base | head | patched of the code, in $X), build, run at new
phase-space points of our own (sequential two-body decays, own seed). M: no split orders (sums all orders; mixed Born).
Records: data/CASE_REPO_GAUGE[M].json."""
import json, math, os, random, re, shutil, subprocess, sys, time
W, X, C = (os.environ[k] for k in 'WXC')
sys.path.insert(0, X + '/head/tools')
import onia_loop_check as olc
TIRUST = '/shared/external/madloop_onia/madgraph7_madloop_onia/HEPTools/tirust/lib'
WIDTHS = {23: 0., 24: 0., 25: 0.}
CASES = {
    'udpsics': ('u d~ > Jpsi(1|3S11) c s~ / t t~', (20., 150.)),
    'usbc': ('u s > Bc+(1|1S01) d b / t t~', (35., 260.)),
    'ddpsi8': ('d d~ > Jpsi(1|3S18) g / h t t~ QED=2 QCD=1', (13., 70., 400.)),
    'udupsw': ('u d~ > Upsilon(1|3S11) w+ g / z h g0 t t~ QED=3 QCD=1', (130., 600.)),
    'csupsw': ('c s~ > Upsilon(1|3S11) w+ g / z h g0 t t~ QED=3 QCD=1', (130., 600.)),
    'sspsi8_sum': ('s s~ > Jpsi(1|3S18) g / a z h t t~ QED=2 QCD=3', (14., 60.)),
    'sspsi8_gg': ('s s~ > Jpsi(1|3S18) g / a z h t t~ QED=0 QCD=3', (14., 60.)),
    'sspsi8_ww': ('s s~ > Jpsi(1|3S18) g / a z h t t~ QED=2 QCD=3 QED^2==4', (14., 60.)),
    'ssZ_sum': ('s s~ > Jpsi(1|3S18) g / a h w+ w- t t~ QED=2 QCD=3', (14., 60.)),
    'ssZ_gg': ('s s~ > Jpsi(1|3S18) g / a z h w+ w- t t~ QED=0 QCD=3', (14., 60.)),
    'ssZ_zz': ('s s~ > Jpsi(1|3S18) g / a h w+ w- t t~ QED=2 QCD=1', (14., 60.)),
    'usbca': ('u s > Bc+(1|1S01) d b a / t t~', (40.,)),
    'sszg': ('s s~ > Jpsi(1|3S11) z g / a h t t~ QED=3 QCD=1', (150.,)),
    'psissg': ('Jpsi(1|3S11) > s s~ g / a z h t t~ QED=2 QCD=1', None),
    'sschi1z': ('s s~ > chic1(1|3P11) z / a h t t~ QED=3 QCD=0', (150.,)),
    'evg': ('u d~ > Jpsi(1|3S11) e+ ve g / z h t t~ QED=4 QCD=1', (250.,)),
}
KEYS = ('born', 'finite', 'single', 'double', 'finite_norm', 'single_norm', 'double_norm', 'predicted_single_norm',
        'predicted_double_norm', 'ao2pi', 'ret_code', 'accuracy', 'mu')


def make(pdir, target, makefile=None):
    cmd = ['make', '-j', '3', 'SHELL=%s' % shutil.which('bash')] + (['-f', makefile] if makefile else []) + [target]
    with open(os.path.join(pdir, 'make_%s.log' % target), 'w') as out:
        if subprocess.call(cmd, cwd=pdir, stdout=out, stderr=subprocess.STDOUT):
            raise RuntimeError('make %s failed in %s' % (target, pdir))


olc.make = make


def mg(repo, lines, log, bypass=False):
    open(log + '.mg', 'w').write('\n'.join(lines) + '\n')
    cwd = X + '/cwd_' + os.path.basename(log)
    os.makedirs(cwd, exist_ok=True)
    exe = [C + '/mg_sum.py'] if bypass else ['%s/%s/bin/madgraph' % (X, repo)]
    with open(log, 'w') as out:
        st = subprocess.call([sys.executable] + exe + [log + '.mg'], stdout=out, stderr=subprocess.STDOUT, cwd=cwd,
                             env=dict(os.environ, MGREPO='%s/%s' % (X, repo)))
    shutil.rmtree(cwd, ignore_errors=True)
    text = re.sub(r'\x1b\[[0-9;]*m', '', open(log, errors='replace').read())
    return st, text


def build(name, repo, gauge, bypass):
    tag = '%s_%s_%s%s' % (name, repo, gauge, 'M' if bypass else '')
    d, log = '%s/%s' % (X, tag), '%s/logs/%s.log' % (C, tag)
    if not os.path.isfile(d + '/BUILT'):
        shutil.rmtree(d, ignore_errors=True)
        proc = CASES[name][0] if gauge == 'F' else CASES[name][0].replace(' g0 ', ' ')
        t = time.time()
        st, text = mg(repo, ['set gauge %s --no_save' % dict(U='unitary', F='Feynman')[gauge], 'import model loop_sm_onia-c_mass',
                             'set tirust %s --no_save' % TIRUST, 'generate %s [virt=QCD]' % proc, 'output standalone %s -f' % d], log, bypass)
        for l in text.splitlines():
            if re.search(r'are kept|Contributing diagrams generated|incomplete|loops of rank|not supported|resonance', l):
                print('SAID', tag, l.strip()[:330], flush=True)
        if st or 'Error detected' in text or 'Traceback' in text:
            raise RuntimeError('MadGraph failed, see ' + log)
        t1 = time.time()
        olc.build_driver(olc.subprocess_dir(d))
        open(d + '/BUILT', 'w').write('generation %.0f s, build %.0f s' % (t1 - t, time.time() - t1))
    print('BUILT', tag, open(d + '/BUILT').read(), flush=True)
    return tag, d, olc.subprocess_dir(d)


def two_body(P, M, m1, m2, rng):
    """P (mass M) -> m1 m2, isotropic in its rest frame."""
    k = math.sqrt(max(0., (M * M - (m1 + m2) ** 2) * (M * M - (m1 - m2) ** 2))) / (2 * M)
    c, f = rng.uniform(-.92, .92), rng.uniform(0., 2 * math.pi)
    s = math.sqrt(1 - c * c)
    n = (s * math.cos(f), s * math.sin(f), c)
    out = []
    for m, sg in ((m1, 1.), (m2, -1.)):
        e, v = math.sqrt(k * k + m * m), [sg * k * x for x in n]
        pv = sum(a * b for a, b in zip(P[1:], v))
        E = (P[0] * e + pv) / M
        f2 = (e + E) / (P[0] + M)
        out.append([E] + [v[i] + P[i + 1] * f2 for i in range(3)])
    return out


def final(P, M, masses, rng):
    if len(masses) == 1:
        return [P]
    if len(masses) == 2:
        return two_body(P, M, masses[0], masses[1], rng)
    rest = sum(masses[1:])
    M2 = rest + (M - masses[0] - rest) * rng.uniform(.25, .85)
    a, b = two_body(P, M, masses[0], M2, rng)
    return [a] + final(b, M2, masses[1:], rng)


def points(m, energies, count=2, seed=20270102):
    rng, out = random.Random(seed), []
    if energies is None:
        return [[[m[0], 0., 0., 0.]] + final([m[0], 0., 0., 0.], m[0], m[1:], rng) for _ in range(4)]
    for e in energies:
        for _ in range(count):
            k = math.sqrt((e * e - (m[0] + m[1]) ** 2) * (e * e - (m[0] - m[1]) ** 2)) / (2 * e)
            inc = [[math.sqrt(k * k + m[0] ** 2), 0., 0., k], [math.sqrt(k * k + m[1] ** 2), 0., 0., -k]]
            out.append(inc + final([e, 0., 0., 0.], e, m[2:], rng))
    return out


def evaluate(d, p, pts, mode, mu):
    olc.set_reduction(d, [9], {'CTModeRun': mode, 'MLStabThres': '1.0d-3'})
    return [dict((k, r[k]) for k in KEYS) for q in pts for r in olc.run_points(p, [q], mu=mu * (q[0][0] + (q[1][0] if NIN == 2 else 0.)))]


def main(arg):
    f = arg.split(':')
    name, repo, gauge, bypass = f[0], f[1], f[2], 'M' in f[3:]
    try:
        tag, d, p = build(name, repo, gauge, bypass)
    except RuntimeError as e:
        print('NO OUTPUT', arg, str(e)[-400:], flush=True)
        return
    global NIN
    NIN = olc.driver_nincoming(p)
    if not os.environ.get('CARDWIDTHS'):
        olc.set_widths(d, WIDTHS)
    else:
        tag += '_W'
    pts = points(olc.driver_masses(p), CASES[name][1])
    runs = {}
    for label, mode, mu in (('DP', -1, 1.), ('QP', 4, 1.), ('DP2mu', -1, 2.)):
        t = time.time()
        try:
            runs[label] = evaluate(d, p, pts, mode, mu)
        except Exception as e:
            s = repr(e)
            k = s.find('loop library')
            print('FAILED', tag, label, s[max(0, k - 40):k + 60] if k >= 0 else s[-300:], flush=True)
            continue
        for i, r in enumerate(runs[label]):
            print('%-22s %-5s pt%d sqrt(s) %g born %.10e fin %.12f c1 %.9f c1-pred %+.2e c2-pred %+.2e code %d acc %.1e' % (
                tag, label, i, pts[i][0][0] + (pts[i][1][0] if NIN == 2 else 0.), r['born'], r['finite_norm'], r['single_norm'], r['single_norm'] - r['predicted_single_norm'],
                r['double_norm'] - r['predicted_double_norm'], r['ret_code'], r['accuracy']), flush=True)
        print('TIME', tag, label, '%.0f s' % (time.time() - t), flush=True)
    json.dump(dict(process=CASES[name][0], tag=tag, points=pts, runs=runs), open('%s/data/%s.json' % (C, tag), 'w'), indent=1)
    if not os.environ.get('KEEP'):
        shutil.rmtree(d, ignore_errors=True)
    print('DONE', tag, flush=True)


if __name__ == '__main__':
    for a in sys.argv[1:]:
        main(a)

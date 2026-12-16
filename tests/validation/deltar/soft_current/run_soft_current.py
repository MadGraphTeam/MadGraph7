#!/usr/bin/env python3
"""Soft-current test of the MG7 native MC kernels on 2->2 Born controls.

    python -I run_soft_current.py --top EXPORT --dy EXPORT --work DIR

EXPORT are completed MC@NLO-Delta exports (PYTHIA8) containing P0_gg_ttx and
P0_uux_ttx (--top) and P0_uux_emep (--dy). Each export is copied to
DIR/copies/ and the probe is built and run only there. The sources are
fingerprinted before and after the run and must be unchanged. See README.md
for the definitions of every reported quantity.
"""
import argparse, csv, hashlib, math, os, re, shutil, subprocess, sys
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CF, CA = 4.0 / 3.0, 3.0
# process -> (export key, P directory, Born PDG ids, histories' j_fks)
PROCS = {
    'gg_tt': ('top', 'P0_gg_ttx', (21, 21, 6, -6), (1, 2, 3, 4)),
    'uu_tt': ('top', 'P0_uux_ttx', (2, -2, 6, -6), (1, 2, 3, 4)),
    'uu_ee': ('dy', 'P0_uux_emep', (2, -2, 11, -11), (1, 2)),
}
SOFT_OMEGA = (0.1, 0.01, 0.001)
# MG7 classify_mc_kernel_limits: every native kernel is exactly 0 for
# xi_i_fks = 2 omega/sqrt(s) < 1e-6 (soft points belong to the G functions).
# Nominal soft energies are scaled by max(1, sqrt(s)/SOFT_REF) so the smallest
# xi is >= 2e-6 and the probe never sits on that classification threshold.
MG7_NONSOFT_XI = 1e-6
SOFT_REF = 1000.0
def soft_scale(s):
    return max(1.0, s / SOFT_REF)
# fatal tolerances (README, "Assertions")
TOL_SOFT = 2e-4       # max |R/E_exact - 1| at omega = 1e-3 GeV
CONV_FACTOR = 0.2     # dev(1e-3) <= CONV_FACTOR * dev(1e-2): power-law approach
TOL_MSCALE = 1e-3     # max |omega^2 M(1e-2) / omega^2 M(1e-3) - 1|
TOL_CAS = 1e-6        # colour conservation sum_n C_mn = C_m B
TOL_NULL_SOFT = 2e-4  # colour-singlet Born: |E_exact/sum M - 1| per direction at 1e-3 GeV
TOL_NULL_KT = 1e-2    # colour-singlet Born: |x_int(|eta|<1, k_T) - 1|
NULL_KT_FRAC = 0.1    # ... for k_T <= NULL_KT_FRAC * sqrt(s)
TOL_REPRO = 1e-6      # relative agreement with a reference scan (optional)


def fail(msg):
    sys.exit(f'ERROR: {msg}')


# ---------------------------------------------------------------- export setup
def read_card(path, pattern):
    vals = {}
    with open(path) as f:
        for ln in f:
            ln = ln.split('#')[0]
            m = re.match(pattern, ln)
            if m:
                vals[m.group(2).strip().lower()] = m.group(1).strip()
    return vals


def validate_export(src, key):
    run = read_card(os.path.join(src, 'Cards', 'run_card.dat'), r'^\s*(\S.*?)\s*=\s*(\w+)')
    need = {'parton_shower': 'pythia8', 'mcatnlo_delta': 'true', 'ickkw': '0', 'lpp1': '1', 'lpp2': '1'}
    for k, v in need.items():
        if run.get(k, '').lower() != v:
            fail(f'{src}: run_card {k} = {run.get(k)!r}, need {v}')
    if float(run['ebeam1']) != float(run['ebeam2']):
        fail(f'{src}: asymmetric beams')
    fks = open(os.path.join(src, 'Cards', 'FKS_params.dat')).read().split()
    try:
        kl = fks[fks.index('#MCExplicitKLSum') + 1].lower()
    except ValueError:
        kl = None
    if kl != '.true.':
        fail(f'{src}: FKS_params MCExplicitKLSum = {kl}, need .true.')
    for proc, (k, pdir, _, _) in PROCS.items():
        if k == key and not os.path.isdir(os.path.join(src, 'SubProcesses', pdir)):
            fail(f'{src}: missing SubProcesses/{pdir} for {proc}')
    return {k: run[k] for k in ('ebeam1', 'pdlabel', 'lhaid')}


def fingerprint(root):
    h = hashlib.sha256()
    for d, dirs, files in os.walk(root):
        dirs.sort()
        for name in sorted(files + [x for x in dirs if os.path.islink(os.path.join(d, x))]):
            p = os.path.join(d, name)
            st = os.lstat(p)
            h.update(f'{os.path.relpath(p, root)}\0{st.st_size}\0{st.st_mtime_ns}\n'.encode())
    return h.hexdigest()


def private_copy(src, dst):
    if os.path.exists(dst):
        fail(f'{dst} exists. Use a fresh --work directory.')
    shutil.copytree(src, dst, symlinks=True, ignore=shutil.ignore_patterns('Events', 'HTML', '*.tar.gz'))
    srcr = os.path.realpath(src)
    for d, dirs, files in os.walk(dst):
        for name in files + dirs:
            p = os.path.join(d, name)
            if os.path.islink(p) and os.path.realpath(p).startswith(srcr + os.sep):
                fail(f'{p} links into the source export')


def sh(cmd, cwd):
    r = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True)
    if r.returncode:
        fail(f'command failed in {cwd}:\n{" ".join(cmd)}\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}')
    return r.stdout


def build(pdir, src, nice):
    """Extract the unmodified limit-test helpers, compile with the export's
    own flags and link with the export's own object list."""
    text = open(os.path.join(pdir, 'test_soft_col_limits.f')).read()
    pat = re.compile(r'^      program test_soft_col_limits[ \t]*$', re.M)
    if len(pat.findall(text)) != 1:
        fail(f'{pdir}: test_soft_col_limits.f main program not found exactly once')
    with open(os.path.join(pdir, 'soft_current_helpers.f'), 'w') as f:
        f.write(pat.sub('      subroutine soft_current_unused_main', text))
    shutil.copy(os.path.join(HERE, 'soft_probe.f'), os.path.join(pdir, 'soft_current_probe.f'))
    comp = [l for l in sh(['make', '-n', '-B', 'test_soft_col_limits.o'], pdir).splitlines()
            if l.rstrip().endswith(' test_soft_col_limits.f')]
    link = [l for l in sh(['make', '-n', '-B', 'test_soft_col_limits'], pdir).splitlines()
            if ' -o test_soft_col_limits ' in l + ' ']
    if len(comp) != 1 or len(link) != 1:
        fail(f'{pdir}: cannot read compile/link commands from the makefile')
    srcr = os.path.realpath(src)
    if srcr in comp[0] or srcr in link[0]:
        fail(f'{pdir}: build commands reference the source export')
    cc = comp[0].split()[:-1]
    for s in ('soft_current_helpers', 'soft_current_probe'):
        sh(['nice', '-n', str(nice)] + cc + [f'{s}.f', '-o', f'{s}.o'], pdir)
    toks = link[0].split()
    i = toks.index('-o')
    toks[i + 1] = 'soft_probe'
    j = toks.index('test_soft_col_limits.o')
    toks[j:j + 1] = ['soft_current_helpers.o', 'soft_current_probe.o']
    for t in toks:
        if t.endswith('.o') and not os.path.exists(os.path.join(pdir, t)):
            # objects only the test executable needs are built from the copy's own source
            fsrc = t[:-2] + '.f'
            if not os.path.exists(os.path.join(pdir, fsrc)):
                fail(f'{pdir}: export object {t} is missing (export not compiled)')
            sh(['nice', '-n', str(nice)] + cc + [fsrc, '-o', t], pdir)
    sh(['nice', '-n', str(nice)] + toks, pdir)


# ---------------------------------------------------------------- scan
def directions(quick):
    etas = [float(e) for e in range(-3, 4)] if quick else [x * 0.25 for x in range(-12, 13)]
    phis = [0.003, math.pi / 2, math.pi - 0.003] if quick else \
        [0.003] + [k * math.pi / 4 for k in range(1, 4)] + [math.pi - 0.003]
    return [(math.tanh(e), p) for e in etas for p in phis]


def run_job(job, pdirs, logdir, nice, quick):
    proc, s, ct, mode, values = job
    dirs = directions(quick)
    lines = [f'{s} {ct}', str(len(dirs))] + [f'{c:.15f} {p:.15f}' for c, p in dirs]
    lines += [str(len(values) * (-1 if mode == 'kt' else 1)), ' '.join(map(str, values))]
    r = subprocess.run(['nice', '-n', str(nice), './soft_probe'], cwd=pdirs[proc], text=True,
                       input='\n'.join(lines) + '\n', capture_output=True, timeout=7200)
    tag = f'{proc}_{s:g}_{ct:g}_{mode}'
    with open(os.path.join(logdir, tag + '.log'), 'w') as f:
        f.write(r.stdout + r.stderr)
    out = dict(job=job, tag=tag, ok=r.returncode == 0 and 'DONE' in r.stdout, rows=[], hist=[], cas=[], meta={})
    hdr = None
    for ln in r.stdout.splitlines():
        t = ln.split()
        if ln.startswith('HDR'):
            hdr = t[1:]
        elif ln.startswith('ROW') and hdr:
            d = dict(zip(hdr, map(float, t[1:])))
            d.update(proc=proc, sqrts=s, costt=ct, mode=mode, kt_in=None)
            d['omega_nom'] = d['omega'] / soft_scale(s) if mode == 'soft' else None
            out['rows'].append(d)
        elif ln.startswith('HIST'):
            out['hist'].append(int(t[4]))
        elif ln.startswith('CAS'):
            out['cas'].append((int(t[1]), float(t[2]), float(t[3])))
        elif ln.startswith('BORN'):
            m = re.match(r'BORN B=\s*(\S+)\s+nu=\s*(\S+)\s+g=\s*(\S+)', ln)
            out['meta']['B'], out['meta']['g'] = float(m.group(1)), float(m.group(3))
        elif ln.startswith('META shower_mc'):
            out['meta'].update(shower=t[2], delta=t[3], ickkw=int(t[4]))
        elif ln.startswith('META ids_mass'):
            out['meta']['ids'] = tuple(int(x) for x in t[2:6])
        elif ln.startswith('FAILED'):
            out['meta']['failed'] = ln
    if mode == 'kt':
        for d in out['rows']:
            d['kt_in'] = min(values, key=lambda v: abs(v - d['kt']))
    return out


# ---------------------------------------------------------------- analysis
def finish_rows(res):
    for x in res['rows']:
        x['eta'] = math.atanh(max(-1 + 1e-15, min(1 - 1e-15, x['cosg'])))
        js = res['hist']
        x['MISR'] = sum(x[f'M{i+1}'] for i, j in enumerate(js) if j <= 2)
        x['MFSR'] = sum(x[f'M{i+1}'] for i, j in enumerate(js) if j > 2)
        x['M'] = x['MISR'] + x['MFSR']
        x['js'] = js


def integ(rs, f, etamax):
    """Trapezoid over eta in [-etamax, etamax] per phi, then over phi.
    Returns None if any phi row does not cover the full eta window."""
    byphi = defaultdict(list)
    for x in rs:
        if abs(x['eta']) <= etamax + 1e-9:
            byphi[round(x['phig'], 9)].append(x)
    if len(byphi) < 2:
        return None
    phis = sorted(byphi)
    vals = []
    for p in phis:
        l = sorted(byphi[p], key=lambda x: x['eta'])
        if abs(l[0]['eta'] + etamax) > 1e-6 or abs(l[-1]['eta'] - etamax) > 1e-6:
            return None
        vals.append(sum(0.5 * (f(a) + f(b)) * (b['eta'] - a['eta']) for a, b in zip(l, l[1:])))
    return sum(0.5 * (a + b) * (q - p) for a, b, p, q in zip(vals, vals[1:], phis, phis[1:]))


def ring(rs, f, g, eta):
    """phi-trapezoid of f over the two rings |eta| = eta, divided by that of g."""
    num = den = 0.0
    for sgn in (1, -1):
        l = sorted([x for x in rs if abs(x['eta'] - sgn * eta) < 1e-6], key=lambda x: x['phig'])
        if len(l) < 2:
            return None
        for a, b in zip(l, l[1:]):
            w = 0.5 * (b['phig'] - a['phig'])
            num += w * (f(a) + f(b))
            den += w * (g(a) + g(b))
    return num / den if den else None


def ratio(a, b):
    return None if a is None or b is None or b == 0 else a / b


def fmt(v):
    if v is None:
        return ''
    if isinstance(v, float):
        return f'{v:.6g}'
    return str(v)


SUMMARY_COLS = ['proc', 'sqrts', 'costt', 'kt', 'ndir', 'map_fail',
                'dev_RE_w1e-1', 'dev_RE_w1e-2', 'dev_RE_w1e-3', 'dev_Mscale', 'fsr_support_loss', 'below_nonsoft', 'xi_min',
                'x_eta0_phi90', 'x_ring_eta1', 'x_ring_eta3', 'x_int_eta1', 'x_int_eta3',
                'x_soft_int_eta1', 'x_soft_int_eta3',
                'colour_int_eta1', 'colour_int_eta3', 'kin_int_eta3', 'isr_int_eta3', 'fsr_int_eta3',
                'x_min', 'eta_at_min', 'phi_at_min', 'isr_dipole_dev']


def summarise(results):
    soft, out = {}, []
    for res in results:
        proc, s, ct, mode, _ = res['job']
        rs = res['rows']
        if mode != 'soft':
            continue
        by_w = {w: [x for x in rs if abs(x['omega_nom'] - w) < 1e-9 * max(1, w)] for w in SOFT_OMEGA}
        r3 = by_w[0.001]
        key2 = {(round(x['cosg'], 9), round(x['phig'], 9)): x for x in by_w[0.01]}
        dev = {w: max((abs(x['R'] / x['Eexact'] - 1) for x in by_w[w]), default=None) for w in SOFT_OMEGA}
        # per history: omega^2 M_h must be omega-independent wherever M_h != 0. A top-FSR
        # zero can also signal an accidental crossing of MG7's technical cut.
        msc, loss, isr_zero, below_xi = 0.0, 0, 0, 0
        for x in r3:
            y = key2[(round(x['cosg'], 9), round(x['phig'], 9))]
            for i, j in enumerate(res['hist']):
                a, b = y[f'M{i+1}'] * 1e-4, x[f'M{i+1}'] * 1e-6
                if b != 0:
                    msc = max(msc, abs(a / b - 1))
                elif a != 0 and j > 2 and x[f'xi{i+1}'] >= MG7_NONSOFT_XI:
                    loss += 1
                elif a != 0 and j > 2:
                    below_xi += 1
                elif a != 0:
                    isr_zero += 1
        sw = lambda x: x['omega'] ** 2 * (1 - x['cosg'] ** 2)  # fixed-k_T measure
        I = lambda key, e: integ(r3, lambda x: x[key] * sw(x), e)
        c90 = [x for x in r3 if abs(x['eta']) < 1e-6 and abs(x['phig'] - math.pi / 2) < 1e-6]
        mn = min(r3, key=lambda x: x['Eexact'] / x['M'])
        B, g = res['meta']['B'], res['meta']['g']
        isrdev = 0.0
        for x in r3:
            for i, j in enumerate(res['hist']):
                if j <= 2:
                    ca = CA if PROCS[proc][2][j - 1] == 21 else CF
                    w12 = 2.0 / (x['omega'] ** 2 * (1 - x['cosg'] if j == 1 else 1 + x['cosg']))
                    isrdev = max(isrdev, abs(x[f'M{i+1}'] / (g * g * B * ca * w12) - 1))
        row = dict(proc=proc, sqrts=s, costt=ct, kt=0, ndir=len(r3),
                   map_fail=sum(1 for x in rs for i in range(len(res['hist'])) if x[f'xi{i+1}'] < 0),
                   **{'dev_RE_w1e-1': dev[0.1], 'dev_RE_w1e-2': dev[0.01], 'dev_RE_w1e-3': dev[0.001]},
                   dev_Mscale=msc, fsr_support_loss=loss, isr_zero=isr_zero, below_nonsoft=below_xi,
                   xi_min=min(x[f'xi{i+1}'] for x in rs for i in range(len(res['hist']))),
                   x_eta0_phi90=ratio(c90[0]['Eexact'], c90[0]['M']) if c90 else None,
                   x_ring_eta1=ring(r3, lambda x: x['Eexact'] * sw(x), lambda x: x['M'] * sw(x), 1.0),
                   x_ring_eta3=ring(r3, lambda x: x['Eexact'] * sw(x), lambda x: x['M'] * sw(x), 3.0),
                   x_int_eta1=ratio(I('Eexact', 1), I('M', 1)), x_int_eta3=ratio(I('Eexact', 3), I('M', 3)),
                   colour_int_eta1=ratio(I('Eexact', 1), I('ELC', 1)),
                   colour_int_eta3=ratio(I('Eexact', 3), I('ELC', 3)),
                   kin_int_eta3=ratio(I('ELCF', 3), I('M', 3)),
                   isr_int_eta3=ratio(I('MISR', 3), I('Eexact', 3)),
                   fsr_int_eta3=ratio(I('MFSR', 3), I('Eexact', 3)),
                   x_min=mn['Eexact'] / mn['M'], eta_at_min=mn['eta'], phi_at_min=mn['phig'],
                   isr_dipole_dev=isrdev)
        row['x_soft_int_eta1'], row['x_soft_int_eta3'] = row['x_int_eta1'], row['x_int_eta3']
        soft[(proc, s, ct)] = row
        out.append(row)
    for res in results:
        proc, s, ct, mode, values = res['job']
        if mode != 'kt':
            continue
        sref = soft.get((proc, s, ct))
        for kt in values:
            rs = [x for x in res['rows'] if x['kt_in'] == kt]
            if not rs:
                continue
            I = lambda key, e: integ(rs, lambda x: x[key], e)
            c90 = [x for x in rs if abs(x['eta']) < 1e-6 and abs(x['phig'] - math.pi / 2) < 1e-6]
            row = dict(proc=proc, sqrts=s, costt=ct, kt=kt, ndir=len(rs),
                       map_fail=sum(1 for x in rs for i in range(len(res['hist'])) if x[f'xi{i+1}'] < 0),
                       x_eta0_phi90=ratio(c90[0]['R'], c90[0]['M']) if c90 else None,
                       x_ring_eta1=ring(rs, lambda x: x['R'], lambda x: x['M'], 1.0),
                       x_ring_eta3=ring(rs, lambda x: x['R'], lambda x: x['M'], 3.0),
                       x_int_eta1=ratio(I('R', 1), I('M', 1)), x_int_eta3=ratio(I('R', 3), I('M', 3)),
                       x_soft_int_eta1=sref and sref['x_int_eta1'], x_soft_int_eta3=sref and sref['x_int_eta3'],
                       colour_int_eta1=ratio(I('Eexact', 1), I('ELC', 1)),
                       colour_int_eta3=ratio(I('Eexact', 3), I('ELC', 3)),
                       kin_int_eta3=ratio(I('ELCF', 3), I('M', 3)),
                       isr_int_eta3=ratio(I('MISR', 3), I('R', 3)), fsr_int_eta3=ratio(I('MFSR', 3), I('R', 3)))
            out.append(row)
    out.sort(key=lambda r: (r['proc'], r['sqrts'], r['costt'], r['kt']))
    return out


def check_all(results, summary, quick, exp_rows):
    checks = []

    def chk(name, ok, detail, fatal=True):
        checks.append((name, bool(ok), detail, fatal))

    for res in results:
        proc, s, ct, mode, values = res['job']
        m = res['meta']
        chk(f'run {res["tag"]}', res['ok'] and not m.get('failed'), m.get('failed', 'ok'))
        if not res['ok']:
            continue
        chk(f'settings {res["tag"]}', m.get('shower') == 'PYTHIA8' and m.get('delta') == 'T' and m.get('ickkw') == 0,
            f"{m.get('shower')} delta={m.get('delta')} ickkw={m.get('ickkw')}")
        chk(f'process {res["tag"]}', m.get('ids') == PROCS[proc][2] and tuple(res['hist']) == PROCS[proc][3],
            f"ids={m.get('ids')} hist j={res['hist']}")
        bad = [x for x in res['rows'] if any(not math.isfinite(v) for k, v in x.items() if isinstance(v, float))]
        chk(f'finite {res["tag"]}', not bad, f'{len(bad)} non-finite rows')
        if mode == 'soft':
            n = len(directions(quick)) * len(SOFT_OMEGA)
            chk(f'complete {res["tag"]}', len(res['rows']) == n, f'{len(res["rows"])}/{n} rows')
            dv = max(abs(v / c - 1) for _, c, v in res['cas'])
            chk(f'colour conservation {res["tag"]}', dv < TOL_CAS, f'max |sum_n C_mn/(C_m B) - 1| = {dv:.1e}')
    for r in summary:
        tag = f"{r['proc']} {r['sqrts']:g} {r['costt']:g} kT={r['kt']:g}"
        chk(f'inverse maps {tag}', r['map_fail'] == 0, f"{r['map_fail']} failures")
        if r['kt'] == 0:
            d1, d2, d3 = r['dev_RE_w1e-1'], r['dev_RE_w1e-2'], r['dev_RE_w1e-3']
            chk(f'strict soft R/E {tag}', d3 < TOL_SOFT, f'max|R/E-1| at the lowest energy = {d3:.2e}')
            chk(f'soft convergence {tag}', d2 < 1e-6 or d3 <= CONV_FACTOR * d2,
                f'max|R/E-1| = {d1:.2e}, {d2:.2e}, {d3:.2e} at the three descending energies')
            chk(f'kernel soft scaling {tag}', r['dev_Mscale'] < TOL_MSCALE and r['isr_zero'] == 0,
                f"max|w^2 M_h(1e-2)/w^2 M_h(1e-3) - 1| = {r['dev_Mscale']:.1e} over nonzero kernels, "
                f"{r['isr_zero']} ISR kernels vanishing")
            chk(f'soft probe above MG7 nonsoft threshold {tag}',
                r['xi_min'] >= 2 * MG7_NONSOFT_XI * (1 - 1e-9) and r['below_nonsoft'] == 0,
                f"min xi_i_fks = {r['xi_min']:.3e} (MG7 zeroes kernels below {MG7_NONSOFT_XI:g}), "
                f"{r['below_nonsoft']} FSR kernels lost below it")
            chk(f'FSR kernels nonzero at the lowest energy {tag}', r['fsr_support_loss'] == 0,
                f"{r['fsr_support_loss']} (direction, FSR history) pairs lose kernel support "
                f"with xi >= {MG7_NONSOFT_XI:g}", fatal=False)
            chk(f'ISR = C_a x beam-beam dipole half {tag}', r['isr_dipole_dev'] < 1e-3,
                f"max dev {r['isr_dipole_dev']:.1e}", fatal=False)
        if r['proc'] == 'uu_ee':
            if r['kt'] == 0:
                res = [x for x in results if x['job'][:4] == ('uu_ee', r['sqrts'], r['costt'], 'soft')][0]
                dv = max(abs(x['Eexact'] / x['M'] - 1) for x in res['rows'] if abs(x['omega_nom'] - 1e-3) < 1e-12)
                chk(f'null control soft {tag}', dv < TOL_NULL_SOFT, f'max|E/M - 1| at the lowest energy = {dv:.1e}')
            elif r['kt'] <= NULL_KT_FRAC * r['sqrts'] and r['x_int_eta1'] is not None:
                chk(f'null control kT {tag}', abs(r['x_int_eta1'] - 1) < TOL_NULL_KT,
                    f"x_int(|eta|<1) = {r['x_int_eta1']:.4f}")
        elif r['kt'] == 0:
            chk(f'top overshoot present {tag}', r['x_int_eta3'] is not None and r['x_int_eta3'] < 1,
                f"x_int(|eta|<3) = {fmt(r['x_int_eta3'])}", fatal=False)
    return checks


def compare_reference(results, path, checks):
    ref = defaultdict(dict)
    with open(path) as f:
        for x in csv.DictReader(f):
            k = (x['proc'], float(x['sqrts']), float(x['costt']), x['mode'],
                 round(float(x['cosg']), 5), round(float(x['phig']), 5), round(float(x['omega']), 4))
            ref[k] = x
    worst, n = defaultdict(float), 0
    for res in results:
        for x in res['rows']:
            k = (x['proc'], x['sqrts'], x['costt'], x['mode'], round(x['cosg'], 5), round(x['phig'], 5),
                 round(x['omega'], 4))
            y = ref.get(k)
            if not y:
                continue
            n += 1
            pairs = [(c, c) for c in ('R', 'Eexact', 'ELC', 'ELCF')]
            pairs += [(f'M{i+1}', f'M{j}') for i, j in enumerate(x['js'])]
            for a, b in pairs:
                yv = float(y[b])
                if yv != 0 or x[a] != 0:
                    worst[a.rstrip('0123456789') if a.startswith('M') else a] = max(
                        worst[a.rstrip('0123456789') if a.startswith('M') else a],
                        abs(x[a] - yv) / max(abs(yv), 1e-300))
    detail = f'{n} matched rows, max rel diff ' + ', '.join(f'{k}={v:.1e}' for k, v in sorted(worst.items()))
    checks.append(('reproduces reference', n > 0 and max(worst.values(), default=1) < TOL_REPRO, detail, True))


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--top', required=True, help='export with P0_gg_ttx and P0_uux_ttx')
    ap.add_argument('--dy', required=True, help='export with P0_uux_emep')
    ap.add_argument('--work', required=True, help='new private work directory')
    ap.add_argument('--jobs', type=int, default=3, help='parallel probes (max 3)')
    ap.add_argument('--nice', type=int, default=15)
    ap.add_argument('--quick', action='store_true', help='reduced Born and direction grid')
    ap.add_argument('--reference', help='optional earlier scan CSV to reproduce')
    ap.add_argument('--top-sqrts', type=float, nargs='+', default=[360, 400, 500, 700, 1000, 2000])
    ap.add_argument('--top-costt', type=float, nargs='+', default=[0.0, 0.5, 0.9])
    ap.add_argument('--dy-sqrts', type=float, nargs='+', default=[91.2, 500])
    ap.add_argument('--dy-costt', type=float, nargs='+', default=[0.0, 0.5])
    ap.add_argument('--kt', type=float, nargs='+', default=[3, 6, 10, 20, 40])
    a = ap.parse_args()
    if not 1 <= a.jobs <= 3:
        fail('--jobs must be 1, 2 or 3')
    if a.quick:
        a.top_sqrts, a.top_costt, a.dy_sqrts, a.dy_costt = [400, 1000], [0.0, 0.5], [91.2, 500], [0.0]
    srcs = {'top': os.path.abspath(a.top), 'dy': os.path.abspath(a.dy)}
    work = os.path.abspath(a.work)
    for k, s in srcs.items():
        if not os.path.isdir(s):
            fail(f'{s} is not a directory')
        if work.startswith(os.path.realpath(s) + os.sep):
            fail('--work must not be inside an export')
    for tool in ('gfortran', 'make', 'nice'):
        if not shutil.which(tool):
            fail(f'{tool} not on PATH (source env.sh first)')
    cards = {k: validate_export(s, k) for k, s in srcs.items()}
    prints = {k: fingerprint(s) for k, s in srcs.items()}
    os.makedirs(os.path.join(work, 'logs'))
    pdirs = {}
    for k, s in srcs.items():
        private_copy(s, os.path.join(work, 'copies', k))
    for proc, (k, pd, _, _) in PROCS.items():
        pdirs[proc] = os.path.join(work, 'copies', k, 'SubProcesses', pd)
        print(f'building {proc} in {pdirs[proc]}', flush=True)
        build(pdirs[proc], srcs[k], a.nice)

    jobs = []
    for proc in PROCS:
        ss, cs = (a.dy_sqrts, a.dy_costt) if proc == 'uu_ee' else (a.top_sqrts, a.top_costt)
        for s in ss:
            for c in cs:
                jobs.append((proc, float(s), float(c), 'soft', [w * soft_scale(float(s)) for w in SOFT_OMEGA]))
                jobs.append((proc, float(s), float(c), 'kt', [float(k) for k in a.kt]))
    print(f'running {len(jobs)} probes on {a.jobs} cores at nice {a.nice}', flush=True)
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        results = list(ex.map(lambda j: run_job(j, pdirs, os.path.join(work, 'logs'), a.nice, a.quick), jobs))
    for res in results:
        finish_rows(res)

    raw_cols = ['proc', 'sqrts', 'costt', 'mode', 'kt_in', 'cosg', 'phig', 'eta', 'omega', 'kt', 'R', 'Eexact',
                'ELC', 'ELCF', 'MISR', 'MFSR', 'M'] + [f'M{i}' for i in range(1, 5)] + [f'xi{i}' for i in range(1, 5)]
    with open(os.path.join(work, 'raw.csv'), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(raw_cols + ['j_of_M'])
        for res in results:
            for x in res['rows']:
                w.writerow([fmt(x.get(c)) for c in raw_cols] + ['/'.join(map(str, res['hist']))])
    good = [r for r in results if r['ok']]
    cols = 'proc sqrts costt omega eta phig Eexact ELC ELCF MISR MFSR M'.split()
    with open(os.path.join(work, 'soft_directions.csv'), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(cols)
        for res in good:
            for x in res['rows']:
                if (x['mode'] == 'soft' and x['sqrts'] == 500. and x['costt'] == .5
                        and abs(x['omega'] - min(SOFT_OMEGA)) < 1.e-12):
                    w.writerow([fmt(x.get(c)) for c in cols])
    summary = summarise(good)
    with open(os.path.join(work, 'summary.csv'), 'w', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(SUMMARY_COLS)
        for r in summary:
            w.writerow([fmt(r.get(c)) for c in SUMMARY_COLS])
    checks = check_all(results, summary, a.quick, None)
    if a.reference:
        compare_reference(good, a.reference, checks)
    for k, s in srcs.items():
        checks.append((f'source export {k} unchanged', fingerprint(s) == prints[k], s, True))
    nfatal = sum(1 for _, ok, _, fat in checks if fat and not ok)
    with open(os.path.join(work, 'checks.txt'), 'w') as f:
        f.write(f'exports: top={srcs["top"]} {cards["top"]}\n         dy={srcs["dy"]} {cards["dy"]}\n')
        for name, ok, detail, fat in checks:
            f.write(f'{"PASS" if ok else ("FAIL" if fat else "NOTE")}  {name}: {detail}\n')
        f.write(f'\n{"ALL ASSERTIONS PASSED" if nfatal == 0 else f"{nfatal} ASSERTIONS FAILED"}\n')
    for name, ok, detail, fat in checks:
        if not ok:
            print(f'{"FAIL" if fat else "NOTE"}  {name}: {detail}')
    print(f'{len(checks)} checks, {nfatal} fatal failures. Results in {work}/summary.csv, checks.txt')
    sys.exit(1 if nfatal else 0)


if __name__ == '__main__':
    main()

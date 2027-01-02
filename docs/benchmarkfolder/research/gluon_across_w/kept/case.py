"""case.py NAME VARIANT ...: generate, build and run; data/NAME_VARIANT.json.
Variants: rule (code of $MGW), keep (photon loops forced), leave (photon loops left out)."""
import json, math, os, re, shutil, subprocess, sys, time
W, OUT = os.environ['MGW'], os.environ['OUT']
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(W, 'tools'))
import onia_loop_check as olc
STUDY = os.path.join(W, 'docs/benchmarkfolder/research/gluon_across_w/data')
TIRUST = '/shared/external/madloop_onia/madgraph7_madloop_onia/HEPTools/tirust/lib'
WIDTHS = {23: 0., 24: 0., 25: 0.}
KEYS = ('born', 'finite', 'single', 'finite_norm', 'single_norm', 'double_norm', 'predicted_single_norm',
        'predicted_double_norm', 'ao2pi', 'ret_code', 'accuracy', 'mu')
P2 = (20., 150.)
CASES = {  # name: (process, orders, energies or None for a decay, study record)
    'psi_ug': ('u u~ > Jpsi(1|3S11) g / t t~', 'QED=2 QCD=1', P2, 'psi_ug'),
    'psi8_ug': ('u u~ > Jpsi(1|3S18) g / t t~', 'QED=2 QCD=1', P2, 'psi8_ug'),
    'ups_ccg': ('Upsilon(1|3S11) > c c~ g / t t~', 'QED=2 QCD=1', None, 'ups_ccg'),
    'z_bcbc': ('z > Bc+(1|1S01) Bc-(1|1S01) / a h t t~', 'QED=3 QCD=0', None, 'z_bcbc'),
    'psi3p0_ug': ('u u~ > Jpsi(1|3P08) g / z h t t~', 'QED=2 QCD=1', P2, None),
    'psi3p2_ug': ('u u~ > Jpsi(1|3P28) g / z h t t~', 'QED=2 QCD=1', P2, None),
    'psi1p1_ug': ('u u~ > etac(1|1P18) g / z h t t~', 'QED=2 QCD=1', P2, None),
    'bcbc_a': ('u u~ > Bc+(1|1S01) Bc-(1|1S01) / z h t t~', 'QED=2 QCD=2', P2, None),
    'bcbc_z': ('u u~ > Bc+(1|1S01) Bc-(1|1S01) / a h t t~', 'QED=2 QCD=2', P2, None),
    'h_bcbc': ('h > Bc+(1|1S01) Bc-(1|1S01) / z t t~', 'QED=3 QCD=0', None, None),
    'h_psipsi': ('h > Jpsi(1|3S11) Jpsi(1|3S11) / z t t~', 'QED=3 QCD=0', None, None),
    'h_psicc': ('h > Jpsi(1|3S11) c c~ / z t t~', 'QED=3 QCD=0', None, None),
    'chib0_ccg': ('chib0(1|3P01) > c c~ g / z h t t~', 'QED=2 QCD=1', None, None),
    'ups_psi8g': ('Upsilon(1|3S11) > Jpsi(1|3S18) g / z h t t~', 'QED=2 QCD=1', None, None),
    'ups_chic8g': ('Upsilon(1|3S11) > Jpsi(1|3P08) g / z h t t~', 'QED=2 QCD=1', None, None),
    'ups_eta8g': ('Upsilon(1|3S11) > etac(1|1S08) g / z h t t~', 'QED=2 QCD=1', None, None),
    'psi_wg': ('u d~ > Jpsi(1|3S11) w+ g / z h t t~', 'QED=3 QCD=1', (200.,), None),
    'uu_chic1': ('u u~ > chic1(1|3P11) / h t t~', 'QED=2 QCD=0', (0.,), None),
    'bb_chic1g': ('b b~ > chic1(1|3P11) g / h t t~', 'QED=2 QCD=1', P2, None),
    'ups3p0_ccg': ('Upsilon(1|3P08) > c c~ g / z h t t~', 'QED=2 QCD=1', None, None),
    'chib8_psig': ('Upsilon(1|3P08) > Jpsi(1|3S11) g / z h t t~', 'QED=2 QCD=1', None, None),
    'chib8_chicg': ('chib0(1|3P01) > Jpsi(1|3P08) g / z h t t~', 'QED=2 QCD=1', None, None),
    'psi_uug': ('Jpsi(1|3S11) > u u~ g / z h t t~', 'QED=2 QCD=1', None, None),
    'psi8_uug': ('Jpsi(1|3S18) > u u~ g / z h t t~', 'QED=2 QCD=1', None, None),
    'psi8_wg': ('u d~ > Jpsi(1|3S18) w+ g / z h t t~', 'QED=3 QCD=1', (200.,), None),
    'psi_ag': ('u u~ > Jpsi(1|3S11) a g / z h t t~', 'QED=3 QCD=1', (20.,), None),
    'eta8_ag': ('u u~ > etac(1|1S08) a g / z h t t~', 'QED=3 QCD=1', (20.,), None),
    'ee_bcbc': ('e+ e- > Bc+(1|1S01) Bc-(1|1S01) / z h t t~', 'QED=4 QCD=0', P2, None),
    'ee_psieta': ('e+ e- > Jpsi(1|3S11) etac(1|1S01) / z h t t~', 'QED=4 QCD=0', P2, None),
    'psi_cc': ('u u~ > Jpsi(1|3S11) c c~ / z h t t~', 'QED=2 QCD=2', (20.,), None),
    'psi_ups': ('u u~ > Jpsi(1|3S18) Upsilon(1|3S18) / z h t t~', 'QED=2 QCD=2', (40.,), None),
    'ug_psiu': ('u g > Jpsi(1|3S18) u / z h t t~', 'QED=2 QCD=1', P2, None),
    'psi_ev': ('u d~ > Jpsi(1|3S11) e+ ve / z h t t~', 'QED=4 QCD=0', (200.,), None),
    'psi_evg': ('u d~ > Jpsi(1|3S11) e+ ve g / z h t t~', 'QED=4 QCD=1', (200.,), None),
    'psi_mixed': ('u u~ > Jpsi(1|3S11) / z h t t~', 'QED=2 QCD=2', (0.,), None),
    'ug_psi1u': ('u g > Jpsi(1|3S11) u / z h t t~', 'QED=2 QCD=1', P2, None),
    'ug_eta8u': ('u g > etac(1|1S08) u / z h t t~', 'QED=2 QCD=1', P2, None),
    'eta8_uug': ('etac(1|1S08) > u u~ g / z h t t~', 'QED=2 QCD=1', None, None),
    'eta8ups': ('u u~ > etac(1|1S08) Upsilon(1|3S18) / z h t t~', 'QED=2 QCD=2', (40.,), None),
    'psi8_ss': ('Jpsi(1|3S18) > s s~ / z h t t~', 'QED=2 QCD=2', None, None),
}


def make(pdir, target, makefile=None):
    cmd = ['make', '-j', os.environ.get('NJ', '3'), 'SHELL=%s' % shutil.which('bash')] + (['-f', makefile] if makefile else []) + [target]
    with open(os.path.join(pdir, 'make_%s.log' % target), 'w') as out:
        if subprocess.call(cmd, cwd=pdir, stdout=out, stderr=subprocess.STDOUT):
            raise RuntimeError('make %s failed in %s' % (target, pdir))


olc.make = make


def build(name, variant):
    proc, orders = CASES[name][:2]
    d = os.path.join(OUT, '%s_%s' % (name, variant))
    log = os.path.join(HERE, 'logs', 'gen_%s_%s.log' % (name, variant))
    if not os.path.isfile(d + '.built'):
        shutil.rmtree(d, ignore_errors=True)
        open(log + '.mg', 'w').write('\n'.join(['import model loop_sm_onia-c_mass', 'set tirust %s --no_save' % TIRUST,
            'generate %s %s [virt=QCD]' % (proc, orders), 'output standalone %s -f' % d]) + '\n')
        cwd = d + '.cwd'
        os.makedirs(cwd, exist_ok=True)
        rec = os.path.join(HERE, 'logs', 'rule_%s_%s.json' % (name, variant))
        if os.path.exists(rec):
            os.remove(rec)
        t = time.time()
        with open(log, 'w') as out:
            st = subprocess.call([sys.executable, os.path.join(HERE, 'mg_photon.py'), log + '.mg'], stdout=out,
                                 stderr=subprocess.STDOUT, cwd=cwd, env=dict(os.environ, PHOTON=variant, GXLOG=rec))
        text = open(log, errors='replace').read()
        if st or 'Error detected' in text or 'Traceback' in text:
            raise RuntimeError('MadGraph failed, see %s' % log)
        t1 = time.time()
        olc.build_driver(olc.subprocess_dir(d))
        open(d + '.built', 'w').write('%.0f %.0f' % (t1 - t, time.time() - t1))
        print('BUILT', name, variant, 'gen %.0f s, make %.0f s' % (t1 - t, time.time() - t1), flush=True)
    return d, olc.subprocess_dir(d), open(log, errors='replace').read()


def info(text):
    m = re.search(r'Contributing diagrams generated: (.*)', text)
    sel = re.findall(r'^SELECT (.*)$', text, re.M)
    warn = 'may be incomplete' in text
    return dict(diagrams=m.group(1).strip() if m else None, select=sel, incomplete_warning=warn,
                width_warning='loops with a gluon across the' in text)


def points(name, masses, count=2):
    en, study = CASES[name][2:4]
    if study:
        r = json.load(open(os.path.join(STUDY, 'cmp_%s.json' % study)))
        assert all(abs(a - b) < 1e-9 for a, b in zip(r['masses'], masses)), (r['masses'], masses)
        return r['points'], r['tags']
    if en is None:
        return olc.decay_points(masses[1:], masses[0], count=count if len(masses) > 3 else 1), ['rest %d' % i for i in range(count if len(masses) > 3 else 1)]
    pts, tags = [], []
    for e in en:
        g = olc.points_lib.generate_points(masses[2:], count=count, energy=e if len(masses) > 3 else masses[2], seed=11, incoming_masses=tuple(masses[:2]))
        pts += [x['momenta'] for x in g]
        tags += ['%g GeV %d' % (e, i) for i in range(count)]
    return pts, tags


def scale(q, nin):
    return math.sqrt(max(0., sum(v[0] for v in q[:nin]) ** 2 - sum(sum(v[i] for v in q[:nin]) ** 2 for i in (1, 2, 3))))


def evaluate(d, p, pts, nin, mode, f=1.):
    olc.set_reduction(d, [9], {'CTModeRun': mode, 'MLStabThres': '1.0d-3'})
    out = []
    for q in pts:
        out += [dict((k, r[k]) for k in KEYS) for r in olc.run_points(p, [q], mu=f * scale(q, nin))]
    return out


def main(name, variants):
    proc, orders, en, study = CASES[name]
    nin = 1 if en is None else 2
    for v in variants:
        try:
            d, p, text = build(name, v)
        except Exception as e:
            print('FAIL', name, v, repr(e)[:400], flush=True)
            continue
        olc.set_widths(d, WIDTHS)
        masses = olc.driver_masses(p)
        pts, tags = points(name, masses)
        out = dict(process='%s %s [virt=QCD]' % (proc, orders), variant=v, masses=masses, tags=tags, points=pts, runs={}, **info(text))
        print('CASE', name, v, out['process'], '|', out['diagrams'], '|', out['select'], '| warning', out['incomplete_warning'], flush=True)
        modes = [('DP', -1, 1.), ('QP', 4, 1.)]
        if os.environ.get('MODES'):
            modes = [m for m in modes if m[0] in os.environ['MODES'].split(',')]
        ref = json.load(open(os.path.join(STUDY, 'cmp_%s.json' % study)))['runs'] if study else {}
        ref = ref.get('keep') or ref.get('keepfix') or {}
        for label, mode, f in modes:
            t = time.time()
            runs = out['runs'][label] = evaluate(d, p, pts, nin, mode, f)
            for i, (tag, r) in enumerate(zip(tags, runs)):
                extra = ''
                if label in ref:
                    s = ref[label][i]
                    extra = ' | study keep: dfin %+.2e dc1 %+.2e dborn(rel) %+.1e' % (r['finite_norm'] - s['finite_norm'],
                                r['single_norm'] - s['single_norm'], r['born'] / s['born'] - 1 if s['born'] else 0.)
                print('%-11s %-5s %s %-10s born %.8e fin %.10f c1 %.10f c1-pred %+.3e c2 %.6f c2-pred %+.3e code %d%s' % (
                    name, v, label, tag, r['born'], r['finite_norm'], r['single_norm'], r['single_norm'] - r['predicted_single_norm'],
                    r['double_norm'], r['double_norm'] - r['predicted_double_norm'], r['ret_code'], extra), flush=True)
            out.setdefault('time', {})[label] = time.time() - t
            json.dump(out, open(os.path.join(HERE, 'data', '%s_%s.json' % (name, v)), 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])

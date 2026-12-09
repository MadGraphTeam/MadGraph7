#!/usr/bin/env python3
"""Is the large mirror-odd finite part of e+ ve > chic0 c s~ physical?
Stages (argv[1]):
  P   the P-wave process: p, mirror(p); W width 0; CTModeRun 4 (QP)
  CP  e- ve~ > chic0 c~ s at mirror(p): CP invariance wants it equal to P at p
  G   photon-only control e+ e- > chic0 c c~ / z: odd part must vanish
  S   S-wave analog e+ ve > Jpsi c s~: q = 0 (TIRust) and q0 != 0 with
      TIRust, CutTools, IREGI, NinjaRS at p and mirror(p) (q0 mirrored)"""
import json, math, os, sys, time
ROOT = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(ROOT, 'tools'))
import onia_loop_check as olc
HERE = os.path.dirname(os.path.abspath(__file__))
MODEL = 'loop_sm_onia-c_mass'
EXCL = '/ t t~ b b~ QED=2 [virt=QCD]'
PROCS = {'P': 'e+ ve > chic0(1|3P01) c s~ ' + EXCL,
         'CP': 'e- ve~ > chic0(1|3P01) c~ s ' + EXCL,
         'G': 'e+ e- > chic0(1|3P01) c c~ / z t t~ b b~ QED=2 [virt=QCD]',
         'S': 'e+ ve > Jpsi(1|3S11) c s~ ' + EXCL}
KEYS = ('born', 'finite_norm', 'single_norm', 'predicted_single_norm', 'ret_code', 'accuracy')

def mirror(p):
    return [[v[0], v[1], -v[2], v[3]] for v in p]

def build(stage):
    out = os.path.join(HERE, 'out_' + stage)
    olc.output_process(MODEL, PROCS[stage], out,
                       extra=['set tirust %s --no_save' % os.environ['TIRUST_LIB']], regenerate=True)
    pdir = olc.subprocess_dir(out)
    olc.build_driver(pdir)
    olc.set_reduction(out, [9])
    return out, pdir

def points(pdir, onium_mass=None):
    m = olc.driver_masses(pdir)
    fin = list(m[2:])
    if onium_mass:
        fin[0] = onium_mass
    pts = olc.points_lib.generate_points(fin, count=2, energy=20., seed=1,
                                         incoming_masses=tuple(m[:2]))
    return m, [p['momenta'] for p in pts]

def show(tag, rs, store):
    store[tag] = [{k: r.get(k) for k in KEYS + ('ipi_pole_norm',)} for r in rs]
    print('%-22s %s' % (tag, '  '.join('[%d %.3g fin=%.12e sgl=%.10e]' % (
        r['ret_code'], r['accuracy'], r['finite_norm'], r['single_norm']) for r in rs)), flush=True)

def odd_even(store, a, b):
    for i, (x, y) in enumerate(zip(store[a], store[b])):
        print('  point %d: finite even %.10e odd %.10e | single even %.10e odd %.10e' % (
            i, (x['finite_norm'] + y['finite_norm']) / 2, (x['finite_norm'] - y['finite_norm']) / 2,
            (x['single_norm'] + y['single_norm']) / 2, (x['single_norm'] - y['single_norm']) / 2),
            flush=True)

stage = sys.argv[1]
store = {}
t0 = time.time()
out, pdir = build(stage)
print('%s built in %.0f s: %s' % (stage, time.time() - t0, PROCS[stage]), flush=True)
m, moms = points(pdir)
mirrors = [mirror(p) for p in moms]
if stage in ('P', 'G'):
    show('%s_p' % stage, olc.run_points(pdir, moms, warmup=0, mu=20.), store)
    show('%s_mirror' % stage, olc.run_points(pdir, mirrors, warmup=0, mu=20.), store)
    odd_even(store, '%s_p' % stage, '%s_mirror' % stage)
if stage == 'P':
    olc.set_widths(out, {24: 0.})
    show('P_p_WW0', olc.run_points(pdir, moms, warmup=0, mu=20.), store)
    show('P_mirror_WW0', olc.run_points(pdir, mirrors, warmup=0, mu=20.), store)
    odd_even(store, 'P_p_WW0', 'P_mirror_WW0')
    olc.set_widths(out, {24: 2.047600e+00})
    olc.set_reduction(out, [9], {'CTModeRun': '4'})
    show('P_p_QP', olc.run_points(pdir, moms, warmup=0, mu=20.), store)
    show('P_mirror_QP', olc.run_points(pdir, mirrors, warmup=0, mu=20.), store)
    odd_even(store, 'P_p_QP', 'P_mirror_QP')
if stage == 'CP':
    # e- ve~ > chic0 c~ s at mirror(p) = (rotation by pi about y) o P (p)
    show('CP_mirror', olc.run_points(pdir, mirrors, warmup=0, mu=20.), store)
    show('CP_p', olc.run_points(pdir, moms, warmup=0, mu=20.), store)
if stage == 'S':
    show('S_q0_p', olc.run_points(pdir, moms, warmup=0, mu=20.), store)
    show('S_q0_mirror', olc.run_points(pdir, mirrors, warmup=0, mu=20.), store)
    odd_even(store, 'S_q0_p', 'S_q0_mirror')
    q0 = [0.3, 0.2, 0.4]
    qm = [0.3, -0.2, 0.4]
    mc = m[2] / 2.
    _, mq = points(pdir, 2. * math.sqrt(mc ** 2 + sum(x * x for x in q0)))
    mqm = [mirror(p) for p in mq]
    for lib, name in ((9, 'tirust'), (1, 'cuttools'), (3, 'iregi'), (8, 'ninjars')):
        olc.set_reduction(out, [lib])
        try:
            show('S_q_%s_p' % name, olc.run_points(pdir, mq, warmup=0, mu=20., relmom=q0), store)
            show('S_q_%s_mirror' % name, olc.run_points(pdir, mqm, warmup=0, mu=20., relmom=qm), store)
            odd_even(store, 'S_q_%s_p' % name, 'S_q_%s_mirror' % name)
        except Exception as e:
            print('S %s failed: %s' % (name, str(e)[-600:]), flush=True)
json.dump(store, open(os.path.join(HERE, 'res_%s.json' % stage), 'w'), indent=1)
print('DONE %s %.0f s' % (stage, time.time() - t0), flush=True)

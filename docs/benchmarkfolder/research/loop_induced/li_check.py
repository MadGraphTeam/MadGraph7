"""Loop-induced processes with bound states ([sqrvirt=QCD]): checks of
MadLoop's one-loop amplitude squared |M|^2 (it has no Born).

For each case, at two points at rest and the same boosted (decays) or two
points at sqrt(s) = ENERGY (productions):
- the default mode (stability test) and the two loop directions (CTModeRun
  1, 2) in double precision, and quadruple precision (CTModeRun 4);
- the poles: a lowest-order loop amplitude is finite (MadLoop's 1/eps and
  1/eps^2 coefficients relative to |M|^2), but with two P-wave bound states
  (the dipole-dipole exchange);
- the physical helicity configurations of SLOOPMATRIXHEL add up to
  ONIA_HELAVG times the summed result;
- a reduction-independent check of the threshold integrals: with a
  relative momentum +-q of the constituents (ONIA_SET_RELATIVE_MOMENTUM,
  bound states of mass 2 sqrt(m^2+q^2)) the integrals are ordinary ones,
  which COLLIER (MLReductionLib 7) reduces; when the mean of +q and -q is
  analytic, b + c q^2 + d q^4 + ..., b must be the threshold value of
  TIRust (Upsilon > etac a). At one loop a loop-induced amplitude has no
  Coulomb singularity (a gluon between the two constituents of a pair would
  be a second loop), but it can be non-analytic in q: for g g > Jpsi
  Upsilon it goes to the threshold value like q ln q, for the P wave of
  chib0 > Jpsi a like q (README.md), and the fit printed here does not
  apply.

Usage: LI_WORK=DIR python3 -I li_check.py <case> ... | all
(outputs and li_results.json in LI_WORK, default the current directory)
"""
import os, sys, json, math
REPO = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(REPO, 'tools'))
import onia_loop_check as olc
HERE = os.path.abspath(os.environ.get('LI_WORK', os.getcwd()))
TIRUST = os.path.join(REPO, 'HEPTools', 'tirust', 'lib')

# name: (process, model, decay, physical legs (0-based) of the bound states,
#        sqrt(s) of a production)
CASES = {
    'ups_etac_a': ('Upsilon(1|3S11) > etac(1|1S01) a QED=1 / t t~', 'loop_sm_onia-c_mass',
                   True, [0, 1], None),
    # its tree-level diagrams vanish by C parity; QED=0 leaves out the
    # photon exchange between the two quark lines (a tree-level amplitude)
    'gg_jpsi_ups': ('g g > Jpsi(1|3S11) Upsilon(1|3S11) QED=0 / t t~', 'loop_sm_onia-c_mass',
                    False, [2, 3], 20.),
    # a P wave: the derivative of every loop amplitude, with the integrals of
    # a doubled line, which only TIRust provides (no COLLIER in the scan)
    'chib0_jpsi_a': ('chib0(1|3P01) > Jpsi(1|3S11) a QED=1 / t t~', 'loop_sm_onia-c_mass',
                     True, [0, 1], None),
    # two P waves: the mixed derivative, with lines tripled and two lines
    # doubled; its amplitude has the infrared pole of the dipole-dipole
    # exchange (README.md), so that the relative-momentum scan (q ln q near
    # q = 0) is left out
    'chib0_hc_a': ('chib0(1|3P01) > hc(1|1P11) a QED=1 / t t~', 'loop_sm_onia-c_mass',
                   True, [0, 1], None),
}
PWAVE = ('chib0_jpsi_a', 'chib0_hc_a')
NORELMOM = ('chib0_hc_a',)
# the relative momenta (GeV): the q -> 0 fit (cubic in q^2) is good to 1e-9
# from 0.03 to 0.3 GeV; from 0.2 to 0.6 GeV its truncation leaves 2e-6
QS = [0.3, 0.2, 0.15, 0.1, 0.07, 0.05, 0.03]


def build(name, proc, model):
    d = os.path.join(HERE, 'li_' + name)
    try:
        ok = os.path.isfile(os.path.join(olc.subprocess_dir(d), 'ml_points_driver'))
    except Exception:
        ok = False
    if not ok:
        olc.output_process(model, proc + ' [sqrvirt=QCD]', d,
                           extra=['set tirust %s --no_save' % TIRUST], regenerate=True)
        olc.build_driver(olc.subprocess_dir(d))
    return d, olc.subprocess_dir(d)


def points(masses, decay, energy, count, boost=None, seed=7):
    if decay:
        return olc.decay_points(masses[1:], masses[0], count=count, seed=seed, boost=boost)
    pts = olc.points_lib.generate_points(masses[2:], count=count, energy=energy, seed=seed,
                                         incoming_masses=tuple(masses[:2]))
    return [p['momenta'] for p in pts]


def keys(r):
    return dict((k, r[k]) for k in ('finite', 'single', 'double', 'accuracy', 'ret_code',
                                    'time', 'predicted_single', 'predicted_double'))


def predicted(r):
    """the poles predicted by ONIA_IR_POLES against the computed ones (two P
    waves: the dipole-dipole exchange), or ''"""
    if not r['single'] or abs(r['single']) < 1e-12 * abs(r['finite']):
        return ''
    return '  pred/computed - 1: %.1e %.1e' % (r['predicted_single'] / r['single'] - 1,
                                             r['predicted_double'] / r['double'] - 1)


def run_case(name):
    proc, model, decay, onium_legs, energy = CASES[name]
    d, pdir = build(name, proc, model)
    masses = olc.driver_masses(pdir)
    rest = points(masses, decay, energy, 2)
    moved = points(masses, decay, energy, 2, boost=olc.DECAY_BOOST) if decay else \
        [[olc.boost_vector(v, olc.DECAY_BOOST) for v in p] for p in rest]
    mu = masses[0] if decay else energy
    out = dict(process=proc + ' [sqrvirt=QCD]', masses=masses, points=rest)
    olc.set_reduction(d, [9], {'CTModeRun': -1})
    out['default'] = [keys(r) for r in olc.run_points(pdir, rest + moved, mu=mu)]
    for mode in (1, 2, 4):
        olc.set_reduction(d, [9], {'CTModeRun': mode})
        out['mode%d' % mode] = [keys(r) for r in olc.run_points(pdir, rest, mu=mu)]
    olc.set_reduction(d, [9], {'CTModeRun': -1})
    # the physical helicity configurations
    hel = olc.run_points_hel(pdir, rest[:1], mu=mu)[0]
    out['hel'] = dict(helavg=hel['helavg'], sum=hel['sum']['finite'],
                      configs=[c['finite'] for c in hel['configs']])
    # the relative momentum: TIRust and COLLIER at q != 0, fitted in q^2
    direction = [0.48, 0.36, 0.8]
    scan = {}
    for lib in (() if name in NORELMOM else (9,) if name in PWAVE else (9, 7)):
        olc.set_reduction(d, [lib], {'CTModeRun': 1})
        vals = []
        for q in QS:
            mq = list(masses)
            for leg in onium_legs:
                m = masses[leg] / 2.
                mq[leg] = 2. * math.sqrt(m * m + q * q)
            pq = points(mq, decay, energy, 1)
            res = [olc.run_points(pdir, pq, mu=mu, relmom=[s * q * c for c in direction])[0]
                   for s in (1., -1.)]
            vals.append(0.5 * (res[0]['finite'] + res[1]['finite']))
        fit = olc.fit_threshold([q * q for q in QS], vals, powers=(0, 1, 2, 3))
        scan[str(lib)] = dict(q=QS, values=vals, threshold=fit[0])
    olc.set_reduction(d, [9], {'CTModeRun': -1})
    out['relmom'] = scan
    ref = out['default'][0]['finite']
    print('==', name, out['process'], 'masses', masses, flush=True)
    for k, r in enumerate(out['default']):
        print('  %-6s |M|^2 %.15e  1/eps %.1e 1/eps^2 %.1e (rel.)  code %d acc %.1e%s' % (
            'rest' if k < 2 else 'moved', r['finite'], r['single'] / r['finite'],
            r['double'] / r['finite'], r['ret_code'], r['accuracy'], predicted(r)))
    for mode in (1, 2, 4):
        for r in out['mode%d' % mode]:
            print('  mode %d |M|^2 %.15e code %d%s' % (mode, r['finite'], r['ret_code'],
                                                        predicted(r)))
    print('  helicity configurations: sum/HELAVG/total - 1 = %.1e' % (
        sum(out['hel']['configs']) / out['hel']['helavg'] / out['hel']['sum'] - 1))
    for lib, sc in scan.items():
        print('  relmom lib %s: q -> 0 fit %.12e, / threshold - 1 = %.1e' % (
            lib, sc['threshold'], sc['threshold'] / ref - 1))
    return out


if __name__ == '__main__':
    names = sys.argv[1:]
    if names == ['all']:
        names = list(CASES)
    path = os.path.join(HERE, 'li_results.json')
    results = json.load(open(path)) if os.path.isfile(path) else {}
    for n in names:
        try:
            results[n] = run_case(n)
        except Exception as e:
            print('FAIL', n, repr(e)[:400], flush=True)
        json.dump(results, open(path, 'w'), indent=1)

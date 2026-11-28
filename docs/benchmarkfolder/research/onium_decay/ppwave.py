"""One-loop decays of a P-wave bound state into another P-wave bound state
plus partons or photons (two P-wave states, one of them decaying).

For each case: the Born against the tree-level decay output (onia_decay),
the poles at rest and boosted against ONIA_IR_POLES (the colour-linked Borns,
the P -> S term of each state and the dipole-dipole exchange between the
two), the finite part at rest against boosted, the two loop directions
(CTModeRun 1, 2) and, for 1 -> 2 decays, quadruple precision (CTModeRun 4).
The predicted single pole is split into its three terms (research/two_pwave/
appendix_b.py's patch of ONIA_IR_POLES, on the output after the other runs):
T1 the colour-linked Borns, T2 the P -> S terms of the two states, T3 the
dipole-dipole exchange.

At leading order in v a P-wave pair (any colour) does not couple to a single
gluon or photon (parity and C of the Dirac trace), so each quark line needs
two vertices and a P > P decay needs two bosons in the final state: the 1 > 2
decays chib0 > 3P0[8] g, 3P0[8] > 3P0[8] a and 3P0[8] > chic0 g vanish at tree
level (the tree output gives 1e-40). A colour-singlet pair cannot turn into a
singlet pair of another flavour without final gluons (two gluons between the
quark lines make a loop), so chib0 > chic0 a a is loop-induced.

Usage: PPW_WORK=DIR python3 -I ppwave.py <case> ... | all
(outputs and ppwave_results.json in PPW_WORK, default the current directory)
"""
import os, re, sys, json, subprocess
REPO = '/shared/external/madloop_onia/madgraph7_madloop_onia'
sys.path.insert(0, os.path.join(REPO, 'tools'))
import onia_loop_check as olc
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'two_pwave'))
import appendix_b
HERE = os.path.abspath(os.environ.get('PPW_WORK', os.getcwd()))
TIRUST = os.path.join(REPO, 'HEPTools', 'tirust', 'lib')
MB, MC = 4.7, 1.55

CASES = {  # name: (decay, number of rest-frame points, QP check)
    'ups3p08_3p08c_aa': ('Upsilon(1|3P08) > Jpsi(1|3P08) a a', 2, True),
    'ups3p08_chic0_ag': ('Upsilon(1|3P08) > chic0(1|3P01) a g', 2, True),
    'chib0_chic0_gg': ('chib0(1|3P01) > chic0(1|3P01) g g', 2, False),
}
EXCLUDE = ' / t t~'


def onium_mass(name):
    return 2 * MB if re.match(r'(chib|Upsilon|hb|etab)', name) else 2 * MC


def build(name, proc):
    d = os.path.join(HERE, 'pl_' + name)
    try:
        pdir = olc.subprocess_dir(d)
        ok = os.path.isfile(os.path.join(pdir, 'ml_points_driver'))
    except Exception:
        ok = False
    if not ok:
        olc.output_process('loop_sm_onia-c_mass', proc + EXCLUDE + ' [virt=QCD]', d,
                           extra=['set tirust %s --no_save' % TIRUST], regenerate=True)
        olc.build_driver(olc.subprocess_dir(d))
    olc.set_reduction(d, [9])
    return d, olc.subprocess_dir(d)


def tree_born(name, proc, points):
    """|M|^2 of the tree-level standalone_fortran decay at the points, its
    onium masses set to m1+m2."""
    d = os.path.join(HERE, 'pt_' + name)
    if not os.path.isdir(d):
        olc.run_madgraph(['import model sm_onia-c_mass', 'generate %s' % proc,
                          'output standalone_fortran %s -f' % d], d + '.log')
    card = os.path.join(d, 'Cards', 'onia_card.dat')
    lines = open(card).read().splitlines(True)
    block = None
    for i, line in enumerate(lines):
        f = line.split()
        if f and f[0].lower() == 'block':
            block = f[1].lower()
            continue
        if block == 'onium_mass' and f and f[0].isdigit():
            found = re.search(r'mass for (\S+)', line)
            lines[i] = '     %s  %.16f   # mass for %s\n' % (
                f[0], onium_mass(found.group(1)), found.group(1))
    open(card, 'w').writelines(lines)
    pdir = olc.subprocess_dir(d)
    olc.make(pdir, 'check')
    out = []
    for point in points:
        with open(os.path.join(pdir, 'PS.input'), 'w') as f:
            for v in point:
                f.write(' '.join('%.17e' % x for x in v) + '\n')
        text = subprocess.run(['./check'], cwd=pdir, capture_output=True, text=True).stdout
        out.append(float(re.search(r'Matrix element\s*=\s*(\S+)', text).group(1)))
    return out


def keys(r):
    return dict((k, r[k]) for k in ('born', 'finite_norm', 'single_norm', 'double_norm',
                                    'predicted_single_norm', 'predicted_double_norm',
                                    'ret_code', 'accuracy'))


def terms(pdir, points, mu):
    """The terms of ONIA_IR_POLES's 1/eps per Born alpha_s/(2 pi), CTModeRun 1."""
    appendix_b.patch(pdir)
    olc.build_driver(pdir)
    lines = [str(len(points))]
    for p in points:
        lines.append('%.17e' % mu)
        lines.extend(' '.join('%.17e' % c for c in v) for v in p)
    o = subprocess.run([os.path.join(pdir, 'ml_points_driver')], cwd=pdir,
                       input='\n'.join(lines) + '\n', capture_output=True, text=True,
                       check=True).stdout.splitlines()
    rows, cur = [], None
    for l in o:
        f = l.split()
        if l.startswith('APPB_T1'):
            cur = dict(t1=float(f[1]), born2=float(f[3]))
        elif l.startswith('APPB_T3') and cur is not None and 'omega' not in cur:
            cur.update(im_zg=float(f[3]), im_zv=float(f[4]), omega=float(f[5]))
        elif l.startswith('APPB_T2') and cur is not None and 't3' not in cur:
            b = cur['born2']
            rows.append(dict(T1=cur['t1'] / b, T2=[float(f[1]) / b, float(f[2]) / b],
                             T3=float(f[3]) / b, im_z=[cur['im_zg'] / b, cur['im_zv'] / b],
                             omega=cur['omega']))
            cur = None
    return rows


def run_case(name):
    proc, count, qp = CASES[name]
    d, pdir = build(name, proc)
    masses = olc.driver_masses(pdir)
    rest = olc.decay_points(masses[1:], masses[0], count=count)
    boosted = olc.decay_points(masses[1:], masses[0], count=count, boost=olc.DECAY_BOOST)
    mu = masses[0]
    out = dict(process=proc + EXCLUDE, masses=masses, rest=rest)
    out['default'] = [keys(r) for r in olc.run_points(pdir, rest + boosted, mu=mu)]
    for mode in ([1, 2, 4] if qp else [1, 2]):
        olc.set_reduction(d, [9], {'CTModeRun': mode})
        out['mode%d' % mode] = [keys(r) for r in olc.run_points(pdir, rest, mu=mu)]
    olc.set_reduction(d, [9], {'CTModeRun': 1})
    out['terms'] = terms(pdir, rest, mu)
    olc.set_reduction(d, [9], {'CTModeRun': -1})
    out['tree_born'] = tree_born(name, proc, rest)
    print('==', name, proc + EXCLUDE, 'masses', masses, flush=True)
    for k, r in enumerate(out['default']):
        print('  %-6s born %.15e fin %.12f single %.12f pred %.12f double %.10f pred %.10f '
              'code %d acc %.1e' % ('rest' if k < count else 'boost', r['born'], r['finite_norm'],
                                    r['single_norm'], r['predicted_single_norm'],
                                    r['double_norm'], r['predicted_double_norm'], r['ret_code'],
                                    r['accuracy']))
    for mode in ([1, 2, 4] if qp else [1, 2]):
        for r in out['mode%d' % mode]:
            print('  mode %d fin %.12f single %.12f double %.10f code %d' % (
                mode, r['finite_norm'], r['single_norm'], r['double_norm'], r['ret_code']))
    for t in out['terms']:
        print('  terms w %.10f: T1 %.12f T2 %.12f + %.12f T3 %.12f (Im Z %.1e %.1e)' % (
            t['omega'], t['T1'], t['T2'][0], t['T2'][1], t['T3'], t['im_z'][0], t['im_z'][1]))
    for k in range(count):
        print('  Born %.15e tree %.15e' % (out['default'][k]['born'], out['tree_born'][k]))
    return out


if __name__ == '__main__':
    names = sys.argv[1:]
    if names == ['all']:
        names = list(CASES)
    path = os.path.join(HERE, 'ppwave_results.json')
    results = json.load(open(path)) if os.path.isfile(path) else {}
    for n in names:
        try:
            results[n] = run_case(n)
        except Exception as e:
            print('FAIL', n, repr(e)[:400], flush=True)
        json.dump(results, open(path, 'w'), indent=1)

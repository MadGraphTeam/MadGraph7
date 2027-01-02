"""Recomputation by a second agent: sk_run.py CASE VARIANT -> $SK_OUT/res/CASE_VARIANT.json (QP).
$SK_OUT/models_fix: make_model.py on models/loop_sm_onia of 2b1fac4c6c."""
import json, math, os, shutil, subprocess, sys
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 5))
STUDY = os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'), 'data')
sys.path.insert(0, REPO + '/tools')
import onia_loop_check as olc
S = os.environ['SK_OUT']
def make(pdir, target, makefile=None):
    with open(os.path.join(pdir, 'make_%s.log' % target), 'w') as o:
        if subprocess.call(['make', '-j', '1', 'SHELL=' + shutil.which('bash')] + (['-f', makefile] if makefile else []) + [target],
                           cwd=pdir, stdout=o, stderr=subprocess.STDOUT):
            raise RuntimeError('make failed in ' + pdir)
olc.make = make
CASES = dict(F=('Bc+(1|1S01) > etac(1|1S01) u d~ / t t~', 'c_mass_vcb', None), A=('u d~ > B*c+(1|3S11) g / t t~', 'c_mass_vcb', '3s11_prod'), B=('u d~ > Bc1H+(1|3P11) g / t t~', 'c_mass_vcb', '3p11_prod'),
             C=('u d~ > Jpsi(1|3S11) c s~ / t t~', 'c_mass', 'wpsi_cs'), D=('B*c+(1|3S11) > c s~ g / t t~', 'c_mass_vcb', '3s11_csg'),
             E=('Bc1H+(1|3P11) > c s~ g / t t~', 'c_mass_vcb', '3p11_csg'))
VAR = dict(Udef=('none', 'unitary'), Ukeep=('gluon', 'unitary'), Fdef=('none', 'Feynman'), Fkeep=('gluon', 'Feynman'),
           FkeepW=('gluon:24', 'Feynman'))
case, var = sys.argv[1:3]
proc, card, study = CASES[case]
keep, gauge = VAR[var]
d = '%s/out/%s_%s' % (S, case, var)
os.makedirs(S + '/out', exist_ok=True); os.makedirs(S + '/res', exist_ok=True)
if not os.path.exists(d + '/BUILT'):
    shutil.rmtree(d, ignore_errors=True)
    open(d + '.mg', 'w').write('\n'.join(['set gauge %s --no_save' % gauge, 'import model %s/models_fix/loop_sm_onia-%s' % (S, card),
        'set tirust %s/HEPTools/tirust/lib --no_save' % REPO, 'generate %s [virt=QCD]' % proc, 'output standalone %s -f' % d]) + '\n')
    with open(d + '.log', 'w') as o:
        st = subprocess.call([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sk_mg.py'), d + '.mg'], stdout=o, stderr=subprocess.STDOUT, cwd=S, env=dict(os.environ, SK_KEEP=keep))
    t = open(d + '.log', errors='replace').read()
    assert not st and 'Error detected' not in t and 'Traceback' not in t, d + '.log'
    olc.build_driver(olc.subprocess_dir(d))
    open(d + '/BUILT', 'w').write('ok')
p = olc.subprocess_dir(d)
olc.set_widths(d, {23: 0., 24: 0., 25: 0.})
m = olc.driver_masses(p)
rec = json.load(open('%s/cmp_%s.json' % (STUDY, study))) if study else dict(tags=[], points=[])
pts = [('study ' + t, q) for t, q in zip(rec['tags'], rec['points'])]
if case in 'DEF':
    pts += [('new %d' % i, q) for i, q in enumerate(olc.decay_points(m[1:], m[0], count=3 if case == 'F' else 2, seed=4711))]
else:
    for e in (35., 250.):
        pts += [('new %g' % e, q['momenta']) for q in olc.points_lib.generate_points(m[2:], count=1, energy=e, seed=4711, incoming_masses=tuple(m[:2]))]
nin = 1 if case in 'DEF' else 2
out = dict(process=proc, gauge=gauge, keep=keep, filter=[l for l in open(d + '.log', errors='replace') if 'SKFILTER' in l or 'Contributing' in l], res=[])
olc.set_reduction(d, [9], {'CTModeRun': 4, 'MLStabThres': '1.0d-3'})
for tag, q in pts:
    tot = [sum(v[i] for v in q[:nin]) for i in range(4)]
    mu = math.sqrt(tot[0] ** 2 - sum(x * x for x in tot[1:]))
    r = olc.run_points(p, [q], mu=mu)[0]
    out['res'].append(dict(tag=tag, q=q, **dict((k, r[k]) for k in ('born', 'finite_norm', 'single_norm', 'double_norm', 'predicted_single_norm', 'predicted_double_norm', 'ret_code'))))
    print(case, var, '%-16s born %.10e fin %.12f c1 %.12f c1-pred %+.3e c2-pred %+.1e code %d' % (tag, r['born'], r['finite_norm'], r['single_norm'],
          r['single_norm'] - r['predicted_single_norm'], r['double_norm'] - r['predicted_double_norm'], r['ret_code']), flush=True)
json.dump(out, open('%s/res/%s_%s.json' % (S, case, var), 'w'), indent=1)
print('DONE', case, var, out['filter'], flush=True)

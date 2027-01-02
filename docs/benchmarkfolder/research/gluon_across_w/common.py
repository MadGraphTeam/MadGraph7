"""Shared by the scripts of gluon_across_w: the cases, generation and build.
Outputs go to $GXW (scratch); the repository is only read."""
import os, re, shutil, subprocess, sys
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), *['..'] * 4))
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(REPO, 'tools'))
import onia_loop_check as olc
W = os.path.abspath(os.environ['GXW'])
TIRUST = os.path.join(REPO, 'HEPTools', 'tirust', 'lib')
NT = ' / t t~'
ALL = '22,23,24,-24,25,250,251,-251'
# variant: (GXW_KEEP, gauge, model folder)
VARIANTS = {
    'def': ('', 'unitary', 'models'),                 # MadLoop as it is
    'keep': ('cross:' + ALL, 'unitary', 'models'),    # + the loops with a gluon next to the boson
    'all': (ALL, 'unitary', 'models'),                # + also the boson alone on one line
    'keepfix': ('cross:' + ALL, 'unitary', 'models_fix'),   # b5ac842a75
    'keepF': ('cross:' + ALL, 'Feynman', 'models_fix'),
    'deffix': ('', 'unitary', 'models_fix'),
    'defF': ('', 'Feynman', 'models_fix'),
    'keepC': ('cross:' + ALL, 'unitary', 'models'),   # complex-mass scheme
    'keepCF': ('cross:' + ALL, 'Feynman', 'models_fix'),
    'defC': ('', 'unitary', 'models'),
}
CASES = {  # name: (process, orders, card, energies of a production)
    '3s11_prod': ('u d~ > B*c+(1|3S11) g', '', 'vcb', (20., 150.)),
    '3s18_prod': ('u d~ > B*c+(1|3S18) g', '', 'vcb', (20., 150.)),
    '1s01_prod': ('u d~ > Bc+(1|1S01) g', '', 'vcb', (20., 150.)),
    '1s08_prod': ('u d~ > Bc+(1|1S08) g', '', 'vcb', (20., 150.)),
    '3p11_prod': ('u d~ > Bc1H+(1|3P11) g', '', 'vcb', (20., 150.)),
    '3p21_prod': ('u d~ > B*c2+(1|3P21) g', '', 'vcb', (20., 150.)),
    '1p11_prod': ('u d~ > Bc1L+(1|1P11) g', '', 'vcb', (20., 150.)),
    '3p01_prod': ('u d~ > B*c0+(1|3P01) g', '', 'vcb', (20., 150.)),
    '3s11_noglu': ('u d~ > B*c+(1|3S11)', '', 'vcb', (0.,)),
    '3s11_tch': ('u g > B*c+(1|3S11) d', '', 'vcb', (20., 150.)),
    '3s18_tch': ('u g > B*c+(1|3S18) d', '', 'vcb', (20., 150.)),
    '3s18_gam': ('u d~ > B*c+(1|3S18) a', '', 'vcb', (20., 150.)),
    '3s11_gam': ('u d~ > B*c+(1|3S11) a', '', 'vcb', (20., 150.)),
    '3s11_dec': ('B*c+(1|3S11) > u d~ g', '', 'vcb', None),
    '1s01_dec': ('Bc+(1|1S01) > u d~ g', '', 'vcb', None),
    '1s08_dec': ('Bc+(1|1S08) > u d~ g', '', 'vcb', None),
    '3s18_dec': ('B*c+(1|3S18) > u d~ g', '', 'vcb', None),
    '3s11_noglu_dec': ('B*c+(1|3S11) > u d~', '', 'vcb', None),
    '3s11_csg': ('B*c+(1|3S11) > c s~ g', '', 'vcb', None),
    '1s08_csg': ('Bc+(1|1S08) > c s~ g', '', 'vcb', None),
    '3p11_csg': ('Bc1H+(1|3P11) > c s~ g', '', 'vcb', None),
    'psi_ug': ('u u~ > Jpsi(1|3S11) g', ' QED=2 QCD=1', 'stock', (20., 150.)),
    'psi8_ug': ('u u~ > Jpsi(1|3S18) g', ' QED=2 QCD=1', 'stock', (20., 150.)),
    'psi_noglu': ('u u~ > Jpsi(1|3S11)', ' QED=2 QCD=0', 'stock', (0.,)),
    'psi_ug_dec': ('Jpsi(1|3S11) > u u~ g', ' QED=2 QCD=1', 'stock', None),
    'ups_cc': ('Upsilon(1|3S11) > c c~', ' QED=2 QCD=0', 'stock', None),
    'ups_ccg': ('Upsilon(1|3S11) > c c~ g', ' QED=2 QCD=1', 'stock', None),
    'chib0_ccg': ('chib0(1|3P01) > c c~ g', ' QED=2 QCD=1', 'stock', None),
    'wpsi_cs': ('u d~ > Jpsi(1|3S11) c s~', '', 'stock', (20., 150.)),
    'z_bcbc': ('z > Bc+(1|1S01) Bc-(1|1S01) / a h t t~', ' QED=3 QCD=0', 'stock', None),
    '3s18_ind': ('u d~ > B*c+(1|3S18)', ' [sqrvirt=QCD]', 'vcb', (0.,)),
    '3s18_ind_dec': ('B*c+(1|3S18) > u d~', ' [sqrvirt=QCD]', 'vcb', None),
    'gg_chic0': ('g g > chic0(1|3P01)', '', 'stock', (0.,)),    # only for the complex-mass scheme
    'tch_bc': ('u s > Bc+(1|1S01) d b', '', 'stock', (20., 150.)),
}


def make(pdir, target, makefile=None):
    cmd = ['make', '-j', os.environ.get('GXW_J', '2'), 'SHELL=%s' % shutil.which('bash')]
    cmd += (['-f', makefile] if makefile else []) + [target]
    with open(os.path.join(pdir, 'make_%s.log' % target), 'w') as out:
        if subprocess.call(cmd, cwd=pdir, stdout=out, stderr=subprocess.STDOUT):
            raise RuntimeError('make %s failed in %s' % (target, pdir))


olc.make = make


def build(name, variant):
    proc, orders, card, _ = CASES[name]
    keep, gauge, models = VARIANTS[variant]
    d = os.path.join(W, 'out', '%s_%s' % (name, variant))
    done = os.path.join(d, 'gxw_built')
    if not os.path.isfile(done):
        if os.path.isdir(d):
            shutil.rmtree(d)
        os.makedirs(os.path.dirname(d), exist_ok=True)
        log = d + '.log'
        model = os.path.join(W, models, 'loop_sm_onia-' + dict(vcb='c_mass_vcb', stock='c_mass')[card])
        cmds = (['set complex_mass_scheme True --no_save'] if 'C' in variant else []) + ['set gauge %s --no_save' % gauge, 'import model ' + model, 'set tirust %s --no_save' % TIRUST,
                'generate ' + proc + ('' if ' / ' in proc else NT) + orders + ('' if '[' in orders else ' [virt=QCD]'), 'output standalone %s -f' % d]
        open(log + '.mg', 'w').write('\n'.join(cmds) + '\n')
        rec = d + '.filter.json'
        if os.path.exists(rec):
            os.remove(rec)
        with open(log, 'w') as out:
            status = subprocess.call([sys.executable, os.path.join(HERE, 'mg_keep.py'), log + '.mg'], stdout=out,
                                     stderr=subprocess.STDOUT, cwd=W, env=dict(os.environ, GXW_KEEP=keep, GXW_LOG=rec))
        text = open(log, errors='replace').read()
        if status or 'Error detected' in text or 'Traceback' in text:
            raise RuntimeError('MadGraph failed, see %s' % log)
        olc.build_driver(olc.subprocess_dir(d))
        os.makedirs(os.path.join(HERE, 'logs', 'generation'), exist_ok=True)
        shutil.copy(log, os.path.join(HERE, 'logs', 'generation', '%s_%s.log' % (name, variant)))
        open(done, 'w').write(rec)
    return d, olc.subprocess_dir(d)


def loops(name, variant):
    """(Born, loops) of MadGraph's summary line, and the filter's record."""
    import json
    d = os.path.join(W, 'out', '%s_%s' % (name, variant))
    text = open(d + '.log', errors='replace').read()
    m = re.search(r'Contributing diagrams generated: (.*)', text)
    return m.group(1).strip() if m else None, [json.loads(l) for l in open(d + '.filter.json')]


def points(name, masses, count=2):
    """count points: at each energy of a production, or of the decay at rest."""
    en = CASES[name][3]
    if en is None:
        return olc.decay_points(masses[1:], masses[0], count=count), ['rest %d' % i for i in range(count)]
    pts, tags = [], []
    for e in en:
        final = masses[2:]
        g = olc.points_lib.generate_points(final, count=count, energy=e if len(final) > 1 else final[0], seed=11,
                                           incoming_masses=tuple(masses[:2]))
        pts += [x['momenta'] for x in g]
        tags += ['%g GeV %d' % (e or final[0], i) for i in range(count)]
    return pts, tags


if __name__ == '__main__':
    import time
    for a in sys.argv[1:]:
        t = time.time()
        n, v = a.split(':')
        try:
            d, p = build(n, v)
            print('BUILT', n, v, loops(n, v)[0], '%.0f s' % (time.time() - t), flush=True)
        except Exception as e:
            print('FAIL', n, v, repr(e)[:300], flush=True)

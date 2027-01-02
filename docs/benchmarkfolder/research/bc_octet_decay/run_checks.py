"""The 1/eps pole of a decaying P-wave colour octet with unequal masses.

  run_checks.py poles NAME ...    decays: the computed 1/eps, 1/eps^2 against
                                  ONIA_IR_POLES, at rest and boosted, DP in the
                                  two loop directions and QP; the soft links;
                                  the controls (controls.py); data/poles_NAME.json
  run_checks.py equal NAME ...    the controls at equal masses; data/equal_NAME.json
  run_checks.py keepw NAME ...    [virt=QCD] against the same with the loops with
                                  a W kept (mg_keepw.py); data/keepw_NAME.json
  run_checks.py reverse NAME ...  NAME_dec against NAME_prod (time reversal) at
                                  the same momenta; data/reverse_NAME.json
"""
import json, os, re, sys
from common import olc, build, CASES, EXCLUDE
import controls
DATA = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data')
os.makedirs(DATA, exist_ok=True)
KEYS = ('born', 'finite_norm', 'single_norm', 'double_norm', 'predicted_single_norm',
        'predicted_double_norm', 'ret_code', 'accuracy', 'time')


def keep(r):
    return dict((k, r[k]) for k in KEYS + (('links',) if 'links' in r else ()))


def dev(r):
    return abs(r['single_norm'] - r['predicted_single_norm']) / abs(r['predicted_single_norm'])


def dev2(r):
    p = r['predicted_double_norm']
    return abs(r['double_norm'] - p) / (abs(p) or 1.)


def points(masses, count=2):
    rest = olc.decay_points(masses[1:], masses[0], count=count)
    boost = olc.decay_points(masses[1:], masses[0], count=count, boost=olc.DECAY_BOOST)
    return rest + boost, ['rest %d' % i for i in range(count)] + ['boost %d' % i for i in range(count)]


def poles(name):
    d, pdir = build(name)
    masses = olc.driver_masses(pdir)
    pts, tags = points(masses)
    out = dict(process=CASES[name][0] + EXCLUDE, masses=masses, quark_masses=CASES[name][1],
               tags=tags, points=pts, modes={}, controls={})
    print('==', name, out['process'], masses, flush=True)
    for mode, label in ((-1, 'default'), (1, 'DP1'), (2, 'DP2'), (4, 'QP')):
        olc.set_reduction(d, [9], {'CTModeRun': mode, 'MLStabThres': '1.0d99' if mode in (1, 2) else '1.0d-3'}
                          if mode != -1 else {'CTModeRun': mode, 'MLStabThres': '1.0d-3'})
        res = olc.run_points(pdir, pts, mu=masses[0])
        out['modes'][label] = [keep(r) for r in res]
        for t, r in zip(tags, res):
            print('  %-7s %-8s born %.14e fin %.12f c1 %.13f pred %.13f dev %.1e | c2 %.12f pred %.12f dev %.1e | code %d'
                  % (label, t, r['born'], r['finite_norm'], r['single_norm'], r['predicted_single_norm'], dev(r),
                     r['double_norm'], r['predicted_double_norm'], dev2(r), r['ret_code']), flush=True)
    c, cp = controls.copy(name)
    olc.set_reduction(c, [9], {'CTModeRun': -1, 'MLStabThres': '1.0d-3'})
    for v, label in (('', 'as template'), ('R', 'R not exchanged'), ('K', 'P not reversed'), ('RK', 'neither')):
        res = controls.evaluate(cp, pts, masses[0], v)
        out['controls'][label] = [keep(r) for r in res]
        for t, r in zip(tags, res):
            print('  control %-16s %-8s c1 %.13f pred %.13f diff %+.3e | %s' % (
                label, t, r['single_norm'], r['predicted_single_norm'],
                r['predicted_single_norm'] - r['single_norm'],
                ' '.join('%s/%s leg %d: %+.10f' % (k['label'], k['kind'], k['leg'], k['contr']) for k in r['links'])),
                flush=True)
    json.dump(out, open(os.path.join(DATA, 'poles_%s.json' % name), 'w'), indent=1)


def equal(name):
    """The controls at m_c = m_b = M/2: (1/R-R)/2 = 0, no control on R."""
    c, cp = controls.copy(name)
    half = sum(CASES[name][1].values()) / 2
    olc.set_masses(c, {4: half, 5: half})
    masses = olc.driver_masses(cp)
    pts, tags = points(masses)
    olc.set_reduction(c, [9], {'CTModeRun': -1, 'MLStabThres': '1.0d-3'})
    out = dict(process=CASES[name][0] + EXCLUDE, masses=masses, tags=tags, points=pts, controls={})
    print('== equal masses', name, out['process'], masses, flush=True)
    for v, label in (('', 'as template'), ('R', 'R not exchanged'), ('K', 'P not reversed')):
        res = controls.evaluate(cp, pts, masses[0], v)
        out['controls'][label] = [keep(r) for r in res]
        for t, r in zip(tags, res):
            print('  control %-16s %-8s c1 %.13f pred %.13f diff %+.3e | %s' % (
                label, t, r['single_norm'], r['predicted_single_norm'],
                r['predicted_single_norm'] - r['single_norm'],
                ' '.join('%s/%s leg %d: %+.10f' % (k['label'], k['kind'], k['leg'], k['contr']) for k in r['links'])),
                flush=True)
    json.dump(out, open(os.path.join(DATA, 'equal_%s.json' % name), 'w'), indent=1)


def keepw(name):
    """[virt=QCD] as generated against the same with the loops with a W kept
    (mg_keepw.py), the W width 0 in both: the computed poles, ONIA_IR_POLES and
    the P -> S terms by daughter."""
    out = dict(process=CASES[name][0] + EXCLUDE, w_width=0., runs={})
    for label, n in (('as generated', name), ('W loops kept', name + '_keepw')):
        d, _ = build(n)
        c, cp = controls.copy(n)
        olc.set_widths(c, {24: 0.})
        masses = olc.driver_masses(cp)
        pts, tags = points(masses)
        out.update(masses=masses, tags=tags, points=pts)
        print('== %s (%s), W width 0' % (name, label), flush=True)
        for mode, prec in ((-1, 'default'), (4, 'QP')):
            olc.set_reduction(c, [9], {'CTModeRun': mode, 'MLStabThres': '1.0d-3'})
            res = controls.evaluate(cp, pts, masses[0])
            out['runs']['%s, %s' % (label, prec)] = [keep(r) for r in res]
            for t, r in zip(tags, res):
                singlet = sum(k['contr'] for k in r['links'] if k['kind'] == 'Delta')
                print('  %-7s %-8s fin %.12f c1 %.13f pred %.13f diff %+.3e | Delta links %+.10f | c2 %.12f pred %.12f | %d'
                      % (prec, t, r['finite_norm'], r['single_norm'], r['predicted_single_norm'],
                         r['predicted_single_norm'] - r['single_norm'], singlet, r['double_norm'],
                         r['predicted_double_norm'], r['ret_code']), flush=True)
    # the controls on the complete loops (the last copy), double precision
    olc.set_reduction(c, [9], {'CTModeRun': -1, 'MLStabThres': '1.0d-3'})
    out['controls'] = {}
    for v, vlabel in (('R', 'R not exchanged'), ('K', 'P not reversed'), ('RK', 'neither')):
        res = controls.evaluate(cp, pts, masses[0], v)
        out['controls'][vlabel] = [keep(r) for r in res]
        for t, r in zip(tags, res):
            print('  control %-16s %-8s c1 %.13f pred %.13f diff %+.3e | %s' % (
                vlabel, t, r['single_norm'], r['predicted_single_norm'],
                r['predicted_single_norm'] - r['single_norm'],
                ' '.join('%s/%s leg %d: %+.10f' % (k['label'], k['kind'], k['leg'], k['contr']) for k in r['links'])),
                flush=True)
    json.dump(out, open(os.path.join(DATA, 'keepw_%s.json' % name), 'w'), indent=1)


def card_value(d, block, pattern=r'(?m)^\s*\d+\s+(\S+)'):
    text = open(os.path.join(d, 'Cards', 'onia_card.dat')).read()
    m = re.search(r'(?im)^block\s+%s\s*$' % block, text)
    return None if not m else float(re.search(pattern, text[m.end():]).group(1))


def iden(pdir):
    return int(re.search(r'ONIA_IDEN=(\d+)', open(os.path.join(pdir, 'onia_loop_data.inc')).read()).group(1))


def reverse(name):
    dd, dp = build(name + '_dec')
    pd, pp = build(name + '_prod')
    proc = (CASES[name + '_dec'][0] + EXCLUDE, CASES[name + '_prod'][0] + EXCLUDE)
    rows = []
    print('== %s | %s' % proc, flush=True)
    for mc, mb in ((30., 90.), (90., 30.), (50., 70.), (60., 60.)):
        for d in (dd, pd):
            olc.set_masses(d, {4: mc, 5: mb})
        masses = olc.driver_masses(dp)
        m, mw = masses[0], masses[1]
        k = (m * m - mw * mw) / (2 * m)
        zrest = [[m, 0., 0., 0.], [m - k, 0., 0., k], [k, 0., 0., -k]]
        gen, _ = points(masses, 1)
        pts = [zrest, gen[0], gen[1]]
        tags = ['rest z', 'rest', 'boost']
        # the same momenta, the bound state last
        rev = [[p[1], p[2], p[0]] for p in pts]
        for mode, label in ((-1, 'default'), (4, 'QP')):
            for d in (dd, pd):
                olc.set_reduction(d, [9], {'CTModeRun': mode, 'MLStabThres': '1.0d-3'})
            a = olc.run_points(dp, pts, mu=m)
            b = olc.run_points(pp, rev, mu=m)
            for t, x, y in zip(tags, a, b):
                rows.append(dict(m_c=mc, m_b=mb, mode=label, tag=t, decay=keep(x), production=keep(y),
                                 born_ratio=x['born'] / y['born']))
                print('  m_c %g m_b %g %-7s %-6s Born ratio %.13f | fin %.13f %.13f (%.0e) | c1 %.13f %.13f pred %.13f %.13f'
                      ' | c2 %.12f %.12f | %d %d' % (
                          mc, mb, label, t, x['born'] / y['born'], x['finite_norm'], y['finite_norm'],
                          abs(x['finite_norm'] / y['finite_norm'] - 1), x['single_norm'], y['single_norm'],
                          x['predicted_single_norm'], y['predicted_single_norm'], x['double_norm'], y['double_norm'],
                          x['ret_code'], y['ret_code']), flush=True)
    for d in (dd, pd):
        olc.set_masses(d, CASES[name + '_dec'][1])
    info = dict(iden_decay=iden(dp), iden_production=iden(pp), ldme_decay=card_value(dd, 'ldme_decay'),
                ldme_production=card_value(pd, 'ldme'))
    # FACT has 1/(2J+1) in the production only, ONIA_IDEN has it in the decay
    twoj1 = 2 * int(re.search(r'\|\dP(\d)8', proc[0]).group(1)) + 1
    info['expected_born_ratio'] = (info['iden_production'] / (info['iden_decay'] / twoj1)
                                   * info['ldme_decay'] / info['ldme_production'])
    print('  ', info, flush=True)
    json.dump(dict(decay=proc[0], production=proc[1], normalisation=info, rows=rows),
              open(os.path.join(DATA, 'reverse_%s.json' % name), 'w'), indent=1)


if __name__ == '__main__':
    for n in sys.argv[2:]:
        try:
            dict(poles=poles, reverse=reverse, equal=equal, keepw=keepw)[sys.argv[1]](n)
        except Exception as e:
            import traceback
            traceback.print_exc()
            print('FAIL', sys.argv[1], n, repr(e)[:300], flush=True)

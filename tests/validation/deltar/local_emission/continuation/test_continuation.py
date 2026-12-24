"""Tests of the continuation harness (shower.cc opt-in flags, lhe_audit.py,
rescale_q0.py, run.py).

Pure-Python tests always run. Tests that compile and run the driver need
$PYTHIA8 and an LHE input: $CONTINUATION_LHE, or by default
<workspace>/local_radiation/runs/dy/Events/first/events.lhe.gz. They
compile into a temporary directory (about a minute) and use 300 events.

    python3 -m pytest -q MadGraph7/tests/validation/deltar/local_emission/continuation
"""

import csv
import gzip
import math
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

sys.dont_write_bytecode = True   # no caches next to modules of other tools
HERE = Path(__file__).resolve().parent
DELTAR = HERE.parents[1]
MG7 = DELTAR.parents[2]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(DELTAR / 'soft_response' / 'veto'))
import lhe_audit  # noqa: E402
import rescale_q0  # noqa: E402
import run as continuation_run  # noqa: E402

DRIVER = DELTAR / 'shower.cc'

# Text that other scripts replace in shower.cc; each must stay unique.
ANCHORS = [
    '  double weight = 0.;     // XWGTUP, as written',
    '      ls >> ev.nup >> idprup >> ev.weight >> ev.scalup;',
    'lock(std::string(sh) + ":alphaSvalue", "0.118", mg);',
    'lock(std::string(sh) + ":alphaSorder", "1", mg);',
    'pythia.readString(s.key + " = " + s.value)',
    'pythiaH->readString(s.key + " = " + s.value)',
    '#include "fjcore.hh"',
    '  pythia.setLHAupPtr(reader);',
    '    bool good = pythia.next();',
    '  pythia.stat();',
    '  while (reader->nRead() < nShower) {',
]


# ----------------------------------------------------------------------
# Source-level checks
# ----------------------------------------------------------------------

@pytest.mark.parametrize('anchor', ANCHORS)
def test_anchor_unique(anchor):
    assert DRIVER.read_text().count(anchor) == 1


@pytest.mark.parametrize('fixed', [False, True])
def test_veto_patch_applies(fixed):
    import build_veto
    src = build_veto.source(fixed)
    assert 'MG7AngularTest' in src or 'MG7_ANGULAR' in src


def test_default_flags_documented():
    src = DRIVER.read_text()
    for flag in ('--ceiling M        off|audit|clamp', '--ceiling-factor', '--h-global-recoil on|off'):
        assert flag in src
    # The opt-in loop is entered only with an opt-in flag.
    assert 'optIn = ceilingMode != "off" || !hGlobalRecoil' in src


# ----------------------------------------------------------------------
# Synthetic deltar_mode 3 LHE files
# ----------------------------------------------------------------------

MZ = 91.1876
EBEAM = 6500.
MASS = {4: 1.5, 5: 4.8}


def header(q0, contract_nborn=0):
    return ('<LesHouchesEvents version="3.0">\n<header>\n<MGRunCard>\n'
            '  6500.0\t= ebeam1 ! beam 1 energy in GeV\n'
            '  6500.0\t= ebeam2 ! beam 2 energy in GeV\n'
            '  3\t= deltar_mode ! test\n'
            '  %r\t= deltar_qcut ! mode 3 only: technical resolution q0\n'
            '  0\t= deltar_shower_start ! start of the hard remainder\n'
            '</MGRunCard>\n<MonteCarloMasses>\n  4 1.5\n  5 4.8\n</MonteCarloMasses>\n'
            '<MCatNLOMatching>\n  born_coloured_partons = %d\n</MCatNLOMatching>\n'
            '</header>\n<init>\n 2212 2212 6.5E+03 6.5E+03 0 0 247000 247000 -4 1\n'
            ' 1.0E+00 1.0E-02 1.0E+00 1\n</init>\n' % (float(q0), contract_nborn))


def particle(pid, st, m1, m2, col, acol, p, m=0.):
    return '  %d %d %d %d %d %d %.17E %.17E %.17E %.17E %.17E 0 9\n' % (
        pid, st, m1, m2, col, acol, p[0], p[1], p[2], p[3], m)


def event(parts, kind, q, isorh, scales=None, scalup=None, weight=1.):
    scalup = q if scalup is None else scalup
    s = '<event>\n %d 0 %.8E %.8E 7.5E-03 1.1E-01\n' % (len(parts), weight, scalup)
    s += ''.join(particle(*p) for p in parts)
    s += ('#aMCatNLO %d 0 0 0 0 0.0D+00 0.0D+00 0 0 0 0.0D+00 0.0D+00 0.0D+00 0.0D+00 0.0D+00'
          ' DR3 %d %22.14E\n' % (isorh, kind, q))
    if scales is None:
        coloured = [i for i, p in enumerate(parts, 1) if p[0] in (1, 2, 3, 4, 5, -1, -2, -3,
                                                                 -4, -5, 21)]
        scales = {'scalup_%d_%d' % (i, j): q for i in coloured for j in coloured if i != j}
    s += "<scales muf='-1' mur='-1' %s>\n</scales>\n</event>\n" % ' '.join(
        "%s='%.8E'" % kv for kv in scales.items())
    return s


def boost(p, v):
    """Boost p = (px, py, pz, E) by the velocity of v."""
    b = [v[k] / v[3] for k in range(3)]
    b2 = sum(x * x for x in b)
    if b2 == 0.:
        return p
    gam = 1. / math.sqrt(1. - b2)
    bp = sum(b[k] * p[k] for k in range(3))
    f = (gam - 1.) * bp / b2 + gam * p[3]
    return tuple(p[k] + f * b[k] for k in range(3)) + (gam * (p[3] + bp),)


def born_kinematics(y, kt=0., m=0.):
    """Z (as e- e+) with transverse momentum kt, a recoiling gluon and two
    incoming partons of mass m along the beams (momentum conserved)."""
    mt = math.hypot(MZ, kt)
    z = (kt, 0., mt * math.sinh(y), mt * math.cosh(y))
    g = None
    if kt:
        g = (-kt, 0., kt * math.sinh(-0.3), kt * math.cosh(-0.3))
    lep = [boost((s * MZ / 2., 0., 0., MZ / 2.), z) for s in (1., -1.)]
    tot = [z[k] + (g[k] if g else 0.) for k in range(4)]
    shat = tot[3] ** 2 - sum(tot[k] ** 2 for k in range(3))
    # Final state at rest transversally (pT balance): boost along z only.
    pstar = math.sqrt(shat / 4. - m * m)
    along = (0., 0., tot[2], tot[3])
    a = boost((0., 0., pstar, math.sqrt(shat) / 2.), along)
    b = boost((0., 0., -pstar, math.sqrt(shat) / 2.), along)
    return a, b, lep, g


def s0_event(q, flav=2, y=0.4):
    m = MASS.get(flav, 0.)   # massive incoming c/b as in MG7 files (MC masses)
    a, b, lep, _ = born_kinematics(y, m=m)
    return [(flav, -1, 0, 0, 501, 0, a, m), (-flav, -1, 0, 0, 0, 501, b, m),
            (11, 1, 1, 2, 0, 0, lep[0]), (-11, 1, 1, 2, 0, 0, lep[1])]


def real_event(kt, flav=2, y=0.2):
    a, b, lep, g = born_kinematics(y, kt)
    return [(flav, -1, 0, 0, 501, 0, a), (-flav, -1, 0, 0, 0, 502, b),
            (11, 1, 1, 2, 0, 0, lep[0]), (-11, 1, 1, 2, 0, 0, lep[1]),
            (21, 1, 1, 2, 501, 502, g)]


@pytest.mark.parametrize('beam', [0, 1])
def test_evolution_scale_and_wrong_ordering(tmp_path, beam):
    parts = real_event(25.)
    p, r, g = parts[beam][6], parts[1-beam][6], parts[-1][6]
    pt = lhe_audit.isr_pt_evol(p, r, g)
    assert pt > 25.
    path = tmp_path / 'evolution.lhe'
    end = event(parts, 1, pt, 2) + '</LesHouchesEvents>\n'
    def card(order):
        return header(1.).replace('</MGRunCard>', f' {order} = deltar_ordering\n</MGRunCard>')
    path.write_text(card(1) + end)
    meta, rows = lhe_audit.audit(path)
    assert meta['deltar_ordering'] == 1 and rows[0]['flags'] == ''
    assert rows[0]['isr_ptevol_over_q'] == pytest.approx(1.)
    path.write_text(card(0) + end)
    assert lhe_audit.audit(path)[1][0]['flags'] == 'resol'
    path.write_text(card(2) + end)
    assert lhe_audit.audit(path)[1][0]['flags'] == ''
    path.write_text(card(2) + event(parts, 2, 25., 2) + '</LesHouchesEvents>\n')
    assert lhe_audit.audit(path)[1][0]['flags'] == ''
    path.write_text(card(2) + event(parts, 2, pt, 2) + '</LesHouchesEvents>\n')
    assert lhe_audit.audit(path)[1][0]['flags'] == 'resol'
    path.write_text(card(3) + end)
    with pytest.raises(ValueError, match='deltar_ordering'):
        lhe_audit.audit(path)


def test_global_fsr_scale_and_boost():
    rest = (0., 0., 0., 400.)
    pi = (15., 0., 0., 15.)
    pj = (0., 0., 40., 50.)
    z = (50 - 30**2 * 15/1500) / 65
    expected = math.sqrt(z * (1 - z) * 1500)
    for v in [(0., 0., 0., 1.), (0., 0., 0.75, 1.)]:
        inputs = [boost(p, v) for p in (rest, pi, pj)]
        assert lhe_audit.evolution_pt(*inputs, 30.) == pytest.approx(expected)
    # With a massless sister at right angles, t = Durham * max(z,1-z).
    assert lhe_audit.evolution_pt(rest, pi, (0., 0., 40., 40.), 0.) == pytest.approx(
        15 * math.sqrt(2.) * 40 / 55)


@pytest.mark.parametrize("card,contract,scale,flag", [
    ("False", "F", 25., ""), ("False", "F", -1., "scalup"),
    ("True", "T", 25., "noscales"), ("False", "T", 25., "noscales"),
])
def test_ordinary_scalup_and_mandatory_delta_scales(tmp_path, card, contract, scale, flag):
    record = event(real_event(25.), 1, 25., 2, scalup=scale)
    record = record[:record.index(' DR3 ')] + '\n</event>\n'
    path = tmp_path / 'ordinary.lhe'
    text = header(1.).replace('3\t= deltar_mode', '0\t= deltar_mode')
    text = text.replace('</MGRunCard>', f'{card} = mcatnlo_delta\n</MGRunCard>')
    text = text.replace('</MCatNLOMatching>', f'mcatnlo_delta = {contract}\n</MCatNLOMatching>')
    path.write_text(text + record + '</LesHouchesEvents>\n')
    _, rows = lhe_audit.audit(path)
    assert rows[0]['flags'] == flag
    if not flag:
        assert rows[0]['proc_scale'] == rows[0]['q'] == scale


def test_native_directed_scales_have_no_common_ceiling(tmp_path):
    # In mode 0, SCALUP=-1 allows a gluon's two directed scales to
    # straddle the largest of the individual particle starts.
    scales = {'scalup_5_1': 30., 'scalup_5_2': 10., 'scalup_1_5': 20., 'scalup_2_5': 10.}
    record = event(real_event(25.), 1, 25., 2, scales=scales, scalup=-1.)
    record = record[:record.index(' DR3 ')] + record[record.index('\n<scales'):]
    path = tmp_path / 'native.lhe'
    path.write_text(header(1.).replace('3\t= deltar_mode', '0\t= deltar_mode') +
                    record + '</LesHouchesEvents>\n')
    _, rows = lhe_audit.audit(path)
    assert rows[0]['q'] == 20.
    assert rows[0]['scales_max_rel'] == .5
    assert not rows[0]['flags']


def test_replay_two_sides_of_mass_adjustment(tmp_path):
    path = tmp_path / 'moved.lhe'
    path.write_text(header(1.) + event(real_event(25.1), 1, 25., 2) + '</LesHouchesEvents>\n')
    _, rows = lhe_audit.audit(path)
    assert rows[0]['flags'] == 'resol'
    rec = list(lhe_audit.events(path))[1][1]
    key = lhe_audit.event_digest(rec)
    obs = tmp_path / 'selected.csv'
    line = ('ievt,digest,kind,isorh,i,j,ceiling,selected,regenerated,shifted,momentum_error\n'
            f'0,{key},1,2,5,1,25.,25.,25.,25.1,0.\n')
    obs.write_text(line)
    meta, rows = lhe_audit.audit(path, mass_replay=obs)
    assert not rows[0]['flags'] and rows[0]['mass_shift'] == pytest.approx(.004)
    assert lhe_audit.summarise(meta, rows)['classes']['W']['n_post_mass_discrepancies'] == 1
    for field, flag in [(6, 'replay'), (7, 'replay'), (8, 'replay'), (9, 'resol'), (10, 'replay')]:
        data = line.splitlines()[1].split(',')
        data[field] = '9'
        obs.write_text(line.splitlines()[0] + '\n' + ','.join(data) + '\n')
        assert flag in lhe_audit.audit(path, mass_replay=obs)[1][0]['flags']
    for bad in [line.splitlines()[0], line.replace(key, 'x'), line.replace(',25.1,', ',nan,'),
                line + line.splitlines()[1] + '\n']:
        obs.write_text(bad)
        with pytest.raises(ValueError):
            lhe_audit.audit(path, mass_replay=obs)


def write_sample(path, q0, extra=()):
    floor_b = math.sqrt(2.) * MASS[5]
    ev = [event(s0_event(q0), 0, q0, 1),
          event(s0_event(max(q0, floor_b), flav=5), 0, max(q0, floor_b), 1),
          event(real_event(25.), 1, max(q0, 25.), 2),
          event(real_event(0.6 * q0), 1, q0, 2),
          event(real_event(40.), 2, max(q0, 40.), 2)]
    ev += list(extra)
    path.write_text(header(q0) + ''.join(ev) + '</LesHouchesEvents>\n')
    return path


@pytest.mark.parametrize('line, message', [('  1\t= deltar_shower_start\n', 'the value 1'), ('', 'no line')])
def test_audit_needs_the_old_shower_start(tmp_path, line, message):
    path = write_sample(tmp_path / 'a.lhe', 1.)
    path.write_text(re.sub(r'(?m)^.*= deltar_shower_start.*\n', line, path.read_text()))
    with pytest.raises(ValueError, match=message):
        lhe_audit.audit(path)


@pytest.mark.parametrize('q0', [1., 7.])
def test_audit_clean_sample(tmp_path, q0):
    meta, rows = lhe_audit.audit(write_sample(tmp_path / 'a.lhe', q0))
    assert meta['q0'] == q0 and meta['n_born'] == 0
    assert [r['cls'] for r in rows] == ['S0', 'S0', 'W', 'W', 'F']
    assert [r['flags'] for r in rows] == [''] * 5
    rule = rows[1]['s0_rule']
    assert rule == ('floor' if q0 < math.sqrt(2.) * 4.8 else 'q0')
    assert rows[1]['heavy'] == ('b:floor|b:floor' if q0 < 6.7 else 'b:regular|b:regular')
    assert rows[2]['resol_kind'] == 'isr' and rows[2]['resol_rel'] < 1e-9


@pytest.mark.parametrize('q0', [1., 7.])
@pytest.mark.parametrize('case,flag', [
    ('scalup', 'scalup'), ('scales', 'scales'), ('colour', 'colour'), ('top', 'beam'),
    ('below_q0', 'q0'), ('s0_light', 'q0'), ('resol', 'resol'), ('nonpos', 'scales_nonpositive'),
    ('untagged', 'tag'), ('kind', 'tag'),
])
def test_audit_flags(tmp_path, q0, case, flag):
    kt = 30.
    parts, kind, q, isorh, sc, su = real_event(kt), 1, max(q0, kt), 2, None, None
    if case == 'scalup':
        su = 2 * q
    elif case == 'scales':
        sc = {'scalup_1_5': 2 * q, 'scalup_5_1': q}
    elif case == 'colour':
        parts[4] = parts[4][:4] + (501, 501) + parts[4][6:]
    elif case == 'top':
        parts[0] = (6,) + parts[0][1:]
    elif case == 'below_q0':
        kind, q, parts, isorh = 0, 0.5 * q0, s0_event(q0), 1
    elif case == 's0_light':
        kind, q, parts, isorh = 0, 2 * q0, s0_event(q0), 1
    elif case == 'resol':
        q = 1.5 * q
    elif case == 'nonpos':
        sc = {'scalup_1_5': -1., 'scalup_5_1': q}
    elif case == 'kind':
        kind = 0      # S0 kind on an H-tagged event
    bad = event(parts, kind, q, isorh, scales=sc, scalup=su)
    if case == 'untagged':
        bad = re.sub(r' DR3 [^\n]*', '', bad)
    meta, rows = lhe_audit.audit(write_sample(tmp_path / 'b.lhe', q0, [bad]))
    assert flag in rows[-1]['flags'].split()
    assert all(r['flags'] == '' for r in rows[:-1])


def test_rescale_q0(tmp_path):
    src = write_sample(tmp_path / 'q1.lhe', 1.)
    before = src.read_bytes()
    dst = tmp_path / 'q7.lhe.gz'
    st = rescale_q0.rescale(src, dst, 7.)
    assert src.read_bytes() == before
    assert st['q0_old'] == 1. and st['s0'] == 2 and st['raised'] == 1 and st['kept'] == 2
    meta, rows = lhe_audit.audit(dst)
    assert meta['q0'] == 7.
    assert [r['flags'] for r in rows] == [''] * 5
    assert [round(r['q'], 6) for r in rows] == [7., 7., 25., 7., 40.]
    assert rows[1]['s0_rule'] == 'q0'
    with pytest.raises(SystemExit):
        rescale_q0.rescale(dst, tmp_path / 'x.lhe', 3.)


# ----------------------------------------------------------------------
# Driver tests (compile shower.cc; need PYTHIA8 and an input file)
# ----------------------------------------------------------------------

def input_lhe():
    p = os.environ.get('CONTINUATION_LHE')
    if p:
        return Path(p)
    return MG7.parent / 'local_radiation/runs/dy/Events/first/events.lhe.gz'


need_driver = pytest.mark.skipif(
    'PYTHIA8' not in os.environ or not input_lhe().is_file(),
    reason='needs $PYTHIA8 and an LHE input ($CONTINUATION_LHE)')


@pytest.fixture(scope='module')
def work(tmp_path_factory):
    d = tmp_path_factory.mktemp('continuation')
    exe = continuation_run.build(d)
    src = input_lhe()
    plain = d / 'input.lhe'
    opener = gzip.open if src.read_bytes()[:2] == b'\x1f\x8b' else open
    with opener(src, 'rb') as fi:
        plain.write_bytes(fi.read())
    meta, _ = lhe_audit.audit(plain, limit=300)
    nb = meta['n_born']
    return dict(dir=d, exe=exe, lhe=plain, nb=nb)


def shower(work, name, *args):
    out = work['dir'] / name
    cmd = [str(work['exe']), '--lhe', str(work['lhe']), '--out', str(out), '--seed', '11',
           '--nevents', '300', '--n-born', str(work['nb'])] + list(args)
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    rows = list(csv.DictReader(open(str(out) + '.csv')))
    summ = Path(str(out) + '.summary.txt').read_text()
    return rows, summ


def optin(summ):
    return [l for l in summ.splitlines() if l.startswith('optin_class ')]


@need_driver
def test_default_matches_head(work):
    head = subprocess.run(['git', '-C', str(MG7), 'show', 'HEAD:tests/validation/deltar/shower.cc'],
                          capture_output=True, text=True)
    if head.returncode or head.stdout == DRIVER.read_text():
        pytest.skip('no committed driver that differs from the working tree')
    d = work['dir'] / 'head'
    d.mkdir(exist_ok=True)
    (d / 'shower.cc').write_text(head.stdout)
    py = Path(os.environ['PYTHIA8'])
    subprocess.run(['g++', '-O2', '-std=c++17', '-I' + str(continuation_run.FJ),
                    '-I' + str(py / 'include'), str(d / 'shower.cc'), str(work['dir'] / 'fjcore.o'),
                    '-L' + str(py / 'lib'), '-Wl,-rpath,' + str(py / 'lib'), '-lpythia8', '-ldl',
                    '-o', str(d / 'shower_head')], check=True)
    for extra in ([], ['--event-seeds']):
        rows, summ = shower(work, 'new' + ''.join(extra), *extra)
        w2 = dict(work, exe=d / 'shower_head')
        rows0, summ0 = shower(w2, 'head' + ''.join(extra), *extra)
        assert rows == rows0
        strip = lambda s: [l for l in s.splitlines()
                           if not l.startswith(('lhe_file', 'csv_file'))]
        assert strip(summ) == strip(summ0)


@need_driver
@pytest.mark.parametrize('seeds', [[], ['--event-seeds']])
def test_hooks_do_not_perturb(work, seeds):
    rows, _ = shower(work, 'def', *seeds)
    for mode in ('audit', 'clamp'):
        r, s = shower(work, mode, '--ceiling', mode, *seeds)
        assert r == rows
        assert optin(s)
        for line in optin(s):
            assert ' violating_events=0 ' in line
            assert ' start_above_q_events=0 ' in line


@need_driver
def test_split_instances(work):
    rows, _ = shower(work, 'def_es', '--event-seeds')
    r, s = shower(work, 'split_es', '--event-seeds', '--ceiling', 'clamp',
                  '--h-global-recoil', 'off')
    assert [x['ievt'] for x in r] == [x['ievt'] for x in rows]
    assert [x['status'] for x in r] == [x['status'] for x in rows]
    assert [x for x in r if x['sh'] == 'S'] == [x for x in rows if x['sh'] == 'S']
    assert 'optin_h_global_recoil = off' in s
    for line in optin(s):
        if line.split()[1] in ('W', 'F', 'H'):
            assert ' global_recoil_fsr=0 ' in line


@need_driver
def test_negative_control(work):
    _, s = shower(work, 'half_audit', '--ceiling', 'audit', '--ceiling-factor', '0.5')
    assert sum(int(l.split(' violating_events=')[1].split()[0]) for l in optin(s)) > 0
    _, s = shower(work, 'half_clamp', '--ceiling', 'clamp', '--ceiling-factor', '0.5')
    assert all(' violating_events=0 ' in l for l in optin(s))
    assert sum(int(l.split(' start_above_q_events=')[1].split()[0]) for l in optin(s)) > 0


@need_driver
def test_veto(work):
    rows, _ = shower(work, 'def_es2', '--event-seeds', '--ceiling', 'clamp')
    r, s = shower(work, 'veto_es', '--event-seeds', '--ceiling', 'veto')
    for line in optin(s):
        assert float(line.split(' max_fsr_mgkt_over_q=')[1].split()[0]) <= 1. + 1e-7
    vetoed = {x['ievt'] for x in csv.DictReader(open(str(work['dir'] / 'veto_es') + '.ceiling.csv'))
              if int(x['n_veto']) > 0}
    changed = {x['ievt'] for x, y in zip(rows, r) if x != y}
    assert vetoed and changed <= vetoed


@need_driver
def test_run_py(work, tmp_path):
    out = tmp_path / 'r'
    r = subprocess.run([sys.executable, '-I', str(HERE / 'run.py'), str(input_lhe()), '--out',
                        str(out), '--driver', str(work['exe']), '--nevents', '300'],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout + r.stderr
    assert 'failed=0' in r.stdout
    assert Path(str(out) + '.report.md').is_file()
    assert not Path(str(out) + '.work').exists()

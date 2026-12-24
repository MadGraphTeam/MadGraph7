"""Synthetic direct LHEF3 fixtures against MG's real Pythia8 driver.

Set PYTHIA8 to an installation with bin/pythia8-config to run these tests.
They do not generate a process or require HepMC.
"""
import math
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from madgraph.various import mcatnlo_shower as shower
from madgraph.various.shower_card import ShowerCard

HERE = Path(__file__).resolve().parents[3] / 'Template/NLO/MCatNLO/pythia8'
HEADER = """<LesHouchesEvents version="3.0">
<header>
</header>
<init>
2212 2212 6500 6500 0 0 0 0 -4 1
1 0 1 1
</init>
"""


def record(n, kind, pts, weight=1, scale=80., weak=False, scalar=False,
           angles=(0., 2., -2.), asymmetric=True):
    """Conserve four-momentum, charge and colour. Weak fixtures use ug -> W+d(g)."""
    count = len(pts)
    assert count == n + int(kind in 'HWF')
    jets = [(pt * math.cos(phi), pt * math.sin(phi)) for pt, phi in zip(pts, angles)]
    wx, wy = -sum(x for x, y in jets), -sum(y for x, y in jets)
    mw = 80.379
    we = math.sqrt(mw * mw + wx * wx + wy * wy)
    beam = (we + sum(pts)) / 2
    q = f'{scale:.7e}'
    particles = [(2, 501, 0, 0., 0., beam, beam, 0.),
                 (-1, 0, 501 + count, 0., 0., -beam, beam, 0.),
                 (24, 0, 0, wx, wy, 0., we, mw)]
    if weak:
        particles[1] = (21, 502, 501, 0., 0., -beam, beam, 0.)
    for i, ((px, py), pt) in enumerate(zip(jets, pts)):
        if weak:
            colour = (1, 501 + count, 0) if not i else (21, 501 + i, 502 + i)
        else:
            colour = 21, 501 + i, 502 + i
        particles.append((*colour, px, py, 0., pt, 0.))
    nup = len(particles)
    lines = [f"<event npLO=' -1 ' npNLO=' {n} '>",
             f'{nup} 1 {weight} {q} 0.0078 0.118']
    labels, starts = [], []
    for i, (pid, c, a, x, y, z, e, m) in enumerate(particles, 1):
        mothers = '-1 0 0' if i <= 2 else '1 1 2'
        lines.append(f'{pid} {mothers} {c} {a} {x} {y} {z} {e} {m} 0 9')
        if i > 2:
            # Without fxfx_delta Pythia takes the largest label for SCALUP.
            label = float(q) - .001 * ((i == 3 and not scalar) or (weak and i == 4))
            labels.append(f'pt_clust_{i}="{label:.16E}"')
        if scalar:
            continue
        for j, other in enumerate(particles, 1):
            if i == j or not ({c, a} & set(other[1:3]) - {0}):
                continue
            # A gluon can have several unequal directed starts. A weak
            # quark can carry the full scale despite its lower label.
            value = q
            if asymmetric and kind in 'SH' and (i == 2 or (i > 3 and not weak)):
                value = f'{scale * (0.2 + 0.01 * j):.7e}'
            starts.append(f'scalup_{i}_{j}="{value}"')
    typ = 1 if kind in 'S0' else 2
    dr = '' if kind in 'SH' else f' DR3 {"0WF".index(kind)} {scale:.14E}'
    lines.append(f'#aMCatNLO {typ} 5 4 4 4 0.1D+03 0.1D+03 0 0 0 0 0 0 0 0{dr}')
    lines.append('<scales ' + ' '.join(labels + starts) + '></scales>')
    lines.append('<clustering type="test" step_1="1,3;80;mom=2"></clustering>')
    lines.append('</event>')
    return '\n'.join(lines) + '\n'


def commands(n, mode, total, joint=True, shower=False, njmax=2, cut=30.):
    onoff = lambda switch: 'on' if switch else 'off'
    return f"""Main:numberOfEvents = {total}
Main:spareMode1 = {total}
Main:spareMode2 = {mode}
Main:spareWord1 = average
Random:setSeed = on
Random:seed = 11592
Print:quiet = on
Beams:frameType = 4
Beams:LHEF = events.lhe
Beams:setProductionScalesFromLHEF = on
Beams:setDipoleShowerStartingScalesFromLHEF = {onoff(joint)}
PartonShowers:model = 1
PartonLevel:all = on
PartonLevel:FSR = {onoff(shower)}
PartonLevel:ISR = {onoff(shower)}
PartonLevel:MPI = off
BeamRemnants:primordialKT = off
HadronLevel:all = off
ProcessLevel:resonanceDecays = off
24:mayDecay = off
PDF:pSet = 13
TimeShower:pTmaxMatch = 1
SpaceShower:pTmaxMatch = 1
TimeShower:globalRecoil = {onoff(mode != 3 or n > 0)}
TimeShower:globalRecoilMode = 2
TimeShower:nPartonsInBorn = {n}
TimeShower:nMaxGlobalRecoil = 1
TimeShower:nMaxGlobalBranch = 1
TimeShower:limitPTmaxGlobal = on
TimeShower:dampenBeamRecoil = off
TimeShower:weightGluonToQuark = 1
TimeShower:recoilDeadCone = on
SpaceShower:rapidityOrder = off
SpaceShower:dipoleRecoil = off
TimeShower:MEcorrections = off
SpaceShower:MEcorrections = off
TimeShower:MEextended = off
TimeShower:MEafterFirst = off
TimeShower:QEDshowerByQ = off
TimeShower:QEDshowerByL = off
TimeShower:QEDshowerByOther = off
TimeShower:QEDshowerByGamma = off
SpaceShower:QEDshowerByQ = off
SpaceShower:QEDshowerByL = off
JetMatching:doFxFx = on
JetMatching:merge = on
JetMatching:scheme = 1
JetMatching:setMad = off
JetMatching:doVeto = on
JetMatching:doShowerKt = off
JetMatching:coneRadius = 1.
JetMatching:etaJetMax = 1000.
JetMatching:nQmatch = 5
JetMatching:nJetMax = {njmax}
JetMatching:qCutME = 10.
JetMatching:qCut = {cut}
"""


def contract(path, n, mode, exported_max=None):
    card = dict(parton_shower='PYTHIA8', mcatnlo_delta=True, fxfx_delta=True,
                deltar_mode=mode, ickkw=3, ptj=10.)
    proc = dict(splitting_types=['QCD'],
                max_n_matched_jets=n if exported_max is None else exported_max)
    con = shower.contract_from_generation(str(path.parent), card, proc, [path])
    return shower.MatchingContract.from_banner({'mcatnlomatching': con.to_text()}, path)


class Installation:
    version = '8.318'
    path = 'test'

    def has_setting(self, name):
        return True

    def has_lhapdf6(self):
        return True


def settings(con, installation=None, **options):
    card = ShowerCard()
    values = dict(njmax=2, qcut=30., ue_enabled=False, hadronize=False,
                  primordialkt=False, wp_stable=True, time_shower_me_corrections=False,
                  qed_shower=False, pythia8_options={'HadronLevel:all': 'off'})
    values.update(options)
    for key, value in values.items():
        card.set_param(key, value)
    count = con['scanned_events']
    run = dict(nevents=count, nevents_total=count, event_norm='average', seed=11592,
               mc_masses={1: .33, 2: .33, 3: .5, 4: 1.5, 5: 4.8, 21: 0.},
               pdf=('internal', None, False))
    return shower.pythia8_settings(con, card, run, installation or Installation())


class TestJointContract(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / 'events.lhe'

    def test_real_only_and_recoil(self):
        self.assertNotIn('fxfx_delta', shower.MatchingContract().to_text())
        for mode, kinds in [(0, 'H'), (3, 'WF')]:
            for n in (0, 1, 2):
                with self.subTest(mode=mode, n=n):
                    self.path.write_text(''.join(record(n, k, [65, 40, 35][:n+1]) for k in kinds))
                    con = contract(self.path, n, mode)
                    self.assertTrue(con['fxfx_delta'])
                    self.assertEqual(con['born_coloured_partons'], n)
                    p = settings(con)
                    self.assertEqual(p.get('Main:spareMode2').value, str(mode))
                    self.assertEqual(p.get('TimeShower:nPartonsInBorn').value, str(n))
                    self.assertEqual(p.get('TimeShower:globalRecoil').value,
                                     'off' if n == 0 and mode == 3 else 'on')
                    self.assertEqual(p.get('JetMatching:nJetMax').value, '2')
                    self.assertEqual(p.get('JetMatching:doVeto').value, 'on')

    def test_real_export_does_not_raise_the_born_merging_maximum(self):
        for mode, kinds in [(0, 'SH'), (3, '0WF')]:
            for n in (0, 1, 2):
                with self.subTest(mode=mode, n=n):
                    self.path.write_text(''.join(
                        record(n, kind, [65, 40, 35][:n + int(kind in 'HWF')])
                        for kind in kinds))
                    con = contract(self.path, n, mode, exported_max=n + 1)
                    self.assertEqual(con['max_n_matched_jets'], n + 1)
                    self.assertEqual(con['born_coloured_partons'], n)
                    for maximum in {n, 2}:
                        cfg = settings(con, njmax=maximum)
                        self.assertEqual(cfg.get('JetMatching:nJetMax').value,
                                         str(maximum))
                    if n:
                        with self.assertRaises(shower.ShowerInterfaceError):
                            settings(con, njmax=n - 1)
                        with self.assertRaises(shower.ShowerInterfaceError):
                            settings(con, pythia8_options={
                                'JetMatching:nJetMax': str(n - 1)})
                    larger = contract(self.path, n, mode, exported_max=n + 2)
                    with self.assertRaises(shower.ShowerInterfaceError):
                        settings(larger, njmax=n)

    def test_checks_even_beyond_scan_prefix(self):
        good = record(0, 'W', [20])
        for bad in [record(1, '0', [20]), record(0, 'H', [20]), record(0, 'W', [20], scalar=True),
                    good.replace('DR3 1', 'DR3 0'), good.replace('npNLO', 'none'),
                    good.replace('npLO', 'none'), good.replace('pt_clust_3', 'pt_clust_4'),
                    good.replace('<scales ', '<scales></scales><scales '),
                    good.replace('<scales ', '<scales mur="10" '),
                    good.replace('8.0000000e+01"', 'nan"'), good.replace('</event>', '')]:
            with self.subTest(bad=bad[-204:]):
                self.path.write_text(good + bad)
                with self.assertRaises(shower.ShowerInterfaceError):
                    shower.scan_events(self.path, max_per_file=1, fxfx_delta_mode=3)

    def test_guard_and_campaign_maximum(self):
        self.path.write_text(record(1, 'S', [40]))
        con = contract(self.path, 1, 0)
        for nj in [1, 3]:
            self.assertEqual(settings(con, njmax=nj).get('JetMatching:nJetMax').value, str(nj))
        old = Installation()
        old.version = '8.317'
        for kwargs in [dict(njmax=-1), dict(njmax=0), dict(qcut=10.),
                       dict(pythia8_options={'jetmatching:njetmax': '0'}),
                       dict(pythia8_options={'jetmatching:qcut': '9'}),
                       dict(pythia8_options={'jetmatching:qcut': 'nan'}),
                       dict(pythia8_options={'JetMatching:doVeto': 'off'},
                            allow_unsafe_shower_options=True),
                       dict(installation=old)]:
            with self.subTest(options=kwargs):
                with self.assertRaises(shower.ShowerInterfaceError):
                    settings(con, **kwargs)
        for key, value in [('npnlo_attribute', False), ('mcatnlo_delta', False),
                           ('ickkw', 0), ('fxfx_delta', False), ('deltar_mode', 1),
                           ('legacy', True), ('fxfx_pythia8_finite_terms', False)]:
            with self.subTest(key=key):
                with self.assertRaises(shower.ShowerInterfaceError):
                    settings(dict(con, **{key: value}))

    def test_matching_of_weak_clusterings(self):
        """Off by default, for FxFx events with and without fxfx_delta."""
        self.path.write_text(record(0, 'W', [35], weak=True))
        con = contract(self.path, 0, 3)
        change = lambda contract, **values: shower.MatchingContract(**dict(contract, **values))
        ordinary = change(con, fxfx_delta=False, mcatnlo_delta=False, deltar_mode=0)
        for events in (con, ordinary):
            self.assertNotIn('MG7:matchWeakJets', settings(events).render())
            varied = settings(events, deltar_fxfx_match_weak=True)
            self.assertIn('MG7:matchWeakJets = on', varied.render())
            for line in ('MG7:matchWeakJets = on', 'JetMatching:doVeto = on',
                         'JetMatching:exclusive = 2', 'JetMatching:nQmatch = 5'):
                self.assertIn(line, varied.render_locked())
        self.assertNotIn('setDipoleShowerStartingScalesFromLHEF = on', varied.render())
        old = Installation()
        old.version = '8.317'
        for events, options in ((change(ordinary, ickkw=0), {}),
                                (change(ordinary, parton_shower='HERWIG7'), {}),
                                (change(con, fxfx_delta=False), {}),
                                (ordinary, {'installation': old})):
            with self.assertRaisesRegex(shower.ShowerInterfaceError, 'deltar_fxfx_match_weak'):
                settings(events, deltar_fxfx_match_weak=True, **options)
        for events in (con, ordinary):
            with self.assertRaisesRegex(shower.ShowerInterfaceError, 'deltar_fxfx_match_weak'):
                settings(events, pythia8_options={'mg7:matchweakjets': 'on'})

    def test_missing_original_banner(self):
        class Legacy(dict):
            def charge_card(self, name):
                return {'fxfx_delta': True}
        with self.assertRaisesRegex(shower.ShowerInterfaceError, 'MCatNLOMatching'):
            shower.legacy_contract(Legacy(), str(self.path.parent), self.path)


class TestJointVeto(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        base = os.environ.get('PYTHIA8')
        if not base or not os.access(Path(base) / 'bin/pythia8-config', os.X_OK) \
                or not shutil.which('make'):
            raise unittest.SkipTest('set PYTHIA8 and provide make for real driver tests')
        cls.installation = shower.Pythia8Installation(base)
        if tuple(map(int, cls.installation.version.split('.')[:2])) < (8, 318):
            raise unittest.SkipTest('requires Pythia 8.318 or newer')
        cls.directory = tempfile.TemporaryDirectory()
        cls.work = Path(cls.directory.name)
        cmd = ['make', '-j1', '-f', str(HERE / 'Makefile'),
               'PYTHIA8_CONFIG=' + cls.installation.config,
               'CXX=' + cls.installation.cxx_compiler(), 'EXTRA_CXXFLAGS=-O0']
        build = subprocess.run(cmd, cwd=cls.work, stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, text=True)
        if build.returncode:
            cls.directory.cleanup()
            raise AssertionError(build.stdout[-3000:])

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def driver(self, n, mode, events, *, live=False, joint=True, error=None,
               match_weak=False, **kwargs):
        path = self.work / 'events.lhe'
        path.write_text(HEADER + ''.join(events) + '</LesHouchesEvents>\n')
        command = ['./Pythia8.exe', 'test.cmnd']
        if live:
            p = settings(contract(path, n, mode), self.installation,
                         deltar_fxfx_match_weak=match_weak)
            cmnd = p.render()
            (self.work / 'locked.dat').write_text(p.render_locked())
            command.append('locked.dat')
        else:
            cmnd = commands(n, mode, len(events), joint=joint, **kwargs)
            if match_weak:
                cmnd += '\nMG7:matchWeakJets = on\n'
        (self.work / 'test.cmnd').write_text(cmnd)
        result = subprocess.run(command, cwd=self.work, timeout=30,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        log = self.work / 'shower.log'
        log.write_text(result.stdout)
        info = shower.check_shower_log(log)
        if error is not None:
            self.assertEqual(result.returncode, 3, result.stdout[-1500:])
            self.assertIn(error, '\n'.join(info['mismatches']))
            return
        self.assertEqual(result.returncode, 0, result.stdout[-1500:])
        if live:
            self.assertIs(info['contract'], True)
        self.assertEqual(int(info['read']), len(events))
        self.assertEqual(int(info['failed']), 0)
        accepted = int(info['showered'])
        if joint:
            self.assertEqual(int(info['lost']), 0)
            self.assertEqual(int(info['veto_process']), 0)
            self.assertEqual(int(info['veto_parton']), len(events) - accepted)
        return accepted, float(info['sigma'])

    def test_adjacent_multiplicities(self):
        # Opposite signs distinguish which sibling survives. For average
        # weights a vetoed event still contributes one to the denominator.
        for n, anchor in [(0, []), (1, [65])]:
            for mode, real, born, scalar in [(0, 'HH', 'S', True),
                                             (0, 'HH', 'S', False),
                                             (3, 'WF', '0', False)]:
                for m, classes, expected in [(n, real, .5), (n+1, 2 * born, -.5)]:
                    with self.subTest(born=m, classes=classes, scalar=scalar):
                        events = [record(m, k, anchor + [pt], w, scalar=scalar)
                                  for k, pt, w in zip(classes, (20, 40), (1, -1))]
                        self.assertEqual(self.driver(m, mode, events, joint=not scalar),
                                         (1, expected))

    def test_weak_and_mixed_labels(self):
        for n, kind, pts, accepted in [(0, 'H', [40], 0), (1, 'S', [20], 1),
                                        (1, 'W', [65, 20], 1), (1, 'F', [65, 40], 0),
                                        (2, '0', [65, 40], 1)]:
            with self.subTest(n=n, kind=kind):
                mode = 0 if kind in 'HS' else 3
                event = record(n, kind, pts, weak=True, scale=80.987999)
                self.assertEqual(self.driver(n, mode, [event])[0], accepted)

    def test_weak_ownership_across_adjacent_multiplicities(self):
        # Freeze the shower. The same weak quark must be vetoed in exactly
        # one of the zero-jet real and the one-jet Born contributions.
        # Events without fxfx_delta (joint = False) follow the same rule.
        for mode, real, born, joint in [(3, 'W', '0', True), (3, 'F', '0', True),
                                        (0, 'H', 'S', True), (0, 'H', 'S', False)]:
            for cut in (30., 45.):
                for varied in (False, True):
                    with self.subTest(real=real, cut=cut, varied=varied, joint=joint):
                        nums = [self.driver(n, mode,
                                [record(n, k, [37.95], weak=True, scale=51.18, scalar=not joint)],
                                cut=cut, match_weak=varied, joint=joint)[0]
                                for n, k in enumerate((real, born))]
                        self.assertEqual(nums, [1, 0] if varied and cut == 45. else [0, 1])
        self.driver(0, 3, [record(0, 'W', [37.95], weak=True)], live=True, match_weak=True)
        for n, kind, pts in [(1, '0', [65]), (1, 'W', [65, 20]), (2, '0', [65, 40])]:
            event = record(n, kind, pts, weak=True)
            self.assertEqual(self.driver(n, 3, [event], match_weak=True)[0], 1)

    def test_close_pair_highest_and_cut(self):
        for n, kind, accepted in [(1, 'H', 0), (2, 'S', 1)]:
            # Pair closer than R but resolved by kT.
            event = record(n, kind, [100, 90], angles=(0, .5))
            self.assertEqual(self.driver(n, 0, [event])[0], accepted)
        high = record(2, 'H', [70, 55, 40])
        self.assertEqual(self.driver(2, 0, [high])[0], 1)
        self.assertEqual(self.driver(2, 0, [high], njmax=3)[0], 0)
        event = record(0, 'H', [35])
        for cut, accepted in [(20, 0), (45, 1)]:
            self.assertEqual(self.driver(0, 0, [event], cut=cut)[0], accepted)

    def test_driver_rejects_ambiguous_records(self):
        event = record(0, 'W', [20])
        for bad, reason in [(event.replace("npNLO=' 0", "npNLO=' 1"), 'npNLO'),
                            (event.replace('DR3 1', 'DR3 0'), 'DR3'),
                            (event.replace('scalup_4_1', 'scalup_9_9'), 'scalup_4_1'),
                            (event.replace('pt_clust_4="8.', 'pt_clust_4="7.'), 'pt_clust_4'),
                            (event.replace('scalup_1_4="8.', 'scalup_1_4="7.'), 'scalup_1_4')]:
            with self.subTest(reason=reason):
                self.driver(0, 3, [bad], error=reason)

    def test_live_locked_transport(self):
        for n in (0, 1, 2):
            for mode, classes in [(0, 'SH'), (3, '0WF')]:
                with self.subTest(n=n, mode=mode):
                    events = [record(n, k, [65, 40, 35][:n + int(k in 'HWF')],
                                     scale=1. if k == '0' and n == 0 else 80.987999)
                              for k in classes]
                    self.driver(n, mode, events, live=True)

    def test_radiation_from_tops_follows_the_light_jet_rule(self):
        config = subprocess.run([self.installation.config, '--cxxflags', '--libs', '--xmldoc'],
                                stdout=subprocess.PIPE, text=True, check=True).stdout.split()
        source = HERE.parents[3] / 'tests/input_files/check_fxfx_top_veto.cc'
        build = subprocess.run([self.installation.cxx_compiler(), '-O0', '-I' + str(HERE), str(source),
                                *config[:-1], '-o', 'top_veto'], cwd=self.work,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(build.returncode, 0, build.stdout[-3000:])
        result = subprocess.run(['./top_veto', config[-1]], cwd=self.work, timeout=60,
                                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        self.assertEqual(result.returncode, 0, result.stdout[-1500:])
        self.assertIn('PASS', result.stdout)

    @unittest.skipUnless(os.environ.get('FXFX_OBSERVER_EXE'),
                         'set FXFX_OBSERVER_EXE to test the optional CSV observer')
    def test_observer(self):
        import csv
        exe = str(Path(os.environ['FXFX_OBSERVER_EXE']).resolve())
        for name, n, mode, events, live in [
                ('tail', 0, 3, [record(0, 'W', [25]), record(0, 'F', [40], -1),
                                record(0, 'F', [45], -1)], False),
                ('weak', 1, 0, [record(1, 'S', [65], weak=True)], False),
                ('three', 2, 0, [record(2, 'H', [70, 55, 40], -1)], False),
                ('singlet', 0, 3, [record(0, '0', [], scale=1.)], False),
                ('live', 1, 3, [record(1, '0', [65]), record(1, 'W', [65, 20]),
                                 record(1, 'F', [65, 40], -1)], True)]:
            with self.subTest(name=name):
                accepted, sigma = self.driver(n, mode, events, live=live)
                if not live:
                    # No radiation only in the isolated matching fixtures.
                    (self.work / 'locked.dat').write_text(
                        'PartonLevel:FSR = off\nPartonLevel:ISR = off\n'
                        'JetMatching:doFxFx = on\nJetMatching:doVeto = on\n')
                output = self.work / (name + '.csv')
                run = subprocess.run([exe, 'test.cmnd', 'locked.dat'], cwd=self.work, timeout=30,
                                     env=dict(os.environ, MG5_FXFX_CSV=str(output)),
                                     stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                self.assertEqual(run.returncode, 0, run.stdout[-1500:])
                with output.open() as read:
                    rows = list(csv.DictReader(read))
                self.assertEqual([int(r['index']) for r in rows], list(range(1, len(events)+1)))
                self.assertEqual(sum(r['outcome'] == 'accepted' for r in rows), accepted)
                self.assertEqual(sum(float(r['w_accepted']) for r in rows) / len(events), sigma)
                for row in rows:
                    self.assertNotIn(None, row)
                    self.assertNotIn(None, row.values())
                    self.assertIn(row['outcome'], ('accepted', 'parton_veto'))
                    self.assertEqual(int(row['n_above']), 0)
                    ok = row['outcome'] == 'accepted'
                    self.assertEqual(float(row['w_accepted']), float(row['w_lhe']) if ok else 0.)
                    self.assertEqual(math.isfinite(float(row['w_y'])), ok)
                first = rows[0]
                if name == 'tail':
                    self.assertEqual([r['outcome'] for r in rows],
                                     ['accepted', 'parton_veto', 'parton_veto'])
                    self.assertAlmostEqual(float(first['w_pt']), 25.)
                    self.assertAlmostEqual(float(first['sqrt_d01']), 25.)
                    self.assertAlmostEqual(float(first['j1_pt']), 25.)
                elif name == 'weak':
                    self.assertEqual(first['nweak'], '1')
                    self.assertTrue(math.isnan(float(first['match01'])))
                    self.assertAlmostEqual(float(first['sqrt_d01']), 65., delta=.01)
                elif name == 'three':
                    self.assertEqual(first['nj'], '3')
                    self.assertAlmostEqual(float(first['j3_pt']), 40.)
                    self.assertAlmostEqual(float(first['sqrt_d23']), 40.)
                elif name == 'singlet':
                    self.assertEqual(first['kind'], 'S0')
                    self.assertEqual(first['nj'], '0')
                    self.assertAlmostEqual(float(first['w_pt']), 0.)
                else:
                    self.assertGreater(sum(int(r['n_isr']) + int(r['n_fsr']) for r in rows), 0)


if __name__ == '__main__':
    unittest.main()

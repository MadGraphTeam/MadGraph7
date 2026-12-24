"""Tests of the MC@NLO matching contract and of the shower configuration."""

import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import madgraph.various.banner as banner_mod
import madgraph.various.mcatnlo_shower as mcatnlo_shower

pjoin = os.path.join


def lhe_event(isorh, particles, attributes='', dr3=None):
    """particles: list of (pdg, status, mother1, col1, col2); dr3: kind
    of an MC@NLO-rho event (0 no emission, 1 first emission, 2 hard remainder)."""
    lines = ['<event%s>' % attributes,
             ' %d 1 +1.0e+00 1.0e+02 7.8e-03 1.1e-01' % len(particles)]
    for pdg, status, mother, col1, col2 in particles:
        lines.append(' %d %d %d %d %d %d 0 0 0 0 0 0 9' %
                     (pdg, status, mother, mother if mother else 0, col1, col2))
    lines.append('#aMCatNLO %d 5 4 4 4 0.1E+03 0.1E+03 9 0 0 1.0 1.0 1.0 1.0 1.0' % isorh
                 + ('' if dr3 is None else ' DR3 %d   1.0E+01' % dr3))
    lines.append('</event>')
    return '\n'.join(lines) + '\n'


HEADER = ('<LesHouchesEvents version="3.0">\n<header>\n<MGRunCard>\n'
          "  10 = nevents\n  'PYTHIA8' = parton_shower\n</MGRunCard>\n</header>\n"
          '<init>\n 2212 2212 6500 6500 0 0 0 0 -4 1\n 1 0 1 1\n</init>\n')


class TestMatchingContract(unittest.TestCase):

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='mg5_contract_')
        self.addCleanup(self.directory.cleanup)
        self.root = self.directory.name

    def write(self, name, events):
        path = pjoin(self.root, name)
        with open(path, 'w') as stream:
            stream.write(HEADER + ''.join(events) + '</LesHouchesEvents>\n')
        return path

    def test_round_trip(self):
        contract = mcatnlo_shower.MatchingContract(
            parton_shower='PYTHIA8', mcatnlo_delta=True, ickkw=3, ptj='10d0',
            qed_matching='.true.', pythia8_mmaxgamma='2.5d0',
            nlo_resonance_decays='23, 6', born_coloured_partons=2,
            max_n_matched_jets=2)
        reread = mcatnlo_shower.MatchingContract.from_text(contract.to_text())
        self.assertEqual(reread, contract)
        self.assertEqual(reread['nlo_resonance_decays'], [6, 23])
        self.assertAlmostEqual(reread['pythia8_mmaxgamma'], 2.5)
        self.assertTrue(reread['qed_matching'])
        self.assertEqual(reread['max_n_matched_jets'], 2)

    def test_old_contract_has_unknown_maximum_jet_multiplicity(self):
        contract = mcatnlo_shower.MatchingContract.from_text(
            'parton_shower = PYTHIA8\nickkw = 3\n')
        self.assertEqual(contract['max_n_matched_jets'], -1)

    def test_legacy_contract_reads_maximum_jet_multiplicity(self):
        os.mkdir(pjoin(self.root, 'SubProcesses'))
        with open(pjoin(self.root, 'SubProcesses', 'proc_characteristics'), 'w') as stream:
            stream.write("splitting_types = ['QCD']\nmax_n_matched_jets = 2\n")
        path = self.write('legacy.lhe', [])
        contract = mcatnlo_shower.legacy_contract(
            banner_mod.Banner(path), self.root, path)
        self.assertTrue(contract['legacy'])
        self.assertEqual(contract['max_n_matched_jets'], 2)

    def test_generation_contract_reads_proc_characteristics(self):
        # The run interface passes its ProcCharacteristic, a ConfigFile.
        proc = banner_mod.ProcCharacteristic()
        proc['max_n_matched_jets'] = 2
        contract = mcatnlo_shower.contract_from_generation(
            self.root, {'parton_shower': 'PYTHIA8'}, proc,
            fks_params=pjoin(self.root, 'FKS_params.dat'))
        self.assertEqual(contract['max_n_matched_jets'], 2)

    def test_scan_born_multiplicity_and_resonances(self):
        # q q~ > t t~ (S) and q q~ > t t~ g (H); a Z decaying to b b~ in
        # one event (an NLO-corrected decay), and Z > e+ e- in another.
        events = [
            lhe_event(1, [(2, -1, 0, 501, 0), (-2, -1, 0, 0, 502),
                          (6, 1, 1, 501, 0), (-6, 1, 1, 0, 502)]),
            lhe_event(2, [(2, -1, 0, 501, 0), (-2, -1, 0, 0, 503),
                          (6, 1, 1, 501, 0), (-6, 1, 1, 0, 502),
                          (21, 1, 1, 502, 503)]),
            lhe_event(1, [(2, -1, 0, 501, 0), (-2, -1, 0, 0, 501),
                          (23, 2, 1, 0, 0), (5, 1, 3, 502, 0), (-5, 1, 3, 0, 502),
                          (6, 1, 1, 503, 0), (-6, 1, 1, 0, 503)]),
            lhe_event(1, [(2, -1, 0, 501, 0), (-2, -1, 0, 0, 501),
                          (23, 2, 1, 0, 0), (11, 1, 3, 0, 0), (-11, 1, 3, 0, 0),
                          (6, 1, 1, 503, 0), (-6, 1, 1, 0, 503)]),
        ]
        scan = mcatnlo_shower.scan_events(self.write('events.lhe', events))
        self.assertEqual(scan.nevents, 4)
        self.assertEqual(scan.nevents_S, 3)
        # Decay products of the Z are not part of the production system.
        self.assertEqual(scan.born_coloured, {2})
        self.assertEqual(scan.born_multiplicity(), 2)
        self.assertEqual(scan.real_coloured, {3})
        self.assertEqual(scan.coloured_decays, {23})
        self.assertEqual(scan.charged_decays, {23})
        self.assertFalse(scan.has_npnlo)

    def test_scan_mixed_multiplicity_and_limits(self):
        events = [lhe_event(1, [(21, -1, 0, 501, 502), (21, -1, 0, 502, 501),
                                (25, 1, 1, 0, 0)], " npNLO='0'"),
                  lhe_event(1, [(21, -1, 0, 501, 502), (21, -1, 0, 502, 503),
                                (25, 1, 1, 0, 0), (21, 1, 1, 501, 503)], " npNLO='1'")]
        path = self.write('events.lhe', events)
        scan = mcatnlo_shower.scan_events(path)
        self.assertEqual(scan.born_multiplicity(), -1)
        self.assertTrue(scan.has_npnlo)
        self.assertEqual(mcatnlo_shower.scan_events(path, max_per_file=1).nevents, 1)

    def test_scan_reads_every_file(self):
        # Many channel files; the resonance appears only in the last one,
        # after more events than were ever read in total in other files.
        plain = lhe_event(1, [(2, -1, 0, 501, 0), (-2, -1, 0, 0, 501),
                              (11, 1, 1, 0, 0), (-11, 1, 1, 0, 0)])
        resonant = lhe_event(1, [(2, -1, 0, 501, 0), (-2, -1, 0, 0, 501),
                                 (23, 2, 1, 0, 0), (5, 1, 3, 502, 0),
                                 (-5, 1, 3, 0, 502)])
        paths = [self.write('ch%d.lhe' % i, [plain] * 30) for i in range(40)]
        paths.append(self.write('last.lhe', [plain] * 1999 + [resonant]))
        scan = mcatnlo_shower.scan_events(paths)
        self.assertEqual(scan.nevents, 40 * 30 + 2000)
        self.assertEqual(scan.coloured_decays, {23})
        # Only the first 2000 events of a file are read.
        paths.append(self.write('late.lhe', [plain] * 2000 + [resonant]))
        self.assertEqual(mcatnlo_shower.scan_events(paths[-1:]).coloured_decays,
                         set())

    def test_contract_in_banner_survives_banner_rewrite(self):
        path = pjoin(self.root, 'banner.txt')
        with open(path, 'w') as stream:
            stream.write(HEADER.split('<init>')[0] + '</LesHouchesEvents>\n')
        contract = mcatnlo_shower.MatchingContract(parton_shower='PYTHIA8',
                                                   pythia8_mmaxgamma=3.)
        mcatnlo_shower.add_contract_to_banner_file(path, contract)
        # Replacing an existing block does not duplicate it.
        contract['pythia8_mmaxgamma'] = 4.
        mcatnlo_shower.add_contract_to_banner_file(path, contract)
        with open(path) as stream:
            self.assertEqual(stream.read().count('<MCatNLOMatching>'), 1)
        banner = banner_mod.Banner(path)
        self.assertEqual(mcatnlo_shower.MatchingContract.from_banner(banner),
                         contract)
        # A banner written again (e.g. by MadSpin) keeps the block.
        rewritten = pjoin(self.root, 'rewritten.txt')
        banner.write(rewritten)
        self.assertEqual(mcatnlo_shower.MatchingContract.from_banner(
            banner_mod.Banner(rewritten)), contract)
        self.assertIsNone(mcatnlo_shower.MatchingContract.from_banner(
            banner_mod.Banner(self.write('old.lhe', []))))

    def test_contract_from_generation(self):
        cards = pjoin(self.root, 'Cards')
        os.mkdir(cards)
        with open(pjoin(cards, 'FKS_params.dat'), 'w') as stream:
            stream.write('! comment\n#Pythia8MMaxGamma\n2.5d0\n'
                         '#FxFxPythia8FiniteTerms\n.false.\n')
        events = [lhe_event(1, [(2, -1, 0, 501, 0), (-2, -1, 0, 0, 501),
                                (23, 2, 1, 0, 0), (11, 1, 3, 0, 0),
                                (-11, 1, 3, 0, 0)])]
        run_card = {'parton_shower': 'pythia8', 'mcatnlo_delta': False,
                    'ickkw': 3, 'ptj': 20., 'shower_scale_factor': 1.,
                    'lpp1': 1, 'lpp2': 1}
        characteristics = banner_mod.ProcCharacteristic()
        characteristics['splitting_types'] = ['QCD', 'QED']
        characteristics['max_n_matched_jets'] = 2
        contract = mcatnlo_shower.contract_from_generation(
            self.root, run_card, characteristics,
            [self.write('events.lhe', events)])
        self.assertEqual(contract['parton_shower'], 'PYTHIA8')
        self.assertTrue(contract['qed_matching'])
        self.assertAlmostEqual(contract['pythia8_mmaxgamma'], 2.5)
        # Forced on for FxFx with Pythia8, as in the Fortran code.
        self.assertTrue(contract['fxfx_pythia8_finite_terms'])
        # With QED matching, Z > e+ e- is an NLO-corrected decay.
        self.assertEqual(contract['nlo_resonance_decays'], [23])
        self.assertEqual(contract['born_coloured_partons'], 0)
        self.assertTrue(contract['fks_params_md5'])
        self.assertEqual(contract['max_n_matched_jets'], 2)
        self.assertEqual(contract['deltar_mode'], 0)
        # These events have no npNLO
        self.assertEqual(contract['max_npnlo'], -1)
        self.assertNotIn('max_npnlo', contract.to_text())

    def test_largest_number_of_born_jets(self):
        """FxFx merging of several multiplicities, one of them with tops."""
        run_card = {'parton_shower': 'PYTHIA8', 'ickkw': 3, 'ptj': 10.}
        files = [self.write('events_%d.lhe' % i, [
                     lhe_event(1, event, " npLO=' -1 ' npNLO=' %d '" % jets)])
                 for i, (event, jets) in enumerate([(DY_BORN, 0), (TT_BORN, 2), (DY_BORN, 1)])]
        contract = mcatnlo_shower.contract_from_generation(self.root, run_card, {}, files)
        self.assertEqual(contract['max_npnlo'], 2)
        self.assertEqual(contract['born_coloured_partons'], -1)
        banner = {'mcatnlomatching': contract.to_text()}
        self.assertEqual(mcatnlo_shower.MatchingContract.from_banner(banner), contract)
        # MadSpin keeps the header. Decayed events are not compared with it.
        decayed = self.write('decayed.lhe', [lhe_event(1, TT_BORN[:2] + [
            (6, 2, 1, 501, 0), (-6, 2, 1, 0, 502), (24, 1, 3, 0, 0), (5, 1, 3, 501, 0),
            (-24, 1, 4, 0, 0), (-5, 1, 4, 0, 502)], " npLO=' -1 ' npNLO=' 0 '")])
        self.assertEqual(mcatnlo_shower.MatchingContract.from_banner(banner, decayed), contract)


# Events without (S) and with (H) a real emission: u u~ > e+ e- and u u~ > t t~.
DY_BORN = [(2, -1, 0, 501, 0), (-2, -1, 0, 0, 501), (11, 1, 1, 0, 0),
         (-11, 1, 1, 0, 0)]
DY_REAL = [(2, -1, 0, 501, 0), (-2, -1, 0, 0, 502), (11, 1, 1, 0, 0),
           (-11, 1, 1, 0, 0), (21, 1, 1, 501, 502)]
TT_BORN = [(2, -1, 0, 501, 0), (-2, -1, 0, 0, 502), (6, 1, 1, 501, 0),
         (-6, 1, 1, 0, 502)]
TT_REAL = [(2, -1, 0, 501, 0), (-2, -1, 0, 0, 503), (6, 1, 1, 501, 0),
           (-6, 1, 1, 0, 502), (21, 1, 1, 502, 503)]


class TestRhoContract(unittest.TestCase):
    """MC@NLO-rho events (deltar_mode = 3) in the contract."""

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory(prefix='mg5_contract_')
        self.addCleanup(self.directory.cleanup)
        self.root = self.directory.name

    def write(self, name, events, run_card=''):
        path = pjoin(self.root, name)
        header = HEADER.replace('</MGRunCard>', run_card + '</MGRunCard>')
        with open(path, 'w') as stream:
            stream.write(header + ''.join(events) + '</LesHouchesEvents>\n')
        return path

    def scan(self, *events):
        return mcatnlo_shower.scan_events(self.write('events.lhe', list(events)))

    def test_mode_is_written_only_for_rho(self):
        plain = mcatnlo_shower.MatchingContract(parton_shower='PYTHIA8')
        self.assertNotIn('deltar_mode', plain.to_text())
        self.assertEqual(mcatnlo_shower.MatchingContract.from_text(
            plain.to_text())['deltar_mode'], 0)
        contract = mcatnlo_shower.MatchingContract(
            parton_shower='PYTHIA8', mcatnlo_delta=True, deltar_mode=3)
        self.assertIn('deltar_mode = 3\n', contract.to_text())
        self.assertEqual(mcatnlo_shower.MatchingContract.from_text(
            contract.to_text()), contract)
        self.assertIn('deltar_mode = 3', contract.summary())

    def test_born_multiplicity_from_the_labels(self):
        # Files without S events are possible for a small deltar_qcut
        scan = self.scan(lhe_event(2, DY_REAL, dr3=1), lhe_event(2, DY_REAL, dr3=2))
        self.assertEqual(scan.born_multiplicity(), -1)
        self.assertEqual(scan.rho_born_multiplicity(), (0, []))
        scan = self.scan(lhe_event(2, TT_REAL, dr3=2))
        self.assertEqual(scan.rho_born_multiplicity(), (2, []))
        scan = self.scan(lhe_event(1, TT_BORN, dr3=0), lhe_event(2, TT_REAL, dr3=1))
        self.assertEqual(scan.rho_born_multiplicity(), (2, []))

    def test_inconsistent_labels(self):
        for events, problem in [
                ([lhe_event(2, DY_REAL, dr3=0)], 'kind 0 on an event tagged H'),
                ([lhe_event(1, DY_BORN, dr3=1)], 'kind 1 on an event tagged S'),
                ([lhe_event(2, DY_REAL)], 'kind missing'),
                ([lhe_event(1, DY_BORN, dr3=0), lhe_event(2, TT_REAL, dr3=1)],
                 'do not agree: [0, 2]'),
                ([lhe_event(2, DY_REAL, dr3=1), lhe_event(2, TT_REAL, dr3=2)],
                 'do not agree'),
                ([], 'no events')]:
            with self.subTest(problem=problem):
                born, problems = self.scan(*events).rho_born_multiplicity()
                self.assertEqual(born, -1)
                self.assertTrue(any(problem in p for p in problems), problems)

    def test_contract_from_generation(self):
        run_card = {'parton_shower': 'PYTHIA8', 'mcatnlo_delta': True,
                    'deltar_mode': 3}
        path = self.write('events.lhe', [lhe_event(2, TT_REAL, dr3=1)] * 3)
        fks = pjoin(self.root, 'FKS_params.dat')
        contract = mcatnlo_shower.contract_from_generation(
            self.root, run_card, None, [path], fks_params=fks)
        self.assertEqual(contract['deltar_mode'], 3)
        self.assertEqual(contract['born_coloured_partons'], 2)
        # The other modes determine the multiplicity from the S events
        for mode in (0, 1, 2):
            run_card['deltar_mode'] = mode
            contract = mcatnlo_shower.contract_from_generation(
                self.root, run_card, None, [path], fks_params=fks)
            self.assertEqual(contract['deltar_mode'], 0)
            self.assertEqual(contract['born_coloured_partons'], -1)
        # Inconsistent labels: unknown multiplicity, refused by the shower.
        run_card['deltar_mode'] = 3
        path = self.write('bad.lhe', [lhe_event(2, TT_REAL, dr3=0)])
        with self.assertLogs('madgraph.mcatnlo_shower', 'WARNING'):
            contract = mcatnlo_shower.contract_from_generation(
                self.root, run_card, None, [path], fks_params=fks)
        self.assertEqual(contract['born_coloured_partons'], -1)

    def test_settings_of_the_history_sum(self):
        def events(name, law=''):
            path = self.write(name, [lhe_event(2, TT_REAL, dr3=1)] * 3)
            with open(path) as stream:
                text = stream.read()
            with open(path, 'w') as stream:
                stream.write(text.replace('</header>', law + '</header>', 1))
            return path

        def card(text):
            path = pjoin(self.root, 'FKS_params.dat')
            with open(path, 'w') as stream:
                stream.write(text)
            return path
        run_card = {'parton_shower': 'PYTHIA8', 'mcatnlo_delta': True, 'deltar_mode': 3}
        plain, summed = events('plain.lhe'), events('summed.lhe', 'MCHardLaw: 1 1 0 2\n')
        off = card('#MCExplicitKLSum\n.false.\n')
        self.assertEqual(mcatnlo_shower.hard_law_settings(off, [plain]), (0, 0, 0))
        with self.assertRaises(mcatnlo_shower.HardLawError):
            mcatnlo_shower.hard_law_settings(off, [plain, summed])
        on = card('#MCExplicitKLSum\n.true.\n#hard_law_start\n2\n')
        contract = mcatnlo_shower.contract_from_generation(
            self.root, run_card, None, [summed], fks_params=on)
        self.assertEqual([contract[x] for x in ('hard_law', 'hard_law_survival', 'hard_law_start')], [1, 0, 2])
        self.assertEqual(mcatnlo_shower.MatchingContract.from_text(contract.to_text()), contract)
        # The events must be made with the settings of the card
        with self.assertRaises(mcatnlo_shower.HardLawError):
            mcatnlo_shower.hard_law_settings(on, [plain])
        with self.assertRaises(mcatnlo_shower.HardLawError):
            mcatnlo_shower.hard_law_settings(card('#hard_law_start\n1.5\n'))


class FakePythia8(object):
    """Stands for a Pythia8 installation knowing the given settings."""
    version = '8.318'
    path = '/fake/pythia8'

    def __init__(self, missing=(), lhapdf6=True):
        self.missing = set(m.lower() for m in missing)
        self.lhapdf6 = lhapdf6

    def has_setting(self, name):
        return name.lower() not in self.missing

    def has_lhapdf6(self):
        return self.lhapdf6


class TestPythia8Settings(unittest.TestCase):

    def setUp(self):
        from madgraph.various.shower_card import ShowerCard
        self.card = ShowerCard()
        self.run = {'nevents': 100, 'nevents_total': 200, 'event_norm': 'average',
                    'mc_masses': {1: 0.33, 2: 0.33, 3: 0.5, 4: 1.5, 5: 4.8,
                                  11: 0.000511, 13: 0.10566, 15: 1.777, 21: 0.},
                    'masses': {6: 173., 23: 91.188}, 'widths': {6: 1.49},
                    'pdf': ('lhapdf6', 'NNPDF31_nlo_as_0118', False), 'seed': 7}

    def settings(self, contract=None, installation=None, **card):
        for key, value in card.items():
            self.card.set_param(key, value)
        contract = contract or mcatnlo_shower.MatchingContract(
            parton_shower='PYTHIA8', born_coloured_partons=2)
        return mcatnlo_shower.pythia8_settings(
            contract, self.card, self.run, installation or FakePythia8())

    def locked(self, settings):
        return dict((s.key, s.value) for s in settings.locked())

    def test_default_tiers(self):
        s = self.settings()
        locked = self.locked(s)
        for key, value in [('TimeShower:pTmaxMatch', '1'),
                           ('PartonShowers:model', '1'),
                           ('PartonLevel:FSR', 'on'),
                           ('PartonLevel:ISR', 'on'),
                           ('SpaceShower:pTmaxMatch', '1'),
                           ('TimeShower:globalRecoil', 'on'),
                           ('TimeShower:globalRecoilMode', '2'),
                           ('TimeShower:nPartonsInBorn', '2'),
                           ('TimeShower:recoilDeadCone', 'on'),
                           ('SpaceShower:dipoleRecoil', 'off'),
                           ('SpaceShower:MEcorrections', 'off'),
                           ('TimeShower:MEextended', 'off'),
                           ('Beams:setProductionScalesFromLHEF', 'off'),
                           ('5:m0', '4.8'), ('6:m0', '173.0')]:
            self.assertEqual(locked[key], value, key)
        # Free defaults: couplings, PDF, decay MECs (arXiv:2308.06389).
        self.assertEqual(s.tier('TimeShower:alphaSvalue'), mcatnlo_shower.FREE)
        self.assertEqual(s.tier('PDF:pSet'), mcatnlo_shower.FREE)
        self.assertEqual(s.get('TimeShower:MEcorrections').value, 'on')
        self.assertEqual(s.tier('TimeShower:MEcorrections'), mcatnlo_shower.FREE)
        self.assertNotIn('21:m0', locked)
        text = s.render()
        # Locked settings come after everything a user may set (tunes).
        self.assertLess(text.index('PDF:pSet'), text.index('TimeShower:pTmaxMatch'))
        self.assertIn('Random:seed = 7', text)
        self.assertIn('Main:spareMode1 = 100', text)
        self.assertIn('TimeShower:globalRecoil = on', s.render_locked())

    def test_shower_model_and_radiation_need_unsafe_opt_in(self):
        for key, value in [('PartonShowers:model', 2),
                           ('PartonShowers:model', 3),
                           ('PartonLevel:FSR', 'off'),
                           ('PartonLevel:ISR', 'off')]:
            for options in ({key: value}, '%s = %s' % (key.swapcase(), value)):
                with self.subTest(options=options):
                    with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                                'allow_unsafe_shower_options'):
                        self.settings(pythia8_options=options,
                                      allow_unsafe_shower_options='F')
                    settings = self.settings(pythia8_options=options,
                                             allow_unsafe_shower_options='T')
                    self.assertNotIn(key, self.locked(settings))
                    self.assertTrue(any(note.startswith('UNSAFE: ' + key)
                                        for note in settings.notes))

    def test_older_pythia_without_shower_model_switch(self):
        settings = self.settings(installation=FakePythia8(
            missing=['PartonShowers:model']))
        self.assertIsNone(settings.get('PartonShowers:model'))
        self.assertNotIn('PartonShowers:model', settings.render_locked())

    def test_upc_preserves_disabled_isr(self):
        contract = mcatnlo_shower.MatchingContract(
            parton_shower='PYTHIA8', lpp1=2, lpp2=-2)
        settings = self.settings(contract)
        self.assertEqual(self.locked(settings)['PartonLevel:ISR'], 'off')
        self.assertEqual(self.locked(settings)['PartonLevel:FSR'], 'on')

    def test_mec_off_for_nlo_resonance_decays(self):
        contract = mcatnlo_shower.MatchingContract(parton_shower='PYTHIA8',
                                                   nlo_resonance_decays=[23])
        s = self.settings(contract)
        self.assertEqual(self.locked(s)['TimeShower:MEcorrections'], 'off')
        self.assertTrue(any('23' in note for note in s.notes))

    def test_fxfx_delta_qed_and_beams(self):
        contract = mcatnlo_shower.MatchingContract(
            parton_shower='PYTHIA8', mcatnlo_delta=True, qed_matching=True,
            pythia8_mmaxgamma=2.5, lpp1=0, lpp2=0)
        locked = self.locked(self.settings(contract))
        self.assertEqual(locked['Beams:setDipoleShowerStartingScalesFromLHEF'], 'on')
        self.assertEqual(locked['Beams:setProductionScalesFromLHEF'], 'on')
        self.assertEqual(locked['TimeShower:mMaxGamma'], '2.5')
        self.assertEqual(locked['TimeShower:QEDshowerByQ'], 'on')
        self.assertEqual(locked['PDF:lepton'], 'off')
        # Delta needs a Pythia8 version with per-dipole starting scales.
        old = FakePythia8(missing=['Beams:setDipoleShowerStartingScalesFromLHEF'])
        with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                    'setDipoleShowerStartingScalesFromLHEF'):
            self.settings(contract, old)
        fxfx = mcatnlo_shower.MatchingContract(parton_shower='PYTHIA8', ickkw=3,
                                               ptj=20., born_coloured_partons=1)
        with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError, 'Qcut'):
            self.settings(fxfx, qcut=15.)
        s = self.settings(fxfx, qcut=30.)
        locked = self.locked(s)
        self.assertEqual(locked['JetMatching:qCutME'], '20.0')
        self.assertEqual(locked['TimeShower:nPartonsInBorn'], '-1')
        self.assertEqual(s.get('JetMatching:qCut').value, '30.0')

    def test_fxfx_njmax_can_include_separately_generated_samples(self):
        for maximum in (0, 1, 2):
            contract = mcatnlo_shower.MatchingContract(
                parton_shower='PYTHIA8', ickkw=3, ptj=20.,
                max_n_matched_jets=maximum)
            for requested in (-1, maximum, maximum + 2):
                with self.subTest(maximum=maximum, njmax=requested):
                    settings = self.settings(contract, qcut=30., njmax=requested)
                    self.assertEqual(settings.get('JetMatching:nJetMax').value,
                                     str(maximum if requested == -1 else requested))
                    self.assertEqual(settings.tier('JetMatching:nJetMax'),
                                     mcatnlo_shower.FREE)
                    self.assertNotIn('JetMatching:nJetMax', settings.render_locked())

    def test_fxfx_njmax_cannot_be_below_generated_multiplicity(self):
        contract = mcatnlo_shower.MatchingContract(
            parton_shower='PYTHIA8', ickkw=3, ptj=20., max_n_matched_jets=2)
        for njmax in (-2, 0, 1):
            with self.subTest(njmax=njmax):
                with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                            'at least max_n_matched_jets = 2'):
                    self.settings(contract, qcut=30., njmax=njmax)

    def test_fxfx_njmax_counts_the_born_jets(self):
        """max_n_matched_jets includes the jet of the real emission."""
        known = dict(parton_shower='PYTHIA8', ickkw=3, ptj=10., npnlo_attribute=True,
                     fxfx_pythia8_finite_terms=True)
        for born in (0, 1, 2):
            contract = mcatnlo_shower.MatchingContract(
                born_coloured_partons=born, max_n_matched_jets=born + 1, **known)
            for njmax in (-1, born, born + 1, born + 2):
                settings = self.settings(contract, qcut=30., njmax=njmax)
                self.assertEqual(settings.get('JetMatching:nJetMax').value,
                                 str(born + 1 if njmax == -1 else njmax))
                self.assertEqual('number of Born jets' in ' '.join(settings.notes),
                                 njmax == born)
            # Several multiplicities in one directory, or other coloured
            # particles. max_npnlo is recorded at the event generation.
            for partons in (-1, born, born + 2):
                more = dict(contract, born_coloured_partons=partons)
                settings = self.settings(mcatnlo_shower.MatchingContract(
                    **dict(more, max_npnlo=born)), qcut=30., njmax=born)
                self.assertEqual(settings.get('JetMatching:nJetMax').value, str(born))
                self.assertIn('largest number of Born jets', ' '.join(settings.notes))
                with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                            'at least max_n_matched_jets'):
                    self.settings(mcatnlo_shower.MatchingContract(
                        **dict(more, max_npnlo=born + 1)), qcut=30., njmax=born)
            settings = self.settings(contract, qcut=30., njmax=born + 1,
                                     pythia8_options={'JetMatching:nJetMax': born})
            self.assertIn('JetMatching:nJetMax = %d' % born, settings.render())
            self.card.set_param('pythia8_options', {})
            for change, njmax in (({}, born - 1), ({'born_coloured_partons': -1}, born),
                                  ({'max_n_matched_jets': born + 2}, born + 1),
                                  ({'npnlo_attribute': False}, born), ({'legacy': True}, born)):
                if njmax == -1:
                    continue
                with self.subTest(born=born, njmax=njmax, change=change):
                    with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                                'at least max_n_matched_jets'):
                        self.settings(mcatnlo_shower.MatchingContract(**dict(contract, **change)),
                                      qcut=30., njmax=njmax)

    def test_fxfx_njmax_checks_effective_pythia8_option(self):
        contract = mcatnlo_shower.MatchingContract(
            parton_shower='PYTHIA8', ickkw=3, ptj=20., max_n_matched_jets=2)
        for options in ({'JetMatching:nJetMax': 1}, 'jetmatching:NJETMAX = 1'):
            with self.subTest(options=options):
                with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                            'at least max_n_matched_jets = 2'):
                    self.settings(contract, qcut=30., njmax=3,
                                  pythia8_options=options,
                                  allow_unsafe_shower_options='T')
        settings = self.settings(contract, qcut=30., njmax=1,
                                 pythia8_options={'JetMatching:nJetMax': 3})
        self.assertIn('JetMatching:nJetMax = 3', settings.render())
        self.assertEqual(settings.tier('JetMatching:nJetMax'), mcatnlo_shower.FREE)
        for value in ('invalid', '1.5', '1e1'):
            with self.subTest(value=value):
                with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                            'must be an integer'):
                    self.settings(contract, qcut=30.,
                                  pythia8_options={'JetMatching:nJetMax': value})

    def test_fxfx_old_contract_without_multiplicity_remains_usable(self):
        contract = mcatnlo_shower.MatchingContract.from_text(
            'parton_shower = PYTHIA8\nickkw = 3\nptj = 20\n')
        settings = self.settings(contract, qcut=30., njmax=3)
        self.assertEqual(settings.get('JetMatching:nJetMax').value, '3')

    def test_user_options_and_opt_in(self):
        s = self.settings(pythia8_options="{'Tune:pp': 14, 'TimeShower:alphaSvalue': 0.1365}")
        self.assertEqual([(u.key, u.value) for u in s.user],
                         [('Tune:pp', '14'), ('TimeShower:alphaSvalue', '0.1365')])
        # Same value as required: accepted silently.
        self.settings(pythia8_options="{'TimeShower:globalRecoil': 'on'}")
        with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                    'allow_unsafe_shower_options'):
            self.settings(pythia8_options="{'TimeShower:globalRecoil': 'off'}")
        with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                    'SpaceShower:MEcorrections'):
            self.settings(space_shower_me_corrections='T',
                          pythia8_options='{}')
        with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                    'cannot be changed'):
            self.settings(space_shower_me_corrections='F',
                          pythia8_options="{'Beams:LHEF': 'other.lhe'}")
        s = self.settings(pythia8_options="{'TimeShower:globalRecoil': 'off'}",
                          allow_unsafe_shower_options='T')
        self.assertNotIn('TimeShower:globalRecoil', self.locked(s))
        self.assertIn('TimeShower:globalRecoil = off', s.render().split(
            'overridden on request')[1])
        self.assertTrue(any(n.startswith('UNSAFE') for n in s.notes))

    def test_b_mass_and_pdf_checks(self):
        with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError, 'b_mass'):
            self.settings(b_mass=4.75)
        self.settings(b_mass=4.8)
        with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError, 'LHAPDF6'):
            self.settings(installation=FakePythia8(lhapdf6=False), b_mass=-1)
        self.run['pdf'] = ('internal', None, False)
        s = self.settings(installation=FakePythia8(lhapdf6=False))
        self.assertEqual(s.get('PDF:pSet').value, '13')
        # pdfcode = 1 (same PDF as the generation) falls back on the internal
        # PDF when Pythia8 has no LHAPDF6 interface.
        self.run['pdf'] = ('lhapdf6', 'NNPDF31_nlo_as_0118', False)
        self.run['pdf_fallback'] = True
        s = self.settings(installation=FakePythia8(lhapdf6=False))
        self.assertEqual(s.get('PDF:pSet').value, '13')
        self.assertIsNone(s.get('PDF:extrapolate'))
        self.assertTrue(any('internal PDF' in n for n in s.notes))

    def test_pdf_of_the_first_emission(self):
        """The shower uses the PDF of the first emission: the internal one of
        Pythia8 for deltar_evolution = 2 and 3, that of the hard process else."""
        def warnings(evolution, pdf, fallback=False, lhapdf6=True, **contract):
            self.run.update(pdf=pdf, pdf_fallback=fallback, deltar_evolution=evolution)
            notes = self.settings(self.rho_contract(2, **contract),
                                  FakePythia8(lhapdf6=lhapdf6)).notes
            return [n for n in notes if n.startswith('WARNING:') and 'internal PDF' in n]
        hard, internal = ('lhapdf6', 'NNPDF31_nlo_as_0118', False), ('internal', None, False)
        for evolution, pdf in ((3, internal), (2, internal), (1, hard), (0, hard)):
            self.assertEqual(warnings(evolution, pdf, deltar_mode=3), [])
        self.assertIn('Set pdfcode = 0', warnings(3, hard, deltar_mode=3)[0])
        self.assertIn('Set pdfcode = 1', warnings(1, internal, deltar_mode=3)[0])
        # pdfcode = 1 without LHAPDF in MG7 or in Pythia8
        self.assertEqual(warnings(3, internal, True, deltar_mode=3), [])
        self.assertEqual(warnings(3, hard, True, False, deltar_mode=3), [])
        for pdf, lhapdf6 in ((internal, True), (hard, False)):
            with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError, 'Install LHAPDF'):
                warnings(1, pdf, True, lhapdf6, deltar_mode=3)
        # MC@NLO-Delta without merging does not depend on it
        self.assertEqual(warnings(0, internal, True), [])

    def test_qed_shower_off_switches_off_all_photon_radiation(self):
        s = self.settings(qed_shower='F')
        for key in ('TimeShower:QEDshowerByQ', 'TimeShower:QEDshowerByL',
                    'TimeShower:QEDshowerByOther', 'TimeShower:QEDshowerByGamma',
                    'SpaceShower:QEDshowerByQ', 'SpaceShower:QEDshowerByL'):
            self.assertEqual(s.get(key).value, 'off', key)
            self.assertEqual(s.tier(key), mcatnlo_shower.FREE, key)
        s = self.settings(qed_shower='T')
        self.assertEqual(s.get('TimeShower:QEDshowerByOther').value, 'on')

    def test_qed_shower_card_switch_with_qed_matching(self):
        contract = mcatnlo_shower.MatchingContract(parton_shower='PYTHIA8',
                                                   qed_matching=True)
        s = self.settings(contract, qed_shower='F')
        self.assertEqual(self.locked(s)['TimeShower:QEDshowerByL'], 'on')
        self.assertTrue(any(n.startswith('WARNING: qed_shower = F is ignored')
                            for n in s.notes))

    def rho_contract(self, n_born, **values):
        values.setdefault('mcatnlo_delta', True)
        return mcatnlo_shower.MatchingContract(
            parton_shower='PYTHIA8', born_coloured_partons=n_born, **values)

    def test_recoil_of_rho_events(self):
        for n_born in (0, 1, 2):
            with self.subTest(n_born=n_born):
                delta = self.settings(self.rho_contract(n_born))
                mode3 = self.settings(self.rho_contract(n_born, deltar_mode=3))
                # Modes 1 and 2 use the settings of MC@NLO-Delta
                for mode in (1, 2):
                    self.assertEqual(self.settings(self.rho_contract(
                        n_born, deltar_mode=mode)).render(), delta.render())
                expected = self.locked(delta)
                self.assertEqual(expected['TimeShower:globalRecoil'], 'on')
                if n_born == 0:
                    # Only events with an emission have a coloured parton
                    expected['TimeShower:globalRecoil'] = 'off'
                # Pythia8 uses the local recoil for n_born + 1 coloured
                # partons, so that the other settings are the same
                self.assertEqual(self.locked(mode3), expected)
                self.assertEqual(self.locked(mode3)['TimeShower:nPartonsInBorn'],
                                 str(n_born))
                self.assertIn('deltar_mode = 3',
                              mode3.get('TimeShower:globalRecoil').reason
                              if n_born == 0 else
                              mode3.get('TimeShower:nPartonsInBorn').reason)
        with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                    'allow_unsafe_shower_options'):
            self.settings(self.rho_contract(0, deltar_mode=3),
                          pythia8_options="{'TimeShower:globalRecoil': 'on'}")

    def test_inconsistent_rho_contracts_are_refused(self):
        for values, message in [
                (dict(born_coloured_partons=-1), 'Born process is not known'),
                (dict(mcatnlo_delta=False), 'mcatnlo_delta is off'),
                (dict(ickkw=3, ptj=20.), 'FxFx merging'),
                (dict(npnlo_attribute=True), 'npNLO'),
                (dict(qed_matching=True), 'QED'),
                (dict(parton_shower='HERWIG7'), 'not PYTHIA8')]:
            with self.subTest(values=values):
                contract = self.rho_contract(0, deltar_mode=3)
                for key, value in values.items():
                    contract[key] = value
                with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                            message):
                    self.settings(contract, qcut=30.)
        with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                    'deltar_mode = 4'):
            self.settings(self.rho_contract(0, deltar_mode=4))

    def test_unknown_settings(self):
        with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError,
                                    'not a setting'):
            self.settings(installation=FakePythia8(missing=['Foo:bar']),
                          pythia8_options="{'Foo:bar': 1}")
        # A default unknown to an older version is dropped, with a note.
        s = self.settings(installation=FakePythia8(missing=['Check:epTolErr']),
                          pythia8_options='{}')
        self.assertIsNone(s.get('Check:epTolErr'))
        self.assertTrue(any('Check:epTolErr' in n for n in s.notes))


@unittest.skipUnless(sys.platform.startswith('linux') and shutil.which('g++')
                     and shutil.which('make'), 'requires Linux, g++ and make')
class TestPythia8Build(unittest.TestCase):

    def test_hepmc_library_can_load_without_environment_search_paths(self):
        with tempfile.TemporaryDirectory(prefix='mg7_hepmc_rpath_') as directory:
            root = Path(directory)
            library = root / 'external'
            library.mkdir()
            source = library / 'hepmc.cc'
            source.write_text('extern "C" int hepmc_probe() { return 42; }\n')
            subprocess.run(['g++', '-shared', '-fPIC', str(source),
                            '-Wl,-soname,libmg7_hepmc_probe.so', '-o',
                            str(library / 'libmg7_hepmc_probe.so')],
                           check=True, capture_output=True)
            installation = root / 'pythia'
            (installation / 'bin').mkdir(parents=True)
            config = installation / 'bin/pythia8-config'
            config.write_text('#!/bin/sh\nexit 0\n')
            config.chmod(0o755)
            xmldoc = installation / 'share/Pythia8/xmldoc'
            xmldoc.mkdir(parents=True)
            (xmldoc / 'Version.xml').write_text(
                '<parm name="Pythia:versionNumber" default="8.318">\n')
            mcatnlo = root / 'MCatNLO'
            (mcatnlo / 'pythia8').mkdir(parents=True)
            template = Path(__file__).resolve().parents[3] / 'Template/NLO/MCatNLO'
            shutil.copy(template / 'pythia8/Makefile', mcatnlo / 'pythia8')
            (mcatnlo / 'pythia8/mcatnlo_pythia8.cc').write_text(
                'extern "C" int hepmc_probe();\n'
                'int main() { return hepmc_probe() == 42 ? 0 : 1; }\n')
            pythia = mcatnlo_shower.Pythia8Installation(str(installation))
            for major, search_path in ((2, '-L%s' % library),
                                       (3, '-L %s' % library)):
                with self.subTest(hepmc=major):
                    executable = mcatnlo_shower.build_pythia8_driver(
                        str(mcatnlo), pythia,
                        hepmc=(major, search_path + ' -lmg7_hepmc_probe'),
                        log=str(root / 'build.log'))
                    environment = dict(os.environ)
                    environment.pop('LD_LIBRARY_PATH', None)
                    environment.pop('DYLD_LIBRARY_PATH', None)
                    result = subprocess.run([executable], env=environment,
                                            capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stderr)


class TestPythia8Installation(unittest.TestCase):

    def test_layout_version_and_settings(self):
        with tempfile.TemporaryDirectory() as root:
            xmldoc = pjoin(root, 'share', 'Pythia8', 'xmldoc')
            os.makedirs(xmldoc)
            os.makedirs(pjoin(root, 'bin'))
            config = pjoin(root, 'bin', 'pythia8-config')
            with open(config, 'w') as stream:
                stream.write('#!/bin/sh\ncase "$1" in --with-hepmc3) echo true;; '
                             '--hepmc3) echo "-I/x/include -L/x/lib -lHepMC3";; '
                             '*) echo "";; esac\n')
            os.chmod(config, 0o755)
            os.makedirs(pjoin(root, 'include', 'Pythia8Plugins'))
            open(pjoin(root, 'include', 'Pythia8Plugins', 'HepMC3.h'), 'w').close()
            with open(pjoin(xmldoc, 'Version.xml'), 'w') as stream:
                stream.write('<parm name="Pythia:versionNumber" default="8.316">')
            with open(pjoin(xmldoc, 'Timelike.xml'), 'w') as stream:
                stream.write('<flag name="TimeShower:globalRecoil" default="off">\n'
                             '<modepick name="TimeShower:globalRecoilMode" default="0">')
            p = mcatnlo_shower.Pythia8Installation(root)
            self.assertEqual(p.version, '8.316')
            self.assertEqual(p.version_tuple, (8, 316))
            self.assertTrue(p.has_setting('timeshower:GLOBALRECOIL'))
            self.assertTrue(p.has_setting('TimeShower:globalRecoilMode'))
            self.assertFalse(p.has_setting('TimeShower:recoilDeadCone'))
            self.assertTrue(p.has_setting('5:m0'))
            self.assertEqual(p.hepmc()[0], 3)
            # Pythia 8.1 layout is refused.
            os.makedirs(pjoin(root, 'old', 'xmldoc'))
            with self.assertRaisesRegex(mcatnlo_shower.ShowerInterfaceError, '8.1'):
                mcatnlo_shower.Pythia8Installation(pjoin(root, 'old'))

    def test_lhapdf_set_name(self):
        with tempfile.TemporaryDirectory() as root:
            config = pjoin(root, 'lhapdf-config')
            with open(config, 'w') as stream:
                stream.write('#!/bin/sh\necho %s\n' % root)
            os.chmod(config, 0o755)
            with open(pjoin(root, 'pdfsets.index'), 'w') as stream:
                stream.write('244800 NNPDF23_nlo_as_0119_qed 5\n'
                             '303400 NNPDF31_nlo_as_0118 1\n'
                             '303600 NNPDF31_nnlo_as_0118 1\n')
            os.makedirs(pjoin(root, 'NNPDF31_nlo_as_0118'))
            with open(pjoin(root, 'NNPDF31_nlo_as_0118',
                            'NNPDF31_nlo_as_0118.info'), 'w') as stream:
                stream.write('NumMembers: 101\n')
            name = mcatnlo_shower.lhapdf_set_name
            self.assertEqual(name(config, 244800), 'NNPDF23_nlo_as_0119_qed')
            self.assertEqual(name(config, 303400), 'NNPDF31_nlo_as_0118')
            self.assertEqual(name(config, 303401), 'NNPDF31_nlo_as_0118/1')
            self.assertIsNone(name(config, 303501))   # beyond its 101 members
            self.assertIsNone(name(config, 100))

    def test_shower_log_summary(self):
        with tempfile.TemporaryDirectory() as root:
            log = pjoin(root, 'log')
            with open(log, 'w') as stream:
                stream.write('MG5_MCATNLO_CONTRACT OK (31 settings verified)\n'
                             'MG5_MCATNLO_SUMMARY read=102 showered=100 failed=2 sigma=1.5\n')
            info = mcatnlo_shower.check_shower_log(log)
            self.assertTrue(info['contract'])
            self.assertEqual(info['showered'], '100')
            self.assertEqual(info['read'], '102')

    def test_shower_log_failure_keeps_mismatch_details(self):
        mismatch = ('MG5_MCATNLO_CONTRACT mismatch: PartonShowers:model is 2, '
                    'the MC@NLO subtraction requires 1')
        with tempfile.TemporaryDirectory() as root:
            log = pjoin(root, 'log')
            for suffix in ('', 'MG5_MCATNLO_CONTRACT FAILED (1 of 31 settings differ)\n',
                           'MG5_MCATNLO_CONTRACT OK (31 settings verified)\n'):
                with self.subTest(suffix=suffix):
                    with open(log, 'w') as stream:
                        stream.write(mismatch + '\n' + suffix)
                    info = mcatnlo_shower.check_shower_log(log)
                    self.assertIs(info['contract'], False)
                    self.assertEqual(info['mismatches'], [mismatch])


if __name__ == '__main__':
    unittest.main()

################################################################################
#
# Copyright (c) 2026 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this
# distribution.
#
################################################################################
"""The expansion of a bare onium label (Jpsi, Bc+, psi(2S)) into its Fock
states: every combination keeps the line (MadGraphCmd._extract_process,
MasterCmd.do_add). From onia_fks (TestFockExpansionKeepsTheLine of its
tests/unit_tests/fks/test_fks_onia.py, 457adbbe55), main's code carried by
every onia branch."""

import unittest

import madgraph.interface.master_interface as MGCmd
import madgraph.various.misc as misc


class TestFockExpansionKeepsTheLine(unittest.TestCase):
    """A bare onium label (Bc+) is expanded in extract_process into its Fock
    states, and every combination but the last is re-added through do_add.
    Its line keeps all the original line had besides the particles, and the
    options of the command; a decay chain, an interference line or 'check'
    take one combination only (refused otherwise). Before,
    only the last combination kept '/', '$', '$$', the required s-channels and
    '@N', the others turned squared orders into amplitude orders and
    [sqrvirt=] into [virt=] (e+ e- > Bc+ Bc- / z h [QCD]: 15 of the 16 Borns
    without '/ z h')."""

    @classmethod
    def setUpClass(cls):
        cls.cmd = MGCmd.MasterCmd()
        cls.cmd.no_notification()
        cls.cmd.exec_cmd('set automatic_html_opening False --no_save')
        cls.cmd.exec_cmd('import model sm_onia-c_mass')

    def processes(self, line):
        self.cmd.exec_cmd('generate %s' % line)
        procs = [a['process'] for a in self.cmd._curr_amps]
        # Bc+ has four Fock states in this model
        self.assertEqual(len(procs), 4, [p.nice_string() for p in procs])
        return procs

    def test_restrictions_of_every_combination(self):
        for p in self.processes('g g > Bc+ Bc-(1|1S01) / t z QED=0 @7'):
            self.assertEqual(sorted(p['forbidden_particles']), [6, 23])
            self.assertEqual(p['id'], 7)
            self.assertEqual(p['orders'], {'QED': 0})
        for p in self.processes('e+ e- > a > Bc+ Bc-(1|1S01) QED^2<=4'):
            self.assertEqual(p['required_s_channels'], [[22]])
            self.assertEqual(p['squared_orders'], {'QED': 4})
            self.assertEqual(p['sqorders_types'], {'QED': '<='})
        for p in self.processes('e+ e- > Bc+ Bc-(1|1S01) $ z $$ h QCD=2'):
            self.assertEqual(p['forbidden_onsh_s_channels'], [23])
            self.assertEqual(p['forbidden_s_channels'], [25])
            self.assertEqual(p['orders'], {'QCD': 2})
        # '@0' as well: the last combination gets 0, and the others must not
        # get do_add's counter (the number of generate and add process lines
        # of the history: one here)
        self.cmd.history.append('generate e+ e- > mu+ mu-')
        try:
            procs = self.processes('e+ e- > Bc+ Bc-(1|1S01) @0')
        finally:
            self.cmd.history.remove('generate e+ e- > mu+ mu-')
        self.assertEqual([p['id'] for p in procs], [0] * 4)

    def test_options_of_every_combination(self):
        """The options do_add removes before extract_process (--optimize,
        --diagram_filter, ...) come back on each re-added line: MasterCmd.do_add
        holds them in _fock_line_options for the command only."""
        seen = []
        cmd = self.cmd
        cmd._extract_process = lambda *a, **k: (seen.append(cmd._fock_line_options),
                                                type(cmd)._extract_process(cmd, *a, **k))[1]
        try:
            cmd.exec_cmd('generate e+ e- > Bc+(1|1S01) Bc-(1|1S01) --gauge=unitary '
                         '--no_warning=duplicate')
        finally:
            del cmd._extract_process
        # not --gauge=: add_process_in_gauge holds its model and gauge for the
        # whole line (re-given, each re-added line imported the model again)
        self.assertEqual(seen, [['--no_warning=duplicate']])
        self.assertIsNone(cmd._fock_line_options)
        added = []
        cmd.do_add = lambda line, *args, **opts: added.append(line)
        try:
            with misc.TMP_variable(cmd, '_fock_line_options', ['--optimize']):
                cmd.extract_process('e+ e- > Bc+ Bc-(1|1S01) / z')
        finally:
            del cmd.do_add
        self.assertEqual(len(added), 3, added)
        for line in added:
            self.assertTrue(line.endswith('/ z @0 --optimize'), line)

    def test_bookkeeping_of_the_line(self):
        """The combinations of a bare label make one line: one range of
        amplitudes for the automatic choice of the gauge (as many ranges as
        process lines), and a refused --gauge=FD line leaves nothing behind;
        [amplicol] (no bound states) refuses before adding any combination."""
        cmd = self.cmd
        cmd.exec_cmd('generate g g > Jpsi(1|3S11) g', precmd=True)
        cmd.exec_cmd('add process e+ e- > Bc+ Bc-(1|1S01) @2', precmd=True)
        self.assertEqual(len(cmd._curr_amps), 5)
        self.assertEqual(len(cmd._process_lines), 2)
        self.assertEqual([r[:2] for r in cmd._line_ranges], [(0, 1), (1, 5)])
        before = (len(cmd._curr_amps), len(cmd._curr_proc_defs), list(cmd._line_ranges))
        self.assertIn('FD gauge is not available',
                      self._refusal('add process g g > etac g --gauge=FD'))
        self.assertEqual((len(cmd._curr_amps), len(cmd._curr_proc_defs),
                          list(cmd._line_ranges)), before)
        # nor the P waves of its combinations (aloha.npwave decides the
        # HELAS routines written and refuses a session in two gauges)
        import aloha
        with misc.TMP_variable(aloha, 'npwave', [0]):
            self._refusal('add process g g > chic1 g --gauge=FD')
            self.assertEqual(aloha.npwave, [0])
        for line in ('add process g g > Jpsi g [amplicol]',
                     'add process g g > Jpsi(1|3S11) g [amplicol]',
                     # glued to '@', '/', '$'
                     'add process g g > g Jpsi(1|3S11)@3 [amplicol]',
                     'add process g g > g Jpsi@3 [amplicol]',
                     'add process g g > g Jpsi/z [amplicol]',
                     'add process g g > g Jpsi$z [amplicol]',
                     # a particle after '@N' is one; a pdg code with a
                     # leading zero (chic1(1|3P11))
                     'add process g g > g @3 Jpsi [amplicol]',
                     'add process g g > g 020443 [amplicol]'):
            self.assertIn('[amplicol] does not handle bound states', self._refusal(line))
            self.assertEqual(len(cmd._curr_amps), 5)
            self.assertEqual(len(cmd._curr_proc_defs), before[1])
        # a process number or an order is no particle (443: the pdg code of
        # Jpsi(1|3S11))
        self.assertFalse(cmd.line_has_bound_state('u u~ > t t~ @ 443 QCD=2'))
        self.assertFalse(cmd.line_has_bound_state('u u~ > t t~ QED^2<=4 @443'))
        self.assertTrue(cmd.line_has_bound_state('u u~ > 443 g'))
        self.assertTrue(cmd.line_has_bound_state('u u~ > g psi(2S)$$z'))
        self.assertTrue(cmd.line_has_bound_state('g g > g @3 chic1(1|3P11){0} QCD=3'))
        self.assertFalse(cmd.line_has_bound_state('u u~ > t t~ / Jpsi $ etac'))
        # read as _extract_process reads them (it builds bound states there)
        for line in ('g g > g QCD=3Jpsi(1|3S11)', 'g g > g QCD = 3Jpsi',
                     'g g > g Jps@3i', 'g g > g Jp@3 si'):
            self.assertTrue(cmd.line_has_bound_state(line), line)
        # the parsed process is checked again, and what extract_process added
        # (combinations of a bare label, P waves) is taken back
        import aloha
        counts = (len(cmd._curr_amps), len(cmd._curr_proc_defs))
        cmd.line_has_bound_state = lambda line: False
        try:
            with misc.TMP_variable(aloha, 'npwave', [0]):
                self.assertIn('[amplicol] does not handle bound states',
                              self._refusal('add process g g > g Jpsi [amplicol]'))
                self.assertEqual(aloha.npwave, [0])
        finally:
            del cmd.line_has_bound_state
        self.assertEqual((len(cmd._curr_amps), len(cmd._curr_proc_defs)), counts)

    def _refusal(self, line):
        import madgraph
        with self.assertRaises(madgraph.InvalidCmd) as error:
            self.cmd.exec_cmd(line)
        self.assertIsNone(self.cmd._fock_expansion_refused)
        return str(error.exception)

    def test_mask_onium_parentheses(self):
        """The parentheses of bound-state labels are masked for the decay-chain
        parser (Fock states, bare labels such as psi(2S), any case), those of
        the decay chain are not; masking twice changes nothing."""
        mask = self.cmd.mask_onium_parentheses
        for line, masked in (
                ('e+ e- > Jpsi(1|3S11) z, z > mu+ mu-', 'e+ e- > Jpsi\x011|3S11\x02 z, z > mu+ mu-'),
                ('e+ e- > z a, (z > PSI(2s) a)', 'e+ e- > z a, (z > PSI\x012s\x02 a)'),
                ('e+ e- > B*c-(1|3S11) Bc+(2S), (Bc+(2S) > a a)',
                 'e+ e- > B*c-\x011|3S11\x02 Bc+\x012S\x02, (Bc+\x012S\x02 > a a)'),
                ('p p > t t~, (t > b w+, w+ > l+ vl), (t~ > b~ w-)',
                 'p p > t t~, (t > b w+, w+ > l+ vl), (t~ > b~ w-)'),
                ('p p > t t~,(t>b w+{0}, w+ > l+ vl) / h $ z', 'p p > t t~,(t>b w+{0}, w+ > l+ vl) / h $ z'),
                # no space before '@' or '/'
                ('e+ e- > z a, z > a psi(2S)@1', 'e+ e- > z a, z > a psi\x012S\x02@1'),
                ('e+ e- > z a, z > a psi(2S)/h', 'e+ e- > z a, z > a psi\x012S\x02/h')):
            self.assertEqual(mask(line), masked)
            self.assertEqual(mask(masked), masked)

    def test_lines_that_take_one_combination(self):
        """A decay chain, an interference line or 'check' cannot be re-added
        piece by piece: more than one combination of Fock states is refused,
        with the explicit spelling to use; one combination is fine."""
        import madgraph
        for line, why in (('generate e+ e- > Jpsi z, z > mu+ mu-', 'a decay chain'),
                          ('generate e+ e- > z a, z > Jpsi a', 'a decay chain'),
                          # a bare label with parentheses of its own
                          ('generate e+ e- > z a, (z > psi(2S) a)', 'a decay chain'),
                          ('generate g g > etac g [treextree] g g > etac g',
                           'an interference line (treextree)'),
                          ('check e+ e- > Bc+ Bc-(1|1S01)', "'check'")):
            with self.assertRaises(madgraph.InvalidCmd) as error:
                self.cmd.exec_cmd(line)
            self.assertIn(why, str(error.exception))
            self.assertIn('give the Fock states explicitly', str(error.exception))
            if line.startswith('generate'):
                # refused before any combination is re-added
                self.assertEqual(len(self.cmd._curr_amps), 0, line)
        # one combination is fine in an interference line
        self.cmd.exec_cmd('generate g g > etac(1|1S01) g [treextree] g g > etac(1|1S01) g')
        self.assertEqual(len(self.cmd._curr_amps), 1)
        self.assertIn("e.g. 'z > psi(2|3S11) a' in place of 'z > psi(2S) a'",
                      self._refusal('generate e+ e- > z a, (z > psi(2S) a)'))
        # check gauge evaluates no bound state in a decay chain
        self.assertIn('bound states in a decay chain', self._refusal(
            'check gauge e+ e- > Jpsi(1|3S11) z, z > mu+ mu-'))
        self.assertIsNone(self.cmd._fock_expansion_refused)
        # the refused generate left no process behind; the parentheses of
        # an explicit Fock state are not those of a decay chain, also in a
        # nested one; check adds no process
        self.cmd.exec_cmd('generate e+ e- > Jpsi(1|3S11) z, z > mu+ mu-')
        self.cmd.exec_cmd('add process e+ e- > z a, (z > Jpsi(1|3S11) a)')
        self.assertEqual(len(self.cmd._curr_amps), 2)
        for amp, onium in zip(self.cmd._curr_amps, ('core', 'decay')):
            chains = amp.get('decay_chains')
            self.assertEqual(len(chains), 1)
            proc = (amp if onium == 'core' else chains[0]).get(
                'amplitudes')[0].get('process')
            names = set(l.get('onium').get('name') for l in proc.get('legs')
                        if l.get('onium'))
            self.assertEqual(names, set(['Jpsi(1|3S11)']), onium)
        with self.assertRaises(madgraph.InvalidCmd):
            self.cmd.exec_cmd('check e+ e- > Jpsi a')
        self.assertEqual(len(self.cmd._curr_amps), 2)

    def test_loop_mode_of_every_combination(self):
        """[sqrvirt=QCD] stays sqrvirt in the re-added lines (do_add recorded,
        not run)"""
        import re
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        cmd.exec_cmd('import model loop_sm_onia-c_mass')
        added = []
        cmd.do_add = lambda line, *args, **opts: added.append(line)
        try:
            cmd.extract_process('g g > Bc+ Bc-(1|1S01) / t t~ z QED=0 [sqrvirt=QCD]')
        except Exception:
            pass  # the last combination may be refused later: only the lines count
        self.assertEqual(len(added), 3, added)
        for line in added:
            flat = re.sub(r'\s+', '', line)
            self.assertIn('[sqrvirt=QCD]', flat)
            self.assertIn('/tt~z', flat)
            self.assertIn('QED=0', flat)
        # the real command: every combination is a loop-induced process with
        # the line's restrictions (onia_decay, where onia are LO only, refuses
        # it and leaves nothing behind)
        del cmd.do_add
        cmd.exec_cmd('generate g g > Bc+ Bc-(1|1S01) / t t~ z QED=0 [sqrvirt=QCD]')
        self.assertEqual(len(cmd._curr_amps), 4)
        names = set()
        for amp in cmd._curr_amps:
            proc = amp['process']
            self.assertEqual(set(proc['forbidden_particles']), set([6, 23]))
            self.assertEqual(proc['perturbation_couplings'], ['QCD'])
            self.assertFalse(proc['has_born'])
            self.assertEqual(proc['orders'], {'QED': 0})
            self.assertTrue(amp['loop_diagrams'])
            names.add(proc['legs'][2]['onium']['name'])
        self.assertEqual(len(names), 4, names)
        # an interference line takes one combination only
        import madgraph
        with self.assertRaises(madgraph.InvalidCmd) as error:
            cmd.extract_process('g g > etac g [LIxtree=QCD]')
        self.assertIn('an interference line (LIxtree)', str(error.exception))
        self.assertIsNone(cmd._fock_expansion_refused)

    def test_decay_chain_fock_states_stay_apart(self):
        """Two decays of one particle into different bound states are two
        matrix elements (IdentifyMETag.create_tag sees the bound states; the
        legs of a decay chain's base amplitude carry none): before, the etac
        decay was dropped (Process.__eq__), and with the new __eq__ alone it
        was folded into the J/psi one, computed with the J/psi projector."""
        import madgraph.core.helas_objects as helas_objects
        self.cmd.exec_cmd('generate u u~ > z a, z > Jpsi(1|3S11) a, z > etac(1|1S01) a')
        mes = helas_objects.HelasMultiProcess(self.cmd._curr_amps).get_matrix_elements()
        self.assertEqual(len(mes), 2)
        found = set()
        for me in mes:
            onia = set(wf.get('onium').get('name') for wf in me.get_all_wavefunctions()
                       if wf.get('onium'))
            self.assertEqual(len(onia), 1, onia)
            found |= onia
        self.assertEqual(found, set(['Jpsi(1|3S11)', 'etac(1|1S01)']))

    def test_decay_chains_pair_fock_states(self):
        """Which decay makes which bound state belongs to the process
        (Process.onium_signature pairs each decay with its bound states): the
        two lines are two matrix elements, each with its own bound states
        (before, one, with the bound states of the first line). And the orders
        of one combination of decays of identical particles are one process
        (combine_decay_chain_processes sorts the Fock states alike), not one
        process per order in one matrix element (twice or three times the
        rate)."""
        import madgraph.core.helas_objects as helas_objects
        def onia(me):
            return [(wf.get('number_external'), wf.get('onium').get('name'))
                    for wf in me.get_external_wavefunctions() if wf.get('onium')]
        lines = ['e+ e- > z h, z > Jpsi(1|3S11) a, h > etac(1|1S01) a',
                 'e+ e- > z h, z > etac(1|1S01) a, h > Jpsi(1|3S11) a']
        # the flavours are unmerged for bound states by the first segment that
        # has one (_extract_process): in a session's first decay-chain line
        # the core 'e+ e- > z h' still has the merged leptons (pre-existing)
        self.cmd.exec_cmd('generate ' + lines[0])
        # each line alone (HelasMultiProcess changes the decay-chain
        # amplitudes it is given: generate them again for each use)
        alone = []
        for line in lines:
            self.cmd.exec_cmd('generate ' + line)
            alone.append(helas_objects.HelasMultiProcess(
                self.cmd._curr_amps).get_matrix_elements()[0])
        procs = [me.get('processes')[0] for me in alone]
        self.assertEqual(procs[0].list_for_sort(), procs[1].list_for_sort())
        self.assertNotEqual(procs[0], procs[1])
        self.assertNotEqual(onia(alone[0]), onia(alone[1]))
        self.cmd.exec_cmd('generate ' + lines[0])
        self.cmd.exec_cmd('add process ' + lines[1])
        mes = helas_objects.HelasMultiProcess(self.cmd._curr_amps).get_matrix_elements()
        self.assertEqual(len(mes), 2)
        self.assertNotEqual(mes[0], mes[1])
        for me in mes:
            self.assertEqual(len(me.get('processes')), 1)
        self.assertEqual(sorted(onia(me) for me in mes), sorted(onia(me) for me in alone))
        # three z, two decays: each z takes either (JJJ, JJe, Jee, eee); the
        # orders of one combination (J e e, e J e, e e J) are one process
        self.cmd.exec_cmd('generate e+ e- > z z z, z > Jpsi(1|3S11) a, z > etac(1|1S01) a')
        mes = helas_objects.HelasMultiProcess(self.cmd._curr_amps).get_matrix_elements()
        self.assertEqual([len(me.get('processes')) for me in mes], [1, 1, 1, 1])
        self.assertEqual(sorted(sorted(set(name for _, name in onia(me))) for me in mes),
                         [['Jpsi(1|3S11)'], ['Jpsi(1|3S11)', 'etac(1|1S01)'],
                          ['Jpsi(1|3S11)', 'etac(1|1S01)'], ['etac(1|1S01)']])

    def test_grouped_decay_chains_of_fock_states(self):
        """madevent's subprocess groups of decay chains: two Fock states of
        one quark pair in the core process are two groups, each with its own
        bound state (assign_group_to_decay_process keys the legs by their
        bound state too; with the constituent ids alone, both groups matched
        and 'output madevent' stopped on an AssertionError)"""
        import madgraph.iolibs.group_subprocs as group_subprocs
        import madgraph.core.diagram_generation as diagram_generation
        self.cmd.exec_cmd('generate g g > Jpsi(1|3S11) z, z > mu+ mu-')
        self.cmd.exec_cmd('add process g g > Jpsi(1|3S18) z, z > mu+ mu-')
        dc_amps = diagram_generation.DecayChainAmplitudeList(self.cmd._curr_amps)
        groups = group_subprocs.DecayChainSubProcessGroup.group_amplitudes(
                       dc_amps, 'madevent').generate_helas_decay_chain_subproc_groups()
        onia = sorted(sorted(set(wf.get('onium').get('name')
                                 for wf in me.get_external_wavefunctions()
                                 if wf.get('onium')))
                      for g in groups for me in g.get('matrix_elements'))
        self.assertEqual(onia, [['Jpsi(1|3S11)'], ['Jpsi(1|3S18)']])

    def test_onium_in_a_decay_is_refused_at_output(self):
        """A bound state made in a decay of a decay chain is refused by
        'output' before anything is written (the outputs read bound states
        from the core process only: madevent stopped on a TypeError, and
        standalone_fortran on a FlavorTagError or with unchecked code); one in
        the core process, with decays of its elementary particles, is
        written. A decay chain cannot decay a bound state, nor a particle of
        the flavour of a constituent (the decay would act on the constituent
        too)"""
        import os
        import tempfile
        import madgraph
        tmp = tempfile.mkdtemp(prefix='onia_dc_')
        try:
            self.cmd.exec_cmd('generate e+ e- > z, z > Jpsi(1|3S11) a')
            out = os.path.join(tmp, 'refused')
            with self.assertRaises(madgraph.InvalidCmd) as error:
                self.cmd.exec_cmd('output standalone_fortran %s -f' % out)
            self.assertIn("a decay of a decay chain ('z > Jpsi(1|3S11) a')",
                          str(error.exception))
            self.assertFalse(os.path.exists(out))
            self.cmd.exec_cmd('generate e+ e- > Jpsi(1|3S11) z, z > mu+ mu-')
            out = os.path.join(tmp, 'written')
            self.cmd.exec_cmd('output standalone_fortran %s -f' % out)
            self.assertTrue(any(d.startswith('P') for d in
                                os.listdir(os.path.join(out, 'SubProcesses'))))
            # a refused ungrouped madevent output keeps the existing directory
            out = os.path.join(tmp, 'kept')
            os.makedirs(os.path.join(out, 'keep'))
            # (setting it clears the generated processes: before generate)
            self.cmd.exec_cmd('set group_subprocesses False')
            try:
                self.cmd.exec_cmd('generate z > Jpsi(1|3S11) a')
                with self.assertRaises(madgraph.InvalidCmd) as error:
                    self.cmd.exec_cmd('output madevent %s -f' % out)
            finally:
                self.cmd.exec_cmd('set group_subprocesses Auto')
            self.assertIn('need grouped subprocesses', str(error.exception))
            self.assertTrue(os.path.isdir(os.path.join(out, 'keep')))
        finally:
            import shutil
            shutil.rmtree(tmp, ignore_errors=True)

    def test_optimize_of_onium_decays(self):
        """--optimize (1 > N: skip final states heavier than the decaying
        particle) counts a decaying bound state as its two constituents, at
        m1 + m2. It took the mass of one constituent and subtracted the
        other's: every onium decay had no diagram"""
        self.cmd.exec_cmd('generate etac(1|1S01) > g g --optimize')
        self.assertEqual(len(self.cmd._curr_amps), 1)
        self.cmd.exec_cmd('generate Jpsi > g g g --optimize')
        self.assertEqual(len(self.cmd._curr_amps), 6)
        # a final state heavier than m1 + m2 is still skipped
        with self.assertRaises(Exception) as error:
            self.cmd.exec_cmd('generate etac(1|1S01) > b b~ --optimize')
        self.assertIn('No amplitudes generated', str(error.exception))

    def test_errors_of_bound_state_lines(self):
        """A '>' glued to the next particle after a required s-channel is the
        usual unknown-particle error (the re-added line crashed in
        parts.index('>')); a process definition in an error message names its
        bound states, not their constituents (ProcessDefinition.nice_string)"""
        import madgraph
        with self.assertRaises(madgraph.InvalidCmd) as error:
            self.cmd.exec_cmd('generate e+ e- > a >Bc+ Bc-')
        self.assertIn('No particle >bc+', str(error.exception))
        with self.assertRaises(Exception) as error:
            self.cmd.exec_cmd('generate e+ e- > Jpsi(1|3S11) QCD=0 QED=0')
        self.assertIn('e+ e- > Jpsi(1|3S11) QCD=0 QED=0', str(error.exception))

    def test_decays_refused_in_decay_chains(self):
        """In a decay chain, a bound state cannot decay (it said 'exactly one
        incoming particle'), and a particle of the flavour of a constituent of
        a bound state cannot either: the decay applied to the constituent too
        ('Odd number of quarkonia constituents' at output)"""
        import madgraph
        with self.assertRaises(madgraph.InvalidCmd) as error:
            self.cmd.exec_cmd('generate g g > Jpsi(1|3S11) g, Jpsi(1|3S11) > mu+ mu-')
        self.assertIn('A bound state (Jpsi(1|3S11)) cannot decay in a decay chain',
                      str(error.exception))
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        cmd.exec_cmd('import model sm_onia-lepton_masses')
        with self.assertRaises(madgraph.InvalidCmd) as error:
            cmd.exec_cmd('generate e+ e- > tata(1|1S0) ta+ ta-, ta+ > e+ ve vt~')
        self.assertIn('The decay of ta+ would also apply to the ta+ of a bound state',
                      str(error.exception))
        self.assertEqual(len(cmd._curr_amps), 0)

    def test_multiparticles_after_the_flavours_are_unmerged(self):
        """The first bound state reloads the model without flavour grouping:
        the multiparticles keep their flavours, not the merged particles the
        reloaded model has no more ('etac > all all', and then every line
        using 'all', stopped on an AttributeError)"""
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        cmd.exec_cmd('import model sm_onia-c_mass')
        if not cmd._curr_model.get('merged_particles'):
            self.skipTest('no flavour grouping in this setup')
        cmd.exec_cmd('define myq = u d~ g')
        # an or-multiparticle, a list of id lists (unmerged branch by branch;
        # abs() of a list stopped the reload half-way)
        cmd.exec_cmd('define v = z | a')
        # merged particles named by the user, alone and in an or-branch
        cmd.exec_cmd('define q1 = _quark _anti_quark')
        cmd.exec_cmd('define w2 = _quark | a')
        cmd.exec_cmd('generate etac(1|1S01) > all all')
        self.assertFalse(cmd._curr_model.get('merged_particles'))
        self.assertEqual(self.unknown_ids(cmd), {})
        self.assertEqual(sorted(cmd._multiparticles['myq']), [-1, 2, 21])
        self.assertEqual(cmd._multiparticles['v'], [[23], [22]])
        self.assertEqual(sorted(cmd._multiparticles['q1']), [-3, -2, -1, 1, 2, 3])
        self.assertEqual(cmd._multiparticles['w2'], [[1, 2, 3], [22]])
        cmd.exec_cmd('generate z > all all')
        self.assertTrue(len(cmd._curr_amps) > 0)

    @staticmethod
    def unknown_ids(cmd):
        """The ids of each multiparticle that the current model does not have"""
        known = set(cmd._curr_model.get('particle_dict').keys())
        unknown = {}
        for name, ids in cmd._multiparticles.items():
            flat = sum(ids, []) if ids and isinstance(ids[0], list) else ids
            if set(flat) - known:
                unknown[name] = sorted(set(flat) - known)
        return unknown

    def test_multiparticles_after_the_nlo_reload(self):
        """The NLO interfaces reload the model without flavour grouping too
        (CommonLoopInterface.validate_model): the multiparticles hold the
        flavours afterwards ('all' kept 81, 82, 83, and 'etac > all all' after
        an NLO line stopped on an unknown particle)"""
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        cmd.exec_cmd('import model sm_onia-c_mass')
        if not cmd._curr_model.get('merged_particles'):
            self.skipTest('no flavour grouping in this setup')
        cmd.exec_cmd('define v = z | a')
        # merged particles named by the user, alone and in an or-branch
        cmd.exec_cmd('define q1 = _quark _anti_quark')
        cmd.exec_cmd('define w2 = _quark | a')
        # an NLO line without bound states (on every onia branch)
        cmd.exec_cmd('generate e+ e- > u u~ [real=QCD]')
        self.assertFalse(cmd._curr_model.get('merged_particles'))
        self.assertEqual(self.unknown_ids(cmd), {})
        self.assertEqual(cmd._multiparticles['v'], [[23], [22]])
        self.assertEqual(sorted(cmd._multiparticles['q1']), [-3, -2, -1, 1, 2, 3])
        self.assertEqual(cmd._multiparticles['w2'], [[1, 2, 3], [22]])
        cmd.exec_cmd('generate etac(1|1S01) > all all')
        self.assertTrue(len(cmd._curr_amps) > 0)

    @staticmethod
    def new_cmd(model='sm_onia-c_mass', grouping=True):
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        if not grouping:
            cmd.exec_cmd('set apply_flavor_grouping False')
        cmd.exec_cmd('import model %s' % model)
        return cmd

    def test_fock_states_after_the_nlo_reloads(self):
        """The NLO interfaces reload the model without flavour grouping, and a
        [QCD] line then loads its loop version: the Fock states the session
        added ('add model sm_onia --fock_states_only') survive both, as the
        multiparticles do (they were all lost, and a bound-state line after an
        NLO line stopped on an unknown particle)"""
        for nlo_line, model in (('e+ e- > u u~ [real=QCD]', 'sm-c_mass'),
                                ('e+ e- > u u~ [QCD]', 'loop_sm-c_mass')):
            cmd = self.new_cmd('sm-c_mass')
            if not cmd._curr_model.get('merged_particles'):
                self.skipTest('no flavour grouping in this setup')
            self.assertEqual(cmd._fockstates, [])
            cmd.exec_cmd('add model sm_onia --fock_states_only')
            names = [f.get('name') for f in cmd._fockstates]
            self.assertIn('etac(1|1S01)', names)
            cmd.exec_cmd('generate %s' % nlo_line)
            self.assertEqual(cmd._curr_model.get('name'), model)
            self.assertFalse(cmd._curr_model.get('merged_particles'))
            self.assertEqual([f.get('name') for f in cmd._fockstates], names)
            self.assertIn('etac', cmd._boundstates)
            cmd.exec_cmd('generate g g > etac(1|1S01) g')
            self.assertEqual(len(cmd._curr_amps), 1)
            cmd.exec_cmd('generate g g > etac g')
            self.assertEqual(len(cmd._curr_amps), 4)

    def test_line_state_after_the_bound_state_reload(self):
        """The reload for bound states resets what do_add noted of the line
        before extracting it: it kept the generate line, but a polarised line
        lost the citation of polarised matrix elements (and the order of the
        four-gluon merging was that of no process). The line ends as in a
        session without flavour grouping (no reload)"""
        state = {}
        for grouping in (True, False):
            cmd = self.new_cmd(grouping=grouping)
            cmd.exec_cmd('generate e+ e- > etac(1|1S01) z{0}')
            self.assertFalse(cmd._curr_model.get('merged_particles'))
            state[grouping] = dict((attr, getattr(cmd, attr)) for attr in
                ('_generate_info', '_uses_polarization', '_quartic_order'))
        self.assertTrue(state[False]['_uses_polarization'])
        self.assertEqual(state[True], state[False])

    def test_compute_widths_after_a_bound_state(self):
        """compute_widths imports the decay model with the flavour grouping of
        the current model: after a bound state (which reloads it without) it
        grouped the flavours again, and 'output' of the generated process
        failed on the regrouped model (KeyError). The same holds whatever the
        option says when it changed after the import ('set
        apply_flavor_grouping' reloads nothing)"""
        import os
        import shutil
        import tempfile
        cases = (('sm_onia-c_mass', [], 'Jpsi(1|3S11) > mu+ mu-', False),
                 ('sm', ['set apply_flavor_grouping False'], 'e+ e- > u u~', True),
                 ('sm', ['set apply_flavor_grouping False', 'import model sm',
                         'set apply_flavor_grouping True'], 'e+ e- > u u~', False))
        for model, commands, line, grouped in cases:
            cmd = self.new_cmd(model)
            for command in commands:
                cmd.exec_cmd(command)
            cmd.exec_cmd('generate %s' % line)
            tmp = tempfile.mkdtemp(prefix='onia_cw_')
            try:
                cmd.exec_cmd('compute_widths z --body_decay=2 --output=%s'
                             % os.path.join(tmp, 'param_card.dat'))
                self.assertEqual(bool(cmd._curr_model.get('merged_particles')),
                                 grouped, (model, commands))
                out = os.path.join(tmp, 'out')
                cmd.exec_cmd('output standalone_fortran %s -f' % out)
                self.assertTrue(any(d.startswith('P') for d in
                                    os.listdir(os.path.join(out, 'SubProcesses'))))
            finally:
                shutil.rmtree(tmp, ignore_errors=True)

    def test_onium_nlo_line_after_added_fock_states(self):
        """onia_fks: an onium NLO line goes through the NLO reload of the model
        itself (validate_model, before the line is read). The Fock states added
        with 'add model sm_onia --fock_states_only' survive it; before onia_decay
        fb966b8a72 (keep_fock_states) the line stopped on 'No particle
        etac(1|1s01) in model'. On a tree model the onium virtual is the
        built-in one, so [QCD] loads no loop model here"""
        for nlo in ('real=QCD', 'QCD'):
            cmd = self.new_cmd('sm-c_mass')
            if not cmd._curr_model.get('merged_particles'):
                self.skipTest('no flavour grouping in this setup')
            cmd.exec_cmd('add model sm_onia --fock_states_only')
            cmd.exec_cmd('generate g g > etac(1|1S01) g [%s]' % nlo)
            self.assertFalse(cmd._curr_model.get('merged_particles'))
            # the tree model stays: the onium virtual is the built-in one
            self.assertEqual(cmd._curr_model.get('name'), 'sm-c_mass', nlo)
            # (dict.get: a tree Model has no such property; every restricted
            # model, loop_sm-c_mass too, is a RestrictModel)
            self.assertFalse(dict.get(cmd._curr_model, 'perturbation_couplings'), nlo)
            self.assertIn('etac(1|1S01)', [f.get('name') for f in cmd._fockstates])
            borns = cmd._fks_multi_proc['born_processes']
            self.assertEqual(len(borns), 1, nlo)
            # the FKS Born is written on the constituents: both carry the onium
            onia = [leg['onium']['name'] for leg in borns[0].born_amp['process']['legs']
                    if leg.get('onium')]
            self.assertEqual(onia, ['etac(1|1S01)'] * 2, nlo)

    def test_gauge_twin_takes_the_grouping_of_the_model(self):
        """The --gauge= twin is imported with the flavour grouping of the
        session model (model.flavor_grouping), not with the option: after the
        bound-state reload and 'set apply_flavor_grouping True' it was grouped
        next to an ungrouped model, and output failed (AttributeError)"""
        import os
        import shutil
        import tempfile
        cmd = self.new_cmd()
        cmd.exec_cmd('generate e+ e- > etac(1|1S01) z')
        self.assertFalse(cmd._curr_model.get('merged_particles'))
        cmd.exec_cmd('set apply_flavor_grouping True --no_save')
        cmd.exec_cmd('add process e+ e- > u u~ --gauge=FD')
        self.assertEqual(len(cmd._curr_amps), 2)
        twin = cmd._gauge_models['FD'][1]
        self.assertFalse(twin.get('merged_particles'))
        tmp = tempfile.mkdtemp(prefix='onia_twin_')
        try:
            out = os.path.join(tmp, 'out')
            cmd.exec_cmd('output standalone_fortran %s -f' % out)
            dirs = [d for d in os.listdir(os.path.join(out, 'SubProcesses'))
                    if d.startswith('P')]
            self.assertEqual(len(dirs), 2, dirs)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_optimize_over_the_bound_state_reload(self):
        """--optimize sets the model up (a ModelReader with parameter values)
        before the line is extracted: the bound-state reload redoes it, and
        the wrapping keeps import_ufo's record of the grouping (compute_widths
        then regrouped an unrestricted model, and output failed on -83)"""
        import os
        import shutil
        import tempfile
        cmd = self.new_cmd('sm_onia-full')
        cmd.exec_cmd('generate etac(1|1S01) > g g --optimize')
        self.assertEqual(len(cmd._curr_amps), 1)
        self.assertEqual(len(cmd._curr_amps[0]['diagrams']), 3)
        self.assertIn('parameter_dict', cmd._curr_model)
        self.assertIs(cmd._curr_model.flavor_grouping, False)
        tmp = tempfile.mkdtemp(prefix='onia_opt_')
        try:
            cmd = self.new_cmd('sm-full', grouping=False)
            cmd.exec_cmd('generate z > ve ve~ --optimize')
            self.assertIs(cmd._curr_model.flavor_grouping, False)
            cmd.exec_cmd('compute_widths z --body_decay=2 --output=%s'
                         % os.path.join(tmp, 'param_card.dat'))
            self.assertFalse(cmd._curr_model.get('merged_particles'))
            out = os.path.join(tmp, 'out')
            cmd.exec_cmd('output standalone_fortran %s -f' % out)
            self.assertTrue(any(d.startswith('P') for d in
                                os.listdir(os.path.join(out, 'SubProcesses'))))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_reload_keeps_the_crossing_choice(self):
        """--use_crossing=False of a bound-state line holds for the whole
        definition, as in a session without flavour grouping: the reload's
        clean_process had put crossing back on"""
        state = {}
        for grouping in (True, False):
            cmd = self.new_cmd(grouping=grouping)
            cmd.exec_cmd('generate g g > etac(1|1S01) g --use_crossing=False')
            cmd.exec_cmd('add process p p > e+ e-')
            state[grouping] = (cmd._use_crossing, cmd._use_crossing_off)
        self.assertEqual(state[False], (False, True))
        self.assertEqual(state[True], state[False])

    def test_reload_refuses_after_amplicol_lines(self):
        """An [amplicol] line is a definition, not an amplitude: the
        bound-state reload refuses after it, as after generated processes (it
        erased the line without a word)"""
        import madgraph
        cmd = self.new_cmd()
        cmd.exec_cmd('generate g g > t t~ [amplicol]')
        self.assertEqual(len(cmd._curr_amplicol_defs), 1)
        with self.assertRaises(madgraph.InvalidCmd) as error:
            cmd.exec_cmd('add process g g > etac(1|1S01) g', errorhandling=False)
        self.assertIn('flavour grouping', str(error.exception))
        self.assertEqual(len(cmd._curr_amplicol_defs), 1)
        self.assertTrue(cmd._curr_model.get('merged_particles'))

    def test_model_reloads_keep_added_fock_states(self):
        """'set gauge' and 'set complex_mass_scheme' reload the model: the Fock
        states added with 'add model sm_onia --fock_states_only' survive, as
        over the NLO reloads (keep_fock_states)"""
        for setting in ('set gauge Feynman', 'set complex_mass_scheme True'):
            cmd = self.new_cmd('sm-c_mass')
            cmd.exec_cmd('add model sm_onia --fock_states_only')
            cmd.exec_cmd('define vv = z | a')
            names = [f.get('name') for f in cmd._fockstates]
            cmd.exec_cmd(setting + ' --no_save')
            self.assertEqual([f.get('name') for f in cmd._fockstates], names, setting)
            self.assertEqual(cmd._multiparticles['vv'], [[23], [22]], setting)
            cmd.exec_cmd('generate g g > etac(1|1S01) g')
            self.assertEqual(len(cmd._curr_amps), 1, setting)

    def test_decay_chain_core_after_the_reload(self):
        """A bound state in a decay only: the model is reloaded before the
        core is extracted, so core and decays share the ungrouped model (the
        core was built with the merged quarks of the grouped one)"""
        for line in ('p p > z, z > Jpsi(1|3S11) a',
                     # the onium name next to the decay's own parenthesis
                     'p p > z, (z > a Jpsi(1|3S11))'):
            cores = {}
            for grouping in (True, False):
                cmd = self.new_cmd(grouping=grouping)
                cmd.exec_cmd('generate ' + line)
                self.assertFalse(cmd._curr_model.get('merged_particles'), line)
                chain = cmd._curr_amps[0]
                cores[grouping] = sorted(
                    amp['process'].base_string() for amp in chain['amplitudes'])
                for amp in chain['amplitudes']:
                    self.assertFalse(amp['process']['model'].get('merged_particles'),
                                     line)
            self.assertEqual(cores[True], cores[False], line)

    def test_gauge_line_with_a_bound_state(self):
        """A bound state on a '--gauge=X' line reloads the session model before
        its twin is made: the amplitude is built in the gauge of the line on
        the ungrouped model, and the session keeps the ungrouped model (the
        reload ran inside the twin's scope, in the session gauge, and the
        grouped model came back: output failed)"""
        import os
        import shutil
        import tempfile
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        cmd.exec_cmd('set gauge Feynman --no_save')
        cmd.exec_cmd('import model sm_onia-c_mass')
        cmd.exec_cmd('generate e+ e- > etac(1|1S01) z --gauge=unitary')
        self.assertFalse(cmd._curr_model.get('merged_particles'))
        model = cmd._curr_amps[0]['process']['model']
        self.assertFalse(model.get('merged_particles'))
        self.assertEqual(getattr(model, '_curr_gauge', None), 'unitary')
        cmd.exec_cmd('add process e+ e- > u u~')
        # a refused line reloads nothing (the model edited since its import)
        import madgraph
        other = MGCmd.MasterCmd()
        other.no_notification()
        other.exec_cmd('set automatic_html_opening False --no_save')
        other.exec_cmd('set gauge Feynman --no_save')
        other.exec_cmd('import model sm-c_mass')
        # (precmd: the history records the line, model_edited_since_import)
        other.exec_cmd('add model sm_onia --fock_states_only', precmd=True)
        self.assertTrue(other.model_edited_since_import())
        with self.assertRaises(madgraph.InvalidCmd):
            other.exec_cmd('generate e+ e- > etac(1|1S01) z --gauge=unitary',
                           errorhandling=False)
        self.assertTrue(other._curr_model.get('merged_particles'))
        self.assertTrue(other.options['apply_flavor_grouping'])
        # --gauge=FD with a bound state is refused before the reload
        other = MGCmd.MasterCmd()
        other.no_notification()
        other.exec_cmd('set automatic_html_opening False --no_save')
        other.exec_cmd('import model sm_onia-c_mass')
        with self.assertRaises(madgraph.InvalidCmd) as error:
            other.exec_cmd('generate g g > etac(1|1S01) g --gauge=FD',
                           errorhandling=False)
        self.assertIn('FD gauge is not available', str(error.exception))
        self.assertTrue(other._curr_model.get('merged_particles'))
        self.assertTrue(other.options['apply_flavor_grouping'])
        # '--gauge=' after the bracket: refused before the NLO/loop interface
        # loads loop_sm
        other = self.new_cmd('sm')
        for line in ('generate e+ e- > mu+ mu- [QCD] --gauge=unitary',
                     'generate u u~ > z [virt=QCD] --gauge=unitary'):
            with self.assertRaises(madgraph.InvalidCmd) as error:
                other.exec_cmd(line, errorhandling=False)
            self.assertIn('tree-level processes', str(error.exception))
            self.assertEqual(other._curr_model.get('name'), 'sm')
        # no model yet: the Standard Model is imported before the twin
        other = MGCmd.MasterCmd()
        other.no_notification()
        other.exec_cmd('set automatic_html_opening False --no_save')
        other.exec_cmd('set gauge Feynman --no_save')
        other.exec_cmd('generate e+ e- > mu+ mu- --gauge=unitary')
        self.assertEqual(len(other._curr_amps), 1)
        tmp = tempfile.mkdtemp(prefix='onia_gauge_')
        try:
            out = os.path.join(tmp, 'out')
            cmd.exec_cmd('output standalone_fortran %s -f' % out)
            dirs = [d for d in os.listdir(os.path.join(out, 'SubProcesses'))
                    if d.startswith('P')]
            self.assertEqual(len(dirs), 2, dirs)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_nlo_line_after_amplicol_lines(self):
        """An NLO line after an [amplicol] line is refused, as after LO
        amplitudes (its reload erased the [amplicol] definition without a
        word); a new generate line starts afresh"""
        import madgraph
        cmd = self.new_cmd()
        cmd.exec_cmd('generate g g > t t~ [amplicol]')
        with self.assertRaises(madgraph.InvalidCmd) as error:
            cmd.exec_cmd('add process g g > etac(1|1S01) g [real=QCD]',
                         errorhandling=False)
        self.assertIn('LO/NLO', str(error.exception))
        self.assertEqual(len(cmd._curr_amplicol_defs), 1)
        cmd.exec_cmd('generate g g > etac(1|1S01) g [real=QCD]')
        self.assertEqual(len(cmd._curr_amplicol_defs), 0)
        self.assertEqual(len(cmd._fks_multi_proc['born_processes']), 1)

    def test_optimize_with_a_param_card(self):
        """'--optimize=<param_card>' reads the card (it stopped on an
        AttributeError, detect_file_type), also over the bound-state reload;
        a missing card is named; the record of the line's --optimize goes with
        its definition"""
        import os
        import shutil
        import tempfile
        import madgraph
        tmp = tempfile.mkdtemp(prefix='onia_optcard_')
        try:
            card = os.path.join(tmp, 'param_card.dat')
            cmd = self.new_cmd('sm_onia-full', grouping=False)
            cmd.exec_cmd('compute_widths z --body_decay=2 --output=%s' % card)
            self.assertTrue(os.path.exists(card))
            cmd = self.new_cmd('sm_onia-full')
            cmd.exec_cmd('generate etac(1|1S01) > g g --optimize=%s' % card)
            self.assertEqual(len(cmd._curr_amps), 1)
            self.assertEqual(cmd._optimize_param_card, (card,))
            self.assertIn('parameter_dict', cmd._curr_model)
            cmd.exec_cmd('import model sm_onia-full')
            self.assertIsNone(cmd._optimize_param_card)
            for missing in (os.path.join(tmp, 'none.dat'), tmp):
                with self.assertRaises(madgraph.InvalidCmd) as error:
                    cmd.exec_cmd('generate z > ve ve~ --optimize=%s' % missing,
                                 errorhandling=False)
                self.assertIn(missing, str(error.exception))
            # the wrapping keeps the gauge of the model (TMP(7) in FD)
            cmd = MGCmd.MasterCmd()
            cmd.no_notification()
            cmd.exec_cmd('set automatic_html_opening False --no_save')
            cmd.exec_cmd('set gauge FD --no_save')
            cmd.exec_cmd('import model sm-full')
            cmd.exec_cmd('generate t > w+ b --optimize')
            self.assertEqual(getattr(cmd._curr_model, '_curr_gauge', None), 'FD')
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_model_reloads_after_the_grouping_changed(self):
        """'set gauge' and 'set complex_mass_scheme' reload the model with the
        option apply_flavor_grouping, which may have changed since the import:
        without grouping the merged particles of the multiparticles become
        their flavours ('all' held 81, and 'generate z > all all' failed);
        with it the rebuilt defaults stay. The user's definitions come back
        either way"""
        def flat(ids):
            return [i for b in ids for i in (b if isinstance(b, list) else [b])]
        for setting in ('set gauge Feynman', 'set complex_mass_scheme True'):
            cmd = self.new_cmd('sm')
            self.assertTrue(cmd._curr_model.get('merged_particles'))
            cmd.exec_cmd('define vv = z | a')
            cmd.exec_cmd('set apply_flavor_grouping False --no_save')
            cmd.exec_cmd(setting + ' --no_save')
            self.assertFalse(cmd._curr_model.get('merged_particles'), setting)
            known = cmd._curr_model.get('particle_dict')
            for name, ids in cmd._multiparticles.items():
                self.assertTrue(all(i in known for i in flat(ids)), (setting, name))
            self.assertEqual(cmd._multiparticles['vv'], [[23], [22]], setting)
            cmd.exec_cmd('generate z > all all')
            self.assertTrue(len(cmd._curr_amps) > 0, setting)
            # and back: grouped again ('all' rebuilt with the merged
            # particles; the user's p kept, not the default the reload made)
            cmd = self.new_cmd('sm', grouping=False)
            cmd.exec_cmd('define vv = z | a')
            cmd.exec_cmd('define p = g u u~')
            cmd.exec_cmd('set apply_flavor_grouping True --no_save')
            cmd.exec_cmd(setting + ' --no_save')
            merged = cmd._curr_model.get('merged_particles')
            self.assertTrue(merged, setting)
            self.assertTrue(any(abs(i) in merged for i in cmd._multiparticles['all']),
                            setting)
            self.assertEqual(cmd._multiparticles['vv'], [[23], [22]], setting)
            self.assertEqual(sorted(cmd._multiparticles['p']), [-2, 2, 21], setting)
            cmd.exec_cmd('generate z > all all')
            self.assertTrue(len(cmd._curr_amps) > 0, setting)

    def test_or_multiparticles_over_model_imports(self):
        """'define v = z | a' survives the imports of a session: the loop_sm
        one of a [QCD] / [virt=QCD] line (add_default_multiparticles indexed
        the particles with a whole branch, and dropped every such definition),
        and a re-import; a branch naming an unknown particle is still
        dropped"""
        for nlo in ('[QCD]', '[virt=QCD]'):
            cmd = self.new_cmd('sm')
            cmd.exec_cmd('define v = z | a')
            cmd.exec_cmd('define q1 = u d')
            cmd.exec_cmd('generate u u~ > t t~ %s' % nlo)
            self.assertEqual(cmd._curr_model.get('name'), 'loop_sm', nlo)
            self.assertEqual(cmd._multiparticles['v'], [[23], [22]], nlo)
            self.assertEqual(cmd._multiparticles['q1'], [2, 1], nlo)
        cmd = self.new_cmd('sm')
        cmd.exec_cmd('define v = z | a')
        cmd.exec_cmd('import model sm')
        self.assertEqual(cmd._multiparticles['v'], [[23], [22]])
        # a goldstone of the Feynman gauge, gone in the unitary one
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        cmd.exec_cmd('set gauge Feynman --no_save')
        cmd.exec_cmd('import model sm')
        cmd.exec_cmd('define v = z | a')
        cmd.exec_cmd('define vg = z | g0')
        cmd.exec_cmd('set gauge unitary --no_save')
        self.assertEqual(cmd._multiparticles['v'], [[23], [22]])
        self.assertNotIn('vg', cmd._multiparticles)
        # an or-definition of j (or p) is replaced by the default at the
        # import: the flavour scheme of p and j takes them for plain lists
        default = sorted(self.new_cmd('sm')._multiparticles['p'])
        for name in ('j', 'p'):
            cmd = self.new_cmd('sm')
            cmd.exec_cmd('define %s = g u u~ | d d~' % name)
            cmd.exec_cmd('import model sm')
            for container in ('p', 'j'):
                self.assertEqual(sorted(cmd._multiparticles[container]), default,
                                 (name, container))
            cmd.exec_cmd('generate p p > z')
            self.assertTrue(len(cmd._curr_amps) > 0, name)
        # an internal reload restores no definition whose name became a
        # particle (the Feynman-gauge goldstone g0)
        cmd = self.new_cmd('sm')
        cmd.exec_cmd('define g0 = z a')
        cmd.exec_cmd('set gauge Feynman --no_save')
        self.assertNotIn('g0', cmd._multiparticles)
        cmd.exec_cmd('generate e+ e- > g0 h')
        self.assertEqual(cmd._curr_amps[0]['process']['legs'][2]['id'], 250)

    def test_history_after_the_internal_reloads(self):
        """The history (the proc card of an output) replays to the session's
        multiparticles and processes after an internal reload of the model
        ('set gauge', 'set complex_mass_scheme', the bound-state reload, the
        NLO reload): the 'define p = ... # pass to N flavors' lines the reload
        wrote replayed over the restored p (u u~, c c~, d d~, s s~ > z for the
        session's u u~ > z)"""
        def run(lines):
            cmd = MGCmd.MasterCmd()
            cmd.no_notification()
            for line in ['set automatic_html_opening False --no_save'] + lines:
                cmd.exec_cmd(line, precmd=True, postcmd=True)
            return cmd

        def processes(cmd):
            if getattr(cmd, '_fks_multi_proc', None):
                return sorted(born.born_amp['process'].base_string() for born in
                              cmd._fks_multi_proc['born_processes'])
            return sorted(amp['process'].base_string() for amp in cmd._curr_amps)

        for lines in (
            ['set apply_flavor_grouping False --no_save', 'import model sm',
             'define p = g u d u~ d~', 'set gauge Feynman --no_save',
             'generate p p > z'],
            ['import model sm', 'define p = g u c d s b u~ c~ d~ s~ b~',
             'set complex_mass_scheme True --no_save', 'generate p p > z'],
            ['import model sm', 'define p = g u u~ | c c~',
             'set gauge Feynman --no_save'],
            ['import model sm_onia-c_mass', 'define p = g u c u~ c~',
             'generate p p > etac(1|1S01) z', 'add process p p > z'],
            ['import model sm', 'define p = g u c d s b u~ c~ d~ s~ b~',
             'generate p p > z [real=QCD]'],
            ):
            live = run(lines)
            replay = run([str(line) for line in live.history])
            for name in ('p', 'j'):
                self.assertEqual(replay._multiparticles[name],
                                 live._multiparticles[name], (lines, name))
            self.assertEqual(processes(replay), processes(live), lines)


    def test_refused_optimize_card_keeps_the_model(self):
        """A param_card that does not fit the model is refused, naming the
        card, and changes nothing in the session's model: one of other blocks
        ('--optimize=<card>' of sm on sm-full) left an empty ModelReader as the
        model (every later output stopped on an AssertionError), one refused
        half-way (an entry missing) left the values it had read (later
        outputs wrote MT = 200). An Auto width is refused as such"""
        import os
        import re
        import shutil
        import tempfile
        import madgraph

        def externals(cmd):
            return dict((p.name, p.value) for p in
                        cmd._curr_model['parameters'][('external',)])

        tmp = tempfile.mkdtemp(prefix='onia_badcard_')
        try:
            full = os.path.join(tmp, 'full.dat')
            self.new_cmd('sm-full').exec_cmd(
                'compute_widths t --body_decay=2 --output=%s' % full)
            text = open(full).read()
            cards = {}
            cards['half'] = re.sub(r'^(\s+6\s+)\S+(\s+#\s*MT\s*)$',
                                   r'\g<1>2.000000e+02\2', text, flags=re.M)
            self.assertNotEqual(cards['half'], text)
            cards['half'] = re.sub(r'^\s+6\s+\S+\s+#\s*ymt\s*\n', '',
                                   cards['half'], flags=re.M)
            cards['auto'] = re.sub(r'^(DECAY\s+6\s+)\S+', r'\g<1>Auto', text,
                                   flags=re.M)
            for name in ('half', 'auto'):
                self.assertNotEqual(cards[name], text, name)
                cards[name], content = os.path.join(tmp, name + '.dat'), cards[name]
                open(cards[name], 'w').write(content)
            for model_name in ('sm', 'sm-full'):
                for name, message in (('half', 'not a param_card of the model'),
                                      ('auto', 'Auto width')):
                    cmd = self.new_cmd(model_name)
                    model, before = cmd._curr_model, externals(cmd)
                    with self.assertRaises(madgraph.InvalidCmd) as error:
                        cmd.exec_cmd('generate t > w+ b --optimize=%s' % cards[name],
                                     errorhandling=False)
                    self.assertIn(cards[name], str(error.exception))
                    self.assertIn(message, str(error.exception))
                    self.assertIs(cmd._curr_model, model, (model_name, name))
                    self.assertEqual(externals(cmd), before, (model_name, name))
            card = os.path.join(tmp, 'param_card.dat')
            self.new_cmd('sm').exec_cmd('compute_widths t --body_decay=2 --output=%s'
                                        % card)
            cmd = self.new_cmd('sm-full')
            model = cmd._curr_model
            with self.assertRaises(madgraph.InvalidCmd) as error:
                cmd.exec_cmd('generate t > w+ b --optimize=%s' % card,
                             errorhandling=False)
            self.assertIn(card, str(error.exception))
            self.assertIs(cmd._curr_model, model)
            cmd.exec_cmd('generate t > w+ b')
            out = os.path.join(tmp, 'out')
            cmd.exec_cmd('output standalone_fortran %s -f' % out)
            self.assertTrue(os.path.exists(os.path.join(out, 'Cards',
                                                        'param_card.dat')))
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_all_follows_the_gauge_of_the_reload(self):
        """'all' is the particles of the model: 'set gauge Feynman' adds the
        goldstones to it, the multiparticles of the session being kept
        ('e+ e- > h all' lost 'e+ e- > h g0')"""
        for model in ('sm', 'sm_onia-c_mass'):
            cmd = self.new_cmd(model)
            cmd.exec_cmd('define vv = z | a')
            cmd.exec_cmd('set gauge Feynman --no_save')
            ids = set()
            for particle in cmd._curr_model.get('particles'):
                ids.update([particle.get_pdg_code(), particle.get_anti_pdg_code()])
            self.assertIn(250, ids)
            self.assertEqual(ids - set(cmd._multiparticles['all']), set(), model)
            self.assertEqual(cmd._multiparticles['vv'], [[23], [22]], model)
            cmd.exec_cmd('generate e+ e- > h all')
            self.assertIn('e+ e- > h g0',
                          [amp['process'].base_string() for amp in cmd._curr_amps])

    def test_gauge_switch_of_an_import(self):
        """'import model' of a model without the unitary gauge switches to the
        Feynman gauge by reloading it: the new model keeps its own Fock states
        (none) and flavour scheme, not those of the model loaded before (the
        3-flavour p of sm_onia-c_mass and its 210 Fock states came back)"""
        import os
        import shutil
        import tempfile
        tmp = tempfile.mkdtemp(prefix='onia_feynonly_')
        try:
            model = os.path.join(tmp, 'sm_feynman_only')
            shutil.copytree(os.path.join(MGCmd.MG5DIR, 'models', 'sm'), model,
                            ignore=shutil.ignore_patterns('*.pkl', '*.pyc',
                                                          '__pycache__'))
            init = os.path.join(model, '__init__.py')
            text = open(init).read()
            self.assertIn('gauge = [0, 1]', text)
            open(init, 'w').write(text.replace('gauge = [0, 1]', 'gauge = [1]'))
            reference = self.new_cmd('sm')
            reference.exec_cmd('set gauge Feynman --no_save')
            cmd = self.new_cmd('sm_onia-c_mass')
            self.assertTrue(cmd._fockstates)
            cmd.exec_cmd('define vv = z | a')
            cmd.exec_cmd('import model %s' % model)
            self.assertEqual(cmd.options['gauge'], 'Feynman')
            self.assertEqual(cmd._fockstates, [])
            for name in ('p', 'j'):
                self.assertEqual(sorted(cmd._multiparticles[name]),
                                 sorted(reference._multiparticles[name]), name)
            self.assertEqual(cmd._multiparticles['vv'], [[23], [22]])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_internal_reloads_report_the_restored_multiparticles(self):
        """An internal reload of the model reports the multiparticles as the
        session has them once restored: not the definitions of the reload
        ('Pass the definition of j and p to 4 flavour scheme', 'Replaced the
        definitions of multiparticles p by the default') that the restore
        undid; a definition the reloaded model cannot hold is reported
        removed"""
        for setting in ('set gauge Feynman', 'set complex_mass_scheme True'):
            cmd = self.new_cmd('sm')
            cmd.exec_cmd('define p = g u u~')
            cmd.exec_cmd('define vv = z | a')
            with self.assertLogs('cmdprint', 'INFO') as logs:
                cmd.exec_cmd(setting + ' --no_save')
            text = '\n'.join(logs.output)
            for message in ('flavour scheme', 'Defined multiparticle', 'Replaced',
                            'Kept definitions'):
                self.assertNotIn(message, text, setting)
            self.assertEqual(cmd._multiparticles['p'], [21, 2, -2], setting)
            self.assertEqual(cmd._multiparticles['vv'], [[23], [22]], setting)
        cmd = self.new_cmd('sm')
        cmd.exec_cmd('set gauge Feynman --no_save')
        cmd.exec_cmd('define vg = z | g0')
        with self.assertLogs('cmdprint', 'INFO') as logs:
            cmd.exec_cmd('set gauge unitary --no_save')
        self.assertIn('Removed obsolete multiparticles vg', '\n'.join(logs.output))
        self.assertNotIn('vg', cmd._multiparticles)
        # what the unmerging changes is reported: the bound-state reload, the
        # NLO reload, and 'set gauge' after 'set apply_flavor_grouping False'
        cmd = self.new_cmd()
        cmd.exec_cmd('define p = g u u~ | d d~')
        cmd.exec_cmd('define qq = _quark _anti_quark')
        with self.assertLogs('cmdprint', 'INFO') as logs:
            cmd.exec_cmd('generate g g > etac(1|1S01) g')
        text = '\n'.join(logs.output)
        for message in ('flavour scheme', 'Replaced'):
            self.assertNotIn(message, text)
        self.assertIn('Defined multiparticle qq = ', text)
        self.assertEqual(cmd._multiparticles['p'], [[21, 2, -2], [1, -1]])
        self.assertEqual(sorted(cmd._multiparticles['qq']), [-3, -2, -1, 1, 2, 3])
        for lines in (['generate u u~ > t t~ [virt=QCD]'],
                      ['set apply_flavor_grouping False --no_save',
                       'set gauge Feynman --no_save']):
            cmd = self.new_cmd('sm')
            cmd.exec_cmd('define qq = _quark _anti_quark')
            with self.assertLogs('cmdprint', 'INFO') as logs:
                for line in lines:
                    cmd.exec_cmd(line)
            self.assertIn('Defined multiparticle qq = ', '\n'.join(logs.output),
                          lines)
            self.assertNotIn(81, cmd._multiparticles['qq'], lines)

    def test_user_all_over_the_reloads(self):
        """A user's 'define all = z h' survives the internal reloads of the
        model as any other definition: the automatic choice of the gauge
        dropped it, and 'w+ w- > z all' also gave w+ w- > z a; the default 'all'
        follows the model (test_all_follows_the_gauge_of_the_reload)"""
        for lines, final in (
                (['generate w+ w- > z all'], 'auto'),
                (['set gauge Feynman --no_save'], 'gauge'),
                (['set complex_mass_scheme True --no_save'], 'cms'),
                (['set apply_flavor_grouping False --no_save', 'set gauge Feynman --no_save'],
                 'ungrouped'),
                (['generate u u~ > t t~ [real=QCD]'], 'real'),
                (['generate u u~ > t t~ [QCD]'], 'loop_sm')):
            cmd = self.new_cmd('sm')
            cmd.exec_cmd('define all = z h')
            for line in lines:
                cmd.exec_cmd(line, precmd=True, postcmd=True)
            self.assertEqual(sorted(cmd._multiparticles['all']), [23, 25], final)
            if final == 'auto':
                self.assertEqual(
                    sorted(tuple(sorted(leg['id'] for leg in amp['process']['legs']
                                        if leg['state'])) for amp in cmd._curr_amps),
                    [(23, 23), (23, 25)])
        # grouped again: the user's all, not the rebuilt one with the merged
        # particles
        cmd = self.new_cmd('sm', grouping=False)
        cmd.exec_cmd('define all = z h')
        cmd.exec_cmd('set apply_flavor_grouping True --no_save')
        cmd.exec_cmd('set gauge Feynman --no_save')
        self.assertTrue(cmd._curr_model.get('merged_particles'))
        self.assertEqual(sorted(cmd._multiparticles['all']), [23, 25])

    def test_gauge_line_with_all(self):
        """A '--gauge=X' line takes the default 'all' of the model of its
        gauge: after 'set gauge Feynman' it held the goldstones, and 'e+ e- > h
        all --gauge=unitary' stopped on an AttributeError; a definition naming
        a goldstone is unknown to such a line; the session keeps its own"""
        import madgraph
        for lines in (['import model sm', 'set gauge Feynman --no_save'],
                      ['set gauge Feynman --no_save', 'import model sm']):
            cmd = MGCmd.MasterCmd()
            cmd.no_notification()
            cmd.exec_cmd('set automatic_html_opening False --no_save')
            for line in lines:
                cmd.exec_cmd(line)
            default = list(cmd._multiparticles['all'])
            self.assertEqual(set(default), set(cmd.default_all_multiparticle()))
            self.assertIn(250, default)
            cmd.exec_cmd('define vg = z | g0')
            cmd.exec_cmd('generate e+ e- > h all --gauge=unitary')
            self.assertEqual([[leg['id'] for leg in amp['process']['legs'] if leg['state']]
                              for amp in cmd._curr_amps], [[25, 23]])
            self.assertEqual(cmd._multiparticles['all'], default)
            self.assertEqual(cmd._multiparticles['vg'], [[23], [250]])
            with self.assertRaises(madgraph.InvalidCmd) as error:
                cmd.exec_cmd('add process e+ e- > vg > e+ e- --gauge=unitary',
                             errorhandling=False)
            self.assertIn('vg', str(error.exception))

    def test_qed_loop_line_outside_the_feynman_gauge(self):
        """A QED loop or NLO line switches to the Feynman gauge without a model
        loaded, then imports loop_qcd_qed_sm (here only recorded: the model is
        not shipped): reading the user's 'all' in between stopped on an
        AttributeError for every such line"""
        class Imported(Exception):
            pass
        for line in ('p p > e+ e- [QED]', 'p p > t t~ [QCD QED]', 'e+ e- > mu+ mu- [virt=QED]'):
            cmd = self.new_cmd('sm')
            execute = cmd.exec_cmd

            def exec_cmd(command, *args, **opts):
                if 'loop_qcd_qed_sm' in command:
                    raise Imported(command)
                return execute(command, *args, **opts)
            cmd.exec_cmd = exec_cmd
            with self.assertRaises(Imported, msg=line):
                execute('generate ' + line, errorhandling=False)

    def test_user_boundstate_labels_over_the_reloads(self):
        """The bound-state labels a user defines survive the internal reloads
        of the model with the Fock states: after 'define Jpsi = Jpsi(1|3S11)',
        'g g > Jpsi g [LOonly=QCD]' took the six Fock states of the default
        label, and a label of another name was 'No particle' after the switch
        to loop_sm_onia; 'import model' forgets them"""
        for line in ('set gauge Feynman --no_save', 'set complex_mass_scheme True --no_save',
                     'generate e+ e- > w+ w-', 'generate u u~ > t t~ [real=QCD]'):
            cmd = self.new_cmd()
            cmd.exec_cmd('define Jpsi = Jpsi(1|3S11)')
            cmd.exec_cmd('define psis = Jpsi(1|3S11) psi(2|3S11)')
            cmd.exec_cmd(line, precmd=True, postcmd=True)
            self.assertEqual(cmd._boundstates['Jpsi'], ['Jpsi(1|3S11)'], line)
            self.assertEqual(cmd._boundstates['psis'], ['Jpsi(1|3S11)', 'psi(2|3S11)'], line)
            self.assertEqual(sorted(cmd._user_boundstates), ['Jpsi', 'psis'], line)
            cmd.exec_cmd('generate g g > Jpsi g')
            self.assertEqual(len(cmd._curr_amps), 1, line)
        cmd = self.new_cmd()
        cmd.exec_cmd('define Jpsi = Jpsi(1|3S11)')
        cmd.exec_cmd('generate g g > Jpsi g [LOonly=QCD]')
        self.assertEqual(len(cmd._fks_multi_proc['born_processes']), 1)
        # the switch to the loop model
        cmd = self.new_cmd('sm-c_mass')
        cmd.exec_cmd('add model sm_onia --fock_states_only')
        cmd.exec_cmd('define etas = etac(1|1S01) etac(2|1S01)')
        cmd.exec_cmd('generate g g > etas [virt=QCD]')
        self.assertEqual(cmd._curr_model.get('name'), 'loop_sm-c_mass')
        self.assertEqual(len(cmd._curr_amps), 2)
        self.assertEqual(cmd._boundstates['etas'], ['etac(1|1S01)', 'etac(2|1S01)'])
        # a label redefined as a multiparticle is one no more, also over a
        # reload and with capitals (the define line is read in lower case)
        cmd = self.new_cmd()
        cmd.exec_cmd('define Psi = Jpsi(1|3S11)')
        cmd.exec_cmd('define Psi = z h')
        self.assertEqual(cmd._user_boundstates, {})
        self.assertNotIn('Psi', cmd._boundstates)
        cmd.exec_cmd('set gauge Feynman --no_save')
        self.assertNotIn('Psi', cmd._boundstates)
        self.assertEqual(sorted(cmd._multiparticles['psi']), [23, 25])
        # a user's import starts afresh
        cmd = self.new_cmd()
        cmd.exec_cmd('define Jpsi = Jpsi(1|3S11)')
        cmd.exec_cmd('import model sm_onia-c_mass')
        self.assertTrue(len(cmd._boundstates['Jpsi']) > 1)
        self.assertEqual(cmd._user_boundstates, {})
        cmd.exec_cmd('set gauge Feynman --no_save')
        self.assertTrue(len(cmd._boundstates['Jpsi']) > 1)


class TestFockStateInBrackets(unittest.TestCase):
    """Brackets hold perturbation orders ([QCD]): 'chib0[3P0(1)]' was read
    as NLO orders and refused with 'The model ... cannot handle loop
    processes'; it now says how a Fock state is written."""

    def test_fock_state_in_brackets(self):
        import madgraph
        process_type = MGCmd.MasterCmd.extract_process_type
        for line in ['jpsi jpsi > chib0[3P0(1)]', 'g g > Jpsi[3S1(8)] g',
                     'g g > Jpsi [ 1S08 ] g', 'g g > etac[real=1S0(1)]']:
            with self.assertRaises(madgraph.InvalidCmd) as error:
                process_type(line)
            self.assertIn('(n|2S+1 L J colour)', str(error.exception), line)
        self.assertEqual(process_type('p p > Jpsi(1|3S11) j [QCD]'), ('NLO', 'all', ['QCD']))
        self.assertEqual(process_type('g g > etac(1|1S01) [virt=QCD]'), ('NLO', 'virt', ['QCD']))
        self.assertEqual(process_type('g g > etac(1|1S01) [LOonly]'), ('NLO', 'LOonly', ['QCD']))
        self.assertEqual(process_type('g g > etac(1|1S01)'), ('tree', None, []))


class TestBoundStateDefine(unittest.TestCase):
    """'define' with bound states: a label of Fock states, as the hadron
    labels Jpsi and chic1 are, which the process lines expand ('define psis
    = Jpsi(1|3S11) psi(2|3S11)'); it was refused as 'No particle jpsi(1 in
    model'. A multiparticle holds particles, a label Fock states: mixing them
    is an error that says so."""

    @classmethod
    def setUpClass(cls):
        cls.cmd = MGCmd.MasterCmd()
        cls.cmd.no_notification()
        cls.cmd.exec_cmd('set automatic_html_opening False --no_save')
        cls.cmd.exec_cmd('import model sm_onia-c_mass')

    def test_label_of_fock_states(self):
        import madgraph
        cmd = self.cmd
        cmd.exec_cmd('define psis = Jpsi(1|3S11) psi(2|3S11)')
        self.assertEqual(cmd._boundstates['psis'], ['Jpsi(1|3S11)', 'psi(2|3S11)'])
        self.assertNotIn('psis', cmd._multiparticles)
        cmd.exec_cmd('generate p p > psis QCD=0 / z h')
        onia = sorted(set(leg['onium']['name'] for amp in cmd._curr_amps
                          for leg in amp['process']['legs'] if leg.get('onium')))
        self.assertEqual(onia, ['Jpsi(1|3S11)', 'psi(2|3S11)'])
        # hadron labels, ignoring case, and '/' to remove Fock states
        cmd.exec_cmd('define cc = JPSI chic1 / Jpsi(1|3PJ8)')
        self.assertEqual(cmd._boundstates['cc'],
                         [s for s in cmd._boundstates['Jpsi'] if '3P' not in s] +
                         cmd._boundstates['chic1'])
        with self.assertRaises(madgraph.InvalidCmd) as error:
            cmd.exec_cmd('define bad = Jpsi mu+')
        self.assertIn('mu+ is no bound state', str(error.exception))
        self.assertNotIn('bad', cmd._boundstates)
        # the same label as a multiparticle is no longer a bound-state label
        cmd.exec_cmd('define psis = mu+ mu-')
        self.assertNotIn('psis', cmd._boundstates)
        self.assertIn('psis', cmd._multiparticles)
        # ordinary multiparticles are unchanged
        cmd.exec_cmd('define ll = e+ mu+')
        self.assertEqual(sorted(cmd._multiparticles['ll']), [-13, -11])

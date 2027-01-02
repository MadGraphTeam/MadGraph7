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
"""Unit tests of the one-loop amplitudes of processes with bound states
(quarkonia) in MadLoop: the loop_sm_onia model and its generator."""

import ast
import filecmp
import os
import re
import shutil
import sys
import tempfile

root_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0]
mg_root = os.path.join(root_path, os.path.pardir, os.path.pardir)
sys.path.append(mg_root)
sys.path.append(os.path.join(mg_root, 'tools'))

import unittest as _pyunittest

import tests.unit_tests as unittest

import make_onia_model
import madgraph.models.import_boundstates as import_boundstates

_model_dir = os.path.join(os.path.abspath(mg_root), 'models')


# onia_fks: loop_sm_onia also has the 18 toponium Fock states asked for by the toponium session (REQ-001,
# 2026-11-30: etat, psit, ht, chit0/1/2, n = 1, constituents t t~), which sm_onia (and so the onia_loop branch)
# does not have
N_TOPONIUM = 18
N_FOCK = 192 + N_TOPONIUM


class TestLoopSmOniaModel(unittest.TestCase):
    """models/loop_sm_onia is models/loop_sm plus the Fock states of sm_onia,
    as written by tools/make_onia_model.py."""

    loop_sm = os.path.join(_model_dir, 'loop_sm')
    loop_sm_onia = os.path.join(_model_dir, 'loop_sm_onia')

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='onia_model_')

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def tracked_files(self, path):
        return sorted(f for f in os.listdir(path)
                      if not f.endswith(('.pkl', '.log', '.pyc')) and f != '__pycache__')

    def test_generator_reproduces_the_shipped_model(self):
        """Regenerating loop_sm_onia from loop_sm gives the shipped files."""
        out = os.path.join(self.tmpdir, 'loop_sm_onia')
        kept, dropped = make_onia_model.make_onia_model(
            self.loop_sm, out, os.path.join(self.loop_sm_onia, 'boundstates.py'))
        self.assertEqual((kept, dropped), (N_FOCK, 0))
        self.assertEqual(self.tracked_files(out), self.tracked_files(self.loop_sm_onia))
        for name in self.tracked_files(out):
            new = open(os.path.join(out, name)).read().splitlines()
            old = open(os.path.join(self.loop_sm_onia, name)).read().splitlines()
            if name == 'boundstates.py':
                # the two provenance lines name the source of the Fock states
                new, old = new[2:], old[2:]
            self.assertEqual(new, old, name)

    def test_only_the_onia_files_differ_from_loop_sm(self):
        """Particles, couplings and counterterms are those of loop_sm."""
        common = [f for f in self.tracked_files(self.loop_sm)]
        differing = [f for f in common if not filecmp.cmp(
            os.path.join(self.loop_sm, f), os.path.join(self.loop_sm_onia, f), shallow=False)]
        self.assertEqual(sorted(differing), ['__init__.py', 'object_library.py'])
        self.assertEqual(sorted(set(self.tracked_files(self.loop_sm_onia)) - set(common)),
                         ['boundstates.py'])
        init = open(os.path.join(self.loop_sm_onia, '__init__.py')).read()
        self.assertIn('dual_mass_scheme = True', init)
        self.assertIn('arXiv:2510.26773', init)

    def test_goldstone_counterterms(self):
        """The QCD counterterms of the charged Goldstones (Feynman gauge), in
        loop_sm and loop_sm_onia (mg5amcnlo issue 506): R2_GGGpGm_xy is
        |V_xy|^2 (R2_GGG0G0_x + R2_GGG0G0_y), the SU(2) relation (it was 4
        times that), and every q q' G+- vertex of the tree has an R2 and, for a
        massive quark, a UV counterterm (c~ d G+ and t~ d G+ had none: the
        finite part of d~ b > t~ t was 31 % off the unitary gauge's)"""
        import madgraph.models.import_ufo as import_ufo
        import madgraph.models.model_reader as model_reader
        for name in ('loop_sm', 'loop_sm_onia'):
            model = model_reader.ModelReader(import_ufo.import_model(name + '-full', prefix=False))
            model.set_parameters_and_couplings()
            c, p = model.get('coupling_dict'), model.get('parameter_dict')
            masses = dict((q, complex(p['yb' if q == 'b' else 'yc' if q == 'c' else 'yt'])) for q in 'cbt')
            self.assertTrue(all(abs(m) > 0 for m in masses.values()), name)
            neutral = dict((q, c['R2_GGG0G0_' + q]) for q in 'cbt')
            for i, x in enumerate('uct'):
                for j, y in enumerate('dsb'):
                    if x == 'u' and y != 'b':
                        continue        # two massless quarks
                    want = abs(p['CKM%dx%d' % (i + 1, j + 1)]) ** 2 * (neutral.get(x, 0) + neutral.get(y, 0))
                    have = c['R2_GGGpGm_' + x + y]
                    self.assertAlmostEqual(abs(have / want), 1., 10, (name, x, y, have, want))
            ufo = import_ufo.ufomodels.load_model(os.path.join(_model_dir, name))

            def vertices(kind):
                return set(frozenset(q.pdg_code for q in v.particles) for v in kind)
            charged = [v for v in vertices(ufo.all_vertices) if len(v) == 3 and v & {251, -251}]
            self.assertTrue(frozenset([-6, 1, 251]) in charged and frozenset([-4, 1, 251]) in charged)
            for kind in ('R2', 'UV'):
                have = vertices(v for v in ufo.all_CTvertices if v.type.startswith(kind))
                missing = [sorted(v) for v in charged if v not in have and
                           all(abs(i) in (1, 2, 3, 4, 5, 6, 251) for i in v)]
                self.assertEqual(missing, [], (name, kind))

    def test_constituents_are_particles_of_the_model(self):
        """Every constituent is a particle of loop_sm under the name a MadGraph
        session gives it: loop_sm calls the muon and tau m- and tt-, a session
        renames them mu- and ta- (input/particles_name_default.txt) before it
        reads the Fock states."""
        pdgs = make_onia_model.particle_pdgs(os.path.join(self.loop_sm, 'particles.py'))
        session = make_onia_model.session_names()
        names = set(session.get(pdg, name) for name, pdg in pdgs.items())
        header, blocks = make_onia_model.boundstate_blocks(
            os.path.join(self.loop_sm_onia, 'boundstates.py'))
        self.assertEqual(len(blocks), N_FOCK)
        constituents = set(p for c, _, _ in blocks for p in c)
        self.assertTrue(constituents <= names, constituents - names)
        self.assertIn('mu-', constituents)
        self.assertIn('ta+', constituents)
        self.assertNotIn('m-', constituents)

    def test_build_restriction_lib_alias(self):
        """models.build_restriction_lib (the MG5 location, imported by the
        build_restrict.py of sm_onia) is madgraph's library."""
        import madgraph.models.build_restriction_lib as lib
        import models.build_restriction_lib as alias
        self.assertIs(alias, lib)

    @_pyunittest.skipUnless(os.path.isfile(os.path.join(_model_dir, 'sm_onia', 'build_restrict.py')),
                            'needs the sm_onia model in models/')
    def test_sm_onia_build_restrict_loads(self):
        """sm_onia loaded by its full path (as 'import model sm_onia' does) has
        its build_restrict, with madgraph's library: its __init__.py silences
        the ImportError of 'import models.build_restriction_lib'. A fresh
        interpreter, so that no earlier import provides the 'models' package."""
        import subprocess
        script = (
            'import sys, cmath, math\n'
            'sys.path.insert(0, %r)\n'
            'import madgraph.models as M\n'
            'import madgraph.models.build_restriction_lib as lib\n'
            'm = M.load_model(%r)\n'
            'br = getattr(m, "build_restrict", None)\n'
            'print(br is not None and br.build_restrict_lib is lib)\n'
            % (os.path.abspath(mg_root), os.path.join(_model_dir, 'sm_onia')))
        out = subprocess.run([sys.executable, '-B', '-c', script], cwd=self.tmpdir,
                             capture_output=True, text=True)
        self.assertEqual(out.stdout.strip().splitlines()[-1:], ['True'], out.stderr[-2000:])

    def test_boundstates_load(self):
        """The Fock states load from the UFO directory, with their quantum
        numbers."""
        states = import_boundstates.get_boundstates_ufo(self.loop_sm_onia)
        self.assertEqual(len(states), N_FOCK)
        etac = [s for s in states if s.name == 'etac(1|1S01)'][0]
        self.assertEqual((etac.pdg_code, etac.particles, etac.spin, etac.orbital, etac.J,
                          etac.color), (441, ['c', 'c~'], 1, 0, 0, 1))
        psi8 = [s for s in states if s.name == 'Jpsi(1|3S18)'][0]
        self.assertEqual((psi8.spin, psi8.orbital, psi8.J, psi8.color), (3, 0, 1, 8))


if __name__ == '__main__':
    unittest.main()


import fractions

import aloha
import madgraph
import madgraph.interface.master_interface as MGCmd
import madgraph.loop.loop_helas_objects as loop_helas_objects
import madgraph.loop.loop_onia as loop_onia
import madgraph.core.color_amp as color_amp


class TestLoopSmOniaFockStates(unittest.TestCase):
    """The Fock states of loop_sm_onia through the command line: 'display', and
    the same states from 'add model sm_onia --fock_states_only' over loop_sm."""

    @staticmethod
    def constituent_pdgs(cmd):
        """{Fock state: (its PDG code, the PDG codes of its constituents)}; the
        constituents are looked up by name in the current model."""
        particles = cmd._curr_model['particles']
        out = {}
        for fock in cmd._fockstates:
            pdgs = []
            for name in fock.get('particles'):
                part = particles.find_name(name)
                if part is None:
                    pdgs.append(None)
                elif part.get('name') == name:
                    pdgs.append(part.get('pdg_code'))
                else:
                    pdgs.append(-part.get('pdg_code'))
            out[fock.get('name')] = (fock.get('pdg_code'), tuple(pdgs))
        return out

    @staticmethod
    def display(cmd, what):
        import contextlib
        import io
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            cmd.exec_cmd('display %s' % what, printcmd=False)
        return buf.getvalue()

    def test_display_states(self):
        """'import model loop_sm_onia-c_mass': 'display fockstates' lists the
        192 states, 'display boundstates' the labels, and every constituent
        is a particle of the model."""
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('import model loop_sm_onia-c_mass', printcmd=False)
        fock = self.display(cmd, 'fockstates')
        self.assertIn('Current model contains %d Fock states:' % N_FOCK, fock)
        for name in ('etac(1|1S01)', 'Jpsi(1|3S18)', 'chic0(1|3P01)', 'mumu(1|3S1)'):
            self.assertIn(name, fock.split())
        labels = self.display(cmd, 'boundstates')
        self.assertIn('Bound state labels:', labels)
        self.assertGreater(len([l for l in labels.splitlines()[1:] if l.strip()]), 0)
        pdgs = self.constituent_pdgs(cmd)
        self.assertEqual(len(pdgs), N_FOCK)
        self.assertEqual([n for n, (_, c) in pdgs.items() if None in c], [])
        self.assertEqual(pdgs['mumu(1|3S1)'][1], (13, -13))

    @_pyunittest.skipUnless(os.path.isfile(os.path.join(_model_dir, 'sm_onia', 'boundstates.py')),
                            'needs the sm_onia model in models/')
    def test_fock_states_only_over_loop_sm(self):
        """'import model loop_sm' + 'add model sm_onia --fock_states_only' gives
        the Fock states of loop_sm_onia: names, PDG codes and constituents
        (by PDG code: loop_sm_onia writes the muon m-, sm_onia mu-)."""
        ref = MGCmd.MasterCmd()
        ref.no_notification()
        ref.exec_cmd('import model loop_sm_onia', printcmd=False)
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('import model loop_sm', printcmd=False)
        cmd.exec_cmd('add model sm_onia --fock_states_only', printcmd=False)
        # toponium included: sm_onia gets the N_TOPONIUM states of loop_sm_onia
        # at load time (madgraph/models/toponium_states.py, onia_decay 82e1be5d9a),
        # with the same masses (the colour octets 0.2 GeV above the singlets)
        ref_pdgs = self.constituent_pdgs(ref)
        toponium = [n for n, (_, c) in ref_pdgs.items() if sorted(c) == [-6, 6]]
        self.assertEqual(len(toponium), N_TOPONIUM)
        self.assertEqual(self.constituent_pdgs(cmd), ref_pdgs)
        masses = lambda c: {f.get('name'): f.get('mass') for f in c._fockstates}
        self.assertEqual(masses(cmd), masses(ref))


class TestLoopOniaGeneration(unittest.TestCase):
    """The generation of one-loop processes with bound states: what the
    validator refuses, and the data of the projection (loop_onia.py)."""

    @classmethod
    def setUpClass(cls):
        cls.cmd = MGCmd.MasterCmd()
        cls.cmd.no_notification()
        cls.cmd.exec_cmd('import model loop_sm_onia-c_mass', printcmd=False)

    def generate(self, process):
        self.cmd.exec_cmd('generate %s' % process, printcmd=False)
        return self.cmd._curr_amps

    def matrix_element(self, process):
        amps = self.generate(process)
        mes = loop_helas_objects.LoopHelasProcess(amps, optimized_output=True)
        return mes.get_matrix_elements()[0]

    def test_refused_processes(self):
        """MadLoop: [virt=QCD] and [sqrvirt=QCD] (loop-induced) with S-wave
        bound states and at most two P-wave bound states are accepted. [QCD]
        and [real=QCD] go to the FKS subtraction (fks_onia.check_nlo_onia),
        which accepts them."""
        for process in ['g g > etac(1|1S01) [real=QCD]', 'g g > etac(1|1S01) [QCD]']:
            self.cmd.exec_cmd('generate %s' % process, printcmd=False, errorhandling=False)
            self.assertTrue(self.cmd._fks_multi_proc['born_processes'])
        refused = ['g g > etac(1|1S01) [virt=QED]',
                   'e+ e- > chic0(1|3P01) chic2(1|3P21) hc(1|1P11) [virt=QCD]',
                   'e+ e- > chic0(1|3P01) chic2(1|3P21) hc(1|1P11) [sqrvirt=QCD]']
        for process in refused:
            self.assertRaises(madgraph.InvalidCmd, lambda p=process: self.cmd.exec_cmd(
                              'generate %s' % p, printcmd=False, errorhandling=False))

    def test_loop_induced_tree_colour(self):
        """Loop-induced processes ([sqrvirt=QCD]) with S-wave bound states:
        loop_onia.tree_colour_survives tells whether tree-level diagrams keep
        a colour structure after the colour projection of the bound states.
        Upsilon > etac a (QED=1) has only one-gluon diagrams between the two
        singlets, which vanish; g g > etac has a Born. The tree-level diagrams
        of g g > Jpsi Upsilon keep their colour but vanish by C parity (two
        gluons on each quark line), which the check cannot see: the exporter
        only warns, and SLOOPMATRIX warns when the poles do not vanish."""
        cases = [('Upsilon(1|3S11) > etac(1|1S01) a QED=1 / t t~ [sqrvirt=QCD]', False),
                 ('g g > etac(1|1S01) [sqrvirt=QCD]', True),
                 ('g g > Jpsi(1|3S11) Upsilon(1|3S11) QED=0 / t t~ [sqrvirt=QCD]', True)]
        for process, survives in cases:
            amp = self.generate(process)[0]
            self.assertFalse(amp.get('process').get('has_born'), process)
            self.assertEqual(loop_onia.tree_colour_survives(amp.get('process')), survives,
                             process)

    def test_decays_refused(self):
        """The one-loop virtual of a decaying bound state: alone in the
        initial state."""
        refused = ['etac(1|1S01) g > g g [virt=QCD]',
                   'Jpsi(1|3S18) g > u u~ [virt=QCD]']
        for process in refused:
            self.assertRaises(madgraph.InvalidCmd, lambda p=process: self.cmd.exec_cmd(
                              'generate %s' % p, printcmd=False, errorhandling=False))

    def test_decay_projection_data(self):
        """etac > a a and chic1 > u u~ g: the decaying bound state is one
        incoming particle (its two constituent legs are MadLoop's incoming
        legs), averaged over its 2J+1 states, and its octet index in the
        colour strings is that of its antiquark (the leg of colour 3 once
        crossed)."""
        me = self.matrix_element('etac(1|1S01) > a a [virt=QCD]')
        self.assertEqual(me.get_nexternal_ninitial(), (4, 2))
        self.assertEqual(me.get_physical_nexternal_ninitial(), (3, 1))
        self.assertEqual(me.get_denominator_factor(), 2)
        self.assertEqual(me.get_hel_avg_factor(), 1)
        info = loop_onia.onia_loop_info(me)
        self.assertEqual((info['ninitial'], info['ninitial_phys'], info['ninitial_onia']),
                         (2, 1, 1))
        self.assertEqual(info['mapping'], [1, 1, 2, 3])
        onium = info['onia'][0]
        self.assertTrue(onium['initial'])
        self.assertEqual((onium['q1'], onium['q2']), (1, 2))
        self.assertEqual(loop_onia.octet_leg(onium), 2)
        self.assertEqual(info['phys_helc'], [(0, -1, -1), (0, -1, 1), (0, 1, -1), (0, 1, 1)])
        self.assertTrue(loop_onia.has_initial_onia(me))
        me = self.matrix_element('chic1(1|3P11) > u u~ g [virt=QCD]')
        self.assertEqual(me.get_physical_nexternal_ninitial(), (4, 1))
        self.assertEqual(me.get_hel_avg_factor(), 3)
        self.assertEqual(me.get_denominator_factor(), 3)
        info = loop_onia.onia_loop_info(me)
        self.assertEqual(info['ipwaves'], [1])
        # the soft current of the P -> S pole: the 3S1[8] state, with the
        # colour charges of the final partons
        soft = loop_onia.pwave_soft_current(me, info, self.exporter().get_amp_to_jamp_map)
        self.assertEqual([(s['colour'], s['label']) for s in soft], [(8, '18')])
        self.assertEqual(sorted(set(k for k, kind in soft[0]['links'])), [2, 3, 4])
        # a colour octet: averaged over its 2J+1 states only (its decay LDME
        # carries the colour, as at tree level), its charge on the octet
        # index of the colour strings, its antiquark
        me = self.matrix_element('Jpsi(1|3S18) > u u~ [virt=QCD]')
        self.assertEqual(me.get_denominator_factor(), 3)
        self.assertEqual(me.get_hel_avg_factor(), 3)
        info = loop_onia.onia_loop_info(me)
        self.assertEqual(loop_onia.physical_charges(me, info),
                         {1: (2, 8), 2: (3, 3), 3: (4, -3)})
        # a bound state produced is not affected
        me = self.matrix_element('g g > etac(1|1S01) [virt=QCD]')
        self.assertFalse(loop_onia.has_initial_onia(me))
        self.assertEqual(loop_onia.octet_leg(loop_onia.onia_loop_info(me)['onia'][0]), 3)

    def charm_with_width(self):
        """A context in which the charm has the top's width mdl_WT = 1.4915
        and zerowidth_external is restored afterwards."""
        import contextlib
        pdict = self.cmd._curr_model.get('particle_dict')
        width_t = pdict[6].get('width')

        @contextlib.contextmanager
        def context():
            saved = [(pdict[pdg], pdict[pdg].get('width')) for pdg in (4, -4)]
            option = self.cmd.options.get('zerowidth_external', True)
            try:
                for part, _ in saved:
                    part.set('width', width_t)
                yield width_t
            finally:
                self.cmd.options['zerowidth_external'] = option
                for part, width in saved:
                    part.set('width', width)
        return context()

    @staticmethod
    def width_warnings(action, key='nonzero width', logger='cmdprint'):
        """The warnings containing key ('nonzero width') logged by action() in
        the given logger."""
        import logging

        class Capture(logging.Handler):
            def __init__(self):
                logging.Handler.__init__(self, logging.WARNING)
                self.messages = []

            def emit(self, record):
                self.messages.append(record.getMessage())

        # earlier tests of a full run may leave the logger muted (its level,
        # disabled, or logging.disable): undo for the call
        handler = Capture()
        log = logging.getLogger(logger)
        saved = (log.level, log.disabled, logging.root.manager.disable)
        log.addHandler(handler)
        log.setLevel(logging.WARNING)
        log.disabled = False
        logging.disable(logging.NOTSET)
        try:
            action()
        finally:
            log.removeHandler(handler)
            log.setLevel(saved[0])
            log.disabled = saved[1]
            logging.disable(saved[2])
        return [m for m in handler.messages if key in m]

    def test_bc_pairs_generate(self):
        """Two bound states with constituents of unequal masses (B_c pairs)
        in a process with a one-loop virtual generate without a warning: the
        pinned TIRust (since e4f03f1) serves their loop integrals (the
        unequal-mass warning of the earlier pin is gone). A multiparticle
        label gives one process per flavour, and a bare label one loop process
        per combination of Fock states, each with its bracket. The virtual
        itself: test_cmd.TestCmdShell2.test_bc_pair_loop_standalone."""

        def warnings(process):
            return self.width_warnings(lambda: self.generate(process),
                                       key='unequal')
        self.assertEqual(warnings('g g > Bc+(1|1S01) Bc-(1|1S01) / t t~ QED=0 [virt=QCD]'), [])
        self.assertEqual(len(self.cmd._curr_amps), 1)
        # the warning function itself is gone (onia_fks no longer calls it)
        self.assertFalse(hasattr(loop_onia, 'unequal_mass_onia_warning'))
        self.assertEqual(warnings(
            'l+ l- > Bc+(1|1S01) Bc-(1|1S01) / z t t~ QED=2 [virt=QCD]'), [])
        self.assertEqual(len(self.cmd._curr_amps), 2)
        self.assertEqual(warnings('e+ e- > Bc+ Bc-(1|1S01) / z t t~ QED=2 [virt=QCD]'), [])
        self.assertEqual(len(self.cmd._curr_amps), 4)
        # all four with their bracket (before onia_fks's fix of the bare
        # labels, three came back as tree processes)
        for amp in self.cmd._curr_amps:
            self.assertEqual(amp.get('process').get('NLO_mode'), 'virt')
            self.assertTrue(amp.get('process').get('perturbation_couplings'))

    GENERIC = ("Some loop diagrams contributing to this process are "
               "discarded because they are not pure (QCD)-perturbation.\n"
               "Make sure you did not want to include them.")

    def across_boson(self, process):
        """(names of the electroweak bosons in the loops of the process, each
        with its number of loops; the warnings of the generation)."""
        warnings = self.width_warnings(
            lambda: self.generate(process + ' [virt=QCD]'), key='',
            logger='madgraph.loop_diagram_generation')
        amp = self.cmd._curr_amps[0]
        model = amp.get('process').get('model')
        number = {}
        for diag in amp.get('loop_diagrams'):
            pdgs = diag.get_loop_line_types()
            names = [model.get_particle(pdg).get('name') for pdg in pdgs
                     if model.get_particle(pdg).get('color') == 1]
            # never a loop with the boson alone on one quark line
            self.assertTrue(not names or 21 in pdgs, process)
            for name in names:
                number[name] = number.get(name, 0) + 1
        return number, warnings

    def test_gluon_across_boson_kept(self):
        """With bound states, the loops with a gluon across an electroweak
        boson exchanged between two quark lines are kept
        (loop_onia.select_gluon_across_boson): their numbers, and no warning
        when nothing else is discarded. The loops with the boson on one quark
        line are discarded, with the generic warning. Nothing changes in
        processes without bound states."""
        for process, number, warnings in [
                ('u s > Bc+(1|1S01) d b / t t~', {'w+': 36}, []),
                ('u u~ > Jpsi(1|3S11) / t t~ QED=2 QCD=0', {'a': 4, 'z': 4},
                 [self.GENERIC]),
                # a pure QCD Born too
                ('Jpsi(1|3S18) > s s~ / t t~ QED=2 QCD=2',
                 {'a': 4, 'w+': 4, 'z': 4}, None),
                # a photon that couples to a W
                ('u d~ > Jpsi(1|3S11) w+ / z h t t~ QED=3 QCD=0',
                 {'a': 16, 'w+': 10}, [self.GENERIC]),
                # an external W, a pure QCD process
                ('u d~ > Jpsi(1|3S18) w+ / t t~', {}, []),
                ('u u~ > Jpsi(1|3S18) / t t~', {}, []),
                # no bound state
                ('u u~ > c c~ / t t~ QED=2 QCD=0', {}, [self.GENERIC]),
                ('u d~ > c s~ / t t~', {}, [self.GENERIC])]:
            found, messages = self.across_boson(process)
            self.assertEqual(found, number, process)
            if warnings is not None:
                self.assertEqual(messages, warnings, process)
            self.assertFalse([m for m in messages if 'may be incomplete' in m])

    def test_gluon_across_boson_left_out(self):
        """The loops with a gluon across a photon are left out if their soft
        photons do not cancel (loop_onia.soft_photon_poles); a warning then
        names the process and the bosons."""
        for process, number, nloops, bosons in [
                # the constituents of a state on different quark lines
                ('z > Bc+(1|1S01) Bc-(1|1S01) / h t t~ QED=3 QCD=0', {'z': 24}, 24, 'a'),
                # soft photons between the light quarks and a P-wave state
                ('b b~ > chic0(1|3P01) / h t t~ QED=2 QCD=0', {'z': 4}, 4, 'a')]:
            found, messages = self.across_boson(process)
            self.assertEqual(found, number, process)
            left_out = [m for m in messages if 'may be incomplete' in m]
            self.assertEqual(len(left_out), 1, messages)
            self.assertIn(process.split(' /')[0], left_out[0])
            self.assertIn('%d loops with a gluon across a photon' % nloops, left_out[0])
            self.assertIn('bosons in them: %s)' % bosons, left_out[0])
            self.assertIn('docs/onia_loop.md', left_out[0])
            self.assertIn(self.GENERIC, messages)

    def test_gluon_across_boson_goldstone(self):
        """In the Feynman gauge the Goldstone bosons are kept with the W, and
        the photon loops as in the unitary gauge."""
        self.cmd.exec_cmd('set gauge Feynman --no_save', printcmd=False)
        try:
            self.cmd.exec_cmd('import model loop_sm_onia-c_mass', printcmd=False)
            found, messages = self.across_boson(
                'Jpsi(1|3S11) > s s~ / a z h g0 t t~ QED=2 QCD=0')
            photon = self.across_boson(
                'c s~ > Upsilon(1|3S11) w+ / z h g0 t t~ QED=3 QCD=0')
        finally:
            self.cmd.exec_cmd('set gauge unitary --no_save', printcmd=False)
            self.cmd.exec_cmd('import model loop_sm_onia-c_mass', printcmd=False)
        self.assertEqual(found, {'w+': 4, 'g+': 4})
        self.assertEqual(photon[0].get('a'), 20)
        self.assertEqual(photon[1], [self.GENERIC])

    def test_gluon_across_boson_widths(self):
        """The warning about the width of a boson that has a gluon across it
        (warn_gluon_across_boson_widths): the loops carry its real mass. No
        warning with a zero width in the card, for a spacelike propagator, in
        the complex-mass scheme, or without such loops."""
        def warnings(process, card=None, cms=False):
            me = self.matrix_element(process + ' [virt=QCD]')
            saved = self.cmd.options.get('complex_mass_scheme')
            self.cmd.options['complex_mass_scheme'] = cms
            self.cmd.exported_widths = lambda: card or {}
            try:
                return self.width_warnings(
                    lambda: self.cmd.warn_gluon_across_boson_widths([me]),
                    key='a gluon across')
            finally:
                self.cmd.options['complex_mass_scheme'] = saved
                del self.cmd.exported_widths
        annihilation = 'u u~ > Jpsi(1|3S11) / a t t~ QED=2 QCD=0'
        found = warnings(annihilation)
        self.assertEqual(len(found), 1, found)
        self.assertIn('DECAY 23 0', found[0])
        self.assertEqual(warnings(annihilation, card={23: 0.}), [])
        self.assertEqual(warnings(annihilation, cms=True), [])
        spacelike = 'u s > Bc+(1|1S01) d b / t t~'
        self.assertEqual(warnings(spacelike), [])
        self.assertEqual(warnings('u u~ > Jpsi(1|3S18) / t t~'), [])
        # with zerowidth_tchannel False spacelike propagators have the width
        saved = aloha.t_channel_width
        aloha.t_channel_width = True
        try:
            self.assertEqual(len(warnings(spacelike)), 1)
        finally:
            aloha.t_channel_width = saved
        # a momentum transfer that can be timelike, in the decay of a bound state
        found = warnings('Jpsi(1|3S11) > s s~ g / a z h t t~ QED=2 QCD=1')
        self.assertEqual(len(found), 1, found)
        self.assertIn('DECAY 24 0', found[0])

    def test_gluon_across_boson_rank(self):
        """The warning about loop integrals of a higher rank than TIRust
        serves (warn_gluon_across_boson_rank): above 7, where a P wave adds
        one, in the unitary gauge only."""
        swave = 'u s > Bc+(1|1S01) d b / t t~ [virt=QCD]'
        pwave = 'u d~ > chic1(1|3P11) c s~ / t t~ [virt=QCD]'
        saved = self.cmd.options['gauge']
        try:
            for process, rank, gauge, number in [
                    (swave, 7, 'unitary', 0), (swave, 8, 'unitary', 1),
                    (swave, 8, 'Feynman', 0), (pwave, 6, 'unitary', 0),
                    (pwave, 7, 'unitary', 1)]:
                me = self.matrix_element(process)
                me.get_max_loop_rank = lambda: rank
                self.cmd.options['gauge'] = gauge
                found = self.width_warnings(
                    lambda: self.cmd.warn_gluon_across_boson_rank([me]),
                    key='set gauge Feynman')
                self.assertEqual(len(found), number, (process, rank, gauge))
        finally:
            self.cmd.options['gauge'] = saved

    def test_multiparticle_keeps_bound_states(self):
        """A multiparticle label with bound states in a loop mode: the
        processes LoopInterface.do_add re-adds from ProcessDefinition.__iter__
        keep their bound states (they came back as free constituent quarks,
        p p > Jpsi Jpsi [virt=QCD] as g g > c c~ c c~), and when none is
        generated the error of the last one is raised (it was a
        RuntimeError of a bare raise)."""
        import madgraph.core.diagram_generation as diagram_generation
        procdef = self.cmd.extract_process(
            'p p > Jpsi(1|3S11) Jpsi(1|3S11) / t t~ QED=0 [virt=QCD]')
        procs = list(procdef)
        self.assertEqual(len(procs), 28)
        for proc in procs:
            self.assertEqual([bool(leg.get('onium')) for leg in proc.get('legs')],
                             [False, False, True, True, True, True])
            self.assertIn('> Jpsi(1|3S11) Jpsi(1|3S11) ',
                          proc.nice_string(prefix=False))
        amps = self.generate('l+ l- > Jpsi(1|3S11) / z [virt=QCD]')
        self.assertEqual(sorted(amp.get('process').nice_string(prefix=False)
                                .split(' >')[0] for amp in amps),
                         ['e+ e-', 'mu+ mu-'])
        for amp in amps:
            legs = amp.get('process').get('legs')
            self.assertEqual([leg.get('onium').get('name') for leg in legs
                              if leg.get('onium')], ['Jpsi(1|3S11)'] * 2)
        try:
            self.cmd.exec_cmd('generate l+ l- > Jpsi(1|3S11) / z QED=1 [virt=QCD]',
                              printcmd=False, errorhandling=False)
        except diagram_generation.NoDiagramException as error:
            message = str(error)
        else:
            self.fail('no NoDiagramException')
        # the error names the bound state (ProcessDefinition.nice_string),
        # not its constituents
        self.assertIn('> Jpsi(1|3S11) ', message)
        self.assertNotIn('c c~', message)

    def test_fock_states_are_distinct_processes(self):
        """The Fock states of one quark pair are distinct processes
        (Process.__eq__ compares the bound states, onium_signature): a bare
        label in a loop mode keeps all of them. LoopInterface.do_add dropped
        all but the first as 'Already in processes', since list_for_sort sees
        only the constituent ids (g g > etac g QCD=3 [virt=QCD]: 1 of 4)."""
        amps = self.generate('g g > etac g QCD=3 [virt=QCD]')
        names = [[l.get('onium').get('name') for l in a.get('process').get('legs')
                  if l.get('onium')][0] for a in amps]
        self.assertEqual(sorted(names), ['etac(1|1P18)', 'etac(1|1S01)',
                                         'etac(1|1S08)', 'etac(1|3S18)'])
        singlet = amps[names.index('etac(1|1S01)')].get('process')
        octet = amps[names.index('etac(1|1S08)')].get('process')
        self.assertEqual(singlet.list_for_sort(), octet.list_for_sort())
        self.assertNotEqual(singlet, octet)
        import copy
        self.assertEqual(singlet, copy.copy(singlet))
        self.assertEqual(singlet.onium_signature(),
                         [(True, 'etac(1|1S01)')] * 2)
        # loop processes, each its own matrix element with its own Fock
        # state (IdentifyMETag.create_tag: the diagram legs of a LoopAmplitude
        # carry no onium; merged, all four had the 1S01 projector)
        import madgraph.loop.loop_diagram_generation as loop_diagram_generation
        for amp in amps:
            self.assertIsInstance(amp, loop_diagram_generation.LoopAmplitude)
        mes = loop_helas_objects.LoopHelasProcess(amps, optimized_output=True)
        mes = mes.get_matrix_elements()
        self.assertEqual(len(mes), 4)
        me_names = []
        for me in mes:
            self.assertEqual(len(me.get('processes')), 1)
            me_names.append(set(l.get('onium').get('name') for l in
                                me.get('processes')[0].get('legs') if l.get('onium')))
            onia = set(wf.get('onium').get('name') for wf in me.get_external_wavefunctions()
                       if wf.get('onium'))
            self.assertEqual(onia, me_names[-1])
        self.assertEqual(sorted(n for s in me_names for n in s), sorted(names))
        # nor are the matrix elements equal (HelasWavefunction.__eq__ does
        # not compare the onium): list.remove and 'in' find the right one
        for i, me in enumerate(mes):
            self.assertEqual([j for j, other in enumerate(mes) if other == me], [i])
        # an empty matrix element equals no other (it raised IndexError when
        # compared from one with processes: the check read self twice)
        empty = loop_helas_objects.LoopHelasMatrixElement()
        self.assertFalse(mes[0] == empty)
        self.assertFalse(empty == mes[0])
        self.assertTrue(empty == loop_helas_objects.LoopHelasMatrixElement())
        # S and P waves cannot share one standalone output (one HELAS
        # library): refused before any P directory is written
        try:
            loop_onia.check_pwave_output(mes)
        except loop_onia.OniaLoopError as error:
            self.assertIn('give the Fock states explicitly', str(error))
        else:
            self.fail('S and P waves in one output')
        swave = [me for me in mes if not loop_onia.has_pwave(me)]
        self.assertEqual(len(swave), 3)
        loop_onia.check_pwave_output(swave)
        loop_onia.check_pwave_output([me for me in mes if loop_onia.has_pwave(me)])
        # 'check' takes one combination of Fock states only (Switcher.do_check)
        before = len(self.cmd._curr_amps)
        try:
            self.cmd.exec_cmd('check g g > etac g QCD=3 [virt=QCD]', printcmd=False,
                              errorhandling=False)
        except madgraph.InvalidCmd as error:
            self.assertIn("stands for 4 combinations of Fock states, which 'check' "
                          "cannot take", str(error))
        else:
            self.fail("'check' took a bare label")
        self.assertEqual(len(self.cmd._curr_amps), before)

    def test_constituent_width_warning(self):
        """A constituent with a nonzero width (here the charm given the top's
        mdl_WT = 1.4915) is warned about by the output when it keeps the
        width in the tree-level propagators (zerowidth_external False,
        MadGraphCmd.zero_onium_constituent_widths), once the output has
        written its cards (warn_kept_onium_widths, from me.onia_kept_widths
        set at that output): not when the output's
        Cards/param_card.dat sets that width to zero (DECAY 6 0, as the card
        of a toponium-only output of the branches that zero it there), not
        with zerowidth_external True (the default), nor at generation, nor
        for zero widths."""
        import shutil
        import tempfile
        import madgraph.interface.madgraph_interface as madgraph_interface
        zero = madgraph_interface.MadGraphCmd.zero_onium_constituent_widths
        process = 'g g > etac(1|1S01) [virt=QCD]'
        export_dir = getattr(self.cmd, '_export_dir', None)
        tmp = tempfile.mkdtemp()
        os.mkdir(os.path.join(tmp, 'Cards'))

        def output(me, card=None):
            # zero_onium_constituent_widths at the output's export, the
            # warning once its cards are written
            if card is None:
                self.cmd._export_dir = None
            else:
                self.cmd._export_dir = tmp
                with open(os.path.join(tmp, 'Cards', 'param_card.dat'), 'w') as f:
                    f.write('BLOCK MASS #\n      6 1.730000e+02 # MT\n'
                            '#  PDG        Width\nDECAY   6 %s # WT\n' % card)
            return self.width_warnings(
                lambda: (zero(self.cmd, [me]), self.cmd.warn_kept_onium_widths([me])))
        option = self.cmd.options.get('zerowidth_external', True)
        try:
            # the widths are kept, and the charm's is zero: no warning
            self.cmd.options['zerowidth_external'] = False
            self.assertEqual(output(self.matrix_element(process)), [])
            with self.charm_with_width():
                for zerowidth in (True, False):
                    self.cmd.options['zerowidth_external'] = zerowidth
                    self.assertEqual(self.width_warnings(lambda: self.generate(process)), [])
                me = self.matrix_element(process)
                self.cmd.options['zerowidth_external'] = True
                self.assertEqual(output(me), [])
                self.cmd.options['zerowidth_external'] = False
                # zero_onium_constituent_widths alone does not warn
                self.assertEqual(self.width_warnings(lambda: zero(self.cmd, [me])), [])
                # the output's card sets the width to zero: no warning
                self.assertEqual(output(me, card='0.000000e+00'), [])
                # a card that keeps it: warned about with the card's value
                warnings_card = output(me, card='2.500000e+00')
                # no card (the model's value)
                warnings = output(me)
                # an output that stops before its cards (zero without the
                # warning) leaves nothing to a later output of other matrix
                # elements, e.g. an aMC@NLO one, whose finalize warns too
                zero(self.cmd, [me])
                other = self.matrix_element('g g > c c~ [virt=QCD]')
                self.assertEqual(self.width_warnings(
                    lambda: self.cmd.warn_kept_onium_widths([other])), [])
                self.assertEqual(self.width_warnings(
                    lambda: self.cmd.warn_kept_onium_widths([])), [])
                # nor to a later output of the same one that keeps no width
                self.cmd.options['zerowidth_external'] = True
                self.assertEqual(output(me), [])
        finally:
            self.cmd.options['zerowidth_external'] = option
            self.cmd._export_dir = export_dir
            shutil.rmtree(tmp)
        self.assertEqual(len(warnings_card), 1, warnings_card)
        self.assertIn('= 2.5)', warnings_card[0])
        self.assertEqual(len(warnings), 1, warnings)
        self.assertIn('etac(1|1S01)', warnings[0])
        self.assertIn('zerowidth_external', warnings[0])
        # the card entry of the width parameter (here the top's)
        self.assertIn("'DECAY 6 0'", warnings[0])
        self.assertIn('1.4915', warnings[0])

    def test_zerowidth_external_toggles(self):
        """MadGraphCmd.apply_zerowidth_external (_export): the zero widths of
        an earlier output of the same generation are cleared, so that a
        later output with zerowidth_external False gets the widths back, for
        tree-level matrix elements (here g g > c c~ g with the charm given
        the top's width) as for the one-loop ones with bound states
        (zero_onium_constituent_widths)."""
        import madgraph.core.helas_objects as helas_objects
        import madgraph.interface.madgraph_interface as madgraph_interface
        apply = madgraph_interface.MadGraphCmd.apply_zerowidth_external

        def charm_widths(me):
            return set(wf.get('width') for wf in me.get_all_wavefunctions()
                       if wf.get('mothers') and not wf.get('is_loop')
                       and abs(wf.get_pdg_code()) == 4)
        with self.charm_with_width() as width_t:
            tree = helas_objects.HelasMatrixElement(
                self.generate('g g > c c~ g')[0], gen_color=False)
            onia = self.matrix_element('g g > etac(1|1S01) g [virt=QCD]')
            self.assertEqual(charm_widths(tree), set([width_t]))
            for zerowidth in (True, False, True, False):
                self.cmd.options['zerowidth_external'] = zerowidth
                # the one-loop matrix element with a bound state is not counted
                self.assertEqual(apply(self.cmd, [tree, onia]), 1 if zerowidth else 0)
                expected = set(['ZERO' if zerowidth else width_t])
                self.assertEqual(charm_widths(tree), expected)
                self.assertEqual(charm_widths(onia), expected)

    def test_constituent_width_zeroed(self):
        """zerowidth_external (the default) for the matrix elements with bound
        states: the tree-level propagators of the constituents' field (here
        the charm given the top's mdl_WT) get a zero width, those of a matrix
        element without bound states keep it, as MadLoop's ordinary outputs
        do; with zerowidth_external False nothing changes, and a later output
        of the same matrix element gets the widths of its own option. The
        tree-level matrix element of a loop-induced process with two P waves
        (ONIA_LI_TREE_AMPS) follows its loop matrix element. Tree-level
        matrix elements, with bound states or not, are left to _export's
        zerowidth_external."""
        import madgraph.core.helas_objects as helas_objects
        import madgraph.interface.madgraph_interface as madgraph_interface
        zero = madgraph_interface.MadGraphCmd.zero_onium_constituent_widths

        def charm_widths(me):
            # the widths of the tree-level charm propagators
            return set(wf.get('width') for wf in me.get_all_wavefunctions()
                       if wf.get('mothers') and not wf.get('is_loop')
                       and abs(wf.get_pdg_code()) == 4)
        with self.charm_with_width() as width_t:
            for zerowidth in (False, True):
                self.cmd.options['zerowidth_external'] = zerowidth
                onia = self.matrix_element('g g > etac(1|1S01) g [virt=QCD]')
                ordinary = self.matrix_element('g g > c c~ [virt=QCD]')
                self.assertEqual(charm_widths(onia), set([width_t]))
                self.assertEqual(charm_widths(ordinary), set([width_t]))
                handled = zero(self.cmd, [onia, ordinary])
                self.assertEqual(len(handled), 1)
                self.assertIs(handled[0], onia)
                self.assertEqual(charm_widths(onia), set(['ZERO' if zerowidth else width_t]))
                self.assertEqual(charm_widths(ordinary), set([width_t]))
            # a second output of the same matrix element with the option False
            self.cmd.options['zerowidth_external'] = False
            self.assertEqual(len(zero(self.cmd, [onia])), 1)
            self.assertEqual(charm_widths(onia), set([width_t]))
            # a tree-level matrix element with a bound state: not handled here
            self.cmd.options['zerowidth_external'] = True
            amps = self.generate('g g > etac(1|1S01) g')
            tree = helas_objects.HelasMatrixElement(amps[0], gen_color=False)
            self.assertEqual(zero(self.cmd, [tree]), [])
            self.assertEqual(charm_widths(tree), set([width_t]))
            # loop-induced, two P waves: the tree-level matrix element
            process = 'chib0(1|3P01) > hc(1|1P11) a QED=1 / t t~ [sqrvirt=QCD]'
            for zerowidth in (False, True):
                self.cmd.options['zerowidth_external'] = zerowidth
                me = self.matrix_element(process)
                zero(self.cmd, [me])
                tree = loop_onia.li_tree_matrix_element(me)
                self.assertEqual(charm_widths(tree), set(['ZERO' if zerowidth else width_t]))

    def test_massless_constituents_are_refused(self):
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('import model loop_sm_onia', printcmd=False)
        self.assertRaises(madgraph.InvalidCmd, lambda: cmd.exec_cmd(
                          'generate g g > etac(1|1S01) [virt=QCD]', printcmd=False,
                          errorhandling=False))

    def test_projection_data(self):
        """g g > etac: the constituent legs, helicities and normalisation."""
        me = self.matrix_element('g g > etac(1|1S01) [virt=QCD]')
        self.assertEqual(me.get_nexternal_ninitial(), (4, 2))
        self.assertEqual(me.get_physical_nexternal_ninitial(), (3, 2))
        self.assertEqual(me.get_helicity_combinations(), 16)
        self.assertEqual(me.get_helicity_combinations(onia_physical=True), 4)
        info = loop_onia.onia_loop_info(me)
        self.assertEqual(info['mapping'], [1, 2, 3, 3])
        self.assertEqual(info['nexternal_phys'], 3)
        self.assertEqual(len(info['onia']), 1)
        onium = info['onia'][0]
        self.assertEqual((onium['q1'], onium['q2'], onium['S'], onium['J'], onium['C']),
                         (3, 4, 0, 0, 1))
        self.assertEqual(info['jz'], [(0,)])
        self.assertEqual(info['nothers'], 4)
        self.assertEqual(info['norm'], fractions.Fraction(1, 3))
        # the configurations sharing the gluon helicities share their index
        for h, o in zip(info['helc'], info['others']):
            same = [o2 for h2, o2 in zip(info['helc'], info['others']) if h2[:2] == h[:2]]
            self.assertEqual(set(same), set([o]))

    def test_physical_helicity_configurations(self):
        """SLOOPMATRIXHEL numbers the physical configurations as MadGraph's
        helicity matrix of the physical process (the tree-level output and
        the FKS Born): a bound state with its J_z = -J..J, the last leg
        fastest. Each has the signature of its other legs."""
        me = self.matrix_element('g g > Jpsi(1|3S11) g [virt=QCD]')
        info = loop_onia.onia_loop_info(me)
        self.assertEqual(info['phys_helc'],
                         [tuple(h) for h in me.get_helicity_matrix(onia_physical=True)])
        self.assertEqual(len(info['phys_helc']), 24)
        self.assertEqual(info['phys_helc'][:3], [(-1, -1, -1, -1), (-1, -1, -1, 1),
                                                 (-1, -1, 0, -1)])
        self.assertEqual(info['phys_leg'], [1, 2, -1, 5])
        for c, o in zip(info['phys_helc'], info['phys_others']):
            for h, o2 in zip(info['helc'], info['others']):
                if o2 == o:
                    self.assertEqual((h[0], h[1], h[4]), (c[0], c[1], c[3]))
        # two bound states
        me = self.matrix_element('e+ e- > Jpsi(1|3S11) etac(1|1S01) / z QED=2 [virt=QCD]')
        info = loop_onia.onia_loop_info(me)
        self.assertEqual(info['phys_helc'],
                         [tuple(h) for h in me.get_helicity_matrix(onia_physical=True)])
        self.assertEqual(len(info['phys_helc']), 12)
        self.assertEqual(info['phys_leg'], [1, 2, -1, -2])

    def test_pwave_projection_data(self):
        """g g > chic2: one P-wave bound state, its five J_z."""
        me = self.matrix_element('g g > chic2(1|3P21) [virt=QCD]')
        self.assertTrue(loop_onia.has_pwave(me))
        info = loop_onia.onia_loop_info(me)
        self.assertEqual(info['ipwave'], 1)
        onium = info['onia'][0]
        self.assertEqual((onium['L'], onium['S'], onium['J'], onium['C']), (1, 1, 2, 1))
        self.assertEqual(info['jz'], [(-2,), (-1,), (0,), (1,), (2,)])
        self.assertFalse(loop_onia.has_pwave(
            self.matrix_element('g g > etac(1|1S01) [virt=QCD]')))

    def test_two_pwave_loop_induced_pole_colour(self):
        """chib0 > hc a [sqrvirt=QCD]: the tree level of the infrared pole of
        two P waves (loop_onia.li_tree_matrix_element: b b~ > c c~ a through
        one gluon, the photon on any of the four quark lines) and its colour
        (pwave_poles_li): both singlet pairs in octets joined by the
        gluon of the exchange, one loop flow and one tree flow, X_LT = 4 and
        X_TT = 16 = X_LT^2 (the loop flow of norm 1: the colour space of two
        colour singlets and a photon is one-dimensional)."""
        import madgraph.loop.loop_exporters as loop_exporters
        amp_to_jamp = self.exporter().get_amp_to_jamp_map
        me = self.matrix_element('chib0(1|3P01) > hc(1|1P11) a QED=1 / t t~ [sqrvirt=QCD]')
        info = loop_onia.onia_loop_info(me)
        tree = loop_onia.li_tree_matrix_element(me)
        self.assertEqual(len(tree.get('diagrams')), 4)
        self.assertEqual(tree.get_number_of_amplitudes(), 4)
        self.assertEqual(sorted(set(l[0][0] for l in tree.get_used_lorentz())), ['FFV1'])
        terms, xtt = loop_onia.pwave_poles_li(me, tree, info, amp_to_jamp)
        # no coloured leg but the pairs: only the dipole-dipole exchange
        self.assertEqual([(t['type'], t['label1'], t['label2'], t['nflow']) for t in terms],
                         [(3, '18', '18', 1)])
        self.assertEqual((terms[0]['cnorm1'], terms[0]['cnorm2']), (6, 6))
        self.assertEqual(len(me.get('loop_color_basis')), 1)
        F = fractions.Fraction
        self.assertEqual(terms[0]['x'], {(0, 0): (F(4), F(0))})
        self.assertEqual(xtt, {(0, 0): {(0, 0): (F(16), F(0))}})
        calls = loop_onia.li_tree_names(['CALL FFV1_0(W(3),W(4),W(10),GC_5,AMP(1))'])
        self.assertEqual(calls, ['CALL FFV1_0(TW(3),TW(4),TW(10),GC_5,TAMP(1))'])

    def test_two_pwave_loop_induced_octet_pole_colour(self):
        """chib0 > etac(1|1P18) g [sqrvirt=QCD] (loop-induced: its tree
        vanishes, a single gluon makes no 1P1 pair): the contributions of the
        infrared pole with a colour-octet P-wave state (pwave_poles_li), the
        P -> S term of chib0 linked to the octet state (leg 2) and to the
        gluon (leg 3), that of the octet (88, T) linked to the gluon, and the
        dipole-dipole exchange with the octet in an S-wave singlet (81) or
        octet (88, D and T); their loop-tree colour that of the virtual
        (_colour_contract, the octet index of the P-wave state renamed to that
        of the gluon instead of the adjoint delta)."""
        amp_to_jamp = self.exporter().get_amp_to_jamp_map
        me = self.matrix_element('chib0(1|3P01) > etac(1|1P18) g QED=0 / t t~ [sqrvirt=QCD]')
        info = loop_onia.onia_loop_info(me)
        tree = loop_onia.li_tree_matrix_element(me)
        terms, xtt = loop_onia.pwave_poles_li(me, tree, info, amp_to_jamp)
        self.assertEqual([(t['type'], t['label1'], t['label2'].strip(), t['kind1'], t['kind2'],
                           t['leg']) for t in terms],
                         [(1, '18', '', 1, 0, 2), (1, '18', '', 1, 0, 3), (2, '88', '', 2, 0, 3),
                          (3, '18', '81', 1, 1, 0), (3, '18', '88', 1, 1, 0),
                          (3, '18', '88', 1, 2, 0)])
        keys_l = sorted(me.get('loop_color_basis').keys())
        for t in terms:
            repl_s, insertion, deltas = t['specs'][0]
            for (il, ib), value in t['x'].items():
                self.assertEqual(value, loop_onia._colour_contract(
                    keys_l[il], t['keys_s'][ib], dict(deltas), repl_s, insertion))
        F = fractions.Fraction
        self.assertEqual((terms[3]['cnorm1'], terms[3]['cnorm2']), (F(6), F(1, 6)))
        self.assertEqual(xtt[(3, 3)], {(0, 0): (F(2), F(0))})

    def test_two_pwave_result_dat_keys(self):
        """The result.dat of check_sa with two P-wave bound states: the NRQCD
        scale, counterterm and sum read by parse_check_output (dict), the
        tuple format unchanged."""
        import madgraph.various.process_checks as process_checks
        text = '\n'.join([
            'PS 4.7 0.0 0.0 0.0', 'EXP -2', 'BORN 0.0', 'FIN 3.0E-09', '1EPS -7.0E-10',
            '2EPS 9.0E-11', 'NRQCD_MU_L 9.4', 'NRQCD_INCLUDED 0.0', 'CT_FIN 0.0', 'CT_1EPS 7.0E-10',
            'CT_2EPS -9.0E-11', 'SUM_FIN 3.0E-09', 'SUM_1EPS 0.0', 'SUM_2EPS 0.0',
            'ASO2PI 0.03', 'RETCODE 213', 'ACC 1.0E-13'])
        evaluator = process_checks.LoopMatrixElementEvaluator
        res = evaluator.parse_check_output(text, format='dict')
        self.assertEqual((res['nrqcd_mu_l'], res['nrqcd_included'], res['nrqcd_ct_1eps'],
                          res['nrqcd_ct_2eps']), (9.4, 0., 7.0e-10, -9.0e-11))
        self.assertEqual((res['nrqcd_ct_finite'], res['nrqcd_sum_finite'],
                          res['nrqcd_sum_1eps'], res['nrqcd_sum_2eps']), (0., 3.0e-9, 0., 0.))
        self.assertEqual((res['finite'], res['1eps'], res['2eps']), (3.0e-9, -7.0e-10, 9.0e-11))
        self.assertEqual(evaluator.parse_check_output(text)[0], (3.0e-9, 0., -7.0e-10, 9.0e-11, -2))
        self.assertNotIn('nrqcd_mu_l', evaluator.parse_check_output('FIN 1.0', format='dict'))

    def test_two_pwave_check_sa(self):
        """check_sa of the outputs with ONIA_NRQCD_CT (check_sa.inc of a P-wave
        virtual, OniaNRQCD; check_sa_loop_induced.inc of two P-wave states,
        OniaPwave2): the NRQCD counterterm (CT(1:2) of the virtual, CT(1:3)
        loop-induced) at the NRQCD scale OniaNRQCDScale of MadLoopParams.dat
        (ONIA_NRQCD_SCALE), printed with the sum (the matrix element itself
        when SLOOPMATRIX includes it, ONIA_NRQCD_CT_INCLUDED) and written to
        result.dat (NRQCD_MU_L, NRQCD_INCLUDED, CT_*, SUM_*); the label of the
        virtual names the dipole-dipole exchange with two P-wave states only;
        the loop-induced one also prints the poles."""
        import madgraph.iolibs.file_writers as writers
        tdir = os.path.join(mg_root, 'madgraph', 'iolibs', 'template_files', 'loop_optimized')
        keys = ['NRQCD_MU_L', 'CT_FIN', 'CT_1EPS', 'CT_2EPS', 'SUM_FIN', 'SUM_1EPS', 'SUM_2EPS']
        once = ['ONIA_MU_L=%(proc_prefix)sONIA_NRQCD_SCALE()',
                'ONIA_INCLUDED=%(proc_prefix)sONIA_NRQCD_CT_INCLUDED()']
        tmp = tempfile.mkdtemp()
        try:
            for name, call, li in (
                    ('check_sa.inc', 'ONIA_NRQCD_CT(P,ONIA_MU_L,ONIA_CT(1:2))', False),
                    ('check_sa_loop_induced.inc', 'ONIA_NRQCD_CT(P,ONIA_MU_L,ONIA_CT)', True)):
                text = open(os.path.join(tdir, name)).read()
                # (OniaNRQCD, OniaPwave2): two P waves, one (a virtual: the
                # counterterm; loop-induced: none), an S wave
                for nrqcd, two in ((True, True), (not li, False), (False, False)):
                    writer = writers.FortranWriter(os.path.join(tmp, 'check_sa.f'))
                    lines = writer.preprocess_template(
                        text, context={'Onia': True, 'OniaPwave2': two, 'OniaNRQCD': nrqcd,
                                       'UseDensity': False})
                    writer.close()
                    body = '\n'.join(lines)
                    tag = (name, nrqcd, two)
                    pw2 = nrqcd
                    if not li:
                        self.assertEqual('the dipole-dipole exchange and' in body, two and nrqcd, tag)
                        self.assertEqual('NRQCD counterterm of the i pi part of the P -> S' in body,
                                         nrqcd and not two, tag)
                    self.assertEqual(body.count(call), 1 if pw2 else 0, tag)
                    for text_once in once:
                        self.assertEqual(body.count(text_once), 1 if pw2 else 0, (tag, text_once))
                    self.assertEqual('With counterterm finite' in body, pw2, tag)
                    self.assertEqual('Without counterterm finite' in body, pw2, tag)
                    # with OniaNRQCDCounterterm, the matrix element includes it
                    self.assertEqual(body.count('(included in the matrix element above:'),
                                     1 if pw2 else 0, tag)
                    self.assertEqual(body.count('IF (ONIA_INCLUDED) THEN'), 4 if pw2 else 0, tag)
                    for key in keys:
                        self.assertEqual(body.count("'%s'," % key), 1 if pw2 else 0, (tag, key))
                    # NRQCD_INCLUDED: 1 or 0
                    self.assertEqual(body.count("'NRQCD_INCLUDED',"), 2 if pw2 else 0, tag)
                    if li:
                        self.assertEqual('Matrix element 1eps' in body, pw2, tag)
        finally:
            shutil.rmtree(tmp)

    def test_nrqcd_counterterm_outputs(self):
        """ONIA_NRQCD_CT (template context OniaNRQCD): every virtual with a
        P-wave bound state (the i pi part of its P -> S poles; with two, the
        dipole-dipole exchange too) and a loop-induced process with two
        (its whole infrared pole); not an S-wave output, nor a loop-induced
        one with one P-wave state (finite)."""
        cases = [('g g > etac(1|1S01) g [virt=QCD]', False),
                 ('g g > chic2(1|3P21) [virt=QCD]', True),
                 ('e+ e- > chic0(1|3P01) hc(1|1P11) [virt=QCD]', True),
                 ('chib0(1|3P01) > Jpsi(1|3S11) a QED=1 / t t~ [sqrvirt=QCD]', False),
                 ('chib0(1|3P01) > hc(1|1P11) a QED=1 / t t~ [sqrvirt=QCD]', True)]
        for process, expected in cases:
            me = self.matrix_element(process)
            self.assertEqual(loop_onia.has_nrqcd_counterterm(me), expected, process)

    def test_two_pwave_projection_data(self):
        """e+ e- > chic0 hc: two P-wave bound states, in the order of their dual
        directions."""
        me = self.matrix_element('e+ e- > chic0(1|3P01) hc(1|1P11) [virt=QCD]')
        self.assertEqual(loop_onia.npwave(me), 2)
        info = loop_onia.onia_loop_info(me)
        self.assertEqual((info['npwave'], info['ipwaves'], info['ipwave']), (2, [1, 2], 1))
        self.assertEqual([(o['L'], o['S'], o['J']) for o in info['onia']],
                         [(1, 1, 0), (1, 0, 1)])
        self.assertEqual(info['jz'], [(0, -1), (0, 0), (0, 1)])
        self.assertEqual(loop_onia.npwave(self.matrix_element('g g > chic2(1|3P21) [virt=QCD]')), 1)
        # the rank the P-wave states add, for LOOPMAXCOEFS and the polynomial
        # routines alike (R+2 here: tripled lines and two doubled lines)
        self.assertEqual(loop_onia.loop_rank_increase(me), 2)
        self.assertEqual(loop_onia.loop_rank_increase(
            self.matrix_element('g g > chic2(1|3P21) [virt=QCD]')), 1)
        self.assertEqual(loop_onia.loop_rank_increase(
            self.matrix_element('g g > etac(1|1S01) [virt=QCD]')), 0)

    @staticmethod
    def exporter():
        import madgraph.loop.loop_exporters as loop_exporters
        return loop_exporters.LoopProcessOptimizedExporterFortranSA.__new__(
            loop_exporters.LoopProcessOptimizedExporterFortranSA)

    def born_map(self, me):
        return self.exporter().get_amp_to_jamp_map(me.get_born_color_amplitudes(),
                                                   me.get_number_of_born_amplitudes())

    def soft_current(self, process):
        me = self.matrix_element(process)
        info = loop_onia.onia_loop_info(me)
        return me, loop_onia.pwave_soft_current(me, info, self.exporter().get_amp_to_jamp_map)

    def assert_colour_conservation(self, me, aux):
        """sum_k T_k = -T_P on the transition matrices between Born
        amplitudes: zero for a P-wave singlet, and for an octet but for the T
        part of Q_eff(88) (f_abm d_amc = 0, T^a_{b'a} = 0)."""
        zero = (fractions.Fraction(0), fractions.Fraction(0))
        nborn = me.get_number_of_born_amplitudes()
        ampb = self.born_map(me)
        for a in aux:
            for kind in set(k for _, k in a['links']):
                if a['label'] == '88' and kind == 2:
                    continue
                mats = [loop_onia._to_amplitude_space(x, ampb, a['amp_s'], nborn)
                        for (leg, k), x in a['links'].items() if k == kind]
                self.assertTrue(any(c != zero for x in mats for row in x for c in row))
                for i in range(nborn):
                    for j in range(nborn):
                        self.assertEqual(sum(x[i][j][0] for x in mats), 0)
                        self.assertEqual(sum(x[i][j][1] for x in mats), 0)

    def test_pwave_soft_current_colour(self):
        """The S-wave states and colour of the soft current of a P-wave
        bound state (P -> S pole), and colour conservation of the
        transition matrices."""
        me, aux = self.soft_current('g g > chic0(1|3P01) [virt=QCD]')
        self.assertEqual([(a['label'], a['cnorm']) for a in aux], [('18', 6)])
        self.assertEqual(sorted(aux[0]['links']), [(1, 1), (2, 1)])
        self.assert_colour_conservation(me, aux)
        me, aux = self.soft_current('g g > etac(1|1P18) [virt=QCD]')
        self.assertEqual([(a['label'], a['cnorm']) for a in aux],
                         [('81', fractions.Fraction(1, 6)), ('88', 1)])
        self.assertEqual(sorted(aux[1]['links']), [(1, 1), (1, 2), (2, 1), (2, 2)])
        self.assert_colour_conservation(me, aux)
        # the colour charges of the light quarks: initial quark -t^aT,
        # initial antiquark t^a
        me, aux = self.soft_current('u u~ > chic0(1|3P01) g [virt=QCD]')
        self.assertEqual(sorted(aux[0]['links']), [(1, 1), (2, 1), (4, 1)])
        self.assert_colour_conservation(me, aux)
        # a colour-forbidden S-wave state is left out: e+ e- > 3S1[1] g
        me, aux = self.soft_current('e+ e- > Jpsi(1|3P08) g [virt=QCD]')
        self.assertEqual([a['label'] for a in aux], ['88'])

    def test_two_pwave_soft_colour(self):
        """Two P-wave bound states: the soft current of each state (the other
        one keeps its colour) and the dipole-dipole colour data (term 3 of
        the poles). e+ e- > chic0 hc: the P -> S transitions are colour
        forbidden (8 x 1 has no singlet), the S'S' = 3S1[8] 1S0[8] exchange
        is allowed with the Delta x Delta structure."""
        import madgraph.loop.loop_exporters as loop_exporters
        exporter = loop_exporters.LoopProcessOptimizedExporterFortranSA.__new__(
            loop_exporters.LoopProcessOptimizedExporterFortranSA)
        me = self.matrix_element('e+ e- > chic0(1|3P01) hc(1|1P11) [virt=QCD]')
        info = loop_onia.onia_loop_info(me)
        nborn = me.get_number_of_born_amplitudes()
        for ipw in info['ipwaves']:
            self.assertEqual(loop_onia.pwave_soft_current(
                me, info, exporter.get_amp_to_jamp_map, ipw), [])
        dd = loop_onia.pwave_dipole_dipole(me, info, exporter.get_amp_to_jamp_map)
        self.assertEqual([(d['label1'], d['label2'], d['kind1'], d['kind2'], d['cnorm1'],
                           d['cnorm2']) for d in dd], [('18', '18', 1, 1, 6, 6)])
        x = loop_onia._to_amplitude_space(dd[0]['x'], self.born_map(me), dd[0]['amp_s'], nborn)
        self.assertTrue(any(c != (0, 0) for row in x for c in row))
        # real (no f) and Hermitian-free: X[a][b] = sum conj(c_a) c'_b
        self.assertTrue(all(c[1] == 0 for row in x for c in row))
        self.assertEqual(len(x), nborn)

    def test_pwave_into_pwave_decay_colour(self):
        """A P-wave state decaying into another one, 3P0[8] > chic0 a g: two
        P-wave states, the decaying one first, its octet index (its
        antiquark) carrying its colour in the soft currents and in the
        dipole-dipole colour data. The P -> S current of the final singlet
        links the decaying octet and the gluon, and conserves colour with
        the octet's charge as an incoming particle; that of the decaying
        octet links the gluon."""
        me = self.matrix_element('Upsilon(1|3P08) > chic0(1|3P01) a g / t t~ [virt=QCD]')
        info = loop_onia.onia_loop_info(me)
        self.assertEqual(info['ipwaves'], [1, 2])
        self.assertEqual([o['initial'] for o in info['onia']], [True, False])
        self.assertEqual([loop_onia.octet_leg(o) for o in info['onia']], [2, 3])
        self.assertEqual(loop_onia.loop_rank_increase(me), 2)
        exporter = self.exporter()
        soft = [loop_onia.pwave_soft_current(me, info, exporter.get_amp_to_jamp_map, ipw)
                for ipw in info['ipwaves']]
        self.assertEqual([[(a['label'], a['cnorm'], sorted(a['links'])) for a in s]
                          for s in soft],
                         [[('88', 1, [(4, 2)])], [('18', 6, [(1, 1), (4, 1)])]])
        self.assert_colour_conservation(me, soft[1])
        dd = loop_onia.pwave_dipole_dipole(me, info, exporter.get_amp_to_jamp_map)
        self.assertEqual([(d['label1'], d['label2'], d['kind1'], d['kind2'], d['cnorm1'],
                           d['cnorm2']) for d in dd],
                         [('81', '18', 1, 1, fractions.Fraction(1, 6), 6),
                          ('88', '18', 1, 1, 1, 6), ('88', '18', 2, 1, 1, 6)])
        nborn = me.get_number_of_born_amplitudes()
        for d in dd:
            x = loop_onia._to_amplitude_space(d['x'], self.born_map(me), d['amp_s'], nborn)
            self.assertTrue(any(c != (0, 0) for row in x for c in row))

    def test_flow_colour_matrices(self):
        """The colour data in the Born colour-flow basis gives the colour
        matrices between Born amplitudes: the Born colour matrix, and the
        colour links of the projected Born basis (T_j.T_k inserted after the
        projection) those of the diagrams (inserted before, as in MadFKS),
        for a light quark, gluons, an octet and a singlet state, massive
        quarks and unequal masses."""
        for process in ['u u~ > chic0(1|3P01) g [virt=QCD]',
                        'g g > etac(1|1P18) [virt=QCD]',
                        'g g > Jpsi(1|3S18) g [virt=QCD]',
                        'e+ e- > Bc+(1|1S01) b c~ / z t t~ QED=2 [virt=QCD]']:
            me = self.matrix_element(process)
            info = loop_onia.onia_loop_info(me)
            nborn = me.get_number_of_born_amplitudes()
            ampb = self.born_map(me)
            cm = color_amp.ColorMatrix(me.get('born_color_basis'))
            denom = cm.get_line_denominators()
            num = [cm.get_line_numerators(i, d) for i, d in enumerate(denom)]
            self.assertEqual(loop_onia._to_amplitude_space(
                loop_onia.flow_colour_matrix(cm), ampb, ampb, nborn),
                loop_onia.born_born_color_factors(ampb, num, denom), process)
            reference = loop_onia.physical_color_links(info, loop_onia.color_linked_born_factors(
                me, self.exporter().get_amp_to_jamp_map))
            flows = loop_onia.flow_color_links(me, info)
            self.assertEqual(sorted(flows), sorted(reference), process)
            zero = (fractions.Fraction(0), fractions.Fraction(0))
            nonzero = 0
            for key, cl in reference.items():
                self.assertEqual(loop_onia._to_amplitude_space(flows[key], ampb, ampb, nborn),
                                 cl, (process, key))
                nonzero += any(c != zero for row in cl for c in row)
            self.assertTrue(nonzero, process)

    def test_triplet_polarisations(self):
        """A spin triplet has three J_z, a colour octet the norm 2."""
        me = self.matrix_element('u u~ > Jpsi(1|3S18) [virt=QCD]')
        info = loop_onia.onia_loop_info(me)
        self.assertEqual(info['jz'], [(-1,), (0,), (1,)])
        self.assertEqual(info['norm'], fractions.Fraction(2))

    def test_projected_colour_factors(self):
        """With the colour-singlet projector the s-channel gluon Born diagram
        of g g > etac(1|1S01) has no colour factor, and the loop colour basis
        is projected too."""
        me = self.matrix_element('g g > etac(1|1S01) [virt=QCD]')
        born = me.get_born_diagrams()
        self.assertEqual(len(born), 3)
        import madgraph.loop.loop_exporters as loop_exporters
        exporter = loop_exporters.LoopProcessOptimizedExporterFortranSA.__new__(
            loop_exporters.LoopProcessOptimizedExporterFortranSA)
        nborn = me.get_number_of_born_amplitudes()
        ampb = exporter.get_amp_to_jamp_map(me.get_born_color_amplitudes(), nborn)
        cm = color_amp.ColorMatrix(me.get('born_color_basis'))
        denom = cm.get_line_denominators()
        num = [cm.get_line_numerators(i, d) for i, d in enumerate(denom)]
        cfb = loop_onia.born_born_color_factors(ampb, num, denom)
        zero = (fractions.Fraction(0), fractions.Fraction(0))
        # the s-channel diagram (the three-gluon vertex) is the one without
        # colour factor; the two others have the same colour factor
        s_channel = [i for i, row in enumerate(cfb) if all(c == zero for c in row)]
        self.assertEqual(len(s_channel), 1)
        others = [i for i in range(nborn) if i not in s_channel]
        self.assertEqual(len(set(cfb[i][j] for i in others for j in others)), 1)
        # every colour structure of the loop basis carries the singlet projector
        for col_str in me.get('loop_color_basis').keys():
            self.assertTrue(col_str is not None)


class TestPwaveCoefficientCalls(unittest.TestCase):
    """The double-precision coefficient construction of a P-wave output:
    the dual loop vertices update the value and the derivative of the loop
    wavefunctions, the dual objects carry the names of the PW_DUAL module."""

    def test_calls(self):
        calls = ['# Coefficient construction for loop diagram with ID 4',
                 'CALL VVV1L2P0_1(PL(0,0),W(5),GC_4,ZERO,ZERO,PL(0,1),COEFS)\n'
                 'CALL ML5_0_UPDATE_WL_0_1(WL(1,0,1,0),4,COEFS,4,4,WL(1,0,1,1))',
                 'CALL ML5_0_CREATE_LOOP_COEFS(WL(1,0,1,2),2,4,1,2,1,92,H)']
        out = loop_onia.pwave_dual_names(loop_onia.pwave_coef_construction_calls(calls))
        self.assertEqual(out[0], calls[0])
        self.assertEqual(out[1].split('\n'), [
            'CALL VVV1L2P0_1(PWPL(0,0),PWW(5),GC_4,ZERO,ZERO,PWPL(0,1),COEFS)',
            'CALL ML5_0_PW_SPLIT_COEFS(COEFS,COEFS0,COEFS1)',
            'CALL ML5_0_UPDATE_WL_0_1(WL(1,0,1,0),4,COEFS0,4,4,WL(1,0,1,1))',
            'CALL ML5_0_UPDATE_WL_0_1(DWL(1,0,1,0),4,COEFS0,4,4,DWL(1,0,1,1))',
            'CALL ML5_0_UPDATE_WL_0_1(WL(1,0,1,0),4,COEFS1,4,4,TWL)',
            'CALL ML5_0_PW_ADD_WL(TWL,1,4,4,DWL(1,0,1,1))'])
        self.assertEqual(out[2],
            'CALL ML5_0_PW_CREATE_LOOP_COEFS(WL(1,0,1,2),DWL(1,0,1,2),2,4,1,2,1,92,H)')

    def test_two_pwave_calls(self):
        """Two P-wave states: the Leibniz rule over the four components (WL,
        DWL, DWL2, D2WL), nine updates per vertex."""
        calls = ['CALL ML5_0_UPDATE_WL_0_1(WL(1,0,1,0),4,COEFS,4,4,WL(1,0,1,1))',
                 'CALL ML5_0_CREATE_LOOP_COEFS(WL(1,0,1,2),2,4,1,2,1,92,H)']
        out = loop_onia.pwave_coef_construction_calls(calls, npwave=2)
        u = 'CALL ML5_0_UPDATE_WL_0_1(%s(1,0,1,0),4,%s,4,4,%s)'
        add = 'CALL ML5_0_PW_ADD_WL(TWL,1,4,4,%s(1,0,1,1))'
        self.assertEqual(out[0].split('\n'), [
            'CALL ML5_0_PW_SPLIT_COEFS2(COEFS,COEFS0,COEFS1,COEFS2,COEFS3)',
            u % ('D2WL', 'COEFS0', 'D2WL(1,0,1,1)'),
            u % ('DWL', 'COEFS2', 'TWL'), add % 'D2WL',
            u % ('DWL2', 'COEFS1', 'TWL'), add % 'D2WL',
            u % ('WL', 'COEFS3', 'TWL'), add % 'D2WL',
            u % ('DWL', 'COEFS0', 'DWL(1,0,1,1)'),
            u % ('WL', 'COEFS1', 'TWL'), add % 'DWL',
            u % ('DWL2', 'COEFS0', 'DWL2(1,0,1,1)'),
            u % ('WL', 'COEFS2', 'TWL'), add % 'DWL2',
            u % ('WL', 'COEFS0', 'WL(1,0,1,1)')])
        self.assertEqual(out[1], 'CALL ML5_0_PW_CREATE_LOOP_COEFS2(WL(1,0,1,2),DWL(1,0,1,2),'
                                 'DWL2(1,0,1,2),D2WL(1,0,1,2),2,4,1,2,1,92,H)')

    def test_two_pwave_loop_induced_calls(self):
        """A loop-induced process with two P-wave states: the closed loops keep
        their four components apart (PW2_LI_CREATE_LOOP_COEFS, without the
        colour and helicity arguments of amplitude reduction), in both
        precisions."""
        calls = ['CALL ML5_0_CREATE_LOOP_COEFS(WL(1,0,1,2),2,4,1,2,1)']
        out = loop_onia.pwave_coef_construction_calls(calls, npwave=2, loop_induced=True)
        self.assertEqual(out, ['CALL ML5_0_PW2_LI_CREATE_LOOP_COEFS(WL(1,0,1,2),'
                               'DWL(1,0,1,2),DWL2(1,0,1,2),D2WL(1,0,1,2),2,4,1,2,1)'])
        out = loop_onia.pwave_dual_names(loop_onia.pwave_coef_construction_calls(
            ['CALL MP_ML5_0_CREATE_LOOP_COEFS(WL(1,0,1,2),2,4,1,2,1)'], npwave=2,
            loop_induced=True), mp=True)
        self.assertEqual(out, ['CALL MP_ML5_0_PW2_LI_CREATE_LOOP_COEFS(WL(1,0,1,2),'
                               'DWL(1,0,1,2),DWL2(1,0,1,2),D2WL(1,0,1,2),2,4,1,2,1)'])

    def test_mp_calls(self):
        """The quadruple-precision calls: MP_ updaters, MPPW names."""
        calls = ['CALL MP_VVV1L2P0_1(PL(0,0),W(5),GC_4,ZERO,ZERO,PL(0,1),COEFS)\n'
                 'CALL MP_ML5_0_UPDATE_WL_0_1(WL(1,0,1,0),4,COEFS,4,4,WL(1,0,1,1))',
                 'CALL MP_ML5_0_CREATE_LOOP_COEFS(WL(1,0,1,2),2,4,1,2,1,92,H)',
                 'CALL MP_FFV1_0(W(4),W(3),W(5),GC_5,AMP(1))']
        out = loop_onia.pwave_dual_names(loop_onia.pwave_coef_construction_calls(calls),
                                         mp=True)
        self.assertEqual(out[0].split('\n'), [
            'CALL MP_VVV1L2P0_1(MPPWPL(0,0),MPPWW(5),GC_4,ZERO,ZERO,MPPWPL(0,1),COEFS)',
            'CALL MP_ML5_0_PW_SPLIT_COEFS(COEFS,COEFS0,COEFS1)',
            'CALL MP_ML5_0_UPDATE_WL_0_1(WL(1,0,1,0),4,COEFS0,4,4,WL(1,0,1,1))',
            'CALL MP_ML5_0_UPDATE_WL_0_1(DWL(1,0,1,0),4,COEFS0,4,4,DWL(1,0,1,1))',
            'CALL MP_ML5_0_UPDATE_WL_0_1(WL(1,0,1,0),4,COEFS1,4,4,TWL)',
            'CALL MP_ML5_0_PW_ADD_WL(TWL,1,4,4,DWL(1,0,1,1))'])
        self.assertEqual(out[1],
            'CALL MP_ML5_0_PW_CREATE_LOOP_COEFS(WL(1,0,1,2),DWL(1,0,1,2),2,4,1,2,1,92,H)')
        self.assertEqual(out[2], 'CALL MP_FFV1_0(MPPWW(4),MPPWW(3),MPPWW(5),GC_5,MPPWAMP(1))')

    def test_two_pwave_mp_calls(self):
        """Two P-wave states in quadruple precision: the MP_ routines of the
        four-component expansion (onia_loop.f)."""
        calls = ['CALL MP_ML5_0_UPDATE_WL_0_1(WL(1,0,1,0),4,COEFS,4,4,WL(1,0,1,1))',
                 'CALL MP_ML5_0_CREATE_LOOP_COEFS(WL(1,0,1,2),2,4,1,2,1,92,H)']
        out = loop_onia.pwave_dual_names(
            loop_onia.pwave_coef_construction_calls(calls, npwave=2), mp=True)
        lines = out[0].split('\n')
        self.assertEqual(len(lines), 15)
        self.assertEqual(lines[0], 'CALL MP_ML5_0_PW_SPLIT_COEFS2(COEFS,COEFS0,COEFS1,COEFS2,COEFS3)')
        self.assertEqual(lines[1],
                         'CALL MP_ML5_0_UPDATE_WL_0_1(D2WL(1,0,1,0),4,COEFS0,4,4,D2WL(1,0,1,1))')
        self.assertEqual(lines[3], 'CALL MP_ML5_0_PW_ADD_WL(TWL,1,4,4,D2WL(1,0,1,1))')
        self.assertEqual(lines[-1],
                         'CALL MP_ML5_0_UPDATE_WL_0_1(WL(1,0,1,0),4,COEFS0,4,4,WL(1,0,1,1))')
        self.assertEqual(out[1], 'CALL MP_ML5_0_PW_CREATE_LOOP_COEFS2(WL(1,0,1,2),DWL(1,0,1,2),'
                                 'DWL2(1,0,1,2),D2WL(1,0,1,2),2,4,1,2,1,92,H)')

    def test_mp_dual_modules(self):
        """The quadruple-precision dual numbers: one direction for one P-wave
        state (mp_dual_variables.f, also the source of the EP ones), both
        directions and the mixed derivative for two (mp_dual2_variables.f),
        with the same module and public names."""
        import madgraph.iolibs.export_v4 as export_v4
        template = os.path.join(mg_root, 'aloha', 'template_files')
        texts = {}
        for name in ('mp_dual_variables.f', 'mp_dual2_variables.f'):
            with open(os.path.join(template, name)) as stream:
                texts[name] = stream.read()
        one, two = texts['mp_dual_variables.f'], texts['mp_dual2_variables.f']
        self.assertIn('complex(kind=qp), dimension(0:1) :: comp', one)
        self.assertIn('complex(kind=qp), dimension(0:3) :: comp', two)
        public = lambda text: [l.strip() for l in text.splitlines()
                               if l.strip().startswith('public ::')]
        self.assertEqual(public(one), public(two))
        for text in (one, two):
            self.assertTrue(text.startswith('      module mp_dual_variables\n'))
        for npwave, name in ((1, 'mp_dual_variables.f'), (2, 'mp_dual2_variables.f')):
            tmp = tempfile.mkdtemp()
            try:
                export_v4.ProcessExporterFortran.write_loop_dual_aloha_functions(tmp, npwave)
                with open(os.path.join(tmp, 'mp_dual_variables.f')) as stream:
                    self.assertEqual(stream.read(), texts[name])
                with open(os.path.join(tmp, 'dual_opts.inc')) as stream:
                    self.assertIn('PARAMETER (NPWAVE=%d)' % npwave, stream.read())
            finally:
                shutil.rmtree(tmp)

    def test_masses_stay_plain_in_dual_routines(self):
        """The loop routines of a P-wave output take plain masses: real
        outside the complex-mass scheme, complex in it. Declared dual there,
        they read their derivative from the memory after the argument: wrong
        poles with a stable return code."""
        import aloha
        import aloha.create_aloha as create_aloha
        import madgraph.various.misc as misc

        def routines(cms):
            @misc.set_global(loop=True, unitary=False, mp=True, cms=cms, dual=1, npwave=(1,))
            def write(path):
                model = create_aloha.AbstractALOHAModel('sm')
                model.compute_subset([(('FFV1',), ('L1',), 2)])
                model.write(path, 'Fortran')
            tmp, old_mp_dual = tempfile.mkdtemp(), aloha.mp_dual
            aloha.mp_dual = True
            try:
                write(tmp)
                for name in ('FFV1L1_2.f', 'MP_FFV1L1_2.f'):
                    with open(os.path.join(tmp, name)) as stream:
                        yield re.sub(' +', ' ', stream.read().upper())
            finally:
                aloha.mp_dual = old_mp_dual
                shutil.rmtree(tmp)
        for cms, (real, real16) in ((False, ('REAL*8', 'REAL*16')), (True, ('COMPLEX*16', 'COMPLEX*32'))):
            dp, mp = routines(cms)
            self.assertIn(' %s M2\n' % real, dp)
            self.assertIn(' %s M2\n' % real16, mp)
            self.assertIn(' TYPE(DUAL) P2(0:3)\n', dp)
            self.assertIn(' TYPE(MP_DUAL) P2(0:3)\n', mp)

    def test_unknown_updater_is_refused(self):
        self.assertRaises(loop_onia.OniaLoopError, loop_onia.pwave_coef_construction_calls,
                          ['CALL ML5_0_DP_TERMINAL_WL_1_1(WL(1,0,1,1),4,COEFS,4,4,'
                           'WL(1,0,1,2),WL_ENTRY_INEXACT)'])

    def test_dual_names(self):
        self.assertEqual(loop_onia.pwave_dual_names(
            ['CALL FFV1_0(W(4),W(3),W(5),GC_5,AMP(1))',
             'AMPL(2,86)=AMPL(2,86)*(6.0D0*UVWFCT_G_0_1EPS)',
             'CALL ML5_0_UPDATE_WL_1_1(WL(1,0,1,2),4,COEFS0,4,4,DWL(1,0,1,3))']),
            ['CALL FFV1_0(PWW(4),PWW(3),PWW(5),GC_5,PWAMP(1))',
             'PWAMPL(2,86)=PWAMPL(2,86)*(6.0D0*UVWFCT_G_0_1EPS)',
             'CALL ML5_0_UPDATE_WL_1_1(WL(1,0,1,2),4,COEFS0,4,4,DWL(1,0,1,3))'])


    def test_offshell_leg_mass(self):
        """The mass of an off-shell leg (z*) next to a P-wave bound state is a
        real number, the value of its dual momentum: SQRT of a dual number did
        not compile."""
        call = ('CALL VXXXXX(P(0,5),SQRT(P(0,5)**2-P(1,5)**2-P(2,5)**2-P(3,5)**2),'
                'NHEL(5),+1,W(5))')
        value = 'SQRT(%s)' % '-'.join('DBLE(P(%d,5)%%COMP(0))**2' % mu for mu in range(4))
        self.assertEqual(loop_onia.pwave_dual_names([call]),
                         ['CALL VXXXXX(P(0,5),%s,NHEL(5),+1,PWW(5))' % value])
        value = 'SQRT(%s)' % '-'.join('REAL(P(%d,5)%%COMP(0),KIND=16)**2' % mu for mu in range(4))
        self.assertEqual(loop_onia.pwave_dual_names([call], mp=True),
                         ['CALL VXXXXX(P(0,5),%s,NHEL(5),+1,MPPWW(5))' % value])
        on_shell = 'CALL VXXXXX(P(0,5),MDL_MZ,NHEL(5),+1,W(5))'
        self.assertEqual(loop_onia.pwave_dual_names([on_shell]),
                         [on_shell.replace('W(5)', 'PWW(5)')])


class TestBornBornColourFactors(unittest.TestCase):
    """born_born_color_factors on a toy colour decomposition."""

    def test_toy(self):
        F = fractions.Fraction
        # two colour flows, matrix [[2, 1/2], [1/2, 2]] (numerators over
        # denominators per line), amplitude 0 in flow 0 with 1, amplitude 1
        # in flow 0 with i and in flow 1 with -1
        num = [[4, 1], [1, 4]]
        den = [2, 2]
        ampb = [[(0, (F(1), False))], [(0, (F(1), True)), (1, (F(-1), False))]]
        cfb = loop_onia.born_born_color_factors(ampb, num, den)
        self.assertEqual(cfb[0][0], (F(2), F(0)))
        # conj(1) * (2 * i + 1/2 * (-1))
        self.assertEqual(cfb[0][1], (F(-1, 2), F(2)))
        self.assertEqual(cfb[1][0], (F(-1, 2), F(-2)))
        # |i|^2 * 2 + 1 * 2 + conj(i)*(-1)*1/2 + (-1)*i*1/2 = 4
        self.assertEqual(cfb[1][1], (F(4), F(0)))


class TestLeptoniumPwave(unittest.TestCase):
    """A P-wave leptonium in a QCD virtual: its constituents have no colour,
    so it has no soft current and no colour links."""

    def test_no_soft_current(self):
        import madgraph.loop.loop_exporters as loop_exporters
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('import model loop_sm_onia-lepton_masses', printcmd=False)
        cmd.exec_cmd('generate u u~ > Ps(2|3P1) [virt=QCD]', printcmd=False)
        me = loop_helas_objects.LoopHelasProcess(
            cmd._curr_amps, optimized_output=True).get_matrix_elements()[0]
        info = loop_onia.onia_loop_info(me)
        exporter = loop_exporters.LoopProcessOptimizedExporterFortranSA.__new__(
            loop_exporters.LoopProcessOptimizedExporterFortranSA)
        self.assertEqual((info['ipwave'], info['onia'][0]['L']), (1, 1))
        self.assertEqual(loop_onia.pwave_soft_current(me, info, exporter.get_amp_to_jamp_map), [])
        # the only coloured legs are the two quarks, which annihilate
        links = loop_onia.flow_color_links(me, info)
        self.assertEqual(sorted(links), [(1, 2), (2, 1)])
        self.assertTrue(links[(1, 2)])


class TestFortranData(unittest.TestCase):
    """fortran_data: one DATA statement for a small array, one per column for
    a large one."""

    def test_small_array(self):
        self.assertEqual(loop_onia.fortran_data('A', ['1', '2', '3', '4'], (2, 2)),
                         ['DATA A/1,2,3,4/'])

    def test_large_array(self):
        limit = loop_onia.DATA_COLUMN_LIMIT
        try:
            loop_onia.DATA_COLUMN_LIMIT = 4
            values = ['%d' % v for v in range(1, 13)]
            self.assertEqual(loop_onia.fortran_data('A', iter(values), (2, 3, 2)),
                             ['DATA A(1:2,1,1)/1,2/', 'DATA A(1:2,2,1)/3,4/',
                              'DATA A(1:2,3,1)/5,6/', 'DATA A(1:2,1,2)/7,8/',
                              'DATA A(1:2,2,2)/9,10/', 'DATA A(1:2,3,2)/11,12/'])
            self.assertRaises(loop_onia.OniaLoopError, loop_onia.fortran_data,
                              'A', values[:-1], (2, 3, 2))
            self.assertRaises(loop_onia.OniaLoopError, loop_onia.fortran_data,
                              'A', values + ['13'], (2, 3, 2))
        finally:
            loop_onia.DATA_COLUMN_LIMIT = limit


import madgraph.loop.loop_exporters as loop_exporters
import madgraph.various.banner as banner_mod


class TestOniaMadLoopDefaults(unittest.TestCase):
    """MadLoopParams.dat defaults of outputs with bound states: TIRust alone
    (the other libraries are not reliable at threshold) and no helicity
    filter, unless the user set them."""

    class Exporter(object):
        def __init__(self, available):
            self.tir_available_dict = available

    def card(self):
        return banner_mod.MadLoopParam(os.path.join(
            mg_root, 'Template', 'loop_material', 'StandAlone', 'Cards',
            'MadLoopParams.dat'))

    def apply(self, available, card):
        exporter = self.Exporter(available)
        cls = loop_exporters.LoopProcessExporterFortranSA
        exporter.set_onia_reduction_library = \
            cls.set_onia_reduction_library.__get__(exporter)
        return cls.set_onia_madloop_defaults(exporter, card)

    def test_tirust_alone(self):
        card = self.card()
        self.apply({'tirust': True, 'iregi': True, 'collier': True}, card)
        self.assertEqual(str(card['MLReductionLib']), '9')
        self.assertEqual(card['HelicityFilterLevel'], 0)

    def test_without_tirust(self):
        card = self.card()
        before = card['MLReductionLib']
        self.apply({'tirust': False, 'iregi': True}, card)
        self.assertEqual(card['MLReductionLib'], before)
        self.assertEqual(card['HelicityFilterLevel'], 0)

    def test_user_choice_is_kept(self):
        card = self.card()
        card.set('MLReductionLib', '7', user=True)
        card.set('HelicityFilterLevel', 2, user=True)
        self.apply({'tirust': True}, card)
        self.assertEqual(str(card['MLReductionLib']), '7')
        self.assertEqual(card['HelicityFilterLevel'], 2)

    def card_defaults(self, has_onia, has_loop_induced):
        """The card after LoopProcessExporterFortranSA.set_madloop_card_defaults."""
        exporter = self.Exporter({'tirust': True, 'collier': True})
        exporter.has_onia = has_onia
        exporter.has_loop_induced = has_loop_induced
        cls = loop_exporters.LoopProcessExporterFortranSA
        for name in ('set_onia_reduction_library', 'set_onia_madloop_defaults',
                     'set_default_reduction_library'):
            setattr(exporter, name, getattr(cls, name).__get__(exporter))
        card = self.card()
        cls.set_madloop_card_defaults(exporter, card)
        return card

    def test_loop_induced_with_bound_states(self):
        """Loop-induced outputs with bound states keep TIRust and the IR poles:
        the COLLIER default of loop-induced processes (7|6|1, no poles) came
        after the bound-state defaults and replaced them."""
        card = self.card_defaults(True, True)
        self.assertEqual(str(card['MLReductionLib']), '9')
        self.assertEqual(card['HelicityFilterLevel'], 0)
        self.assertIs(card['COLLIERComputeIRpoles'], True)
        # ordinary loop-induced processes keep COLLIER
        card = self.card_defaults(False, True)
        self.assertEqual(str(card['MLReductionLib']), '7|6|1')
        self.assertIs(card['COLLIERComputeIRpoles'], False)


    def test_extended_precision_default(self):
        # off by default (#PWaveExtendedPrecision, onia_ep.py)
        self.assertIs(self.card()['PWaveExtendedPrecision'], False)


import madgraph.loop.onia_ep as onia_ep


class TestOniaExtendedPrecision(unittest.TestCase):
    """The extended-precision (EP) code of a P-wave output, derived from its
    quadruple-precision (MP) code (madgraph/loop/onia_ep.py)."""

    MIXED = '\n'.join([
        '      SUBROUTINE ML5_0_ONIA_PREPARE(P)',
        '      REAL*8 P(0:3,5)',
        '      END',
        'C     The MP version',
        '      SUBROUTINE ML5_0_MP_ONIA_PREPARE(P)',
        '      USE ML5_0_PW_DUAL, ONLY: MPPWAMP, ML5_0_PW_DUAL_INIT',
        '      IMPLICIT NONE',
        '      REAL*16 P(0:3,5), X',
        '      COMPLEX*32 C',
        "      INCLUDE 'mp_coupl.inc'",
        '      COMMON/ML5_0_MP_PW_EPS/C',
        '      X=1.0E0_16+REAL(C,KIND=16)+1.0E',
        '     $ -8_16',
        '      CALL MP_UPDATE_AS_PARAM()',
        '      CALL ML5_0_MP_ONIA_CG(1,X)',
        '      END',
        '      REAL*16 FUNCTION ML5_0_MP_MDOT(P1,P2)',
        '      REAL*16 P1(0:3),P2(0:3)',
        '      ML5_0_MP_MDOT=P1(0)*P2(0)',
        '      CONTAINS',
        '      ELEMENTAL LOGICAL FUNCTION FINITE(X)',
        '      REAL*16, INTENT(IN) :: X',
        '      FINITE=X.EQ.X',
        '      END FUNCTION',
        '      END',
        '      SUBROUTINE ML5_0_MP_TIRUST_LOOP(N)',
        '      END',
        '      SUBROUTINE MP_ML5_0_UPDATE_WL_0_1(A)',
        '      COMPLEX*32 A',
        '      A=(0Q0,1Q0)',
        '      END'])

    def test_renaming(self):
        text = onia_ep.to_ep('      CALL ML5_0_MP_ONIA_CG(1,MPPWW,mp_dual,SET_MP_PS)\n'
                             '      X=1.0E0_16+REAL(Y,KIND=16)*2Q0\n'
                             '      REAL*16 MP__ZERO\n      COMPLEX*32 COUP\n'
                             '      Z=qcmplx(1)+qreal(2)\n'
                             '      CALL MP_UPDATE_AS_PARAM()\n', 'ML5_0_')
        self.assertEqual(text,
                         '      CALL ML5_0_EP_ONIA_CG(1,EPPWW,ep_dual,SET_EP_PS)\n'
                         '      X=1.0E0_EPK+REAL(Y,KIND=EPK)*2E0_EPK\n'
                         '      REAL(EPK) EP__ZERO\n      COMPLEX(EPK) COUP\n'
                         '      Z=ecmplx(1)+ereal(2)\n'
                         '      CALL ML5_0_EP_UPDATE_AS_PARAM()\n')
        # names that only contain MP, and DP names, are kept
        same = '      CALL ML5_0_COMPUTE_ACCURACY(COMP_X,DP_AMP,ML5_0_MPLOOPNUM)\n'
        self.assertEqual(onia_ep.to_ep(same), same)

    def test_mp_units(self):
        # the MP routines with an EP version: not the DP ones, nor TIRust's
        # (the template has its own EP routines); internal procedures stay
        # with their host
        names = [name for name, _ in onia_ep.mp_units(self.MIXED)]
        self.assertEqual(names, ['ML5_0_MP_ONIA_PREPARE', 'ML5_0_MP_MDOT',
                                 'MP_ML5_0_UPDATE_WL_0_1'])
        units = dict(onia_ep.mp_units(self.MIXED))
        self.assertTrue(units['ML5_0_MP_ONIA_PREPARE'].startswith('C     The MP version\n'))
        self.assertTrue(units['ML5_0_MP_MDOT'].endswith('      END FUNCTION\n      END'))

    def test_ep_source(self):
        text = '\n'.join(unit for _, unit in onia_ep.mp_units(self.MIXED))
        ep = onia_ep.ep_source(text, 'test', 'ML5_0_')
        lines = ep.split('\n')
        # the kind module in each top-level unit, not in internal procedures
        self.assertEqual(lines.count('      USE EP_PRECISION'), 3)
        self.assertEqual(lines[lines.index('      SUBROUTINE ML5_0_EP_ONIA_PREPARE(P)') + 1],
                         '      USE EP_PRECISION')
        self.assertEqual(lines[lines.index('      REAL(EPK) FUNCTION ML5_0_EP_MDOT(P1,P2)') + 1],
                         '      USE EP_PRECISION')
        self.assertIn('      USE ML5_0_PW_DUAL, ONLY: EPPWAMP, ML5_0_PW_DUAL_INIT', lines)
        self.assertIn("      INCLUDE 'ep_coupl.inc'", lines)
        self.assertIn('      COMMON/ML5_0_EP_PW_EPS/C', lines)
        self.assertIn('     $ -8_EPK', lines)
        self.assertIn('      A=(0E0_EPK,1E0_EPK)', lines)
        self.assertIn('      CALL ML5_0_EP_UPDATE_AS_PARAM()', lines)

    def test_leftover_is_refused(self):
        # a construct the renaming misses: an integer literal of kind 16
        self.assertRaises(onia_ep.OniaEPError, onia_ep.ep_source,
                          '      SUBROUTINE MP_X()\n      I=1_16\n      END\n', 'test')
        # comments and strings are not checked
        onia_ep.check_ep("C     REAL*16\n      WRITE(*,*) 'MP_X'\n", 'test')

    def test_aloha_object(self):
        import madgraph.iolibs.export_v4 as export_v4
        text = onia_ep.ep_aloha_object(export_v4.ProcessExporterFortran.LOOP_DUAL_ALOHA_OBJECT)
        self.assertIn('      use mp_dual_variables\n      use ep_dual_variables\n', text)
        for name in ('EP_ALOHA', 'EP_ALOHA2D'):
            self.assertIn('TYPE %s\n' % name, text)
            self.assertIn('END TYPE %s\n' % name, text)
        self.assertEqual(text.count('type(EP_Dual)'), 4)
        self.assertTrue(text.rstrip().endswith('end module ALOHA_OBJECT'))

    def test_dual_variables(self):
        path = os.path.join(mg_root, 'aloha', 'template_files', 'mp_dual_variables.f')
        with open(path) as stream:
            text = onia_ep.ep_dual_variables(stream.read())
        self.assertTrue(text.startswith(onia_ep.KIND_MODULE))
        self.assertIn('      module ep_dual_variables\n      use ep_precision, only: epk\n', text)
        self.assertIn('      integer, parameter :: qp = epk\n', text)
        self.assertIn('public :: size, ecmplx, ereal', text)
        self.assertNotIn('mp_', text.lower().replace('mp_dual_variables', ''))

    def test_aloha_functions(self):
        # the EP external wavefunctions, from the MP ones of the template
        path = os.path.join(mg_root, 'aloha', 'template_files', 'aloha_functions_mp_dual.f')
        with open(path) as stream:
            ep = onia_ep.ep_source(stream.read(), 'aloha_functions_mp_dual.f')
        for name in ('ixxxxx', 'oxxxxx', 'vxxxxx'):
            self.assertIn('      subroutine ep_%s(' % name, ep)

    def test_tirust_without_extended_inputs(self):
        self.assertFalse(onia_ep.tirust_supports_extended_inputs(''))
        tmp = tempfile.mkdtemp()
        try:
            self.assertFalse(onia_ep.tirust_supports_extended_inputs(tmp))
        finally:
            shutil.rmtree(tmp)

    def test_subprocesses_makefile(self):
        path = os.path.join(mg_root, 'Template', 'loop_material', 'StandAlone',
                            'SubProcesses', 'makefile')
        tmp = tempfile.mkdtemp()
        try:
            target = os.path.join(tmp, 'makefile')
            shutil.copy(path, target)
            onia_ep.patch_subprocesses_makefile(target)
            with open(target) as stream:
                text = stream.read()
            self.assertIn('$(wildcard ep_*.f)', text)
            self.assertIn('$(wildcard $(LOOP_PREFIX)*/ep_*.f)', text)
            self.assertIn('ep_polynomial.o : polynomial.o\n', text)
            # once only
            onia_ep.patch_subprocesses_makefile(target)
            with open(target) as stream:
                self.assertEqual(stream.read(), text)
        finally:
            shutil.rmtree(tmp)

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
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################

"""Restrictions on the propagators (/ b, $$ b, g q > b > z q) with flavor
grouping: the diagrams carry the merged particle (81), never one of its members,
and the restriction then depends on the flavors of the external legs."""

from __future__ import absolute_import

import json
import logging
import json
import os
import re
import shutil
import tempfile
import unittest
import unittest.mock as mock

import madgraph
import madgraph.core.base_objects as base_objects
import madgraph.core.diagram_generation as diagram_generation
import madgraph.core.helas_objects as helas_objects
import madgraph.interface.master_interface as Cmd
import madgraph.iolibs.crossing_table as crossing_table
import madgraph.iolibs.export_v4 as export_v4
import madgraph.various.lhe_parser as lhe_parser
import madgraph.various.misc as misc
import madgraph.various.process_checks as process_checks

pjoin = os.path.join


class FlavorRestrictionCase(unittest.TestCase):
    """Generate a request with and without flavor grouping"""

    model = 'sm-no_b_mass'
    definitions = ('define q = u d s c b', 'define qx = u~ d~ s~ c~ b~',
                   'define p = g u d s c b u~ d~ s~ c~ b~', 'define j = p',
                   'define bb = b b~', 'define ub = u b')

    # {grouping: interface}, shared by the tests: the model import is slow
    cmds = {}

    def setUp(self):
        self.addCleanup(logging.disable, logging.root.manager.disable)
        logging.disable(logging.CRITICAL)

    def get_cmd(self, grouping):
        if grouping not in self.cmds:
            cmd = Cmd.MasterCmd()
            cmd.exec_cmd('set apply_flavor_grouping %s --no_save' % grouping,
                         precmd=False, printcmd=False)
            cmd.exec_cmd('import model %s' % self.model, precmd=False,
                         printcmd=False)
            for line in self.definitions:
                cmd.exec_cmd(line, precmd=False, printcmd=False)
            self.cmds[grouping] = cmd
        return self.cmds[grouping]

    def generate(self, lines, grouping=True):
        cmd = self.get_cmd(grouping)
        for line in lines:
            # not onecmd: the errors have to come here
            cmd.exec_cmd(line, precmd=False, printcmd=False, errorhandling=False)
        return cmd._curr_amps

    def content(self, lines, grouping):
        """{physical process: number of diagrams}, crossed processes included"""
        # recorded crossings are not amplitudes: ask for all of them
        lines = [line + ' --no_crossing' for line in lines]
        amplitudes = self.generate(lines, grouping)
        merged = self.get_cmd(grouping)._curr_model.get('merged_particles')
        self.assertEqual(bool(merged), grouping)
        out = {}
        for me in helas_objects.HelasMultiProcess(amplitudes).\
                                                      get('matrix_elements'):
            ninitial = me.get_nexternal_ninitial()[1]
            flavors, pdgs = me.get_external_flavors(return_pdgs=True)
            me.compute_flavor_masks()
            found = []
            for i, flavor in enumerate(flavors):
                ndiag = sum(diag.get('flavor_mask') >> i & 1
                            for diag in me.get('diagrams'))
                for process in me.get_flavor_row_processes() if merged else \
                                                         me.get('processes'):
                    ids = [leg.get('id') for leg in
                           process.get_legs_with_decays()]
                    row = [(1 if i > 0 else -1) * abs(f) if abs(i) in merged
                           else i for i, f in zip(ids, flavor)]
                    found.append(((tuple(sorted(row[:ninitial])),
                                   tuple(sorted(row[ninitial:]))), ndiag))
            for key, ndiag in set(found):
                self.assertNotIn(key, out, 'process in two matrix elements')
                out[key] = ndiag
        return out

    def assertSameContent(self, *lines):
        """The same processes with the same number of diagrams with and without
        flavor grouping. Returns them."""
        grouped = self.content(lines, True)
        self.assertEqual(grouped, self.content(lines, False))
        self.assertTrue(grouped)
        return grouped


class TestFlavorRestrictions(FlavorRestrictionCase):
    """Processes and diagrams of a request with a restriction"""

    def test_forbidden_member(self):
        """g q > z q / b has no b process"""
        content = self.assertSameContent('generate g q > z q / b')
        self.assertEqual(content, dict((((pdg, 21), (pdg, 23)), 2)
                                       for pdg in (1, 2, 3, 4)))

    def test_forbidden_member_s_channel(self):
        """g q > z q g $$ b removes diagrams of the b process only"""
        content = self.assertSameContent('generate g q > z q g $$ b')
        self.assertEqual(content, dict((((pdg, 21), (pdg, 21, 23)),
                                        3 if pdg == 5 else 8)
                                       for pdg in (1, 2, 3, 4, 5)))

    def test_forbidden_member_beams(self):
        """p p > z j / b"""
        content = self.assertSameContent('generate p p > z j / b')
        self.assertFalse([row for row in content if 5 in row[0] or -5 in row[0]])
        self.assertEqual(len(content), 12)

    def test_forbidden_member_both_beams(self):
        """The other quark line may be the forbidden one: q b > z q b / b keeps
        the emission from q. No beam order is lost."""
        content = self.assertSameContent('generate q q > z q q / b')
        self.assertEqual(content[((1, 5), (1, 5, 23))], 2)
        self.assertEqual(content[((1, 1), (1, 1, 23))], 8)
        self.assertNotIn(((5, 5), (5, 5, 23)), content)
        # one amplitude stands for d s and s d, which the outputs only restore
        # for beams with the same flavors
        for amplitude in self.generate(['generate q q > z q q / b']):
            beams = [leg.get('flavor') for leg in
                     amplitude.get('process').get('legs')[:2]]
            self.assertEqual(sorted(beams[0]), sorted(beams[1]))

    def test_w_flavor_change(self):
        """The propagator is not a flavor of the external legs everywhere"""
        self.assertSameContent('generate p p > w+ j / d')
        self.assertSameContent('generate q qx > w+ q qx / u')

    def test_two_members(self):
        self.assertSameContent('generate g q > z q / u d')

    def test_leptons(self):
        self.assertSameContent('generate e+ e- > l+ l- a / mu-')
        self.assertSameContent('generate q qx > e+ e- a $$ e-')

    def test_decay_chain(self):
        """Restrictions in the production and in a decay"""
        self.assertSameContent('generate g q > z q / b, z > e+ e-')
        self.assertSameContent('generate q qx > z g, z > q qx g / b')

    def test_split_decay(self):
        """A decay whose flavors have different diagrams is several matrix
        elements with the same merged particles: all of them are used"""
        content = self.assertSameContent(
            'generate e+ e- > z h, z > q qx g $$ b')
        self.assertEqual(len(content), 5)
        content = self.assertSameContent(
            'generate u d~ > w+ g, w+ > l+ vl a / e-')
        self.assertEqual(sorted(content.values()), [2, 4])
        self.assertSameContent(
            'generate g g > t t~, (t > b w+, w+ > q qx g / u)')
        self.assertSameContent('generate g q > z q g $$ b, z > q qx g / u')

    def test_decay_of_split_production(self):
        """The parts of a split production which have the same diagrams are
        combined in one matrix element: each gets its decays once"""
        for request in ('generate p p > w+ j j / d, w+ > l+ vl',
                        'generate q qx > w+ q qx / u, w+ > l+ vl',
                        'generate q qx > w- q qx $$ b / s, w- > l- vl~'):
            self.assertSameContent(request)
            combined = [me for me in helas_objects.HelasMultiProcess(
                            self.generate([request])).get('matrix_elements')
                        if len(me.get('processes')) > 1]
            self.assertTrue(combined, request)
            for me in combined:
                self.assertEqual([len(process.get('decay_chains'))
                                  for process in me.get('processes')],
                                 [1] * len(me.get('processes')))

    def test_two_decay_definitions(self):
        """Decays with the same merged particles and other flavors"""
        content = self.assertSameContent(
            'generate u d~ > w+ g, w+ > e+ ve a, w+ > mu+ vm a')
        self.assertEqual(len(content), 2)
        self.assertSameContent('generate e+ e- > z z, z > u u~, z > d d~')
        # the flavors of the second definition are in the first one
        content = self.assertSameContent(
            'generate u d~ > w+ g, w+ > l+ vl, w+ > mu+ vm')
        self.assertEqual(len(content), 2)
        # and the reverse
        for request in ('generate u d~ > w+ g, w+ > e+ ve, w+ > l+ vl',
                        'generate u u~ > z g, z > b b~, z > d d~, z > q qx',
                        'generate g g > t t~, (t > b w+, w+ > e+ ve), '
                        '(t > b w+, w+ > l+ vl)'):
            self.assertSameContent(request)
            matrix_elements = helas_objects.HelasMultiProcess(
                self.generate([request])).get('matrix_elements')
            self.assertEqual([len(me.get('processes'))
                              for me in matrix_elements], [1])

    def test_overlapping_decay_definitions(self):
        """Decays with some flavors in common would be counted twice"""
        self.generate(['define qa = u d', 'define qax = u~ d~',
                       'define qb = d s', 'define qbx = d~ s~'])
        for decays in (
                # d in both
                'z > qa qax, z > qb qbx',
                # u and c in the first one, d and s in the second one, b in both
                'z > q qx g / u, z > q qx g / d',
                # the decay to e+ e- is not the one of the second definition
                'z > e+{L} e-{R}, z > l+ l-',
                'z > l+ l- a / e-, z > l+ l- a'):
            self.generate(['generate u u~ > z g, ' + decays])
            self.assertRaisesRegex(
                madgraph.InvalidCmd, 'flavors in common',
                helas_objects.HelasMultiProcess, self.get_cmd(True)._curr_amps)

    def test_quarks_and_antiquarks_together(self):
        """With bb = b b~, z b b~ is both in _quark[b] _quark~ and in
        _quark~[b~] _quark: it is kept once, with and without a restriction"""
        for request in ('generate p p > z bb j / u',
                        'generate q qx > z bb j / b',
                        'generate p p > bb j j'):
            self.assertSameContent(request)

    def test_common_flavors_recorded_crossings(self):
        """The same with crossed processes recorded on the amplitudes: none is
        lost and none is given twice"""
        self.generate(['generate p p > bb j j'])
        served = []
        for amplitude in self.get_cmd(True)._curr_amps:
            crossed = [diagram_generation.MultiProcess.cross_amplitude(
                amplitude, *record) for record in
                amplitude.get('crossed_processes')]
            for amp in [amplitude] + crossed:
                keys = misc.OrderedSet()
                amp.split_by_flavor_restrictions(keys)
                served.extend(keys)
        self.assertEqual(len(served), len(frozenset(served)))
        # the beams are read as outgoing
        found = frozenset(
            (tuple(sorted(pdg if pdg == 21 else -pdg for pdg, _ in beams)),
             tuple(pdg for pdg, _ in final)) for beams, final in served)
        self.assertEqual(found, frozenset(
            self.content(['generate p p > bb j j'], False)))

    def test_wrong_leg_flavors(self):
        """The flavor of an incoming leg is the one of the outgoing particle.
        With another sign no assignment matches: this must not remove the
        restriction silently."""
        model = self.get_cmd(True)._curr_model
        def amplitude(flavor):
            self.get_cmd(True)
            return diagram_generation.Amplitude(base_objects.Process({
                'legs': base_objects.LegList([
                    base_objects.Leg({'id': 21, 'state': False}),
                    base_objects.Leg({'id': 81, 'state': False,
                                      'flavor': [flavor]}),
                    base_objects.Leg({'id': 23, 'state': True}),
                    base_objects.Leg({'id': 21, 'state': True}),
                    base_objects.Leg({'id': 81, 'state': True,
                                      'flavor': [5]})]),
                'model': model, 'orders': {'QED': 1},
                'forbidden_s_channels': [5]}))
        self.assertEqual(len(amplitude(-5).get('diagrams')), 3)
        self.assertRaisesRegex(madgraph.MadGraph5Error, 'flavors', amplitude, 5)
        # no diagram at all for these flavors: d g > z g b
        self.assertEqual(len(amplitude(-1).get('diagrams')), 0)

    def test_required_s_channel(self):
        """g q > b > z q is the b process only"""
        content = self.assertSameContent('generate g q > b > z q')
        self.assertEqual(content, {((5, 21), (5, 23)): 1})

    def test_whole_group(self):
        """All the members forbidden: one amplitude, without quark lines"""
        self.assertSameContent('generate g q > z q g $$ q')
        self.assertEqual(len(self.generate(['generate g q > z q g $$ q'])), 1)
        self.assertRaises(diagram_generation.NoDiagramException,
                          self.generate, ['generate g q > z q / q'])

    def test_unrelated_restriction(self):
        """Nothing is split for a particle that is not in the diagrams, or is
        not merged"""
        for restriction in ('/ ve', '/ a', '$$ z', '/ e-'):
            amplitudes = self.generate(['generate g q > z q g ' + restriction])
            self.assertEqual(len(amplitudes), 1)
            for leg in amplitudes[0].get('process').get('legs'):
                self.assertFalse(leg.get('flavor'))

    def test_recorded_crossings(self):
        """Without --no_crossing the crossed processes are recorded on a base:
        they must not be lost, nor keep the diagrams of the base"""
        amplitudes = self.generate(['generate p p > z j / b'])
        legs = [tuple(leg.get('id') for leg in amp.get('process').get('legs'))
                for amp in amplitudes]
        self.assertEqual(sorted(legs), sorted([
            (21, 81, 23, 81), (21, -81, 23, -81), (81, -81, 23, 21)]))
        for amp in amplitudes:
            self.assertFalse(amp.get('crossed_processes'))
            self.assertTrue(amp.get('has_mirror_process'))
            for leg in amp.get('process').get('legs'):
                if abs(leg.get('id')) == 81:
                    self.assertEqual(sorted(map(abs, leg.get('flavor'))),
                                     [1, 2, 3, 4])

    def test_single_amplitude(self):
        """Amplitude(process), without a MultiProcess"""
        process = self.generate(['generate g q > z q / b'])[0].get('process')
        legs = base_objects.LegList([
            base_objects.Leg({'id': leg.get('id'), 'state': leg.get('state')})
            for leg in process.get('legs')])
        def amplitude(**restriction):
            return diagram_generation.Amplitude(base_objects.Process(dict(
                legs=legs, model=process.get('model'), **restriction)))
        amp = amplitude(forbidden_particles=[5])
        self.assertEqual(len(amp.get('diagrams')), 2)
        self.assertEqual(sorted(amp.get('process').get('legs')[1].get('flavor')),
                         [-4, -3, -2, -1])
        # two sets of diagrams are not one amplitude
        self.assertRaises(madgraph.InvalidCmd, lambda: amplitude(
            forbidden_s_channels=[5]).get('diagrams'))

    def test_duplicate(self):
        """Two definitions with flavors in common are refused, the parts of
        one definition are not"""
        self.generate(['generate q qx > w+ q qx / u'])
        for lines in (['generate g g > z q qx / u', 'add process g g > z q qx / b'],
                      ['generate g g > z q qx', 'add process g g > z q qx / b'],
                      ['generate g g > z q qx / b', 'add process g g > z q qx']):
            self.assertRaisesRegex(madgraph.InvalidCmd, 'Duplicate process',
                                   self.generate, lines)

    def test_duplicate_leaves_nothing(self):
        """A refused 'add process' is removed completely: the subprocesses
        before the refused one used to stay, and to be in the output"""
        cmd = self.get_cmd(True)
        self.generate(['generate q q > z q q / u @1'])
        amplitudes = list(cmd._curr_amps)
        names = [amp.get('process').shell_string() for amp in amplitudes]
        self.assertRaisesRegex(madgraph.InvalidCmd, 'Duplicate process',
                               self.generate, ['add process p p > z j j / b @1'])
        self.assertEqual(len(cmd._curr_amps), len(amplitudes))
        self.assertTrue(all(amp is old for amp, old in
                            zip(cmd._curr_amps, amplitudes)))
        self.assertEqual(names, [amp.get('process').shell_string()
                                 for amp in cmd._curr_amps])
        self.assertEqual(len(cmd._curr_proc_defs), 1)
        # the session can go on
        self.generate(['add process g g > z q qx / b @1'])
        self.assertGreater(len(cmd._curr_amps), len(amplitudes))

    def test_interference_refused(self):
        """No silent answer for the interference processes"""
        self.assertRaisesRegex(
            madgraph.InvalidCmd, 'apply_flavor_grouping False', self.generate,
            ['generate g q > z q / b [treextree] g q > z q'])


class TestFlavorRestrictionChecks(FlavorRestrictionCase):
    """Codes that look a matrix element up from its (merged) particles"""

    def get_process(self, line):
        """The process definition of a line"""
        return self.get_cmd(True).extract_process(line)

    def test_check_flavor(self):
        """'check flavor' compares each flavor with the ungrouped model"""
        process = self.get_process('g q > z g q $$ b')
        results = process_checks.check_flavor(process, cmd=self.get_cmd(True))
        self.assertEqual(len(results), 5)
        self.assertEqual(process_checks.output_flavor(results, output='fail'), 0)

    def test_check_language(self):
        """'check language' looks at all the parts of a process"""
        process = self.get_process('g q > w+ j / d')
        with mock.patch.object(misc, 'which', return_value=None):
            results = process_checks.check_language(process)
        flavors = [[leg.get('flavor') for leg in result['process'].get('legs')]
                   for result in results]
        self.assertIn([[], [-2], [], [1]], flavors)
        self.assertIn([[], [-4], [], [3]], flavors)

    def test_madspin_v1_refused(self):
        """madspin_v1 has one matrix element per set of merged particles"""
        import MadSpin.decay as madspin
        def check(line):
            self.generate([line])
            madspin.AllMatrixElement.check_flavors(
                helas_objects.HelasMultiProcess(
                    self.get_cmd(True)._curr_amps).get('matrix_elements'))
        check('generate g q > z q / b')
        check('generate p p > z j')
        check('generate g g > t t~, t > b w+, t~ > b~ w-')
        check('generate u d~ > w+ g, w+ > e+ ve, w+ > mu+ vm')
        # the production is one matrix element, not the decay
        self.assertRaisesRegex(madspin.MadSpinError, 'spinmode madspin', check,
                               'generate e+ e- > z h, z > q qx g $$ b')
        self.assertRaisesRegex(madspin.MadSpinError, 'spinmode madspin', check,
                               'generate g q > z q g $$ b')


class FakeLibrary(object):
    """The library of g q > z q / b"""

    def get_pdg_order(self):
        return [[21, 81, 23, 81, 0]], [1]

    def get_prefix(self):
        return [b'M0_   ']

    def py_m0_get_flavor_layout(self):
        return 4, 4, 1

    def py_m0_get_pdg_for_flavor(self, flavor):
        return [21, flavor, 23, flavor]

    def smatrixhel(self, pdgs, *args):
        if 5 in pdgs:
            raise AssertionError('evaluated for a flavor it does not have')
        return 2.


class TestFlavorRestrictionReweight(unittest.TestCase):
    """change process g q > z q / b: the merged particles of g b > z b are
    there, but not its flavors"""

    tag = ((21, 5), (5, 23))

    def setUp(self):
        import madgraph.interface.reweight_interface as reweight_interface
        self.obj = reweight_interface.ReweightInterface.__new__(
            reweight_interface.ReweightInterface)
        # __del__ calls do_quit; keep it a no-op on this bare instance
        self.obj.exitted = True
        self.obj.is_decay = False
        self.obj.revert_merged = dict((pdg, 81) for pdg in (1, 2, 3, 4, 5))
        self.obj.options = {'allow_missing_finalstate': False}
        self.obj.served_flavors = {}
        self.addCleanup(logging.disable, logging.root.manager.disable)
        logging.disable(logging.CRITICAL)

    def test_serves_flavors(self):
        self.assertTrue(self.obj.serves_flavors(FakeLibrary(),
                                                ((3, 21), (3, 23))))
        self.assertFalse(self.obj.serves_flavors(FakeLibrary(), self.tag))
        self.assertFalse(self.obj.serves_flavors(FakeLibrary(),
                                                 ((2, 21), (1, 23))))

    def test_missing_matrix_element(self):
        self.assertRaisesRegex(Exception, 'can not be found',
                               self.obj.missing_matrix_element, self.tag)
        self.obj.options['allow_missing_finalstate'] = True
        self.assertEqual(self.obj.missing_matrix_element(self.tag), 0)

    def test_find_matrix_elements(self):
        """The flavors decide between the matrix element with the merged codes
        of the event, a crossing folded in another one, and nothing"""
        merged = ((21, 81), (23, 81))
        direct = ([[21, 81], [23, 81]], '/tmp/rw_me_1/SubProcesses', {})
        folded = ([[21, 5], [23, 5]], '/tmp/rw_me_1/SubProcesses', {}, 1, 6)
        self.obj.f2pylib = {('rw_me_1', 2): FakeLibrary()}
        find = lambda phys, cross: self.obj.find_matrix_elements(
            merged, phys, {merged: direct}, cross, 1)
        light = ((2, 21), (2, 23))
        self.assertEqual(find(light, {}), [direct + (None, None)])
        self.assertEqual(find(self.tag, {}), [])
        cross = {merged: [folded + ([21, 5, 23, 5],)]}
        self.assertEqual(find(light, cross), [direct + (None, None)])
        self.assertEqual(find(self.tag, cross), [folded])
        # u u~ > g z: the crossings are known, not for b. The entry with the
        # same particles up to the side (get_crossing_tag) is not used
        annihilation = ((-81, 81), (21, 23))
        self.assertEqual([], self.obj.find_matrix_elements(
            annihilation, ((-5, 5), (21, 23)),
            {((21, 23), (-81, 81)): direct},
            {annihilation: [folded + ([2, -2, 23, 21],)]}, 1))

    def calculate(self, pdg):
        """The new weight of g q > z q"""
        event = lhe_parser.Event('''<event>
 4 1 1.0 91.188 0.0078 0.118
 21 -1 0 0 501 502 0. 0. 100. 100. 0. 0. 9.
 %(q)s -1 0 0 502 0 0. 0. -100. 100. 0. 0. 9.
 23 1 1 2 0 0 0. 60. 0. 109.1455 91.188 0. 9.
 %(q)s 1 1 2 501 0 0. -60. 0. 60. 0. 0. 9.
</event>''' % {'q': pdg})
        obj = self.obj
        model = {'merged_particles': {81: [1, 2, 3, 4, 5]}}
        for name, value in dict(
                has_nlo=False, second_model=None, dedicated_path=None,
                second_process=['g q > z q / b'], model=model,
                original_model=model, merged_particles=None,
                keep_ordering=False, helicity_reweighting=False,
                use_eventid=False, scale2_is_rooted=(), id_to_path={},
                id_to_path_second={((21, 81), (23, 81)): (
                    [[21, 81], [23, 81]], '/tmp/rw_me_1/SubProcesses', {})},
                cross_resolve={}, cross_resolve_second={},
                f2pylib={('rw_me_1', 2): FakeLibrary()},
                set_event_beampol=lambda *args, **opts: None,
                method_boost_event=lambda event, all_p, *args: all_p).items():
            setattr(obj, name, value)
        obj.options['identical_particle_in_prod_and_decay'] = 'average'
        with mock.patch.object(misc, 'chdir',
                               lambda path: tempfile.TemporaryDirectory()), \
                mock.patch('madgraph.interface.reweight_interface.lhe_parser.'
                           'project_massless_partons', lambda p, *a, **o: p):
            return obj.calculate_matrix_element(event, 1)

    def test_unserved_flavor(self):
        self.obj.options['allow_missing_finalstate'] = True
        self.assertEqual(self.calculate(2), 2)
        self.assertEqual(self.calculate(5), 0)
        self.obj.options['allow_missing_finalstate'] = False
        self.assertRaisesRegex(Exception, 'can not be found',
                               self.calculate, 5)


class TestProcessWithoutFlavor(FlavorRestrictionCase):
    """A group of subprocesses, or a definition with decays, that has no
    allowed flavor is left out of the output, which stops only if nothing is
    left"""

    definitions = FlavorRestrictionCase.definitions + (
                   'define qx2 = u~ d~ s~ c~',)
    cmds = {}

    def output(self, lines, output_format='standalone_fortran'):
        """The P directories. standalone_fortran has the same groups as
        madevent, and is much faster without its compilation"""
        tmpdir = tempfile.mkdtemp(prefix='test_mg7')
        self.addCleanup(shutil.rmtree, tmpdir)
        self.addCleanup(os.chdir, os.getcwd())
        self.generate(lines)
        path = pjoin(tmpdir, 'out')
        with mock.patch.object(export_v4.ProcessExporterFortranSA, 'make'):
            self.get_cmd(True).exec_cmd(
                'output %s %s -f -nojpeg' % (output_format, path),
                precmd=False, printcmd=False, errorhandling=False)
        return sorted(d for d in os.listdir(pjoin(path, 'SubProcesses'))
                      if re.match(r'P\d', d))

    def test_group(self):
        """u u~ > g g l- vl~ does not exist"""
        self.assertEqual(self.output(['generate u u~ > j j l- vl~ @1']),
                         ['P1_uux_QQxLNx'])

    def test_production_of_decay_chain(self):
        """g d > z b j has no flavor, g d > z b j j has: with decays for both,
        or for the first one only"""
        first, second = 'g d > z bb j', 'g d > z bb j j QED=1'
        self.assertEqual(self.output(['generate %s, z > l+ l- @1' % first,
                                      'add process %s, z > l+ l- @2' % second]),
                         ['P2_gd_zbQQx_z_LxL'])
        self.assertEqual(self.output(['generate %s @1' % second,
                                      'add process %s, z > l+ l- @2' % first]),
                         ['P1_gd_zbQQx'])

    def test_nothing_left(self):
        """The error is for the user (not a bug) and says what is wrong"""
        for line in ('generate g d > bb j', 'generate g d > z bb j, z > l+ l-'):
            for output_format in ('standalone_fortran', 'mg7'):
                self.assertRaisesRegex(madgraph.InvalidCmd,
                    'No subprocess left', self.output, [line], output_format)

    def test_decay_without_flavor(self):
        """z > b j has no flavor: refused, without it z > e+ e- alone would be
        written and nobody would know"""
        self.assertRaisesRegex(madgraph.InvalidCmd,
            'The decay z > .* has no allowed flavor', self.output,
            ['generate e+ e- > z a, z > b qx2, z > e+ e-'])


class TestFlavorRestrictionOutput(FlavorRestrictionCase):
    """Several matrix elements with the same merged particles in one output"""

    def setUp(self):
        super(TestFlavorRestrictionOutput, self).setUp()
        self.tmpdir = tempfile.mkdtemp(prefix='flavor_restriction')
        self.addCleanup(shutil.rmtree, self.tmpdir)

    def test_decay_of_split_production(self):
        """p p > w+ j j / d, w+ > l+ vl: some matrix elements have several
        parts of the production. Each written process has one decay."""
        self.generate(['generate p p > w+ j j / d, w+ > l+ vl'])
        for output in ('mg7', 'standalone_fortran'):
            path = pjoin(self.tmpdir, output)
            self.get_cmd(True).exec_cmd(
                'output %s %s -f -nojpeg' % (output, path),
                precmd=False, printcmd=False, errorhandling=False)
            subproc = pjoin(path, 'SubProcesses')
            names = [d for d in os.listdir(subproc) if d.startswith('P')]
            self.assertTrue(names)
            for name in names:
                self.assertEqual(name.count('wp_'), 1, name)

    def test_directory_names(self):
        """The outputs name a directory after the process: two parts with the
        same merged particles must not overwrite each other"""
        amplitudes = self.generate(['generate q qx > w+ q qx / u'])
        flavors = [tuple(tuple(leg.get('flavor')) for leg in
                         amp.get('process').get('legs')) for amp in amplitudes]
        # at least two parts without a leg of a single flavor
        self.assertGreater(len([1 for legs in flavors if
                                not any(len(leg) == 1 for leg in legs)]), 1)
        names = [amp.get('process').shell_string() for amp in amplitudes]
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(names[0].endswith('_QQx_wpQQx_no_u'), names[0])

    def test_directory_names_definitions(self):
        """The same for two definitions with one process number, for the
        decays, and for the names of matchbox_cpp"""
        define = ['define q1 = u c s', 'define q2 = d b', 'define q3 = u c',
                  'define q3x = u~ c~', 'define q4 = d s b',
                  'define q4x = d~ s~ b~']
        for i, lines in enumerate([
                ['generate q qx > w+ q qx / u'],
                ['generate g q1 > z q1 g @1',
                 'add process g q2 > z q2 g $$ d b @1'],
                ['generate g q1 > z q1 g, z > e+ e- @1',
                 'add process g q2 > z q2 g $$ d b, z > e+ e- @1'],
                ['generate e+ e- > z h, z > q3 q3x g, z > q4 q4x g $$ d']]):
            self.generate(define + lines)
            names = [me.get('processes')[0].shell_string() for me in
                     helas_objects.HelasMultiProcess(self.get_cmd(
                         True)._curr_amps).get('matrix_elements')]
            self.assertGreater(len(names), 1)
            self.assertEqual(len(names), len(frozenset(names)), lines)
            if 'e+ e- > z h' in lines[0]:
                continue # not handled by matchbox
            path = pjoin(self.tmpdir, 'out%d' % i)
            self.get_cmd(True).exec_cmd(
                'output matchbox_cpp %s -f -nojpeg' % path,
                precmd=False, printcmd=False, errorhandling=False)
            self.assertEqual(len(names), len(
                [d for d in os.listdir(pjoin(path, 'SubProcesses'))
                 if d.startswith('P')]), lines)

    def test_directory_names_unchanged(self):
        """No number without a restriction that depends on the flavor"""
        amplitudes = self.generate([
            'define q1 = u c', 'define q2 = d s', 'generate g q1 > z q1 @1',
            'add process g q2 > z q2 @1'])
        self.assertEqual([amp.get('process').shell_string() for amp in
                          amplitudes], ['1_gQ_zQ'] * 2)

    def test_crossing_records(self):
        """get_prefix names one matrix element for each set of merged
        particles: the crossed processes recorded on another one can not be
        found from it, and crossed_flavors.dat tells so (0). The reweighting
        then generates them without folding the crossings."""
        self.generate(['generate p p > w+ j, w+ > l+ vl a / e-'])
        path = pjoin(self.tmpdir, 'out')
        self.get_cmd(True).exec_cmd(
            'output standalone_fortran %s --prefix=int -f -nojpeg' % path,
            precmd=False, printcmd=False, errorhandling=False)
        with open(pjoin(path, 'SubProcesses', 'crossed_flavors.dat')) as fsock:
            records = [line.split()[1] for line in fsock if line[0] == 'M']
        self.assertEqual(sorted(records), ['0', '1'])

    def test_crossing_flavors(self):
        """The rows of the crossing table may evaluate processes that were not
        generated: crossed on the codes only, u u~ > z b b~ of p p > z bb bb
        gives u b~ > z u b~. For ub p > z ub j, some rows are needed for one
        flavor and wrong for another: crossed_flavors.dat and the python
        library have the list of the flavors to use."""
        for process, is_restricted in (('p p > z bb bb', False),
                                       ('p p > z bb j', False),
                                       ('ub p > z ub j', True)):
            wanted = set(self.content(['generate ' + process], False))
            self.generate(['generate ' + process])
            exporter = export_v4.ProcessExporterFortranSA()
            found, restricted = set(), False
            for me in helas_objects.HelasMultiProcess(
                    self.get_cmd(True)._curr_amps).get('matrix_elements'):
                rows = exporter.crossing_base_entries(me, 'rows')
                table = exporter.output_crossing_table(me)
                flavors = exporter.recorded_crossing_flavors(me)
                restricted = restricted or bool(flavors)
                anti = crossing_table.make_anti(
                    me.get('processes')[0].get('model'))
                for K in [0] + exporter.recorded_crossing_codes(me)[0]:
                    for flav, row in rows:
                        if flav + 1 in flavors.get(K, [flav + 1]):
                            pdgs = table[K].crossed(row, anti)
                            found.add((tuple(sorted(pdgs[:2])),
                                       tuple(sorted(pdgs[2:]))))
            self.assertEqual(found, wanted)
            self.assertEqual(restricted, is_restricted)

    def test_crossed_decay_flavors(self):
        """d d~ > (z > d d~) u u~ and d d~ > (z > u u~) d d~ have the same
        particles: output standalone lists both for the python library, also
        for the crossed processes folded into q q > z q q"""
        self.generate(['define p2 = u d u~ d~', 'define q2 = u d',
                       'define q2x = u~ d~',
                       'generate p2 p2 > z p2 p2 QED=1, z > q2 q2x'])
        path = pjoin(self.tmpdir, 'out')
        self.get_cmd(True).exec_cmd('output standalone %s -f -nojpeg' % path,
                                    precmd=False, printcmd=False,
                                    errorhandling=False)
        with open(pjoin(path, 'SubProcesses',
                        'madmatrix_processes.json')) as fsock:
            entry, = json.load(fsock)['subprocesses']
        decays = {} # {beams and jets: decays of the z}
        for _, pdgs in entry['crossed_flavors']:
            decays.setdefault((tuple(pdgs[:2]), tuple(sorted(pdgs[4:]))),
                              []).append(tuple(pdgs[2:4]))
        self.assertIn(((1, -1), (-2, 2)), decays)
        for found in decays.values():
            self.assertEqual(sorted(found), [(1, -1), (2, -2)])

    def test_f2py_dispatch_leg_order(self):
        """Without mirrored beams (the reweighting), _quark _quark~ and
        _quark~ _quark have different matrix elements for the request / b: the
        dispatcher tries all of them for both orders of the legs"""
        cmd = self.get_cmd(True)
        self.addCleanup(cmd.options.__setitem__, 'group_subprocesses',
                        cmd.options['group_subprocesses'])
        cmd.options['group_subprocesses'] = False
        self.generate(['generate q qx > z q qx / b',
                       'add process qx q > z q qx / b'])
        path = pjoin(self.tmpdir, 'out')
        cmd.exec_cmd(
            'output standalone_fortran %s --prefix=int -f -nojpeg' % path,
            precmd=False, printcmd=False, errorhandling=False)
        with open(pjoin(path, 'SubProcesses', 'all_matrix.f')) as fsock:
            text = re.sub(r'\n     \$ *', '', fsock.read())
        self.assertIn('SUBROUTINE FLAVOR_OTHER_ORDER(', text)
        for routine in ('SMATRIXHEL', 'GET_DENSITY', 'GET_ALL_INTER'):
            called = {} # {order of the legs: matrix elements}
            for line in text.split('\n'):
                codes = re.findall(r'(-?\d+)\.EQ\.LPDGS\(\d+\)', line)
                if codes:
                    order = tuple(codes)
                match = re.search(r'CALL (M\d+_)%s\(' % routine, line)
                if match and '_IDX' not in line.split('(')[0]:
                    called.setdefault(order, []).append(match.group(1))
            called = dict((order, sorted(set(mes)))
                          for order, mes in called.items())
            self.assertGreater(len(called), 1)
            self.assertGreater(len(list(called.values())[0]), 1)
            for mes in called.values():
                self.assertEqual(mes, list(called.values())[0])

    def test_f2py_dispatch(self):
        """The dispatcher of the python library tries all the matrix elements
        of g _quark > z _quark g"""
        self.generate(['generate g q > z q g $$ b'])
        path = pjoin(self.tmpdir, 'out')
        self.get_cmd(True).exec_cmd(
            'output standalone_fortran %s --prefix=int -f -nojpeg' % path,
            precmd=False, printcmd=False, errorhandling=False)
        directories = [d for d in os.listdir(pjoin(path, 'SubProcesses'))
                       if d.startswith('P')]
        self.assertEqual(len(directories), 2)
        with open(pjoin(path, 'SubProcesses', 'all_matrix.f')) as fsock:
            text = re.sub(r'\n     \$', '', fsock.read())
        for routine in ('SMATRIXHEL', 'GET_DENSITY', 'GET_ALL_INTER'):
            called = re.findall(r'CALL (M\d+_)%s\(' % routine, text)
            self.assertEqual(sorted(set(called)), ['M0_', 'M1_'], routine)


class TestBeamOrderOutput(FlavorRestrictionCase):
    """Two beams with the same quarks: the flavors keep one of `u d` and `d u`
    if a mirror process gives the other one, and both otherwise"""

    model = 'sm'
    definitions = ('define q = u d', 'define qa = u d', 'define qb = u d s')
    cmds = {}

    def setUp(self):
        super(TestBeamOrderOutput, self).setUp()
        self.path = tempfile.mkdtemp(prefix='test_beam_order_')
        self.addCleanup(shutil.rmtree, self.path)

    def output(self, lines, name, output='madevent', grouping=True,
               group_subprocesses='Auto'):
        cmd = self.get_cmd(grouping)
        self.addCleanup(cmd.exec_cmd, 'set group_subprocesses Auto --no_save',
                        precmd=False, printcmd=False)
        path = pjoin(self.path, name)
        self.generate(['set group_subprocesses %s --no_save' %
                       group_subprocesses] + lines, grouping)
        self.write(cmd, output, path)
        return path

    def write(self, cmd, output, path):
        # the source files only: no compilation, no web pages
        with mock.patch.object(type(cmd), 'finalize'):
            cmd.exec_cmd('output %s %s -nojpeg' % (output, path),
                         precmd=False, printcmd=False, errorhandling=False)

    def madevent_processes(self, path):
        """The processes a madevent output integrates, sorted: (beams in their
        order, final state without order), the mirror processes included"""
        res = []
        sub = pjoin(path, 'SubProcesses')
        for directory in misc.glob('P*', sub):
            with open(pjoin(directory, 'leshouche.inc')) as fsock:
                text = fsock.read()
            rows = {}
            for iproc, ids in re.findall(
                    r'\(IDUP\(I,\s*\d+,\s*(\d+)\),I=1,\s*\d+\)/([^/]*)/', text):
                rows.setdefault(int(iproc), []).append(
                                         [int(i) for i in ids.split(',')])
            mirror = {}
            mirror_path = pjoin(directory, 'mirrorprocs.inc')
            if os.path.exists(mirror_path):
                with open(mirror_path) as fsock:
                    text = re.sub(r'\n     \S', '', fsock.read())
                nb_rows = dict((int(iproc), [int(i) for i in nb.split(',')])
                    for iproc, nb in re.findall(
                        r'N_INDIV_FLAV\(K,\s*(\d+)\),K=1,\s*\d+\)/([^/]*)/', text))
                for iproc, flags in re.findall(
                        r'MIRRORPROCS\(\s*(\d+),I\),I=1,\s*\d+\)/([^/]*)/', text):
                    # one flag for the rows of each class of flavors
                    mirror[int(iproc)] = sum(
                        [[flag.strip().upper() == '.TRUE.'] * nb for flag, nb in
                         zip(flags.split(','), nb_rows[int(iproc)])], [])
            for iproc, ids_list in rows.items():
                flags = mirror.get(iproc, [False] * len(ids_list))
                self.assertEqual(len(flags), len(ids_list))
                for ids, flag in zip(ids_list, flags):
                    res.append((tuple(ids[:2]), tuple(sorted(ids[2:]))))
                    if flag:
                        res.append((tuple(ids[1::-1]), tuple(sorted(ids[2:]))))
        return sorted(res)

    def assertBeamOrders(self, line, beams):
        """The output has these beams, each once, with and without subprocess
        groups, as without flavor grouping"""
        reference = self.madevent_processes(self.output([line], 'reference',
                                 grouping=False, group_subprocesses=False))
        self.assertEqual([row[0] for row in reference], sorted(beams))
        for group in ('Auto', 'False'):
            found = self.madevent_processes(self.output([line], 'P' + group,
                                                  group_subprocesses=group))
            self.assertEqual(found, reference,
                             'group_subprocesses %s: %s' % (group, line))

    def test_same_beams(self):
        """q q > q q: the order u d was lost without subprocess groups"""
        self.assertBeamOrders('generate q q > q q QCD=0',
                              [(1, 1), (1, 2), (2, 1), (2, 2)])

    def test_overlapping_beams(self):
        """qa qb > qa qb: u d and d u, but u s without s u"""
        self.assertBeamOrders('generate qa qb > qa qb QCD=0',
                        [(1, 1), (1, 2), (1, 3), (2, 1), (2, 2), (2, 3)])

    def test_fixed_beam(self):
        """u q > u q does not have d u"""
        self.assertBeamOrders('generate u q > u q QCD=0', [(2, 1), (2, 2)])

    def test_decay_chain(self):
        """The flavors of a decay chain are enumerated in another way"""
        self.assertBeamOrders('generate q q > z q q QCD=0, z > e+ e-',
                              [(1, 1), (1, 2), (2, 1), (2, 2)])

    def test_other_outputs(self):
        """An output with one order of the beams (a function of the momenta, or
        mg7 which has its own mirror flag) and one with both can follow each
        other, whatever comes first"""
        line = 'generate q q > q q QCD=0'
        cmd = self.get_cmd(True)

        def table(name):
            path = pjoin(self.path, name)
            self.write(cmd, 'standalone_fortran', path)
            with open(misc.glob('SubProcesses/P*/matrix.f', path)[0]) as fsock:
                return re.search(r'DATA FLAV_TABLE\s*/([^/]*)/',
                                 fsock.read()).group(1)

        beams = [(1, 1), (1, 2), (2, 1), (2, 2)]
        path = self.output([line], 'first', group_subprocesses=False)
        self.assertEqual([row[0] for row in self.madevent_processes(path)], beams)
        after = table('after')
        path = pjoin(self.path, 'second')
        self.write(cmd, 'madevent', path)
        self.assertEqual([row[0] for row in self.madevent_processes(path)], beams)
        self.generate([line])
        self.assertEqual(table('alone'), after)
        self.assertFalse(helas_objects.HelasMatrixElement.keep_beam_orders)

        path = pjoin(self.path, 'mg7')
        # subprocesses.json is written at the end
        cmd.exec_cmd('output mg7 %s' % path, precmd=False, printcmd=False,
                     errorhandling=False)
        with open(pjoin(path, 'SubProcesses', 'subprocesses.json')) as fsock:
            flavors = [flavor for sub in json.load(fsock)
                       for flavor in sub['flavors']]
        self.assertEqual(sorted((tuple(option[:2]), flavor['mirror'])
                         for flavor in flavors for option in flavor['options']),
                         [((1, 1), False), ((1, 2), True), ((2, 2), False)])

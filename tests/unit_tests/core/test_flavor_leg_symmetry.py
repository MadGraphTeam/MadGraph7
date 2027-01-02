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

"""Which flavors of a grouped process are the same up to a renaming of the legs
(base_objects.LegSymmetry): different quarks in the production and in a decay,
polarized legs, beams of different content. The generation without flavor
grouping is the reference."""

from __future__ import absolute_import

import collections
import itertools
import os
import re
import shutil
import subprocess
import tempfile
import unittest.mock as mock

import madgraph.core.diagram_generation as diagram_generation
import madgraph.core.helas_objects as helas_objects
import madgraph.interface.reweight_interface as reweight_interface
import madgraph.iolibs.export_cpp as export_cpp
import madgraph.iolibs.export_v4 as export_v4
import madgraph.iolibs.helas_call_writers as helas_call_writers
from madgraph import InvalidCmd, MG5DIR

import tests.unit_tests.core.test_flavor_restrictions as test_flavor_restrictions
import tests.unit_tests.iolibs.test_export_v4 as test_export_v4

pjoin = os.path.join


class FlavorLegSymmetryCase(test_flavor_restrictions.FlavorRestrictionCase):
    """Physical processes with their decays, polarizations and beam order"""

    definitions = ('define q = u d', 'define qx = u~ d~', 'define bb = b b~',
                   'define q2 = u d s', 'define p = g u b u~ b~',
                   'define j = p', 'define vv = w+ w-',
                   'define pd = g u d s u~ d~ s~', 'define ub = u b',
                   'define q3 = u d b',
                   'define bg = b b~ g', 'define uu = u u~',
                   'define ubx = u b~', 'define us = u s',
                   'define q4 = u d s c', 'define q4x = u~ d~ s~ c~')
    cmds = {}

    def matrix_elements(self, line, grouping=True, expand=False):
        """expand: write the crossed processes as the outputs without crossing
        do, instead of not looking for crossings"""
        if not expand:
            line += ' --no_crossing'
        amplitudes = self.generate([line], grouping)
        if expand:
            cmd = self.get_cmd(grouping)
            self.assertTrue([amp for amp in amplitudes
                             if amp.get('crossed_processes')])
            with mock.patch.object(cmd, '_output_folds_crossings',
                                   return_value=False):
                amplitudes = cmd._expand_recorded_crossings(
                             diagram_generation.AmplitudeList(amplitudes))
        return helas_objects.HelasMultiProcess(amplitudes).get('matrix_elements')

    def flavor_table(self, me):
        """The flavors as the Fortran has them: the position of each leg in
        its merged particle, from 1"""
        nflav, table = export_v4.ProcessExporterFortranSA(None).\
                                                  _build_flav_table_flat(me)
        n = len(table) // nflav
        return [tuple(table[i * n:(i + 1) * n]) for i in range(nflav)]

    @classmethod
    def read_final_state(cls, tree, codes):
        """Final state with its decays, whatever the order of the legs"""
        out = []
        for leg, products in tree:
            if products is None:
                code = next(codes)
            else:
                code = (leg.get('id'), cls.read_final_state(products, codes))
            out.append((str(code), tuple(sorted(leg.get('polarization')))))
        return tuple(sorted(out))

    def processes(self, *args, **opts):
        """{(beams, final state): how many times it is computed}"""
        out = collections.Counter()
        for me in self.matrix_elements(*args, **opts):
            process = me.get('processes')[0]
            merged = process.get('model').get('merged_particles') or {}
            same_beams = process.has_same_initial_multiparticle()
            for flavor in me.get_external_flavors():
                for proc in me.get_flavor_row_processes() if merged else \
                                                         me.get('processes'):
                    legs = proc.get_legs_with_decays()
                    codes = [(1 if leg.get('id') > 0 else -1) * abs(f)
                             if abs(leg.get('id')) in merged else leg.get('id')
                             for leg, f in zip(legs, flavor)]
                    beams = tuple((code, tuple(leg.get('polarization')))
                                  for leg, code in zip(legs, codes)
                                  if not leg.get('state'))
                    final = self.read_final_state(proc.get_final_state_tree(),
                                                  iter(codes[len(beams):]))
                    out[beams, final] += 1
                    if me.get('has_mirror_process') or \
                              same_beams and beams[0] != beams[1]:
                        out[beams[::-1], final] += 1
        return out

    def assertSameProcesses(self, line, number, **opts):
        """The same processes with and without grouping, once each"""
        grouped = self.processes(line, **opts)
        self.assertEqual(set(grouped.values()), {1})
        self.assertEqual(grouped, self.processes(line, grouping=False))
        self.assertEqual(len(grouped), number)


class TestFlavorLegSymmetry(FlavorLegSymmetryCase):
    """No flavor of a grouped process is lost or counted twice"""

    def test_different_quarks_in_production_and_decay(self):
        """z u u~, z > d d~ is not z d d~, z > u u~"""
        self.assertSameProcesses('generate e+ e- > z q qx, z > q qx', 4)

    def test_different_quarks_in_production_and_decay_hadronic(self):
        """also with quarks in the initial state and a second decay"""
        self.assertSameProcesses('generate g g > z z q qx, z > q qx', 6)

    def test_different_quarks_in_two_decays(self):
        """z > u u~, z > d d~ in the two orders is one process: the two z are
        identical. The w are not."""
        self.assertSameProcesses('generate e+ e- > z z, z > q qx', 3)
        self.assertSameProcesses('generate e+ e- > w+ w- z, w+ > q qx,'
                                 ' w- > q qx, z > q qx', 2)

    def test_polarized_decaying_particles(self):
        """z{0} z{T} are not identical: which one decays to what matters, with
        one decay for all the z or one for each of them"""
        for final, number in (('z{0} z{T}, z > q qx', 4),
                              ('z{0} z{T}, z > q qx, z > q qx', 4),
                              ('z{0} z{T} z{T}, z > e+ e-, z > u u~', 6),
                              ('z{T} z{0} z{T}, z > u u~, z > d d~', 6),
                              ('vv{0} vv{T}, w+ > q qx, w- > q qx', 2)):
            self.assertSameProcesses('generate e+ e- > ' + final, number)

    def test_polarized_quarks(self):
        """u{L} d{R} is not d{L} u{R}"""
        self.assertSameProcesses('generate q q > z q{L} q{R}', 6)

    def test_crossing_with_other_polarizations(self):
        """w-{0} w+{T} reuses the diagrams of w+{0} w-{T}, not its
        polarizations; u{R} d{L} those of u{L} d{R}, without grouping"""
        for line, grouping, number in (
                ('generate e+ e- > vv{0} vv{T}', True, 2),
                ('generate q q > z q{L} q{R}', False, 4)):
            amplitudes = self.generate([line], grouping)
            self.assertEqual(len(amplitudes), number)
            for amplitude in amplitudes:
                asked = dict((leg.get('number'), leg.get('polarization'))
                             for leg in amplitude.get('process').get('legs'))
                for diagram in amplitude.get('diagrams'):
                    found = {}
                    for vertex in diagram.get('vertices'):
                        for leg in vertex.get('legs'):
                            found.setdefault(leg.get('number'),
                                             leg.get('polarization'))
                    self.assertEqual(found, asked)
            # and they are not the same matrix element
            self.assertEqual(len(self.matrix_elements(line, grouping)), number)

    def test_polarized_beams(self):
        """u{L} d{R} > z u d is not the beam exchange of d{L} u{R} > z u d"""
        self.assertSameProcesses('generate q{L} q{R} > z q q', 4)
        self.assertSameProcesses('generate q{L} q > z q q', 4)

    def test_beams_with_common_flavors(self):
        """q q2 has u d and d u, which no output adds by a beam exchange: the
        two beams are not the same multiparticle"""
        self.assertSameProcesses('generate q q2 > z q q2', 6)
        self.assertSameProcesses('generate q2 q > z q q2', 6)
        # the common flavors are only a part of a beam
        self.assertSameProcesses('generate q3 ub > z q3 ub', 6)
        self.assertSameProcesses('generate q3 ub > z q3 ub / b', 5)
        self.assertSameProcesses('generate pd q > w+ pd pd', 12)
        self.assertSameProcesses('generate pd q > w- pd pd / u', 12)

    def test_mirror_of_beams_with_other_flavors(self):
        """q b~ > z q b~ and b q > z q b have the merged codes of a beam
        exchange with bb = b b~, not its flavors"""
        for line, number in (('generate p bb > z j j', 14),
                             ('generate p bb > a j j', 14),
                             ('generate p bg > z j', 8),
                             ('generate p ubx > z j', 4),
                             ('generate pd uu > w+ pd pd', 12)):
            self.assertSameProcesses(line, number)
            self.assertSameProcesses(line, number, expand=True)

    def test_mirror_of_another_definition(self):
        """u~ u~ > u~ u~, a crossing of u u > u u, is its own mirror: the one of
        the second definition was taken for the mirror of the first one's,
        which was counted twice while the other one was lost"""
        lines = ['generate p p > j j QED=0 @1', 'add process p p > j j QCD=0 @%i']
        for second in (2, 1):
            for grouping in (True, False):
                content = []
                for option in ('', ' --use_crossing=False'):
                    amplitudes = diagram_generation.AmplitudeList(self.generate(
                        [lines[0] + option, lines[1] % second + option],
                        grouping))
                    cmd = self.get_cmd(grouping)
                    with mock.patch.object(cmd, '_output_folds_crossings',
                                           return_value=False):
                        amplitudes = cmd._expand_recorded_crossings(amplitudes)
                    content.append(sorted(
                        (amp.get('process').get_beam_key(),
                         sorted(amp.get('process').get('orders').items()),
                         amp.get('has_mirror_process')) for amp in amplitudes))
                self.assertEqual(content[0], content[1])

    def test_beams_with_common_flavors_and_decay(self):
        """Without grouping, u d > z u d (one beam order) and u s > z u s (both)
        were put in one matrix element when the z decays"""
        self.assertSameProcesses('generate us q2 > z us q2, z > e+ e-', 6)

    def test_beam_key(self):
        """the mirror keeps the flavors and polarizations of each beam"""
        def keys(line):
            process, = [amp.get('process') for amp in
                        self.generate([line + ' --no_crossing'])]
            return process.get_beam_key(), process.get_beam_key(mirror=True)

        self.assertEqual(*keys('generate q q > z q q'))
        self.assertNotEqual(*keys('generate q{L} q{R} > z q q'))
        key, mirror = keys('generate q b~ > z q b~')
        self.assertEqual(mirror, (key[1], key[0]) + key[2:])
        self.assertNotEqual(mirror, keys('generate b qx > z b qx')[0])
        self.assertIsNone(keys('generate z > q qx')[1])


    def test_leg_order(self):
        """The same legs in another order: those of a decay stay together
        (FLAVOR_OTHER_ORDER), the particle codes do not tell them apart"""
        def symmetry(line):
            process = self.matrix_elements(line)[0].get('processes')[0]
            return process.get_leg_symmetry()

        asked = symmetry('generate q qx > z q qx, z > q qx')
        self.assertEqual(asked.leg_order(asked), list(range(6)))
        self.assertEqual(asked.leg_order(
            symmetry('generate qx q > q qx z, z > q qx')), [1, 0, 4, 5, 2, 3])
        self.assertIsNone(asked.leg_order(
            symmetry('generate q qx > z q qx, z > e+ e-')))
        self.assertIsNone(asked.leg_order(
            symmetry('generate q qx > z q{L} qx, z > q qx')))


class TestFlavorOutputs(FlavorLegSymmetryCase):
    """The directories written for the matrix elements"""

    def output(self, lines, output_format, grouping=True, options=''):
        """names of the subprocess directories"""
        tmpdir = tempfile.mkdtemp(prefix='test_mg7')
        self.addCleanup(shutil.rmtree, tmpdir)
        self.addCleanup(os.chdir, os.getcwd())
        self.generate(lines, grouping)
        self.get_cmd(grouping).exec_cmd(
            'output %s %s -f -nojpeg %s' % (output_format,
                                            pjoin(tmpdir, 'PROC'), options),
            precmd=False, printcmd=False, errorhandling=False)
        self.subproc = pjoin(tmpdir, 'PROC', 'SubProcesses')
        return sorted(name for name in os.listdir(self.subproc)
                      if re.match(r'P\d+_', name))

    def test_group_without_flavor(self):
        """The legs of g _quark > _quark g g have no flavor in g u > b j j:
        this group is not written"""
        for output_format in ('madevent', 'standalone_fortran'):
            self.assertEqual(len(self.output(['generate g u > b j j'],
                                             output_format)), 1)

    def test_one_directory_per_matrix_element(self):
        """QCD and electroweak u u~ > z d d~ are two matrix elements: with the
        same number the second one replaced the first one"""
        # not the session of the other tests: the gauge chosen for each process
        # depends on the outputs before, and one gauge makes one directory
        self.cmds = {}
        cwd = os.getcwd()
        lines = ['generate u u~ > z d d~ QCD=2 QED=1 @1',
                 'add process u u~ > z d d~ QCD=0 QED=3 @%i']
        for output_format in ('madevent', 'standalone_fortran', 'mg7'):
            self.assertRaises(InvalidCmd, self.output,
                              [lines[0], lines[1] % 1], output_format)
            self.assertEqual(os.getcwd(), cwd)
        self.assertRaises(InvalidCmd, self.output,
                          [lines[0], lines[1] % 1], 'standalone_fortran', False)
        self.assertEqual(len(self.output([lines[0], lines[1] % 2],
                                         'standalone_fortran')), 2)

    def test_decay_legs(self):
        """decay_legs.dat, for the reweighting"""
        read = reweight_interface.ReweightInterface.read_decay_legs
        self.output(['generate g g > t g t~, (t > b w+, w+ > q qx), t~ > b~ w-'],
                    'standalone_fortran', options='--prefix=int')
        (decays,), = [slot.values() for slot in read(self.subproc).values()]
        self.assertEqual(decays, [(6, (2, 3, 4)), (24, (3, 4)), (-6, (6, 7))])
        self.output(['generate g g > t t~'], 'standalone_fortran',
                    options='--prefix=int')
        self.assertEqual(read(self.subproc), {})

    def test_slot_prefixes(self):
        """slot_prefixes.dat: all the matrix elements of each definition, also
        those that get_prefix does not give"""
        self.output(['generate u u~ > z j j / b @1',
                     'add process d d~ > z j j / b @2'],
                    'standalone_fortran', options='--prefix=int')
        slots = reweight_interface.ReweightInterface.read_slot_prefixes(
                                                                 self.subproc)
        self.assertTrue(any(len(prefixes) > 1 for prefixes in slots.values()))
        found = set()
        for name in os.listdir(self.subproc):
            if re.match(r'P\d+_', name):
                with open(pjoin(self.subproc, name, 'matrix.f')) as fsock:
                    prefix = re.search(r'SUBROUTINE (M\d+_)SMATRIXHEL',
                                       fsock.read(), re.I).group(1).lower()
                found.add(prefix)
                # in the slots of its own definition only
                with open(pjoin(self.subproc, 'all_matrix.f')) as fsock:
                    pids = re.search(r'PIDS\s*/([^/]*)/', fsock.read(), re.I)
                pids = re.findall(r'\d+', pids.group(1).replace('&', ''))
                self.assertEqual(
                    set(pids[slot - 1] for slot, prefixes in slots.items()
                        if prefix in prefixes), {name[1]})
        self.assertEqual(found, set(sum(slots.values(), [])))

    def test_number_processes(self):
        """The reweighting gives its own number to each process that the
        library must know: the same @N twice, @0, and z z and z h of one
        definition are one entry of the library, which has the matrix element
        of the last one"""
        interface = reweight_interface.ReweightInterface
        z, h = ', z > ta+ ta-', ', h > ta+ ta-'
        for lines, ends, numbers in (
                (['generate e+ e- > z z @1' + z,
                  'add process e+ e- > z h @1' + z + h], [1, 2], {1: 0, 2: 1}),
                (['generate e+ e- > z z @1' + z,
                  'add process e+ e- > z h @0' + z + h], [1, 2], {1: 0, 2: 1}),
                (['define zh = z h', 'generate e+ e- > zh zh' + z + h],
                 [1], {1: 0, 2: 0})):
            amplitudes = self.generate(lines, False)
            self.assertEqual(interface.number_processes(amplitudes, ends),
                             numbers)
            found = {}
            for me in helas_objects.HelasMultiProcess(
                                         amplitudes).get('matrix_elements'):
                for process in me.get('processes'):
                    found.setdefault(process.get('id'), set()).add(tuple(sorted(
                        mother for mother, _ in process.get_decay_legs())))
            self.assertEqual(sorted(found), sorted(numbers))
            self.assertEqual(sorted(found.values()), [{(23, 23)}, {(23, 25)}])

        # nothing to separate: identical matrix elements stay together
        amplitudes = self.generate(['generate q q > z q q, z > e+ e-'], False)
        self.assertEqual(interface.number_processes(
                                        amplitudes, [len(amplitudes)]), {1: 0})
        self.assertEqual([interface.get_process_number(line, 3) for line in (
            'p p > z j @0', 'p p > z j @ 12, z > e+ e-', 'p p > z j QCD=1')],
            [0, 12, 3])

    def test_numbers_in_the_library(self):
        """The numbers of number_processes are the ones of the library. The
        output generates the processes again when they have two gauges, which
        gave them back the @N of the user."""
        interface = reweight_interface.ReweightInterface.__new__(
                                       reweight_interface.ReweightInterface)
        interface.exitted = True # nothing to do in __del__
        interface.keep_ordering = interface.use_eventid = False
        interface.flag_density_matrix = interface.inc_sudakov = False
        interface.nb_rw, interface.path2prefix = 0, {}
        # a new command: the automatic choice of the gauge is only for this test
        with mock.patch.object(type(self), 'cmds', {}):
            interface.mg5cmd = cmd = self.get_cmd(False)
        cmd.options['auto_gauge'] = True
        path = tempfile.mkdtemp(prefix='rwgt_numbers')
        self.addCleanup(shutil.rmtree, path)
        switch = cmd.switch_gauge_and_regenerate
        with mock.patch.object(cmd, 'switch_gauge_and_regenerate',
                               side_effect=switch) as regenerate:
            interface.create_standalone_tree_directory({
                'path': path, 'paths': ['rw_me', 'rw_mevirt'], 'processes': [
                    'e+ e- > z z @1, z > ta+ ta-',
                    'e+ e- > z h @1, z > ta+ ta-, h > ta+ ta-']})
        self.assertEqual(regenerate.call_count, 2) # two gauges, then one
        subproc = pjoin(path, 'rw_me', 'SubProcesses')
        self.assertEqual(interface.read_process_numbers(subproc), {1: 1, 2: 1})
        self.assertEqual(len(interface.read_slot_prefixes(subproc)), 2)
        self.assertEqual(sorted(name[:3] for name in os.listdir(subproc)
                                if re.match(r'P\d+_', name)), ['P1_', 'P2_'])

    def test_long_names(self):
        """Names that are too long are cut, with the number of the matrix
        element at the end: one directory for each"""
        self.assertEqual(len(self.output(
            ['generate u u~ > t t~ t t~ QED=0, (t > w+ b, w+ > q4 q4x),'
             ' (t~ > w- b~, w- > q4 q4x)'],
            'standalone_fortran', False)), 4)


class TestFlavorsBottomUp(FlavorLegSymmetryCase):
    """The flavors of a matrix element, and of its merged propagators, are
    built bottom-up in the diagrams (_valid_flavors_per_diagram), decays or
    not. The check of each assignment on each diagram took minutes for
    p p > w+ w+ j j with a CKM matrix."""

    def flavors(self, line):
        """per matrix element: the flavors, those of each diagram and the
        member of each merged propagator"""
        out = []
        for me in self.matrix_elements(line):
            me.get_external_flavors()
            out.append((me.get('allowed_flavors'),
                        me.get('allowed_flavors_pdgs'),
                        [set(diag.valid_flavors) for diag in me.get('diagrams')],
                        me.get_propagator_flavors()))
        return out

    def test_same_as_check_of_each_flavor(self):
        HME = helas_objects.HelasMatrixElement
        for line in ('generate p p > z j j', 'generate q q2 > z q q2',
                     'generate g q > z q g / d', 'generate q q > z q{L} q{R}'):
            with mock.patch.object(HME, 'check_flavor_for_all_diagrams',
                                   side_effect=AssertionError):
                found = self.flavors(line)
            with mock.patch.object(HME, '_valid_flavors_per_diagram',
                                   side_effect=HME.FlavorTreeUnsupported):
                self.assertEqual(found, self.flavors(line))


class TestFlavorSymmetryFactor(FlavorLegSymmetryCase):
    """BROKEN_SYM: the symmetry factor of each flavor over the common one"""

    def symmetry_factors(self, line, grouping=True):
        """The symmetry factor of each flavor of each matrix element"""
        res = []
        for me in self.matrix_elements(line, grouping):
            common = me.get('identical_particle_factor')
            res.extend([common / factor for factor in self.factors(me)])
        return sorted(res)

    def factors(self, me, decays_only=False):
        """The factor of each flavor"""
        process = me.get('processes')[0]
        data = export_v4.ProcessExporterFortran._get_broken_symmetry_data(
                                                      process, 2, decays_only)
        return [test_export_v4.BrokenSymmetryDecayChainTest.
                                  _evaluate_broken_symmetry(data, flavor)
                for flavor in self.flavor_table(me)]

    def test_polarized_quarks(self):
        """q{L} q{R} have no symmetry factor to undo, q q have"""
        for line, factors in (('generate q q > z q{L} q{R}', [1] * 4),
                              ('generate q q > z q q', [1, 2, 1])):
            me, = self.matrix_elements(line)
            self.assertEqual(self.factors(me), factors)

    def test_crossed_processes(self):
        """The factor of a crossed process has a part from the decays, which
        depends on the flavor: z z > e+ e- mu+ mu- had the 2 of e+ e- e+ e-"""
        for line, resonance, decays in (
                ('g u > z z u, z > q qx', 2, [2, 1, 2]),
                ('u u > z z u u, z > q qx', 2, [2, 1, 2]),
                ('g u > z{0} z{T} u, z > q qx', 1, [1] * 4),
                ('q q > z q q', 1, [1, 1, 1])):
            me, = self.matrix_elements('generate ' + line)
            exporter = export_v4.ProcessExporterFortranSA(None)
            holes = exporter.get_ident_resonance_dict(me, 'M0_')
            self.assertEqual(holes['ident_resonance'], resonance)
            # GET_IDENT_CROSS is as before when there is nothing to correct
            self.assertEqual(
                'M0_BROKEN_SYM_DECAYS(FLAV' in
                                       holes['ident_resonance_function'],
                resonance > 1)
            self.assertEqual([resonance / factor for factor in
                              self.factors(me, decays_only=True)], decays)
            self.assertEqual(
                [me.get_identical_flavor_factor(flavor, decays_only=True)
                 for flavor in me.get_external_flavors()], decays)

    def crossed_cpp_values(self, line, grouping):
        """{pdg codes: |M|^2} of the crossed processes in the scalar C++
        output, all at the same momenta"""
        res = {}
        for i, me in enumerate(self.matrix_elements(line, grouping)):
            path = pjoin(self.tmpdir, '%s_%s' % (grouping, i))
            model = me.get('processes')[0].get('model')
            exporter = export_cpp.ProcessExporterCPP(path, {
                'cpp_compiler': 'g++',
                'output_options': {'crossing_table': 'all'}})
            exporter.copy_template(model)
            directory = pjoin(path, 'SubProcesses',
                exporter.generate_subprocess_directory(
                    me, helas_call_writers.CPPUFOHelasCallWriter(model), 0))
            # the merged couplings are not hashable: one entry per name
            couplings = dict((c if isinstance(c, str) else c.get('name'), c)
                             for l in me.get_used_couplings() for c in l)
            exporter.convert_model(model, list(set(me.get_used_lorentz())),
                                   list(couplings.values()))
            exporter.finalize()
            # the examples with the crossed processes are written, but not run
            with open(pjoin(directory, 'check_sa.cpp')) as source:
                text = source.read()
            self.assertEqual(text.count('if(false){'), 1)
            with open(pjoin(directory, 'check_sa.cpp'), 'w') as source:
                source.write(text.replace('if(false){',
                                          'cout.precision(12); if(true){'))
            subprocess.run(['make', 'check'], check=True, cwd=directory,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = subprocess.run(['./check', '1000'], check=True, cwd=directory,
                stdout=subprocess.PIPE, universal_newlines=True).stdout
            for pdgs, value in re.findall(
                    r'PDG([-\d ]+) FLAV_IDX \d+\n *Matrix element = (\S+)', out):
                res[tuple(int(pdg) for pdg in pdgs.split())] = float(value)
        return res

    def test_crossed_cpp_output(self):
        """The same in the scalar C++ output: the crossed z z > e+ e- mu+ mu-
        was divided by the 2 of e+ e- e+ e-"""
        self.tmpdir = tempfile.mkdtemp(prefix='test_mg7')
        self.addCleanup(shutil.rmtree, self.tmpdir)
        line = 'generate g u > z z u, z > l+ l-'
        grouped = self.crossed_cpp_values(line, True)
        alone = self.crossed_cpp_values(line, False)
        decays = set(tuple(sorted(abs(pdg) for pdg in pdgs if abs(pdg) > 10
                                  and pdg != 21)) for pdgs in grouped)
        self.assertEqual(decays, {(11, 11, 11, 11), (11, 11, 13, 13)})
        for pdgs, value in grouped.items():
            self.assertGreater(value, 0.)
            self.assertAlmostEqual(value / alone[pdgs], 1., places=8,
                                   msg=str(pdgs))

    def test_two_decays_of_one_particle(self):
        """The third z decays to leptons: it is not identical to the others,
        even if e+ e- have the same positions as d d~"""
        me, = self.matrix_elements(
            'generate e+ e- > z z z, z > q qx, z > q qx, z > e+ e-')
        self.assertEqual(self.factors(me), [1, 2, 1])

    def test_decays_with_other_diagrams(self):
        """The two decays have the same grouped legs, not the same number of
        diagrams: one criterion for the common factor and for BROKEN_SYM"""
        self.assertEqual(self.symmetry_factors(
            'generate e+ e- > z z, z > e+ e- ve ve~, z > e+ e- vm vm~'), [1])

    def test_polarized_decaying_particles(self):
        """z{0} z{T} are not identical, z{T} z{T} with the same decay are. The
        same with one decay for all the z and with one for each of them.
        Without grouping, one matrix element is used for several flavors."""
        for grouping in (True, False):
            for line, factors in (
                    ('z{0} z{T}, z > q qx', [1] * 4),
                    ('z{0} z{T}, z > q qx, z > q qx', [1] * 4),
                    ('z{0} z{T}, z > e+ e-, z > e+ e-', [1]),
                    ('z{T} z{T}, z > q qx, z > q qx', [1, 2, 2]),
                    ('z{0} z{T} z{T}, z > e+ e-', [2]),
                    ('z{0} z{T} z{T}, z > e+ e-, z > u u~', [1, 1, 2, 2, 2, 2]),
                    ('z{0} z{T} z{T}, z > e+ e-, z > e+ e-, z > e+ e-', [2]),
                    ('z{0} z{T} z{T}, z > u u~, z > u u~, z > e+ e-', [1])):
                found = self.symmetry_factors('generate e+ e- > ' + line,
                                              grouping)
                if not grouping:
                    found, factors = set(found), set(factors)
                self.assertEqual(found, factors, (line, grouping))


class TestFlavorOrderRepair(FlavorLegSymmetryCase):
    """FLAVOR_ORDER_REPAIR of all_matrix.f, compiled: the momenta are moved to
    the order the matrix element has, inside one decay only"""

    driver = """      program main
      integer flavor(%(n)i), legof(%(n)i), i
      logical found
      double precision p(0:3,%(n)i), pfix(0:3,%(n)i)
%(exchanges)s
      external getidx, getflv
      do while (.true.)
        read(*,*,end=10) flavor
        do i = 1, %(n)i
          p(:,i) = i
        enddo
        call flavor_%(routine)s(getidx, getflv, %(n)i, %(nflav)i, flavor,
     $     legcls, %(nblk)i, blocks, %(order)s p, pfix, legof %(found)s)
        write(*,*) flavor, nint(pfix(0,:)), legof
      enddo
 10   end

      subroutine getflv(i, flavor)
      integer i, flavor(%(n)i), table(%(n)i,%(nflav)i)
%(table)s
      flavor = table(:,i)
      end

C     as GET_FLAVOR_INDEX, exchanging the legs of a class or not: 0 or the
C     column of another order of the flavors are both possible answers
      integer function getidx(flavor)
      integer i, flavor(%(n)i), other(%(n)i)
      getidx = 0
      do i = 1, %(nflav)i
        call getflv(i, other)
        if (sum(2**(4*other)).eq.sum(2**(4*flavor))) getidx = i
        if (all(other.eq.flavor)) return
      enddo
      end
"""

    def repair(self, line, asked, caller=None):
        """asked: flavors of the quarks from leg 3 on. Returns for each those
        after the repair and the leg now in each slot (from 1), and the known
        ones. caller: asked has the legs in the order of this process
        (FLAVOR_OTHER_ORDER)"""
        me, = self.matrix_elements(line)
        flavors = self.flavor_table(me)
        n = len(flavors[0])
        first, last = flavors[0][:2], flavors[0][2 + len(asked[0]):]
        asked = [first + tuple(flavor) + last for flavor in asked]
        exporter = export_v4.ProcessExporterFortranSA(None)
        exporter.leg_exchanges = {'': exporter.get_leg_exchanges(
                                              me.get('processes')[0], {})}
        order = ''
        if caller:
            symmetries = [m.get('processes')[0].get_leg_symmetry()
                          for m in self.matrix_elements(caller) + [me]]
            order = '(/%s/),' % ','.join(str(i + 1) for i in
                                     symmetries[0].leg_order(symmetries[-1]))
        tmpdir = tempfile.mkdtemp()
        self.addCleanup(shutil.rmtree, tmpdir)
        with open(pjoin(tmpdir, 'driver.f'), 'w') as fsock:
            fsock.write(self.driver % {
                'n': n, 'nflav': len(flavors),
                'nblk': len(exporter.leg_exchanges[''][0][1]),
                'routine': 'other_order' if caller else 'order_repair',
                'order': order, 'found': ', found' if caller else '',
                'exchanges': '\n'.join(exporter._leg_exchanges_data(
                                             '', [0], 'legcls', 'blocks')),
                'table': '\n'.join('      data table(:,%i) /%s/' % (
                              i + 1, ','.join(map(str, flavor)))
                              for i, flavor in enumerate(flavors))})
            for name in ('order_match', 'order_repair', 'other_order'):
                fsock.write(open(pjoin(MG5DIR, 'madgraph', 'iolibs',
                    'template_files',
                    'f2py_flavor_%s.inc' % name)).read())
        subprocess.check_call(['gfortran', '-ffixed-line-length-132', '-fcheck=all',
                               'driver.f', '-o', 'driver'], cwd=tmpdir)
        out = subprocess.run([pjoin(tmpdir, 'driver')], check=True,
            input='\n'.join(' '.join(map(str, flavor)) for flavor in asked),
            stdout=subprocess.PIPE, universal_newlines=True).stdout.split()
        out = [tuple(int(x) for x in out[i:i + n])
               for i in range(0, len(out), n)]
        # the momenta follow the legs
        self.assertEqual(out[1::3], out[2::3])
        self.assertEqual(len(out), 3 * len(asked))
        quarks = slice(2, n - len(last))
        return ([(flavor[quarks], perm) for flavor, perm in
                 zip(out[0::3], out[1::3])], [flavor[quarks] for flavor in flavors])

    def test_production_and_decay_are_not_mixed(self):
        """z q qx, z > q qx: no two legs can be exchanged, the four orders are
        four processes"""
        line = 'generate e+ e- > z q qx, z > q qx'
        res, flavors = self.repair(line, [(1, 1, 2, 2), (2, 2, 1, 1)])
        self.assertEqual([perm for _, perm in res], [(1, 2, 3, 4, 5, 6)] * 2)
        self.assertEqual(len(flavors), 4)

    def test_legs_of_one_decay(self):
        """u u~ > z g, z > q qx q qx: the two q, and the two qx, of the z"""
        orders = list(itertools.product((1, 2), repeat=4))
        res, flavors = self.repair('generate u u~ > z g, z > q qx q qx', orders)
        served = 0
        for order, (repaired, perm) in zip(orders, res):
            self.assertEqual(perm[:2] + perm[6:], (1, 2, 7))
            self.assertEqual({perm[2], perm[4]}, {3, 5})
            self.assertEqual({perm[3], perm[5]}, {4, 6})
            self.assertEqual(repaired, tuple(order[i - 3] for i in perm[2:6]))
            served += repaired in flavors
        # u u~ u u~, d d~ d d~ and the four orders of u u~ d d~; the others
        # are no process and are left as they are
        self.assertEqual(served, 6)

    def test_identical_decays_move_together(self):
        """z z, z > q qx: the z with their two quarks"""
        res, flavors = self.repair('generate e+ e- > z z, z > q qx',
                                   [(1, 1, 2, 2), (2, 2, 1, 1), (1, 2, 2, 1)])
        self.assertIn(res[0][0], flavors)
        self.assertEqual(res[0][0], res[1][0])
        self.assertEqual({perm for _, perm in res[:2]},
                         {(1, 2, 3, 4, 5, 6), (1, 2, 5, 6, 3, 4)})
        # z > u d~ is not a process: the u is not taken from the other z
        self.assertEqual(res[2], ((1, 2, 2, 1), (1, 2, 3, 4, 5, 6)))

    def test_other_order_with_decay(self):
        """the matrix element has the quarks of the production before those of
        the decay: they are not found from the particle codes"""
        res, flavors = self.repair('generate e+ e- > q qx z, z > q qx',
                                   [(1, 1, 2, 2), (2, 2, 1, 1)],
                                   'generate e+ e- > z q qx, z > q qx')
        self.assertEqual(res, [((2, 2, 1, 1), (1, 2, 5, 6, 3, 4)),
                               ((1, 1, 2, 2), (1, 2, 5, 6, 3, 4))])

    def test_polarized_quarks_are_not_exchanged(self):
        """the momentum of u{L} is not given to u{R}"""
        res, flavors = self.repair('generate u d > q{L} q{R} z',
                                   [(1, 2), (2, 1)])
        self.assertEqual(sorted(flavors), [(1, 2), (2, 1)])
        self.assertEqual([perm for _, perm in res], [(1, 2, 3, 4, 5)] * 2)

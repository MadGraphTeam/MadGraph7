################################################################################
#
# Copyright (c) 2026 The MadGraph5_aMC@NLO Development team and Contributors
#
# This file is a part of the MadGraph5_aMC@NLO project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph5_aMC@NLO license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""The topologies that the run time clusters with, for grouped flavours.

configs_and_props_info.dat gives the propagators of each FKS configuration. The
clustering compares their PDG codes with those of the external particles, so a
grouped output needs the physical particles of each flavour row, and the
diagrams that vanish for it, instead of the merged particles of the diagrams.
"""

import collections
import itertools
import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import madgraph
import madgraph.fks.fks_helas_objects as fks_helas
import madgraph.interface.master_interface as MGCmd
import madgraph.iolibs.export_fks as export_fks
from tests.unit_tests.fks.test_momentum_maps import fortran_routine


def translate(trees, first, process):
    """The topologies of a process from those of the first process with the
    same matrix element (their external particles are first and process)."""
    flavours = dict((abs(old), abs(new)) for old, new in zip(first, process))
    return collections.Counter(dict(
        (tuple((kind, legs, flavours.get(abs(pdg), abs(pdg)) *
                (1 if pdg > 0 else -1)) for kind, legs, pdg in tree), number)
        for tree, number in trees.items()))


def final_state_orders(row, pair, trees):
    """The same configuration for every order of its final-state particles:
    (external particles, FKS pair, topologies)."""
    for order in itertools.permutations(range(3, len(row) + 1)):
        new = dict(zip(range(1, len(row) + 1), (1, 2) + order))
        old = dict((leg, number) for number, leg in new.items())
        yield (tuple(row[old[leg] - 1] for leg in range(1, len(row) + 1)),
               tuple(new[leg] for leg in pair),
               collections.Counter(dict(
                   (tuple(sorted((kind, tuple(sorted(new[leg] for leg in legs)), pdg)
                                 for kind, legs, pdg in tree)), number)
                   for tree, number in trees.items())))


class TestRowTopologies(unittest.TestCase):

    def write_topologies(self, commands, grouped):
        """(FKS matrix element, configs_and_props_info.dat without comments)
        for each FKS matrix element of a process."""
        interface = MGCmd.MasterCmd()
        interface.options['nlo_flavor_grouping'] = True
        interface.no_notification()
        for line in ['set apply_flavor_grouping %s --no_save' % grouped,
                     'set low_mem_multicore_nlo_generation False --no_save'
                     ] + commands:
            interface.exec_cmd(line, errorhandling=False)
        exporter = export_fks.ProcessExporterFortranFKS.__new__(
            export_fks.ProcessExporterFortranFKS)
        written = []
        for element in fks_helas.FKSHelasMultiProcess(
                interface._fks_multi_proc).get_matrix_elements():
            with tempfile.TemporaryDirectory() as directory:
                path = os.path.join(directory, 'configs_and_props_info.dat')
                exporter.write_configs_and_props_info_file(path, element)
                with open(path) as stream:
                    written.append((element, [line.split() for line in stream
                                              if not line.startswith('#')]))
        return written

    def topologies(self, element, lines):
        """((rows, FKS i and j, topologies) of the real, (rows, (), topologies)
        of its underlying Born) of each FKS configuration.

        The rows are the external particles of the processes that share it. A
        topology is the sorted list of its propagators (S or T for the
        channel, external legs, PDG code); those of vanishing diagrams are
        left out."""
        def tree(vertices, codes, nexternal):
            legs = dict((leg, (leg,)) for leg in range(1, nexternal + 1))
            propagators = []
            for number, daughters in vertices:
                legs[number] = tuple(sorted(sum([legs[leg] for leg in daughters], ())))
                if number in codes:
                    kind, pdg = codes[number]
                    propagators.append((kind, legs[number], pdg))
            return tuple(sorted(propagators))

        def external(me):
            return [tuple(leg['id'] for leg in process.get_legs_with_decays())
                    for process in me['processes']]

        real_vertices = collections.defaultdict(list)
        real_codes = collections.defaultdict(dict)
        born_codes = collections.defaultdict(dict)
        vanishing = set()
        for fields in lines:
            values = [int(value) for value in fields[1:] if '.' not in value]
            if fields[0] == 'F':
                vertex = (values[1], [])
                real_vertices[values[0], values[2]].append(vertex)
            elif fields[0] == 'D':
                vertex[1].append(values[0])
            elif fields[0] in 'ST':
                real_codes[values[0], values[2]][values[1]] = (fields[0], values[3])
            elif fields[0] == 'U':
                born_codes[values[0], values[2]][values[1]] = values[3]
            elif fields[0] == 'V':
                vanishing.add(tuple(values))

        born_configurations = export_fks.ProcessExporterFortranFKS.\
            get_configurations(element.born_me)
        nexternal = element.get_nexternal_ninitial()[0]
        found = []
        for iFKS, info in enumerate(element.get_fks_info_list(), 1):
            real = collections.Counter(
                tree(vertices, real_codes[i, iconf], nexternal)
                for (i, iconf), vertices in real_vertices.items()
                if i == iFKS and (iFKS, 1, iconf) not in vanishing)
            born = collections.Counter()
            for iconf, (_, schannels, tchannels) in enumerate(born_configurations, 1):
                if (iFKS, 0, iconf) in vanishing:
                    continue
                vertices, codes = [], {}
                for i, vertex in enumerate(schannels + tchannels):
                    numbers = [leg.get('number') for leg in vertex.get('legs')]
                    vertices.append((numbers[-1], numbers[:-1]))
                    if i == len(schannels + tchannels) - 1:
                        continue # the core has no propagator of its own
                    pdg = vertex.get('legs')[-1].get('id')
                    kind = 'S' if i < len(schannels) else 'T'
                    codes[numbers[-1]] = (kind, pdg if kind == 'S' else abs(pdg))
                    if 'flavor_class' in info:
                        codes[numbers[-1]] = (kind, born_codes[iFKS, iconf][numbers[-1]])
                born[tree(vertices, codes, nexternal - 1)] += 1
            if 'flavor_class' in info:
                real_rows = [tuple(row['real_pdgs']) for row in
                             info['flavor_class']['class_rows']]
                born_rows = [tuple(info['flavor_class']['born_pdgs'])]
            else:
                real_rows = external(element.real_processes[
                    info['n_me'] - 1].matrix_element)
                born_rows = external(element.born_me)
            pair = (info['fks_info']['i'], info['fks_info']['j'])
            found.append(((real_rows, pair, real), (born_rows, (), born)))
        return found

    def check_process(self, commands):
        """The topologies of every grouped FKS configuration are those of an
        ungrouped one with the same external particles. Returns the numbers
        of vanishing (real, Born) diagrams."""
        ungrouped = collections.defaultdict(list)
        initial_states = {False: [], True: []}
        for element, lines in self.write_topologies(commands, False):
            initial_states[False].append(fks_helas.get_initial_states(element))
            self.assertFalse([line for line in lines if line[0] in 'UV'])
            for configuration in self.topologies(element, lines):
                for rows, pair, trees in configuration:
                    for row in rows:
                        ungrouped[row, pair].append(translate(trees, rows[0], row))
        vanishing = [0, 0]
        for element, lines in self.write_topologies(commands, True):
            initial_states[True].append(fks_helas.get_initial_states(element))
            merged = element.born_me.get('processes')[0].get('model').get(
                'merged_particles')
            for line in lines:
                if line[0] == 'V':
                    vanishing[0 if line[2] == '1' else 1] += 1
                elif line[0] in 'STUM' and abs(int(line[4])) in merged:
                    # merged particles are left in vanishing diagrams only
                    self.assertIn(['V', line[1], '1', line[3]], lines)
            for configuration in self.topologies(element, lines):
                for rows, pair, trees in configuration:
                    self.assertTrue(trees)
                    self.assertTrue(
                        any(order[2] in ungrouped[order[:2]] for order in
                            final_state_orders(rows[0], pair, trees)),
                        'external particles %s, FKS pair %s: %s' % (
                            rows[0], pair, sorted(trees)))
        # initial_states_map.dat gives PineAPPL the initial states that share a
        # matrix element: physical partons, and all of them
        combinations = dict((grouped, [set(states) for states in
                                       fks_helas.merge_initial_states(found)])
                            for grouped, found in initial_states.items())
        self.assertEqual(set.union(*combinations[True]),
                         set.union(*combinations[False]))
        for states in combinations[True]:
            self.assertTrue(any(states <= other for other in combinations[False]),
                            states)
        return vanishing

    def test_charged_current_rows(self):
        """u d~ > w+ g: the flavour changes along the fermion line, and the
        four-quark reals have diagrams that vanish for some rows."""
        vanishing = self.check_process([
            'import model loop_sm-no_b_mass',
            'define p = g u c d s b u~ c~ d~ s~ b~',
            'define j = p',
            'generate p p > w+ j [real=QCD]'])
        self.assertTrue(vanishing[0])

    def test_four_quark_borns(self):
        """u d > u d and u u > u u share a Born, but not all its diagrams."""
        vanishing = self.check_process([
            'import model loop_sm-no_b_mass',
            'define q = u d',
            'generate q q > q q [real=QCD]'])
        self.assertTrue(vanishing[0])
        self.assertTrue(vanishing[1])

    def test_row_without_integration_channel_is_refused(self):
        """A row whose diagrams are no integration channel would be missing
        from the cross section."""
        with patch.object(export_fks.ProcessExporterFortranFKS, 'get_configurations',
                          staticmethod(lambda me: [])):
            with self.assertRaisesRegex(
                    madgraph.MadGraph5Error,
                    'none of the integration channels of .* exists'):
                self.write_topologies([
                    'import model loop_sm-no_b_mass',
                    'define q = u c',
                    'define qx = u~ c~',
                    'generate q qx > z [real=QCD]'], True)


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestSymmetryOfTheRows(unittest.TestCase):
    """gensym drops an integration channel that is another one with identical
    particles swapped, and counts the other one twice. In a grouped output,
    e+ e- e+ e- shares the channels with e+ e- mu+ mu-, where it is not."""

    driver = """      program check_rows
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      integer nfksprocess,rows(nexternal,maxproc,fks_configs),nrows
      common/c_nfksprocess/nfksprocess
      common/c_rows/rows,nrows
      logical check_swap
      external check_swap
      integer electrons(nexternal),muons(nexternal),same(nexternal-1),
     &     swap(nexternal-1)
      data electrons/2,-2,-11,-11,11,11,21/,muons/2,-2,-11,-13,11,13,21/
      data same/1,2,3,4,5,6/,swap/1,2,4,3,6,5/
      nrows=2
      rows=spread(spread(electrons,2,maxproc),3,fks_configs)
      nfksprocess=1
      if (.not.check_swap(same).or..not.check_swap(swap)) stop 1
c     in another FKS configuration, in the second row of one, and in one
c     that is not integrated (its rows are those of the histories)
      rows(:,1,2)=muons
      if (.not.check_swap(same).or.check_swap(swap)) stop 2
      rows(:,1,2)=electrons
      rows(:,2,2)=muons
      if (check_swap(swap)) stop 3
      rows(:,2,2)=electrons
      rows(:,1,3)=muons
      if (.not.check_swap(swap)) stop 4
c     the configuration that gensym has selected stays so
      if (nfksprocess.ne.1) stop 5
      print *,'PASS'
      end

      subroutine leshouche_inc_chooser()
      implicit none
      include 'nexternal.inc'
      include 'genps.inc'
      include 'nFKSconfigs.inc'
      integer nfksprocess,rows(nexternal,maxproc,fks_configs),nrows
      common/c_nfksprocess/nfksprocess
      common/c_rows/rows,nrows
      integer idup(nexternal,maxproc),mothup(2,nexternal,maxproc),
     &     icolup(2,nexternal,maxflow),niprocs
      common /c_leshouche_inc/idup,mothup,icolup,niprocs
      idup=rows(:,:,nfksprocess)
      niprocs=nrows
      end
"""
    includes = {
        'nexternal.inc': ['integer nexternal,nincoming', 'parameter(nexternal=7,nincoming=2)'],
        'genps.inc': ['integer maxproc,maxflow', 'parameter(maxproc=2,maxflow=1)'],
        'nFKSconfigs.inc': ['integer fks_configs,fks_integrated',
                            'parameter(fks_configs=3,fks_integrated=2)'],
        'fks_info.inc': ['integer fks_i_d(3),fks_j_d(3)',
                         'data fks_i_d/7,7,7/,fks_j_d/1,2,1/']}

    def test_identical_particles_in_every_row(self):
        source = pathlib.Path(madgraph.MG5DIR, 'Template', 'NLO', 'SubProcesses',
                              'symmetry_fks_v3.f')
        with tempfile.TemporaryDirectory() as path:
            files = dict((name, ''.join('      %s\n' % line for line in lines))
                         for name, lines in self.includes.items())
            files['check.f'] = self.driver + fortran_routine(source, 'check_swap')
            for name, text in files.items():
                with open(os.path.join(path, name), 'w') as stream:
                    stream.write(text)
            build = subprocess.run(['gfortran', '-std=legacy', '-fcheck=all', 'check.f',
                                    '-o', 'check'], cwd=path, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            result = subprocess.run([os.path.join(path, 'check')], capture_output=True, text=True)
            self.assertEqual((result.returncode, result.stdout.strip()), (0, 'PASS'),
                             result.stderr)

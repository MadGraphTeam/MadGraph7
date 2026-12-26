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
class TestReadRowTopologies(unittest.TestCase):
    """The run time reads the topologies of the rows (U and V lines of
    configs_and_props_info.dat, common block of row_topologies.inc), and the S
    events take the propagators of their Born row from them."""

    # The Borns u u~ > e+ e- g (row 1) and d d~ > mu+ mu- g (row 2) with the
    # quark propagator -2, whose code is 81 in the merged process. The second
    # diagram vanishes for row 2.
    info = """# C -> MAPCONFIG_D
C      1      1      3
F      1     -1      1      2
D      5
D      4
S      1     -1      1           23
T      1     -2      1            2
M      1     -1      1           23
P      1     -1      1      2
C      1      0      2
# Underlying Born of nFKSprocess 1
U      1     -1      1           22
U      1     -2      1            2
U      1     -1      2           23
U      1     -2      2           -2
V      2      1      1
U      2     -1      1           22
U      2     -2      1            1
V      2      0      2
V      3      1      2
U      3     -1      1           22
U      3     -2      1            2
U      3     -1      2           23
U      3     -2      2           -2
"""
    driver = """      program check_topologies
      implicit none
      include 'genps.inc'
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'configs_and_props_decl.inc'
      include 'row_topologies.inc'
      double precision pmass(-nexternal:0,lmaxconfigs,0:fks_configs)
      double precision pwidth(-nexternal:0,lmaxconfigs,0:fks_configs)
      integer iforest(2,-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer sprop(-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer tprid(-max_branch:-1,lmaxconfigs,0:fks_configs)
      integer mapconfig(0:lmaxconfigs,0:fks_configs)
      common /c_configurations/pmass,pwidth,iforest,sprop,tprid
     $     ,mapconfig
      integer nfksprocess
      common/c_nfksprocess/nfksprocess
      integer itree(2,-max_branch:-1),codes(-max_branch:-1)
      double precision pmass_tree(-nexternal:0)
      double precision pwidth_tree(-nexternal:0)
      integer i,j,k,uborn_row
      external uborn_row
c     all that the reader has to reset
      uborn_prop=99
      vanishing=.true.
      uborn_vanishing=.true.
      call read_configs_and_props_info(mapconfig_d,iforest_d,sprop_d,
     $     tprid_d,pmass_d,pwidth_d,pow_d)
      print '(a,3i4)','mapconfig',mapconfig_d(1,0:2)
      print '(a,4i4)','real',iforest_d(1,:,-1,1),sprop_d(1,-1,1),
     $     tprid_d(1,-2,1)
      print '(a,2f6.1,i4)','props',pmass_d(1,-1,1),pwidth_d(1,-1,1),
     $     pow_d(1,-1,1)
      do i=1,fks_configs
         print '(a,i2,4l2)','vanishing',i,vanishing(:,i),
     $        uborn_vanishing(:,i)
         print '(a,i2,6i4)','uborn_prop',i,uborn_prop(:,:,i)
      enddo
      print '(a,3i4)','uborn_row',(uborn_row(i),i=1,fks_configs)
c     The propagators of the S events. The merged codes of the Born are
c     those of c_configurations.
      sprop=81
      do k=0,fks_configs
         do j=1,lmaxconfigs
            do i=-max_branch,-1
               iforest(:,i,j,k)=(/100*k+10*j-i,-i/)
               pmass(i,j,k)=100*k+10*j-i
               pwidth(i,j,k)=-pmass(i,j,k)
            enddo
         enddo
      enddo
      do i=1,fks_configs
         nfksprocess=i
         do j=1,lmaxconfigs
            codes=0
            call set_itree(j,.false.,itree,codes,pmass_tree,pwidth_tree)
            print '(a,2i2,3i4)','S',i,j,codes
            do k=-2,-1
               if (any(itree(:,k).ne.(/10*j-k,-k/)).or.
     $              pmass_tree(k).ne.10*j-k.or.
     $              pwidth_tree(k).ne.k-10*j) stop 1
            enddo
c     the H events have the codes of the reals, in the diagrams that
c     correspond to those of the Born (here in the inverse order)
            sprop(:,:,i)=200+i
            call set_itree(j,.true.,itree,codes,pmass_tree,pwidth_tree)
            print '(a,2i2,3i4)','H',i,j,codes
            if (itree(1,-1).ne.100*i+10*(3-j)+1) stop 2
         enddo
      enddo
      end

      double precision function get_mass_from_id(id)
      integer id
      get_mass_from_id=id+0.5d0
      end

      double precision function get_width_from_id(id)
      integer id
      get_width_from_id=id/10d0
      end
"""
    includes = {
        'nexternal.inc': ['integer nexternal,nincoming', 'parameter(nexternal=6,nincoming=2)'],
        'maxparticles.inc': ['integer max_branch', 'parameter(max_branch=3)'],
        'maxconfigs.inc': ['integer lmaxconfigs', 'parameter(lmaxconfigs=2)'],
        'genps.inc': ["include 'maxparticles.inc'", "include 'maxconfigs.inc'"],
        'nFKSconfigs.inc': ['integer fks_configs', 'parameter(fks_configs=3)'],
        'coupl.inc': [],
        'fks_info.inc': ['logical HAS_PHYSICAL_FKS_CLASSES',
                         'parameter(HAS_PHYSICAL_FKS_CLASSES=%s)',
                         'integer BORN_FKS_MAP_D(3)', 'data BORN_FKS_MAP_D/1,2,1/'],
        'real_from_born_configs.inc': ['integer real_from_born_conf(2,3)',
                                       'data real_from_born_conf/2,1,2,1,2,1/'],
        # as written by write_configs_and_props_info_declarations
        'configs_and_props_decl.inc': [
            'integer lmaxconfigs_used,max_branch_used',
            'parameter(lmaxconfigs_used=2,max_branch_used=3)',
            'integer mapconfig_d(3,0:lmaxconfigs_used)',
            'integer iforest_d(3,2,-max_branch_used:-1,lmaxconfigs_used)'] + [
                '%s %s_d(3,-max_branch_used:-1,lmaxconfigs_used)' % declaration
                for declaration in [
                    ('integer', 'sprop'), ('integer', 'tprid'), ('integer', 'pow'),
                    ('double precision', 'pmass'), ('double precision', 'pwidth')]]}

    def run_check(self, info, grouped):
        """The output lines of the driver, as lists of fields by their first one."""
        template = pathlib.Path(madgraph.MG5DIR, 'Template', 'NLO', 'SubProcesses')
        with tempfile.TemporaryDirectory() as path:
            files = dict((name, ''.join('      %s\n' % line for line in lines))
                         for name, lines in self.includes.items())
            files['fks_info.inc'] %= '.true.' if grouped else '.false.'
            files['configs_and_props_info.dat'] = info
            files['check.f'] = self.driver + ''.join(
                fortran_routine(template / source, name) for source, name in [
                    ('chooser_functions.f', 'read_configs_and_props_info'),
                    ('chooser_functions.f', 'uborn_row'),
                    ('add_write_info.f', 'set_itree')])
            for name, text in files.items():
                with open(os.path.join(path, name), 'w') as stream:
                    stream.write(text)
            shutil.copy(template / 'row_topologies.inc', path)
            build = subprocess.run(['gfortran', '-std=legacy', '-fcheck=all', 'check.f',
                                    '-o', 'check'], cwd=path, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stderr)
            result = subprocess.run([os.path.join(path, 'check')], cwd=path,
                                    capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        found = collections.defaultdict(list)
        for line in result.stdout.splitlines():
            found[line.split()[0]].append(' '.join(line.split()[1:]))
        # the other lines of the file are read as before
        self.assertEqual(found['mapconfig'], ['2 3 0'])
        self.assertEqual(found['real'], ['5 4 23 2'])
        self.assertEqual(found['props'], ['23.5 2.3 2'])
        # the H events: sprop(-3:-1) of the real
        self.assertEqual(found['H'], ['%d %d %s' % (i, j, ' '.join([str(200 + i)]*3))
                                      for i in (1, 2, 3) for j in (1, 2)])
        return found

    def test_born_rows(self):
        found = self.run_check(self.info, True)
        # FKS configuration, real diagrams 1 and 2, Born diagrams 1 and 2
        self.assertEqual(found['vanishing'], ['1 F F F F', '2 T F F T', '3 F T F F'])
        # propagators -3, -2 and -1 of the Born diagram 1, then of 2
        self.assertEqual(found['uborn_prop'], ['1 0 2 22 0 -2 23', '2 0 1 22 0 0 0',
                                               '3 0 2 22 0 -2 23'])
        self.assertEqual(found['uborn_row'], ['1 2 1'])
        # FKS configuration, diagram, propagators -3 (not set), -2 and -1: the
        # vanishing diagram keeps its merged codes
        self.assertEqual(found['S'], ['1 1 0 2 22', '1 2 0 -2 23',
                                      '2 1 0 1 22', '2 2 0 81 81',
                                      '3 1 0 2 22', '3 2 0 -2 23'])

    def test_output_without_rows(self):
        info = ''.join(line for line in self.info.splitlines(True) if line[0] not in 'UV')
        found = self.run_check(info, False)
        self.assertEqual(found['vanishing'], ['%d F F F F' % i for i in (1, 2, 3)])
        self.assertEqual(found['uborn_prop'], ['%d 0 0 0 0 0 0' % i for i in (1, 2, 3)])
        self.assertEqual(found['uborn_row'], ['0 0 0'])
        self.assertEqual(found['S'], ['%d %d 0 81 81' % (i, j)
                                      for i in (1, 2, 3) for j in (1, 2)])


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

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
"""Structure of NLO outputs with grouped flavours (gate G1 of
dev/plans/nlo_flavour_grouping_madmatrix_reactivation.md).

Every physical FKS sector of a grouped process must be one of the ungrouped
process, once, with the same underlying Born, the same identical-particle
factors of the real and the Born, the same number of equivalent FKS partons
and the same S-function pairs. The Borns, and the virtuals, must have the same
physical rows. How the sectors are shared out over FKS configurations may
differ, and is not compared here
(test_grouped_fks_configurations_are_the_ungrouped_ones does it)."""

from __future__ import absolute_import
import collections

import tests.unit_tests as unittest
import madgraph.interface.master_interface as MGCmd
import madgraph.fks.fks_common as fks_common
import madgraph.fks.fks_helas_objects as fks_helas


def row_key(pdgs, ninitial):
    """A physical process, whatever the order of its final legs."""
    return tuple(pdgs[:ninitial]), tuple(sorted(pdgs[ninitial:]))


def underlying_born(pdgs, i, j, ninitial, splitting_types):
    """The Born of the physical real process pdgs, for the FKS pair (i, j)."""
    pdg_i, pdg_j = pdgs[i - 1], pdgs[j - 1]
    boson = 22 if splitting_types == ['QED'] else 21
    if pdg_i in (21, 22):
        mother = pdg_j
    elif j <= ninitial:
        mother = boson if pdg_i == pdg_j else -pdg_i
    else:
        mother = boson if pdg_i == -pdg_j else pdg_i
    return row_key([mother if leg == j else pdg
                    for leg, pdg in enumerate(pdgs, 1) if leg != i], ninitial)


def structure(commands, grouped):
    """(sectors, pairs, Born rows, virtual rows) of an NLO process."""
    interface = MGCmd.MasterCmd()
    interface.options['nlo_flavor_grouping'] = True
    interface.no_notification()
    for line in ['set apply_flavor_grouping %s --no_save' % grouped,
                 'set low_mem_multicore_nlo_generation False --no_save'
                 ] + commands:
        interface.exec_cmd(line, errorhandling=False)

    sectors, borns, virtuals = [collections.Counter() for _ in range(3)]
    pairs = collections.defaultdict(set)

    def physical_rows(matrix_element):
        if grouped:
            return matrix_element.get_external_flavors(return_pdgs=True)[1]
        return [[leg['id'] for leg in process.get_legs_with_decays()]
                for process in matrix_element['processes']]

    for element in fks_helas.FKSHelasMultiProcess(
            interface._fks_multi_proc).get_matrix_elements():
        ninitial = element.get_nexternal_ninitial()[1]
        borns.update(row_key(row, ninitial)
                     for row in physical_rows(element.born_me))
        if element.virt_matrix_element:
            virtuals.update(row_key(row, ninitial) for row in
                            physical_rows(element.virt_matrix_element))
        for info in element.get_fks_info_list():
            i, j = info['fks_info']['i'], info['fks_info']['j']
            types = list(info['fks_info']['splitting_type'])
            real = element.real_processes[info['n_me'] - 1]
            reals = fks_common.physical_fks_processes(real.matrix_element, info)
            if grouped:
                rows = info['flavor_class']['class_rows']
                born_rows = [row_key(row['born_pdgs'], ninitial) for row in rows]
                rows = [row['real_pdgs'] for row in rows]
                born = fks_common.physical_fks_processes(
                    element.born_me, info, 'born')[0]
                factors = (reals[0].identical_particle_factor(),
                           born.identical_particle_factor())
            else:
                rows = physical_rows(real.matrix_element)
                born_rows = [underlying_born(row, i, j, ninitial, types)
                             for row in rows]
                factors = (real.matrix_element['identical_particle_factor'],
                           element.born_me['identical_particle_factor'])
            for row, born_row in zip(rows, born_rows):
                final = row[ninitial:]
                orbit = (final.count(row[i - 1]), 1 if j <= ninitial else
                         final.count(row[j - 1]) - (row[i - 1] == row[j - 1]))
                position = j if j <= ninitial else 0
                sectors[row_key(row, ninitial), row[i - 1], row[j - 1],
                        position, born_row, tuple(types), factors, orbit] += 1
                label = lambda leg: (row[leg - 1],
                                     leg if leg <= ninitial else 0)
                fks_j_from_i = fks_common.physical_fks_j_from_i(
                    real, {'flavor_class': {'real_pdgs': row}})
                pairs[row_key(row, ninitial)].add(tuple(sorted(
                    tuple(sorted((label(a), label(b))))
                    for a, legs in fks_j_from_i.items() for b in legs)))
    return sectors, dict(pairs), borns, virtuals


class TestNLOGroupingStructure(unittest.TestCase):
    """Grouped and ungrouped NLO processes have the same physical content."""

    def check(self, commands, nsectors, nborns):
        found = dict((grouped, structure(
                          ['import model loop_sm-no_b_mass'] + commands, grouped))
                     for grouped in (False, True))
        # numbers first: an empty process would agree with an empty one
        self.assertEqual(sum(found[False][0].values()), nsectors)
        self.assertEqual(sum(found[False][2].values()), nborns)
        for name, grouped, ungrouped in zip(
                ('FKS sectors', 'S-function pairs', 'Born rows', 'virtual rows'),
                found[True], found[False]):
            self.assertEqual(grouped, ungrouped, name)
        self.assertEqual(max(found[True][0].values()), 1)
        self.assertEqual(max(found[True][2].values()), 1)
        return found[True]

    def test_grouped_structure_identical_quarks(self):
        """Rows with and without identical quarks in one directory."""
        sectors = self.check(['define q1 = u d', 'define q2 = u s',
                              'define q3 = d s',
                              'generate q1 q2 > q1 q3 [real=QCD]'], 18, 3)[0]
        # u u > u u has no place in these labels, d s > d s has
        self.assertNotIn(((2, 2), (2, 2)), [key[4] for key in sectors])

    def test_grouped_structure_partial_labels(self):
        """Labels that leave out members of a merged group, on every leg."""
        self.check(['define x = u u~ d', 'define y = d d~ u~ g',
                    'generate e+ e- > x y [real=QCD]'], 4, 2)
        self.check(['define q = u d s', 'define r = d b',
                    'generate q r > q r [real=QCD]'], 35, 6)

    def test_grouped_structure_gluon_splitting(self):
        """The quarks of g > Q Q~ pair with an initial u only for u and u~."""
        self.check(['define x = g u~', 'define y = g u d',
                    'generate u x > z y [real=QCD]'], 24, 2)

    def test_grouped_structure_leptons(self):
        """Merged leptons: rows with identical leptons, and a label that
        leaves out the muon of one side."""
        self.check(['define lp = e+ mu+', 'define lm = e- mu- ta-',
                    'generate u u~ > lp lm lp lm [real=QCD]'], 12, 3)

    def test_grouped_structure_two_process_lines(self):
        """Two lines with the merged quarks, and other final leptons."""
        self.check(['define p = g u d s c b u~ d~ s~ c~ b~',
                    'generate p p > e+ e- [real=QCD]',
                    'add process p p > mu+ mu- [real=QCD]'], 80, 20)

    def test_grouped_structure_virtual_rows(self):
        """The virtual has the rows of the Born (K26)."""
        found = self.check(['define q = u d', 'generate u q > u q [QCD]'], 11, 2)
        self.assertEqual(found[3], found[2])
        self.assertEqual(len(found[3]), 2)


if __name__ == '__main__':
    unittest.unittest.main()

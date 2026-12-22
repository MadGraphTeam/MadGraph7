################################################################################
#
# Copyright (c) 2009 The MadGraph7 Development team and Contributors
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
"""Tests of the toy running model tests/input_files/loop_sm_runningZe.

loop_sm plus one parameter evolved by running.py, cZe (block RUNTOY), on the
two couplings of the Z e+ e- vertex only, and no four-fermion vertex: the NLO
flavour grouping keeps the model grouped, and the real emission of grouped
Drell-Yan, q q~ > e+ e- g, depends on a running coupling.

Only the model import: the couplings of q q~ > e+ e- g are read from the
vertices of the grouped model, without any process generation.
"""

from __future__ import absolute_import

import cmath
import os

import tests.unit_tests as unittest
import madgraph
import madgraph.core.base_objects as base_objects
import madgraph.models.import_ufo as import_ufo

pjoin = os.path.join

MODEL_PATH = pjoin(madgraph.MG5DIR, 'tests', 'input_files', 'loop_sm_runningZe')


class ToyRunningModelTest(unittest.TestCase):
    """The default restriction of loop_sm_runningZe, with flavour grouping."""

    @classmethod
    def setUpClass(cls):
        cls.model = import_ufo.import_model(
            MODEL_PATH, options={'apply_flavor_grouping': True})

    def vertex_couplings(self, physical):
        """Couplings of the tree-level vertex joining the particles of
        `physical` (PDG codes, sign ignored), for these physical flavours: a
        merged particle stands for each of its members, the flavour coupling
        of a merged vertex is read at the entry of these flavours."""

        merged = self.model.get('merged_particles')

        def resolve(pdg):
            for code, members in merged.items():
                if abs(pdg) in members:
                    return code, members.index(abs(pdg)) + 1
            return abs(pdg), 0

        flavour = dict(resolve(pdg) for pdg in physical)
        target = sorted(resolve(pdg)[0] for pdg in physical)
        couplings = set()
        found = False
        for inter in self.model.get('interactions'):
            if inter.get('type') != 'base':
                continue
            codes = [abs(p.get('pdg_code')) for p in inter.get('particles')]
            if sorted(codes) != target:
                continue
            found = True
            entry = tuple(flavour[code] for code in codes)
            for coup in inter.get('couplings').values():
                if isinstance(coup, base_objects.FLV_Coupling):
                    couplings.update(name for key, name in
                                     coup.get('flavors').items()
                                     if tuple(key) == entry)
                else:
                    couplings.add(coup)
        self.assertTrue(found, 'no vertex %s in the model' % (physical,))
        self.assertTrue(couplings, 'no coupling for flavours %s' % (physical,))
        return couplings

    def real_emission_couplings(self, quark, lepton=11):
        """Couplings of q q~ > l+ l- g at tree level: the q q~ g, q q~ A,
        q q~ Z, l+ l- A and l+ l- Z vertices."""

        couplings = set()
        for vertex in [(quark, quark, 21), (quark, quark, 22),
                       (quark, quark, 23), (lepton, lepton, 22),
                       (lepton, lepton, 23)]:
            couplings |= self.vertex_couplings(vertex)
        return couplings

    def test_grouping_kept(self):
        """No four-fermion vertex: the light quarks are merged, as the NLO
        flavour grouping needs."""

        model = self.model
        self.assertIsNone(model.get_flavor_grouping_unsupported_reason())
        self.assertIn([1, 2, 3, 4], list(model.get('merged_particles').values()))

    def test_running_setup(self):
        """One RGE term (cZe with itself, times aS) and its block RUNTOY at
        Q= 91.188; the restriction keeps cZe free (default value 1) and keeps
        muprime apart from MU_R."""

        model = self.model
        elements = model.get('running_elements')
        self.assertEqual(len(elements), 1)
        self.assertEqual([[p.name for p in objs] for objs in elements[0].run_objects],
                         [['cZe', 'cZe', 'aS']])
        self.assertAlmostEqual(eval(elements[0].value).real, -1. / (2 * cmath.pi))
        self.assertEqual(model.get_running(), [set(['cZe'])])
        self.assertEqual(model.get_running_blocks(), set(['RUNTOY']))
        self.assertEqual(model.get_scale_dependent_parameters(), set(['aS', 'cZe']))

        external = dict((p.name, p) for p in model['parameters'][('external',)])
        cze = external['mdl_cZe']
        self.assertEqual((cze.lhablock.upper(), list(cze.lhacode)), ('RUNTOY', [1]))
        self.assertEqual(cze.scale, 91.188)
        self.assertEqual(model.get('parameter_dict')['mdl_cZe'], 1)
        muprime = external['mdl_muprime']
        self.assertEqual((muprime.lhablock.upper(), list(muprime.lhacode)), ('LOOP', [2]))
        self.assertIn('MU_R', external)

    def test_real_emission_runs(self):
        """q q~ > e+ e- g depends on cZe, through the Z e+ e- vertex only:
        get_rge_parameters_used gives cZe and get_running its block."""

        model = self.model
        for quark in [1, 2]:
            couplings = self.real_emission_couplings(quark)
            self.assertEqual(couplings & set(['GC_21_cZe', 'GC_24_cZe']),
                             set(['GC_21_cZe', 'GC_24_cZe']))
            used = model.get_rge_parameters_used(couplings)
            self.assertEqual(used, set(['cZe']))
            self.assertEqual(model.get_running(used), [set(['cZe'])])

        self.assertEqual(self.vertex_couplings((11, 11, 23)),
                         set(['GC_21_cZe', 'GC_24_cZe']))
        # the muon keeps the couplings of loop_sm, which do not run
        self.assertEqual(model.get_rge_parameters_used(
            self.real_emission_couplings(2, lepton=13)), set())

    def test_quark_line_does_not_run(self):
        """The quark vertices (hence the QCD virtual and its counterterms,
        on the quark line only) and every counterterm vertex do not depend
        on cZe."""

        model = self.model
        for quark in [1, 2, 3, 4]:
            couplings = set()
            for boson in [21, 22, 23]:
                couplings |= self.vertex_couplings((quark, quark, boson))
            self.assertEqual(model.get_rge_parameters_used(couplings), set())

        ct_couplings = set()
        for inter in model.get('interactions'):
            if inter.get('type') == 'base':
                continue
            for coup in inter.get('couplings').values():
                if isinstance(coup, base_objects.FLV_Coupling):
                    ct_couplings.update(coup.get_all_couplings())
                else:
                    ct_couplings.add(coup)
        self.assertTrue(ct_couplings)
        self.assertEqual(model.get_rge_parameters_used(ct_couplings), set())

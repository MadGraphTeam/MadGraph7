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
"""The toponium Fock states added at load time to an onia model with a top
quark and no bound state of it (madgraph/models/toponium_states.py)."""

import os
import shutil
import tempfile

import madgraph.models.import_boundstates as import_boundstates
import madgraph.models.toponium_states as toponium_states
import tests.unit_tests as unittest

OBJECT_LIBRARY = '''
all_boundstates = []

class Boundstate(object):
    def __init__(self, pdg_code, name, particles, principal, spin, orbital, J,
                 color, charge, texname, **options):
        self.pdg_code, self.name, self.particles = pdg_code, name, particles
        self.principal, self.spin, self.orbital, self.J = principal, spin, orbital, J
        self.color, self.charge, self.texname = color, charge, texname
        for key, value in options.items():
            setattr(self, key, value)
        all_boundstates.append(self)
'''

BOUNDSTATE = '''
%s = Boundstate(pdg_code = %d, name = '%s', particles = ['%s','%s~'], mass = %s,
    principal = 1, spin = 1, orbital = 0, J = 0, color = 1, charge = 0,
    ldme = 1.0, texname = '%s')
'''

TOP = '''
t = Particle(pdg_code = 6,
             name = 't',
             antiname = 't~',
             spin = 2)
'''


class TestToponiumStates(unittest.TestCase):

    def setUp(self):
        self.path = tempfile.mkdtemp(prefix='ufo_toponium_')

    def tearDown(self):
        shutil.rmtree(self.path)

    def write_ufo(self, states, top=True):
        """A minimal UFO: object_library.py, boundstates.py with `states`
        [(python name, pdg, name, quark, mass)], particles.py."""
        with open(os.path.join(self.path, 'object_library.py'), 'w') as fsock:
            fsock.write(OBJECT_LIBRARY)
        with open(os.path.join(self.path, 'boundstates.py'), 'w') as fsock:
            fsock.write('from object_library import all_boundstates, Boundstate\n')
            for var, pdg, name, quark, mass in states:
                fsock.write(BOUNDSTATE % (var, pdg, name, quark, quark, mass, var))
        with open(os.path.join(self.path, 'particles.py'), 'w') as fsock:
            fsock.write(TOP if top else "c = Particle(pdg_code = 4,\n  name = 'c',\n  antiname = 'c~')\n")

    def test_added_to_onia_model_with_top(self):
        self.write_ufo([('etac', 441, 'etac(1|1S01)', 'c', 2.98)])
        states = import_boundstates.get_boundstates_ufo(self.path)
        self.assertEqual(len(states), 1 + len(toponium_states.STATES))
        tops = [s for s in states if s.particles == ['t', 't~']]
        self.assertEqual(len(tops), 18)
        self.assertEqual(set(s.pdg_code for s in tops), toponium_states.PDG_CODES)
        by_name = dict((s.name, s) for s in tops)
        etat = by_name['etat(1|1S01)']
        self.assertEqual((etat.pdg_code, etat.spin, etat.orbital, etat.J, etat.color),
                         (661, 1, 0, 0, 1))
        self.assertEqual(etat.mass, 345.2)
        chit2 = by_name['chit2(1|3P21)']
        self.assertEqual((chit2.pdg_code, chit2.spin, chit2.orbital, chit2.J), (665, 3, 1, 2))
        # the octets 0.2 GeV above the singlets, unit LDMEs
        for state in tops:
            self.assertEqual(state.mass, 345.2 if state.color == 1 else 345.4)
            self.assertEqual(state.ldme, 1.0)
        # all singlets named after their hadron, each octet with a singlet
        singlets = set(s.name.split('(')[0] for s in tops if s.color == 1)
        self.assertEqual(singlets, set(['etat', 'psit', 'ht', 'chit0', 'chit1', 'chit2']))
        for state in tops:
            self.assertIn(state.name.split('(')[0], singlets)
        # loading again gives the same states, not twice as many
        self.assertEqual(len(import_boundstates.get_boundstates_ufo(self.path)), 19)

    def test_not_added(self):
        # the model has toponium already (loop_sm_onia)
        self.write_ufo([('etac', 441, 'etac(1|1S01)', 'c', 2.98),
                        ('etat', 661, 'etat(1|1S01)', 't', 345.2)])
        names = [s.name for s in import_boundstates.get_boundstates_ufo(self.path)]
        self.assertEqual(names, ['etac(1|1S01)', 'etat(1|1S01)'])
        # one of their PDG codes is taken
        self.write_ufo([('etac', 441, 'etac(1|1S01)', 'c', 2.98),
                        ('other', 663, 'X(1|3S11)', 'c', 3.1)])
        self.assertEqual(len(import_boundstates.get_boundstates_ufo(self.path)), 2)
        # no top quark in the model
        self.write_ufo([('etac', 441, 'etac(1|1S01)', 'c', 2.98)], top=False)
        self.assertEqual(len(import_boundstates.get_boundstates_ufo(self.path)), 1)
        # no Fock state at all: not an onia model
        self.write_ufo([])
        self.assertEqual(import_boundstates.get_boundstates_ufo(self.path), [])

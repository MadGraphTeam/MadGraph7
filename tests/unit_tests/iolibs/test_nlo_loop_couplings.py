"""The couplings of an NLO output that only the virtual reads.

The R2 and UV counterterms that depend on alpha_s are computed when the
virtual asks for them (updateloop, BinothLHA.f), not at each scale."""

import os
import re
import shutil
import subprocess
import tempfile

import tests.unit_tests as unittest
import madgraph.iolibs.export_v4 as export_v4
import madgraph.models.import_ufo as import_ufo


class TestNLOLoopCouplings(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.model = import_ufo.import_model('loop_sm-no_b_mass')
        cls.dependent = [c for key, couplings in cls.model['couplings'].items()
                         if 'aS' in key for c in couplings]
        cls.directory = tempfile.mkdtemp(prefix='mg-loop-couplings-')
        cls.addClassCleanup(shutil.rmtree, cls.directory)

    def write(self, export_format, vector_size=0):
        path = os.path.join(self.directory, '%s_%d' % (export_format, vector_size))
        os.makedirs(path, exist_ok=True)
        opt = {'export_format': export_format, 'mp': not vector_size, 'complex_mass': False,
               'loop_induced': False, 'output_options': {'vector_size': vector_size}}
        builder = export_v4.UFO_model_to_mg4(self.model, path, opt)
        builder.build([c.name for c in self.dependent])
        return builder, path

    def test_only_the_virtual_computes_its_couplings(self):
        for vector_size in (0, 4):
            builder, path = self.write('FKS5_optimized', vector_size)
            always, virtual = set(), set()
            for name in os.listdir(path):
                if not re.match(r'couplings\d+\.f$', name):
                    continue
                found = always
                for line in open(os.path.join(path, name)):
                    line = line.strip().upper()
                    if line == 'IF (UPDATELOOP) THEN':
                        found = virtual
                    elif line == 'ENDIF':
                        found = always
                    match = re.match(r'(\w+)(?:\(VECID\))? = ', line)
                    if match:
                        found.add(match.group(1).lower())
            names = {c.name.lower() for c in self.dependent}
            tree = {name for name in names if re.match(r'gc_\d+$', name)}
            self.assertEqual(len(tree), 3)
            self.assertEqual(always & names, tree)
            self.assertEqual(virtual, names - tree)

    def test_other_outputs_compute_them_at_each_update(self):
        for export_format in ('madloop_optimized', 'standalone_fortran'):
            builder, path = self.write(export_format)
            self.assertEqual(builder.coups_dep_loop, set())
            for name in os.listdir(path):
                if re.match(r'(mp_)?couplings\d+\.f$', name):
                    self.assertNotIn('UPDATELOOP', open(os.path.join(path, name)).read().upper())

    def test_a_tree_level_coupling_is_never_skipped(self):
        """Whatever its name is."""
        builder = export_v4.UFO_model_to_mg4(self.model, self.directory, {'export_format': 'FKS5_optimized'})
        names = {c.name for c in self.dependent}
        coupling = next(c for i in self.model['interactions'] if i.is_R2()
                        for c in i['couplings'].values() if isinstance(c, str) and c in names)
        same = [i for i in self.model['interactions'] if coupling in i['couplings'].values()]
        types = [i['type'] for i in same]
        try:
            for i in same:
                i['type'] = 'base'
            builder.refactorize([c.name for c in self.dependent])
        finally:
            for i, kind in zip(same, types):
                i['type'] = kind
        self.assertNotIn(coupling, builder.coups_dep_loop)
        self.assertTrue(builder.coups_dep_loop)

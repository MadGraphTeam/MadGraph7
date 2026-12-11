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
"""Counterterms of models/loop_sm and its test copy loop_smgrav that a re-sync
must keep, and pyAmpliCol's recognition of models/loop_sm."""
from __future__ import absolute_import

import cmath  # noqa: F401  (the UFO modules import it with a reduced sys.path)
import os

import tests.unit_tests as unittest

import madgraph.models as ufomodels

_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.realpath(__file__)))))
LOOP_SM = os.path.join(_root, 'models', 'loop_sm')
LOOP_SMGRAV = os.path.join(_root, 'tests', 'input_files', 'loop_smgrav')


def _ct_vertices(model, particles, kind):
    """The counterterm vertices of `kind` ('R2' or 'UV') with these particles."""
    wanted = sorted(particles)
    return [v for v in model.all_CTvertices
            if v.type == kind and sorted(p.name for p in v.particles) == wanted]


class TestLoopSMCounterterms(unittest.TestCase):
    """models/loop_sm and tests/input_files/loop_smgrav."""

    def test_loop_sm_gggpgm_r2_quarter(self):
        """The seven R2 couplings of g g G+ G- carry the factor 1/4: their
        Vector_/Axial_ parameters are twice the q q' G+ couplings, so without
        it the vertex is four times too large."""
        for path in (LOOP_SM, LOOP_SMGRAV):
            model = ufomodels.load_model(path)
            couplings = [c for c in model.all_couplings
                         if c.name.startswith('R2_GGGpGm_')]
            self.assertEqual(len(couplings), 7, path)
            for coupling in couplings:
                self.assertTrue(
                    coupling.value.startswith('complex(0,1)*(1.0/4.0)*'),
                    '%s: %s = %s' % (path, coupling.name, coupling.value))

    def test_loop_sm_cdg_tdg_counterterms(self):
        """The QCD R2 and UV counterterm vertices of c~ d G+ and t~ d G+
        exist, on the chirality of their tree vertices, as those of
        c~ s G+ and t~ s G+ (their partners d~ c G- and d~ t G- exist too)."""
        expected = {
            ('c', 'R2'): '(-I2x12)*(R2MixedFactor*2.0)',
            ('t', 'R2'): '(-I2x13)*(R2MixedFactor*2.0)',
            ('c', 'UV'): '(-I2x12)*(UV_yuk_c)',
            ('t', 'UV'): '(-I2x13)*(UV_yuk_t)',
        }
        for path in (LOOP_SM, LOOP_SMGRAV):
            model = ufomodels.load_model(path)
            for (quark, kind), value in sorted(expected.items()):
                label = '%s: %s %s~ d G+' % (path, kind, quark)
                vertices = _ct_vertices(model, [quark + '~', 'd', 'G+'], kind)
                self.assertEqual(len(vertices), 1, label)
                vertex = vertices[0]
                self.assertEqual([l.name for l in vertex.lorentz], ['FFS3'], label)
                self.assertEqual([c.value for c in vertex.couplings.values()],
                                 [value], label)
                self.assertEqual(
                    sorted(p.name for p in vertex.loop_particles[0][0]),
                    sorted(['G', quark, 'd']), label)
                self.assertEqual(
                    len(_ct_vertices(model, ['d~', quark, 'G-'], kind)), 1,
                    label + ' (partner)')

    def test_loop_sm_shipped_pyamplicol_profile(self):
        """pyAmpliCol recognises models/loop_sm as its shipped loop_sm (the
        first digest of the profile), so a [QCD] request on it needs no
        [loop.model]. A re-sync that reorders or respells the declarations
        changes the digest. Skipped where pyAmpliCol is not installed, unless
        MG7_REQUIRE_PYAMPLICOL is set (the installer job of pyamplicol.yml)."""
        try:
            from pyamplicol.loops.shipped_profiles import (
                shipped_loop_profile, source_declarations_digest)
            from pyamplicol.models.loop_import import load_raw_loop_model
        except ImportError as error:
            if os.environ.get('MG7_REQUIRE_PYAMPLICOL'):
                raise
            self.skipTest('pyAmpliCol is not importable: %s' % error)
        raw = load_raw_loop_model(LOOP_SM, restriction='default')
        profile = shipped_loop_profile(raw)
        self.assertIsNotNone(profile, source_declarations_digest(raw))
        self.assertEqual(source_declarations_digest(raw),
                         profile.source_digests[0])


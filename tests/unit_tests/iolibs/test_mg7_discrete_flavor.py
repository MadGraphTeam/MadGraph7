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
"""The mg7 launcher's discrete flavor sampler.

The Integrand conditions the flavor probabilities on the PDF prior, and only
passes that condition when there are PDFs.  A leptonic process (or a decay)
with more than one flavor index -- `z > q q~` with both u- and d-type rows --
used to declare the prior anyway and died building the event generator with
"keys and values must have the same size".  So did the MadNIS training, which
replaces the sampler by a flow with the same inputs.
"""
from __future__ import absolute_import
import types
import unittest
from unittest import mock

from madgraph.mg7 import bootstrap as mg7_bootstrap

# Importing launch without a compiled madspace starts the madspace build, and
# test_manager imports every unit test module while collecting: check first.
launch = None
if mg7_bootstrap.madspace_is_installed():
    try:
        import madgraph.mg7.launch as launch
        import madspace as ms
    except Exception as error:
        launch = None
        import_error = error


@unittest.skipIf(launch is None, 'madspace not available')
class TestDiscreteFlavorPrior(unittest.TestCase):

    @staticmethod
    def stub(leptonic):
        process = types.SimpleNamespace(
            leptonic=leptonic, contexts=[],
            run_card={'phasespace': {'adaptive_symmetry_sampling': False}})
        return types.SimpleNamespace(process=process)

    def build(self, leptonic):
        sym, flavor = launch.MadgraphSubprocess.build_discrete(
            self.stub(leptonic), 1, 2, 'test')
        self.assertIsNone(sym)
        return flavor

    def test_leptonic_has_no_prior(self):
        """random input only: no PDF prior to condition on"""
        flavor = self.build(leptonic=True)
        self.assertEqual(len(flavor.forward_function().inputs), 1)

    def test_hadronic_has_prior(self):
        """random input + the PDF prior"""
        flavor = self.build(leptonic=False)
        self.assertEqual(len(flavor.forward_function().inputs), 2)

    def test_single_flavor_has_no_sampler(self):
        sym, flavor = launch.MadgraphSubprocess.build_discrete(
            self.stub(True), 1, 1, 'test')
        self.assertIsNone(flavor)


@unittest.skipIf(launch is None, 'madspace not available')
class TestMadnisFlavorPrior(unittest.TestCase):
    """The flavour flow of MadNIS has the inputs of the sampler it replaces."""

    def build(self, leptonic):
        from madgraph.mg7 import subprocess_madmatrix
        madnis = {
            'flow_spline_bins': 4, 'flow_layers': 1, 'flow_activation': 'relu',
            'flow_invert_spline': False, 'flavor_levels': False,
            'discrete_layers': 1, 'discrete_activation': 'relu',
            'nn_float_precision': 'float32',
        }
        process = types.SimpleNamespace(
            leptonic=leptonic, contexts=[None], run_seed=1,
            run_card={'madnis': madnis})
        cls = launch.MadgraphSubprocess
        stub = types.SimpleNamespace(
            process=process, subproc_id=0, meta={'flavors': [0, 1]},
            madnis_settings={'flow_hidden_dim': 4, 'flow_layers': 1,
                             'discrete_hidden_dim': 4},
            build_cwnet=lambda count: None)
        stub.activation = types.MethodType(cls.activation, stub)
        stub.nn_precision = types.MethodType(cls.nn_precision, stub)
        channel = subprocess_madmatrix.Channel(
            phasespace_mapping=types.SimpleNamespace(random_dim=lambda: 2),
            adaptive_mapping=None, discrete_sym=None, discrete_flavor=object(),
            channel_weight_indices=None, name='0', active_flavors=[0, 1])
        phasespace = subprocess_madmatrix.PhaseSpace(
            mode='both', channels=[channel], symfact=[None])
        # the weights of the networks are not needed: no context to put them in
        with mock.patch.object(ms.Flow, 'initialize_globals'), \
                mock.patch.object(ms.DiscreteFlow, 'initialize_globals'):
            trained = cls.build_madnis(stub, phasespace)
        return trained.channels[0].discrete_flavor

    def test_leptonic_has_no_prior(self):
        """random input + the latent of the phase-space flow"""
        flavor = self.build(leptonic=True)
        self.assertEqual(len(flavor.forward_function().inputs), 2)

    def test_hadronic_has_prior(self):
        """random input + the PDF prior + the latent of the phase-space flow"""
        flavor = self.build(leptonic=False)
        self.assertEqual(len(flavor.forward_function().inputs), 3)


if __name__ == '__main__':
    unittest.main()

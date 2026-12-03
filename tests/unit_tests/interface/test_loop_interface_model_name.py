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
"""Unit tests for the model reload of madgraph.interface.loop_interface"""

import os
import tempfile

import tests.unit_tests as unittest
from madgraph import MG5DIR
import madgraph.interface.loop_interface as loop_interface


class _FakeModel(object):
    """what get_model_import_name reads of a model"""

    def __init__(self, name, modelpath):
        self.values = {'name': name}
        if modelpath:
            self.values['modelpath'] = modelpath
            self.values['modelpath+restriction'] = os.path.join(
                os.path.dirname(modelpath), name)

    def get(self, key):
        if key not in self.values:
            raise Exception('path not valid anymore.')
        return self.values[key]


class TestModelImportName(unittest.TestCase):
    """The model reloaded without flavour grouping must be found again, also
    when it was imported by an absolute path."""

    def import_name(self, name, modelpath):
        interface = loop_interface.CommonLoopInterface.__new__(
            loop_interface.CommonLoopInterface)
        interface._curr_model = _FakeModel(name, modelpath)
        return interface.get_model_import_name()

    def test_model_of_models_keeps_its_name(self):
        path = os.path.join(MG5DIR, 'models', 'loop_sm')
        self.assertEqual(self.import_name('loop_sm-no_b_mass', path),
                         'loop_sm-no_b_mass')

    def test_model_imported_by_path_keeps_its_path(self):
        with tempfile.TemporaryDirectory() as tmp:
            for directory in ('my_model', 'loop_sm'):
                path = os.path.join(tmp, directory)
                os.mkdir(path)
                name = directory + '-no_b_mass'
                self.assertEqual(self.import_name(name, path),
                                 os.path.join(tmp, name))

    def test_symlinked_model_keeps_its_name(self):
        """models/<name> may be a link to a directory of another name, next
        to a different model of that name: the name finds the right one"""
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as tmp:
            os.mkdir(os.path.join(tmp, 'models'))
            os.mkdir(os.path.join(tmp, 'ext'))
            os.mkdir(os.path.join(tmp, 'ext', 'foo_v2'))
            os.mkdir(os.path.join(tmp, 'ext', 'foo'))
            os.symlink(os.path.join(tmp, 'ext', 'foo_v2'), os.path.join(tmp, 'models', 'foo'))
            # import_ufo records dirname(realpath(path)) + basename(path): ext/foo
            with mock.patch.object(loop_interface, 'MG5DIR', tmp):
                self.assertEqual(self.import_name('foo-no_b_mass', os.path.join(tmp, 'ext', 'foo')),
                                 'foo-no_b_mass')

    def test_pythonpath_model_keeps_its_name(self):
        import unittest.mock as mock
        with tempfile.TemporaryDirectory() as tmp:
            directory = os.path.join(tmp, 'My Models')
            os.makedirs(os.path.join(directory, 'zz_test_pp'))
            with mock.patch.dict(os.environ, {'PYTHONPATH': directory}):
                self.assertEqual(
                    self.import_name('zz_test_pp-no_b_mass', os.path.join(directory, 'zz_test_pp')),
                    'zz_test_pp-no_b_mass')

    def test_path_with_spaces_is_escaped(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'My Models', 'zz_test_sp')
            os.makedirs(path)
            name = self.import_name('zz_test_sp-no_b_mass', path)
            self.assertEqual(name, os.path.join(tmp, 'My\\ Models', 'zz_test_sp-no_b_mass'))
            from madgraph.interface.extended_cmd import Cmd
            self.assertEqual(Cmd.split_arg('model ' + name)[1],
                             os.path.join(tmp, 'My Models', 'zz_test_sp-no_b_mass'))

    def test_unknown_path_falls_back_to_name(self):
        self.assertEqual(self.import_name('sm', None), 'sm')

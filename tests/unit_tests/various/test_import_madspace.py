"""tests.import_madspace(), the gate of every mg7 test.

When it cannot find the bundled madspace the mg7 tests skip, and a skip looks
like a success. So check that it does ask madgraph.mg7.bootstrap. CI cannot
tell otherwise: it has madspace/install on PYTHONPATH, where the plain import
finds it too.
"""

import sys
import types
import unittest
from unittest import mock

import tests
from madgraph.mg7 import bootstrap


class TestImportMadspace(unittest.TestCase):

    def setUp(self):
        # A stand-in, so that no compiled madspace gets loaded in (or is
        # needed by) the test process.
        self.madspace = types.ModuleType('madspace')
        self.calls = mock.Mock()
        for patcher in (
                mock.patch.dict(sys.modules, {'madspace': self.madspace}),
                mock.patch.object(bootstrap, 'ensure_madspace',
                                  self.calls.ensure_madspace),
                mock.patch.object(bootstrap, 'drop_install_path',
                                  self.calls.drop_install_path)):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_import_madspace_uses_the_bundled_build(self):
        with mock.patch.object(bootstrap, 'madspace_is_installed',
                               return_value=True):
            self.assertIs(tests.import_madspace(), self.madspace)
        self.assertEqual(self.calls.mock_calls,
                         [mock.call.ensure_madspace(interactive=False),
                          mock.call.drop_install_path()])

    def test_import_madspace_never_installs(self):
        with mock.patch.object(bootstrap, 'madspace_is_installed',
                               return_value=False):
            self.assertIs(tests.import_madspace(), self.madspace)
        self.assertEqual(self.calls.mock_calls, [])

    def test_import_madspace_reports_a_broken_bootstrap(self):
        with mock.patch.object(bootstrap, 'madspace_is_installed',
                               side_effect=RuntimeError('broken')):
            self.assertRaises(RuntimeError, tests.import_madspace)


if __name__ == '__main__':
    unittest.main()

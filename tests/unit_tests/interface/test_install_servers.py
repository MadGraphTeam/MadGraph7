################################################################################
#
# Copyright (c) 2027 The MadGraph7 Development team and Contributors
#
# This file is a part of the MadGraph7 project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph7 license which should accompany this
# distribution.
#
################################################################################
"""The package lists that "install" reads from the two servers."""

import io
import os
import unittest
from unittest import mock

import madgraph.interface.master_interface as Cmd

OLD = b'Delphes3 http://ucl/old_delphes.tar.gz\n'
NEW = b'Delphes3 http://infn/delphes.tar.gz\nHEPToolsInstaller http://infn/HEPToolsInstaller.tar.gz\n'


class Answer(io.BytesIO):
    def getcode(self):
        return 200


class TestInstallServers(unittest.TestCase):

    def install(self, first, lists, environ={}):
        """The address of the HEPTools installer, and the servers that were read."""
        cmd = Cmd.MasterCmd()
        cmd.install_server = ['http://ucl/package_info.dat', 'http://infn/package_info.dat']
        read = []
        def urlopen(url):
            read.append(url.split('/')[2])
            if lists[read[-1]] is None:
                raise OSError('no answer')
            return Answer(lists[read[-1]])
        with mock.patch.dict(os.environ, environ), \
             mock.patch('urllib.request.urlopen', urlopen), \
             mock.patch('random.randint', lambda a, b: first), \
             mock.patch.object(Cmd.MasterCmd, 'advanced_install',
                               lambda self, name, address, **opts: address):
            os.environ.setdefault('MG5aMC_WWW', '')
            return cmd.cmd.do_install(cmd, 'collier'), read

    def test_outdated_list(self):
        """A server whose list has no HEPTools installer does not stop the installation"""
        for first in (0, 1):
            address, read = self.install(first, {'ucl': OLD, 'infn': NEW})
            self.assertEqual(address, 'http://infn/HEPToolsInstaller.tar.gz')
        self.assertEqual(self.install(1, {'ucl': OLD, 'infn': NEW})[1][0], 'infn')

    def test_bad_server(self):
        """Neither does one that does not answer, or answers with another page"""
        for bad in (None, b'<html> moved to another place </html>\n'):
            self.assertEqual(self.install(0, {'ucl': bad, 'infn': NEW})[0],
                             'http://infn/HEPToolsInstaller.tar.gz')

    def test_own_server(self):
        """The list of MG5aMC_WWW comes first"""
        address, read = self.install(0, {
            'ucl': OLD, 'infn': NEW,
            'own': b'HEPToolsInstaller http://own/HEPToolsInstaller.tar.gz\n'},
            {'MG5aMC_WWW': 'http://own'})
        self.assertEqual(address, 'http://own/HEPToolsInstaller.tar.gz')
        self.assertEqual(read[0], 'own')


if __name__ == '__main__':
    unittest.main()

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
################################################################################
"""The input of the soft and collinear tests has one answer per FKS
configuration.

test_soft_col_limits asks for a Born graph once per integrated FKS
configuration. The input used to hold a fixed 50 answers, so a flavour-grouped
directory with more (p p > e+ e- j: P0_gQ_Qemep has 70) stopped the compilation
at the end of the input.
"""

import os
import shutil
import tempfile
import types
import unittest

from madgraph.interface import amcatnlo_run_interface as run_interface


def write_nfksconfigs(subprocesses, p_dir, nconfs):
    """nFKSconfigs.inc as the NLO exporter writes it (FKS_INTEGRATED <=
    FKS_CONFIGS)."""
    directory = os.path.join(subprocesses, p_dir)
    os.makedirs(directory)
    with open(os.path.join(directory, 'nFKSconfigs.inc'), 'w') as stream:
        stream.write('      INTEGER FKS_CONFIGS,FKS_INTEGRATED\n'
                     '      PARAMETER(FKS_CONFIGS=%d,FKS_INTEGRATED=%d)\n'
                     % (nconfs, (nconfs + 1) // 2))


class TestSoftCollinearTestInput(unittest.TestCase):

    def setUp(self):
        self.me_dir = tempfile.mkdtemp()
        self.subprocesses = os.path.join(self.me_dir, 'SubProcesses')
        os.makedirs(self.subprocesses)
        self.cmd = types.SimpleNamespace(
            me_dir=self.me_dir, run_card={'parton_shower': 'PYTHIA8'})

    def tearDown(self):
        shutil.rmtree(self.me_dir)

    def write_input(self, test):
        run_interface.aMCatNLOCmd.write_test_input(self.cmd, test)
        with open(os.path.join(self.me_dir, '%s_input.txt' % test)) as stream:
            return stream.read().split('\n')

    def test_max_fks_configs(self):
        """The largest count of the P* directories, and at least the default."""
        self.assertEqual(run_interface.max_fks_configs(self.subprocesses), 50)
        write_nfksconfigs(self.subprocesses, 'P0_uux_emep', 4)
        self.assertEqual(run_interface.max_fks_configs(self.subprocesses), 50)
        write_nfksconfigs(self.subprocesses, 'P0_gQ_Qemep', 120)
        write_nfksconfigs(self.subprocesses, 'P0_QQx_emep', 20)
        # a directory without the include (e.g. a MadMatrix process) is skipped
        os.makedirs(os.path.join(self.subprocesses, 'PMM_B1_R1'))
        self.assertEqual(run_interface.max_fks_configs(self.subprocesses), 120)

    def test_test_me_input_one_answer_per_configuration(self):
        write_nfksconfigs(self.subprocesses, 'P0_uux_emep', 4)
        write_nfksconfigs(self.subprocesses, 'P0_gQ_Qemep', 120)
        lines = self.write_input('test_ME')
        self.assertEqual(lines[:4], ['2 ', '-2 -2', '100 100', '0'])
        self.assertEqual(lines[4:], ['-1'] * 120)

    def test_test_mc_input_one_answer_per_configuration(self):
        write_nfksconfigs(self.subprocesses, 'P0_gQ_Qemep', 75)
        lines = self.write_input('test_MC')
        self.assertEqual(lines[:6], ['1 ', ' 1 -0.1', '-1 -0.1',
                                     '-2 -2', '100 100', '0'])
        self.assertEqual(lines[6:], ['-1'] * 75)

    def test_small_outputs_keep_fifty_answers(self):
        """An output with at most 50 configurations gets the same input as
        before."""
        write_nfksconfigs(self.subprocesses, 'P0_gg_ttx', 12)
        lines = self.write_input('test_ME')
        self.assertEqual('\n'.join(lines),
                         '2 \n-2 -2\n100 100\n0\n' + '\n'.join(['-1'] * 50))


if __name__ == '__main__':
    unittest.main()

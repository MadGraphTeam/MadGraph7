"""HELFILTER_PER_VIRTUAL_FLAVOR of an mg7 NLO output with several virtual
flavour rows equals the --me_exporter=fortran output's (madmatrix
loop_numerator.virtual_filter_flavor). Since the mg7 output has no MadLoop
writer (G7), the flag was .FALSE. there, and the drivers then summed the
virtual over the helicities instead of picking one."""

import glob
import json
import os
import re
import shutil
import tempfile
import unittest

import madgraph.interface.master_interface as master_cmd

FLAG = re.compile(r'HELFILTER_PER_VIRTUAL_FLAVOR\s*=\s*(\.TRUE\.|\.FALSE\.)', re.I)
FILTER = re.compile(r'static constexpr int filter_flavor = (-?\d+)')


def output(path, exporter):
    interface = master_cmd.MasterCmd()
    interface.no_notification()
    interface.options['nlo_flavor_grouping'] = True
    for line in ['set low_mem_multicore_nlo_generation False --no_save',
                 'set automatic_html_opening False --no_save',
                 'generate p p > e+ e- [QCD]',
                 'output %s --me_exporter=%s -nojpeg' % (path, exporter)]:
        interface.exec_cmd(line, errorhandling=False, printcmd=False,
                           precmd=True, postcmd=True)


def flags(path):
    """{P directory: the flag of its fks_info.inc}"""
    out = {}
    for info in glob.glob(os.path.join(path, 'SubProcesses', 'P*', 'fks_info.inc')):
        match = FLAG.search(open(info).read())
        out[os.path.basename(os.path.dirname(info))] = match.group(1).upper()
    return out


class TestVirtualHelicityFilterFlag(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.mkdtemp(prefix='helfilter_flag_')
        cls.mg7 = os.path.join(cls.tmp, 'mg7')
        cls.fortran = os.path.join(cls.tmp, 'fortran')
        output(cls.mg7, 'mg7')
        output(cls.fortran, 'fortran')

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, True)

    def test_flag_as_in_the_fortran_output(self):
        mg7, fortran = flags(self.mg7), flags(self.fortran)
        self.assertEqual(sorted(mg7), sorted(fortran))
        # a P directory with several virtual rows, so that the comparison means something
        self.assertIn('.TRUE.', fortran.values())
        self.assertEqual(mg7, fortran)

    def test_library_filter_flavor_agrees(self):
        """The C++ library keeps one filter per row (-1) exactly where the drivers expect one"""
        sub = os.path.join(self.mg7, 'SubProcesses')
        checked = 0
        for pdir, flag in flags(self.mg7).items():
            manifest = os.path.join(sub, pdir, 'nlo_virtual_manifest.json')
            if not os.path.exists(manifest):
                continue
            library = json.load(open(manifest))['library_process_id']
            header = open(os.path.join(sub, library, 'LoopNumerator.h')).read()
            filter_flavor = int(FILTER.search(header).group(1))
            self.assertEqual(flag == '.TRUE.', filter_flavor == -1, (pdir, library, filter_flavor))
            checked += 1
        self.assertTrue(checked)


if __name__ == '__main__':
    unittest.main()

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
"""check_poles (Template/NLO/SubProcesses/check_poles.f) as the integration
drivers: the scale of the model's running parameters, and its relink."""

import re
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SUBPROCESSES = ROOT / 'Template' / 'NLO' / 'SubProcesses'


class CheckPolesTemplateTest(unittest.TestCase):

    def test_sets_the_scale_of_the_running_parameters(self):
        """update_as_param evolves the running parameters of a model with
        running.py to mue_over_ref times /model_scale/ (export_v4.py, which
        setscales.f sets to mu_R in the drivers). check_poles must set it
        too, to its mu_R, before its first virtual: left at 0, a run with
        mue_over_ref != 1 asks alpha_s at the scale 0 and stops."""
        source = (SUBPROCESSES / 'check_poles.f').read_text()
        self.assertRegex(source, r'(?mi)^\s+common\s*/model_scale/\s*model_scale\s*$')
        setting = re.search(r'(?mi)^\s+model_scale\s*=\s*ren_scale\s*$', source)
        self.assertTrue(setting, 'check_poles does not set /model_scale/')
        first_virtual = re.search(r'(?mi)^\s+call\s+binothlha\w*\(', source)
        self.assertTrue(first_virtual)
        self.assertLess(setting.start(), first_virtual.start())

    def test_is_relinked_when_the_libraries_change(self):
        """As madevent_mintFO and madevent_mintMC, check_poles depends on the
        makefile and on $(LIBS): otherwise a rebuilt libmodel (a new
        param_card) leaves a check_poles linked against the old one."""
        makefile = (SUBPROCESSES / 'makefile_fks_dir').read_text()
        rule = re.search(r'(?m)^check_poles:(.*)$', makefile)
        self.assertTrue(rule)
        prerequisites = rule.group(1).split()
        self.assertIn('makefile', prerequisites)
        self.assertIn('$(LIBS)', prerequisites)


if __name__ == '__main__':
    unittest.main()

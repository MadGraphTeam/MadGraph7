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
"""The C++ virtual in the complex-mass scheme (madmatrix/loop_numerator.py,
madmatrix/loop_couplings.py): the complex masses that MadLoop passes, CMASS_<mass>
for a particle with a width and the mass itself without, of the massive lines
of the loops (u u~ > t t~) and of the massive tree propagators (u d~ > e+ ve, its
W), as the real and imaginary parts of the model's CMASS_<mass>. Their values
against MadLoop's are the rates of dev/notes/nlo_madmatrix_virtual_phase3d.md."""

import os
import re
import shutil
import tempfile
import unittest

from madmatrix import loop_couplings, loop_numerator


class TestComplexMassParts(unittest.TestCase):

    def test_parts(self):
        parts = loop_numerator.LoopNumeratorWriter.complex_mass_parts
        self.assertEqual(parts('ZERO', 'ZERO'), (None, None))
        self.assertEqual(parts('mdl_MT', 'ZERO'), ('mdl_MT', None))
        self.assertEqual(parts('mdl_MT', 'mdl_WT'), ('DBLE(CMASS_mdl_MT)', 'DIMAG(CMASS_mdl_MT)'))
        # a mass that MadLoop names CMASS_ (a reduction's), whose width is not known
        self.assertEqual(parts('mdl_MT', None), ('DBLE(CMASS_mdl_MT)', 'DIMAG(CMASS_mdl_MT)'))


class TestComplexMassVirtual(unittest.TestCase):
    """The header and the couplings of the virtual of two processes of loop_sm in the
    complex-mass scheme, which the output refused (the tree propagator) or failed to
    write (the loop line, 'DIMAG(CMASS_mdl_MT) is neither a parameter nor a coupling')"""

    def virtual(self, process, name):
        from madgraph.interface.master_interface import MasterCmd
        output = tempfile.mkdtemp(prefix='loop_cms_')
        self.addCleanup(shutil.rmtree, output, True)
        cmd = MasterCmd()
        for line in ('set automatic_html_opening False --no_save',
                     'set complex_mass_scheme True --no_save', 'import model loop_sm',
                     'generate %s [virt=QCD]' % process,
                     'output standalone_fortran %s -f' % os.path.join(output, name)):
            cmd.exec_cmd(line, errorhandling=False)
        [me] = cmd._curr_matrix_elements.get_matrix_elements()
        text, writer = loop_numerator.write_loop_numerator(me, 'LoopNumerator_%s' % name, True)
        model = me.get('processes')[0].get('model')
        couplings, _, _ = loop_couplings.write_loop_couplings(
            model, name, writer.coupling_names, writer.parameter_names)
        return text, writer, couplings

    def test_massive_tree_propagator(self):
        text, writer, couplings = self.virtual('u d~ > e+ ve', 'w')
        names = writer.parameter_names
        self.assertIn('DBLE(CMASS_mdl_MW)', names)
        self.assertIn('DIMAG(CMASS_mdl_MW)', names)
        # the W propagator takes its complex mass, as MadMatrix's tree calls (no width argument)
        argument = 'cxmake( PARAM[%d], PARAM[%d] )' % (names.index('DBLE(CMASS_mdl_MW)'),
                                                        names.index('DIMAG(CMASS_mdl_MW)'))
        self.assertTrue(re.search(r'\w+<W_ACCESS, C_ACCESS>\( [^;]*%s, W\[\d+\] \);' % re.escape(argument), text),
                        'no tree propagator with %s' % argument)
        self.assertIn('parameters[%d] = toReal( imag( toComplex( m.CMASS_mdl_MW ) ) );'
                      % names.index('DIMAG(CMASS_mdl_MW)'), couplings)

    def test_massive_loop_line(self):
        text, writer, couplings = self.virtual('u u~ > t t~', 'tt')
        names = writer.parameter_names
        self.assertIn('DIMAG(CMASS_mdl_MT)', names)
        self.assertIn('parameters[%d] = toReal( real( toComplex( m.CMASS_mdl_MT ) ) );'
                      % names.index('DBLE(CMASS_mdl_MT)'), couplings)
        self.assertIn('cxmake( PARAM[%d], PARAM[%d] )' % (names.index('DBLE(CMASS_mdl_MT)'),
                                                          names.index('DIMAG(CMASS_mdl_MT)')), text)


if __name__ == '__main__':
    unittest.main()

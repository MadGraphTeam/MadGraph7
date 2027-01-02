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
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################

"""Which output formats a loop-induced ([noborn=...]) process may be sent to.

A loop-induced process does not reach the exporters the way a [virt=...] one
does.  master_interface borrows the MadLoop interface only long enough to
validate the model, then switches *back* to 'MadGraph' and calls
create_loop_induced -- so the process is exported by the ordinary tree-level
output machinery (madgraph_interface.do_output, then ExportV4Factory with
output_type='default', or ExportCPPFactory) even though the amplitude is a
LoopAmplitude and the matrix element a LoopHelasMatrixElement.

Every format used to hand that loop matrix element to a tree-level exporter and
die deep inside it -- 'output standalone_fortran' with an IndexError in
write_check_sa, 'output matrix' with "wavefunction_rank has not been computed",
'output mg7' with a KeyError on the first loop leg, which the mg7 exporter's
edge-name map does not contain.  Two things were wrong:

  * `HelasMatrixElement._flavor_enumeration_context` counted *every* motherless
    wavefunction as an external leg.  A LoopHelasMatrixElement's L-cut
    wavefunctions are motherless too, so `get_external_flavors()` returned
    tuples of length nexternal+2 -- which is what write_check_sa tripped over;
  * the exporter itself was the tree-level one.  'standalone_fortran' is now
    routed to the MadLoop standalone exporter (LOOP_INDUCED_FORMATS), joining
    'madevent' which has always had the LoopInducedExporterME* exporters.

Mind the vocabulary: the format with the MadLoop backend is the *Fortran*
standalone, which is spelled 'standalone_fortran' since the export formats were
renamed.  Plain 'standalone' now names the MadMatrix (C++) output, which has no
loop backend and must be refused like any other.

The formats with no MadLoop backend at all still cannot serve the process, and
refuse it up front pointing at [sqrvirt=...], which stays in the MadLoop
interface and yields the very same matrix element.

The [sqrvirt=]/[virt=] tests at the end are important to keep green: the
refusal keys off the amplitude being a LoopAmplitude, and those amplitudes are
LoopAmplitudes too -- they are spared only because they never reach these two
factories.  If that ever stops being true, the escape hatch the error message
recommends would be refused along with everything else.
"""

from __future__ import absolute_import

import glob
import os
import re
import shutil
import tarfile
import sys
import tempfile

root_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0]
sys.path.append(os.path.join(root_path, os.path.pardir, os.path.pardir))

import tests.unit_tests as unittest

import madgraph.core.base_objects as base_objects
import madgraph.interface.master_interface as MGCmd
import madgraph.iolibs.export_v4 as export_v4
import madgraph.iolibs.group_subprocs as group_subprocs
import madgraph.loop.loop_diagram_generation as loop_diagram_generation
import madgraph.loop.loop_exporters as loop_exporters
import madgraph.loop.loop_helas_objects as loop_helas_objects

from madgraph import InvalidCmd, MG5DIR

pjoin = os.path.join

# The cheapest loop-induced process there is: no tree-level diagram exists for
# g g > h in loop_sm, so [noborn=QCD] gives the quark-loop amplitude alone.
LOOP_INDUCED_PROCESS = 'g g > h [noborn=QCD]'
# A 2 -> 2 one, to check the leg count is not accidentally right.
LOOP_INDUCED_PROCESS_2TO2 = 'g g > z z [noborn=QCD]'
# The same matrix element, generated the way the refusal message recommends.
SQRVIRT_PROCESS = 'g g > h [sqrvirt=QCD]'
# An ordinary virtual correction, for good measure.
VIRTUAL_PROCESS = 'u u~ > d d~ [virt=QCD]'



def get_interface(process=LOOP_INDUCED_PROCESS, model='loop_sm', **options):
    """A fresh MasterCmd with 'process' generated, ready to be output.
    The options are set before (group_subprocesses removes the processes).

    Not cached: 'output' populates _curr_matrix_elements, and a second output
    of a different format on the same interface would reuse them.
    """

    interface = MGCmd.MasterCmd()
    interface.no_notification()
    for name, value in options.items():
        interface.exec_cmd('set %s %s --no_save' % (name, value),
                           printcmd=False, precmd=True)
    if model:
        interface.exec_cmd('import model %s' % model, printcmd=False,
                           precmd=True)
    interface.exec_cmd('generate %s' % process, printcmd=False, precmd=True)
    return interface


# building these is the slow part and they are only read, so cache them
_matrix_elements = {}


def get_matrix_element(process):
    """The LoopHelasMatrixElement of a loop-induced process."""

    if process not in _matrix_elements:
        # compute_loop_nc as group_subprocs builds them: building a loop ME
        # without it leaves colour data that a later output picks up (a
        # pre-existing cross-talk, reproducible on a clean tree)
        _matrix_elements[process] = loop_helas_objects.LoopHelasProcess(
            get_interface(process)._curr_amps, optimized_output=True,
            compute_loop_nc=True).get_matrix_elements()[0]
    return _matrix_elements[process]


#===============================================================================
# TestLoopInducedExternalFlavors
#===============================================================================
class TestLoopInducedExternalFlavors(unittest.TestCase):
    """get_external_flavors() must describe the external legs only.

    The L-cut wavefunctions of a loop matrix element are motherless like the
    external ones and carry number_external = nexternal+1 / nexternal+2, so they
    used to be counted as two extra external legs.
    """

    def test_loop_induced_external_flavors(self):
        """g g > h [noborn=QCD] has 3 external legs, not 5."""

        me = get_matrix_element(LOOP_INDUCED_PROCESS)
        self.assertEqual(me.get_nexternal_ninitial(), (3, 2))
        flavors, pdgs = me.get_external_flavors(return_pdgs=True)
        self.assertEqual([tuple(f) for f in flavors], [(1, 1, 1)])
        self.assertEqual([list(p) for p in pdgs], [[21, 21, 25]])

    def test_loop_induced_external_flavors_4legs(self):
        """Same for a 2 -> 2 loop-induced process."""

        me = get_matrix_element(LOOP_INDUCED_PROCESS_2TO2)
        self.assertEqual(me.get_nexternal_ninitial(), (4, 2))
        flavors, pdgs = me.get_external_flavors(return_pdgs=True)
        self.assertEqual([tuple(f) for f in flavors], [(1, 1, 1, 1)])
        self.assertEqual([list(p) for p in pdgs], [[21, 21, 23, 23]])


#===============================================================================
# TestLoopInducedOutput
#===============================================================================
class TestLoopInducedOutput(unittest.TestCase):
    """The output formats a loop-induced process may and may not be sent to."""

    def setUp(self):
        # 'output' chdir's into the directory it writes; come back before it is
        # removed, or the next MasterCmd() cannot even call os.getcwd()
        os.chdir(MG5DIR)
        self.tmpdir = tempfile.mkdtemp(prefix='loop_induced_output')

    def tearDown(self):
        os.chdir(MG5DIR)
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    #===========================================================================
    # helpers
    #===========================================================================
    def get_exporter(self, interface, format='standalone_fortran'):
        """The exporter ExportV4Factory picks for 'format'."""

        interface._export_format = format
        interface._export_dir = pjoin(self.tmpdir, 'factory')
        return export_v4.ExportV4Factory(interface, True,
                                         group_subprocesses=False)

    def assert_output_refused(self, format):
        """'output <format>' must raise InvalidCmd, and say what to do instead.

        Anything that is not an InvalidCmd -- an IndexError, a KeyError, a
        MadGraph5Error from inside a tree-level exporter -- means the loop
        matrix element reached an exporter that cannot write it.
        """

        interface = get_interface()
        out_dir = pjoin(self.tmpdir, format.replace(' ', '_'))
        try:
            interface.exec_cmd('output %s %s -f' % (format, out_dir),
                               printcmd=False, precmd=True)
        except InvalidCmd as error:
            self.assertTrue('sqrvirt' in str(error),
                            "'output %s' refused %s without pointing at "
                            "[sqrvirt=]: %s" % (format, LOOP_INDUCED_PROCESS,
                                                error))
            return
        except Exception as error:
            raise AssertionError(
                "'output %s' crashed on %s with %s: %s"
                % (format, LOOP_INDUCED_PROCESS, type(error).__name__, error))
        raise AssertionError(
            "'output %s' silently accepted %s; no exporter for that format can "
            "write a LoopHelasMatrixElement" % (format, LOOP_INDUCED_PROCESS))

    def assert_output_succeeds(self, process, format='standalone_fortran'):
        """'output <format>' must go through, and write a MadLoop directory."""

        interface = get_interface(process)
        out_dir = pjoin(self.tmpdir, 'ok')
        interface.exec_cmd('output %s %s -f' % (format, out_dir),
                           printcmd=False, precmd=True)
        # A MadLoop output, not a tree-level one: this file only exists when a
        # loop exporter ran.
        self.assertTrue(
            os.path.exists(pjoin(out_dir, 'Cards', 'MadLoopParams.dat')),
            '%s did not produce a MadLoop output' % process)

    #===========================================================================
    # 'standalone_fortran' is served by the MadLoop standalone exporter
    #===========================================================================
    def test_standalone_factory_uses_the_madloop_exporter(self):
        """ExportV4Factory must not hand a loop-induced process to the
        tree-level standalone exporter."""

        interface = get_interface()
        self.assertTrue(isinstance(interface._curr_amps[0],
                                   loop_diagram_generation.LoopAmplitude),
                        "%s did not produce a LoopAmplitude"
                        % LOOP_INDUCED_PROCESS)
        self.assertIsInstance(self.get_exporter(interface),
                              loop_exporters.LoopProcessExporterFortranSA)

    def test_standalone_factory_unchanged_for_tree(self):
        """A tree process must still get the tree-level exporter."""

        interface = get_interface('g g > t t~', model='sm')
        exporter = self.get_exporter(interface)
        self.assertIsInstance(exporter, export_v4.ProcessExporterFortranSA)
        self.assertFalse(isinstance(
            exporter, loop_exporters.LoopProcessExporterFortranSA))

    def test_output_standalone_fortran_accepts_loop_induced(self):
        """'output standalone_fortran' used to die with an IndexError in
        write_check_sa; it now writes a MadLoop standalone directory."""

        self.assert_output_succeeds(LOOP_INDUCED_PROCESS)

    def test_processes_do_not_share_their_files(self):
        """Each process of a standalone output needs its own @N, hence its own
        routines and files in MadLoop5_resources. They all had 0: g g > z h
        read the colour and helicity tables of g g > h h (wrong by a factor
        15, without an error)."""

        interface = get_interface()
        interface.exec_cmd('add process g g > z h [noborn=QCD]',
                           printcmd=False, precmd=True)
        # the second output reuses the matrix elements of the first one
        for name, options in (('prefix', ' --prefix=int'), ('no_prefix', '')):
            out_dir = pjoin(self.tmpdir, name)
            interface.exec_cmd('output standalone_fortran %s -f%s' % (out_dir, options),
                               printcmd=False, precmd=True)
            sub = pjoin(out_dir, 'SubProcesses')
            pdirs = sorted(pdir for pdir in os.listdir(sub) if pdir.startswith('P')
                           and os.path.isdir(pjoin(sub, pdir)))
            prefixes = [open(pjoin(sub, pdir, 'proc_prefix.txt')).read().strip()
                        for pdir in pdirs]
            self.assertEqual(prefixes, ['ML5_0_', 'ML5_2_'])
            # a plain 'make' builds check in the P directories, which link the
            # makefile of SubProcesses: its rules on them are not for them
            text = open(pjoin(sub, 'makefile')).read()
            rules = text.find('%s/matrix$(MENUM)py.so' % pdirs[0])
            if options:
                self.assertEqual(rules, -1)
            else:
                guard = text.find('\nifneq ($(wildcard %s),)\nall: ' % pdirs[0])
                self.assertNotEqual(guard, -1)
                self.assertLess(guard, rules)
                self.assertNotIn('MadLoop5_resources/matrix', text)

    def test_ungrouped_standalone(self):
        """'set group_subprocesses False': the loop exporters said that they
        had written 0 calls, for which the interface drops a matrix element.
        With none left, all the routines of the model were asked for, whose
        compilation failed, and global_specs.inc was not written. The
        unoptimised output got matrix elements for the optimised one
        (KeyError)."""

        outputs = {}
        for optimized in (True, False):
            for group in ('Auto', False):
                interface = get_interface(group_subprocesses=group,
                                          loop_optimized_output=optimized)
                out_dir = pjoin(self.tmpdir, 'sa_%s_%s' % (optimized, group))
                interface.exec_cmd('output standalone_fortran %s -f' % out_dir,
                                   printcmd=False, precmd=True)
                self.assertEqual(
                    len(interface._curr_matrix_elements.get_matrix_elements()), 1)
                files = [sorted(f for f in os.listdir(pjoin(out_dir, *path)) if
                                f.endswith(('.f', '.inc')))
                         for path in (['SubProcesses'], ['Source', 'DHELAS'],
                                      ['SubProcesses', 'P0_gg_h'])]
                self.assertEqual('global_specs.inc' in files[0], optimized)
                self.assertEqual(outputs.setdefault(optimized, files), files)

    def test_no_model_imported(self):
        """validate_model is called before create_loop_induced's check_add, so
        it has to bootstrap the model itself."""

        interface = MGCmd.MasterCmd()
        interface.no_notification()
        self.assertFalse(interface._curr_model)
        interface.exec_cmd('generate %s' % LOOP_INDUCED_PROCESS,
                           printcmd=False, precmd=True)
        self.assertEqual(interface._curr_model.get('name'), 'loop_sm')

    #===========================================================================
    # ... the formats with no MadLoop backend refuse it
    #===========================================================================
    def test_loop_induced_formats_are_matched_exactly(self):
        """The allow-list must never be tested with startswith.

        'standalone' is a prefix of the format that does have a loop backend
        ('standalone_fortran') and it names the MadMatrix output, which does
        not -- so a startswith test would get this exactly backwards.
        """

        for format in ['standalone', 'standalone_mg7', 'standalone_msP',
                       'standalone_msF', 'standalone_rw']:
            self.assertNotIn(format, export_v4.LOOP_INDUCED_FORMATS)

    def test_output_matrix_refuses_loop_induced(self):
        """'output matrix' shares the standalone branch of the factory; it used
        to die with "wavefunction_rank has not been computed"."""

        self.assert_output_refused('matrix')

    def test_output_mg7_refuses_loop_induced(self):
        """'output mg7' -- the default format -- used to die with a KeyError on
        the first loop leg.  mg7/madmatrix has no MadLoop backend at all."""

        self.assert_output_refused('mg7')

    def test_output_standalone_refuses_loop_induced(self):
        """The prefix trap: plain 'standalone' is the MadMatrix output.

        It must not ride on the 'standalone_fortran' entry of the allow-list.
        While it did, it reached the mg7 exporter and died there with a
        KeyError on the first loop leg -- the very crash the guard in
        ExportCPPFactory exists to prevent.
        """

        self.assert_output_refused('standalone')

    def test_output_standalone_msP_refuses_loop_induced(self):
        """Same for the MadSpin standalone variants."""

        self.assert_output_refused('standalone_msP')

    def assert_refusal_keeps_directory(self, line):
        """A refused 'output' must not delete the directory it would write to.

        This is why do_output checks ahead of its own rmtree: the factories
        refuse too, but they only run once the directory is already gone.
        """

        out_dir = pjoin(self.tmpdir, 'existing')
        os.mkdir(out_dir)
        sentinel = pjoin(out_dir, 'sentinel.txt')
        open(sentinel, 'w').write('do not delete me\n')

        interface = get_interface()
        self.assertRaises(InvalidCmd, interface.exec_cmd, line % out_dir)
        self.assertTrue(os.path.exists(sentinel),
                        '%s wiped the existing directory' % (line % out_dir))

    def test_refusal_leaves_an_existing_directory_alone(self):
        """The refused format is the one asked for."""

        self.assert_refusal_keeps_directory('output mg7 %s -f')

    def test_me_exporter_refusal_leaves_an_existing_directory_alone(self):
        """--me_exporter= writes into the same directory, so it has to be
        refused by the same early check; testing _export_format alone let it
        fall through to the factory, which runs after the rmtree."""

        self.assert_refusal_keeps_directory(
                                'output madevent %s --me_exporter=mg7 -f')

    def test_madevent_needs_the_optimized_output(self):
        """Without grouping, 'output madevent' after 'set loop_optimized_output
        False' wrote coefficients without loops: a wrong value, called stable.
        With grouping it gave NaN. If the option came before the process, the
        code did not compile."""

        out_dir = pjoin(self.tmpdir, 'existing')
        os.mkdir(out_dir)
        for group in (True, False):
            interface = get_interface(group_subprocesses=group)
            interface.exec_cmd('set loop_optimized_output False --no_save',
                               printcmd=False, precmd=True)
            self.assertEqual(len(interface._curr_amps), 1)
            self.assertRaisesRegex(InvalidCmd, 'loop_optimized_output True',
                interface.exec_cmd, 'output madevent %s -f' % out_dir)
            self.assertEqual(os.listdir(out_dir), [])

    #===========================================================================
    # ... and the routes that already worked must keep working
    #===========================================================================
    def test_output_madevent_still_accepts_loop_induced(self):
        """madevent is the format loop-induced processes are *for*.

        It has the LoopInducedExporterMEGroup / ...MENoGroup exporters, so it
        must go straight through the refusal above.
        """

        interface = get_interface()
        out_dir = pjoin(self.tmpdir, 'me')
        interface.exec_cmd('output madevent %s -f' % out_dir,
                           printcmd=False, precmd=True)
        self.assertTrue(
            os.path.isdir(pjoin(out_dir, 'SubProcesses', 'MadLoop5_resources')),
            'madevent did not produce a loop-induced output')

    def test_ungrouped_madevent(self):
        """The same with 'set group_subprocesses False', which is also what
        MadGraph7 chooses for several decays (h > g g, h > z g g). The output
        stopped on an unknown argument, and its matrix.f had been left behind
        when the matrix elements got their random numbers, and returned the
        helicities, as arguments."""

        interface = get_interface(group_subprocesses=False)
        out_dir = pjoin(self.tmpdir, 'me')
        interface.exec_cmd('output madevent %s -f' % out_dir,
                           printcmd=False, precmd=True)
        text = open(pjoin(out_dir, 'SubProcesses', 'P0_gg_h', 'matrix.f')).read()
        text = ''.join(text.upper().replace('\n     $', '').split())
        self.assertIn("INCLUDE'../../SOURCE/VECTOR.INC'", text)
        self.assertIn('CALLSELECT_COLOR(RCOL,JAMP2,ICONFIG,1,ICOL,IVEC)', text)
        # the helicity of the event: sampled, or chosen among the summed ones
        self.assertIn('HEL_SELECTED=HEL_PICKED', text)
        self.assertIn('IF(RHEL.LT.SUMHEL)THEN', text)
        self.assertIn('HEL_SELECTED=I', text)
        self.assertNotIn('HEL_BUFF', text)
        # the common block of write_good_hel and read_good_hel (auto_dsig.f)
        self.assertIn('GOODHEL(NCOMB,MAXFLAVPERPROC)', text)
        self.assertIn('NTRY(MAXFLAVPERPROC)', text)
        # CutTools has this function too: two of them do not link on Linux
        text = open(pjoin(out_dir, 'Source', 'setrun.f')).read().upper()
        self.assertIn('SUBROUTINE SETRUN', text)
        self.assertNotIn('FUNCTION DDILOG', text)
        # and the archive has the files of the directory
        with tarfile.open(pjoin(out_dir, 'madevent.tar.gz')) as archive:
            for name in ('Source/setrun.f', 'SubProcesses/global_specs.inc'):
                with open(pjoin(out_dir, name), 'rb') as stream:
                    self.assertEqual(archive.extractfile(name).read(),
                                     stream.read())

    def channels(self, out_dir):
        """The diagrams of the channels in configs.inc, the colour flows of each
        one in coloramps.inc and the diagrams in symfact_orig.dat"""

        pdir, = [name for name in os.listdir(pjoin(out_dir, 'SubProcesses'))
                 if name.startswith('P0')]
        def read(name):
            with open(pjoin(out_dir, 'SubProcesses', pdir, name)) as stream:
                return stream.read().upper().replace('\n     $', '')
        configs = dict((int(i), int(diagram)) for i, diagram in re.findall(
                       r'DATA MAPCONFIG\((\d+)\)/(\d+)/', read('configs.inc')))
        self.assertEqual(configs.pop(0), len(configs))
        flows = dict((int(i), [j+1 for j, flow in enumerate(row.split(','))
                               if flow.strip() == '.TRUE.'])
                     for i, row in re.findall(
                         r'DATA\(ICOLAMP\(I,(\d+),1\),I=1,\d+\)/([^/]*)/',
                         read('coloramps.inc')))
        symfact = [int(line.split()[0]) for line in
                   read('symfact_orig.dat').strip().split('\n')]
        return configs, flows, symfact

    def test_ungrouped_channels(self):
        """Each channel has the colour flows of its own diagram (the rows were
        those of all the diagrams, and the loops were numbered together with
        their R2 counterterms) and a symmetry factor. The tree diagrams of an
        interference ([LIxtree=]) are no channels: gensym stopped."""

        for name, process, diagrams, expected in (
                # the three triangles of each quark and orientation, no boxes
                ('hg', 'g g > h g [noborn=QCD]',
                 [1, 2, 3, 4, 5, 6, 13, 14, 15, 16, 17, 18], [1, 2]),
                ('tt', 'g g > h > t t~ [LIxtree=QCD]', [1, 2, 3, 4], [3])):
            out_dir = pjoin(self.tmpdir, name)
            get_interface(process, group_subprocesses=False).exec_cmd(
                'output madevent %s -f' % out_dir, printcmd=False, precmd=True)
            configs, flows, symfact = self.channels(out_dir)
            self.assertEqual([configs[i] for i in sorted(configs)], diagrams)
            self.assertEqual(flows, dict((i, expected) for i in configs))
            self.assertEqual(symfact, diagrams)
        self.assertEqual(self.channels_of_amplitudes(out_dir),
                         [1, 3, 0, 0, 0, 1, 2, 3, 4])

        # the four loops share one channel with grouping
        out_dir = pjoin(self.tmpdir, 'grouped')
        get_interface(process, group_subprocesses=True).exec_cmd(
            'output madevent %s -f' % out_dir, printcmd=False, precmd=True)
        self.assertEqual(self.channels_of_amplitudes(out_dir),
                         [1, 1, 0, 0, 0, 1, 1, 1, 1])

    def test_ungrouped_long_t_channels(self):
        """The t-channels of loop-induced processes keep their order, without
        grouping too: the vertex of the loop cannot be reordered, and the
        output stopped for chains of four vertices (2 > 4)."""

        out_dir = pjoin(self.tmpdir, 'hudg')
        get_interface('u d > h u d g QED=1 [noborn=QCD]',
                      group_subprocesses=False).exec_cmd(
            'output madevent %s -f' % out_dir, printcmd=False, precmd=True)
        configs, flows, symfact = self.channels(out_dir)
        self.assertEqual(len(configs), 44)
        self.assertEqual(sorted(flows), sorted(configs))
        self.assertEqual(symfact, [configs[i] for i in sorted(configs)])
        pdir, = [name for name in os.listdir(pjoin(out_dir, 'SubProcesses'))
                 if name.startswith('P0')]
        with open(pjoin(out_dir, 'SubProcesses', pdir, 'configs.inc')) as stream:
            strategies = re.findall(r'DATA TSTRATEGY\(\d+\)/\s*(-?\d+)/',
                                    stream.read().upper())
        self.assertEqual(strategies, ['2'] * 44)

    def channels_of_amplitudes(self, out_dir):
        """CONFIG_MAP, the channel to whose weight (AMP2) each amplitude goes:
        two R2, three trees and four loops for g g > h > t t~ [LIxtree=QCD].
        The trees were left out, which shifted the loops after them."""

        sub = pjoin(out_dir, 'SubProcesses')
        path, = [pjoin(sub, name, 'compute_color_flows.f') for name in
                 os.listdir(sub) if name.startswith('PV')]
        with open(path) as stream:
            text = stream.read().upper().replace('\n     $', '')
        return [int(i) for row in
                re.findall(r'DATA\s*\(CONFIG_MAP\(I\)[^/]*/([^/]*)/', text)
                for i in row.split(',')]

    def test_color_flows_of_grouped_channels(self):
        """The same with grouping. The channels of u g > h u g are those of the
        effective Higgs-gluon vertex, with the same colour flows, and one where
        a Z goes to two gluons. Most of them had those of another diagram."""

        interface = get_interface('u g > h u g [noborn=QCD]')
        max_n_loop = base_objects.Vertex.max_n_loop_for_multichanneling
        # as in 'output madevent': no boxes
        base_objects.Vertex.max_n_loop_for_multichanneling = 3
        try:
            group, = group_subprocs.SubProcessGroup.group_amplitudes(
                                             interface._curr_amps, 'madevent')
            group.generate_matrix_elements()
            matrix_element, = group.get('matrix_elements')
            exporter = loop_exporters.LoopInducedExporterMEGroup.__new__(
                                  loop_exporters.LoopInducedExporterMEGroup)
            exporter.proc_characteristic = {}
            exporter.diagram_maps = [(matrix_element,
                                      group.get('diagram_maps')[0])]
            diagrams = exporter.get_confdiag_from_group_mapconfig(
                                          group.get('diagrams_for_configs'))[0]
            lines = exporter.get_icolamp_lines(diagrams, matrix_element, 1)
        finally:
            base_objects.Vertex.max_n_loop_for_multichanneling = max_n_loop
        names = [str(key) for key in sorted(
                 matrix_element.get('color_basis').get_flow_basis().keys())]
        ug, gu, singlet = [names.index(name) for name in (
            "(('T', (2, 5, 4, 1)),)", "(('T', (5, 2, 4, 1)),)",
            "(('T', (4, 1)), ('Tr', (2, 5)))")]
        found = {}
        model = interface._curr_model
        for number, line in zip(diagrams, lines):
            s_channels, t_channels = matrix_element.get_loop_diagrams()[
                number-1].get('amplitudes')[0].get_s_and_t_channels(
                                                            2, model, 9999999)
            # the legs on the side of leg 1 of each propagator
            legs = dict((i, set([i])) for i in range(1, 6))
            topology = set()
            for vertex in s_channels + t_channels:
                numbers = [leg.get('number') for leg in vertex.get('legs')]
                side = set().union(*[legs[i] for i in numbers[:-1]])
                legs[numbers[-1]] = side
                if 1 not in side:
                    side = set(range(1, 6)) - side
                if 1 < len(side) < 4:
                    topology.add(''.join(str(i) for i in sorted(side)))
            row = line.split('/')[1].split(',')
            found.setdefault(' '.join(sorted(topology)), []).append(
                [i for i in (ug, gu, singlet) if row[i] == '.true.'])
        self.assertEqual(found, {
            '12 124': [[gu]], '123 145': [[gu]],
            '124 135': [[ug]], '145 15': [[ug]],
            '124 14': [[ug, gu]], '14 145': [[ug, gu]],
            '134 14': [[singlet], [ug, gu]]})

    def test_decays_after_a_standalone_output(self):
        """Several decays with the same @N are not grouped by default. Their ids
        differ in a standalone output: they must be back for the next one,
        which grouped them, and stopped on the ungrouped matrix elements."""

        interface = get_interface('h > g g [noborn=QCD]')
        interface.exec_cmd('add process h > g g g [noborn=QCD]',
                           printcmd=False, precmd=True)
        for name, format, expected in (
                ('sa', 'standalone_fortran', ['P0_h_ggg', 'P2_h_gg']),
                ('me', 'madevent', ['P0_h_gg', 'P0_h_ggg',
                                    'PV0_0_h_ggg', 'PV0_1_h_gg'])):
            out_dir = pjoin(self.tmpdir, name)
            interface.exec_cmd('output %s %s -f' % (format, out_dir),
                               printcmd=False, precmd=True)
            sub = pjoin(out_dir, 'SubProcesses')
            self.assertEqual(sorted(pdir for pdir in os.listdir(sub) if
                pdir.startswith('P') and os.path.isdir(pjoin(sub, pdir))), expected)
            self.assertEqual([me.get('processes')[0].get('id') for me in
                interface._curr_matrix_elements.get_matrix_elements()], [0, 0])

    def test_sqrvirt_standalone_output_still_works(self):
        """The escape hatch the refusal message recommends must actually work.

        [sqrvirt=] gives a LoopAmplitude just like [noborn=] does; it is spared
        the refusal only because master_interface keeps it in the MadLoop
        interface, which passes output_type='madloop'.
        """

        self.assert_output_succeeds(SQRVIRT_PROCESS)

    def test_several_virt_processes_keep_the_fast_updates(self):
        """Each P directory of a standalone output of two loop processes has the
        updates: the coefficient tables of the other one do not refuse them."""

        out_dir = pjoin(self.tmpdir, 'several')
        interface = get_interface('g g > t t~ [virt=QCD]')
        for line in ('add process u u~ > t t~ [virt=QCD]',
                     'output standalone_fortran %s -f' % out_dir):
            interface.exec_cmd(line, printcmd=False, precmd=True)
        batches = glob.glob(pjoin(out_dir, 'SubProcesses', 'P*',
                                  'coef_construction_1.f'))
        self.assertEqual(len(batches), 2)
        for batch in batches:
            with open(batch) as stream:
                self.assertIn('DP_TERMINAL_WL_1_1', stream.read(), batch)

    def test_virt_standalone_output_still_works(self):
        """Same for an ordinary [virt=] process."""

        self.assert_output_succeeds(VIRTUAL_PROCESS)

    def test_virt_standalone_output_keeps_the_fast_updates(self):
        """The proof behind the terminal updates of the coefficients
        (dp_terminal_proof) reads the makefiles of the output. It must know the
        rules that finalize appends for the python modules: otherwise each
        output silently falls back on the slower updates."""

        for name, prefix in (('plain', ''), ('int', ' --prefix=int')):
            out_dir = pjoin(self.tmpdir, name)
            get_interface('g g > t t~ [virt=QCD]').exec_cmd(
                'output standalone_fortran %s -f%s' % (out_dir, prefix),
                printcmd=False, precmd=True)
            batch = pjoin(out_dir, 'SubProcesses', 'P0_gg_ttx',
                          'coef_construction_1.f')
            with open(batch) as stream:
                self.assertIn('DP_TERMINAL_WL_1_1', stream.read(), name)

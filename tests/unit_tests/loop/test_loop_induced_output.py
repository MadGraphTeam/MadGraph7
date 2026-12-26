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
'output mg7' with a KeyError on the first loop leg ('mg7' now has its own
loop-induced exporter, export_mg7_loop).  Two things were wrong:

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

import copy
import json
import os
import shutil
import sys
import tempfile
from unittest import mock

root_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0]
sys.path.append(os.path.join(root_path, os.path.pardir, os.path.pardir))

import tests.unit_tests as unittest

import madgraph.core.base_objects as base_objects
import madgraph.interface.master_interface as MGCmd
import madgraph.interface.loop_interface as loop_interface
import madgraph.iolibs.amplicol_generation as amplicol_generation
import madgraph.iolibs.export_amplicol as export_amplicol
import madgraph.iolibs.export_mg7_loop as export_mg7_loop
import madgraph.iolibs.export_v4 as export_v4
import madgraph.loop.loop_diagram_generation as loop_diagram_generation
import madgraph.loop.loop_exporters as loop_exporters
import madgraph.loop.loop_helas_objects as loop_helas_objects
import madgraph.models.import_ufo as import_ufo
import madgraph.various.banner as banner_mod
import madgraph.various.misc as misc

from madgraph import InvalidCmd, MadGraph5Error, MG5DIR

pjoin = os.path.join

# The cheapest loop-induced process there is: no tree-level diagram exists for
# g g > h in loop_sm, so [noborn=QCD] gives the quark-loop amplitude alone.
LOOP_INDUCED_PROCESS = 'g g > h [noborn=QCD]'
# A 2 -> 2 one, to check the leg count is not accidentally right.  Its quark
# loops are top and bottom ones: with flavour grouping, a closed loop of
# merged light quarks coupling to a Z (as in g g > z z) is refused, see
# test_grouped_light_quark_loop_induced_is_refused.
LOOP_INDUCED_PROCESS_2TO2 = 'g g > h h [noborn=QCD]'
# A loop-induced process with light-quark loops and flavour-dependent
# couplings.
LIGHT_QUARK_LOOP_INDUCED_PROCESS = 'g g > z z [noborn=QCD]'
# The same matrix element, generated the way the refusal message recommends.
SQRVIRT_PROCESS = 'g g > h [sqrvirt=QCD]'
# An ordinary virtual correction, for good measure.
VIRTUAL_PROCESS = 'u u~ > d d~ [virt=QCD]'



def get_interface(process=LOOP_INDUCED_PROCESS, model='loop_sm', grouped=False):
    """A fresh MasterCmd with 'process' generated, ready to be output.

    Not cached: 'output' populates _curr_matrix_elements, and a second output
    of a different format on the same interface would reuse them.
    """

    interface = MGCmd.MasterCmd()
    interface._experimental_nlo_flavor_grouping = grouped
    interface.no_notification()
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
        self.assertEqual([list(p) for p in pdgs], [[21, 21, 25, 25]])

    def test_grouped_light_quark_loop_induced(self):
        """Physical Z-coupled loop flavours survive grouped generation."""

        grouped = get_interface(LIGHT_QUARK_LOOP_INDUCED_PROCESS, grouped=True)
        self.assertTrue(grouped._curr_model.merged_particles)
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        interface.exec_cmd('set apply_flavor_grouping False', printcmd=False,
                           precmd=True)
        interface.exec_cmd('import model loop_sm', printcmd=False,
                           precmd=True)
        interface.exec_cmd('generate %s' % LIGHT_QUARK_LOOP_INDUCED_PROCESS,
                           printcmd=False, precmd=True)
        self.assertTrue(interface._curr_amps[0].get('loop_diagrams'))
        for key in ('loop_diagrams', 'born_diagrams'):
            self.assertEqual(len(grouped._curr_amps[0].get(key)),
                             len(interface._curr_amps[0].get(key)))
        me = loop_helas_objects.LoopHelasProcess(
            grouped._curr_amps, optimized_output=True,
            compute_loop_nc=True).get_matrix_elements()[0]
        flavors, pdgs = me.get_external_flavors(return_pdgs=True)
        self.assertEqual([tuple(f) for f in flavors], [(1, 1, 1, 1)])
        self.assertEqual([list(p) for p in pdgs], [[21, 21, 23, 23]])

    def test_nlo_grouping_is_disabled_for_generation(self):
        """FKS, MadLoop and automatic loop-model upgrades use physical PDGs."""
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set apply_flavor_grouping True --no_save')
        cmd.exec_cmd('import model sm')
        self.assertTrue(cmd._curr_model.merged_particles)
        cmd.exec_cmd('define qq = u c')
        cmd.exec_cmd('generate qq u~ > z [real=QCD]')
        self.assertFalse(cmd._curr_model.merged_particles)
        self.assertEqual(set(cmd._multiparticles['qq']), {2, 4})
        self.assertTrue(cmd.options['apply_flavor_grouping'])
        cmd.exec_cmd('set apply_flavor_grouping True --no_save')
        cmd.exec_cmd('generate u u~ > z [virt=QCD]')
        self.assertEqual(cmd._curr_model['name'], 'loop_sm')
        self.assertFalse(cmd._curr_model.merged_particles)

        # Check an explicit loop-model import as well as sm -> loop_sm.
        cmd.exec_cmd('import model loop_sm')
        cmd.exec_cmd('generate u u~ > z [QCD]')
        self.assertFalse(cmd._curr_model.merged_particles)
        self.assertNotIn('_experimental_nlo_flavor_grouping', cmd.options)
        self.assertRaises(InvalidCmd, lambda: cmd.exec_cmd(
            'set _experimental_nlo_flavor_grouping True --no_save',
            errorhandling=False))
        cmd.exec_cmd('import model sm')
        cmd.exec_cmd('generate u u~ > z')
        self.assertTrue(cmd._curr_model.merged_particles)

    def test_developer_validation_preserves_supported_flavor_grouping(self):
        """A developer can retain supported grouped models for regression studies."""
        model = import_ufo.import_model(
            'loop_sm', options={'apply_flavor_grouping': False})
        model.merge_flavor([1, 2, 3, 4])

        interface = loop_interface.LoopInterface()
        interface._experimental_nlo_flavor_grouping = True
        interface._curr_model = model
        interface.options['apply_flavor_grouping'] = True
        interface.validate_model(loop_type='virtual', coupling_type=['QCD'])

        self.assertIs(interface._curr_model, model)
        self.assertTrue(interface.options['apply_flavor_grouping'])
        self.assertEqual(model.get('merged_particles')[81], [1, 2, 3, 4])

        unsupported = copy.deepcopy(model)
        unsupported['lorentz'] = list(unsupported.get('lorentz'))
        unsupported['lorentz'].append(type(
            'FourFermionLorentz', (object,), {'spins': [2, 2, 2, 2]})())
        interface._curr_model = unsupported
        self.assertRaises(
            InvalidCmd,
            lambda: interface.validate_model(
                loop_type='virtual', coupling_type=['QCD']))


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

    def get_mg7_subprocesses(self, process, grouped=True, options=''):
        """The subprocesses.json of the 'output mg7' of a process."""

        interface = get_interface()
        interface.options['group_subprocesses'] = grouped
        interface.exec_cmd('generate %s' % process, printcmd=False, precmd=True)
        out_dir = pjoin(self.tmpdir, 'mg7')
        interface.exec_cmd('output mg7 %s -f %s' % (out_dir, options),
                           printcmd=False, precmd=True)
        with open(pjoin(out_dir, 'SubProcesses', 'subprocesses.json')) as file:
            return out_dir, json.load(file)

    @staticmethod
    def channel_summary(subprocess):
        """The propagators of each channel and its (diagram, permutation)s."""

        return [(channel['propagators'],
                 [(diagram['diagram'], diagram['permutation'])
                  for diagram in channel['diagrams']])
                for channel in subprocess['channels']]

    def test_output_mg7_loop_induced(self):
        """The channels of 'output mg7' are the configs of madevent: the
        diagram is its CONFSUB (counted from 0)."""

        identity = [0, 1, 2, 3]
        out_dir, (subprocess,) = self.get_mg7_subprocesses(
                                                  LOOP_INDUCED_PROCESS_2TO2)
        self.assertEqual(subprocess['backend'], 'madloop')
        self.assertEqual(subprocess['diagram_count'], 16)
        self.assertEqual(subprocess['qcd_power'], 2)
        self.assertEqual(self.channel_summary(subprocess),
                         [([], [(0, identity)]), ([25], [(2, identity)])])
        for path in ['Cards/param_card.dat', 'Cards/run_card.toml',
                     'bin/generate_events',
                     'SubProcesses/P0_gg_hh/diagrams.json.gz']:
            self.assertTrue(os.path.exists(pjoin(out_dir, path)), path)
        run_card = banner_mod.RunCardMG7(pjoin(out_dir, 'Cards/run_card.toml'))
        self.assertEqual(run_card['phasespace.sde_strategy'], 'denominators')
        self.assertEqual(run_card['beam.me_frame'], [1, 2])
        self.assertFalse(os.path.exists(pjoin(out_dir, 'src')))
        self.assert_madloop_worker(out_dir, subprocess)

    def assert_madloop_worker(self, out_dir, subprocess):
        """The sources of the MadLoop worker agree with the metadata, and
        MadLoop leaves the choice of the helicities to it."""

        proc_dir = pjoin(out_dir, os.path.dirname(subprocess['me_path']))
        self.assertTrue(proc_dir.endswith(pjoin('MadLoop', 'SubProcesses', 'P0_gg_hh')))
        for name in ['loop_worker.c', 'loop_worker.h', 'loop_umami.cpp',
                     'worker_process.h', 'worker_process.hpp', 'umami.h', 'makefile_worker', 'loop_worker_interface.f',
                     'compute_color_flows.f', 'loop_matrix.f']:
            self.assertTrue(os.path.exists(pjoin(proc_dir, name)), name)
        with open(pjoin(proc_dir, 'loop_worker_process.h')) as header:
            text = header.read()
        for name, value in [('LOOP_INDUCED', 1), ('NEXTERNAL', 4), ('NINITIAL', 2),
                            ('NCOMB', 4), ('NDIAGRAMS', subprocess['diagram_count']),
                            ('NFLOWS', 1), ('NCHANNELS', 2), ('HELICITY_AVERAGE', 4)]:
            self.assertIn('#define WORKER_%s %d\n' % (name, value), text)
        self.assertIn('has_channel[WORKER_NDIAGRAMS] = { 1, 0, 1, 0,', text)
        card = banner_mod.MadLoopParam(pjoin(out_dir, 'MadLoop', 'Cards',
                                             'MadLoopParams.dat'))
        self.assertEqual(card['HelicityFilterLevel'], 0)
        self.assertFalse(card['WriteOutFilters'])
        self.assertFalse(card['COLLIERComputeUVpoles'])

    def test_output_mg7_loop_induced_t_channel(self):
        """s-, t- and u-channel propagators and both color flows, with and
        without grouping."""

        for grouped in (True, False):
            _, (subprocess,) = self.get_mg7_subprocesses(
                                   'g g > h g [noborn=QCD]', grouped)
            self.assertEqual(
                [(channel['propagators'], channel['vertices'])
                 for channel in subprocess['channels']],
                [([21], [['i0', 'i1', 'p0'], ['o0', 'o1', 'p0']]),
                 ([21], [['i0', 'o1', 'p0'], ['i1', 'o0', 'p0']]),
                 ([21], [['i1', 'o1', 'p0'], ['i0', 'o0', 'p0']]),
                 ([], [['i0', 'i1', 'o1', 'o0']])])
            for channel in subprocess['channels']:
                self.assertEqual(channel['diagrams'][0]['active_colors'], [0, 1])

    def test_output_mg7_loop_induced_symmetry(self):
        """Symmetric configurations share a channel, with their permutations."""

        _, (subprocess,) = self.get_mg7_subprocesses('g g > h h h [noborn=QCD]')
        perms = [[0, 1, 2, 3, 4], [0, 1, 2, 4, 3], [0, 1, 4, 2, 3]]
        self.assertEqual(self.channel_summary(subprocess), [
            ([], [(0, perms[0])]),
            ([25, 25], list(zip([6, 9, 12], perms))),
            ([25], list(zip([7, 10, 13], perms)))])

    def test_t_channel_contact(self):
        """Only contact vertices inside the t-channel have no mapping."""
        def diagram(*vertices):
            return {'vertices': [
                {'legs': [{'number': number} for number in numbers]}
                for numbers in vertices]}
        for expected, vertices in [
                # t-channel, three-point vertices only
                (False, [[1, 4, 1], [2, 5, 2], [1, 2, 3]]),
                # contact vertex at one end of the t-channel, either beam
                (True, [[1, 4, 1], [1, 2, 3, 5]]),
                (True, [[2, 4, 2], [1, 2, 3, 5]]),
                # the same one, not closing the diagram
                (True, [[1, 4, 1], [1, 3, 5, 1], [1, 2, 6]]),
                # both beams at the contact vertex, and one in a decay
                (False, [[4, 5, 4], [1, 2, 3, 4]]),
                (False, [[1, 2, 1], [1, 3, 4, 5]]),
                (False, [[3, 4, 5, 3], [1, 2, 3]])]:
            self.assertEqual(
                export_mg7_loop.has_t_channel_contact(diagram(*vertices)),
                expected, vertices)

    def test_output_mg7_channels_ignore_madevent_limits(self):
        """An earlier 'output madevent' limits the loops taken as channels
        through class attributes, which must not leak into mg7."""

        vertex = base_objects.Vertex
        with misc.TMP_variable(vertex, 'max_n_loop_for_multichanneling', 3):
            _, (subprocess,) = self.get_mg7_subprocesses(
                                                  LOOP_INDUCED_PROCESS_2TO2)
            self.assertEqual(vertex.max_n_loop_for_multichanneling, 3)
        self.assertEqual(len(subprocess['channels']), 2)

    def test_output_mg7_pyamplicol(self):
        """What 'output mg7 --loop_provider=pyamplicol' asks of pyamplicol and
        writes for its library, without running it."""

        artifact = {
            'process_id': 'p', 'helicities': [[1, 1, 0, 0], [-1, -1, 0, 0]],
            'squared_orders': [{'QCD': 4, 'QED': 4}], 'alpha_s': 'aS', 'scale': 'MU_R',
            'parameters': {'aS': 0.118, 'MU_R': 91.188, 'MT': 173., 'MC': 0.}}
        with mock.patch.object(export_amplicol, 'check_pyamplicol', return_value={}), \
                mock.patch.object(amplicol_generation, 'generate_loop_induced',
                                  return_value=artifact) as generate:
            out_dir, (subprocess,) = self.get_mg7_subprocesses(
                'g g > h h [noborn=QCD]', options='--loop_provider=pyamplicol')
        job = generate.call_args_list[0][0][0]
        self.assertEqual((list(job['incoming']), list(job['outgoing'])),
                         ([21, 21], [25, 25]))
        self.assertEqual(job['orders'], {'QCD': 2, 'QED': 2})
        # the names of the UFO model, not those of MG
        self.assertEqual((job['names'][13], job['names'][25]), ('m-', 'H'))
        self.assertEqual(subprocess['backend'], 'pyamplicol_loop')
        self.assertEqual(subprocess['me_path'],
                         'SubProcesses/P0_gg_hh/libpyamplicol_umami.so')
        self.assertFalse(os.path.exists(pjoin(out_dir, 'MadLoop')))
        proc_dir = pjoin(out_dir, 'SubProcesses')
        for name in ['loop_umami_pyamplicol.cpp', 'makefile_pyamplicol', 'umami.h',
                     'check-pyamplicol', 'rusticol-config']:
            self.assertTrue(os.path.exists(pjoin(proc_dir, name)), name)
        with open(pjoin(proc_dir, 'P0_gg_hh', 'loop_pyamplicol_process.h')) as header:
            text = header.read()
        for line in ['loop_row_helicities[] = { 3, 0 };',
                     'loop_alpha_s_powers[] = { 2.0 };',
                     '{\n  { "MT", "mass 6" } };',
                     'loop_diagrams[] = { 0, 2 };',
                     # the Higgs of the second configuration, from legs 3 and 4
                     'loop_propagators[] = {\n  { 1, 12, 25 } };']:
            self.assertIn(line, text)

        # other orders than those of the diagrams
        artifact['squared_orders'] = [{'QCD': 4, 'QED': 2}]
        with mock.patch.object(export_amplicol, 'check_pyamplicol', return_value={}), \
                mock.patch.object(amplicol_generation, 'generate_loop_induced',
                                  return_value=artifact), \
                self.assertRaisesRegex(InvalidCmd, 'squared orders'):
            self.get_mg7_subprocesses('g g > h h [noborn=QCD]',
                                      options='--loop_provider=pyamplicol')

    def test_output_mg7_pyamplicol_refuses(self):
        """Processes with several color flows, for example."""

        for process in ['g g > h g [noborn=QCD]', 'g g > h h QCD^2<=4 [noborn=QCD]']:
            self.assert_refusal_keeps_directory(
                'output mg7 %s --loop_provider=pyamplicol -f', process)

    def test_output_mg7_unknown_loop_provider(self):
        """--loop_provider names one of the known providers."""

        self.assert_refusal_keeps_directory(
                                'output mg7 %s -f --loop_provider=none')

    def test_output_mg7_refuses_loop_tree_interference(self):
        """The tree diagrams of [LIxtree=] would have no channels."""

        self.assert_refusal_keeps_directory('output mg7 %s -f',
                                    'g g > h > t t~ [LIxtree=QCD] g g > t t~')

    def test_mg7_loop_induced_interference_flag(self):
        """Set when the squared orders drop a component of |M|^2."""

        metadata = object.__new__(export_mg7_loop.LoopInducedMetadataMG7)
        amp_orders = {'loop_amp_orders': [((2, 2), (1,)), ((2, 3), (2,))]}
        squared_orders = [((4, order), (-1, -1, 1, 1)) for order in (4, 5, 6)]
        for constraint, expected in [({}, False), ({'QED': 5}, True)]:
            process = base_objects.Process({
                'split_orders': ['QCD', 'QED'], 'squared_orders': constraint,
                'sqorders_types': {'QED': '=='}})
            metadata.matrix_element = mock.Mock(
                get=lambda name: [process],
                get_split_orders_mapping=lambda: (squared_orders, amp_orders))
            self.assertEqual(metadata.is_interference(), expected)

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

    def assert_refusal_keeps_directory(self, line, process=LOOP_INDUCED_PROCESS):
        """A refused 'output' must not delete the directory it would write to.

        This is why do_output checks ahead of its own rmtree: the factories
        refuse too, but they only run once the directory is already gone.
        """

        out_dir = pjoin(self.tmpdir, 'existing')
        os.makedirs(out_dir, exist_ok=True)
        sentinel = pjoin(out_dir, 'sentinel.txt')
        open(sentinel, 'w').write('do not delete me\n')

        interface = get_interface(process)
        self.assertRaises(InvalidCmd, interface.exec_cmd, line % out_dir)
        self.assertTrue(os.path.exists(sentinel),
                        '%s wiped the existing directory' % (line % out_dir))

    def test_refusal_leaves_an_existing_directory_alone(self):
        """The refused format is the one asked for."""

        self.assert_refusal_keeps_directory('output standalone %s -f')

    def test_me_exporter_refusal_leaves_an_existing_directory_alone(self):
        """--me_exporter= writes into the same directory, so it has to be
        refused by the same early check; testing _export_format alone let it
        fall through to the factory, which runs after the rmtree."""

        self.assert_refusal_keeps_directory(
                                'output madevent %s --me_exporter=mg7 -f')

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

    def test_sqrvirt_standalone_output_still_works(self):
        """The escape hatch the refusal message recommends must actually work.

        [sqrvirt=] gives a LoopAmplitude just like [noborn=] does; it is spared
        the refusal only because master_interface keeps it in the MadLoop
        interface, which passes output_type='madloop'.
        """

        self.assert_output_succeeds(SQRVIRT_PROCESS)

    def test_virt_standalone_output_still_works(self):
        """Same for an ordinary [virt=] process."""

        self.assert_output_succeeds(VIRTUAL_PROCESS)

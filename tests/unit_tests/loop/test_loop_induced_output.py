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

import copy
import os
import re
import shutil
import sys
import tempfile
from unittest import mock

root_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0]
sys.path.append(os.path.join(root_path, os.path.pardir, os.path.pardir))

import tests.unit_tests as unittest

import madgraph.interface.master_interface as MGCmd
import madgraph.interface.loop_interface as loop_interface
import madgraph.iolibs.export_v4 as export_v4
import madgraph.loop.loop_diagram_generation as loop_diagram_generation
import madgraph.loop.loop_exporters as loop_exporters
import madgraph.loop.loop_helas_objects as loop_helas_objects
import madgraph.models.import_ufo as import_ufo
import madgraph.various.misc as misc

from madgraph import InvalidCmd, MadGraph5Error, MG5DIR
from madgraph.interface.madevent_interface import MadLoopInitializer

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



def get_interface(process=LOOP_INDUCED_PROCESS, model='loop_sm', grouped=False,
                  define=None):
    """A fresh MasterCmd with 'process' generated, ready to be output.

    Not cached: 'output' populates _curr_matrix_elements, and a second output
    of a different format on the same interface would reuse them.
    """

    interface = MGCmd.MasterCmd()
    interface.options['nlo_flavor_grouping'] = grouped
    interface.no_notification()
    if model:
        interface.exec_cmd('import model %s' % model, printcmd=False,
                           precmd=True)
    if define:
        interface.exec_cmd('define %s' % define, printcmd=False, precmd=True)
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
        """With nlo_flavor_grouping False, FKS, MadLoop and automatic loop-model
        upgrades use physical PDGs."""
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set nlo_flavor_grouping False --no_save')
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
        cmd.exec_cmd('import model sm')
        cmd.exec_cmd('generate u u~ > z')
        self.assertTrue(cmd._curr_model.merged_particles)

    def test_nlo_flavor_grouping_option(self):
        """set nlo_flavor_grouping True keeps the merged flavours at NLO, unless
        apply_flavor_grouping is False."""
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        self.assertEqual(cmd.options_madgraph['nlo_flavor_grouping'], 'auto')
        self.assertRaises(InvalidCmd, lambda: cmd.exec_cmd(
            'set nlo_flavor_grouping maybe --no_save', errorhandling=False))
        cmd.exec_cmd('set nlo_flavor_grouping True --no_save')
        self.assertIs(cmd.options['nlo_flavor_grouping'], True)
        cmd.exec_cmd('import model sm')
        # sm and loop_sm number some groups differently: compare the members.
        groups = lambda: sorted(
            sorted(members) for members in
            cmd._curr_model.merged_particles.values())
        merged = groups()
        self.assertIn([1, 2, 3, 4], merged)
        cmd.exec_cmd('generate u u~ > z [virt=QCD]')
        # sm -> loop_sm keeps the grouping, and so do FKS processes.
        self.assertEqual(cmd._curr_model['name'], 'loop_sm')
        self.assertEqual(groups(), merged)
        cmd.exec_cmd('generate p p > z [QCD]')
        self.assertEqual(groups(), merged)

        # apply_flavor_grouping False wins, even for a model imported grouped.
        cmd.exec_cmd('set apply_flavor_grouping False --no_save')
        cmd.exec_cmd('generate p p > z [QCD]')
        self.assertFalse(cmd._curr_model.merged_particles)

        cmd.exec_cmd('set nlo_flavor_grouping default --no_save')
        self.assertEqual(cmd.options['nlo_flavor_grouping'], 'auto')

    def test_nlo_flavor_grouping_auto(self):
        """'auto' keeps the merged flavours for the FKS processes and the
        loop-induced ones, not for [virt=] and [LIxtree=]. True keeps them for
        all."""
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        for process, kept_by_auto in (
                ('p p > z [real=QCD]', True),
                ('p p > z [QCD]', True),
                ('u u~ > z [virt=QCD]', False),
                ('u u~ > z g [LIxtree=QCD] u u~ > z g', False),
                ('g g > h [noborn=QCD]', True),
                ('g g > h QED=1 QCD=2 [QCD]', True)):
            for value, kept in (('auto', kept_by_auto), ('True', True)):
                with self.subTest(process=process, value=value):
                    cmd.exec_cmd('set nlo_flavor_grouping %s --no_save' % value)
                    cmd.exec_cmd('import model loop_sm')
                    cmd.exec_cmd('generate %s' % process, errorhandling=False)
                    self.assertEqual(bool(cmd._curr_model.merged_particles), kept)
        # the last one switched to the loop-induced mode
        self.assertEqual(cmd.current_interface, 'MadGraph')
        self.assertEqual(len(cmd._curr_amps), 1)

    def test_nlo_flavor_grouping_saved(self):
        """The option is written in a configuration file and read back"""
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        with tempfile.TemporaryDirectory() as path:
            for value in (True, False, 'auto'):
                config = pjoin(path, 'config_%s.txt' % value)
                cmd.exec_cmd('set nlo_flavor_grouping %s --no_save' % value)
                cmd.exec_cmd('save options %s nlo_flavor_grouping' % config,
                             errorhandling=False)
                other = MGCmd.MasterCmd()
                other.options['nlo_flavor_grouping'] = None
                other.set_configuration(config, final=True)
                self.assertEqual(other.options['nlo_flavor_grouping'], value)

    def test_lo_only_processes_have_physical_flavours(self):
        """An [LOonly=] process has no real emission, which gives the physical
        flavour rows of the other modes: it is generated with physical
        flavours, and cannot join processes with merged ones."""
        cmd = MGCmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set nlo_flavor_grouping True --no_save')
        cmd.exec_cmd('import model loop_sm')
        cmd.exec_cmd('generate p p > e+ e- [LOonly=QCD]')
        self.assertFalse(cmd._curr_model.merged_particles)
        initial = set(tuple(leg.get('id') for leg in
                            born.born_amp['process']['legs'][:2]) for born in
                      cmd._fks_multi_proc['born_processes'])
        self.assertIn((1, -1), initial)
        self.assertIn((-4, 4), initial)

        cmd.exec_cmd('import model loop_sm')
        cmd.exec_cmd('generate p p > e+ e- [real=QCD]')
        merged = dict(cmd._curr_model.merged_particles)
        self.assertTrue(merged)
        self.assertRaises(InvalidCmd, lambda: cmd.exec_cmd(
            'add process p p > e+ e- j [LOonly=QCD]', errorhandling=False))
        self.assertEqual(dict(cmd._curr_model.merged_particles), merged)

    def test_nlo_flavor_grouping_keeps_supported_grouped_models(self):
        """nlo_flavor_grouping keeps a supported grouped model as it is, and
        reloads an unsupported one with physical flavours."""
        model = import_ufo.import_model(
            'loop_sm', options={'apply_flavor_grouping': False})
        model.merge_flavor([1, 2, 3, 4])

        interface = loop_interface.LoopInterface()
        interface.options['nlo_flavor_grouping'] = True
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
        interface.validate_model(loop_type='virtual', coupling_type=['QCD'])
        self.assertIsNot(interface._curr_model, unsupported)
        self.assertEqual(interface._curr_model['name'], 'loop_sm')
        self.assertFalse(interface._curr_model.merged_particles)
        self.assertTrue(interface.options['apply_flavor_grouping'])


#===============================================================================
# TestGroupedLoopInducedMadevent
#===============================================================================
class TestGroupedLoopInducedMadevent(unittest.TestCase):
    """The madevent output of a loop-induced process with several flavours.

    q q~ > h g a has a top loop, and the photon is radiated by the quarks: the
    four rows of the matrix element are two flavours of the output, each
    evaluated by MadLoop with its first row
    (dev/notes/nlo_flavour_grouping_validation.md, [noborn=]).
    """

    @classmethod
    def setUpClass(cls):
        os.chdir(MG5DIR)
        cls.tmpdir = tempfile.mkdtemp(prefix='loop_induced_madevent')
        cls.dirs = {}
        for grouped in (True, False):
            interface = MGCmd.MasterCmd()
            interface.no_notification()
            out_dir = pjoin(cls.tmpdir, 'grouped' if grouped else 'nogroup')
            for line in ['set nlo_flavor_grouping True --no_save',
                         'set group_subprocesses %s --no_save' % grouped,
                         'import model loop_sm',
                         'define q = u d s c',
                         'define qx = u~ d~ s~ c~',
                         'generate q qx > h g a [noborn=QCD]',
                         'output madevent %s -f -nojpeg' % out_dir]:
                interface.exec_cmd(line, errorhandling=False, printcmd=False,
                                   precmd=True)
            cls.dirs[grouped] = pjoin(out_dir, 'SubProcesses')

    @classmethod
    def tearDownClass(cls):
        os.chdir(MG5DIR)
        shutil.rmtree(cls.tmpdir, ignore_errors=True)

    def read(self, grouped, pattern):
        """The one file that matches, without its line continuations."""
        [path] = misc.glob(pattern, self.dirs[grouped])
        with open(path) as fsock:
            return re.sub(r'\n     \$\s*', '', fsock.read())

    def test_wrapper_evaluates_the_row_of_the_flavour(self):
        """SMATRIX gives MadLoop the first row of the flavour IFLAV."""
        for grouped, matrix in ((True, 'P0*/matrix1.f'),
                                (False, 'P0*/matrix.f')):
            text = self.read(grouped, matrix)
            self.assertIn('DATA ML_FLAV/1,2/', text)
            calls = re.findall(r'CALL \w+(SLOOPMATRIX\w*)\((.*?),ANS_ML', text)
            self.assertEqual(calls, [
                ('SLOOPMATRIX_THRES_FLAVOR', 'P,ML_FLAV(IFLAV)'),
                ('SLOOPMATRIXHEL_THRES_FLAVOR', 'P,I,ML_FLAV(IFLAV)'),
                ('SLOOPMATRIXHEL_THRES_FLAVOR', 'P,I,ML_FLAV(IFLAV)')])
            # auto_dsig reads the flavours there: d and u of the light quarks
            self.assertEqual(
                re.findall(r'DATA \(FLAVOR\(I,  \d\),I=  1, NEXTERNAL\) '
                           r'/(\d), (\d), ', text), [('1', '1'), ('2', '2')])

    def test_good_helicities_per_flavour(self):
        """The wrapper and the code that saves its good helicities declare the
        common block alike."""
        for grouped, matrix, dsig in (
                (True, 'P0*/matrix1.f', 'P0*/auto_dsig.f'),
                (False, 'P0*/matrix.f', 'P0*/auto_dsig.f')):
            dims = [set(dim.replace(' ', '') for dim in re.findall(
                        r'(?:LOGICAL GOODHEL|INTEGER NTRY)\(.*?\)',
                        self.read(grouped, name))) for name in (matrix, dsig)]
            self.assertEqual(dims[0], dims[1])
            self.assertTrue(all('MAXFLAVPERPROC' in dim for dim in dims[0]))

    def test_filters_of_every_flavour_are_initialised(self):
        """MadLoop keeps filters for the rows of the wrapper only, and
        initMadLoop asks for all of them."""
        text = self.read(True, 'PV0*/loop_matrix.f')
        self.assertIn('PARAMETER (FILTER_FLAV_IDX=-1)', text)
        self.assertIn('DATA FILTER_SLOT/1,2,0,0/', text)
        self.assertRegex(self.read(True, 'PV0*/check_sa.f'),
            r'CALL \w+SLOOPMATRIX_THRES_FLAVOR\(P,2,MATELEM\(0,0\)')
        [virtual] = misc.glob('PV0*', self.dirs[True])
        card = {'UseLoopFilter': False, 'HelicityFilterLevel': 2}
        files = MadLoopInitializer.filter_files
        self.assertEqual(files(virtual, card),
                         ['HelFilter_1.dat', 'HelFilter_2.dat'])
        card['HelicityFilterLevel'] = 0
        self.assertEqual(files(virtual, card), [])
        # an output with one flavour has the usual files
        card['UseLoopFilter'] = True
        self.assertEqual(files(self.tmpdir, card), ['LoopFilter.dat'])


    def test_flavour_couplings_with_alpha_s_are_scalars(self):
        """q q~ > z g [LIxtree=QCD] has tree diagrams, hence R2 terms that
        depend on alpha_s and on the flavour. The couplings of a loop-induced
        output are scalars, and so are the tables that point to them."""
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        out_dir = pjoin(self.tmpdir, 'interference')
        for line in ['set nlo_flavor_grouping True --no_save',
                     'import model loop_sm',
                     'define q = u d',
                     'define qx = u~ d~',
                     'generate q qx > z g [LIxtree=QCD] q qx > z g',
                     'output madevent %s -f -nojpeg' % out_dir]:
            interface.exec_cmd(line, errorhandling=False, printcmd=False,
                               precmd=True)
        with open(pjoin(out_dir, 'Source', 'MODEL',
                        'flavor_couplings.f')) as fsock:
            text = fsock.read()
        for pdg, quark in ((1, 'DDZ'), (2, 'UUZ')):
            self.assertRegex(text, r'FLV_\d+ %% VAL\(%d\) %%P  =>  R2_%s_V2\n'
                             % (pdg, quark))
        self.assertNotIn('VECSIZE_MEMMAX', text)

    def test_processes_with_other_flavours_are_joined(self):
        """e+ e- and mu+ mu- have the same legs, not the same flavours: they
        are two rows of one matrix element, each once if they overlap."""
        for first, second in (('e+ e-', 'mu+ mu-'), ('l+ l-', 'e+ e-')):
            interface = MGCmd.MasterCmd()
            interface.no_notification()
            for line in ['set nlo_flavor_grouping True --no_save',
                         'import model loop_sm',
                         'generate g g > %s g [noborn=QCD]' % first,
                         'add process g g > %s g [noborn=QCD]' % second]:
                interface.exec_cmd(line, errorhandling=False, printcmd=False)
            self.assertRaises(InvalidCmd, interface.do_add,
                'process g g > %s g [noborn=QCD]' % second)
            [matrix_element] = loop_helas_objects.LoopHelasProcess(
                interface._curr_amps, optimized_output=True
            ).get_matrix_elements()
            self.assertEqual(
                [[pdgs[2:4] for pdgs in rows] for rows in
                 matrix_element.get_external_flavors_with_iden(
                                                          return_pdgs=True)[1]],
                [[[-11, 11], [-13, 13]]])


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

        for command in ('generate', 'add process'):
            interface = MGCmd.MasterCmd()
            interface.no_notification()
            self.assertFalse(interface._curr_model)
            interface.exec_cmd('%s %s' % (command, LOOP_INDUCED_PROCESS),
                               printcmd=False, precmd=True)
            self.assertEqual(interface._curr_model.get('name'), 'loop_sm')

    def test_process_added_after_an_output(self):
        """The next output has the added process, and still every process of
        the matrix elements of the first one (g c > h c, with g u > h u)."""

        interface = get_interface('g q > h q [noborn=QCD]', define='q = u c')
        for line in ('output standalone_fortran %s -f' % pjoin(self.tmpdir, '1'),
                     'add process g g > h [noborn=QCD]',
                     'output standalone_fortran %s -f' % pjoin(self.tmpdir, '2')):
            interface.exec_cmd(line, printcmd=False, precmd=True,
                               errorhandling=False)
        self.assertEqual(sorted(
            [leg.get('id') for leg in process.get('legs')] for matrix_element in
            interface._curr_matrix_elements.get_matrix_elements()
            for process in matrix_element.get('processes')),
            [[21, 2, 25, 2], [21, 4, 25, 4], [21, 21, 25]])

    def test_standalone_output_of_merged_flavours(self):
        """The main functions of a standalone library evaluate one flavour:
        'auto' writes the physical ones, and True warns."""

        process = 'g u > h u [noborn=QCD]'
        interface = get_interface(process, grouped='auto')
        self.assertTrue(interface._curr_model.merged_particles)
        interface.exec_cmd('add process g c > h c [noborn=QCD]')
        # it changes the output, not the processes
        interface.exec_cmd('set max_npoint_for_channel 4 --no_save')
        out_dir = pjoin(self.tmpdir, 'auto')
        interface.exec_cmd('output standalone_fortran %s -f' % out_dir,
                           printcmd=False, precmd=True, errorhandling=False)
        self.assertFalse(interface._curr_model.merged_particles)
        [matrix_element] = \
                interface._curr_matrix_elements.get_matrix_elements()
        self.assertEqual([[leg.get('id') for leg in process.get('legs')]
                          for process in matrix_element.get('processes')],
                         [[21, 2, 25, 2], [21, 4, 25, 4]])
        self.assertTrue(misc.glob('P*_gu_hu', pjoin(out_dir, 'SubProcesses')))
        self.assertEqual(interface._done_export,
                         (os.path.realpath(out_dir), 'standalone_fortran'))
        self.assertEqual(interface.options['max_npoint_for_channel'], 4)

        interface = get_interface('g q > h q [noborn=QCD]', grouped=True,
                                  define='q = u d')
        out_dir = pjoin(self.tmpdir, 'true')
        with self.assertLogs('madgraph.loop_exporter', 'WARNING') as logs:
            interface.exec_cmd('output standalone_fortran %s -f' % out_dir,
                               printcmd=False, precmd=True, errorhandling=False)
        self.assertIn('evaluate the first one only', '\n'.join(logs.output))
        self.assertTrue(interface._curr_model.merged_particles)

    def test_check_uses_the_loop_interface(self):
        """'check' of a loop-induced process prepares the model as for [virt=]:
        merged, it evaluated flavours without any diagram (u d~ > h g)."""

        for process, pdgs in (('g u > h u', [21, 2, 25, 2]),
                              ('g g > h', [21, 21, 25])):
            interface = get_interface('%s [noborn=QCD]' % process,
                                      grouped='auto')
            interface._done_export = ('PROC', 'madevent')
            with mock.patch.object(loop_interface.mg_interface.MadGraphCmd,
                                   'do_check') as check:
                interface.exec_cmd('check full u u~ > h g [noborn=QCD]',
                                   printcmd=False)
            check.assert_called_once()
            # the process generated before can still be written, and its last
            # output launched
            self.assertEqual(interface.current_interface, 'MadGraph')
            self.assertFalse(interface._curr_model.merged_particles)
            self.assertEqual([leg.get('id') for leg in
                    interface._curr_amps[0].get('process').get('legs')], pdgs)
            self.assertEqual(interface._done_export, ('PROC', 'madevent'))

    def test_check_of_merged_flavours_warns(self):
        """With nlo_flavor_grouping True, 'check' says that it evaluates one
        flavour, for a line with several."""

        interface = get_interface(grouped=True)
        interface.exec_cmd('define q = u d', printcmd=False, precmd=True)
        interface.exec_cmd('define qx = u~ d~', printcmd=False, precmd=True)
        for process, warned in (('q qx > h g', True), ('u u~ > h g', False)):
            with mock.patch.object(loop_interface.mg_interface.MadGraphCmd,
                                   'do_check'), \
                 mock.patch.object(loop_interface.logger, 'warning') as warning:
                interface.exec_cmd('check full %s [noborn=QCD]' % process,
                                   printcmd=False, errorhandling=False)
            self.assertEqual(any('only the first flavour' in str(call)
                                 for call in warning.mock_calls), warned)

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

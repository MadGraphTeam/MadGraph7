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
"""Unit tests for the reweight interface helpers."""
from __future__ import absolute_import

import copy
import itertools
import logging
import os
import shutil
import tempfile
import unittest
from unittest import mock

import madgraph.interface.reweight_interface as rwgt_interface
import madgraph.models.import_ufo as import_ufo
import madgraph.various.banner as banner
import madgraph.various.lhe_parser as lhe_parser
from madgraph import MG5DIR


class FakeEvent(object):
    """Only what _pdg_for_me_call touches: the concrete per-leg PDGs."""

    def __init__(self, pdgs):
        self.pdgs = list(pdgs)

    def get_pdg(self, momenta):
        return list(self.pdgs)


class FakeModel(dict):
    """Stand-in for a model carrying a merged_particles map."""

    def __init__(self, merged):
        dict.__init__(self)
        self['merged_particles'] = merged


class TestPdgForMeCall(unittest.TestCase):
    """The merged-particle labels carried by the generated process must be
    converted back to the concrete PDGs of the event before they are handed to
    the fortran, for BOTH signs of the merged code.

    merged_particles is keyed by the positive code only, so the membership test
    has to be done on abs(). A subprocess whose grouped legs are all
    anti-particles -- g q~ > w+ q~, get_pdg_order [21,-81,24,-81] -- used to
    keep its -81 labels, which the fortran flavor mapping resolves to "no
    flavour": SMATRIXHEL returned an exact 0 (raising "Invalid matrix element")
    and GET_DENSITY returned an all-zero density matrix.
    """

    # {merged code: members}, as apply_flavor_grouping builds it: POSITIVE keys
    MERGED = {81: [1, 2, 3, 4], 82: [11, 13]}

    def setUp(self):
        self.obj = rwgt_interface.ReweightInterface.__new__(
            rwgt_interface.ReweightInterface)
        self.obj.merged_particles = None
        # __del__ calls do_quit; keep it a no-op on this bare instance
        self.obj.exitted = True
        self.model = FakeModel(self.MERGED)

    def call(self, orig_order, event_pdgs, model=None):
        event = FakeEvent(event_pdgs)
        model = self.model if model is None else model
        return self.obj._pdg_for_me_call(event, orig_order, None, model)

    def test_negative_merged_labels_are_resolved(self):
        """g q~ > w+ q~ -- the regression: every grouped leg is an antiparticle
        so both merged codes are NEGATIVE."""
        # process legs [21,-81,24,-81], event is g d~ > w+ u~
        out = self.call(((21, -81), (24, -81)), [21, -1, 24, -2])
        self.assertEqual(out, [21, -1, 24, -2])

    def test_positive_merged_labels_are_resolved(self):
        """g q > w+ q -- positive merged codes, the case that always worked."""
        out = self.call(((21, 81), (24, 81)), [21, 2, 24, 1])
        self.assertEqual(out, [21, 2, 24, 1])

    def test_mixed_sign_merged_labels_are_resolved(self):
        """q q~ > w+ g -- one leg of each sign."""
        out = self.call(((81, -81), (24, 21)), [2, -1, 24, 21])
        self.assertEqual(out, [2, -1, 24, 21])

    def test_negative_lepton_merged_label_is_resolved(self):
        """The same for the charged-lepton group (82), to pin that the fix is
        not specific to the jet code."""
        out = self.call(((-82, 82), (24, -24)), [-11, 13, 24, -24])
        self.assertEqual(out, [-11, 13, 24, -24])

    def test_no_merged_leg_keeps_the_process_order(self):
        """A process with no grouped leg must keep orig_order untouched, so the
        legs stay in the order the matrix element expects."""
        out = self.call(((21, 21), (24, -24)), [21, 21, -24, 24])
        self.assertEqual(out, [21, 21, 24, -24])

    def test_no_flavor_grouping_keeps_the_process_order(self):
        """Without flavor grouping merged_particles is empty and the event PDGs
        must not be substituted (the pre-flavor-grouping behavior)."""
        out = self.call(((21, -1), (24, -2)), [21, -1, 24, -2],
                        model=FakeModel({}))
        self.assertEqual(out, [21, -1, 24, -2])

    def test_falls_back_to_self_merged_particles(self):
        """When there is no model to consult (the load_from_pickle path) the
        map saved on the instance is used -- with the same sign handling."""
        self.obj.merged_particles = self.MERGED
        out = self.call(((21, -81), (24, -81)), [21, -1, 24, -2], model=None)
        self.assertEqual(out, [21, -1, 24, -2])


class FakeMG5Cmd(object):
    """Records the commands the reweight hands to its MG5 interface."""

    _curr_amps = []
    _export_format = None

    def __init__(self):
        self.commands = []

    def single_gauge_for_output(self, args):
        pass

    def exec_cmd(self, line, *args, **opts):
        self.commands.append(line)
        if line.startswith('output'):
            os.makedirs(os.path.join(line.split()[2], 'SubProcesses'),
                        exist_ok=True)


class TestReweightGenerationFoldsCrossings(unittest.TestCase):
    """The reweight generates its own matrix elements from the proc card lines,
    and reads a crossed subprocess folded onto its base (build_cross_resolve).
    A proc card line carries no --use_crossing unless the user gave one, so the
    reweight states its own choice rather than leaning on the default of a
    generation: folded, except in the modes that need every crossed subprocess
    as an rw_me matrix element of its own."""

    def setUp(self):
        self.obj = rwgt_interface.ReweightInterface.__new__(
            rwgt_interface.ReweightInterface)
        # __del__ calls do_quit; keep it a no-op on this bare instance
        self.obj.exitted = True
        self.obj.keep_ordering = False
        self.obj.use_eventid = False
        self.obj.flag_density_matrix = False
        self.obj.inc_sudakov = False
        self.obj.nb_rw = 0
        self.obj.path2prefix = {}
        self.obj.mg5cmd = FakeMG5Cmd()
        self.path = tempfile.mkdtemp(prefix='rwgt_crossing')

    def tearDown(self):
        shutil.rmtree(self.path)

    def generate(self, processes):
        """The process definitions of the generate command the reweight
        issues for `processes` (proc card lines)."""
        data = {'path': self.path, 'paths': ['rw_me', 'rw_mevirt'],
                'processes': list(processes)}
        self.obj.create_standalone_tree_directory(data)
        # one command per definition: the generate, then its add process
        commands = self.obj.mg5cmd.commands
        start = [i for i, c in enumerate(commands) if c.startswith('generate')]
        self.assertEqual(len(start), 1)
        sequence = [commands[start[0]]]
        for command in commands[start[0] + 1:]:
            if not command.startswith('add process'):
                break
            sequence.append(command)
        line = ';'.join(c.replace('generate', '', 1) if i == 0 else c
                        for i, c in enumerate(sequence))
        return [p.replace('add process', '', 1).strip()
                for p in line.split(';') if p.strip()]

    def test_tree_definitions_fold_their_crossings(self):
        """the regression: every tree definition asks for the folding"""
        self.assertEqual(self.generate(['p p > w+ j', 'p p > w+ j j @2']),
                         ['p p > w+ j --use_crossing=True',
                          'p p > w+ j j @2 --use_crossing=True'])

    def test_keep_ordering_unfolds(self):
        """keep_ordering needs one directory per crossed subprocess, and the
        False comes last so that it also overrides a True from the card."""
        self.obj.keep_ordering = True
        self.assertEqual(self.generate(['p p > w+ j --use_crossing=True']),
             ['p p > w+ j --use_crossing=True --use_crossing=False'])

    def test_density_mode_unfolds(self):
        self.obj.flag_density_matrix = True
        self.assertEqual(self.generate(['p p > w+ j']),
                         ['p p > w+ j --use_crossing=False'])

    def test_use_eventid_unfolds(self):
        """the folded entry point takes no process id"""
        self.obj.use_eventid = True
        self.assertEqual(self.generate(['p p > w+ j']),
                         ['p p > w+ j --use_crossing=False'])

    def test_polarised_beams_unfold(self):
        """the crossing-aware SMATRIX refuses a polarised beam at a crossed
        flavor index with a Fortran STOP: polarised events are reweighted
        unfolded, even against an explicit True replayed from the card (madevent
        folds e- u~ > e- u~ onto e- u > e- u when only beam 1 is polarised)"""
        card = banner.RunCardLO()
        card['lpp1'] = card['lpp2'] = 0
        card['polbeam1'] = 80
        self.obj.banner = banner.Banner()
        self.obj.banner['mgruncard'] = card
        self.assertEqual(self.generate(['e- q > e- q --use_crossing=True']),
             ['e- q > e- q --use_crossing=True --use_crossing=False'])
        card['polbeam1'] = 0
        self.obj.mg5cmd = FakeMG5Cmd()
        self.assertEqual(self.generate(['e- q > e- q']),
                         ['e- q > e- q --use_crossing=True'])

    def test_explicit_choice_is_replayed(self):
        """an explicit --use_crossing on a proc card line is the user's choice,
        sticky for the whole definition: nothing is added to any line."""
        for flag in ['--use_crossing=False', '--use_crossing=True',
                     '--use_crossing', '--no_crossing']:
            self.obj.mg5cmd = FakeMG5Cmd()
            self.assertEqual(
                self.generate(['p p > w+ j', 'p p > w+ j j %s' % flag]),
                ['p p > w+ j', 'p p > w+ j j %s' % flag])

    def test_perturbative_definition_is_not_folded(self):
        """the reweight reads the LO lines of a [...] definition unfolded, and
        the EW Sudakov output is no folding format: with crossing on by default
        for a generation, both have to say so."""
        self.assertEqual(self.obj.tree_crossing_flag(
            ['p p > w+ j', 'p p > w+ j [QCD]']), ' --use_crossing=False')
        self.obj.inc_sudakov = True
        self.assertEqual(self.obj.tree_crossing_flag(['p p > t t~']),
                         ' --use_crossing=False')

    def test_lo_lines_of_a_perturbative_definition_get_the_flag(self):
        """get_LO_definition_from_NLO returns define and add process lines:
        the tree add process lines get the flag, the define and the [...] lines
        (loop path, which reads no --use_crossing) do not."""
        lines = ('define pert_QCD = g u;'
                 'add process p p > z pert_QCD --no_warning=duplicate;'
                 'add process p p > z [LOonly=QCD] --ewsudakov;')
        self.assertEqual(
            rwgt_interface.ReweightInterface.with_crossing_flag(
                lines, ' --use_crossing=False'),
            'define pert_QCD = g u;'
            'add process p p > z pert_QCD --no_warning=duplicate '
            '--use_crossing=False ;'
            'add process p p > z [LOonly=QCD] --ewsudakov;')
        self.assertEqual(
            rwgt_interface.ReweightInterface.with_crossing_flag(lines, ''),
            lines)


class TestEWSchemeOfTheProcCard(unittest.TestCase):
    """The matrix elements of the reweighting are in the EW scheme of the
    generation: a `set EWscheme` of the proc card acts on the model loaded at
    that point, an `import model` below it restores the default scheme."""

    @staticmethod
    def load(scheme, complex_mass=False):
        model = import_ufo.import_model(
            os.path.join(MG5DIR, 'models', 'sm'), decay=False,
            complex_mass_scheme=complex_mass)
        if scheme:
            model.change_electroweak_mode(scheme)
        return model

    def param_card(self, scheme, complex_mass):
        return self.load(scheme, complex_mass).write_param_card()

    def scheme(self, *lines, **opts):
        """the scheme of the model of the reweighting, after a check that the
        model of mg5cmd has the same one. The inputs of the sample are
        those of the model in the scheme `sample` (default: the last `set
        EWscheme` of the proc card)"""
        obj = rwgt_interface.ReweightInterface.__new__(
            rwgt_interface.ReweightInterface)
        obj.exitted = True      # nothing to clean at deletion
        obj.inc_sudakov = False
        obj.rwgt_dir = '/not/existing'
        obj.mg5cmd = FakeMG5Cmd()
        obj.mg5cmd.options = {}
        obj.mg5cmd._curr_model = {'name': 'sm'}
        obj.banner = banner.Banner()
        obj.banner['mg5proccard'] = '\n'.join(
            ('#* VERSION 3.8.2 *',) + lines +
            (opts.get('process', 'generate e+ e- > mu+ mu-'), ''))
        obj.banner.charge_card('proc_card')
        complex_mass = opts.get('complex_mass', False)
        last = [l.split()[-1] for l in lines if 'EWscheme' in l]
        obj.banner['slha'] = self.param_card(
            opts.get('sample', last[-1] if last else None), complex_mass)
        def load_model(name, mg_names, cms=False, ew_scheme=None):
            obj.model = self.load(ew_scheme, complex_mass)
        obj.load_model = mock.Mock(side_effect=load_model)
        obj.load_interface_model()
        commands = obj.mg5cmd.commands
        start = [i for i, c in enumerate(commands) if c.startswith('import model')]
        self.assertEqual(len(start), 1)
        after = [c for c in commands[start[0]:] if 'EWscheme' in c]
        scheme = (obj.load_model.call_args[0] + (None,))[3]
        self.assertEqual(after, ['set EWscheme %s' % scheme] if scheme else [])
        return scheme

    def test_scheme_of_the_last_model(self):
        self.assertEqual(self.scheme('import model sm', 'set EWscheme external'),
                         'external')
        self.assertEqual(self.scheme('set EWscheme external'), 'external')
        self.assertEqual(self.scheme('import model sm', 'set EWscheme external',
                                     'define q = u d', 'import model sm-no_b_mass',
                                     'set EWscheme MZ_MW_alpha'), 'MZ_MW_alpha')

    def test_scheme_set_before_the_model(self):
        self.assertIsNone(self.scheme('import model sm'))
        self.assertIsNone(self.scheme('import model sm', 'set EWscheme external',
                                      'import model sm-no_b_mass'))
        self.assertIsNone(self.scheme('set EWscheme external', 'import model sm'))

    def test_scheme_lost_by_the_generation(self):
        """the generation loaded the model again, without an `import model`
        in the proc card (process at NLO, choice of the gauge)"""
        for scheme in ('external', 'MZ_MW_alpha'):
            lines = ('import model sm', 'set EWscheme %s' % scheme)
            # whatever the param_card: the user can give the one of another output
            for sample in (None, scheme):
                self.assertIsNone(self.scheme(*lines + ('set gauge FD',), sample=sample))
            nlo = 'generate e+ e- > u u~ [QCD]'
            self.assertIsNone(self.scheme(*lines, process=nlo, sample=None))
            self.assertEqual(self.scheme(*lines, process=nlo), scheme)
            # no change: the model was not loaded again
            for line in ('set gauge unitary', 'set complex_mass_scheme False'):
                self.assertEqual(self.scheme(*lines + (line,)), scheme)
            fd = ('set gauge FD',) + lines
            self.assertEqual(self.scheme(*fd + ('set gauge FD',)), scheme)
            self.assertIsNone(self.scheme(*fd + ('set gauge unitary',)))
        self.assertIsNone(self.scheme(
            'set EWscheme external', 'set complex_mass_scheme True',
            sample=None, complex_mass=True))
        # nothing in the proc card shows it, but sw2 is not in the param_card
        self.assertIsNone(self.scheme('set EWscheme external', sample=None))
        # a param_card of the default scheme, given by the user
        self.assertEqual(self.scheme('set EWscheme MZ_MW_alpha', 'set gauge unitary',
                                     sample=None), 'MZ_MW_alpha')


class FakeOutputMG5Cmd(FakeMG5Cmd):
    """Also writes, at each 'output', the crossed_flavors.dat a folded (or
    unfolded) generation of the last 'generate' leaves behind."""

    def __init__(self, folded_record):
        FakeMG5Cmd.__init__(self)
        self.folded_record = folded_record

    def exec_cmd(self, line, *args, **opts):
        FakeMG5Cmd.exec_cmd(self, line, *args, **opts)
        if not line.startswith('output'):
            return
        generate = [c for c in self.commands if c.startswith('generate')][-1]
        sub = os.path.join(line.split()[2], 'SubProcesses')
        with open(os.path.join(sub, 'crossed_flavors.dat'), 'w') as f:
            f.write('# <proc_prefix> <complete> <crossing row K> ...\n')
            f.write('M0_ 1\n' if '--use_crossing=False' in generate
                    else self.folded_record)


class TestReweightGenerationUnfoldsIncompleteRecords(unittest.TestCase):
    """A folded crossed subprocess is reached only through the rows of
    crossed_flavors.dat (build_cross_resolve). When a record could not name all
    the crossed subprocesses it folded (complete 0) -- g g > w+ q q~ lost
    g q > w+ g q that way, and every V j j / j j reweight then stopped at its
    first g q event -- the generation is redone with the crossings unfolded."""

    def setUp(self):
        self.obj = rwgt_interface.ReweightInterface.__new__(
            rwgt_interface.ReweightInterface)
        # __del__ calls do_quit; keep it a no-op on this bare instance
        self.obj.exitted = True
        self.obj.keep_ordering = False
        self.obj.use_eventid = False
        self.obj.flag_density_matrix = False
        self.obj.inc_sudakov = False
        self.obj.nb_rw = 0
        self.obj.path2prefix = {}
        self.path = tempfile.mkdtemp(prefix='rwgt_crossing')

    def tearDown(self):
        shutil.rmtree(self.path)

    def commands(self, record, processes=('p p > w+ j j',)):
        self.obj.mg5cmd = FakeOutputMG5Cmd(record)
        data = {'path': self.path, 'paths': ['rw_me', 'rw_mevirt'],
                'processes': list(processes)}
        self.obj.create_standalone_tree_directory(data)
        return [c.split(' --', 1)[0] if c.startswith('output') else c
                for c in self.obj.mg5cmd.commands
                if c.startswith('generate') or c.startswith('output')]

    def test_incomplete_record_is_generated_again_unfolded(self):
        out = os.path.join(self.path, 'rw_me')
        self.assertEqual(
            self.commands('M0_ 0 1 2 3\nM1_ 1 1 2\n'),
            ['generate p p > w+ j j --use_crossing=True ;',
             'output %s %s' % (self.obj.sa_class, out),
             'generate p p > w+ j j --use_crossing=False ;',
             'output %s %s' % (self.obj.sa_class, out)])
        self.assertEqual(self.obj.read_crossing_records(
            os.path.join(out, 'SubProcesses')), {'m0_': ([], True)})

    def test_complete_record_is_kept_folded(self):
        self.assertEqual(
            [c.split()[0] for c in
             self.commands('M0_ 1 1 2 3 4 5 6\nM1_ 1 1 2 3 4 5 6\n')],
            ['generate', 'output'])

    def test_explicit_true_is_generated_again_unfolded(self):
        """the card's True cannot be honoured soundly either; the False comes
        last, which wins for the whole definition"""
        self.assertEqual(
            self.commands('M0_ 0 1\n',
                          ['p p > w+ j j --use_crossing=True'])[2],
            'generate p p > w+ j j --use_crossing=True --use_crossing=False ;')


class TestFindMatrixElement(unittest.TestCase):
    """With flavor grouping a crossed q q~ pair leaves the merged all-leg
    multiset of its base unchanged: u d~ > w+ g g and g g > w+ q q~ are both
    {81,-81,24,21,21}, which is all the legacy get_crossing_tag compares. It
    used to be asked first, so a folded u d~ > w+ g g event was claimed for the
    base and handed to get_all_momenta in the base's leg order (ValueError: a
    gluon cannot be moved across by a sign flip) instead of being evaluated
    through the crossing the generation folded."""

    base_tag = ((21, 21), (-81, 24, 81))
    base = ([[21, 21], [24, 81, -81]], 'rw_me/SubProcesses', {'base': 1})
    tag = ((-81, 81), (21, 21, 24))
    phys = ((-1, 2), (21, 21, 24))
    folded = ([[2, -1], [24, 21, 21]], 'rw_me/SubProcesses', {'crossed': 1},
              1, 59)

    def setUp(self):
        self.obj = rwgt_interface.ReweightInterface.__new__(
            rwgt_interface.ReweightInterface)
        # __del__ calls do_quit; keep it a no-op on this bare instance
        self.obj.exitted = True
        self.obj.is_decay = False
        self.obj.keep_ordering = self.obj.use_eventid = False
        self.obj.helicity_reweighting = False
        self.obj.revert_merged = dict((q, 81) for q in (1, 2, 3, 4))
        self.obj.id_to_path = {self.base_tag: self.base}
        self.obj.cross_resolve = {
            self.tag: [self.folded + ([2, -1, 24, 21, 21],)]}

    def test_the_legacy_lookup_would_claim_the_event(self):
        """the premise: without the folded lookup it is the base's"""
        self.assertEqual(self.obj.get_crossing_tag(self.tag), self.base_tag)

    def test_folded_crossing_comes_first(self):
        self.assertEqual(
            self.obj.find_matrix_elements(self.tag, self.phys,
                                          self.obj.id_to_path,
                                          self.obj.cross_resolve),
            [self.folded])

    def test_folded_crossing_with_decay(self):
        """z > c c~ with d d~ and z > d d~ with c c~ are two flavors of one
        matrix element, with the same physical PDGs"""
        order = lhe_parser.LegOrder([[-81, 81], [81, -81, 81, -81]],
                                    {'m0_': [(23, (2, 3))]})
        candidates = [(order, 'rw_me/SubProcesses', {}, 1, index,
                       [-2, 2, z, -z, q, -q])
                      for index, (z, q) in enumerate(((1, 4), (4, 1)))]
        tag = ((-81, 81), (-81, -81, 81, 81))
        for z, q in ((1, 4), (4, 1)):
            event = lhe_parser.Event('\n'.join(
                ['<event>', ' 7 1 1. 100. 7.5e-3 0.12'] +
                [' %d %d %d %d 0 0 0. 0. 0. 1. 0. 0. 1' % line for line in
                 ((-2, -1, 0, 0), (2, -1, 0, 0), (q, 1, 1, 2), (-q, 1, 1, 2),
                  (23, 2, 1, 2), (z, 1, 5, 5), (-z, 1, 5, 5))] + ['</event>']))
            [found] = self.obj.find_matrix_elements(
                tag, event.get_tag_and_order(None)[0], {}, {tag: candidates},
                event=event)
            self.assertEqual(found[0], ([-2, 2], [z, -z, q, -q]))
            self.assertEqual(found[4], 0 if z == 1 else 1)

            # without the z it can be the one or the other: both are left
            # (refused if they differ, see get_common_value), but for events
            # in the order of the matrix element
            event = lhe_parser.Event('\n'.join(
                ['<event>', ' 6 1 1. 100. 7.5e-3 0.12'] +
                [' %d %d %d %d 0 0 0. 0. 0. 1. 0. 0. 1' % line for line in
                 ((-2, -1, 0, 0), (2, -1, 0, 0), (z, 1, 1, 2), (-z, 1, 1, 2),
                  (q, 1, 1, 2), (-q, 1, 1, 2))] + ['</event>']))
            args = (tag, event.get_tag_and_order(None)[0], {},
                    {tag: candidates}, None, event)
            self.obj.keep_ordering = False
            self.assertEqual([one[4] for one in
                              self.obj.find_matrix_elements(*args)], [0, 1])
            self.obj.keep_ordering = True
            self.assertEqual(self.obj.find_matrix_elements(*args), [found])
            self.obj.keep_ordering = False

    def test_folded_crossing_order(self):
        """the flavor index of c~ s~ > z s~ c~ fixes the flavor of each leg,
        so each particle has to get the momentum and the helicity of its own
        leg whatever the order of the event is. They used to be taken in the
        order of the merged codes: c~ s~ > z c~ s~ had the ones of the final
        c~ and s~ exchanged (weights wrong, or 0: 'Invalid matrix element')"""
        merged = [[-81, -81], [23, -81, -81]]
        self.obj.cross_resolve = {((-81, -81), (-81, -81, 23)): [
            (merged, 'rw_me/SubProcesses', {}, 1, 59, [-4, -3, 23, -3, -4])]}
        self.obj.keep_ordering = False
        # 'change boost' reads the momenta again
        self.obj.boost_event = lhe_parser.FourMomentum(5., 0., 0., 3.)
        legs = {(-1, -4): (7., 0., 0., 7.), (-1, -3): (5., 0., 0., -5.),
                (1, 23): (6., 1., 2., 3.), (1, -3): (4., 0., 4., 0.),
                (1, -4): (2., -1., -6., -1.)}
        helicity = {(-1, -4): 1, (-1, -3): -1, (1, 23): 0, (1, -3): 1,
                    (1, -4): -1}
        for initial in itertools.permutations([-4, -3]):
            for final in itertools.permutations([23, -3, -4]):
                event = lhe_parser.Event()
                for key in [(-1, pdg) for pdg in initial] + \
                           [(1, pdg) for pdg in final]:
                    part = lhe_parser.Particle(event=event)
                    part.status, part.pid = key
                    part.E, part.px, part.py, part.pz = legs[key]
                    part.helicity = helicity[key]
                    part.mother1 = part.mother2 = 0
                    event.append(part)
                tag, _ = event.get_tag_and_order(self.obj.revert_merged)
                phys, _ = event.get_tag_and_order(None)
                order = self.obj.find_matrix_elements(
                    tag, phys, {}, self.obj.cross_resolve)[0][0]
                wanted = [(-1, -4), (-1, -3), (1, 23), (1, -3), (1, -4)]
                merged_map = self.obj.get_merged_map(order)
                all_p = event.get_all_momenta(order, merged_map=merged_map,
                                              decay_chain=True)
                self.assertEqual(all_p, [[legs[key] for key in wanted]])
                boosted = copy.deepcopy(event)
                boosted.boost(self.obj.boost_event)
                boosted = dict(((part.status, part.pid),
                                (part.E, part.px, part.py, part.pz))
                               for part in boosted)
                self.assertEqual(
                    self.obj.method_boost_event(event, all_p, order, 1),
                    [[boosted[key] for key in wanted]])
                self.assertEqual(
                    event.get_helicity(order, merged_map=merged_map,
                                       decay_chain=True),
                    [helicity[key] for key in wanted])

        # an order with merged codes still needs the map
        self.assertEqual(self.obj.get_merged_map(merged),
                         self.obj.revert_merged)

    def test_keep_ordering_tag(self):
        """'change keep_ordering True': the final state keeps the order of the
        event, but has the codes of the matrix elements. It used to have its
        physical PDGs, which are never in id_to_path."""
        self.assertEqual(
            self.obj.get_ordered_tag(((21, 81), (-81, 21, 23)),
                                     [[2, 21], [23, -5, 21, -1]]),
            ((21, 81), (23, -5, 21, -81)))
        self.obj.revert_merged = None
        self.assertEqual(
            self.obj.get_ordered_tag(((2, 21), (-1, 23)), [[2, 21], [23, -1]]),
            ((2, 21), (23, -1)))

    def test_direct_entry_and_legacy_fallback(self):
        self.assertEqual(
            self.obj.find_matrix_elements(self.base_tag,
                                          ((21, 21), (-2, 1, 24)),
                                          self.obj.id_to_path,
                                          self.obj.cross_resolve),
            [self.base + (None, None)])
        # nothing folded for it: the legacy lookup still answers
        self.assertEqual(
            self.obj.find_matrix_elements(self.tag, self.phys,
                                          self.obj.id_to_path, {}),
            [self.base + (None, None)])

    def test_second_hypothesis_does_not_use_the_original(self):
        """the legacy lookup searches the matrix elements it was given only"""
        self.assertEqual(
            self.obj.find_matrix_elements(self.tag, self.phys, {}, {}), [])


class SeveralSlotsCase(unittest.TestCase):
    """A f2py library where several entries of get_pdg_order have the same
    initial/final state (the same key of id_to_path). smatrixhel answers as the
    one of a reweighting: the first matrix element with these codes, and with
    the process number when it is asked for one; its value is its slot.
    others: {slot: flavors} of a second matrix element with the codes and the
    number of this slot, which get_prefix does not give."""

    # [(process number, pdg codes, flavors, decays of decay_legs.dat)]
    slots = []
    merged = {}

    library = """
import math
import itertools
slots = %r
values = %r
others = %r
leg_states = %r
def get_pdg_order():
    return [codes for _, codes, _, _ in slots], [pid for pid, _, _, _ in slots]
def get_prefix():
    return [b'M%%d_' %% i for i in range(len(slots))]
def smatrixhel(pdgs, procid, p, alphas, scale2, nhel):
    called.append((list(pdgs), procid, [x[0] for x in zip(*p)], nhel))
    for i, (pid, codes, flavors, _) in enumerate(slots):
        if procid in (-1, 0, pid) and list(pdgs) in \\
                             (flavors or [codes]) + others.get(i + 1, []):
            return values[i]
    return math.nan
called = []
class Config(object): pass
for _i, (_, _codes, _flavors, _) in list(enumerate(slots)) + [
        (_n + 10, (0, slots[_n - 1][1], _f, 0)) for _n, _f in others.items()]:
    _config = Config()
    setattr(_config, 'm%%d_nhel' %% _i, [[1, -1]] * len(_codes) if not
            leg_states else list(zip(*itertools.product(*leg_states[_i]))))
    globals()['m%%d_process_nhel' %% _i] = _config
    globals()['m%%d_get_nhel_entry' %% _i] = lambda: None
    globals()['py_m%%d_get_flavor_layout' %% _i] = \\
        lambda f=_flavors or [_codes]: (len(f), len(f[0]), 1)
    globals()['py_m%%d_get_pdg_for_flavor' %% _i] = \\
        lambda flavor, f=_flavors or [_codes]: f[flavor - 1]
"""

    def load(self, slots, merged=None, values=None, others=None, numbers=None,
             leg_states=None, **opts):
        """numbers: {process number of the library: the one of the events}
        leg_states: helicity states of each leg, for each slot"""
        self.path = tempfile.mkdtemp(prefix='rwgt_slots')
        self.addCleanup(shutil.rmtree, self.path)
        subproc = os.path.join(self.path, 'rw_me', 'SubProcesses')
        os.makedirs(subproc)
        decays = ['%d M%d_ %s\n' % (i + 1, i, ' '.join(map(str, decay)))
                  for i, slot in enumerate(slots) for decay in slot[3]]
        others = others or {}
        prefixes = ['%d M%d_%s\n' % (i + 1, i, ' M%d_' % (i + 11)
                                     if i + 1 in others else '')
                    for i in range(len(slots))]
        library = self.library % (slots, values or
                                  [i + 1. for i in range(len(slots))], others,
                                  leg_states)
        if numbers:
            rwgt_interface.ReweightInterface.write_process_numbers(subproc,
                                                                   numbers)
        for name, text in (('all_matrix2py.py', library),
                           ('all_matrix3py.py', library),
                           ('slot_prefixes.dat', ''.join(prefixes)),
                           ('decay_legs.dat', ''.join(decays))):
            with open(os.path.join(subproc, name), 'w') as fsock:
                fsock.write(text)
        self.obj = obj = rwgt_interface.ReweightInterface.__new__(
            rwgt_interface.ReweightInterface)
        # __del__ calls do_quit; keep it a no-op on this bare instance
        obj.exitted = True
        model = FakeModel(merged or {})
        for name, value in dict(
                is_decay=False, keep_ordering=False, inc_sudakov=False,
                second_model=None, second_process=None, dedicated_path=None,
                model=model, original_model=model, merged_particles=None,
                rwgt_dir=self.path, nb_library=1, path2prefix={}, f2pylib={},
                f2py_suffix={}, served_flavors={}, scale2_is_rooted=(),
                has_nlo=False, helicity_reweighting=False, use_eventid=False,
                options={'identical_particle_in_prod_and_decay': 'average',
                         'allow_missing_finalstate': False},
                set_event_beampol=lambda *args, **opts: None,
                method_boost_event=lambda event, all_p, *args: all_p).items():
            setattr(obj, name, value)
        for name, value in opts.items():
            setattr(obj, name, value)
        obj.load_module()
        self.addCleanup(logging.disable, logging.root.manager.disable)
        logging.disable(logging.CRITICAL)

    @staticmethod
    def event(initial, *finals, **opts):
        """finals: [pdg, products] for a resonance and pdg for a stable
        particle, written in this order. The energy of a particle is its
        position among the external ones, from 1."""
        lines = [' %d -1 0 0 0 0 0. 0. 0. %d. 0. 0. 1' % (pdg, i + 1)
                 for i, pdg in enumerate(initial)]
        count = [len(initial)]

        def write(particles, mothers):
            for particle in particles:
                pdg, products = particle if isinstance(particle, list) else \
                                                              (particle, None)
                if products is None:
                    count[0] += 1
                lines.append(' %d %d %d %d 0 0 0. 0. 0. %d. 0. 0. 1' % (
                    (pdg, 1 if products is None else 2) + mothers +
                    (count[0] if products is None else 500,)))
                if products is not None:
                    write(products, (len(lines), len(lines)))

        write(finals, (1, 2))
        return lhe_parser.Event('<event>\n %d %d 1. 100. 7.5e-3 0.12\n%s\n'
                                '</event>' % (len(lines), opts.get('pid', 1),
                                              '\n'.join(lines)))

    def calculate(self, event):
        with mock.patch('madgraph.interface.reweight_interface.lhe_parser.'
                        'project_massless_partons', lambda p, *a, **o: p):
            return self.obj.calculate_matrix_element(event, 0)

    @property
    def called(self):
        """The arguments of the last call"""
        return self.obj.f2pylib['rw_me', 2].called[-1]


class TestSameCodes(SeveralSlotsCase):
    """e+ e- > z z and e+ e- > z h, all decaying to ta+ ta-: the z h events
    had the matrix element of z z, without a message."""

    codes = [-11, 11, -15, 15, -15, 15]
    zz = (1, codes, [], [(23, 3, 4), (23, 5, 6)])
    zh = (2, codes, [], [(23, 3, 4), (25, 5, 6)])
    beams = (-11, 11)
    tau = [-15, 15]

    def test_the_resonances_tell(self):
        for slots, zz, zh in (([self.zz, self.zh], 1, 2),
                              ([(1,) + self.zh[1:], (2,) + self.zz[1:]],
                               2, 1)):
            self.load(slots)
            for first in (23, 25):
                self.assertEqual(self.calculate(self.event(
                    self.beams, [first, self.tau], [23, self.tau])),
                    zz if first == 23 else zh)
            # the h of this one is on legs 5 and 6
            self.calculate(self.event(self.beams, [25, self.tau],
                                      [23, self.tau]))
            self.assertEqual(self.called[2], [1, 2, 5, 6, 3, 4])

    def test_without_the_resonances(self):
        """refused if the matrix elements differ"""
        event = self.event(self.beams, *(2 * self.tau))
        self.load([self.zz, self.zh])
        self.assertRaises(rwgt_interface.AmbiguousMatrixElements,
                          self.calculate, event)
        # only a part of them
        self.assertRaises(rwgt_interface.AmbiguousMatrixElements,
                          self.calculate, self.event(
                              self.beams, [23, self.tau], *self.tau))
        # the same process in two definitions
        self.load([self.zz, self.zh], values=[3., 3. * (1 + 1e-9)])
        self.assertEqual(self.calculate(event), 3.)

    def test_use_eventid(self):
        self.load([self.zz, self.zh], use_eventid=True)
        for pid in (1, 2):
            self.assertEqual(self.calculate(self.event(
                self.beams, *(2 * self.tau), pid=pid)), pid)
            self.assertEqual(self.called[1], pid)
        # the numbers of the user are not the ones of the library
        self.load([self.zz, self.zh], use_eventid=True, numbers={1: 7, 2: 0})
        for pid, number in ((1, 7), (2, 0)):
            self.assertEqual(self.calculate(self.event(
                self.beams, *(2 * self.tau), pid=number)), pid)
            self.assertEqual(self.called[1], pid)

    def test_no_number_in_the_events(self):
        """mg7 events have the process number 0: 'change use_eventid True' gave
        the first matrix element to all of them, and it was recommended"""
        slots = [(pid, [-11, 11, -13, 13], [], []) for pid in (1, 2)]
        for number in (0, 1):
            event = self.event(self.beams, -13, 13, pid=number)
            self.load(slots)
            with self.assertRaises(rwgt_interface.AmbiguousMatrixElements) \
                                                                   as error:
                self.calculate(event)
            self.assertEqual('use_eventid' in str(error.exception), number > 0)
            self.assertNotIn('keep_ordering', str(error.exception))
        self.load(slots, use_eventid=True)
        self.assertRaisesRegex(Exception, "use_eventid.*(0).*@1, @2",
            self.calculate, self.event(self.beams, -13, 13, pid=0))

    def test_number_zero(self):
        """the 0 of the mg7 events is not the @0 of a definition"""
        self.load([self.zz, self.zh], use_eventid=True, numbers={1: 1, 2: 0})
        z = [23, self.tau]
        self.assertEqual(self.calculate(self.event(
            self.beams, z, [25, self.tau], pid=0)), 2)
        self.obj.banner = {'mg7runcard': ''}
        self.assertRaisesRegex(Exception, 'use_eventid.*mg7',
            self.calculate, self.event(self.beams, z, z, pid=0))

    def test_no_decay(self):
        """p p > t t~ QED=0 and p p > t t~ QCD=0: refused, the matrix element
        of the first one was used"""
        slots = [(pid, [21, 21, 6, -6], [], []) for pid in (1, 2)]
        self.load(slots)
        event = self.event((21, 21), 6, -6)
        self.assertRaises(rwgt_interface.AmbiguousMatrixElements,
                          self.calculate, event)
        self.load(slots, values=[2., 2.])
        self.assertEqual(self.calculate(event), 2.)

    def test_with_and_without_decay(self):
        """p p > e+ e- j $ z and p p > z j, z > e+ e-"""
        codes = [21, 2, -11, 11, 2]
        self.load([(1, codes, [], []), (2, codes, [], [(23, 3, 4)])])
        self.assertEqual(self.calculate(self.event((21, 2), -11, 11, 2)), 1)
        self.assertEqual(self.calculate(
            self.event((21, 2), [23, [-11, 11]], 2)), 2)

    def test_helicity(self):
        """e+ e- > z{0} h and e+ e- > z{T} h: only one of them has the
        helicities of the event"""
        self.load([(pid, [-11, 11, 23, 25], [], []) for pid in (1, 2)],
                  helicity_reweighting=True)
        [slots] = self.obj.shared_tags.values()
        for hel, (_, hel_dict) in zip((0, 1), slots):
            hel_dict.clear()
            hel_dict[(1, 1, hel, 1)] = 5
        for hel in (0, 1):
            event = self.event(self.beams, 23, 25)
            event[2].helicity = hel
            self.assertEqual(self.calculate(event), hel + 1)
        event[2].helicity = 9
        self.assertRaises(rwgt_interface.AmbiguousMatrixElements,
                          self.calculate, event)

    def test_polarisations_of_one_definition(self):
        """u d~ > v{0} v{T} with v = w+ z is w+{0} z{T} and z{0} w+{T}, with
        one process number: without the helicities the first one was used for
        all the events"""
        slots = [(1, [2, -1, 24, 23], [], []), (1, [2, -1, 23, 24], [], [])]
        event = self.event((2, -1), 24, 23)
        event[2].helicity, event[3].helicity = 0, 1
        for helicity in (True, False):
            self.load(slots, helicity_reweighting=helicity, leg_states=[
                [[1, -1], [1, -1], [0], [1, -1]]] * 2)
            if helicity:
                self.assertEqual(self.calculate(event), 1)
                event[2].helicity, event[3].helicity = 1, 0
                self.assertEqual(self.calculate(event), 2)
            else:
                self.assertRaisesRegex(rwgt_interface.AmbiguousMatrixElements,
                                       'helicity', self.calculate, event)
        # the same process with the legs in another order: given once
        self.load(slots, leg_states=[[[1, -1], [1, -1], [0], [1, -1]],
                                     [[1, -1], [1, -1], [1, -1], [0]]])
        self.assertEqual(self.calculate(event), 1)

    def test_line_of_another_particle(self):
        """e+ e- > z z z has no h line. The z of h > z ta+ ta- can be written
        also: both have three of the lines"""
        codes = self.codes + self.tau
        self.load([
            (1, codes, [], [(23, 3, 4), (23, 5, 6), (23, 7, 8)]),
            (2, codes, [], [(23, 3, 4), (25, 5, 6, 7, 8), (23, 5, 6)])])
        z = [23, self.tau]
        self.assertEqual(self.calculate(self.event(self.beams, z, z, z)), 1)
        self.assertEqual(self.calculate(
            self.event(self.beams, z, [25, [z, z]])), 2)

    def test_two_decays_in_one_slot(self):
        """h > v v, v > ta+ ta- with v = z a: the library can not be asked for
        one of these decays, the last one was used for all the events"""
        self.load([self.zz], others={1: [self.codes]})
        path = os.path.join(self.path, 'rw_me', 'SubProcesses')
        with open(os.path.join(path, 'decay_legs.dat'), 'a') as fsock:
            fsock.write('1 M11_ 23 3 4\n1 M11_ 22 5 6\n')
        self.obj.f2pylib, self.obj.served_flavors = {}, {}
        self.obj.load_module()
        self.assertRaisesRegex(Exception, 'add process', self.calculate,
            self.event(self.beams, [23, self.tau], [23, self.tau]))

    def test_one_matrix_element(self):
        """the process number is only asked for when it is needed"""
        self.load([self.zz])
        self.calculate(self.event(self.beams, *(2 * self.tau)))
        self.assertEqual(self.called[1], -1)


class TestSameGroupedCodes(SeveralSlotsCase):
    """With flavor grouping p p > w+ j and p p > w- j, w > j j are both
    81 81 > 81 -81 81 81."""

    merged = {81: [1, 2, 3, 4]}
    w_plus = [[2, 4, 2, -1, 1, 4]]
    w_minus = [[1, 4, 1, -2, 2, 4]]

    def check(self, slots, legs, finals):
        self.load(slots, self.merged)
        for value, (initial, final) in enumerate(finals, 1):
            for particles in (final, final[::-1]):
                self.assertEqual(self.calculate(
                    self.event(initial, *particles)), value)
                self.assertEqual(self.called[0], legs[value - 1])

    def test_each_has_its_decays(self):
        self.load([(1, [81, 81, 81, -81, 81, 81], self.w_plus, [(24, 3, 4)]),
                   (2, [81, 81, 81, -81, 81, 81], self.w_minus,
                    [(-24, 3, 4)])], self.merged)
        [slots] = self.obj.shared_tags.values()
        self.assertEqual([order.decays for order, _ in slots],
                         [{'m0_': [(24, (2, 3))]}, {'m1_': [(-24, (2, 3))]}])
        self.assertEqual([order.procid for order, _ in slots], [1, 2])

        # the flavors of each of them, with the beams in both orders
        self.obj.revert_merged = dict((q, 81) for q in (1, 2, 3, 4))
        for (order, _), prefix, row in zip(slots, ('m0_', 'm1_'),
                                           (self.w_plus, self.w_minus)):
            self.obj.set_order_flavors(order, self.obj.f2pylib['rw_me', 2],
                                       self.obj.revert_merged)
            [row] = row
            self.assertEqual(order.flavors, {
                prefix: {tuple(row), (row[1], row[0]) + tuple(row[2:])}})

    def test_same_order(self):
        """the flavors tell"""
        self.check([(1, [81, 81, 81, -81, 81, 81], self.w_plus, [(24, 3, 4)]),
                    (2, [81, 81, 81, -81, 81, 81], self.w_minus,
                     [(-24, 3, 4)])],
                   self.w_plus + self.w_minus,
                   [((2, 4), ([24, [2, -1]], 1, 4)),
                    ((1, 4), ([-24, [1, -2]], 2, 4))])

    def test_other_order(self):
        """p p > j w+ and p p > w- j: this was refused"""
        w_plus = [[21, 2, 1, 4, -3]]
        w_minus = [[21, 1, 3, -4, 2]]
        self.check([(1, [21, 81, 81, 81, -81], w_plus, [(24, 4, 5)]),
                    (2, [21, 81, 81, -81, 81], w_minus, [(-24, 3, 4)])],
                   w_plus + w_minus,
                   [((21, 2), (1, [24, [4, -3]])),
                    ((21, 1), ([-24, [3, -4]], 2))])

    def test_unlisted_matrix_element(self):
        """u u~ > z j j / b and d d~ > z j j / b: each has several matrix
        elements with the same codes, of which get_prefix gives only one. They
        were given to both definitions: 'Invalid matrix element'"""
        codes = [81, -81, 23, 81, -81]
        uu, dd = [[2, -2, 23, 2, -2]], [[1, -1, 23, 1, -1]]
        ud, du = [[2, -2, 23, 1, -1]], [[1, -1, 23, 2, -2]]
        self.load([(1, codes, uu, []), (2, codes, dd, [])], self.merged,
                  others={1: ud, 2: du})
        for value, rows in ((1, uu + ud), (2, dd + du)):
            for row in rows:
                self.assertEqual(self.calculate(
                    self.event(row[:2], *row[2:])), value)
                self.assertEqual(self.called[1], value)

    def test_same_flavors(self):
        """w+ w- and z z have u u~ d d~ in common: the resonances tell, and
        without them it is refused"""
        self.load([
            (1, [21, 21, 81, -81, 81, -81], [[21, 21, 2, -1, 1, -2]],
             [(24, 3, 4), (-24, 5, 6)]),
            (2, [21, 21, 81, -81, 81, -81], [[21, 21, 2, -2, 1, -1]],
             [(23, 3, 4), (23, 5, 6)])], self.merged)
        for value, finals in ((1, ([-24, [1, -2]], [24, [2, -1]])),
                              (2, ([23, [2, -2]], [23, [1, -1]]))):
            self.assertEqual(self.calculate(self.event((21, 21), *finals)),
                             value)
        self.assertRaises(rwgt_interface.AmbiguousMatrixElements,
                          self.calculate,
                          self.event((21, 21), 1, -1, 2, -2))
        # in the order of the matrix elements
        self.obj.keep_ordering = True
        self.assertEqual(self.calculate(self.event((21, 21), 2, -1, 1, -2)), 1)
        self.assertEqual(self.calculate(self.event((21, 21), 2, -2, 1, -1)), 2)

    def test_same_resonance(self):
        """z > u u~ in one definition and z > d d~ in the other: both can
        give u u~ d d~, with the same resonance"""
        codes = [21, 21, 81, -81, 81, -81]
        self.load([(1, codes, [[21, 21, 2, -2, 1, -1]], [(23, 3, 4)]),
                   (2, codes, [[21, 21, 1, -1, 2, -2]], [(23, 3, 4)])],
                  self.merged)
        self.assertEqual(self.calculate(
            self.event((21, 21), 1, -1, [23, [2, -2]])), 1)
        self.assertEqual(self.calculate(
            self.event((21, 21), [23, [1, -1]], 2, -2)), 2)


class TestCrossingRecordsCoverTheFoldedSubprocesses(unittest.TestCase):
    """crossed_flavors.dat must list every crossing-table row through which a
    recorded crossed subprocess is reached: together with the base rows, the
    rows of a folded generation must reach every physical subprocess the
    unfolded generation has. Two things lost subprocesses under the former
    I*(NEXTERNAL+1)+J codes:
     - a crossing may deliver its final legs in another order than the record:
       for g g > w+ q q~ the recorded g q > w+ g q only existed as
       g u > w+ d g, so the record came out incomplete;
     - with flavor grouping one merged record may need several rows: off
       Q Q > Q Q, q q~ > q q~ is u c~ > u c~ through one permutation but
       u u~ > c~ c only through another."""

    @staticmethod
    def generation(process, use_crossing):
        """({physical subprocess}, {matrix element: recorded_crossing_codes},
        {matrix element: crossing table}) of `process`."""
        import madgraph.interface.master_interface as master_interface
        import madgraph.iolibs.export_v4 as export_v4
        import madgraph.iolibs.crossing_table as crossing_table
        import madgraph.core.helas_objects as helas_objects
        cmd = master_interface.MasterCmd()
        cmd.exec_cmd('set apply_flavor_grouping True --no_save')
        cmd.exec_cmd('import model sm')
        cmd.exec_cmd('generate %s --use_crossing=%s' % (process, use_crossing))
        exporter = export_v4.ProcessExporterFortranSA()
        physical, records, tables = set(), {}, {}

        def add(pdgs, mirror):
            physical.add(crossing_table.physical_key(pdgs, 2))
            if mirror:
                # the beam-swapped subprocess a mirror process evaluates too
                physical.add(crossing_table.physical_key(
                    (pdgs[1], pdgs[0]) + tuple(pdgs[2:]), 2))

        for me in helas_objects.HelasMultiProcess(
                cmd._curr_amps).get_matrix_elements():
            mirror = bool(me.get('has_mirror_process'))
            for _flav, pdgs in exporter.crossing_base_entries(me, 'rows'):
                add(pdgs, mirror)
            name = me.get('processes')[0].shell_string(print_id=False)
            records[name] = exporter.recorded_crossing_codes(me)
            tables[name] = exporter.output_crossing_table(me)
            for assignment in tables[name].assignments():
                add(assignment.pdgs, mirror)
        return physical, records, tables

    def assert_covers(self, process):
        folded, records, tables = self.generation(process, True)
        unfolded, _, _ = self.generation(process, False)
        # nothing the unfolded generation evaluates is lost by the folding
        self.assertEqual(unfolded - folded, set())
        # ... and the folding adds no process: at most the other beam ordering
        # of an identical-label initial state, which a flavor table keeps once
        # (the matrix element is symmetric under that swap)
        def swapped(key):
            return ((key[0][1], key[0][0]), key[1])
        self.assertEqual(set(key for key in folded - unfolded
                             if swapped(key) not in unfolded), set())
        for name, (rows, complete, perms) in records.items():
            self.assertTrue(complete, name)
            # the table holds the rows some record needs, nothing else
            self.assertEqual(rows, list(range(1, len(tables[name]))), name)
            # ... and crossed_flavors.dat names each row by the table's own D
            for K in rows:
                self.assertEqual(perms[K], tables[name][K].D, name)
        return records, tables

    def test_v_j_j(self):
        records, _ = self.assert_covers('p p > w+ j j')
        self.assertEqual(len(records['gg_wpQQx'][0]), 6)
        self.assertEqual(len(records['QQ_wpQQ'][0]), 10)

    def test_j_j(self):
        records, tables = self.assert_covers('p p > j j')
        self.assertEqual(len(records['gg_QQx'][0]), 6)
        self.assertEqual(records['gg_gg'], ([], True, {}))
        # the merged q q~ > q q~ record needs several rows of Q Q > Q Q
        by_record = [set(a.K for a in record.assignments)
                     for record in tables['QQ_QQ'].records]
        self.assertGreater(max(len(ks) for ks in by_record), 1)
        # ... one of them a genuine 3-cycle (no (I,J) code could name it)
        self.assertTrue(any(
            any(perm.D[perm.D[k]] != k for k in range(4))
            for perm in tables['QQ_QQ']))


class FakeCrossingModule(object):
    """The two per-matrix-element f2py entry points build_cross_resolve walks,
    for the base g u > e+ e- u (prefix m0_, one flavor) and row 1 of its
    crossing table, the 3-cycle D = (1, 4, 2, 3, 0): u u~ > e+ e- g, i.e.
    q q~ > e+ e- g folded onto g q > e+ e- q. Not an involution, so reading
    the row in the wrong view (D for B) keys another helicity row."""

    def py_m0_get_flavor_layout(self):
        return (1, 5, 2)         # NFLAV, NEXTERNAL, NCROSS

    def py_m0_get_pdg_for_flavor(self, flav_idx):
        return {1: [21, 2, -11, 11, 2],
                2: [2, -2, -11, 11, 21]}.get(flav_idx, [0] * 5)


class TestFoldedCrossingHelicity(unittest.TestCase):
    """A folded crossed event is evaluated through SMATRIXHEL at an extended
    flavor index, which takes the CROSSED process's own helicity code (the code
    its expanded output takes, the madevent output writes and the C++ backends
    report): CROSS_HELCODE translates it into the base row the crossing
    evaluates. The dictionary therefore maps the event's helicities, in the
    crossed leg order, to that code. It used to map them to the base row
    instead; read positionally in the crossed leg order (right while the table
    was permuted, sigma), that picked another configuration: for
    p p > e+ e- j, with q q~ > e+ e- g folded onto g q > e+ e- q, the third
    event of a madevent sample came out exactly 0 ("Invalid matrix element")."""

    def setUp(self):
        self.obj = rwgt_interface.ReweightInterface.__new__(
            rwgt_interface.ReweightInterface)
        # __del__ calls do_quit; keep it a no-op on this bare instance
        self.obj.exitted = True
        self.obj.is_decay = False
        self.obj.keep_ordering = False
        self.path = tempfile.mkdtemp(prefix='rwgt_crossing')
        with open(os.path.join(self.path, 'crossed_flavors.dat'), 'w') as f:
            f.write('M0_ 1 1\n')
            f.write('perm M0_ 1 2 5 3 4 1\n')

    def tearDown(self):
        shutil.rmtree(self.path)

    def resolve(self, base, pdgs=(21, 2, -11, 11, 2)):
        cross_data = {}
        self.obj.build_cross_resolve(
            FakeCrossingModule(), ['m0_'], [list(pdgs)],
            {'m0_': base}, self.path, False, cross_data, None)
        return cross_data

    def test_crossed_helicity_code_is_the_crossed_process_own(self):
        base = dict((row, i + 1) for i, row in
                    enumerate(itertools.product([-1, 1], repeat=5)))
        cross_data = self.resolve(base)

        # the crossed subprocess is reached, in its own leg order
        tag = ((-2, 2), (-11, 11, 21))
        self.assertEqual(list(cross_data), [tag])
        [(order, pdir, hel, procindex, flav_idx, phys)] = cross_data[tag]
        self.assertEqual(order, ([2, -2], [-11, 11, 21]))
        self.assertEqual((procindex, flav_idx), (1, 2))

        # u(h1) u~(h2) e+(h3) e-(h4) g(h5): every leg has the states (-1, 1),
        # so the crossed process's own code of h is its position in the
        # product table -- not the base row (h5, h1, h3, h4, h2) the crossing
        # evaluates, which CROSS_HELCODE works out in the fortran
        own = dict((h, i + 1) for i, h in
                   enumerate(itertools.product([-1, 1], repeat=5)))
        self.assertEqual(len(hel), 32)
        for h in itertools.product([-1, 1], repeat=5):
            self.assertEqual(hel[h], own[h])

    def test_flavors_of_a_row(self):
        """a 'flav' line of crossed_flavors.dat lists the only flavors to use
        with a crossing row: the others give processes nobody asked for"""
        base = dict((row, i + 1) for i, row in
                    enumerate(itertools.product([-1, 1], repeat=5)))
        path = os.path.join(self.path, 'crossed_flavors.dat')
        with open(path) as fsock:
            text = fsock.read()
        for line, nb_found in (('flav M0_ 1 1\n', 1), ('flav M0_ 1\n', 0),
                               ('flav M0_ 1 2\n', 0)):
            with open(path, 'w') as fsock:
                fsock.write(text + line)
            self.assertEqual(len(self.resolve(base)), nb_found)
            self.assertEqual(self.obj.read_crossing_records(self.path),
                             {'m0_': ([1], True)})

    def test_digits_follow_the_carried_leg_states(self):
        """A leg's digit runs over the states of the base leg it carries: with
        a three-state base leg (here leg 3, the e+ slot made massive-vector
        like) the crossed leg carrying it gets radix 3."""
        states = [(-1, 1), (-1, 1), (-1, 0, 1), (-1, 1), (-1, 1)]
        base = dict((row, i + 1) for i, row in
                    enumerate(itertools.product(*states)))
        [(_, _, hel, _, _, _)] = list(self.resolve(base).values())[0]
        # D = (1, 4, 2, 3, 0): crossed leg k carries base leg D[k]
        D = (1, 4, 2, 3, 0)
        own = dict((h, i + 1) for i, h in enumerate(
            itertools.product(*[states[D[k]] for k in range(5)])))
        self.assertEqual(len(hel), len(own))
        for row in base:
            h = tuple(row[D[k]] for k in range(5))
            self.assertEqual(hel[h], own[h])


class TestF2pyLibraryName(unittest.TestCase):
    """A library already loaded in the process cannot be replaced: the
    dynamic loader resolves a new library of the same name (from any
    directory) to the loaded one, so a rebuild gets a new name."""

    def setUp(self):
        self.saved = set(rwgt_interface.loaded_f2py_names)
        rwgt_interface.loaded_f2py_names.clear()

    def tearDown(self):
        rwgt_interface.loaded_f2py_names.clear()
        rwgt_interface.loaded_f2py_names.update(self.saved)

    def test_suffix_only_for_a_name_already_loaded(self):
        suffix = rwgt_interface.ReweightInterface.get_f2py_suffix
        sdir = os.path.join('a', 'rwgt', 'rw_me', 'SubProcesses')
        other = os.path.join('b', 'rwgt', 'rw_me', 'SubProcesses') + os.sep
        self.assertEqual(suffix(sdir), '')
        rwgt_interface.loaded_f2py_names.add('rw_me')
        # same name from another directory: the loader would reuse it
        self.assertEqual(suffix(other), '_r2')
        rwgt_interface.loaded_f2py_names.add('rw_me_r2')
        self.assertEqual(suffix(sdir), '_r3')
        # the virtual output has its own name
        virt = os.path.join('a', 'rwgt', 'rw_mevirt', 'SubProcesses')
        self.assertEqual(suffix(virt), '')


if __name__ == '__main__':
    unittest.main()

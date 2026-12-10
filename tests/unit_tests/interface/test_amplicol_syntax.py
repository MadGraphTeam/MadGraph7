################################################################################
#
# Copyright (c) 2026 The MadGraph5_aMC@NLO Development team and Contributors
#
# This file is a part of the MadGraph5_aMC@NLO project, an application which
# automatically generates Feynman diagrams and matrix elements for arbitrary
# high-energy processes in the Standard Model and beyond.
#
# It is subject to the MadGraph5_aMC@NLO license which should accompany this
# distribution.
#
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""Syntax of the processes computed by AmpliCol

    generate p p > j j j [amplicol]

The process is kept as a definition for the mg7 output, which generates its
matrix elements with pyamplicol; no MG diagrams are generated for it.
"""

import os
import sys

root_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0]
sys.path.append(os.path.join(root_path, os.path.pardir, os.path.pardir))

import tests.unit_tests as unittest

import madgraph.interface.madgraph_interface as mg_interface
import madgraph.interface.master_interface as MGCmd

from madgraph import InvalidCmd

split = mg_interface.split_backend_line


class BackendLineSplitTest(unittest.TestCase):
    """split_backend_line, without any model."""

    def test_split(self):
        self.assertEqual(split('p p > j j j [amplicol]'), ('p p > j j j', 'amplicol'))
        self.assertEqual(split('p p > j j j [ AmpliCol ] @2'),
                         ('p p > j j j @2', 'amplicol'))
        self.assertEqual(split('p p > j j j'), ('p p > j j j', ''))
        self.assertEqual(split('p p > t t~ [QCD]'), ('p p > t t~ [QCD]', ''))

    def test_other_brackets_are_refused(self):
        self.assertRaises(InvalidCmd, split, 'p p > j j [amplicol] [QCD]')
        self.assertRaises(InvalidCmd, split, 'p p > j j [QCD] [amplicol]')
        # the pre-check must not route it to aMC@NLO with 'amplicol' as order
        process_type = MGCmd.MasterCmd.extract_process_type
        self.assertRaises(InvalidCmd, process_type, 'p p > t t~ [QCD] [amplicol]')

    def test_process_type(self):
        process_type = MGCmd.MasterCmd.extract_process_type
        self.assertEqual(process_type('p p > j j j [amplicol]'), ('tree', None, []))
        self.assertEqual(process_type('p p > t t~ [QCD]'), ('NLO', 'all', ['QCD']))


class AmplicolProcessTest(unittest.TestCase):
    """generate/add process with [amplicol], with the sm model."""

    def setUp(self):
        self.cmd = MGCmd.MasterCmd()
        self.cmd.exec_cmd('import model sm', printcmd=False, precmd=True)

    def test_no_diagrams_are_generated(self):
        self.cmd.exec_cmd('generate g g > g g g [amplicol]', printcmd=False,
                          precmd=True)
        self.cmd.exec_cmd('add process p p > e+ e-', printcmd=False, precmd=True)
        self.assertEqual(len(self.cmd._curr_amplicol_defs), 1)
        self.assertEqual(
            self.cmd._curr_amplicol_defs[0].nice_string(prefix=False).split('@')[0].strip(),
            'g g > g g g')
        # the madmatrix process keeps its own process number
        self.assertTrue(self.cmd._curr_amps)
        self.assertEqual(
            {amp.get('process').get('id') for amp in self.cmd._curr_amps}, {2})
        self.cmd.exec_cmd('generate p p > e+ e-', printcmd=False, precmd=True)
        self.assertEqual(len(self.cmd._curr_amplicol_defs), 0)

    def test_display_processes(self):
        """display processes lists the [amplicol] processes, also when they
        are the only ones; they have no diagrams to display"""
        import contextlib, io
        self.cmd.exec_cmd('generate g g > g g [amplicol]', printcmd=False,
                          precmd=True)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.cmd.do_display('processes')
        self.assertIn('g g > g g @1 [amplicol]', out.getvalue())
        self.assertRaisesRegex(InvalidCmd, 'amplicol', self.cmd.do_display,
                               'diagrams_text')

    def test_unsupported_options_are_refused(self):
        for line in ['p p > j j QED=0 [amplicol]',
                     'p p > z > e+ e- [amplicol]',
                     'p p > j j / b [amplicol]',
                     'z > e+ e- [amplicol]']:
            self.assertRaises(InvalidCmd, self.cmd.do_generate, line)


class AmplicolExportTest(unittest.TestCase):
    """The process definitions as pyamplicol sees them, without pyamplicol."""

    def setUp(self):
        self.cmd = MGCmd.MasterCmd()
        self.cmd.exec_cmd('import model sm', printcmd=False, precmd=True)
        self.cmd.exec_cmd('define q = u d', printcmd=False, precmd=True)
        self.cmd.exec_cmd('define qx = u~ d~', printcmd=False, precmd=True)

    def export(self, line):
        import madgraph.iolibs.export_amplicol as export_amplicol
        self.cmd.exec_cmd('generate %s [amplicol]' % line, printcmd=False,
                          precmd=True)
        procdef = self.cmd._curr_amplicol_defs[0]
        model = self.cmd._curr_model
        return (export_amplicol.process_name(procdef, model,
                                             self.cmd._multiparticles),
                export_amplicol.process_expression(procdef, model),
                export_amplicol.representative_processes([procdef], model))

    def test_flavour_groups_are_expanded(self):
        """MG replaces the light quarks by a flavour group, which pyamplicol
        does not know: the original flavours are passed on."""
        name, expression, processes = self.export('u u~ > e+ e- g')
        self.assertEqual(name, 'uux_epemg')
        self.assertEqual(expression, ('u u~ > e+ e- g', {}))
        self.assertEqual(len(processes), 1)
        name, expression, processes = self.export('q qx > e+ e- g')
        self.assertEqual(name, 'qqx_epemg')
        self.assertEqual(expression, ('mp0 mp1 > e+ e- g',
                                      {'mp0': ['u', 'd'], 'mp1': ['u~', 'd~']}))
        self.assertEqual(len(processes), 4)

    def test_restricted_quark_flavours_keep_the_gluon(self):
        self.cmd.exec_cmd('define p = g u d u~ d~', printcmd=False, precmd=True)
        self.cmd.exec_cmd('define j = g u d u~ d~', printcmd=False, precmd=True)
        _, (expression, multiparticles), _ = self.export('p p > e+ ve j j')
        self.assertEqual(expression, 'mp0 mp0 > e+ ve mp0 mp0')
        self.assertEqual(sorted(multiparticles['mp0']),
                         sorted(['g', 'u', 'd', 'u~', 'd~']))

    def test_multiparticles(self):
        name, (expression, multiparticles), processes = self.export('p p > j j')
        self.assertEqual(name, 'pp_jj')
        self.assertEqual(expression, 'mp0 mp0 > mp0 mp0')
        self.assertEqual(sorted(multiparticles['mp0']),
                         sorted(['g', 'u', 'd', 's', 'c', 'u~', 'd~', 's~', 'c~']))
        # every initial state, and every other particle of each final-state leg
        self.assertEqual(len(processes), 81 + 2 * 8)

    def test_coupling_orders(self):
        """The orders MG selects by default, as the largest non-QCD orders."""
        import madgraph.iolibs.export_amplicol as export_amplicol
        for line, orders in [('p p > j j j', {'QED': 0}),
                             ('p p > e+ e- j', {'QED': 2}),
                             ('p p > w+ j j', {'QED': 1})]:
            self.cmd.exec_cmd('generate %s [amplicol]' % line, printcmd=False,
                              precmd=True)
            self.assertEqual(export_amplicol.coupling_orders(
                self.cmd._curr_amplicol_defs[0], self.cmd._curr_model), orders)

    def test_default_histograms_see_every_final_state_particle(self):
        """The representative processes cover every particle of a final-state
        leg: the default histograms of p p > e+ e- j j are of jets, which
        every subprocess has, not of gluons, which most of them lack."""
        import madgraph.iolibs.export_amplicol as export_amplicol
        import madgraph.various.banner as banner_mod
        self.cmd.exec_cmd('generate p p > e+ e- j j [amplicol]', printcmd=False,
                          precmd=True)
        processes = export_amplicol.representative_processes(
            self.cmd._curr_amplicol_defs, self.cmd._curr_model)
        run_card = banner_mod.RunCardMG7()
        run_card.create_default_for_process(
            {'ninitial': 2, 'nexternal': 6}, '', [processes])
        histograms = list(run_card.dynamic_sections['histograms'])
        self.assertIn('jet_2-pt', histograms)
        self.assertFalse([name for name in histograms if name.startswith('g_')])

    def test_extra_jets_turn_mlm_on(self):
        """[amplicol] p p > j j and p p > j j j are an MLM merged sample, as
        their madmatrix counterparts."""
        import madgraph.iolibs.export_amplicol as export_amplicol
        import madgraph.various.banner as banner_mod
        self.cmd.exec_cmd('generate p p > j j [amplicol]', printcmd=False,
                          precmd=True)
        self.cmd.exec_cmd('add process p p > j j j [amplicol]', printcmd=False,
                          precmd=True)
        processes = export_amplicol.representative_processes(
            self.cmd._curr_amplicol_defs, self.cmd._curr_model)
        run_card = banner_mod.RunCardMG7()
        run_card.create_default_for_process(
            {'ninitial': 2, 'nexternal': 5}, '', [[proc] for proc in processes])
        self.assertTrue(run_card.is_mlm_merged())

    def test_mirrored_beams(self):
        """pyamplicol keeps one process per unordered initial state; the other
        beam order is integrated as the mirror where the definition allows it."""
        import madgraph.iolibs.export_amplicol as export_amplicol
        mirrored = export_amplicol.mirrored
        partons = {21, 1, 2, -1, -2}
        exported = {((21, 2), (2, 21, 21)), ((2, 2), (2, 2, 21)),
                    ((2, -2), (-2, 2, 21)), ((-2, 2), (-2, 2, 21))}
        self.assertTrue(mirrored([21, 2, 21, 21, 2], 2, [partons, partons], exported))
        self.assertFalse(mirrored([2, 2, 2, 2, 21], 2, [partons, partons], exported))
        # both beam orders are exported
        self.assertFalse(mirrored([2, -2, 2, -2, 21], 2, [partons, partons], exported))
        # g u > u g g only
        self.assertFalse(mirrored([21, 2, 21, 21, 2], 2, [{21}, {2}], exported))

    def test_selector_rows_are_folded_into_weighted_options(self):
        """The rows of a UMAMI selector share its evaluation: they become the
        options of one flavour per mirror flag, written in proportion to their
        factors, which add up to the flavour factor."""
        import madgraph.iolibs.export_amplicol as export_amplicol
        metadata = {
            'pdg_ids': [[1, -1, 2, -2, 21], [1, -1, 3, -3, 21],
                        [1, -1, 4, -4, 21], [-1, 1, 3, -3, 21]],
            'provider': {'incoming_count': 2, 'masses': [0.] * 5,
                         'supports_alpha_s': True},
            'channels': [{
                'phasespace_order': [0, 2, 3, 4, 1],
                'phasespace_channels': [
                    {'phasespace_order': [0, 2, 3, 4, 1], 'resonances': []}],
                'processes': [
                    {'multichannels': [0], 'color_flows': 0, 'matrix_elements': [
                        {'pdg_ids': 0, 'factor': 1}, {'pdg_ids': 2, 'factor': 2},
                        {'pdg_ids': 1, 'factor': 1}]},
                    {'multichannels': [0], 'color_flows': 1, 'matrix_elements': [
                        {'pdg_ids': 3, 'factor': 1}]},
                ],
            }],
            'color_flows': [], 'helicities': [], 'runtime_processes': [],
        }
        partons = {21, 1, 2, 3, 4, -1, -2, -3, -4}
        entries = export_amplicol.subprocess_entries(
            metadata, self.cmd._curr_model, 'SubProcesses/A1', 'me.so', 'ratio.so',
            3, [partons, partons])
        self.assertEqual(len(entries), 1)
        flavors = entries[0]['flavors']
        # d d~ > s s~ g has its mirror exported, the other rows are mirrored
        common = {'channels': [0], 'resonance_pdgs': [[]]}
        self.assertEqual(flavors, [
            {'index': 0, 'options': [[1, -1, 2, -2, 21], [1, -1, 4, -4, 21]],
             'weights': [1, 2], 'factor': 3, 'mirror': True, 'color_index': 0,
             **common},
            {'index': 0, 'options': [[1, -1, 3, -3, 21]], 'weights': [1],
             'factor': 1, 'mirror': False, 'color_index': 0, **common},
            {'index': 1, 'options': [[-1, 1, 3, -3, 21]], 'weights': [1],
             'factor': 1, 'mirror': False, 'color_index': 1, **common},
        ])

    def test_resonance_charges_split_the_selector_rows(self):
        """A selector integrated over phase-space channels with resonances
        writes them with the charge of the decay products of each row: the
        charge-conjugated rows of a W selector become flavours of their own."""
        import madgraph.iolibs.export_amplicol as export_amplicol
        metadata = {
            'pdg_ids': [[2, -1, -11, 12, 21], [4, -3, -11, 12, 21],
                        [1, -2, 11, -12, 21]],
            'provider': {'incoming_count': 2, 'masses': [0.] * 5,
                         'supports_alpha_s': True},
            'channels': [{
                'phasespace_order': [0, 4, 1, 2, 3],
                'phasespace_channels': [
                    {'phasespace_order': [0, 4, 1, 2, 3], 'resonances': []},
                    {'phasespace_order': [0, 4, 1, 2, 3],
                     'resonances': [{'pdg': 24, 'legs': [2, 3]}]}],
                'colored_resonances': [{'pdg': 6, 'legs': [2, 3, 4], 'color': 3}],
                'processes': [
                    {'multichannels': [0, 1], 'color_flows': 0,
                     'matrix_elements': [{'pdg_ids': index, 'factor': 1}
                                         for index in range(3)]},
                ],
            }],
            'color_flows': [], 'helicities': [], 'runtime_processes': [],
        }
        partons = {21, 1, 2, 3, 4, -1, -2, -3, -4}
        entries = export_amplicol.subprocess_entries(
            metadata, self.cmd._curr_model, 'SubProcesses/A1', 'me.so', 'ratio.so',
            3, [partons, partons])
        flavors = entries[0]['flavors']
        self.assertEqual([f['options'] for f in flavors], [
            [[2, -1, -11, 12, 21], [4, -3, -11, 12, 21]], [[1, -2, 11, -12, 21]]])
        self.assertEqual([f['resonance_pdgs'] for f in flavors],
                         [[[], [24]], [[], [-24]]])
        self.assertEqual(entries[0]['phasespace_channels'][1],
                         {'order': [0, 4, 1, 2, 3],
                          'resonances': [{'pdg': 24, 'legs': [2, 3]}]})
        # the launch rejects a coloured resonance that goes on shell
        self.assertEqual(entries[0]['colored_resonances'],
                         [{'pdg': 6, 'legs': [2, 3, 4], 'color': 3}])


    def test_switch_targets_get_their_resonance_charges(self):
        """The targets of the flavour switch are written with the charges of
        their decay legs, and without a resonance they cannot decay to."""
        import madgraph.iolibs.export_amplicol as export_amplicol
        metadata = {
            'pdg_ids': [[2, -1, -11, 12, 21]],
            'provider': {'incoming_count': 2, 'masses': [0.] * 5,
                         'supports_alpha_s': True},
            'channels': [{
                'phasespace_order': [0, 4, 1, 2, 3],
                'phasespace_channels': [
                    {'phasespace_order': [0, 4, 1, 2, 3],
                     'resonances': [{'pdg': 24, 'legs': [2, 3]}]}],
                'processes': [{'multichannels': [0], 'color_flows': 0,
                               'matrix_elements': [{'pdg_ids': 0, 'factor': 1}]}],
            }],
            'color_flows': [], 'helicities': [], 'runtime_processes': [],
        }
        partons = {21, 1, 2, 3, 4, -1, -2, -3, -4}
        switch = ('SubProcesses/A1/reweight/flavor_switch_p0.json', {'targets': [
            [2, -1, -11, 12, 21], [1, -2, 11, -12, 21], [2, -2, 11, -11, 21]]})
        entry = export_amplicol.subprocess_entries(
            metadata, self.cmd._curr_model, 'SubProcesses/A1', 'me.so', 'ratio.so',
            3, [partons, partons], switch)[0]
        self.assertEqual(entry['flavor_switch'], switch[0])
        self.assertEqual(entry['switch_resonance_pdgs'], [[[24]], [[-24]], [[0]]])
        # the sidecar as the export reads it: its targets loaded only when needed
        import json
        import tempfile
        with tempfile.TemporaryDirectory() as directory:
            path = os.path.join(directory, 'flavor_switch_p0.json')
            for targets in (switch[1]['targets'], []):
                with open(path, 'w') as stream:
                    json.dump({'switch_lines': 3, 'targets': targets,
                               'color_flow_offset': 0, 'color_flows': []}, stream)
                lazy = export_amplicol.SwitchTargets(path)
                self.assertEqual(bool(lazy), bool(targets))
                lazy_entry = export_amplicol.subprocess_entries(
                    metadata, self.cmd._curr_model, 'SubProcesses/A1', 'me.so',
                    'ratio.so', 3, [partons, partons],
                    (switch[0], {'targets': lazy}))[0]
                if targets:
                    self.assertEqual(lazy_entry, entry)
                else:
                    self.assertNotIn('flavor_switch', lazy_entry)


class AmplicolLaunchResonancesTest(unittest.TestCase):
    """The s-channel resonances of an [amplicol] subprocess are fixed at output;
    the launch keeps those that go on shell with the param card values."""

    # q q~ > e- e+ mu- mu+ through Z Z, Z and H > Z Z
    order = [0, 2, 3, 4, 5, 1]
    z_e, z_mu = {'pdg': 23, 'legs': [2, 3]}, {'pdg': 23, 'legs': [4, 5]}
    h = {'pdg': 25, 'legs': [2, 3, 4, 5]}

    def setUp(self):
        try:
            from madgraph.mg7 import subprocess_amplicol
        except ImportError:
            self.skipTest('madspace is not installed')
        self.module = subprocess_amplicol
        self.meta = {
            'incoming': [2, -2], 'outgoing': [11, -11, 13, -13],
            'phasespace_channels': [
                {'order': self.order, 'resonances': []},
                {'order': self.order, 'resonances': [self.z_e, self.z_mu]},
                {'order': self.order, 'resonances': [self.h, self.z_e]},
                {'order': self.order, 'resonances': [self.h]},
            ],
            'colored_resonances': [{'pdg': 6, 'legs': [2, 3], 'color': 3}],
            'flavors': [
                {'channels': [0, 1, 2, 3],
                 'resonance_pdgs': [[], [23, 23], [25, 23], [25]]},
                {'channels': [3, 1], 'resonance_pdgs': [[25], [23, 23]]},
            ],
        }

    def active(self, masses, widths):
        return self.module.active_resonances(
            self.meta, lambda pid: masses.get(pid, 0.), lambda pid: widths.get(pid, 0.))

    def test_all_resonances_on_shell(self):
        meta = self.active({23: 91., 25: 125.}, {23: 2.5, 25: 4e-3})
        self.assertEqual(meta['phasespace_channels'], self.meta['phasespace_channels'])
        self.assertEqual(meta['flavors'], self.meta['flavors'])

    def test_stable_resonance_is_dropped_and_channels_kept_apart(self):
        # without a Higgs width, H > Z Z becomes Z and H the non-resonant
        # channel: each still the channel of a copy of the flavours, so kept
        meta = self.active({23: 91., 25: 125.}, {23: 2.5})
        self.assertEqual(meta['phasespace_channels'], [
            {'order': self.order, 'resonances': []},
            {'order': self.order, 'resonances': [self.z_e, self.z_mu]},
            {'order': self.order, 'resonances': [self.z_e]},
            {'order': self.order, 'resonances': []},
        ])
        self.assertEqual([(f['channels'], f['resonance_pdgs']) for f in meta['flavors']],
                         [([0, 1, 2, 3], [[], [23, 23], [23], []]),
                          ([3, 1], [[], [23, 23]])])
        diagrams, masks = self.module.lhe_diagrams(meta)
        self.assertEqual(diagrams, [(0, ()), (1, (23, 23)), (2, (23,)), (3, ())])
        self.assertEqual(masks, [[1., 1., 1., 1.], [0., 1., 0., 1.]])

    def test_resonance_below_its_decay_threshold_is_dropped(self):
        # mu+ mu- of 2 x 70 GeV: neither Z > mu+ mu- nor H > 4l are on shell
        meta = self.active({13: 70., 23: 91., 25: 125.}, {23: 2.5, 25: 4e-3})
        self.assertEqual(
            [c['resonances'] for c in meta['phasespace_channels']],
            [[], [self.z_e], [self.z_e], []])
        self.assertEqual([f['channels'] for f in meta['flavors']], [[0, 1, 2, 3], [3, 1]])

    def test_coloured_resonance_on_shell_is_an_error(self):
        masses, widths = {6: 173., 23: 91.}, {23: 2.5}
        self.active(masses, widths)
        widths[6] = 1.5
        with self.assertRaisesRegex(RuntimeError, 'coloured s-channel resonance 6'):
            self.active(masses, widths)


class AmplicolLeadingColourFlavoursTest(unittest.TestCase):
    """The flavours of the leading-colour pass: their sampling prior factors
    and the two_lines selection."""

    def setUp(self):
        try:
            from madgraph.mg7 import subprocess_amplicol
        except ImportError:
            self.skipTest('madspace is not installed')
        self.module = subprocess_amplicol
        flavor = lambda pdgs, factor, mirror, channels: {
            'index': 0, 'options': [pdgs], 'factor': factor, 'mirror': mirror,
            'channels': channels}
        self.meta = {'flavors': [
            flavor([21, 21, 21, 21], 2., False, [0]),
            flavor([2, -2, 21, 21], 1., True, [0, 1]),
            flavor([2, -2, 1, -1], 3., True, [0, 2]),
            flavor([2, -2, 2, -2], 1., True, [0]),
            flavor([2, 1, 2, 1], 1., True, [0, 1, 2]),
        ]}
        for index, flavor in enumerate(self.meta['flavors']):
            flavor['index'] = index

    def test_prior_factors_share_the_partner_channels(self):
        on = self.module.with_prior_factors(self.meta, True)
        off = self.module.with_prior_factors(self.meta, False)
        self.assertEqual([f['prior_factor'] for f in on['flavors']],
                         [2., 0.5, 1.5, 1., 1. / 3])
        self.assertEqual([f['prior_factor'] for f in off['flavors']],
                         [2., 1., 3., 1., 1.])

    def test_two_lines_drops_three_quark_lines(self):
        flavors = self.meta['flavors'] + [{
            'index': 5, 'options': [[2, -2, 1, -1, 3, -3]], 'factor': 1.,
            'mirror': True, 'channels': [0]}]
        kept = self.module.lc_flavors({'flavors': flavors}, 'two_lines')
        self.assertEqual([f['index'] for f in kept['flavors']], [0, 1, 2, 3, 4])
        self.assertIs(self.module.lc_flavors(self.meta, 'all'), self.meta)
        resampled = self.module.lc_flavors({'flavors': flavors}, 'two_lines_resample')
        self.assertEqual(resampled['flavors'], kept['flavors'])

    def test_event_flavors_follow_lc_flavors(self):
        from types import SimpleNamespace
        from madgraph.mg7.madgraph_process import MadgraphProcess
        flavors = self.meta['flavors'] + [{
            'index': 5, 'options': [[1, -1, 2, -2, 3, -3]], 'factor': 1.,
            'mirror': True, 'channels': [0]}]
        meta = {'backend': 'amplicol', 'flavors': flavors, 'qcd_power': 4}
        process = SimpleNamespace(
            run_card={'amplicol': {'lc_flavors': 'two_lines'}}, subprocess_data=[meta])
        self.assertEqual([f['index'] for f in self.module.event_flavors(meta, process)],
                         [0, 1, 2, 3, 4])
        self.assertIs(self.module.event_flavors({'flavors': flavors}, process), flavors)
        # systematics index the beam pdgs like the events
        args = MadgraphProcess.build_systematics_args(process)
        self.assertEqual([list(pdgs) for pdgs in args[0].beam_pdgs],
                         [[21, 21], [2, -2], [2, -2], [2, -2], [2, 1]])

    def test_flavor_switch_needs_the_output_and_full_colour(self):
        import json
        import os
        import tempfile
        from types import SimpleNamespace
        flavors = self.meta['flavors'] + [{
            'index': 5, 'options': [[2, -2, 1, -1, 3, -3]], 'factor': 1.,
            'mirror': True, 'channels': [0]}]
        meta = {'backend': 'amplicol', 'flavors': flavors}
        process = SimpleNamespace(run_card={'amplicol': {
            'lc_flavors': 'two_lines_resample', 'color_accuracy': 'full'}})
        with self.assertRaisesRegex(RuntimeError, 'regenerate the output'):
            self.module.flavor_switch(meta, process)
        # without dropped flavours there is nothing to switch to
        self.assertIsNone(self.module.flavor_switch(self.meta | {'backend': 'amplicol'},
                                                    process))
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'flavor_switch_p0.json')
            targets = [[2, -2, 1, -1, 3, -3], [2, -2, 1, -1, -3, 3]]
            with open(path, 'w') as stream:
                json.dump({'switch_lines': 3, 'targets': targets,
                           'color_flow_offset': 0, 'color_flows': []}, stream)
            meta['flavor_switch'] = path
            self.assertEqual(self.module.flavor_switch(meta, process)['targets'],
                             targets)
            # events index the targets after their own flavours
            self.assertEqual(
                [f['options'] for f in self.module.event_flavors(meta, process)[5:]],
                [[t] for t in targets])
            # without a full-colour pass every flavour is sampled at leading colour
            process.run_card['amplicol']['color_accuracy'] = 'lc'
            self.assertIsNone(self.module.flavor_switch(meta, process))
            self.assertEqual(self.module.lc_flavor_mode(process.run_card), 'all')
            self.assertEqual(self.module.event_flavors(meta, process), flavors)

    def test_switch_targets_are_built_once_for_all_subprocesses(self):
        import json
        import os
        import tempfile
        from types import SimpleNamespace
        flavors = self.meta['flavors'] + [{
            'index': 5, 'options': [[2, -2, 1, -1, 3, -3]], 'factor': 1.,
            'mirror': True, 'channels': [0]}]
        process = SimpleNamespace(run_card={'amplicol': {
            'lc_flavors': 'two_lines_resample', 'color_accuracy': 'full'}})
        targets = [[2, -2, 1, -1, 3, -3], [2, -2, 1, -1, -3, 3], [1, -1, 2, -2, 3, -3]]
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, 'flavor_switch_p0.json')
            with open(path, 'w') as stream:
                json.dump({'switch_lines': 3, 'targets': targets,
                           'color_flow_offset': 0, 'color_flows': []}, stream)
            # two channels of one provider: other flavours, the same switch file
            metas = [{'backend': 'amplicol', 'flavors': flavors, 'flavor_switch': path},
                     {'backend': 'amplicol', 'flavors': flavors[1:],
                      'flavor_switch': path}]
            first = [self.module.event_flavors(meta, process) for meta in metas]
            again = [self.module.event_flavors(meta, process) for meta in metas]
            # a new output into the same directory is read again
            with open(path, 'w') as stream:
                json.dump({'switch_lines': 3, 'targets': targets[:1],
                           'color_flow_offset': 0, 'color_flows': []}, stream)
            rewritten = self.module.event_flavors(metas[0], process)
            self.assertEqual([f['options'] for f in rewritten[5:]], [targets[:1]])
            self.assertEqual(self.module.flavor_switch(metas[0], process)['targets'],
                             targets[:1])
        # as the dicts built on every call before
        for meta, events in zip(metas, first):
            kept = self.module.lc_flavors(meta, 'two_lines_resample')['flavors']
            self.assertEqual(events, kept + [
                {'index': -1, 'options': [pdgs], 'weights': [1.0]} for pdgs in targets])
        self.assertEqual(first, again)
        # built once and shared by the subprocesses
        for one, two in zip(first[0][5:], first[1][4:]):
            self.assertIs(one, two)
        self.assertIs(first[0][-1], again[0][-1])

    def test_switched_events_keep_the_channel_of_their_diagram(self):
        meta = {'switch_resonance_pdgs': [[[24], [24]], [[-24], [0]]]}
        diagrams = [(0, (24,)), (1, (24,))]
        extended, switch_map = self.module.switch_diagrams(meta, diagrams)
        self.assertEqual(extended, diagrams + [(0, (-24,)), (1, (0,))])
        self.assertEqual(switch_map, [[0, 1], [2, 3]])
        self.assertEqual(self.module.switch_diagrams({}, diagrams), (diagrams, []))
        # an inactive resonance goes for the targets too
        resonances = self.module.active_resonances(
            {'incoming': [2, -1], 'outgoing': [-11, 12], 'colored_resonances': [],
             'phasespace_channels': [{'order': [0, 1, 2, 3], 'resonances': [
                 {'pdg': 24, 'legs': [2, 3]}]}],
             'flavors': [], 'switch_resonance_pdgs': [[[24]]]},
            lambda pid: 0.0, lambda pid: 0.0)
        self.assertEqual(resonances['switch_resonance_pdgs'], [[[]]])

    def test_mlm_clustering_classes_follow_lc_flavors(self):
        """One clustering class per flavour of the leading-colour pass, in the
        order the events index them, also when built before lc_flavors."""
        from types import SimpleNamespace
        from unittest import mock
        module = self.module
        flavors = [dict(f, color_index=0) for f in self.meta['flavors']]
        flavors.insert(1, {'index': 5, 'options': [[2, -2, 1, -1, 3, -3]],
                           'factor': 1., 'mirror': True, 'channels': [0],
                           'color_index': 0})
        meta = {'flavors': flavors, 'color_flows': [[[0, 0]] * 4],
                'incoming': [21, 21], 'outgoing': [21, 21], 'path': 'P1'}
        for mode, count in [('two_lines_resample', 5), ('all', 6)]:
            subprocess = SimpleNamespace(meta=meta, process=SimpleNamespace(
                run_card={'amplicol': {'lc_flavors': mode, 'color_accuracy': 'full'},
                          'beam': {'clustering_history': 'all_diagrams'},
                          'scale.dynamical_scale_choice': 'mlm'}),
                incoming_masses=[0., 0.], outgoing_masses=[0., 0.])
            with mock.patch.object(module.os.path, 'exists', return_value=True), \
                    mock.patch.object(module, 'vertex_table'), \
                    mock.patch.object(module, 'max_coupling_orders', return_value=()), \
                    mock.patch.object(module, 'clustering_diagrams', return_value=[()]), \
                    mock.patch.object(module, 'madspace_lines', return_value=[]), \
                    mock.patch.object(module, 'ms') as ms:
                module.AmplicolSubprocess.build_mlm_clustering(subprocess, {})
            flavor_classes = ms.MLMClustering.call_args[0][1]
            self.assertEqual(flavor_classes, list(range(count)))
            pdgs = [call[0][0] for call in ms.ClusteringClass.call_args_list]
            self.assertEqual(pdgs, [[abs(p) for p in f['options'][0]] for f in
                                    module.lc_flavors(meta, mode)['flavors']])

    def test_subprocesses_without_lc_flavours_are_skipped(self):
        from types import SimpleNamespace
        from madgraph.mg7.madgraph_process import MadgraphProcess
        three = {'backend': 'amplicol', 'flavors': [{'options': [[2, -2, 1, -1, 3, -3]]}]}
        two = {'backend': 'amplicol', 'flavors': self.meta['flavors']}
        other = {'flavors': [{'options': [[2, -2, 1, -1, 3, -3]]}]}
        for mode, kept in [('all', 3), ('two_lines', 2), ('two_lines_resample', 2)]:
            process = SimpleNamespace(run_card={'amplicol': {'lc_flavors': mode}},
                                      subprocess_data=[three, two, other])
            MadgraphProcess.drop_amplicol_without_lc_flavors(process)
            self.assertEqual(len(process.subprocess_data), kept)

    def test_all_is_the_default_and_warns_about_three_quark_lines(self):
        from types import SimpleNamespace
        from madgraph.mg7.madgraph_process import MadgraphProcess
        import madgraph.various.banner as bannermod
        self.assertEqual(bannermod.RunCardMG7()['amplicol']['lc_flavors'], 'all')
        three = {'backend': 'amplicol', 'flavors': [{'options': [[2, -2, 1, -1, 3, -3]]}]}
        two = {'backend': 'amplicol', 'flavors': self.meta['flavors']}
        other = {'flavors': [{'options': [[2, -2, 1, -1, 3, -3]]}]}
        process = SimpleNamespace(run_card={'amplicol': {'lc_flavors': 'all'}},
                                  subprocess_data=[three, two, other])
        with self.assertLogs('madgraph7', 'WARNING') as logs:
            MadgraphProcess.warn_amplicol_many_quark_lines(process)
        self.assertEqual(len(logs.output), 1)
        self.assertIn('1 [amplicol] subprocesses', logs.output[0])
        self.assertIn('lc_flavors = two_lines', logs.output[0])
        # no warning without such flavours or under the other modes
        for run_card, data in [({'lc_flavors': 'all'}, [two, other]),
                               ({'lc_flavors': 'two_lines'}, [three, two])]:
            process = SimpleNamespace(run_card={'amplicol': run_card},
                                      subprocess_data=data)
            with self.assertNoLogs('madgraph7', 'WARNING'):
                MadgraphProcess.warn_amplicol_many_quark_lines(process)

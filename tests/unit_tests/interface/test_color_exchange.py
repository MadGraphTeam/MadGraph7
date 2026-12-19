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
# For more information, visit madgraph.phys.ucl.ac.be and amcatnlo.web.cern.ch
#
################################################################################
"""Tests of 'color_exchange=singlet' in a process definition: the second
colour sector of the model and the distribution of the legs over the sectors
(dev/notes/color_singlet_exchange.md)."""

from __future__ import absolute_import
import unittest

import madgraph
import madgraph.core.base_objects as base_objects
import madgraph.interface.master_interface as cmd
import madgraph.models.import_ufo as import_ufo


class TestColorSectorCopy(unittest.TestCase):
    """Model.add_color_sector_copy and the PDG aliases of the copies"""

    def setUp(self):
        self.model = import_ufo.import_model(
            'sm', options={'apply_flavor_grouping': False})
        self.nparticles = len(self.model.get('particles'))
        self.ninteractions = len(self.model.get('interactions'))
        self.nflav = self.model.get_nflav()
        self.copies = self.model.add_color_sector_copy()

    def test_copies(self):
        """every coloured particle, and only those, has a copy"""

        colored = [p.get('pdg_code') for p in self.model.get('particles')
                   if p.get('color') != 1 and 'pdg_alias' not in p]
        self.assertEqual(sorted(colored), [1, 2, 3, 4, 5, 6, 21])
        self.assertEqual(sorted(self.copies), sorted(colored))
        self.assertEqual(len(self.model.get('particles')),
                         self.nparticles + len(colored))
        for pdg, copy_pdg in self.copies.items():
            original = self.model.get_particle(pdg)
            copy = self.model.get_particle(copy_pdg)
            for key in ['spin', 'color', 'mass', 'width', 'charge',
                        'self_antipart']:
                self.assertEqual(copy.get(key), original.get(key))
            self.assertNotEqual(copy.get('name'), original.get('name'))
        # a second call changes nothing
        self.assertEqual(self.model.add_color_sector_copy(), self.copies)
        self.assertEqual(len(self.model.get('particles')),
                         self.nparticles + len(colored))

    def test_aliases(self):
        """a copy is known outside the matrix elements as its original"""

        model = self.model
        for pdg in [1, -1, 2, -2, 5, 6, -6, 21]:
            copy_pdg = model.get_color_sector_copy(pdg)
            self.assertNotEqual(copy_pdg, pdg)
            self.assertEqual(model.get_pdg_alias(copy_pdg), pdg)
            self.assertEqual(model.get_particle(copy_pdg).get_color(),
                             model.get_particle(pdg).get_color())
            # the copy of a copy is the copy
            self.assertEqual(model.get_color_sector_copy(copy_pdg), copy_pdg)
        # colour singlets belong to both sectors
        for pdg in [22, 23, 24, -24, 25, 11, -11, 12]:
            self.assertEqual(model.get_color_sector_copy(pdg), pdg)
            self.assertEqual(model.get_pdg_alias(pdg), pdg)
        # an unknown code is returned as it is
        self.assertEqual(model.get_pdg_alias(999), 999)

    def test_interactions(self):
        """no interaction connects the two sectors, and every interaction
        with coloured particles exists in both"""

        copies = set(self.copies.values())
        originals = set(self.copies)
        ncolored = 0
        for inter in self.model.get('interactions'):
            colored = set(abs(p.get('pdg_code'))
                          for p in inter.get('particles')
                          if p.get('color') != 1)
            self.assertTrue(colored <= copies or colored <= originals)
            if colored and colored <= originals:
                ncolored += 1
        self.assertEqual(len(self.model.get('interactions')),
                         self.ninteractions + ncolored)
        ids = [inter.get('id') for inter in self.model.get('interactions')]
        self.assertEqual(len(ids), len(set(ids)))

    def test_nflav(self):
        """the copies are not additional flavours for a gluon to split into"""

        self.assertEqual(self.model.get_nflav(), self.nflav)

    def test_param_card(self):
        """the copies have no entry in the param_card"""

        import io
        import madgraph.models.write_param_card as write_param_card
        stream = io.StringIO()
        writer = write_param_card.ParamCardWriter(self.model)
        writer.define_output_file(stream)
        writer.write_card()
        text = stream.getvalue()
        for copy_pdg in self.copies.values():
            self.assertNotIn(str(copy_pdg), text)

    def test_physical_processes(self):
        """the legs of a process as seen from outside the matrix elements"""

        model = self.model
        u2 = model.get_color_sector_copy(2)
        legs = base_objects.LegList(
            [base_objects.Leg({'id': 2, 'state': False}),
             base_objects.Leg({'id': u2, 'state': False}),
             base_objects.Leg({'id': 25, 'state': True}),
             base_objects.Leg({'id': 2, 'state': True}),
             base_objects.Leg({'id': u2, 'state': True})])
        process = base_objects.Process({'legs': legs, 'model': model})
        physical = base_objects.physical_processes([[process]])[0][0]
        self.assertEqual([leg.get('id') for leg in physical.get('legs')],
                         [2, 2, 25, 2, 2])
        # the process itself is untouched
        self.assertEqual([leg.get('id') for leg in process.get('legs')],
                         [2, u2, 25, 2, u2])


class TestColorExchangeSyntax(unittest.TestCase):
    """'color_exchange=singlet' in the process definition"""

    @classmethod
    def setUpClass(cls):
        cls.cmd = cmd.MasterCmd()
        cls.cmd.no_notification()
        cls.cmd.exec_cmd('set apply_flavor_grouping False', precmd=False)
        cls.cmd.exec_cmd('import model sm', precmd=False)

    def test_pop_color_exchange(self):
        """the keyword is recognised and removed from the line"""

        pop = self.cmd.pop_color_exchange
        self.assertEqual(pop('p p > h j j QCD=0'), ('p p > h j j QCD=0', False))
        line, singlet = pop('p p > h j j QCD=0 color_exchange=singlet [QCD]')
        self.assertTrue(singlet)
        self.assertEqual(line.split(), 'p p > h j j QCD=0 [QCD]'.split())
        line, singlet = pop('p p > h j j Colour_Exchange = Singlet QCD=0')
        self.assertTrue(singlet)
        self.assertEqual(line.split(), 'p p > h j j QCD=0'.split())
        line, singlet = pop('p p > h j j color_exchange=all')
        self.assertFalse(singlet)
        self.assertEqual(line.split(), 'p p > h j j'.split())
        self.assertRaises(madgraph.InvalidCmd, pop,
                          'p p > h j j color_exchange=octet')
        self.assertRaises(madgraph.InvalidCmd, pop,
                    'p p > h j j color_exchange=singlet color_exchange=all')

    def test_sectors_of_the_legs(self):
        """first beam: originals, second beam: copies, the rest: both"""

        procdef = self.cmd.extract_process(
                              'u g > h u j $$ b / t color_exchange=singlet')
        model = procdef.get('model')
        copy = model.get_color_sector_copy
        ids = [leg.get('ids') for leg in procdef.get('legs')]
        self.assertEqual(ids[0], [2])
        self.assertEqual(ids[1], [copy(21)])
        self.assertEqual(ids[2], [25])
        self.assertEqual(ids[3], [2, copy(2)])
        jets = self.cmd._multiparticles['j']
        self.assertEqual(ids[4], jets + [copy(pdg) for pdg in jets])
        self.assertEqual(procdef.get('forbidden_particles'), [6, copy(6)])
        self.assertEqual(procdef.get('forbidden_s_channels'), [5, copy(5)])

    def test_required_s_channels(self):
        """a required s-channel particle may be of either sector"""

        procdef = self.cmd.extract_process(
                              'u d~ > w+ > t b~ color_exchange=singlet')
        copy = procdef.get('model').get_color_sector_copy
        self.assertEqual(procdef.get('required_s_channels'), [[24]])
        procdef = self.cmd.extract_process(
                              'u b > t > u b w+ color_exchange=singlet')
        self.assertEqual(procdef.get('required_s_channels'),
                         [[6], [copy(6)]])

    def test_decay_chain(self):
        """the decays are defined for the particles of both sectors"""

        procdef, _ = self.cmd.extract_decay_chain_process(
                     'u b > d t color_exchange=singlet, t > b w+')
        copy = procdef.get('model').get_color_sector_copy
        decay = procdef.get('decay_chains')[0]
        self.assertEqual([leg.get('ids') for leg in decay.get('legs')],
                         [[6, copy(6)], [5, copy(5)], [24]])
        # not a property of a decay
        self.assertRaises(madgraph.InvalidCmd,
                          self.cmd.extract_decay_chain_process,
                          'u b > d t, t > b w+ color_exchange=singlet')

    def test_invalid(self):
        """what the keyword is not available for"""

        extract = self.cmd.extract_process
        # it needs two incoming particles
        self.assertRaises(madgraph.InvalidCmd, extract,
                          't > b w+ color_exchange=singlet')
        self.assertRaises(madgraph.InvalidCmd, extract,
                          'u u > h u u color_exchange=octet')

    def test_generation(self):
        """only colour-singlet exchange between the two incoming partons"""

        self.cmd.exec_cmd('generate u u > h u u QCD=0 color_exchange=singlet',
                          precmd=False)
        amps = self.cmd._curr_amps
        model = self.cmd._curr_model
        self.assertEqual(len(amps), 1)
        legs = amps[0].get('process').get('legs')
        self.assertEqual([model.get_pdg_alias(leg.get('id')) for leg in legs],
                         [2, 2, 25, 2, 2])
        # Z fusion with one assignment of the outgoing quarks: no diagram
        # with the two of them exchanged
        self.assertEqual(len(amps[0].get('diagrams')), 1)

        # W fusion and Z fusion are different final states of the sectors
        self.cmd.exec_cmd('generate u d > h j j QCD=0 color_exchange=singlet',
                          precmd=False)
        self.assertEqual(sorted(len(amp.get('diagrams'))
                                for amp in self.cmd._curr_amps), [1, 1])

        # no annihilation of the two incoming partons
        self.assertRaises(madgraph.MadGraph5Error, self.cmd.exec_cmd,
                'generate u u~ > e+ e- color_exchange=singlet', precmd=False)
        # nor a gluon between them
        self.assertRaises(madgraph.MadGraph5Error, self.cmd.exec_cmd,
                'generate u d > u d QED=0 color_exchange=singlet',
                precmd=False)


class TestPhysicalProcessInfo(unittest.TestCase):
    """the subprocess information of the MG7 output has no copies"""

    def test_physical_process_info(self):
        import madgraph.iolibs.export_cpp as export_cpp

        model = import_ufo.import_model(
            'sm', options={'apply_flavor_grouping': False})
        model.add_color_sector_copy()
        u2, g2 = model.get_color_sector_copy(2), model.get_color_sector_copy(21)

        class FakeME(dict):
            def get(self, name):
                return self[name]
        me = FakeME(processes=[base_objects.Process({'model': model})])

        exporter = object.__new__(export_cpp.ProcessExporterMG7)
        exporter.process_info = [{
            'incoming': [2, u2], 'outgoing': [25, 2, u2, g2],
            'merged_incoming': [False, False],
            'flavors': [{'index': 0, 'mirror': False,
                         'options': [[2, u2, 25, 2, u2, g2],
                                     [2, -u2, 25, 2, -u2, g2]]}],
            'channels': [{'propagators': [23, -u2],
                          'diagrams': [{'diagram': 0,
                                        'propagator_pdgs': [23, u2]}]}],
            'pdg_color_types': {2: 3, -2: -3, u2: 3, -u2: -3, g2: 8,
                                23: 1, 25: 1}}]
        exporter.physical_process_info({'matrix_elements': [me]})
        info = exporter.process_info[0]
        self.assertEqual(info['incoming'], [2, 2])
        self.assertEqual(info['outgoing'], [25, 2, 2, 21])
        self.assertEqual(info['flavors'][0]['options'],
                         [[2, 2, 25, 2, 2, 21], [2, -2, 25, 2, -2, 21]])
        self.assertEqual(info['channels'][0]['propagators'], [23, -2])
        self.assertEqual(info['channels'][0]['diagrams'][0]['propagator_pdgs'],
                         [23, 2])
        self.assertEqual(info['pdg_color_types'],
                         {2: 3, -2: -3, 21: 8, 23: 1, 25: 1})
        self.assertEqual(info['merged_incoming'], [False, False])

        # a model without copies is left alone
        plain = import_ufo.import_model(
            'sm', options={'apply_flavor_grouping': False})
        me = FakeME(processes=[base_objects.Process({'model': plain})])
        exporter.process_info = [{'incoming': [2, 4], 'outgoing': [25, 2, 4]}]
        exporter.physical_process_info({'matrix_elements': [me]})
        self.assertEqual(exporter.process_info,
                         [{'incoming': [2, 4], 'outgoing': [25, 2, 4]}])


class TestColorExchangeGuards(unittest.TestCase):
    """what is refused, or handled, to avoid a wrong result"""

    @classmethod
    def setUpClass(cls):
        cls.cmd = cmd.MasterCmd()
        cls.cmd.no_notification()
        cls.cmd.exec_cmd('set apply_flavor_grouping False', precmd=False)
        cls.cmd.exec_cmd('import model sm', precmd=False)

    def test_decay_of_a_color_singlet(self):
        """its products are not generated for both sectors"""

        procdef, _ = self.cmd.extract_decay_chain_process(
            'u u > z u u QCD=0 color_exchange=singlet, z > d d~')
        decay = procdef.get('decay_chains')[0]
        self.assertEqual([leg.get('ids') for leg in decay.get('legs')],
                         [[23], [1], [-1]])
        # also below the decay of a coloured particle
        procdef, _ = self.cmd.extract_decay_chain_process(
            'u b > d t color_exchange=singlet, (t > b w+, w+ > u d~)')
        copy = procdef.get('model').get_color_sector_copy
        top = procdef.get('decay_chains')[0]
        self.assertEqual([leg.get('ids') for leg in top.get('legs')],
                         [[6, copy(6)], [5, copy(5)], [24]])
        wboson = top.get('decay_chains')[0]
        self.assertEqual([leg.get('ids') for leg in wboson.get('legs')],
                         [[24], [2], [-1]])

    def test_free_color_island(self):
        """coloured particles that are colour connected to neither beam
        would be counted for both sectors: refused"""

        for line in ['u u > u u d d~ QCD=0 color_exchange=singlet',
                     'e+ e- > u u~ color_exchange=singlet',
                     'u b > d t color_exchange=singlet, t > b u d~']:
            self.assertRaises(madgraph.InvalidCmd, self.cmd.exec_cmd,
                              'generate %s' % line, precmd=False)
        # nothing of the kind in vector-boson fusion or scattering
        for line in ['u u > h u u QCD=0 color_exchange=singlet',
                     'u u > h u u g QCD=1 QED=3 color_exchange=singlet',
                     'g u > h u u~ u QCD=1 QED=3 color_exchange=singlet',
                     'u u > w+ w+ d d QCD=0 color_exchange=singlet']:
            self.cmd.exec_cmd('generate %s' % line, precmd=False)
            self.assertTrue(self.cmd._curr_amps)

    def test_incoming_color_singlets(self):
        """two hadrons: no lepton collisions, no DIS, no incoming photon"""

        self.cmd.exec_cmd('define pa = u u~ g a', precmd=False)
        for line in ['e+ e- > mu+ mu- color_exchange=singlet',
                     'e+ e- > u u~ color_exchange=singlet',
                     'e- u > e- u color_exchange=singlet',
                     'u e- > u e- color_exchange=singlet',
                     'a u > u a color_exchange=singlet',
                     'pa u > h j j QCD=0 color_exchange=singlet',
                     'u pa > h j j QCD=0 color_exchange=singlet',
                     'w+ w- > h color_exchange=singlet']:
            self.assertRaises(madgraph.InvalidCmd, self.cmd.extract_process,
                              line)
        # not for the particles of a decay
        procdef, _ = self.cmd.extract_decay_chain_process(
            'u u > z u u QCD=0 color_exchange=singlet, z > e+ e-')
        self.assertEqual(len(procdef.get('decay_chains')), 1)

    def test_gluons_of_both_beams_at_nlo(self):
        """a Born with final-state gluons of both sectors is refused at NLO,
        before any real emission is generated"""

        import madgraph.fks.fks_base as fks_base

        self.cmd.exec_cmd('generate u u > h u u g g QCD=2 QED=3 '
                          'color_exchange=singlet', precmd=False)
        amps = self.cmd._curr_amps
        model = self.cmd._curr_model
        g, g2 = 21, model.get_color_sector_copy(21)
        gluons = sorted(sorted(leg.get('id') for leg in
                               amp.get('process').get('legs')
                               if leg.get('state') and leg.get('id') in [g, g2])
                        for amp in amps)
        self.assertEqual(gluons, [[g, g], [g, g2], [g2, g2]])
        self.assertRaises(madgraph.InvalidCmd,
                          fks_base.refuse_unsupported_color_sectors, amps)
        # the gluons of one beam only are fine
        one_sector = [amp for amp in amps
                      if len(set(leg.get('id') for leg in
                                 amp.get('process').get('legs')
                                 if leg.get('id') in [g, g2])) == 1]
        self.assertEqual(len(one_sector), 2)
        fks_base.refuse_unsupported_color_sectors(one_sector)
        # and so is a single gluon
        self.cmd.exec_cmd('generate u u > h u u g QCD=1 QED=3 '
                          'color_exchange=singlet', precmd=False)
        fks_base.refuse_unsupported_color_sectors(self.cmd._curr_amps)
        # a quark pair from a colour singlet is refused there as well
        self.assertRaises(madgraph.InvalidCmd, self.cmd.exec_cmd,
                'generate u u > u u d d~ QCD=0 color_exchange=singlet',
                precmd=False)

    def test_other_backend(self):
        """the matrix elements of another generator have no copies"""

        self.assertRaises(madgraph.InvalidCmd, self.cmd.exec_cmd,
              'generate u u > h u u color_exchange=singlet [amplicol]',
              precmd=False)

    def test_legacy_output(self):
        """the legacy madevent output would look up the copies' densities"""

        self.cmd.exec_cmd('generate u u > h u u QCD=0 color_exchange=singlet',
                          precmd=False)
        import os, tempfile
        path = os.path.join(tempfile.gettempdir(), 'should_not_be_written_cx')
        self.assertRaises(madgraph.InvalidCmd, self.cmd.exec_cmd,
                          'output madevent %s' % path, precmd=False)
        self.assertFalse(os.path.exists(path))


class TestColorExchangeEvents(unittest.TestCase):
    """events of a color_exchange=singlet process have the PDG codes of the
    original particles: MadSpin and the reweighting, which look up the matrix
    element of an event from its PDG codes, refuse them"""

    header = """<LesHouchesEvents version="3.0">
<header>
<MG5ProcCard>
import model sm
define p = g u c d s u~ c~ d~ s~
%s
</MG5ProcCard>
<slha>
Block mass
    6 1.730000e+02
</slha>
</header>
<init>
2212 2212 6.5e+03 6.5e+03 0 0 247000 247000 -4 1
1.0e+00 1.0e-02 1.0e+00 1
</init>
</LesHouchesEvents>
"""

    def setUp(self):
        import tempfile
        self.path = tempfile.mkdtemp(prefix='test_color_exchange')

    def tearDown(self):
        import shutil
        shutil.rmtree(self.path)

    def event_file(self, name, lines):
        import os
        path = os.path.join(self.path, name)
        with open(path, 'w') as fsock:
            fsock.write(self.header % lines)
        return path

    def test_banner(self):
        """the process lines with the keyword are found in the banner"""

        import madgraph.various.banner as banner_mod

        self.assertTrue(banner_mod.uses_color_singlet_exchange(
            'p p > h j j QCD=0 color_exchange=singlet [QCD]'))
        self.assertTrue(banner_mod.uses_color_singlet_exchange(
            'p p > h j j Colour_Exchange = Singlet'))
        self.assertFalse(banner_mod.uses_color_singlet_exchange(
            'p p > h j j QCD=0 color_exchange=all'))
        self.assertFalse(banner_mod.uses_color_singlet_exchange(
            'p p > h j j QCD=0'))

        banner = banner_mod.Banner(self.event_file('a.lhe',
            'generate p p > h j j QCD=0\n'
            'add process p p > t j color_exchange=singlet [QCD]'))
        self.assertEqual(banner.color_singlet_exchange_processes(),
                         ['add process p p > t j color_exchange=singlet [QCD]'])
        banner = banner_mod.Banner(self.event_file('b.lhe',
            'generate p p > h j j QCD=0\nadd process p p > t j [QCD]'))
        self.assertEqual(banner.color_singlet_exchange_processes(), [])
        self.assertEqual(banner_mod.Banner().color_singlet_exchange_processes(),
                         [])

    def test_reweighting_refused(self):
        import madgraph.interface.reweight_interface as reweight_interface

        rwgt = reweight_interface.ReweightInterface()
        path = self.event_file('events.lhe',
                      'generate p p > h j j QCD=0 color_exchange=singlet')
        with self.assertRaises(rwgt.InvalidCmd) as context:
            rwgt.do_import(path)
        self.assertIn('color_exchange=singlet', str(context.exception))

    def test_madspin_refused(self):
        import MadSpin.interface_madspin as interface_madspin

        madspin = interface_madspin.MadSpinInterface()
        path = self.event_file('events.lhe',
                      'generate p p > t j color_exchange=singlet [QCD]')
        with self.assertRaises(madspin.InvalidCmd) as context:
            madspin.do_import(path)
        self.assertIn('color_exchange=singlet', str(context.exception))
        # in any mode, also the one without production matrix elements
        madspin = interface_madspin.MadSpinInterface()
        madspin.exec_cmd('set spinmode none', precmd=False)
        self.assertRaises(madspin.InvalidCmd, madspin.do_import, path)


class TestColorExchangeLaunch(unittest.TestCase):
    """MadSpin and the reweighting are refused before the events are
    generated, from the color_singlet_exchange process characteristic"""

    def setUp(self):
        import os, tempfile
        self.path = tempfile.mkdtemp(prefix='test_color_exchange')
        os.mkdir(os.path.join(self.path, 'SubProcesses'))
        os.mkdir(os.path.join(self.path, 'Cards'))
        self.cwd = os.getcwd()

    def tearDown(self):
        import os, shutil
        os.chdir(self.cwd)
        shutil.rmtree(self.path)

    def characteristics(self, singlet):
        import os
        import madgraph.various.banner as banner_mod
        charac = banner_mod.ProcCharacteristic()
        self.assertFalse(charac['color_singlet_exchange'])
        charac['color_singlet_exchange'] = singlet
        path = os.path.join(self.path, 'SubProcesses', 'proc_characteristics')
        charac.write(path)
        self.assertEqual(
            banner_mod.ProcCharacteristic(path)['color_singlet_exchange'],
            singlet)
        return charac

    def test_lo_launch(self):
        import os, sys
        # not madgraph.mg7.driver: importing it, through madgraph.mg7.common,
        # builds and installs madspace when it is missing
        import madgraph.mg7.postprocess as driver
        self.assertNotIn('madgraph.mg7.common', sys.modules)

        os.chdir(self.path)
        # no process information: nothing to refuse
        self.assertIsNone(driver.color_singlet_exchange_refusal(
                                                         {'madspin': 'ON'}))
        self.characteristics(False)
        self.assertIsNone(driver.color_singlet_exchange_refusal(
                                      {'madspin': 'ON', 'reweight': 'ON'}))
        self.characteristics(True)
        for switch in [{}, None, {'madspin': 'OFF', 'reweight': 'OFF'},
                       {'shower': 'Pythia8', 'madspin': 'Not Avail.'}]:
            self.assertIsNone(driver.color_singlet_exchange_refusal(switch))
        for switch, name in [({'madspin': 'ON'}, 'MadSpin'),
                             ({'madspin': 'onshell'}, 'MadSpin'),
                             ({'reweight': 'ON'}, 'reweighting'),
                             ({'reweight': 'madtrex'}, 'reweighting')]:
            message = driver.color_singlet_exchange_refusal(switch)
            self.assertIn(name, message)
            self.assertIn('color_exchange=singlet', message)

    def test_nlo_launch(self):
        import os
        import madgraph.interface.amcatnlo_run_interface as run_interface

        class FakeRun(object):
            InvalidCmd = madgraph.InvalidCmd
            me_dir = self.path
        run = FakeRun()
        refuse = run_interface.aMCatNLOCmd.refuse_tools_for_color_singlet_exchange

        run.proc_characteristics = self.characteristics(False)
        refuse(run, {'madspin': 'ON', 'reweight': 'ON'})

        run.proc_characteristics = self.characteristics(True)
        refuse(run, {'madspin': 'OFF', 'reweight': 'Not Avail'})
        refuse(run, {})
        self.assertRaises(madgraph.InvalidCmd, refuse, run, {'madspin': 'ON'})
        self.assertRaises(madgraph.InvalidCmd, refuse, run,
                          {'madspin': 'OFF', 'reweight': 'NLO'})
        # a card left in Cards runs the tool after the generation
        card = os.path.join(self.path, 'Cards', 'madspin_card.dat')
        open(card, 'w').close()
        self.assertRaises(madgraph.InvalidCmd, refuse, run, {'madspin': 'OFF'})
        os.remove(card)
        refuse(run, {'madspin': 'OFF'})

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

"""Resonances that madevent writes in the event, with flavor grouping: one
integration channel serves several flavors, whose diagrams have different
propagators (w+ > u d~ and w- > d u~ on the same legs)."""

from __future__ import absolute_import

import logging
import os
import re
import shutil
import tempfile
import unittest
import unittest.mock as mock

import madgraph.interface.master_interface as Cmd
import madgraph.iolibs.export_v4 as export_v4

pjoin = os.path.join


class IncludeFiles(object):
    """The tables of a P directory, read from the files as compiled."""

    data = re.compile(r'(\((\w+)\(I((?:,\s*-?\d+)*)\),\s*I=\s*(-?\d+),'
                      r'\s*(-?\d+)\)|(\w+)(?:\((-?\d+(?:,\s*-?\d+)*)\))?)'
                      r'\s*/([^/]*)/')

    def __init__(self, path):
        self.tables = {}
        for name in ('configs.inc', 'leshouche.inc', 'config_subproc_map.inc',
                     'flavor_propagators.inc'):
            self.read(pjoin(path, name))
        nproc = len([name for name in os.listdir(path)
                     if re.match(r'matrix\d+_orig\.f$', name)])
        self.chan_flav = {}
        for iproc in range(1, nproc + 1):
            before = self.tables.pop('CHAN_FLAV', None)
            assert before is None
            self.read(pjoin(path, 'matrix%d_orig.f' % iproc))
            self.chan_flav[iproc] = self.tables.pop('CHAN_FLAV', None)

    def read(self, path):
        if not os.path.exists(path):
            return
        with open(path) as stream:
            text = re.sub(r'\n {5}\S', '', stream.read())
        for line in text.split('\n'):
            line = line.strip().upper()
            if not line.startswith('DATA'):
                continue
            for match in self.data.finditer(line[4:]):
                _, loop, others, first, last, name, index, values = \
                                                                 match.groups()
                try:
                    values = sum([[int(v.split('*')[1])] * int(v.split('*')[0])
                                  if '*' in v else [int(v)]
                                  for v in values.split(',')], [])
                except ValueError:
                    continue
                table = self.tables.setdefault(loop or name, {})
                if loop:
                    others = tuple(int(i) for i in others.split(',') if i)
                    for i, value in zip(range(int(first), int(last) + 1),
                                        values):
                        table[(i,) + others] = value
                elif index:
                    table[tuple(int(i) for i in index.split(','))] = values[0]
                else:
                    table.update(((i + 1,), v) for i, v in enumerate(values))

    def get(self, name, *index):
        return self.tables.get(name, {}).get(index, 0)

    def rows(self, iproc, nexternal):
        """{row of the subprocess: pdg codes of the external particles}"""
        return dict((row, [self.get('IDUP', i, row, iproc)
                           for i in range(1, nexternal + 1)])
                    for (i, row, proc) in self.tables['IDUP']
                    if i == 1 and proc == iproc)

    def flavor_class(self, row, iproc):
        return self.get('FLVROW_CLASS', row, iproc)

    def propagators(self, config, iproc, row, nprop):
        """As prop_id in addmothers.f"""
        iclass = self.flavor_class(row, iproc)
        for (k,), conf in sorted(self.tables.get('FLVPROP_CONFIG', {}).items()):
            if iclass and conf in (0, config) and \
               self.get('FLVPROP_PROC', k) == iproc and \
               self.get('FLVPROP_CLASS', (iclass - 1) // 30 + 1, k) \
                                                    >> (iclass - 1) % 30 & 1:
                return [self.get('FLVPROP_ID', i, k)
                        for i in range(1, nprop + 1)]
        return [self.get('SPROP', iproc, -i, config)
                for i in range(1, nprop + 1)]

    def is_channel(self, config, iproc, iclass):
        """Whether sde_strategy 2 generates the class in this channel"""
        diagram = self.get('CONFSUB', iproc, config)
        table = self.chan_flav[iproc]
        if not diagram or table is None:
            return bool(diagram)
        return bool(table[((diagram - 1) // 30 + 1, iclass)]
                    >> (diagram - 1) % 30 & 1)


class TestFlavorPropagators(unittest.TestCase):
    """The resonances of the events have the charge of their products"""

    charges = {1: -1, 2: 2, 3: -1, 4: 2, 5: -1, 6: 2, 11: -3, 12: 0, 13: -3,
               14: 0, 15: -3, 16: 0, 21: 0, 22: 0, 23: 0, 24: 3, 25: 0, 250: 0,
               251: 3, 81: None, 82: None, 83: None}

    def setUp(self):
        self.addCleanup(logging.disable, logging.root.manager.disable)
        logging.disable(logging.CRITICAL)
        self.path = tempfile.mkdtemp(prefix='flavor_propagators')
        self.addCleanup(shutil.rmtree, self.path)

    def output(self, model, *lines, grouping=True):
        """[path of the P directories] of a madevent output"""
        cmd = Cmd.MasterCmd()
        out = pjoin(self.path, 'out')
        # the P directories are complete before finalize, which is slow
        with mock.patch.object(export_v4.ProcessExporterFortranMEGroup,
                               'finalize'):
            for line in ('set apply_flavor_grouping %s --no_save' % grouping,
                         'import model %s' % model) + lines + \
                        ('output madevent %s -f -nojpeg --noeps=True' % out,):
                cmd.exec_cmd(line, precmd=False, printcmd=False,
                             errorhandling=False)
        path = pjoin(out, 'SubProcesses')
        return [pjoin(path, name) for name in sorted(os.listdir(path))
                if name.startswith('P') and os.path.isdir(pjoin(path, name))]

    def charge(self, pdg):
        charge = self.charges[abs(pdg)]
        return charge if charge is None or pdg > 0 else -charge

    def check(self, path, nexternal):
        """Check each propagator of each flavor in each of its channels.
        Returns the number of flavors of a channel that do not have the
        propagators of SPROP."""

        tables = IncludeFiles(path)
        nprop = nexternal - 3
        configs = sorted(c for (c,) in tables.tables['MAPCONFIG'] if c)
        changed = 0
        for iproc in tables.chan_flav:
            for row, pdgs in tables.rows(iproc, nexternal).items():
                iclass = tables.flavor_class(row, iproc)
                channels = [c for c in configs
                            if tables.is_channel(c, iproc, iclass)]
                self.assertTrue(channels, (path, pdgs))
                # the clustering (ickkw=1) can select another configuration
                # than the channel, with the resonances of the channel
                own_legs = set()
                for config in channels + [c for c in configs
                                          if tables.get('CONFSUB', iproc, c)
                                          and c not in channels]:
                    ids = tables.propagators(config, iproc, row, nprop)
                    changed += ids != tables.propagators(config, iproc, 0,
                                                         nprop)
                    charge = dict((i + 1, self.charge(pdg))
                                  for i, pdg in enumerate(pdgs))
                    external = dict((i + 1, [i]) for i in range(nexternal))
                    for i, pdg in enumerate(ids):
                        legs = [tables.get('IFOREST', j, -i - 1, config)
                                for j in (1, 2)]
                        if not pdg or not all(legs):
                            break
                        charge[-i - 1] = sum(charge[leg] for leg in legs)
                        external[-i - 1] = sorted(sum([external[leg]
                                                       for leg in legs], []))
                        behind = tuple(external[-i - 1])
                        if config in channels:
                            own_legs.add(behind)
                        elif behind not in own_legs:
                            continue
                        msg = '%s: %s in channel %s of %s' % (
                                            path[-30:], pdg, config, pdgs)
                        if self.charge(pdg) is not None:
                            self.assertEqual(self.charge(pdg), charge[-i - 1],
                                             msg)
                        found = [pdgs[leg] for leg in behind]
                        if pdg in (22, 23) and len(found) == 2 and \
                           all(abs(f) < 20 for f in found):
                            self.assertEqual(found[0], -found[1], msg)
        return changed

    def test_w_pair_lepton_beams(self):
        """e+ e- > w+ w- > j j j j: both w on the same two legs"""
        paths = self.output('sm-no_b_mass',
                            'generate e+ e- > w+ w- > j j j j QCD=0')
        self.assertEqual(len(paths), 1)
        self.assertTrue(self.check(paths[0], 6))

    def test_w_z_ckm(self):
        """w+, w- and z/a on the same legs, with a CKM matrix"""
        paths = self.output('sm-ckm', 'define q = u d s c',
                            'define qx = u~ d~ s~ c~',
                            'generate q qx > q qx QCD=0')
        changed = [self.check(path, 4) for path in paths]
        self.assertTrue(any(changed), changed)

    def test_no_table_without_grouping(self):
        """A single flavor: SPROP is enough, and all channels are kept"""
        paths = self.output('sm', 'generate u d~ > w+ > c s~')
        tables = IncludeFiles(paths[0])
        self.assertNotIn('CHAN_FLAV', tables.tables)
        self.assertEqual(tables.chan_flav, {1: None})
        self.assertFalse(any(tables.tables['FLVPROP_CONFIG'].values()))
        self.assertEqual(self.check(paths[0], 4), 0)

    def test_bound_state(self):
        """A bound state has its own routine for configs.inc. SPROP is enough
        for it, also when an ordinary group is written before"""

        # the states of a UFO model, without the download of sm_onia
        states = pjoin(self.path, 'states')
        os.mkdir(states)
        with open(pjoin(states, 'object_library.py'), 'w') as stream:
            stream.write("""all_boundstates = []

class Boundstate(object):
    def __init__(self, **opts):
        self.__dict__.update(opts)
        all_boundstates.append(self)

    def get(self, name):
        return self.__dict__[name]
""")
        with open(pjoin(states, 'boundstates.py'), 'w') as stream:
            stream.write("""from object_library import all_boundstates, Boundstate

psi = Boundstate(pdg_code=443, name='Jpsi(1|3S11)', particles=['c', 'c~'],
                 mass=3.1, principal=1, spin=3, orbital=0, J=1, color=1,
                 charge=0, ldme=1.16, texname='jpsi13S11')
""")
        group = export_v4.ProcessExporterFortranMEGroup
        write = group.write_flavor_propagators_file
        states = 'add model %s --fock_states_only' % states
        onia = 'g g > Jpsi(1|3S11) g @2'
        for lines in (('generate ' + onia,),
                      ('generate u u~ > g g @1',
                       'add process ' + onia)):
            with mock.patch.object(group, 'write_flavor_propagators_file',
                                   autospec=True, side_effect=write) as spy:
                paths = self.output('sm-c_mass', states, *lines,
                                    grouping=False)
            self.assertEqual(len(paths), len(lines))
            tables = IncludeFiles(paths[-1])
            configs = tables.get('MAPCONFIG', 0)
            self.assertTrue(configs)
            # the configurations of this group, not of the previous one
            written = [call[0][4] for call in spy.call_args_list
                       if call[0][2][0].get_nonia()]
            self.assertEqual(written, [[tables.get('MAPCONFIG', i + 1)
                                        for i in range(configs)]])
            self.assertFalse(any(tables.tables['FLVPROP_CONFIG'].values()))

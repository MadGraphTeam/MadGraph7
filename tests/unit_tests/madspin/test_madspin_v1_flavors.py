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
"""The driver of the madspin_v1 mode (MadSpin/src/driver.f), compiled, for the
flavors of two equal decays: the matrix element of p p > z z, z > q q~ has
(d d~)(u u~) and MadSpin also asks for (u u~)(d d~). The momenta and the
helicities have to follow. Reference: the matrix elements without grouping."""

import glob
import os
import re
import shutil
import subprocess
import tempfile
import unittest

import madgraph.interface.master_interface as Cmd
import madgraph.various.lhe_parser as lhe_parser
import MadSpin.interface_madspin as interface_madspin
from madgraph import MG5DIR

pjoin = os.path.join


class TestMadSpinV1Flavors(unittest.TestCase):
    """p p > z z, z > q q~ with q = u d"""

    events = pjoin(MG5DIR, 'tests', 'input_files', 'madspin', 'pp_zz.lhe.gz')
    card = """import %(dir)s/events.lhe.gz
set ms_dir %(dir)s/ms_dir
set spinmode madspin_v1
set seed 11
set Nevents_for_max_weight 2
set max_weight_ps_point 20
define q = u d
define qx = u~ d~
decay z > q qx
launch
"""
    # |M|^2 of the momenta given, instead of the ones of RAMBO
    reference = """      program reference
      use model_object
      implicit none
      include 'coupl.inc'
      include 'nexternal.inc'
      double precision p(0:3,nexternal), ans
      call setpara('param_card.dat')
      do while (.true.)
        read(*,*,end=10) p
        call smatrix(p, 1, ans)
        write(*,*) ans
      enddo
 10   end
"""
    decays = [(1, 1), (1, 2), (2, 1), (2, 2)]

    @classmethod
    def setUpClass(cls):
        cls.dir = os.path.realpath(tempfile.mkdtemp(prefix='madspin_v1_'))
        cls.addClassCleanup(shutil.rmtree, cls.dir)
        shutil.copy(cls.events, pjoin(cls.dir, 'events.lhe.gz'))
        with open(pjoin(cls.dir, 'card.dat'), 'w') as fsock:
            fsock.write(cls.card % {'dir': cls.dir})
        madspin = interface_madspin.MadSpinInterface()
        madspin.use_rawinput = False
        madspin.haspiping = False
        madspin.import_command_file(pjoin(cls.dir, 'card.dat'))
        cls.full, = glob.glob(pjoin(cls.dir, 'ms_dir', 'full_me',
                                    'SubProcesses', 'P*'))

        # the matrix elements without grouping, (production, first z, second z)
        cmd = Cmd.MasterCmd()
        for line in ['set apply_flavor_grouping False --no_save',
                     'import model sm',
                     'generate u u~ > z z, z > d d~, z > u u~ @1',
                     'add process d d~ > z z, z > d d~, z > u u~ @2',
                     'add process u u~ > z z, z > d d~ @3',
                     'add process u u~ > z z, z > u u~ @4',
                     'output standalone_fortran %s -f' % pjoin(cls.dir, 'ref')]:
            cmd.exec_cmd(line, precmd=True, printcmd=False, errorhandling=False)
        shutil.copy(pjoin(cls.dir, 'ms_dir', 'param_card.dat'),
                    pjoin(cls.dir, 'ref', 'Cards', 'param_card.dat'))
        cls.ref = {}
        for i, flavors in enumerate([(2, 1, 2), (1, 1, 2), (2, 1, 1),
                                     (2, 2, 2)]):
            path, = glob.glob(pjoin(cls.dir, 'ref', 'SubProcesses',
                                    'P%i_*' % (i + 1)))
            with open(pjoin(path, 'check_sa.f'), 'w') as fsock:
                fsock.write(cls.reference)
            subprocess.run(['make', 'check'], cwd=path, check=True,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            cls.ref[flavors] = path

    def flavor_index(self, beam, first, second):
        """The number MadSpin gives to these flavors"""
        with open(pjoin(self.full, 'flavor_ms.inc')) as fsock:
            text = fsock.read().split('GET_FLAVOR_MS_PROD')[0]
        flavors = [tuple(int(x) for x in values.split(',')) for values in
                   re.findall(r'DATA .*?NEXTERNAL_MS\) / (.*) /', text)]
        return flavors.index((beam, beam, first, first, second, second)) + 1

    def driver(self, mode, beam, decays, number=1, option=0):
        """The output of the driver for a production event of these beams,
        always with the same random numbers. option: the number of points for
        the maximum weight (mode 1), or this maximum (mode 2, 0: the first
        decay is accepted)"""
        event = next(ev for ev in lhe_parser.EventFile(self.events)
                     if ev[0].pid == beam)
        header = '%i 15 13000 %s 6 1 1 %i %i\n'
        index = self.flavor_index(beam, *decays)
        text = header % (mode, option, beam, index)
        text += ''.join('%.16e %.16e %.16e %.16e\n' % (p.E, p.px, p.py, p.pz)
                        for p in event)
        # the flavors to maximize on, the masses to impose
        text += {1: '1\n%i 1.0\n' % index, 2: '0\n', 3: ''}[mode]
        out = subprocess.run([pjoin(self.full, 'check')], cwd=self.full,
                  input=text * number + header % (5, 0, 0, 0), check=True,
                  stdout=subprocess.PIPE, universal_newlines=True).stdout
        return [[float(x) for x in line.replace('D', 'E').split()]
                for line in out.splitlines()][:number * (8 if mode == 2 else 1)]

    def reference_me(self, beam, decays, momenta):
        """|M|^2 without grouping. The momenta are those of the two beams and
        of the quark and the antiquark of each decay"""
        if decays == (2, 1):
            decays, momenta = (1, 2), momenta[:2] + momenta[4:] + momenta[2:4]
        path = self.ref[(beam,) + decays]
        out = subprocess.run([pjoin(path, 'check')], cwd=path, check=True,
                  input='\n'.join(' '.join(map(repr, p)) for p in momenta),
                  stdout=subprocess.PIPE, universal_newlines=True).stdout
        return float(out)

    def test_matrix_element(self):
        """|M|^2 used to find the maximum weight, to accept the decays and
        returned alone, against the one of the process without grouping"""
        for beam, all_decays in ((2, self.decays), (1, [(1, 2), (2, 1)])):
            weights, momenta = {}, None
            for decays in all_decays:
                header, *current = self.driver(2, beam, decays)[:7]
                self.assertEqual(header[:2], [6, 1])
                self.assertEqual(current, momenta or current)
                momenta = current
                expected = self.reference_me(beam, decays, momenta)
                (value,), = self.driver(3, beam, decays)
                self.assertAlmostEqual(value / expected, 1, 6,
                                       'mode 3, %s %s' % (beam, decays))
                # the weights have |M|^2 times a number that depends on the
                # momenta only
                (maximum,), = self.driver(1, beam, decays, option=1)
                weights[decays] = (header[3] / expected, maximum / expected)
            for decays, values in weights.items():
                for mode, value in zip((2, 1), values):
                    self.assertAlmostEqual(value / weights[1, 2][0], 1, 6,
                                       'mode %s, %s %s' % (mode, beam, decays))
        # the two orders are two processes for these momenta
        self.assertNotAlmostEqual(self.reference_me(1, (1, 2), momenta) /
                                  self.reference_me(1, (2, 1), momenta), 1, 1)

    def test_helicity(self):
        """The z decays to a left-handed d (u) in 97% (85%) of the cases,
        whatever the other z does. The helicities are those of the legs in the
        order of the momenta."""
        left = {1: 0.97, 2: 0.85}
        for decays in self.decays:
            (maximum,), = self.driver(1, 2, decays, option=500)
            helicities = self.driver(2, 2, decays, number=1000,
                                     option=maximum)[7::8]
            self.assertEqual(len(helicities), 1000)
            for quark, slot in zip(decays, (2, 4)):
                found = [hel[slot] for hel in helicities].count(-1) / 1000.
                self.assertAlmostEqual(found, left[quark], delta=0.05,
                                       msg='%s leg %i' % (decays, slot + 1))

    def test_decayed_events(self):
        """The events are written with a quark and its antiquark in each z"""
        events = list(lhe_parser.EventFile(pjoin(self.dir,
                                                 'events_decayed.lhe.gz')))
        self.assertEqual(len(events), 4)
        for event in events:
            for z in [p for p in event if p.pid == 23]:
                pids = [p.pid for p in event if p.mother1 is z]
                self.assertIn(sorted(pids), ([-1, 1], [-2, 2]))

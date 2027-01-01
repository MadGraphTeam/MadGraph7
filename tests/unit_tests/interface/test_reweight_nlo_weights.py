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
"""Ingredients of the NLO-accurate reweighting of aMC@NLO samples.

* The soft counter-terms are eikonal sums of colour-linked Borns, rescaled
  with the ratio of those sums. ReweightInterface.get_soft_direction gives the
  direction of the soft FKS parton for their eikonal factors: its direction in
  the real-emission kinematics, in the frame of the Born momenta.
* aMC@NLO evaluates its matrix elements with zero width for the external
  particles, while the banner keeps the param_card as given:
  ReweightInterface.get_amcatnlo_param_card restores the card it really used.
* The reweighting runs in several processes that all rewrite the same
  rw_me/Cards/param_card.dat: ReweightInterface.write_card_atomically.
* Without 'change mode' in the card, an NLO sample gets the NLO weight, and
  events generated at LO (aMC@LO) the LO one.
"""

from __future__ import absolute_import
import copy
import logging
import math
import os
import shutil
import tempfile
import threading
import unittest
from unittest import mock

import madgraph
import madgraph.various.lhe_parser as lhe_parser
import madgraph.models.check_param_card as check_param_card
import madgraph.interface.reweight_interface as reweight_interface

pjoin = os.path.join
_input = pjoin(madgraph.MG5DIR, 'tests', 'input_files')


def _soft_counterterms(nevents=50):
    """(nloweight, contribution) for the soft counter-terms of the first
    events of an aMC@NLO p p > t t~ [QCD] sample"""
    out = []
    for i, event in enumerate(lhe_parser.EventFile(pjoin(_input, 'ttbar_nlo.lhe.gz'))):
        if i >= nevents:
            break
        event.parse_reweight()
        nlo = event.parse_nlo_weight()
        for cevent in nlo.cevents:
            if len(cevent) == cevent.wgts[0].nexternal:
                continue
            for w in cevent.wgts:
                if w.type in (4, 8):
                    out.append((nlo, w))
    return out


def _config(nlo, w, n):
    size = w.nexternal
    return [list(p.get_tuple()) for p in nlo.momenta[size * (n - 1): size * n]]


def _boost_to_cm(moms):
    P = [moms[0][i] + moms[1][i] for i in range(4)]
    b = [-P[i + 1] / P[0] for i in range(3)]
    b2 = sum(x * x for x in b)
    g = 1 / math.sqrt(1 - b2)
    out = []
    for p in moms:
        bp = sum(b[i] * p[i + 1] for i in range(3))
        out.append([g * (p[0] + bp)] + [p[i + 1] + (g - 1) / b2 * bp * b[i] + g * b[i] * p[0]
                                        for i in range(3)] if b2 else list(p))
    return out


def _boost(p, b):
    b2 = sum(x * x for x in b)
    if not b2:
        return list(p)
    g = 1 / math.sqrt(1 - b2)
    bp = sum(b[i] * p[i + 1] for i in range(3))
    return [g * (p[0] + bp)] + [p[i + 1] + (g - 1) / b2 * bp * b[i] + g * b[i] * p[0]
                                for i in range(3)]


class TestSoftDirection(unittest.TestCase):
    """the direction of the soft parton of a soft counter-term"""

    def setUp(self):
        self.contribs = _soft_counterterms()
        self.assertTrue(self.contribs)

    def test_direction(self):
        """light-like, of unit energy in the partonic centre-of-mass frame of
        the Born, along the soft parton of the real emission (initial-state
        j_fks), or at the FKS angle y_ij from the Born j_fks (final-state
        j_fks)"""

        get = reweight_interface.ReweightInterface.get_soft_direction
        cos = lambda a, b: sum(a[m] * b[m] for m in (1, 2, 3)) / \
              math.sqrt(sum(x * x for x in a[1:]) * sum(x * x for x in b[1:]))
        nfinal = 0
        for nlo, w in self.contribs:
            i_fks, j_fks = [k - 1 for k in w.to_merge_pdg]
            k, reason = get(nlo, w)
            self.assertIsNone(reason)
            self.assertAlmostEqual(k[0]**2 - sum(x * x for x in k[1:]), 0,
                                   delta=1e-12 * k[0]**2)
            # the Born in its rest frame, and k with it
            born = _config(nlo, w, w.born_related)
            sign = 1 if j_fks >= 2 else -1
            born[j_fks] = [born[j_fks][mu] + sign * born[i_fks][mu] for mu in range(4)]
            P = [born[0][mu] + born[1][mu] for mu in range(4)]
            b = [-P[i + 1] / P[0] for i in range(3)]
            k = _boost(k, b)
            self.assertAlmostEqual(k[0], 1, delta=1e-12)
            real = _boost_to_cm(_config(nlo, w, w.real_related))
            if j_fks < 2:
                self.assertAlmostEqual(cos(k, real[i_fks]), 1, delta=1e-9)
            else:
                nfinal += 1
                self.assertAlmostEqual(cos(k, _boost(born[j_fks], b)),
                                       cos(real[i_fks], real[j_fks]), delta=1e-9)
        self.assertTrue(nfinal)

    def test_key_follows_the_flavours(self):
        """two contributions sharing their kinematics but not their flavours
        (several IPROC of one event) get distinct keys, the same direction"""

        rw = reweight_interface.ReweightInterface
        swap = {1: 3, 3: 1, 2: 4, 4: 2}
        nlo, w = [(nlo, w) for nlo, w in self.contribs
                  if any(abs(p) in swap for p in w.pdgs)][0]
        other = copy.copy(w)
        other.pdgs = [swap[abs(p)] * (1 if p > 0 else -1) if abs(p) in swap else p
                      for p in w.pdgs]
        self.assertNotEqual(other.pdgs, list(w.pdgs))
        self.assertNotEqual(rw.soft_limit_key(w), rw.soft_limit_key(other))
        self.assertEqual(rw.soft_limit_key(w), rw.soft_limit_key(copy.copy(w)))
        self.assertEqual(rw.get_soft_direction(nlo, other),
                         rw.get_soft_direction(nlo, w))

    def test_not_built(self):
        """no direction for an initial-state FKS parton: the reason is given,
        for the log"""

        get = reweight_interface.ReweightInterface.get_soft_direction
        nlo, w = self.contribs[0]
        bad = copy.copy(w)
        bad.to_merge_pdg = [1, w.to_merge_pdg[1]]
        k, reason = get(nlo, bad)
        self.assertIsNone(k)
        self.assertTrue(reason)

    def test_fallback_is_reported(self):
        """a soft counter-term that follows the Born is logged: warned once
        per reason, then counted"""

        rw = reweight_interface.ReweightInterface.__new__(reweight_interface.ReweightInterface)
        rw.exitted = True
        logger = logging.getLogger('decay.stdout')
        with self.assertLogs(logger, level='WARNING') as logs:
            rw.report_soft_fallback('no colour-linked Borns')
            rw.report_soft_fallback('no colour-linked Borns')
            rw.report_soft_fallback('not a 2 > n process')
            rw.log_soft_fallbacks()
        self.assertEqual(len(logs.output), 3)
        self.assertIn('3 soft counterterm(s)', logs.output[-1])
        self.assertIn('no colour-linked Borns: 2', logs.output[-1])
        self.assertFalse(rw.soft_fallbacks)


class TestAmcatnloParamCard(unittest.TestCase):
    """the widths aMC@NLO evaluated its matrix elements with"""

    card = """
BLOCK MASS
    6 1.730000e+02 # mt
   24 8.041900e+01 # mw
BLOCK SMINPUTS
    3 1.180000e-01 # as
DECAY  6 1.508336e+00 # wt
DECAY 23 2.441404e+00 # wz
DECAY 24 2.047600e+00 # ww
"""

    class Particle(dict):
        pass

    class Model(object):
        def get_particle(self, pdg):
            colour = {6: 3, 24: 1, 21: 8}[abs(pdg)]
            return TestAmcatnloParamCard.Particle(color=colour)

    def interface(self, characteristics=None, sample=True):
        rw = reweight_interface.ReweightInterface.__new__(reweight_interface.ReweightInterface)
        rw.exitted = True      # nothing to clean at deletion
        rw.amcatnlo_sample = sample
        rw.flag_density_matrix = False
        rw.mother = type('Mother', (), {'proc_characteristics': characteristics})() \
                                                         if characteristics is not None else None
        rw.model = self.Model()
        # g g > t t~ w+ w- and its real emission: tags as id_to_path stores them
        rw.id_to_path = {((21, 21), (-24, -6, 6, 24)): None,
                         (((21, 21), (-24, -6, 6, 21, 24)), 'V'): None}
        return rw

    def width(self, card, pdg):
        return card['decay'].get((pdg,)).value

    def test_mixed_expansion(self):
        """the default (nlo_mixed_expansion): every external particle; the
        copy keeps all the parameters, the input card is untouched"""
        card = check_param_card.ParamCard(self.card.splitlines())
        out = self.interface().get_amcatnlo_param_card(card)
        self.assertIsNot(out, card)
        self.assertEqual(self.width(out, 6), 0)
        self.assertEqual(self.width(out, 24), 0)
        self.assertEqual(self.width(out, 23), 2.441404)     # not external
        self.assertEqual(self.width(card, 6), 1.508336)
        self.assertEqual(sum(len(out[b]) for b in out), sum(len(card[b]) for b in card))
        self.assertEqual(out['mass'].get((6,)).value, 173.)

    def test_qcd_expansion(self):
        """without nlo_mixed_expansion: the coloured external particles only"""
        card = check_param_card.ParamCard(self.card.splitlines())
        out = self.interface({'nlo_mixed_expansion': False}).get_amcatnlo_param_card(card)
        self.assertEqual(self.width(out, 6), 0)
        self.assertEqual(self.width(out, 24), 2.0476)

    def test_not_amcatnlo(self):
        """a LO sample keeps its card"""
        card = check_param_card.ParamCard(self.card.splitlines())
        self.assertIs(self.interface(sample=False).get_amcatnlo_param_card(card), card)


class TestWriteCardAtomically(unittest.TestCase):
    """a reader never sees the param_card half written"""

    def test_concurrent_reads(self):
        tmpdir = tempfile.mkdtemp(prefix='rwgt_card')
        try:
            path = os.path.join(tmpdir, 'param_card.dat')
            text = TestAmcatnloParamCard.card * 2000      # ~0.5 MB
            write = reweight_interface.ReweightInterface.write_card_atomically
            write(path, text)
            stop = threading.Event()
            def writer():
                while not stop.is_set():
                    write(path, text)
            thread = threading.Thread(target=writer)
            thread.start()
            try:
                for _ in range(300):
                    self.assertEqual(open(path).read(), text)
            finally:
                stop.set()
                thread.join()
            self.assertEqual(os.listdir(tmpdir), ['param_card.dat'])
        finally:
            shutil.rmtree(tmpdir)


class TestVirtualScale(unittest.TestCase):
    """The virtual's smatrixhel takes mu^2 (the reweighter passes Q_ES^2) and
    must hand it unchanged to <prefix>GET_ME, whose UPDATE_AS_PARAM2 sets
    MU_R = sqrt(SCALE2). The dispatcher used to pass DSQRT(SCALES2): the
    virtual then ran at sqrt(mu) and its parameter dependence (here the EFT
    counter-term logs) was wrong."""

    class FakeModel(dict):
        def get(self, key, default=None):
            return dict.get(self, key, default)

    def test_dispatcher_passes_the_squared_scale(self):
        import madgraph.loop.loop_exporters as loop_exporters
        tmpdir = tempfile.mkdtemp(prefix='rwgt_virt')
        try:
            os.mkdir(os.path.join(tmpdir, 'SubProcesses'))
            exporter = loop_exporters.LoopProcessExporterFortranSA.__new__(
                                    loop_exporters.LoopProcessExporterFortranSA)
            exporter.dir_path = tmpdir
            exporter.opt = {'output_options': {}}
            exporter.density_prefixes = set()
            exporter.model = self.FakeModel({'parameters': {('external',): []},
                                             'running_elements': [],
                                             'merged_particles': {}})
            exporter.prefix_info = {((2, -2, 6, -6), 1): ['ML5_0_', 'tag', 16, 4]}
            exporter.write_f2py_splitter()
            text = open(os.path.join(tmpdir, 'SubProcesses', 'all_matrix.f')).read()
            self.assertIn('CALL ML5_0_GET_ME(P, ALPHAS, SCALES2, NHEL', text)
            self.assertNotIn('SQRT(SCALES2)', text.upper())
            get_me = open(os.path.join(exporter.template_dir, os.pardir,
                                       'loop_optimized', 'check_py.f.inc')).read()
            self.assertIn('UPDATE_AS_PARAM2(SCALE2, ALPHAS)', get_me)
        finally:
            shutil.rmtree(tmpdir)


class TestModeOfTheWeights(unittest.TestCase):
    """The weights computed with each 'change mode' of the reweight_card"""

    def weights(self, mode, nlo_sample=True):
        """(names of the weights, whether the virtual is generated)"""

        rw = reweight_interface.ReweightInterface.__new__(reweight_interface.ReweightInterface)
        rw.exitted = True # no summary when the object is deleted
        rw.multicore = False
        rw.inc_sudakov = False
        rw.dedicated_path = {}
        rw.second_model = rw.second_process = None
        rw.has_nlo = False
        rw.rwgt_mode = mode
        with mock.patch.multiple(rw,
                load_interface_model=mock.Mock(return_value=(None, {}, None)),
                create_standalone_tree_directory=mock.Mock(return_value=nlo_sample),
                create_standalone_virt_directory=mock.DEFAULT) as mocks:
            rw.create_standalone_directory()
        self.assertEqual(rw.has_nlo, nlo_sample)
        return (rw.get_weight_names(),
                mocks['create_standalone_virt_directory'].called)

    def test_modes(self):
        """the default ('') is NLO for an NLO sample"""

        self.assertEqual(self.weights(''), (['_nlo'], True))
        self.assertEqual(self.weights('', nlo_sample=False), ([''], False))
        self.assertEqual(self.weights('NLO'), (['_nlo'], True))
        self.assertEqual(self.weights('LO+NLO'), (['_lo', '_nlo'], True))
        self.assertEqual(self.weights('LO'), ([''], False))

    def default_mode(self, only_born):
        """the mode after reading a few events of the sample, `only_born` with
        their Born contributions only, as the ones of aMC@LO"""

        lhe = lhe_parser.EventFile(pjoin(_input, 'ttbar_nlo.lhe.gz'))
        lhe.parsing = False
        with tempfile.TemporaryDirectory(prefix='mg7_rwgt_mode_') as tmpdir:
            path = pjoin(tmpdir, 'events.lhe')
            nb_event = 0
            with open(path, 'w') as fsock:
                fsock.write(lhe.banner)
                for event in lhe:
                    lines = [line for line in event if len(line.split()) <= 16
                             or not only_born
                             or lhe_parser.OneNLOWeight(
                                 lhe_parser._fortran_reals(line)).type == 2]
                    if not any(len(line.split()) > 16 for line in lines):
                        continue # no Born contribution
                    fsock.write(''.join(lines))
                    nb_event += 1
                    if nb_event == 5:
                        break
                fsock.write('</LesHouchesEvents>\n')
            lhe.close()
            self.assertEqual(nb_event, 5)
            rw = reweight_interface.ReweightInterface(path)
            rw.exitted = True
            rw.lhe_input.close()
            self.assertEqual(rw.rwgt_mode_from_sample, only_born)
            return rw.rwgt_mode

    def test_events_generated_at_lo(self):
        """the change of the virtual is not for the events of aMC@LO, although
        their process is an NLO one"""

        self.assertEqual(self.default_mode(only_born=False), '')
        self.assertEqual(self.default_mode(only_born=True), 'LO')

    def use_directory(self, rwgt_dir, lo_sample, card=None):
        """the mode of a reweighting with 'change rwgt_dir', of an LO or NLO
        sample, with 'change mode <card>'; the matrix elements are generated
        if they are not there, and the directory is saved at the end"""

        rw = reweight_interface.ReweightInterface()
        rw.exitted = True
        rw.mother = mock.Mock(options={})
        rw.banner = mock.Mock(**{'get_detail.return_value': True})
        rw.rwgt_dir = rwgt_dir
        rw.id_to_path, rw.processes, rw.second_process = {}, [], None
        rw.nb_library = 1
        rw.options.update(rwgt_name=None, allow_missing_finalstate=False,
                          identical_particle_in_prod_and_decay='average')
        if lo_sample: # as do_import
            rw.rwgt_mode, rw.rwgt_mode_from_sample = 'LO', True
        if card:
            rw.do_change('mode %s' % card)
        with mock.patch.object(rw, '_get_revert_merged_for', return_value={}):
            if os.path.exists(pjoin(rwgt_dir, 'rw_me', 'rwgt.pkl')):
                rw.load_from_pickle()
            else:
                os.makedirs(pjoin(rwgt_dir, 'rw_me'))
                rw.has_nlo = True
                rw.rwgt_mode = rw.rwgt_mode or 'NLO'
                if 'NLO' in rw.rwgt_mode:
                    os.mkdir(pjoin(rwgt_dir, 'rw_mevirt'))
            rw.save_to_pickle()
        return rw.rwgt_mode

    def test_directory_shared_by_lo_and_nlo_samples(self):
        """the default of an LO sample is not the one of the next sample that
        uses the same rwgt_dir; the mode of a card is"""

        with tempfile.TemporaryDirectory(prefix='mg7_rwgt_dir_') as tmpdir:
            path = pjoin(tmpdir, 'nlo_first')
            self.assertEqual([self.use_directory(path, lo) for lo in
                              (False, True, False)], ['NLO', 'LO', 'NLO'])

            path = pjoin(tmpdir, 'card')
            self.assertEqual(self.use_directory(path, False, 'LO+NLO'), 'LO+NLO')
            self.assertEqual(self.use_directory(path, True), 'LO')
            self.assertEqual(self.use_directory(path, False), 'LO+NLO')
            self.assertEqual(self.use_directory(path, True, 'LO'), 'LO')
            self.assertEqual(self.use_directory(path, False), 'LO')

            # no virtual there: refused, and still usable for LO samples
            path = pjoin(tmpdir, 'lo_first')
            self.assertEqual(self.use_directory(path, True), 'LO')
            for card in (None, 'NLO'):
                with self.assertRaisesRegex(
                        reweight_interface.ReweightInterface.InvalidCmd, 'change rwgt_dir'):
                    self.use_directory(path, False, card)
            self.assertEqual(self.use_directory(path, False, 'LO'), 'LO')
            self.assertEqual(self.use_directory(path, True), 'LO')


if __name__ == '__main__':
    unittest.main()

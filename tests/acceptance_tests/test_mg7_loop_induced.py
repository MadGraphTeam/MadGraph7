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
"""The loop-induced matrix elements of `output mg7`, from MadLoop
(template_files/loop_worker) and pyAmpliCol (template_files/loop_pyamplicol).

The libraries of g g > h h are built and called directly, without madspace,
except for the gridpack tests.

Run locally with::

    ./tests/test_manager.py 'test_(madloop_worker|pyamplicol_loop)_.*' -pA -t0 -l INFO
"""

from __future__ import absolute_import

import ctypes
import glob
import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import unittest

import madgraph.interface.master_interface as MGCmd
import madgraph.mg7.bootstrap as bootstrap
from madgraph.various.banner import RunCardMG7
from tests.acceptance_tests.test_mg7_reproducibility import (
    _mg7_datadir_or_skip, _run)

pjoin = os.path.join

# umami.h
IN_MOMENTA, IN_ALPHA_S, IN_HELICITY_INDEX = 0, 1, 6
OUT_MATRIX_ELEMENT, OUT_HELICITY_INDEX = 0, 3
# the rows of loop_worker.h for the 4 helicities, 16 diagrams and 1 color flow
NEXTERNAL, NCOMB, NROW = 4, 4, 2 + 4 + 16 + 1
# |M|^2 of `output standalone_fortran` at sqrt(s) = 500 GeV, cos(theta) = 0.3,
# alpha_s = 0.118, with the default param_card of loop_sm
REFERENCE = 2.73038882658497491e-05


def hh_point(energy, cos_theta, mass=125.):
    k = math.sqrt(energy**2 / 4 - mass**2)
    kt, kz = k * math.sqrt(1 - cos_theta**2), k * cos_theta
    half = energy / 2
    return [[half, 0, 0, half], [half, 0, 0, -half],
            [half, kt, 0, kz], [half, -kt, 0, -kz]]


class LoopGridpackCheck(object):
    """For the tests of both providers, with the process in self.out_dir."""

    def check_single_helicities(self):
        """With IN_HELICITY_INDEX, |M|^2 of the helicities adds up to the sum,
        also if the points of a call have different helicities."""
        handle = ctypes.c_void_p()
        self.assertEqual(
            self.library.umami_initialize(ctypes.byref(handle), self.card.encode()), 0)
        self.addCleanup(self.library.umami_free, handle)
        points = [hh_point(300. + 100 * i, 0.1 * i) for i in range(NCOMB)]
        size = ctypes.c_size_t

        def evaluate(helicities=None, status=0):
            momenta = (ctypes.c_double * (4 * NEXTERNAL * NCOMB))(*[
                point[leg][mu] for mu in range(4) for leg in range(NEXTERNAL)
                for point in points])
            values = [momenta, (ctypes.c_double * NCOMB)(*[0.118] * NCOMB)]
            keys = [IN_MOMENTA, IN_ALPHA_S]
            if helicities is not None:
                values.append((ctypes.c_int * NCOMB)(*helicities))
                keys.append(IN_HELICITY_INDEX)
            result, chosen = (ctypes.c_double * NCOMB)(), (ctypes.c_int * NCOMB)()
            self.assertEqual(self.library.umami_matrix_element(
                handle, size(NCOMB), size(NCOMB), size(0), size(len(keys)),
                (ctypes.c_int * len(keys))(*keys),
                (ctypes.c_void_p * len(keys))(*[ctypes.addressof(v) for v in values]),
                size(2), (ctypes.c_int * 2)(OUT_MATRIX_ELEMENT, OUT_HELICITY_INDEX),
                (ctypes.c_void_p * 2)(ctypes.addressof(result), ctypes.addressof(chosen)),
            ), status)
            if helicities is not None and status == 0:
                self.assertEqual(list(chosen), helicities)
            return list(result)

        total = evaluate()
        single = [evaluate([helicity] * NCOMB) for helicity in range(NCOMB)]
        for point in range(NCOMB):
            self.assertAlmostEqual(
                sum(row[point] for row in single) / total[point], 1., 12)
            self.assertGreater(max(row[point] for row in single), 0)
        mixed = evaluate(list(range(NCOMB)))
        for point in range(NCOMB):
            self.assertAlmostEqual(mixed[point] / total[point],
                                   single[point][point] / total[point], 12)
        evaluate([NCOMB] * NCOMB, status=1)

    def check_gridpack(self):
        """A gridpack moved away from its process directory gives the cross
        section of g g > h h at 13 TeV with fixed scales."""
        datadir = _mg7_datadir_or_skip(self)
        env = dict(os.environ, LHAPDF_DATA_PATH=datadir)
        toml = pjoin(self.out_dir, 'Cards', 'run_card.toml')
        card = RunCardMG7(toml)
        for key, value in {
                'run.seed': 7, 'run.cpu_thread_pool_size': 2,
                'beam.pdf': 'NNPDF23_lo_as_0130_qed',
                'scale.fixed_ren_scale': True, 'scale.fixed_fact_scale': True,
                'madnis.enable': False, 'systematics.enable': False,
                'vegas.max_batch_size': 1000,
                'gridpack.save_gridpack': True, 'gridpack.run_mode': 'regular',
                'generation.events': 500}.items():
            card.set(key, value, user=True)
        card.write(toml)
        _run([sys.executable, pjoin(self.out_dir, 'bin', 'generate_events'), '-f'],
             self.out_dir, pjoin(self.tmp_dir, 'run.log'), env, 'run')
        run_dir, = glob.glob(pjoin(self.out_dir, 'Events', '*'))
        gridpack = pjoin(self.tmp_dir, 'moved')
        shutil.move(pjoin(run_dir, 'gridpack'), gridpack)
        # nothing of the process directory is needed
        hidden = self.out_dir + '_hidden'
        os.rename(self.out_dir, hidden)
        self.addCleanup(os.rename, hidden, self.out_dir)
        _run([sys.executable, pjoin(gridpack, 'bin', 'generate_events'),
              '--seed', '5', '--events', '500'],
             self.tmp_dir, pjoin(self.tmp_dir, 'gridpack.log'), env, 'gridpack')
        results = []
        for info in (pjoin(hidden, 'Events', os.path.basename(run_dir), 'info.json'),
                     glob.glob(pjoin(gridpack, 'Events', '*', 'info.json'))[0]):
            with open(info) as stream:
                results.append(json.load(stream)['process'])
        first, second = results
        self.assertGreaterEqual(second['count_unweighted'], 500)
        self.assertLess(abs(first['mean'] - second['mean']),
                        5 * math.hypot(first['error'], second['error']))


class MG7LoopWorkerTest(LoopGridpackCheck, unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not shutil.which('gfortran'):
            raise unittest.SkipTest('needs gfortran')
        cls.tmp_dir = tempfile.mkdtemp(prefix='acc_mg7_loop_')
        cls.addClassCleanup(shutil.rmtree, cls.tmp_dir, ignore_errors=True)
        out_dir = cls.out_dir = pjoin(cls.tmp_dir, 'PROC')
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        for line in ('set automatic_html_opening False --no_save',
                     'import model loop_sm', 'generate g g > h h [noborn=QCD]',
                     'output mg7 %s -f' % out_dir):
            interface.exec_cmd(line, errorhandling=False, precmd=True)
        proc_dir = pjoin(out_dir, 'MadLoop', 'SubProcesses')
        subprocess.run(['make', '-j2', '-f', 'makefile_workers'], cwd=proc_dir,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        cls.card = pjoin(out_dir, 'Cards', 'param_card.dat')
        cls.library = ctypes.CDLL(pjoin(proc_dir, 'P0_gg_hh', 'libmadloop_umami.so'))
        cls.library.umami_free.argtypes = [ctypes.c_void_p]

    def new_instance(self):
        handle = ctypes.c_void_p()
        self.assertEqual(
            self.library.umami_initialize(ctypes.byref(handle), self.card.encode()), 0)
        self.addCleanup(self.library.umami_free, handle)
        return handle

    def evaluate(self, instance, points):
        """The output row of each point, at alpha_s = 0.118."""
        count = len(points)
        momenta = (ctypes.c_double * (4 * NEXTERNAL * count))(*[
            point[leg][mu] for mu in range(4) for leg in range(NEXTERNAL)
            for point in points])
        alpha_s = (ctypes.c_double * count)(*[0.118] * count)
        rows = (ctypes.c_double * (NROW * count))()
        keys = (ctypes.c_int * 2)(IN_MOMENTA, IN_ALPHA_S)
        inputs = (ctypes.c_void_p * 2)(ctypes.addressof(momenta), ctypes.addressof(alpha_s))
        size = ctypes.c_size_t
        self.assertEqual(self.library.loop_evaluate_rows(
            instance, size(count), size(count), size(0), size(2), keys, inputs, rows), 0)
        return [rows[NROW * i:NROW * (i + 1)] for i in range(count)]

    @staticmethod
    def workers():
        """The pids of the worker processes of this process."""
        found = subprocess.run(['pgrep', '-P', str(os.getpid()), 'loop_worker'],
                               capture_output=True, text=True)
        return [int(pid) for pid in found.stdout.split()]

    def test_madloop_worker_matches_standalone(self):
        row, = self.evaluate(self.new_instance(), [hh_point(500., 0.3)])
        self.assertLess(row[0], 2)
        # averaged over the 4 helicities (MadLoop does the rest)
        self.assertAlmostEqual(sum(row[2:2 + NCOMB]) / 4 / REFERENCE, 1., 8)

    def test_madloop_worker_number_and_crashes(self):
        """The results depend neither on the number of workers nor on
        crashes."""
        points = [hh_point(260. + 7 * i, math.cos(0.1 + 0.03 * i)) for i in range(90)]
        first = self.new_instance()
        expected = self.evaluate(first, points)
        second = self.new_instance()
        self.assertEqual(self.evaluate(second, points[::-1]), expected[::-1])
        self.assertEqual(len(self.workers()), 2)
        for pid in self.workers():
            os.kill(pid, signal.SIGKILL)
        self.assertEqual(self.evaluate(first, points), expected)

    def test_madloop_worker_single_helicities(self):
        self.check_single_helicities()

    def test_madloop_worker_gridpack(self):
        self.check_gridpack()

    def test_madloop_worker_rejects_bad_points(self):
        bad = [[float('nan')] * 4] * NEXTERNAL
        rows = self.evaluate(self.new_instance(), [bad, hh_point(500., 0.3)])
        self.assertEqual(rows[0][0], 3)
        self.assertLess(rows[1][0], 2)


class MG7LoopPyAmplicolTest(LoopGridpackCheck, unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        if not bootstrap.pyamplicol_is_installed():
            raise unittest.SkipTest('needs pyamplicol')
        # (ensure_pyamplicol puts the installation of this checkout first)
        cls.addClassCleanup(sys.path.__setitem__, slice(None), list(sys.path))
        try:
            bootstrap.ensure_pyamplicol(interactive=False)
            bootstrap.check_pyamplicol_source_hash()
        except RuntimeError as error:
            raise unittest.SkipTest(str(error))
        cls.tmp_dir = tempfile.mkdtemp(prefix='acc_mg7_loop_')
        cls.addClassCleanup(shutil.rmtree, cls.tmp_dir, ignore_errors=True)
        out_dir = cls.out_dir = pjoin(cls.tmp_dir, 'PROC')
        interface = MGCmd.MasterCmd()
        interface.no_notification()
        for line in ('set automatic_html_opening False --no_save',
                     'import model loop_sm', 'generate g g > h h [noborn=QCD]',
                     'output mg7 %s --loop_provider=pyamplicol -f' % out_dir):
            interface.exec_cmd(line, errorhandling=False, precmd=True)
        proc_dir = pjoin(out_dir, 'SubProcesses')
        subprocess.run(['make', '-f', 'makefile_pyamplicol'], cwd=proc_dir,
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT)
        cls.card = pjoin(out_dir, 'Cards', 'param_card.dat')
        cls.library = ctypes.CDLL(pjoin(proc_dir, 'P0_gg_hh', 'libpyamplicol_umami.so'))
        cls.library.umami_free.argtypes = [ctypes.c_void_p]

    def evaluate(self, points, alpha_s=0.118, card=None):
        handle = ctypes.c_void_p()
        self.assertEqual(self.library.umami_initialize(
            ctypes.byref(handle), (card or self.card).encode()), 0)
        self.addCleanup(self.library.umami_free, handle)
        count = len(points)
        momenta = (ctypes.c_double * (4 * NEXTERNAL * count))(*[
            point[leg][mu] for mu in range(4) for leg in range(NEXTERNAL)
            for point in points])
        couplings = (ctypes.c_double * count)(*[alpha_s] * count)
        result = (ctypes.c_double * count)()
        keys = (ctypes.c_int * 2)(IN_MOMENTA, IN_ALPHA_S)
        inputs = (ctypes.c_void_p * 2)(ctypes.addressof(momenta), ctypes.addressof(couplings))
        out_keys = (ctypes.c_int * 1)(OUT_MATRIX_ELEMENT)
        outputs = (ctypes.c_void_p * 1)(ctypes.addressof(result))
        size = ctypes.c_size_t
        self.assertEqual(self.library.umami_matrix_element(
            handle, size(count), size(count), size(0), size(2), keys, inputs,
            size(1), out_keys, outputs), 0)
        return list(result)

    def test_pyamplicol_loop_matches_madloop(self):
        point = hh_point(500., 0.3)
        self.assertAlmostEqual(self.evaluate([point])[0] / REFERENCE, 1., 5)
        # |M|^2 is proportional to alpha_s^2
        self.assertAlmostEqual(
            self.evaluate([point], 0.236)[0] / self.evaluate([point])[0], 4., 10)

    def test_pyamplicol_loop_reads_the_param_card(self):
        with open(self.card) as stream:
            text = stream.read()
        card = pjoin(self.tmp_dir, 'card.dat')
        changed, count = re.subn(r'(?m)^(\s+6\s+)1\.73\S+', r'\g<1>1.5d+02', text)
        self.assertEqual(count, 2)  # the mass and the Yukawa coupling
        with open(card, 'w') as stream:
            stream.write(changed)
        point = hh_point(500., 0.3)
        ratio = self.evaluate([point], card=card)[0] / self.evaluate([point])[0]
        self.assertGreater(abs(ratio - 1), 0.05)

    def test_pyamplicol_loop_single_helicities(self):
        self.check_single_helicities()

    def test_pyamplicol_loop_gridpack(self):
        self.check_gridpack()

    def test_pyamplicol_loop_rejects_bad_points(self):
        good = hh_point(500., 0.3)
        bad = [[float('nan')] * 4] * NEXTERNAL
        values = self.evaluate([good, bad, good])
        self.assertEqual(values[1], 0)
        self.assertEqual(values[0], values[2])
        self.assertAlmostEqual(values[0] / REFERENCE, 1., 5)

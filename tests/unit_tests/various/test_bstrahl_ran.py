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
"""bstrahl_ran (Template/Common/Source/PDF/sample_bstrahl.f), the generator of
the beamstrahlung split in madevent, against an exact-integer MRG32k3a.

The Fortran is MRG32k3a in its double-precision form, seeded from the RANMAR
seeds (ij, kl) of the job. A wrong constant or reduction step would still
compile and run, and only bias the x_BS distribution, so the stream is
compared bit for bit with the integer recurrence of L'Ecuyer, Oper. Res. 47
(1999) 159, which is itself checked against the RngStreams reference value."""
from __future__ import absolute_import
import os
import shutil
import struct
import subprocess
import tempfile
import unittest

import madgraph.various.misc as misc
from madgraph import MG5DIR

pjoin = os.path.join
SOURCE = pjoin(MG5DIR, 'Template', 'Common', 'Source', 'PDF',
               'sample_bstrahl.f')

M1 = 4294967087
M2 = 4294944443
NORM = 2.328306549295727688e-10
NDRAW = 1000


def _mrg32k3a(state, n):
    """n deviates of MRG32k3a from the state (s10, s11, s12, s20, s21, s22),
    in integers, and the deviate as bstrahl_ran forms it in double."""
    s10, s11, s12, s20, s21, s22 = state
    out = []
    for _ in range(n):
        p1 = (1403580 * s11 - 810728 * s10) % M1
        s10, s11, s12 = s11, s12, p1
        p2 = (527612 * s22 - 1370589 * s20) % M2
        s20, s21, s22 = s21, s22, p2
        out.append(float(p1 - p2 + M1 if p1 <= p2 else p1 - p2) * NORM)
    return out


def _reference(ij, kl, n):
    """What bstrahl_ran returns for the RANMAR seeds (ij, kl): Park-Miller
    (48271) spreads the pair over the six state words, after 4 discarded
    steps, and 16 MRG32k3a steps mix them before the first deviate."""
    seed = ij * 30082 + kl + 1
    for _ in range(4):
        seed = 48271 * seed % 2147483647
    state = []
    for _ in range(6):
        seed = 48271 * seed % 2147483647
        state.append(seed)
    s10, s11, s12, s20, s21, s22 = state
    for _ in range(16):
        p1 = (1403580 * s11 - 810728 * s10) % M1
        s10, s11, s12 = s11, s12, p1
        p2 = (527612 * s22 - 1370589 * s20) % M2
        s20, s21, s22 = s21, s22, p2
    return _mrg32k3a((s10, s11, s12, s20, s21, s22), n)


DRIVER = """      program driver
      implicit none
      integer ij_job, kl_job, ijkl_job_set
      common /ranmar_job_seed/ ij_job, kl_job, ijkl_job_set
      double precision bstrahl_ran
      external bstrahl_ran
      integer i
      read(*,*) ij_job, kl_job, ijkl_job_set
      do i = 1, %d
        write(*,'(i20)') transfer(bstrahl_ran(), 0_8)
      enddo
      end
""" % NDRAW


class TestBstrahlRan(unittest.TestCase):

    def test_reference_stream(self):
        """The integer recurrence gives the RngStreams reference value: first
        deviate 0.1270111220 from the state 12345 in all six words."""
        self.assertAlmostEqual(_mrg32k3a((12345,) * 6, 1)[0],
                               0.1270111220, 10)

    def test_function_is_in_source(self):
        """The extraction below finds the function, and nothing else."""
        body = self._function()
        self.assertTrue(body.lstrip().startswith(
            'double precision function bstrahl_ran()'))
        self.assertEqual(body.count('function'), 1)

    @unittest.skipIf(misc.which('gfortran') is None, 'gfortran not available')
    def test_fortran_stream(self):
        """bstrahl_ran is bit-identical to the integer MRG32k3a, for the
        default RANMAR seeds, the corners of their range and a job's seeds,
        and falls back on the default seeds before ntuple has set them."""
        cases = [((1802, 9373), 1), ((1802, 9373), 0), ((1, 1), 1),
                 ((31328, 30081), 1), ((4711, 12345), 1)]
        path = tempfile.mkdtemp(prefix='test_bstrahl_ran_')
        try:
            with open(pjoin(path, 'bstrahl_ran.f'), 'w') as fsock:
                fsock.write(self._function())
            with open(pjoin(path, 'driver.f'), 'w') as fsock:
                fsock.write(DRIVER)
            subprocess.check_output(
                ['gfortran', '-O', '-ffixed-line-length-132', '-o', 'driver',
                 'bstrahl_ran.f', 'driver.f'],
                cwd=path, stderr=subprocess.STDOUT)
            for (ij, kl), seeded in cases:
                proc = subprocess.run(
                    [pjoin(path, 'driver')], cwd=path,
                    input=('%d %d %d\n' % (ij, kl, seeded)).encode(),
                    stdout=subprocess.PIPE, check=True)
                got = [struct.unpack('<d', struct.pack('<q', int(word)))[0]
                       for word in proc.stdout.split()]
                exp = _reference(ij, kl, NDRAW) if seeded else \
                    _reference(1802, 9373, NDRAW)
                self.assertEqual(len(got), NDRAW)
                for i, (g, e) in enumerate(zip(got, exp)):
                    self.assertEqual(g, e, 'ij=%d kl=%d set=%d, draw %d'
                                     % (ij, kl, seeded, i))
                    self.assertTrue(0. < g < 1.)
        finally:
            shutil.rmtree(path)

    @staticmethod
    def _function():
        """bstrahl_ran, cut out of sample_bstrahl.f so that it compiles alone
        (the rest of the file needs the eepdf library)."""
        text = open(SOURCE).read()
        start = text.index('      double precision function bstrahl_ran()')
        end = text.index('\n      end\n', start) + len('\n      end\n')
        return text[start:end]


if __name__ == '__main__':
    unittest.main()

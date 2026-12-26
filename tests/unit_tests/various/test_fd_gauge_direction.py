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
"""The FD-gauge vector n of a line at rest (q_vec = 0), for which
n = (sgn q0, -q_vec/|q_vec|) is undefined, in every backend.

The FD projector depends on n only through n q/(n.q) and n/(n.q), so n and -n
are the same gauge, and the two possible choices at rest are
n ~ (1,0,0,-1) and n ~ (1,0,0,+1). Every backend has to use the same one, or
the amplitude of a single diagram (the multichannel weights) changes with
the backend, for example an s-channel propagator in the partonic CM frame.
The choice is n ~ (1,0,0,-1), the one of the original FD-gauge HELAS code
(define_gauge_dir and vxxxxx of arXiv:2203.10440) and of the external vector
at rest in vxxxxx. Fortran SIGN(-1.d0,q0) is +sign(q0), not -sign(q0), and
gives the other choice."""
from __future__ import absolute_import
import os
import random
import shutil
import subprocess
import tempfile
import unittest

import madgraph.various.misc as misc
from madgraph import MG5DIR

pjoin = os.path.join
TEMPLATES = pjoin(MG5DIR, 'aloha', 'template_files')

# (q0, mass) of the line at rest: both signs of the energy, massive or not
CASES = [(91.2, 91.2), (-91.2, 91.2), (250., 80.4), (-250., 80.4),
         (120., 0.), (-120., 0.)]


def _input_wavefunctions():
    """The off-shell wavefunction fed to the FD projector: momentum P (the
    projector uses q = -P) and five random complex components."""
    rng = random.Random(2203)
    out = []
    for q0, mass in CASES:
        w = [complex(rng.uniform(-1, 1), rng.uniform(-1, 1)) for _ in range(5)]
        out.append(([-q0, 0., 0., 0.], mass, w))
    return out


FORTRAN_DRIVER = """
      program test_fd_direction
      use aloha_object
      implicit none
      type(aloha) win, wout, vc
      double complex q(0:4)
      double precision n(0:4), p(0:3), m, x(15)
      integer i, j, ncase
      read(*,*) ncase
      do i = 1, ncase
        read(*,*) x
        win % P(0:3) = x(1:4)
        m = x(5)
        do j = 1, 5
          win % W(j) = dcmplx(x(4+2*j), x(5+2*j))
        enddo
        win % flv_index = 1
        q(0:3) = -win % P(0:3)
        q(4) = (0d0, 0d0)
        call define_gauge_dir(q, n)
        write(*,'(A,4(1X,ES24.16))') 'N', (n(j), j = 0, 3)
        call multiply_propagator_factor(win, m, wout)
        write(*,'(A,10(1X,ES24.16))') 'W',
     &     (dble(wout % W(j)), dimag(wout % W(j)), j = 1, 5)
      enddo
c     the longitudinal FD polarisation of an external vector at rest is
c     -m n/(n.p): it gives the direction of n of vxxxxx
      p(0:3) = (/ 91.2d0, 0d0, 0d0, 0d0 /)
      call vxxxxx(p, 91.2d0, 0, 1, vc)
      write(*,'(A,4(1X,ES24.16))') 'V', (dble(vc % W(j)), j = 1, 4)
      end
"""

CPP_DRIVER = """
#include <complex>
#include <cstdio>
#include "aloha_aux_functions.h"
int main() {
  int ncase;
  if (std::scanf("%d", &ncase) != 1) return 1;
  for (int i = 0; i < ncase; ++i) {
    double x[15];
    for (int j = 0; j < 15; ++j)
      if (std::scanf("%lf", &x[j]) != 1) return 1;
    ALOHAOBJ win, wout;
    for (int j = 0; j < 4; ++j) win.p[j] = x[j];
    for (int j = 0; j < 5; ++j)
      win.W[j] = std::complex<double>(x[5 + 2 * j], x[6 + 2 * j]);
    std::complex<double> q[5];
    double n[5];
    for (int j = 0; j < 4; ++j) q[j] = -win.p[j];
    q[4] = 0.;
    define_gauge_dir(q, n);
    std::printf("N %.16e %.16e %.16e %.16e\\n", n[0], n[1], n[2], n[3]);
    multiply_propagator_factor(win, std::complex<double>(x[4], 0.), wout);
    std::printf("W");
    for (int j = 0; j < 5; ++j)
      std::printf(" %.16e %.16e", wout.W[j].real(), wout.W[j].imag());
    std::printf("\\n");
  }
  return 0;
}
"""


def _driver_input():
    lines = ['%d' % len(CASES)]
    for p, mass, w in _input_wavefunctions():
        vals = list(p) + [mass] + [c for z in w for c in (z.real, z.imag)]
        lines.append(' '.join('%.17e' % v for v in vals))
    return '\n'.join(lines) + '\n'


def _parse(out):
    """N lines -> list of n, W lines -> list of the five complex components,
    V lines -> list of the vxxxxx vector components."""
    res = {'N': [], 'W': [], 'V': []}
    for line in out.splitlines():
        tok = line.split()
        if not tok or tok[0] not in res:
            continue
        vals = [float(v.replace('D', 'E')) for v in tok[1:]]
        if tok[0] == 'W':
            vals = [complex(vals[2 * j], vals[2 * j + 1]) for j in range(5)]
        res[tok[0]].append(vals)
    return res


def _python_results():
    import aloha.template_files.wavefunctions as wf
    res = {'N': [], 'W': [], 'V': []}
    for p, mass, w in _input_wavefunctions():
        res['N'].append(wf.define_gauge_dir(
            [complex(-x, 0.) for x in p] + [0j])[:4])
        win = wf.WaveFunction(size=7)
        win.momenta = list(p)
        for j in range(5):
            win[j + 2] = w[j]
        res['W'].append(list(wf.multiply_propagator_factor(win, mass)[2:7]))
    vc = wf.vfdxxxx([91.2, 0., 0., 0.], 91.2, 0, 1)
    res['V'].append([vc[j].real for j in range(2, 6)])
    return res


MODEL_OBJECT_STUB = """      MODULE MODEL_OBJECT
      TYPE COUPPTR
        SEQUENCE
        DOUBLE COMPLEX, POINTER :: P
      END TYPE COUPPTR
      TYPE FLV_COUPLING
        SEQUENCE
        INTEGER :: PARTNER(0)
        INTEGER :: PARTNER2(0)
        TYPE(COUPPTR) :: VAL(0)
      END TYPE FLV_COUPLING
      END MODULE MODEL_OBJECT
"""


class TestFDGaugeDirectionAtRest(unittest.TestCase):
    """n ~ (1,0,0,-1) for a line at rest, in every backend."""

    def check_backend(self, res, name):
        self.assertEqual(len(res['N']), len(CASES), name)
        for (q0, mass), n in zip(CASES, res['N']):
            sgn = 1. if q0 >= 0 else -1.
            self.assertEqual(list(n), [sgn, 0., 0., -sgn],
                             '%s: n for q0 = %s' % (name, q0))
        # external vector at rest: -m n/(n.p) ~ (-1,0,0,1), the same direction
        for v in res['V']:
            self.assertAlmostEqual(v[3], -v[0], 12, name)
            self.assertNotEqual(v[0], 0., name)

    def test_python(self):
        self.check_backend(_python_results(), 'python')

    @unittest.skipIf(misc.which('gfortran') is None, 'gfortran not available')
    def test_fortran(self):
        # aloha_functions_fd.f uses MODEL_OBJECT, which an output writes in
        # Source/MODEL/flavor_couplings.f: the same, for a model without
        # flavour couplings
        res = self.run_compiled(
            {'aloha_functions_fd.f': pjoin(TEMPLATES, 'aloha_functions_fd.f')},
            'driver.f', FORTRAN_DRIVER,
            ['gfortran', '-O', '-ffixed-line-length-132', '-o', 'driver',
             'model_object.f', 'aloha_functions_fd.f', 'driver.f'],
            extra={'model_object.f': MODEL_OBJECT_STUB})
        self.check_backend(res, 'fortran')
        self.compare_projection(res, 'fortran')

    @unittest.skipIf(misc.which('c++') is None, 'c++ not available')
    def test_cpp(self):
        res = self.run_compiled(
            {'aloha_aux_functions.cc':
                 pjoin(TEMPLATES, 'aloha_aux_functions.fd_cc'),
             'aloha_aux_functions.h':
                 pjoin(TEMPLATES, 'aloha_aux_functions.fd_h')},
            'driver.cc', CPP_DRIVER,
            ['c++', '-std=c++11', '-O', '-o', 'driver',
             'aloha_aux_functions.cc', 'driver.cc'])
        self.check_backend(res, 'c++')
        self.compare_projection(res, 'c++')

    def test_madmatrix(self):
        """helas_fd.h (not compiled here): the fallback is n[3] = -sgn(q0),
        with sgn(q0) = +1 for q0 >= 0, in the scalar and the SIMD branch."""
        text = open(pjoin(TEMPLATES, 'madmatrix', 'helas_fd.h')).read()
        body = text[text.index('define_gauge_dir( const cxtype_amp_sv q[5]'):]
        body = body[:body.index('calculate_propagator_factor')]
        self.assertEqual(body.count(
            'n[0] = fpternary( q[0].real() >= 0.f , one , -one'), 3)
        self.assertEqual(body.count(
            'fpternary( q[0].real() >= 0.f , -one , one)'), 2)

    def compare_projection(self, res, name):
        """The FD projector of a line at rest is the same as in python."""
        ref = _python_results()['W']
        self.assertEqual(len(res['W']), len(ref), name)
        for case, got, exp in zip(CASES, res['W'], ref):
            scale = max(abs(z) for z in exp)
            for j in range(5):
                self.assertAlmostEqual(
                    abs(got[j] - exp[j]) / scale, 0., 12,
                    '%s vs python, %s, component %d' % (name, case, j))

    def run_compiled(self, sources, driver_name, driver, command, extra={}):
        path = tempfile.mkdtemp(prefix='test_fd_direction_')
        try:
            for target, source in sources.items():
                shutil.copy(source, pjoin(path, target))
            for target, text in extra.items():
                with open(pjoin(path, target), 'w') as fsock:
                    fsock.write(text)
            with open(pjoin(path, driver_name), 'w') as fsock:
                fsock.write(driver)
            subprocess.check_output(command, cwd=path,
                                    stderr=subprocess.STDOUT)
            proc = subprocess.run([pjoin(path, 'driver')], cwd=path,
                                  input=_driver_input().encode(),
                                  stdout=subprocess.PIPE, check=True)
        finally:
            shutil.rmtree(path)
        return _parse(proc.stdout.decode())


if __name__ == '__main__':
    unittest.main()

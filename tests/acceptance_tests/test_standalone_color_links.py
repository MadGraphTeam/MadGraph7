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
"""The colour-linked Borns of the standalone output (--color_links), with
which the NLO reweighting rescales the FKS soft counterterms.

With SET_EIKONAL(k, 1), smatrixhel returns S = sum_l E_l B_l, the colour-linked
Borns B_l = T_m.T_n B (C_m B / 2 for the self-link of a massive leg) of the
links l = (m, n) weighted with E_l = p_m.p_n / ((p_m.k)(p_n.k)). The soft
limit of the real emission is then |M_{n+1}|^2 -> -2 g_s^2 S / E_k^2, for every
direction k and every Born: this checks the colour-link matrices, the colour
basis of the JAMPs they are contracted with, and the normalisation, through
the dispatch of smatrixhel, for the plain and the split-orders templates."""

from __future__ import absolute_import

import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import unittest

import madgraph.interface.master_interface as cmd_interface

pjoin = os.path.join

SCRIPT = r'''
import sys, os, math, random
import numpy as np
sub = os.path.join(sys.argv[1], 'SubProcesses')
sys.path.insert(0, sub)
os.chdir(sub)
import all_matrix2py as m
m.initialise(os.path.join(sys.argv[1], 'Cards', 'param_card.dat'))
MT, AS = 173.0, 0.118

def boost(p, b):
    b2 = sum(x * x for x in b)
    if b2 == 0:
        return list(p)
    g = 1 / math.sqrt(1 - b2)
    bp = sum(b[i] * p[i + 1] for i in range(3))
    g2 = (g - 1) / b2
    return [g * (p[0] + bp)] + [p[i + 1] + g2 * bp * b[i] + g * b[i] * p[0]
                                for i in range(3)]

def born_point(sqrts):
    E = sqrts / 2
    q = math.sqrt(E * E - MT * MT)
    c = random.uniform(-1, 1)
    s = math.sqrt(1 - c * c)
    ph = random.uniform(0, 2 * math.pi)
    p3 = [E, q * s * math.cos(ph), q * s * math.sin(ph), q * c]
    return [[E, 0, 0, E], [E, 0, 0, -E], p3, [E] + [-x for x in p3[1:]]]

def soft_real(born, n, lam):
    """the Born plus a gluon of energy lam*sqrt(s) along n, the top pair
    taking the recoil"""
    e = lam * (born[0][0] + born[1][0])
    k = [e] + [e * x for x in n]
    Q = [born[2][i] + born[3][i] for i in range(4)]
    M2 = Q[0] ** 2 - sum(x * x for x in Q[1:])
    qnew = [-k[1], -k[2], Q[3]]
    Enew = math.sqrt(M2 + sum(x * x for x in qnew))
    fin = [boost(boost(p, [-Q[i + 1] / Q[0] for i in range(3)]),
                 [x / Enew for x in qnew]) for p in born[2:]]
    E, pz = Enew + k[0], Q[3] + k[3]
    return [[(E + pz) / 2, 0, 0, (E + pz) / 2],
            [(E - pz) / 2, 0, 0, -(E - pz) / 2]] + fin + [k]

def me(pdgs, p, k=None):
    P = np.array(p).T.copy(order='F')
    if k is not None:
        m.set_eikonal(np.array(k), 1)
    try:
        return m.smatrixhel(pdgs, -1, P, AS, 0., -1)
    finally:
        m.set_eikonal(np.zeros(4), 0)

random.seed(7)
for pdgs in ([21, 21, 6, -6], [2, -2, 6, -6], [1, -1, 6, -6]):
    for trial in range(3):
        born = born_point(random.uniform(400, 2000))
        c = random.uniform(-1, 1)
        s = math.sqrt(1 - c * c)
        ph = random.uniform(0, 2 * math.pi)
        n = [s * math.cos(ph), s * math.sin(ph), c]
        B = me(pdgs, born)
        ncall = m.get_eikonal_ncall()
        S = me(pdgs, born, [1.] + n)
        hooked = m.get_eikonal_ncall() - ncall
        real = soft_real(born, n, 1e-6)
        R = me(pdgs + [21], real)
        print('LIMIT %r %r %r %r %d' % (pdgs, B, S, R * real[-1][0] ** 2 / S,
                                        hooked))
        # switched off again: the Born
        print('BORN %r %r' % (B, me(pdgs, born)))
'''


class TestStandaloneColorLinks(unittest.TestCase):

    def setUp(self):
        self.cmd = cmd_interface.MasterCmd()
        self.cmd.no_notification()
        self.tmpdir = tempfile.mkdtemp(prefix='color_links_')

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def check_soft_limit(self, born, real, name):
        out = pjoin(self.tmpdir, name)
        self.cmd.exec_cmd('set automatic_html_opening False')
        self.cmd.exec_cmd('import model sm')
        self.cmd.exec_cmd('set group_subprocesses False')
        self.cmd.exec_cmd('generate %s --use_crossing=False' % born)
        self.cmd.exec_cmd('add process %s --use_crossing=False' % real)
        self.cmd.exec_cmd('output standalone_fortran %s -f --prefix=int '
                          '--color_links=4' % out)
        sub = pjoin(out, 'SubProcesses')
        # the Borns have the hook, the real emissions (5 legs) not
        for pdir in os.listdir(sub):
            if pdir.startswith('P'):
                text = open(pjoin(sub, pdir, 'matrix.f')).read()
                self.assertEqual('EIK_HOOK' in text,
                                 'PARAMETER (NEXTERNAL=4)' in text, pdir)
        build = subprocess.run(['make', 'f2py'], cwd=sub,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        self.assertEqual(build.returncode, 0, build.stdout[-3000:])
        script = pjoin(self.tmpdir, 'check_%s.py' % name)
        with open(script, 'w') as fsock:
            fsock.write(SCRIPT)
        output = subprocess.run([sys.executable, script, out],
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT).stdout.decode()
        limits = re.findall(r'^LIMIT \[(.*?)\] (\S+) (\S+) (\S+) (\d+)$',
                            output, re.M)
        self.assertEqual(len(limits), 9, output)
        two_gs2 = 2 * 4 * math.pi * 0.118
        for pdgs, B, S, ratio, hooked in limits:
            # every helicity went through the hook
            self.assertGreater(int(hooked), 0, output)
            # the eikonal sum is not the Born
            self.assertGreater(abs(float(S) / float(B) - 1), 1e-3, output)
            self.assertAlmostEqual(float(ratio) / -two_gs2, 1., delta=1e-5,
                                   msg='%s: %s' % (pdgs, output))
        for B, again in re.findall(r'^BORN (\S+) (\S+)$', output, re.M):
            self.assertEqual(float(B), float(again))

    def test_color_links_soft_limit(self):
        """the plain matrix element template"""
        self.check_soft_limit('p p > t t~', 'p p > t t~ g', 'plain')

    def test_color_links_soft_limit_split_orders(self):
        """the split-orders template, with the QCD x EW interference of
        q q~ > t t~, which vanishes at Born level by colour but not its
        colour-linked Borns"""
        self.check_soft_limit('p p > t t~ QCD^2<=4 QED^2<=4',
                              'p p > t t~ g QCD^2<=6 QED^2<=4', 'split')


if __name__ == '__main__':
    unittest.main()

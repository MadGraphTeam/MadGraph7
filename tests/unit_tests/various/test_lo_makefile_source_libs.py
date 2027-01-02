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
"""The LO SubProcesses makefile builds the Source libraries one sub-make at a
time under 'make -j'.

Its rules for libmodel, libgeneric, libpdf and libgammaUPC each start a make
in Source (or used to, in Source/MODEL and Source/PDF). When several were out
of date they ran together. Two 'treatcards param' then raced on
Source/param_card.inc.tmp (FileNotFoundError), and two 'ar' on lib/libmodel.a
("ranlib: ... file truncated"). MadSpin's decay generation hit this, because it
rewrites the cards before each compilation."""
from __future__ import absolute_import
import os
import shutil
import subprocess
import tempfile
import unittest

import madgraph.various.misc as misc
from madgraph import MG5DIR

pjoin = os.path.join

LIBS = ['libmodel', 'libgeneric', 'libpdf', 'libgammaUPC']

# A stand-in for every makefile the SubProcesses rules can enter. Each build
# takes a lock shared by all of them and holds it for a moment, so a second
# sub-make that starts meanwhile fails. Inside one sub-make the recipes run
# serially (.NOTPARALLEL), as the real Source makefile orders its own rules.
# The recipes are silent so that only a real clash prints the marker.
FAKE_MAKEFILE = """
.NOTPARALLEL:
all: %(libs)s
%(libdir)slib%%.a:
\t@mkdir $(LOCK) 2>/dev/null || (echo "CONCURRENT SOURCE BUILD: $@"; exit 1)
\t@sleep 0.3
\t@touch $@
\t@rmdir $(LOCK)
"""


@unittest.skipIf(misc.which('make') is None, 'make not available')
class TestLOSourceLibrariesSerialised(unittest.TestCase):

    def make_tree(self, path):
        """A process directory with the LO SubProcesses makefile and fake
        Source, Source/MODEL and Source/PDF makefiles."""
        for sub in ('Cards', 'lib', 'Source/MODEL', 'Source/PDF',
                    'SubProcesses/P1_test'):
            os.makedirs(pjoin(path, sub))
        for card in ('param_card.dat', 'run_card.dat'):
            open(pjoin(path, 'Cards', card), 'w').close()
        with open(pjoin(path, 'Source', 'make_opts'), 'w') as fsock:
            fsock.write('libext = a\n')
        libdirs = {'Source': '../lib/', 'Source/MODEL': '../../lib/',
                   'Source/PDF': '../../lib/'}
        for sub, libdir in libdirs.items():
            with open(pjoin(path, sub, 'makefile'), 'w') as fsock:
                fsock.write(FAKE_MAKEFILE % {
                    'libdir': libdir,
                    'libs': ' '.join('%s%s.a' % (libdir, l) for l in LIBS)})
        shutil.copy(pjoin(MG5DIR, 'Template', 'LO', 'SubProcesses', 'makefile'),
                    pjoin(path, 'SubProcesses', 'makefile'))
        os.symlink('../makefile', pjoin(path, 'SubProcesses', 'P1_test', 'makefile'))

    def test_one_source_make_at_a_time(self):
        """make -j8 of the four out-of-date libraries never has two sub-makes
        in Source at once, and builds them all."""
        path = tempfile.mkdtemp(prefix='test_lo_source_libs_')
        try:
            self.make_tree(path)
            env = dict(os.environ, LOCK=pjoin(path, 'source.lock'))
            env.pop('MAKEFLAGS', None)
            env.pop('MFLAGS', None)
            proc = subprocess.run(
                ['make', '-j8'] + ['../../lib/%s.a' % l for l in LIBS],
                cwd=pjoin(path, 'SubProcesses', 'P1_test'), env=env,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            out = proc.stdout.decode(errors='replace')
            self.assertNotIn('CONCURRENT SOURCE BUILD', out, out)
            self.assertEqual(proc.returncode, 0, out)
            for lib in LIBS:
                self.assertTrue(os.path.exists(pjoin(path, 'lib', lib + '.a')),
                                '%s not built:\n%s' % (lib, out))
        finally:
            shutil.rmtree(path)

    def test_no_rule_enters_a_source_subdirectory(self):
        """the SubProcesses rules go through Source/makefile, which orders
        MODEL before DHELAS and PDF; none starts a make in MODEL or PDF itself"""
        text = open(pjoin(MG5DIR, 'Template', 'LO', 'SubProcesses',
                          'makefile')).read()
        self.assertNotIn('cd ../../Source/MODEL', text)
        self.assertNotIn('cd ../../Source/PDF', text)


if __name__ == '__main__':
    unittest.main()

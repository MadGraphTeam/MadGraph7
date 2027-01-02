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

"""Channel weights (AMP2) of a madevent matrix element that also serves crossed
subprocesses. A photon and a Z exchanged in the t-channel share one integration
channel, crossed to the s-channel they are two: a channel without an AMP2 entry
is never selected, and its resonance never written in the events."""

from __future__ import absolute_import

import glob
import os
import re
import shutil
import tempfile
import unittest

import madgraph.interface.master_interface as Cmd

pjoin = os.path.join


def read_fortran(path):
    """The statements of a fixed-form file, continuation lines joined."""
    with open(path) as stream:
        text = re.sub(r'\n {5}\S', '', stream.read())
    return [line.strip().upper() for line in text.split('\n')
            if line[:1] not in ('C', 'c', '')]


def compact(line):
    return line.replace(' ', '')


class TestCrossedChannelWeights(unittest.TestCase):

    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='mg7_crossed_amp2_')

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def output(self, name, *process, **opts):
        """The P directories of the output of the processes"""
        cmd = Cmd.MasterCmd()
        cmd.no_notification()
        cmd.exec_cmd('set automatic_html_opening False --no_save')
        cmd.exec_cmd('import model sm')
        cmd.exec_cmd('define q = u u~')
        cmd.exec_cmd('generate %s' % process[0])
        for proc in process[1:]:
            cmd.exec_cmd('add process %s' % proc)
        path = pjoin(self.tmpdir, name)
        cmd.exec_cmd('output madevent %s -f -nojpeg %s'
                     % (path, opts.get('flags', '')))
        return sorted(glob.glob(pjoin(path, 'SubProcesses', 'P*')))

    @staticmethod
    def amp2_entries(path):
        """{crossing: {entry: diagrams}} filled by MATRIX, None being every
        crossing without its own case. One amplitude per diagram is assumed."""

        common, cases, current = {}, {}, None
        for line in read_fortran(path):
            line = compact(line)
            if line == 'SELECTCASE(ICROSS)':
                current = []
            elif current is not None and line == 'CASEDEFAULT':
                current = [None]
            elif current is not None and line.startswith('CASE('):
                current = [int(c) for c in line[5:-1].split(',')]
            elif current is not None and line == 'ENDSELECT':
                current = None
            else:
                match = re.match(r'AMP2\((\d+)\)=AMP2\(\1\)\+(.*DCONJG.*)$',
                                 line)
                if not match:
                    continue
                diagrams = frozenset(int(i) for i in
                                     re.findall(r'AMP\((\d+)\)', match.group(2)))
                for table in ([common] if current is None else
                              [cases.setdefault(c, {}) for c in current]):
                    assert int(match.group(1)) not in table
                    table[int(match.group(1))] = diagrams
        output = dict((c, dict(common)) for c in list(cases) + [None])
        for cross, table in cases.items():
            assert not set(table) & set(common)
            output[cross].update(table)
        return output

    @staticmethod
    def integers(path, name):
        """The values of `name` in the order of its DATA statements"""
        values = []
        for line in read_fortran(path):
            match = re.match(r'DATA\(?%s\(?[^/]*/([^/]*)/' % name,
                             compact(line))
            if match:
                values += [int(v) for v in match.group(1).split(',')]
        return values

    def channels(self, pdir, iproc):
        """Diagram of the subprocess in each configuration, without the 0"""
        found = []
        for line in read_fortran(pjoin(pdir, 'config_subproc_map.inc')):
            match = re.match(r'DATA\(CONFSUB\(I,\d+\),I=1,\d+\)/(.*)/',
                             compact(line))
            found.append(int(match.group(1).split(',')[iproc - 1]))
        return [i for i in found if i]

    def sprops(self, pdir, iproc):
        """pdg codes of the s-channel propagators of the subprocess"""
        found = []
        for line in read_fortran(pjoin(pdir, 'configs.inc')):
            match = re.match(r'DATA\(SPROP\(I,-\d+,\d+\),I=1,\d+\)/(.*)/',
                             compact(line))
            if match:
                found.append(int(match.group(1).split(',')[iproc - 1]))
        return found

    def test_router_channels(self):
        """u u > g u u serves u u~ > g u u~ in the same directory."""

        pdir, = self.output('router', 'q q > g q q QCD=1 QED=2')
        self.assertFalse(os.path.exists(pjoin(pdir, 'matrix2_orig.f')))
        self.assertIn(23, self.sprops(pdir, 2))
        base = pjoin(pdir, 'matrix1_orig.f')
        entries = self.amp2_entries(base)

        # its own channels: photon and Z together
        self.assertEqual(sorted(entries[None]), sorted(self.channels(pdir, 1)))
        self.assertEqual(set(len(d) for d in entries[None].values()), {2})

        # those of the crossed process: together or not, never missing
        rows = self.integers(base, 'XGROWT')
        columns = self.integers(base, 'XGCOLT')
        maps = self.integers(base, 'XGCFG')
        size = 1 + sum(len(d) for d in entries[None].values())
        for iproc in (2, 3):
            cross = rows.index(iproc)
            start = (columns[cross] - 1) * size
            wanted = [maps[start + i] for i in self.channels(pdir, iproc)]
            table = entries.get(cross, entries[None])
            self.assertEqual(sorted(table), sorted(wanted))
            # each diagram once
            self.assertEqual(sorted(sum([list(d) for d in table.values()], [])),
                             list(range(1, size)))
            self.assertTrue(all(slot in d for slot, d in table.items()))
        self.assertEqual(set(len(d) for d in
                             entries[rows.index(2)].values()), {1, 2})
        # u~ u~ > g u~ u~ has the channels of the base
        self.assertNotIn(rows.index(3), entries)

        # the helicity recycling copies these lines: same argument list
        for name in ('matrix1_orig.f', 'template_matrix1.f'):
            code = [compact(l) for l in read_fortran(pjoin(pdir, name))]
            calls = [l for l in code if re.search(r'(T=|CALL)MATRIX1\(', l)]
            self.assertTrue(calls)
            self.assertTrue(all(l.endswith(',IVEC,CROSSUSE)') for l in calls))
            heads = [l for l in code
                     if re.match(r'(REAL\*8FUNCTION|SUBROUTINE)MATRIX1\(', l)]
            self.assertEqual(len(heads), 1)
            self.assertTrue(heads[0].endswith(',IVEC,ICROSS)'))

    def test_other_directory_channels(self):
        """g u > u u u~ serves two other directories, each with its own set of
        channels."""

        pdirs = self.output('dirs', 'g u > u u u~ QCD=1 QED=2 @2',
                            'g u > u~ u u QCD=1 QED=2 @3',
                            'u u > g u u QCD=1 QED=2 @1')
        base, = [p for p in pdirs
                 if not os.path.islink(pjoin(p, 'matrix1_orig.f'))]
        entries = self.amp2_entries(pjoin(base, 'matrix1_orig.f'))
        self.assertEqual(sorted(entries[None]), sorted(self.channels(base, 1)))

        crossings = []
        for pdir in pdirs:
            if pdir == base:
                continue
            dsig = pjoin(pdir, 'auto_dsig1.f')
            # one flavour: the route is the crossing + 1
            crossings.append(self.integers(dsig, 'DSIG_XGROUTE')[0] - 1)
            maps = self.integers(dsig, 'DSIG_XGCONFIG')
            self.assertEqual(sorted(entries[crossings[-1]]),
                             sorted(maps[i - 1] for i in self.channels(pdir, 1)))
        self.assertEqual(sorted(crossings), [1, 2])
        self.assertNotEqual(entries[1], entries[2])

    def test_nothing_to_distinguish(self):
        """No extra argument when the crossings have the same channels, nor
        without crossing."""

        pdir, = self.output('qcd', 'q q > q q QED=0')
        self.assertTrue(glob.glob(pjoin(pdir, 'matrix*_router.f')))
        paths = glob.glob(pjoin(pdir, 'matrix*_orig.f'))
        pdir, = self.output('nocross', 'q q > g q q QCD=1 QED=2',
                            flags='--use_crossing=False')
        paths += glob.glob(pjoin(pdir, 'matrix*_orig.f'))
        self.assertEqual(len(paths), 4)
        for path in paths:
            with open(path) as stream:
                self.assertNotIn('ICROSS', stream.read().upper())


if __name__ == '__main__':
    unittest.main()

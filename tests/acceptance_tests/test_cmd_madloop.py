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
from __future__ import division
from __future__ import absolute_import
import glob
import json
import math
import shlex
import struct
import subprocess
import unittest
import os
import re
import shutil
import tempfile
import copy
import sys
import logging
import time
import contextlib
from unittest import mock
import tests.IOTests as IOTests
logger = logging.getLogger('test_cmd')

import tests.unit_tests.iolibs.test_file_writers as test_file_writers
from tests.acceptance_tests.fks_rows import born_processes_of_rows

import madgraph.interface.master_interface as MGCmd
import madgraph.interface.amcatnlo_run_interface as NLOCmd
import madgraph.interface.launch_ext_program as launch_ext
import madgraph.various.misc as misc
import madgraph.core.color_amp as color_amp
import madgraph.loop.loop_exporters as loop_exporters
import madgraph.various.banner as banner
import tests.IOTests as IOTests
import madgraph.various.lhe_parser as lhe_parser

_file_path = os.path.split(os.path.dirname(os.path.realpath(__file__)))[0]
_pickle_path =os.path.join(_file_path, 'input_files')

from madgraph import MG4DIR, MG5DIR, MadGraph5Error, InvalidCmd

pjoin = os.path.join
path = os.path

#===============================================================================
# TestCmdLoop
#===============================================================================
class TestCmdLoop(unittest.TestCase):
    """this treats all the command not related to MG_ME"""
    logger_saved_info = {}
    def setUp(self):
        """ Initialize the test """
        self.interface = MGCmd.MasterCmd()
        self.interface.no_notification()
        # Below the key is the name of the logger and the value is a tuple with
        # first the handlers and second the level.
        self.logger_saved_info = {}

        # Only test_manager --debug keeps the output, in the shared
        # <MG5DIR>/TEST_AMC; otherwise each test gets its own directory so
        # that concurrent test runs in one checkout do not wipe each other.
        self.debugging = getattr(unittest, "debug", False)
        if not self.debugging:
            self.tmpdir = tempfile.mkdtemp(prefix='amc')
        else:
            if os.path.exists(pjoin(MG5DIR, 'TEST_AMC')):
                shutil.rmtree(pjoin(MG5DIR, 'TEST_AMC'))
            os.mkdir(pjoin(MG5DIR, 'TEST_AMC'))
            self.tmpdir = pjoin(MG5DIR, 'TEST_AMC')
            
        self.out_dir = pjoin(self.tmpdir,'MGProcess')

    def tearDown(self):
        if not self.debugging:
            shutil.rmtree(self.tmpdir, ignore_errors=True)

    def generate(self, process, model):
        """Create a process"""
        try:
            shutil.rmtree('/tmp/MGPROCESS/')
        except Exception as error:
            pass

        self.interface.onecmd('import model %s' % model)
        if isinstance(process, str):
            self.interface.onecmd('generate %s' % process)
        else:
            for p in process:
                self.interface.onecmd('add process %s' % p)
        self.interface.onecmd('output /tmp/MGPROCESS -f')      

    @staticmethod
    def _run_checked(command, cwd, env=None):
        """Run an acceptance-test build step and retain useful diagnostics."""

        result = subprocess.run(command, cwd=cwd, env=env,
                                stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, text=True)
        if result.returncode:
            raise AssertionError(
                'Command failed in %s: %s\n%s' %
                (cwd, ' '.join(command), result.stdout))
        return result.stdout

    def _evaluate_grouped_virtual_rows(self, virtual_dir, rows, ps_input,
                                       env, warmup=0):
        """Evaluate explicit virtual rows sequentially in one executable."""

        with open(pjoin(virtual_dir, 'check_sa.f')) as stream:
            check_source = stream.read()
        check_source = check_source.replace(
            'PARAMETER (READPS = .FALSE.)',
            'PARAMETER (READPS = .TRUE.)')
        check_source = check_source.replace(
            'PARAMETER (NPSPOINTS = 4)',
            'PARAMETER (NPSPOINTS = 1)')
        old_call = ('CALL SLOOPMATRIX_THRES(P,MATELEM,-1.0D0,'
                    'PREC_FOUND,RETURNCODE)')
        calls = []
        for row in rows:
            calls.extend([
                ('CALL SLOOPMATRIX_THRES_FLAVOR(P,%d,MATELEM,-1.0D0,'
                 'PREC_FOUND,RETURNCODE)' % row)] * warmup)
            calls.extend([
                ('CALL SLOOPMATRIX_THRES_FLAVOR(P,%d,MATELEM,-1.0D0,'
                 'PREC_FOUND,RETURNCODE)' % row),
                ("WRITE (*,*) 'GROUPED FLAVOR VALUES',%d,MATELEM(0,0),"
                 'MATELEM(1,0),MATELEM(2,0),MATELEM(3,0)' % row)])
            if warmup:
                calls.append("WRITE (*,*) 'GROUPED FLAVOR STATUS',%d,"
                             'PREC_FOUND,RETURNCODE' % row)
        new_call = '\n        '.join(calls)
        self.assertEqual(check_source.count(old_call), 1)
        check_source = check_source.replace(old_call, new_call)
        # As BinothLHA.f before each virtual: UPDATE_AS_PARAM refreshes the
        # R2 and UV couplings only on request.
        update = 'CALL UPDATE_AS_PARAM()'
        self.assertEqual(check_source.count(update), 1)
        check_source = check_source.replace(
            update, 'CALL UPDATE_LOOP_COUPLINGS()')
        check_source += '''
      SUBROUTINE UPDATE_LOOP_COUPLINGS()
      LOGICAL UPDATELOOP
      COMMON /TO_UPDATELOOP/UPDATELOOP
      UPDATELOOP=.TRUE.
      CALL UPDATE_AS_PARAM()
      UPDATELOOP=.FALSE.
      END
'''
        driver = pjoin(virtual_dir, 'check_grouped_flavor.f')
        with open(driver, 'w') as stream:
            stream.write(check_source)
        with open(pjoin(virtual_dir, 'PS.input'), 'w') as stream:
            stream.write(ps_input)

        with open(pjoin(virtual_dir, 'makefile')) as stream:
            makefile = stream.read()
        link_match = re.search(r'^LINKLIBS\s*=\s*(.*)$', makefile, re.M)
        self.assertIsNotNone(link_match)
        link_flags = link_match.group(1).replace(
            '$(LIBDIR)', '../../../lib/')
        command = [
            'gfortran', '-O', '-ffixed-line-length-132', '-fno-automatic',
            '-I../../../lib', '-o', 'check_grouped_flavor',
            'check_grouped_flavor.f', '../libMadLoop.a'
        ] + shlex.split(link_flags) + ['-lgeneric', '-lstdc++']
        self._run_checked(command, virtual_dir, env)
        output = self._run_checked(['./check_grouped_flavor'], virtual_dir,
                                   env)
        with open(pjoin(virtual_dir, 'check_grouped_flavor.log'), 'w') as stream:
            stream.write(output)

        values = []
        pattern = re.compile(
            r'GROUPED FLAVOR VALUES\s+(\d+)\s+'
            r'([+\-0-9.DEde]+)\s+([+\-0-9.DEde]+)\s+'
            r'([+\-0-9.DEde]+)\s+([+\-0-9.DEde]+)')
        for match in pattern.finditer(output):
            values.append((int(match.group(1)), dict(zip(
                ('born', 'finite', '1eps', '2eps'),
                (float(value.replace('D', 'E').replace('d', 'e'))
                 for value in match.groups()[1:])))))
        self.assertEqual([row for row, unused in values], list(rows), output)
        if warmup:
            statuses = re.findall(r'GROUPED FLAVOR STATUS\s+(\d+)\s+'
                                  r'[+\-0-9.DEde]+\s+[+\-0-9.DEde]+\s+(\d+)', output)
            self.assertEqual([int(row) for row, code in statuses], list(rows), output)
            self.assertTrue(all(int(code) // 100 == 2 for row, code in statuses), output)
        return values

    def _run_grouped_generation(self, command_file, env):
        """Run the grouped oracle in a fresh interpreter (the command file sets
        nlo_flavor_grouping)."""
        return self._run_checked(
            [sys.executable, '-O', pjoin(MG5DIR, 'bin', 'madgraph'), command_file],
            MG5DIR, env)

    def _check_grouped_virtual_oracle(self, process, oracle_name, expected,
                                      extra_checks=None, model='loop_sm',
                                      setup=(), definitions=(), warmup=0,
                                      grouping='True'):
        """Compare grouped virtual rows with a pre-grouping physical oracle.

        ``expected`` maps each generated P directory to a tuple
        ``(row_sequence, references, nctamps)``: the explicit virtual rows,
        evaluated sequentially in one executable, the reference values of
        each row, and the generated number of counterterm amplitudes.  A row
        is its index, or the flavour of each leg (d, u, s, c = 1 to 4).  Of
        these, only the rows that a run uses are evaluated; every physical
        flavour has to use a row with its own reference values.  Both
        MadLoop exporters are generated and compared with the same oracle.
        """

        scratch_root = os.environ.get('TMPDIR') or (
            '/scratch' if os.path.isdir('/scratch') else None)
        work = tempfile.mkdtemp(prefix='mg7_grouped_virtual_',
                                dir=scratch_root)
        hep_tools = pjoin(MG5DIR, 'HEPTools')
        env = os.environ.copy()
        env['LD_LIBRARY_PATH'] = ':'.join([
            pjoin(hep_tools, 'ninja', 'lib'),
            pjoin(hep_tools, 'collier'),
            env.get('LD_LIBRARY_PATH', '')])

        oracle_path = pjoin(MG5DIR, 'tests', 'input_files', oracle_name)
        with open(oracle_path) as stream:
            pre_grouping = json.load(stream)
        self.assertEqual(
            pre_grouping['metadata']['source_commit'],
            '844829d3ef0b13d294045f34dbbeef3a3d743e9b')
        ps_input = '\n'.join(
            ' '.join('%.17e' % value for value in momentum)
            for momentum in pre_grouping['virtual']['momenta']) + '\n'

        succeeded = False
        try:
            for optimized in (True, False):
                output = pjoin(work, 'optimized' if optimized else 'default')
                command_file = pjoin(
                    work, 'generate_%s.cmd' %
                    ('optimized' if optimized else 'default'))
                with open(command_file, 'w') as stream:
                    stream.write('\n'.join([
                        'set automatic_html_opening False --no_save',
                        'set apply_flavor_grouping True --no_save',
                        'set nlo_flavor_grouping %s --no_save' % grouping,
                        'set loop_optimized_output %s --no_save' % optimized,
                        *setup,
                        'import model %s' % model,
                        *definitions,
                        *(['generate %s' % process] if isinstance(process, str)
                          else ['generate %s' % process[0]] +
                          ['add process %s' % item for item in process[1:]]),
                        # the MadLoop directories V*, which mg7 replaces
                        'output mcatnlo_fortran %s -f' % output,
                        'quit', '']))
                generation_log = self._run_grouped_generation(command_file, env)
                self.assertTrue(os.path.isdir(pjoin(output, 'Source')),
                                generation_log)

                self._run_checked(['make'], pjoin(output, 'Source'), env)
                virtual_dirs = glob.glob(pjoin(
                    output, 'SubProcesses', 'P*', 'V*'))
                self.assertEqual(
                    sorted(os.path.basename(os.path.dirname(virtual_dir))
                           for virtual_dir in virtual_dirs),
                    sorted(expected))
                for virtual_dir in virtual_dirs:
                    self._run_checked(['make'], virtual_dir, env)
                    p_name = os.path.basename(os.path.dirname(virtual_dir))
                    row_sequence, references, nctamps = expected[p_name]

                    with open(pjoin(virtual_dir, 'loop_matrix.f')) as stream:
                        loop_matrix = stream.read()
                    self.assertIn('SLOOPMATRIX_THRES_FLAVOR', loop_matrix)
                    if nctamps is not None:
                        self.assertIn('NCTAMPS=%d' % nctamps, loop_matrix)
                    if extra_checks:
                        extra_checks(output, virtual_dir, loop_matrix,
                                     optimized)

                    if isinstance(row_sequence[0], tuple):
                        # QED also groups external leptons. Resolve explicit
                        # per-leg flavour vectors, rather than assuming the
                        # virtual table has the QCD oracle's row numbering.
                        fortran = '\n'.join(line[6:] for line in
                            loop_matrix.splitlines() if line and
                            line[0].upper() not in ('C', '*', '!'))
                        table = re.search(
                            r'SUBROUTINE \w*GET_VIRTUAL_FLAVOR\b.*?'
                            r'DATA FA_TABLE\s*/([^/]+)/', fortran, re.S)
                        self.assertIsNotNone(table)
                        entries = [int(value) for value in
                                   re.findall(r'\d+', table.group(1))]
                        nlegs = len(row_sequence[0])
                        indices = {tuple(entries[start:start + nlegs]):
                                   start // nlegs + 1
                                   for start in range(0, len(entries), nlegs)}
                        used = born_processes_of_rows(
                            os.path.dirname(virtual_dir),
                            'VIRTUAL_FLAVOR_INDEX_D')
                        flavours = set()
                        for row, processes in used.items():
                            flavor = tuple(entries[(row - 1) * nlegs:
                                                   row * nlegs])
                            for pdgs in processes:
                                physical = tuple(abs(pdg) if abs(pdg) < 5
                                                 else 1 for pdg in pdgs)
                                self.assertEqual(references[physical],
                                                 references[flavor],
                                                 (p_name, pdgs, row))
                                flavours.add(physical)
                        self.assertEqual(flavours, set(row_sequence), p_name)
                        references = {indices[flavor]: value
                                      for flavor, value in references.items()}
                        row_sequence = tuple(indices[flavor]
                                             for flavor in row_sequence
                                             if indices[flavor] in used)
                        self.assertEqual(set(row_sequence), set(used))

                    actual_rows = self._evaluate_grouped_virtual_rows(
                        virtual_dir, row_sequence, ps_input, env, warmup)
                    for row, actual in actual_rows:
                        reference = references[row]
                        for key in reference:
                            tolerance = (5e-9 * max(abs(actual[key]),
                                                    abs(reference[key])) +
                                         5e-13)
                            self.assertLessEqual(
                                abs(actual[key] - reference[key]), tolerance,
                                '%s %s row %d %s: %.16e != %.16e' %
                                ('optimized' if optimized else 'default',
                                 p_name, row, key, actual[key],
                                 reference[key]))
                    if 'PARAMETER (FILTER_FLAV_IDX=-1)' in loop_matrix:
                        # Several rows: each has its own check phase of
                        # CheckCycle points, and writes its own filter at
                        # the next one.
                        resources = pjoin(os.path.dirname(virtual_dir),
                                          'MadLoop5_resources')
                        with open(pjoin(resources,
                                        'MadLoopParams.dat')) as stream:
                            params = stream.read().split()
                        check_cycle = int(
                            params[params.index('#CheckCycle') + 1])
                        for row in set(row_sequence):
                            calls = row_sequence.count(row) * (1 + warmup)
                            self.assertEqual(
                                os.path.isfile(pjoin(
                                    resources, 'HelFilter_%d.dat' % row)),
                                calls > check_cycle,
                                '%s row %d, %d evaluations' %
                                (p_name, row, calls))
                        self.assertFalse(os.path.exists(
                            pjoin(resources, 'HelFilter.dat')))
            succeeded = True
        finally:
            if succeeded:
                shutil.rmtree(work, ignore_errors=True)
            else:
                logger.error('Retained failed virtual oracle output at %s', work)

    def test_grouped_nlo_virtual_values_zj_open_cuts(self):
        """Boson-first open cuts reproduce independent polarized Z+jet loops.

        Check both beam orders, particles/antiparticles and all four light
        flavours, then reverse the row order to expose shared-prefix state.
        Both exporters must match Born, finite, single and double poles.
        """
        fixture = 'nlo_pre_grouping_zj_oracle.json'
        with open(pjoin(MG5DIR, 'tests', 'input_files', fixture)) as stream:
            reference = json.load(stream)['virtual']['oracles']
        expected = {}
        for gluon_first in (True, False):
            rows = tuple((1, f, 1, f) if gluon_first else (f, 1, 1, f)
                         for f in (1, 2, 3, 4))
            for anti in ('', 'x'):
                group = 'Q' + anti
                channel = 'g' + group if gluon_first else group + 'g'
                values = {}
                for row, species in zip(rows, ('d', 'u', 'd', 'u')):
                    physical = species + anti
                    beams = ('g' + physical if gluon_first else physical + 'g')
                    values[row] = reference['P0_%s_z0%s' % (beams, physical)]
                expected['P0_%s_z0%s' % (channel, group)] = (
                    rows + rows[::-1], values, None)
        self._check_grouped_virtual_oracle(
            ['g q > z{0} q [QCD]', 'q g > z{0} q [QCD]'],
            fixture, expected,
            definitions=('define q = d u s c d~ u~ s~ c~',), warmup=8)

    def test_grouped_nlo_virtual_values_all_physical_rows(self):
        """Grouped virtual rows reproduce fixed d/u/s/c Born channels.

        This is the Phase-02.05 numerical oracle.  It exercises both beam
        orientations and both MadLoop exporters at one fixed physical point,
        checking the Born interference, finite term and both poles.  The
        references were produced by independent physical subprocesses at the
        pre-grouping commit 844829d3ef, not by the current opt-out path.
        """

        with open(pjoin(MG5DIR, 'tests', 'input_files',
                        'nlo_pre_grouping_wpwm_oracle.json')) as stream:
            old_virtuals = json.load(stream)['virtual']['oracles']
        # Interleaved as in a fixed-order run: every row has its own MadLoop
        # check phase and filters while the other rows are evaluated.
        flavors = ((1, 1, 1, 1), (2, 2, 1, 1), (3, 3, 1, 1), (4, 4, 1, 1))
        row_sequence = flavors * 5 + flavors[::-1]
        families = dict(zip(flavors, ('dx', 'ux', 'dx', 'ux')))

        def extra_checks(output, virtual_dir, loop_matrix, optimized):
            # Only the physical rows: d u~ > w+ w- has no diagram.
            self.assertIn('PARAMETER (NVIRTUAL_FLAVORS=4)', loop_matrix)
            if not optimized:
                with open(pjoin(virtual_dir, 'loop_num.f')) as stream:
                    loop_num = stream.read()
                self.assertRegex(loop_num, r'CALL (MP_)?FFV2(?:_3_5)?LM_')
                with open(pjoin(output, 'Source', 'DHELAS',
                                'FFV2LM_1.f')) as stream:
                    loop_routine = stream.read().upper()
                self.assertIn('SUBROUTINE FFV2LM_1(F2, V3, COUP,',
                              loop_routine)
                self.assertNotIn('TYPE(FLV_COUPLING) MCOUP', loop_routine)

        # P0_ddx_wpwm and P0_uux_wpwm (q q~), P0_dxd_wpwm and P0_uxu_wpwm
        # (q~ q) are the independent physical references.
        q_qbar = dict((row, old_virtuals['P0_%s_wpwm' % (
            'ddx' if family == 'dx' else 'uux')])
            for row, family in families.items())
        qbar_q = dict((row, old_virtuals['P0_%s_wpwm' % (
            'dxd' if family == 'dx' else 'uxu')])
            for row, family in families.items())
        self._check_grouped_virtual_oracle(
            'p p > w+ w- [QCD]', 'nlo_pre_grouping_wpwm_oracle.json',
            {'P0_QQx_wpwm': (row_sequence, q_qbar, 8),
             'P0_QxQ_wpwm': (row_sequence, qbar_q, 8)},
            extra_checks)

    def test_grouped_nlo_virtual_values_ttx_all_physical_rows(self):
        """Grouped t t~ virtuals keep all light-quark counterterms and loops.

        Flavour merging must keep every distinct R2/UV counterterm of the
        g q q~ vertex, the per-flavour multiplicity of counterterm loop
        content, and the flavour sum of a closed merged light-quark loop.
        The massless-quark loops enter every channel, including g g, so the
        finite term would otherwise be wrong while some poles still cancel.
        The references are independent physical subprocesses at the
        pre-grouping commit 844829d3ef, where the d/s/c channels are
        identical to u at QCD level.
        """

        with open(pjoin(MG5DIR, 'tests', 'input_files',
                        'nlo_pre_grouping_ttx_virtual_oracle.json')) as stream:
            old_virtuals = json.load(stream)['virtual']['oracles']
        flavors = ((1, 1, 1, 1), (2, 2, 1, 1), (3, 3, 1, 1), (4, 4, 1, 1))
        row_sequence = flavors + flavors[::-1]

        def references(p_name):
            return dict((row, old_virtuals[p_name]) for row in row_sequence)

        self._check_grouped_virtual_oracle(
            'p p > t t~ [QCD]', 'nlo_pre_grouping_ttx_virtual_oracle.json',
            {'P0_gg_ttx': ((1,), {1: old_virtuals['P0_gg_ttx']}, 85),
             'P0_QQx_ttx': (row_sequence, references('P0_uux_ttx'), 29),
             'P0_QxQ_ttx': (row_sequence, references('P0_uxu_ttx'), 29)})

    def test_grouped_nlo_qed_virtual_values_all_physical_rows(self):
        """EW closed-loop flavour sums agree with physical CMS references."""

        oracle = 'nlo_pre_grouping_dy_qed_virtual_oracle.json'
        with open(pjoin(MG5DIR, 'tests', 'input_files', oracle)) as stream:
            old_virtuals = json.load(stream)['virtual']['oracles']
        row_sequence = tuple((q, q, 1, 1) for q in (1, 2, 3, 4, 4, 3, 2, 1))
        families = {(q, q, 1, 1): 'd' if q in (1, 3) else 'u'
                    for q in (1, 2, 3, 4)}
        expected = {}
        for grouped, orientation in (('QQx', '%s%sx'), ('QxQ', '%sx%s')):
            references = dict((row, old_virtuals['P0_%s_emep' %
                (orientation % (flavor, flavor))])
                for row, flavor in families.items())
            # The grouped CT set is the union over external flavours; compare
            # its values, not the CT count of one physical representative.
            expected['P0_%s_emep' % grouped] = (row_sequence, references, None)
        self._check_grouped_virtual_oracle(
            'p p > e+ e- [QED]', oracle, expected,
            model='loop_qcd_qed_sm_Gmu_4FS',
            setup=('set complex_mass_scheme True --no_save',),
            definitions=('define p = g d u s c d~ u~ s~ c~',), warmup=8)

    def test_grouped_qed_forbidden_internal_flavor_matches_oracle(self):
        """The grouping can not exclude an internal s only: True refuses it,
        auto (the default) gives every quark its own process. The external
        s beam stays."""
        oracle = 'nlo_pre_grouping_dy_qed_forbidden_oracle.json'
        with open(pjoin(MG5DIR, 'tests', 'input_files', oracle)) as stream:
            references = json.load(stream)['virtual']['oracles']
        process = 'p p > e+ e- / s [QED]'
        settings = dict(
            model='loop_qcd_qed_sm_Gmu_4FS',
            setup=('set complex_mass_scheme True --no_save',),
            definitions=('define p = g d u s c d~ u~ s~ c~',), warmup=8)
        with self.assertRaisesRegex(AssertionError, 'FlavorGroupingError'):
            self._check_grouped_virtual_oracle(process, oracle, {}, **settings)
        self.assertEqual(len(references), 8)
        self._check_grouped_virtual_oracle(
            process, oracle,
            {name: ((1,), {1: values}, None)
             for name, values in references.items()},
            grouping='auto', **settings)

    def test_grouped_loop_induced_ggzz_matches_physical_oracle(self):
        """Neutral fermion boxes sum physical charges in both loop exporters."""

        with open(pjoin(MG5DIR, 'tests', 'input_files',
                        'nlo_pre_grouping_ggzz_virtual_oracle.json')) as stream:
            oracle = json.load(stream)
        self.assertEqual(oracle['metadata']['source_commit'],
                         '844829d3ef0b13d294045f34dbbeef3a3d743e9b')
        env = os.environ.copy()
        env['LD_LIBRARY_PATH'] = ':'.join([
            pjoin(MG5DIR, 'HEPTools', 'ninja', 'lib'),
            pjoin(MG5DIR, 'HEPTools', 'collier'), env.get('LD_LIBRARY_PATH', '')])
        work = tempfile.mkdtemp(prefix='mg7_ggzz_virtual_',
                               dir='/scratch' if os.path.isdir('/scratch') else None)
        succeeded = False
        try:
            for optimized in (True, False):
                output = pjoin(work, 'optimized' if optimized else 'default')
                commands = pjoin(work, 'generate.cmd')
                with open(commands, 'w') as stream:
                    stream.write('\n'.join([
                        'set automatic_html_opening False --no_save',
                        'set apply_flavor_grouping True --no_save',
                        'set nlo_flavor_grouping True --no_save',
                        'set loop_optimized_output %s --no_save' % optimized,
                        'import model loop_sm',
                        'generate g g > z z [sqrvirt=QCD]',
                        'output standalone %s -f' % output, 'quit', '']))
                log = self._run_grouped_generation(commands, env)
                self.assertTrue(os.path.isdir(pjoin(output, 'Source')), log)
                self._run_checked(['make'], pjoin(output, 'Source'), env)
                virtual = pjoin(output, 'SubProcesses', 'P0_gg_zz')
                driver = pjoin(virtual, 'check_sa.f')
                with open(driver) as stream:
                    source = stream.read()
                source = source.replace('PARAMETER (READPS = .FALSE.)',
                                        'PARAMETER (READPS = .TRUE.)')
                source = source.replace('PARAMETER (NPSPOINTS = 4)',
                                        'PARAMETER (NPSPOINTS = 1)')
                match = re.search(r'CALL \w*SLOOPMATRIX_THRES\(P,MATELEM,-1.0D0,'
                                  r'PREC_FOUND(?:\s*\n\s*\$)?\s*,RETURNCODE\)', source)
                self.assertIsNotNone(match)
                call = match.group(0)
                source = source.replace(call, '\n        '.join([call] * 16) +
                    "\n        WRITE(*,*) 'GGZZ VALUES',MATELEM(1,0),RETURNCODE")
                with open(driver, 'w') as stream:
                    stream.write(source)
                with open(pjoin(virtual, 'PS.input'), 'w') as stream:
                    stream.write('\n'.join(' '.join('%.17e' % v for v in momentum)
                        for momentum in oracle['virtual']['momenta']) + '\n')
                self._run_checked(['make', 'check'], virtual, env)
                log = self._run_checked(['./check'], virtual, env)
                match = re.search(r'GGZZ VALUES\s+([+\-0-9.DEde]+)\s+(\d+)', log)
                self.assertIsNotNone(match, log)
                self.assertEqual(int(match.group(2)) // 100, 2, log)
                value = float(match.group(1).replace('D', 'E'))
                reference = oracle['virtual']['oracles']['P0_gg_zz']['finite']
                self.assertLessEqual(abs(value - reference),
                    5e-9 * max(abs(value), abs(reference)) + 5e-13,
                    '%s: %.16e != %.16e' % (optimized, value, reference))
            succeeded = True
        finally:
            if succeeded:
                shutil.rmtree(work, ignore_errors=True)
            else:
                logger.error('Retained failed ggzz oracle output at %s', work)

    # Z at rest decaying to a massless pair; the driver reads row numbers.
    _Z_DECAY_DRIVER = '\n'.join([
        '      PROGRAM DRIVER',
        '      IMPLICIT NONE',
        '      INTEGER NEXTERNAL',
        '      PARAMETER (NEXTERNAL=3)',
        '      REAL*8 ZERO',
        '      PARAMETER (ZERO=0D0)',
        "      INCLUDE 'coupl.inc'",
        '      REAL*8 PMASS(NEXTERNAL)',
        '      REAL*8 P(0:3,NEXTERNAL)',
        '      INTEGER DIM, NSQ, ROW, RC, I',
        '      REAL*8, ALLOCATABLE :: ANS(:,:), PREC(:)',
        '      REAL*8 E',
        '      CALL %(prefix)sGET_ANSWER_DIMENSION(DIM)',
        '      ALLOCATE(ANS(0:3,0:DIM))',
        '      CALL %(prefix)sGET_NSQSO_LOOP(NSQ)',
        '      ALLOCATE(PREC(0:NSQ))',
        "      CALL SETPARA('param_card.dat')",
        "      INCLUDE 'pmass.inc'",
        '      E = PMASS(1)/2D0',
        '      P(:,1) = (/PMASS(1),0D0,0D0,0D0/)',
        '      P(:,2) = (/E, E*0.6D0, 0D0, E*0.8D0/)',
        '      P(:,3) = (/E,-E*0.6D0, 0D0,-E*0.8D0/)',
        ' 10   READ(*,*,END=20) ROW',
        '      CALL %(prefix)s%(routine)s',
        "      WRITE(*,'(A,I4,4ES26.17,I6)') 'ZDECAY ROW',ROW,",
        '     $  (ANS(I,0),I=0,3),RC',
        '      GOTO 10',
        ' 20   CONTINUE',
        '      END', ''])

    @staticmethod
    def _set_ct_mode_run(p_dir, mode):
        """Set CTModeRun in the MadLoopParams.dat a P directory reads."""

        path = pjoin(p_dir, 'MadLoop5_resources', 'MadLoopParams.dat')
        with open(path) as stream:
            lines = stream.read().split('\n')
        lines[lines.index('#CTModeRun') + 1] = str(mode)
        with open(path, 'w') as stream:
            stream.write('\n'.join(lines))

    def _evaluate_z_decay_virtual(self, p_dir, env, rows=None,
                                  quadruple=False):
        """Born, finite part and poles of a standalone z > f f~ virtual:
        one entry per row of a grouped virtual, in the order of rows, or one
        entry (row 1) for an ungrouped virtual when rows is None.  With
        quadruple, MadLoop runs in quadruple precision only (CTModeRun 4),
        so the mp_ coefficient code is the one evaluated."""

        with open(pjoin(p_dir, 'loop_matrix.f')) as stream:
            loop_matrix = stream.read()
        prefix = re.search(r'SUBROUTINE (\w*?)SLOOPMATRIX_THRES\(',
                           loop_matrix).group(1)
        if rows is None:
            rows = (1,)
            routine = 'SLOOPMATRIX_THRES(P,ANS,-1D0,PREC,RC)'
        else:
            routine = 'SLOOPMATRIX_THRES_FLAVOR(P,ROW,ANS,-1D0,PREC,RC)'
        with open(pjoin(p_dir, 'check_sa.f'), 'w') as stream:
            stream.write(self._Z_DECAY_DRIVER % {'prefix': prefix,
                                                 'routine': routine})
        self._run_checked(['make', 'check'], p_dir, env)
        if quadruple:
            self._set_ct_mode_run(p_dir, 4)
        try:
            result = subprocess.run(['./check'], cwd=p_dir, env=env,
                text=True, input=''.join('%d\n' % row for row in rows),
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        finally:
            if quadruple:
                self._set_ct_mode_run(p_dir, -1)
        self.assertEqual(result.returncode, 0, result.stdout)
        values = []
        for match in re.finditer(r'ZDECAY ROW\s+(\d+)' + r'\s+(\S+)' * 4 +
                                 r'\s+(\d+)', result.stdout):
            # Return code 100*H+10*T+U: stable (H=2) in double precision,
            # quadruple precision (T=2) when forced.
            code = int(match.group(6))
            if quadruple:
                self.assertEqual(code // 10 % 10, 2, result.stdout)
            else:
                self.assertEqual(code // 100, 2, result.stdout)
            values.append((int(match.group(1)), dict(zip(
                ('born', 'finite', '1eps', '2eps'),
                (float(value) for value in match.groups()[1:5])))))
        self.assertEqual([row for row, unused in values], list(rows),
                         result.stdout)
        return values

    def test_grouped_ew_virtual_top_loop_matches_ungrouped(self):
        """A top loop of a grouped EW virtual takes the top's own flavour.

        In z > q q~ [virt=QED] with q = u d b, the top-W loops of the b row
        start at a top cut that meets the external Z first.  The top is not
        merged, so its index in the W t b coupling is 1; the writer copied
        the cut's LOOP_FLAVOR slot instead, which held the seed of an
        earlier diagram, and the b row lost these loops (K19,
        dev/notes/nlo_flavour_grouping_validation.md).  Every row of both
        loop exporters must equal its ungrouped process, in an order that
        repeats rows, as the shared loop-wavefunction state would show.
        """

        hep_tools = pjoin(MG5DIR, 'HEPTools')
        env = os.environ.copy()
        env['LD_LIBRARY_PATH'] = ':'.join([
            pjoin(hep_tools, 'ninja', 'lib'), pjoin(hep_tools, 'collier'),
            env.get('LD_LIBRARY_PATH', '')])
        work = tempfile.mkdtemp(prefix='mg7_grouped_ew_top_loop_',
            dir=os.environ.get('TMPDIR') or (
                '/scratch' if os.path.isdir('/scratch') else None))
        flavors = {(1, 1, 1): 'd', (1, 2, 2): 'u', (1, 5, 5): 'b'}
        order = ('d', 'u', 'b', 'b', 'd', 'b', 'u')
        succeeded = False
        try:
            def generate(name, lines):
                output = pjoin(work, name)
                command_file = pjoin(work, name + '.cmd')
                with open(command_file, 'w') as stream:
                    stream.write('\n'.join(
                        ['set automatic_html_opening False --no_save'] +
                        lines + ['output standalone_fortran %s -f' % output,
                                 'quit', '']))
                log = self._run_grouped_generation(command_file, env)
                # bin/madgraph exits 0 when output fails half way: show the
                # writer's error, not a later make failure.
                self.assertNotIn('with error', log)
                self.assertTrue(glob.glob(pjoin(output, 'SubProcesses', 'P*',
                                                'makefile')), log)
                self._run_checked(['make'], pjoin(output, 'Source'), env)
                return output

            reference = generate('ungrouped', [
                'set nlo_flavor_grouping False --no_save',
                'import model loop_qcd_qed_sm',
                'generate z > d d~ [virt=QED]',
                'add process z > u u~ [virt=QED]',
                'add process z > b b~ [virt=QED]'])
            expected = {}
            for flavor in ('d', 'u', 'b'):
                [p_dir] = glob.glob(pjoin(reference, 'SubProcesses',
                                          'P*_z_%s%sx' % (flavor, flavor)))
                [(unused, expected[flavor])] = \
                    self._evaluate_z_decay_virtual(p_dir, env)
            # The top loops are a visible part of the b row (42 % of its
            # finite part), far above the tolerance below.
            self.assertGreater(
                abs(expected['b']['finite'] - expected['d']['finite']),
                1e-3 * abs(expected['d']['finite']))

            for optimized in (True, False):
                output = generate(
                    'optimized' if optimized else 'default', [
                    'set nlo_flavor_grouping True --no_save',
                    'set apply_flavor_grouping True --no_save',
                    'set loop_optimized_output %s --no_save' % optimized,
                    'import model loop_qcd_qed_sm',
                    'define q = u d b', 'define q~ = u~ d~ b~',
                    'generate z > q q~ [virt=QED]'])
                [p_dir] = glob.glob(pjoin(output, 'SubProcesses', 'P*'))
                with open(pjoin(p_dir, 'loop_matrix.f')) as stream:
                    fortran = '\n'.join(line[6:] for line in
                        stream.read().splitlines() if line and
                        line[0].upper() not in ('C', '*', '!'))
                table = re.search(r'SUBROUTINE \w*GET_VIRTUAL_FLAVOR\b.*?'
                                  r'DATA FA_TABLE\s*/([^/]+)/', fortran, re.S)
                self.assertIsNotNone(table, 'no FA_TABLE: not grouped')
                entries = [int(value)
                           for value in re.findall(r'\d+', table.group(1))]
                rows = dict((tuple(entries[start:start + 3]), start // 3 + 1)
                            for start in range(0, len(entries), 3))
                self.assertEqual(sorted(rows), sorted(flavors))
                row_of = dict((flavors[vector], row)
                              for vector, row in rows.items())
                flavor_of = dict((row, flavor)
                                 for flavor, row in row_of.items())
                # Double precision, then the quadruple-precision code.
                for quadruple in (False, True):
                    for row, actual in self._evaluate_z_decay_virtual(
                            p_dir, env,
                            tuple(row_of[flavor] for flavor in order),
                            quadruple):
                        reference_values = expected[flavor_of[row]]
                        for key, value in reference_values.items():
                            self.assertLessEqual(
                                abs(actual[key] - value),
                                5e-9 * max(abs(actual[key]), abs(value)) +
                                5e-13,
                                '%s %s row %s %s: %.16e != %.16e' % (
                                    'optimized' if optimized else 'default',
                                    'QP' if quadruple else 'DP',
                                    flavor_of[row], key, actual[key], value))
            succeeded = True
        finally:
            if succeeded:
                shutil.rmtree(work, ignore_errors=True)
            else:
                logger.error('Retained failed grouped EW top-loop output at %s',
                             work)

    def do(self, line):
        """ exec a line in the interface """        
        self.interface.exec_cmd(line)
    
    def run_cmd(self, line):
        """for third party call, call the line with pre and postfix treatment
        with global error handling"""
        
        return self.interface.exec_cmd(line, errorhandling=True, precmd=True, postcmd=True)
    
    @classmethod
    def setup_logFile_for_logger(cls,full_logname,restore=False,level=logging.DEBUG):
        """ Setup the logger by redirecting them all to logfiles in tmp """
        
        logs = full_logname.split('.')
        lognames = [ '.'.join(logs[:(len(logs)-i)]) for i in\
                                            range(len(full_logname.split('.')))]
        if not hasattr(cls, 'tmp_path'):
            # To store the path of the log files of each logger treated
            cls.tmp_path = {}

        for logname in lognames:
            my_logger = logging.getLogger(logname)       
            if restore:
                try:
                    if hasattr(cls, tmp_path) and logname in cls.tmp_path:
                        os.remove(cls.tmp_path[logname])
                except:
                    pass
                my_logger.removeHandler(cls.logger_saved_info[logname][0])
                my_logger.setLevel(cls.logger_saved_info[logname][1])
                for i, h in enumerate(my_logger.handlers):
                    h.setLevel(cls.logger_saved_info[logname][2][i])
            else:
                cls.tmp_path[logname] = tempfile.mktemp('', 'tmp', None)
                hdlr = logging.FileHandler(cls.tmp_path[logname])     
                # I assume below that the orders of the handlers in my_logger.handlers
                # remains the same after having added/removed the FileHandler
                cls.logger_saved_info[logname] = [hdlr,my_logger.level,\
                                                [h.level for h in my_logger.handlers]]
                for h in my_logger.handlers:
                    # This not elegant, but the only way I could find to mute this handlers
                    h.setLevel(logging.CRITICAL+1)
                my_logger.addHandler(hdlr)
                my_logger.setLevel(level)

        if not restore:
            for logname in lognames:
                logging.getLogger(logname).debug('Log of %s'%logname)
    
    def notest_ML_launch_gg_ddx(self):
        """test that the output works fine for g g > d d~ [virt=QCD]"""

        self.setup_logFile_for_logger('cmdprint.ext_program')
        try:
            cmd = os.getcwd()
            self.generate(['g g > d d~ [virt=QCD]'], 'loop_sm')
            self.assertEqual(cmd, os.getcwd())
            self.do('launch -f')
            
            # Test that the result of the run is present.
            self.assertTrue(path.isfile('/tmp/MGPROCESS/SubProcesses/P0_gg_ddx/result.dat'))
            # Test that the Helicity filter is correctly configured.
            self.assertTrue(path.isfile('/tmp/MGPROCESS/SubProcesses/P0_gg_ddx/HelFilter.dat'))
            # Test that the cmdprint log file is there
            self.assertTrue(path.isfile('/tmp/cmdprint.ext_program.log'))
            # Test that it contains the expected output. 
            # Of course I could setup a detailed regexpr to make sure the values
            # in the output are not NaN or so, but it is not really the idea of these
            # acceptance tests.
            self.assertIn(
                'Results for process gg > ddx',
                open('/tmp/cmdprint.ext_program.log').read()
            )
        except:
            self.setup_logFile_for_logger('cmdprint.ext_program',restore=True)      
            raise
        self.setup_logFile_for_logger('cmdprint.ext_program',restore=True)

    def test_ML_check_brs_gd_gd(self):
        """test that the brs check works fine on g d > g d"""
        
        self.setup_logFile_for_logger('madgraph.check_cmd')
        try:
            cmd = os.getcwd()
            self.do('import model loop_sm')
            self.do('check brs -reuse g d > g d [virt=QCD]')
            self.assertTrue(path.isfile(pjoin(MG5DIR,'TMP_CHECK',\
                                               'SubProcesses/P0_gd_gd/result.dat')))
            shutil.rmtree(pjoin(MG5DIR,'TMP_CHECK'))
            self.assertEqual(cmd, os.getcwd())
            self.assertTrue(path.isfile(self.tmp_path['madgraph.check_cmd']))
            res = open(self.tmp_path['madgraph.check_cmd']).read()
            self.assertIn('Process [virt=QCD]', res)
            self.assertIn('Summary: 1/1 passed, 0/1 failed', res)
            self.assertIn('BRS', res)
            self.assertIn('Passed', res)
        except:
            self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)      
            raise
        self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)

    def test_improve_ps_keeps_a_leg_at_rest(self):
        """IMPROVE_PS_POINT_PRECISION must not destroy an exactly-zero
        three-momentum.

        A polarised matrix element is evaluated in a frame where the selected
        leg is at rest, and boost_to_frame puts its three-momentum at exactly
        zero on purpose: HELAS reads the spin quantisation axis of a massive
        vector off 'pp.eq.rZero'. The PSMC branch of improve_ps used to
        restore momentum conservation by dumping the residual into leg
        NEXTERNAL unconditionally, so whenever the at-rest leg was the last
        one its exact zero came back as a ~1e-14 vector and the longitudinal
        polarisation vector was built along rounding noise. On g g > z{0}
        z{0} [noborn=QCD] that split me_frame=[3] from me_frame=[4] by 26%%.

        This drives the routine directly, so the check is exact rather than
        statistical, and it covers both entry points: the double precision
        wrapper and the quad routine reached through SET_MP_PS on the
        stability-escalation path.
        """
        out_dir = pjoin(self.tmpdir, 'ML_improve_ps')
        self.do('import model loop_sm')
        self.do('generate g g > z z [sqrvirt=QCD]')
        self.do('output standalone %s -f' % out_dir)

        proc_dir = pjoin(out_dir, 'SubProcesses', 'P0_gg_zz')
        prefix = open(pjoin(proc_dir, 'proc_prefix.txt')).read().strip()

        # SET_MP_PS is the second entry point; it improves the raw momenta in
        # quad, so it has to reach the same routine the driver calls.
        loop_matrix = open(pjoin(proc_dir, 'loop_matrix.f')).read()
        set_mp_ps = loop_matrix.split('SUBROUTINE %sSET_MP_PS(P)' % prefix)[1]
        set_mp_ps = set_mp_ps.split('\n      END\n')[0]
        self.assertIn('CALL %sMP_IMPROVE_PS_POINT_PRECISION' % prefix,
                      set_mp_ps)

        driver = open(pjoin(_pickle_path,
                            'improve_ps_at_rest_driver.f')).read()
        driver = driver.replace('__PFX__', prefix)
        driver_path = pjoin(proc_dir, 'improve_ps_at_rest_driver.f')
        open(driver_path, 'w').write(driver)

        exe = pjoin(proc_dir, 'improve_ps_at_rest')
        compile = subprocess.Popen(
            ['gfortran', '-ffixed-line-length-132',
             '-I%s' % proc_dir, '-I%s' % pjoin(out_dir, 'SubProcesses'),
             driver_path, pjoin(proc_dir, 'improve_ps.f'), '-o', exe],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=proc_dir)
        (out, _) = compile.communicate()
        self.assertEqual(compile.returncode, 0,
                         'could not build the improve_ps driver:\n%s'
                         % out.decode())

        run = subprocess.Popen([exe], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, cwd=proc_dir)
        (out, _) = run.communicate()
        out = out.decode()
        self.assertEqual(run.returncode, 0, out)

        results = [l.split() for l in out.split('\n')
                   if l.startswith('RESULT ')]
        # 2 at-rest legs x 2 ImprovePSPoint settings x 2 entry points
        self.assertEqual(len(results), 8, out)
        for _, entry, leg, mode, px, py, pz in results:
            for label, value in (('px', px), ('py', py), ('pz', pz)):
                self.assertEqual(
                    float(value), 0.0,
                    'improve_ps moved leg %s off rest (%s, entry %s, '
                    'ImprovePSPoint=%s): %s = %s'
                    % (leg, label, entry, mode, label, value))

    def test_improve_ps_spares_the_density_legs(self):
        """In density mode, IMPROVE_PS_POINT_PRECISION must not rebuild the
        three-momentum of a leg of the density matrix.

        The density reweighting evaluates the loop in the helicity frame of
        a reference leg (ROTATIONP), where that leg and the one back-to-back
        with it have exactly zero p_T. The PSMC branch restores momentum
        conservation by rebuilding one leg from all the others; when that
        was one of these two Z's of g g > z z, the ~1e-14 residual of an
        LHE point became its p_T, HELAS gave it a random azimuth, and the
        per-event density matrices were twisted relative to each other. 
        The leg rebuilt in density mode is now the one with the largest p_T/|p|
        among those not in the density matrix, which GET_DENSITY passes
        through a common block; the V.H. method, which loads the residual
        on an initial-state leg, steps aside when that leg is a density one.

        The driver checks it exactly, for several choices of density legs,
        both ImprovePSPoint settings and both entry points, plus a control
        without density legs showing the residual does land on leg 3 or 4.
        """
        out_dir = pjoin(self.tmpdir, 'ML_improve_ps_density')
        self.do('import model loop_sm')
        self.do('generate g g > z z [sqrvirt=QCD]')
        self.do('output standalone %s --density=1 -f' % out_dir)

        proc_dir = pjoin(out_dir, 'SubProcesses', 'P0_gg_zz')
        prefix = open(pjoin(proc_dir, 'proc_prefix.txt')).read().strip()

        # GET_DENSITY must hand its legs to improve_ps for the duration of
        # the loop evaluation only
        flows = open(pjoin(proc_dir, 'compute_color_flows.f')).read()
        get_density = flows.split('SUBROUTINE %sGET_DENSITY(' % prefix)[1]
        get_density = get_density.split('\n      END\n')[0]
        self.assertIn('COMMON/%sDENSITY_POS/' % prefix, get_density)
        call = get_density.index('CALL %sSLOOPMATRIX' % prefix)
        self.assertIn('DENS_POS(I) = POS(I)', get_density[:call])
        self.assertIn('DENS_NPOS = 0', get_density[call:])

        driver = open(pjoin(_pickle_path,
                            'improve_ps_density_driver.f')).read()
        driver = driver.replace('__PFX__', prefix)
        driver_path = pjoin(proc_dir, 'improve_ps_density_driver.f')
        open(driver_path, 'w').write(driver)

        exe = pjoin(proc_dir, 'improve_ps_density')
        compile = subprocess.Popen(
            ['gfortran', '-ffixed-line-length-132',
             '-I%s' % proc_dir, '-I%s' % pjoin(out_dir, 'SubProcesses'),
             driver_path, pjoin(proc_dir, 'improve_ps.f'), '-o', exe],
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, cwd=proc_dir)
        (out, _) = compile.communicate()
        self.assertEqual(compile.returncode, 0,
                         'could not build the improve_ps driver:\n%s'
                         % out.decode())

        run = subprocess.Popen([exe], stdout=subprocess.PIPE,
                               stderr=subprocess.STDOUT, cwd=proc_dir)
        (out, _) = run.communicate()
        out = out.decode()
        self.assertEqual(run.returncode, 0, out)

        results = [l.split() for l in out.split('\n')
                   if l.startswith('RESULT ')]
        # 10 points x 4 cases x 2 ImprovePSPoint x 2 entry points x 2 legs
        self.assertEqual(len(results), 320, out)
        density_legs = {'2': ('3', '4'), '3': ('3',), '4': ('4',)}
        control_twisted = 0
        for _, entry, point, case, mode, leg, px, py in results:
            pt_is_zero = float(px) == 0.0 and float(py) == 0.0
            if case == '1':
                control_twisted += not pt_is_zero
            elif leg in density_legs[case]:
                self.assertTrue(pt_is_zero,
                    'improve_ps gave the density leg %s a p_T (point %s, '
                    'density legs %s, ImprovePSPoint=%s, entry %s): '
                    'px = %s, py = %s' % (leg, point, density_legs[case],
                                          mode, entry, px, py))
        # without the fix the residual lands on leg 3 or 4: the check bites
        self.assertGreater(control_twisted, 0, out)

    def test_standalone_cpp_virtual(self):
        """`output standalone` ([virt=QCD]) gives the values of MadLoop.

        The Fortran reads the phase-space point of the C++ check program.
        Each flavour of a grouped process is compared with its own ungrouped
        Fortran process, then the quadruple precision with the double one.
        """
        fields = ('born', 'finite', '1eps', '2eps')

        def values(text):
            """The values printed for each flavour"""
            columns = [[float(value) for value in re.findall(
                r'Matrix element %s *= *(\S+)' % field, text)] for field in fields]
            self.assertTrue(columns[0], text)
            self.assertEqual({len(column) for column in columns}, {len(columns[0])})
            return list(zip(*columns))

        def compare(found, expected, tolerance):
            for mine, reference in zip(found, expected):
                self.assertLess(abs(mine[0] - reference[0]), tolerance * abs(reference[0]))
                size = sum(abs(value) for value in reference[1:])
                for one, other in zip(mine[1:], reference[1:]):
                    self.assertLess(abs(one - other), tolerance * size)

        cpp, fortran = pjoin(self.tmpdir, 'ML_cpp'), pjoin(self.tmpdir, 'ML_fortran')
        self.addCleanup(self.do, 'set nlo_flavor_grouping %s --no_save'
                        % self.interface.options['nlo_flavor_grouping'])
        self.do('set nlo_flavor_grouping True --no_save')
        self.do('import model loop_sm')
        self.do('define q = u d')
        self.do('define q~ = u~ d~')
        self.do('generate q q~ > e+ e- [virt=QCD]')
        self.do('output standalone %s -f' % cpp)
        self.do('set nlo_flavor_grouping False --no_save')
        self.do('import model loop_sm')
        self.do('generate d d~ > e+ e- [virt=QCD]')
        self.do('add process u u~ > e+ e- [virt=QCD]')
        self.do('output standalone_fortran %s -f' % fortran)

        [cpp_dir] = glob.glob(pjoin(cpp, 'SubProcesses', 'P[0-9]*'))
        self.assertFalse(glob.glob(pjoin(cpp_dir, '*.f')))
        # as a user does, from SubProcesses
        self._run_checked(['make'], pjoin(cpp, 'SubProcesses'))
        with open(pjoin(cpp_dir, 'LoopProcess.h')) as stream:
            rows = re.findall(r'\{ (-?\d+), -?\d+, -11, 11 \}', stream.read())
        self.assertEqual(sorted(rows), ['1', '2'])
        point = pjoin(self.tmpdir, 'ML_point')
        text = self._run_checked(['./check_sa.exe', '--dump-momenta', point], cpp_dir)
        with open(point, 'rb') as stream:
            momenta = struct.unpack('16d', stream.read())
        self.assertEqual(re.findall(r'return code *= *(\d)', text), ['2', '2'], text)
        found = values(text)
        self.assertEqual(len(found), 2)
        expected = []
        for row in rows:
            [p_dir] = glob.glob(pjoin(fortran, 'SubProcesses', 'P*_%s_epem'
                                      % {'1': 'ddx', '2': 'uux'}[row]))
            with open(pjoin(p_dir, 'PS.input'), 'w') as stream:
                for leg in range(4):
                    stream.write(' '.join('%.17e' % x for x in momenta[4*leg:4*leg+4]) + '\n')
            check_sa = pjoin(p_dir, 'check_sa.f')
            with open(check_sa) as stream:
                source = stream.read()
            self.assertIn('PARAMETER (READPS = .FALSE.)', source)
            with open(check_sa, 'w') as stream:
                stream.write(source.replace('PARAMETER (READPS = .FALSE.)',
                                            'PARAMETER (READPS = .TRUE.)'))
            self._run_checked(['make', 'check'], p_dir)
            expected += values(self._run_checked(['./check'], p_dir))
        # the two flavours differ (the photon and the Z)
        self.assertGreater(abs(expected[0][0] - expected[1][0]), 1e-2 * expected[0][0])
        compare(found, expected, 1e-9)

        # with a threshold of 0 no accuracy is good enough, not even the 0 that
        # NinjaRS finds at this point: quadruple precision (the tens digit of
        # the code, 4 while the filters are set up), declared unstable as well
        card = pjoin(cpp, 'Cards', 'MadLoopParams.dat')
        with open(card) as stream:
            params, changed = re.subn(r'(#MLStabThres\s*\n)[^\n]*', r'\g<1>0.0d0', stream.read())
        self.assertEqual(changed, 1)
        with open(card, 'w') as stream:
            stream.write(params)
        text = self._run_checked(['./check_sa.exe'], cpp_dir)
        self.assertEqual(len(re.findall(r'return code *= *4[24]\d', text)), 2, text)
        compare(values(text), found, 1e-9)

    def test_polarised_rotation_stability_leg_at_rest(self):
        """MadLoop's rotation stability test must remain a symmetry when a
        polarised massive particle is exactly at rest.

        A one-leg me_frame puts the selected particle at rest, and HELAS then
        takes its spin axis from the frame z axis instead of its momentum.
        NRotations_DP/QP used to re-evaluate the loop after axis permutations
        that move z, i.e. in a different polarisation state. On
        u u~ > z{0} z{0} [virt=QCD] with leg 3 at rest this returned code 420
        (EPS), a relative accuracy of 6.1, and a finite part 56%% off.
        ROTATE_PS now rotates about z whenever a leg is exactly at rest.

        The point is the boost_to_frame configuration: a c.m. point boosted
        into the rest frame of leg 3, its three-momentum then set to exactly
        zero.
        """
        import math
        out_dir = pjoin(self.tmpdir, 'ML_rotation_at_rest')
        self.do('import model loop_sm')
        self.do('generate u u~ > z{0} z{0} [virt=QCD]')
        self.do('output standalone_fortran %s -f' % out_dir)
        proc_dir = pjoin(out_dir, 'SubProcesses', 'P0_uux_z0z0')

        # check reads PS.input only when READPS is set
        check_sa = pjoin(proc_dir, 'check_sa.f')
        text = open(check_sa).read()
        self.assertIn('PARAMETER (READPS = .FALSE.)', text)
        open(check_sa, 'w').write(text.replace('PARAMETER (READPS = .FALSE.)',
                                               'PARAMETER (READPS = .TRUE.)'))
        make = subprocess.Popen(['make', 'check'], stdout=subprocess.PIPE,
                                stderr=subprocess.STDOUT, cwd=proc_dir)
        (out, _) = make.communicate()
        self.assertEqual(make.returncode, 0, out.decode())

        mz = None
        in_mass = False
        for line in open(pjoin(out_dir, 'Cards', 'param_card.dat')):
            fields = line.split()
            if line.lower().startswith('block'):
                in_mass = fields[1].lower() == 'mass'
            elif in_mass and fields and fields[0] == '23':
                mz = float(fields[1])
        self.assertIsNotNone(mz)

        energy = 250.0
        k = math.sqrt(energy**2 - mz**2)
        theta, phi = 0.7, 0.3
        p3 = [energy, k*math.sin(theta)*math.cos(phi),
              k*math.sin(theta)*math.sin(phi), k*math.cos(theta)]
        ps = [[energy, 0., 0., energy], [energy, 0., 0., -energy],
              p3, [energy, -p3[1], -p3[2], -p3[3]]]
        beta = [p3[i]/p3[0] for i in (1, 2, 3)]
        beta2 = sum(b*b for b in beta)
        gamma = 1.0/math.sqrt(1.0 - beta2)
        def boost(p):
            bp = sum(beta[i]*p[i+1] for i in range(3))
            shift = (gamma - 1.0)*bp/beta2 - gamma*p[0]
            return [gamma*(p[0] - bp)] + [p[i+1] + shift*beta[i]
                                          for i in range(3)]
        at_rest = [boost(p) for p in ps]
        at_rest[2] = [mz, 0.0, 0.0, 0.0]

        def write_point(point):
            with open(pjoin(proc_dir, 'PS.input'), 'w') as handle:
                for p in point:
                    handle.write(' '.join('%.17E' % x for x in p) + '\n')

        params = [f for f in glob.glob(pjoin(out_dir, '**', 'MadLoopParams.dat'),
                                       recursive=True)
                  if 'default' not in os.path.basename(f)]
        self.assertTrue(params)

        def evaluate(nrot):
            for path_ in params:
                lines = open(path_).read().split('\n')
                for key in ('#NRotations_DP', '#NRotations_QP'):
                    lines[lines.index(key) + 1] = str(nrot)
                open(path_, 'w').write('\n'.join(lines))
            run = subprocess.Popen(['./check'], stdout=subprocess.PIPE,
                                   stderr=subprocess.STDOUT, cwd=proc_dir)
            (out, _) = run.communicate()
            out = out.decode()
            self.assertEqual(run.returncode, 0, out)
            # check evaluates the point NPSPOINTS times; the last one is
            # past MadLoop's initialisation
            finite = [float(l.split()[4]) for l in out.split('\n')
                      if 'Matrix element finite' in l][-1]
            # no accuracy line while MadLoop is still initialising
            accuracy = ([float(l.split()[3]) for l in out.split('\n')
                         if 'Relative accuracy' in l] or [None])[-1]
            code = [int(l.split()[-1]) for l in out.split('\n')
                    if 'MadLoop return code' in l][-1]
            return finite, accuracy, code

        # Leave MadLoop's initialisation stage (return code 1xx, filters not
        # yet written) on an ordinary point, so both measured evaluations
        # below run the real stability test.
        write_point(ps)
        for attempt in range(6):
            code = evaluate(0)[2]
            if code // 100 != 1:
                break
        self.assertNotEqual(code // 100, 1,
            'MadLoop did not leave its initialisation stage: code %d' % code)

        write_point(at_rest)
        finite0, _, code0 = evaluate(0)
        finite2, accuracy2, code2 = evaluate(2)
        self.assertEqual(code0 // 100, 2,
            'reference evaluation not stable: return code %d' % code0)
        self.assertEqual(code2 // 100, 2,
            'rotations flagged the at-rest point: return code %d, relative '
            'accuracy %.2e' % (code2, accuracy2))
        self.assertLess(accuracy2, 1e-6)
        self.assertLess(abs(finite2/finite0 - 1.0), 1e-8,
            'rotations changed the finite part: %.16e vs %.16e'
            % (finite2, finite0))

    def test_generate_output_semicolon_preserves_loop_process(self):
        """Regression test for combined generate/output in one command line."""

        with self.assertRaises(InvalidCmd) as ctx:
            self.interface.exec_cmd(
                'import model sm;generate e+ e- > t t~ [virt=QCD]; output bad>path',
                precmd=True,
                errorhandling=False
            )

        self.assertIn('not allowed in the output path', str(ctx.exception))
        self.assertNotIn('No processes generated', str(ctx.exception))
        self.assertTrue(self.interface._curr_amps)

    def test_loop_nc_memo_not_poisoned_across_generations(self):
        """Two loop generations in one process. The first one runs with
        compute_loop_nc=False; it must not pin loop_Nc_power in the
        process-wide color memo for the loop-induced generation that follows,
        which needs the real value to write coloramps.inc.

        Value-level discrimination lives in the unit test
        (test_color_amp.LoopNcMemoTest); this one guards the reported crash."""

        # The poisoning generation must be the one that fills the memo: if a
        # good value lands first the poisoning is inert and this test would
        # pass on a broken tree.
        color_amp.ColorBasis._canonical_dict.clear()

        self.do('import model loop_sm')
        self.do('generate g g > h [sqrvirt=QCD]')
        self.do('output standalone_fortran %s -f' % pjoin(self.tmpdir, 'sqrvirt'))

        self.do('generate g g > h [noborn=QCD]')
        self.do('output madevent %s -f' % pjoin(self.tmpdir, 'noborn'))

        coloramps = glob.glob(pjoin(self.tmpdir, 'noborn', 'SubProcesses',
                                    'P*', 'coloramps.inc'))
        self.assertTrue(coloramps)
        for f in coloramps:
            self.assertIn('ICOLAMP', open(f).read())

    def test_ML_loop_filter_survives_a_boost(self):
        """A loop amplitude vanishing for a W at rest need not vanish in
        another frame, even when the main helicity filter is disabled.
        """
        with tempfile.TemporaryDirectory(prefix='madloop_frame_') as tmpdir:
            output_dir = pjoin(tmpdir, 'MLProcess')
            for command in ('set loop_optimized_output False --no_save',
                            'import model loop_sm',
                            'generate u d~ > w+ [virt=QCD]',
                            'output %s -f' % output_dir):
                self.interface.exec_cmd(command, errorhandling=False,
                                        printcmd=False, precmd=True, postcmd=True)

            proc_dir = pjoin(output_dir, 'SubProcesses', 'P0_udx_wp')
            resources = pjoin(output_dir, 'SubProcesses', 'MadLoop5_resources')
            with open(pjoin(proc_dir, 'proc_prefix.txt')) as stream:
                prefix = stream.read().strip()
            with open(pjoin(_pickle_path, 'madloop_loop_filter_frame_driver.f')) as stream:
                driver = stream.read().replace('__PFX__', prefix)
            # Use the generated makefile to link the driver with the same model,
            # helicity amplitudes and reduction library as the standalone check.
            with open(pjoin(proc_dir, 'check_sa.f'), 'w') as stream:
                stream.write(driver)
            for directory, command in (
                    (pjoin(output_dir, 'Source'), ['make', 'libdhelas', 'libmodel']),
                    (proc_dir, ['make', 'check'])):
                build = subprocess.run(command, cwd=directory,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                self.assertEqual(build.returncode, 0, build.stdout.decode())

            card_path = pjoin(output_dir, 'Cards', 'MadLoopParams.dat')
            card = banner.MadLoopParam(card_path)
            card['UseLoopFilter'] = True
            card['MLReductionLib'] = '1'
            card['CheckCycle'] = 3
            # Test the loop filter independently of the main helicity filter:
            # a guard nested inside HelicityFilterLevel != 0 misses level zero.
            for level in (0, 2):
                with self.subTest(HelicityFilterLevel=level):
                    card['HelicityFilterLevel'] = level
                    card.write(card_path)
                    for name in ('HelFilter.dat', 'LoopFilter.dat'):
                        filename = pjoin(resources, prefix + name)
                        if os.path.exists(filename):
                            os.remove(filename)
                    run = subprocess.run([pjoin(proc_dir, 'check')], cwd=proc_dir,
                                         stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
                    out = run.stdout.decode()
                    self.assertEqual(run.returncode, 0, out)
                    results = [line.split() for line in out.splitlines()
                               if line.startswith('RESULT ')]
                    self.assertEqual(len(results), 1, out)
                    values = [float(value) for value in results[0][1:]]
                    self.assertEqual(len(values), 6, out)
                    filtered, unfiltered = values[:3], values[3:]
                    self.assertNotEqual(unfiltered[0], 0., out)
                    for actual, expected in zip(filtered, unfiltered):
                        self.assertLess(abs(actual - expected),
                                        1e-10 * abs(expected), out)
                    # MadLoop's Python initializer still requires this file
                    # when the card requested filtering but all loops are kept.
                    with open(pjoin(resources, prefix + 'LoopFilter.dat')) as stream:
                        loop_filter = stream.read().split()
                    self.assertTrue(loop_filter)
                    self.assertEqual(set(loop_filter), {'T'})

    def test_ML_check_full_epem_ttx(self):
        """ Test that check full e+ e- > t t~ works fine """
        
        self.setup_logFile_for_logger('madgraph.check_cmd')
        try:
            cmd = os.getcwd()
            self.do('import model loop_sm')
            self.do('check full -reuse e+ e- > t t~ [virt=QCD]')
            self.assertEqual(cmd, os.getcwd())
            self.assertTrue(path.isfile(pjoin(MG5DIR,'TMP_CHECK',\
                                            'SubProcesses/P0_epem_ttx/result.dat')))
            shutil.rmtree(pjoin(MG5DIR,'TMP_CHECK'))
            self.assertTrue(path.isfile(self.tmp_path['madgraph.check_cmd']))
            res = open(self.tmp_path['madgraph.check_cmd']).read()
            # Needs the loop_sm feynman model to successfully run the gauge check.
            # self.assertTrue('Gauge results' in res)
            self.assertIn('Lorentz invariance results', res)
            self.assertIn('Process permutation results:', res)
            self.assertIn('Gauge results', res)
            self.assertIn('Summary: passed', res)
            self.assertIn('Passed', res)
            self.assertNotIn('Failed', res)
            self.assertNotIn('1/1 failed', res)
            self.assertIn('1/1 passed', res)
        except:
            self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)
            raise
        self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)

    def test_ML_gauge_invariance_epem_ttx_all_modes(self):
        """Cross-check e+ e- > t t~ [virt=QCD] in all four combinations
        of gauge (Feynman/Unitary) and output mode (optimized/non-optimized).

        The matrix element squared should be identical (up to numerical
        noise) across all four combinations.  In particular, the
        non-optimized Unitary path goes through the bare-L ALOHA helpers
        and the type(aloha) / type(mp_aloha) WL wavefunction arrays — it
        is the path that the recent refactor specifically targets, and
        any layout / accessor mismatch there will show up as a finite
        relative deviation from the other three configurations."""

        import aloha
        import madgraph.various.process_checks as pcheck
        import madgraph.loop.loop_diagram_generation as ldg
        import madgraph.loop.loop_helas_objects as lho

        self.setup_logFile_for_logger('madgraph.check_cmd')
        try:
            self.do('import model loop_sm')

            # Build the loop amplitude once; we reuse it in every mode.
            self.interface.exec_cmd('generate e+ e- > t t~ [virt=QCD]')
            process = self.interface._curr_amps[0].get('process')

            cuttools_dir = pjoin(MG5DIR, 'vendor', 'CutTools')
            mg_options = self.interface.options

            orig_optimized = mg_options.get('loop_optimized_output')
            orig_unitary = aloha.unitary_gauge

            # Generate a shared phase-space point so the four evaluations
            # are comparable.
            tmp_evaluator = pcheck.LoopMatrixElementEvaluator(
                cuttools_dir=cuttools_dir,
                cmd=self.interface,
                model=self.interface._curr_model,
                auth_skipping=False,
                output_path=MG5DIR,
                reuse=False)
            shared_p, _ = tmp_evaluator.get_momenta(process)

            results = {}
            try:
                for optimized in (True, False):
                    for unitary in (False, True):
                        label = ('opt' if optimized else 'noopt') + \
                                ('_unitary' if unitary else '_feynman')

                        aloha.unitary_gauge = unitary
                        mg_options['loop_optimized_output'] = optimized

                        amplitude = ldg.LoopAmplitude(process)
                        matrix_element = lho.LoopHelasMatrixElement(
                            amplitude, optimized_output=optimized)

                        # Each evaluator gets its own temporary export
                        # directory; do not let proliferation reuse a
                        # directory generated under a different gauge.
                        for d in misc.glob('TMP_CHECK*', MG5DIR):
                            if path.isdir(d):
                                shutil.rmtree(d, ignore_errors=True)
                        evaluator = pcheck.LoopMatrixElementEvaluator(
                            cuttools_dir=cuttools_dir,
                            cmd=self.interface,
                            model=self.interface._curr_model,
                            auth_skipping=False,
                            output_path=MG5DIR,
                            reuse=False)

                        data = evaluator.evaluate_matrix_element(
                            matrix_element, p=shared_p,
                            output='jamp')
                        self.assertIsNotNone(
                            data,
                            '%s: evaluator returned None' % label)
                        self.assertIn(
                            'm2', data,
                            '%s: no m2 key in evaluator output' % label)
                        results[label] = data['m2']

                        for d in misc.glob('TMP_CHECK*', MG5DIR):
                            if path.isdir(d):
                                shutil.rmtree(d, ignore_errors=True)
            finally:
                mg_options['loop_optimized_output'] = orig_optimized
                aloha.unitary_gauge = orig_unitary

            # All four answers should agree to a few parts per million.
            self.assertEqual(len(results), 4)
            ref_label, ref_value = next(iter(results.items()))
            tol = 1e-6
            for label, value in results.items():
                denom = max(abs(value), abs(ref_value), 1e-30)
                relerr = abs(value - ref_value) / denom
                self.assertLess(
                    relerr, tol,
                    'm2 mismatch: %s=%.10e vs %s=%.10e (relerr=%.3e). '
                    'Full table: %s' %
                    (label, value, ref_label, ref_value, relerr, results))
        except:
            self.setup_logFile_for_logger('madgraph.check_cmd', restore=True)
            raise
        self.setup_logFile_for_logger('madgraph.check_cmd', restore=True)

    def test_ML_check_timing_epem_ttx(self):
        """ Test that check timing e+ e- > t t~ works fine """
        
        self.setup_logFile_for_logger('madgraph.check_cmd')
        try:
            cmd = os.getcwd()
            self.do('import model loop_sm')
            if path.isdir(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx')):
                shutil.rmtree(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx'))
            # Make sure it works for an initial run
            self.do('check timing -reuse e+ e- > t t~ [virt=QCD]')
            self.assertEqual(cmd, os.getcwd())
            self.assertTrue(path.isdir(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx')))
            self.assertTrue(path.isfile(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx',\
                                            'SubProcesses/P0_epem_ttx/result.dat')))
            self.assertTrue(path.isfile(self.tmp_path['madgraph.check_cmd']))
            res = open(self.tmp_path['madgraph.check_cmd']).read()
            self.assertIn('Generation time total', res)
            self.assertIn('Executable size', res)
            self.assertTrue(not 'NA' in res)
            
            # Now for a Reuse-run
            self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)
            self.setup_logFile_for_logger('madgraph.check_cmd')
            self.do('check timing -reuse e+ e- > t t~ [virt=QCD]')
            self.assertEqual(cmd, os.getcwd())
            self.assertTrue(path.isdir(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx')))
            self.assertTrue(path.isfile(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx',\
                                            'SubProcesses/P0_epem_ttx/result.dat')))
            shutil.rmtree(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx'))
            self.assertTrue(path.isfile(self.tmp_path['madgraph.check_cmd']))
            res = open(self.tmp_path['madgraph.check_cmd']).read()
            self.assertIn('Generation time total', res)
            self.assertIn('Executable size', res)
            self.assertLessEqual(res.count('NA'), 10)
        except:
            self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)
            if path.isdir(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx')):
                shutil.rmtree(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx'))
            raise
        self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)

    def test_ML_check_profile_epem_ttx(self):
        """ Test that check profile e+ e- > t t~ works fine """

        self.setup_logFile_for_logger('madgraph.check_cmd')
        try:
            cmd = os.getcwd()
            self.do('import model loop_sm')
            if path.isdir(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx')):
                shutil.rmtree(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx'))
            
            # Make sure it works for an initial run
            self.do('check profile -reuse e+ e- > t t~ [virt=QCD]')
            self.assertEqual(cmd, os.getcwd())
            self.assertTrue(path.isdir(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx')))
            self.assertTrue(path.isfile(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx',\
                                            'SubProcesses/P0_epem_ttx/result.dat')))
            self.assertTrue(path.isfile(self.tmp_path['madgraph.check_cmd']))
            res = open(self.tmp_path['madgraph.check_cmd']).read()
            self.assertIn('Generation time total', res)
            self.assertIn('Executable size', res)
            self.assertIn('Tool (DoublePrec for CT)', res)
            self.assertIn('Number of Unstable PS points', res)
            self.assertLessEqual(res.count('NA'), 3)

            # Now for a Reuse-run
            self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)
            self.setup_logFile_for_logger('madgraph.check_cmd')
            self.do('check profile -reuse e+ e- > t t~ [virt=QCD]')
            self.assertEqual(cmd, os.getcwd())
            self.assertTrue(path.isdir(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx')))
            self.assertTrue(path.isfile(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx',\
                                            'SubProcesses/P0_epem_ttx/result.dat')))
            shutil.rmtree(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx'))
            self.assertTrue(path.isfile(self.tmp_path['madgraph.check_cmd']))
            res = open(self.tmp_path['madgraph.check_cmd']).read()
            self.assertIn('Generation time total', res)
            self.assertIn('Executable size', res)
            self.assertIn('Tool (DoublePrec for CT)', res)
            self.assertIn('Number of Unstable PS points', res)
            self.assertLessEqual(res.count('NA'), 11)
        except:
            self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)
            if path.isdir(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx')):
                shutil.rmtree(pjoin(MG5DIR,'SAVEDTMP_CHECK_epem_ttx'))
            raise
        self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)

    def test_ML_check_cms_al_lvlvlx_LO(self):
        """ Test that check cms a l- > l- vl vl~ passes at leading order."""

        try:
            self.setup_logFile_for_logger('madgraph.check_cmd')
            cwd = os.getcwd()
            # Disable flavor grouping so multiparticles like l- expand to
            # individual flavors (e-, mu-) rather than the merged _lepton PDG.
            # Merged particles are not supported for CMS checks and would cause
            # only a single merged process to be tested instead of all flavor
            # combinations.
            self.do('set apply_flavor_grouping False')
            # Change this when we will make the CMS-ready EW model the default
            self.do('import model sm')
            self.do('define l- = e- mu-')
            self.do('define l+ = e+ mu+')
            self.do('define vl = ve vm vt')   
            self.do('define vl~ = ve~ vm~ vt~')       
            # Make sure it works for an initial run
            command = 'check cms -reuse a l- > l- vl vl~ '
            options = {'name':'acceptance_test_alm_lmvlvlx_LO',
                       'lambdaCMS':'(1.0e-5,2)',
                       'show_plot':'False',
                       'seed':'666',
                       'resonances':'all',
                       'recompute_width':'first_time',
                       'report':'full'}
            self.do(command+' '.join('--%s=%s'%(opt, value) for opt, value in 
                                                               options.items()))
            self.assertEqual(cwd, os.getcwd())
            self.assertTrue(path.isfile(self.tmp_path['madgraph.check_cmd']))
            res = open(self.tmp_path['madgraph.check_cmd']).read()
            self.assertEqual(res.count('=== FAILED ==='), 0)
            self.assertEqual(res.count('=== PASSED ==='), 10)
            self.assertIn('Summary: 10/10 passed.', res)
            self.assertTrue(path.isfile(pjoin(MG5DIR,
                                            'acceptance_test_alm_lmvlvlx_LO.log')))
            res = open(pjoin(MG5DIR,'acceptance_test_alm_lmvlvlx_LO.log')).read()
            self.assertEqual(res.count('=== FAILED ==='), 0)
            self.assertEqual(res.count('=== PASSED ==='), 10)
            self.assertIn('Summary: 10/10 passed.', res)
            self.assertTrue(path.isfile(pjoin(MG5DIR,
                                         'acceptance_test_alm_lmvlvlx_LO.pkl')))
            
            # Now for a reuse run using --analyze
            self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)
            self.setup_logFile_for_logger('madgraph.check_cmd')
            os.remove(pjoin(MG5DIR,'acceptance_test_alm_lmvlvlx_LO.log'))
            self.do('check cms --analyze=%s --show_plot=False --report=full'%
                             pjoin(MG5DIR,'acceptance_test_alm_lmvlvlx_LO.pkl'))
            self.assertEqual(cwd, os.getcwd())
            self.assertTrue(path.isfile(self.tmp_path['madgraph.check_cmd']))
            res = open(self.tmp_path['madgraph.check_cmd']).read()
            self.assertEqual(res.count('=== FAILED ==='), 0)
            self.assertEqual(res.count('=== PASSED ==='), 10)
            self.assertIn('Summary: 10/10 passed.', res)
            self.assertTrue(path.isfile(pjoin(MG5DIR,
                                         'acceptance_test_alm_lmvlvlx_LO.pkl')))
            
            # Finally rerun it but this time using lambda_diff_power = 2
            self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)
            self.setup_logFile_for_logger('madgraph.check_cmd')
            os.remove(pjoin(MG5DIR,'acceptance_test_alm_lmvlvlx_LO.pkl'))
            options['diff_lambda_power']='2'
            self.do(command+' '.join('--%s=%s'%(opt, value) for opt, value in 
                                                               options.items()))
            self.assertEqual(cwd, os.getcwd())
            self.assertTrue(path.isfile(self.tmp_path['madgraph.check_cmd']))
            res = open(self.tmp_path['madgraph.check_cmd']).read()
            self.assertEqual(res.count('=== FAILED ==='), 6)
            self.assertEqual(res.count('=== PASSED ==='), 4)
            self.assertIn('Summary: 4/10 passed, failed checks are for:', res)
            self.assertTrue(path.isfile(pjoin(MG5DIR,
                                         'acceptance_test_alm_lmvlvlx_LO.log')))
            res = open(pjoin(MG5DIR,'acceptance_test_alm_lmvlvlx_LO.log')).read()
            self.assertEqual(res.count('=== FAILED ==='), 6)
            self.assertEqual(res.count('=== PASSED ==='), 4)
            self.assertIn('Summary: 4/10 passed, failed checks are for:', res)
            self.assertTrue(path.isfile(pjoin(MG5DIR,
                                         'acceptance_test_alm_lmvlvlx_LO.pkl')))

            # Clean up duties
            os.remove(pjoin(MG5DIR,'acceptance_test_alm_lmvlvlx_LO.log'))
            os.remove(pjoin(MG5DIR,'acceptance_test_alm_lmvlvlx_LO.pkl'))
        except Exception as e:
            try:
                self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)
                os.remove(pjoin(MG5DIR,'acceptance_test_alm_lmvlvlx_LO.log'))
                os.remove(pjoin(MG5DIR,'acceptance_test_alm_lmvlvlx_LO.pkl'))
            except:
                pass
            raise e
        self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)

    def test_ML_check_cms_aem_emvevex(self):
        """ Test that check cms a e- > e- ve ve~ [virt=QCD QED] works fine """

        self.setup_logFile_for_logger('madgraph.check_cmd')
        files = ['acceptance_test_aem_emvevex.pkl',
                 'acceptance_test_aem_emvevex.log',
                 'acceptance_test_aem_emvevex_widths_increased.pkl',
                 'acceptance_test_aem_emvevex_widths_increased.log']
        for f in files:
            if os.path.exists(f):
                os.remove(f)
                
        output_name = 'SAVEDTMP_CHECK_acceptance_test_aem_emvevex__%s__'
        
        try:
            cwd = os.getcwd()
            
            # Change this when we will make the CMS-ready EW model the default
            self.do('import model loop_qcd_qed_sm')
            for mode in ['NWA','CMS']:
                if path.isdir(pjoin(MG5DIR,output_name%mode)):
                    shutil.rmtree(pjoin(MG5DIR,output_name%mode))
            
            # Make sure it works for an initial run
            command = 'check cms -reuse a e- > e- ve ve~ [virt=QCD QED] '
            options = {'name':'acceptance_test_aem_emvevex',
                       'lambdaCMS':'(1.0e-6,2)',
                       'show_plot':'False',
                       'seed':'666',
                       'resonances':'2',
                       'recompute_width':'first_time',
                       'report':'full'}
            cmd = command+' '.join('--%s=%s'%(opt, value) for opt, value in 
                                                                options.items())
            
            #print "Running first CMS check cmd: %s" %cmd
            self.do(cmd)
            self.assertEqual(cwd, os.getcwd())
            for mode in ['NWA','CMS']:
                self.assertTrue(path.isdir(pjoin(MG5DIR,output_name%mode)))
            self.assertTrue(path.isfile(pjoin(MG5DIR,
                                            'acceptance_test_aem_emvevex.pkl')))
            self.assertTrue(path.isfile(self.tmp_path['madgraph.check_cmd']))
            res = open(self.tmp_path['madgraph.check_cmd']).read()
            self.assertEqual(res.count('=== FAILED ==='), 0)
            self.assertEqual(res.count('=== PASSED ==='), 2)
            self.assertTrue(path.isfile(pjoin(MG5DIR,
                                            'acceptance_test_aem_emvevex.log')))
            res = open(pjoin(MG5DIR,'acceptance_test_aem_emvevex.log')).read()
            self.assertEqual(res.count('=== FAILED ==='), 0)
            self.assertEqual(res.count('=== PASSED ==='), 2)
                        
            # Now for a Reuse-run with the widths modified by 1%
            self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)
            self.setup_logFile_for_logger('madgraph.check_cmd')
            # Now copy the card with recomputed widths in it
            for mode in ['NWA','CMS']:
                self.assertTrue(path.isfile(pjoin(MG5DIR,output_name%mode,
                                   'Cards','param_card.dat_recomputed_widths')))
                shutil.copy(pjoin(MG5DIR,output_name%mode,'Cards',
                                     'param_card.dat_recomputed_widths'),
                        pjoin(MG5DIR,output_name%mode,'Cards','param_card.dat'))
            options['tweak']='allwidths->1.1*allwidths(widths_increased)'
            options['recompute_width']='never'
            cmd = command+' '.join('--%s=%s'%(opt, value) for opt, value in 
                                                                options.items())
            # print "Running second CMS check cmd: ",cmd
            self.do(cmd)
            self.assertEqual(cwd, os.getcwd())
            self.assertTrue(path.isfile(pjoin(MG5DIR,
                           'acceptance_test_aem_emvevex_widths_increased.pkl')))
            self.assertTrue(path.isfile(self.tmp_path['madgraph.check_cmd']))
            res = open(self.tmp_path['madgraph.check_cmd']).read()
            self.assertEqual(res.count('=== FAILED ==='), 2)
            self.assertEqual(res.count('=== PASSED ==='), 0)
            self.assertTrue(path.isfile(pjoin(MG5DIR,
                           'acceptance_test_aem_emvevex_widths_increased.log')))
            res = open(pjoin(MG5DIR,
                     'acceptance_test_aem_emvevex_widths_increased.log')).read()
            self.assertEqual(res.count('=== FAILED ==='), 2)
            self.assertEqual(res.count('=== PASSED ==='), 0)
        
            # Clean up duties
            for mode in ['NWA','CMS']:
                shutil.rmtree(pjoin(MG5DIR,output_name%mode))
            for file in files:
                try:
                    os.remove(pjoin(MG5DIR,file))
                except:
                    pass
            self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)

        except KeyError as e:
            self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)
            for mode in ['NWA','CMS']:
                try:
                    shutil.rmtree(pjoin(MG5DIR,output_name%mode))
                except:
                    pass
            for f in files:
                try:
                    os.remove(pjoin(MG5DIR,f))
                except:
                    pass
            raise e
        self.setup_logFile_for_logger('madgraph.check_cmd',restore=True)


    def test_density_mode_LI_validation(self):
        """
        This tests checks the convolution relation between the full matrix element
        and the density matrices of the production and the decay:
        M²_full = 3 · Σ_{λλ'} rho_prod(λ,λ')·rho_dec(λ,λ') / [(Q²-M_Z²)² + M_Z²Γ_Z²]
        The process is g g > (z > e+ e-) g, where the z is offshell.
        To check this relation we compute 5 events of g g > z* g that we decay with madspin,
        we then use the standalone mode to compute the density matrices of the decay and the production
        as well as the matrix element of the full process.
        This serves as a verification of the computation of density matrices at loop-induced level
        """

        import madgraph.various.Density_functions as dens
        rho_decay, rho_production = [], []
        matrix_elem_decay, matrix_elem_prod = [], []
        p2_decay, p2_production = [], []
        gammaz_decay, gammaz_production = 2.441404e+00, 2.441404e+00 #they are read from the param_card
        matrix_element_prod_and_decay = []

        ##First part, we need the matrix element of the full process g g > g e+ e-.
        # We will use the momenta and alphas/mu_r to generate the density matrices in standalone
        path_input = pjoin(MG5DIR, 'tests', 'input_files', 'madspin', 'unweighted_events_gg_epemg.lhe.gz')
        lhe = lhe_parser.EventFile(path_input)
        for event in lhe:
            momenta_full = []
            alphas = event.aqcd
            mu_r = event.scale
            # for each event we store the momenta of g g > z g into momenta_production
            momenta_full.append([event[0].E, event[0].px, event[0].py, event[0].pz]) # g
            momenta_full.append([event[1].E, event[1].px, event[1].py, event[1].pz]) # g
            momenta_full.append([event[2].E, event[2].px, event[2].py, event[2].pz]) # z
            momenta_full.append([event[3].E, event[3].px, event[3].py, event[3].pz]) # g
            momenta_full.append([event[4].E, event[4].px, event[4].py, event[4].pz]) # e+
            momenta_full.append([event[5].E, event[5].px, event[5].py, event[5].pz]) # e-

            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            self.do('import model loop_sm')
            self.do('generate g g > e+ e- g / a [sqrvirt=QCD]') ## Photon is removed to have only the z propagator
            self.run_cmd(f'output standalone_fortran {self.out_dir} -f')

            path_PS_card = pjoin(self.out_dir, "SubProcesses/P0_gg_epemg_no_a/PS.input")
            with open(path_PS_card, 'w') as psinput:
                psinput.write(str(momenta_full[0]).strip("[],") + "\n") #g
                psinput.write(str(momenta_full[1]).strip("[],") + "\n") #g
                psinput.write(str(momenta_full[4]).strip("[],") + "\n") #e+
                psinput.write(str(momenta_full[5]).strip("[],") + "\n") #e-
                psinput.write(str(momenta_full[3]).strip("[],") + "\n") #g

            # We cannot do output and launch at the same time because we need to modify PS.input beforehand
            text = f""" launch {self.out_dir}
            set param_card mu_r {mu_r}
            set param_card as {alphas}
            """

            command_card = open(f'{self.out_dir}/mg5_cmd_full.txt','w')
            command_card.write(text)
            command_card.close()

            logfile = 'test_madspin_full.log'
            subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'),
                            f'{self.out_dir}/mg5_cmd_full.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)

            with open(pjoin(self.out_dir, "SubProcesses/P0_gg_epemg_no_a/result.dat"), "r") as result:
                for line in result:
                    if line.strip()[:3] == 'FIN':
                        fin = float(line[3:].strip())
                    if line.strip()[:4] == '1EPS':
                        eps1 = float(line[4:].strip())
                    if line.strip()[:4] == '2EPS':
                        eps2 = float(line[4:].strip())

                matrix_element_prod_and_decay.append(fin + eps1 + eps2) #matrix element of the full process


            ##We now have the momenta for all the particles (including the offshell z) as well as alphas and mu_r
            # We can then compute the density matrices for the production part and the decay part.

            ## Production part, we run the standalone reweight module at loop-induced for the production g g > z* g [sqrvirt=QCD] to compute the production density matrix.
            momenta_production = [momenta_full[0], momenta_full[1], momenta_full[2], momenta_full[3]] # g g > z g

            p2_production.append(momenta_production[2][0]**2 - momenta_production[2][1]**2 - momenta_production[2][2]**2 - momenta_production[2][3]**2)

            # now that we have the momenta of the event, let us compute the production density matrix with the standalone mode
            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)
            self.do('import model loop_sm')
            self.do('generate g g > z* g  [sqrvirt=QCD]')
            self.run_cmd(f'output standalone_fortran {self.out_dir} --density=3 -f')

            path_PS_card = pjoin(self.out_dir, "SubProcesses/P0_gg_zg/PS.input")
            with open(path_PS_card, 'w') as psinput:
                psinput.write(str(momenta_production[0]).strip("[],") + "\n")
                psinput.write(str(momenta_production[1]).strip("[],") + "\n")
                psinput.write(str(momenta_production[2]).strip("[],") + "\n")
                psinput.write(str(momenta_production[3]).strip("[],") + "\n")

            # We cannot do output and launch at the same time because we need to modify PS.input beforehand
            text = f""" launch {self.out_dir}
            set param_card mu_r {mu_r}
            set param_card as {alphas}
            """

            command_card = open(f'{self.out_dir}/mg5_cmd_prod.txt','w')
            command_card.write(text)
            command_card.close()

            logfile = 'test_madspin_convolution.log'
            subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'),
                            f'{self.out_dir}/mg5_cmd_prod.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)


            with open(pjoin(self.out_dir, "SubProcesses/P0_gg_zg/result.dat"), "r") as result:
                for line in result:
                    if line.strip()[:3] == 'RHO':
                        rho_production_str = line.strip()[3:].strip()
            #The density matrix is written in the basis [-1, 0, +1] (the default setting)

            rho_production_str = rho_production_str.split()
            rho_production_float = [0.]*6
            for i in range(len(rho_production_str)):
                aux = rho_production_str[i].strip("()").split(",")
                rho_production_float[i] = float(aux[0]) + float(aux[1])*1j
            density_prod = dens.DensityMatrixObservables(rho_production_float)
            rho_production.append(density_prod.square_matrix())
            matrix_elem_prod.append(density_prod.get_trace())


            ### Decay part, we reweight the input_file of the decay z > e+ e- to get the density matrix of the decay
            momenta_decay = [momenta_full[2], momenta_full[4], momenta_full[5]] # z > e+ e-
            p2_decay.append(momenta_decay[0][0]**2 - momenta_decay[0][1]**2 - momenta_decay[0][2]**2 - momenta_decay[0][3]**2)

            if os.path.isdir(self.out_dir):
                shutil.rmtree(self.out_dir)

            self.do('generate z* > e+ e-')
            self.run_cmd(f'output standalone_fortran {self.out_dir} --density=1 -f')
            path_PS_card = pjoin(self.out_dir, "SubProcesses/P0_z_epem/PS.input")
            with open(path_PS_card, 'w') as psinput:
                psinput.write(str(momenta_decay[0]).strip("[],") + "\n")
                psinput.write(str(momenta_decay[1]).strip("[],") + "\n")
                psinput.write(str(momenta_decay[2]).strip("[],") + "\n")

            # We cannot do output and launch at the same time because we need to modify PS.input beforehand
            text = f""" launch {self.out_dir}
            set param_card as {alphas}
            """

            command_card = open(f'{self.out_dir}/mg5_cmd_decay.txt','w')
            command_card.write(text)
            command_card.close()

            logfile = 'test_madspin_convolution.log'
            subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'),
                            f'{self.out_dir}/mg5_cmd_decay.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)

            density_card_path = pjoin(self.out_dir, "SubProcesses/P0_z_epem/Density_matrix.dat")

            with open(density_card_path, "r") as result:
                density_matrix = []
                rho_text = result.readlines()[1].split()
                for i in range(len(rho_text)):
                    aux = rho_text[i].strip("()").split(",")
                    density_matrix.append(float(aux[0]) + float(aux[1])*1j)
            #The density matrix is written in the basis [-1, 0, +1] (the default setting)

            density_decay = dens.DensityMatrixObservables(density_matrix)
            rho_decay.append(density_decay.square_matrix())
            matrix_elem_decay.append(density_decay.get_trace())


        ###From here we have the density matrix of the production, the density matrix of the decay and the full matrix element, we have everything that we need

        def convolution(rho1, rho2):
            conv = 0.
            for i in range(len(rho1)):
                for j in range(len(rho1[0])):
                    conv += rho1[i][j] * rho2[i][j]
            return conv

        def propagator(Q2, mz, gammaz):
            return 1/((Q2 - mz**2)**2 + mz**2 * gammaz**2)

    #We check that the mass, the decay and the transferred momentum of the z are the same in the decay and the production for each of the 5 events
        for i in range(5):
            self.assertAlmostEqual(p2_decay[i], p2_production[i], places=7)
            comparison = 3 * propagator(p2_decay[i], 9.118800e+01, gammaz_decay) * convolution(rho_production[i], rho_decay[i])
            self.assertAlmostEqual(comparison.imag, 0., places=12)
            self.assertAlmostEqual(matrix_element_prod_and_decay[i], comparison.real)


    def test_standalone_rw_tree_then_virt(self):
        """The calls of a tree standalone_rw output (fk_ tag of the widths)
        must not leak into the next MadLoop output (NLO reweighting)"""

        self.do('import model loop_sm')
        self.do('generate u u~ > e+ e-')
        self.do('output standalone_rw %s -f' % pjoin(self.tmpdir, 'TREE'))
        self.do('generate u u~ > e+ e- [virt=QCD]')
        self.do('output standalone_rw %s -f' % pjoin(self.tmpdir, 'VIRT'))

        born = open(pjoin(self.tmpdir, 'VIRT', 'SubProcesses', 'P0_uux_epem',
                          'born_matrix.f')).read()
        self.assertEqual([l.strip() for l in born.split('\n') if 'FK_' in l.upper()], [])
        self.assertIn('MDL_MZ,MDL_WZ,', born)

    def test_density_mode_loop_induced_standalone1(self):
        """ Testing the density mode in standalone mode for loop induced.
            Process: g g > h [sqrvirt=QCD]
            We check the value of the non-normalised density matrix, its trace and the matrix element computed independently from the density matrix.
        """

        short_path = '/tmp/test1' #we use this path because there is a problem when using paths that are too long

        if os.path.isdir(short_path):
            shutil.rmtree(short_path)

        self.do('import model loop_sm')
        self.do('generate g g > h  [sqrvirt=QCD]')
        self.run_cmd(f'output standalone_fortran {short_path} --density=1,2 -f') # we need run_cmd here, else HelicityFilterLevel is not set to 1.
        self.run_cmd(f'launch {short_path} -f ')

        devnull = open(os.devnull,'w')    
        logfile = os.path.join(short_path,'SubProcesses', 'P0_gg_h',
                            'logfile_test.log')

        # the result of the run is stored inside the file result.dat
        # we want to check 2 things: 1) the density matrix, 2) the matrix element

        result_string = open(os.path.join(short_path, 'SubProcesses/P0_gg_h/result.dat'), 'r').readlines()

        for line in result_string:
            if line[0:4] == 'BORN':
                born_part = float(line.strip('BORN '))
            if line[0:3] == 'FIN':
                finite_part = float(line.strip('FIN '))
            if line[0:4] == '1EPS':
                eps1_part = float(line.strip('1EPS '))
            if line[0:4] == '2EPS':
                eps2_part = float(line.strip('2EPS '))
            if line[0:4].strip() == 'RHO':
                rho = line.strip('RHO ').split()
            
        for i in range(len(rho)):
            aux = rho[i].strip('()').split(",")
            rho[i] = complex(float(aux[0]), float(aux[1]))


        #we have here the 2 element we wanted, we now can compare them to reference values
        reference_born = 0.000000000000000E+000
        reference_fin = 9.370261322546434E-003
        reference_1eps = 1.290803679293600E-016
        reference_2eps = 8.325783139603451E-031
        reference_rho = [4.68513066127328095E-003, 0, 0, 4.68513066127328095E-003, 0, 0, 0, 0, 0, 4.68513066127328095E-003]

        self.assertAlmostEqual(reference_born, born_part, places=7)
        self.assertAlmostEqual(reference_fin, finite_part, places=7)
        self.assertAlmostEqual(reference_fin, rho[0] + rho[4] + rho[7] + rho[9], places=7) #the trace of the non-normalised density matrix must be equal to the matrix element
        self.assertTrue(eps1_part < 1e-10)
        self.assertTrue(eps2_part < 1e-10)
        for i in range(len(rho)):
            self.assertAlmostEqual(reference_rho[i], rho[i], places=7)


    def test_density_mode_loop_induced_standalone2(self):
        """ Testing the density mode in standalone mode for loop induced.
            Process: g g > w+ w- [sqrvirt=QCD]
            We check the value of the non-normalised density matrix, its trace and the matrix element computed independently from the density matrix.
        """

        short_path = '/tmp/test2' #we use this path because there is a problem when using paths that are too long

        if os.path.isdir(short_path):
            shutil.rmtree(short_path)

        self.do('import model loop_sm')
        self.do('generate g g > w+ w-  [sqrvirt=QCD]')
        self.run_cmd(f'output standalone_fortran {short_path} --density=3,4 -f') # we need run_cmd here, else HelicityFilterLevel is not set to 1.
        self.run_cmd(f'launch {short_path} -f ')

        devnull = open(os.devnull,'w')    
        logfile = os.path.join(short_path,'SubProcesses', 'P0_gg_wpwm',
                            'logfile_test.log')

        # the result of the run is stored inside the file result.dat
        # we want to check 2 things: 1) the density matrix, 2) the matrix element

        result_string = open(os.path.join(short_path, 'SubProcesses/P0_gg_wpwm/result.dat'), 'r').readlines()

        for line in result_string:
            if line[0:4] == 'BORN':
                born_part = float(line.strip('BORN '))
            if line[0:3] == 'FIN':
                finite_part = float(line.strip('FIN '))
            if line[0:4] == '1EPS':
                eps1_part = float(line.strip('1EPS '))
            if line[0:4] == '2EPS':
                eps2_part = float(line.strip('2EPS '))
            if line[0:4].strip() == 'RHO':
                rho = line.strip('RHO ').split()
            
        for i in range(len(rho)):
            aux = rho[i].strip('()').split(",")
            rho[i] = complex(float(aux[0]), float(aux[1]))


        #we have here the 2 element we wanted, we now can compare them to reference values
        reference_born = 0.000000000000000E+000
        reference_fin = 3.105375524420539E-004
        reference_1eps = 1.223802616982397E-017
        reference_2eps = 3.557950409013374E-019
        reference_rho_string = "(3.73213795707112307E-005,0.0000000000000000)  (-4.51413968742457291E-006,5.57674567023938250E-008)  (-1.14754836983286585E-005,1.23142567879820382E-005)  (-4.51413968742060710E-006,5.57674567064153786E-008)  (2.06647046233477647E-005,-2.39083683336853825E-006) (-6.97740942991315351E-007,-7.57233746251466554E-007)  (-1.14754836983295733E-005,1.23142567879801967E-005) (-6.97740942982686944E-007,-7.57233746271897306E-007)  (2.23922051764003669E-005,-5.33926435228035830E-007)         (2.21435090197597551E-006,0.0000000000000000)  (-4.93140434730487375E-007,4.96826885248896461E-006)   (1.67472536204813680E-006,7.94712119149096233E-019)  (-8.88853697963469205E-007,2.49830646735896084E-006)   (1.59956801378797867E-006,1.03677923085064894E-006) (-1.88857382800311938E-008,-2.45870015865194242E-006)   (1.59964460661341568E-006,9.27354326758565039E-007)  (2.01481289752838196E-006,-2.15157374088450262E-006)         (7.54389808529480892E-005,0.0000000000000000)  (-1.88857382804387159E-008,2.45870015865508660E-006)  (1.83273643633384266E-005,-1.54589035570191527E-005)  (2.48373343448314292E-006,-1.61678488066185346E-006) (-2.71966101483490324E-005,-1.70121273500105884E-018)  (9.77630338665281179E-007,-1.52166999389930935E-006) (-1.18203828299276593E-005,-1.19487829367985977E-005)         (2.21435090197053714E-006,0.0000000000000000)  (-8.88853697991626592E-007,2.49830646736104158E-006)   (1.59964460660996677E-006,9.27354326753081136E-007)  (-4.93140434740817471E-007,4.96826885249362330E-006)   (1.59956801378213224E-006,1.03677923084800916E-006)  (2.01481289751487348E-006,-2.15157374088780308E-006)         (7.58057935657595967E-005,0.0000000000000000)   (6.64375005056783532E-006,3.78231686136833000E-006)   (1.83273643633825638E-005,1.54589035569656372E-005)   (6.64375005057648522E-006,3.78231686133695844E-006)  (2.64034458170458516E-005,-2.25528548096681493E-006)         (3.03895638444625953E-006,0.0000000000000000)   (9.77630338683339709E-007,1.52166999389573869E-006)  (3.01676726510797787E-006,-2.18442931497799867E-018)  (4.74785584968493724E-006,-5.62829196758272748E-006)         (7.54389808529727277E-005,0.0000000000000000)  (2.48373343447933635E-006,-1.61678488066374806E-006) (-1.18203828299307730E-005,-1.19487829367974152E-005)         (3.03895638444237122E-006,0.0000000000000000)  (4.74785584969054629E-006,-5.62829196756257233E-006)         (3.60258030262078615E-005,0.0000000000000000)"
        reference_rho_string = reference_rho_string.split()
        reference_rho = []
        for elem in reference_rho_string:
            aux = elem.strip('()').split(",")
            reference_rho.append(complex(float(aux[0]), float(aux[1])))
        
        self.assertAlmostEqual(reference_born, born_part, places=7)
        self.assertAlmostEqual(reference_fin, finite_part, places=7)
        self.assertAlmostEqual(reference_fin, rho[0] + rho[9] + rho[17] + rho[24] + rho[30] + rho[35] + rho[39] + rho[42] + rho[44], places=7) #the trace of the non-normalised density matrix must be equal to the matrix element
        self.assertTrue(eps1_part < 1e-10)
        self.assertTrue(eps2_part < 1e-10)
        for i in range(len(rho)):
            self.assertAlmostEqual(reference_rho[i].real, rho[i].real, places=7)
            self.assertAlmostEqual(reference_rho[i].imag, rho[i].imag, places=7)



    def test_density_mode_loop_induced_standalone3(self):
        """ Testing the density mode in standalone mode for loop induced.
            Process: p p > h j [sqrvirt=QCD]
            We check the value of the non-normalised density matrix, its trace and the matrix element computed independently from the density matrix.
        """

        short_path = '/tmp/test3' #we use this path because there is a problem when using paths that are too long

        if os.path.isdir(short_path):
            shutil.rmtree(short_path)

        self.do('import model loop_sm')
        self.do('generate p p > h j  [sqrvirt=QCD]')
        self.run_cmd(f'output standalone_fortran {short_path} --density=2,4 -f') # we need run_cmd here, else HelicityFilterLevel is not set to 1.
        self.run_cmd(f'launch {short_path} -f ')

        # the result of the run is stored inside the file result.dat
        # we want to check 2 things: 1) the density matrix, 2) the matrix element

        result_string_gu = open(os.path.join(short_path, 'SubProcesses/P0_gu_hu/result.dat'), 'r').readlines()
        reference_gu = {'born': 0, 'fin': 4.911079822136591E-005, '1eps': 4.652514256760648E-020, '2eps': 1.889084601044776E-034,
                        'rho': [0, 0, 0 ,0, 2.45553991106829770E-005, -1.17925624055059263E-005 -6.27120991655205813E-006j, 0, 2.45553991106829872E-005, 0, 0]}
        result_string_gux = open(os.path.join(short_path, 'SubProcesses/P2_gux_hux/result.dat'), 'r').readlines()
        reference_gux = {'born': 0, 'fin': 4.911079822136591E-005, '1eps': 4.652514256760648E-020, '2eps': 1.889084601044776E-034,
                        'rho': [0, 0, 0 ,0, 2.45553991106829770E-005, -1.17925624055059263E-005 +6.27120991655205813E-006j, 0, 2.45553991106829872E-005, 0, 0]}
        result_string_uux = open(os.path.join(short_path, 'SubProcesses/P3_uux_hg/result.dat'), 'r').readlines()
        reference_uux = {'born': 0, 'fin': 7.679521988380547e-05, '1eps': 1.787557563159388E-019, '2eps': 1.117722363316526E-033,
                        'rho':   [(5.979704672209291e-06+0j), (1.392298457962328e-05+5.270427227360091e-21j), 0j, 0j, (3.241790526969405e-05+0j), 0j, 0j, (3.2417905269694064e-05+0j), (1.3922984579623275e-05+7.529181753371558e-22j), (5.97970467220928e-06+0j)]}
        result_string_gg = open(os.path.join(short_path, 'SubProcesses/P4_gg_hg/result.dat'), 'r').readlines()
        reference_gg = {'born': 0, 'fin': 1.1959960400593030e-03, '1eps': 1.672814917871989E-017, '2eps': 5.111506851363750E-031,
                        'rho':  [(0.00046955799704735543+0j), (-3.402074849160713e-05-1.592561249559833e-05j), (0.00023457059095329064-7.124241678531108e-05j), (-8.024579382478496e-05+4.267420435787805e-05j), (0.0001284400229822933+1.5881867761018131e-21j), (-1.1655765706238232e-05+6.198462299240582e-06j), (0.000190212542058378-0.0001546545600144973j), (0.00012844002298229327+2.329340604949326e-21j), (-3.402074849160712e-05+1.59256124955982e-05j), (0.0004695579970473552-7.058607893785836e-22j)]}
        


        #for gu
        for line in result_string_gu:
            if line[0:4] == 'BORN':
                born_part = float(line.strip('BORN '))
            if line[0:3] == 'FIN':
                finite_part = float(line.strip('FIN '))
            if line[0:4] == '1EPS':
                eps1_part = float(line.strip('1EPS '))
            if line[0:4] == '2EPS':
                eps2_part = float(line.strip('2EPS '))
            if line[0:4].strip() == 'RHO':
                rho = line.strip('RHO ').split()
            
        for i in range(len(rho)):
            aux = rho[i].strip('()').split(",")
            rho[i] = complex(float(aux[0]), float(aux[1]))


        self.assertAlmostEqual(reference_gu['born'], born_part, places=7)
        self.assertAlmostEqual(reference_gu['fin'], finite_part, places=7)
        self.assertAlmostEqual(reference_gu['fin'], rho[0] + rho[4] + rho[7] + rho[9], places=7) #the trace of the non-normalised density matrix must be equal to the matrix element
        self.assertTrue(eps1_part < 1e-10)
        self.assertTrue(eps2_part < 1e-10)

        for i in range(len(rho)):
            self.assertAlmostEqual(reference_gu['rho'][i].real, rho[i].real, places=7)
            self.assertAlmostEqual(reference_gu['rho'][i].imag, rho[i].imag, places=7)
        

        #for gux
        for line in result_string_gux:
            if line[0:4] == 'BORN':
                born_part = float(line.strip('BORN '))
            if line[0:3] == 'FIN':
                finite_part = float(line.strip('FIN '))
            if line[0:4] == '1EPS':
                eps1_part = float(line.strip('1EPS '))
            if line[0:4] == '2EPS':
                eps2_part = float(line.strip('2EPS '))
            if line[0:4].strip() == 'RHO':
                rho = line.strip('RHO ').split()
            
        for i in range(len(rho)):
            aux = rho[i].strip('()').split(",")
            rho[i] = complex(float(aux[0]), float(aux[1]))


        self.assertAlmostEqual(reference_gux['born'], born_part, places=7)
        self.assertAlmostEqual(reference_gux['fin'], finite_part, places=7)
        self.assertAlmostEqual(reference_gux['fin'], rho[0] + rho[4] + rho[7] + rho[9], places=7) #the trace of the non-normalised density matrix must be equal to the matrix element
        self.assertTrue(eps1_part < 1e-10)
        self.assertTrue(eps2_part < 1e-10)
        for i in range(len(rho)):
            self.assertAlmostEqual(reference_gux['rho'][i].real, rho[i].real, places=7)
            self.assertAlmostEqual(reference_gux['rho'][i].imag, rho[i].imag, places=7)

        #for uux
        for line in result_string_uux:
            if line[0:4] == 'BORN':
                born_part = float(line.strip('BORN '))
            if line[0:3] == 'FIN':
                finite_part = float(line.strip('FIN '))
            if line[0:4] == '1EPS':
                eps1_part = float(line.strip('1EPS '))
            if line[0:4] == '2EPS':
                eps2_part = float(line.strip('2EPS '))
            if line[0:4].strip() == 'RHO':
                rho = line.strip('RHO ').split()
        
        
        for i in range(len(rho)):
            aux = rho[i].strip('()').split(",")
            rho[i] = complex(float(aux[0]), float(aux[1]))
       

        self.assertAlmostEqual(reference_uux['born'], born_part, places=7)
        self.assertAlmostEqual(reference_uux['fin'], finite_part, places=7)
        self.assertAlmostEqual(reference_uux['fin'], rho[0] + rho[4] + rho[7] + rho[9], places=7) #the trace of the non-normalised density matrix must be equal to the matrix element
        self.assertTrue(eps1_part < 1e-10)
        self.assertTrue(eps2_part < 1e-10)
        for i in range(len(rho)):
            self.assertAlmostEqual(reference_uux['rho'][i].real, rho[i].real, places=7)
            self.assertAlmostEqual(reference_uux['rho'][i].imag, rho[i].imag, places=7)

        #for gg
        for line in result_string_gg:
            if line[0:4] == 'BORN':
                born_part = float(line.strip('BORN '))
            if line[0:3] == 'FIN':
                finite_part = float(line.strip('FIN '))
            if line[0:4] == '1EPS':
                eps1_part = float(line.strip('1EPS '))
            if line[0:4] == '2EPS':
                eps2_part = float(line.strip('2EPS '))
            if line[0:4].strip() == 'RHO':
                rho = line.strip('RHO ').split()
            
        for i in range(len(rho)):
            aux = rho[i].strip('()').split(",")
            rho[i] = complex(float(aux[0]), float(aux[1]))

        self.assertAlmostEqual(reference_gg['born'], born_part, places=7)
        self.assertAlmostEqual(reference_gg['fin'], finite_part, places=7)
        self.assertAlmostEqual(reference_gg['fin'], rho[0] + rho[4] + rho[7] + rho[9], places=7) #the trace of the non-normalised density matrix must be equal to the matrix element
        self.assertTrue(eps1_part < 1e-10)
        self.assertTrue(eps2_part < 1e-10)
        for i in range(len(rho)):
            self.assertAlmostEqual(reference_gg['rho'][i].real, rho[i].real, places=7)
            self.assertAlmostEqual(reference_gg['rho'][i].imag, rho[i].imag, places=7)

    def test_density_mode_vs_standalone_LI1(self):
        """ Comparing the value of density loop-induced to the standalone version.
            Process: g g > w+ w- [sqrvirt=QCD]
            We generate a single event from the python interface and use the value of alpha_s, mu_r and p to feed to standalone code. 
            We compare the non-normalised density matrices.
        """

        if os.path.isdir(self.out_dir):
            shutil.rmtree(self.out_dir)

        text = f""" import model loop_sm
                    generate g g > w+ w- [noborn=QCD]
                    output madevent {self.out_dir}
                    launch
                    set run_card nevents 1
                    set run_card use_syst False
                """

        #This block of code launches MadGraph with the commands written in mg5_cmd.txt
        command_card = open('/tmp/mg5_cmd.txt','w')
        command_card.write(text)
        command_card.close()

        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                        '/tmp/mg5_cmd.txt'])
        

        #Here we replace the lhe file by the reference lhe file (stored in the input_files).
        os.remove(f"{self.out_dir}/Events/run_01/unweighted_events.lhe.gz")
        shutil.copyfile(pjoin(MG5DIR, "tests/input_files/density_mode/test_density_mode_LIvsSA.lhe.gz"), f"{self.out_dir}/Events/run_01/unweighted_events.lhe.gz")

        #Now we reweight the lhe file through the inline method
        text_rwgt = f"""launch {self.out_dir} -i
reweight run_01 --mode=density
set reweight_card particle_in_density_matrix [24, -24]
set reweight_card order_helicities [-1, 1, -1, 0, -1, -1, 0, 1, 0, 0, 0, -1, 1, 1, 1, 0, 1, -1]
set matrix_normalisation False
"""
        #This block of code launches MadGraph with the commands written in mg5_cmd_rwgt.txt
        command_card_rwgt = open('/tmp/mg5_cmd_rwgt.txt','w')
        command_card_rwgt.write(text_rwgt)
        command_card_rwgt.close()

        logfile = 'test_density_mode_LIvsSA.log'
        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                         '/tmp/mg5_cmd_rwgt.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)

        # We read the reweighted event with the density matrix computed with the python interface
        lhe_path = pjoin(self.out_dir, "Events/run_01/unweighted_events.lhe.gz")
        p_all = []
        for event in lhe_parser.EventFile(lhe_path):
            density_check = event.density
            alphas = event.aqcd
            mu_r = event.scale
            for particle in event:
                p_all.append([particle.E, particle.px, particle.py, particle.pz])
        
        
        #Now we want to compute this exact same density matrix with the standalone mode. We clean the directory and do it in here again
        shutil.rmtree(self.out_dir)
        
        self.do('import model loop_sm')
        self.do('generate g g > w+ w-  [sqrvirt=QCD]')
        self.run_cmd(f'output standalone_fortran {self.out_dir} --density=3,4 -f')
        
        path_PS_card = pjoin(self.out_dir, "SubProcesses/P0_gg_wpwm/PS.input")
        with open(path_PS_card, 'w') as psinput:
            psinput.write(str(p_all[0]).strip("[],") + "\n")
            psinput.write(str(p_all[1]).strip("[],") + "\n")
            psinput.write(str(p_all[2]).strip("[],") + "\n")
            psinput.write(str(p_all[3]).strip("[],") + "\n")
        
        # We cannot do output and launch at the same time because we need to modify PS.input beforehand
        text_bis = f""" launch {self.out_dir}
        set param_card mu_r {mu_r}
        set param_card as {alphas}
        """
        
        command_card_bis = open('/tmp/mg5_cmd_bis.txt','w')
        command_card_bis.write(text_bis)
        command_card_bis.close()

        logfile = 'test_density_vs_LI_standalone.log'
        subprocess.call([sys.executable,pjoin(MG5DIR,'bin','madgraph'), 
                        '/tmp/mg5_cmd_bis.txt'], stdout=open(logfile, 'w'), stderr=subprocess.STDOUT)
        

        # # the two are identical, make the comparison
        with open(pjoin(self.out_dir, "SubProcesses/P0_gg_wpwm/result.dat"), "r") as result:
            for line in result:
                if line.strip()[:3] == 'RHO':
                    rho_standalone_str = line.strip()[3:].strip()
        
        rho_standalone = rho_standalone_str.split()
        for i in range(len(rho_standalone)):
            aux = rho_standalone[i].strip("()").split(",")
            rho_standalone[i] = float(aux[0]) + float(aux[1])*1j
        
        misc.sprint(rho_standalone)

        for j in range(45): # 45 to raise error if density_check is an empty array
            self.assertAlmostEqual(density_check[j].real, rho_standalone[j].real, places=7)
            self.assertAlmostEqual(density_check[j].imag, rho_standalone[j].imag, places=7)


# Tensor Integral Reduction libraries considered as installed by the IOTests
# below. Which of them are available changes the generated code
# (LOOPLIBS_AVAILABLE, the NINJA/COLLIER interfaces, QP_NLOOPLIB), so the
# reference files must not depend on what is installed on the machine
# running the test.
IOTEST_TIR_AVAILABLE = ['iregi', 'ninja', 'collier']
IOTEST_NINJA_QUAD_PREC = True

@contextlib.contextmanager
def pinned_tir_libraries(available=IOTEST_TIR_AVAILABLE,
                         ninja_quad_prec=IOTEST_NINJA_QUAD_PREC):
    """Generate the loop output as if exactly the TIR libraries in
    'available' were installed (ninja with quadruple precision support if
    ninja_quad_prec), without looking for, installing or compiling any of
    them. Only usable for tests that do not compile the output."""

    def link_TIR(self, targetPath, libpath, libname, tir_name='TIR'):
        self.tir_available_dict[tir_name] = tir_name in available
        return ''

    with mock.patch.object(loop_exporters.LoopProcessOptimizedExporterFortranSA,
                           'link_TIR', link_TIR), \
         mock.patch.object(misc, 'get_ninja_quad_prec_support',
                           lambda ninja_lib_path: ninja_quad_prec):
        yield


class TestCmdMatchBox(IOTests.IOTestManager):
    
    def setUp(self):
        """ Initialize the test """

        self.interface = MGCmd.MasterCmd()
        self.interface.no_notification()
        # Below the key is the name of the logger and the value is a tuple with
        # first the handlers and second the level.
        self.logger_saved_info = {}

    @IOTests.createIOTest()
    def testIO_MatchBoxOutput(self):
        r""" target: TEST/SubProcesses/P1_uux_uux/[.+\.(inc|f)]
            target: TEST/SubProcesses/P0_wpwm_wpwm/[.+\.(inc|f)]"""
        
        cmd = """
        set apply_flavor_grouping False
        import model sm
        set gauge unitary
        generate w+ w- > w+ w- @0
        output matchbox %(path)s/TEST --postpone_model
        generate u u~ > u u~ [virt=QCD] @1
        output matchbox %(path)s/TEST -f
        """ % {'path': self.IOpath}
        
        # the Tensor Integral libraries are fixed (see pinned_tir_libraries)
        with pinned_tir_libraries():
            for line in cmd.split('\n'):
                self.interface.exec_cmd(line)
 
    
#===============================================================================
# IOTestMadLoopOutputFromInterface
#===============================================================================
class IOTestMadLoopOutputFromInterface(IOTests.IOTestManager):
    """Test MadLoop outputs when generated directly from the interface."""

    @IOTests.createIOTest(groupName='MadLoop_output_from_the_interface')
    def testIO_TIR_output(self):
        r""" target: [ggttx_IOTest/SubProcesses/(.*)\.f]
        """
        interface = MGCmd.MasterCmd()
        interface.no_notification()

        def run_cmd(cmd):
            interface.exec_cmd(cmd, errorhandling=False, printcmd=False, 
                               precmd=True, postcmd=True)
        
        # the Tensor Integral libraries are fixed (see pinned_tir_libraries)
        with pinned_tir_libraries():
            run_cmd('set loop_optimized_tensor_ops True --no_save')
            run_cmd('generate g g > t t~ [virt=QCD]')
            interface.onecmd('output %s -f' % str(pjoin(self.IOpath,'ggttx_IOTest')))

        #remove some function from some file:
        IOTests.IOTest.remove_f77_function_from_file(
                    pjoin(self.IOpath,'ggttx_IOTest', 'SubProcesses','MadLoopCommons.f'),
                    'PRINT_MADLOOP_BANNER')

    @IOTests.createIOTest(groupName='MadLoop_output_from_the_interface')
    def testIO_loop_induced_standalone_output(self):
        r""" target: gghLI_IOTest/SubProcesses/P0_gg_h/[(check_sa|loop_matrix)\.f]
        """
        # A loop-induced ([noborn=]) process is exported from the MadGraph
        # interface, which used to hand the loop matrix element to the
        # tree-level standalone exporter and crash.
        interface = MGCmd.MasterCmd()
        interface.no_notification()

        # Select the Tensor Integral to include in the test
        misc.deactivate_dependence('pjfry', cmd = interface, log='stdout')
        misc.deactivate_dependence('samurai', cmd = interface, log='stdout')
        misc.deactivate_dependence('golem', cmd = interface, log='stdout')
        misc.activate_dependence('ninja', cmd = interface, log='stdout',MG5dir=MG5DIR)

        # no 'import model': validate_model must bootstrap sm -> loop_sm itself
        interface.exec_cmd('generate g g > h [noborn=QCD]', errorhandling=False,
                           printcmd=False, precmd=True, postcmd=True)
        interface.onecmd('output standalone_fortran %s -f' %
                                    str(pjoin(self.IOpath,'gghLI_IOTest')))
        

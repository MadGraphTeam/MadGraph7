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
"""Unit tests for madmatrix/gpu_diagram_chunks.py: the GPU diagrams of a large
subprocess as device functions in translation units of their own (--gpu_chunk)."""

from __future__ import absolute_import

import glob
import os
import re
import shutil
import tempfile

import tests.unit_tests as unittest

from madmatrix import gpu_diagram_chunks as chunks

PREAMBLE = '''#ifdef MADMATRIX_GPUIMPL
      int xperm[npar], xic[npar];
      cross_gather( (int)( iflavor_ext / (unsigned int)nmaxflavor ), xperm, xic );
#else
      alignas( madmatrix::cppAlign ) fptype_momenta xmom[npar * np4 * neppV];
#endif
'''

EXTERNALS = '''
      // *** DIAGRAM 1 OF 3 ***

      // Wavefunction(s) for diagram number 1
#ifndef MADMATRIX_GPUIMPL
      ixxxxx<M_ACCESS, W_ACCESS>( xmom, 0., hel_sv[0], +1, cFlavors[iflavor][0], aloha_x[0], 0 );
#else
      ixxxxx<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[0] * xic[0], +1 * xic[0], cFlavors[iflavor][0], aloha_obj[0], xperm[0] );
#endif
      oxxxxx<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[1], +1, cFlavors[iflavor][1], aloha_obj[1], 1 );
      vxxxxx<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[2], +1, cFlavors[iflavor][2], aloha_obj[2], 2 );
'''

# one amplitude, behind a flavour guard, with its numerator and color flows
AMPLITUDE = '''
      // Amplitude(s) for diagram number %(d)d
      if( ( 0x9ULL >> iflavor ) & 0x1ULL ) {
      FFV1_0<W_ACCESS, A_ACCESS, CD_ACCESS>( aloha_obj[0], aloha_obj[1], aloha_obj[2], COUPs[0], 1.0, &amp_fp[0] );
      MG_HR_PROBE_AMP( %(d)d );
      if( storeChannelWeights )
      {
        NUM_ATOMIC_ADD( numerators_sv[%(i)d], cxabs2( amp_sv[0] ) );
      }
      jamp_sv[0] += amp_sv[0];
      jamp_sv[1] -= amp_sv[0];
      jamp_sv[2] += amp_sv[0];
      }
'''


def evaluate_diagrams(ndiagram):
    text = PREAMBLE + EXTERNALS + AMPLITUDE % {'d': 1, 'i': 0}
    for d in range(2, ndiagram + 1):
        text += '\n      // *** DIAGRAM %d OF %d ***\n' % (d, ndiagram)
        text += AMPLITUDE % {'d': d, 'i': d - 1}
    return text


class TestOptions(unittest.TestCase):

    def test_defaults(self):
        self.assertEqual(chunks.options({}), (chunks.GPU_CHUNK, chunks.GPU_CHUNK_SIZE))

    def test_given(self):
        self.assertEqual(chunks.options({'gpu_chunk': '10', 'gpu_chunk_size': '7'}), (10, 7))

    def test_off(self):
        self.assertEqual(chunks.options({'gpu_chunk': '0', 'gpu_chunk_size': '0'}), (0, 0))

    def test_refused(self):
        for given in ({'gpu_chunk': 'x'}, {'gpu_chunk': '-1'}, {'gpu_chunk_size': '0'}):
            self.assertRaises(ValueError, chunks.options, given)

    def test_threshold(self):
        self.assertFalse(chunks.wanted(2500, 2500))
        self.assertTrue(chunks.wanted(2501, 2500))
        self.assertFalse(chunks.wanted(10 ** 6, 0))


class TestSplit(unittest.TestCase):

    def test_preamble_and_order(self):
        text = evaluate_diagrams(10)
        preamble, runs = chunks.split(text, 26)
        self.assertEqual('\n'.join(preamble).strip(), PREAMBLE.strip())
        self.assertEqual('\n'.join(preamble + sum(runs, [])), text.rstrip('\n'))

    def test_budget(self):
        _, runs = chunks.split(evaluate_diagrams(10), 26)
        # one amplitude: a HELAS call and three color-flow updates
        self.assertEqual([chunks.code_size('\n'.join(run)) for run in runs], [26] * 5)

    def test_one_amplitude_over_budget_stays_whole(self):
        _, runs = chunks.split(evaluate_diagrams(3), 4)
        self.assertEqual(len(runs), 3)

    def test_runs_open_at_a_diagram(self):
        _, runs = chunks.split(evaluate_diagrams(10), 26)
        for run in runs:
            self.assertTrue(chunks.DIAGRAM.match(next(line for line in run if line.strip())))

    def test_nothing_open_across_runs(self):
        _, runs = chunks.split(evaluate_diagrams(10), 26)
        for run in runs:
            code = '\n'.join(line.split('//')[0] for line in run)
            self.assertEqual(code.count('{'), code.count('}'))
            self.assertEqual(code.count('#if'), code.count('#endif'))

    def test_no_diagram(self):
        self.assertRaises(ValueError, chunks.split, PREAMBLE, 26)

    def test_straight_run(self):
        # four amplitudes a function, but one when nothing branches between them
        branching = evaluate_diagrams(8)
        straight = branching.replace('      if( ( 0x9ULL >> iflavor ) & 0x1ULL ) {\n', '').replace(
            '      jamp_sv[2] += amp_sv[0];\n      }\n', '      jamp_sv[2] += amp_sv[0];\n')
        straight = re.sub(r'      if\( storeChannelWeights \)\n      \{\n.*\n      \}\n', '', straight)
        self.assertEqual(len(chunks.split(branching, 4 * 13)[1]), 2)
        self.assertEqual(len(chunks.split(straight, 4 * 13)[1]), 8)

    def test_state(self):
        _, runs = chunks.split(evaluate_diagrams(4), 26)
        names = chunks.state_names(runs)
        for name in ('aloha_obj', 'jamp_sv', 'xperm', 'xic', 'numerators_sv', 'storeChannelWeights', 'iflavor'):
            self.assertIn(name, names)
        self.assertNotIn('aloha_obj_tmp', names)
        self.assertEqual(names, [name for name in chunks.STATE if name in names])

    def test_state_chunkwf(self):
        _, runs = chunks.split(evaluate_diagrams(4), 26)
        names = chunks.state_names(runs)
        self.assertIn('pvec_sv', names)
        self.assertIn('w_sv', names)

    def test_locals(self):
        _, runs = chunks.split(evaluate_diagrams(4), 26)
        self.assertEqual(chunks.chunk_locals(runs[0]), ([0, 1, 2], [0, 1, 2], [0, 1, 2]))
        self.assertEqual(chunks.chunk_locals(runs[1]), ([0, 1, 2], [], [0, 1, 2]))

    def test_locals_refuse_runtime_index(self):
        self.assertRaises(ValueError, chunks.chunk_locals, ['      jamp_sv[icol] += amp_sv[0];'])
        self.assertRaises(ValueError, chunks.chunk_locals, ['      f( aloha_obj, 1 );'])

    def test_state_ignores_comments(self):
        self.assertNotIn('xperm', chunks.state_names([['      // xperm[s] reads ...']]))


class TestWrite(unittest.TestCase):

    def setUp(self):
        self.path = tempfile.mkdtemp()

    def tearDown(self):
        shutil.rmtree(self.path)

    def read(self, name):
        with open(os.path.join(self.path, name)) as fsock:
            return fsock.read()

    def test_files(self):
        nchunk = chunks.write(self.path, evaluate_diagrams(10), 26)
        self.assertEqual(nchunk, 5)
        self.assertEqual(len(glob.glob(os.path.join(self.path, 'DiagramChunk_*.cc'))), 5)
        header = self.read(chunks.HEADER)
        calls = self.read(chunks.CALLS)
        for k in range(5):
            self.assertIn('void evaluate_diagrams_%d( const DiagramState& state );' % k, header)
            self.assertIn('evaluate_diagrams_%d( state );' % k, calls)
            self.assertIn('evaluate_diagrams_%d( const DiagramState& state )' % k, self.read(chunks.UNIT % k))
        self.assertIn('const int* xperm;', header)
        self.assertIn('&numerators_sv', calls)
        self.assertIn('cross_gather', calls)
        self.assertIn('auto& numerators_sv = *state.numerators_sv;', self.read(chunks.UNIT % 0))

    def test_unit_locals(self):
        text = evaluate_diagrams(4).replace('aloha_obj[2], COUPs[0]', 'aloha_obj[7], COUPs[0]').replace(
            'jamp_sv[2] +=', 'jamp_sv[9] +=')
        chunks.write(self.path, text, 26)
        unit = self.read(chunks.UNIT % 1)
        self.assertIn('ALOHAOBJ aloha_obj[3];', unit)
        self.assertIn('aloha_obj[2] = chunkWf( state, 7 );', unit)
        self.assertIn('cxtype_amp_sv jamp_sv[3] = {};', unit)
        self.assertIn('aloha_obj[0], aloha_obj[1], aloha_obj[2], COUPs[0]', unit)
        self.assertIn('jamp_sv[2] += amp_sv[0];', unit)
        self.assertIn('state.jamp_sv[9] += jamp_sv[2];', unit)
        self.assertNotIn('flv_index', unit)
        self.assertIn('state.aloha_obj[2].flv_index = aloha_obj[2].flv_index;', self.read(chunks.UNIT % 0))
        self.assertNotIn('state.aloha_obj;', unit)
        self.assertNotIn('state.jamp_sv;', unit)

    def test_remove(self):
        chunks.write(self.path, evaluate_diagrams(10), 26)
        chunks.remove(self.path)
        self.assertEqual(os.listdir(self.path), [])

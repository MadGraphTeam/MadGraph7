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
"""Unit tests for madmatrix/gpu_kernel_split.py: the diagram calls of a subprocess
split over several GPU kernels (--gpu_split)."""

from __future__ import absolute_import

import os
import re
import shutil
import tempfile

import tests.unit_tests as unittest

from madmatrix import gpu_kernel_split as split

# EvaluateDiagrams.inc as the madmatrix writer makes it: the crossing preamble, the
# external wavefunctions (a CPU blend and the GPU call), a flavour guard, a slot
# reused once its wavefunction is no longer read, a current sum and its amplitudes.
EVALUATE_DIAGRAMS = '''#ifdef MADMATRIX_GPUIMPL
      int xperm[npar], xic[npar];
      cross_gather( (int)( iflavor_ext / (unsigned int)nmaxflavor ), xperm, xic );
#else
      alignas( madmatrix::cppAlign ) fptype_momenta xmom[npar * np4 * neppV];
#endif


      // *** DIAGRAM 1 OF 4 ***

      // Wavefunction(s) for diagram number 1
#ifndef MADMATRIX_GPUIMPL
      ixxxxx<M_ACCESS, W_ACCESS>( xmom, 0., hel_sv[0], +1, cFlavors[iflavor][0], aloha_x[0], 0 );
      { aloha_obj[0].flv_index = aloha_x[0].flv_index; }
#else
      ixxxxx<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[0] * xic[0], +1 * xic[0], cFlavors[iflavor][0], aloha_obj[0], xperm[0] );
#endif
      oxxxxx<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[1], +1, cFlavors[iflavor][1], aloha_obj[1], 1 );
      vxxxxx<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[2], +1, cFlavors[iflavor][2], aloha_obj[2], 2 );
      vxxxxx<M_ACCESS, W_ACCESS>( momenta, 0., hel_sv[3], +1, cFlavors[iflavor][3], aloha_obj[3], 3 );
      if( ( 0x9ULL >> iflavor ) & 0x1ULL ) {
      FFV1P0_3<W_ACCESS, CD_ACCESS>( aloha_obj[0], aloha_obj[1], COUPs[1], 1.0, 0., 0., aloha_obj[4] );
      }

      // Amplitude(s) for diagram number 1
      if( ( 0x9ULL >> iflavor ) & 0x1ULL ) {
      VVV1_0<W_ACCESS, A_ACCESS, CD_ACCESS>( aloha_obj[2], aloha_obj[3], aloha_obj[4], COUPs[0], 1.0, &amp_fp[0] );
      MG_HR_PROBE_AMP( 1 );
      if( storeChannelWeights )
      {
        NUM_ATOMIC_ADD( numerators_sv[0], cxabs2( amp_sv[0] ) );
      }
      jamp_sv[0] += cxtype( 0, 1 ) * amp_sv[0];
      }

      // *** DIAGRAM 2 OF 4 ***

      // Wavefunction(s) for diagram number 2
      FFV1_1<W_ACCESS, CD_ACCESS>( aloha_obj[1], aloha_obj[2], COUPs[1], 1.0, 0., 0., aloha_obj[5] );

      // Amplitude(s) for diagram number 2
      FFV1_0<W_ACCESS, A_ACCESS, CD_ACCESS>( aloha_obj[0], aloha_obj[5], aloha_obj[3], COUPs[1], 1.0, &amp_fp[0] );
      jamp_sv[1] -= amp_sv[0];

      // *** DIAGRAM 3 OF 4 ***

      // Wavefunction(s) for diagram number 3
      FFV1_1<W_ACCESS, CD_ACCESS>( aloha_obj[1], aloha_obj[3], COUPs[1], 1.0, 0., 0., aloha_obj[5] );
      VVV1P0_1<W_ACCESS, CD_ACCESS>( aloha_obj[2], aloha_obj[3], COUPs[0], 1.0, 0., 0., aloha_obj[6] );
      VVVV1P0_1<W_ACCESS, CD_ACCESS>( aloha_obj[2], aloha_obj[3], COUPs[2], 1.0, 0., 0., aloha_obj[7] );
      SUMW_1<W_ACCESS>( aloha_obj[6], aloha_obj[7], aloha_obj[6] );

      // Amplitude(s) for diagram number 3
      FFV1_0<W_ACCESS, A_ACCESS, CD_ACCESS>( aloha_obj[0], aloha_obj[5], aloha_obj[2], COUPs[1], 1.0, &amp_fp[0] );
      jamp_sv[0] -= amp_sv[0];

      // *** DIAGRAM 4 OF 4 ***

      // Wavefunction(s) for diagram number 4
      // (none)

      // Amplitude(s) for diagram number 4
      FFV1_0<W_ACCESS, A_ACCESS, CD_ACCESS>( aloha_obj[0], aloha_obj[1], aloha_obj[6], COUPs[1], 1.0, &amp_fp[0] );
      jamp_sv[1] += amp_sv[0];
'''


def calls(text):
    """The HELAS calls of text, in order, without their spacing."""
    return [line.strip() for line in text.split('\n')
            if split.CALL.match(line) and ('aloha_obj' in line or 'amp_fp' in line)]


class TestGpuKernelSplitOptions(unittest.TestCase):
    """--gpu_split and --gpu_split_size."""

    def test_defaults_and_values(self):
        self.assertEqual(split.options({}), (split.GPU_SPLIT, split.GPU_SPLIT_SIZE))
        self.assertEqual(split.options(None), (split.GPU_SPLIT, split.GPU_SPLIT_SIZE))
        self.assertEqual(split.options({'gpu_split': '0', 'gpu_split_size': '7'}), (0, 7))
        for bad in ({'gpu_split': 'many'}, {'gpu_split': '-1'}, {'gpu_split_size': '0'}):
            self.assertRaises(ValueError, split.options, bad)

    def test_number_of_kernels(self):
        self.assertEqual(split.number_of_kernels(7245, 2500, 500), 15)
        self.assertEqual(split.number_of_kernels(2501, 2500, 500), 6)
        # at the threshold, below it, or with the split off: one kernel
        self.assertEqual(split.number_of_kernels(2500, 2500, 500), 1)
        self.assertEqual(split.number_of_kernels(1890, 2500, 500), 1)
        self.assertEqual(split.number_of_kernels(7245, 0, 500), 1)
        self.assertEqual(split.number_of_kernels(4, 1, 10), 1)


class TestGpuKernelSplitParse(unittest.TestCase):
    """The statements of EvaluateDiagrams.inc and the kernels they go to."""

    def test_gpu_lines(self):
        lines = '\n'.join(split.gpu_lines(EVALUATE_DIAGRAMS))
        self.assertIn('cross_gather', lines)
        self.assertIn('aloha_obj[0], xperm[0] );', lines)
        self.assertNotIn('xmom[npar', lines)
        self.assertNotIn('aloha_x', lines)
        self.assertNotIn('MADMATRIX_GPUIMPL', lines)
        # other conditionals are kept, with their branches
        self.assertEqual(split.gpu_lines('#if A\nx\n#else\ny\n#endif'),
                         ['#if A', 'x', '#else', 'y', '#endif'])
        self.assertRaises(split.SplitError, split.gpu_lines, '#ifdef MADMATRIX_GPUIMPL\nx')

    def test_statements(self):
        preamble, statements = split.parse(EVALUATE_DIAGRAMS)
        self.assertTrue(any('cross_gather' in line for line in preamble))
        self.assertEqual(sum(s.amplitude for s in statements), 4)
        self.assertEqual(sum(not s.amplitude for s in statements), 10)
        # the guard of an amplitude, and what reads amp_sv after it, go with it
        first = next(s for s in statements if s.amplitude)
        text = '\n'.join(first.lines)
        self.assertTrue(text.lstrip().startswith('// Amplitude(s) for diagram number 1'))
        self.assertIn('if( ( 0x9ULL >> iflavor ) & 0x1ULL ) {', text)
        self.assertIn('NUM_ATOMIC_ADD( numerators_sv[0]', text)
        self.assertIn('jamp_sv[0] += cxtype( 0, 1 ) * amp_sv[0];', text)
        self.assertEqual(text.count('{'), text.count('}'))
        # the amplitude of diagram 3 reads the second definition of aloha_obj[5],
        # that of diagram 4 the current sum written into aloha_obj[6]
        third, fourth = [s for s in statements if s.amplitude][2:]
        slot5 = [statements[i].lines[-1].strip() for i in third.reads
                 if statements[i].lines[-1].rstrip().endswith('aloha_obj[5] );')]
        self.assertEqual(len(slot5), 1)
        self.assertIn('aloha_obj[1], aloha_obj[3], COUPs[1]', slot5[0])
        self.assertTrue(any('SUMW_1' in statements[i].lines[-1] for i in fourth.reads))

    def test_plan(self):
        _preamble, statements = split.parse(EVALUATE_DIAGRAMS)
        for nkernel in (2, 3, 4):
            kernels = split.plan(statements, nkernel)
            self.assertEqual(len(kernels), nkernel)
            amplitudes = [i for kernel in kernels for i in kernel if statements[i].amplitude]
            # every amplitude once, in order
            self.assertEqual(amplitudes, [i for i, s in enumerate(statements) if s.amplitude])
            for kernel in kernels:
                self.assertEqual(kernel, sorted(kernel))
                # what a statement reads is made before it, in the same kernel
                for i in kernel:
                    for definition in statements[i].reads:
                        self.assertIn(definition, kernel)
                        self.assertLess(definition, i)
        # the last kernel of four makes only what its amplitude needs: the sum and
        # what it adds, not the wavefunctions of diagrams 1 to 3
        last = [statements[i].lines[-1].strip() for i in split.plan(statements, 4)[-1]]
        self.assertFalse(any('FFV1_1' in line or 'FFV1P0_3' in line for line in last))
        self.assertTrue(any('SUMW_1' in line for line in last))

    def test_refused(self):
        self.assertRaises(split.SplitError, split.parse,
                          EVALUATE_DIAGRAMS.replace('jamp_sv[1] -= amp_sv[0];',
                                                    'jampTmp_sv[0] -= amp_sv[0];'))
        self.assertRaises(split.SplitError, split.parse,
                          EVALUATE_DIAGRAMS.replace('aloha_obj[1], aloha_obj[2], COUPs[1]',
                                                    'aloha_obj[9], aloha_obj[2], COUPs[1]'))
        self.assertRaises(split.SplitError, split.parse,
                          EVALUATE_DIAGRAMS.replace('      jamp_sv[0] -= amp_sv[0];\n',
                                                    '      jamp_sv[0] -= amp_sv[0];\n      }\n'))
        self.assertRaises(split.SplitError, split.parse, 'int x = 0;\n')


class TestGpuKernelSplitFiles(unittest.TestCase):
    """The files of a split subprocess."""

    def setUp(self):
        self.path = tempfile.mkdtemp(prefix='gpu_kernel_split_')

    def tearDown(self):
        shutil.rmtree(self.path)

    def test_write_and_remove(self):
        nkernel, namp, nwf_split, nwf = split.write(self.path, EVALUATE_DIAGRAMS, 3)
        self.assertEqual((nkernel, namp, nwf), (3, 4, 10))
        self.assertGreater(nwf_split, nwf)
        files = sorted(os.listdir(self.path))
        self.assertEqual(files, ['EvaluateDiagramsChunk_0.inc', 'EvaluateDiagramsChunk_1.inc',
                                 'EvaluateDiagramsChunk_2.inc', 'SigmaKinChunk_0.cc',
                                 'SigmaKinChunk_1.cc', 'SigmaKinChunk_2.cc', 'SigmaKinChunks.h'])
        with open(os.path.join(self.path, 'SigmaKinChunks.h')) as fsock:
            header = fsock.read()
        self.assertIn('#define MADMATRIX_NCHUNK 3', header)
        self.assertEqual(re.findall(r'X\( (calculate_jamps_\d), __VA_ARGS__ \)', header),
                         ['calculate_jamps_0', 'calculate_jamps_1', 'calculate_jamps_2'])
        with open(os.path.join(self.path, 'SigmaKinChunk_1.cc')) as fsock:
            unit = fsock.read()
        for line in ('#define MADMATRIX_KERNEL_CHUNK 1',
                     '#define MADMATRIX_KERNEL_CHUNK_NAME calculate_jamps_1',
                     '#define MADMATRIX_KERNEL_CHUNK_DIAGRAMS "EvaluateDiagramsChunk_1.inc"',
                     '#include "SigmaKin.cc"'):
            self.assertIn(line, unit)
        # the kernels have the GPU preamble each, and the amplitudes between them
        amplitudes = []
        for k in range(3):
            with open(os.path.join(self.path, 'EvaluateDiagramsChunk_%d.inc' % k)) as fsock:
                text = fsock.read()
            self.assertIn('cross_gather', text)
            self.assertNotIn('MADMATRIX_GPUIMPL', text)
            self.assertEqual(text.count('{'), text.count('}'))
            amplitudes += [line for line in calls(text) if 'amp_fp' in line]
        self.assertEqual(amplitudes, [line for line in calls(EVALUATE_DIAGRAMS)
                                      if 'amp_fp' in line])
        # one kernel less: the files of the kernel that is gone are removed
        self.assertEqual(split.write(self.path, EVALUATE_DIAGRAMS, 2)[0], 2)
        self.assertNotIn('SigmaKinChunk_2.cc', os.listdir(self.path))
        split.remove(self.path)
        self.assertEqual(os.listdir(self.path), [])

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
"""Precision and backwards compatibility of the madevent results.dat chain."""

import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import types
import unittest

from madgraph import MG5DIR
from madgraph.madevent import gen_ximprove, sum_html
from madgraph.various import banner, lhe_parser


class TestResultsPrecision(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(prefix='mg7_results_')
        self.addCleanup(self.tmp.cleanup)
        self.path = Path(self.tmp.name)

    def assertPrecision(self, actual, expected, tolerance=1e-15):
        self.assertAlmostEqual(actual, expected,
                               delta=tolerance * abs(expected))

    def write_result(self):
        result = sum_html.OneResult('G1')
        result.axsec = 0.2403133123456789
        result.xsec = -result.axsec
        result.xerru = 1.061234567890123e-6
        result.xerrc = 2.123456789012345e-9
        result.nevents, result.nw, result.maxit, result.nunwgt = 12345, 600, 3, 500
        result.luminosity = 2.123456789012345e5
        result.wgt = 4.567890123456789e-8
        result.maxwgt = 5.678901234567891e-7
        result.th_maxwgt, result.th_nunwgt = 6.789012345678912e-7, 450
        result.ysec_iter = [result.xsec]
        result.yerr_iter = [result.xerru]
        result.yasec_iter = [result.axsec]
        result.eff_iter = [0.1234567890123456]
        result.maxwgt_iter = [result.maxwgt]
        path = self.path / 'results.dat'
        sum_html.Combine_results.write_results_dat(result, str(path))
        return result, path

    def test_python_results_round_trip(self):
        original, path = self.write_result()
        result = sum_html.OneResult('G1')
        result.read_results(str(path))
        for field in ('axsec', 'xsec', 'xerru', 'xerrc', 'luminosity', 'wgt',
                      'maxwgt', 'th_maxwgt'):
            self.assertPrecision(getattr(result, field), getattr(original, field))
        for field in ('nevents', 'nw', 'maxit', 'nunwgt', 'th_nunwgt',
                      'ysec_iter', 'yerr_iter', 'yasec_iter', 'eff_iter', 'maxwgt_iter'):
            self.assertEqual(getattr(result, field), getattr(original, field))

    def test_formatter_range_and_nan(self):
        for value in (0., -0., 0.2403133123456789, -1.234567890123456e-120,
                      9.876543210987654e120, 1.234567890123456e-306,
                      0.1 + 0.2, 5e-324):
            text = sum_html.format_result(value)
            self.assertRegex(text, r'^-?\d\.\d{16}E[+-]\d{2,3}$')
            self.assertEqual(float(text), value)
        self.assertEqual(float(sum_html.format_result(float('nan'))), 0.)

    def test_grid_combination_writers(self):
        """Survey and split-refine rewrites must keep their input precision."""
        cross = 0.2403133123456789
        error = 1.234567890123456e-6
        key = ('P1_test', '1')
        results = types.SimpleNamespace(compute_values=lambda: None, nw=600,
                                        nevents=12345, wgt=0.)
        grid = types.SimpleNamespace(results=results,
                                     get_max_wgt=lambda: 5.678901234567891e-7,
                                     get_nunwgt=lambda: 500)
        writer = types.SimpleNamespace(me_dir=str(self.path),
                    abscross={key: cross}, sigma={key: 1.},
                    generated_events={key: (500, 4.567890123456789e-8)})
        gdir = self.path / 'SubProcesses' / key[0] / 'G1'
        gdir.mkdir(parents=True)
        for method, extra in ((gen_ximprove.gensym.write_results, ()),
                              (gen_ximprove.gen_ximprove_share.write_results, (0.5,))):
            method(writer, grid, cross, error, *key, 3, *extra)
            result = sum_html.OneResult('G1')
            result.read_results(str(gdir / 'results.dat'))
            self.assertPrecision(result.axsec, cross)
            self.assertPrecision(result.xsec, cross)
            self.assertPrecision(result.xerru, error * cross)
            self.assertPrecision(result.luminosity, 500 / cross)
        # A NaN channel must stop the run instead of being written as 0.
        os.remove(gdir / 'results.dat')
        for method, extra in ((gen_ximprove.gensym.write_results, ()),
                              (gen_ximprove.gen_ximprove_share.write_results, (0.5,))):
            with self.assertRaisesRegex(Exception, 'NaN .* P1_test/G1'):
                method(writer, grid, float('nan'), error, *key, 3, *extra)
            self.assertFalse((gdir / 'results.dat').exists())

    def test_lhe_init_keeps_channel_totals(self):
        """Use parsed channel results as the event combiner's actual inputs."""
        original, path = self.write_result()
        result = sum_html.OneResult('G1')
        result.read_results(str(path))
        events = lhe_parser.MultiEventFile()
        events.banner = banner.Banner(lhe_parser.EventFile(os.path.join(
            MG5DIR, 'tests', 'input_files', 'ttbar.lhe.gz')).banner)
        self.addCleanup(events.close)
        for index in (1, 2):
            channel = self.path / 'P1_test' / ('G%s' % index) / 'events.lhe'
            channel.parent.mkdir(parents=True)
            channel.write_text('<LesHouchesEvents>\n</LesHouchesEvents>\n')
            events.add(str(channel), result.xsec, result.xerru, result.axsec)
        wgt = 7.890123456789123e-8
        events.define_init_banner(wgt, 3)
        fields = events.banner['init'].splitlines()[1].split()
        self.assertEqual(fields, ['%.10e' % (2 * original.xsec),
                                  '%.10e' % (math.sqrt(2) * original.xerru),
                                  '%.10e' % wgt, '1'])

    def test_fortran_writer_and_gridpack_reader(self):
        """Compile the source writer and driver read block, not copied formats."""
        compiler = shutil.which('gfortran')
        if not compiler:
            self.skipTest('gfortran is required for the results.dat compatibility check')
        source = (Path(MG5DIR) / 'Template/LO/Source/dsample.f').read_text()
        start = source.index('      if (icor .eq. 0) then')
        stop = source.index('c     Write out MadLoop statistics', start)
        writer = '''      program writer
      implicit none
      integer icor,kevent,nw,cur_it,nun,th_nunwgt,i,itsum
      double precision tmean,tsigma,twgt,trmean,maxwgt,th_maxwgt
      double precision xmean(99),xsigma(99),xeff(99),xwmax(99)
      double precision xrmean(99)
      read(*,*) icor,kevent,nw,th_nunwgt
      tmean=0.2403133123456789d0
      trmean=-tmean
      tsigma=1.061234567890123d-6
      twgt=4.567890123456789d-8
      maxwgt=5.678901234567891d101
      th_maxwgt=6.789012345678912d-101
      cur_it=2
      itsum=1
      nun=500
      xmean(1)=tmean
      xsigma(1)=tsigma
      xeff(1)=0.1234567890123456d0
      xwmax(1)=maxwgt
      xrmean(1)=trmean
      open(unit=66,file='results.dat',status='replace')
''' + source[start:stop] + '''      close(66)
      end
'''
        driver = (Path(MG5DIR) /
                  'madgraph/iolibs/template_files/madevent_driver.f').read_text()
        declaration = re.search(r'^      character\*\d+ buf$', driver, re.M).group()
        start = driver.index('      read (lun+1,', driver.index('call open_file_local'))
        stop = driver.index('      lun = 27', start)
        reader = '''      program reader
      implicit none
      integer lun,idum
      double precision xdum,twgt
''' + declaration + '''
      lun=16
      open(unit=lun+1,file='results.dat',status='old')
''' + driver[start:stop] + '''      write(*,'(es25.16)') twgt
      end
'''
        for name, program in (('writer', writer), ('reader', reader)):
            src = self.path / (name + '.f')
            src.write_text(program)
            subprocess.run([compiler, '-ffixed-line-length-none', str(src),
                            '-o', str(self.path / name)], check=True,
                           capture_output=True)

        def read_weight():
            return float(subprocess.check_output([str(self.path / 'reader')],
                         cwd=self.path, text=True))

        # Nine-digit counts must stay separated from the preceding real,
        # since every reader splits on blanks.
        for icor, counts in ((0, (12345, 600, 450)), (1, (12345, 600, 450)),
                             (0, (123456789, 987654321, 999999999))):
            subprocess.run([str(self.path / 'writer')],
                           input='%i %i %i %i' % ((icor,) + counts),
                           cwd=self.path, text=True, check=True, capture_output=True)
            result = sum_html.OneResult('G1')
            result.read_results(str(self.path / 'results.dat'))
            self.assertEqual((result.nevents, result.nw, result.th_nunwgt), counts)
            self.assertPrecision(result.axsec, 0.2403133123456789, 3e-15)
            self.assertPrecision(result.xsec, -0.2403133123456789, 3e-15)
            self.assertPrecision(result.xerrc if icor else result.xerru,
                                 1.061234567890123e-6, 3e-15)
            self.assertPrecision(result.maxwgt, 5.678901234567891e101, 3e-15)
            self.assertPrecision(result.th_maxwgt, 6.789012345678912e-101, 3e-15)
            self.assertPrecision(result.ysec_iter[0], result.axsec)
            self.assertPrecision(result.yasec_iter[0], result.xsec)
            self.assertPrecision(read_weight(), 4.567890123456789e-8, 3e-15)
        # Old aligned records and current Python records must both work.
        old = (' 0.24031E+00 0.10612E-05 0.00000E+00'
               '    12345      600    3      500 0.208E+04 0.45679E-07\n')
        (self.path / 'results.dat').write_text(old)
        self.assertEqual(read_weight(), 4.5679e-8)
        original, _ = self.write_result()
        self.assertPrecision(read_weight(), original.wgt)
        for invalid in ('', 'bad record\n', '0.24 0.001 0.0\n'):
            (self.path / 'results.dat').write_text(invalid)
            self.assertEqual(read_weight(), -2.)

    def test_banner_init_rewriters_keep_precision(self):
        """Rescaling <init> (bias module, unweighting, run merging) keeps 11 digits."""
        xsec, xerr, xmax = 0.2403171939533431, 4.304912129567863e-6, 7.890123456789123e-8
        init = ('    11 -11 1.200000e+02 1.200000e+02 0 0 0 0 3 1\n'
                '%.10e %.10e %.10e 1\n' % (xsec, xerr, xmax))
        rescaled = banner.Banner()
        rescaled['init'] = init
        rescaled.scale_init_cross(0.5)
        modified = banner.Banner()
        modified['init'] = init
        modified.modify_init_cross({1: 2 * xsec})
        for card, factor in ((rescaled, 0.5), (modified, 2.)):
            fields = card['init'].splitlines()[1].split()
            for text, value in zip(fields[:3], (xsec, xerr, xmax)):
                self.assertPrecision(float(text), factor * value, 1e-10)

    def test_gridpack_chopper_reads_whole_cross_section(self):
        perl = shutil.which('perl')
        if not perl:
            self.skipTest('perl is required for the legacy gridpack chopper')
        # Both values start with 0.10000; reading just 12 bytes loses the
        # exponent of the widened record and changes which process is cut.
        for name, line in (
                ('P1_small', '   0.100000000000000E-03 0.0\n'),
                ('P1_large', ' 0.10000E+01 0.0\n')):
            subdir = self.path / 'SubProcesses' / name
            subdir.mkdir(parents=True)
            (subdir / 'default_results.dat').write_text(line)
        script = Path(MG5DIR) / 'Template/LO/bin/internal/Gridpack/TheChopper-pl'
        subprocess.run([perl, str(script)], input='0.01\n1\n', cwd=self.path,
                       text=True, check=True, capture_output=True)
        commands = (self.path / 'SubProcesses/chop_procs').read_text()
        self.assertIn('mv P1_small XXXP1_small', commands)
        self.assertNotIn('mv P1_large', commands)

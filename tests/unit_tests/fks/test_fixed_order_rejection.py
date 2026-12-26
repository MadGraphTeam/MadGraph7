"""Fixed order: a point with a NaN or infinite weight is rejected and reported."""

from pathlib import Path
from types import SimpleNamespace
import shutil
import subprocess
import tempfile
import unittest

from madgraph.interface.amcatnlo_run_interface import aMCatNLOCmd
from tests.unit_tests.fks.test_momentum_maps import ROOT, TEMPLATE, fortran_routine

DRIVER = TEMPLATE / 'driver_mintFO.f'


class TestFixedOrderRejection(unittest.TestCase):

    @unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
    def test_rejected_point_leaves_nothing_behind(self):
        with tempfile.TemporaryDirectory(prefix='mg5_fixed_order_rejection_') as tmp:
            work = Path(tmp)
            for name, source in {
                    'nexternal.inc': 'integer nexternal,nincoming\n'
                                     'parameter(nexternal=5,nincoming=2)',
                    'orders.inc': 'integer amp_split_size\nparameter(amp_split_size=1)',
                    'run.inc': 'logical do_rwgt_scale,do_rwgt_pdf\n'
                               'common/test_run/do_rwgt_scale,do_rwgt_pdf'}.items():
                (work / name).write_text(''.join(
                    '      ' + line + '\n' for line in source.splitlines()))
            (work / 'routines.f').write_text(
                fortran_routine(DRIVER, 'reject_nonfinite_point') +
                fortran_routine(DRIVER, 'finalize_fixed_order_born_class') +
                fortran_routine(TEMPLATE / 'fks_singular.f', 'fill_mint_function') +
                fortran_routine(TEMPLATE / 'fks_singular.f', 'get_wgt_no_nbody'))
            (work / 'noops.f90').write_text('\n'.join(
                'subroutine ' + name + '\nend subroutine' for name in (
                    'include_bias_wgt', 'reweight_scale', 'reweight_pdf',
                    'fill_pineappl_weights', 'vs_begin_point')))
            executable = work / 'check'
            for command in ([
                    shutil.which('gfortran'), '-O2', '-std=legacy', '-fcheck=all',
                    '-ffixed-line-length-none', '-I', str(work),
                    str(TEMPLATE.parent / 'Source/BornSupport/mc_finite.f90'),
                    str(TEMPLATE.parent / 'Source/BornSupport/mc_born_types.f90'),
                    str(TEMPLATE / 'mc_context_memory.f90'), str(TEMPLATE / 'weight_lines.f'),
                    str(ROOT / 'tests/input_files/check_fixed_order_rejection.f90'),
                    str(work / 'routines.f'), str(work / 'noops.f90'),
                    '-o', str(executable)], [str(executable)]):
                result = subprocess.run(command, cwd=work, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('PASS fixed-order rejection', result.stdout)
            self.assertIn('nonfinite weight; count =', result.stdout)

    def test_integrand_rejects_before_any_other_use_of_the_weights(self):
        sigint = fortran_routine(DRIVER, 'sigint')
        # once per point and once per Born class of a grouped process
        self.assertEqual(sigint.count('nonfinite_contribution=.false.'), 2)
        final = sigint[sigint.index('\n 12   continue'):]
        steps = [final.index('call ' + name) for name in (
            'include_bias_wgt', 'fill_mint_function(f)', 'reject_nonfinite_point(f,rejected)',
            'virt_surrogate_fit_point', 'reweight_scale', 'fill_pineappl_weights',
            'fill_plots')]
        self.assertEqual(steps, sorted(steps))

    def summary(self, logs, error=1.):
        with tempfile.TemporaryDirectory() as tmp:
            jobs = []
            for channel, steps in logs.items():
                directory = Path(tmp) / 'P0_uux_epem' / channel
                directory.mkdir(parents=True)
                for step, text in steps.items():
                    (directory / ('log_MINT%d.txt' % step)).write_text(text)
                jobs.append({'dirname': str(directory), 'p_dir': 'P0_uux_epem',
                             'resultABS': 90., 'wgt_frac': 1.})
            return aMCatNLOCmd.nonfinite_points_summary(SimpleNamespace(cross_sect_dict={
                'xsect': 100., 'errt': error, 'unit': 'pb'}), jobs)

    def test_run_summary(self):
        log = (' Total phase-space points rejected for nonfinite weights:  %d  of   %d\n'
               ' First rejected contribution type, sector, native history:   4   2   0\n')
        self.assertEqual(self.summary({'all_G1': {0: log % (5, 10), 1: 'no rejection'}}), '')
        text = self.summary({'all_G1': {1: 'no rejection'},
                             'all_G2': {2: log % (9, 10), 10: log % (10, 100)}})
        self.assertIn('WARNING: 10 phase-space points', text)
        self.assertIn('in 1 of the 2 integration jobs', text)
        self.assertIn('1.0e+01 pb are missing: 10% of the total', text)
        self.assertIn('P0_uux_epem/all_G2/log_MINT10.txt', text)
        text = self.summary({'all_G1': {1: log % (1, 100000)}})
        self.assertIn('Note: 1 phase-space points', text)
        self.assertNotIn('WARNING', text)

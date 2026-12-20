"""Reject invalid colours/kinematics without retaining part of a folded point."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_momentum_maps import ROOT, TEMPLATE, fortran_routine


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class NativeIntegrandFixture(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='mg5_born_flow_rejection_')
        cls.addClassCleanup(cls.tmp.cleanup)
        work = Path(cls.tmp.name)
        includes = {
            'nexternal.inc': 'integer nexternal,nincoming\nparameter(nexternal=5,nincoming=2)',
            'maxparticles.inc': 'integer max_particles\nparameter(max_particles=5)',
            'nFKSconfigs.inc': 'integer fks_configs\nparameter(fks_configs=8)',
            'genps.inc': 'integer ngraphs,ncolor\nparameter(ngraphs=1,ncolor=3)',
            'born_nhel.inc': 'integer max_bcol\nparameter(max_bcol=3)',
            'orders.inc': 'integer amp_split_size,nsplitorders\n'
                          'parameter(amp_split_size=1,nsplitorders=1)',
            'run.inc': 'integer ickkw\nlogical mcatnlo_delta\n'
                       'common/test_run/ickkw,mcatnlo_delta\n'
                       'integer,parameter :: deltar_mode=0,deltar_ordering=0\n'
                       'double precision,parameter :: deltar_qcut=1d0\n'
                       'double precision,parameter :: deltar_outer_ptj=0d0\n'
                       'logical,parameter :: fxfx_delta=.false.\n'
                       'logical delta_scalar_h\ncommon/c_delta_scalar_h/delta_scalar_h\n'
                       'double precision q2fact(2),xbk(2),scale\n'
                       'common/test_scales/q2fact,xbk,scale',
            'q_es.inc': 'double precision QES2\ncommon/coupl_es/QES2',
            'fks_info.inc': 'logical has_physical_fks_classes\n'
                            'integer fks_i_d(8),fks_j_d(8)\n'
                            'integer born_flavor_index_d(8)\n'
                            'common/test_fks_classes/born_flavor_index_d,has_physical_fks_classes',
            'mc_histories.inc': 'integer MC_HIST_COUNT\nparameter(MC_HIST_COUNT=1)',
        }
        for name, source in includes.items():
            (work / name).write_text(''.join('      '+line+'\n' for line in source.splitlines()))
        (work / 'routines.f').write_text(
            fortran_routine(TEMPLATE / 'fks_singular.f', 'get_born_flow') +
            fortran_routine(TEMPLATE / 'fks_singular.f', 'get_born_flow_weights') +
            fortran_routine(TEMPLATE / 'driver_mintMC.f', 'sigintF') +
            fortran_routine(TEMPLATE / 'driver_mintMC.f', 'sigintF_advance'))
        # These operations do not participate in the rejection protocol. The
        # fixture below supplies the Born proposals and contribution records.
        noops = ('find_iproc_map', 'setup_event_attributes',
                 'init_process_module_nbody_wrapper', 'select_native_recoil',
                 'check_fxfx_delta_rows',
                 'set_FxFx_scale', 'set_cms_stuff', 'set_born_spread_point',
                 'set_alphaS', 'include_multichannel_enhance', 'compute_ewsudakov',
                 'copy_scale', 'reset_copy_scales', 'save_shower_scale_nbody',
                 'Bornonly_shower_scale', 'compute_shower_scale_n1body',
                 'compute_prefactors_nbody', 'compute_prefactors_n1body',
                 'special_check_SoftSing', 'mc_set_history',
                 'vs_begin_point', 'reset_folded_virtual', 'virt_surrogate_fit_point',
                 'include_bias_wgt', 'sum_identical_contributions',
                 'apply_born_spread_weight','resolve_native_real_scalar','compute_real_emission_finish')
        (work / 'noops.f90').write_text('\n'.join(
            'subroutine '+name+'\nend subroutine' for name in noops))
        cls.executable = work / 'check_rejection'
        result = subprocess.run([
            shutil.which('gfortran'), '-O2', '-std=legacy', '-fcheck=all',
            '-ffixed-line-length-none', '-I', str(work),
            str(TEMPLATE / 'FKSParams.f90'),
            str(TEMPLATE / 'deltar_first.f90'),
            str(TEMPLATE / 'mc_decision_ledger.f90'),
            str(TEMPLATE / 'mc_context_memory.f90'), str(TEMPLATE / 'weight_lines.f'),
            str(ROOT / 'tests/input_files/born_flow_rejection_context.f90'),
            str(TEMPLATE / 'mc_point_state.f'), str(TEMPLATE / 'native_mc_point.f'), str(work / 'routines.f'), str(work / 'noops.f90'),
            str(ROOT / 'tests/input_files/check_born_flow_rejection.f90'),
            '-o', str(cls.executable)], cwd=work, capture_output=True, text=True)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    def check_mode(self, mode):
        result = subprocess.run([str(self.executable), mode], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('PASS '+mode, result.stdout)


class TestBornFlowRejection(NativeIntegrandFixture):
    def test_nonfinite_and_zero_colour_weights(self):
        self.check_mode('selection')

    def test_folding_rejects_radiation_dependent_born_coordinates(self):
        result = subprocess.run([str(self.executable), 'no_projection'],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('Folding requires event projection', result.stdout)

    def test_explicit_sum_requires_event_projection_without_folding(self):
        result = subprocess.run([str(self.executable), 'no_proj_exp'],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('FKSExplicitSum requires event projection', result.stdout)

    def test_unfolded_nbody_runs_do_not_require_event_projection(self):
        # Born-only and virtual-only runs never sum real-emission sectors.
        for mode in ('no_proj_born', 'no_proj_virt'):
            with self.subTest(mode=mode):
                self.check_mode(mode)

    def test_calibration_uses_s_weights_and_restores_production(self):
        self.check_mode('calibration')

    def test_calibration_rejects_the_complete_nonfinite_s_point(self):
        self.check_mode('calib_reject')

    def test_outer_rejection_discards_all_contributions(self):
        self.check_mode('outer')

    def test_later_native_failure_discards_earlier_folds(self):
        self.check_mode('native')

    def test_later_kinematic_failure_discards_earlier_folds(self):
        self.check_mode('kinematics')

    def test_kinematic_failure_with_explicit_outer_sum(self):
        self.check_mode('kinematics_exp')

    def test_born_only_rejection(self):
        self.check_mode('born')

    def test_virtual_only_rejection(self):
        self.check_mode('virtual')

    def test_rejection_below_born_cuts(self):
        self.check_mode('uncut')

    def test_rejection_with_explicit_outer_fks_sum(self):
        self.check_mode('explicit')

    def test_fxfx_clustering_record_per_sector_and_fold(self):
        self.check_mode('fxfx_records')

    def test_delta_h_start_stays_with_the_selected_fold(self):
        for case in ('directed_h', 'scalar_h', 'scalar_h_cut'):
            with self.subTest(case=case):
                self.check_mode(case)

    def test_outer_rejection_with_native_sector_matching(self):
        self.check_mode('legacy')

    def test_massive_reference_without_soft_endpoint_keeps_shared_flow(self):
        for mode in ('massive', 'massive_middle', 'massive_uncut', 'massive_sampled'):
            with self.subTest(mode=mode):
                self.check_mode(mode)

    def test_unfolded_massive_reference_without_soft_endpoint_has_no_born_flow(self):
        # Without folds or an explicit FKS sum no S event shares this Born.
        self.check_mode('massive_unfolded')

    def test_nonfinite_weights_discard_all_folds_and_recover(self):
        for mode in ('weight_nan', 'weight_inf', 'weight_neginf', 'weight_scaled',
                     'weight_pdf', 'weight_parton', 'weight_sum'):
            with self.subTest(mode=mode):
                self.check_mode(mode)

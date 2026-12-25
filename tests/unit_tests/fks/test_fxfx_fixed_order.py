"""Fixed-order FxFx: every term of sigint has the scales of its own state.

The counterevents have those of their underlying Born and the real event its
own, for physical flavours as well as for the flavour rows of a grouped output,
which cluster in different ways at the same momenta.
"""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_fo_kinematics_reuse import reuse_module
from tests.unit_tests.fks.test_momentum_maps import ROOT, TEMPLATE, fortran_routine


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestFxFxFixedOrder(unittest.TestCase):

    # The FKS configurations 1, 2 and 3 have the same topology. 1, 3 and 4
    # have the first Born row, and 2 the second one.
    includes = {
        'nexternal.inc': 'integer nexternal,nincoming\n'
                         'parameter(nexternal=7,nincoming=2)',
        'nFKSconfigs.inc': 'integer fks_configs,fks_integrated\n'
                           'parameter(fks_configs=4,fks_integrated=4)',
        'run.inc': 'integer ickkw,ktscheme\n'
                   'logical do_rwgt_scale,do_rwgt_pdf\n'
                   'common/test_run/ickkw,ktscheme,do_rwgt_scale,do_rwgt_pdf',
        'orders.inc': 'integer amp_split_size,maxchannels,nsplitorders\n'
                      'parameter(amp_split_size=1,maxchannels=1,nsplitorders=2)',
        'genps.inc': 'integer ngraphs,ncolor\nparameter(ngraphs=2,ncolor=1)',
        'born_nhel.inc': 'integer max_bhel\nparameter(max_bhel=2)',
        'fks_info.inc': 'logical has_physical_fks_classes\n'
                        'parameter(has_physical_fks_classes=%s)\n'
                        'integer nborn_flavor_configs\n'
                        'parameter(nborn_flavor_configs=2)\n'
                        'integer fks_j_d(4),fks_topology_d(4),born_fks_map_d(4)\n'
                        'integer born_flavor_index_d(4),born_fks_config_d(2)\n'
                        'data fks_j_d/3,3,3,1/,fks_topology_d/1,1,1,2/\n'
                        'data born_fks_map_d/1,2,1,1/\n'
                        'data born_flavor_index_d/1,2,1,1/\n'
                        'data born_fks_config_d/1,2/',
        'has_ewsudakov.inc': 'logical has_ewsudakov\n'
                             'parameter(has_ewsudakov=.false.)',
    }
    routines = {
        'driver_mintFO.f': ('sigint', 'fo_setup_fks_maps', 'fo_real_kinematics',
                            'fo_real_event_scale', 'fo_prefetch_draw',
                            'fo_prefetch_born_nbody', 'update_fks_dir_FO',
                            'setup_ini_fin_fks_map', 'setup_physical_fks_map',
                            'finalize_fixed_order_born_class'),
        'fks_singular.f': ('set_FxFx_scale',),
    }
    # These operations do not participate in selecting the scales. The fixture
    # supplies the Born and real process metadata and records the scales that
    # every contribution receives, including the counterevents that pass the
    # collinear cuts while their Born point fails its cuts.
    noops = ('fks_inc_chooser', 'leshouche_inc_chooser', 'setcuts',
             'setfksfactor', 'refresh_born_cache', 'compute_prefactors_nbody',
             'compute_prefactors_n1body', 'init_process_module_n1body_wrapper',
             'sborn_amp_frame',
             'sborn_frame', 'compute_ewsudakov_buffered',
             'sudakov_wrapper_frame',
             'bornsoftvirtual_buffered', 'sreal_store_buffered',
             'sreal_deg_buffered', 'include_PDF_and_alphas', 'include_bias_wgt',
             'reweight_scale', 'reweight_pdf', 'fill_pineappl_weights',
             'fill_MC_integer', 'fill_plots', 'vs_begin_point',
             'reset_folded_virtual', 'virt_surrogate_fit_point',
             'compute_hard_real_channels')

    def check_scales(self, grouped):
        with tempfile.TemporaryDirectory(prefix='mg5_fxfx_fixed_order_') as tmp:
            work = Path(tmp)
            for name, source in self.includes.items():
                if name == 'fks_info.inc':
                    source = source % ('.true.' if grouped else '.false.')
                (work / name).write_text(''.join(
                    '      ' + line + '\n' for line in source.splitlines()))
            shutil.copyfile(TEMPLATE / 'timing_variables.inc',
                            work / 'timing_variables.inc')
            (work / 'reuse.f').write_text(reuse_module())
            (work / 'driver.f').write_text('\n'.join(
                fortran_routine(TEMPLATE / filename, name)
                for filename, names in self.routines.items() for name in names))
            (work / 'noops.f90').write_text('\n'.join(
                'subroutine ' + name + '\nend subroutine' for name in self.noops))
            executable = work / 'check_fixed_order'
            fixture = ROOT / 'tests/input_files/check_fxfx_fixed_order.f90'
            result = subprocess.run([
                shutil.which('gfortran'), '-O0', '-std=legacy', '-fcheck=all',
                '-ffixed-line-length-none', '-I', str(work),
                str(TEMPLATE.parent / 'Source/timing.f'),
                str(TEMPLATE / 'fks_phase_space_data.f'), str(fixture),
                str(work / 'reuse.f'), str(work / 'driver.f'),
                str(work / 'noops.f90'), '-o', str(executable)],
                cwd=work, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = subprocess.run([str(executable)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('PASS fixed-order FxFx counterevent scales', result.stdout)

    def test_counterevent_and_real_scales(self):
        self.check_scales(grouped=False)

    def test_grouped_rows_have_their_own_scales(self):
        """Rows of one FKS topology are evaluated at the same momenta. The
        counterevents had the scales of the real event, and the real events
        those of the first row (K39)."""
        self.check_scales(grouped=True)

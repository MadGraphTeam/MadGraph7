"""Compiled regressions for FxFx resonance selection and 2 -> 1 processes."""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_momentum_maps import ROOT, TEMPLATE, fortran_routine


CLUSTER_ROUTINES = (
    'cluster_and_reweight', 'get_step_mother_pdg', 'iforest_to_list',
    'cluster', 'Reweighting', 'set_particle_type', 'reset_valid_confs',
    'limit_cluster_iconfig', 'IsBreitWigner', 'remove_confs_BW',
    'cluster_one_step', 'mixed_cluster_scale', 'line_type', 'update_valid_confs', 'update_momenta',
    'make_cluster_config_masks',
    'update_imap', 'set_cluster_conf', 'link_clustering_to_iforest',
    'set_cluster_pdg_2_1_process', 'update_cluster_scales',
    'cluster_scale', 'get_clustering_type', 'qcd_vertex_mask',
    'startQCDvertex', 'IR_cluster',
    'matching_particles', 'fill_type', 'get_type', 'update_type',
    'djb_clus', 'dj_clus', 'crossp', 'rotate', 'constr')


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestFxFxClustering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tempdir = tempfile.TemporaryDirectory(prefix='mg5_fxfx_clustering_')
        cls.addClassCleanup(cls.tempdir.cleanup)
        work = Path(cls.tempdir.name)
        includes = {
            'run.inc': ('      integer lpp(2)\n'
                        '      double precision bwcutoff\n'
                        '      common/test_run/bwcutoff,lpp\n'),
            'cuts.inc': ('      integer maxjetflavor\n'
                         '      parameter(maxjetflavor=5)\n'),
            'nexternal.inc': ('      integer nexternal,nincoming\n'
                             '      parameter(nexternal=4,nincoming=2)\n'),
            'maxconfigs.inc': ('      integer lmaxconfigs\n'
                              '      parameter(lmaxconfigs=2)\n'),
            'maxparticles.inc': ('      integer max_branch\n'
                                '      parameter(max_branch=2)\n'),
            'nFKSconfigs.inc': ('      integer fks_configs\n'
                               '      parameter(fks_configs=1)\n'),
            'real_from_born_configs.inc': (
                '      integer real_from_born_conf(2,1)\n'
                '      parameter(real_from_born_conf=reshape([1,2],[2,1]))\n'),
        }
        for filename, contents in includes.items():
            (work / filename).write_text(contents)
        shutil.copyfile(TEMPLATE / 'timing_variables.inc', work / 'timing_variables.inc')
        # Exported topology and model data are supplied by the fixture. Retain
        # the production wrapper, clustering, reweighting and kinematic code.
        (work / 'state.f90').write_text(
            'module fks_phase_space_data\n'
            'double precision :: p_born(0:3,3),p_ev(0:3,4)\nend module\n'
            'module mc_native_context\n'
            'integer :: native_epoch=0,active_context=1\n'
            'integer,parameter :: context_providers(3)=[1,2,3]\nend module\n'
            'module weight_lines\n'
            'integer :: pdg_uborn(4,0:0),pdg(4,0:0)\nend module\n')
        routines = [fortran_routine(TEMPLATE / 'cluster.f', name)
                    for name in CLUSTER_ROUTINES]
        routines += [fortran_routine(ROOT / 'Template/NLO/Source/kin_functions.f', name)
                     for name in ('dot', 'SumDot')]
        (work / 'clustering.f').write_text('\n'.join(routines))
        cls.executable = work / 'check_clustering'
        result = subprocess.run([
            shutil.which('gfortran'), str(TEMPLATE.parent / 'Source/timing.f'), '-O0', '-g', '-std=legacy',
            '-ffixed-line-length-none', '-fcheck=all',
            '-finit-integer=-777', '-finit-real=snan',
            '-ffpe-trap=invalid,zero,overflow', '-I', str(work),
            str(work / 'state.f90'), str(work / 'clustering.f'),
            str(ROOT / 'HELAS/boostx.F'),
            str(ROOT / 'tests/input_files/check_fxfx_clustering.f90'),
            '-o', str(cls.executable)], cwd=work, capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)

    def check_clustering(self, mode):
        result = subprocess.run([str(self.executable), mode],
                                capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('PASS ' + mode, result.stdout)

    def test_winning_resonance_keeps_its_invariant_mass(self):
        self.check_clustering('resonance')

    def test_later_resonance_does_not_change_winning_nonresonance(self):
        self.check_clustering('nonresonance')

    def test_initial_state_candidate_clears_resonance_flag(self):
        self.check_clustering('initial_state')

    def test_zero_branching_clustering(self):
        self.check_clustering('zero')

    def test_zero_branching_wrapper_scales_and_weights(self):
        self.check_clustering('wrapper')

    def test_nonzero_branching_qcd_core_scale(self):
        self.check_clustering('qcd_core')

    def test_zero_branching_coloured_core_mother(self):
        self.check_clustering('quark_core_zero')

    def test_single_top_coloured_core_mother(self):
        self.check_clustering('quark_core_branch')

    def test_mixed_orders_massive_pair(self):
        """q qbar > t tbar through a gluon or a photon/Z has a unique scale"""
        self.check_clustering('mixed_heavy')

    def test_mixed_orders_massless_pair_without_recoil(self):
        """The kT-measure of q qbar > Q Qbar is the invariant mass"""
        self.check_clustering('mixed_light')

    def test_mixed_orders_types_follow_the_diagram(self):
        """Types of an earlier clustering are taken from the valid diagrams"""
        self.check_clustering('mixed_history')

    def test_mixed_orders_recoiling_massless_pair_is_refused(self):
        """kT-measure (gluon) and invariant mass (photon) differ with recoil"""
        result = subprocess.run([str(self.executable), 'mixed_ambiguous'],
                                capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('the clustering scale is ambiguous', result.stdout)
        self.assertNotIn('PASS', result.stdout)

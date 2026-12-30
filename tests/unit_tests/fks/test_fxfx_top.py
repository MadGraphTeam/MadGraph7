"""FxFx merging of stable top pairs and of W+ with fxfx_delta."""

from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from tests.unit_tests.fks.test_momentum_maps import ROOT, TEMPLATE, fortran_routine


def compile_fixture(work, *files):
    result = subprocess.run([
        shutil.which('gfortran'), '-O0', '-g', '-std=legacy',
        '-ffixed-line-length-none', '-fcheck=all',
        '-finit-integer=-777', '-finit-real=snan',
        '-ffpe-trap=invalid,zero,overflow', '-I', str(work),
        '-ffunction-sections', '-fdata-sections',
        '-Wl,-dead_strip' if sys.platform == 'darwin' else '-Wl,--gc-sections',
        *map(str, files), '-o', 'check'], cwd=work, capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError(result.stdout + result.stderr)


def write_conditions(work):
    """The conditions of the driver, with the foldings of deltar_lattice."""
    driver = (TEMPLATE / 'driver_mintMC.f').read_text()
    start = driver.index('      if (mcatnlo_delta.and.ickkw.eq.3.and..not.fxfx_delta)')
    stop = driver.index('      if (history_options.and.deltar_mode.eq.3)', start)
    (work / 'gate.inc').write_text(driver[start:stop])
    mint = (TEMPLATE / 'mint_module.f90').read_text()
    folds = next(line for line in mint.splitlines() if ':: deltar_lattice_folds(' in line)
    start = mint.index('  function deltar_lattice_rule(')
    stop = mint.index('  logical function deltar_lattice_on()', start)
    (work / 'state.f90').write_text(
        'module mint_module\ninteger native_fxfx_marker(4)\n' + folds
        + '\ncontains\n' + mint[start:stop] + 'end module\n')


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestFxFxTopMarker(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory(prefix='mg7_fxfx_marker_')
        cls.addClassCleanup(cls.tmp.cleanup)
        base = Path(cls.tmp.name)
        (base / 'Source/PDF').mkdir(parents=True)
        shutil.copyfile(TEMPLATE.parent / 'Source/pdf.inc', base / 'Source/PDF/pdf.inc')
        cls.dirs = {}
        for n in range(4, 7):
            work = base / 'SubProcesses' / str(n)
            cls.dirs[n] = work
            work.mkdir(parents=True)
            for name in ('run.inc', 'cuts.inc'):
                shutil.copyfile(TEMPLATE.parent / 'Source' / name, work / name)
            for name, content in {
                'nexternal.inc': f'integer, parameter :: nexternal={n},nincoming=2',
                'genps.inc': 'integer, parameter :: maxproc=2,maxflow=1',
                'born_nhel.inc': 'integer, parameter :: max_bcol=1',
                'nFKSconfigs.inc': 'integer, parameter :: fks_configs=2',
                'fks_info.inc': 'integer pdg_type_d(2,nexternal),fks_i_d(2),fks_j_d(2)',
                'born_leshouche.inc': '''integer iproc_born
common /mc_native_born_lh/ idup,mothup,icolup
common /mc_native_born_count/ iproc_born''',
                'leshouche_decl.inc': '''integer,parameter :: maxproc_used=2,maxflow_used=1
integer idup_d(2,nexternal,2),mothup_d(2,2,nexternal,2),icolup_d(2,2,nexternal,1),niprocs_d(2)''',
            }.items():
                (work / name).write_text(''.join('      ' + line + '\n'
                                                 for line in content.splitlines()))
            (work / 'marker.f').write_text('\n'.join(
                fortran_routine(TEMPLATE / source, name) for source, names in (
                    ('driver_mintMC.f', ('set_fxfx_grid_marker', 'check_fxfx_delta_settings',
                                         'setup_event_attributes')),
                    ('handling_lhe_events.f', ('fxfx_stable_core',)),
                    ('chooser_functions.f', ('leshouche_inc_chooser', 'read_leshouche_info')),
                ) for name in names))
            write_conditions(work)
            compile_fixture(work, 'state.f90', 'marker.f',
                            ROOT / 'tests/input_files/check_fxfx_top_marker.f')

    def run_fixture(self, core, jets, fixture, mode=3, ptj=10, error=None):
        ids = [2, -2, 6, -6] if core == 6 else [2, -1, 24]
        ids += [21] * jets
        work = self.dirs[len(ids) + 1]
        lines = []
        for sector in (1, 2):
            for flavour in (1, 2):
                real = ids + [21]
                if sector == 2 and flavour == 2:
                    real[2:] = real[2:][::-1]  # arbitrary order in the other sector
                    if fixture == 'bad_real':
                        real[-1] = 22
                if sector == 1 and fixture == 'count':
                    real[-1] = 22
                lines.append('I %d %d %s\n' % (sector, flavour, ' '.join(map(str, real))))
        (work / 'leshouche_info.dat').write_text(''.join(lines))
        data = '%d %d %d %s\n%s\n' % (core, jets, mode, ptj, ' '.join(map(str, ids)))
        result = subprocess.run(['./check', fixture], input=data, cwd=work,
                                capture_output=True, text=True)
        output = result.stdout + result.stderr
        if error is None:
            self.assertEqual(result.returncode, 0, output)
            self.assertIn('PASS ' + fixture, output)
        else:
            self.assertNotEqual(result.returncode, 0, output)
            self.assertIn('fxfx_delta' + error, output)

    def test_markers_and_event_labels(self):
        for core, count in ((24, 3), (6, 2)):
            for jets in range(count):
                for fixture, mode, ptj in (('native', 0, 10), ('control', 0, 10),
                                           ('jet_10', 3, 10), ('rho', 3, 5)):
                    with self.subTest(core=core, jets=jets, fixture=fixture):
                        self.run_fixture(core, jets, fixture, mode, ptj)

    def test_conditions_of_the_driver(self):
        for case, mode, error in [('kl', 0, ': MCExplicitKLSum must be off'), ('kl', 3, ': MCExplicitKLSum must be off'),
                                  ('step0_kl', 3, ': MCExplicitKLSum must be off'),
                                  ('folds', 0, ' with deltar_mode=0 needs folding'),
                                  ('folds', 3, ' with deltar_mode=3 needs a folding'),
                                  ('scalar_h', 0, ' needs NLO+PS'), ('mode', 1, ' needs NLO+PS'),
                                  ('unopted', 0, ''), ('sum', 3, ' needs MCVirtualInS')]:
            with self.subTest(case=case, mode=mode):
                self.run_fixture(6, 0, case, mode, error=error)

    def test_wrong_cores_and_parameters(self):
        for fixture, reason in (
                ('empty', 'only W+ or top-pair'), ('mixed', 'Born processes'),
                ('missing', 'only W+ or top-pair'), ('incoming', 'only W+ or top-pair'),
                ('same_sign', 'only W+ or top-pair'), ('zero', 'only W+ or top-pair'),
                ('bad_real', 'real processes'), ('count', 'inconsistent number'),
                ('massless', 'the top quark'), ('different', 'the top quark'),
                ('octet', 'the top quark'), ('scalar', 'the top quark'),
                ('bottom', 'five massless'), ('four', 'need 13 TeV'),
                ('kernel', 'deltar_mode=3 needs')):
            with self.subTest(fixture=fixture):
                self.run_fixture(6, 1, fixture, error=': ' + reason)
        self.run_fixture(24, 0, 'wminus', error=': only W+ or top-pair')
        self.run_fixture(6, 0, 'jet_10', ptj=11, error=': need 13 TeV')


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestFxFxTopCluster(unittest.TestCase):
    def test_massive_scales_and_sudakovs(self):
        from tests.unit_tests.fks.test_fxfx_clustering import CLUSTER_ROUTINES
        tmp = tempfile.TemporaryDirectory(prefix='mg7_fxfx_pair_')
        self.addCleanup(tmp.cleanup)
        work = Path(tmp.name)
        for name, content in {
            'nexternal.inc': 'integer,parameter :: nexternal=6,nincoming=2',
            'maxconfigs.inc': 'integer,parameter :: lmaxconfigs=1',
            'run.inc': '''integer lpp(2)
integer,parameter :: ickkw=3
double precision bwcutoff
common/test_run/bwcutoff,lpp''',
            'cuts.inc': 'integer,parameter :: maxjetflavor=5',
            'orders.inc': 'integer,parameter :: nsplitorders=1',
        }.items():
            (work / name).write_text(''.join('      ' + line + '\n'
                                             for line in content.splitlines()))
        names = (*CLUSTER_ROUTINES, 'sudakov_gamma', 'sudakov_exp',
                 'expanded_sudakov_exp', 'QCDsudakov')
        routines = [fortran_routine(TEMPLATE / 'cluster.f', name) for name in names
                    if name not in ('cluster_and_reweight', 'get_step_mother_pdg')]
        routines += [fortran_routine(TEMPLATE.parent / 'Source/kin_functions.f', name)
                     for name in ('dot', 'SumDot')]
        (work / 'cluster.f').write_text('\n'.join(routines))
        compile_fixture(work, TEMPLATE / 'FKSParams.f90', 'cluster.f', ROOT / 'HELAS/boostx.F',
                        TEMPLATE.parent / 'Source/dgauss.f',
                        ROOT / 'tests/input_files/check_fxfx_top_cluster.f90')
        for beam in (2, 21):
            for n in (4, 5, 6):
                with self.subTest(beam=beam, n=n):
                    result = subprocess.run(['./check', str(n), str(beam)], cwd=work,
                                            capture_output=True, text=True)
                    output = result.stdout + result.stderr
                    self.assertEqual(result.returncode, 0, output)
                    self.assertIn('PASS', output)


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestFxFxTopCuts(unittest.TestCase):
    def test_generation_bounds_and_outer_partition(self):
        for n in (5, 6):
            with self.subTest(n=n), tempfile.TemporaryDirectory(prefix='mg7_fxfx_cuts_') as tmp:
                work = Path(tmp)
                for name in ('run.inc', 'cuts.inc'):
                    shutil.copyfile(TEMPLATE.parent / 'Source' / name, work / name)
                for name, content in {
                    'nexternal.inc': f'integer, parameter :: nexternal={n},nincoming=2',
                    'genps.inc': 'integer, parameter :: maxproc=1,maxflow=1,max_branch=5,lmaxconfigs=1',
                    'nFKSconfigs.inc': 'integer, parameter :: fks_configs=2,fks_integrated=2',
                    'fks_info.inc': '''integer,parameter :: fks_i_d(2)=[nexternal,nexternal]
integer,parameter :: fks_j_d(2)=[1,3]''',
                    'coupl.inc': 'double precision,parameter :: nf=5d0',
                    'pmass.inc': '''pmass=0d0
pmass(3:4)=173d0''',
                    'born_props.inc': '',
                    'state.f': '''module fks_phase_space_data
double precision tau_Born_lower_bound,tau_lower_bound_resonance,tau_lower_bound
end module
module mc_native_context
integer :: active_context=1,native_context_ids(2)=1,active_history=0
logical :: native_mapping=.false.
end module
module mint_module
integer,parameter :: maxchannels=1,iconfig=1,ichan=1
logical,parameter :: nlo_ps=.true.,FKSExplicitSum=.true.
end module''',
                }.items():
                    (work / name).write_text(''.join('      ' + line + '\n'
                                                     for line in content.splitlines()))
                (work / 'cuts.f').write_text('\n'.join(
                    fortran_routine(TEMPLATE / source, name) for source, names in (
                        ('setcuts.f', ('setcuts', 'set_tau_min')),
                        ('cuts.f', ('identify_QCD_partons', 'passcuts_fxfx')),
                    ) for name in names))
                compile_fixture(work, 'state.f', 'cuts.f',
                                ROOT / 'tests/input_files/check_fxfx_top_cuts.f')
                result = subprocess.run(['./check'], cwd=work, capture_output=True, text=True)
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, 0, output)
                self.assertIn('PASS', output)


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestFxFxTopDelta(unittest.TestCase):
    def test_massive_folded_delta_and_h_starts(self):
        from tests.unit_tests.fks.test_momentum_maps import mc_counterterm_test_module
        for n in (5, 6):
            with self.subTest(n=n), tempfile.TemporaryDirectory(prefix='mg7_fxfx_delta_') as tmp:
                work = Path(tmp)
                for name, content in {
                    'nexternal.inc': f'integer, parameter :: nexternal={n},nincoming=2',
                    'genps.inc': 'integer, parameter :: maxproc=1',
                    'born_nhel.inc': 'integer, parameter :: max_bcol=1',
                    'nFKSconfigs.inc': 'integer, parameter :: fks_configs=1',
                    'run.inc': '''integer lpp(2)
common /test_lpp/ lpp
logical delta_scalar_h
common /c_delta_scalar_h/ delta_scalar_h''',
                    'born_leshouche.inc': '''integer, parameter :: iproc_born=1
common /test_born/ idup,mothup,icolup''',
                    'leshouche_decl.inc': '''integer idup_d(1,nexternal,1),mothup_d(1,2,nexternal,1)
integer icolup_d(1,2,nexternal,1),niprocs_d(1)''',
                }.items():
                    (work / name).write_text(''.join('      ' + line + '\n'
                                                     for line in content.splitlines()))
                shutil.copyfile(TEMPLATE / 'MCmasses_PYTHIA8.inc', work / 'MCmasses_PYTHIA8.inc')
                names = ('compute_delta', 'get_delta_stopping_scales', 'get_delta_connections',
                         'delta_leg_probability', 'gl_safe', 'get_parton_id', 'setSudType',
                         'pysudakov_safe', 'get_to_zero', 'emscafun', 'get_Hevent_starting_scales',
                         'compute_pTparton', 'ipbar')
                routines = mc_counterterm_test_module(names, include_kinematics=False)
                routines += fortran_routine(TEMPLATE.parent / 'Source/kin_functions.f', 'pt')
                (work / 'delta.f').write_text(routines)
                compile_fixture(work, TEMPLATE / 'qed_shower_support.f90', TEMPLATE / 'process_module.f90',
                                TEMPLATE / 'fks_phase_space_data.f', TEMPLATE / 'genps_fks_helpers.f',
                                TEMPLATE / 'mcatnlo_delta_scales.f90', TEMPLATE / 'herwig7_scales.f90',
                                TEMPLATE / 'scale_module.f90', 'delta.f', ROOT / 'vendor/SudGen/sudakov.f',
                                *(TEMPLATE.parent / 'Source/CERNLIB' / src
                                  for src in ('dfint.f', 'kerset.f', 'abend.f', 'lenocc.f')),
                                ROOT / 'tests/input_files/check_fxfx_top_delta.f90')
                result = subprocess.run(['./check'], cwd=work, capture_output=True, text=True)
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, 0, output)
                self.assertEqual(output.count('PASS'), 2, output)

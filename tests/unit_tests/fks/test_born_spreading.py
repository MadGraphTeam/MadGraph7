"""Born spreading: the exact table fit, its learning in MINT step 0, the
S-event grouping and application, the radiation measure and the table file."""

from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / 'Template/NLO/SubProcesses'


def mint_support(work, real_weight_lines=False, real_fks_params=False, real_ranmar=False):
    from tests.unit_tests.fks.mint_fixture import mint_runtime_modules
    (work / 'params.f90').write_text(
        ('' if real_fks_params else 'module FKSParams\n'
        'logical :: use_poly_virtual=.false.\n'
        'integer :: VirtTrickSurrogate=2\n'
        'logical :: FKSSectorLearning=.false.\n'
        'double precision :: FKSSectorLearningBudget=.20d0\n'
        'double precision :: virt_fraction=1d0,min_virt_fraction=0.01d0\n'
        'end module\n') +
        'module mc_native_context\n'
        'logical :: native_mapping=.false.\n'
        'end module\n')
    # These deterministic checks need neither plots nor FKS sampling.
    unused = ('accum', 'hwu_accum_iter', 'hwu_add_points', 'initplot',
              'empty_mc_integer', 'regrid_mc_integer', 'reset_mc_grid')
    # The learning probes' random stream is seeded with ranmar's rmarin.
    if not real_ranmar:
        unused += ('rmarin',)
    polyfit = ('add_point_polyfit', 'do_polyfit', 'get_polyfit',
               'init_polyfit', 'restore_polyfit', 'save_polyfit')
    (work / 'stubs.f90').write_text(
        ''.join('subroutine %s\nend subroutine\n' % name for name in unused) +
        ''.join('subroutine %s\nstop 99\nend subroutine\n' % name for name in polyfit))
    support = []
    if real_fks_params:
        (work / 'orders.inc').write_text(
            '      integer nsplitorders\n      parameter(nsplitorders=1)\n')
        support.append(str(TEMPLATE / 'FKSParams.f90'))
    return support + [str(TEMPLATE.parent / 'Source/timing.f'), str(work / 'params.f90'),
            *mint_runtime_modules(work),
            str(TEMPLATE / 'virtual_surrogate.f90'), str(TEMPLATE / 'mint_module.f90'),
            str(work / 'stubs.f90')]


def routine(path, name):
    """Compile the production routines without unrelated matrix elements."""
    pattern = r'^      (?:subroutine|(?:double precision|logical) function) ' + name + r'\b.*?^      end\s*$'
    return re.search(pattern, path.read_text(), re.M | re.S | re.I).group(0) + '\n'


def negative_mass_derivatives(rows, f):
    """One-sided derivatives of sum_i max(0,-(b_i f+c_i)) at f."""
    left = right = 0.0
    for b, c in rows:
        z = b * f + c
        tol = 1e-12 * (abs(b * f) + abs(c))
        if z < -tol:
            left -= b
            right -= b
        elif abs(z) <= tol:
            # At a turning point the row is negative on one side only.
            if b > 0:
                left -= b
            elif b < 0:
                right -= b
    return left, right


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestBornSpreading(unittest.TestCase):
    def compile(self, work, sources, name, extra=()):
        executable = work / name
        result = subprocess.run(
            [shutil.which('gfortran'), '-O2', '-fcheck=all', *extra] +
            [str(source) for source in sources] + ['-o', str(executable)],
            cwd=work, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return executable

    def test_table_fit_is_the_exact_optimum(self):
        """Certify optimality of the water filling by its KKT conditions."""
        with tempfile.TemporaryDirectory(prefix='mg5_born_solver_') as tmp:
            work = Path(tmp)
            executable = self.compile(work, [
                TEMPLATE / 'born_spreading.f90',
                ROOT / 'tests/input_files/check_born_spreading_solver.f90'], 'check_solver')
            result = subprocess.run([str(executable)], cwd=work, capture_output=True,
                                    text=True, timeout=60)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            tokens = (work / 'solver_cases.txt').read_text().split()
            position = 0
            cases = 0
            while position < len(tokens):
                nu, nv, ipow, n = (int(t) for t in tokens[position:position + 4])
                position += 4
                rows = [tuple(float(t) for t in tokens[position + 4 * i:position + 4 * i + 4])
                        for i in range(n)]
                position += 4 * n
                values = [float(t) for t in tokens[position:position + nu * nv]]
                position += nu * nv
                cases += 1
                power = (2.0, 3.0)[ipow - 1]
                edges_u = [1.0 if k == nu else (k / nu) ** power for k in range(nu + 1)]
                edges_v = [1.0 if k == nv else (k / nv) ** power for k in range(nv + 1)]

                def cell(x, edges):
                    for k in range(len(edges) - 1):
                        if x < edges[k + 1]:
                            return k
                    return len(edges) - 2
                cells = {}
                for u, v, b, c in rows:
                    cells.setdefault(cell(u, edges_u) * nv + cell(v, edges_v), []).append((b, c))
                area = [(edges_u[k // nv + 1] - edges_u[k // nv]) *
                        (edges_v[k % nv + 1] - edges_v[k % nv]) for k in range(nu * nv)]
                cap = [min(1.0 / a, 100.0) for a in area]
                with self.subTest(grid=(nu, nv, ipow)):
                    self.assertAlmostEqual(sum(a * f for a, f in zip(area, values)), 1.0, places=12)
                    self.assertTrue(all(-1e-15 <= f <= c * (1 + 1e-12)
                                        for f, c in zip(values, cap)))
                    # Separable convex problem with one constraint: optimal
                    # iff no mass can move from a cell with positive factor to
                    # a cell below its cap at a lower marginal cost.
                    give = [negative_mass_derivatives(cells.get(k, []), values[k])[0] / area[k]
                            for k in range(nu * nv) if values[k] > 1e-14]
                    take = [negative_mass_derivatives(cells.get(k, []), values[k])[1] / area[k]
                            for k in range(nu * nv) if values[k] < cap[k] * (1 - 1e-12)]
                    scale = max(abs(b) for _, _, b, _ in rows) / min(area)
                    if give and take:   # a single cell has nothing to move
                        self.assertLessEqual(max(give), min(take) + 1e-10 * scale)
            self.assertEqual(cases, 4)

    def test_learning_preserves_the_integral_and_finds_the_optimum(self):
        """MINT0 learns the table from its own points without biasing it."""
        with tempfile.TemporaryDirectory(prefix='mg5_born_learning_') as tmp:
            work = Path(tmp)
            executable = self.compile(work, mint_support(work) + [
                ROOT / 'tests/input_files/check_born_spreading_learning.f90'], 'check_learning')
            for mode in ('on', 'off'):
                with self.subTest(mode=mode):
                    result = subprocess.run([str(executable), mode], cwd=work,
                                            capture_output=True, text=True, timeout=60)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    if mode == 'on':
                        self.assertIn('PASS MINT0 learning', result.stdout)
                        # Tables are scored on later, unseen iterations only.
                        self.assertIn('tables are scored from the next iteration on',
                                      result.stdout)
                        self.assertIn('Born spreading: final tables', result.stdout)
                        self.assertTrue((work / 'born_spreading.dat').is_file())
                    else:
                        self.assertIn('PASS unspread integral', result.stdout)

    def test_sector_grouping_application_and_table_file(self):
        """S terms are split for the rows and the tables applied per fold."""
        with tempfile.TemporaryDirectory(prefix='mg5_born_sectors_') as tmp:
            work = Path(tmp)
            support = mint_support(work, real_weight_lines=True)
            includes = {
                'nexternal.inc': 'integer nexternal,nincoming\nparameter(nexternal=5,nincoming=2)',
                'genps.inc': 'integer maxproc\nparameter(maxproc=2)',
                'nFKSconfigs.inc': 'integer fks_configs\nparameter(fks_configs=3)',
                'fks_info.inc': 'logical,parameter :: HAS_PHYSICAL_FKS_CLASSES=.false.\n'
                                'integer pdg_type_d(3,5),fks_i_d(3)\n'
                                'common/test_fks_info/pdg_type_d,fks_i_d',
            }
            for name, source in includes.items():
                (work / name).write_text(''.join('      ' + line + '\n'
                                               for line in source.splitlines()))
            shutil.copyfile(TEMPLATE / 'timing_variables.inc', work / 'timing_variables.inc')
            # Only S grouping is exercised; these supply the unused H metadata.
            (work / 'group_context.f90').write_text(
                'module process_module\ninteger :: ndelH=1\n'
                'integer :: event_colour_H(2,5,3,2)=0\nend module\n'
                'module scale_module\ndouble precision :: emsca_H(3,2,1,1)=1d0\nend module\n')
            (work / 'grouping.f').write_text(''.join(
                routine(TEMPLATE / 'fks_singular.f', name) for name in
                ('sum_identical_contributions', 'apply_born_spread_weight',
                 'born_spread_sv_type', 'pdg_equal', 'momenta_equal',
                 'momentum_component_equal')))
            executable = self.compile(work, support + [
                work / 'group_context.f90', TEMPLATE / 'mc_context_memory.f90',
                TEMPLATE / 'weight_lines.f', work / 'grouping.f',
                ROOT / 'tests/input_files/check_born_spreading_sectors.f90'],
                'check_sectors', extra=('-ffixed-line-length-132',))
            result = subprocess.run([str(executable)], cwd=work, capture_output=True,
                                    text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('PASS sector grouping and application', result.stdout)
            table = work / 'born_spreading.dat'
            saved = table.read_text().splitlines()
            result = subprocess.run([str(executable), 'load'], cwd=work,
                                    capture_output=True, text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('PASS load', result.stdout)

            def rejected(lines, message):
                table.write_text('\n'.join(lines) + '\n')
                result = subprocess.run([str(executable), 'load'], cwd=work,
                                        capture_output=True, text=True, timeout=30)
                self.assertNotEqual(result.returncode, 0)
                self.assertIn(message, result.stdout)
            # Sector 1's table: header, u edges, v edges and two factors.
            header = saved.index(next(line for line in saved[3:]
                                      if line.split()[:4] == ['1', '2', '1', '0']))
            with self.subTest(case='normalization'):
                lines = list(saved)
                lines[header + 3] = ' 2.0'
                rejected(lines, 'sector normalization constraint')
            with self.subTest(case='negative factor'):
                lines = list(saved)
                lines[header + 3] = ' 8.0'
                lines[header + 4] = ' -1.3333333333333333'
                rejected(lines, 'invalid factors')
            with self.subTest(case='edges'):
                lines = list(saved)
                lines[header + 1] = ' 0.0 0.5 0.9'
                rejected(lines, 'invalid cell edges')
            with self.subTest(case='process'):
                lines = list(saved)
                lines[1] = lines[1].replace(' 7', ' 8')
                rejected(lines, 'incompatible process')
            # Tables written by the fixed-grid calibration must be refitted.
            for version in (1, 2, 3):
                with self.subTest(obsolete_version=version):
                    lines = list(saved)
                    lines[0] = 'BORN_SPREAD %d' % version
                    rejected(lines, 'rerun integration step 0')

    def test_bad_iterations_recover_all_channels_while_learning(self):
        """A fresh grid scan must visit every channel while tables are learned."""
        with tempfile.TemporaryDirectory(prefix='mg5_born_recovery_') as tmp:
            work = Path(tmp)
            support = mint_support(work)
            # Observe the iteration number to supply controlled outliers. The
            # production driver and recovery routines themselves are unaltered.
            source = TEMPLATE / 'mint_module.f90'
            instrumented = work / 'mint_module.f90'
            instrumented.write_text(source.read_text().replace('private', 'public'))
            support[support.index(str(source))] = str(instrumented)
            executable = self.compile(work, support + [
                ROOT / 'tests/input_files/check_born_spreading_recovery.f90'],
                'check_recovery', extra=('-ffpe-trap=invalid,zero,overflow',))
            result = subprocess.run([str(executable)], cwd=work, capture_output=True,
                                    text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('2nd bad iteration in a row', result.stdout)
            self.assertIn('PASS MINT recovery while learning', result.stdout)

    def test_born_radiation_measure(self):
        """A table must preserve ISR and massless/massive FSR Born weights."""
        with tempfile.TemporaryDirectory(prefix='mg5_born_measure_') as tmp:
            work = Path(tmp)
            support = mint_support(work, real_fks_params=True)
            (work / 'nexternal.inc').write_text(
                '      integer nexternal,nincoming\n'
                '      parameter (nexternal=5,nincoming=2)\n')
            (work / 'genps.inc').write_text(
                '      integer max_branch,max_particles\n'
                '      parameter (max_branch=8,max_particles=8)\n')
            (work / 'run.inc').write_text('')
            (work / 'prefactor_support.f90').write_text(
                'module extra_weights\nend module\n'
                'subroutine initialize_weight_analysis\nend subroutine\n'
                'subroutine set_cms_stuff(slot)\ninteger slot\nend subroutine\n')
            source = routine(TEMPLATE / 'fks_singular.f', 'set_born_spread_point')
            source += routine(TEMPLATE / 'fks_singular.f', 'compute_prefactors_nbody')
            source += routine(TEMPLATE / 'fks_singular.f', 'rotate_invar')
            source += ''.join(routine(ROOT / 'Template/NLO/Source/kin_functions.f', name)
                              for name in ('dot', 'rho', 'threedot'))
            (work / 'maps.f').write_text(source)
            executable = self.compile(work, support + [
                TEMPLATE / 'fks_phase_space_data.f', TEMPLATE / 'genps_fks_helpers.f',
                TEMPLATE / 'genps_fks_radiation.f', work / 'prefactor_support.f90',
                work / 'maps.f', TEMPLATE / 'boostwdir2.f',
                ROOT / 'tests/input_files/check_born_spreading_measure.f90'],
                'check_measure', extra=(
                    '-ffixed-line-length-132', '-I', str(work),
                    '-ffunction-sections', '-fdata-sections',
                    '-Wl,-dead_strip' if sys.platform == 'darwin' else '-Wl,--gc-sections'))
            result = subprocess.run([str(executable)], cwd=work, capture_output=True,
                                    text=True, timeout=30)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('PASS Born radiation normalization', result.stdout)

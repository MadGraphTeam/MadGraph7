"""The momenta labels that fill_rwgt_lines writes for the reweighting information.

Every contribution of an event refers to its Born-type and its real-emission
momenta by a label into the list of momenta stored with the event. The production
routine is compiled against the production weight lines, without matrix elements.
"""

from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_momentum_maps import ROOT, TEMPLATE, fortran_routine


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestRwgtMomentaLabels(unittest.TestCase):
    def test_each_contribution_points_to_its_own_momenta(self):
        with tempfile.TemporaryDirectory(prefix='mg5_rwgt_momenta_') as tmp:
            work = Path(tmp)
            includes = {
                'nexternal.inc': 'integer nexternal,nincoming\n'
                                 'parameter(nexternal=5,nincoming=2)',
                'genps.inc': 'integer maxproc\nparameter(maxproc=1)',
                'nFKSconfigs.inc': 'integer fks_configs\nparameter(fks_configs=1)',
                'fks_info.inc': 'integer fks_i_d(1),fks_j_d(1)\n'
                                'parameter(fks_i_d=[5],fks_j_d=[4])',
            }
            for name, source in includes.items():
                (work / name).write_text(''.join('      ' + s + '\n' for s in source.splitlines()))
            (work / 'contexts.f90').write_text(
                'module mc_native_context\n'
                'integer :: history_permutations(5,1)=1\n'
                'end module\n')
            (work / 'rwgt.f').write_text('\n'.join(
                fortran_routine(TEMPLATE / 'fks_singular.f', name)
                for name in ('fill_rwgt_lines', 'momenta_equal')))
            executable = work / 'check_rwgt_momenta_labels'
            result = subprocess.run([
                shutil.which('gfortran'), '-O0', '-std=legacy', '-fcheck=all',
                '-ffixed-line-length-none', '-I', str(work),
                str(TEMPLATE / 'mc_context_memory.f90'),
                str(TEMPLATE.parent / 'Source/extra_weights.f'),
                str(TEMPLATE / 'weight_lines.f'), str(work / 'contexts.f90'),
                str(work / 'rwgt.f'),
                str(ROOT / 'tests/input_files/check_rwgt_momenta_labels.f90'),
                '-o', str(executable)], cwd=work, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = subprocess.run([str(executable)], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('PASS rwgt momenta labels', result.stdout)


if __name__ == '__main__':
    unittest.main()

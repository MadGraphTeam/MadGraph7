"""IEEE validation must not add state handling to unrelated module users."""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.test_born_spreading import mint_support, TEMPLATE
from tests.unit_tests.fks.mint_fixture import mint_runtime_modules


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestIEEEScope(unittest.TestCase):
    def test_module_users_do_not_save_floating_point_state(self):
        with tempfile.TemporaryDirectory(prefix='mg5_ieee_scope_') as tmp:
            work = Path(tmp)
            # Compile the production modules: checking only a USE statement
            # misses IEEE imports propagated through their .mod interfaces.
            mint_support(work)
            result = subprocess.run([
                'gfortran', '-O', '-c', 'params.f90',
                *mint_runtime_modules(work),
                str(TEMPLATE / 'virtual_surrogate.f90'),
                str(TEMPLATE / 'mint_module.f90'),
                str(TEMPLATE / 'qed_shower_support.f90')],
                cwd=work, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            probes = {
                'mint': 'integer function probe()\n'
                        'use mint_module, only: iconfig\n'
                        'probe=iconfig\nend function\n',
                'qed': 'logical function probe(pdg)\n'
                       'use qed_shower_support, only: pythia8_qed_radiator\n'
                       'integer pdg\nprobe=pythia8_qed_radiator(pdg,1d0)\n'
                       'end function\n',
                'finite': 'logical function probe(x)\n'
                          'use mc_finite, only: is_finite\n'
                          'real(8) x\nprobe=is_finite(x)\nend function\n',
            }
            for name, source in probes.items():
                with self.subTest(module=name):
                    (work / 'probe.f90').write_text(source)
                    result = subprocess.run([
                        'gfortran', '-O', '-S', 'probe.f90'],
                        cwd=work, capture_output=True, text=True)
                    self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                    self.assertNotIn('ieee_procedure_', (work / 'probe.s').read_text())

    def test_nlo_code_tests_finiteness_with_is_finite(self):
        # gfortran saves and restores the floating-point environment on every
        # call of a routine that uses an IEEE module, about 0.2 microseconds:
        # the NLO code tests finiteness with is_finite of mc_finite. Only its
        # fallback for representations other than binary64 uses
        # ieee_arithmetic, and the oracle report of mc_batch_trace, a debug
        # trace that stays a self-contained module.
        use = re.compile(r'^[ \t]*use\b[^!\n]*\bieee_(arithmetic|exceptions|features)\b',
                         re.IGNORECASE | re.MULTILINE)
        nlo = TEMPLATE.parent
        found = sorted(str(path.relative_to(nlo))
                       for path in nlo.rglob('*')
                       if path.suffix.lower() in ('.f', '.f90', '.inc') and path.is_file()
                       for _ in use.finditer(path.read_text(errors='replace')))
        self.assertEqual(found, ['Source/BornSupport/mc_finite.f90',
                                 'SubProcesses/mc_batch_trace.f90'])

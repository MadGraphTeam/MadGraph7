"""Polarized production lanes agree with independently framed scalar MEs."""
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from madgraph import MG5DIR
from tests.acceptance_tests import test_nlo_real_offload_contract as offload


def _frame_point(vectors, masses):
    energies = [math.sqrt(sum(x*x for x in v)+m*m) for v, m in zip(vectors, masses)]
    beam = sum(energies)/2
    return [[beam, 0, 0, beam], [beam, 0, 0, -beam]] + [[e, *v] for e, v in zip(energies, vectors)]


def _frame_input():
    """The real and Born momenta of the two events of the probe."""
    momenta = []
    for scale in (1., 1.4):
        momenta += _frame_point([[scale*x for x in v] for v in
                                 [[100,40,60], [-60,30,-20], [-40,-70,-40]]], [91.188,0,0])
        momenta += _frame_point([[scale*x for x in v] for v in
                                 [[100,40,60], [-100,-40,-60]]], [91.188,0])
    return '\n'.join(' '.join('%.17e' % x for x in v) for v in momenta)+'\n'


class TestNLOFrameRouting(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix='mg7_frame_routing_')

    def tearDown(self):
        shutil.rmtree(self.tmpdir)

    def test_polarized_production_lanes(self):
        self._check_production_lanes()

    def test_polarized_offloaded_production_lanes(self):
        self._check_production_lanes(backend='scalar')

    def _check_production_lanes(self, backend=None):
        """The lanes agree with the scalar real ME of the same output, in the
        frame of each event. An mg7 output (backend) has no Fortran real ME:
        its lanes and its scalar real ME are compared with the Fortran ones
        of a --me_exporter=fortran output of the same process as well."""
        data = _frame_input()
        if backend is None:
            build = self._build_pipeline('process')
            self._check_frame_result(self._run_pipeline(build, data))
        else:
            reference = self._check_frame_result(self._run_pipeline(
                self._build_pipeline('reference'), data))
            build = self._build_pipeline('process', backend)
            result = self._run_pipeline(build, data)
            self.assertIn('offload initialized: backend='+backend, result)
            checks = self._check_frame_result(result)
            for (actual, scalar), (_, fortran) in zip(checks, reference):
                self.assertAlmostEqual(actual, fortran, delta=abs(fortran)*1e-12)
                self.assertAlmostEqual(scalar, fortran, delta=abs(fortran)*1e-12)
        sub, flags, native_objects, native_flags = build
        self._check_isr_phase(sub, flags, data, native_objects, native_flags)

    def _build_pipeline(self, name, backend=None):
        """Output the process, with MadMatrix reals (--me_exporter=mg7) for
        a backend and with Fortran ones (--me_exporter=fortran) otherwise,
        and build the probe of its production lanes. The reference of the
        lanes is the scalar real ME of the same output (SMATRIX_REAL)."""
        root = Path(MG5DIR)
        output = Path(self.tmpdir)/name
        cmd = offload.TestNLORealFortranOracle._new_cmd()
        for line in ('set nb_core 2 --no_save',
                     'import model loop_sm',
                     'set apply_flavor_grouping False --no_save',
                     'generate u u~ > z{0} g [real=QCD]',
                     f'output standalone_fortran --fks --limits {output}'
                     f' --me_exporter={"mg7" if backend else "fortran"}'):
            offload.TestNLORealFortranOracle._run(cmd, line)
        # The FKS directory, not one of the PMM_* MadMatrix real directories
        # --me_exporter=mg7 adds next to it (glob order is arbitrary).
        sub = next(p for p in sorted((output/'SubProcesses').glob('P*'))
                   if not p.name.startswith('PMM_'))
        source = (root/'tests/input_files/nlo_frame_driver.f').read_text()
        source = source.replace('call smatrix_real_frame(', 'call frame_native_real(')
        source += '''
      subroutine frame_native_real(p,wgt)
      implicit none
      include 'nexternal.inc'
      include 'orders.inc'
      double precision p(0:3,nexternal),pf(0:3,nexternal),wgt
      double precision ret(amp_split_size)
      integer ids(nexternal),nfksprocess
      common/c_nfksprocess/nfksprocess
      call get_frame_mask_real(nfksprocess,ids)
      call boost_to_me_frame(p,nexternal,ids,pf)
      call smatrix_real(pf,ret,wgt)
      end
'''
        (sub/'frame_pipeline.f').write_text(source)
        subprocess.check_call(['make', '-j1'], cwd=output/'Source')
        # An mg7 output has no Fortran real ME (matrix_*.f).
        objects = [p.with_suffix('.o').name for p in sub.glob('matrix_*.f')]
        objects += [p.with_suffix('.o').name for p in sub.glob('b_sf_*.f')]
        objects += ['sborn_sf.o']
        objects += ['real_me_chooser.o', 'splitorders_stuff.o', 'born.o',
                    'extra_cnt_wrapper.o', 'frame_pipeline.o']
        oracle = offload.TestNLORealFortranOracle()
        native_objects = oracle._native_real_link_objects(str(output), str(sub))
        native_flags = oracle._native_real_link_flags(str(output), str(sub))
        objects += native_objects
        if 'driver.o' not in objects:
            objects.append('driver.o')
        backend_options = []
        bridge_flags = []
        if backend:
            backend_options = ['NLO_REAL_RUNTIME_BACKEND='+backend]
            subprocess.check_call(['make', '-f', 'nlo_real.mk', 'BACKEND='+backend,
                                   'FPTYPE=d', '-j1'], cwd=sub)
            objects += offload.NLO_REAL_OFFLOAD_OBJECTS
            bridge_flags = offload.native_bridge_link_flags()
        subprocess.check_call(['make', '-j1', *objects, *backend_options], cwd=sub)
        flags = ['gfortran', '-O0', '-I../../lib', '-I../../Source/MODEL',
                 '-ffixed-line-length-132', '-ffunction-sections', '-fdata-sections']
        subprocess.check_call(['make', 'fks_phase_space_data.o'], cwd=sub)
        for source, target in (('boost_to_frame.f', 'frame_boost.o'), ('driver_vec.f', 'frame_vec.o')):
            subprocess.check_call(flags+['-c', source, '-o', target], cwd=sub)
        runtime_objects = []
        if native_objects:
            # boost_to_frame.f routes the Born through sborn_native and
            # sborn_sf_native, and the native context activation syncs the
            # tables; all three live in mc_native_runtime.f (which needs
            # mc_native_props.f). A full FKS build links them through
            # BORN_SUPPORT_OBJECTS; here they are compiled with function
            # sections like native_context_probe.o, so the linker drops the
            # MC-only paths this probe never reaches (GNU ld --gc-sections
            # cannot drop anything from a single .text section).
            for source, target in (('mc_native_runtime.f', 'native_runtime_probe.o'),
                                   ('mc_native_props.f', 'native_props_probe.o')):
                subprocess.check_call(flags+['-ffixed-line-length-none', '-I.',
                                             '-c', source, '-o', target], cwd=sub)
                runtime_objects.append(target)
        (sub/'frame_lo2.f').write_text('\n'.join(
            (root/'Template/NLO/SubProcesses/ewsudakov_functions_dummy.f').read_text().splitlines()[:16])+'\n')
        subprocess.check_call(flags+['-c', 'frame_lo2.f', '-o', 'frame_lo2.o'], cwd=sub)
        subprocess.check_call(flags+['-c', str(root/'Template/Common/Source/impose_frame_rest.f'),
                                     '-o', 'frame_rest.o'], cwd=sub)
        subprocess.check_call(['gfortran', offload.native_section_link_flag(), '-o', 'frame_pipeline', *objects,
                               'fks_phase_space_data.o', 'frame_lo2.o', 'frame_rest.o', 'frame_boost.o',
                               'frame_vec.o', *runtime_objects, '-L../../lib', '-ldhelas', '-lmodel',
                               *bridge_flags, *native_flags], cwd=sub)
        return sub, flags, native_objects, native_flags

    def _run_pipeline(self, build, data):
        sub = build[0]
        # Native scalar helicity identities are cached for the run's fixed frame.
        # Each frame needs a fresh process, initialized before helicity discovery.
        result = ''.join(subprocess.check_output(['./frame_pipeline'], cwd=sub,
                          input=str(frame)+'\n'+data, text=True,
                          stderr=subprocess.STDOUT) for frame in (6, 8))
        (Path(self.tmpdir)/(sub.parent.parent.name+'_frame_result.log')).write_text(result)
        return result

    def _check_frame_result(self, result):
        """Check a probe run; its (lane, scalar reference) pairs."""
        checks = []
        links = 0
        for line in result.splitlines():
            fields = line.split()
            if not fields:
                continue
            if fields[0] == 'FRAME_CHECK':
                actual, reference = map(float, fields[3:])
                self.assertTrue(math.isfinite(actual) and math.isfinite(reference))
                self.assertAlmostEqual(actual, reference, delta=abs(reference)*1e-12)
                checks.append((actual, reference))
            elif fields[0] in ('FRAME_ARRAYS', 'FRAME_COL'):
                for error in map(float, fields[3:]):
                    self.assertTrue(math.isfinite(error))
                    self.assertLessEqual(error, 1e-12)
            elif fields[0] == 'FRAME_LINK':
                actual, reference, error = map(float, fields[5:])
                self.assertTrue(all(math.isfinite(value) for value in (actual, reference, error)))
                self.assertAlmostEqual(actual, reference, delta=abs(reference)*1e-12)
                self.assertLessEqual(error, 1e-12)
                links += 1
        self.assertEqual(len(checks), 8)
        self.assertEqual(links, 12)
        return checks

    def _check_isr_phase(self, sub, flags, data, native_objects, native_flags):
        """Compare the scalar ISR contraction with an independent tensor sum."""
        root = Path(MG5DIR)
        source = (root/'Template/NLO/SubProcesses/fks_singular.f').read_text()
        routines = []
        for name in ('sborncol_isr', 'AP_reduced',
                     'Qterms_reduced_spacelike', 'getaziangles'):
            start = source.index('      subroutine '+name+'(')
            routines.append(source[start:source.index('\n      end\n', start)+11])
        # Supply controlled nonzero Born tensors only in this isolated phase
        # probe. The full production-lane probe above uses the actual provider.
        blocks = '\n'.join(routines)
        self.assertEqual(blocks.count('call sborn_frame('), 2)
        self.assertEqual(blocks.count('call extra_cnt_frame('), 1)
        (sub/'isr_blocks.f').write_text(blocks.replace(
            'call sborn_frame(', 'call isr_probe_born(').replace(
            'call extra_cnt_frame(', 'call isr_probe_no_extra('))
        shutil.copy2(root/'tests/input_files/nlo_isr_frame_driver.f', sub/'isr_frame.f')
        for name in ('isr_blocks', 'isr_frame'):
            subprocess.check_call(flags+['-c', name+'.f', '-o', name+'.o'], cwd=sub)
        subprocess.check_call(['gfortran', offload.native_section_link_flag(), '-o', 'isr_frame',
                               'isr_blocks.o', 'isr_frame.o', 'frame_boost.o', 'frame_rest.o',
                               'fks_phase_space_data.o', 'born.o', 'extra_cnt_wrapper.o',
                               *native_objects,
                               '-L../../lib', '-lgeneric', '-ldhelas', '-lmodel',
                               *native_flags], cwd=sub)
        probe = subprocess.run(['./isr_frame'], cwd=sub, input=data, text=True,
                               stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        result = probe.stdout
        (Path(self.tmpdir)/'isr_result.log').write_text(result)
        self.assertEqual(probe.returncode, 0, result)
        self.assertEqual(result.count('ISR_FRAME'), 16)
        for line in result.splitlines():
            if line.split()[:1] == ['ISR_FRAME']:
                values = list(map(float, line.split()[5:]))
                self.assertTrue(all(math.isfinite(value) for value in values))
                self.assertLessEqual(values[-1], 1e-12)

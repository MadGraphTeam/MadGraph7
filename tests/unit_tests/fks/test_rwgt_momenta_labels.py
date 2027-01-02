"""The momenta that the reweighting information of an event refers to.

Every contribution of an event refers to its Born-type and its real-emission
momenta by a label into the list of momenta stored with the event. The production
routines are compiled against the production weight lines, without matrix
elements: fill_rwgt_lines writes the information, lhe_parser.py and
reweight_xsec_events.f read it back.
"""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import types
import unittest

from madgraph.various import lhe_parser

from tests.unit_tests.fks.test_momentum_maps import ROOT, TEMPLATE, fortran_routine

INPUTS = ROOT / 'tests/input_files'
INCLUDES = {
    'nexternal.inc': 'integer nexternal,nincoming\nparameter(nexternal=5,nincoming=2)',
    'genps.inc': 'integer maxproc\nparameter(maxproc=1)',
    'nFKSconfigs.inc': 'integer fks_configs\nparameter(fks_configs=1)',
    'fks_info.inc': 'integer fks_i_d(1),fks_j_d(1)\nparameter(fks_i_d=[5],fks_j_d=[4])',
}
MODULES = [TEMPLATE / 'mc_context_memory.f90', TEMPLATE.parent / 'Source/extra_weights.f',
           TEMPLATE / 'weight_lines.f']


def routines(path, *names):
    return '\n'.join(fortran_routine(path, name) for name in names)


def gfortran(work, *args, legacy=True):
    flags = ['-O0', '-fcheck=all', '-ffixed-line-length-none', '-I', str(work)]
    if legacy:
        flags.insert(1, '-std=legacy')
    return subprocess.run([shutil.which('gfortran')] + flags + [str(a) for a in args],
                          cwd=work, capture_output=True, text=True)


def write_sources(work):
    """The includes, a stand-in for the native context and the writer"""
    for name, source in INCLUDES.items():
        (work / name).write_text(''.join('      ' + s + '\n' for s in source.splitlines()))
    shutil.copy(TEMPLATE.parent / 'Source/run.inc', work / 'run.inc')
    (work / 'contexts.f90').write_text(
        'module mc_native_context\n'
        'integer :: history_permutations(5,1)=1\n'
        'end module\n')
    (work / 'rwgt.f').write_text(routines(
        TEMPLATE / 'fks_singular.f', 'fill_rwgt_lines', 'momenta_equal',
        'momenta_equal_all', 'momentum_component_equal'))
    return MODULES + [work / 'contexts.f90', work / 'rwgt.f']


def nlo_weights(block, real_type=(1, 11)):
    """lhe_parser.py's reading of a block, for an S event of two incoming
    partons (of the event, it only reads which particles are incoming).
    systematics.py reads with real_type=(1, 11, 12, 13)."""
    event = [types.SimpleNamespace(status=s) for s in (-1, -1, 1, 1)]
    return lhe_parser.NLO_PARTIALWEIGHT(block, event, real_type=real_type)


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestRwgtMomentaLabels(unittest.TestCase):
    _blocks = None

    def labels_blocks(self):
        """The blocks written by check_rwgt_momenta_labels.f90, which checks
        the labels itself"""
        if TestRwgtMomentaLabels._blocks is None:
            with tempfile.TemporaryDirectory(prefix='mg5_rwgt_momenta_') as tmp:
                work = Path(tmp)
                result = gfortran(work, *write_sources(work),
                                  INPUTS / 'check_rwgt_momenta_labels.f90',
                                  '-o', work / 'check')
                self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
                result = subprocess.run([str(work / 'check')], capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            self.assertIn('PASS rwgt momenta labels', result.stdout)
            TestRwgtMomentaLabels._blocks = re.findall(
                r'<mgrwgt>\n(.*?)</mgrwgt>', result.stdout, re.DOTALL)
        self.assertEqual(len(TestRwgtMomentaLabels._blocks), 2)
        return TestRwgtMomentaLabels._blocks

    def test_each_contribution_points_to_its_own_momenta(self):
        # both readings must put every weight in an event
        for real_type in ((1, 11), (1, 11, 12, 13)):
            partial = nlo_weights(self.labels_blocks()[0], real_type)
            self.assertEqual(sum(len(e.wgts) for e in partial.cevents),
                             partial.nb_wgt, real_type)

    def test_reader_moves_every_near_singular_real_emission_to_its_born(self):
        # four flavours of (1-P)R share a real emission exactly collinear to
        # particle 4: all of them are evaluated at their Born kinematics
        partial = nlo_weights(self.labels_blocks()[1])
        wgts = [w for e in partial.cevents for w in e.wgts]
        self.assertEqual(len(wgts), partial.nb_wgt)
        self.assertEqual(sorted(w.pdgs[0] for w in wgts), [1, 2, 3, 4])
        self.assertTrue(all(w.type == 11 for w in wgts))
        self.assertEqual([w.momenta_config for w in wgts], [w.born_related for w in wgts])

    def test_reweighting_scales_take_the_momenta_of_each_contribution(self):
        stubs = (INPUTS / 'check_rwgt_dynamical_scales_stubs.f').read_text()
        with tempfile.TemporaryDirectory(prefix='mg5_rwgt_scales_') as tmp:
            work = Path(tmp)
            result = gfortran(work, '-c', *write_sources(work))
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            # The stand-ins of the scale functions go into the file of their
            # caller, compiled without -std=legacy: gfortran then reports an
            # argument that does not match their interface (an error from
            # gfortran 10 on, a warning before). Both copies of
            # set_mu_central: the one of the run and the one of the
            # reweighting program, which the check program runs.
            (work / 'run_scales.f').write_text(stubs + routines(
                TEMPLATE / 'fks_singular.f', 'set_mu_central'))
            (work / 'reweight.f').write_text(stubs + routines(
                TEMPLATE / 'reweight_xsec_events.f',
                'fill_wgt_info_from_rwgt_lines', 'set_mu_central'))
            for source in ('run_scales.f', 'reweight.f'):
                result = gfortran(work, '-c', work / source, legacy=False)
                output = result.stdout + result.stderr
                self.assertEqual(result.returncode, 0, output)
                self.assertNotIn('mismatch', output.lower(), output)
            objects = [work / (Path(s).stem + '.o') for s in MODULES] + [
                work / name for name in ('contexts.o', 'rwgt.o', 'reweight.o')]
            result = gfortran(work, INPUTS / 'check_rwgt_dynamical_scales.f90',
                              *objects, '-o', work / 'check')
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
            result = subprocess.run([str(work / 'check')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        self.assertIn('PASS rwgt dynamical scales', result.stdout)


if __name__ == '__main__':
    unittest.main()

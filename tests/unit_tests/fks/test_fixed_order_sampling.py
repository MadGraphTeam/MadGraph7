"""Fortran hooks used by the fixed-order scheduler and the MINT estimator."""

import pathlib
import shutil
import subprocess
import tempfile
import unittest


NLO = pathlib.Path(__file__).resolve().parents[3] / 'Template' / 'NLO'


@unittest.skipUnless(shutil.which('gfortran'), 'gfortran is required')
class TestFixedOrderSampling(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.work = pathlib.Path(directory.name)

    def compile_driver(self, program, *sources):
        (self.work / 'check.f90').write_text(program)
        subprocess.run(['gfortran', '-fcheck=all', '-ffpe-trap=zero,invalid',
                        '-ffixed-line-length-none', '-I.', '-I', NLO / 'SubProcesses',
                        *sources, 'check.f90', '-o', 'check'], cwd=self.work, check=True)

    def test_seed_and_stream_determine_the_draws_before_channel_selection(self):
        self.compile_driver('''
implicit none
integer stream,channel,i
common /c_fo_stream/ stream
double precision x(5)
read(*,*) stream,channel
do i=1,size(x)
 call ntuple(x(i),0d0,1d0,i,channel)
enddo
write(*,*) x
end
''', NLO / 'Source/ranmar.f')

        def draws(seed, stream, channel):
            (self.work / 'randinit').write_text('r=%d\n' % seed)
            output = subprocess.check_output([self.work / 'check'], cwd=self.work,
                                             input=f'{stream} {channel}\n', text=True)
            return output.splitlines()[-1]

        self.assertEqual(draws(1734, 1, 0), draws(1734, 1, 99))
        self.assertNotEqual(draws(1734, 1, 0), draws(1735, 1, 0))
        self.assertEqual(len({draws(1734, i, 0) for i in range(1, 9)}), 8)

    def test_empty_histogram_iterations_keep_their_weight(self):
        (self.work / 'orders.inc').write_text('      integer, parameter :: amp_split_size=1\n')
        (self.work / 'pineappl_maxproc.inc').write_text(
            '      integer, parameter :: max_nproc=1,mxpdflumi=1\n')
        self.compile_driver('''
use HwU_variables
implicit none
logical pineappl
common /for_pineappl/ pineappl
pineappl=.false.
call HwU_inithist(2,['central','shifted'])
call HwU_book(1,'bin',1,0d0,1d0)
call HwU_accum_iter(.true.,2,[1d0,0d0])
call HwU_fill(1,.5d0,[1d20,-1d20])
call HwU_fill(1,.5d0,[8d0,-4d0])
call HwU_fill(1,.5d0,[-1d20,1d20])
call HwU_add_points
call HwU_accum_iter(.true.,2,[.75d0,.25d0])
call HwU_accum_iter(.true.,2,[.5d0,.5d0])
write(*,*) histy_acc(:,1,1),histy_err(1,1)
end
''', NLO / 'FixedOrderAnalysis/HwU.f', NLO / 'SubProcesses/pineappl_interface_dummy.f')
        output = subprocess.check_output([self.work / 'check'], cwd=self.work, text=True)
        # A single entry has the existing conservative 10x HwU bin error.
        self.assertEqual(list(map(float, output.splitlines()[-1].split())), [1.5, -.75, 15.])

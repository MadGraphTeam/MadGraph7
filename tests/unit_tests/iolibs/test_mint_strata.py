"""Compile the production MINT sampler and check complete hypercube sweeps."""
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

from madgraph import MG5DIR


class TestMintStrata(unittest.TestCase):
    def test_complete_stratified_sweeps(self):
        compiler = shutil.which('gfortran')
        if not compiler:
            self.skipTest('gfortran required')
        source = (Path(MG5DIR)/'Template/NLO/SubProcesses/mint_module.f90').read_text()

        def routine(kind, name):
            start = source.index('  ' + kind + ' ' + name)
            end = '  end ' + kind + ' ' + name
            return source[start:source.index(end, start) + len(end)] + '\n'

        sampler = '''module sampler
implicit none
integer, parameter :: ndimmax=20
integer :: ndim,ng,k,npg,ncalls,ncalls0,npoints,draws
logical :: firsttime,even_rn
contains
'''
        for name in ('nextlexi','initialize_even_random_numbers','check_evenly_random_numbers'):
            sampler += routine('subroutine', name)
        for name in ('get_ran','ran3'):
            sampler += routine('function', name)
        sampler += '''end module

double precision function ran2()
use sampler, only: draws
implicit none
draws=draws+1
ran2=0.25d0
end function

program check
use sampler
implicit none
integer :: point,axis,iter,cell,radix,trial
integer, parameter :: dimensions(5)=[10,7,4,13,3]
integer, parameter :: budgets(5)=[49152,32768,30000,4096,54]
double precision :: x
do trial=1,size(budgets)
   ndim=dimensions(trial)
   ncalls0=budgets(trial)
   even_rn=.true.
   ncalls=0
   draws=0
   do iter=1,3
      call check_evenly_random_numbers
      if (npoints.ne.npg*ng**ndim) error stop "incomplete sweep"
      do point=0,npoints-1
         cell=0
         do axis=1,ndim
            x=ran3(even_rn)
            radix=int(ng*x)
            if (radix<0.or.radix>=ng) error stop "out of range"
            cell=cell*ng+radix
         enddo
         if (cell.ne.mod(point,ng**ndim)) error stop "skipped or repeated stratum"
      enddo
      if (draws.ne.iter*ndim*npoints) error stop "draw count"
   enddo
   even_rn=.false.
   call check_evenly_random_numbers
   if (npoints.ne.ncalls0) error stop "wrong ordinary budget"
   draws=0
   do axis=1,2*ndim
      if (ran3(even_rn).ne.0.25d0) error stop "ordinary sampling"
   enddo
   if (draws.ne.2*ndim) error stop "ordinary draw count"
enddo
end program
'''
        with tempfile.TemporaryDirectory() as tmp:
            Path(tmp, 'sampler.f90').write_text(sampler)
            subprocess.run([compiler, '-fcheck=all', 'sampler.f90', '-o', 'probe'],
                           cwd=tmp, check=True)
            subprocess.run(['./probe'], cwd=tmp, check=True, stdout=subprocess.DEVNULL)

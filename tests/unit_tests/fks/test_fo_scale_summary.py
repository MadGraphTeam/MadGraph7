"""Regression for the scale/PDF text output on fixed-size MINT iterations."""
import pathlib
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.mint_fixture import mint_runtime_modules
from tests.unit_tests.fks.test_mint_channels import SUPPORT

SRC = pathlib.Path(__file__).resolve().parents[3] / 'Template/NLO'
SUB = SRC / 'SubProcesses'


@unittest.skipUnless(shutil.which('gfortran'), 'gfortran is required')
class TestFixedOrderText(unittest.TestCase):
    def test_text_uses_accepted_iterations(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = pathlib.Path(tmp)
            stub = SUPPORT.replace('subroutine initplot\n', 'subroutine unused_plot\n')
            for name in ('analysis_begin', 'analysis_end', 'analysis_fill',
                         'initpdfsetbynamem', 'numberPDFm', 'initpdfm', 'APPL_delete_itype'):
                stub += '\nsubroutine %s\nend subroutine\n' % name
            (p / 'stub.f90').write_text(stub + BOOST)
            (p / 'check.f90').write_text(PROGRAM)
            (p / 'mint.f90').write_text((SUB / 'mint_module.f90').read_text().replace('private', 'public'))
            shutil.copy(SUB / 'madfks_plot.f', p)
            (p / 'run.inc').write_text(FLAGS)
            (p / 'nexternal.inc').write_text('      integer, parameter :: nexternal=3,nincoming=2\n')
            (p / 'genps.inc').touch()
            (p / 'pineappl_common.inc').write_text(PINE)
            subprocess.run(['gfortran', '-O0', '-fcheck=all', '-ffree-line-length-none',
                            '-ffixed-line-length-none', '-o', 'check', 'stub.f90',
                            SRC / 'Source/extra_weights.f', SUB / 'virtual_surrogate.f90',
                            *mint_runtime_modules(p), 'mint.f90', 'madfks_plot.f', 'check.f90'],
                           cwd=p, check=True)
            for mode, omitted, slots in (
                ('both', (), 12), ('both', (4,), 12), ('both', (6,), 12),
                ('both', (4, 5), 12), ('both', (4, 6), 12),
                ('scale', (4,), 9), ('pdf', (4,), 3), ('off', (4,), 0),
                ('single', (4,), 2), ('useitmax', (4,), 12),
            ):
                with self.subTest(mode=mode, omitted=omitted):
                    mask = sum(1 << (i - 1) for i in omitted)
                    subprocess.run([str(p / 'check'), mode, str(mask)], cwd=p,
                                   stdout=subprocess.PIPE, check=True)
                    lines = (p / 'scale_pdf_dependence.dat').read_text().splitlines()
                    values = [float(field) for line in lines[2::3] for field in line.split()]
                    self.assertEqual(len(values), slots)
                    expected = (21 - sum(omitted)) / (6 - len(omitted))
                    for i, weight in enumerate(values, 1):
                        self.assertAlmostEqual(weight, (-1)**i * i * expected, places=11)


FLAGS = '''
      logical do_rwgt_scale,do_rwgt_pdf
      common/test_flags/do_rwgt_scale,do_rwgt_pdf
'''

PINE = '''
      double precision appl_Q2min,appl_Q2max,appl_xmin,appl_xmax,appl_norm_histo,appl_www_histo
      integer appl_nQ2,appl_Q2order,appl_nx,appl_xorder,appl_itype,appl_amp_pos
'''

BOOST = '''
subroutine boostwdir2(c,s,t,n,p,q)
double precision c,s,t,n(3),p(4),q(4)
q=p
end subroutine
'''

PROGRAM = '''
program test
use mint_module
use extra_weights, only: dyn_scale,lscalevar,scalevarR,scalevarF,lhaPDFid,lpdfvar,nmemPDF,lhapdfsetname
implicit none
integer j,i,mask,ids(3),iappl
character(12) mode,arg
double precision w(13),p(4,3),mass(3),a
logical pineappl,useitmax,omit,do_rwgt_scale,do_rwgt_pdf
common/test_flags/do_rwgt_scale,do_rwgt_pdf
common/for_applgrid/iappl
common/for_pineappl/pineappl
common/cuseitmax/useitmax
common/to_mass/mass
call get_command_argument(1,mode)
call get_command_argument(2,arg)
read(arg,*)mask
iappl=0;pineappl=.false.;useitmax=mode=='useitmax';ids=21;p=0;mass=0
do_rwgt_scale=mode/='pdf'.and.mode/='off'
do_rwgt_pdf=mode/='scale'.and.mode/='off'
dyn_scale(0:1)=[1,-1];lscalevar=mode/='single'
scalevarR(0:3)=[3d0,1d0,2d0,.5d0];scalevarF=scalevarR
lhaPDFid(0:1)=[1,42];lpdfvar=mode/='single';nmemPDF=2;lhapdfsetname='test'
fixed_order=.true.;nlo_ps=.false.;nchans=1;imode=1
ndim=4;n_ord_virt=0;ifold=1;ncalls0=100;itmax=6;accuracy=0
iconfigs(1)=1;ans=1;virtual_fraction=1;nhits=0;nhits_in_grids=0;regridded=.false.
! Simulate a restart. No partially accumulated sums can survive.
call initplot
w=1d20
call outfun(p,0d0,w,ids,11)
call initplot
call setup_basic_mint
call setup_imode_1
call setup_common
do j=1,6
  call start_iteration
  ntotcalls=ncalls;iteration_points=dble(ncalls)
  omit=btest(mask,j-1)
  a=merge(1d6,dble(j),omit)
  vtot(1:2,0:1)=a
  etot(1:2,0:1)=merge(4d5,.01d0,omit)
  ! A single call supplies all scale and PDF sums for this iteration.
  w(1)=a*ncalls
  w(2:13)=[((-1d0)**i*w(1)*i,i=1,12)]
  call outfun(p,0d0,w,ids,11)
  call update_accumulated_results
enddo
if(nit_included/=6-popcnt(mask))error stop
ncalls0=ncalls;itmax=nit_included
call topout
end program
'''

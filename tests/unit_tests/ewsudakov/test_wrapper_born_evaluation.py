"""The Sudakov wrapper evaluates every Born it needs at the current couplings.

SBORN_ONEHEL of born.f reuses its saved amplitudes as long as CALCULATEDBORN is
set, and it returns zero until FIRSTTIME_SETUP has selected the Born orders. The
wrapper must therefore not depend on what its caller has done with them: a set
flag would cancel all the derivatives of the parameter renormalisation.
"""

from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest

from madgraph.fks import fks_helas_objects
from madgraph.interface.master_interface import MasterCmd
from madgraph.iolibs import born_support, export_fks, file_writers
from madgraph.various import misc


# The parameters of the model, in the order of the derivatives.
PARAMETERS = '''real(8) mdl_gf,aewm1,mdl_mz,mdl_mw,mdl_mt,mdl_ymt,mdl_mh,mdl_ntadpole
common/model_parameters/mdl_gf,aewm1,mdl_mz,mdl_mw,mdl_mt,mdl_ymt,mdl_mh,mdl_ntadpole'''

# Two helicities contribute, with weights 2 and 5. The Born is the momentum
# scale times a linear function of the parameters: 117 at the central values,
# with derivatives 1, 2, 3, 8, 5 and 6 (mt and ymt vary together).
CHECK = '''program check
implicit none
include 'nexternal.inc'
include 'orders.inc'
include '../../Source/MODEL/input.inc'
real(8) p(0:3,nexternal-1),scale
complex(8) lsc(amp_split_size),par(amp_split_size)
common/to_amp_ewsud_lsc/lsc
common/to_amp_ewsud_par/par
logical calculatedborn
common/ccalculatedborn/calculatedborn
logical sud_mc_hel,sud_filter_hel
common/to_mc_hel/sud_mc_hel
common/to_filter_hel/sud_filter_hel
integer nfksprocess
common/c_nfksprocess/nfksprocess
integer setups
common/c_setups/setups
integer point
character(8) caller
call get_command_argument(1,caller)
nfksprocess=1
sud_mc_hel=.false.
sud_filter_hel=.true.
mdl_gf=2d0
aewm1=3d0
mdl_mz=4d0
mdl_mw=5d0
mdl_mt=6d0
mdl_ymt=6d0
mdl_mh=7d0
mdl_ntadpole=1d0
do point=1,2
   scale=dble(point)
   p=scale
   if(caller.eq.'kernel')call sborn_amp_stub(p)
   call sudakov_wrapper(p)
   if(abs(lsc(1)-7d0*scale*117d0).gt.1d-9)then
      write(*,*)'wrong Born',point,lsc(1)
      stop 2
   endif
   if(abs(par(1)-7d0*scale*(1d0+2d0+3d0+8d0+5d0+6d0)).gt.1d-6)then
      write(*,*)'wrong parameter renormalisation',point,par(1)
      stop 3
   endif
   if(calculatedborn)then
      write(*,*)'amplitudes at varied parameters left for reuse'
      stop 4
   endif
enddo
! once for the wrapper, once for the caller
if(setups.gt.2)stop 5
print *,'PASS'
end program

! What the callers of the wrapper leave behind: the saved amplitudes of the
! kernel (fixed order), or nothing when the Born comes from the provider.
subroutine sborn_amp_stub(p)
implicit none
include 'nexternal.inc'
include 'genps.inc'
include 'born_nhel.inc'
real(8) p(0:3,nexternal-1),ans
integer i,nhel(nexternal-1)
complex(8) saved(ngraphs,max_bhel)
logical calculatedborn
common/ccalculatedborn/calculatedborn
logical firsttime
data firsttime/.true./
save firsttime
if(firsttime)call firsttime_setup(firsttime)
calculatedborn=.false.
do i=1,max_bhel
   call sborn_onehel_amp(p,nhel,i,ans,saved)
enddo
calculatedborn=.true.
end subroutine

subroutine firsttime_setup(firsttime)
implicit none
include 'orders.inc'
logical firsttime,keep_order(amp_split_size)
common/c_keep_order_b/keep_order
integer setups
common/c_setups/setups
data setups/0/
keep_order(1)=.true.
firsttime=.false.
setups=setups+1
end subroutine

subroutine sborn_onehel_amp(p,nhel,hell,ans,ret_saveamp)
implicit none
include 'nexternal.inc'
include 'genps.inc'
include 'born_nhel.inc'
include 'orders.inc'
include '../../Source/MODEL/input.inc'
real(8) p(0:3,nexternal-1),ans
integer nhel(nexternal-1),hell
complex(8) ret_saveamp(ngraphs,max_bhel)
complex(8),save :: saveamp(max_bhel)=0d0
complex(8) amplitude(amp_split_size),amplitude2(amp_split_size)
common/to_amp_split_ewsud/amplitude
common/to_amp_split_ewsud_lo2/amplitude2
logical keep_order(amp_split_size)
common/c_keep_order_b/keep_order
data keep_order/amp_split_size*.false./
logical calculatedborn
common/ccalculatedborn/calculatedborn
real(8) weight
weight=0d0
if(hell.eq.3)weight=2d0
if(hell.eq.6)weight=5d0
if(.not.calculatedborn)saveamp(hell)=weight*p(0,1)*(mdl_gf+aewm1+2d0*mdl_mz+ &
   3d0*mdl_mw+4d0*(mdl_mt+mdl_ymt)+5d0*mdl_mh+6d0*mdl_ntadpole)
ret_saveamp(:,hell)=saveamp(hell)
amplitude=0d0
amplitude2=0d0
if(keep_order(1))amplitude(1)=saveamp(hell)
ans=dble(amplitude(1))
end subroutine

subroutine coup()
end subroutine

subroutine %(renormalisation)s(invariants)
implicit none
include 'nexternal.inc'
include 'orders.inc'
real(8) invariants(nexternal-1,nexternal-1)
complex(8) amplitude(amp_split_size),derivatives(amp_split_size,6)
common/to_amp_split_ewsud/amplitude
common/to_amp_split_ewsud_der/derivatives
amplitude=sum(derivatives,2)
end subroutine

subroutine sdk_get_invariants(p,iflist,invariants)
implicit none
include 'nexternal.inc'
real(8) p(0:3,nexternal-1),invariants(nexternal-1,nexternal-1)
integer iflist(nexternal-1)
invariants=1d0
end subroutine

subroutine pickhelicitymc()
stop 'no helicity sampling in this test'
end subroutine

complex(8) function get_lsc_diag()
get_lsc_diag=(1d0,0d0)
end function
'''


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestSudakovWrapperBorn(unittest.TestCase):

    def export(self, process):
        """Write the EW Sudakov sources of u u~ > e+ e- as an NLO output does."""
        interface = MasterCmd()
        for command in ('import model sm',
                        'generate u u~ > e+ e- [LOonly=QCD] --ewsudakov'):
            interface.exec_cmd(command, errorhandling=False, printcmd=False,
                               precmd=True, postcmd=True)
        matrix_element, = fks_helas_objects.FKSHelasMultiProcess(
            interface._fks_multi_proc)['matrix_elements']
        exporter = export_fks.ProcessExporterFortranFKS.__new__(
            export_fks.ProcessExporterFortranFKS)
        exporter.model = matrix_element.born_me['processes'][0]['model']
        # an NLO output, whose main Born comes from the native provider
        exporter.born_support_registry = {}
        with misc.chdir(str(process)):
            has_lo = exporter.write_ewsud_has_lo(
                file_writers.FortranWriter('ewsudakov_haslo.inc'), matrix_element)
            exporter.write_numder_me(
                file_writers.FortranWriter('numder_born.f'), None, None)
            exporter.write_sudakov_wrapper(
                file_writers.FortranWriter('ewsudakov_wrapper.f'),
                matrix_element, has_lo, None)
        for name in ('numder_born.f', 'ewsudakov_wrapper.f'):
            source = process/name
            source.write_text(born_support.explicit_onehel_calls(source.read_text()))
        for name, lines in {
                'nexternal.inc': ['integer,parameter::nexternal=5'],
                'orders.inc': ['integer,parameter::amp_split_size=2'],
                'genps.inc': ['integer,parameter::ngraphs=2'],
                'born_nhel.inc': ['integer,parameter::max_bhel=16'],
                'coupl.inc': [],
                '../../Source/MODEL/input.inc': PARAMETERS.splitlines()}.items():
            born_support.write_fortran(process/name, lines)

    def stubs(self, process):
        """The check program, and a zero for each kernel which is not tested."""
        wrapper = (process/'ewsudakov_wrapper.f').read_text().lower()
        numder = (process/'numder_born.f').read_text().lower()
        renormalisation, = set(re.findall(r'call (get_par_ren_\w+)', numder))
        source = CHECK % {'renormalisation': renormalisation}
        for name in sorted(set(re.findall(r'\bget_\w+', wrapper))-{'get_lsc_diag'}):
            source += ('\ncomplex(8) function %s()\n%s=(0d0,0d0)\nend function\n'
                       % (name, name))
        for name in sorted(set(re.findall(r'call (ewsdk_me_\d+)', wrapper))):
            source += '\nsubroutine %s()\nend subroutine\n' % name
        (process/'check.f90').write_text(source)

    def test_born_does_not_depend_on_the_state_left_by_the_caller(self):
        with tempfile.TemporaryDirectory(prefix='mg7_sudakov_wrapper_') as temporary:
            process = Path(temporary)/'SubProcesses/P0_test'
            process.mkdir(parents=True)
            (Path(temporary)/'Source/MODEL').mkdir(parents=True)
            self.export(process)
            self.stubs(process)
            build = subprocess.run(
                ['gfortran', '-O0', '-g', '-fcheck=all', '-ffixed-line-length-none',
                 'ewsudakov_wrapper.f', 'numder_born.f', 'check.f90', '-o', 'check'],
                cwd=process, capture_output=True, text=True)
            self.assertEqual(build.returncode, 0, build.stdout+build.stderr)
            for caller in ('kernel', 'provider'):
                with self.subTest(caller=caller):
                    run = subprocess.run([str(process/'check'), caller], cwd=process,
                                         capture_output=True, text=True)
                    self.assertEqual(run.returncode, 0, run.stdout+run.stderr)
                    self.assertIn('PASS', run.stdout)


if __name__ == '__main__':
    unittest.main()

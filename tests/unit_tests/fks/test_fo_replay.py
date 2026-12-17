"""Fixed-order trial evaluations must leave the live random stream alone."""
from pathlib import Path
import os
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.mint_fixture import fo_runtime_modules
from tests.unit_tests.fks.test_momentum_maps import TEMPLATE, fortran_routine


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestFixedOrderReplay(unittest.TestCase):
    def test_driver_uniform_replay(self):
        with tempfile.TemporaryDirectory(prefix='mg7_fo_rng_') as tmp:
            work = Path(tmp)
            (work / 'ran2.f').write_text(fortran_routine(TEMPLATE / 'fks_singular.f', 'ran2'))
            (work / 'check.f90').write_text(PROBE)
            subprocess.run(['gfortran', '-O2', '-fcheck=all', '-ffixed-line-length-none',
                            str(TEMPLATE / 'fo_replay.f90'), str(TEMPLATE / 'mc_decision_ledger.f90'),
                            'check.f90', 'ran2.f', '-o', 'check'], cwd=work, check=True)
            subprocess.run([str(work / 'check')], cwd=work, check=True)

    def test_grouped_draw(self):
        with tempfile.TemporaryDirectory(prefix='mg7_fo_grouped_') as tmp:
            work = Path(tmp)
            (work / 'nexternal.inc').write_text('      integer, parameter :: nexternal=5\n')
            (work / 'mint.f90').write_text(MINT)
            (work / 'grouped.f90').write_text(GROUPED)
            subprocess.run(['gfortran', '-O2', '-I.', '-fcheck=all', '-ffixed-line-length-none',
                            *fo_runtime_modules(), 'mint.f90', str(TEMPLATE / 'fo_stability.f90'),
                            'grouped.f90', '-o', 'check'], cwd=work, check=True)
            result = subprocess.run([str(work / 'check')], cwd=work, check=True,
                                    env=dict(os.environ, MG7_FO_ROTATION='auto'),
                                    text=True, capture_output=True)
            self.assertIn('Inconclusive FO replay', result.stdout)


PROBE = """
module mint_module
integer :: iconfig=7, calls=0
end module

subroutine ntuple(x,a,b,i,channel)
use mint_module
implicit none
integer i,channel
double precision x,a,b
if(channel/=iconfig) error stop 'wrong channel'
calls=calls+1
x=calls/256d0
end subroutine

program check
use fo_replay
use mint_module
implicit none
integer i,k,mode
double precision x(73),v,p(0:3,2),q(0:3,2),original(0:3,2)
double precision,external :: ran2

! Grow the buffer several times, then replay both rotations from the start.
call fo_begin_record()
do i=1,size(x)
 call fo_tag(fo_mass,i)
 x(i)=ran2()
enddo
mode=-1
call fo_loop_mode(3,mode)
call fo_end_pass()
do k=1,2
 call fo_begin_replay(.15d0*k)
 do i=1,size(x)
    call fo_tag(fo_mass,i)
    v=ran2()
    if (v/=x(i)) error stop 'different variate'
 enddo
 mode=1
 call fo_loop_mode(3,mode)
 if (mode/=-1) error stop 'changed first virtual helicity sum'
 call fo_end_pass()
 if (fo_mismatch.or.calls/=size(x)) error stop 'advanced generator'
enddo
v=ran2()
if(v/=(size(x)+1)/256d0)error stop 'wrong next draw'

! Same count but different use, context, channel, missing and extra calls.
call fo_begin_record()
call fo_tag(fo_sector,1)
v=ran2()
call fo_end_pass()
do k=1,5
 call fo_begin_replay(.125d0)
 call fo_tag(fo_sector,1)
 if (k==1) call fo_tag(fo_virtual,1)
 if (k==2) call fo_tag(fo_sector,2)
 if (k==3) iconfig=8
 if (k/=4) v=ran2()
 if (k==5) v=ran2()
 call fo_end_pass()
 if (.not.fo_mismatch.or.calls/=size(x)+2) error stop 'unnoticed divergence'
 iconfig=7
enddo

! Detect a changed helicity even if it cost exactly one identical draw.
call fo_begin_record()
mode=1
call fo_loop_mode(2,mode)
v=ran2()
call fo_check_helicity(2,6)
call fo_end_pass()
do i=5,6
 call fo_begin_replay(.25d0)
 call fo_loop_mode(2,mode)
 v=ran2()
 call fo_check_helicity(2,i)
 call fo_end_pass()
 if(fo_mismatch.neqv.(i==5)) error stop 'wrong helicity check'
enddo
! A trial with the correct draws but a different physical event must
! never participate in a vote. Include the case of a rejected map.
p=1d0
call fo_begin_record()
call fo_reference(1,p,original)
call fo_end_pass()
do k=1,4
 call fo_begin_replay(.25d0)
 q=p
 q(1,:)=-p(2,:)
 if(k==2)q(3,2)=2d0
 if(k==3)q(0,1)=-1d0
 call fo_reference(merge(2,1,k==4),q,original)
 call fo_end_pass()
 if(fo_mismatch.neqv.(k/=1))error stop 'wrong frame check'
 if(k==1.and.any(original/=p))error stop 'original momenta changed'
 if(k==3.and.original(0,1)>0d0)error stop 'invalid map revived'
enddo
call fo_begin_record()
call fo_end_pass()
call fo_begin_replay(.125d0)
call fo_end_pass()
if(fo_mismatch.or.calls/=size(x)+3.or.fo_mode/=fo_idle.or.fo_shift/=0d0) error stop 'leaked state'
end program
"""

MINT = """
module mint_module
implicit none
integer, parameter :: ndimmax=1,nintegrals=6,ndim=1,maxchannels=1,ichan=1,iconfig=1
integer(8) :: fo_points=1,fo_checked=0,fo_rescued=0,fo_unstable=0
logical :: new_point,pass_cuts_check,fo_bad_point,fo_frozen=.false.
integer :: plots=0,grid=0,appl=0,evaluations=0
double precision :: totals(2)=0d0
end module
"""

GROUPED = """
program check
use fo_stability
use mint_module
implicit none
double precision :: f(6),x(1),dummy
logical :: pineappl
common /for_pineappl/ pineappl
pineappl=.true.
x=.1d0
! Both classes must be held until the last contribution is verified.
! The first draw differs only in the reweighted sum after cancellation.
dummy=checked_sigint(x,1d0,0,f)
if (fo_rescued/=1.or.fo_checked/=1.or.evaluations/=3) error stop 'missed reweighted cancellation'
if (any(totals/=[3d0,6d0]).or.f(2)/=3d0) error stop 'wrong published weights'
if (plots/=2.or.appl/=2.or.grid/=1) error stop 'duplicate publication'
! A later replay uses an extra variate. Keep the finite original and
! validate that the weight buffers were reusable for both classes.
fo_points=2
dummy=checked_sigint(x,1d0,0,f)
if (fo_rescued/=1.or.fo_unstable/=0.or.fo_checked/=2) error stop 'treated mismatch as numerical failure'
if (any(totals/=[6d0,13d0]).or.f(2)/=3d0) error stop 'lost original'
if (plots/=4.or.appl/=4.or.grid/=2) error stop 'incorrect grouped commit'
! Now the scale variation cancels across classes, with the original
! within tolerance for every individual line and class.
fo_points=3
dummy=checked_sigint(x,1d0,0,f)
if (fo_rescued/=2.or.fo_checked/=3) error stop 'missed cross-class cancellation'
if (any(totals/=[9d0,19d0]).or.f(2)/=3d0) error stop 'wrong scale total'
if (plots/=6.or.appl/=6.or.grid/=3) error stop 'duplicate rescued output'
call fo_finish()
end program

double precision function sigint(x,vol,ifl,f)
use mint_module
use fo_stability
use fo_replay
use weight_lines
implicit none
integer :: ifl,c
double precision :: x(1),vol,f(6),extra
evaluations=evaluations+1
f=0d0
pass_cuts_check=.true.
do c=1,2
 call fo_start_class(c,2)
 call weight_lines_allocated(5,2,2,1)
 icontr=2
 iwgt=2
 itype(:2)=[1,4]
 orderstag(:2)=c
 nFKS(:2)=c
 momenta=0d0
 momenta_m=0d0
 wgts(:,1)=1d7
 wgts(:,2)=-1d7+[c,2*c]
 if (fo_points==3) wgts(2,2)=wgts(2,2)+merge(2d7,-2d7,c==1)
 if (c==2.and.fo_mode==fo_record) wgts(2,2)=wgts(2,2)+1d0
 if (fo_points==2.and.fo_mode==fo_replay_mode) call fo_read_random(1,extra)
 call fo_prepare_weights(.false.)
 f(2)=f(2)+sum(wgts(1,:2))
enddo
call fo_stage_grid(1,1,abs(f(2)))
sigint=0d0
end function
subroutine fill_plots
use mint_module
use weight_lines
plots=plots+1
totals=totals+sum(wgts(:2,:2),dim=2)
end subroutine
subroutine fill_MC_integer
use mint_module
grid=grid+1
end subroutine
subroutine fill_pineappl_weights
use mint_module
appl=appl+1
end subroutine
subroutine virt_surrogate_fit_point
error stop 'unexpected grouped fit'
end subroutine
subroutine set_alphas
end subroutine
subroutine set_fxfx_scale
end subroutine
logical function passcuts()
passcuts=.true.
end function
"""

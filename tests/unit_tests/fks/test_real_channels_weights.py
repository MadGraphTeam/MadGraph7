"""Compile the production hard-weight and damping routines against controlled MEs."""

import os
import pathlib
import shutil
import subprocess
import tempfile
import unittest

from tests.unit_tests.fks.mint_fixture import fo_runtime_modules
from tests.unit_tests.fks.test_real_channels_phase_space import fortran_routine


ROOT = pathlib.Path(__file__).resolve().parents[3]


@unittest.skipUnless(shutil.which('gfortran'), 'gfortran is required')
class TestRealChannelsWeights(unittest.TestCase):
    """Independent weights expose ownership, coupling and normalization mistakes."""

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix='mg5-real-weights-')
        cls.path = pathlib.Path(cls.directory.name)
        includes = {
            'nexternal.inc': 'integer nexternal,nincoming\nparameter(nexternal=5,nincoming=2)',
            # Five physical integration sectors plus one native evaluation alias.
            'nFKSconfigs.inc': ('integer fks_configs,FKS_INTEGRATED\n'
                                'parameter(fks_configs=6,FKS_INTEGRATED=5)'),
            'run.inc': 'double precision real_channels_x0\ncommon /c_real_channels_x0/ real_channels_x0',
            'coupl.inc': 'double precision g,testmass(5)\ncommon /test_coupl/ g,testmass',
            'pmass.inc': 'pmass=testmass',
            'fks_info.inc': 'integer REAL_FLAVOR_INDEX_D(6)\nparameter(REAL_FLAVOR_INDEX_D=(/2,7,2,7,7,99/))',
            'orders.inc': '''integer nsplitorders,amp_split_size,qcd_pos
parameter(nsplitorders=2,amp_split_size=2,qcd_pos=1)
double precision amp_split(amp_split_size)
common /to_amp_split/ amp_split''',
            # Channels 1 and 3 share ME1; channel 2 and sector 2 belong to ME2.
            # The huge ME2 diagram weight must never dilute ME1's partition.
            'real_channels.inc': '''integer n_real_channels
parameter(n_real_channels=5)
integer real_channel_me(5),real_channel_fks(5)
integer real_channel_config(5),real_channel_diagram(5),real_sector_me(6)
data real_channel_me /1,2,1,1,1/
data real_channel_fks /1,2,1,4,4/
data real_channel_config /1,1,2,1,2/
data real_channel_diagram /1,3,2,1,2/
data real_sector_me /1,2,1,1,1,1/''',
            'real_matrix_weights.inc': '''double precision real_amp2(3)
common /c_real_diagram_weights/ real_amp2
logical get_real_diagram_weights
common /c_get_real_diagram_weights/ get_real_diagram_weights''',
        }
        for name, content in includes.items():
            (cls.path / name).write_text(''.join('      ' + line + '\n'
                                               for line in content.splitlines()))
        driver = (ROOT / 'Template/NLO/SubProcesses/driver_mintFO.f').read_text()
        singular = (ROOT / 'Template/NLO/SubProcesses/fks_singular.f').read_text()
        kin = (ROOT / 'Template/NLO/Source/kin_functions.f').read_text()
        production = fortran_routine(driver, 'compute_hard_real_channels')
        production += fortran_routine(driver, 'fo_real_matrix')
        production += fortran_routine(driver, 'fo_check_weights')
        production += fortran_routine(singular, 'real_channel_soft_fraction')
        production += fortran_routine(singular, 'real_channel_invariant')
        production += fortran_routine(kin, 'dot')
        (cls.path / 'production.f').write_text(production)
        (cls.path / 'support.f90').write_text(SUPPORT)
        (cls.path / 'callback.f90').write_text(CALLBACK)
        (cls.path / 'check.f90').write_text(PROGRAM)
        command = ['gfortran', '-I.', '-O0', '-g', '-fcheck=all',
                   '-ffixed-line-length-none', '-ffree-line-length-none',
                   '-fallow-argument-mismatch', '-o', 'check',
                   *fo_runtime_modules(), 'support.f90',
                   str(ROOT / 'Template/NLO/SubProcesses/fo_stability.f90'),
                   'callback.f90', 'production.f', 'check.f90']
        result = subprocess.run(command, cwd=cls.path, capture_output=True, text=True)
        if result.returncode:
            cls.directory.cleanup()
            raise AssertionError(result.stdout + result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def run_case(self, *arguments):
        result = subprocess.run([str(self.path / 'check')] + list(map(str, arguments)),
                                env=dict(os.environ, MG7_FO_ROTATION='auto'),
                                cwd=self.path, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        rows = [line.split() for line in result.stdout.splitlines() if line.strip()]
        return rows

    def weights(self, channel, sample='normal', theta=1.e-12):
        rows = self.run_case('weights', channel, sample, theta)
        summary = next(row for row in rows if row[0] == 'summary')
        records = [([int(value) for value in row[1:7]],
                    [float(value) for value in row[7:]])
                   for row in rows if row[0] == 'record']
        soft = {int(row[1]): float(row[2]) for row in rows if row[0] == 'soft'}
        return [int(value) for value in summary[1:]], records, soft

    def test_numerical_rescue_preserves_large_weights_and_rejects_no_consensus(self):
        _, expected, _ = self.weights(1)
        for sample in ('spike', 'nan'):
            summary, records, _ = self.weights(1, sample)
            self.assertEqual(summary, [3, 4, 0, 1])
            self.assertEqual(records, expected)
        _, large, _ = self.weights(1, 'huge')
        self.assertAlmostEqual(large[0][1][0]/1.e40, expected[0][1][0])
        summary, records, _ = self.weights(1, 'unstable')
        self.assertEqual(summary, [3, 0, 0, 1])
        self.assertEqual(records, [])
        self.run_case('bad_weights')
        self.run_case('warm_guard')

    def test_owned_sectors_and_cached_coupling_records(self):
        summary, records, _ = self.weights(1)
        self.assertEqual(summary, [2, 4, 0, 1])  # initial rotation check, four records, flag reset
        self.assertEqual([item[0] for item in records],
                         [[1, 1, 2, 3, 1, 32], [1, 1, 4, 5, 2, 54],
                          [1, 3, 2, 3, 1, 32], [1, 3, 4, 5, 2, 54]])
        # raw/g**QCD = 2 or 3; jac=7, vegas=11, partition=1/4, hard=4/5.
        for (tags, weights), expected in zip(records, [12.32, 18.48, 27.72, 41.58]):
            self.assertAlmostEqual(weights[0], expected, places=11)
            self.assertEqual(weights[1:], [0.0, 0.0])
        summary, records, _ = self.weights(2)
        self.assertEqual(summary[0:2], [2, 2])
        self.assertEqual([record[0][1] for record in records], [2, 2])

    def test_sector_with_another_me_frame_reevaluates_the_real(self):
        # As sreal does through smatrix_real_frame: a sector whose me_frame
        # mask differs gets the ME in its own frame; the others reuse it.
        summary, records, _ = self.weights(1, 'frames')
        self.assertEqual(summary, [4, 4, 0, 1])
        self.assertEqual([item[0][1] for item in records], [1, 1, 3, 3])
        for (tags, weights), expected in zip(records, [12.32, 18.48, 277.2, 415.8]):
            self.assertAlmostEqual(weights[0], expected, places=10)

    def test_real_diagram_partition_normalizes_within_one_me(self):
        _, first, _ = self.weights(1)
        _, second, _ = self.weights(3)
        for (_, left), (_, right) in zip(first, second):
            self.assertAlmostEqual(right[0], 3 * left[0], places=11)
        totals = [sum(records[index][1][0] for records in (first, second)
                      for index in (amp, amp + 2)) for amp in (0, 1)]
        self.assertAlmostEqual(totals[0], 160.16, places=11)
        self.assertAlmostEqual(totals[1], 240.24, places=11)

    def test_zero_diagram_sum_has_uniform_nonzero_partition(self):
        _, first, _ = self.weights(1, 'zero_diagrams')
        _, second, _ = self.weights(3, 'zero_diagrams')
        self.assertEqual(len(first), 4)
        for (_, left), (_, right), expected in zip(first, second, [24.64, 36.96, 55.44, 83.16]):
            self.assertAlmostEqual(left[0], expected, places=11)
            self.assertAlmostEqual(right[0], expected, places=11)

    def test_same_me_and_frame_keep_physical_flavours_separate(self):
        # Row7 has another denominator-normalized ME and inverse diagram
        # ratio. It shares a numeric flavour with foreign ME2, which is also
        # excluded, and contains two different underlying Born sectors.
        for sample in ('normal', 'zero_diagrams'):
            with self.subTest(sample=sample):
                _, first, _ = self.weights(4, sample)
                _, second, _ = self.weights(5, sample)
                self.assertEqual([tags[1] for tags, _ in first], [4, 4, 5, 5])
                ratio = 1. / 3. if sample == 'normal' else 1.
                for (_, left), (_, right) in zip(first, second):
                    self.assertAlmostEqual(right[0], ratio * left[0], places=10)
                sums = [sum(records[index][1][0]
                            for records in (first, second)
                            for index in (amp, amp + 2)) for amp in (0, 1)]
                self.assertAlmostEqual(sums[0], 5667.2, places=9)
                self.assertAlmostEqual(sums[1], 1700.16, places=9)

    def test_zero_selected_diagram_does_not_create_weight_records(self):
        summary, records, _ = self.weights(1, 'one_zero')
        self.assertEqual(summary[0], 2)
        self.assertEqual(records, [])
        _, records, _ = self.weights(3, 'one_zero')
        self.assertAlmostEqual(sum(weights[0] for tags, weights in records), 400.4, places=10)

    def test_soft_plus_hard_reconstructs_full_local_real_weight(self):
        _, first, soft = self.weights(1)
        _, second, _ = self.weights(3)
        for amp, raw_over_coupling in enumerate((2., 3.)):
            hard = sum(records[index][1][0] for records in (first, second)
                       for index in (amp, amp + 2))
            nonhard = raw_over_coupling * 7 * 11 * (2 * .2 * soft[1] + 3 * .3 * soft[3])
            full = raw_over_coupling * 7 * 11 * (2 * .2 + 3 * .3)
            self.assertAlmostEqual(hard + nonhard, full, places=11)

    def test_tiny_collinear_invariant_has_no_legacy_dot_cutoff(self):
        for theta in (1.e-4, 1.e-12, 1.e-25):
            values = self.run_case('invariant', theta, .1, 'massless')[0]
            invariant, old_dot, soft = map(float, values[1:])
            self.assertGreater(invariant, 0.)
            self.assertEqual(old_dot, 0.)
            self.assertAlmostEqual(invariant / (5 * theta**2), 1., delta=1.e-7)
            summary, records, _ = self.weights(1, 'tiny', theta)
            self.assertEqual(summary[0:2], [2, 4])
            first_sector_weight = records[0][1][0]
            self.assertGreater(first_sector_weight, 0.)
            self.assertAlmostEqual(first_sector_weight / (15.4 * theta**4), 1., delta=1.e-7)

    def test_exact_endpoints_cuts_and_invalid_maps_skip_matrix_element(self):
        # foreign_endpoint is singular in a sector owned by the other ME.
        for sample in ('endpoint', 'foreign_endpoint', 'cut', 'invalid_map'):
            summary, records, _ = self.weights(1, sample)
            self.assertEqual(summary[0:2], [0, 0])
            self.assertEqual(records, [])

    def test_massive_and_rest_frame_invariants(self):
        for scenario, expected in (('massive', 29.), ('rest', 52.)):
            values = self.run_case('invariant', 0., .1, scenario)[0]
            invariant, old_dot, soft = map(float, values[1:])
            self.assertAlmostEqual(invariant, expected, places=13)
            self.assertAlmostEqual(old_dot, expected, places=13)
            x = 2 * expected / 100.
            self.assertAlmostEqual(soft, 1 / (1 + (x / .1)**2), places=13)

    def test_disabled_damping_is_exactly_one(self):
        for x0 in (-1., 0., 1., 2.):
            values = self.run_case('invariant', .5, x0, 'massless')[0]
            self.assertEqual(float(values[3]), 1.)


SUPPORT = r'''
module fks_phase_space
interface
 subroutine generate_momenta_real_channels(ndim,config,fks,x,p,jac)
 integer ndim,config,fks
 double precision x(99),p(0:3,5),jac
 end subroutine
end interface
end module
module fks_phase_space_data
double precision xi_i_fks_ev,y_ij_fks_ev,p_i_fks_ev(0:3),p_i_fks_cnt(0:3,-2:2)
common /fksvariables/ xi_i_fks_ev,y_ij_fks_ev,p_i_fks_ev,p_i_fks_cnt
double precision ybst_til_tolab,ybst_til_tocm,sqrtshat,shat
common /parton_cms_stuff/ ybst_til_tolab,ybst_til_tocm,sqrtshat,shat
end module
module extra_weights
integer, parameter :: cpower_pos=2
integer :: QCD_power,orders_tag,amp_pos
double precision :: wgtcpower
end module

module mint_module
integer, parameter :: nintegrals=6,ndimmax=99,maxchannels=1
integer :: ichan=1,iconfig=1,ndim=5
logical :: new_point=.true.,fo_frozen=.false.
logical :: pass_cuts_check=.false.,fo_bad_point=.false.
double precision :: virt_wgt_mint(0:2)=0d0,born_wgt_mint(0:2)=0d0
integer(8) :: fo_points=0,fo_checked=0,fo_rescued=0,fo_unstable=0
end module

module test_state
integer :: me_calls=0,nrecords=0,sector_now=0,plots=0,grid_calls=0,channel_id=1
double precision :: sampled(0:3,5)
integer :: tags(6,20)=0
double precision :: recorded(3,20)=0d0,theta=1d-12
character(len=32) :: sample='normal'
integer i_fks,j_fks
common /fks_indices/ i_fks,j_fks
double precision fkssymmetryfactor,fkssymmetryfactorBorn,fkssymmetryfactorDeg
integer ngluons,nquarks(-6:6),nphotons
common /numberofparticles/ fkssymmetryfactor,fkssymmetryfactorBorn, &
                          fkssymmetryfactorDeg,ngluons,nquarks,nphotons
double precision ybst_til_tolab,ybst_til_tocm,sqrtshat,shat
common /parton_cms_stuff/ ybst_til_tolab,ybst_til_tocm,sqrtshat,shat
contains
subroutine point(p)
double precision p(0:3,5)
p(:,1)=[5d0,0d0,0d0,5d0]
p(:,2)=[5d0,0d0,0d0,-5d0]
p(:,3)=[3d0,-3d0,0d0,0d0]
p(:,4)=[3d0,0d0,3d0,0d0]
p(:,5)=[2d0,2d0,0d0,0d0]
if(sample=='tiny') p(:,5)=[2d0,2d0*theta,0d0,2d0]
if(sample=='endpoint') p(:,5)=[2d0,0d0,0d0,2d0]
if(sample=='foreign_endpoint') p(:,4)=p(:,3)
end subroutine
end module

subroutine initialize_weight_analysis
use test_state
nrecords=0
end subroutine

subroutine update_fks_dir_FO(sector)
use test_state
implicit none
include 'orders.inc'
integer sector,fks_j_from_i(5,0:5),particle_type(5),pdg_type(5)
common /c_fks_inc/ fks_j_from_i,particle_type,pdg_type
integer nfksprocess
common/c_nFKSprocess/nfksprocess
nfksprocess=sector
sector_now=sector
i_fks=5
j_fks=1
fkssymmetryfactor=2d0
if(sector==2) then
 i_fks=4
 j_fks=3
 fkssymmetryfactor=100d0
elseif(sector==3) then
 j_fks=2
 fkssymmetryfactor=3d0
elseif(sector==4) then
 fkssymmetryfactor=4d0
elseif(sector==5) then
 j_fks=2
 fkssymmetryfactor=6d0
endif
! Deliberately invalidate the shared buffer: the hard routine must retain
! the raw split amplitudes across sector changes.
amp_split=-999d0
fks_j_from_i=0
fks_j_from_i(5,0)=2
fks_j_from_i(5,1)=1
fks_j_from_i(5,2)=2
fks_j_from_i(4,0)=1
fks_j_from_i(4,1)=3
end subroutine

subroutine generate_momenta_real_channels(ndim,config,fks,x,p,jac)
use fo_replay
use test_state
implicit none
integer ndim,config,fks
double precision x(99),p(0:3,5),jac
call point(p)
if(fo_shift/=0d0)then
 block
 double precision :: angle
 angle=2*acos(-1d0)*fo_shift
 p(1:2,:)=matmul(reshape([cos(angle),sin(angle),-sin(angle),cos(angle)],[2,2]),p(1:2,:))
 end block
endif
sampled=p
jac=7d0
if(sample=='invalid_map') jac=-1d0
end subroutine

subroutine set_cms_stuff(dummy)
use test_state
integer dummy
sqrtshat=10d0
shat=100d0
end subroutine

logical function passcuts(p,rwgt)
use test_state
double precision p(0:3,5),rwgt
rwgt=1d0
if(p(2,5)/=0d0)error stop 'rotated cuts'
passcuts=sample/='cut'
end function

subroutine set_alphaS(p)
double precision p(0:3,5)
end subroutine

subroutine get_frame_mask_real(iFKS,ids)
use test_state
implicit none
integer iFKS,ids(5)
ids=0
! a polarised process whose me_frame mask differs in sector 3 (other i_fks)
if(sample=='frames'.and.iFKS==3) ids(3)=1
end subroutine

subroutine smatrix_real_amp_frame(p,split,total)
use test_state
use ieee_arithmetic
implicit none
include 'orders.inc'
double precision p(0:3,5),total,split(2)
call smatrix_real(p,total)
! the polarised ME depends on the frame it is evaluated in
if(sample=='frames'.and.sector_now==3) amp_split=10d0*amp_split
if(sample=='spike'.and.me_calls==1) amp_split=1d40
if(sample=='huge') amp_split=amp_split*1d40
if(sample=='nan'.and.me_calls==1) amp_split=ieee_value(0d0,ieee_quiet_nan)
if(sample=='unstable') amp_split=amp_split*me_calls
split=amp_split
total=sum(split)
end subroutine

subroutine smatrix_real(p,total)
use test_state
implicit none
include 'orders.inc'
include 'real_matrix_weights.inc'
double precision p(0:3,5),total
! only the evaluation in another me_frame does not need the diagram weights
if(.not.get_real_diagram_weights.and..not.(sample=='frames'.and.sector_now==3)) stop 71
me_calls=me_calls+1
amp_split=[8d0,48d0]
if(sector_now>=4) amp_split=[80d0,96d0]
total=sum(amp_split)
real_amp2=[1d0,3d0,10000d0]
if(sector_now>=4) real_amp2=[3d0,1d0,10000d0]
if(sample=='zero_diagrams') real_amp2=0d0
if(sample=='one_zero') real_amp2(1)=0d0
if(sample=='cancel') real_amp2=real_amp2*1d18
end subroutine

double precision function fks_Sij(p,i,j,xi,y)
use test_state
integer i,j
double precision p(0:3,5),xi,y
if(i/=i_fks.or.j/=j_fks) stop 72
if(abs(y)>1d0.or.xi<=0d0) stop 73
if(sector_now==1) fks_Sij=.2d0
if(sector_now==2) fks_Sij=.9d0
if(sector_now==3) fks_Sij=.3d0
if(sector_now==4) fks_Sij=.4d0
if(sector_now==5) fks_Sij=.5d0
end function

subroutine amp_split_pos_to_orders(iamp,orders)
integer iamp,orders(2)
orders=[2*iamp,2*iamp+1]
end subroutine

integer function get_orders_tag(orders)
integer orders(2)
get_orders_tag=orders(1)+10*orders(2)
end function

subroutine add_wgt_buffered(kind,orders,w1,w2,w3,w4,raw_total)
use extra_weights
use test_state
integer kind,orders(2)
double precision w1,w2,w3,w4,raw_total
if(sector_now>=4.and.raw_total/=176d0) stop 76
if(orders(1)/=QCD_power.or.dble(orders(2))/=wgtcpower) stop 74
block
use weight_lines
icontr=icontr+1
itype(icontr)=kind
nFKS(icontr)=sector_now
orderstag(icontr)=orders_tag
tags(:,icontr)=[kind,sector_now,QCD_power,int(wgtcpower),amp_pos,orders_tag]
wgts(:,icontr)=[w1,w2,w3]
momenta(:,:,icontr)=sampled
momenta_m(:,:,1,icontr)=sampled
momenta_m(:,:,2,icontr)=sampled
end block
end subroutine

'''

CALLBACK = r'''
double precision function sigint(x,vol,ifl,f)
use fo_stability
use mint_module
use weight_lines
use test_state
integer ifl
double precision x(99),vol,f(6),p(0:3,5)
call fo_start_class(1,1)
call weight_lines_allocated(5,20,3,1)
iwgt=3
pass_cuts_check=.false.
call compute_hard_real_channels(5,channel_id,x,p,vol)
call fo_prepare_weights(.false.)
f=0d0
f(2)=sum(wgts(1,:icontr))
call fo_stage_grid(1,1,abs(f(2)))
sigint=0d0
end function
subroutine fill_plots
use test_state
use weight_lines
plots=plots+1
nrecords=icontr
recorded(:,:icontr)=wgts(:,:icontr)
if (any(abs(momenta(2,5,:icontr))>1d-14)) error stop 'rotated histogram'
end subroutine
subroutine fill_MC_integer
use test_state
grid_calls=grid_calls+1
end subroutine
subroutine set_FxFx_scale
end subroutine
subroutine fill_pineappl_weights
end subroutine
subroutine virt_surrogate_fit_point
end subroutine
subroutine refresh_born_cache
end subroutine
'''


PROGRAM = r'''
program check_real_weights
use fo_stability
use fo_replay
use ieee_arithmetic
use weight_lines
use test_state
use mint_module
implicit none
include 'run.inc'
include 'coupl.inc'
include 'real_matrix_weights.inc'
integer id,i
logical pineappl
common/for_pineappl/pineappl
double precision f(6)
double precision x(99),p(0:3,5),value,old,soft,split(2),saved(0:3,5)
double precision real_channel_invariant,real_channel_soft_fraction,dot
external real_channel_invariant,real_channel_soft_fraction,dot
character(len=32) action,arg
call get_command_argument(1,action)
g=2d0
testmass=0d0
real_channels_x0=.1d0
get_real_diagram_weights=.false.
shat=100d0
sqrtshat=10d0
x=.5d0
pineappl=.false.
if(action=='warm_guard') then
 sample='normal'
 call point(p)
 saved=p
 call update_fks_dir_FO(1)
 call fo_real_matrix(p,split,value,.false.)
 if(.not.fo_suspect) error stop 5
 fo_suspect=.false.
 call fo_real_matrix(p,split,value,.false.)
 if(fo_suspect) error stop 6
 sample='cancel'
 call fo_real_matrix(p,split,value,.false.)
 if(me_calls/=3.or..not.fo_suspect.or.any(p/=saved)) error stop 7
 fo_suspect=.false.
 sample='huge'
 call fo_real_matrix(p,split,value,.false.)
 if(me_calls/=4.or..not.fo_suspect.or.value<1d40) error stop 8
elseif(action=='bad_weights') then
 call weight_lines_allocated(5,2,2,1)
 icontr=2
 iwgt=2
 wgts=1d0
 wgts(2,2)=ieee_value(0d0,ieee_quiet_nan)
 call fo_check_weights
 if (.not.fo_bad_point.or.icontr/=0) error stop 3
 ! The invalid line was omitted upstream, leaving a finite counterevent.
 icontr=1
 nonfinite_contribution=.true.
 call fo_check_weights
 if (.not.fo_bad_point.or.icontr/=0) error stop 4
elseif(action=='weights') then
 call get_command_argument(2,arg)
 read(arg,*) id
 call get_command_argument(3,sample)
 call get_command_argument(4,arg)
 read(arg,*) theta
 channel_id=id
 value=checked_sigint(x,11d0,0,f)
 call point(p)
 if (plots/=1-fo_unstable.or.grid_calls/=plots) error stop 'duplicate or missing output'
 if (sample=='spike'.or.sample=='nan') then
    if(fo_rescued/=1)error stop 'rescue failed'
 else if (sample=='unstable') then
    if(fo_unstable/=1.or.f(2)/=0d0)error stop 'unresolved point kept'
 endif
 write(*,*) 'guard',fo_checked,fo_rescued,fo_unstable
 write(*,*) 'summary',me_calls,nrecords,merge(1,0,get_real_diagram_weights), &
                       merge(1,0,pass_cuts_check)
 do i=1,nrecords
  write(*,*) 'record',tags(:,i),recorded(:,i)
 enddo
 do i=1,3,2
  call update_fks_dir_FO(i)
  write(*,*) 'soft',i,real_channel_soft_fraction(p)
 enddo
elseif(action=='invariant') then
 call get_command_argument(2,arg)
 read(arg,*) theta
 call get_command_argument(3,arg)
 read(arg,*) real_channels_x0
 call get_command_argument(4,arg)
 sample='tiny'
 call point(p)
 i_fks=5
 j_fks=1
 if(arg=='massive') then
  p(:,1)=[5d0,0d0,0d0,3d0]
  p(:,5)=[13d0,0d0,0d0,12d0]
  testmass(1)=4d0
  testmass(5)=5d0
 elseif(arg=='rest') then
  p(:,1)=[4d0,0d0,0d0,0d0]
  p(:,5)=[13d0,0d0,0d0,12d0]
  testmass(1)=4d0
  testmass(5)=5d0
 endif
 value=real_channel_invariant(p,i_fks,j_fks)
 old=dot(p(:,i_fks),p(:,j_fks))
 soft=real_channel_soft_fraction(p)
 write(*,*) 'invariant',value,old,soft
else
 stop 75
endif
end program
'''

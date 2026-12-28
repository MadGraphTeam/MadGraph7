"""Weight lines of real matrix elements that are evaluated after the draw.

A draw of MC@NLO writes the lines of a real with a placeholder, goes on with
its next FKS sectors and fills them when it closes (mc_gathered_reals.f90).
The lines must be, bit for bit, those that the draw writes when it has the
matrix element at once (compute_real_emission_finish): the same ones, in the
same order.
"""
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import unittest
from unittest import mock

from tests.unit_tests.fks.test_real_channels_phase_space import fortran_routine

TEMPLATE = Path(__file__).resolve().parents[3] / 'Template/NLO/SubProcesses'


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestGatheredReals(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix='mg7-gathered-reals-')
        cls.work = Path(cls.directory.name)
        singular = (TEMPLATE / 'fks_singular.f').read_text()
        files = {
            'nexternal.inc': '      integer nexternal,nincoming\n'
                             '      parameter(nexternal=5,nincoming=2)\n',
            'coupl.inc': '      double precision g,all_g\n      common/strong/g,all_g\n',
            'run.inc': '      double precision real_channels_x0\n'
                       '      common/test_run/real_channels_x0\n',
            'orders.inc': '      integer amp_split_size,nsplitorders,qcd_pos\n'
                          '      parameter(amp_split_size=3,nsplitorders=2,qcd_pos=1)\n'
                          '      double precision amp_split(amp_split_size)\n'
                          '      common/to_amp_split/amp_split\n',
            'support.f90': SUPPORT,
            'routines.f': ''.join(fortran_routine(singular, name) for name in (
                'compute_real_emission_finish', 'assemble_real_emission',
                'real_emission_weight', 'record_real_emission')),
            'check.f90': CHECK}
        for name, contents in files.items():
            (cls.work / name).write_text(contents)
        result = subprocess.run(
            ['gfortran', '-O', '-fcheck=all', '-I.', '-ffixed-line-length-132', '-o', 'check',
             TEMPLATE / 'mc_context_memory.f90', TEMPLATE / 'mc_batch_trace.f90', 'support.f90', TEMPLATE / 'mc_point_state.f',
             TEMPLATE / 'weight_lines.f', TEMPLATE / 'mc_gathered_reals.f90', 'routines.f', 'check.f90'],
            cwd=cls.work, capture_output=True, text=True)
        if result.returncode:
            cls.directory.cleanup()
            raise AssertionError(result.stdout + result.stderr)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def lines(self, *mode):
        result = subprocess.run([self.work / 'check', *mode], cwd=self.work, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        return [line for line in result.stdout.splitlines() if line.startswith((' LINE', ' STATE'))]

    def test_filled_lines_are_those_of_the_direct_evaluation(self):
        """Also with a component that turns out to be zero, whose lines were
        written and must go, for rows with and without declared components."""
        for case in ('plain', 'zero', 'declared'):
            with self.subTest(case=case):
                direct = self.lines('direct', case)
                self.assertGreater(len(direct), 10)
                self.assertEqual(self.lines('gather', case), direct)

    def test_a_real_without_a_library_is_evaluated_at_once(self):
        self.assertEqual(self.lines('immediate', 'plain'), self.lines('direct', 'plain'))

    def test_a_value_that_is_not_finite_rejects_the_draw(self):
        """The report names the first line, as add_wgt does."""
        direct = self.lines('direct', 'nan')[-1]
        self.assertIn('STATE T 1 2 0', ' '.join(direct.split()))
        self.assertEqual(self.lines('gather', 'nan')[-1], direct)

    def test_the_requests_of_a_rejected_draw_are_not_evaluated(self):
        """The trace of the batches says that they are given up."""
        trace = self.work / 'drop.trace'
        with mock.patch.dict(os.environ, MG7_MC_BATCH_TRACE=str(trace)):
            self.assertIn('STATE', self.lines('drop', 'plain')[-1])
        self.assertEqual(trace.read_text().splitlines()[1:], ['DROP 7 %d' % i for i in range(1, 5)])

    def test_every_field_of_a_line_moves_with_it(self):
        """remove_weight_lines closes gaps: it must know all that add_wgt sets."""
        code = '\n'.join(line for name, source in (('add_wgt', 'fks_singular.f'),
                                                   ('set_pdg', 'chooser_functions.f'))
                         for line in fortran_routine((TEMPLATE / source).read_text(), name).split('\n')
                         if not re.match('[cC*!]', line)).lower()
        assigned = set(re.findall(r'(\w+)\((?:[^()]*,)?(?:icontr|ict)\)\s*=[^=]', code))
        self.assertTrue({'wgt', 'momenta_m', 'pdg', 'pdg_uborn', 'itype'} <= assigned, assigned)
        lines = (TEMPLATE / 'weight_lines.f').read_text().lower()
        moved = lines[lines.index('subroutine remove_weight_lines'):
                      lines.index('end subroutine remove_weight_lines')]
        self.assertEqual(assigned, set(re.findall(r'(\w+)\((?:[^()]*,)?j\)=', moved)))

    def test_switch_and_matching_options(self):
        """The draws wait for the value of each real with a sum over the
        native histories or the Born flows."""
        for arguments, environment, expected in (
                (('default',), {}, 'T'), (('kl',), {}, 'F'), (('flows',), {}, 'F'),
                (('default',), {'MG7_MC_REAL_GATHER': '0'}, 'F')):
            with self.subTest(arguments=arguments, environment=environment):
                result = subprocess.run([self.work / 'check', 'switch', *arguments], cwd=self.work,
                                        capture_output=True, text=True, env=environment)
                self.assertEqual(result.stdout.split()[-1:], [expected], result.stderr)


SUPPORT = """
module FKSParams
  logical :: MCExplicitKLSum=.false.,MCSubtractionAtFixedFlow=.true.
end module

module extra_weights
  integer :: QCD_power,orders_tag,amp_pos
  integer,parameter :: cpower_pos=2
  double precision :: wgtcpower
end module

module mint_module
  logical :: fixed_order=.false.
end module

module mc_born_types
contains
  logical function born_is_finite(x)
    double precision,intent(in) :: x
    born_is_finite=abs(x)<=huge(x)
  end function
end module

! The library: the matrix element is a function of the momenta
module mc_native_context
  implicit none
  type model_state
     real(8),allocatable :: real_values(:)
     complex(8),allocatable :: complex_values(:)
  end type
  type native_provider_request
     integer(8) :: owner=0,trace_id=0
     integer :: sequence=0,fold=0,row=0
     real(8) :: momenta(0:3,5),total,components(3)
     type(model_state) :: model
     logical :: ready=.false.,immediate=.false.,consumed=.false.
  end type
  logical :: with_library=.true.,with_nan=.false.,with_zero=.false.
  integer :: sector=0,batches=0,evaluated=0
contains
  subroutine matrix_element(p,total,components)
    real(8) :: p(0:3,5),total,components(3)
    components=[0d0,1.7d0*p(0,1)/3d0,-0.3d0*p(0,1)**2/7d0]
    if (with_zero.and.nint(p(0,1))==11) components(2)=0d0
    total=sum(components)
    if (with_nan.and.p(0,1)>10.5d0) components(3)=0d0*(huge(total)*p(0,1))
  end subroutine
  subroutine mc_prepare_provider_request(req,p,owner,sequence,fold)
    type(native_provider_request),intent(inout) :: req
    real(8),intent(in) :: p(0:3,5)
    integer(8),intent(in) :: owner
    integer,intent(in) :: sequence,fold
    req%owner=owner
    req%trace_id=sequence
    req%sequence=sequence
    req%fold=fold
    req%row=sector
    req%momenta=p
    req%consumed=.false.
    req%immediate=.not.with_library
    req%ready=req%immediate
    if (req%immediate) call matrix_element(p,req%total,req%components)
  end subroutine
  subroutine mc_dispatch_provider_wave(requests)
    type(native_provider_request),intent(inout) :: requests(:)
    integer :: i
    batches=batches+1
    do i=1,size(requests)
       if (requests(i)%ready) cycle
       evaluated=evaluated+1
       call matrix_element(requests(i)%momenta,requests(i)%total,requests(i)%components)
       requests(i)%ready=.true.
    enddo
  end subroutine
  subroutine mc_consume_provider_result(req,total,components,owner,sequence,fold)
    type(native_provider_request),intent(inout) :: req
    integer(8),intent(in) :: owner
    integer,intent(in) :: sequence,fold
    real(8),intent(out) :: total,components(3)
    if (req%owner/=owner.or.req%sequence/=sequence.or.req%fold/=fold) error stop 'Wrong owner'
    if (.not.req%ready.or.req%consumed) error stop 'Missing or repeated result'
    total=req%total
    components=req%components
    req%consumed=.true.
  end subroutine
end module

subroutine timing_begin_real_wave(sampled,lanes)
  integer :: sampled,lanes
  if (sampled<0.or.sampled>lanes) error stop 'Wrong share of the timer'
end subroutine
subroutine timing_end_real_wave()
end subroutine
"""

CHECK = """
subroutine amp_split_pos_to_orders(iamp,orders)
  integer :: iamp,orders(2)
  orders=[2*iamp,iamp-1]
end subroutine
integer function get_orders_tag(orders)
  integer :: orders(2)
  get_orders_tag=orders(1)+100*orders(2)
end function
double precision function real_channel_soft_fraction(p)
  double precision :: p(0:3,5)
  error stop 'fixed order only'
end function

! What add_wgt does with a weight. Every field that it sets depends on the
! active sector and on the line.
subroutine add_wgt(type,orders,wgt1,wgt2,wgt3)
  use weight_lines
  use extra_weights
  use mc_native_context, only: sector
  use mc_born_types, only: born_is_finite
  implicit none
  integer :: type,orders(2),tag
  double precision :: wgt1,wgt2,wgt3,wgt_me_born,wgt_me_real,g,all_g
  common/c_wgt_ME_tree/wgt_me_born,wgt_me_real
  common/strong/g,all_g
  if (type==1.and.mc_S_only) return
  if (wgt1==0d0.and.wgt2==0d0.and.wgt3==0d0) return
  if (.not.born_is_finite(wgt1)) then
     if (.not.nonfinite_contribution) then
        nonfinite_type=type
        nonfinite_sector=sector
        nonfinite_history=0
     endif
     nonfinite_contribution=.true.
     return
  endif
  icontr=icontr+1
  call weight_lines_allocated(5,icontr,1,1)
  tag=1000*sector+10*type+amp_pos
  itype(icontr)=type
  wgt(:,icontr)=[wgt1*1.0371d0,wgt2*1.0371d0,wgt3*1.0371d0]
  H_event(icontr)=type==1
  nFKS(icontr)=sector
  fks_flavor_class(icontr)=tag
  born_flavor_class(icontr)=tag+1
  QCDpower(icontr)=QCD_power
  pdg(:,icontr)=tag+2
  pdg_uborn(:,icontr)=tag+3
  ipr(icontr)=tag+4
  ifold_cnt(icontr)=tag+5
  orderstag(icontr)=orders_tag
  amppos(icontr)=amp_pos
  need_match(:,icontr)=tag+6
  vector_index(icontr)=tag+7
  event_nFKS(icontr)=tag+8
  native_ids(:,icontr)=[tag+9,tag+10,0]
  momenta(:,:,icontr)=tag+11
  momenta_m(:,:,:,icontr)=tag+12
  wgt_ME_tree(:,icontr)=[wgt_me_born,wgt_me_real]
  bjx(:,icontr)=tag+13
  scales2(:,icontr)=tag+14
  g_strong(icontr)=g
  y_bst(icontr)=tag+15
  cpower(icontr)=wgtcpower
  shower_scale(icontr)=tag+16
end subroutine

program check
  use iso_fortran_env, only: int64
  use FKSParams
  use weight_lines
  use extra_weights, only: amp_pos,QCD_power,orders_tag
  use mc_point_state
  use mc_native_context, only: with_library,with_nan,with_zero,sector,batches,evaluated,matrix_element
  use mc_gathered_reals
  implicit none
  character(12) :: mode,case
  type(gathered_reals) :: list
  type(native_real_emission) :: emission
  double precision :: wgt_me_born,wgt_me_real,g,all_g,f(9),p(0:3,5),total,components(3)
  double precision,parameter :: damping(4)=[0.3d0,1d0,0d0,0.77d0]
  common/c_wgt_ME_tree/wgt_me_born,wgt_me_real
  common/strong/g,all_g
  common/factor_n1body/f
  integer :: i
  call get_command_argument(1,mode)
  call get_command_argument(2,case)
  if (mode=='switch') then
     MCExplicitKLSum=case=='kl'
     MCSubtractionAtFixedFlow=case/='flows'
     print *,gather_native_reals()
     stop
  endif
  with_library=mode/='immediate'
  with_nan=case=='nan'
  with_zero=case=='zero'
  if (case=='declared') then
     call declare_real_components(4,[2,3])
     call declare_real_components(1,[3,2])
     if (real_component_possible(1,4).or..not.real_component_possible(3,1)) error stop 'Wrong components'
     if (real_components_declared(2).or..not.real_component_possible(1,2)) error stop 'Row 2 declared none'
  endif
  call begin_gathered_reals()
  do i=1,4
     sector=i
     list%latest=0
     wgt_me_real=0d0
     wgt_me_born=0.1d0*i
     g=1.1d0+0.01d0*i
     f=0.37d0*i
     amp_pos=1
     QCD_power=2
     orders_tag=5
     ! a counterterm before the real of the sector
     call add_wgt(4,[2,0],0.5d0*i,0d0,0d0)
     p=1d0
     p(0,1)=9d0+i
     if (i==4.and.mode/='drop') cycle
     call request_native_real(emission%request,p,0.3d0+0.1d0*i,-0.2d0*i)
     emission%sector_fraction=0.9d0/i
     emission%sudakov=damping(i)
     if (mode=='direct') then
        call matrix_element(p,total,components)
        call complete_native_real(emission%request,total,components)
        call compute_real_emission_finish(emission)
     else
        call gather_native_real(list,emission,7_int64,i,1)
     endif
     if (emission%request%status/=real_idle) error stop 'The real is still pending'
     if (nonfinite_contribution) exit
  enddo
  if (mode=='drop') then
     call drop_gathered_reals(list)
     call dispatch_gathered_reals(0)
     if (evaluated/=0.or.list%n/=0) error stop 'Evaluated the reals of a rejected draw'
  else if (mode/='direct') then
     call dispatch_gathered_reals(list%n)
     if (batches/=merge(1,0,with_library)) error stop 'Not one dispatch'
     call fill_gathered_reals(list,7_int64)
     if (list%n/=0) error stop 'The list was not emptied'
  endif
  if (.not.nonfinite_contribution.and.mode/='drop') then
     do i=1,icontr
        write(*,'(a,1x,l1,40(1x,i0))') ' LINE',H_event(i),itype(i),nFKS(i),fks_flavor_class(i),born_flavor_class(i), &
             QCDpower(i),pdg(5,i),pdg_uborn(5,i),ipr(i),ifold_cnt(i),orderstag(i),amppos(i),need_match(5,i), &
             vector_index(i),event_nFKS(i),native_ids(:,i),nint(momenta(3,5,i)),nint(momenta_m(3,5,2,i)), &
             transfer(wgt(:,i),0_int64,3),transfer(wgt_ME_tree(:,i),0_int64,2),nint(bjx(2,i)),nint(scales2(3,i)), &
             transfer(g_strong(i),0_int64),nint(y_bst(i)),nint(cpower(i)),nint(shower_scale(i))
     enddo
  endif
  write(*,'(a,1x,l1,4(1x,i0))') ' STATE',nonfinite_contribution,nonfinite_type,nonfinite_sector,nonfinite_history, &
       merge(transfer(wgt_me_real,0_int64),0_int64,.not.nonfinite_contribution)
end program
"""

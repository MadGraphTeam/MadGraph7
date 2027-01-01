"""The random order of the s-channel masses belongs to its draw.

A Born with two independent s-channel branchings (at least four final-state
particles) can generate their masses in two orders, which give two different
Born points for the same coordinates. Every pass over a draw has to use the
same one, drawn from the Born tree of this subprocess even if the Born of
another one is active (native histories): the passes that prepare library calls (mc_native_cohort.f90,
evaluate_fo_cohorts of mint_module.f90) and the integrand, in every sector.

The scheduler, the MINT module and the Born sampler are those of the template.
"""
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import unittest

from tests.unit_tests.fks.mint_fixture import mint_runtime_modules
from tests.unit_tests.fks.test_mint_channels import SUPPORT as MINT_SUPPORT
from tests.unit_tests.fks.test_real_channels_phase_space import fortran_routine

ROOT = Path(__file__).resolve().parents[3]
TEMPLATE = ROOT / 'Template/NLO/SubProcesses'

# Born trees of a 2 -> 4 process, s-channel branchings only
PAIRS = [(3, 4), (5, 6), (-1, -2)]
NESTED = [(3, 4), (-1, 5), (-2, 6)]
NO_TREE = [(0, 0)] * 3  # a channel the Born does not have


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestSchannelOrder(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        cls.directory = tempfile.TemporaryDirectory(prefix='mg7-schannel-order-')
        cls.path = Path(cls.directory.name)
        try:
            cls.build(cls.path)
        except BaseException:
            cls.directory.cleanup()
            raise

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    @classmethod
    def build(cls, work):
        phase_space = (TEMPLATE / 'genps_fks.f').read_text()
        singular = (TEMPLATE / 'fks_singular.f').read_text()
        files = {
            'genps.inc': '      integer max_branch,max_particles,lmaxconfigs\n'
                         '      parameter(max_branch=10,max_particles=10,lmaxconfigs=2)\n',
            'maxparticles.inc': '      integer max_particles,max_branch\n'
                                '      parameter(max_particles=10,max_branch=10)\n',
            'maxconfigs.inc': '      integer lmaxconfigs\n      parameter(lmaxconfigs=2)\n',
            'nexternal.inc': '      integer nexternal,nincoming\n'
                             '      parameter(nexternal=7,nincoming=2)\n',
            'nFKSconfigs.inc': '      integer fks_configs\n      parameter(fks_configs=3)\n',
            'run.inc': '      integer lpp(2)\n      double precision ebeam(2)\n'
                       '      common/to_test_beams/ebeam,lpp\n',
            'mint_support.f90': MINT_SUPPORT.replace(
                'call random_number(ran2)', 'call random_number(ran2)\ncall count_random()')
                .replace("\nsubroutine timing_begin_point\nend subroutine\n", '')
                .replace("\nsubroutine timing_end_point\nend subroutine\n", ''),
            'phase_space.f': "      module fks_phase_space\n"
                             "      use fks_born_sampling\n      implicit none\n"
                             "      include 'genps.inc'\n      include 'nexternal.inc'\n"
                             "      contains\n"
                             + fortran_routine(phase_space, 'draw_schannel_order')
                             + "      end module fks_phase_space\n",
            'maps.f': fortran_routine((TEMPLATE / 'setcuts.f').read_text(), 'sChan_order')
                      + fortran_routine(singular, 'phspncheck_born')
                      + fortran_routine(singular, 'xlen4')
                      + fortran_routine((TEMPLATE.parent / 'Source/kin_functions.f').read_text(), 'dot')
                      + '      double precision function get_ee_expo()\n'
                        '      get_ee_expo=0.5d0\n      end\n',
            'points.f90': POINTS,
            'driver.f90': DRIVER,
            'check.f90': CHECK,
        }
        for name, contents in files.items():
            (work / name).write_text(contents)
        shutil.copyfile(TEMPLATE / 'timing_variables.inc', work / 'timing_variables.inc')
        shutil.copyfile(TEMPLATE / 'genps_fks_sampling.f', work / 'sampling.f')
        command = ['gfortran', '-O0', '-g', '-fcheck=all', '-I.',
                   '-ffixed-line-length-none', '-ffree-line-length-none',
                   '-ffunction-sections', '-fdata-sections',
                   '-Wl,-dead_strip' if sys.platform == 'darwin' else '-Wl,--gc-sections',
                   '-o', 'check', 'points.f90', 'mint_support.f90',
                   TEMPLATE / 'virtual_surrogate.f90', *mint_runtime_modules(work),
                   TEMPLATE / 'mint_module.f90', TEMPLATE / 'mc_context_memory.f90',
                   TEMPLATE / 'fks_phase_space_data.f', TEMPLATE.parent / 'Source/timing.f',
                   TEMPLATE / 'genps_fks_helpers.f', 'sampling.f', 'phase_space.f', 'maps.f',
                   TEMPLATE / 'mc_native_cohort.f90', 'driver.f90', 'check.f90',
                   *[ROOT / 'HELAS' / name for name in ('mom2cx.F', 'boostx.F', 'rotxxx.F')]]
        result = subprocess.run(command, cwd=work, capture_output=True, text=True)
        if result.returncode:
            raise AssertionError(result.stdout + result.stderr)

    def execute(self, mode, tree, prefetch='1', width=8, foreign=None):
        """Integrate with these Born trees. foreign is the tree of the Born
        of another subprocess, which is then active before each draw."""
        legs = [str(leg) for pair in tree + (foreign or []) for leg in pair]
        with tempfile.TemporaryDirectory(dir=self.path) as work:
            return subprocess.run(
                [self.path / 'check', mode, str(width), *legs],
                cwd=work, capture_output=True, text=True,
                env={**os.environ, 'MG7_MC_BORN_PREFETCH': prefetch, 'MG7_MC_VIRTUAL_PREFETCH': prefetch})

    def run_draws(self, *args, **opts):
        """The Born points of the draws, the number of draws that took the
        second order, and the random numbers used."""
        result = self.execute(*args, **opts)
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)
        points = [line for line in result.stdout.splitlines() if line.startswith(' POINT')]
        swapped, used = [line.split()[1:] for line in result.stdout.splitlines()
                         if line.startswith(' ORDER')][0]
        self.assertTrue(points)
        return points, int(swapped), int(used)

    def test_mcatnlo_draws_keep_their_order_in_every_sector(self):
        """The n-body Born, sampled by the prepare stage, the virtual recorded
        by its last pass and the Borns of the other sectors are one point; the
        stage changes no point and no random number."""
        points, swapped, used = self.run_draws('mc', PAIRS)
        self.assertGreater(swapped, 0)
        self.assertLess(swapped, len(points))
        self.assertEqual(self.run_draws('mc', PAIRS, prefetch='0'), (points, swapped, used))

    def test_fixed_order_draws_keep_the_order_of_their_prefetch_pass(self):
        points, swapped, used = self.run_draws('fo', PAIRS)
        self.assertGreater(swapped, 0)
        self.assertLess(swapped, len(points))
        self.assertEqual(self.run_draws('fo', PAIRS, prefetch='0'), (points, swapped, used))

    def test_a_single_order_uses_no_random_number(self):
        """Two orders take one random number more for each draw than one."""
        for mode in ('mc', 'fo'):
            with self.subTest(mode=mode):
                points, swapped, used = self.run_draws(mode, NESTED)
                self.assertEqual(swapped, 0)
                pairs, _, more = self.run_draws(mode, PAIRS)
                self.assertEqual(len(points), len(pairs))
                self.assertEqual(more, used + len(pairs))

    def test_the_order_is_that_of_the_local_born(self):
        """The Born of another subprocess can be active when a draw starts. It
        can have fewer channels (no tree here) or another tree."""
        for mode in ('mc', 'fo'):
            for tree in (PAIRS, NESTED):
                expected = self.run_draws(mode, tree)
                for foreign in (NO_TREE, NESTED if tree is PAIRS else PAIRS):
                    for prefetch in '10':
                        with self.subTest(mode=mode, tree=tree, foreign=foreign, prefetch=prefetch):
                            self.assertEqual(
                                self.run_draws(mode, tree, prefetch=prefetch, foreign=foreign), expected)

    def test_a_channel_without_a_tree_stops(self):
        result = self.execute('mc', NO_TREE)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn('ERROR in sChan_order: incomplete tree', result.stdout)


# The parts of a native point the scheduler reads. provider stays unused: no
# draw of this test asks for a real amplitude.
POINTS = """
module random_count
  integer :: used=0
end module
subroutine count_random()
  use random_count
  used=used+1
end subroutine

module mc_native_context
  implicit none
  logical :: native_mapping=.false.
  integer,parameter :: local_context=1
  integer :: active_context=0
  logical :: foreign_first=.false.
  integer :: trees(2,-3:-1,2)=0
  type native_provider_request
     integer :: key=0
  end type
contains
  ! As mc_sync_native_tables: slot 0 holds the trees of the active Born
  subroutine activate_native_context(sector)
    include 'genps.inc'
    include 'nexternal.inc'
    include 'nFKSconfigs.inc'
    integer,intent(in) :: sector
    double precision pmass(-nexternal:0,lmaxconfigs,0:fks_configs),pwidth(-nexternal:0,lmaxconfigs,0:fks_configs)
    integer iforest(2,-max_branch:-1,lmaxconfigs,0:fks_configs),sprop(-max_branch:-1,lmaxconfigs,0:fks_configs), &
         tprid(-max_branch:-1,lmaxconfigs,0:fks_configs),mapconfig(0:lmaxconfigs,0:fks_configs)
    common/c_configurations/pmass,pwidth,iforest,sprop,tprid,mapconfig
    integer i
    active_context=sector
    do i=1,lmaxconfigs
       iforest(:,-3:-1,i,0)=trees(:,:,sector)
    enddo
  end subroutine
  ! What a native history or a loop over all configurations leaves active
  subroutine leave_foreign_context()
    if (foreign_first) call activate_native_context(2)
  end subroutine
  subroutine mc_dispatch_provider_wave(requests)
    type(native_provider_request) :: requests(:)
    error stop 'No draw waits for a real amplitude here'
  end subroutine
end module

module mc_gathered_reals
  type gathered_reals
     integer :: n=0
  end type
contains
  subroutine begin_gathered_reals()
  end subroutine
  subroutine dispatch_gathered_reals(sampled)
    integer,intent(in) :: sampled
    if (sampled/=0) error stop 'No draw asks for a real amplitude here'
  end subroutine
end module

module mc_native_points
  use iso_fortran_env, only: int64
  use mc_native_context
  use mc_gathered_reals, only: gathered_reals
  implicit none
  integer,parameter :: mc_wait_real=1,mc_fold_complete=0
  type sample_fixture
     integer :: group=0
  end type
  type born_fixture
     logical :: valid=.false.
     real(8) :: p(0:3,6)=0d0
  end type
  type outer_fixture
     type(born_fixture) :: born,virtual
  end type
  type native_mc_point
     integer(int64) :: draw_id=0
     integer :: status=mc_fold_complete
     logical :: has_chart=.true.,prepared=.false.
     type(sample_fixture) :: sample
     type(outer_fixture) :: outer
     type(native_provider_request) :: provider
     type(gathered_reals) :: gathered
  end type
contains
  subroutine begin_native_stage()
  end subroutine
  subroutine settle_native_points()
  end subroutine
  subroutine release_native_points()
  end subroutine
  subroutine recycle_native_point(point)
    type(native_mc_point) :: point
  end subroutine
  subroutine activate_native_point(point)
    type(native_mc_point) :: point
  end subroutine
  subroutine park_native_point(point)
    type(native_mc_point) :: point
  end subroutine
end module

module mc_born_support
contains
  logical function born_prefetch_available()
    born_prefetch_available=.true.
  end function
  subroutine born_prefetch_begin()
  end subroutine
  subroutine born_prefetch_recording(on)
    logical,intent(in) :: on
  end subroutine
  subroutine born_prefetch_dispatch()
  end subroutine
end module
"""

# The routines of driver_mintMC.f and driver_mintFO.f around the Born sampler
DRIVER = """
module born_points
  implicit none
  include 'genps.inc'
  include 'nexternal.inc'
  include 'nFKSconfigs.inc'
contains
  ! What initialize_fks_phase_space and sample_fks_born_point do for the
  ! active draw, at a fixed energy, once a sector is selected
  subroutine sample_born(x,p)
    use mc_native_context, only: activate_native_context
    use fks_born_sampling, only: initialize_born_chart,generate_momenta_born
    use fks_phase_space_data, only: p_born_l
    use mint_module, only: iconfig
    double precision,intent(in) :: x(*)
    double precision,intent(out) :: p(0:3,6)
    double precision pmass(-nexternal:0,lmaxconfigs,0:fks_configs),pwidth(-nexternal:0,lmaxconfigs,0:fks_configs)
    integer iforest(2,-max_branch:-1,lmaxconfigs,0:fks_configs),sprop(-max_branch:-1,lmaxconfigs,0:fks_configs), &
         tprid(-max_branch:-1,lmaxconfigs,0:fks_configs),mapconfig(0:lmaxconfigs,0:fks_configs)
    common/c_configurations/pmass,pwidth,iforest,sprop,tprid,mapconfig
    integer itree(2,-max_branch:-1),iconf
    common/to_itree/itree,iconf
    double precision s_mass(-nexternal:nexternal)
    common/to_phase_space_s_channel/s_mass
    double precision y(99),m(-max_branch:max_particles),s(-max_branch:max_particles)
    double precision qmass(-nexternal:0),qwidth(-nexternal:0),m_born(nexternal-1),wgt,jac
    call activate_native_context(1)
    itree=iforest(:,:,iconfig,0)
    iconf=iconfig
    call initialize_born_chart(itree)
    y=0d0
    y(1:8)=x(1:8)
    m=0d0
    s=0d0
    s_mass=0d0
    qmass=0d0
    qwidth=0d0
    wgt=1d0
    jac=1d0
    call generate_momenta_born(y,1d6,1d3,0d0,m,s,qmass,qwidth,m_born,wgt,jac)
    if (jac<=0d0) error stop 'The Born sampler failed'
    p=p_born_l
  end subroutine
  subroutine same_born(p,q,text)
    double precision,intent(in) :: p(0:3,6),q(0:3,6)
    character(*),intent(in) :: text
    if (any(p/=q)) then
       print *,'Incompatible Born points: ',text
       stop 1
    endif
  end subroutine
end module

subroutine choose_native_group(sample,sector)
  use mc_native_points, only: sample_fixture
  use mc_native_context, only: leave_foreign_context
  type(sample_fixture) :: sample
  integer :: sector
  double precision,external :: ran2
  sample%group=1+int(2*ran2())
  sector=sample%group
  call leave_foreign_context()
end subroutine

subroutine draw_native_order()
  use fks_phase_space, only: draw_schannel_order
  use mint_module, only: iconfig
  call draw_schannel_order(iconfig)
end subroutine

subroutine native_virtual_draws(lane)
  integer :: lane
end subroutine

subroutine enter_native_born_sector(sector)
  integer :: sector
end subroutine

subroutine update_fks_dir(sector)
  integer :: sector
end subroutine

integer function native_mbar_sector(group)
  integer :: group
  native_mbar_sector=0
end function

subroutine record_native_mbar(born)
  use mc_native_points, only: born_fixture
  type(born_fixture) :: born
end subroutine

logical function native_virtual_by_pages()
  native_virtual_by_pages=.false.
end function

logical function native_virtual_prefetch_on()
  native_virtual_prefetch_on=.true.
end function

subroutine sample_native_born(x,born)
  use mc_native_points, only: born_fixture
  use born_points, only: sample_born
  double precision :: x(*)
  type(born_fixture) :: born
  call sample_born(x,born%p)
  born%valid=.true.
end subroutine

subroutine record_native_virtual(x,outer)
  use mc_native_points, only: outer_fixture
  use born_points, only: sample_born,same_born
  double precision :: x(*),p(0:3,6)
  type(outer_fixture) :: outer
  ! A virtual that does not reuse the Born of the stage
  call sample_born(x,p)
  call same_born(p,outer%born%p,'virtual')
end subroutine

! The n-body sector takes the Born of the stage, two other sectors sample it
! again, as with FKSExplicitSum
subroutine sigintF_advance(point,x,vol,ifl,f)
  use mc_native_points
  use mint_module, only: ndimmax,nintegrals,pass_cuts_check
  use born_points, only: sample_born,same_born
  type(native_mc_point) :: point
  double precision :: x(ndimmax),vol,f(nintegrals),p(0:3,6)
  integer :: ifl,sector
  point%status=mc_fold_complete
  if (ifl==2) return
  if (.not.point%outer%born%valid) call sample_born(x,point%outer%born%p)
  do sector=1,2
     call sample_born(x,p)
     call same_born(p,point%outer%born%p,'sector')
  enddo
  pass_cuts_check=.true.
  f=0d0
  f(1:2)=vol
  call show(point%outer%born%p)
end subroutine

subroutine show(p)
  use mint_module, only: mint_schannel_order
  use orders_seen, only: swapped
  double precision :: p(0:3,6)
  print '(a,24(1x,z16.16))',' POINT',p
  if (mint_schannel_order(-1)==-2) swapped=swapped+1
end subroutine

! A fixed-order cohort: the prefetch pass samples the Born if it collects
! requests, and always draws the order
subroutine fo_stage(stage,lane,x,vol)
  use mint_module
  use orders_seen, only: collected,collecting
  use fks_phase_space, only: draw_schannel_order
  use born_points, only: sample_born
  use mc_native_context, only: leave_foreign_context
  integer,intent(in) :: stage,lane
  double precision,intent(in) :: x(ndimmax),vol
  if (stage/=fo_hook_draw) return
  call leave_foreign_context()
  call draw_schannel_order(iconfig)
  if (collecting) call sample_born(x,collected(:,:,lane))
end subroutine

double precision function fo_integrand(x,vol,ifl,f)
  use mint_module
  use orders_seen, only: collected,collecting
  use born_points, only: sample_born,same_born
  integer :: ifl
  double precision :: x(ndimmax),vol,f(nintegrals),p(0:3,6)
  if (new_point) pass_cuts_check=.false.   ! as sigint
  if (pass_cuts_check) error stop 'The cuts of the previous draw'
  call sample_born(x,p)
  if (collecting) call same_born(p,collected(:,:,fo_cohort_lane),'fixed order')
  pass_cuts_check=.true.
  f=0d0
  f(1:2)=vol
  fo_integrand=vol
  call show(p)
end function
"""
POINTS += """
module orders_seen
  integer :: swapped=0
  logical :: collecting=.true.
  double precision :: collected(0:3,6,64)=0d0
end module
"""

CHECK = """
program check
  use mint_module
  use orders_seen, only: swapped,collecting
  use random_count, only: used
  use mc_native_cohort, only: evaluate_native_cohort
  use mc_native_context, only: trees,foreign_first,activate_native_context
  implicit none
  character(16) :: mode,text
  integer :: width,i,j,n,tree
  integer,allocatable :: seed(:)
  double precision,external :: fo_integrand
  external :: fo_stage
  call get_command_argument(1,mode)
  call get_command_argument(2,text)
  read(text,*) width
  foreign_first=command_argument_count()>8
  do tree=1,merge(2,1,foreign_first)
     do i=1,3
        do j=1,2
           call get_command_argument(6*(tree-1)+2*i+j,text)
           read(text,*) trees(j,-i,tree)
        enddo
     enddo
  enddo
  call activate_native_context(1)
  call random_seed(size=n)
  allocate(seed(n))
  seed=12345
  call random_seed(put=seed)
  call get_environment_variable('MG7_MC_BORN_PREFETCH',text)
  collecting=text/='0'
  fixed_order=mode=='fo'
  nlo_ps=.false.
  nchans=2
  iconfigs(1:2)=[1,2]
  imode=0
  ndim=11
  ncalls0=60
  itmax=1
  accuracy=0d0
  n_ord_virt=0
  only_virt=.false.
  ifold=1
  ifold_energy=ndim-2
  ifold_yij=ndim-1
  ifold_phi=ndim
  min_virt_fraction_mint=.005d0
  wgt_mult=1d0
  if (fixed_order) then
     call mint(fo_integrand,capacity=width,fo_hook=fo_stage)
  else
     call mint(fo_integrand,evaluate_cohort=evaluate_native_cohort,capacity=width)
  endif
  print *,'ORDER',swapped,used
end program
"""

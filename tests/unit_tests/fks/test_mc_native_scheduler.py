"""Unequal request waves, accepted-event ownership, and terminal surplus."""
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

TEMPLATE = Path(__file__).resolve().parents[3] / 'Template/NLO/SubProcesses'


@unittest.skipUnless(shutil.which('gfortran'), 'requires gfortran')
class TestNativeScheduler(unittest.TestCase):
    def test_waiting_lanes_close_in_order_and_queues_keep_their_stream(self):
        self.check('all')

    def test_gathered_reals_are_evaluated_once_before_any_draw_closes(self):
        """A draw that gathers its reals never waits: it is activated once
        for its sectors and once to close, and one dispatch comes between."""
        self.check('gather')

    def test_prepare_stage_records_each_draw_and_selects_each_sector_once(self):
        """The FKS group of every draw is chosen in the order of the draws,
        before any starts, then its order of the s-channel masses and the
        uniforms of its virtual are drawn. The draw keeps its order. Then
        each sector and channel is selected once, its Borns recorded, then
        those of its MC counterterms; one dispatch follows. Then each sector
        is selected once more and the virtuals of its draws are recorded,
        each as its own lane."""
        self.check('stage')

    def test_virtuals_can_be_left_out_of_the_prepare_stage(self):
        """MG7_MC_VIRTUAL_PREFETCH=0: the uniforms are drawn as before, the
        Borns recorded, no virtual."""
        self.check('stage-novirtual', MG7_MC_VIRTUAL_PREFETCH='0')

    def test_virtuals_are_chosen_together_in_each_channel(self):
        """The draws that get a virtual are chosen once all the uniforms are
        drawn, together in each integration channel, whatever is prefetched
        afterwards."""
        self.check('pages')
        self.check('pages-novirtual', MG7_MC_VIRTUAL_PREFETCH='0')
        self.check('pages-off', MG7_MC_BORN_PREFETCH='0')

    def test_borns_can_be_left_out_of_the_prepare_stage(self):
        """MG7_MC_BORN_PREFETCH=0, and an output whose Borns have no library:
        the groups are chosen as before, nothing is recorded. The uniforms of
        the virtuals are drawn in the first case, not in the second."""
        self.check('stage-off', MG7_MC_BORN_PREFETCH='0')
        self.check('stage-off', MG7_MC_BORN_PREFETCH='off')
        self.check('stage-unavailable')

    def check(self, mode, **environment):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name, contents in [('support.f90', SUPPORT), ('check.f90', CHECK)]:
                (root / name).write_text(contents)
            sources = [TEMPLATE / 'mc_context_memory.f90', TEMPLATE / 'mc_decision_ledger.f90', root / 'support.f90',
                       TEMPLATE / 'mc_native_cohort.f90', TEMPLATE / 'mc_event_queues.f90',
                       TEMPLATE.parent / 'Source/timing.f', root / 'check.f90']
            subprocess.run(['gfortran', '-O3', '-fno-fast-math', '-fcheck=all', '-I', str(TEMPLATE),
                            *sources, '-o', 'check'], cwd=root, check=True, capture_output=True)
            result = subprocess.run([root / 'check', mode], cwd=root, capture_output=True, text=True,
                                    env={**os.environ, 'MG7_MC_BORN_PREFETCH': '1', **environment})
            self.assertEqual(result.returncode, 0, result.stdout + result.stderr)


SUPPORT = """
module mc_native_context
  implicit none
  type native_provider_request
     integer :: key=0,result=0
  end type
  integer :: calls(5)=0
contains
  subroutine mc_dispatch_provider_wave(requests)
    type(native_provider_request) :: requests(:)
    integer i
    calls(size(requests))=calls(size(requests))+1
    do i=1,size(requests)
       requests(i)%result=3*requests(i)%key
    enddo
  end subroutine
end module

! The list of the reals of a cohort (mc_gathered_reals.f90)
module mc_gathered_reals
  implicit none
  type gathered_reals
     integer :: n=0
  end type
  logical :: gathering=.false.,open=.false.
  integer :: recorded=0,evaluated=0,dispatches=0
contains
  subroutine begin_gathered_reals()
    recorded=0
    evaluated=0
    open=.true.
  end subroutine
  subroutine dispatch_gathered_reals(sampled)
    integer,intent(in) :: sampled
    if (sampled<0.or.sampled>recorded) error stop 'Wrong share of the timer'
    if (.not.open) error stop 'Second dispatch of a cohort'
    open=.false.
    evaluated=recorded
    dispatches=dispatches+1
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
     real(8) :: x=0d0
  end type
  type outer_fixture
     type(born_fixture) :: born
  end type
  type native_mc_point
     integer(int64) :: draw_id=0
     integer :: received=0,status=mc_fold_complete
     logical :: has_chart=.true.,prepared=.false.
     type(sample_fixture) :: sample
     type(outer_fixture) :: outer
     type(native_provider_request) :: provider
     type(gathered_reals) :: gathered
  end type
  integer :: activated=0
  integer :: active=0,closed=0,recycled=0,settled=0,released=0,stages=0
contains
  subroutine begin_native_stage()
    if (active/=0) error stop 'Prepare stage while a point is active'
    stages=stages+1
  end subroutine
  subroutine settle_native_points()
    if (active/=0) error stop 'Settled while a point is active'
    settled=settled+1
  end subroutine
  subroutine release_native_points()
    if (active/=0) error stop 'Released while a point is active'
    released=released+1
  end subroutine
  subroutine recycle_native_point(point)
    type(native_mc_point) :: point
    ! Weight-line stores move through the active arrays: no point may be live.
    if (active/=0) error stop 'Recycled a point while another is active'
    recycled=recycled+1
  end subroutine
  subroutine activate_native_point(point)
    type(native_mc_point) :: point
    if (active/=0) error stop 'Interfering active point'
    activated=activated+1
    active=point%draw_id
  end subroutine
  subroutine park_native_point(point)
    type(native_mc_point) :: point
    if (active/=point%draw_id) error stop 'Parking wrong point'
    if (closed>=active.and.point%has_chart) error stop 'Parked a closed subtraction chart'
    active=0
  end subroutine
end module

! The Born library and the stage routines of driver_mintMC.f write a trace
module mc_born_support
  implicit none
  character(400) :: trace=''
  logical :: available=.true.,recording=.false.,pages=.false.
contains
  subroutine note(text)
    character(*),intent(in) :: text
    trace=trim(trace)//' '//text
  end subroutine
  logical function born_prefetch_available()
    born_prefetch_available=available
  end function
  subroutine born_prefetch_begin()
    call note('begin')
  end subroutine
  subroutine born_prefetch_recording(on)
    logical,intent(in) :: on
    recording=on
  end subroutine
  subroutine born_prefetch_dispatch()
    if (.not.recording) error stop 'Nothing was recorded'
    recording=.false.
    call note('dispatch')
  end subroutine
end module

module mint_module
  use iso_fortran_env, only: int64
  implicit none
  integer :: imode=2,surplus=0,virtual_lane=0
  type mint_draw
     integer(int64) :: id
     integer :: ifl=0,config=1,channel=1
     logical :: complete=.false.
     integer :: order=0
     real(8) :: coordinates(3)=0d0,volume=1d0,integrals(2)=0d0
  end type
  integer :: drawn=0,channel=0,order=0
contains
  subroutine choose_virtual_lanes(lanes,kchan)
    use mc_born_support, only: note
    integer,intent(in) :: lanes(:),kchan
    character(20) :: text
    write(text,'(a,i0,a,*(i0))') 'c',kchan,':',lanes
    call note(trim(text))
  end subroutine
  subroutine activate_mint_draw(draw)
    type(mint_draw) :: draw
    drawn=int(draw%id)
    channel=draw%config
    order=draw%order
  end subroutine
  subroutine park_mint_draw(draw)
    type(mint_draw) :: draw
    if (drawn/=draw%id) error stop 'Parking wrong draw'
    draw%order=order
  end subroutine
  subroutine finish_mint_fold(draw)
    type(mint_draw) :: draw
    draw%complete=draw%ifl==2
    draw%ifl=2
  end subroutine
  subroutine trace_mc_draw(action)
    character(*) action
    if (action/='SURPLUS') error stop
    surplus=surplus+1
  end subroutine
end module

module mc_event_records
  use iso_fortran_env, only: int64
  type native_event_record
     integer(int64) :: draw_id
     integer,allocatable :: colours(:)
  end type
end module

subroutine choose_native_group(sample,sector)
  use mc_native_points, only: sample_fixture
  use mc_born_support, only: note
  use mint_module, only: drawn
  type(sample_fixture) :: sample
  integer :: sector
  character(8) :: text
  sample%group=merge(1,2,mod(drawn,2)==1)
  sector=10*sample%group
  write(text,'(a,i0)') 'g',drawn
  call note(trim(text))
end subroutine

subroutine draw_native_order()
  use mc_born_support, only: note
  use mint_module, only: drawn,order
  character(8) :: text
  if (order/=0) error stop 'A draw has the order of another'
  order=7*drawn
  write(text,'(a,i0)') 'o',drawn
  call note(trim(text))
end subroutine

subroutine enter_native_born_sector(sector)
  use mc_born_support, only: note
  use mint_module, only: channel
  integer :: sector
  character(12) :: text
  write(text,'(a,i0,a,i0)') 's',sector,'/',channel
  call note(trim(text))
end subroutine

subroutine sample_native_born(x,born)
  use mc_native_points, only: born_fixture
  use mc_born_support, only: note,recording
  use mint_module, only: order
  real(8) :: x(3)
  type(born_fixture) :: born
  character(8) :: text
  if (order/=7*nint(x(1))) error stop 'Born sampled with the order of another draw'
  if (.not.recording) error stop 'Born sampled outside record mode'
  born%x=x(1)
  write(text,'(a,i0)') 'b',nint(x(1))
  call note(trim(text))
end subroutine

integer function native_mbar_sector(group)
  integer :: group
  native_mbar_sector=merge(17,0,group==1)
end function

subroutine update_fks_dir(sector)
  use mc_born_support, only: note
  integer :: sector
  character(8) :: text
  write(text,'(a,i0)') 'u',sector
  call note(trim(text))
end subroutine

! The virtuals of the stage (driver_mintMC.f)
subroutine native_virtual_draws(lane)
  use mc_born_support, only: note,available
  integer :: lane
  character(8) :: text
  if (.not.available) return
  write(text,'(a,i0)') 'v',lane
  call note(trim(text))
end subroutine

logical function native_virtual_prefetch_on()
  character(16) :: value
  value=' '
  call get_environment_variable('MG7_MC_VIRTUAL_PREFETCH',value)
  native_virtual_prefetch_on=value/='0'.and.value/='off'
end function

logical function native_virtual_by_pages()
  use mc_born_support, only: pages
  native_virtual_by_pages=pages
end function

subroutine record_native_virtual(x,outer)
  use mc_native_points, only: outer_fixture
  use mc_born_support, only: note,recording
  use mint_module, only: drawn,virtual_lane,order
  real(8) :: x(3)
  type(outer_fixture) :: outer
  character(8) :: text
  if (recording) error stop 'Virtual recorded before the Born dispatch'
  if (virtual_lane/=drawn) error stop 'Virtual recorded for another lane'
  if (order/=7*drawn) error stop 'Virtual recorded with the order of another draw'
  if (nint(outer%born%x)/=nint(x(1))) error stop 'Virtual of another Born'
  write(text,'(a,i0)') 'r',nint(x(1))
  call note(trim(text))
end subroutine

subroutine record_native_mbar(born)
  use mc_native_points, only: born_fixture
  use mc_born_support, only: note
  type(born_fixture) :: born
  character(8) :: text
  write(text,'(a,i0)') 'm',nint(born%x)
  call note(trim(text))
end subroutine

subroutine sigintF_advance(point,x,vol,ifl,f)
  use mc_native_points
  use mc_gathered_reals, only: gathering,open,recorded,evaluated
  use mint_module, only: virtual_lane,order
  type(native_mc_point) :: point
  real(8) :: x(3),vol,f(2)
  integer :: ifl
  if (active/=point%draw_id) error stop 'Callback owner'
  if (virtual_lane/=active) error stop 'The virtual reads another lane'
  if (.not.point%prepared) error stop 'Started a draw without its FKS group'
  if (order/=7*active) error stop 'A draw lost its order'
  if (point%sample%group/=merge(1,2,mod(point%draw_id,2_8)==1)) error stop 'Wrong FKS group'
  if (ifl==2) then
     closed=closed+1
     if (closed/=active) error stop 'Out-of-order fit'
     if (open.or.evaluated/=recorded) error stop 'Closed a draw before its reals were evaluated'
     f(2)=point%received
     if (gathering) f(2)=point%gathered%n
     return
  endif
  if (gathering) then
     ! draw i leaves i-1 reals in the list and goes on
     if (.not.open) error stop 'A real after the dispatch'
     point%gathered%n=int(active)-1
     recorded=recorded+point%gathered%n
     return
  endif
  if (point%status==mc_wait_real) then
     if (point%provider%result/=3*(100*active+point%received)) error stop 'Wrong returned result'
     point%received=point%received+1
  endif
  if (point%received<active-1) then
     point%provider%key=100*active+point%received
     point%status=mc_wait_real
  else
     point%status=mc_fold_complete
  endif
end subroutine
"""

CHECK = """
program check
  use mc_native_points
  use mc_native_cohort
  use mc_event_queues
  use mc_event_records
  use mint_module
  use mc_decision_ledger, only: current_draw
  use mc_born_support, only: trace,available,pages
  use mc_gathered_reals, only: gathering,dispatches,evaluated
  implicit none
  type(mint_draw) :: draws(3)
  type(mint_draw) :: many(5)
  character(*),parameter :: drawn_all=' g1 o1 v1 g2 o2 v2 g3 o3 v3 g4 o4 v4 g5 o5 v5'
  character(*),parameter :: borns=' begin s10/1 b1 b5 u17 m1 m5 s20/1 b2 b4 s10/2 b3 u17 m3 dispatch'
  character(*),parameter :: choice=' c1:1245 c2:3'
  character(*),parameter :: virtuals=' u10 r1 r3 r5 u20 r2 r4'
  character(20) :: mode
  type(event_queue) :: queues(4)
  type(native_event_record),allocatable :: event
  integer :: i,stream
  call timing_reset()
  call get_command_argument(1,mode)
  if (mode=='gather') then
     gathering=.true.
     do i=1,5
        many(i)%id=i
        many(i)%coordinates=i
     enddo
     call prepare(many)
     if (any(calls/=0)) error stop 'A draw waited for a real'
     if (dispatches/=1.or.evaluated/=10) error stop 'Not one dispatch of all the reals'
     do i=1,5
        if (many(i)%integrals(2)/=i-1) error stop 'A draw lost its reals'
     enddo
     if (activated/=10) error stop 'More than two activations per draw'
     stop
  endif
  if (mode/='all') then
     available=mode/='stage-unavailable'
     do i=1,5
        many(i)%id=i
        many(i)%coordinates=i
        many(i)%config=merge(2,1,i==3)
        many(i)%channel=many(i)%config
     enddo
     pages=mode(:5)=='pages'
     call prepare(many)
     if (mode=='stage') then
        if (trim(trace)/=' g1 o1 v1 g2 o2 v2 g3 o3 v3 g4 o4 v4 g5 o5 v5 begin s10/1 b1 b5 u17 m1 m5 s20/1 b2 b4 s10/2 b3 '// &
             'u17 m3 dispatch u10 r1 r3 r5 u20 r2 r4') then
           print *,trim(trace)
           error stop 'Wrong prepare stage'
        endif
     else if (mode=='pages') then
        call expect(drawn_all//choice//borns//virtuals)
     else if (mode=='pages-novirtual') then
        call expect(drawn_all//choice//borns)
     else if (mode=='pages-off') then
        call expect(drawn_all//choice)
     else if (mode=='stage-novirtual') then
        if (trim(trace)/=' g1 o1 v1 g2 o2 v2 g3 o3 v3 g4 o4 v4 g5 o5 v5 begin s10/1 b1 b5 u17 m1 m5 s20/1 b2 b4 s10/2 b3 '// &
             'u17 m3 dispatch') then
           print *,trim(trace)
           error stop 'Virtuals were recorded'
        endif
     else if (mode=='stage-off') then
        if (trim(trace)/=' g1 o1 v1 g2 o2 v2 g3 o3 v3 g4 o4 v4 g5 o5 v5') then
           print *,trim(trace)
           error stop 'Borns were recorded'
        endif
     else if (trim(trace)/=' g1 o1 g2 o2 g3 o3 g4 o4 g5 o5') then
        print *,trim(trace)
        error stop 'Borns were recorded'
     endif
     if (stages/=1) error stop 'The stage did not start from a fresh state'
     stop
  endif
  do i=1,3
     draws(i)%id=i
     draws(i)%coordinates=i
  enddo
  call evaluate_native_cohort(draws)
  if (any(calls/=[1,1,0,0,0]).or..not.all(draws%complete)) error stop 'Wave widths'
  do i=1,3
     if (draws(i)%integrals(2)/=i-1) error stop 'Wrong fold result'
     call restore_generation_draw(draws(i),i)
     allocate(event)
     event%draw_id=draws(i)%id
     event%colours=[701+i,711+i]
     stream=generation_stream('virt',merge(2,1,i==2))
     call append_event(queues(stream),event,3)
     if (allocated(event)) error stop 'Duplicate ownership'
     call park_generation_draw(i)
  enddo
  call release_native_cohort()
  if (recycled/=3) error stop 'Released lanes kept their stores'
  if (settled/=1.or.released/=1) error stop 'Parked state not settled before release'
  if (generation_stream('novi',2)==generation_stream('virt',2)) error stop 'Envelope conflated with stream'
  if (generation_stream('born',3)/=4) error stop 'Born stream'
  call take_event(queues(2),event)
  if (current_draw/=2.or.any(event%colours/=[703,713])) error stop 'Wrong deferred event'
  call take_event(queues(1),event)
  if (current_draw/=1.or.any(event%colours/=[702,712])) error stop 'Wrong FIFO order'
  call discard_surplus(queues)
  if (current_draw/=3.or.surplus/=1.or.queues(1)%surplus/=1) error stop 'Unaccounted terminal event'
contains
  subroutine expect(wanted)
    character(*),intent(in) :: wanted
    if (trim(trace)==wanted) return
    print *,trim(trace)
    error stop 'Wrong prepare stage'
  end subroutine
  subroutine prepare(cohort)
    type(mint_draw) :: cohort(:)
    imode=1
    calls=0
    call evaluate_native_cohort(cohort)
  end subroutine
end program
"""

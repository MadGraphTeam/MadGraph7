! The full real matrix elements that the draws of an MC@NLO cohort ask for.
! A draw writes the weight lines of a real with a placeholder and goes on
! with its next FKS sector. After the last fold of the last draw, one library
! call per real matrix element evaluates them all, and each draw fills its
! lines when it closes. Nothing in a draw reads the value of a real before
! that (dev/notes/nlo_mcatnlo_gathered_reals.md).
module mc_gathered_reals
  use iso_fortran_env, only: int64
  use mc_native_context, only: native_provider_request,mc_prepare_provider_request, &
       mc_consume_provider_result,mc_dispatch_provider_wave
  use mc_point_state, only: native_real_emission,real_idle,complete_native_real,consume_native_real
  use mc_context_memory, only: reserve_context,real_store,memory_enabled
  use mc_batch_trace, only: trace_drop
  implicit none
  private
  include 'orders.inc'
  public :: gather_native_reals,begin_gathered_reals,gather_native_real,dispatch_gathered_reals
  public :: fill_gathered_reals,drop_gathered_reals

  ! One real of a draw: its request in the list of the cohort, its lines
  ! first to last, and what their weights need besides the matrix element.
  type :: gathered_real
     integer :: request=0,sequence=0,fold=0,first=1,last=0
     real(8) :: prefactor=0d0,strong=0d0
     type(native_real_emission) :: emission
  end type
  ! The reals of a draw. latest is the one of the last sector the draw has
  ! visited, 0 if that sector asked for none.
  type, public :: gathered_reals
     integer :: n=0,latest=0
     type(gathered_real),allocatable :: real(:)
  end type

  ! The requests of the cohort. The list keeps its size from one cohort to
  ! the next.
  type(native_provider_request),allocatable,save :: requests(:)
  integer,save :: nrequests=0
contains

  logical function gather_native_reals() result(gather)
    ! The draw needs the value of a real at once when its H weight is
    ! redistributed over the native histories, and takes it from its cache
    ! for the next flow when it sums the Born flows. MG7_MC_REAL_GATHER=0
    ! suspends the draws at each real as well, for comparisons.
    use FKSParams, only: MCExplicitKLSum,MCSubtractionAtFixedFlow
    integer,save :: state=-1
    character(16) :: value
    if (state<0) then
       value=' '
       call get_environment_variable('MG7_MC_REAL_GATHER',value)
       state=merge(1,0,MCSubtractionAtFixedFlow.and..not.MCExplicitKLSum.and.value/='0'.and.value/='off')
    endif
    gather=state==1
  end function

  subroutine begin_gathered_reals()
    nrequests=0
  end subroutine

  subroutine gather_native_real(list,emission,owner,sequence,fold)
    ! Put the pending real of the active draw in the list. A real without a
    ! library, or that needs its diagram weights, is evaluated at once.
    use weight_lines, only: icontr
    type(gathered_reals),intent(inout) :: list
    type(native_real_emission),intent(inout) :: emission
    integer(int64),intent(in) :: owner
    integer,intent(in) :: sequence,fold
    real(8) :: total,components(amp_split_size)
    call make_room(list)
    associate(request=>requests(nrequests+1))
      call mc_prepare_provider_request(request,emission%request%p,owner,sequence,fold)
      if (request%immediate) then
         call mc_consume_provider_result(request,total,components,owner,sequence,fold)
         call complete_native_real(emission%request,total,components)
         call compute_real_emission_finish(emission)
         return
      endif
      nrequests=nrequests+1
      list%n=list%n+1
      list%latest=list%n
      list%real(list%n)%request=nrequests
      list%real(list%n)%sequence=sequence
      list%real(list%n)%fold=fold
      list%real(list%n)%emission=emission
      list%real(list%n)%first=icontr+1
      call record_real_emission(request%row,emission%sudakov,list%real(list%n)%prefactor, &
           list%real(list%n)%strong)
      list%real(list%n)%last=icontr
      if (memory_enabled) call reserve_context(real_store,list%n*request_bytes(request))
    end associate
    emission%request%status=real_idle
  end subroutine

  subroutine make_room(list)
    type(gathered_reals),intent(inout) :: list
    type(gathered_real),allocatable :: longer(:)
    type(native_provider_request),allocatable :: more(:)
    if (.not.allocated(requests)) allocate(requests(32))
    if (nrequests==size(requests)) then
       allocate(more(2*nrequests))
       more(:nrequests)=requests
       call move_alloc(more,requests)
    endif
    if (.not.allocated(list%real)) allocate(list%real(8))
    if (list%n==size(list%real)) then
       allocate(longer(2*list%n))
       longer(:list%n)=list%real
       call move_alloc(longer,list%real)
    endif
  end subroutine

  integer(int64) function request_bytes(request) result(bytes)
    type(native_provider_request),intent(in) :: request
    type(gathered_real) :: one
    bytes=(storage_size(request,kind=int64)+storage_size(one,kind=int64))/8
    if (allocated(request%model%real_values)) bytes=bytes+8*size(request%model%real_values,kind=int64)
    if (allocated(request%model%complex_values)) bytes=bytes+16*size(request%model%complex_values,kind=int64)
  end function

  subroutine dispatch_gathered_reals(sampled)
    ! sampled: how many of the requests are of draws sampled by the timer
    integer,intent(in) :: sampled
    interface
       subroutine timing_begin_real_wave(sampled,lanes)
         integer,intent(in) :: sampled,lanes
       end subroutine
       subroutine timing_end_real_wave()
       end subroutine
    end interface
    if (nrequests==0) return
    call timing_begin_real_wave(sampled,nrequests)
    call mc_dispatch_provider_wave(requests(:nrequests))
    call timing_end_real_wave()
  end subroutine

  subroutine drop_gathered_reals(list)
    ! The draw is rejected: its requests that are not evaluated yet are not
    ! needed any more.
    type(gathered_reals),intent(inout) :: list
    integer :: i
    do i=1,list%n
       associate(request=>requests(list%real(i)%request))
         request%ready=.true.
         call trace_drop(request%owner,request%trace_id)
       end associate
    enddo
    list%n=0
    list%latest=0
  end subroutine

  subroutine fill_gathered_reals(list,owner)
    ! The weights of the lines of the active draw, before the PDFs. They are
    ! those of assemble_real_emission and add_wgt: a component that is zero
    ! has no line, and one that is not finite rejects the draw.
    use mc_born_types, only: born_is_finite
    use weight_lines, only: icontr,itype,wgt,wgt_ME_tree,amppos,QCDpower,nFKS,native_ids, &
         nonfinite_contribution,nonfinite_type,nonfinite_sector,nonfinite_history,remove_weight_lines
    type(gathered_reals),intent(inout) :: list
    integer(int64),intent(in) :: owner
    real(8) :: total,components(amp_split_size),fx,weight,latest_total
    real(8),external :: real_emission_weight
    double precision :: wgt_me_born,wgt_me_real
    common/c_wgt_ME_tree/wgt_me_born,wgt_me_real
    logical :: keep(icontr)
    integer :: i,k
    keep=.true.
    ! The line that special_check_SoftSing may add takes the value of the
    ! last sector
    latest_total=wgt_me_real
    do k=1,list%n
       associate(one=>list%real(k))
         call mc_consume_provider_result(requests(one%request),total,components,owner,one%sequence,one%fold)
         if (k==list%latest) latest_total=total
         call complete_native_real(one%emission%request,total,components)
         call consume_native_real(one%emission%request,fx,components)
         do i=one%first,one%last
            weight=real_emission_weight(components(amppos(i)),one%emission%sector_fraction, &
                 one%prefactor,one%strong,QCDpower(i))
            if (itype(i)==1) then
               weight=weight*one%emission%sudakov
            else
               weight=weight*(1d0-one%emission%sudakov)
            endif
            if (components(amppos(i))==0d0.or.weight==0d0) then
               keep(i)=.false.
               cycle
            endif
            ! wgt holds 1, or the photon factor of add_wgt
            wgt(1,i)=weight*wgt(1,i)
            wgt_ME_tree(2,i)=total
            if (born_is_finite(weight).and.born_is_finite(wgt(1,i))) cycle
            if (.not.nonfinite_contribution) then
               nonfinite_type=itype(i)
               nonfinite_sector=nFKS(i)
               nonfinite_history=native_ids(3,i)
            endif
            nonfinite_contribution=.true.
         enddo
       end associate
    enddo
    wgt_me_real=latest_total
    list%n=0
    list%latest=0
    if (.not.all(keep)) call remove_weight_lines(keep)
  end subroutine
end module

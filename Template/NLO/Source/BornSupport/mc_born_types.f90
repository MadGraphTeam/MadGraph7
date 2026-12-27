! Runtime-sized results never alias a subprocess's fixed Born COMMON blocks.
module mc_born_types
  implicit none
  private :: born_is_finite_standard
  integer, parameter :: BORN_OK=0, BORN_UNKNOWN_CONTEXT=1, BORN_BAD_SECTOR=2
  integer, parameter :: BORN_INVALID_REQUEST=3, BORN_MISSING_CORRELATION=4
  integer, parameter :: BORN_INCOMPLETE_HISTORY=5
  integer, parameter :: BORN_INVALID_CONFIGURATION=6
  ! Provider model COMMONs share one installation inside the Born library.
  integer, save :: born_installed_provider=0
  integer(8), save :: born_active_configuration_epoch=0
  ! Scoped caller basis for the learned zero mask; numerical cache keys keep
  ! their exact momentum/model semantics. Raw callers retain the zero key.
  integer, save :: born_active_helicity_frame(2)=0
  ! Lanes of the caller's native MC cohort. Each provider keeps an LRU of
  ! Born points per lane, up to born_cache_bytes of entries per provider.
  integer, save :: born_cache_lanes=1
  ! Record mode of the prefetch (mc_born_madmatrix): a provider
  ! records the request of its MadMatrix library and answers nothing
  logical, save :: born_recording=.false.
  integer(8), parameter :: born_cache_bytes=67108864_8
  ! A configured fixed snapshot is immutable; configure again after editing.
  type BornModelConfiguration
    real(8), allocatable :: real_values(:)
    complex(8), allocatable :: complex_values(:)
    integer(8) :: epoch=0
  end type
  type BornModelState
    real(8), allocatable :: real_values(:)
    complex(8), allocatable :: complex_values(:)
    integer(8) :: configuration_epoch=0
  end type
  ! A suspended native caller can read model inputs outside the Born
  ! amplitude's compact cache key (including real-only couplings).
  type BornLiveModel
    real(8), allocatable :: real_values(:)
    complex(8), allocatable :: complex_values(:)
    type(BornModelConfiguration) :: configuration
    integer :: helicity_frame(2)=0
  end type
  type BornHistory
    integer :: owner_sector=0, provider=0, context=0, sector=0, i=0, j=0, extra=0
    integer, allocatable :: permutation(:), flavours(:), orders(:), amplitudes(:)
  end type
  type BornMetadata
    integer :: provider=0, context=0, nexternal=0, nincoming=0, nprocesses=0
    integer :: ngraphs=0, ncolor=0, nhelicity=0, namps=0, nsqamps=0
    integer :: nsectors=0, nsplitorders=0, namplitudes=0, extra=0
    logical :: supports_correlations=.false.
    integer, allocatable :: fks(:,:)
    integer, allocatable :: frame_map(:)
    integer, allocatable :: born_ids(:,:), born_mothers(:,:,:), born_colours(:,:,:)
    integer, allocatable :: sector_born_ids(:,:)
    real(8), allocatable :: sector_born_identities(:)
    integer, allocatable :: configurations(:), tree(:,:,:), sprop(:,:), tprid(:,:)
    logical, allocatable :: force_bw(:,:)
    logical, allocatable :: colour_amplitudes(:,:,:)
    integer, allocatable :: amplitude_orders(:,:)
    character(64), allocatable :: order_names(:)
    real(8) :: identical_factor=1d0
    logical, allocatable :: complete_histories(:)
    type(BornHistory), allocatable :: histories(:)
  end type
  type BornRequest
    integer :: sector=1, m=0, n=0, extra=0
    integer :: helicity_frame(2)=0
    integer :: single_helicity=0
    integer, allocatable :: helicity(:)
    logical :: helicities=.false., colour=.false., charge=.false.
    ! What the caller leaves out, so that a repeated request is cheap (mg7
    ! outputs): the same result object answers the preceding request
    ! (born_answers), or a colour link needs nothing else of the Born
    logical :: reusable=.false., links_only=.false.
    ! The EW Sudakov sums of an mg7 output (ewsudakov_madmatrix.f)
    logical :: sudakov=.false.
    real(8), allocatable :: charges(:)
  end type
  type BornResult
    ! The point of a reusable request that this result answers; no sector:
    ! none
    integer :: point_sector=0
    real(8), allocatable :: point_p(:,:)
    type(BornModelState) :: point_state
    real(8) :: born=0d0, correlation=0d0
    real(8) :: single_helicity=0d0
    ! Storage can survive a request; these flags describe the current result.
    logical :: has_helicities=.false., has_soft=.false.
    logical :: has_extra=.false., has_single_helicity=.false.
    complex(8), allocatable :: ewsudakov(:), ewsudakov_lo2(:)
    ! Of a sudakov request: the sums over the helicities and the interferences
    ! of the LO1 terms that mmb_sudakov_configure lists, and those over the
    ! helicities of the LO2 and of the derivative of the LO1
    real(8), allocatable :: sudakov(:)
    real(8) :: sudakov_lo2=0d0, sudakov_derivative=0d0
    real(8), allocatable :: amplitudes(:), diagrams(:), flows(:), flow_orders(:,:)
    real(8), allocatable :: helicities(:), helicity_orders(:,:), soft(:)
    complex(8), allocatable :: counterterms(:,:), split_counterterms(:,:,:), extra(:,:)
  end type
contains
  subroutine born_set_cache_lanes(lanes)
    integer, intent(in) :: lanes
    if (lanes<1) error stop 'Invalid Born cache lane count'
    born_cache_lanes=lanes
  end subroutine

  integer function born_cache_slots(per_lane,slot_bytes) result(slots)
    integer, intent(in) :: per_lane
    integer(8), intent(in) :: slot_bytes
    integer(8) :: affordable
    affordable=born_cache_bytes/max(1_8,slot_bytes)
    slots=int(max(int(per_lane,8),min(int(per_lane,8)*born_cache_lanes,affordable)))
  end function

  elemental logical function born_is_finite(x) result(finite)
    use, intrinsic :: iso_fortran_env, only: int64
    real(8), intent(in) :: x
    integer(int64), parameter :: exponent_mask=int(z'7ff0000000000000',int64)
    ! Check the representation at compile time, including mixed-endian
    ! layouts. Integer classification leaves exception flags untouched and
    ! avoids saving/restoring the FPU state around every provider request.
    logical, parameter :: binary64=storage_size(0d0).eq.64.and. &
         radix(0d0).eq.2.and.digits(0d0).eq.53.and. &
         transfer(1d0,0_int64).eq.int(z'3ff0000000000000',int64).and. &
         transfer(-1d0,0_int64).eq.int(z'bff0000000000000',int64).and. &
         transfer(huge(0d0),0_int64).eq.int(z'7fefffffffffffff',int64)
    if (binary64) then
      finite=iand(transfer(x,0_int64),exponent_mask).ne.exponent_mask
    else
      finite=born_is_finite_standard(x)
    endif
  end function

  elemental logical function born_is_finite_standard(x) result(finite)
    use, intrinsic :: ieee_arithmetic, only: ieee_is_finite
    real(8), intent(in) :: x
    finite=ieee_is_finite(x)
  end function

  logical function born_model_state_equal(a,b)
    type(BornModelState),intent(in) :: a,b
    born_model_state_equal=.false.
    if (a%configuration_epoch.ne.b%configuration_epoch) return
    if (.not.allocated(a%real_values).or..not.allocated(b%real_values)) return
    if (.not.allocated(a%complex_values).or..not.allocated(b%complex_values)) return
    if (size(a%real_values).ne.size(b%real_values)) return
    if (size(a%complex_values).ne.size(b%complex_values)) return
    born_model_state_equal=all(a%real_values.eq.b%real_values).and. &
                          all(a%complex_values.eq.b%complex_values)
  end function

  logical function born_helicity_state_equal(a,b,model_changed)
    type(BornModelState),intent(in) :: a,b
    logical,intent(in),optional :: model_changed
    ! Finalization replaces this conservative default only after proving
    ! homogeneous G scaling in every used tree squared-order component.
    ! Providers can supply their preceding exact model comparison.
    if(present(model_changed))then
      born_helicity_state_equal=.not.model_changed
    else
      born_helicity_state_equal=born_model_state_equal(a,b)
    endif
  end function

  logical function born_amplitude_state_equal(a,b)
    type(BornModelState),intent(in) :: a,b
    ! Only certified exports may omit model entries unused by tree amplitudes.
    ! Unlike the helicity-mask key, this key never permits coupling rescaling.
    born_amplitude_state_equal=born_model_state_equal(a,b)
  end function

  subroutine born_resize_model_state(state,nreal,ncomplex)
    type(BornModelState),intent(inout) :: state
    integer,intent(in) :: nreal,ncomplex
    if (allocated(state%real_values)) then
      if (size(state%real_values).ne.nreal) deallocate(state%real_values)
    endif
    if (allocated(state%complex_values)) then
      if (size(state%complex_values).ne.ncomplex) deallocate(state%complex_values)
    endif
    if (.not.allocated(state%real_values)) allocate(state%real_values(nreal))
    if (.not.allocated(state%complex_values)) allocate(state%complex_values(ncomplex))
  end subroutine

  ! The point of a reusable request that was just answered
  subroutine born_set_point(result,p,state,sector)
    type(BornResult),intent(inout) :: result
    real(8),intent(in) :: p(0:,:)
    type(BornModelState),intent(in) :: state
    integer,intent(in) :: sector
    result%point_p=p
    result%point_state=state
    result%point_sector=sector
  end subroutine

  ! Whether result still answers a reusable request. The Born of a sector
  ! depends on the momenta and on the model state only.
  logical function born_answers(result,p,state,sector)
    type(BornResult),intent(in) :: result
    real(8),intent(in) :: p(0:,:)
    type(BornModelState),intent(in) :: state
    integer,intent(in) :: sector
    born_answers=.false.
    if (result%point_sector.ne.sector) return
    if (.not.born_model_state_equal(result%point_state,state)) return
    born_answers=all(result%point_p.eq.p)
  end function

  subroutine born_reset_result(result)
    type(BornResult),intent(inout) :: result
    result%point_sector=0
    result%born=0d0
    result%correlation=0d0
    result%single_helicity=0d0
    result%sudakov_lo2=0d0
    result%sudakov_derivative=0d0
    result%has_helicities=.false.
    result%has_soft=.false.
    result%has_extra=.false.
    result%has_single_helicity=.false.
    ! Leave buffers allocated, but never expose stale optional values.
    if (allocated(result%helicities)) result%helicities=0d0
    if (allocated(result%helicity_orders)) result%helicity_orders=0d0
    if (allocated(result%soft)) result%soft=0d0
    if (allocated(result%extra)) result%extra=(0d0,0d0)
    if (allocated(result%ewsudakov)) result%ewsudakov=(0d0,0d0)
    if (allocated(result%ewsudakov_lo2)) result%ewsudakov_lo2=(0d0,0d0)
    if (allocated(result%sudakov)) result%sudakov=0d0
  end subroutine

  ! The result of a request recorded by the prefetch: nothing is
  ! evaluated, but every array that the Born and linked-Born callers (sborn,
  ! sborn_sf) copy has its shape and is zero; they evaluate the Born again
  ! before using it
  subroutine born_recorded_result(result,nsplit,norders,ndiagrams,ncolor,nampso)
    type(BornResult),intent(inout) :: result
    integer,intent(in) :: nsplit,norders,ndiagrams,ncolor,nampso
    call born_reset_result(result)
    if (allocated(result%amplitudes)) then
      if (size(result%amplitudes).ne.nsplit) deallocate(result%amplitudes)
    endif
    if (.not.allocated(result%amplitudes)) allocate(result%amplitudes(nsplit))
    if (allocated(result%soft)) then
      if (size(result%soft).ne.nsplit) deallocate(result%soft)
    endif
    if (.not.allocated(result%soft)) allocate(result%soft(nsplit))
    if (allocated(result%diagrams)) then
      if (size(result%diagrams).ne.ndiagrams) deallocate(result%diagrams)
    endif
    if (.not.allocated(result%diagrams)) allocate(result%diagrams(ndiagrams))
    if (allocated(result%flows)) then
      if (size(result%flows).ne.ncolor) deallocate(result%flows)
    endif
    if (.not.allocated(result%flows)) allocate(result%flows(ncolor))
    if (allocated(result%flow_orders)) then
      if (any(shape(result%flow_orders).ne.[ncolor,nampso])) deallocate(result%flow_orders)
    endif
    if (.not.allocated(result%flow_orders)) allocate(result%flow_orders(ncolor,nampso))
    if (allocated(result%counterterms)) then
      if (any(shape(result%counterterms).ne.[2,norders])) deallocate(result%counterterms)
    endif
    if (.not.allocated(result%counterterms)) allocate(result%counterterms(2,norders))
    if (allocated(result%split_counterterms)) then
      if (any(shape(result%split_counterterms).ne.[nsplit,2,norders])) &
        deallocate(result%split_counterterms)
    endif
    if (.not.allocated(result%split_counterterms)) &
      allocate(result%split_counterterms(nsplit,2,norders))
    result%amplitudes=0d0
    result%soft=0d0
    result%diagrams=0d0
    result%flows=0d0
    result%flow_orders=0d0
    result%counterterms=(0d0,0d0)
    result%split_counterterms=(0d0,0d0)
  end subroutine
end module

! The MadMatrix NLO Born libraries of the Born providers of an mg7 output
! (Phase 3c, dev/notes/nlo_madmatrix_born_phase3c.md; Phase 3e,
! dev/notes/nlo_mg7_fortran_free_phase3e.md, "The Born part").
!
! Every provider has a MadMatrix library (the nlo_born_manifest.json of its
! source P directory, PMM_B<born>_B), which evaluates its Born per squared
! order, its colour correlations and helicity-flip interferences, helicity
! weights, colour flows and channel weights (UMAMI 1.6 draft outputs); its
! generated mcb_provider_<n> (adapter.f) maps them to the FKS sector of a
! request.
! The output has no Fortran Born: a library that cannot serve the run stops
! it, with the reason.
!
! The library is evaluated at unit couplings, with UMAMI_IN_G_STRONG and
! UMAMI_IN_G_EW blocks of ones, as the NLO real bridge does: each squared
! order then scales with g**qcd*e**qed, so one evaluation serves every FKS
! sector of its flavour row and every alpha_s. Its provider takes e from
! GAL(1), which must be the e of the library's model up to rounding
! (umami:ew_reference, checked by mmb_ready as the bridge checks it): the
! library keeps its own e in its masses and mixings, and the run stops on
! a different coupling. param_card.inc has every digit of the card for that
! (check_param_card.fortran_double). Evaluations are cached per
! provider, keyed by the momenta (in the frame of the request), the flavour
! row and the model configuration epoch. The library reads the parameter
! card once, so it serves only the configuration epoch of its first use.
!
! A Born that is not g**qcd times its value at unit g takes the physical g
! (physical_g): a running Born (its couplings use parameters that running.py
! evolves), or one with a coupling whose power of g is not the QCD order of
! its interaction (born_support.couplings_scaling_as_qcd: heft's G**2 Higgs
! couplings have order HIG). g then joins the cache key, and the provider
! scales by e**qed only. A running Born also takes, with
! UMAMI_IN_G_STRONG_EXTRA_SCALE, the strong coupling g' at the extra scale
! of the event, as the running NLO reals do (nlo_real_bridge.cc): g' = 0
! (no extra scale set, test_soft_col_limits) keeps the parameters at their
! parameter card values. The constants of the evolution (umami:running_*)
! come from the P directory (mmb_set_running), before the first Born. Its
! provider does not record it for the prefetch, whose pass does not set the
! scales of the requests: it is evaluated alone.
!
! The EW Sudakov amplitudes of a Born (--ewsudakov, Phase 3f,
! dev/notes/nlo_madmatrix_ewsudakov_phase3f.md) have a slot of their own,
! with its cache: the library is that of the Born (sudakov_of), with other
! outputs, and next to it its DUAL=1 build, which gives the derivative that
! the renormalisation of the parameters takes. A point has thousands of
! interferences; the caller only needs their sums with the coefficients of a
! few logarithms, which do not depend on the point (mmb_sudakov_configure,
! ewsudakov_madmatrix.f). They are formed once, after the evaluation, and the
! cache keeps the sums.
!
! In record mode (the prefetch pass of a fixed-order cohort, or the prepare
! stage of a native MC cohort) the providers record their requests instead of
! answering them; mmb_dispatch then evaluates them, one call per library, and
! the requests of the evaluation pass find them in the cache.
! The width of a call does not change its results (MadMatrix computes each
! event alone), so a prefetched point gives the bytes of a point evaluated
! alone.
!
! The library and parameter card are found as the real bridge finds them:
! MG7_NLO_REAL_LIBRARY_DIR and MG7_NLO_REAL_PARAM_CARD, or next to this
! library (lib/) and in ../Cards. MG7_NLO_BORN_BACKEND overrides the CPU
! backend compiled in (NLO_BORN_RUNTIME_BACKEND: the nlo_real_backend of a
! CPU run, the best CPU backend of the machine for a GPU one).
module mc_born_madmatrix
  use iso_c_binding
  use mc_born_types, only: born_cache_lanes, born_is_finite, born_recording
  implicit none
  private
  ! mmb_default_backend, mmb_fptype, mmb_libtag and mmb_rtld_local, written by
  ! the makefile from Source/make_opts
  include 'mc_born_madmatrix_build.inc'

  ! UMAMI 1.6 (madspace/include/madspace/umami.h): the enumerators used here,
  ! checked by tests/unit_tests/iolibs/test_nlo_real_offload_contract.py
  integer(c_int), parameter :: umami_success = 0
  integer(c_int), parameter :: umami_major = 1, umami_minor = 6
  integer(c_int), parameter :: meta_particle_count = 1, meta_diagram_count = 2, &
       meta_helicity_count = 3, meta_color_count = 4, meta_abi_major_version = 6, &
       meta_abi_minor_version = 7, meta_process_fingerprint = 8, meta_squared_order_count = 9, &
       meta_squared_order_powers = 10, meta_coupling_names = 11, &
       meta_amplitude_order_count = 19, meta_amplitude_order_squares = 20, &
       meta_diagram_amplitude_orders = 21, meta_helicities = 22, meta_color_link_count = 23, &
       meta_color_links = 24, meta_spin_leg_count = 25, meta_spin_legs = 26, &
       meta_color_basis = 27, meta_ew_sudakov_interference_count = 18, &
       meta_ew_sudakov_interferences = 28
  integer(c_int), parameter :: in_momenta = 0, in_flavor_index = 2, &
       in_g_strong = 17, in_g_ew = 18, in_g_strong_extra_scale = 21
  integer(c_int), parameter :: out_diagram_amp2 = 1, out_squared_orders = 14, &
       out_color_correlated = 15, out_color_flow_weights = 22, &
       out_helicity_matrix_elements = 23, out_helicity_flip = 24, &
       out_color_amplitudes = 25, &
       out_ew_sudakov_diagonal = 18, out_ew_sudakov_lo2 = 19, &
       out_ew_sudakov_interference = 21, out_ew_sudakov_derivative = 28
  integer(c_int), parameter :: rtld_now = 2

  type, bind(C) :: DlInfo
     type(c_ptr) :: fname, fbase, sname, saddr
  end type DlInfo

  abstract interface
     function umami_get_meta_t(key, output) bind(C) result(status)
       import :: c_int, c_ptr
       integer(c_int), value :: key
       type(c_ptr), value :: output
       integer(c_int) :: status
     end function umami_get_meta_t
     function umami_initialize_t(handle, card) bind(C) result(status)
       import :: c_int, c_ptr, c_char
       type(c_ptr), intent(out) :: handle
       character(kind=c_char), intent(in) :: card(*)
       integer(c_int) :: status
     end function umami_initialize_t
     function umami_matrix_element_t(handle, count, stride, offset, input_count, &
          input_keys, inputs, output_count, output_keys, outputs) bind(C) result(status)
       import :: c_int, c_ptr, c_size_t
       type(c_ptr), value :: handle
       integer(c_size_t), value :: count, stride, offset, input_count, output_count
       integer(c_int), intent(in) :: input_keys(*), output_keys(*)
       type(c_ptr), intent(in) :: inputs(*), outputs(*)
       integer(c_int) :: status
     end function umami_matrix_element_t
     function umami_set_parameter_t(handle, name, real_part, imaginary_part) &
          bind(C) result(status)
       import :: c_int, c_ptr, c_char, c_double
       type(c_ptr), value :: handle
       character(kind=c_char), intent(in) :: name(*)
       real(c_double), value :: real_part, imaginary_part
       integer(c_int) :: status
     end function umami_set_parameter_t
     function umami_set_derivative_t(handle, name, tangent) bind(C) result(status)
       import :: c_int, c_ptr, c_char, c_double
       type(c_ptr), value :: handle
       character(kind=c_char), intent(in) :: name(*)
       real(c_double), value :: tangent
       integer(c_int) :: status
     end function umami_set_derivative_t
     function umami_get_parameter_t(handle, name, real_part, imaginary_part) &
          bind(C) result(status)
       import :: c_int, c_ptr, c_char, c_double
       type(c_ptr), value :: handle
       character(kind=c_char), intent(in) :: name(*)
       real(c_double), intent(out) :: real_part
       type(c_ptr), value :: imaginary_part
       integer(c_int) :: status
     end function umami_get_parameter_t
  end interface

  interface
     function c_dlopen(path, mode) bind(C, name='dlopen') result(handle)
       import :: c_ptr, c_char, c_int
       character(kind=c_char), intent(in) :: path(*)
       integer(c_int), value :: mode
       type(c_ptr) :: handle
     end function c_dlopen
     function c_dlsym(handle, name) bind(C, name='dlsym') result(symbol)
       import :: c_ptr, c_funptr, c_char
       type(c_ptr), value :: handle
       character(kind=c_char), intent(in) :: name(*)
       type(c_funptr) :: symbol
     end function c_dlsym
     function c_dlerror() bind(C, name='dlerror') result(message)
       import :: c_ptr
       type(c_ptr) :: message
     end function c_dlerror
     function c_dladdr(address, info) bind(C, name='dladdr') result(found)
       import :: c_funptr, c_int, DlInfo
       type(c_funptr), value :: address
       type(DlInfo), intent(out) :: info
       integer(c_int) :: found
     end function c_dladdr
     function c_strlen(string) bind(C, name='strlen') result(length)
       import :: c_ptr, c_size_t
       type(c_ptr), value :: string
       integer(c_size_t) :: length
     end function c_strlen
  end interface

  ! One Born provider and its library: the description comes from the
  ! nlo_born_manifest.json of its source P directory (register_libraries)
  type, public :: MMBornLibrary
     logical :: present = .false.
     character(len=:), allocatable :: process_id, model, fingerprint, couplings
     ! of the colour basis, colour matrix and colour-correlation matrices
     character(len=:), allocatable :: color_basis
     integer :: npar = 0, nsq = 0, namp = 0, ncomb = 0, nlinks = 0, nspin = 0
     integer :: ncolor = 0, ndiag = 0
     ! as the UMAMI metadata: the powers (coupling-major), the squared order
     ! of each amplitude order and the amplitude order of each diagram (both
     ! 0-based), the legs of each pair of the colour correlations and the
     ! legs of the helicity-flip interferences
     integer, allocatable :: powers(:), amp_squares(:), diagram_orders(:)
     integer, allocatable :: link_legs(:), spin_legs(:)
     ! a running Born: the param_card blocks its parameters evolve from
     ! (indices of mmb_running_blocks); empty otherwise
     integer, allocatable :: running(:)
     ! evaluated at the physical g of each entry (a running Born, or one
     ! that is not g**qcd at unit g), not at unit g
     logical :: physical_g = .false.
     ! the e of the library's model (umami:ew_reference, 0 if it has none)
     ! and the last GAL(1) found to agree with it (mmb_ready)
     real(8) :: ew_reference = 0d0, e_checked = 0d0
     ! The EW Sudakov amplitudes of the Born of slot sudakov_of (0: a Born):
     ! the number of their interferences and what mmb_sudakov_configure set,
     ! the terms (see there) and the direction of the derivative, of which
     ! parameter k has the component direction_of(k); and the DUAL=1 library
     integer :: sudakov_of = 0, ninterferences = 0, nsums = 0
     integer, allocatable :: term_block(:), term_sum(:), direction_of(:)
     real(8), allocatable :: term_coefficient(:)
     character(len=16), allocatable :: parameters(:)
     type(c_ptr) :: dual_library = c_null_ptr, dual_handle = c_null_ptr
     procedure(umami_matrix_element_t), pointer, nopass :: dual_evaluate => null()
     procedure(umami_set_derivative_t), pointer, nopass :: set_derivative => null()
     ! 0 not loaded, 1 ready, -1 unavailable (the run stops)
     integer :: status = 0
     integer(8) :: epoch = -1
      character(len=:), allocatable :: path
     type(c_ptr) :: library = c_null_ptr, handle = c_null_ptr
     procedure(umami_get_meta_t), pointer, nopass :: get_meta => null()
     procedure(umami_matrix_element_t), pointer, nopass :: evaluate => null()
     procedure(umami_set_parameter_t), pointer, nopass :: set_parameter => null()
     ! The cache: entries 1:nentries, in a hash table of size mask+1; an entry
     ! is pending between its record and its evaluation
     integer :: nentries = 0, capacity = 0, mask = 0
     ! the entries used last, the latest first (0: none). An event asks for
     ! the same few points many times: find tries these before the table
     integer :: recent(4) = 0
     integer, allocatable :: table(:), flavour(:)
     integer(8), allocatable :: key_epoch(:)
     ! g of a physical_g Born and g' of a running one (0 otherwise)
     real(8), allocatable :: key_g(:), key_gx(:)
     logical, allocatable :: pending(:), prefetched(:), used(:)
     real(8), allocatable :: p(:,:,:)            ! (0:3,npar,entry)
     ! the outputs at unit couplings, per entry
     real(8), allocatable :: so(:,:)             ! (nsq,entry)
     real(8), allocatable :: hel(:,:,:)          ! (namp,ncomb,entry)
     real(8), allocatable :: links(:,:,:)        ! (nsq,nlinks,entry): colour correlations
     real(8), allocatable :: spin(:,:,:)         ! (nsq,2*nspin,entry): helicity flip, re, then im
     ! the colour-flow weights per amplitude order: of COLOR_FLOW_WEIGHTS
     ! (averaged as the Born) for one amplitude order, of COLOR_AMPLITUDES
     ! (not averaged) for several
     real(8), allocatable :: flows(:,:,:)        ! (namp,ncolor,entry)
     real(8), allocatable :: amp2(:,:)           ! (ndiag,entry), over their sum
     ! of EW Sudakov amplitudes: the nsums sums, then those over the
     ! helicities of the LO2 (nsums+1) and of the derivative (nsums+2)
     real(8), allocatable :: sums(:,:)
     ! entries recorded since the last dispatch
     integer :: nrecorded = 0
     integer, allocatable :: recorded(:)
     ! counters
     integer(8) :: n_lookups = 0, n_hits = 0, n_evaluated = 0, n_calls = 0
     integer(8) :: n_prefetched = 0, n_prefetch_hits = 0, n_unused = 0
  end type MMBornLibrary

  type(MMBornLibrary), allocatable, target, public :: mmb_libraries(:)
  logical, save :: registered = .false.
  ! The param_card blocks of the running Borns (register_libraries) and the
  ! constants of their evolution (mmb_set_running): the number of flavours
  ! of beta0, and g at the scale of each block; flavours < 0 until set
  character(len=64), allocatable, save :: mmb_running_blocks(:)
  real(8), allocatable, save :: running_g0(:)
  real(8), save :: running_flavours = -1d0

  public :: mmb_ready, mmb_point, mmb_record, mmb_recording, mmb_set_recording
  public :: mmb_begin, mmb_dispatch, mmb_report, mmb_set_running
  public :: mmb_sudakov_size, mmb_sudakov_tables, mmb_sudakov_configure
  ! the table of an output without EW Sudakov does not call it: public, or
  ! gfortran reports an unused procedure
  public :: describe_sudakov
  ! The loader of the C++ virtual (mc_virtual_madmatrix.f90) shares these:
  ! the backend and card of the Born libraries, the file of a library, and
  ! how a library is opened and instantiated
  public :: umami_get_meta_t, umami_matrix_element_t, umami_set_parameter_t
  interface mmb_backend
     module procedure born_backend
  end interface mmb_backend
  interface mmb_card
     module procedure born_card
  end interface mmb_card
  interface mmb_library_file
     module procedure library_file
  end interface mmb_library_file
  interface mmb_open
     module procedure open_library
  end interface mmb_open
  interface mmb_symbol
     module procedure library_symbol
  end interface mmb_symbol
  interface mmb_instance
     module procedure new_instance
  end interface mmb_instance
  interface mmb_c_string
     module procedure c_string
  end interface mmb_c_string
  public :: mmb_backend, mmb_card, mmb_library_file, mmb_open, mmb_symbol, mmb_instance
  public :: mmb_c_string

contains

  include 'mc_born_madmatrix_table.inc'

  ! The address dladdr resolves to this library
  subroutine mmb_anchor() bind(C, name='mc_born_madmatrix_anchor')
  end subroutine mmb_anchor

  logical function mmb_recording()
    mmb_recording = born_recording
  end function mmb_recording

  subroutine mmb_set_recording(on)
    logical, intent(in) :: on
    born_recording = on
  end subroutine mmb_set_recording

  ! Can the library of provider pid serve a request of configuration epoch?
  ! It can, or the run stops (disable): false only for a provider without
  ! library, which an mg7 output does not have.
  ! e: GAL(1) of the request, by whose powers its provider scales the
  ! outputs at unit e; 0 for a Born without electroweak power
  logical function mmb_ready(pid, epoch, e)
    integer, intent(in) :: pid
    integer(8), intent(in) :: epoch
    real(8), intent(in) :: e
    type(MMBornLibrary), pointer :: lib
    mmb_ready = .false.
    if (.not. registered) call register()
    if (pid < 1 .or. pid > size(mmb_libraries)) return
    lib => mmb_libraries(pid)
    if (.not. lib%present) return
    if (lib%status == 0) call load(lib, pid, epoch)
    if (lib%status /= 1) return
    ! The library reads the parameter card once; no run of an mg7 output
    ! changes the model configuration (its EW Sudakov takes the derivatives
    ! from the DUAL=1 library, not from shifted parameters)
    if (epoch /= lib%epoch) call disable(lib, pid, &
         'the model configuration differs from the parameter card of the library')
    if (e /= 0d0 .and. e /= lib%e_checked) call check_e(lib, pid, e)
    mmb_ready = .true.
  end function mmb_ready

  ! GAL(1) and the e of the library's model are two formulas for the e of
  ! the same card: they agree up to rounding (1e-14, as in the NLO real
  ! bridge). Anything else is a different coupling: the library's masses
  ! and mixings would not follow the e**qed of the provider.
  subroutine check_e(lib, pid, e)
    type(MMBornLibrary), intent(inout) :: lib
    integer, intent(in) :: pid
    real(8), intent(in) :: e
    character(len=32) :: given, reference
    if (lib%ew_reference > 0d0 .and. &
         abs(e - lib%ew_reference) <= 1d-14*lib%ew_reference) then
       lib%e_checked = e
       return
    end if
    write(given, '(es25.17)') e
    write(reference, '(es25.17)') lib%ew_reference
    call disable(lib, pid, 'the electroweak coupling GAL(1) = '//trim(adjustl(given))// &
         ' is not the e of the model of its library ('//trim(adjustl(reference))//')')
  end subroutine check_e

  ! A library that cannot serve the run stops it: an mg7 output has no
  ! Fortran Born to fall back to
  subroutine disable(lib, pid, reason)
    type(MMBornLibrary), intent(inout) :: lib
    integer, intent(in) :: pid
    character(len=*), intent(in) :: reason
    lib%status = -1
    write(*,'(3a,i0,5a)') 'MG7 NLO Born: the MadMatrix library ', label(lib), ' (slot ', pid, &
         ')', ' cannot serve the run: ', reason, '. An output with ', &
         '--me_exporter=fortran evaluates the Born in Fortran.'
    error stop 1
  end subroutine disable

  ! One provider's library, from register_libraries
  subroutine describe(lib, process_id, model, fingerprint, couplings, color_basis, &
       npar, nsq, namp, ncomb, nlinks, nspin, ncolor, ndiag, powers, amp_squares, &
       diagram_orders, link_legs, spin_legs, running, physical_g)
    type(MMBornLibrary), intent(inout) :: lib
    character(len=*), intent(in) :: process_id, model, fingerprint, couplings, color_basis
    integer, intent(in) :: npar, nsq, namp, ncomb, nlinks, nspin, ncolor, ndiag
    integer, intent(in) :: powers(:), amp_squares(:), diagram_orders(:), link_legs(:), spin_legs(:)
    integer, intent(in) :: running(:)
    logical, intent(in) :: physical_g
    lib%present = .true.
    lib%process_id = process_id
    lib%model = model
    lib%fingerprint = fingerprint
    lib%couplings = couplings
    lib%color_basis = color_basis
    lib%npar = npar
    lib%nsq = nsq
    lib%namp = namp
    lib%ncomb = ncomb
    lib%nlinks = nlinks
    lib%nspin = nspin
    lib%ncolor = ncolor
    lib%ndiag = ndiag
    lib%powers = powers
    lib%amp_squares = amp_squares
    lib%diagram_orders = diagram_orders
    lib%link_legs = link_legs
    lib%spin_legs = spin_legs
    lib%running = running
    lib%physical_g = physical_g .or. size(running) > 0
  end subroutine describe

  ! The EW Sudakov amplitudes of the Born of slot born, from
  ! register_libraries: parameters are those of the derivative, and
  ! direction_of their components in the direction (mmb_sudakov_configure)
  subroutine describe_sudakov(lib, born, parameters, direction_of)
    type(MMBornLibrary), intent(inout) :: lib
    integer, intent(in) :: born, direction_of(:)
    character(len=*), intent(in) :: parameters(:)
    associate (b => mmb_libraries(born))
      call describe(lib, b%process_id, b%model, b%fingerprint, b%couplings, b%color_basis, &
           b%npar, 0, 0, b%ncomb, 0, 0, 0, 0, [integer::], [integer::], [integer::], &
           [integer::], [integer::], [integer::], .false.)
    end associate
    lib%sudakov_of = born
    lib%parameters = parameters
    lib%direction_of = direction_of
  end subroutine describe_sudakov

  ! A library in the messages
  function label(lib)
    type(MMBornLibrary), intent(in) :: lib
    character(len=:), allocatable :: label
    label = lib%process_id
    if (lib%sudakov_of > 0) label = label//' EW Sudakov'
  end function label

  subroutine register()
    integer :: pid
    call register_libraries()
    registered = .true.
    do pid = 1, size(mmb_libraries)
       if (mmb_libraries(pid)%present) call size_cache(mmb_libraries(pid), 0)
    end do
  end subroutine register

  ! The entry of a point, evaluated alone on a miss (a library that cannot
  ! evaluate it stops the run). g: g of a physical_g Born, gx: g' of a
  ! running Born, 0 otherwise.
  integer function mmb_point(pid, p, flavour, epoch, g, gx) result(entry)
    integer, intent(in) :: pid, flavour
    real(8), intent(in) :: p(0:3,*)
    real(8), intent(in) :: g, gx
    integer(8), intent(in) :: epoch
    type(MMBornLibrary), pointer :: lib
    integer :: batch(1)
    lib => mmb_libraries(pid)
    lib%n_lookups = lib%n_lookups + 1
    entry = find(lib, p, flavour, epoch, g, gx)
    if (entry > 0) then
       if (.not. lib%pending(entry)) then
          lib%n_hits = lib%n_hits + 1
          if (lib%prefetched(entry) .and. .not. lib%used(entry)) &
               lib%n_prefetch_hits = lib%n_prefetch_hits + 1
          lib%used(entry) = .true.
          return
       end if
    else
       entry = add(lib, p, flavour, epoch, g, gx)
    end if
    batch(1) = entry
    if (.not. evaluate(lib, pid, 1, batch)) then
       entry = 0
       return
    end if
    lib%n_evaluated = lib%n_evaluated + 1
    lib%used(entry) = .true.
  end function mmb_point

  ! Record mode: remember a point for the next dispatch
  subroutine mmb_record(pid, p, flavour, epoch, g, gx)
    integer, intent(in) :: pid, flavour
    real(8), intent(in) :: p(0:3,*)
    real(8), intent(in) :: g, gx
    integer(8), intent(in) :: epoch
    type(MMBornLibrary), pointer :: lib
    integer :: entry
    integer, allocatable :: grown(:)
    lib => mmb_libraries(pid)
    if (find(lib, p, flavour, epoch, g, gx) > 0) return
    ! The recorded points of a cohort stay until it is evaluated, with room
    ! left for the points its evaluation pass evaluates alone
    if (2*lib%nentries >= lib%capacity) call size_cache(lib, 2*lib%capacity)
    entry = add(lib, p, flavour, epoch, g, gx)
    if (.not. allocated(lib%recorded)) allocate(lib%recorded(64))
    if (lib%nrecorded >= size(lib%recorded)) then
       allocate(grown(2*size(lib%recorded)))
       grown(1:lib%nrecorded) = lib%recorded(1:lib%nrecorded)
       call move_alloc(grown, lib%recorded)
    end if
    lib%nrecorded = lib%nrecorded + 1
    lib%recorded(lib%nrecorded) = entry
  end subroutine mmb_record

  ! The constants of the evolution of the running Borns, from the P directory
  ! (mc_born_running_constants: the model configuration, before the first
  ! Born): nf of beta0, and g at the scale of each of mmb_running_blocks.
  ! A library already loaded gets them at once.
  subroutine mmb_set_running(flavours, g0)
    real(8), intent(in) :: flavours, g0(:)
    integer :: pid
    if (.not. registered) call register()
    if (size(g0) /= size(mmb_running_blocks)) &
         error stop 'MG7 NLO Born: wrong number of running constants'
    running_flavours = flavours
    running_g0 = g0
    do pid = 1, size(mmb_libraries)
       if (mmb_libraries(pid)%status == 1 .and. allocated(mmb_libraries(pid)%running)) then
          if (size(mmb_libraries(pid)%running) > 0) call set_running(mmb_libraries(pid), pid)
       end if
    end do
  end subroutine mmb_set_running

  ! Give the library of a running Born the constants of its evolution
  subroutine set_running(lib, pid)
    type(MMBornLibrary), intent(inout) :: lib
    integer, intent(in) :: pid
    integer :: k
    if (running_flavours < 0d0) call disable(lib, pid, &
         'the constants of its running parameters were not set')
    call set(lib, pid, 'umami:running_flavours', running_flavours)
    do k = 1, size(lib%running)
       call set(lib, pid, 'umami:running_g0:'//trim(mmb_running_blocks(lib%running(k))), &
            running_g0(lib%running(k)))
    end do
  contains
    subroutine set(lib, pid, name, value)
      type(MMBornLibrary), intent(inout) :: lib
      integer, intent(in) :: pid
      character(len=*), intent(in) :: name
      real(8), intent(in) :: value
      character(len=32) :: text
      if (lib%set_parameter(lib%handle, name//c_null_char, real(value, c_double), &
           0d0) /= umami_success) then
         write(text, '(es24.16)') value
         call disable(lib, pid, 'it refused '//name//' = '//trim(adjustl(text)))
      end if
    end subroutine set
  end subroutine set_running

  ! ---- the EW Sudakov amplitudes of a Born ----

  ! The legs, helicity rows and interferences of slot pid, which mmb_ready
  ! loaded
  subroutine mmb_sudakov_size(pid, nlegs, nhelicity, ninterference)
    integer, intent(in) :: pid
    integer, intent(out) :: nlegs, nhelicity, ninterference
    nlegs = mmb_libraries(pid)%npar
    nhelicity = mmb_libraries(pid)%ncomb
    ninterference = mmb_libraries(pid)%ninterferences
  end subroutine mmb_sudakov_size

  ! Their tables: the helicities of the legs in each row, and of each
  ! interference UMAMI_META_EW_SUDAKOV_INTERFERENCES (type, base, leg, new
  ! PDG code, leg, new PDG code)
  subroutine mmb_sudakov_tables(pid, helicities, interferences)
    integer, intent(in) :: pid
    integer, intent(out) :: helicities(:,:), interferences(:,:)
    integer(c_int), allocatable, target :: buffer(:)
    integer :: k
    associate (lib => mmb_libraries(pid))
      allocate(buffer(max(lib%npar*lib%ncomb, 6*lib%ninterferences)))
      if (lib%get_meta(meta_helicities, c_loc(buffer)) /= umami_success) &
           call disable(lib, pid, 'no table of its helicities')
      helicities = reshape(buffer(:lib%npar*lib%ncomb), [lib%npar, lib%ncomb])
      if (lib%ninterferences == 0) return
      if (lib%get_meta(meta_ew_sudakov_interferences, c_loc(buffer)) /= umami_success) &
           call disable(lib, pid, 'no table of its interferences')
      do k = 1, 6
         interferences(k,:) = buffer(k:6*lib%ninterferences:6)
      end do
    end associate
  end subroutine mmb_sudakov_tables

  ! What the caller needs of slot pid: nsums sums of the blocks of a point, the
  ! sum term_sum(k) with coefficient(k) times the block term_block(k), for
  ! every k; and the derivative along direction. The blocks are the squares of
  ! the ncomb rows, then the real parts of the interferences, the rows fastest,
  ! and their imaginary parts.
  subroutine mmb_sudakov_configure(pid, direction, nsums, term_block, term_sum, coefficient)
    integer, intent(in) :: pid, nsums, term_block(:), term_sum(:)
    real(8), intent(in) :: direction(:), coefficient(:)
    type(MMBornLibrary), pointer :: lib
    integer :: k
    lib => mmb_libraries(pid)
    if (any(term_block < 1 .or. term_block > lib%ncomb*(1 + 2*lib%ninterferences)) .or. &
         any(term_sum < 1 .or. term_sum > nsums)) &
         error stop 'MG7 NLO Born: wrong terms of the EW Sudakov amplitudes'
    call clear(lib)
    lib%nsums = nsums
    lib%term_block = term_block
    lib%term_sum = term_sum
    lib%term_coefficient = coefficient
    if (allocated(lib%sums)) deallocate(lib%sums)
    allocate(lib%sums(nsums + 2, lib%capacity))
    do k = 1, size(lib%parameters)
       if (lib%set_derivative(lib%dual_handle, trim(lib%parameters(k))//c_null_char, &
            real(direction(lib%direction_of(k)), c_double)) /= umami_success) &
            call disable(lib, pid, 'no derivative with respect to '//trim(lib%parameters(k)))
    end do
  end subroutine mmb_sudakov_configure

  ! The start of a cohort: the points of the last are not
  ! needed again
  subroutine mmb_begin()
    integer :: pid
    if (.not. registered) return
    do pid = 1, size(mmb_libraries)
       if (mmb_libraries(pid)%present) call clear(mmb_libraries(pid))
    end do
  end subroutine mmb_begin

  ! Evaluate the recorded points, one library call per provider
  subroutine mmb_dispatch()
    integer :: pid
    type(MMBornLibrary), pointer :: lib
    if (.not. registered) return
    do pid = 1, size(mmb_libraries)
       lib => mmb_libraries(pid)
       if (.not. lib%present .or. lib%nrecorded == 0) cycle
       if (lib%status == 1) then
          if (evaluate(lib, pid, lib%nrecorded, lib%recorded(1:lib%nrecorded))) then
             lib%prefetched(lib%recorded(1:lib%nrecorded)) = .true.
             lib%n_prefetched = lib%n_prefetched + lib%nrecorded
          end if
       end if
       lib%nrecorded = 0
    end do
  end subroutine mmb_dispatch

  subroutine mmb_report()
    integer :: pid
    type(MMBornLibrary), pointer :: lib
    if (.not. registered) return
    do pid = 1, size(mmb_libraries)
       lib => mmb_libraries(pid)
       if (.not. lib%present .or. lib%status /= 1) cycle
       call count_unused(lib)
       write(*,'(3a,i0,7(a,i0))') 'MG7 NLO Born ', label(lib), ' (slot ', pid, &
            '): lookups=', lib%n_lookups, &
            ', hits=', lib%n_hits, ', evaluated alone=', lib%n_evaluated, &
            ', prefetched=', lib%n_prefetched, ', prefetched and used=', lib%n_prefetch_hits, &
            ', prefetched unused=', lib%n_unused, ', library calls=', lib%n_calls
    end do
  end subroutine mmb_report

  ! ---- cache ----

  subroutine size_cache(lib, wanted)
    type(MMBornLibrary), intent(inout) :: lib
    integer, intent(in) :: wanted
    integer :: capacity, slots
    capacity = max(wanted, 256, 16*born_cache_lanes)
    if (capacity <= lib%capacity) return
    ! The entries stay, in a larger table
    call grow(lib, capacity)
    slots = 1
    do while (slots < 2*capacity)
       slots = 2*slots
    end do
    if (allocated(lib%table)) deallocate(lib%table)
    allocate(lib%table(slots))
    lib%mask = slots - 1
    call rehash(lib)
  end subroutine size_cache

  subroutine grow(lib, capacity)
    type(MMBornLibrary), intent(inout) :: lib
    integer, intent(in) :: capacity
    integer :: n
    integer, allocatable :: i1(:)
    integer(8), allocatable :: i8(:)
    logical, allocatable :: l1(:)
    real(8), allocatable :: r1(:), r2(:,:), r3(:,:,:)
    n = lib%nentries
    allocate(i1(capacity)); if (n > 0) i1(1:n) = lib%flavour(1:n); call move_alloc(i1, lib%flavour)
    allocate(i8(capacity)); if (n > 0) i8(1:n) = lib%key_epoch(1:n); call move_alloc(i8, lib%key_epoch)
    allocate(r1(capacity)); if (n > 0) r1(1:n) = lib%key_g(1:n); call move_alloc(r1, lib%key_g)
    allocate(r1(capacity)); if (n > 0) r1(1:n) = lib%key_gx(1:n); call move_alloc(r1, lib%key_gx)
    allocate(l1(capacity)); if (n > 0) l1(1:n) = lib%pending(1:n); call move_alloc(l1, lib%pending)
    allocate(l1(capacity)); if (n > 0) l1(1:n) = lib%prefetched(1:n); call move_alloc(l1, lib%prefetched)
    allocate(l1(capacity)); if (n > 0) l1(1:n) = lib%used(1:n); call move_alloc(l1, lib%used)
    allocate(r3(0:3,lib%npar,capacity)); if (n > 0) r3(:,:,1:n) = lib%p(:,:,1:n); call move_alloc(r3, lib%p)
    allocate(r2(lib%nsq,capacity)); if (n > 0) r2(:,1:n) = lib%so(:,1:n); call move_alloc(r2, lib%so)
    allocate(r3(lib%namp,lib%ncomb,capacity)); if (n > 0) r3(:,:,1:n) = lib%hel(:,:,1:n); call move_alloc(r3, lib%hel)
    allocate(r3(lib%nsq,max(1,lib%nlinks),capacity)); if (n > 0) r3(:,:,1:n) = lib%links(:,:,1:n); call move_alloc(r3, lib%links)
    allocate(r3(lib%nsq,max(1,2*lib%nspin),capacity)); if (n > 0) r3(:,:,1:n) = lib%spin(:,:,1:n); call move_alloc(r3, lib%spin)
    allocate(r3(lib%namp,lib%ncolor,capacity)); if (n > 0) r3(:,:,1:n) = lib%flows(:,:,1:n); call move_alloc(r3, lib%flows)
    allocate(r2(max(1,lib%ndiag),capacity)); if (n > 0) r2(:,1:n) = lib%amp2(:,1:n); call move_alloc(r2, lib%amp2)
    if (allocated(lib%sums)) then
       allocate(r2(lib%nsums+2,capacity)); if (n > 0) r2(:,1:n) = lib%sums(:,1:n); call move_alloc(r2, lib%sums)
    end if
    lib%capacity = capacity
  end subroutine grow

  subroutine rehash(lib)
    type(MMBornLibrary), intent(inout) :: lib
    integer :: entry, slot
    lib%table = 0
    do entry = 1, lib%nentries
       slot = hash(lib, lib%p(0,1,entry), lib%flavour(entry), lib%key_epoch(entry), &
            lib%key_g(entry), lib%key_gx(entry))
       do while (lib%table(slot) /= 0)
          slot = iand(slot, lib%mask) + 1
       end do
       lib%table(slot) = entry
    end do
    lib%recent = 0
  end subroutine rehash

  subroutine count_unused(lib)
    type(MMBornLibrary), intent(inout) :: lib
    integer :: entry
    do entry = 1, lib%nentries
       if (lib%prefetched(entry) .and. .not. lib%used(entry)) lib%n_unused = lib%n_unused + 1
       lib%prefetched(entry) = .false.
    end do
  end subroutine count_unused

  subroutine clear(lib)
    type(MMBornLibrary), intent(inout) :: lib
    call count_unused(lib)
    lib%nentries = 0
    lib%nrecorded = 0
    lib%recent = 0
    if (allocated(lib%table)) lib%table = 0
  end subroutine clear

  integer function hash(lib, p, flavour, epoch, g, gx) result(slot)
    type(MMBornLibrary), intent(in) :: lib
    real(8), intent(in) :: p(0:3,*)
    real(8), intent(in) :: g, gx
    integer, intent(in) :: flavour
    integer(8), intent(in) :: epoch
    integer(8) :: h
    integer :: i, j
    h = ieor(epoch, int(flavour, 8))
    h = ieor(ishftc(h, 9), transfer(g + 0d0, 0_8))
    h = ieor(ishftc(h, 9), transfer(gx + 0d0, 0_8))
    do j = 1, lib%npar
       do i = 0, 3
          ! +0d0: the same slot for -0d0 and 0d0, which compare equal
          h = ieor(ishftc(h, 9), transfer(p(i,j) + 0d0, 0_8))
       end do
    end do
    h = ieor(h, ishft(h, -31))
    h = ieor(h, ishft(h, -17))
    slot = int(iand(h, int(lib%mask, 8))) + 1
  end function hash

  integer function find(lib, p, flavour, epoch, g, gx) result(entry)
    type(MMBornLibrary), intent(inout) :: lib
    real(8), intent(in) :: p(0:3,*)
    real(8), intent(in) :: g, gx
    integer, intent(in) :: flavour
    integer(8), intent(in) :: epoch
    integer :: slot, k
    do k = 1, size(lib%recent)
       entry = lib%recent(k)
       if (entry == 0) exit
       if (same(lib, entry, p, flavour, epoch, g, gx)) then
          if (k > 1) call remember(lib, entry, k)
          return
       end if
    end do
    slot = hash(lib, p, flavour, epoch, g, gx)
    do
       entry = lib%table(slot)
       if (entry == 0) return
       if (same(lib, entry, p, flavour, epoch, g, gx)) then
          call remember(lib, entry, size(lib%recent))
          return
       end if
       slot = iand(slot, lib%mask) + 1
    end do
  end function find

  ! Put entry first in lib%recent; the first k-1 move down, over the k-th
  subroutine remember(lib, entry, k)
    type(MMBornLibrary), intent(inout) :: lib
    integer, intent(in) :: entry, k
    integer :: i
    do i = k, 2, -1
       lib%recent(i) = lib%recent(i-1)
    end do
    lib%recent(1) = entry
  end subroutine remember

  logical function same(lib, entry, p, flavour, epoch, g, gx)
    type(MMBornLibrary), intent(in) :: lib
    integer, intent(in) :: entry, flavour
    real(8), intent(in) :: p(0:3,*)
    real(8), intent(in) :: g, gx
    integer(8), intent(in) :: epoch
    same = lib%flavour(entry) == flavour
    if (same) same = equal(4*lib%npar, p, lib%p(0,1,entry)) .and. &
         lib%key_epoch(entry) == epoch .and. lib%key_g(entry) == g .and. lib%key_gx(entry) == gx
  end function same

  ! The first difference decides, most often in the last momentum
  pure logical function equal(n, a, b)
    integer, intent(in) :: n
    real(8), intent(in) :: a(n), b(n)
    integer :: i
    equal = .false.
    do i = n, 1, -1
       if (.not. a(i) == b(i)) return
    end do
    equal = .true.
  end function equal

  ! A new pending entry; a full cache starts again (outside record mode)
  integer function add(lib, p, flavour, epoch, g, gx) result(entry)
    type(MMBornLibrary), intent(inout) :: lib
    real(8), intent(in) :: p(0:3,*)
    real(8), intent(in) :: g, gx
    integer, intent(in) :: flavour
    integer(8), intent(in) :: epoch
    integer :: slot
    if (lib%nentries >= lib%capacity) call clear(lib)
    lib%nentries = lib%nentries + 1
    entry = lib%nentries
    lib%p(:,:,entry) = p(:,1:lib%npar)
    lib%flavour(entry) = flavour
    lib%key_epoch(entry) = epoch
    lib%key_g(entry) = g
    lib%key_gx(entry) = gx
    lib%pending(entry) = .true.
    lib%prefetched(entry) = .false.
    lib%used(entry) = .false.
    slot = hash(lib, p, flavour, epoch, g, gx)
    do while (lib%table(slot) /= 0)
       slot = iand(slot, lib%mask) + 1
    end do
    lib%table(slot) = entry
    call remember(lib, entry, size(lib%recent))
  end function add

  ! ---- library ----

  ! Evaluate the pending entries batch(:) in one call at unit couplings, or
  ! at the g of each entry for a physical_g Born (and its g' if running)
  logical function evaluate(lib, pid, n, batch) result(ok)
    type(MMBornLibrary), intent(inout) :: lib
    integer, intent(in) :: pid, n, batch(n)
    real(c_double), allocatable, target :: momenta(:,:,:), units(:), so(:,:), hel(:,:,:)
    real(c_double), allocatable, target :: links(:,:,:), spin(:,:,:), flows(:,:), amp2(:,:)
    real(c_double), allocatable, target :: amplitudes(:,:,:,:,:), strong(:), extra(:)
    integer(c_int32_t), allocatable, target :: flavours(:)
    integer(c_int), target :: input_keys(5), output_keys(6)
    type(c_ptr), target :: inputs(5), outputs(6)
    integer :: k, entry, noutputs, mu, ninputs, unset
    integer(c_int) :: status
    character(len=24) :: code
    ok = .false.
    if (lib%status /= 1) return
    if (lib%sudakov_of > 0) then
       call evaluate_sudakov(lib, pid, n, batch)
       ok = .true.
       return
    end if
    allocate(momenta(n,lib%npar,0:3), flavours(n), units(n), so(n,lib%nsq))
    allocate(hel(n,lib%namp,lib%ncomb), links(n,lib%nsq,max(1,lib%nlinks)))
    allocate(spin(n,lib%nsq,max(1,2*lib%nspin)), amp2(n,max(1,lib%ndiag)))
    ! The colour-flow weights of one amplitude order, or the colour amplitudes
    ! of several: COLOR_FLOW_WEIGHTS sums the orders, which the provider
    ! weighs apart (each with its couplings)
    if (lib%namp == 1) then
       allocate(flows(n,lib%ncolor))
    else
       allocate(amplitudes(n,lib%ncomb,lib%namp,lib%ncolor,2))
    end if
    do k = 1, n
       entry = batch(k)
       do mu = 0, 3
          momenta(k,:,mu) = lib%p(mu,:,entry)
       end do
       flavours(k) = int(lib%flavour(entry), c_int32_t)
    end do
    units = 1d0
    input_keys(1:4) = [in_momenta, in_flavor_index, in_g_strong, in_g_ew]
    inputs(1:4) = [c_loc(momenta), c_loc(flavours), c_loc(units), c_loc(units)]
    ninputs = 4
    if (lib%physical_g) then
       ! The physical g
       allocate(strong(n))
       strong = lib%key_g(batch)
       if (any(strong <= 0d0)) call disable(lib, pid, 'no physical g for its point')
       inputs(3) = c_loc(strong)
    end if
    if (size(lib%running) > 0) then
       ! g' when the model set an extra scale: for every entry of the call or
       ! for none (the parameters then keep their parameter card values), as
       ! the running NLO reals
       allocate(extra(n))
       extra = lib%key_gx(batch)
       unset = count(extra == 0d0)
       if (unset /= 0 .and. unset /= n) call disable(lib, pid, &
            'the model set the extra scale of running.py for some points of a call only')
       if (unset == 0) then
          ninputs = 5
          input_keys(5) = in_g_strong_extra_scale
          inputs(5) = c_loc(extra)
       end if
    end if
    output_keys(1:3) = [out_squared_orders, out_helicity_matrix_elements, out_diagram_amp2]
    outputs(1:3) = [c_loc(so), c_loc(hel), c_loc(amp2)]
    if (lib%namp == 1) then
       output_keys(4) = out_color_flow_weights
       outputs(4) = c_loc(flows)
    else
       output_keys(4) = out_color_amplitudes
       outputs(4) = c_loc(amplitudes)
    end if
    noutputs = 4
    if (lib%nlinks > 0) then
       noutputs = noutputs + 1
       output_keys(noutputs) = out_color_correlated
       outputs(noutputs) = c_loc(links)
    end if
    if (lib%nspin > 0) then
       noutputs = noutputs + 1
       output_keys(noutputs) = out_helicity_flip
       outputs(noutputs) = c_loc(spin)
    end if
    status = lib%evaluate(lib%handle, int(n,c_size_t), int(n,c_size_t), 0_c_size_t, &
         int(ninputs,c_size_t), input_keys, inputs, int(noutputs,c_size_t), output_keys, outputs)
    lib%n_calls = lib%n_calls + 1
    if (status /= umami_success) then
       write(code,'(i0)') status
       call disable(lib, pid, 'UMAMI evaluation failed with status '//trim(code))
       return
    end if
    do k = 1, n
       entry = batch(k)
       lib%so(:,entry) = so(k,:)
       lib%hel(:,:,entry) = hel(k,:,:)
       if (lib%nlinks > 0) lib%links(:,:,entry) = links(k,:,:)
       if (lib%nspin > 0) lib%spin(:,:,entry) = spin(k,:,:)
       if (lib%namp == 1) then
          lib%flows(1,:,entry) = flows(k,:)
       else
          lib%flows(:,:,entry) = sum(amplitudes(k,:,:,:,1)**2 + amplitudes(k,:,:,:,2)**2, dim=1)
       end if
       if (lib%ndiag > 0) lib%amp2(:,entry) = amp2(k,:)
       lib%pending(entry) = .false.
    end do
    ok = .true.
  end function evaluate

  ! Evaluate the EW Sudakov amplitudes of the pending entries batch(:) and
  ! form the sums of mmb_sudakov_configure. The amplitudes are taken at unit
  ! couplings, as those of the Born; their derivative at unit g and at the e of
  ! the card, which depends on the parameters it is taken with respect to: the
  ! provider scales it by g**qcd only.
  subroutine evaluate_sudakov(lib, pid, n, batch)
    type(MMBornLibrary), intent(inout) :: lib
    integer, intent(in) :: pid, n, batch(n)
    real(c_double), allocatable, target :: momenta(:,:,:), units(:), blocks(:,:)
    real(c_double), allocatable, target :: lo2(:,:), derivative(:,:)
    real(8), allocatable :: sums(:,:)
    integer(c_int32_t), allocatable, target :: flavours(:)
    integer(c_int) :: input_keys(4), output_keys(3)
    type(c_ptr) :: inputs(4), outputs(3)
    integer :: k, mu, nh, noutputs
    if (lib%nsums == 0) error stop 'MG7 NLO Born: EW Sudakov amplitudes without terms'
    nh = lib%ncomb
    allocate(momenta(n,lib%npar,0:3), flavours(n), units(n), sums(n,lib%nsums))
    allocate(blocks(n,nh*(1+2*lib%ninterferences)), lo2(n,nh), derivative(n,nh))
    do k = 1, n
       do mu = 0, 3
          momenta(k,:,mu) = lib%p(mu,:,batch(k))
       end do
       flavours(k) = int(lib%flavour(batch(k)), c_int32_t)
    end do
    units = 1d0
    input_keys = [in_momenta, in_flavor_index, in_g_strong, in_g_ew]
    inputs = [c_loc(momenta), c_loc(flavours), c_loc(units), c_loc(units)]
    output_keys(1:2) = [out_ew_sudakov_diagonal, out_ew_sudakov_lo2]
    outputs(1:2) = [c_loc(blocks), c_loc(lo2)]
    noutputs = 2
    if (lib%ninterferences > 0) then
       noutputs = 3
       output_keys(3) = out_ew_sudakov_interference
       outputs(3) = c_loc(blocks(1,nh+1))
    end if
    call check(lib%evaluate(lib%handle, int(n,c_size_t), int(n,c_size_t), 0_c_size_t, &
         4_c_size_t, input_keys, inputs, int(noutputs,c_size_t), output_keys, outputs))
    output_keys(1) = out_ew_sudakov_derivative
    outputs(1) = c_loc(derivative)
    call check(lib%dual_evaluate(lib%dual_handle, int(n,c_size_t), int(n,c_size_t), &
         0_c_size_t, 3_c_size_t, input_keys, inputs, 1_c_size_t, output_keys, outputs))
    lib%n_calls = lib%n_calls + 1
    sums = 0d0
    do k = 1, size(lib%term_sum)
       sums(:,lib%term_sum(k)) = sums(:,lib%term_sum(k)) + &
            lib%term_coefficient(k)*blocks(:,lib%term_block(k))
    end do
    do k = 1, n
       lib%sums(:lib%nsums,batch(k)) = sums(k,:)
       ! An LO2 that vanishes but for rounding (a colour trace) is zero, as in
       ! the Born of the providers
       lib%sums(lib%nsums+1,batch(k)) = sum(lo2(k,:))
       if (abs(sum(lo2(k,:))) < 1d-12*sum(blocks(k,:nh))) lib%sums(lib%nsums+1,batch(k)) = 0d0
       lib%sums(lib%nsums+2,batch(k)) = sum(derivative(k,:))
       ! add_wgt would drop the contribution without a word in a fixed-order run
       if (.not.all(born_is_finite(lib%sums(:,batch(k))))) call disable(lib, pid, &
            'an EW Sudakov amplitude is not finite')
       lib%pending(batch(k)) = .false.
    end do
  contains
    subroutine check(status)
      integer(c_int), intent(in) :: status
      character(len=24) :: code
      if (status == umami_success) return
      write(code,'(i0)') status
      call disable(lib, pid, 'UMAMI evaluation failed with status '//trim(code))
    end subroutine check
  end subroutine evaluate_sudakov

  recursive subroutine load(lib, pid, epoch)
    type(MMBornLibrary), intent(inout) :: lib
    integer, intent(in) :: pid
    integer(8), intent(in) :: epoch
    character(len=:), allocatable :: backend, card, reason
    procedure(umami_get_parameter_t), pointer :: get_parameter
    integer :: value
    real(c_double) :: reference
    type(c_funptr) :: symbol
    lib%status = -1
    if (lib%sudakov_of > 0) then
       call load_sudakov(lib, pid, epoch)
       return
    end if
    backend = born_backend(reason)
    if (len(reason) > 0) call disable(lib, pid, reason)
    card = born_card(reason)
    if (len(reason) > 0) call disable(lib, pid, reason)
    lib%path = library_path(lib, backend, '')
    call open_library(lib%path, lib%library, lib%get_meta, lib%evaluate, reason)
    if (len(reason) > 0) call disable(lib, pid, reason)
    if (size(lib%running) > 0) then
       symbol = library_symbol(lib%path, lib%library, 'umami_set_parameter', reason)
       if (len(reason) > 0) call disable(lib, pid, reason)
       call c_f_procpointer(symbol, lib%set_parameter)
    end if
    reason = ''
    if (.not. meta_int(lib, meta_abi_major_version, value) .or. value /= umami_major) then
       reason = 'UMAMI major version'
    else if (.not. meta_int(lib, meta_abi_minor_version, value) .or. value < umami_minor) then
       reason = 'UMAMI minor version below 6'
    else if (meta_string(lib, meta_process_fingerprint) /= lib%fingerprint) then
       reason = 'process fingerprint'
    else if (meta_string(lib, meta_coupling_names) /= lib%couplings) then
       reason = 'coupling order names'
    else if (meta_string(lib, meta_color_basis) /= lib%color_basis) then
       reason = 'colour basis or colour-correlation matrices'
    else if (.not. same_int(lib, meta_particle_count, lib%npar) .or. &
         .not. same_int(lib, meta_squared_order_count, lib%nsq) .or. &
         .not. same_int(lib, meta_amplitude_order_count, lib%namp) .or. &
         .not. same_int(lib, meta_helicity_count, lib%ncomb) .or. &
         .not. same_int(lib, meta_color_count, lib%ncolor) .or. &
         .not. same_int(lib, meta_diagram_count, lib%ndiag) .or. &
         .not. same_int(lib, meta_color_link_count, lib%nlinks) .or. &
         .not. same_int(lib, meta_spin_leg_count, lib%nspin)) then
       reason = 'dimensions'
    else if (.not. same_ints(lib, meta_squared_order_powers, lib%powers) .or. &
         .not. same_ints(lib, meta_amplitude_order_squares, lib%amp_squares) .or. &
         .not. same_ints(lib, meta_diagram_amplitude_orders, lib%diagram_orders) .or. &
         .not. same_ints(lib, meta_color_links, lib%link_legs) .or. &
         .not. same_ints(lib, meta_spin_legs, lib%spin_legs)) then
       reason = 'order, diagram, colour-pair or spin-leg tables'
    end if
    if (len(reason) > 0) call disable(lib, pid, &
         lib%path//' does not match the Born of this output: '//reason)
    lib%handle = new_instance(lib%path, lib%library, card, reason)
    if (len(reason) > 0) call disable(lib, pid, reason)
    lib%ew_reference = 0d0
    symbol = c_dlsym(lib%library, 'umami_get_parameter'//c_null_char)
    if (c_associated(symbol)) then
       call c_f_procpointer(symbol, get_parameter)
       if (get_parameter(lib%handle, 'umami:ew_reference'//c_null_char, reference, &
            c_null_ptr) == umami_success) lib%ew_reference = reference
    end if
    lib%status = 1
    lib%epoch = epoch
    if (size(lib%running) > 0) call set_running(lib, pid)
    write(*,'(a,i0,4a)') 'MG7 NLO Born: slot ', pid, ' (', label(lib), ') uses ', lib%path
  end subroutine load

  ! The EW Sudakov amplitudes of a Born: the library of that Born, and its
  ! DUAL=1 build for their derivative
  recursive subroutine load_sudakov(lib, pid, epoch)
    type(MMBornLibrary), intent(inout) :: lib
    integer, intent(in) :: pid
    integer(8), intent(in) :: epoch
    type(MMBornLibrary) :: dual
    type(MMBornLibrary), pointer :: born
    character(len=:), allocatable :: backend, card, reason
    type(c_funptr) :: symbol
    born => mmb_libraries(lib%sudakov_of)
    if (born%status == 0) call load(born, lib%sudakov_of, epoch)
    lib%library = born%library
    lib%handle = born%handle
    lib%get_meta => born%get_meta
    lib%evaluate => born%evaluate
    lib%ew_reference = born%ew_reference
    if (.not. meta_int(lib, meta_ew_sudakov_interference_count, lib%ninterferences)) &
         call disable(lib, pid, born%path//' has no EW Sudakov amplitudes')
    backend = born_backend(reason)
    card = born_card(reason)
    lib%path = library_path(lib, backend, '_dual')
    call open_library(lib%path, dual%library, dual%get_meta, dual%evaluate, reason)
    if (len(reason) > 0) call disable(lib, pid, reason)
    if (meta_string(dual, meta_process_fingerprint) /= lib%fingerprint) &
         call disable(lib, pid, lib%path//' does not match the Born of this output')
    symbol = library_symbol(lib%path, dual%library, 'umami_set_parameter_derivative', reason)
    if (len(reason) > 0) call disable(lib, pid, reason)
    call c_f_procpointer(symbol, lib%set_derivative)
    lib%dual_handle = new_instance(lib%path, dual%library, card, reason)
    if (len(reason) > 0) call disable(lib, pid, reason)
    lib%dual_library = dual%library
    lib%dual_evaluate => dual%evaluate
    lib%status = 1
    lib%epoch = epoch
    write(*,'(a,i0,4a)') 'MG7 NLO Born: slot ', pid, ' (', label(lib), ') uses ', lib%path
  end subroutine load_sudakov

  ! The CPU backend of the libraries, or why there is none (reason, empty
  ! without a problem, as in the functions below)
  function born_backend(reason) result(backend)
    character(len=:), allocatable, intent(out) :: reason
    character(len=:), allocatable :: backend
    reason = ''
    backend = environment('MG7_NLO_BORN_BACKEND', mmb_default_backend)
    if (backend == 'auto') backend = 'scalar'
    if (backend == 'fortran') &
         reason = 'MG7_NLO_BORN_BACKEND=fortran: an mg7 output has no Fortran Born'
    if (backend == 'cuda' .or. backend == 'hip') &
         reason = 'no GPU NLO Born library ('//backend//')'
  end function born_backend

  ! The card that the Fortran compiles, as the bridge of the reals
  function born_card(reason) result(card)
    character(len=:), allocatable, intent(out) :: reason
    character(len=:), allocatable :: card
    logical :: exists
    reason = ''
    card = environment('MG7_NLO_REAL_PARAM_CARD', 'auto')
    if (card /= 'auto') return
    card = support_directory()//'/../Source/param_card_compiled.dat'
    inquire(file=card, exist=exists)
    if (.not. exists) reason = 'cannot read '//card//' (written by treatcards)'
  end function born_card

  ! The file of a build of lib; tag is that of a DUAL=1 build
  function library_path(lib, backend, tag) result(path)
    type(MMBornLibrary), intent(in) :: lib
    character(len=*), intent(in) :: backend, tag
    character(len=:), allocatable :: path
    path = library_file(lib%model, lib%process_id, backend, mmb_fptype, tag)
  end function library_path

  ! The file of the MadMatrix library of process_id (a PMM_* directory) of
  ! model, built for backend and fptype
  function library_file(model, process_id, backend, fptype, tag) result(path)
    character(len=*), intent(in) :: model, process_id, backend, fptype, tag
    character(len=:), allocatable :: path
    path = environment('MG7_NLO_REAL_LIBRARY_DIR', 'auto')
    if (path == 'auto') path = support_directory()
    path = path//'/libmadmatrix'//mmb_libtag//'_'//model//'_'// &
         process_id//'_'//backend//'_'//fptype//tag//'.so'
  end function library_file

  subroutine open_library(path, library, get_meta, evaluate, reason)
    character(len=*), intent(in) :: path
    type(c_ptr), intent(out) :: library
    procedure(umami_get_meta_t), pointer, intent(out) :: get_meta
    procedure(umami_matrix_element_t), pointer, intent(out) :: evaluate
    character(len=:), allocatable, intent(out) :: reason
    type(c_funptr) :: symbol
    reason = ''
    library = c_dlopen(path//c_null_char, ior(rtld_now, mmb_rtld_local))
    if (.not. c_associated(library)) then
       reason = 'cannot load '//path//': '//c_string(c_dlerror())
       return
    end if
    symbol = library_symbol(path, library, 'umami_get_meta', reason)
    if (len(reason) > 0) return
    call c_f_procpointer(symbol, get_meta)
    symbol = library_symbol(path, library, 'umami_matrix_element', reason)
    if (len(reason) > 0) return
    call c_f_procpointer(symbol, evaluate)
  end subroutine open_library

  function library_symbol(path, library, name, reason) result(symbol)
    character(len=*), intent(in) :: path, name
    type(c_ptr), intent(in) :: library
    character(len=:), allocatable, intent(out) :: reason
    type(c_funptr) :: symbol
    reason = ''
    symbol = c_dlsym(library, name//c_null_char)
    if (.not. c_associated(symbol)) reason = 'no '//name//' in '//path
  end function library_symbol

  function new_instance(path, library, card, reason) result(handle)
    character(len=*), intent(in) :: path, card
    type(c_ptr), intent(in) :: library
    character(len=:), allocatable, intent(out) :: reason
    type(c_ptr) :: handle
    procedure(umami_initialize_t), pointer :: initialize
    type(c_funptr) :: symbol
    handle = c_null_ptr
    symbol = library_symbol(path, library, 'umami_initialize', reason)
    if (len(reason) > 0) return
    call c_f_procpointer(symbol, initialize)
    if (initialize(handle, card//c_null_char) /= umami_success .or. &
         .not. c_associated(handle)) &
         reason = 'UMAMI initialization failed for '//path//' with '//card
  end function new_instance

  logical function meta_int(lib, key, value)
    type(MMBornLibrary), intent(in) :: lib
    integer(c_int), intent(in) :: key
    integer, intent(out) :: value
    integer(c_int), target :: buffer
    buffer = 0
    meta_int = lib%get_meta(key, c_loc(buffer)) == umami_success
    value = buffer
  end function meta_int

  logical function same_int(lib, key, expected)
    type(MMBornLibrary), intent(in) :: lib
    integer(c_int), intent(in) :: key
    integer, intent(in) :: expected
    integer :: value
    same_int = meta_int(lib, key, value)
    if (same_int) same_int = value == expected
  end function same_int

  logical function same_ints(lib, key, expected)
    type(MMBornLibrary), intent(in) :: lib
    integer(c_int), intent(in) :: key
    integer, intent(in) :: expected(:)
    integer(c_int), allocatable, target :: buffer(:)
    same_ints = .true.
    if (size(expected) == 0) return
    allocate(buffer(size(expected)))
    buffer = -huge(1_c_int)
    same_ints = lib%get_meta(key, c_loc(buffer)) == umami_success
    if (same_ints) same_ints = all(buffer == expected)
  end function same_ints

  function meta_string(lib, key) result(string)
    type(MMBornLibrary), intent(in) :: lib
    integer(c_int), intent(in) :: key
    character(len=:), allocatable :: string
    type(c_ptr), target :: pointer
    pointer = c_null_ptr
    string = '?'
    if (lib%get_meta(key, c_loc(pointer)) /= umami_success) return
    string = c_string(pointer)
  end function meta_string

  function c_string(pointer) result(string)
    type(c_ptr), intent(in) :: pointer
    character(len=:), allocatable :: string
    character(kind=c_char), pointer :: chars(:)
    integer :: i, n
    if (.not. c_associated(pointer)) then
       string = ''
       return
    end if
    n = int(c_strlen(pointer))
    call c_f_pointer(pointer, chars, [n])
    allocate(character(len=n) :: string)
    do i = 1, n
       string(i:i) = chars(i)
    end do
  end function c_string

  function environment(name, default) result(value)
    character(len=*), intent(in) :: name, default
    character(len=:), allocatable :: value
    integer :: length, status
    call get_environment_variable(name, length=length, status=status)
    if (status /= 0 .or. length == 0) then
       value = default
       return
    end if
    allocate(character(len=length) :: value)
    call get_environment_variable(name, value)
    value = trim(adjustl(value))
    if (len(value) == 0) value = default
  end function environment

  ! The directory of this library (lib/ of the output)
  function support_directory() result(directory)
    character(len=:), allocatable :: directory
    type(DlInfo) :: info
    integer :: slash
    directory = '.'
    if (c_dladdr(c_funloc(mmb_anchor), info) == 0) return
    directory = c_string(info%fname)
    slash = index(directory, '/', back=.true.)
    if (slash == 0) then
       directory = '.'
    else
       directory = directory(1:slash-1)
    end if
  end function support_directory

end module mc_born_madmatrix

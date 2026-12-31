! The C++ virtual of a P directory of an mg7 output (Phase 3d, the bridge,
! dev/notes/nlo_madmatrix_virtual_phase3d.md): its MadMatrix library
! (PMM_B<n>_V, the nlo_virtual_manifest.json of the P directory) in place of
! MadLoop's virtual. The P directory's virtual_madmatrix.f gives MadLoop's
! entry points (SLOOPMATRIX(HEL)_THRES_FLAVOR and the others BinothLHA.f,
! check_poles.f and check_sudakov.f call), so that those files are those of
! a Fortran output, and calls this module with the constants of its
! nlo_virtual.inc. The P directory links it instead of libMadLoop.a
! (nlo_virtual.mk): an mg7 output has no MadLoop virtual (G7).
!
! A call is one call of umami_matrix_element (LoopUmami.h): MadLoop's
! SLOOPMATRIXHEL_THRES_FLAVOR with FORCE_STABILITY_CHECK, at the strong
! coupling G and the scale MU_R of the model's COMMON blocks when it is made
! (MadLoop's UV counterterms take the MU_R of the last UPDATE_AS_PARAM with
! UPDATELOOP, which BinothLHA.f makes just before), and at the strong coupling
! GOTHER at the extra scale of running.py of that UPDATE_AS_PARAM, to which the
! library evolves the parameters that running.py evolves, as the model's
! C_RUNNING does for MadLoop (mmv_set_running: the constants of their
! evolution), and at that extra scale itself, which the couplings of some
! models read (SMEFTatNLO_running's UV counterterms). The library finds the
! filter files and MadLoopParams.dat where MadLoop finds them
! (madloop_path), and its rescue library beside it. ANS(0, 1:) (the Born per
! squared order, which no caller reads) is zero.
!
! The library, its backend (MG7_NLO_BORN_BACKEND) and the parameter card are
! found as the Born libraries are (mc_born_madmatrix). One driving thread:
! the reductions of the library keep global state.
!
! The prefetch of a fixed-order cohort (Phase 3d, step 5): the record pass of
! the cohort (driver_mintFO.f, fo_virtual_prefetch_dispatch) asks for the
! virtual of each of its draws through BinothLHA.f, which virtual_madmatrix.f
! turns into requests (mmv_record). The first call of the integrand after
! them evaluates them all, in calls of the library with one threshold each,
! in the order of the record pass (one call for the page: the library makes
! its SIMD pages, its reductions one event at a time). The calls of the
! integrand then take the answer of the request with the same inputs, every
! bit of them (momenta, helicity, flavour, g, g', mu', mu_r, threshold); one without
! a match is evaluated alone. The library computes each event alone and in
! the order of the calls of the integrand, so the answers are the bytes of
! those without the prefetch. mmv_begin starts a cohort and counts the
! answers no call took.
module mc_virtual_madmatrix
  use iso_c_binding
  use mc_born_madmatrix, only: mmb_backend, mmb_card, mmb_library_file, mmb_open, &
       mmb_symbol, mmb_instance, mmb_c_string, umami_get_meta_t, umami_matrix_element_t, &
       umami_set_parameter_t
  implicit none
  private

  ! UMAMI 1.6 (madspace/include/madspace/umami.h), checked by
  ! tests/unit_tests/iolibs/test_nlo_real_offload_contract.py
  integer(c_int), parameter :: umami_success = 0
  integer(c_int), parameter :: umami_major = 1, umami_minor = 6
  integer(c_int), parameter :: meta_particle_count = 1, meta_abi_major_version = 6, &
       meta_abi_minor_version = 7, meta_process_fingerprint = 8, meta_squared_order_count = 9, &
       meta_squared_order_powers = 10, meta_coupling_names = 11, meta_loop_scheme = 15, &
       meta_squared_order_selected = 17
  integer(c_int), parameter :: in_momenta = 0, in_flavor_index = 2, in_helicity_index = 6, &
       in_scale = 12, in_g_strong = 17, in_g_strong_extra_scale = 21, in_extra_scale = 22
  integer(c_int), parameter :: out_matrix_element = 0, out_loop = 17, out_loop_accuracy = 29, &
       out_loop_return_code = 30

  abstract interface
     function set_paths_t(handle, params, filters, rescue) bind(C) result(status)
       import :: c_int, c_ptr
       type(c_ptr), value :: handle, params, filters, rescue
       integer(c_int) :: status
     end function set_paths_t
     function error_t(handle) bind(C) result(message)
       import :: c_ptr
       type(c_ptr), value :: handle
       type(c_ptr) :: message
     end function error_t
  end interface

  ! 0 not loaded, 1 ready
  integer, save :: status = 0
  character(len=:), allocatable, save :: path
  type(c_ptr), save :: library = c_null_ptr, handle = c_null_ptr
  procedure(umami_get_meta_t), pointer, save :: get_meta => null()
  procedure(umami_matrix_element_t), pointer, save :: evaluate => null()
  procedure(umami_set_parameter_t), pointer, save :: set_parameter => null()
  procedure(error_t), pointer, save :: last_error => null()
  ! the particles, squared orders of the loop and of the Born, split orders;
  ! the powers (split order, squared order) and the chosen squared orders
  integer, save :: npar = 0, nsqso = 0, nsqso_born = 0, nsplit = 0
  integer, allocatable, save :: powers(:,:)
  logical, allocatable, save :: selected(:)
  ! PREC_ASKED of the last call; the options of MadLoop's initialisation
  ! (-1 not set, 0 false, 1 true), which the library reads at its first
  ! evaluation
  real(8), save :: threshold = 0d0
  logical, save :: threshold_set = .false., evaluated = .false.
  integer, save :: forbid_double_check = -1, collier_uv = -1, collier_ir = -1
  integer, save :: last_code = 0
  ! The requests of the cohort (mmv_record), the first ndispatched of them
  ! evaluated, and their answers; used once taken by a call
  integer, save :: nrequests = 0, ndispatched = 0, next_request = 1
  real(8), allocatable, save :: req_p(:,:,:)            ! (0:3, npar, request)
  integer, allocatable, save :: req_hel(:), req_flavour(:), req_code(:)
  real(8), allocatable, save :: req_g(:), req_gx(:), req_mux(:), req_mu(:), req_prec(:), req_born(:)
  real(8), allocatable, save :: req_loop(:,:,:)         ! (nsqso, 3, request)
  real(8), allocatable, save :: req_accuracy(:,:)       ! (0:nsqso, request)
  logical, allocatable, save :: req_used(:)
  integer(8), save :: n_recorded = 0, n_served = 0, n_alone = 0, n_unused = 0, n_batches = 0
  ! CPU seconds in the library (batched and alone), for its share of a run
  real(8), save :: t_library = 0d0

  public :: mmv_load, mmv_evaluate, mmv_option, mmv_nsqso, mmv_answer_dimension, &
       mmv_lanes, mmv_power, mmv_code_library, mmv_record, mmv_begin, mmv_report, mmv_set_running

contains

  ! The library of the P directory, once: process_id its PMM_B<n>_V, model
  ! its model, fingerprint and split_orders (comma-separated) those of its
  ! nlo_virtual_manifest.json, born_squared_orders MadLoop's NSQSO_BORN,
  ! filter_prefix MadLoop's PROC_PREFIX
  subroutine mmv_load(process_id, model, fingerprint, split_orders, born_squared_orders, &
       filter_prefix)
    character(len=*), intent(in) :: process_id, model, fingerprint, split_orders, filter_prefix
    integer, intent(in) :: born_squared_orders
    character(len=:), allocatable :: backend, card, reason, resources
    character(kind=c_char, len=:), allocatable, target :: params, filters
    procedure(set_paths_t), pointer :: set_paths
    type(c_funptr) :: symbol
    integer(c_int), allocatable, target :: buffer(:)
    logical(c_bool), allocatable, target :: flags(:)
    integer :: value
    if (status == 1) return
    backend = mmb_backend(reason)
    if (len(reason) > 0) call fail(reason)
    card = mmb_card(reason)
    if (len(reason) > 0) call fail(reason)
    path = mmb_library_file(model, process_id, backend, 'd', '')
    call mmb_open(path, library, get_meta, evaluate, reason)
    if (len(reason) > 0) call fail(reason)
    if (.not. meta_int(meta_abi_major_version, value) .or. value /= umami_major) &
         call fail(path//': UMAMI major version')
    if (.not. meta_int(meta_abi_minor_version, value) .or. value < umami_minor) &
         call fail(path//': UMAMI minor version below 6')
    if (meta_string(meta_process_fingerprint) /= fingerprint) &
         call fail(path//' is not the virtual of this output (process fingerprint)')
    if (meta_string(meta_coupling_names) /= split_orders) &
         call fail(path//': split orders '//meta_string(meta_coupling_names)//', not '//split_orders)
    if (meta_string(meta_loop_scheme) /= 'CDR') &
         call fail(path//': the loop is not in CDR')
    if (.not. meta_int(meta_particle_count, npar) .or. &
         .not. meta_int(meta_squared_order_count, nsqso)) call fail(path//': dimensions')
    nsplit = 0
    if (len(split_orders) > 0) nsplit = count([(split_orders(value:value) == ',', &
         value = 1, len(split_orders))]) + 1
    allocate(buffer(max(1, nsplit*nsqso)), flags(max(1, nsqso)))
    if (get_meta(meta_squared_order_powers, c_loc(buffer)) /= umami_success .or. &
         get_meta(meta_squared_order_selected, c_loc(flags)) /= umami_success) &
         call fail(path//': squared orders')
    ! UMAMI's powers are split-order-major: power of order j in squared order i
    ! at (i - 1) + nsqso*(j - 1), so (nsqso, nsplit) in Fortran order
    powers = transpose(reshape(buffer(1:nsplit*nsqso), [nsqso, nsplit]))
    selected = logical(flags(1:nsqso))
    nsqso_born = born_squared_orders
    symbol = mmb_symbol(path, library, 'umami_set_parameter', reason)
    if (len(reason) > 0) call fail(reason)
    call c_f_procpointer(symbol, set_parameter)
    symbol = mmb_symbol(path, library, 'madmatrix_loop_error', reason)
    if (len(reason) > 0) call fail(reason)
    call c_f_procpointer(symbol, last_error)
    symbol = mmb_symbol(path, library, 'madmatrix_loop_set_paths', reason)
    if (len(reason) > 0) call fail(reason)
    call c_f_procpointer(symbol, set_paths)
    handle = mmb_instance(path, library, card, reason)
    if (len(reason) > 0) call fail(reason)
    resources = madloop_path()
    params = resources//'MadLoopParams.dat'//c_null_char
    filters = resources//filter_prefix//c_null_char
    if (set_paths(handle, c_loc(params), c_loc(filters), c_null_ptr) /= umami_success) &
         call fail(path//': cannot set the paths of MadLoop5_resources')
    status = 1
    call apply('umami:loop_forbid_helicity_double_check', forbid_double_check)
    call apply('umami:loop_collier_uv_poles', collier_uv)
    call apply('umami:loop_collier_ir_poles', collier_ir)
    write(*,'(4a)') 'MG7 NLO virtual: ', process_id, ' uses ', path
  end subroutine mmv_load

  ! MadLoop's SLOOPMATRIXHEL_THRES_FLAVOR(P, HEL, FLAV_IDX, ANS, PREC_ASKED,
  ! PREC_FOUND, RET_CODE): hel = -1 sums the helicities (virtual_madmatrix.f
  ! gives MadLoop's USERHEL); gx the strong coupling at the extra scale of
  ! running.py (MadFKS's GOTHER, 0 without running), mux that extra scale (the
  ! model's, 0 when the couplings do not read it)
  subroutine mmv_evaluate(p, hel, flavour, g, gx, mux, mu_r, prec_asked, ans, prec_found, ret_code)
    real(8), intent(in) :: p(0:3,*), g, gx, mux, mu_r, prec_asked
    integer, intent(in) :: hel, flavour
    real(8), intent(out) :: ans(0:3,0:*), prec_found(0:*)
    integer, intent(out) :: ret_code
    real(c_double), allocatable, target :: momenta(:,:), loop(:,:), accuracy(:)
    real(c_double), target :: born, scale, g_strong, g_extra, extra_scale
    integer(c_int), target :: row, helicity, code
    integer(c_int) :: input_keys(7), output_keys(4)
    type(c_ptr) :: inputs(7), outputs(4)
    integer(c_size_t) :: ninputs
    integer :: i, k, j
    real(8) :: t0, t1
    if (status /= 1) call fail('the virtual is called before it is loaded')
    if (ndispatched < nrequests) call dispatch()
    if (nrequests > 0) then
       j = find(p, hel, flavour, g, gx, mux, mu_r, prec_asked)
       if (j > 0) then
          req_used(j) = .true.
          n_served = n_served + 1
          call answer(req_born(j), req_loop(:,:,j), req_accuracy(:,j), req_code(j), ans, &
               prec_found, ret_code)
          return
       end if
    end if
    n_alone = n_alone + 1
    call set_threshold(prec_asked)
    allocate(momenta(npar, 0:3), loop(nsqso, 3), accuracy(0:nsqso))
    do i = 1, npar
       momenta(i, :) = p(:, i)
    end do
    row = flavour - 1
    scale = mu_r
    g_strong = g
    g_extra = gx
    extra_scale = mux
    input_keys(1:6) = [in_momenta, in_flavor_index, in_scale, in_g_strong, in_g_strong_extra_scale, &
         in_extra_scale]
    inputs(1:6) = [c_loc(momenta), c_loc(row), c_loc(scale), c_loc(g_strong), c_loc(g_extra), &
         c_loc(extra_scale)]
    ninputs = 6
    if (hel /= -1) then
       helicity = hel - 1
       input_keys(7) = in_helicity_index
       inputs(7) = c_loc(helicity)
       ninputs = 7
    end if
    output_keys = [out_matrix_element, out_loop, out_loop_accuracy, out_loop_return_code]
    outputs = [c_loc(born), c_loc(loop), c_loc(accuracy), c_loc(code)]
    call cpu_time(t0)
    if (evaluate(handle, 1_c_size_t, 1_c_size_t, 0_c_size_t, ninputs, input_keys, inputs, &
         4_c_size_t, output_keys, outputs) /= umami_success) &
         call fail('the evaluation failed: '//mmb_c_string(last_error(handle)))
    call cpu_time(t1)
    t_library = t_library + (t1 - t0)
    evaluated = .true.
    call answer(born, loop, accuracy, code, ans, prec_found, ret_code)
  end subroutine mmv_evaluate

  ! MadLoop's ANS, PREC_FOUND and RET_CODE from the outputs of one event
  subroutine answer(born, loop, accuracy, code, ans, prec_found, ret_code)
    real(8), intent(in) :: born, loop(:,:), accuracy(0:)
    integer, intent(in) :: code
    real(8), intent(out) :: ans(0:3,0:*), prec_found(0:*)
    integer, intent(out) :: ret_code
    integer :: i, k
    ans(:, 0:max(nsqso, nsqso_born)) = 0d0
    ans(0, 0) = born
    do k = 1, 3
       do i = 1, nsqso
          ans(k, i) = loop(i, k)
          if (selected(i)) ans(k, 0) = ans(k, 0) + loop(i, k)
       end do
    end do
    prec_found(0:nsqso) = accuracy(0:nsqso)
    ret_code = code
    last_code = code
  end subroutine answer

  ! umami:loop_threshold, MadLoop's PREC_ASKED, when it changes
  subroutine set_threshold(prec_asked)
    real(8), intent(in) :: prec_asked
    if (threshold_set .and. prec_asked == threshold) return
    if (set_parameter(handle, 'umami:loop_threshold'//c_null_char, prec_asked, 0d0) &
         /= umami_success) call fail('umami:loop_threshold')
    threshold = prec_asked
    threshold_set = .true.
  end subroutine set_threshold

  ! The constants of the evolution of the parameters that running.py evolves
  ! (LoopUmami.h), as the Born and real libraries take them: the number of
  ! flavours of beta0, and the strong coupling g0(k) at the scale of the k-th
  ! param card block of blocks (comma-separated, nlo_virtual.inc)
  subroutine mmv_set_running(flavours, g0, blocks)
    real(8), intent(in) :: flavours, g0(*)
    character(len=*), intent(in) :: blocks
    integer :: first, last, k
    if (status /= 1) call fail('the running is set before the virtual is loaded')
    if (set_parameter(handle, 'umami:running_flavours'//c_null_char, flavours, 0d0) &
         /= umami_success) call fail('umami:running_flavours')
    first = 1
    k = 0
    do while (first <= len(blocks))
       last = index(blocks(first:), ',')
       if (last == 0) then
          last = len(blocks)
       else
          last = first + last - 2
       end if
       k = k + 1
       if (set_parameter(handle, 'umami:running_g0:'//blocks(first:last)//c_null_char, &
            g0(k), 0d0) /= umami_success) call fail('umami:running_g0:'//blocks(first:last))
       first = last + 2
    end do
  end subroutine mmv_set_running

  ! A cohort begins: the answers of the last that no call took are counted
  subroutine mmv_begin()
    if (nrequests > 0) n_unused = n_unused + count(.not. req_used(:nrequests))
    nrequests = 0
    ndispatched = 0
    next_request = 1
  end subroutine mmv_begin

  ! A request of the record pass: SLOOPMATRIXHEL_THRES_FLAVOR's inputs
  subroutine mmv_record(p, hel, flavour, g, gx, mux, mu_r, prec_asked)
    real(8), intent(in) :: p(0:3,*), g, gx, mux, mu_r, prec_asked
    integer, intent(in) :: hel, flavour
    integer :: n
    if (status /= 1) call fail('the virtual is recorded before it is loaded')
    if (ndispatched > 0) call fail('a request recorded after its cohort was evaluated')
    n = nrequests + 1
    call reserve(n)
    req_p(:, :, n) = p(0:3, 1:npar)
    req_hel(n) = hel
    req_flavour(n) = flavour
    req_g(n) = g
    req_gx(n) = gx
    req_mux(n) = mux
    req_mu(n) = mu_r
    req_prec(n) = prec_asked
    req_used(n) = .false.
    nrequests = n
    n_recorded = n_recorded + 1
  end subroutine mmv_record

  ! The requests of the cohort, in calls of the library with one threshold
  ! each (one for a whole cohort in a run: PrecisionVirtualAtRunTime)
  subroutine dispatch()
    integer :: first, last
    first = ndispatched + 1
    do while (first <= nrequests)
       last = first
       do while (last < nrequests)
          if (req_prec(last + 1) /= req_prec(first)) exit
          last = last + 1
       end do
       call evaluate_requests(first, last)
       first = last + 1
    end do
    ndispatched = nrequests
  end subroutine dispatch

  subroutine evaluate_requests(first, last)
    integer, intent(in) :: first, last
    real(c_double), allocatable, target :: momenta(:,:,:), scale(:), g_strong(:), g_extra(:), &
         extra_scale(:), born(:), loop(:,:,:), accuracy(:,:)
    integer(c_int), allocatable, target :: row(:), helicity(:), code(:)
    integer(c_int) :: input_keys(7), output_keys(4)
    type(c_ptr) :: inputs(7), outputs(4)
    integer :: m, e, i, j
    real(8) :: t0, t1
    m = last - first + 1
    call set_threshold(req_prec(first))
    allocate(momenta(m, npar, 0:3), scale(m), g_strong(m), g_extra(m), extra_scale(m), born(m), &
         loop(m, nsqso, 3), accuracy(m, 0:nsqso), row(m), helicity(m), code(m))
    do e = 1, m
       j = first + e - 1
       do i = 1, npar
          momenta(e, i, :) = req_p(:, i, j)
       end do
       row(e) = req_flavour(j) - 1
       scale(e) = req_mu(j)
       g_strong(e) = req_g(j)
       g_extra(e) = req_gx(j)
       extra_scale(e) = req_mux(j)
       ! a negative index sums the helicities, as a call without one
       helicity(e) = merge(-1, req_hel(j) - 1, req_hel(j) == -1)
    end do
    input_keys = [in_momenta, in_flavor_index, in_scale, in_g_strong, in_g_strong_extra_scale, &
         in_extra_scale, in_helicity_index]
    inputs = [c_loc(momenta), c_loc(row), c_loc(scale), c_loc(g_strong), c_loc(g_extra), &
         c_loc(extra_scale), c_loc(helicity)]
    output_keys = [out_matrix_element, out_loop, out_loop_accuracy, out_loop_return_code]
    outputs = [c_loc(born), c_loc(loop), c_loc(accuracy), c_loc(code)]
    call cpu_time(t0)
    if (evaluate(handle, int(m, c_size_t), int(m, c_size_t), 0_c_size_t, 7_c_size_t, input_keys, &
         inputs, 4_c_size_t, output_keys, outputs) /= umami_success) &
         call fail('the evaluation of a cohort failed: '//mmb_c_string(last_error(handle)))
    call cpu_time(t1)
    t_library = t_library + (t1 - t0)
    evaluated = .true.
    n_batches = n_batches + 1
    do e = 1, m
       j = first + e - 1
       req_born(j) = born(e)
       req_loop(:, :, j) = loop(e, :, :)
       req_accuracy(:, j) = accuracy(e, :)
       req_code(j) = code(e)
    end do
  end subroutine evaluate_requests

  ! The unused request with these inputs (0: none), from the one after the
  ! last taken: the integrand asks in the order of the record pass
  integer function find(p, hel, flavour, g, gx, mux, mu_r, prec_asked)
    real(8), intent(in) :: p(0:3,*), g, gx, mux, mu_r, prec_asked
    integer, intent(in) :: hel, flavour
    integer :: k, j
    find = 0
    do k = 0, nrequests - 1
       j = mod(next_request - 1 + k, nrequests) + 1
       if (req_used(j)) cycle
       if (req_hel(j) /= hel .or. req_flavour(j) /= flavour) cycle
       if (.not. same(req_g(j), g) .or. .not. same(req_gx(j), gx) .or. .not. same(req_mux(j), mux) .or. &
            .not. same(req_mu(j), mu_r) .or. .not. same(req_prec(j), prec_asked)) cycle
       if (.not. all(same_bits(req_p(:, :, j), p(0:3, 1:npar)))) cycle
       find = j
       next_request = mod(j, nrequests) + 1
       return
    end do
  end function find

  elemental logical function same_bits(a, b)
    real(8), intent(in) :: a, b
    same_bits = transfer(a, 0_8) == transfer(b, 0_8)
  end function same_bits

  logical function same(a, b)
    real(8), intent(in) :: a, b
    same = same_bits(a, b)
  end function same

  ! Room for n requests
  subroutine reserve(n)
    integer, intent(in) :: n
    integer :: capacity
    real(8), allocatable :: p3(:,:,:), l3(:,:,:), a2(:,:), r1(:)
    integer, allocatable :: i1(:)
    logical, allocatable :: u1(:)
    capacity = 0
    if (allocated(req_hel)) capacity = size(req_hel)
    if (n <= capacity) return
    capacity = max(64, 2*capacity, n)
    if (.not. allocated(req_hel)) then
       allocate(req_p(0:3, npar, capacity), req_hel(capacity), req_flavour(capacity), &
            req_code(capacity), req_g(capacity), req_gx(capacity), req_mux(capacity), req_mu(capacity), &
            req_prec(capacity), &
            req_born(capacity), req_loop(nsqso, 3, capacity), req_accuracy(0:nsqso, capacity), &
            req_used(capacity))
       return
    end if
    allocate(p3(0:3, npar, capacity)); p3(:, :, :nrequests) = req_p(:, :, :nrequests)
    call move_alloc(p3, req_p)
    allocate(l3(nsqso, 3, capacity)); l3(:, :, :nrequests) = req_loop(:, :, :nrequests)
    call move_alloc(l3, req_loop)
    allocate(a2(0:nsqso, capacity)); a2(:, :nrequests) = req_accuracy(:, :nrequests)
    call move_alloc(a2, req_accuracy)
    allocate(u1(capacity)); u1(:nrequests) = req_used(:nrequests); call move_alloc(u1, req_used)
    allocate(i1(capacity)); i1(:nrequests) = req_hel(:nrequests); call move_alloc(i1, req_hel)
    allocate(i1(capacity)); i1(:nrequests) = req_flavour(:nrequests); call move_alloc(i1, req_flavour)
    allocate(i1(capacity)); i1(:nrequests) = req_code(:nrequests); call move_alloc(i1, req_code)
    allocate(r1(capacity)); r1(:nrequests) = req_g(:nrequests); call move_alloc(r1, req_g)
    allocate(r1(capacity)); r1(:nrequests) = req_gx(:nrequests); call move_alloc(r1, req_gx)
    allocate(r1(capacity)); r1(:nrequests) = req_mux(:nrequests); call move_alloc(r1, req_mux)
    allocate(r1(capacity)); r1(:nrequests) = req_mu(:nrequests); call move_alloc(r1, req_mu)
    allocate(r1(capacity)); r1(:nrequests) = req_prec(:nrequests); call move_alloc(r1, req_prec)
    allocate(r1(capacity)); r1(:nrequests) = req_born(:nrequests); call move_alloc(r1, req_born)
  end subroutine reserve

  ! The counters of the prefetch, at the end of the run (nothing without it),
  ! and the CPU seconds of the library against those of the whole job
  subroutine mmv_report()
    real(8) :: t_job
    if (nrequests > 0) n_unused = n_unused + count(.not. req_used(:nrequests))
    nrequests = 0
    ndispatched = 0
    if (n_recorded == 0 .and. n_alone == 0) return
    call cpu_time(t_job)
    write(*,'(a,5(a,i0),2(a,f0.3))') 'MG7 NLO virtual prefetch:', ' recorded ', n_recorded, &
         ', taken ', n_served, ', unused ', n_unused, ', evaluated alone ', n_alone, &
         ', library calls ', n_batches, ', library CPU s ', t_library, ' of ', t_job
  end subroutine mmv_report

  ! FORCE_STABILITY_CHECK, SET_FORBID_HEL_DOUBLECHECK,
  ! COLLIER_COMPUTE_UV_POLES and COLLIER_COMPUTE_IR_POLES: what MadLoop reads
  ! at its initialisation the library reads at its first evaluation
  subroutine mmv_option(name, on)
    character(len=*), intent(in) :: name
    logical, intent(in) :: on
    integer :: value
    value = merge(1, 0, on)
    select case (name)
    case ('force_stability_check')
       ! the only mode of the C++ virtual (UMAMI and BinothLHA.f's)
       if (.not. on) call fail('FORCE_STABILITY_CHECK(.FALSE.): the C++ virtual always checks')
    case ('forbid_helicity_double_check')
       call keep('umami:loop_forbid_helicity_double_check', forbid_double_check, value)
    case ('collier_uv_poles')
       call keep('umami:loop_collier_uv_poles', collier_uv, value)
    case ('collier_ir_poles')
       call keep('umami:loop_collier_ir_poles', collier_ir, value)
    case default
       call fail('unknown option '//name)
    end select
  end subroutine mmv_option

  ! The events of a page of the library (LoopKernelPage.h, pageLanes): the
  ! doubles of a vector of its backend. Any events can share a page, each
  ! lane has its own flavour, helicity and couplings.
  integer function mmv_lanes()
    character(len=:), allocatable :: reason
    select case (mmb_backend(reason))
    case ('simd_128')
       mmv_lanes = 2
    case ('simd_256', 'avx512y')
       mmv_lanes = 4
    case ('simd_512')
       mmv_lanes = 8
    case default
       mmv_lanes = 1
    end select
  end function mmv_lanes

  integer function mmv_nsqso()
    mmv_nsqso = nsqso
  end function mmv_nsqso

  ! MadLoop's ANS_DIMENSION
  integer function mmv_answer_dimension()
    mmv_answer_dimension = max(nsqso, nsqso_born)
  end function mmv_answer_dimension

  ! GETORDPOWFROMINDEX_ML5(order, squared_order)
  integer function mmv_power(order, squared_order)
    integer, intent(in) :: order, squared_order
    if (order < 1 .or. order > nsplit .or. squared_order < 1 .or. squared_order > nsqso) &
         call fail('GETORDPOWFROMINDEX_ML5 out of range')
    mmv_power = powers(order, squared_order)
  end function mmv_power

  ! ML_GET_RET_CODE_LIBRARY: MadLoop's MLReductionLib behind the U digit of
  ! the last return code (SET_RET_CODE_U), 0 for an unstable point. The C++
  ! virtual has no IREGI: a U of 3 is TIRust.
  integer function mmv_code_library()
    integer :: u
    u = mod(last_code, 10)
    select case (u)
    case (2)
       mmv_code_library = 8
    case (3)
       mmv_code_library = 9
    case (8)
       mmv_code_library = 6
    case (9)
       mmv_code_library = 1
    case default
       mmv_code_library = u
    end select
  end function mmv_code_library

  ! An option set before the library reads it, or the same again
  subroutine keep(name, option, value)
    character(len=*), intent(in) :: name
    integer, intent(inout) :: option
    integer, intent(in) :: value
    if (option == value) return
    if (evaluated) call fail(name//' changed after the first evaluation, which reads it')
    option = value
    call apply(name, option)
  end subroutine keep

  subroutine apply(name, option)
    character(len=*), intent(in) :: name
    integer, intent(in) :: option
    if (status /= 1 .or. option < 0) return
    if (set_parameter(handle, name//c_null_char, dble(option), 0d0) /= umami_success) &
         call fail('cannot set '//name)
  end subroutine apply

  ! Where MadLoop finds MadLoop5_resources (SETMADLOOPPATH, 'auto'): ./,
  ! ./MadLoop5_resources/, ../MadLoop5_resources/, then the same beside the
  ! executable
  function madloop_path() result(resources)
    character(len=:), allocatable :: resources
    character(len=4096) :: executable
    character(len=:), allocatable :: candidates(:)
    integer :: i, slash
    logical :: exists
    call get_command_argument(0, executable)
    slash = index(executable, '/', back=.true.)
    allocate(character(len=4096) :: candidates(6))
    candidates = [character(len=4096) :: './', './MadLoop5_resources/', &
         '../MadLoop5_resources/', executable(1:slash), &
         executable(1:slash)//'/MadLoop5_resources/', &
         executable(1:slash)//'/../MadLoop5_resources/']
    do i = 1, size(candidates)
       inquire(file=trim(candidates(i))//'MadLoopParams.dat', exist=exists)
       if (exists) then
          resources = trim(candidates(i))
          return
       end if
    end do
    call fail('MadLoopParams.dat is not in ./, ./MadLoop5_resources/, '// &
         '../MadLoop5_resources/ or beside the executable')
  end function madloop_path

  logical function meta_int(key, value)
    integer(c_int), intent(in) :: key
    integer, intent(out) :: value
    integer(c_int), target :: buffer
    buffer = 0
    meta_int = get_meta(key, c_loc(buffer)) == umami_success
    value = buffer
  end function meta_int

  function meta_string(key) result(string)
    integer(c_int), intent(in) :: key
    character(len=:), allocatable :: string
    type(c_ptr), target :: pointer
    pointer = c_null_ptr
    string = '?'
    if (get_meta(key, c_loc(pointer)) /= umami_success) return
    string = mmb_c_string(pointer)
  end function meta_string

  ! The run stops: an mg7 output evaluates its virtual with its library
  subroutine fail(reason)
    character(len=*), intent(in) :: reason
    write(*,'(3a)') 'MG7 NLO virtual: the MadMatrix library cannot serve the run: ', reason, &
         '. An "output mcatnlo_fortran" has MadLoop''s virtual.'
    error stop 1
  end subroutine fail

end module mc_virtual_madmatrix

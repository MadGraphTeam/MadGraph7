! ISO C interface to the pinned NinjaRS bridge. No compiler-specific quad ABI.
! res(0) contains the complete finite result. r1 is an engine-basis diagnostic;
! the generic engine (MP and selected-pole DP) may use a different rational/CC split.
! Optional pole_mode: 0 combined (default), 1 UV, 2 IR, 3 neither.
! Optional direction of a batch: 0 none (default), 1 or 2 (ninjars.h).
module mninjars
  use, intrinsic :: iso_c_binding
  implicit none
  private
  integer, parameter, public :: KI_NRS = c_double
  integer, parameter, public :: KI_QNRS = selected_real_kind(33,4931)
  integer, parameter, public :: NINJARS_SUCCESS = 0
  integer, parameter, public :: NINJARS_UNSTABLE_KINEMATICS = 1
  integer, parameter, public :: NINJARS_ERROR = 2
  integer, parameter, public :: NINJARS_POLES_BOTH = 0
  integer, parameter, public :: NINJARS_POLES_UV = 1
  integer, parameter, public :: NINJARS_POLES_IR = 2
  integer, parameter, public :: NINJARS_POLES_NONE = 3
  integer, parameter :: record_size = 64
  type(c_ptr), save :: context = c_null_ptr
  public :: ninjars_tensor_evaluate_compensated, ninjars_tensor_evaluate_lanes
  public :: ninjars_tensor_evaluate, ninjars_error_message, ninjars_finalize

  interface ninjars_tensor_evaluate
    module procedure tensor_dp, tensor_mp
  end interface
  interface
    function create_context(version,handle) bind(C,name="ninjars_context_create") result(status)
      import
      integer(c_int), value :: version
      type(c_ptr), intent(out) :: handle
      integer(c_int) :: status
    end function
    function destroy_context(handle) bind(C,name="ninjars_context_destroy") result(status)
      import
      type(c_ptr), value :: handle
      integer(c_int) :: status
    end function
    function evaluate_dp(handle,n,r,count,coeff,s,slen,p,plen,m,mlen,mu2,res,reslen,r1,r1len,pole_mode) &
        bind(C,name="ninjars_evaluate_dp_with_poles") result(status)
      import
      type(c_ptr), value :: handle
      integer(c_int), value :: n,r,pole_mode
      integer(c_size_t), value :: count,slen,plen,mlen,reslen,r1len
      complex(c_double_complex), intent(in) :: coeff(*),m(*)
      real(c_double), intent(in) :: s(*),p(*)
      real(c_double), value :: mu2
      complex(c_double_complex), intent(out) :: res(*),r1
      integer(c_int) :: status
    end function
    function evaluate_dp_compensated(handle,n,r,count,coeff,s,slen,p,plen,m,mlen,mu2,res,reslen,r1,r1len,pole_mode) &
        bind(C,name="ninjars_evaluate_dp_compensated_with_poles") result(status)
      import
      type(c_ptr), value :: handle
      integer(c_int), value :: n,r,pole_mode
      integer(c_size_t), value :: count,slen,plen,mlen,reslen,r1len
      complex(c_double_complex), intent(in) :: coeff(*),m(*)
      real(c_double), intent(in) :: s(*),p(*)
      real(c_double), value :: mu2
      complex(c_double_complex), intent(out) :: res(*),r1
      integer(c_int) :: status
    end function
    function evaluate_dp_batch(handle,n,r,lanes,count,coeff,s,slen,p,plen,m,mlen,mu2,res,reslen,r1,r1len, &
                               statuses,pole_mode,direction) bind(C,name="ninjars_evaluate_dp_batch") result(status)
      import
      type(c_ptr), value :: handle
      integer(c_int), value :: n,r,pole_mode,direction
      integer(c_size_t), value :: lanes,count,slen,plen,mlen,reslen,r1len
      complex(c_double_complex), intent(in) :: coeff(*),m(*)
      real(c_double), intent(in) :: s(*),p(*),mu2(*)
      complex(c_double_complex), intent(inout) :: res(*),r1(*)
      integer(c_int), intent(inout) :: statuses(*)
      integer(c_int) :: status
    end function
    function evaluate_mp(handle,n,r,count,coeff,clen,s,slen,p,plen,m,mlen,mu2,scalelen,res,reslen,pole_mode) &
        bind(C,name="ninjars_evaluate_mp_with_poles") result(status)
      import
      type(c_ptr), value :: handle
      integer(c_int), value :: n,r,pole_mode
      integer(c_size_t), value :: count,clen,slen,plen,mlen,scalelen,reslen
      character(c_char), intent(in) :: coeff(*),s(*),p(*),m(*),mu2(*)
      character(c_char), intent(out) :: res(*)
      integer(c_int) :: status
    end function
    function last_error(message,capacity) bind(C,name="ninjars_last_error") result(required)
      import
      character(c_char), intent(out) :: message(*)
      integer(c_size_t), value :: capacity
      integer(c_size_t) :: required
    end function
  end interface
contains
  subroutine ensure_context(status)
    integer, intent(out) :: status
    status = NINJARS_SUCCESS
    if (.not.c_associated(context)) status = create_context(6_c_int,context)
  end subroutine

  subroutine ninjars_finalize(status)
    integer, intent(out), optional :: status
    integer :: result
    result = destroy_context(context)
    if (result == NINJARS_SUCCESS) context = c_null_ptr
    if (present(status)) status = result
  end subroutine

  pure integer function coefficient_count(rank) result(count)
    integer, intent(in) :: rank
    count = (rank+1)*(rank+2)*(rank+3)*(rank+4)/24
  end function

  subroutine tensor_dp(coeff,n,rank,s,p,m,mu2,res,r1,status,pole_mode)
    integer, intent(in) :: n,rank
    complex(KI_NRS), intent(in) :: coeff(coefficient_count(rank)),m(n)
    real(KI_NRS), intent(in) :: s(n,n),p(0:3,n),mu2
    complex(KI_NRS), intent(out) :: res(0:2),r1
    integer, intent(out) :: status
    integer, intent(in), optional :: pole_mode
    integer(c_int) :: selected_poles
    res = cmplx(0,0,kind=KI_NRS)
    r1 = cmplx(0,0,kind=KI_NRS)
    selected_poles = 0_c_int
    if (present(pole_mode)) selected_poles = int(pole_mode,c_int)
    call ensure_context(status)
    if (status /= NINJARS_SUCCESS) return
    status = evaluate_dp(context,int(n,c_int),int(rank,c_int), &
                         int(coefficient_count(rank),c_size_t),coeff, &
                         s,size(s,kind=c_size_t),p,size(p,kind=c_size_t), &
                         m,size(m,kind=c_size_t),mu2,res,3_c_size_t,r1,1_c_size_t,selected_poles)
  end subroutine

  ! ninjars_tensor_evaluate in double precision for lanes numerators with the same
  ! n and rank, each with its own kinematics, masses and scale: the last dimension
  ! of every argument. Each lane has the results and status of a call of its own.
  ! (Until ABI 5 ninjars_tensor_evaluate_batch, without direction: an object compiled
  ! for that one must not link with this library.)
  subroutine ninjars_tensor_evaluate_lanes(coeff,n,rank,lanes,s,p,m,mu2,res,r1,statuses,pole_mode,direction)
    integer, intent(in) :: n,rank,lanes
    complex(KI_NRS), intent(in) :: coeff(coefficient_count(rank),lanes),m(n,lanes)
    real(KI_NRS), intent(in) :: s(n,n,lanes),p(0:3,n,lanes),mu2(lanes)
    complex(KI_NRS), intent(out) :: res(0:2,lanes),r1(lanes)
    integer(c_int), intent(out) :: statuses(lanes)
    integer, intent(in), optional :: pole_mode,direction
    integer(c_int) :: selected_poles,loop_direction
    integer :: status
    res = cmplx(0,0,kind=KI_NRS)
    r1 = cmplx(0,0,kind=KI_NRS)
    statuses = NINJARS_ERROR
    loop_direction = 0_c_int
    if (present(direction)) loop_direction = int(direction,c_int)
    selected_poles = 0_c_int
    if (present(pole_mode)) selected_poles = int(pole_mode,c_int)
    call ensure_context(status)
    if (status /= NINJARS_SUCCESS) return
    status = evaluate_dp_batch(context,int(n,c_int),int(rank,c_int),int(lanes,c_size_t), &
                         size(coeff,kind=c_size_t),coeff,s,size(s,kind=c_size_t),p,size(p,kind=c_size_t), &
                         m,size(m,kind=c_size_t),mu2,res,size(res,kind=c_size_t),r1,size(r1,kind=c_size_t), &
                         statuses,selected_poles,loop_direction)
  end subroutine

  subroutine ninjars_tensor_evaluate_compensated(coeff,n,rank,s,p,m,mu2,res,r1,status,pole_mode)
    integer, intent(in) :: n,rank
    complex(KI_NRS), intent(in) :: coeff(coefficient_count(rank)),m(n)
    real(KI_NRS), intent(in) :: s(n,n),p(0:3,n),mu2
    complex(KI_NRS), intent(out) :: res(0:2),r1
    integer, intent(out) :: status
    integer, intent(in), optional :: pole_mode
    integer(c_int) :: selected_poles
    res = cmplx(0,0,kind=KI_NRS)
    r1 = cmplx(0,0,kind=KI_NRS)
    selected_poles = 0_c_int
    if (present(pole_mode)) selected_poles = int(pole_mode,c_int)
    call ensure_context(status)
    if (status /= NINJARS_SUCCESS) return
    status = evaluate_dp_compensated(context,int(n,c_int),int(rank,c_int), &
                         int(coefficient_count(rank),c_size_t),coeff, &
                         s,size(s,kind=c_size_t),p,size(p,kind=c_size_t), &
                         m,size(m,kind=c_size_t),mu2,res,3_c_size_t,r1,1_c_size_t,selected_poles)
  end subroutine

  subroutine pack(value,record)
    real(KI_QNRS), intent(in) :: value
    character(c_char), intent(out) :: record(record_size)
    character(len=record_size) :: text
    integer :: k
    write(text,'(ES64.39E4)') value
    do k=1,record_size
      record(k) = text(k:k)
    enddo
  end subroutine

  subroutine unpack(record,value,io_status)
    character(c_char), intent(in) :: record(record_size)
    real(KI_QNRS), intent(out) :: value
    integer, intent(out) :: io_status
    character(len=record_size) :: text
    integer :: k
    do k=1,record_size
      text(k:k) = record(k)
    enddo
    read(text,*,iostat=io_status) value
  end subroutine

  subroutine tensor_mp(coeff,n,rank,s,p,m,mu2,res,r1,status,pole_mode)
    integer, intent(in) :: n,rank
    complex(KI_QNRS), intent(in) :: coeff(coefficient_count(rank)),m(n)
    real(KI_QNRS), intent(in) :: s(n,n),p(0:3,n),mu2
    complex(KI_QNRS), intent(out) :: res(0:2),r1
    integer, intent(out) :: status
    integer, intent(in), optional :: pole_mode
    integer(c_int) :: selected_poles
    character(c_char) :: coeff_text(record_size,2*coefficient_count(rank))
    character(c_char) :: s_text(record_size,n*n),p_text(record_size,4*n)
    character(c_char) :: m_text(record_size,2*n),scale_text(record_size),output(record_size,8)
    real(KI_QNRS) :: values(8)
    integer :: i,j,k,ios
    res = cmplx(0,0,kind=KI_QNRS)
    r1 = cmplx(0,0,kind=KI_QNRS)
    status = NINJARS_ERROR
    if (radix(mu2) /= 2 .or. digits(mu2) /= 113) return
    selected_poles = 0_c_int
    if (present(pole_mode)) selected_poles = int(pole_mode,c_int)
    call ensure_context(status)
    if (status /= NINJARS_SUCCESS) return
    do i=1,coefficient_count(rank)
      call pack(real(coeff(i),kind=KI_QNRS),coeff_text(:,2*i-1))
      call pack(aimag(coeff(i)),coeff_text(:,2*i))
    enddo
    do i=1,n
      call pack(real(m(i),kind=KI_QNRS),m_text(:,2*i-1))
      call pack(aimag(m(i)),m_text(:,2*i))
      do j=0,3
        call pack(p(j,i),p_text(:,4*(i-1)+j+1))
      enddo
      do j=1,n
        call pack(s(j,i),s_text(:,n*(i-1)+j))
      enddo
    enddo
    call pack(mu2,scale_text)
    status = evaluate_mp(context,int(n,c_int),int(rank,c_int),int(coefficient_count(rank),c_size_t), &
                         coeff_text,size(coeff_text,kind=c_size_t),s_text,size(s_text,kind=c_size_t), &
                         p_text,size(p_text,kind=c_size_t),m_text,size(m_text,kind=c_size_t), &
                         scale_text,size(scale_text,kind=c_size_t),output,size(output,kind=c_size_t),selected_poles)
    if (status /= NINJARS_SUCCESS) return
    do k=1,8
      call unpack(output(:,k),values(k),ios)
      if (ios /= 0) then
        status = NINJARS_ERROR
        return
      endif
    enddo
    do k=0,2
      res(k) = cmplx(values(2*k+1),values(2*k+2),kind=KI_QNRS)
    enddo
    r1 = cmplx(values(7),values(8),kind=KI_QNRS)
  end subroutine

  subroutine ninjars_error_message(message)
    character(len=*), intent(out) :: message
    character(c_char) :: buffer(len(message)+1)
    integer(c_size_t) :: required
    integer :: k
    required = last_error(buffer,int(size(buffer),c_size_t))
    message = ''
    do k=1,len(message)
      if (buffer(k) == c_null_char) exit
      message(k:k) = buffer(k)
    enddo
  end subroutine
end module mninjars

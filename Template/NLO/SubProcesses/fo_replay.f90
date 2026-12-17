! Decisions for one fixed-order draw. The channel, VEGAS coordinates and
! their Jacobian have already been drawn when recording starts. Nothing
! here is persisted or shared between workers.
module fo_replay
  implicit none
  private
  integer, parameter, public :: fo_idle=0, fo_record=1, fo_replay_mode=2
  integer, parameter, public :: fo_sector=1, fo_mass=2, fo_virtual=3, fo_radiation=4
  integer, parameter :: fo_helicity=5
  integer, protected, public :: fo_mode=fo_idle
  logical, protected, public :: fo_mismatch=.false.
  logical, public :: fo_suspect=.false.
  double precision, protected, public :: fo_shift=0d0
  public :: fo_begin_record, fo_begin_replay, fo_end_pass, fo_save_random, fo_read_random
  public :: fo_loop_mode, fo_check_helicity, fo_tag, fo_azimuth, fo_reference, fo_unrotate, fo_release_replay

  type :: decision
     integer :: tag, owner, channel
     double precision :: value
  end type
  type(decision), allocatable :: draws(:)
  integer :: count=0, cursor=0, purpose=0, context=0
  type :: frame
     integer :: tag
     double precision, allocatable :: p(:,:)
  end type
  type(frame), allocatable :: frames(:)
  integer :: nframes=0, iframe=0
contains
  subroutine fo_release_replay()
    if (allocated(frames)) deallocate(frames)
    if (allocated(draws)) deallocate(draws)
  end subroutine

  subroutine fo_begin_record()
    count=0
    nframes=0
    fo_suspect=.false.
    fo_mismatch=.false.
    fo_mode=fo_record
  end subroutine

  subroutine fo_begin_replay(shift)
    double precision, intent(in) :: shift
    cursor=0
    iframe=0
    fo_shift=shift
    fo_mismatch=.false.
    fo_mode=fo_replay_mode
  end subroutine

  subroutine fo_end_pass()
    if (fo_mode==fo_replay_mode) then
       if (cursor/=count.or.iframe/=nframes) fo_mismatch=.true.
    endif
    fo_mode=fo_idle
    fo_shift=0d0
    purpose=0
    context=0
  end subroutine

  subroutine fo_tag(tag,owner)
    integer, intent(in) :: tag,owner
    if (fo_mode==fo_idle) return
    purpose=tag
    context=owner
  end subroutine

  subroutine fo_save_random(channel,value)
    integer, intent(in) :: channel
    double precision, intent(in) :: value
    type(decision), allocatable :: larger(:)
    if (.not.allocated(draws)) allocate(draws(16))
    if (count==size(draws)) then
       allocate(larger(2*count))
       larger(:count)=draws
       call move_alloc(larger,draws)
    endif
    count=count+1
    draws(count)=decision(purpose,context,channel,value)
    purpose=0
    context=0
  end subroutine

  subroutine fo_read_random(channel,value)
    integer, intent(in) :: channel
    double precision, intent(out) :: value
    cursor=cursor+1
    ! Finish a divergent trial without ever falling through to RANMAR.
    ! The driver discards the entire trial on any mismatch.
    value=0.5d0
    if (cursor>count) then
       fo_mismatch=.true.
    else
       associate(d=>draws(cursor))
         if (d%tag/=purpose.or.d%owner/=context.or.d%channel/=channel) fo_mismatch=.true.
         if (.not.fo_mismatch) value=d%value
       end associate
    endif
    purpose=0
    context=0
  end subroutine

  ! The first virtual evaluation sums helicities while installing its
  ! filter. A replay of this same draw must still sum, even if sampling
  ! is now enabled for subsequent draws of this flavour.
  subroutine fo_loop_mode(flavour,mode)
    integer, intent(in) :: flavour
    integer, intent(inout) :: mode
    double precision :: saved
    if (fo_mode==fo_idle) return
    call fo_tag(fo_helicity,flavour)
    if (fo_mode==fo_record) then
       call fo_save_random(-1,dble(mode))
    else
       call fo_read_random(-1,saved)
       if (.not.fo_mismatch) mode=nint(saved)
    endif
    if (mode==1) call fo_tag(fo_helicity,flavour)
  end subroutine

  subroutine fo_check_helicity(flavour,hel)
    integer, intent(in) :: flavour,hel
    double precision :: saved
    if (fo_mode==fo_idle) return
    call fo_tag(fo_helicity,flavour)
    if (fo_mode==fo_record) then
       call fo_save_random(-2,dble(hel))
    else
       call fo_read_random(-2,saved)
       if (saved/=dble(hel)) fo_mismatch=.true.
    endif
  end subroutine

  double precision function fo_azimuth(x) result(u)
    double precision, intent(in) :: x
    u=x
    if (fo_shift/=0d0) u=modulo(x+fo_shift,1d0)
  end function

  subroutine fo_unrotate(p)
    double precision, intent(inout) :: p(0:,:)
    double precision :: angle,c,s,px
    integer :: i
    if (fo_shift==0d0) return
    angle=fo_shift*(2d0*acos(-1d0))
    c=cos(angle)
    s=sin(angle)
    do i=1,size(p,2)
       px=p(1,i)
       p(1,i)=c*px+s*p(2,i)
       p(2,i)=c*p(2,i)-s*px
    enddo
  end subroutine

  ! Cuts and user scales may depend on the absolute azimuth. Supply their
  ! exact original inputs even on a bin boundary. Check that the generated
  ! event actually is the same one before comparing any physics weights.
  subroutine fo_reference(tag,p,original)
    integer, intent(in) :: tag
    double precision, intent(in) :: p(0:,:)
    double precision, intent(out) :: original(0:,:)
    type(frame), allocatable :: larger(:)
    original=p
    if (fo_mode==fo_record) then
       if (.not.allocated(frames)) allocate(frames(16))
       if (nframes==size(frames)) then
          allocate(larger(2*nframes))
          larger(:nframes)=frames
          call move_alloc(larger,frames)
       endif
       nframes=nframes+1
       frames(nframes)%tag=tag
       if (.not.allocated(frames(nframes)%p)) allocate(frames(nframes)%p(0:3,size(p,2)))
       frames(nframes)%p(:,:)=p
    else if (fo_mode==fo_replay_mode) then
       iframe=iframe+1
       if (iframe>nframes) then
          fo_mismatch=.true.
          return
       endif
       associate(saved=>frames(iframe))
         if (saved%tag/=tag.or.any(shape(saved%p)/=shape(p))) then
            fo_mismatch=.true.
            return
         endif
         if (p(0,1)>0d0.and.saved%p(0,1)>0d0) then
            call fo_unrotate(original)
            if (.not.(maxval(abs(original-saved%p))<=1d-8*maxval(abs(saved%p)))) fo_mismatch=.true.
         else if ((p(0,1)>0d0).neqv.(saved%p(0,1)>0d0)) then
            ! Never substitute a valid original event for a rejected map.
            fo_mismatch=.true.
            return
         endif
         original=saved%p
       end associate
    endif
  end subroutine
end module fo_replay

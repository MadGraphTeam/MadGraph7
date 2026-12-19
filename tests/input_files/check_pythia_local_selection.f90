! Minimal native metadata for exercising the production colour-pair selector.
! The number of external particles of the real emission is set by the
! nexternal.inc of the test: 5 for two quark lines of which one ends on a
! heavy quark (q q' > Q q''), 6 for a process with a colour singlet in the
! final state (q q' > h q q').
module mc_native_context
  implicit none
  type metadata
    integer,allocatable :: born_ids(:,:)
    integer,allocatable :: born_colours(:,:,:)
    integer,allocatable :: configurations(:)
    integer,allocatable :: sprop(:,:)
  end type
  type(metadata),target :: storage
  type(metadata),pointer :: native_metadata=>storage
contains
  subroutine ensure_native_context()
  end subroutine
end module mc_native_context

integer function get_color(id)
  implicit none
  integer id
  get_color=1
  if(abs(id).ge.1.and.abs(id).le.6)get_color=3
  if(id.eq.21)get_color=8
end function

double precision function get_mass_from_id(id)
  implicit none
  integer id
  get_mass_from_id=0d0
  if(abs(id).eq.6)get_mass_from_id=173d0
  if(abs(id).eq.24)get_mass_from_id=80d0
  if(abs(id).eq.25)get_mass_from_id=125d0
end function

program check_pythia_local_selection
  use mc_native_context
  implicit none
  include 'nexternal.inc'
  integer ifks,jfks,pair(2),i,j,realj,heavy,nflow,nb,q1,q2,part(2)
  common/fks_indices/ifks,jfks
  double precision pmass(nexternal),ebeam(2),xbk(2)
  common/to_mass/pmass
  integer lpp(2)
  common/test_run/ebeam,xbk,lpp
  logical split_type(2)
  common/c_split_type/split_type
  character(32) mode

  call get_command_argument(1,mode)
  nb=nexternal-1
  nflow=1
  if(mode.eq.'flows')nflow=2
  allocate(storage%born_ids(nb,2),storage%born_colours(2,nb,nflow))
  allocate(storage%configurations(0:1),storage%sprop(-nb:-1,1))
  storage%configurations=1
  storage%sprop=0
  storage%born_colours=0
  if(nb.eq.4)then
! two quark lines, the first one ending on a heavy quark: the outgoing
! quarks are legs 3 and 4
    q1=3
    q2=4
    storage%born_ids(:,1)=[5,2,6,1]
    storage%born_ids(:,2)=[5,4,6,3]
  else
! u c > h u c and u s > h u s: the Higgs is leg 3
    q1=4
    q2=5
    storage%born_ids(:,1)=[2,4,25,2,4]
    storage%born_ids(:,2)=[2,3,25,2,3]
  endif
  heavy=0
  if(nb.eq.4)heavy=q1
  storage%born_colours(1,[1,2,q1,q2],1)=[501,502,501,502]
  if(mode.eq.'gluon')storage%born_ids(1,:)=21
  if(mode.eq.'antiquark')then
    storage%born_ids(2,:)=-storage%born_ids(2,:)
    storage%born_ids(q2,:)=-storage%born_ids(q2,:)
    storage%born_colours(1,[2,q2],1)=0
    storage%born_colours(2,[2,q2],1)=502
  endif
  if(mode.eq.'no_partner')storage%born_colours(1,[q1,q2],1)=[503,504]
! part(i): the outgoing colour partner of incoming quark i
  part=[q1,q2]
  if(mode.eq.'crossed')then
    part=[q2,q1]
    storage%born_colours(1,[q1,q2],1)=[502,501]
  endif
  if(mode.eq.'coloured_extra')then
! a third coloured final-state particle (here in place of the singlet,
! or of the light outgoing quark)
    storage%born_ids(3,:)=21
    storage%born_colours(:,3,1)=[503,504]
    if(nb.eq.4)storage%born_colours(1,4,1)=0
  endif
! a heavy-quark propagator: its decay product would be the colour partner
  if(mode.eq.'resonance')storage%sprop(-1,1)=6
! a massless quark or a colour-singlet propagator is harmless
  if(mode.eq.'propagators')storage%sprop(-2:-1,1)=[2,24]
  lpp=1
  if(mode.eq.'beam')lpp(1)=3
  split_type=[.true.,.false.]
  if(mode.eq.'qed')split_type(2)=.true.
  do ifks=3,nexternal
    pmass=0d0
    if(heavy.gt.0)then
      j=heavy
      if(j.ge.ifks)j=j+1
      pmass(j)=173d0
      if(mode.eq.'massless')pmass(j)=0d0
    endif
    if(nb.eq.5)then
! the Higgs
      j=3
      if(j.ge.ifks)j=j+1
      pmass(j)=125d0
      if(mode.eq.'massive_quark')then
        j=q1
        if(j.ge.ifks)j=j+1
        pmass(j)=4.7d0
      endif
    endif
    do j=1,nb
      if(j.gt.2.and.j.ne.q1.and.j.ne.q2)cycle
      realj=j
      if(realj.ge.ifks)realj=realj+1
      jfks=realj
      call mc_select_pythia_pair(pair)
      i=j
      if(j.eq.part(1))i=1
      if(j.eq.part(2))i=2
      realj=part(i)
      if(realj.ge.ifks)realj=realj+1
      if(any(pair.ne.[i,realj]))error stop 'incorrect native colour pair'
    enddo
  enddo
  write(*,*)'PASS selector'
end program check_pythia_local_selection

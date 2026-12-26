! Opt-in record of the matrix elements that an mg7 output evaluates outside
! Fortran, so that a --me_exporter=fortran output of the same process can
! evaluate the same requests and both be compared point by point
! (dev/notes/nlo_mg7_fortran_free_phase3e.md, "Item 3", and
! madgraph/various/me_journal.py, which reads and replays the journal).
!
! MG7_ME_JOURNAL=1 writes me_journal_<pid>.txt in the working directory of
! the job; any other value but 0 is the path of the journal (one job).
! MG7_ME_JOURNAL_PERIOD=N keeps one evaluation in N (default 1). The journal
! is passive: it changes no cache, no order of evaluation and no result.
!
! Format, one record per line, every real number as the hexadecimal digits
! of its binary64 bits:
!   MG7 ME journal 1
!   META key=value ...
!   MANIFEST <line of nlo_real_manifest.json>        (the rows and orders)
!   CARD <line of the param card of the bridge>
!   PARAM <name> <value>   (a constant that the bridge sets in the libraries
!       with umami_set_parameter: umami:running_flavours, and
!       umami:running_g0:<block> per block of running parameters)
!   REQ <id> kind=real row=<FKS row> real=<real ME> flav=<flavour, from 0>
!       g=<g_s> e=<e> [mur=<mu_R>] [ge=<g_s at the extra scale>] p=<E,px,py,pz of each leg>
!   RES <id> local=<the local squared orders> [w=<diagram weights>]
! A reader skips the keys and the record types it does not know, and an
! incomplete last line.
module me_journal
  use iso_c_binding, only: c_int, c_double
  use iso_fortran_env, only: int64
  implicit none
  private
  public :: journal_on, journal_parameter, journal_real

  integer, save :: unit = -1
  logical, save :: initialized = .false.
  integer, save :: period = 1
  integer(int64), save :: seen_real = 0, next_id = 0

contains

  ! Whether the journal is written; opens it at the first call.
  logical function journal_on()
    integer :: length, status
    character(:), allocatable :: path
    character(64) :: automatic_path, setting
    interface
      function getpid() bind(C,name='getpid') result(pid)
        import :: c_int
        integer(c_int) :: pid
      end function
    end interface
    if (.not. initialized) then
      initialized = .true.
      call get_environment_variable('MG7_ME_JOURNAL', length=length, status=status)
      if (status == 0 .and. length > 0) then
        allocate(character(length) :: path)
        call get_environment_variable('MG7_ME_JOURNAL', path)
        if (path == '1') then
          write(automatic_path,'(a,i0,a)') 'me_journal_', getpid(), '.txt'
          path = trim(automatic_path)
        end if
        if (path /= '0') then
          setting = ''
          call get_environment_variable('MG7_ME_JOURNAL_PERIOD', setting, status=status)
          if (status == 0 .and. len_trim(setting) > 0) then
            read(setting,*,iostat=status) period
            if (status /= 0 .or. period < 1) then
              write(*,'(a,a)') 'MG7_ME_JOURNAL_PERIOD must be a positive integer: ', trim(setting)
              stop 1
            end if
          end if
          open(newunit=unit, file=path, status='new', action='write')
          call write_header(getpid())
        end if
      end if
    end if
    journal_on = unit /= -1
  end function

  subroutine write_header(pid)
    integer(c_int), intent(in) :: pid
    character(len=4096) :: directory
    write(unit,'(a)') 'MG7 ME journal 1'
    directory = ''
    call getcwd_portable(directory)
    write(unit,'(a,i0,a,i0,a,a)') 'META exporter=mg7 period=', period, ' pid=', pid, &
      ' cwd=', trim(directory)
    call copy_file('MANIFEST', [character(len=64) :: 'nlo_real_manifest.json', &
      '../nlo_real_manifest.json'])
    call copy_card()
  end subroutine

  subroutine getcwd_portable(directory)
    character(len=*), intent(out) :: directory
    integer :: status
    directory = ''
    call getcwd(directory, status)
    if (status /= 0) directory = '.'
  end subroutine

  ! The param card that the bridge reads: MG7_NLO_REAL_PARAM_CARD, or
  ! Source/param_card_compiled.dat of the output, seen from the P directory or
  ! a job directory inside it.
  subroutine copy_card()
    character(len=1024) :: setting
    integer :: length, status
    setting = ''
    call get_environment_variable('MG7_NLO_REAL_PARAM_CARD', setting, length=length, &
      status=status)
    if (status == 0 .and. length > 0) then
      call copy_file('CARD', [character(len=1024) :: setting(1:length)])
    else
      call copy_file('CARD', [character(len=64) :: '../../Source/param_card_compiled.dat', &
        '../../../Source/param_card_compiled.dat'])
    end if
  end subroutine

  ! Copy the first of the files that exists, one record per line.
  subroutine copy_file(tag, candidates)
    character(len=*), intent(in) :: tag
    character(len=*), intent(in) :: candidates(:)
    character(len=4096) :: line
    integer :: i, input, status
    logical :: exists
    do i = 1, size(candidates)
      inquire(file=trim(candidates(i)), exist=exists)
      if (.not. exists) cycle
      open(newunit=input, file=trim(candidates(i)), status='old', action='read', &
        iostat=status)
      if (status /= 0) cycle
      write(unit,'(a,a,a)') 'META ', tag, '-FILE='//trim(candidates(i))
      do
        read(input,'(a)',iostat=status) line
        if (status /= 0) exit
        write(unit,'(a,1x,a)') tag, trim(line)
      end do
      close(input)
      return
    end do
    write(unit,'(a,a,a)') 'META ', tag, '-FILE=missing'
  end subroutine

  ! A constant that the bridge sets in the MadMatrix libraries with
  ! umami_set_parameter, under its UMAMI name.
  subroutine journal_parameter(name, value)
    character(len=*), intent(in) :: name
    real(c_double), intent(in) :: value
    if (.not. journal_on()) return
    write(unit,'(a,a,1x,a)') 'PARAM ', trim(name), hex(value)
  end subroutine

  ! One evaluated real request: what the bridge received and the local
  ! squared orders it returned, before any threshold. p is in the ME frame
  ! and leg order of the row.
  subroutine journal_real(row, real_me_id, flavour, nexternal, p, g, e, mur, has_mur, &
      ge, has_ge, nlocal, local, ndiag, weights)
    integer, intent(in) :: row, real_me_id, flavour, nexternal, nlocal, ndiag
    real(c_double), intent(in) :: p(0:3,nexternal), g, e, mur, ge
    logical, intent(in) :: has_mur, has_ge
    real(c_double), intent(in) :: local(nlocal), weights(*)
    integer :: i, mu
    if (.not. journal_on()) return
    seen_real = seen_real + 1
    if (mod(seen_real - 1, int(period, int64)) /= 0) return
    next_id = next_id + 1
    write(unit,'(a,i0,a,i0,a,i0,a,i0,a,a,a,a)',advance='no') 'REQ ', next_id, &
      ' kind=real row=', row, ' real=', real_me_id, ' flav=', flavour, &
      ' g=', hex(g), ' e=', hex(e)
    if (has_mur) write(unit,'(a,a)',advance='no') ' mur=', hex(mur)
    if (has_ge) write(unit,'(a,a)',advance='no') ' ge=', hex(ge)
    write(unit,'(a)',advance='no') ' p='
    do i = 1, nexternal
      do mu = 0, 3
        if (i > 1 .or. mu > 0) write(unit,'(a)',advance='no') ','
        write(unit,'(a)',advance='no') hex(p(mu,i))
      end do
    end do
    write(unit,'(a)') ''
    write(unit,'(a,i0,a)',advance='no') 'RES ', next_id, ' local='
    call write_list(local, nlocal)
    if (ndiag > 0) then
      write(unit,'(a)',advance='no') ' w='
      call write_list(weights, ndiag)
    end if
    write(unit,'(a)') ''
  end subroutine

  subroutine write_list(values, n)
    integer, intent(in) :: n
    real(c_double), intent(in) :: values(*)
    integer :: i
    do i = 1, n
      if (i > 1) write(unit,'(a)',advance='no') ','
      write(unit,'(a)',advance='no') hex(values(i))
    end do
  end subroutine

  function hex(value) result(text)
    real(c_double), intent(in) :: value
    character(len=16) :: text
    write(text,'(z16.16)') transfer(value, 0_int64)
  end function

end module

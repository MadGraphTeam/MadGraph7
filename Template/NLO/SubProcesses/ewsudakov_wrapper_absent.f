c The EW Sudakov wrapper of an --me_exporter=mg7 output whose processes
c have no EW Sudakov terms, in place of the generated ewsudakov_wrapper.f,
c which calls the Fortran Born (dev/notes/nlo_mg7_fortran_free_phase3e.md,
c item 2b). has_ewsudakov=.false. keeps every caller from calling these
c routines (compute_ewsudakov, sudakov_wrapper_frame); they stop if one
c does. The dummies are assumed size: the file is process independent.

      subroutine sudakov_wrapper(p)
      implicit none
      double precision p(0:3,*)
      call ewsudakov_absent('sudakov_wrapper')
      end

      subroutine sudakov_wrapper_amp(p,ret_saveamp)
      implicit none
      double precision p(0:3,*)
      double complex ret_saveamp(*)
      call ewsudakov_absent('sudakov_wrapper_amp')
      end

      integer function sdk_get_ncomb()
      implicit none
      sdk_get_ncomb=0
      call ewsudakov_absent('sdk_get_ncomb')
      end

      subroutine sdk_get_hels(ihel,hels)
      implicit none
      integer ihel,hels(*)
      call ewsudakov_absent('sdk_get_hels')
      end

      double precision function compensate_identical_factor(igold_me)
      implicit none
      integer igold_me
      compensate_identical_factor=0d0
      call ewsudakov_absent('compensate_identical_factor')
      end

      subroutine ewsudakov_absent(name)
      implicit none
      character*(*) name
      write(*,*) 'ERROR: ', name,
     $     ' called, but this output has no EW Sudakov matrix elements'
      stop 1
      end

c The fixed-order prefetch (fo_real_prefetch_hook of driver_mintFO.f) of an
c --me_exporter=mg7 output without real emission ([LOonly]), which has no
c bridge to the real matrix elements (nlo_real_offload.f90): only the Born and
c its EW Sudakov amplitudes are evaluated in batches
c (mc_born_madmatrix). The driver asks for it only when the run has the
c latter.

      integer function mg7_fo_real_prefetch_mode()
c 2: prefetch; 1: the draws are batched but nothing is prefetched
c (MG7_FO_REAL_PREFETCH=0, to check that this changes no result)
      implicit none
      character*16 value
      integer length,status,mode
      save mode
      data mode/-1/
      if (mode.lt.0) then
         mode=2
         value=' '
         call get_environment_variable('MG7_FO_REAL_PREFETCH',value,
     $        length,status)
         if (status.eq.0.and.(value.eq.'0'.or.value.eq.'off')) mode=1
      endif
      mg7_fo_real_prefetch_mode=mode
      end

      subroutine mg7_fo_real_prefetch_begin()
      use mc_born_support, only: born_prefetch_begin
      implicit none
      call born_prefetch_begin()
      end

      subroutine mg7_fo_real_prefetch_record(lane)
      use mc_born_support, only: born_prefetch_recording
      implicit none
      integer lane
      call born_prefetch_recording(lane.gt.0)
      end

      subroutine mg7_fo_real_prefetch_consume(lane)
      implicit none
      integer lane
      end

      subroutine mg7_fo_real_prefetch_dispatch()
      use mc_born_support, only: born_prefetch_dispatch
      implicit none
      call born_prefetch_dispatch()
      end

      subroutine mg7_fo_real_prefetch_report()
      use mc_born_support, only: born_prefetch_report
      implicit none
      call born_prefetch_report()
      end

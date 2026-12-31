c The virtual of an output with C++ matrix elements (virtual_madmatrix.f,
c --me_exporter=mg7) for the provider (fks_provider.f): MadLoop's entry
c point without the index of the flavor, which is one, and the switch
c between the two passes over the points of a request.
      subroutine sloopmatrixhel_thres(p,hel,ans,prec_asked,prec_found
     $     ,ret_code)
      implicit none
      double precision p(0:3,*),ans(0:3,0:*),prec_asked,prec_found(0:*)
      integer hel,ret_code
      call sloopmatrixhel_thres_flavor(p,hel,1,ans,prec_asked
     $     ,prec_found,ret_code)
      end


c With on the calls of MadLoop's entry points from now on are recorded
c (virtual_recording of mint_module.f90), and they are evaluated together
c at the first call without it (mc_virtual_madmatrix.f90). recording is
c whether the calls are recorded.
      subroutine provider_virtual_recording(on,recording)
      use mint_module, only: virtual_record_pass
      use mc_virtual_madmatrix, only: mmv_begin
      implicit none
      logical on,recording
      if (on) call mmv_begin()
      virtual_record_pass=on
      recording=on
      end

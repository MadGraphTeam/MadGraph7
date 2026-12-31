c The virtual of MadLoop for the provider (fks_provider.f) in an output of
c an older version, without merged flavors.

      integer function provider_loop_flavor()
      implicit none
      provider_loop_flavor=1
      end


      subroutine provider_loop(p,hel,ans,prec_asked,prec_found,ret_code)
      implicit none
      double precision p(0:3,*),ans(0:3,0:*),prec_asked,prec_found(0:*)
      integer hel,ret_code
      call sloopmatrixhel_thres(p,hel,ans,prec_asked,prec_found
     $     ,ret_code)
      end


c No first pass over the points of a request, MadLoop evaluates one point
c after the other.
      subroutine provider_virtual_recording(on,recording)
      implicit none
      logical on,recording
      recording=.false.
      end

c The virtual of MadLoop for the provider (fks_provider.f).

c The flavor of the virtual at the FKS configuration that is set, 1
c without merged flavors.
      integer function provider_loop_flavor()
      implicit none
      include 'nexternal.inc'
      include 'nFKSconfigs.inc'
      include 'fks_info.inc'
      integer nFKSprocess
      common/c_nFKSprocess/nFKSprocess
      provider_loop_flavor=max(VIRTUAL_FLAVOR_INDEX_D(nFKSprocess),1)
      end


c The virtual, at one helicity or summed over them (hel=-1).
      subroutine provider_loop(p,hel,ans,prec_asked,prec_found,ret_code)
      implicit none
      double precision p(0:3,*),ans(0:3,0:*),prec_asked,prec_found(0:*)
      integer hel,ret_code,provider_loop_flavor
      external provider_loop_flavor
      call sloopmatrixhel_thres_flavor(p,hel,provider_loop_flavor(),ans
     $     ,prec_asked,prec_found,ret_code)
      end


c No first pass over the points of a request, MadLoop evaluates one point
c after the other.
      subroutine provider_virtual_recording(on,recording)
      implicit none
      logical on,recording
      recording=.false.
      end

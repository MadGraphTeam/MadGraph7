c The virtual of an output with C++ matrix elements (virtual_madmatrix.f,
c --me_exporter=mg7), which has MadLoop's entry points with an index of
c the flavor only, for the provider (fks_provider.f). It has one flavor.
      subroutine sloopmatrixhel_thres(p,hel,ans,prec_asked,prec_found
     $     ,ret_code)
      implicit none
      double precision p(0:3,*),ans(0:3,0:*),prec_asked,prec_found(0:*)
      integer hel,ret_code
      call sloopmatrixhel_thres_flavor(p,hel,1,ans,prec_asked
     $     ,prec_found,ret_code)
      end

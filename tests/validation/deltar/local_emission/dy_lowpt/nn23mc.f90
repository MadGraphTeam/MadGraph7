! Standalone access to the original MadGraph nn23nlo MC grid in a serial shower.
subroutine OpenData(filename)
   implicit none
   character(*) filename
   integer iu,rc
   character(4096) name
   common /iu/iu
   iu=432
   call get_environment_variable('MG_NN23_GRID', name, status=rc)
   if (rc.eq.-1) error stop 'MG_NN23_GRID exceeds 4096 characters'
   if (len_trim(name).eq.0) error stop 'Missing MG_NN23_GRID'
   open(iu,file=trim(name),status='old',action='read',iostat=rc)
   if (rc.ne.0) error stop 'Cannot load MG_NN23_GRID'
end subroutine
subroutine nn23mc_all(x,q2,xf) bind(C)
   use iso_c_binding
   implicit none
   real(c_double),value :: x,q2
   real(c_double),intent(out) :: xf(-6:7)
   real(c_double) a,mu
   logical,save :: first=.true.
   if (first) then
      call NNPDFDriver('NNPDF23nlo_as_0119_qed_mem0.grid')
      first=.false.
   endif
   xf=0d0
   if (x.le.0d0.or.x.ge.1d0) return
   a=x
   mu=sqrt(max(0d0,q2))
   call NNevolvePDF(a,mu,xf)
end subroutine

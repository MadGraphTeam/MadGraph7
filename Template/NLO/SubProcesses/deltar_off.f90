! Keep the default MG7 build independent of any shower library.
integer(c_int) function mg7_deltar_available() bind(C)
  use iso_c_binding
  implicit none
  mg7_deltar_available = 0
end function

integer(c_int) function mg7_deltar_first_v2(n,ids,col,p,beams,start,nt,seeds,pt,forced_pt_max) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: n,nt
  real(c_double), value :: start
  integer(c_int), intent(in) :: ids(*),col(2,*),seeds(*)
  real(c_double), intent(in) :: p(4,*),beams(2)
  real(c_double), intent(out) :: pt(*),forced_pt_max
  error stop 'DeltaR: no shower backend linked'
end function

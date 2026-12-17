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

! Optional evolution provider. Return the same unavailable code as a
! shower installation that has no first-emission input API.
integer(c_int) function mg7_deltar_init_inputs_v1(beams,heavy,scales) bind(C)
  use iso_c_binding
  implicit none
  real(c_double), intent(in) :: beams(2),heavy(2)
  real(c_double), intent(out) :: scales(5)
  scales=0
  mg7_deltar_init_inputs_v1=-1
end function

integer(c_int) function mg7_deltar_alpha_v1(is_isr,q,value) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: is_isr
  real(c_double), value :: q
  real(c_double), intent(out) :: value
  value=0
  mg7_deltar_alpha_v1=-1
end function

integer(c_int) function mg7_deltar_pdf_v1(beam,id,x,q,value) bind(C)
  use iso_c_binding
  implicit none
  integer(c_int), value :: beam,id
  real(c_double), value :: x,q
  real(c_double), intent(out) :: value
  value=0
  mg7_deltar_pdf_v1=-1
end function

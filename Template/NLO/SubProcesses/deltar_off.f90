! Replaces deltar_shower.cc if DELTAR_PYTHIA8 is not set: the code then
! compiles without PYTHIA.
! Shower inputs of deltar_evolution. A negative code means not available.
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

C The EW Sudakov corrections of this --me_exporter=mg7 output: what
C ewsudakov_madmatrix (ewsudakov_madmatrix.f, which describes its arguments)
C needs to know of the amplitudes in the MadMatrix library of the Born.

subroutine sudakov_wrapper(p)
implicit none
include 'nexternal.inc'
integer i
double precision p(0:3,nexternal-1)
integer iflist(nexternal-1),base_ids(nexternal-1,%(nbases)d)
integer base_legs(nexternal-1,%(nbases)d),partners(8,%(partner_columns)d)
save iflist,base_ids,base_legs,partners
data iflist /%(iflist)s/
%(base_ids)s
%(base_legs)s
%(partners)s
call ewsudakov_madmatrix(p,%(provider)d,iflist,%(nbases)d,base_ids,base_legs,%(npartners)d,partners,%(gmu_scheme)s)
end

subroutine sudakov_wrapper_amp(p,ret_saveamp)
C the interface of the Fortran output: it needs no saved Born amplitude
implicit none
include 'nexternal.inc'
include 'genps.inc'
include 'born_nhel.inc'
double precision p(0:3,nexternal-1)
double complex ret_saveamp(ngraphs,max_bhel)
call sudakov_wrapper(p)
end

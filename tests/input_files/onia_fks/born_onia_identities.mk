# Link born_onia_identities like test_soft_col_limits, from a P* directory of a
# compiled aMC@NLO output (test_onia_fo_soft_current_identities); RAMBO and its
# random numbers are taken from check_poles.f
include makefile
IDENT=$(subst test_soft_col_limits.o,born_onia_identities.o onia_rambo.o,$(TEST))
onia_rambo.f: check_poles.f
	sed -n '/^      SUBROUTINE RAMBO/,$$p' check_poles.f > onia_rambo.f
born_onia_identities: $(IDENT) mint_module.o
	$(FC) $(LDFLAGS) -o born_onia_identities $(IDENT) $(APPLLIBS) $(LINKLIBS) $(FO_EXTRAPATHS) $(FO_EXTRALIBS) $(FJLIBS)

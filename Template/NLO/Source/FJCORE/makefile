# fjcore, the part of FastJet that the NLO outputs use without a FastJet
# installation, with its Fortran interface for MadFKS. Neither depends on the
# process, so they are built once here instead of in every P* directory.

include ../make_opts

LIBRARY	= libfjcore.a
LIBDIR  = ../../lib/
SOURCES = fjcore.o fastjetfortran_madfks_core.o

all: $(LIBDIR)$(LIBRARY)

%.o : %.cc fjcore.hh makefile
	$(CXX) $(CXXFLAGS) -c $<

$(LIBDIR)$(LIBRARY): $(SOURCES)
	ar cru $(LIBRARY) $^
	ranlib $(LIBRARY)
	mv $(LIBRARY) $(LIBDIR)

clean:
	$(RM) *.o $(LIBDIR)$(LIBRARY)

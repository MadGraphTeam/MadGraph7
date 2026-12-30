include ../make_opts
.DEFAULT_GOAL := all
include providers.mk

PICFLAGS ?= -fPIC
PYTHON ?= python3
SUPPORT_FFLAGS = $(FFLAGS) $(PICFLAGS) -ffixed-line-length-none -ffree-line-length-none
UNAME_S := $(shell uname -s)
ifeq ($(UNAME_S),Darwin)
  SUPPORT_EXT = dylib
  SUPPORT_SHARED_FLAGS = -dynamiclib -Wl,-install_name,@rpath/libmc_born_support.dylib -Wl,-exported_symbols_list,exports.list
else
  SUPPORT_EXT = so
  SUPPORT_SHARED_FLAGS = -shared -Wl,-z,defs -Wl,--version-script=exports.map -Wl,-soname,libmc_born_support.so
  SUPPORT_LIBS = $(if $(MADMATRIX_OBJECTS),-ldl)
endif
TARGET = ../../lib/libmc_born_support.$(SUPPORT_EXT)
MODULE_TARGETS = ../../lib/mc_born_types.mod ../../lib/mc_born_support.mod \
  $(if $(filter mc_virtual_madmatrix.o,$(MADMATRIX_OBJECTS)),../../lib/mc_virtual_madmatrix.mod)
OBJECTS = mc_born_types.o $(DEPENDENCY_OBJECTS) $(MADMATRIX_OBJECTS) $(PROVIDER_OBJECTS) mc_born_support.o

.PHONY: all library clean
ifneq (,$(MADMATRIX_OBJECTS))
# The loader's build identity, then the library in a make of its own, so that the
# identity comes first with several jobs too: see mc_born_madmatrix_build.inc below.
all: mc_born_madmatrix_build.inc
	+@$(MAKE) --no-print-directory library
else
all: library
endif
library: $(TARGET) $(MODULE_TARGETS)

$(TARGET): $(OBJECTS) makefile exports.map exports.list
	$(FC) $(SUPPORT_SHARED_FLAGS) -o $@ $(OBJECTS) $(SUPPORT_LIBS)

$(MODULE_TARGETS): $(TARGET)
	cp $(notdir $@) $@

%.o: %.f ../make_opts
	$(FC) $(SUPPORT_FFLAGS) -I. -c $< -o $@

%.o: %.f90 ../make_opts
	$(FC) $(SUPPORT_FFLAGS) -I. -c $< -o $@

$(PROVIDER_OBJECTS) mc_born_support.o: mc_born_types.o
mc_born_support.o: $(MADMATRIX_OBJECTS)

# The MadMatrix NLO Born libraries (mc_born_madmatrix.f90) are built with the
# NLO reals: their backend is NLO_BORN_RUNTIME_BACKEND, the run-card
# nlo_real_backend but a CPU one for a GPU backend (set by the run interface;
# fortran keeps the Fortran Born), then their floating-point type and library
# tag.
# A new identity removes the loader and the library before the include is
# replaced. A newer include alone is not enough: make 3.81 (/usr/bin/make on
# macOS) compares mtimes to the whole second, so an include rewritten in the
# second the loader was compiled looks up to date, and the loader would open
# the library of the previous identity. `all` updates the include before the make
# that reads their mtimes (as the NLO real bridge's identity rule does).
NLO_REAL_RUNTIME_BACKEND ?= fortran
NLO_BORN_RUNTIME_BACKEND ?= $(NLO_REAL_RUNTIME_BACKEND)
NLO_REAL_FPTYPE ?= d
NLO_REAL_LIBTAG ?= $(LIBTAG)
ifeq ($(UNAME_S),Darwin)
  MMB_RTLD_LOCAL = 4
else
  MMB_RTLD_LOCAL = 0
endif

.PHONY: mc_born_madmatrix_force
mc_born_madmatrix_build.inc: mc_born_madmatrix_force
	@printf '%s\n' "  character(len=*), parameter :: mmb_default_backend = '$(NLO_BORN_RUNTIME_BACKEND)'" "  character(len=*), parameter :: mmb_fptype = '$(if $(filter v,$(NLO_REAL_FPTYPE)),d,$(NLO_REAL_FPTYPE))'" "  character(len=*), parameter :: mmb_libtag = '$(NLO_REAL_LIBTAG)'" "  integer(c_int), parameter :: mmb_rtld_local = $(MMB_RTLD_LOCAL)" > $@.new
	@if cmp -s $@.new $@; then rm -f $@.new; else \
	  rm -f mc_born_madmatrix.o $(TARGET); mv $@.new $@; fi

mc_born_madmatrix.o: mc_born_types.o mc_born_madmatrix_build.inc mc_born_madmatrix_table.inc

clean:
	rm -f *.o *.mod p*/*.o c*/*.o deps/*.o mc_born_madmatrix_build.inc $(TARGET) ../../lib/mc_born_types.mod ../../lib/mc_born_support.mod ../../lib/mc_virtual_madmatrix.mod

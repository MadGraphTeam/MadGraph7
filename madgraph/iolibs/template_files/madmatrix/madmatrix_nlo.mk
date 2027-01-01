# Copyright (C) 2026 CERN and UCLouvain.
# Licensed under the GNU Lesser General Public License (version 3 or later).
#
# SubProcesses/madmatrix_nlo.mk: how to build the MadMatrix libraries of an NLO
# output (SubProcesses/PMM_*). Included by the two makefiles that list them:
#   - nlo_libraries.mk: all the libraries of the output, for build.mk;
#   - P*/nlo_real.mk: those that the executables of one P* directory open.
# They set SUBPROCESSES (the path of SubProcesses) and the lists
#   NLO_REAL_DIRS      every library;
#   NLO_REAL_GPU_DIRS  the reals that a GPU backend builds;
#   NLO_BORN_DIRS      the Borns and the extra counterterms;
#   NLO_VIRTUAL_DIRS   the C++ virtuals (what they share is in PMM_V);
#   NLO_SUDAKOV_DIRS   the Borns with EW Sudakov amplitudes.
#
# One target per library, library@<directory>: 'make -j N' spreads its N jobs
# over all of them.

BACKEND ?= scalar
NLO_BORN_BACKEND ?= $(BACKEND)
FPTYPE ?= d
LIBTAG ?=
HELINL ?= 0

NLO_REAL_BUILD_DIRS := $(filter-out $(NLO_BORN_DIRS) $(NLO_VIRTUAL_DIRS),$(NLO_REAL_DIRS))
ifneq (,$(filter $(BACKEND),cuda hip))
NLO_REAL_BUILD_DIRS := $(NLO_REAL_GPU_DIRS)
endif
# The Borns and the virtual have no GPU library: with a GPU backend the reals run
# on the GPU, and they on the CPU (NLO_BORN_BACKEND, by default its best backend)
NLO_BORN_BUILD_BACKEND := $(NLO_BORN_BACKEND)
ifneq (,$(filter $(NLO_BORN_BUILD_BACKEND),cuda hip))
NLO_BORN_BUILD_BACKEND := auto
endif

# FPTYPE=v on a CPU: the reals also need their FP64 library, for the events past
# the xi gate (nlo_real_bridge.cc), and the Borns stay in FP64. The FP64 builds are
# strict, v keeps fast-math: its FP32 error dominates.
NLO_REAL_HARD_FPTYPE := $(if $(filter v,$(FPTYPE)),$(if $(filter cuda hip,$(BACKEND)),,d))
NLO_BORN_FPTYPE := $(if $(filter v,$(FPTYPE)),d,$(FPTYPE))

NLO_SUBMAKE = $(MAKE) --no-print-directory USEBUILDDIR=1 LIBTAG=$(LIBTAG) \
  HELINL=$(HELINL) NLO_REAL_STRICT=1
NLO_REAL_SUBMAKE = $(NLO_SUBMAKE) BACKEND=$(BACKEND) FPTYPE=$(FPTYPE) \
  $(if $(NLO_REAL_HARD_FPTYPE),NLO_REAL_STRICT=0)
NLO_REAL_HARD_SUBMAKE = $(NLO_SUBMAKE) BACKEND=$(BACKEND) FPTYPE=$(NLO_REAL_HARD_FPTYPE)
NLO_BORN_SUBMAKE = $(NLO_SUBMAKE) BACKEND=$(NLO_BORN_BUILD_BACKEND) FPTYPE=$(NLO_BORN_FPTYPE)
# the virtual is in double precision
NLO_VIRTUAL_SUBMAKE = $(NLO_SUBMAKE) BACKEND=$(NLO_BORN_BUILD_BACKEND) FPTYPE=d

NLO_VIRTUAL_TARGETS := $(addprefix library@,$(NLO_VIRTUAL_DIRS))
NLO_VIRTUAL_OBJECTS := $(addprefix objects@,$(NLO_VIRTUAL_DIRS))
NLO_VIRTUAL_COMMON := $(if $(NLO_VIRTUAL_DIRS),PMM_V)
NLO_BORN_TARGETS := $(addprefix library@,$(NLO_BORN_DIRS))
NLO_REAL_TARGETS := $(addprefix library@,$(NLO_REAL_BUILD_DIRS))
NLO_REAL_HARD_TARGETS := $(if $(NLO_REAL_HARD_FPTYPE),$(addprefix library_hard@,$(NLO_REAL_BUILD_DIRS)))
# the derivative of the parameter renormalisation of the EW Sudakov amplitudes
NLO_DUAL_TARGETS := $(addprefix library_dual@,$(NLO_SUDAKOV_DIRS))

# What a CPU library is compiled from whether it uses helicity recycling or not
# (madmatrix.mk): a launch builds it before it knows the recycled code
NLO_REAL_OBJECTS := $(if $(filter $(BACKEND),cuda hip),,$(addprefix objects@,$(NLO_REAL_BUILD_DIRS)))
NLO_BORN_OBJECTS := $(addprefix objects@,$(NLO_BORN_DIRS))

.PHONY: libraries virtual_libraries library_objects commonlib commonlib_real commonlib_hard \
  commonlib_born commonlib_virtual commonlib_dual clean_libraries virtual_common \
  $(NLO_VIRTUAL_TARGETS) $(NLO_VIRTUAL_OBJECTS) $(NLO_BORN_TARGETS) $(NLO_REAL_TARGETS) \
  $(NLO_DUAL_TARGETS) $(NLO_REAL_HARD_TARGETS) $(NLO_REAL_OBJECTS) $(NLO_BORN_OBJECTS)

# The virtuals first: they take the longest
libraries: virtual_libraries $(NLO_BORN_TARGETS) $(NLO_REAL_TARGETS) $(NLO_REAL_HARD_TARGETS) $(NLO_DUAL_TARGETS)
virtual_libraries: $(NLO_VIRTUAL_TARGETS)
library_objects: $(NLO_BORN_OBJECTS) $(NLO_REAL_OBJECTS)

# The common library (src/), which all of them link: once for each set of
# options, before them (MADMATRIX_COMMONLIB_EXTERNAL=1). One set after the other,
# as two of them can be the same library.
commonlib: commonlib_dual
commonlib_real:
ifneq (,$(NLO_REAL_BUILD_DIRS))
	+@$(NLO_REAL_SUBMAKE) -C $(SUBPROCESSES)/$(firstword $(NLO_REAL_BUILD_DIRS)) commonlib
endif
commonlib_hard: commonlib_real
ifneq (,$(NLO_REAL_HARD_TARGETS))
	+@$(NLO_REAL_HARD_SUBMAKE) -C $(SUBPROCESSES)/$(firstword $(NLO_REAL_BUILD_DIRS)) commonlib
endif
commonlib_born: commonlib_hard
ifneq (,$(NLO_BORN_DIRS))
	+@$(NLO_BORN_SUBMAKE) -C $(SUBPROCESSES)/$(firstword $(NLO_BORN_DIRS)) commonlib
endif
commonlib_virtual: commonlib_born
ifneq (,$(NLO_VIRTUAL_DIRS))
	+@$(NLO_VIRTUAL_SUBMAKE) -C $(SUBPROCESSES)/$(firstword $(NLO_VIRTUAL_DIRS)) commonlib
endif
commonlib_dual: commonlib_virtual
ifneq (,$(NLO_SUDAKOV_DIRS))
	+@$(NLO_BORN_SUBMAKE) -C $(SUBPROCESSES)/$(firstword $(NLO_SUDAKOV_DIRS)) DUAL=1 commonlib
endif

ifneq (,$(NLO_REAL_TARGETS))
$(NLO_REAL_TARGETS): library@%: commonlib_real
	+@$(NLO_REAL_SUBMAKE) -C $(SUBPROCESSES)/$* MADMATRIX_COMMONLIB_EXTERNAL=1
endif
ifneq (,$(NLO_REAL_HARD_TARGETS))
$(NLO_REAL_HARD_TARGETS): library_hard@%: commonlib_hard library@%
	+@$(NLO_REAL_HARD_SUBMAKE) -C $(SUBPROCESSES)/$* MADMATRIX_COMMONLIB_EXTERNAL=1
endif
ifneq (,$(NLO_BORN_TARGETS))
$(NLO_BORN_TARGETS): library@%: commonlib_born
	+@$(NLO_BORN_SUBMAKE) -C $(SUBPROCESSES)/$* MADMATRIX_COMMONLIB_EXTERNAL=1
endif
# The virtuals: what each compiles, at the same time as what they share, then
# their libraries
ifneq (,$(NLO_VIRTUAL_TARGETS))
virtual_common: commonlib_virtual
	+@$(NLO_VIRTUAL_SUBMAKE) -C $(SUBPROCESSES)/$(NLO_VIRTUAL_COMMON) MADMATRIX_COMMONLIB_EXTERNAL=1
$(NLO_VIRTUAL_OBJECTS): objects@%: commonlib_virtual
	+@$(NLO_VIRTUAL_SUBMAKE) -C $(SUBPROCESSES)/$* MADMATRIX_COMMONLIB_EXTERNAL=1 unrecycled_objects
$(NLO_VIRTUAL_TARGETS): library@%: virtual_common objects@%
	+@$(NLO_VIRTUAL_SUBMAKE) -C $(SUBPROCESSES)/$* MADMATRIX_COMMONLIB_EXTERNAL=1
endif
ifneq (,$(NLO_DUAL_TARGETS))
$(NLO_DUAL_TARGETS): library_dual@%: commonlib_dual library@%
	+@$(NLO_BORN_SUBMAKE) -C $(SUBPROCESSES)/$* DUAL=1 MADMATRIX_COMMONLIB_EXTERNAL=1
endif

ifneq (,$(NLO_REAL_OBJECTS))
$(NLO_REAL_OBJECTS): objects@%: commonlib_real
	+@$(NLO_REAL_SUBMAKE) -C $(SUBPROCESSES)/$* MADMATRIX_COMMONLIB_EXTERNAL=1 unrecycled_objects
endif
ifneq (,$(NLO_BORN_OBJECTS))
$(NLO_BORN_OBJECTS): objects@%: commonlib_born
	+@$(NLO_BORN_SUBMAKE) -C $(SUBPROCESSES)/$* MADMATRIX_COMMONLIB_EXTERNAL=1 unrecycled_objects
endif

# cleanall removes the builds of every backend and precision. A virtual has no
# other precision than d, and a GPU backend may not be installed here.
clean_libraries:
	+@set -e; for directory in $(NLO_REAL_DIRS) $(NLO_VIRTUAL_COMMON); do \
	  $(NLO_SUBMAKE) BACKEND=scalar FPTYPE=d -C $(SUBPROCESSES)/$$directory cleanall; \
	done

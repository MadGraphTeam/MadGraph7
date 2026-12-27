# SubProcesses/build.mk: compile an NLO output, with one pool of jobs for all of
# it. The run interface calls it at launch; by hand, for a fixed-order run,
#
#     make -j N -f build.mk EXECUTABLES="gensym madevent_mintFO"
#
# spreads N jobs over the libraries of Source, the P* directories and, in an
# output made with --me_exporter=mg7, the MadMatrix libraries (PMM_*). Each of
# them is a recursive make, and they all share the jobs: a slot that one of them
# leaves is used by another.
#
# Targets:
#   executables        the EXECUTABLES of the directories P_DIRS (default: all
#                      the P*), after the libraries of Source. check_poles only
#                      where there is a virtual;
#   libraries          the MadMatrix libraries. The executables open them at run
#                      time: nothing waits for them here;
#   virtual_libraries  those of the C++ virtual, the longest to compile;
#   library_objects    what is compiled for the other libraries whether they use
#                      helicity recycling or not;
#   probes             the programs that measure what helicity recycling can skip,
#                      in PROBE_TREE for its directories PROBE_DIRS.

include ../Source/make_opts

.DEFAULT_GOAL := all
.PHONY: all source executables libraries virtual_libraries library_objects probes

P_DIRS ?= $(patsubst %/,%,$(dir $(wildcard P[0-9]*/nexternal.inc)))
EXECUTABLES ?=
PROBE_DIRS ?=
PROBE_TREE ?=

# What takes the longest first
all: virtual_libraries probes executables libraries

# The options of the MadMatrix libraries: those of the run card, set in make_opts
# by the run interface (see also P*/nlo_real_offload.mk)
NLO_REAL_RUNTIME_BACKEND ?= scalar
NLO_REAL_BACKEND ?= $(NLO_REAL_RUNTIME_BACKEND)
NLO_BORN_RUNTIME_BACKEND ?= $(NLO_REAL_BACKEND)
NLO_BORN_BACKEND ?= $(NLO_BORN_RUNTIME_BACKEND)
NLO_REAL_FPTYPE ?= d
NLO_REAL_LIBTAG ?= $(LIBTAG)
BACKEND := $(NLO_REAL_BACKEND)
FPTYPE := $(NLO_REAL_FPTYPE)
override LIBTAG := $(NLO_REAL_LIBTAG)
-include nlo_libraries.mk

source:
	+@$(MAKE) -C ../Source

P_TARGETS := $(addprefix executables@,$(P_DIRS))
.PHONY: $(P_TARGETS)
executables: $(P_TARGETS)

# without check_poles where there is no virtual: [LOonly] or no loop resources
executables_of = $(filter-out $(if $(wildcard $(1)/parton_lum_0.f),check_poles) \
  $(if $(wildcard $(1)/MadLoop5_resources),,check_poles),$(EXECUTABLES))

ifneq (,$(P_TARGETS))
$(P_TARGETS): executables@%: source
	+@$(MAKE) -C $* NLO_LIBRARIES_EXTERNAL=1 $(call executables_of,$*)
endif

probes:
ifneq (,$(PROBE_DIRS))
	+@$(MAKE) --no-print-directory -C $(PROBE_TREE) -f hrprobe.mk DIRS="$(PROBE_DIRS)"
endif

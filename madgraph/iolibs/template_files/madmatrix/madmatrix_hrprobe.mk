# Copyright (C) 2026 CERN and UCLouvain.
# Licensed under the GNU Lesser General Public License (version 3 or later).
#
# SubProcesses/hrprobe.mk: the builds of the --hel_recycling probes, in the
# mirror of the output that madmatrix/hel_recycling_filter.py makes (.hrprobe).
#
#     make -j N -f hrprobe.mk DIRS="P1_gg_ttx P1_uux_ttx"
#
# builds hrprobe.exe in these directories: one recursive make, whose N jobs all
# the directories share. A probe that does not compile leaves no hrprobe.exe,
# and the reason in <directory>/hrprobe.log: it does not stop the others, nor
# the make that includes this one in the build of an NLO output (that library
# then has the plain code).

SHELL := /bin/bash
SUBMAKE = $(MAKE) --no-print-directory -f ../madmatrix.mk BACKEND=scalar FPTYPE=d HRPROBE=1

probes := $(addprefix probe@,$(DIRS))
.PHONY: all commonlib $(probes)
all: $(probes)

# The common library of the probes, once for all of them
commonlib:
	+@$(SUBMAKE) -C $(firstword $(DIRS)) commonlib > commonlib.log 2>&1 || true

$(probes): probe@%: commonlib
	+@$(SUBMAKE) -C $* MADMATRIX_COMMONLIB_EXTERNAL=1 hrprobe.exe > $*/hrprobe.log 2>&1 || \
	  { cat commonlib.log $*/hrprobe.log > $*/failed.log; \
	    mv -f $*/failed.log $*/hrprobe.log; rm -f $*/hrprobe.exe; }

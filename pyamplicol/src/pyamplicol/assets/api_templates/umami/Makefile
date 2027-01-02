# SPDX-License-Identifier: 0BSD
RUSTICOL_CONFIG ?= rusticol-config
RUSTICOL_CONFIG_PATH := $(shell \
	if command -v "$(RUSTICOL_CONFIG)" >/dev/null 2>&1; then \
		command -v "$(RUSTICOL_CONFIG)"; \
	elif [ "$(RUSTICOL_CONFIG)" = rusticol-config ]; then \
		directory="$(CURDIR)"; \
		while [ "$$directory" != / ]; do \
			candidate="$$directory/.venv/bin/rusticol-config"; \
			if [ -x "$$candidate" ]; then printf '%s\n' "$$candidate"; break; fi; \
			directory=$${directory%/*}; [ -n "$$directory" ] || directory=/; \
		done; \
	fi)
ifeq ($(strip $(RUSTICOL_CONFIG_PATH)),)
$(error rusticol-config is unavailable; activate the pyAmpliCol environment or set RUSTICOL_CONFIG=/absolute/path)
endif
include providers.mk
CC ?= cc
# Make's abspath/notdir functions split on spaces; the shell preserves a path.
ARTIFACT_DIR := $(shell cd ../.. && pwd -P)
BUILD_DIR ?= $(shell dirname "$(ARTIFACT_DIR)")/.pyamplicol-api-build/$(shell basename "$(ARTIFACT_DIR)")/umami
empty :=
space := $(empty) $(empty)
make_path = $(subst $(space),\$(space),$(1))
BUILD_TARGET := $(call make_path,$(BUILD_DIR))
# The libraries go to UMAMI_LIBRARY_DIR, named UMAMI_LIBRARY_NAME with % the
# provider id (default: libumami[_<id>].so in BUILD_DIR).
UMAMI_LIBRARY_DIR ?= $(BUILD_DIR)
LIBRARY_TARGET := $(call make_path,$(UMAMI_LIBRARY_DIR))
# local symbols are stripped at link time; STRIP_FLAGS= keeps them
STRIP_FLAGS ?= -Wl,-x
CFLAGS ?= -O2
CFLAGS += -std=c11 -Wall -Wextra -pedantic
# the tree-only SDK archive (no loop SDK or Symbolica); SDK_ARCHIVE= links the full one
SDK_ARCHIVE ?= --tree
SDK_LIBRARY := $(shell "$(RUSTICOL_CONFIG_PATH)" --library $(SDK_ARCHIVE))
ifeq ($(strip $(SDK_LIBRARY)),)
$(error rusticol-config could not resolve the native library)
endif
SDK_CFLAGS := $(shell "$(RUSTICOL_CONFIG_PATH)" --cflags)
SDK_LIBS := $(shell "$(RUSTICOL_CONFIG_PATH)" --libs $(SDK_ARCHIVE))
SDK_LIBRARY_TARGET := $(call make_path,$(SDK_LIBRARY))
HOST_SYSTEM := $(shell uname -s)
ifeq ($(HOST_SYSTEM),Darwin)
SHARED_FLAGS = -dynamiclib -Wl,-install_name,@rpath/$(shell basename "$@") -Wl,-exported_symbols_list,umami.exports.macos $(STRIP_FLAGS)
DRIVER_FLAGS = -Wl,-rpath,@loader_path
else ifeq ($(HOST_SYSTEM),Linux)
SHARED_FLAGS = -shared -Wl,-z,defs -Wl,-soname,$(shell basename "$@") -Wl,--version-script=umami.exports $(STRIP_FLAGS)
DRIVER_FLAGS = -Wl,-rpath,'$$ORIGIN'
else
$(error UMAMI shared-library examples support Linux and macOS)
endif
ifeq ($(UMAMI_SINGLE_PROVIDER),1)
UMAMI_LIBRARY_NAME ?= libumami.so
DRIVER_NAMES := umami_driver
RUN_DRIVER := $(BUILD_DIR)/umami_driver
else
UMAMI_LIBRARY_NAME ?= libumami_%.so
DRIVER_NAMES := $(addprefix umami_driver_,$(UMAMI_PROVIDERS))
PROVIDER ?= $(firstword $(UMAMI_PROVIDERS))
RUN_DRIVER := $(BUILD_DIR)/umami_driver_$(PROVIDER)
endif
library_name = $(subst %,$(1),$(UMAMI_LIBRARY_NAME))
LIBRARY_NAMES := $(foreach provider,$(UMAMI_PROVIDERS),$(call library_name,$(provider)))
ifneq ($(UMAMI_LIBRARY_DIR),$(BUILD_DIR))
DRIVER_FLAGS += -Wl,-rpath,"$(UMAMI_LIBRARY_DIR)"
endif
LIBRARIES := $(addprefix $(LIBRARY_TARGET)/,$(LIBRARY_NAMES))
DRIVERS := $(addprefix $(BUILD_TARGET)/,$(DRIVER_NAMES))

.PHONY: all shared run clean
all: $(LIBRARIES) $(DRIVERS)
shared: $(LIBRARIES)

$(BUILD_TARGET):
	mkdir -p "$@"
ifneq ($(UMAMI_LIBRARY_DIR),$(BUILD_DIR))
$(LIBRARY_TARGET):
	mkdir -p "$@"
endif

# Explicit generated rules also work with spaces in directories on older Make
# versions, whose pattern-rule handling does not preserve escaped spaces.
define provider_rules
$(LIBRARY_TARGET)/$(call library_name,$(1)): umami.c provider_$(1).h umami_provider.h umami.h umami.exports umami.exports.macos $(SDK_LIBRARY_TARGET) | $(LIBRARY_TARGET)
	$$(CC) $$(CPPFLAGS) $$(SDK_CFLAGS) $$(CFLAGS) -fPIC -DUMAMI_PROVIDER_HEADER='"provider_$(1).h"' $$(SHARED_FLAGS) "$$<" -o "$$@" $$(LDFLAGS) $$(SDK_LIBS)

$(BUILD_TARGET)/umami_driver$(2): umami_driver.c $(LIBRARY_TARGET)/$(call library_name,$(1)) provider_$(1).h umami_provider.h umami.h | $(BUILD_TARGET)
	$$(CC) $$(CPPFLAGS) $$(CFLAGS) -DUMAMI_PROVIDER_HEADER='"provider_$(1).h"' "$$<" "$(UMAMI_LIBRARY_DIR)/$(call library_name,$(1))" -o "$$@" $$(LDFLAGS) $$(DRIVER_FLAGS)
endef
ifeq ($(UMAMI_SINGLE_PROVIDER),1)
$(eval $(call provider_rules,p0,))
else
$(foreach provider,$(UMAMI_PROVIDERS),$(eval $(call provider_rules,$(provider),_$(provider))))
endif

run: $(call make_path,$(RUN_DRIVER))
	"$(RUN_DRIVER)" "$(ARTIFACT_DIR)" $(ARGS)

clean:
	$(RM) $(foreach name,$(LIBRARY_NAMES),"$(UMAMI_LIBRARY_DIR)/$(name)") $(foreach name,$(DRIVER_NAMES),"$(BUILD_DIR)/$(name)")

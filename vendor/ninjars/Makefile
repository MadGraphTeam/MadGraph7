SHELL := bash
FC = gfortran
AR ?= ar
NM ?= nm
CARGO ?= cargo
PYTHON ?= python3
PREFIX ?= $(CURDIR)/install
CARGO_TARGET_DIR ?= $(CURDIR)/target
OEM_TEST_OUTPUT ?= $(CARGO_TARGET_DIR)/oem-check
export CARGO_TARGET_DIR
FFLAGS ?= -O3 -fPIC

.PHONY: all rust preflight compiler-runtime install check check-oem clean
all: libninjars.a

preflight: compiler-runtime
	@command -v $(CARGO) >/dev/null 2>&1 || { echo 'Installing NinjaRS requires Cargo/Rust 1.96 or later on PATH'; exit 1; }

rust: preflight
	@set -o pipefail; $(CARGO) rustc --release --locked --lib -- --print native-static-libs 2>&1 | tee build.log
	@sed -n 's/^.*native-static-libs: //p' build.log | tail -n 1 > ninjars-native-libs.txt
	@test -s ninjars-native-libs.txt || { echo 'Rust did not report its required native linker flags'; exit 1; }

mninjars.o: mninjars.f90 | preflight
	$(FC) $(FFLAGS) -c $< -o $@

# Resolve binary128 arithmetic from the Fortran compiler before Rust's bundled
# helpers. A preceding libgcc_s DSO alone can still lose to archive definitions,
# which ignore directed IEEE rounding on GNU/Nix toolchains. An archive only
# supplies symbols that are undefined when the linker reaches it, so force every
# libgcc.a binary128 helper. A helper first referenced later (for example by
# objects linked after these flags) would otherwise bind to the weak
# compiler_builtins definition inside libninjars.a, whose units are always pulled
# into the link for other symbols.
compiler-runtime:
	@test "$$(uname -s)" = Linux || { echo 'NinjaRS is currently supported on Linux with GNU Fortran'; exit 1; }
	@$(FC) --version | head -n 1 | grep -q 'GNU Fortran' || { echo 'NinjaRS currently validates compiler-runtime isolation with GNU Fortran on Linux'; exit 1; }
	@case "$$($(FC) -dumpmachine)" in *-linux|*-linux-*) ;; *) echo 'NinjaRS compiler-runtime isolation is currently validated on Linux'; exit 1 ;; esac
	@runtime_archive="$$($(FC) -print-file-name=libgcc.a)"; \
	  test -f "$$runtime_archive" || { echo 'GNU Fortran did not locate its libgcc.a runtime'; exit 1; }; \
	  helpers="$$($(NM) -g --defined-only "$$runtime_archive" 2>/dev/null | awk 'NF == 3 && $$3 ~ /^__[a-z]*(tf[0-9]|tf[a-z]i|[a-z]itf|tf[a-z]f2|[a-z]ftf2)$$/ { print "-Wl,--undefined=" $$3 }' | sort -u)"; \
	  test -n "$$helpers" || { echo 'Could not list the binary128 helpers of GNU Fortran libgcc.a with $(NM)'; exit 1; }; \
	  $(PYTHON) -c 'import shlex, sys; print(shlex.join(sys.argv[1:]))' $$helpers "$$runtime_archive" -lgcc_s > ninjars-link-before.txt

libninjars.a: rust mninjars.o
	cp "$(CARGO_TARGET_DIR)/release/libmadloop_ninjars.a" $@
	$(AR) rcs $@ mninjars.o

install: libninjars.a
	mkdir -p "$(PREFIX)/lib" "$(PREFIX)/include"
	cp libninjars.a mninjars.mod ninjars-native-libs.txt ninjars-link-before.txt "$(PREFIX)/lib/"
	cp ninjars.h mninjars.f90 "$(PREFIX)/include/"

check: libninjars.a
	$(CARGO) test --locked --features fenv-test-support -- --test-threads=1
	eval "set -- $$(cat ninjars-link-before.txt)"; \
	  $(FC) $(FFLAGS) smoke.f90 -I. "$$@" -L. -lninjars $$(cat ninjars-native-libs.txt) -o smoke
	./smoke

check-oem: libninjars.a
	$(PYTHON) tests/oem.py --lib "$(CURDIR)" --output "$(OEM_TEST_OUTPUT)"

clean:
	rm -f mninjars.o mninjars.mod libninjars.a smoke build.log ninjars-native-libs.txt ninjars-link-before.txt

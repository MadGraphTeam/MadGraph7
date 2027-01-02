---
title: Installation
parent: Getting started
nav_order: 1
description: "Install pyAmpliCol from PyPI or from source, check the installation, and fix the common installation problems."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Installation

pyAmpliCol is a Python package with a native runtime. On macOS and on Linux
x86-64 you install a prebuilt wheel with `pip` and need no compiler. This page
shows that installation, how to check it, how to build from source where no
wheel fits, and how to fix the problems you can meet on the way.

## Installation for MadGraph7

pyAmpliCol is developed inside the
[MadGraph7 repository](https://github.com/MadGraphTeam/MadGraph7) (in
`pyamplicol/`) and released together with MadGraph7, with the same version
number. MadGraph7 uses it for processes generated with the `[amplicol]`
matrix-element backend. Its installer works like the madspace one: by default
it installs into `pyamplicol/install` inside the MadGraph7 directory and leaves
the active Python environment untouched.

From the MadGraph7 command line:

```console
install pyamplicol
```

or directly:

```console
python pyamplicol/install.py            # interactive
python pyamplicol/install.py --bin      # wheel of the release (release tarballs)
python pyamplicol/install.py --source   # build from source
```

| Option | Meaning |
| --- | --- |
| `-y`, `--yes` | No prompts; reuse the previous install mode. |
| `--bin` | Install the wheel attached to this MadGraph7 release on GitHub, checked against the SHA-256 recorded in the tarball. Only available in release tarballs, where it is offered by default on platforms with a wheel. |
| `--source` | Build from source. |
| `-j N` | Parallel compilation jobs (`install pyamplicol` passes the `nb_core` option). |
| `--system` | Install into the active Python environment instead of `pyamplicol/install`. |
| `--clean` | Delete `pyamplicol/build` and `pyamplicol/install` first. |
| `--build-models` | Regenerate the prepared models instead of downloading them. |

A source build needs a C/C++ toolchain and the Rust version pinned in
`rust-toolchain.toml`. When `rustup` is not available, the installer installs
it into `pyamplicol/build/rust`, without touching `~/.rustup` or `~/.cargo`.
The Cargo build tree is kept in `pyamplicol/build`, so rebuilds after a source
change are incremental.

The prepared SM and SM+HEFT models shipped in the package are not stored in
Git. The installer downloads them from the MadGraph7 release (the release of
this version, else the latest one) and checks that they match the source tree.
When they do not, for example after a change to the model compiler, it
regenerates them locally, which takes one extra build. The same can be done by
hand with `tools/release/prepared_models_archive.py fetch` or `regenerate`.

After installing, the installer checks that Symbolica accepts pyAmpliCol's
library key (see [Symbolica licensing](#symbolica-licensing)). MadGraph7 also
warns when the installed package was built from different sources than the
ones in `pyamplicol/`; reinstall with `install pyamplicol -y` in that case.

## Install from PyPI

Use Python 3.11 or newer in a fresh virtual environment:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install pyamplicol
```

`pip` also installs the dependencies, among them Symbolica, which pyAmpliCol
needs to generate processes ([Symbolica](#symbolica-licensing) below).
pyAmpliCol does not depend on LHAPDF.

## Supported binary-wheel platforms

The wheels are `cp311-abi3` wheels: one wheel per platform serves Python 3.11
and every newer version.

| Platform | Architecture | Minimum system |
|---|---|---|
| macOS | Apple silicon (`arm64`) | macOS 11 |
| macOS | Intel (`x86_64`) | macOS 11 |
| Linux | `x86_64` | manylinux 2.28 (glibc 2.28) |

A wheel contains the Python extension and the native SDK for C, C++, Fortran
and Rust programs. To call pyAmpliCol from one of these languages you need
only that language's compiler: a C11 or C++17 compiler, a Fortran 2008
compiler, or the Rust release pinned in the repository's
[`rust-toolchain.toml`](https://github.com/MadGraphTeam/MadGraph7/blob/main/pyamplicol/rust-toolchain.toml)
(1.99.1); another Rust release fails to link
([C, C++, Fortran and Rust](native-apis.md#rust-2021)).

## Check the installation

```sh
python -c 'import pyamplicol; print(pyamplicol.__version__)'
pyamplicol doctor
pyamplicol self-test
```

`pyamplicol doctor` reports what pyAmpliCol finds: Python, the shipped model
files, the native extension, the native SDK, the state of Symbolica, and the
C, C++ and Fortran compilers. `pyamplicol self-test` runs the same checks of
the installation, then evaluates a tree-level process, a generated one-loop
process and two one-loop processes from artifacts shipped in the package, and
compares them with stored reference values (MadLoop for the one-loop ones).
It takes under a minute. Every row of its table reads `pass` on a
working installation. The next step is
[Quick start: tree level](quick-start.md).

## Symbolica licensing

Symbolica is a required dependency: pyAmpliCol imports it at startup and uses
it to generate processes and for Python evaluations in a precision other
than binary64. The native binary64 runtime that evaluates an artifact does
not import it.

When it is imported, pyAmpliCol registers its own Symbolica package key. While
that key is valid, everything pyAmpliCol does with Symbolica needs no personal
license. If the registration fails, Symbolica's own check decides: a valid
personal license (in the environment variable `SYMBOLICA_LICENSE`) permits
normal operation, and without one the restricted mode limits generation to
one worker and one Symbolica core. [Symbolica and licensing](symbolica-and-licensing.md) explains the
cases and how to request a personal license.

## GMP, MPFR and MPC in the wheels

The wheels link GMP, MPFR and MPC (GNU LGPL version 3 or later) statically
into the Python extension and into the C SDK archive, as a source build does;
the wheels ship no separate copy of these libraries. The source distribution
contains their sources and the recipe to rebuild and relink everything;
`THIRD_PARTY_NOTICES.md` in the repository gives the details.

## Install from source

Build from source when no wheel fits your platform, or to get native
libraries that link against the glibc of your machine. You need:

- Python 3.11 or newer;
- Rust 1.96 or newer; with `rustup`, the repository's `rust-toolchain.toml`
  selects the toolchain the project is tested with;
- a C and C++ toolchain, `make`, `m4` and `git` (GMP, MPFR and MPC are
  compiled from source);
- network access, for Python packages from PyPI, Cargo crates from crates.io,
  and the Cargo dependencies that `Cargo.lock` pins to revisions on GitHub;
- a Fortran compiler only if you build a Fortran program against the SDK.

To build from the source distribution published on PyPI, download and unpack
it, then install from its directory:

```sh
python -m pip download --no-deps --no-binary pyamplicol pyamplicol
tar -xf pyamplicol-*.tar.gz
cd pyamplicol-*/
python -m pip install .                                                # macOS
python -m pip install . --config-settings pyamplicol.host-wheel=true   # Linux
```

To build the latest MadGraph7 release from the repository instead, check out
its tag and fetch its prepared models:

```sh
git clone https://github.com/MadGraphTeam/MadGraph7.git
cd MadGraph7/pyamplicol
git checkout "$(git describe --tags --abbrev=0)"
python tools/release/prepared_models_archive.py fetch
python -m pip install .                                                # macOS
python -m pip install . --config-settings pyamplicol.host-wheel=true   # Linux
```

On Linux a plain `pip install .` asks for a manylinux 2.28 wheel, which a
machine with a newer glibc cannot build; `pyamplicol.host-wheel=true` builds a
wheel for the glibc of the building machine. The build runs in an isolated
environment: `pip` fetches the pinned build tools itself.

Inside MadGraph7, `python pyamplicol/install.py --source --system` does the
same, including the prepared models.

### Build a release wheel, or work on pyAmpliCol

The published wheels are built in a manylinux 2.28 container; that build, the
contributor installation (`just dev-install`) and the test suite are in the
[development documentation](../development/README.md#install-from-a-checkout).
A wheel built that way is installed alone in a fresh environment
(`python -m pip install dist/pyamplicol-*.whl`).

## Native libraries and glibc

On Linux, every native library records the glibc versions it needs, and the
dynamic loader refuses it on an older glibc. The wheels need glibc 2.28 or
newer. An installation from source links against the glibc of the machine
that builds it. The native libraries built from a checkout with the
repository's own toolchain need glibc 2.38 or newer. `ldd --version` shows the
glibc of a system.

pyAmpliCol checks this before it loads its extension. If the running glibc
lacks a version the extension needs, the import stops with
`NativePlatformError`, a `DependencyError`, instead of the loader's raw
message:

```text
pyamplicol.api.errors.NativePlatformError: Native library
.../pyamplicol/_rusticol.so needs the ELF version GLIBC_2.38, which this
process's glibc 2.36 does not define. Run it on a Linux system or container
whose glibc defines it (glibc 2.38 or newer); `ldd --version` shows the glibc
release. Or build pyAmpliCol's native libraries from source on this host so
that they link against its glibc (see 'Native libraries and glibc' in
docs/user/installation.md).
```

The error carries the same facts as attributes: `library`, `missing` (the
glibc versions the running glibc does not define), `required` (the newest
glibc release among them) and `found` (the running release). A
process that does not run on glibc, for example on musl, is named as such.
The remedy is either a system or container with a new enough glibc, or an
[installation from source](#install-from-source) on this machine, which links
against its own glibc.

C, C++ and Fortran programs that link the one-loop SDK library
`librusticol_loop_sdk.so` meet the same requirement without the Python
check. Linking on an older glibc fails with an undefined reference such as
``__isoc23_strtol@GLIBC_2.38``; a program linked on a newer glibc and run on
an older one stops before `main` with ``version `GLIBC_2.38' not found``.
Define `RUSTICOL_VIRTUAL_SHARED` when you compile a C or C++ client to get the
error at compile time instead ([C, C++, Fortran and Rust](native-apis.md)).

## Common installation issues

### `No matching distribution found`

No wheel fits your Python or your platform. Check both:

```sh
python -VV
python -c 'import platform; print(platform.system(), platform.machine())'
```

Use Python 3.11 or newer; on a platform without a wheel,
[install from source](#install-from-source).

### `pyamplicol: command not found`

The environment that holds the package is not active. Activate it, or run the
module through its Python:

```sh
. .venv/bin/activate
python -m pyamplicol --help
```

### Generated native driver cannot find `rusticol-config`

The command `rusticol-config`, which tells a C, C++, Fortran or Rust build
where the SDK is, belongs to the installed wheel. Activate the environment of
that wheel before you run `make`, or point `RUSTICOL_CONFIG` to the command:

```sh
prefix="$(python -c 'import sys; print(sys.prefix)')"
export RUSTICOL_CONFIG="$prefix/bin/rusticol-config"
make -C artifacts/pp_zjj/API/c run
```

### On NixOS, an import fails for `libstdc++.so.6`

The manylinux wheels of pyAmpliCol's dependencies, NumPy among them, need
`libstdc++.so.6` on the loader path, which NixOS does not provide by default.
Use `nix-ld`, or add the directory of your GCC runtime library to
`LD_LIBRARY_PATH` before you run `pyamplicol`.

[Troubleshooting](troubleshooting.md) covers problems after the installation.

## Where next

- [Quick start: tree level](quick-start.md): generate, inspect, evaluate and
  time a first process.
- [Quick start: one loop](one-loop-quick-start.md): a first one-loop matrix
  element.
- [Support](support.md): the supported platforms and how to report a problem.

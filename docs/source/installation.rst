Installation
============

Download the latest release tarball from the
`releases page <https://github.com/MadGraphTeam/MadGraph7/releases>`_, unpack it and
start the interface (replace ``X.Y.Z`` with the version you downloaded)::

    tar xzf MG7_vX.Y.Z.tar.gz
    cd MG7_vX_Y_Z
    ./bin/madgraph

Python 3.12 or higher with ``pip``, and a C++ compiler, are required. ``pip`` is what
installs madspace, pre-compiled or from source, so if MadGraph runs from a virtual
environment, activate it first. The ``madspace`` library is
installed automatically the first time you launch a run. To build it yourself instead,
run ``install madspace`` from the MadGraph7 prompt, or see the
:doc:`MadSpace installation instructions <madspace/installation>`.

For the optional TIRust/oneloopmaster MadLoop reduction backend, see
:doc:`TIRust installation and controls <tirust>`.

The ``pyamplicol`` package, used by the ``[amplicol]`` matrix-element backend, is
installed in the same way with ``install pyamplicol``; see the
:doc:`pyAmpliCol installation instructions <pyamplicol/user/installation>`.

NinjaRS for MadLoop
-------------------

NinjaRS, which uses oneloopmaster for the scalar integrals, is the fastest loop
reduction. On Linux it is installed together with Ninja and COLLIER by::

    install looptools

which is also what the first output of an NLO process proposes. Its compilation
takes ten to thirty minutes, and if it fails the other tools are used. The same
command updates NinjaRS when its sources have changed with a new version of
MadGraph7. It removes the files of the compilation (3 GB). To install NinjaRS
alone, run ``install ninjars``, and to rebuild it ``install ninjars --update``:
these keep them, which makes the next build faster.

The installer builds the pinned sources in ``vendor/ninjars/Cargo.lock``, tests
the installed Fortran interface in double and quadruple precision, and saves the
``ninjars`` library path. It requires GNU make, m4, C/C++ compilers and GNU
Fortran on Linux, and Rust/Cargo 1.96 or later. If there is no such Cargo, the
installer downloads a private Rust with `rustup <https://rustup.rs>`_ to
``HEPTools/.rust``, and leaves ``~/.rustup`` and ``~/.cargo`` as they are. The Fortran compiler must support ``REAL(16)``. The repository's pinned Nix
development shell provides these tools.

Once installed, NinjaRS is the first reduction of the processes with a Born,
before Ninja, COLLIER and CutTools. ``MLReductionLib`` in
``Cards/MadLoopParams.dat`` gives the order; for NinjaRS alone::

    #MLReductionLib
    8

Loop-induced processes keep COLLIER, Ninja and CutTools. ``UseQPIntegrandForNinjaRS`` controls
whether the NinjaRS high-precision rescue receives a numerator recomputed in
quadruple precision. The CLI checks accept ``--reduction=8``.

High-precision rescue and separated-pole evaluation use Symbolica through
NinjaRS's scoped library license, including the oneloopmaster calls made within
those operations. While that key is valid, concurrent MadGraph processes do
not need a personal Symbolica key for these NinjaRS operations. The library
does not change ``SYMBOLICA_LICENSE`` or authorize unrelated Symbolica work in
the calling application. If the library key expires or is revoked, Symbolica's
usual personal-license or restricted-mode rules apply; an upstream license
failure can terminate a process before MadLoop can try another backend.

For local development, supply source checkouts explicitly::

    install ninjars --source=/path/to/ninjars --oneloop-source=/path/to/oneloopmaster --jobs=4 --force

These sources are copied into an isolated build directory; the original
checkouts are left untouched. ``--force`` replaces an existing installation
only after the new one passes both precision checks. The default destination is
``HEPTools/ninjars``; ``--prefix`` or ``heptools_install_dir`` selects another
HEPTools prefix. Build failures retain their log in the reported staging
directory. A successful installation retains its build log and exact Cargo
manifest and lockfile. The Cargo target directory is ``CARGO_TARGET_DIR``,
``CARGO_BUILD_TARGET_DIR`` or ``build.target-dir`` from a Cargo configuration
if one is set, and otherwise ``.ninjars-build-cache`` under the installation
prefix. Cargo intermediates follow Cargo's own build-dir setting
(``CARGO_BUILD_BUILD_DIR``, or ``build.build-dir`` in a Cargo configuration),
which the installer leaves unchanged; without one, they stay in the target
directory. Cargo builds in ``.ninjars-workspace`` under the prefix, a fixed
path, so a build-dir keyed on the workspace path (``{workspace-path-hash}``) is
reused by later installations into that prefix. That build-dir stays in Cargo's
cache when the prefix is deleted; the installer reports where it is. Where the
filesystem supports file locks, a second installation into the same prefix is
refused while one is building there; otherwise the installer warns, and
installations into one prefix must not overlap. Earlier installers kept
intermediates in ``.ninjars-build-cache/build``, which the next installation
with the default target directory removes; with another target directory,
delete its ``build`` subdirectory by hand.
The installation includes ``include/mninjars.f90`` and ``include/ninjars.h``
alongside the compiled Fortran module in ``lib``.

Both standalone Fortran and aMC@NLO exports support NinjaRS. With
``set output_dependencies internal``, the exporter copies its archive, Fortran
module, available interface sources and link metadata into the output directory.
The generated makefiles still require the target platform's native
compiler/runtime libraries.

The linker must resolve GNU Fortran's arithmetic helpers before loading the
Rust static archive. Otherwise Rust's compiler builtins can replace the
``REAL(16)`` helpers and change directed IEEE rounding. Generated standalone
and aMC@NLO makefiles enforce this ordering using ``ninjars-config.json``.
The installer also checks directed quadruple-precision rounding. An older
installation without this link-order metadata must be rebuilt with
``install ninjars --force``, followed by regeneration or relinking of its
generated processes.

For a manual Fortran link, use both installed flag files in this order::

    gfortran caller.f90 -I"$PREFIX/lib" \
      $(cat "$PREFIX/lib/ninjars-link-before.txt") \
      "$PREFIX/lib/libninjars.a" \
      $(cat "$PREFIX/lib/ninjars-native-libs.txt") -o caller

Here ``PREFIX`` is the NinjaRS installation directory, usually
``HEPTools/ninjars``. The current validated compiler-runtime policy is
GNU Fortran on Linux and places ``-Wl,--undefined=`` flags for every binary128
helper in the compiler's static ``libgcc.a``, then that archive (the path
``gfortran -print-file-name=libgcc.a`` reports), then ``-lgcc_s``, before the
archive. The flags make the linker take each helper from ``libgcc.a`` even when
it is first referenced by an object linked after the NinjaRS flags.
``-lgcc_s`` alone is not enough on some toolchains, for example GNU Fortran on
Nix: the archive's own binary128 helpers still win and the installer's rounding
check fails. Installations that record only ``-lgcc_s`` passed that check on
their own toolchain and remain usable; ``install ninjars --update`` switches
them to the current order. If the recorded ``libgcc.a`` disappears later (a GCC
upgrade or a Nix garbage collection), NinjaRS reports itself unavailable until
it is reinstalled. Additional platforms require validation of their
compiler-runtime resolution.

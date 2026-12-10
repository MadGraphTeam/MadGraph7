TIRust for MadLoop
=================

TIRust is the optional tensor-integral reduction backend numbered ``9``.
It uses oneloopmaster for scalar integrals and a Fortran interface for
MadLoop's numerator contraction. Installing it does not change MadLoop's
default reduction choices.

Installation and selection
--------------------------

From the MadGraph7 prompt::

    install tirust

The installer builds pinned dependencies, applies the repository's checked
pole-evaluation patches to isolated copies, and tests the installed Fortran
interface before publishing it. The supported build environment is GNU
Fortran on Linux with binary128 support, Rust/Cargo 1.96 or later, C/C++
compilers, GNU make, Git, patch, and the GMP/MPFR build dependencies. The pinned
Nix development environment supplies these tools. macOS builds the same bridge
as a ``.dylib``; that build is not yet qualified. The installer checks the
platform, GNU Fortran and the Rust version before it builds anything.

For the supplied local checkouts, launch MadGraph from its repository root
and use::

    install tirust --source=../references/TIRust --oneloop-source=../references/oneloopmaster --jobs=4

Sources are copied before building; the original checkouts are not modified.
``--update`` (or ``--force``) rebuilds an installation. ``--prefix`` selects
the HEPTools parent directory. A failed build or smoke test preserves the
previous installation; the error identifies the retained build log.

The Cargo target directory is ``CARGO_TARGET_DIR``, ``CARGO_BUILD_TARGET_DIR``
or ``build.target-dir`` from a Cargo configuration if one is set, and otherwise
``.tirust-build-cache`` under the prefix. Cargo intermediates follow Cargo's
own build-dir setting (``CARGO_BUILD_BUILD_DIR``, or ``build.build-dir`` in a
Cargo configuration), which the installer leaves unchanged; without one, they
stay in the target directory. Cargo builds in ``.tirust-workspace`` under the
prefix, a fixed path, so a build-dir keyed on the workspace path
(``{workspace-path-hash}``) is reused by later installations into that prefix.
That build-dir stays in Cargo's cache when the prefix is deleted; the installer
reports where it is. Where the filesystem supports file locks, a second
installation into the same prefix is refused while one is building there;
otherwise the installer warns, and installations into one prefix must not
overlap. Earlier installers kept intermediates in
``.tirust-build-cache/build``, which the next installation with the default
target directory removes; with another target directory, delete its ``build``
subdirectory by hand.

Select TIRust in a generated ``Cards/MadLoopParams.dat``::

    #MLReductionLib
    9|6|7|1

This example starts with TIRust and allows the existing backends to rescue
unstable points. ``9`` selects TIRust alone. CLI checks accept
``--reduction=9``. Keep the actual backend/precision counters when comparing
performance, since a rescued point may have used a different library.

Controls
--------

.. list-table::
   :header-rows: 1
   :widths: 32 16 52

   * - Parameter
     - Default
     - Meaning
   * - ``LoopPoleMode``
     - ``-1``
     - Legacy behaviour; for TIRust this retains UV and IR. Explicit modes
       ``0``, ``1``, ``2``, ``3`` select both, UV, IR, or neither.
   * - ``TIRustComputeFinite``
     - ``.TRUE.``
     - Compute the finite tensor coefficient. Disabling it is only for
       explicit tensor diagnostics, not a complete physical amplitude.
   * - ``UseQPIntegrandForTIRust``
     - ``.TRUE.``
     - Recompute the numerator in quadruple precision during QP rescue.
   * - ``TIRustGlobalCache``
     - ``-1``
     - Enable all qualified topologies. ``0`` disables reuse; a positive
       value limits reuse to that propagator count.
   * - ``TIRustCacheMaxBytes``
     - ``268435456``
     - Per-context numerical cache budget. A full cache stops insertion
       without changing the computed values.

``LoopPoleMode`` retains ordinary finite terms, including rational terms,
and does not change counterterms or R2. All selected rescue backends must
support an explicit UV/IR selection. For example, ``9|8|7`` can be used with
``LoopPoleMode=1``. Selecting no poles while also disabling finite evaluation
is an invalid request.

Profiling
---------

After installing the comparison libraries, launch the actual ``check profile``
command from the checkout root with GNU Fortran optimization set before any
export or compilation::

    FFLAGS='-w -fPIC -O3' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -B bin/madgraph

Generated ``Source/make_opts`` sets its default ``FFLAGS`` only when undefined.
The environment therefore supplies ``-O3`` to generated MODEL, DHELAS, process
routines and profiling drivers; makefile include and fixed-line-length flags
are still appended. Preserve compiler commands and verify ``-O3`` for all four
groups. The polynomial routine's separate ``-O3`` rule is insufficient evidence
of an optimized full build.

Use fresh profiling outputs and the standard legacy filtered configuration::

    set nb_core 1
    import model loop_sm
    check profile 10 u u~ > z g g g [virt=QCD] --reduction=8 --loop_pole_mode=-1 --split_orders=-1 --energy=1000 --tirust_qp_integrand=true --tirust_cache=-1 --seed=20261112
    check profile 10 u u~ > z g g g [virt=QCD] --reduction=9 --loop_pole_mode=-1 --split_orders=-1 --energy=1000 --tirust_qp_integrand=true --tirust_cache=-1 --seed=20261112

A reduction list times only its first backend; the separate stability analysis
can compare its members. ``set nb_core 1`` keeps compilation serial. Setting
``FFLAGS`` does not invalidate old objects. Use a fresh output, or rebuild MODEL,
DHELAS, every process object and the driver before using ``-reuse``; otherwise
an old unoptimized object can survive the flag change.

The integer ``10`` selects the stability sample, not the timing count. Legacy
``LoopPoleMode=-1`` retains ``HelicityFilterLevel=2`` and learns the normal
helicity and loop filters. Compare the **full helicity-sum time**: it includes
the physical sum while skipping learned zero/equivalent configurations. The
single-helicity time is separate. ``FULL−SKIP`` estimates reduction time from
separate full and numerator-only runs, rather than timing a reducer call.
Reused-export initialization may be unavailable rather than zero.

``check profile`` preserves COLLIER's default UV/IR pole flags, both true. The
separate ``check timing`` wrapper disables those flags by default unless supplied.
Retain the effective cards. Explicit ``--loop_pole_mode=0`` remains supported,
but disables learned filters and evaluates every helicity and loop group. It
has a different workload; its configured single helicity can contribute zero
and is labeled unverified. This reproduction example implies no measured timing.

Stock timing uses fixed-DP MadLoop mode. TIRust may internally retry DP-input
tensors at 106-bit DD, 256 or 512 bits, so accepted 213 is a transport code, not
proof of native-DP-only arithmetic. Genuine QP-input transport 323 remains
separate from recomputing a QP numerator, which also requires the effective
``UseQPIntegrandForTIRust`` card. The stock driver does not emit optional route
counters; its timed internal routes remain unknown. Bridge counters also do
not cover coefficients reused by Fortran caches.

``LOCAL_FINAL_VALIDATION_TODO.md`` in the benchmark workspace (see
``docs/tirust-benchmarks.md``) describes an optional paired full-amplitude
timing with natural stability/rescue. It is not a merge condition.
The benchmark report keeps this timing's measurements and initialization
separate from stock profile timings.

Poles-only diagnostics
----------------------

The poles-only executor uses oneloopmaster-generated pole kernels and
truncated tensor arithmetic. It preserves UV/IR separation, including
scaleless cancellations, and double-pole contributions to simple poles.
It does not silently compute the full result and discard the finite part.

Generated subprocesses expose ``<prefix>TIRUST_TENSOR_DIAGNOSTIC`` and its
``MP_TIRUST_TENSOR_DIAGNOSTIC`` counterpart. With
``TIRustComputeFinite=.FALSE.`` they return the selected simple/double-pole
tensor coefficients, set the unevaluated finite slot to NaN, and report
success through ``STABLE``. They perform no numerator contraction or
counterterm addition. Normal amplitude and Monte Carlo entrypoints reject
this partial mode with a nonzero error exit.

The initial interface domain is ordinary undotted integrals with one through
six propagators and ranks zero through six. Unsupported requests are
reported to the reduction dispatcher. The QP bridge preserves binary128
input values and evaluates with 256-bit MPFR working precision; final
numerator contraction remains in Fortran QP. Independent MadLoop checks
remain responsible for deciding numerical stability.

Exports and reproducibility
---------------------------

Standalone and NLO exporters include the Fortran adapter and an isolated
TIRust shared library. ``set output_dependencies internal`` copies the
required artifacts into the generated output and uses relative runtime
library paths. Keep these artifacts together when moving an output.

The installation manifest records source revisions, patch and native-artifact
hashes, ABI version, precision capabilities, compiler and runtime link flags.
Its dependency pins intentionally remain separate from the existing NinjaRS
installation. Upstream dependency licensing requirements still apply.

The process matrix, raw evidence, Typst source, and report reproduction
instructions are distributed as a release bundle, described in
``docs/tirust-benchmarks.md``; ``tools/tirust_benchmark_bundle.py restore``
places them in the ignored workspace ``docs/benchmarkfolder``. The prior
NinjaRS study is described in ``doc/ninjars-benchmarks.md``. A benchmark report
marked incomplete is not a completed numerical or performance qualification.

Known issues
------------

Nearly collinear high-energy legs (`huashengshao/TIRust#66
<https://github.com/huashengshao/TIRust/issues/66>`_): a rank-2 or rank-3
triangle with two lightlike legs of energy W at a small angle loses about
u (W/Q)² in binary64, where Q² is the small invariant of the leg pair and u
the unit roundoff. Neither the Gram gate nor MadLoop's same-frame stability
check sees this loss. At TIRust pin ``1c130a81``, ``e+ e- > mu+ mu- a a``
with a nearly collinear photon pair is accepted in DP (``213``) while up to
2.1e-4 off with ``MLStabThres=1e-6``. Setting ``NRotations_DP`` to ``1``
catches these points and rescues them in QP, at about 1.7 to 1.9 times
TIRust's time per point. ``docs/tirust.md`` gives the measurements.

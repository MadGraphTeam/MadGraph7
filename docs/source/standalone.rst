Standalone matrix elements
==========================

``output standalone`` writes the matrix elements of a process as a C++ library
(the MadMatrix code, the default matrix-element code of MadGraph7) with a driver
that evaluates them on phase-space points, without the integration and the event
generation of ``output`` (``mg7``) or ``output madevent``. ``output
standalone_fortran`` is the Fortran equivalent, as in MG5_aMC@NLO::

    generate g g > t t~ g
    output standalone my_ttxg

A process with a particle of spin 3/2 or 2 (gravitino, graviton) is refused, as it is by
``output mg7``: use ``output standalone_fortran``.

Each subprocess gets a directory ``SubProcesses/P1_*`` holding the generated code
(``CPPProcess.cc``, ``EvaluateDiagrams.inc``, the colour data), a ``makefile`` and
``check_sa.cc``, the driver.

Building
--------

In a ``P1_*`` directory, ``make`` builds the process library and ``check_sa.exe``.
Two variables select the build; they are part of the library name, so several
builds coexist::

    make BACKEND=auto FPTYPE=v          # the defaults
    make BACKEND=simd_256 FPTYPE=d -j8

``BACKEND``
    ``scalar``, ``simd_128``, ``simd_256``, ``avx512y``, ``simd_512``, ``cuda`` or
    ``hip``. ``auto`` picks the widest SIMD flavour the host supports (``simd_128``
    on Apple silicon). The resolved choice is written to ``.resolved-backend``.

``FPTYPE``
    ``d`` (double precision everywhere), ``f`` (single), ``m`` (amplitudes in
    double precision, colour algebra in single precision), ``v`` (the default:
    single-precision amplitudes with double-precision momenta and denominators),
    ``dd`` (double-double reference, CPU, CUDA and HIP backends). Compare
    ``m``, ``f`` and ``v`` with ``d``, and ``d`` with ``dd``, by
    ``check precision m f v d | <process>``.

The flags are ``-O3 -std=c++20 -ffast-math`` (``OPTFLAGS`` for the optimisation
level); the compiler is ``CXX`` (``c++`` by default). ``dd`` builds use
``-fno-fast-math -ffp-contract=off`` instead of ``-ffast-math``, and are not
supported with ``nvc++``. On x86-64, ``dd`` builds for ``scalar`` and
``simd_128`` add ``-mfma`` if the build host has FMA3 (``scalar`` also gets
``-fno-tree-vectorize``), otherwise they call the exact but slower libm ``fma``.
Such a binary needs FMA3 on the machine that runs it too.

Helicity recycling
------------------

The plain code evaluates every wavefunction once per helicity configuration.
``--hel_recycling=True`` at output time builds each wavefunction once per copy
(a wavefunction depends only on the helicities of the external legs it descends
from), skips the amplitudes that vanish at a helicity and folds the others into
per-helicity tables, as the helicity recycling of madevent does. It is on by
default in the ``standalone``, ``mg7`` and ``madevent`` outputs (``--hel_recycling=False``
keeps the plain code) and off in ``standalone_fortran``::

    output standalone my_ttxg --hel_recycling=True

A warm-up at the end of the output builds a scalar double-precision probe of the
plain code and runs it on 64 RAMBO points to find the good helicities and the
amplitudes that are only a cancellation zero at each; the recycled code is written
for those. The log says what it built::

    INFO: hel_recycling: P1_gg_ttxg builds 32 helicity rows of 32, dropping 64 (helicity, amplitude) pairs that vanish

The good helicities are chosen as madevent does: a helicity is kept if its
:math:`|M|^2` exceeds ``limhel``/ncomb of the sum over helicities at one of the points,
with ``limhel`` = 1e-14 for the warm-up and 1e-8 at run time. With a massive
external leg, every helicity that is not exactly 0 is kept instead, and the list
is closed over the legs whose helicity states mix under a boost (massive legs
with spin), so that it holds in every frame. With crossing, one list serves the
base process and every crossing it folds: each row of the crossing table is
evaluated too, a crossing that moves a mass on points of its own masses. Where the
process has no phase space at all (a decay below threshold, whose momenta are off
shell), every helicity is kept. A flavor-merged matrix element is scanned for every
flavor it serves: it keeps the union of their good helicities and, as the
Fortran output does (``GOODHEL(NCOMB,NFLAV)``), the list of each flavor, every
crossing of it together. The CPU builds skip, for a SIMD page of one flavor, the
rows of the union that flavor does not have (UMAMI sorts the events of a call so
that a page holds one flavor): in ``p p > w+ j j``, ``d d~ > w+ s c~`` has 6 good
helicities of the 15 that ``q q~ > w+ q q~`` keeps. A GPU build evaluates the
union for every flavor, the lanes of a warp carrying different flavors. At run time they
are chosen as in the Fortran standalone output, on the events the library is
called with: every helicity is evaluated on the first 16 events, and the ones that
contribute to one of them are kept for the rest of the run (or until a parameter
is changed through UMAMI). They are thus chosen at the energies and in the frame
the matrix element is used at. An ``mg7`` run chooses them before the run
instead, from its cards: an instance of a CPU build of each library (a scalar
double-precision one for a run on a GPU) evaluates every helicity on 16 RAMBO
points (per row of the crossing table) of the collider of the run card, half in
the partonic centre-of-mass frame
and half in the lab frame, at its centre-of-mass energy or, when the beams have
PDFs, ISR or beamstrahlung, from just above the threshold of the process up to
it, and every instance of the run, on every thread and device, is given that
choice (``madmatrix_choose_good_helicities``, ``madmatrix_get_helicity_choice``,
``madmatrix_set_helicity_choice``; the choice also carries whether the C-parity
dedup of the CPU builds holds, which an instance that is given a choice cannot
test itself, and the good helicities of each flavor of a flavor-merged matrix
element). It then depends on the cards only, and a run on a GPU evaluates the
helicities of a run on a CPU. A helicity that is a power of m/sqrt(s) below the
others matters near threshold only: the all-plus helicities of g g > h g in the
``heft`` model are (m_H^2/s)^4 of the rest, 1e-14 at 13 TeV, 1e-9 at 1.5 TeV and
20% at 150 GeV (they are kept at any energy there, the Higgs being massive, but a
relative cut on points at one energy would drop them).
The warm-up chooses its rows instead on RAMBO points spread in energy from just
above the threshold of the process to 1.5 TeV, half of them boosted along the
beams when an incoming parton comes from a PDF: the matrix element is then called
in the lab frame, where the helicity of a massive leg is not boost invariant, so a
configuration that vanishes in the partonic centre-of-mass frame can contribute
there (gg > t t~ builds 16 rows where madevent keeps 12). A row that the run time
finds and the warm-up did not is computed without recycling.

Two limits keep the recycled code where it is faster than the plain one:

``--hel_recycling_max=<n>``
    Statements of the recycled block above which the output keeps the plain code
    (default 300000, 0 for no limit; ``WARNING: ... written WITHOUT recycling``
    in the log). Code that size no longer runs from the caches. gg > 5g is above
    it (426k statements).

``HRMAXMB=<n>`` (make variable or environment variable at build time)
    Size of the recycled tables per SIMD page, in MB, above which the build takes
    the plain helicity loop at run time, printing ``INFO: --hel_recycling is not
    used by this build`` once (default 10, 0 for no limit). The recycled build
    moves a fixed amount of memory per event, which wider SIMD does not make
    cheaper; with two threads per core a smaller limit can be faster, with few
    busy cores a larger one.

Other options: ``--hel_recycling_chunk=<n>`` (statements per function when the
block is cut up, default 200), ``--hel_recycling_jamp=rows|fold|expanded`` (how
the colour flows are made), ``--hel_recycling_tables=False`` (straight-line code
instead of tables). A ``cuda`` or ``hip`` build of the same output is the plain
matrix element.

Derivatives with respect to the model parameters
------------------------------------------------

An output written with ``--derivatives=True`` can also be built with ``DUAL=1``::

    output standalone my_uuxzz --derivatives=True

.. code-block:: bash

    cd my_uuxzz/SubProcesses/P1_uux_zz
    make lib DUAL=1

This makes a second library (``lib/libmadmatrix_*_dual.so``) next to the plain one,
which is unchanged. One evaluation of it returns :math:`|M|^2` and its derivative along
one direction in the inputs of the ``param_card`` (masses, widths, couplings), at fixed
momenta and fixed :math:`\alpha_s`. The derivative is exact to rounding: no parameter is
shifted. On top of what the plain library has:

``umami_set_parameter_derivative(handle, name, t)``
    Component of the direction along the parameter ``name`` (0 for each of them at
    first). The derivative is :math:`\sum_i t_i\,\partial |M|^2/\partial p_i`; the
    parameters that the model computes from the :math:`p_i` follow. A parameter that is
    not an input of the ``param_card``, and ``aS``, are refused.

``UMAMI_OUT_MATRIX_ELEMENT_DERIVATIVE``, ``UMAMI_OUT_SQUARED_ORDERS_DERIVATIVE``
    Outputs of ``umami_matrix_element``: the derivatives of ``UMAMI_OUT_MATRIX_ELEMENT``
    and ``UMAMI_OUT_SQUARED_ORDERS``, laid out as these are. With
    ``UMAMI_IN_HELICITY_INDEX`` they are those of the helicity of each event.

``madmatrix_get_parameter_derivative(handle, name, &re, &im)``
    The derivative of any parameter or coupling along the direction.

This interface is provisional. ``DUAL=1`` works with the CPU backends and
``FPTYPE`` ``d``, ``f``, ``m`` and ``v``; it is refused with ``cuda``, ``hip``,
``FPTYPE=dd`` and ``DENSITY=1``. It does not use helicity recycling. The mass of an
external particle that is zero has no derivative: the evaluation returns an error.

Four-gluon vertices
-------------------

The ``standalone`` and ``mg7`` outputs and the real emission of an NLO output do not
compute the diagrams with a four-gluon vertex. Each gluon current made of two other gluons
then also carries their antisymmetric product, and the next three-gluon vertex uses
it to add the four-gluon one, which has the same colour factor. The matrix element
is unchanged, with fewer amplitudes to compute: 15 instead of 45 for gg > 3g, 105
instead of 510 for gg > 4g. ``--gluon_tensor=False`` computes all the
diagrams; ``--gluon_tensor=auto`` does so below five external gluons, a pair of
quarks counting as one.

The diagrams are kept when the gluon vertices of the
model are not exactly those of QCD, in the FD and axial gauges, with split
amplitude orders, when the process keeps only some of its diagrams (a required
or forbidden gluon propagator), and when a diagram with a four-gluon vertex is an
integration channel (every diagram has a contact vertex). The single-diagram weights of the multi-channel
integration are those of the diagrams that remain, so the integration of an
``mg7`` output is not the same point by point; its result is. The Born of an NLO
process keeps its diagrams: they give the weights of the integration channels.

Reference momenta of the external wavefunctions
-----------------------------------------------

``--axial_gauge=True`` builds the polarisation vectors of the massless vector
bosons in the axial gauge of another external leg, one reference momentum shared
by all the massless vector bosons of a gauge group (a coloured massless particle
for the gluons, a charged one for the photons, initial state first, then a
massless fermion before a vector boson; the reference particle takes the next
candidate), and quantises the spin of the massive final-state fermions along the
reference shared by at least two of the massless vectors they couple to, instead
of along their momentum. Whole diagrams and helicity configurations then vanish
and are removed by the helicity recycling; the helicity-summed :math:`|M|^2` is unchanged
(exactly for the spin axis; to the gauge dependence of a fixed width for the
reference momenta). The two spin states of such a fermion are not helicity
states: its helicity is written as 9 (unknown) in event files, and a density
matrix (``--density``) is refused for it::

    output standalone my_ttxg --hel_recycling=True --axial_gauge=True
    output standalone my_ttxg --hel_recycling=True --axial_gauge=True --fermion_reference=False

``--fermion_reference=False`` keeps the massive fermions in the helicity basis (it
is implied for a polarised process and with ``--density``). The option is also
accepted by ``output madevent``, ``output standalone_fortran`` and ``output``
(``mg7``); ``check gauge`` and ``check brs`` compare the result with the default
choice (column ``Reference``).

The driver
----------

``check_sa.exe`` has two modes. ``matrix`` (the default) evaluates one RAMBO
point, identical to the one of the Fortran and C++ ``check`` drivers at the same
energy, and prints the momenta and the matrix element::

    ./check_sa.exe                 # 1000 GeV
    ./check_sa.exe matrix 500

``perf`` evaluates ``nblocks * nthreads`` events per iteration for ``niter``
iterations on one flavour, and prints throughput counters; the parameters,
``alpha_s`` included, come from ``../../Cards/param_card.dat``::

    OMP_NUM_THREADS=1 ./check_sa.exe perf --energy 1000 1 2000 100

``TotalTime[MatrixElems] (3)`` and ``EvtsPerSec[MatrixElems] (3)`` time the
matrix-element call alone (random numbers and RAMBO excluded); the first iteration
includes the good-helicity scan. The RAMBO seed is fixed, so two builds of the same
process see the same points. Per-event files (``--dump-me``, ``--dump-momenta``,
``--momenta``, ``-e <file.lhe>``, ``--alphas``, ``--flavors``, ``--rnd-hel``) read
or write one raw ``double`` (or ``int``) per event; ``./check_sa.exe --help``
lists them. ``MG_DUMP_GOODHEL=1`` in the environment prints the good helicities of the warm-up probe build (``HRPROBE=1``).

One-loop processes
------------------

For a virtual correction, ``output standalone`` writes the C++ virtual of MadMatrix,
the one of an NLO output with ``--me_exporter=mg7``::

    generate g g > t t~ g [virt=QCD]
    output standalone my_ttxg_loop

``output standalone_fortran``, and ``output`` without a format, write the Fortran of
MadLoop. ``output standalone`` writes it too, with a warning that gives the reason, when
MadMatrix cannot evaluate one of the processes: a loop-induced process (no Born),
polarised beams, a particle of spin 3/2 or 2, ``--density``, ``loop_optimized_output
False``, ``loop_color_flows True``, ``-noclean`` on an existing directory. A script that
reads the Fortran files should ask for ``standalone_fortran``.

Each process has a directory ``SubProcesses/P0_*`` with the generated numerator
(``LoopNumerator.h``) and couplings (``LoopCouplings.h``); ``PMM_V`` holds what the
processes share. ``make`` in ``P0_*``, or in ``SubProcesses`` for all of them, builds the
library and ``check_sa.exe``. The virtual exists for the CPU backends in double precision
(``FPTYPE=d``, the default here); the points that are unstable in double precision are
evaluated again in quadruple precision.

The integrand reductions are the libraries that MadLoop would use (CutTools, Ninja,
COLLIER, and NinjaRS or TIRust when they are installed), and
``Cards/MadLoopParams.dat`` selects them (``MLReductionLib``) and sets the stability
threshold (``MLStabThres``), as for the Fortran. It is read when the program starts:
nothing has to be compiled again.

``check_sa.exe`` evaluates by default one RAMBO point, the one of a tree-level output at
the same energy, for each flavour of the process::

    ./check_sa.exe                 # 1000 GeV
    ./check_sa.exe matrix 500

It prints the Born, the finite part and the single and double poles, their ratios to the
Born times :math:`\alpha_s/(2\pi)`, the relative accuracy, and the return code of MadLoop
(:doc:`madloop_return_codes`) with the reduction library that gave the answer. The
renormalisation scale is the centre-of-mass energy (``--scale`` changes it).

``perf`` measures the time per event on one thread, for several numbers of events per
call, for the sum over the helicities and for one helicity::

    ./check_sa.exe perf --events-per-call 1,2,4,8 --repeat 5

The columns are the total, the numerator and the Born (``kernel``), the reduction
libraries with their scalar integrals (``reduction``), the points in quadruple precision
(``rescue``) and the rest (``glue``). NinjaRS and TIRust keep scalar integrals, which
events at one energy share: ``--energy-max <GeV>`` spreads the energies, as in a run with
parton densities. ``--momenta <file>`` reads the points and
``--dump <file>`` writes the results; ``./check_sa.exe --help`` lists the options and the
formats.

The ``check`` program of the Fortran output prints the result at another point. To compare
the two, write the momenta in its ``PS.input`` and set ``READPS`` in ``check_sa.f``.

The library has the UMAMI interface of the tree-level ones (``umami.h``). A call of
``umami_matrix_element`` takes the momenta and the renormalisation scale of each event,
and returns the Born, the finite part, the poles, the accuracy and the return code;
``backend/common/LoopUmami.h`` lists its inputs, outputs and parameters.

Calling ``standalone_fortran`` from Python
------------------------------------------

The Fortran standalone output can be built as an ``f2py`` module and called
from Python, with a flavour selector for merged particles; see
:doc:`standalone_python`.

.. toctree::
   :hidden:

   standalone_python

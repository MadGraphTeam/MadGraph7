MadGraph7 documentation
=======================

MadGraph7 is the next major release of the MadGraph event generator. Its new features
include vectorization and GPU support for matrix element evaluation and phase-space
sampling, machine-learning-accelerated phase-space integration and sampling through
MadNIS, and more accurate handling of spin correlations in MadSpin.

Scope
-----

The MadGraph7 workflow covers leading-order event generation. The LO workflow from
MG5_aMC@NLO is still reachable through the ``output madevent`` mode. The NLO workflow
is that of MG5_aMC@NLO, with the matrix elements of MG7 (:doc:`nlo_output`). The AmpliCol backend is available for the
MG7 output: ``generate p p > j j j [amplicol]`` takes the matrix elements from AmpliCol
instead of Feynman diagrams (see the pyAmpliCol pages below).

The previous major version, MadGraph5_aMC@NLO, remains available from the
`MadGraph5_aMC@NLO repository <https://github.com/mg5amcnlo/mg5amcnlo>`_ and
`Launchpad <https://launchpad.net/mg5amcnlo>`_.

.. toctree::
   :maxdepth: 1
   :caption: Usage
   :hidden:

   installation
   first_steps
   run_card
   madevent_to_mg7
   gridpacks
   cluster
   custom_functions
   standalone
   diagram_filters
   event_stream

.. toctree::
   :maxdepth: 1
   :caption: NLO and MadLoop
   :hidden:

   nlo_output
   nlo_hel_recycling
   real_channels
   loop_pole_selection
   madloop_return_codes
   ninjars_benchmarks
   tirust

.. toctree::
   :maxdepth: 1
   :caption: MadSpace
   :hidden:

   madspace/installation
   madspace/examples
   madspace/umami-api
   madspace/python-api
   madspace/cpp-api

.. toctree::
   :maxdepth: 1
   :caption: pyAmpliCol
   :hidden:

   Overview <pyamplicol/README>
   pyamplicol/user/getting-started
   pyamplicol/user/guides
   pyamplicol/user/one-loop
   pyamplicol/user/interfaces
   pyamplicol/reference/index
   pyamplicol/user/troubleshooting
   pyamplicol/user/about
   pyamplicol/development/README

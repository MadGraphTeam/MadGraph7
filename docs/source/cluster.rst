Cluster mode
============

The training of the subprocesses of a process is independent, but a normal run does it one
subprocess after the other. In cluster mode, the subprocesses are trained in parallel on a
batch system, and the events are generated in parallel as well. It is built on
:doc:`gridpacks`, and steered by the ``[cluster]`` section of the :doc:`run card
<run_card>`. It is off by default, and the cluster sections are then left out of
``Cards/run_card.toml``: ``set cluster.enable true`` (or ``update cluster``) at the launch prompt adds them. The cluster
setup of a site, like its batch system and queues, goes into the cluster sections of
``input/default_run_card_mg7.toml``: a run card without these sections takes their values
whenever it is loaded, so they also hold for processes created before.

.. code-block:: toml

    [cluster]
    enable = true
    type = "slurm"
    train_extra_args = "--gres=gpu:1"
    events_per_job = 100000

    [cluster_train]
    run.device = ["cuda"]

    [cluster_deploy]
    run.device = ["cpu"]
    run.cpu_thread_pool_size = 8

and start the run as usual, with ``launch`` or ``bin/generate_events``. The command waits
until everything is done.

How it works
------------

1. **Training.** One batch job per subprocess (or merge group, see
   ``merge_subprocesses``) runs the survey and the training, here on the device set in
   ``[cluster_train]``, and saves the data of a gridpack. Use ``subprocesses_per_job`` to
   train several small subprocesses in one job.
2. **Merging.** The gridpacks of all jobs are merged into one with all channels. The
   libraries of the matrix elements are compiled on the machine that you launch from, for
   the devices of both passes.
3. **Generation.** The merged gridpack is run by one job per ``events_per_job`` events,
   each with another seed, on the devices set in ``[cluster_deploy]``.
4. **Combining.** The events of the jobs are concatenated and written as an ordinary run
   to ``Events/<run_name>_NN``, in the ``output_format`` of the run card. The cross
   section is the mean of the cross sections of the jobs weighted with their number of
   events, which is what the concatenated events measure, and its error follows from the
   independence of the jobs. The LHE post-processing of the ``[output]``
   section (``time_of_flight``) is run on the result.

With ``mode = "gridpack_only"``, the run stops after the merging and the merged
gridpack is written to ``Events/<run_name>_NN/gridpack``. It is a normal gridpack, see
:doc:`gridpacks`.

The logs and results of the jobs are kept in ``Events/<run_name>_NN/cluster``. The gridpacks
of the training jobs and the event files of the generation jobs are removed once they are
merged or combined.

Settings of the passes
----------------------

The ``[cluster_train]`` and ``[cluster_deploy]`` sections set how the jobs of each pass
run. They hold run card settings as ``<section>.<key>``, which replace those of the
section for the jobs of that pass; a setting that is not given keeps its value. Only the
settings of how a job runs, which leave its result unchanged, can be set this way:

- ``run``: ``device``, ``cpu_mode``, ``madspace_cpu_mode``, ``cpu_thread_pool_size``,
  ``gpu_thread_pool_size``, ``combine_thread_pool_size``, ``use_pigz``,
  ``lhe_compression``, ``lhe_gzip_algorithm``
- ``generation``: ``cpu_batch_size``, ``gpu_batch_size``
- ``madnis``: ``gpu_generator_batch_granularity`` (training only)

The generation jobs run the merged gridpack, so ``[cluster_deploy]`` only takes the
settings that a gridpack reads. Anything else is refused when the run card is read.

Stopping and continuing
-----------------------

The state of the run is stored in ``cluster/state.json``. If a run is interrupted or a
job fails, launch it again without changing the cards: it continues where it stopped, and
only repeats the jobs that did not finish. After a change of the ``run_card.toml`` or
``param_card.dat`` a new run is started.

The maximum weights
-------------------

With ``fix_max_weight = true`` (default), the training jobs determine the maximum weight
of each channel, and every generation job unweights against it. The events of all jobs are
then unweighted in the same way. With ``false``, every generation job estimates the maximum
weights from its own events. That makes the training shorter, but each job has to
generate enough events to estimate them.

Batch systems
-------------

``type`` is any of the batch systems of the MadGraph5_aMC@NLO cluster mode, one that a
plugin adds with ``new_cluster`` (from ``PLUGIN`` or a ``MG5aMC_PLUGIN`` directory on the
``PYTHONPATH``, as for madevent), or ``local_parallel``. ``type = "auto"`` takes the
``cluster_type`` of the MadGraph configuration, which also provides the queue, if that is
not set in the card. The class submitting the jobs is given the whole MadGraph
configuration, as in a madevent run, with the settings of the card on top.

``local_parallel`` runs the same jobs as processes on the machine you launch from, at
most ``parallel_jobs`` at once, instead of submitting them. It is not the same as an
ordinary run, which trains the subprocesses one after the other in one process and only
parallelizes inside it with ``cpu_thread_pool_size`` threads. The jobs of ``local_parallel``
are separate processes, so ``cpu_thread_pool_size`` is the number of threads of each of
them: if it is ``-1``, the available cores are divided between the jobs. It is mostly useful for
testing cluster mode without a scheduler, and can pay off when one process does not keep
the machine busy (many small subprocesses, or a GPU that idles during the MadNIS
training). It adds work compared to an ordinary run, since the gridpacks are merged and
the generation is split into jobs, so use an ordinary run if one process already uses all
the cores.

The temporary files of the jobs go to a new directory under ``$TMPDIR`` of the node. If the
environment variable ``MG7_CLUSTER_JOB_ENV`` names a shell file, the jobs read it on the node
before they start, e.g. to point ``TMPDIR`` to a node-local scratch disk.

The jobs run the code from the MadGraph directory and read and write the process directory,
so both have to be available on the nodes (a shared file system).
The ``cpu_mode`` is resolved where you launch from, and the jobs use the libraries built
for it: set it explicitly for a cluster with different CPUs.

Limitations
-----------

- Scans over the run card or the param card, and shower, MadSpin, Delphes and
  reweighting after the run are not supported. Run them on the events of the cluster run.
- The histograms of the ``[histograms]`` section are not filled, since a gridpack does
  not fill them.

Merging gridpacks by hand
-------------------------

The ``subprocess_selection`` option of the ``[phasespace]`` section lists the subprocesses
(merge groups) that a run integrates. They keep their number, so the gridpacks of runs over
different selections can be merged into one:

.. code-block:: bash

    ./bin/merge_gridpacks -o merged gridpack_a gridpack_b

The gridpacks (directories or ``.tar.gz``) have to come from the same process, cards and
version of ``madspace``, and must not overlap. ``bin/combine_cluster_runs -o Events/combined
Events/job_a Events/job_b`` combines the events of runs of the same gridpack in the way
described above.

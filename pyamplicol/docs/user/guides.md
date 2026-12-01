---
title: Guides
nav_order: 3
has_children: true
description: "One guide per task: models, processes, color, execution modes, evaluation, correlations, artifacts and timing."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Guides

Each guide answers one task, in the order you meet its questions, and
explains the choices it involves. Read [Quick start: tree level](quick-start.md)
first if pyAmpliCol is new to you. One-loop matrix elements have their
[own section](one-loop.md); every setting and option is listed in the
[Reference](../reference/index.md).

- [Models](models.md): choose and prepare a model: the built-in Standard Model and HEFT, JSON and UFO models, restrictions, caches.
- [Processes](processes.md): write a process request and select a process at evaluation.
- [Process grouping](process-grouping.md): find subprocesses with equal matrix elements and generate one per group.
- [Color](color.md): leading, next-to-leading and full color, the strict $$1/N_c$$ expansion, FFT contraction, LC flow layouts.
- [Execution modes and backends](generation-modes-and-evaluators.md): how an artifact is built and run, and the on-the-fly warm-up.
- [Evaluating matrix elements](runtime-and-selectors.md): momenta, model parameters, helicity and color-flow selection, precision.
- [Spin and color correlations](correlations.md): declare and evaluate correlations for subtraction schemes.
- [Process artifacts and portability](artifacts-and-portability.md): what an artifact holds, and how to move and check it.
- [Profiling](profiling-and-benchmarking.md): time an artifact.
- [Profiling campaigns](profiling-campaigns.md): run a reproducible series of measurements and its report.

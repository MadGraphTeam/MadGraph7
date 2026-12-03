---
title: Benchmark reports
parent: About
nav_order: 5
description: "What benchmark results of pyAmpliCol exist, how old they are, and how to measure on your own machine."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Benchmark reports

This page says which benchmark results of pyAmpliCol exist and how old they
are. None of them is the speed of the current release on your machine: to
know that, measure it (below).

- **Tree level.** The tree-level results are published in the pyAmpliCol
  paper, [arXiv:2610.10729](https://arxiv.org/abs/2610.10729).
- **One loop.** The repository holds the one-loop profiling report in
  `docs/performance_reports/loop/benchmarks.pdf`. It reports timings, stage
  splits, stability and memory on an AMD EPYC 9754 host (pyAmpliCol 1.0.3,
  30 full-colour and 7 leading-colour processes against OpenLoops, Recola,
  MadLoop and NJet) together with paired Apple M3 Pro timings (pyAmpliCol
  1.0.4) for 25 of the 30 full-colour processes. Earlier development-build
  table scripts and data remain documented on
  [One-loop benchmark report](loop/README.md).

To measure on your own machine, `pyamplicol profile` times one artifact
([Profiling](../user/profiling-and-benchmarking.md)), and
`pyamplicol profiling-campaign copy` makes a campaign that measures a matrix
of tree-level processes and renders its report with `refresh-pdf`
([Profiling campaigns](../user/profiling-campaigns.md)).

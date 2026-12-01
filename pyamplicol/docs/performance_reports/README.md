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
- **One loop.** The repository holds a one-loop benchmark report,
  `docs/performance_reports/loop/benchmarks.pdf`. It was built on 12 November
  2026 from measurements taken between 18 October and 11 November 2026 on
  development builds that preceded the 1.0.3 release (the newest tables on
  engine revision `524e6cfa`), on one AMD EPYC 9754 host. It is a record of
  that work, not the speed of a release. The one-loop timings of the released
  engine will come with the forthcoming paper on it. How the report is rebuilt
  from its data is on [One-loop benchmark report](loop/README.md).

To measure on your own machine, `pyamplicol profile` times one artifact
([Profiling](../user/profiling-and-benchmarking.md)), and
`pyamplicol profiling-campaign copy` makes a campaign that measures a matrix
of tree-level processes and renders its report with `refresh-pdf`
([Profiling campaigns](../user/profiling-campaigns.md)).

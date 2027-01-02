---
title: Interfaces
nav_order: 5
has_children: true
description: "The four ways to drive pyAmpliCol: the command line, Python, the C, C++, Fortran and Rust interfaces, and UMAMI for MadSpace."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Interfaces

You generate an artifact (the generated process directory) once, and then
evaluate it from whichever interface suits your program: the command line
and Python for work at the shell or in a script, the C, C++, Fortran and Rust
interfaces and the UMAMI library for an event generator or another native
program. Every interface reads the same artifact through the same runtime
core; the native ones need no Python at evaluation time.

Every command-line option is listed in
[Command-line options](../reference/command-line.md), every run-card setting
in [Run card](configuration.md).

<!-- Page hierarchy for the MadGraph7 (Sphinx) documentation. -->
```{toctree}
:hidden:

command-line-interface
python-api
native-apis
umami-api
```

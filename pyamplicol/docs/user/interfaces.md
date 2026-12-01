---
title: Interfaces
nav_order: 5
has_children: true
description: "The four ways to drive pyAmpliCol: the command line, Python, the C, C++, Fortran and Rust interfaces, and UMAMI for MadSpace."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Interfaces

You generate an artifact (the generated process directory) once, and then
evaluate it from whichever interface suits your program. Every interface
reads the same artifact through the same runtime core; the native ones need
no Python at evaluation time.

| Interface | Use it to |
|---|---|
| [Command line](command-line-interface.md) | generate, inspect, evaluate, check and time artifacts from the shell, with run cards |
| [Python](python-api.md) | do the same from a script or a notebook, with results as Python objects |
| [C, C++, Fortran and Rust](native-apis.md) | call an artifact from an event generator or another native program, without Python |
| [UMAMI and MadSpace](umami-api.md) | build the shared library of an artifact that implements the UMAMI interface, for MadSpace or a C or C++ program |

Every command-line option is listed in
[Command-line options](../reference/command-line.md), every run-card setting
in [Run card](configuration.md).

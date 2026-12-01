---
title: "Helicity-resolved virtuals"
nav_order: 15
parent: Development
redirect_from:
  - /LOOP_RESOLVED_EXECUTION/
---
<!-- SPDX-License-Identifier: 0BSD -->
# Helicity-resolved virtual evaluation

`Runtime.evaluate_resolved(points, mu_r2=...)` returns Born values with axes
`[point, born squared order, helicity, colour component]` and virtual values with
axes `[point, virtual squared order, helicity, colour component, epsilon]`. The
epsilon axis is finite, single pole, double pole. Helicity identifiers follow
`runtime.physics.helicities`. A loop-induced result has no Born axes.

At full colour and NLC the colour axis contains one component: the complete colour
contraction for that helicity. It is not a decomposition into colour flows or
positive probabilities. At leading colour it has one component per Born basis
element. For loop-induced processes `color_resolution="amplitude-basis"` returns
one component per amplitude-basis element.

Each helicity contribution retains the original incoming spin average, colour
average and identical-particle normalization. Consequently `.total()` sums
helicities and the colour axis and reconstructs the ordinary inclusive result
without an additional averaging factor. All coupling-order axes remain distinct.
`helicities=` (and, at leading colour, `color_flows=`) restricts the rows that are
computed.

Every resolved output is its own seed column per squared-order sector, dressed and
reduced like the inclusive one; the cost is described in §8.5 of
[the engine design](https://github.com/MadGraphTeam/pyamplicol/blob/main/docs/development/loop_v2/DESIGN.md). Stored processes serve resolved
calls in Python, C, C++, Fortran and Rust. See
[Python API](../user/one-loop.md) for
the calls.

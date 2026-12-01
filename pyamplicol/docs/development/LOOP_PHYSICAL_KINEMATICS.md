---
title: "Physical Invariant Bindings"
nav_order: 14
parent: Development
redirect_from:
  - /LOOP_PHYSICAL_KINEMATICS/
---
<!-- SPDX-License-Identifier: 0BSD -->
# Physical invariant bindings

In every loop family, an invariant whose leg set is one external leg, or whose
complement is, takes that leg's squared mass at the point's parameters: the exact
value its propagators use, in double, DoubleFloat and arbitrary precision alike
(`loops.v2.families.onshell_leg`, §11.1 of
[the engine design](https://github.com/MadGraphTeam/pyamplicol/blob/main/docs/development/loop_v2/DESIGN.md)). This includes the dependent
external momentum eliminated by momentum conservation.

No component tolerance, numeric snapping, default-parameter comparison or
process-name selection is used. Equal current numerical values never tie
independent parameters together. Numerator currents, wavefunctions and the
supplied momenta are unchanged.

This is a physical-input contract, not an input repair: momenta must be consistent
with the declared process. The separate kinematics improvement of the input points
(`evaluation.kinematics_improvement`) is described in
[the configuration guide](../user/configuration.md).

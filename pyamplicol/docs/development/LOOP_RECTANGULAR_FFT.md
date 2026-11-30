---
title: "Rectangular Colour FFT"
nav_order: 12
parent: "Development Documentation"
---
<!-- SPDX-License-Identifier: 0BSD -->
# Rectangular Born–loop colour contraction

At full colour and NLC, the binary64 seed weights of the one-loop engine can be
computed by a symmetric-group Fourier transform between the Born colour basis and
the loop seed classes. `loops.v2.colour.SeedFourier` certifies the orbits, and
`rust/loop-reduction/src/runtime/v2_seeds.rs` evaluates the transform (DESIGN
§7.3). Double-double and arbitrary precision use the exact direct contraction.

## Transform convention

The transform in `recurrence/symmetric_group_fft.rs` uses real orthogonal Young
representations and the convention

```
F_lambda = sum_g f(g) rho_lambda(g).
```

Its adjoint is the transpose of those real numerical instructions, acting on
complex values without conjugating them. The normalized inverse applies the
irrep weight `dimension(lambda) / order(G)` before this adjoint. Implementation
reverses the existing subgroup stages: sum becomes distribution, the branch
embedding becomes additive extraction, Young generators act in reverse order,
and the original permutation gather becomes a scatter. The same representation
metadata, generator operations and reusable native workspaces are used.

Scalar and lane-innermost batch methods share this implementation. Admission
checks the actual factorial and `u32` reorder-index storage; there is no degree
cap.

## The rectangular operator

Born and loop channels have independent regular-orbit maps under the same actual
external-label action. For every **ordered** channel pair, define

```
G[(a,g),(b,h)] = k_ab(g^-1 h),
K_ab = Fourier[g -> k_ab(g^-1)].
```

The desired dual weights are `w = B^dagger G`. They follow from

```
R_b = sum_a Bhat_a K_ab^dagger,
r_b = inverse(R_b),
w_b = conjugate(r_b).
```

Neither a square matrix, a Hermitian kernel, a real result nor an upper-triangle
symmetry factor is implied. Exact direct entries remain for every pair outside
two certified regular orbits: orbit-to-residual, residual-to-orbit, and
residual-to-residual. Each contributes once. The kernels are the exact cells
after the N_c projection, rounded once to binary64.

---
title: Correlation and color conventions
parent: Reference
nav_order: 3
description: "The definitions behind spin and color correlations and behind the color accuracies: amplitudes, charges, connections, the automatic catalog, the LC, NLC and strict expansions, and the identities they obey."
redirect_from:
  - /correlator-conventions/
---
<!-- SPDX-License-Identifier: 0BSD -->
# Correlation and color conventions
{: .no_toc }

This page defines what pyAmpliCol computes when you ask for a spin or color
correlation, and what the color accuracies LC, NLC and strict LC/NLC keep.

1. TOC
{:toc}

How to declare and evaluate correlations is on
[Spin and color correlations](../user/correlations.md); what a one-loop
result contains (counterterms, poles, renormalization) is on
[One-loop matrix elements](../user/one-loop.md).

## Notation

| Symbol | Meaning |
|---|---|
| $$N_c = 3$$ | number of colors |
| $$\lvert C_c \rangle$$, $$c = 1, \dots, N_{\mathrm{basis}}$$ | the color tensors of the basis the artifact keeps, with their external color indices |
| $$h$$ | a configuration of external helicities |
| $$A_{h,c}$$ | the complex partial amplitude of helicity $$h$$ and color tensor $$c$$ |
| $$\lvert \mathcal{M}_h \rangle = \sum_c A_{h,c} \lvert C_c \rangle$$ | the amplitude as a vector in color space; $$\mathcal{M}^{(0)}$$ tree level, $$\mathcal{M}^{(1)}$$ renormalized one loop |
| $$S_B$$, $$S_K$$ | the color connections applied on the bra and on the ket side |
| $$\mathcal{N}$$ | the ordinary normalization: averages over initial-state spins and colors, symmetry factors of identical particles, and any common coupling factor |
| $$\mathbf{T}_i$$ | the color charge of leg $$i$$, with components $$T_i^a$$ in the adjoint index $$a$$ |

Momenta and model parameters are left implicit. Legs are numbered from 1,
incoming legs first, in the order of the generated process.

## Correlated matrix elements

### Tree level

For a pair of connections $$(S_B, S_K)$$ the artifact stores the color matrix

$$
K^{BK}_{cd} = \langle S_B\, C_c \vert S_K\, C_d \rangle ,
$$

evaluated exactly, as complex rational numbers, at generation. The correlated
matrix element is

$$
\begin{aligned}
R_{BK} &= \mathcal{N} \sum_h \sum_{c,d} A_{h,c}^{*}\, K^{BK}_{cd}\, A_{h,d} \\
       &= \mathcal{N} \sum_h \langle S_B\, \mathcal{M}_h \vert S_K\, \mathcal{M}_h \rangle .
\end{aligned}
$$

The correlation `"born"` has empty connections,
$$K_{cd} = \langle C_c \vert C_d \rangle$$, and gives the ordinary matrix element.
Colors are combined before the square is taken: squared color flows or
helicity components alone cannot rebuild a correlation, because their
relative phases are lost.

The bra is the adjoint side. Exchanging the two connections gives the
Hermitian conjugate matrix and the complex conjugate result,

$$
K^{KB} = \bigl(K^{BK}\bigr)^{\dagger} , \qquad R_{KB} = R_{BK}^{*} ,
$$

so a correlation between two different connections is complex in general, and
neither the matrix nor the result is assumed real or symmetric. Equal
connections give a real number, positive at full color.

### Virtual corrections

For a process with a tree-level amplitude, each squared coupling order
receives the correlated Born $$R^{(0)}_{BK}$$, defined as above with
$$\mathcal{M}^{(0)}$$, and the correlated virtual correction

$$
\begin{aligned}
R^{(1)}_{BK} = \mathcal{N} \sum_h \Bigl(
  &\phantom{+}\langle S_B\, \mathcal{M}^{(0)}_h \vert S_K\, \mathcal{M}^{(1)}_h \rangle \\
  &+ \langle S_B\, \mathcal{M}^{(1)}_h \vert S_K\, \mathcal{M}^{(0)}_h \rangle \Bigr) ,
\end{aligned}
$$

returned as its Laurent coefficients: the finite part, the single pole and
the double pole, the coefficients of $$\epsilon^0$$, $$\epsilon^{-1}$$ and
$$\epsilon^{-2}$$ in $$d = 4 - 2\epsilon$$ dimensions. For `"born"` this is the
ordinary virtual correction,
$$2\,\mathrm{Re}\,\langle \mathcal{M}^{(0)} \vert \mathcal{M}^{(1)} \rangle$$
summed over helicities; for a dipole the two terms are complex conjugates of
each other and their sum is real.

### Loop-induced processes

For a process without a tree-level amplitude the loop amplitude takes the
place of the tree:

$$
R_{BK} = \mathcal{N} \sum_h
  \langle S_B\, \mathcal{M}^{(1)}_h \vert S_K\, \mathcal{M}^{(1)}_h \rangle .
$$

## Color charges

The generators are Hermitian, normalized as

$$
\mathrm{tr}\bigl(t^a t^b\bigr) = T_R\, \delta^{ab} , \qquad T_R = \tfrac{1}{2} ,
\qquad \bigl[t^a, t^b\bigr] = i f^{abc} t^c .
$$

Every leg is treated as outgoing: an incoming quark is an outgoing antiquark
for the color algebra, and the reverse. The charge that emits a gluon of color
$$a$$ acts, with the indices in the order (outgoing, incoming), as

| Leg, as outgoing | Charge $$T^a$$ |
|---|---|
| quark, $$\mathbf{3}$$ | $$t^a_{\mathrm{out},\,\mathrm{in}}$$ |
| antiquark, $$\bar{\mathbf{3}}$$ | $$-t^a_{\mathrm{in},\,\mathrm{out}}$$ |
| gluon, $$\mathbf{8}$$ | $$-i f^{a,\,\mathrm{out},\,\mathrm{in}}$$ |

so that $$\mathbf{T}_i^2 = C_i$$, with $$C_F = \tfrac{N_c^2-1}{2N_c} = \tfrac{4}{3}$$
for quarks and $$C_A = N_c = 3$$ for gluons. The leg labels do not change with
the crossing, and you supply ordinary physical momenta: no crossing sign is
added by hand. Internal conversions between normalizations of the generators
are included in the stored matrices; no factor of 2 or $$\sqrt{2}$$ is to be
applied at run time.

The NLO color correlation is the dipole

$$
\begin{aligned}
B_{ij} &= \mathcal{N} \sum_h \langle \mathcal{M}_h \rvert\,
          \mathbf{T}_i \cdot \mathbf{T}_j \,\lvert \mathcal{M}_h \rangle \\
       &= \mathcal{N} \sum_{h,a}
          \langle T_i^a\, \mathcal{M}_h \vert T_j^a\, \mathcal{M}_h \rangle ,
\end{aligned}
$$

declared as `ColorCorrelator.dipole("Tij", i, j)`. It is the color factor of
the soft eikonal current; the eikonal factor, its sign and
$$4\pi\alpha_s$$ are not included. The diagonal $$B_{ii}$$ is kept: its eikonal
factor vanishes for a massless leg but not for a massive one.

## Color connections

A connection is an ordered tuple of steps $$(E_1, E_2, \dots, E_m)$$ acting on
the ket as

$$
S = E_m \cdots E_2\, E_1 ,
$$

so the first entry acts first; the bra connection is applied in the same way
and then adjointed. Steps on the same color line do not commute in general.

| Step | Action |
|---|---|
| `EmitGluon(i, x)` | leg $$i$$ emits a new gluon $$x$$: $$T_i^{a_x}$$ |
| `SplitGluon(x, q, qbar)` | gluon $$x$$ becomes a quark $$q$$ and an antiquark $$\bar q$$: $$t^{a_x}_{q \bar q}$$; $$x$$ is retired |

Born legs have positive labels; new partons need fresh labels (negative by
convention), also distinct from retired ones. A step may act on a new parton
only after the step that created it. New partons carry color only: they have
no momenta. The two sides must have the same number of steps and end with the
same labeled partons in the same representations; any other pair is refused,
not returned as zero. One, two and three steps give the color structures of
NLO, NNLO and N3LO soft limits.

The connection classes of the
[MadNkLO color-correlator note](https://github.com/MadGraphTeam/pyamplicol/blob/80aec6f706c409b2f8f6c793dff8d8f04b118f7d/IMPLEMENTATION_DOCS/REFERENCES/ColorCorrelators_MadNkLO.pdf)
map onto steps as follows ($$i \ne j$$ Born legs):

| Class in the note | Steps |
|---|---|
| A: emissions from two Born legs | `(EmitGluon(i, -1), EmitGluon(j, -2))` |
| B: two emissions from one Born leg | `(EmitGluon(i, -1), EmitGluon(i, -2))` |
| C: an emitted gluon emits | `(EmitGluon(i, -1), EmitGluon(-1, -2))` |
| D: an emitted gluon splits into a quark pair | `(EmitGluon(i, -1), SplitGluon(-1, -2, -3))` |

The note's emission triple $$(i, x, i)$$ is `EmitGluon(i, x)`. A splitting
names its two daughters with fresh labels; it does not reuse the parent's.

## Automatic catalog

`CorrelatorConfig.all_color(through_order=k)` registers, for each process,
every compatible pair of connections with $$m = 1, \dots, k$$ steps, together
with `"born"`. The connections of $$m$$ steps are built from those of
$$m - 1$$ steps, starting from the empty connection: append one allowed step
(an emission from any colored parton, Born leg or new parton, or the
splitting of a new gluon). Each step adds one new parton to the final state,
so a connection of $$m$$ steps ends with $$m$$ new partons, which receive the
labels $$-1, \dots, -m$$ in every possible way. A splitting of a Born gluon is
not generated automatically (it is not a soft configuration) but can be
declared by hand.

The catalog spans the color structure of the tree-level soft current. That
current is a sum of trees rooted on the hard colored legs, whose
quark-gluon and three-gluon vertices are exactly the two steps (a four-gluon
vertex resolves into two three-gluon steps). Writing it as
$$J_m = \sum_\alpha j_\alpha S_\alpha$$ with kinematic coefficients
$$j_\alpha$$,

$$
\mathcal{N} \sum_h \langle \mathcal{M}_h \rvert\, J_m^{\dagger} J_m \,\lvert \mathcal{M}_h \rangle
  = \sum_{\alpha, \beta} j_\alpha^{*}\, j_\beta\, R_{\alpha\beta} .
$$

The order of the steps is the order of the color operations, not an ordering
of soft energies: simultaneous soft emissions, contact terms, flavor factors
and the signs of identical fermions belong to the coefficients
$$j_\alpha$$, which you supply. Background: the soft current is discussed by
[Catani and Cieri](https://doi.org/10.1140/epjc/s10052-022-10001-z) (section 2),
color quadrupoles at three soft gluons by
[Catani, Colferai and Torrini](https://arxiv.org/abs/1908.01616).

Connections that differ only by the interleaving of independent steps or by
the names of retired partons are stored once; the order on each line and
every create-before-use dependency are kept, so each stored connection can be
executed as written. Redundancies from color conservation or the Jacobi
identity are kept: the catalog is complete, not minimal. All pairs of the
same order with the same final partons are registered, in both directions and
with equal sides, without multiplicity factors. With $$n$$ colored Born legs
the NNLO part has $$(n^2 + 3n)^2 + 2n^2$$ entries: 108 for two legs, 816 for
four; at N3LO four legs give 90,720.

Entries are named `N{r}LO/c{i}/c{j}`, with $$i$$ and $$j$$ the zero-based
positions of the two connections in the sorted list of order $$r$$. The names
are local to the process; each entry stores its `bra` and `ket` steps, which
`available_color_correlations()` returns.

## Color accuracy

The color accuracy decides which powers of $$N_c$$ of the color sum are kept.
It is chosen at generation and applies to ordinary and correlated results
alike. Let the Born color basis have $$n_g$$ gluons and $$n_{q\bar q}$$ quark
pairs, and let a pair of connections have $$m$$ steps on each side,
$$\sigma$$ of them splittings. The reference power is

$$
P = n_g + n_{q\bar q} + m - \sigma ,
$$

the highest power of $$N_c$$ the color sum can reach ($$m = \sigma = 0$$ for
the ordinary matrix element).

### LC and NLC at tree level

`lc` and `nlc` truncate the color matrix, built with symbolic $$N_c$$, while
the amplitudes, including the $$-1/N_c$$ of every $$\mathrm{U}(1)$$
subtraction in the Fierz identity, keep their values at $$N_c = 3$$:

- LC keeps the powers $$N_c^p$$ with $$p \ge P$$.
- NLC keeps $$p \ge P - 2$$ for purely gluonic color. With quark lines it
  keeps the exact coefficient of every matrix entry whose highest power is at
  least $$P - 2$$.
- Full color keeps every power.

The threshold is common to all entries and all connections of a process. The
truncated matrices are approximations: they are not positive in general, and
color conservation and the Casimir relations hold only up to the neglected
powers.

### Strict LC and NLC

`strict-lc` and `strict-nlc` expand the whole squared amplitude in $$1/N_c$$
(tree level only). An amplitude contribution with $$k$$ $$\mathrm{U}(1)$$
subtractions has the grade $$g = -k$$. Every matrix entry is kept as its
exact Laurent polynomial $$\sum_p c_p N_c^p$$. For two amplitude
contributions $$a$$ and $$b$$ of grades $$g_a$$ and $$g_b$$, the term
$$c_p N_c^p\, a^{*} b$$ has the degree

$$
d = p + g_a + g_b .
$$

`strict-lc` keeps $$d = P$$, `strict-nlc` keeps $$d = P, P-1, P-2$$, and
$$N_c = 3$$ is inserted after the truncation. Color conservation and the
Casimirs $$C_A = N_c$$ and $$C_F = \tfrac{N_c}{2} - \tfrac{1}{2N_c}$$ are
polynomial identities in $$N_c$$, so they hold degree by degree and therefore
exactly within each strict truncation.

Color-summed squared amplitudes, up to a factor that does not depend on
$$N_c$$, writing $$N$$ for $$N_c$$ and $$X = (t^2 + u^2)/s^2$$:

| Process | Full | LC | Strict LC | Strict NLC |
|---|---|---|---|---|
| `u d > u d` | $$\tfrac{1}{4}(N^2 - 1)$$ | $$\tfrac{1}{4}(N^2 + 1)$$ | $$\tfrac{1}{4}N^2$$ | full |
| `u u~ > g g` | $$N^3 X - N (X + 1) + \tfrac{1}{N}$$ | $$N^3 X$$ | $$N^3 X$$ | $$(N^3 - N) X - N$$ |
| `g g > g g` | $$N^4 - N^2$$ | $$N^4$$ | $$N^4$$ | full |

(`nlc` of `u u~ > g g` keeps both open-line entries exactly, that is full
color.)

A strict artifact reports its result split by degree: one component per
degree $$d$$ (identifier `color:nc-degree:<d>`), summing to the total. Full
color with `color.graded = true` reports every degree of the exact sum, so
that, for example, full color minus LC comes from one evaluation.

### One loop

For one-loop requests every $$\mathrm{U}(1)$$ subtraction is graded as in the
strict expansion, and each squared coupling order is truncated at its own
leading degree $$P$$ (the largest degree of its nonzero entries, Born grades
included):

- `lc` keeps the degree $$P$$;
- `nlc` keeps the degrees $$P$$, $$P - 1$$ and $$P - 2$$;
- `full` keeps every degree.

A correlation is truncated at the leading degree of all connections of its
order and final partons. $$N_c = 3$$ is inserted after the truncation. The
model must declare its color with a symbolic $$N_c$$ (the shipped `loop_sm`
and its restrictions do). `strict-lc`, `strict-nlc` and graded output are
refused for one-loop requests.

## The MadNkLO note's convention

The MadNkLO note (sections 2.1 and 2.2) keeps orientations in its connection
labels and does not conjugate the second connection. pyAmpliCol computes
$$\langle S_B\, \mathcal{M} \vert S_K\, \mathcal{M} \rangle$$ instead. NLO dipoles
agree once the index directions are matched; beyond NLO, translate the
adjoint, the order of the charges, the fundamental and antifundamental
orientations and the final labels together. Copying two connection names from
the note is not a translation.

The quark-pair self-correlation shows the difference. For

```python
from pyamplicol import ColorCorrelator, EmitGluon, SplitGluon

pair = (EmitGluon(1, -1), SplitGluon(-1, -2, -3))
pair_self = ColorCorrelator("pair", bra=pair, ket=pair)
```

the conjugation pairs each fundamental index with its partner,

$$
\sum_{q,\bar q} \bigl(t^a_{q\bar q}\bigr)^{*}\, t^b_{q\bar q} = T_R\, \delta^{ab} ,
\qquad
R_{\mathrm{pair},\mathrm{pair}} = T_R\, B_{11} ,
$$

that is $$\tfrac{1}{2}\cdot\tfrac{4}{3}\,B = \tfrac{2}{3}\,B$$ for a quark on leg 1 and
$$\tfrac{1}{2}\cdot 3\,B = \tfrac{3}{2}\,B$$ for a gluon, with $$B$$ the full-color
Born. The note's oriented $$(D.1, D.1)$$ pairing, which vanishes, is a
different contraction. A splitting is one quark flavor: no $$n_f$$, no powers of
$$g_s$$, no phase space, no splitting function and no symmetry factor is
included.

## Products of charges on a shared line

Products of operators are built from connections, not by multiplying stored
matrices (the basis is not orthonormal and not closed under an insertion).
The double-soft anticommutator $$\{A, B\} = AB + BA$$ with
$$A = \mathbf{T}_2 \cdot \mathbf{T}_3$$ and $$B = \mathbf{T}_1 \cdot \mathbf{T}_2$$ is

```python
bra = (EmitGluon(3, -1), EmitGluon(1, -2))
ab = ColorCorrelator("AB", bra=bra, ket=(EmitGluon(2, -2), EmitGluon(2, -1)))
ba = ColorCorrelator("BA", bra=bra, ket=(EmitGluon(2, -1), EmitGluon(2, -2)))
```

Let gluon `-1` carry the index $$a$$ and gluon `-2` the index $$b$$. For `AB`
the ket applies $$S_K = T_2^a T_2^b$$ and the adjointed bra
$$S_B^{\dagger} = T_3^a T_1^b$$. Charges on different legs commute, so
$$S_B^{\dagger} S_K = T_2^a T_3^a\, T_1^b T_2^b = AB$$. Exchanging the two ket
steps gives $$BA$$. The sum of the two results is the anticommutator, with no
factor $$\tfrac{1}{2}$$.

## Color conservation

For a full-color, color-conserving amplitude the dipoles obey

$$
\sum_{j} B_{ij} = 0 , \qquad B_{ii} = C_i\, B , \qquad
\sum_{j \ne i} B_{ij} = -C_i\, B ,
$$

summed over all colored legs, with $$B_{ij}$$ the dipole correlation
$$\mathbf{T}_i \cdot \mathbf{T}_j$$, $$B$$ the full-color Born and
$$C_i = C_F$$ or $$C_A$$.

- After further emissions the same identity holds with the sum over all
  current colored partons: new ones included, retired gluons excluded.
- An unweighted sum over different higher-order connections does not vanish:
  they describe different emission histories.
- If commuting emissions from Born legs are collapsed into one canonical
  ordering (the note's "abelian-like" terms), restore the multiplicity
  $$m! / \prod_i n_i!$$ for $$m$$ emissions with $$n_i$$ of them from Born
  leg $$i$$: 2 or 1 at NNLO, 6, 3 or 1 at N3LO. pyAmpliCol does not apply
  these weights to individual correlations.
- Charges on a shared line never commute, and relabeling a new parton must
  be done consistently on both sides.

## Spin contractions

A spin vector $$v$$ on leg $$i$$ replaces the external polarization in the
amplitude, written $$v_\mu \mathcal{M}^\mu$$, and its complex conjugate in the
conjugate amplitude: a rank-one contraction. The vector is contravariant,
$$(v^0, v^x, v^y, v^z)$$ with the metric $$(+,-,-,-)$$, and four-dimensional.
Vectors on several legs act jointly on one amplitude. The other helicities
are summed, the ordinary averages and symmetry factors stay, no average over
$$v$$ is added, and scaling $$v$$ by $$z$$ scales the result by
$$\lvert z\rvert^2$$. Summing over two physical polarizations of a massless
vector boson gives back the unpolarized result. No $$d$$-dimensional
polarization sums are supplied.

- At tree level and for virtual corrections the vector is used as given: not
  normalized, not projected. Replacing the polarization of a massless gauge
  boson by its momentum, $$v = p_i$$, with the other gauge bosons physical,
  gives zero (the Ward identity); several such replacements in a declared
  class are allowed. A non-transverse vector on another leg spoils the zero,
  and a massive vector boson obeys the Goldstone relation instead.
- For a loop-induced process the vector is expanded on the physical
  polarizations of the leg. Its part along the momentum of a massless leg is
  removed, so $$v = p_i$$ gives zero by construction and tests nothing. A
  part with $$v \cdot p_i \neq 0$$ is not used either; with stability checks,
  its size appears in the estimate as the check `spin-transverse`.

## See also

- [Spin and color correlations](../user/correlations.md): declare, generate
  and evaluate correlations.
- [Color](../user/color.md): the color accuracies in practice.
- [One-loop matrix elements](../user/one-loop.md): correlations of one-loop
  values.

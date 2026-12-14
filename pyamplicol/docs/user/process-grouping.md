---
title: Process grouping
parent: Guides
nav_order: 3
description: "Find subprocesses with equal matrix elements, generate one per flavor class, and read the process-group map of an artifact."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Process grouping

A multiparticle request such as `p p > j j j j` expands into many
subprocesses, and many of them have the same matrix element once their
flavors are relabeled. In the built-in Standard Model with five massless
flavors, the 486 subprocesses of `p p > j j j j` fall into 23 classes.
pyAmpliCol records such relations in every artifact (the generated process
directory), can generate one subprocess per class and serve the others through
it, and can find relations numerically.

| Mechanism | What it does | The relation is | Subprocesses generated |
|---|---|---|---|
| every generation | writes `process-groups.json`, each subprocess its own group | the identity | all |
| `--flavor-blind` | generates one representative per flavor class and serves the other members through it | assumed at tree level (with a warning where the model may break it); exact at one loop | representatives only |
| `--analyze-process-groups numerical`, `pyamplicol group-processes` | merges generated subprocesses whose components agree up to a rational factor | tested at three points | all, unchanged |

Dropping subprocesses that cannot have an amplitude because they violate a
conserved charge is part of the expansion, on
[Processes](processes.md#conserved-charges-in-ufo-expansion).

## The relation between two subprocesses

A group has one **representative**, always a generated subprocess, and any
number of **members**. A member's matrix element is the representative's at
permuted momenta, times a factor:

$$
\mathrm{ME}_{\mathrm{member}}(p_0, \dots, p_{n-1}) = c\,\mathrm{ME}_{\mathrm{rep}}(q_0, \dots, q_{n-1}) ,
\qquad q_r = p_{\pi(r)} .
$$

- Legs are counted from 0 in the order of the process expression, incoming
  legs first. $$\pi(r)$$, the field `permutation`, is the member leg that
  plays the role of representative leg $$r$$; this is also the convention of
  `ProcessAlias` and of the UMAMI export.
- A permutation never moves a leg across `>`; it may exchange the two
  incoming legs, as between `d g > d g` and `g u > u g`.
- $$c$$, the field `factor`, is a rational number. Flavor-blind generation
  records 1. A member that is not generated needs $$c > 0$$.
- `conjugated` marks a relation that includes
  [charge conjugation](#charge-conjugation).
- Helicities follow the legs: the member's helicity on leg $$\pi(r)$$ is the
  representative's helicity on leg $$r$$.

For example, `u u~ > d u d~ u~` is related to `d d~ > d u d~ u~` by
$$\pi = (0, 1, 3, 2, 5, 4)$$: representative leg 2, the outgoing `d`, takes
the momentum of member leg 3, the outgoing `u`. The relabeling is
$$u \leftrightarrow d$$ on every leg.

## Which subprocesses are related

### Particle types

A relabeling may only exchange particles that the dynamics cannot tell
apart. pyAmpliCol compares them through their **particle type**:

| Component | Meaning |
|---|---|
| spin | $$2S+1$$: 1 for scalars, 2 for fermions, 3 for vectors |
| color | dimension of the SU(3) representation: 1, 3 or 8 |
| mass | the name of the mass parameter, or `ZERO` |
| width | the name of the width parameter, or `ZERO` |
| self-conjugate | whether the particle is its own antiparticle |

A particle and its antiparticle share a type. Masses and widths are compared
by parameter name after the restriction is applied: a parameter the
restriction sets to zero counts as `ZERO`, and two different parameters with
equal values are never identified. In the built-in Standard Model `d`, `u`,
`s`, `c` and `b` share one type and the top has its own. In the shipped
`sm.json` with its default restriction, the `b` (`MB`) and the top have their
own types; the massless charged leptons and the neutrinos share one.

### Flavor profiles

Equal types are not enough: a flavor must be renamed the same way on every
leg where it appears. Each flavor $$f$$ of a subprocess has a **profile**, the
numbers of initial particles, initial antiparticles, final particles and final
antiparticles of that flavor. Two subprocesses are related by a flavor
relabeling exactly when they have the same number of incoming legs and the
same collection of (type, profile) pairs. So `d d~ > u u~` and `d d~ > d d~`,
which have equal types, are never related: the second has a $$t$$-channel
diagram the first lacks, and their profiles differ. The leg permutation is
read off by pairing legs of equal type and profile.

### Charge conjugation

Charge conjugation replaces every particle by its antiparticle. By default
(`--consider-charge-conjugation`), two subprocesses are also related when one
matches the conjugate of the other, as `u~ g > u~ g g g` and `d g > d g g g`.
In a conjugated relation helicities move with the legs unchanged, and
leading-color (LC) flow words are relabeled and reversed, because every quark
line runs the other way.

Conjugation with unchanged helicities is a symmetry of vector-like
interactions such as QCD and QED, not of the chiral W and Z couplings.
Relations that also flip helicities (CP) are not pursued.
`--no-consider-charge-conjugation` (`process.consider_charge_conjugation =
false`) turns conjugated relations off. It matters only with `--flavor-blind`
or the numerical analysis, and only at tree level.

## Flavor-blind generation

`--flavor-blind` (`process.flavor_blind = true`) states an **assumption**:
every subprocess of a flavor class has the representative's matrix element. A
class holds the subprocesses related by a type-preserving relabeling and,
unless conjugation is off, by charge conjugation.

1. The request is expanded and checked as without the flag, and the
   subprocesses are named: a generated subprocess has the same ID with or
   without `--flavor-blind`.
2. The subprocesses are sorted into classes. The representative is the member
   with the smallest PDG codes, particles before antiparticles: `d d~ > g g`
   represents `u u~ > g g`, and `d g > d g` represents `u~ g > u~ g`.
3. Only representatives are generated. Every other member is recorded in
   `process-groups.json` with factor 1, basis `flavor-blind` and its
   permutation; a relation without conjugation is preferred where both exist.

A subprocess with an explicit alias keeps its own entry. The summary of
`generate` has a `process grouping` row; for `p p > j j` on the built-in
Standard Model:

```sh
pyamplicol generate 'p p > j j' artifacts/pp_jj_blind --model built-in-sm \
  --flavor-blind
```

```text
process grouping   96 subprocesses -> 9 groups: 9 generated, 87 routed
                   87 flavor-blind relations (20 charge-conjugated); 0 warnings
```

A **routed** member has no runtime process of its own and is evaluated
through its representative. `pyamplicol model processes` and the dry run show
the classes before anything is generated
([Processes](processes.md#list-the-processes-of-a-request)).

### Select and evaluate a member

A member is selected like a stored process, by its ID or its expression in any
order within each side, in Python, on the command line and in the C, C++,
Fortran and Rust interfaces:

```python
from pyamplicol import Runtime

# the artifact of the command above
member = Runtime.load("artifacts/pp_jj_blind", process="u~ g > u~ g")
print(member.representative_process_key, member.process_group_factor,
      member.charge_conjugated)
# p_p_to_j_j_16 1 True
point = [[500, 0, 0, 500], [500, 0, 0, -500],
         [500, 300, 0, 400], [500, -300, 0, -400]]
print(member.evaluate([point])[0].real)
# 450.21598406336506
```

The representative is evaluated at the permuted momenta, and every output
(totals, resolved and selected components, arbitrary-precision values,
profiles) is multiplied by the factor. `runtime.physics` reports the member's
own particles, ID and expression. Helicity and LC flow IDs are written on the
member's legs, as a separate artifact of that expression would name them, and
the selectors take them; for a conjugated member each flow word is reversed.
The native interfaces report the relation in their runtime metadata
(`process_group_member_of`, `process_group_factor`, `charge_conjugated`).

A member uses its representative's model parameters, and its relation was
fixed at generation. Changing a parameter that tells their flavors apart (a
mass, a width, a Yukawa coupling) invalidates it: generate the process
explicitly when it must follow its own parameter values.
{: .warning }

### Warnings

The assumption is not verified. Generation checks whether each relation is a
symmetry of the model vertices the representative can contain: those within
`max_coupling_orders` and, under the default minimal coupling-order policy,
within the representative's coupling orders. The relabeling must map each
such vertex onto one with the same structure and coupling; a conjugated
relation also needs every such vertex to couple fermions vector-like.

A conjugated relation keeps momenta and helicities, so it needs charge
conjugation (C), not CP: C must map the allowed vertices onto themselves. For
compiled models every allowed vertex, including one of self-conjugate
particles such as `[d~ d g]`, is transformed explicitly: particles become
antiparticles, a fermion pair's chain is transposed (`Gamma` and `Sigma`
change sign, projectors and `Identity` do not), each color `f` changes sign,
and each self-conjugate field carries a fixed C parity (vectors and ghosts -1,
scalars +1). The image must be an allowed vertex with the same Lorentz, color
and coupling sum. A complex off-diagonal vector coupling (`d~ s Z'` with
`g_ds != g_sd`) breaks it, and so does a `Z'` coupled both to the vector
current and to the derivative of the scalar density. Structures the transform
does not cover (Levi-Civita `Epsilon`, four-fermion or spin-3/2 and spin-2
vertices, Majorana fermions) are refused, so the check may warn about a model
that is C symmetric with other parities. For the built-in SM, a conjugate pair
of vertices needs identical couplings, and self-conjugate vertices pass by
kind (its vector-like gauge, gluon and scalar couplings).

A member that fails gets a `warning`, stored in `process-groups.json` and
logged once with the count and up to three examples. For
`pyamplicol generate 'p p > z j' OUT --model built-in-sm --flavor-blind`:

```text
'u u~ > g z' assumed equal to 'd d~ > g z', but relabelling d->u, u->d changes
the allowed vertex [d a d] (coupling orders: QCD<=1, QED<=1)

'u~ g > u~ z' assumed equal to 'd g > d z', but relabelling d->u, u->d changes
the allowed vertex [d a d] and charge conjugation is broken by the chiral
allowed vertex [d z d] (coupling orders: QCD<=1, QED<=1)
```

The check looks at vertices, not diagrams, and can warn about a relation that
holds: `s s~ > g z` equals `d d~ > g z` at tree level, but exchanging `d` and
`s` alone moves the W vertex `[d w+ u]`.

### Strict flavour-blind generation

`--flavor-blind-strict` (`process.flavor_blind_strict = true`, which implies
`flavor_blind`) routes only the relations that pass the check above. Within a
flavour class, each member tries every flavour pairing, conjugated ones last,
against each representative kept so far, and joins the first one without a
warning. A member that matches none is generated and becomes a representative
of its own, which later members may join. No member of the written map has a
warning. For `p p > j j` with explicit electroweak orders, `u u~ > g g` is then
generated next to `d d~ > g g`, while `s c > s c` still joins `d u > d u`.

The check is local and conservative, so strict generation may generate a
member whose relation holds; it never routes a member the check rejects.

### When to use it

Equal matrix elements within a class are your responsibility. The flag is safe
when the interactions that can appear do not distinguish the relabeled
flavors: pure-QCD jets with massless quarks under the default coupling-order
policy (`p p > j j`, `p p > j j j`, `p p > j j j j`) give no warning. It is not
safe when photons, Z or W bosons couple to the relabeled flavors:

- `p p > z j`, `p p > a j`, `p p > e+ e- j`: up- and down-type quarks have
  different charges and Z couplings, and the chiral couplings break charge
  conjugation;
- jets with electroweak orders allowed, such as
  `--coupling-order-policy explicit --max-coupling-order QED=2`;
- requests that mix charged leptons and neutrinos, which share a type in
  massless-lepton models.

To test an assumption, generate the subprocesses without `--flavor-blind` and
run the [numerical analysis](#numerical-analysis): it merges exactly the
relations that hold. For `u u~ > a a` and `d d~ > a a` it finds the factor 16,
the ratio $$(Q_u/Q_d)^4$$ of the quark charges, where `--flavor-blind` would
have assumed 1.

### One-loop artifacts

For a one-loop request, `--flavor-blind` is exact: a process is served by a
generated one only when the relation is proved. It may be

- a substitution of species that leaves couplings, counterterms, masses,
  widths and charges unchanged, such as `s s~ > g g` served by `d d~ > g g`;
- a permutation of legs with the same particles within a side, such as
  `g d > g d` served by `d g > d g`;
- both, such as `s~ s > g g` served by `d d~ > g g`.

Such a member is recorded with basis `exact-loop-flavor` and factor 1, and its
value is bitwise the representative's at the permuted momenta, correlations
included. A permuted process is folded only when the declared correlations are
closed under its permutation (with the initial legs swapped,
$$\mathbf{T}_1 \cdot \mathbf{T}_3$$ needs $$\mathbf{T}_2 \cdot \mathbf{T}_3$$
too; correlation legs are counted from 1); otherwise
it is generated on its own. Every other process is generated on its own as
well: a substitution the proof refuses (`u` for `s`, whose charges differ),
a request with an explicit alias, and every charge-conjugate subprocess, which
one-loop grouping does not relate whatever `process.consider_charge_conjugation`
says.

A mapped process (a member, an alias or a permuted expression) is selected as
its own process. Its helicity IDs and its leading-color flows, with their
positions in its lists, are those of a separate artifact of that expression,
and every evaluation call, resolved and selected ones included, returns what
that artifact would. When the request fixed or capped color sectors so that
the mapped process would publish other flows, a flow given by its position is
refused with a `CompatibilityError`; select the flow by ID. The numerical
analysis is refused for one-loop requests (`process-group-analysis`).

## Numerical analysis

`--analyze-process-groups numerical` (`process.analyze_process_groups =
"numerical"`) runs after the artifact is written; `pyamplicol group-processes`
runs it on an existing artifact. It compares the generated representatives
with each other and merges the groups it relates. Routed flavor-blind members
are not compared: loading one evaluates its representative.

Each representative is compared with the earlier ones that kept their own
group and have the same particle types and color accuracy, under the leg
mappings their flavor profiles allow. Both subprocesses are evaluated in
binary64 at three on-shell phase-space points, with every external model
parameter other than masses and widths varied by a factor in $$[0.9, 1.1]$$.
Every resolved component (per helicity and per color flow or color component) is compared
through the mapping:

| Rule | Value |
|---|---|
| a component counts as zero | below $$10^{-12}$$ times the largest component at that point, on both sides |
| two non-zero components agree | relative $$10^{-9}$$ |
| one common ratio at the three points | relative $$10^{-9}$$, imaginary part at most $$10^{-9}$$ of its modulus |
| recorded factor | the simplest rational number within relative $$10^{-9}$$ |
| `--only-unit-multiplier` | only factor 1 is accepted |

The first earlier group and mapping that pass absorb the subprocess, with basis
`numerical`. A representative stays in its own group, with a warning, when it
was generated with selected helicities, color flows or sectors, when its
masses leave no on-shell phase space, or when its evaluation fails.

## The `group-processes` command

```sh
pyamplicol generate 'd d~ > a a' artifacts/grouping_demo --model built-in-sm \
  --process 'u u~ > a a' --process 'd g > d g' --process 'd~ g > d~ g' \
  --process 'g u > u g'
pyamplicol group-processes artifacts/grouping_demo
```

`group-processes` runs the numerical analysis by default (the run-card
default of `process.analyze_process_groups`, used by `generate`, is `none`),
merges the new relations and rewrites `process-groups.json` in place. The
artifact ID and the UMAMI files do not change. Running it again with the same
settings adds nothing; a run with relaxed settings, for example without
`--only-unit-multiplier`, can add relations. Its options are on
[Command-line options](../reference/command-line.md).

The Python equivalent is `group_processes`, with the keywords
`analysis="numerical"`, `only_unit_multiplier=False` and
`consider_charge_conjugation=True`:

```python
from pyamplicol import ModelSource, ProcessSet, generate, group_processes

five = ProcessSet.from_expressions(
    ["d d~ > a a", "u u~ > a a", "d g > d g", "d~ g > d~ g", "g u > u g"])
generate(five, "artifacts/grouping_python", model=ModelSource.built_in_sm(),
         mode="replace")
summary = group_processes("artifacts/grouping_python")
for relation in summary["new_relations"]:
    print(relation["process"], "=", relation["factor"], "x",
          relation["representative"])
# u u~ > a a = 16 x d_dbar_to_a_a
# d~ g > d~ g = 1 x d_g_to_d_g
# g u > u g = 1 x d_g_to_d_g
```

When two groups merge, the smaller representative in canonical order stays,
and every member of the absorbed group is re-expressed through the new link:
factors multiply, permutations compose, two conjugations cancel, and the
basis becomes the less verified one (`identity`, then `numerical`, then
`flavor-blind`).

`pyamplicol inspect ARTIFACT` shows the map in its `Process groups` section
(the `basis` column, here `numerical` for each member, left out):

```text
| process ID          | process     | role           | factor | C | permutation |
| d_dbar_to_a_a       | d d~ > a a  | representative |        |   |             |
| `- u_ubar_to_a_a    | u u~ > a a  | generated      |     16 |   |             |
| d_g_to_d_g          | d g > d g   | representative |        |   |             |
| |- g_u_to_u_g       | g u > u g   | generated      |      1 |   | [1 0 2 3]   |
| `- dbar_g_to_dbar_g | d~ g > d~ g | generated      |      1 | C |             |
```

`C` marks a conjugated relation; an empty permutation is the identity. The
factor, `C`, crossing (`X` and the signs `s`) and permutation columns appear
only when some member needs them. A map
of more than 80 subprocesses is shown as one grid of members per group;
`--process REPRESENTATIVE` lists one group row by row, and `--process MEMBER
--full-physics` adds a `Process Group` table for that member. `--json` gives
the whole map.

## UMAMI export of flavor-blind members

The UMAMI export serves every flavor-blind member through its representative's
runtime. The momentum permutation of a member may exchange the incoming legs,
but the member keeps its own incoming PDG codes for the parton densities. A
conjugated member uses the representative's color flows reversed, with its own
color tags and helicity labels. The provider records the assumption in
`grouping.assumptions`; the warnings stay in `process-groups.json`.
Numerically grouped subprocesses are generated and exported as usual.
[UMAMI and MadSpace](umami-api.md) describes the layout.

## Worked example: `p p > j j j j`

With the built-in Standard Model at the default `flavor_scheme = 5`:

| Options | Subprocesses generated |
|---|---:|
| none | 486 |
| `--flavor-blind --no-consider-charge-conjugation` | 33 |
| `--flavor-blind` | 23 |

A dry run shows the classes without generating; then generate and analyze the
representatives in one step:

```sh
pyamplicol generate 'p p > j j j j' artifacts/pp_4j_blind --model built-in-sm \
  --flavor-blind --dry-run
pyamplicol generate 'p p > j j j j' artifacts/pp_4j_blind --model built-in-sm \
  --flavor-blind --analyze-process-groups numerical
```

```text
process grouping   486 subprocesses -> 23 groups: 23 generated, 463 routed
                   463 flavor-blind relations (140 charge-conjugated); 0 warnings
                   numerical analysis: 3 points, tolerance 1e-09
```

The coupling orders are pure QCD, so no relation warns, and the analysis finds
no further relation among the 23 representatives. Three members show the kinds
of relation:

| Member | Representative | `permutation` | `conjugated` |
|---|---|---|---|
| `u u~ > d u d~ u~` | `d d~ > d u d~ u~` | `[0, 1, 3, 2, 5, 4]` | false |
| `d u~ > d u u~ u~` | `d u~ > d d d~ u~` | `[1, 0, 4, 5, 3, 2]` | true |
| `u~ g > u~ g g g` | `d g > d g g g` | `[0, 1, 2, 3, 4, 5]` | true |

The second exchanges the incoming legs and conjugates: representative leg 0,
the incoming `d`, takes the momentum of member leg 1, the incoming `u~`, which
conjugation and $$u \leftrightarrow d$$ turn into a `d`. Generating all 486
subprocesses without `--flavor-blind` and analyzing them numerically finds the
same 23 groups with factor 1, but takes much longer.

## The `process-groups.json` file

Every artifact holds `process-groups.json` at its root, declared in
`artifact.json` with the payload role `process-groups`. For the five
subprocesses above, generated with `--analyze-process-groups numerical`
(abridged to the second group, lists folded):

```json
{
  "kind": "pyamplicol-process-groups",
  "schema_version": 1,
  "analyses": [
    {"variant": "numerical", "consider_charge_conjugation": true,
     "only_unit_multiplier": false, "points": 3, "parameter_variation": 0.1,
     "tolerance": 1e-09, "seed": 20260917}
  ],
  "groups": [
    {
      "representative": {"process_id": "d_g_to_d_g", "process": "d g > d g"},
      "members": [
        {"process_id": "d_g_to_d_g", "process": "d g > d g",
         "pdgs": [1, 21, 1, 21], "initial_count": 2,
         "factor": {"numerator": 1, "denominator": 1},
         "permutation": [0, 1, 2, 3], "conjugated": false,
         "basis": "identity", "generated": true},
        {"process_id": "g_u_to_u_g", "process": "g u > u g",
         "pdgs": [21, 2, 2, 21], "initial_count": 2,
         "factor": {"numerator": 1, "denominator": 1},
         "permutation": [1, 0, 2, 3], "conjugated": false,
         "basis": "numerical", "generated": true}
      ]
    }
  ]
}
```

| Field | Meaning |
|---|---|
| `kind`, `schema_version` | `pyamplicol-process-groups`, 1, or 2 when a member is crossed ([Flavor-union members](#flavor-union-members)) |
| `analyses` | one entry per distinct numerical-analysis setting applied |
| `groups` | sorted by representative ID |
| `representative` | ID and expression of the group's generated representative |
| `members` | the representative first (identity), then every member |
| `pdgs`, `initial_count` | signed PDG codes in leg order, number of incoming legs |
| `factor` | $$c$$ as a reduced fraction |
| `permutation` | $$\pi$$: representative leg $$r$$ takes the momentum of member leg $$\pi(r)$$ |
| `conjugated` | the relation includes charge conjugation |
| `basis` | `identity`, `flavor-blind` (assumed), `numerical` (tested) or `exact-loop-flavor` (one loop, exact) |
| `generated` | whether the member has its own runtime process |
| `warning` | present only on a flavor-blind relation that may not be a model symmetry |
| `flavour_union_patterns`, `flavour_union_pattern_signs` | flavour-union members only: the template pairing patterns summed before squaring, and their signs |
| `flavour_union_pattern_pairs` | on a flavour-union group: the (fundamental, antifundamental) template slots of each pattern |
| `crossing_momentum_signs`, `crossing_helicity_signs` | crossed flavour-union members only (schema 2): the signs `s[r]` and `h[r]` per representative leg |

Every subprocess of the artifact appears exactly once, and a representative is
always generated. An append keeps the stored groups and adds the new
subprocesses. The file is checked against its size and SHA-256 in
`artifact.json` before a member is served; a file changed by hand is refused
(restore it, or regenerate the artifact).

### Flavor-union members

A flavour-union member is *crossed* when its permutation moves a leg across
the `>`: the template then takes `q[r] = s[r] * p[permutation[r]]`, and the
member's helicity on leg `permutation[r]` is `h[r]` times the template's on
leg `r`. `s[r]` is -1 exactly where representative leg `r` and member leg
`permutation[r]` lie on different sides, so every reader derives it from the
permutation and both `initial_count`s and refuses a mismatch. `h[r]` is +1
wherever `s[r]` is. A crossed member is never conjugated, and only
flavour-union members may cross; every other permutation stays within each
side. `schema_version` is 2 only when the map has a crossed member, so maps
without one are unchanged; a reader accepts versions 1 and 2 and refuses
crossing signs under version 1. A crossed member has no process of its own: it
cannot be loaded by ID or expression (`Runtime.load(..., process=...)`, the
standalone check's `--process`, the `inspect` process selector) and is
evaluated only through its template's flavour-union assignments.

Generation emits crossed members with `process.flavor_union_crossing = true`
(`--flavor-union-crossing`, on top of `flavor_unions`; leading color, or full
color with `generation.selector_only_full_colour` or
`generation.pattern_resolved_companion`, where crossed members run on the
template's pattern-resolved companion; the UMAMI bundle and reweight providers
evaluate crossed members both as leading-color reference, flavour switch
included, and as full-color target). Processes whose legs are all massless
quarks and gluons are then joined by their all-outgoing content, so
`p p > j j` and `p p > j j j` need 3 programs and `p p > j j j j` and
`p p > j j j j j` 4 (the all-gluon process included). Each union's template is
the requested single-flavour process that leaves the fewest side-aware
signatures crossed, then the most members uncrossed (a crossed member is never
conjugated, so `q q` and `q~ q~` crossed separately cost twice:
`p p > j j j j` takes `d d > d d d d~`, not `d d~ > d d d~ d~`). A member is
routed uncrossed where it can be, directly or else conjugated, and crossed
otherwise. Its permutation pairs legs on the same side first and then across,
so a member that needs no crossing keeps the route it has without the flag. A
crossed member's quark legs then take the arrangement with the smallest
flavour partition of the template slots, so members that differ only by
flavour names and leg order share patterns and flavour-switch evaluations. `h`
comes from matching the source states of the template and of the member with
the template's flavours: -1 on crossed quarks, +1 on gluons. If a member
cannot be crossed (its source states do not match, its crossed quark is not
chiral, or it or the template has an s-channel resonance within the generated
coupling orders), that content keeps the unions it has without the flag. When
strict mode refuses a conjugation, those members are crossed instead and the
union is not split.

## Limits

- `--flavor-blind` at tree level is an assumption, and its warning comes from
  a per-vertex check that can warn about a relation that holds.
- A representative that turns out to have no tree-level amplitude is skipped,
  and its members with it; the warning gives their number, not their names.
- Tree-level correlations through a member are served only when the composed
  permutation is the identity and the relation is not conjugated; other
  selections are refused with an error naming the member and its
  representative. One-loop members serve correlations with any permutation.
- For conjugated members with several open quark lines, the reversed LC flow
  IDs may list the lines in another order than a separate generation would;
  values and selections agree.
- The numerical analysis is a test at three binary64 points, not a proof. It
  covers rational factors, leg permutations within each side and charge
  conjugation with unchanged helicities; not CP relations or crossing.
- Subprocesses generated with selected helicities or color flows are never
  grouped numerically. Numerical relations do not shrink the artifact or the
  UMAMI export.
- An append to an artifact never reuses a public ID: an appended subprocess
  named like a routed member is refused with `ProcessIdCollisionError`.

## See also

- [Processes](processes.md): expansion, IDs and run-time selection.
- [Command-line options](../reference/command-line.md#generate): `generate` and
  `group-processes`.
- [UMAMI and MadSpace](umami-api.md): the export of members.
- [Run card](configuration.md#processes-and-multiparticles): the `[process]` grouping fields.

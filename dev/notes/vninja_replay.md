# vNinja against NinjaRS and Ninja: the integral reduction replayed (2026-12-28)

vNinja is the SIMD version of Ninja of the MadVfold project (arXiv:2609.23500, section 8; `https://github.com/valassi/ninja`, branch `vninja`, tag
`valassi_vninja_for_ninja1.2.1_vfold7on20261208`). This note compares it with what the C++ virtual uses today, NinjaRS in batches over events (`ninjars_simd_feasibility.md`, sections 10 to 13), and
with plain Ninja. All three get the same recorded integrals on the same CPU core. Nothing is integrated.

**Decided on 2026-12-28: only the symmetric cache is taken, for NinjaRS; vNinja is not integrated.** The cache is in the code since then (`ninjars_simd_feasibility.md`, section 14). It is not the patch of
section 3: the invariants are made equal in `LoopVirtual.cc`, and the bridge evaluates a master at one of its equivalent argument lists, another one for each loop direction, so that nothing has to be
emptied. The text below is the comparison as it was made before, with "today" for the code of `1fc710ccda`.

## Answer

**Integrate vNinja, as an optional library for x86, with its symmetric cache and with the lanes filled from the events of a page.** It does the reduction of `g g > t t~ g` 1.9 to 2.1 times
faster than NinjaRS as we use it today, and gives Ninja's answers. The reduction is 15 to 20 % of the CPU time of a `p p > t t~ j` MC@NLO run without folding, so the run
would take **7 to 10 % less** (computed, not measured).

| Microseconds per integral (speed-up over NinjaRS today) | `g g > t t~` | `g g > t t~ g` | `g g > t t~ g g` |
|---|---|---|---|
| **Xeon Silver 4214 (Cascade Lake)** | | | |
| Ninja | 7.39 (x0.70) | 15.90 (x0.68) | 29.34 (x0.63) |
| NinjaRS today | 5.18 | 10.88 | 18.50 |
| NinjaRS with the symmetric cache | 5.06 (x1.02) | 8.76 (x1.24) | 12.54 (x1.48) |
| vNinja, AVX2 | 4.02 (x1.29) | 5.80 (x1.88) | 9.56 (x1.94) |
| **vNinja, AVX-512 instructions, 4 lanes** | **3.93 (x1.32)** | **5.67 (x1.92)** | **9.22 (x2.01)** |
| **EPYC 9534 (Zen 4)** | | | |
| Ninja | 5.46 (x0.64) | 11.16 (x0.69) | 20.20 (x0.63) |
| NinjaRS today | 3.49 | 7.67 | 12.73 |
| NinjaRS with the symmetric cache | 3.45 (x1.01) | 6.10 (x1.26) | 8.37 (x1.52) |
| vNinja, AVX2 | 2.87 (x1.22) | 4.14 (x1.85) | 6.45 (x1.97) |
| **vNinja, AVX-512, 8 lanes** | **2.66 (x1.31)** | **3.72 (x2.06)** | **5.70 (x2.24)** |

- **The symmetric cache alone, put into NinjaRS, is the second choice**: 3 to 4 % of the same run, for a patch of less than 300 lines, counters included, that is here; on every platform, without a new dependency.
  It is worth having for ARM, and if vNinja is not wanted.
- **The cache must be emptied between the two loop directions.** Shared by both it is a little faster still, but it hides errors from the stability test (section 4).
- **Accuracy is not a reason for or against.** In the regular samples the same number of events is unstable, and none with an error above the production threshold is accepted (section 4).

## 1. What was compared

**One integral** is one call of the reduction: a group of loops with the same denominators, one squared order, one loop direction. The stability test evaluates every
event in both directions, and both are counted.

| | How it is called here | Master integrals |
|---|---|---|
| Ninja 1.2.1 | one integral per call, as MadLoop and the C++ virtual do | OneLOop, with a cache by exact arguments that is emptied for each event |
| NinjaRS | the batches of `Virtual::collectBatches`: up to 32 integrals with the same number of lines and rank, over the events of a page, both loop directions together, AVX2 | its own, with a cache by exact arguments (`vendor/ninjars/src/cache.rs`) that is never emptied |
| vNinja | batches of 4 integrals (`avx2`, or `512y`: AVX-512 instructions on 256 bits) or 8 (`512z`) with the same number of lines, rank, massless lines and skipped bubbles | OneLOop, lane by lane. Three caches: `scalar` (Ninja's, the default), `exact`, `sym`; emptied for each loop direction |

MadVfold fills the lanes with the integrals of **one event**. Here they can also come from the events of a page, which vNinja allows. With one event 41 %
(`t t~`), 75 % (`t t~ g`) and 95 % (`t t~ g g`) of 4 lanes are filled, and 20, 50 and 86 % of 8 lanes. With a page of 8 events all are.

**The integrals** come from fixed-order runs of `p p > t t~`, `p p > t t~ j` and `p p > t t~ j j` [QCD] with `--me_exporter=mg7`, in the `g g > t t~ + n g` virtuals: one event in N
of every channel, and separately events that Ninja finds inaccurate, each with the answer in quadruple precision.

| | Integrals per event | Regular events | of them timed | Events kept for their accuracy |
|---|---|---|---|---|
| `g g > t t~` | 52 | 2818 | 1500 | none (all below 1e-5) |
| `g g > t t~ g` | 490 | 2021 | 120 | 5 (estimate above 1e-5), 126 (above 1e-8) |
| `g g > t t~ g g` | 5536 | 330 | 12 | 51 (above 1e-4), 120 of another run (above 1e-6) |

**Checks of the replay.** Ninja gives the bits of the run for every integral, and its accuracy for every event. The NinjaRS variant that section 3 needs gives the bits of the
installed bridge when its cache is the same. vNinja gives Ninja's bits in `t t~`, and in all but 0.6 % (`t t~ g`) and 2.3 % (`t t~ g g`) of the integrals of the others. Those differ because
the key of Ninja's own cache of boxes has five of the six invariants (`avholo_interface.cc`), so that Ninja can return the box of an earlier integral whose sixth invariant is
not the same; `exact` and `sym` have all six. The effect on an event that passes the stability test is at most 1e-9 here.

## 2. Time

One process on one core, all libraries in turn, three rounds, median; pages of 8 events. The times of NinjaRS include the copies into its batches. Those of vNinja do not include the forming of the
batches, which costs up to 2 %.

**Xeon Silver 4214 (Cascade Lake), the node otherwise empty.** Microseconds per integral, and the speed-up over NinjaRS as today:

| | `g g > t t~` | `g g > t t~ g` | `g g > t t~ g g` |
|---|---|---|---|
| Ninja | 7.39 (x0.70) | 15.90 (x0.68) | 29.34 (x0.63) |
| NinjaRS, one integral per call | 7.13 (x0.73) | 14.54 (x0.75) | 24.99 (x0.74) |
| NinjaRS as today (batches, exact cache) | 5.18 (x1.00) | 10.88 (x1.00) | 18.50 (x1.00) |
| NinjaRS, AVX-512 | 8.23 (x0.63) | 16.50 (x0.66) | 26.98 (x0.69) |
| NinjaRS, symmetric cache per direction | 5.06 (x1.02) | 8.76 (x1.24) | 12.54 (x1.48) |
| vNinja `avx2`, `sym`, one event per batch | 6.91 (x0.75) | 8.66 (x1.26) | 10.11 (x1.83) |
| vNinja `512y`, `sym`, one event per batch | 6.77 (x0.76) | 8.36 (x1.30) | 9.74 (x1.90) |
| vNinja `512z`, `sym`, one event per batch | 17.68 (x0.29) | 18.98 (x0.57) | 15.72 (x1.18) |
| vNinja `avx2`, `scalar` | 4.83 (x1.07) | 9.74 (x1.12) | 17.09 (x1.08) |
| vNinja `avx2`, `exact` | 4.17 (x1.24) | 7.22 (x1.51) | 14.35 (x1.29) |
| **vNinja `avx2`, `sym`** | 4.02 (x1.29) | 5.80 (x1.88) | 9.56 (x1.94) |
| vNinja `512y`, `scalar` | 4.76 (x1.09) | 9.57 (x1.14) | 16.76 (x1.10) |
| vNinja `512y`, `exact` | 4.12 (x1.26) | 7.06 (x1.54) | 14.12 (x1.31) |
| **vNinja `512y`, `sym`** | 3.93 (x1.32) | 5.67 (x1.92) | 9.22 (x2.01) |
| vNinja `512z`, `scalar` | 7.15 (x0.72) | 14.50 (x0.75) | 25.20 (x0.73) |
| vNinja `512z`, `exact` | 6.08 (x0.85) | 10.29 (x1.06) | 20.64 (x0.90) |
| **vNinja `512z`, `sym`** | 5.80 (x0.89) | 8.02 (x1.36) | 13.26 (x1.39) |

**EPYC 9534 (Zen 4), 8 cores of a node shared with other jobs:**

| | `g g > t t~` | `g g > t t~ g` | `g g > t t~ g g` |
|---|---|---|---|
| Ninja | 5.46 (x0.64) | 11.16 (x0.69) | 20.20 (x0.63) |
| NinjaRS, one integral per call | 5.25 (x0.67) | 10.32 (x0.74) | 17.17 (x0.74) |
| NinjaRS as today (batches, exact cache) | 3.49 (x1.00) | 7.67 (x1.00) | 12.73 (x1.00) |
| NinjaRS, AVX-512 | 3.58 (x0.97) | 7.67 (x1.00) | 13.07 (x0.97) |
| NinjaRS, symmetric cache per direction | 3.45 (x1.01) | 6.10 (x1.26) | 8.37 (x1.52) |
| vNinja `avx2`, `sym`, one event per batch | 4.86 (x0.72) | 6.05 (x1.27) | 6.81 (x1.87) |
| vNinja `512y`, `sym`, one event per batch | 4.78 (x0.73) | 5.87 (x1.31) | 6.68 (x1.91) |
| vNinja `512z`, `sym`, one event per batch | 7.93 (x0.44) | 8.40 (x0.91) | 6.77 (x1.88) |
| vNinja `avx2`, `scalar` | 3.49 (x1.00) | 7.15 (x1.07) | 12.34 (x1.03) |
| vNinja `avx2`, `exact` | 3.00 (x1.17) | 5.25 (x1.46) | 10.30 (x1.24) |
| **vNinja `avx2`, `sym`** | 2.87 (x1.22) | 4.14 (x1.85) | 6.45 (x1.97) |
| vNinja `512y`, `scalar` | 3.45 (x1.01) | 7.06 (x1.09) | 12.06 (x1.06) |
| vNinja `512y`, `exact` | 3.00 (x1.16) | 5.25 (x1.46) | 10.20 (x1.25) |
| **vNinja `512y`, `sym`** | 2.81 (x1.24) | 4.06 (x1.89) | 6.33 (x2.01) |
| vNinja `512z`, `scalar` | 3.31 (x1.06) | 6.74 (x1.14) | 11.65 (x1.09) |
| vNinja `512z`, `exact` | 2.75 (x1.27) | 4.76 (x1.61) | 9.46 (x1.35) |
| **vNinja `512z`, `sym`** | 2.66 (x1.31) | 3.72 (x2.06) | 5.70 (x2.24) |

- **vNinja with `sym` and pages of events is the fastest in every column**, with 4 lanes on the Xeon and 8 on Zen 4. Against Ninja, the gain for `t t~ g g` as MadVfold calls it (one event per batch) is x2.9 to 3.0 on the Xeon, somewhat above
  the 2.2 to 2.5 of the paper for `p p > t t~ j j`.
- **Without its symmetric cache the gain is much smaller**: x1.2 to 1.6 against NinjaRS with `exact`, and x1.0 to 1.1 with the default.
- **Pages of events matter for the simple processes**: with one event per batch `t t~` is slower than NinjaRS (x0.75).
- **Width:** 8 lanes lose on this Xeon, which has a single 512-bit unit, and win on Zen 4 by 6 to 11 % over 4 lanes. With pages of 4 events they are not filled in
  `t t~`, and lose there. `512y` is 2 to 4 % faster than `avx2`.
  NinjaRS's own numerator in AVX-512 is also slower on the Xeon.
- With all 24 cores of the Xeon busy every library is slower, and the ratios stay (`t t~ g`: x1.92 for `avx2`, x1.97 for `512y`).

**Share of the masters:**

| | Xeon: `t t~` | `t t~ g` | `t t~ g g` | Zen 4: `t t~` | `t t~ g` | `t t~ g g` |
|---|---|---|---|---|---|---|
| Ninja | 11 % | 16 % | 12 % | 12 % | 17 % | 14 % |
| NinjaRS, no cache | 39 % | 56 % | 62 % | 40 % | 55 % | 64 % |
| NinjaRS as today | 30 % | 44 % | 46 % | 31 % | 45 % | 48 % |
| NinjaRS, symmetric cache per direction | 26 % | 30 % | 21 % | 27 % | 31 % | 22 % |
| vNinja `avx2`, `scalar` | 51 % | 56 % | 55 % | 54 % | 60 % | 59 % |
| vNinja `avx2`, `exact` | 44 % | 41 % | 46 % | 46 % | 46 % | 51 % |
| vNinja `avx2`, `sym` | 41 % | 27 % | 20 % | 42 % | 32 % | 23 % |
| vNinja `512z`, `sym` | 47 % | 31 % | 23 % | 47 % | 35 % | 26 % |

With the same kind of cache, the masters of `t t~ g` take 1.6 to 1.7 times longer in NinjaRS than with vNinja's OneLOop (from these shares, Xeon), and those of `t t~` about the same.

## 3. The symmetric cache alone

**What is cached.** The reduction writes each loop integral as a sum of coefficients times scalar master integrals: boxes, triangles, bubbles, tadpoles. A master
depends only on the masses of its propagators and the invariants of its external momenta. The groups of loops of one event need the same masters many times.

**Why the symmetry helps.** The same box can be described from any of its propagators, in several orders: 24 for a box, 6 for a triangle. The exact cache takes each description for another integral.
The symmetric one compares the masses and the invariants for every order, with a relative tolerance of 1e-12, because the same invariant computed from other momenta differs in the last digits.
This holds for any process, not only 2 -> 2, and it helps more with more legs, where more groups share a master.

It is NinjaRS's bridge with this cache added (`ninjars_variants.patch`), nothing else changed. *Per direction*: emptied between the two loop directions, as MadVfold does. *Shared*: the second direction finds
the masters of the first.

| | Boxes computed per event: `t t~` / `t t~ g` / `t t~ g g` | Triangles | Speed-up over today, Xeon | Zen 4 |
|---|---|---|---|---|
| Asked for | 12 / 378 / 9516 | 74 / 1203 / 21124 | | |
| No cache | 12 / 378 / 9516 | 74 / 1203 / 21124 | x0.86 / 0.79 / 0.70 | x0.85 / 0.80 / 0.70 |
| Exact arguments, as today | 12 / 267 / 5014 | 32 / 435 / 5554 | 1 | 1 |
| **Symmetric, per direction** | 10 / 120 / 852 | 16 / 100 / 410 | **x1.02 / 1.24 / 1.48** | **x1.01 / 1.26 / 1.52** |
| Symmetric, shared (not safe) | 5 / 68 / 479 | 8 / 50 / 205 | x1.13 / 1.38 / 1.56 | x1.13 / 1.40 / 1.60 |
| Symmetric with tolerance 0, per direction | 10 / 231 / 3959 | 17 / 270 / 3231 | x1.01 / 1.03 / 1.07 | x1.01 / 1.04 / 1.07 |

- **The tolerance is what makes it work.** With tolerance 0 (only the order differs) `t t~ g` still computes 231 boxes and 270 triangles.
- **The masters are the same.** The value found and the value computed again agree to 1e-12 or better in 100 % (`t t~`), 99.8 % (`t t~ g`) and 98.9 % (`t t~ g g`) of the boxes, and in more than 99.9 % of the
  triangles. The worst box is at 1e-10 in `t t~ g`, and at 1e-5 in `t t~ g g` (0.002 % of them). In the least accurate events of
  `t t~ g g` 5 boxes of 442,033 agree only to 1e-3. Which of the two values is the better one was not examined.

## 4. Accuracy and unstable points

Estimate: the difference between the two loop directions, as the C++ virtual computes it; above 1e-3 the event is unstable and goes to the rescue. Error: the difference from the quadruple-precision answer.
"Misses" is the number of events whose estimate is below a threshold while the error is above it.

**Regular events** (one in N, whatever their accuracy: 2021 of `t t~ g`, 330 of `t t~ g g`), and in the last two columns the 330 with the 51 events of `t t~ g g` that were kept because Ninja had
an estimate above 1e-4:

| | `t t~ g`: error, median | 99.9 % below | `t t~ g g`: error, median | 99 % below | unstable | error > 10 x estimate | largest error accepted | misses at 1e-4 / 1e-5 / 1e-6 |
|---|---|---|---|---|---|---|---|---|
| Ninja | 4.4e-14 | 3.2e-9 | 1.1e-12 | 1.2e-5 | 2 events | 3.6 % | 2.0e-4 | 0 / 0 / 1 |
| NinjaRS today | 2.5e-14 | 6.2e-10 | 5.3e-12 | 8.4e-6 | 2 | 3.9 % | 8.8e-5 | 0 / 0 / 0 |
| NinjaRS, symmetric per direction | 2.5e-14 | 6.2e-10 | 4.7e-12 | 3.4e-6 | 2 | 2.4 % | 8.8e-5 | 0 / 0 / 0 |
| NinjaRS, symmetric shared | 2.5e-14 | 6.2e-10 | 1.2e-12 | 6.9e-6 | 2 | 5.8 % | 9.7e-4 | 1 / 3 / 4 |
| vNinja `exact` | 4.4e-14 | 3.2e-9 | 1.1e-12 | 1.2e-5 | 2 | 3.6 % | 2.0e-4 | 0 / 0 / 1 |
| **vNinja `sym`, per direction** | 4.3e-14 | 3.3e-9 | 1.3e-12 | 3.3e-6 | 2 | 3.3 % | 2.3e-4 | 0 / 0 / 1 |
| vNinja `sym`, shared | 4.4e-14 | 3.3e-9 | 1.2e-12 | 4.9e-6 | 2 | 3.9 % | 7.8e-4 | 1 / 2 / 4 |

In `t t~` all libraries agree: 2818 events, the largest error 6e-11.

- **At the production threshold no library is worse than another in these events.** None of `t t~` or `t t~ g` is unstable, in any library, and 2 of 330 of `t t~ g g` are, in every library. No accepted event has an error
  above 1e-3.
- **NinjaRS is 5 times more accurate in the tail of `t t~ g`**, and Ninja and vNinja 4 to 5 times in the median of `t t~ g g`. Both differences are far below the integration error.
- **The symmetric cache per direction does no visible harm.**
- **Shared by the two directions it weakens the stability test.** An error of a master is then the same in both directions, and the difference does not show it. One event of `t t~ g g` has an estimate of
  1.7e-3 (rejected) in NinjaRS with the cache per direction and 4.5e-7 with the shared one, for an error of 9.7e-4. It must not be used.
- **The least accurate events apart.** The 126 of `t t~ g` (Ninja's estimate above 1e-8) pass the test in every library, with errors below 5e-5. Of the 120 of `t t~ g g` (above 1e-6) 22 are unstable with NinjaRS and Ninja and 21
  with vNinja's `sym`. NinjaRS accepts one with an error of 0.8 % of the finite part (estimate 9.2e-4), whatever the cache; its finite part is 40 times smaller than its poles, and Ninja and vNinja reject it.

## 5. What an integration would take

vNinja takes the arguments that `Virtual::queueBatch` already collects, as one pointer per lane.

- **Key of a batch:** (lines, rank) today. vNinja also needs the massless lines and the skipped bubbles to be the same in all lanes, otherwise it does that batch with scalar Ninja. `plan` in `replay.cc` has the
  key.
- **The loop direction must be in the key too**, with `vninja_clear_integral_cache()` between the directions, and `ENV_VFOLD_VNINJA_MICACHE=sym` must be set, because it is not the default.
- **`MLReductionLib`:** the answers are Ninja's, so vNinja could serve the entry of Ninja when it is installed, before NinjaRS in the list. The rescue in quadruple precision stays with Ninja, and a
  batch it refuses is done by scalar Ninja.
- **Installation:** one more external for HEPTools, built from the source of Ninja 1.2.1 with GCC, x86 only (`build.sh`: 6 min 40 s with the NinjaRS variant and all three widths, each twice). It is GPL-3.0 as Ninja is, so it stays a
  separate library. Its version is 0.0.1: pin the tag. `make -j` of Ninja with quadruple precision can stop at a missing dependency and needs a second `make`.
- **Width:** `avx2` as the default, `512z` on Zen 4 and later. The three libraries can be installed side by side and chosen at run time.
- **ARM (Macs too)** has no vNinja and keeps NinjaRS.

## 6. Limits

- Only `g g > t t~ + n g`, with top loops, massless quarks and gluons. No process with several massive particles or complex masses (`p p > e+ e- j` with a Z width), where more lanes could diverge. Here almost none does: 14, 102 and 0
  batches went back to scalar Ninja for it, out of 36,644, 248,200 and 527,384.
- The reduction only, not an event generation. The gain for a whole run is computed from the share of the reduction, which was measured on an EPYC 9655 (Zen 5), not on these two CPUs.
- 12 events timed for `t t~ g g`. The rounds agree within 2 % on the Xeon, with two exceptions of 3 and 7 %, and within 8 % on the shared Zen 4 node.
- vNinja compiled with clang, and AVX-512 on newer Intel Xeons, were not tried.

## Reproducing

`dev/notes/vninja_replay/` has the programs; each starts with its instructions.

| | |
|---|---|
| `build.sh` | builds vNinja, the variant of the NinjaRS bridge and the replay programs in a new directory; reads HEPTools, changes nothing there |
| `patch_output.py`, `vt_record.h`, `record.sh` | make a copy of an NLO output record its integrals, and run its channels again |
| `time.sh`, `table.py` | sections 2 and 3: about 8 minutes per process, three processes at a time on a quiet node |
| `check.sh`, `accuracy.py` | section 4 and the agreement of the masters: about 2 minutes for all samples |
| `replay.cc` | the replay itself |
| `ninjars_variants.patch` | the caches of section 3, for the bridge in `vendor/ninjars` at `1fc710ccda` |

`build.sh` needs `MG7` to be the repository at `1fc710ccda`. With a newer bridge as `NINJARS`, `replay ninjars --direction` is the symmetric cache as built.

NinjaRS never empties its cache, so a repeated event could find its own masters: `replay.cc` empties the cache of the variant before each repetition. The installed bridge has no call for that; its times are those of the
variant with the same cache to within 2 %.

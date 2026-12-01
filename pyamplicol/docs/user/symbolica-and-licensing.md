---
title: Symbolica and licensing
parent: About
nav_order: 2
description: "Which pyAmpliCol operations use Symbolica, why you need no personal license for them, how to get one if you want it, and how to use Symbolica in the same Python program."
---
<!-- SPDX-License-Identifier: 0BSD -->
# Symbolica and licensing

pyAmpliCol uses [Symbolica](https://symbolica.io), a computer-algebra system,
to compile models and to generate artifacts (the generated process
directories). Evaluating a finished artifact in binary64 does not use it,
with three exceptions at one loop. pyAmpliCol brings its own Symbolica key,
so nothing it does needs a personal Symbolica license. This page says what
uses Symbolica, what happens without a valid key, how to request a personal
license, and what to do when your own program also uses Symbolica.

This page describes the technical behavior and is not legal advice. The
license terms are those of the upstream projects; the complete notices are in
[`THIRD_PARTY_NOTICES.md`](https://github.com/MadGraphTeam/pyamplicol/blob/main/THIRD_PARTY_NOTICES.md)
and the repository's `licenses/` folder.
{: .note }

## Package license at startup

Importing `pyamplicol` imports Symbolica and registers the key issued for the
`pyamplicol` package, before any symbolic work. While that key is valid, every
Symbolica call that pyAmpliCol makes is licensed, parallel generation
included. The key covers pyAmpliCol's own calls only: Symbolica code
elsewhere in your program needs its own license. A personal
`SYMBOLICA_LICENSE` in the environment is left as it is.

```python
import sys

import pyamplicol
from pyamplicol.licensing import detect_symbolica_license

print("symbolica" in sys.modules)
# True
print(detect_symbolica_license(suggest=False))
# SymbolicaLicenseState(licensed=True, restricted=False)
```

If the key is expired or rejected, the import still succeeds. pyAmpliCol then
uses a valid personal license if there is one, and otherwise Symbolica's
restricted mode ([Restricted generation](#restricted-generation)). A license
that Symbolica revokes later, while the program runs, can end the process;
pyAmpliCol cannot catch that and switch licenses in the same process.
`pyamplicol doctor` shows the license state in its `symbolica` line.

Symbolica is a required dependency: `pip install pyamplicol` installs it.
Without it only configuration and source tooling work.

## Which operations need Symbolica?

| Operation | Uses Symbolica | License needed |
|---|---|---|
| import `pyamplicol` | yes | registers the package key |
| compile a model, generate an artifact, `check` a one-loop request | yes | package key |
| inspect an artifact | no | none |
| evaluate a tree-level process in Python in binary64 (`precision=16`) | no | none |
| evaluate a tree-level process in Python at another precision | yes, the Python `symbolica` module | package key |
| `evaluate_correlated` on a tree-level artifact in Python, at every precision | yes, the Python `symbolica` module | package key |
| every tree-level call of the C, C++, Fortran and Rust interfaces and of the UMAMI library (all binary64) | no | none, not even the package key |
| evaluate a one-loop process in binary64, Python or native | no, except in the three cases below | none |
| evaluate a one-loop process in double-double or arbitrary precision | yes, natively | package key |

The three exceptions of binary64 one-loop evaluation use Symbolica natively
under the package key, as double-double does:

- a loop whose squared masses or invariants at a point lie strictly between
  $$0$$ and $$10^{-9}$$ in the model's units (a keV-scale mass in GeV), which
  is reduced by an exact engine;
- a reduction that NinjaRS refused and that the lane rescue (on by default)
  repeats in a higher precision
  ([Numerical stability](one-loop-stability.md#lane-rescue));
- an x86-64 processor without AVX and FMA3, on which the stored JIT code cannot
  run and the saved Symbolica states are evaluated instead. A tree-level
  artifact is refused on such a processor, with the reason.

Model parameters, the renormalization scale and the choice of poles can be
changed at run time without Symbolica.

## Concurrent processes without a license

In Symbolica's restricted mode, each user has a single Symbolica thread. The
first Symbolica operation of a process takes it, and any other process of the
same user that needs one aborts with "Cannot start another restricted
Symbolica thread while this user's thread allowance is in use".

pyAmpliCol's native libraries contain their own copy of Symbolica, and
pyAmpliCol registers the package key there too: every native call runs under
it. Generation, `check`, evaluation and profiling therefore never abort
because another unlicensed Symbolica process of yours holds the restricted
thread, and show no restricted-mode banner. What runs without Symbolica runs
without this question at all:

- Tree-level evaluation in binary64, from Python or from the native
  interfaces, performs no Symbolica operation. Any number of processes without
  a license can load and evaluate tree-level artifacts at the same time, in
  every execution mode.
- One-loop evaluation in binary64 runs the code stored in the artifact and
  performs no Symbolica operation either, apart from the three exceptions
  above. A Monte Carlo farm of unlicensed processes evaluates one-loop matrix
  elements concurrently.
- The exceptions, double-double and arbitrary precision run concurrently in
  unlicensed processes as well, under the package key (or a personal
  license).

The environment variable `PYAMPLICOL_NATIVE_LIBRARY_KEY=off` switches the
package key off in the native code. It is a diagnostic: with it, the
operations of the first two items still run, and the others fall back to a
personal license or the restricted mode.

## Generation with a valid license

With a valid package key or personal license, the automatic settings share
one CPU budget, which respects the process's CPU affinity, between the
generation workers and Symbolica's evaluator optimization:

```toml
[generation]
workers = "auto"

[evaluator.optimization]
cores = "auto"
```

Explicit values whose product exceeds the budget are reduced. The generation
record of the artifact keeps both the requested and the effective values.

## Restricted generation

Without a valid package key or personal license, pyAmpliCol shows a reminder
to request a license. If your work is eligible under Symbolica's terms for
the restricted mode (Symbolica describes it as non-commercial, one instance,
one core per device), you can continue: pyAmpliCol then generates with one
worker and one Symbolica core and records why. This limit is technical; it
does not decide eligibility, and commercial work needs a professional
Symbolica license.

Switch the reminder and Symbolica's banner off with
`--no-symbolica-suggestion`, or in the run card:

```toml
[symbolica]
suggest_license = false
```

Output with `--json` suppresses the banner by itself, so that the output
stays valid JSON.

## Requesting a personal license

A personal license is useful when the package key is unavailable, or for
Symbolica work outside pyAmpliCol. Two commands ask for the details, show
them for confirmation, and submit the request through Symbolica:

```sh
pyamplicol request-symbolica-trial-license
pyamplicol request-symbolica-hobbyist-license
```

Without questions, give every field and `--yes`; the hobbyist request takes
no `--organization`:

```sh
pyamplicol request-symbolica-trial-license --name "A. Physicist" \
  --email physicist@example.org --organization "Example Institute" --yes
```

pyAmpliCol keeps none of these details and does not print the key; Symbolica
sends it by email. Put it into the environment before generating:

```sh
export SYMBOLICA_LICENSE='your-issued-key'
```

Read Symbolica's
[installation and licensing guide](https://symbolica.io/docs/get_started.html)
before choosing the kind of license.

## Symbolica symbols in one process

pyAmpliCol keeps some Symbolica symbols at fixed internal identifiers, so
that what it generates does not depend on what the process computed before.
It reserves them once per process, at the first one-loop generation, `check`,
model compilation or load of a stored Symbolica state; this takes about
$$2.4\ \mathrm{s}$$ and $$340\ \mathrm{MB}$$, which those calls spend anyway.
A binary64 evaluation and a tree-level generation on the built-in Standard
Model never reserve; a tree-level generation on the scalar HEFT model and the
first evaluation above 16 digits do.

If your program also loads stored Symbolica states or expressions with
Symbolica directly, call `pyamplicol.reserve_symbols()` first. A state that
names pyAmpliCol's symbols and is loaded before the reservation holds them at
other identifiers, and the reservation then raises `SymbolTableError`; so
does a symbol that another thread creates with Symbolica during the
reservation. Nothing is computed on misplaced symbols.

```python
import pyamplicol

pyamplicol.reserve_symbols()
```

With a license, Ctrl-C during a reservation returns control at once and
leaves the reservation consistent, and a forked child process works as its
parent does. Calling pyAmpliCol from inside a Python signal
handler, or from a callback that Symbolica invokes, is not supported, nor is
using it from several Python interpreters in one process. A child process
forked while such a step runs raises `SymbolTableForkError` at its first
reservation: fork before or after the step.

pyAmpliCol fixes its Symbolica mode when it is imported: a license (or
Symbolica's `set_license_key`) set after the import takes effect for
pyAmpliCol after a restart, or when it is set before pyAmpliCol is imported.
Without a license, and with pyAmpliCol's key not in effect, Symbolica runs in
restricted mode: one live process uses Symbolica at a time, on one thread.
A pyAmpliCol call from a second thread, or from a child forked after
pyAmpliCol used Symbolica, then raises `SymbolTableError` saying why, before
Symbolica is touched. A Ctrl-C in the middle of a reservation can leave it
incomplete, after which every later step raises `SymbolTableError` asking
for a restart. Any other second user of Symbolica is aborted by Symbolica,
and pyAmpliCol cannot refuse it: another process started while the first
lives (spawned, started by a fork server or by `exec`, or unrelated), or
Symbolica work your own code did first on another thread. In
restricted mode pyAmpliCol must be the first and only user of Symbolica, in
one live process, on one thread; the remedy is a license, or to let the
first process end.

## License and provenance map

pyAmpliCol and the libraries linked into its native code are under these
licenses:

| Component | Role | License |
|---|---|---|
| pyAmpliCol, with its Rust runtime | the package | BSD Zero Clause (`0BSD`) |
| Symbolica | model compilation, generation, exact evaluation in Python; its Rust crates are linked into the native libraries | Symbolica Source-Available License 1.0 (proprietary, source available); the permission to redistribute is in `licenses/Symbolica.txt` |
| SymJIT | runs the compiled evaluators at binary64 | MIT |
| NinjaRS | one-loop integrand reduction | `0BSD` |
| TIRust | one-loop tensor-integral reduction | `0BSD`; its scalar integrals are transcribed from OneLOop with Andreas van Hameren's permission (`licenses/TIRust.txt`) |
| oneloopmaster | one-loop scalar integrals | `0BSD`; a transcription of OneLOop, relicensed with Andreas van Hameren's permission (`licenses/oneloopmaster.txt`) |
| GammaLoop crates (FeynKit, Spenso, Idenso, linnet) | loop kinematics and tensor algebra | MIT OR Apache-2.0, MIT, or GammaLoop's no-restrictions license, per crate; the vendored `dot-parser` is GPL-2.0-or-later |
| other Rust crates, among them Rug with GMP, MPFR and MPC | native dependencies | their own licenses, in `licenses/rust/`; GMP, MPFR, MPC, `rug` and `gmp-mpfr-sys` are LGPL-3.0-or-later |
| UFO model loader | reads UFO models | MIT |
| shipped models | model data | per model, in `PROVENANCE.toml` and `licenses/` |

The pyAmpliCol project has the Symbolica licensor's express permission to
redistribute the Symbolica components its native libraries need. That
permission is not a general grant to redistribute Symbolica separately.

The original Fortran AmpliCol, which
[profiling campaigns](profiling-campaigns.md) can use as an independent
reference, is not shipped with pyAmpliCol and is not needed to generate or
evaluate. pyAmpliCol does not depend on LHAPDF.

## See also

- [Installation](installation.md): what the wheels contain and require.
- [How pyAmpliCol works](architecture-overview.md): where in the pipeline
  Symbolica is used.
- [Troubleshooting](troubleshooting.md#symbolica-license-or-restricted-mode-messages):
  license messages and their remedies.

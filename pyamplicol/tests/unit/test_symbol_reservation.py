# SPDX-License-Identifier: 0BSD
"""The aligned symbol blocks are reserved once per process, before any load
(``_internal.physics.reservation``): only their allocator first registers a
reserved name. Generations stay parallel; every reproduction of the review
is either served by construction or refused with the typed error named.

Every probe runs in a fresh interpreter (the reservation is per process)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.loop_physics

ROOT = Path(__file__).resolve().parents[2]


def _probe(script: str, *arguments: object, timeout: float = 1800, env=None):
    run = subprocess.run(
        [sys.executable, "-c", script, *map(str, arguments)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=timeout,
        env=env,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    return json.loads(run.stdout.strip().splitlines()[-1])


# Shared by the probes: the shipped electroweak artifact, its expected
# points, and its parameter state.
_EW = """
import json, os, sys, threading, time
from pathlib import Path

from pyamplicol._internal import selftest_virtual_ew as ew
from pyamplicol.loops.v2.artifact import read_native_process, read_plan

artifact = ew.fixture_root() / "artifact"
expected = json.loads((ew.fixture_root() / "expected.json").read_text())
points = [[list(map(float, p)) for p in point] for point in expected["points"]]
mu = [float(x) for x in expected["mu_r2"]]
(pacbin,) = artifact.glob("processes/*/loop-runtime.pacbin")
state = read_native_process(pacbin, read_plan(pacbin)).trees.parameters


def load_and_evaluate():
    from pyamplicol import Runtime

    runtime = Runtime.load(artifact, process=ew.NAME, mute_warnings=True)
    return repr(runtime.evaluate(points, mu_r2=mu).values)


def state_value(evaluator):
    width = evaluator.get_instructions().input_count
    row = [complex(0.75 + 0.125 * k, 0.0) for k in range(width)]
    return [repr(v) for v in evaluator.evaluate_complex([row])[0][:4]]


def aligned():
    # The published blocks' exact id check, read again.
    from pyamplicol._internal.physics import canonical_order, reservation
    from pyamplicol.loops.scalar_frontend import _PREDICATES
    from pyamplicol.loops.v2 import assemble

    try:
        reservation.check_aligned_ids(list(_PREDICATES.values()))
        reservation.check_aligned_ids(assemble._CANONICAL_SYMBOLS[: 1 << 16])
        reservation.check_aligned_ids(canonical_order._POOL[: 1 << 16])
        reservation.check_aligned_ids(canonical_order._TENSOR_POOL[: 1 << 16])
    except Exception as error:
        return f"misaligned: {error}"
    return "aligned"
"""


# ---------------------------------------------------------------------------
# Two user threads calling Generator.generate (r1).

_GENERATIONS = """
import json, math, sys, threading
from collections import Counter
from pathlib import Path

from pyamplicol import GenerationConfig, Generator, Runtime
from pyamplicol._internal import selftest_virtual_ew as ew
from pyamplicol._internal import selftest_virtual_li as li
from pyamplicol.api import ProcessRequest, ProcessSet
from pyamplicol.config import resolve_config

out, kinds = Path(sys.argv[1]), sys.argv[2].split(",")
loops = {"ew": ew, "li": li}


def generate(index, kind):
    target = out / f"{kind}{index}"
    if kind == "tree":
        Generator(GenerationConfig(workers=2)).generate("d d~ > z g", target)
        return
    module = loops[kind]
    config = resolve_config(module.card(target), base_dir=out)
    request = ProcessRequest.parse(module.PROCESS, name=module.NAME)
    Generator(config).generate(ProcessSet((request,)), target)


def values(index, kind):
    target = out / f"{kind}{index}"
    if kind == "tree":
        mz, energy = 91.188, 500.0
        p = (energy * energy - mz * mz) / (2 * energy)
        point = [
            [250.0, 0.0, 0.0, 250.0],
            [250.0, 0.0, 0.0, -250.0],
            [math.sqrt(p * p + mz * mz), 0.6 * p, 0.8 * p, 0.0],
            [p, -0.6 * p, -0.8 * p, 0.0],
        ]
        runtime = Runtime.load(target, process="d d~ > z g", mute_warnings=True)
        return repr(runtime.evaluate([point]))
    module = loops[kind]
    expected = json.loads((module.fixture_root() / "expected.json").read_text())
    points = [[list(map(float, p)) for p in point] for point in expected["points"]]
    runtime = Runtime.load(target, process=module.NAME, mute_warnings=True)
    options = {}
    if expected.get("mu_r2"):
        options["mu_r2"] = [float(x) for x in expected["mu_r2"]]
    result = runtime.evaluate(points, **options)
    return repr(getattr(result, "values", result))


errors = {}
barrier = threading.Barrier(len(kinds))


def run(index, kind):
    try:
        barrier.wait(timeout=60)
        generate(index, kind)
    except Exception as error:  # reported
        errors[index] = repr(error)


threads = [
    threading.Thread(target=run, args=(index, kind)) for index, kind in enumerate(kinds)
]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
from pyamplicol.loops.v2 import assemble

names = Counter(symbol.get_name() for symbol in assemble._CANONICAL_SYMBOLS)
print(json.dumps({
    "errors": errors,
    "values": {
        str(index): values(index, kind)
        for index, kind in enumerate(kinds)
        if index not in errors
    },
    "pool": len(assemble._CANONICAL_SYMBOLS),
    "distinct": len(names),
    "c0": names["pyamplicol_v2_canonical::c0"],
}))
"""


def _generations(tmp_path: Path, kinds: str) -> dict[str, object]:
    out = tmp_path / kinds.replace(",", "-")
    out.mkdir()
    return _probe(_GENERATIONS, out, kinds)


def test_generations_from_two_threads_are_served_with_their_own_values(tmp_path):
    """Two threads behind a barrier generate, in one fresh interpreter: an
    electroweak virtual (e- e+ > e- e+) and a loop-induced process (g g > h);
    two loop-induced ones; a tree (d d~ > z g) and a loop-induced one. On
    ``main`` the first pair refused both generations (a canonical block
    misaligned by the other thread's symbols) and the second published the
    canonical block twice. Here the generations run in parallel; each is
    served with the values of the same generation alone, and the loop
    canonical pool is one block with ``c0`` once."""

    alone = {kind: _generations(tmp_path, kind) for kind in ("ew", "li", "tree")}
    for kind, single in alone.items():
        assert single["errors"] == {}, (kind, single)
    for kinds in ("ew,li", "li,li", "tree,li"):
        together = _generations(tmp_path, kinds)
        assert together["errors"] == {}, (kinds, together)
        for index, kind in enumerate(kinds.split(",")):
            assert together["values"][str(index)] == alone[kind]["values"]["0"], (
                kinds,
                kind,
            )
        assert together["pool"] == 1 << 16, (kinds, together["pool"])
        assert together["distinct"] == 1 << 16, (kinds, together["distinct"])
        assert together["c0"] == 1, (kinds, together["c0"])


# ---------------------------------------------------------------------------
# The forced schedule: a check inside a loader's block (r2).

_SCHEDULE = (
    _EW
    + """
import shutil

from symbolica import Expression

from pyamplicol._internal import selftest_virtual_li as li
from pyamplicol._internal.physics import reservation, symbols
from pyamplicol.api import check

# A copy: the shipped card's relative model cache would land in the package.
copy = Path(sys.argv[1]) / "li"
shutil.copytree(li.fixture_root() / "artifact", copy)
at_c100, checked = threading.Event(), threading.Event()
construct = symbols._construct_symbol


def paused(name, **options):
    # The loader's reservation stops after c99 of the loop block until the
    # check ran (or 20 s).
    loader = threading.current_thread().name == "loader"
    if loader and name == "pyamplicol_v2_canonical::c100":
        at_c100.set()
        checked.wait(timeout=20)
    return construct(name, **options)


symbols._construct_symbol = paused
outcome = {}


def load():
    try:
        outcome["load"] = state_value(reservation.load_state(state)) and "loaded"
    except Exception as error:
        outcome["load"] = f"refused: {type(error).__name__}: {error}"


def run_check():
    at_c100.wait(timeout=60)
    try:
        check(copy, points=1)
        outcome["check"] = "served"
    except Exception as error:
        outcome["check"] = f"refused: {type(error).__name__}: {error}"
    checked.set()


threads = [
    threading.Thread(target=load, name="loader"),
    threading.Thread(target=run_check, name="checker"),
]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join()
outcome["blocks"] = aligned()
print(json.dumps(outcome))
"""
)


def test_a_check_inside_a_loaders_reservation_waits_and_both_are_served(tmp_path):
    """A forced schedule: a thread loading the shipped electroweak parameter
    state reserves the blocks and stops inside the loop canonical block
    (after ``c99``) while another runs the public ``check`` of the
    loop-induced self-test, whose preparation creates model symbols. On
    ``main`` the check's symbols landed inside the block and it was refused.
    Here the check's first creation waits for the reservation: both are
    served and every block holds its aligned ids."""

    outcome = _probe(_SCHEDULE, tmp_path, timeout=900)
    assert outcome == {"load": "loaded", "check": "served", "blocks": "aligned"}, (
        outcome
    )


# ---------------------------------------------------------------------------
# The audit: no product creation before the reservation outside it.

_AUDITED = (
    _EW
    + """
import math, shutil

from pyamplicol import GenerationConfig, Generator, ModelSource, Runtime
from pyamplicol._internal import selftest_virtual_li as li
from pyamplicol._internal.physics import reservation
from pyamplicol.api import check

out, step = Path(sys.argv[1]), sys.argv[2]
if step == "tree":
    Generator(GenerationConfig(workers=2)).generate("d d~ > z g", out / "tree")
    mz, energy = 91.188, 500.0
    p = (energy * energy - mz * mz) / (2 * energy)
    point = [
        [250.0, 0.0, 0.0, 250.0],
        [250.0, 0.0, 0.0, -250.0],
        [math.sqrt(p * p + mz * mz), 0.6 * p, 0.8 * p, 0.0],
        [p, -0.6 * p, -0.8 * p, 0.0],
    ]
    runtime = Runtime.load(out / "tree", process="d d~ > z g")
    runtime.evaluate([point])
    runtime.evaluate([point], precision=32)
elif step == "check":
    shutil.copytree(li.fixture_root() / "artifact", out / "li")
    check(out / "li", points=1)
elif step == "load":
    load_and_evaluate()
    reservation.load_state(state)
elif step == "heft":
    Generator().plan("g g > H g g", model=ModelSource.built_in_sm_heft())
elif step == "compile":
    import pyamplicol

    scalars = Path(pyamplicol.__file__).parent / "assets/models/ufo/scalars"
    ModelSource.from_path(scalars).compile(use_cache=False)
print(json.dumps({"published": reservation.published()}))
"""
)


@pytest.mark.parametrize("step", ["tree", "check", "load", "heft", "compile"])
def test_the_symbol_audit_finds_no_creation_before_the_reservation(tmp_path, step):
    """With the audit instrument on (``_internal.symbol_audit``), a
    two-worker tree generation with binary64 and 32-digit evaluations, a
    check of the loop-induced self-test, the loads of the shipped
    electroweak artifact and parameter state, a plan on the scalar HEFT
    model (whose contact contracts parse model expressions) and a UFO
    compile create no Symbolica symbol before the aligned blocks are
    reserved: neither through pyAmpliCol's own calls nor, read from the
    symbol table when the reservation starts, through native code or other
    packages. Every path that creates or loads reserves first."""

    records = tmp_path / "audit"
    out = tmp_path / "out"
    out.mkdir()
    environment = {**os.environ, "PYAMPLICOL_SYMBOL_AUDIT": str(records)}
    _probe(_AUDITED, out, step, env=environment)
    found = [
        json.loads(line)
        for path in sorted(records.glob("audit-*.jsonl"))
        for line in path.read_text().splitlines()
    ]
    missed = [
        (record["entry"], record["site"])
        for record in found
        if record["created"] is not False
    ]
    assert missed == [], missed


def test_the_product_loads_stored_symbolica_data_only_through_the_reservation():
    """The only calls of Symbolica's loaders in the package are the
    reservation's load helpers (``reservation.load_state``,
    ``load_expression``): a new load site cannot skip the reservation."""

    import re

    package = ROOT / "src" / "pyamplicol"
    loader = re.compile(r"(?<![\w.])(?:symbolica\.)?(?:Evaluator|Expression)\.load\(")
    found = [
        f"{path.relative_to(package)}:{number}"
        for path in sorted(package.rglob("*.py"))
        if path.name != "reservation.py"
        for number, line in enumerate(path.read_text().splitlines(), 1)
        if loader.search(line) and not line.lstrip().startswith("#")
    ]
    assert found == [], found


# ---------------------------------------------------------------------------
# Callbacks and application pools (r3, r4): served, as on main.

_CALLBACKS = (
    _EW
    + """
from concurrent.futures import ThreadPoolExecutor

from pyamplicol import GenerationConfig, Generator
from pyamplicol.reporting import CallbackProgressSink, ProgressStart

out, bound = Path(sys.argv[1]), 300.0
held, release = threading.Event(), threading.Event()
results = {}


def hold(event):
    # Generation A, on its own thread: at its first progress event its sink
    # plans another process, then holds A until the pool's work is done.
    if isinstance(event, ProgressStart) and not held.is_set():
        try:
            Generator().plan("u u~ > d d~")
            results["sink_plan"] = "served"
        except Exception as error:
            results["sink_plan"] = f"{type(error).__name__}: {error}"
        held.set()
        release.wait(bound)


def generation_a():
    sink = CallbackProgressSink(hold)
    Generator(GenerationConfig(workers=2), progress=sink).generate(
        "d d~ > z g", out / "tree"
    )
    results["A"] = "served"


a = threading.Thread(target=generation_a)
a.start()
assert held.wait(bound), "generation A never started"
name = "pyamplicol-analysis"
with ThreadPoolExecutor(max_workers=2, thread_name_prefix=name) as pool:
    load = pool.submit(load_and_evaluate)
    plan = pool.submit(lambda: Generator().plan("u u~ > d d~"))
    for label, future in (("load", load), ("plan", plan)):
        try:
            future.result(timeout=bound)
            results[label] = "served"
        except Exception as error:
            results[label] = f"{type(error).__name__}: {error}"
release.set()
a.join(bound)
print(json.dumps(results))
"""
)


def test_callbacks_and_application_pools_are_served_while_a_generation_runs(
    tmp_path,
):
    """A progress sink of a running generation plans another process, and an
    application pool named ``pyamplicol-analysis`` loads and evaluates the
    shipped electroweak artifact and plans, all while that generation is
    held inside its sink: all served, and the held generation completes.
    Nothing is serialised and no callback is marked."""

    results = _probe(_CALLBACKS, tmp_path, timeout=900)
    assert results == {
        "sink_plan": "served",
        "load": "served",
        "plan": "served",
        "A": "served",
    }, results


# ---------------------------------------------------------------------------
# Forks (r3, r4).

_FORKS = (
    _EW
    + """
import multiprocessing

mode, out, bound = sys.argv[1], Path(sys.argv[2]), 300.0
status = {}


def compile_scalars():
    import pyamplicol
    from pyamplicol import ModelSource

    scalars = Path(pyamplicol.__file__).parent / "assets/models/ufo/scalars"
    ModelSource.from_path(scalars).compile(use_cache=False)


def application_hook():
    # An application's own child hook that calls into pyAmpliCol.
    try:
        compile_scalars()
        (out / f"hook-{os.getpid()}").write_text("served")
    except BaseException as error:
        (out / f"hook-{os.getpid()}").write_text(f"{type(error).__name__}: {error}")


if mode == "hook-before":
    os.register_at_fork(after_in_child=application_hook)
import pyamplicol  # noqa: E402
from pyamplicol.api.errors import SymbolTableForkError  # noqa: E402

if mode == "hook-after":
    from pyamplicol._internal.physics import reservation

    reservation.reserve()
    os.register_at_fork(after_in_child=application_hook)


def child():
    load_and_evaluate()


def fork_and_wait(label, work=child):
    pid = os.fork()
    if pid == 0:
        try:
            work()
            os._exit(0)
        except SymbolTableForkError:
            os._exit(3)
        except BaseException:
            os._exit(1)
    deadline = time.monotonic() + bound
    while time.monotonic() < deadline:
        done, code = os.waitpid(pid, os.WNOHANG)
        if done:
            status[label] = os.waitstatus_to_exitcode(code)
            hook = out / f"hook-{pid}"
            if hook.exists():
                status["hook"] = hook.read_text()
            return
        time.sleep(0.05)
    os.kill(pid, 9)
    os.waitpid(pid, 0)
    status[label] = "hung"


held, release = threading.Event(), threading.Event()


def generation_a(on_hold=()):
    from pyamplicol import GenerationConfig, Generator
    from pyamplicol.reporting import CallbackProgressSink, ProgressStart

    def hold(event):
        if isinstance(event, ProgressStart) and not held.is_set():
            for action in on_hold:
                action()
            held.set()
            release.wait(bound)

    sink = CallbackProgressSink(hold)
    Generator(GenerationConfig(workers=2), progress=sink).generate(
        "d d~ > z g", out / "tree"
    )


a = None
if mode in ("held", "multiprocessing"):
    a = threading.Thread(target=generation_a)
    a.start()
    assert held.wait(bound)
if mode == "owner":
    a = threading.Thread(target=generation_a, args=([lambda: fork_and_wait("child")],))
    a.start()
    assert held.wait(bound)
elif mode == "multiprocessing":
    process = multiprocessing.get_context("fork").Process(target=child)
    process.start()
    process.join(bound)
    if process.is_alive():
        process.kill()
        status["child"] = "hung"
    else:
        status["child"] = process.exitcode
elif mode == "reserving":
    # Another thread stopped in the middle of the reservation.
    from pyamplicol._internal.physics import reservation, symbols

    inside, resume = threading.Event(), threading.Event()
    construct = symbols._construct_symbol

    def paused(name, **options):
        if name == "pyamplicol_v2_canonical::c100":
            inside.set()
            resume.wait(bound)
        return construct(name, **options)

    symbols._construct_symbol = paused
    reserver = threading.Thread(target=reservation.reserve)
    reserver.start()
    assert inside.wait(bound), "the reservation never started"
    fork_and_wait("child", lambda: reservation.load_state(state))
    resume.set()
    reserver.join(bound)
    status["parent"] = aligned()
elif mode in ("held", "idle", "hook-before", "hook-after"):
    fork_and_wait("child")
if a is not None:
    release.set()
    a.join(bound)
print(json.dumps(status))
"""
)


@pytest.mark.parametrize(
    ("mode", "expected"),
    [
        ("held", {"child": 0}),
        ("idle", {"child": 0}),
        ("owner", {"child": 0}),
        ("multiprocessing", {"child": 0}),
        ("hook-before", {"child": 0, "hook": "served"}),
        ("hook-after", {"child": 0, "hook": "served"}),
        ("reserving", {"child": 3, "parent": "aligned"}),
    ],
)
def test_a_forked_child_is_served_or_refused_never_hung(tmp_path, mode, expected):
    """A child forked while a generation runs in another thread, while none
    runs, from the generation's own thread (in its sink), or through the
    ``multiprocessing`` fork context loads and evaluates the shipped
    electroweak artifact and exits 0. An application's own child hook that
    compiles the shipped scalars model, registered in an idle
    single-threaded process before pyAmpliCol reserved anything, or after
    its blocks are reserved, is served. A child forked while another thread
    was in the middle of the reservation refuses its first stored-state load
    at once with ``SymbolTableForkError`` (exit 3), and the parent's
    reservation completes aligned. pyAmpliCol installs no at-fork hook;
    every wait is bounded."""

    out = tmp_path / mode
    out.mkdir()
    status = _probe(_FORKS, mode, out, timeout=900)
    assert status == expected, status


# ---------------------------------------------------------------------------
# Stored states and expressions (r1 to r4).

_SAVE = """
import json, sys
from pathlib import Path

from symbolica import Expression, FunctionDefinition, S

kind, path = sys.argv[1], Path(sys.argv[2])
x, a = S("reservation_test_x", "reservation_test_a")
if kind in ("c65535", "c70000"):
    from pyamplicol.loops.v2 import assemble

    index = int(kind[1:])
    pool = assemble._canonical_symbols(index + 1)
    # A stored expression (``Expression.save``: its own symbols' records).
    expression = pool[index] * x + 3
    expression.save(str(path))
    extra = {
        "pool": len(assemble._CANONICAL_SYMBOLS),
        "expression": expression.to_canonical_string(),
    }
    if index >= 1 << 16:
        from pyamplicol._internal.physics.reservation import check_aligned_ids

        check_aligned_ids(pool[1 << 16 : 1 << 17])
        extra["second_block"] = "aligned"
    print(json.dumps(extra))
    sys.exit(0)
elif kind in ("helper", "nested", "reserved-producer"):
    from pyamplicol._internal.physics.symbols import symbols

    if kind == "helper":
        helper = symbols.model_owned("pyamplicol_canonical", "f")
    elif kind == "nested":
        data = 1
        for _ in range(65):
            data = [data]
        helper = S("reservation_test::f", data={"nested": data})
    else:
        from pyamplicol._internal.physics.reservation import reserve

        reserve()
        helper = S("reservation_test::g")
    evaluator = Expression.evaluator_multiple(
        [helper(x)],
        [x],
        functions=[FunctionDefinition(helper, [a], a + 7, inlining="never")],
        jit_compile=False,
    )
    extra = {"name": helper.get_name()}
path.write_bytes(bytes(evaluator.save()))
print(json.dumps(extra))
"""

_LOAD = """
import json, sys
from pathlib import Path

mode, path = sys.argv[1], Path(sys.argv[2])
state = path.read_bytes()
result = {}
from pyamplicol._internal.physics import reservation
from pyamplicol.api.errors import SymbolTableError

if mode == "expression":
    result["value"] = reservation.load_expression(path).to_canonical_string()
else:
    if mode == "direct":
        from symbolica import Evaluator

        evaluator = Evaluator.load(state)
    else:
        evaluator = reservation.load_state(state)
    value = evaluator.evaluate_complex([[complex(3.0)]])[0][0]
    result["value"] = [value.real, value.imag]
from pyamplicol.loops.v2 import assemble

for label, count in (("block0", 10), ("growth", (1 << 16) + 5)):
    try:
        assemble._canonical_symbols(count)
        result[label] = "served"
    except SymbolTableError as error:
        result[label] = f"SymbolTableError: {error}"
from pyamplicol._internal.physics import canonical_order

try:
    canonical_order.canonical_symbols((1 << 16) + 5)
    result["other_pool_growth"] = "served"
except SymbolTableError as error:
    result["other_pool_growth"] = f"SymbolTableError: {error}"
print(json.dumps(result))
"""


def test_an_expression_naming_c65535_loads_aligned_after_the_reservation(tmp_path):
    """A stored expression naming the loop canonical symbol ``c65535`` (the
    last of block 0; on ``main``, loaded first it took an id below the
    block, and an unaligned block passed the probe check): loaded through
    the product in a fresh process it finds the reserved symbol and reads
    back as saved, and the pools grow past block 0."""

    path = tmp_path / "c65535.dat"
    saved = _probe(_SAVE, "c65535", path)
    loaded = _probe(_LOAD, "expression", path)
    assert loaded == {
        "value": saved["expression"],
        "block0": "served",
        "growth": "served",
        "other_pool_growth": "served",
    }, loaded


def test_a_load_past_the_published_range_caps_only_that_pools_growth(tmp_path):
    """A producer grows the loop canonical pool past block 0 (a legitimate
    request for more than 2^16 symbols: the second block is aligned too) and
    saves an expression naming ``c70000``. Loaded through the product in a
    fresh process, the expression reads back as saved and block 0 still
    serves; ``c70000`` now sits at an id no block can hold,
    so that pool's growth past block 0 is refused with ``SymbolTableError``
    naming the load and the name, while the other canonical pool grows."""

    path = tmp_path / "c70000.dat"
    saved = _probe(_SAVE, "c70000", path)
    assert saved["pool"] == 1 << 17, saved
    assert saved["second_block"] == "aligned", saved
    loaded = _probe(_LOAD, "expression", path)
    assert loaded["value"] == saved["expression"], loaded
    assert loaded["block0"] == "served", loaded
    assert loaded["growth"].startswith("SymbolTableError: "), loaded
    assert (
        "loading a stored expression registered pyamplicol_v2_canonical::c70000"
        in loaded["growth"]
    ), loaded
    assert loaded["other_pool_growth"] == "served", loaded


@pytest.mark.parametrize("kind", ["helper", "nested", "reserved-producer"])
def test_genuine_saved_evaluators_load_as_under_a_direct_load(tmp_path, kind):
    """Saved evaluators of a non-inlined helper f(a) = a + 7: a model helper
    whose name holds a reserved namespace as an interior component
    (``symbols.model_owned("pyamplicol_canonical", "f")``), a helper with 65
    nested metadata lists, and a helper saved by a process that reserved
    the blocks (its full state carries their padding and canonical
    symbols). Loaded through the product they give f(3) = 10, as a direct
    ``Evaluator.load`` in a fresh process does; the blocks stay aligned and
    grow. No parser of Symbolica's format is involved."""

    state = tmp_path / f"{kind}.state"
    _probe(_SAVE, kind, state)
    direct = _probe(_LOAD, "direct", state)
    product = _probe(_LOAD, "product", state)
    assert direct["value"] == [10.0, 0.0], direct
    assert product == {
        "value": [10.0, 0.0],
        "block0": "served",
        "growth": "served",
        "other_pool_growth": "served",
    }, product


# ---------------------------------------------------------------------------
# A direct load before the reservation; foreign creation during it.

_EXPRESSION = """
import json, sys

from symbolica import S

from pyamplicol.loops.v2 import assemble

# A producer's stored expression naming the loop canonical c5 (only the
# expression's own symbols are exported with it).
c5 = assemble._canonical_symbols(6)[5]
expression = S("reservation_test::x") * c5 + 1
expression.save(sys.argv[1])
print(json.dumps({"expression": expression.to_canonical_string()}))
"""

_DIRECT = (
    _EW
    + """
from symbolica import Expression

from pyamplicol._internal.physics import reservation
from pyamplicol.api.errors import SymbolTableError

mode, path = sys.argv[1], sys.argv[2]
result = {}
if mode == "reserved-first":
    import pyamplicol

    pyamplicol.reserve_symbols()
# The user's own load, with Symbolica directly.
result["direct"] = Expression.load(path).to_canonical_string()
attempts = []
for name, call in (
    ("reserve_symbols", lambda: __import__("pyamplicol").reserve_symbols()),
    ("load_expression", lambda: reservation.load_expression(path)),
    ("again", lambda: __import__("pyamplicol").reserve_symbols()),
):
    try:
        call()
        attempts.append((name, "served"))
    except SymbolTableError as error:
        attempts.append((name, f"SymbolTableError: {error}"))
result["attempts"] = attempts
if mode == "reserved-first":
    result["product"] = reservation.load_expression(path).to_canonical_string()
    result["blocks"] = aligned()
print(json.dumps(result))
"""
)


def test_a_direct_load_before_the_reservation_is_refused_typed(tmp_path):
    """A user loads a stored expression naming the loop canonical ``c5``
    with Symbolica directly before pyAmpliCol reserved its blocks: that
    expression is the user's own and reads back as saved, but ``c5`` now
    holds an id outside any aligned block. The reservation then refuses
    with one ``SymbolTableError`` naming the cause and the cure
    (``pyamplicol.reserve_symbols()`` first), raised again by every later
    reserving call; nothing is served. Called first, ``reserve_symbols``
    makes the same direct load harmless: the product then loads the same
    expression, on aligned blocks."""

    path = tmp_path / "c5.dat"
    saved = _probe(_EXPRESSION, path)["expression"]
    refused = _probe(_DIRECT, "direct-first", path)
    assert refused["direct"] == saved, refused
    names = [name for name, _outcome in refused["attempts"]]
    assert names == ["reserve_symbols", "load_expression", "again"], refused
    for _name, outcome in refused["attempts"]:
        assert outcome.startswith("SymbolTableError: "), refused
    message = refused["attempts"][0][1]
    assert "loaded with Symbolica directly" in message, message
    assert "pyamplicol.reserve_symbols()" in message, message
    assert len({outcome for _name, outcome in refused["attempts"]}) == 1, refused
    served = _probe(_DIRECT, "reserved-first", path)
    assert served["direct"] == saved, served
    assert all(outcome == "served" for _name, outcome in served["attempts"]), served
    assert served["product"] == saved, served
    assert served["blocks"] == "aligned", served


_FOREIGN = """
import json

from symbolica import S

from pyamplicol._internal.physics import reservation, symbols
from pyamplicol.api.errors import SymbolTableError

construct = symbols._construct_symbol


def interleaved(name, **options):
    # Another thread's own Symbolica symbol, created among the loop block's.
    if name == "pyamplicol_v2_canonical::c300":
        S("foreign_thread::x")
    return construct(name, **options)


symbols._construct_symbol = interleaved
outcomes = []
for _ in range(2):
    try:
        reservation.reserve()
        outcomes.append("served")
    except SymbolTableError as error:
        outcomes.append(f"SymbolTableError: {error}")
try:
    from pyamplicol.loops.v2 import assemble

    assemble._canonical_symbols(1)
    outcomes.append("served")
except SymbolTableError as error:
    outcomes.append(f"SymbolTableError: {error}")
print(json.dumps({"outcomes": outcomes, "published": reservation.published()}))
"""


def test_a_foreign_creation_during_the_reservation_is_refused_typed():
    """A symbol created by other code among the loop canonical block's ids
    during the one-time reservation (a user's thread calling Symbolica
    directly, which no lock of pyAmpliCol can exclude): the verification
    refuses the block with ``SymbolTableError`` naming the causes, raised
    again by every later call; nothing is published or served."""

    result = _probe(_FOREIGN, timeout=600)
    outcomes = result["outcomes"]
    assert len(outcomes) == 3 and len(set(outcomes)) == 1, result
    assert outcomes[0].startswith("SymbolTableError: "), result
    assert "another thread created Symbolica symbols" in outcomes[0], result
    assert "do not hold consecutive Symbolica ids" in outcomes[0], result
    assert result["published"] is False, result


# ---------------------------------------------------------------------------
# A product-written cache entry carrying a coefficient ring's c1 (r4).

_RING_GENERATE = """
import json, sys
from pathlib import Path

from pyamplicol import Generator
from pyamplicol._internal import selftest_virtual_li as s
from pyamplicol.api import ProcessRequest, ProcessSet
from pyamplicol.config import resolve_config
from pyamplicol.loops import preparation_cache

out, cache, mode = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3]
if mode == "ring":
    # A legitimate coefficient-ring computation on the loop canonical c1
    # (Symbolica keeps its variable list process-wide; every later export
    # carries c1's record).
    from symbolica import S

    from pyamplicol.loops.v2 import assemble

    c1 = assemble._canonical_symbols(2)[1]
    x = S("ring_test::x")
    (x * c1 + x).set_coefficient_ring([c1])
hits = []
read = preparation_cache._program_from_entry


def counted(*args, **kwargs):
    program = read(*args, **kwargs)
    hits.append(1)
    return program


preparation_cache._program_from_entry = counted
config = resolve_config(s.card(out, cache), base_dir=out.parent)
request = ProcessRequest.parse(s.PROCESS, name=s.NAME)
Generator(config).generate(ProcessSet((request,)), out)
from pyamplicol._internal.physics import reservation
from pyamplicol.loops.v2 import assemble

assemble._canonical_symbols(1)
reservation.check_aligned_ids(assemble._CANONICAL_SYMBOLS[: 1 << 16])
(pacbin,) = out.glob("processes/*/loop-runtime.pacbin")
print(json.dumps({"hits": len(hits), "plan": pacbin.read_bytes().hex()}))
"""

_RAW_PAYLOAD = """
import json, sys
from pathlib import Path

from symbolica import Expression

before = set(Expression.get_all_symbol_names())
for path in sys.argv[1:]:
    Expression.load(path)
new = set(Expression.get_all_symbol_names()) - before
print(json.dumps({"c1": "pyamplicol_v2_canonical::c1" in new}))
"""


def test_a_cache_entry_carrying_a_coefficient_rings_c1_loads_aligned(tmp_path):
    """The review's sequence (the public g g > h self-test generation with
    the loop preparation cache): the producer computes a legitimate
    coefficient ring over the loop canonical ``c1``, so the entries it
    writes carry ``c1``'s record (shown by loading their payloads into a
    bare Symbolica). On ``main`` a fresh process with that untouched cache
    then refused the identical generation (a misaligned canonical block).
    Here the fresh process gets cache hits, its canonical block passes the
    exact id check, and its stored plan equals the one built without the
    cache."""

    from pyamplicol.loops.preparation_cache import ENTRY_KIND

    environment = {**os.environ, "PYAMPLICOL_LOOP_PREPARATION_CACHE": "1"}
    cache = tmp_path / "cache"
    produced = _probe(
        _RING_GENERATE, tmp_path / "producer", cache, "ring", env=environment
    )
    assert produced["hits"] == 0, produced
    payloads = []
    for index, entry in enumerate(sorted(p for p in cache.rglob("*") if p.is_file())):
        header, _separator, payload = entry.read_bytes().partition(b"\n")
        if ENTRY_KIND.encode() in header:
            target = tmp_path / f"payload{index}"
            target.write_bytes(payload)
            payloads.append(target)
    assert payloads, sorted(str(path) for path in cache.rglob("*"))
    assert _probe(_RAW_PAYLOAD, *payloads)["c1"], payloads
    hit = _probe(_RING_GENERATE, tmp_path / "hit", cache, "plain", env=environment)
    assert hit["hits"] >= 1, hit["hits"]
    cold = _probe(
        _RING_GENERATE, tmp_path / "cold", tmp_path / "empty", "plain", env=environment
    )
    assert cold["hits"] == 0, cold["hits"]
    assert hit["plan"] == cold["plan"]

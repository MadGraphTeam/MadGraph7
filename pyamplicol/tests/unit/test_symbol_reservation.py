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


# Shared by the probes that interrupt a claim: ``hook(name, action)`` runs
# ``action`` in the allocator (``reservation._register``) just before it
# creates ``name``, on the claiming thread.
_HOOK = """
from pyamplicol._internal.physics import reservation as _reservation

_hooks = {}
_register = _reservation._register


def _hooked(names, attributes=None):
    names = list(names)
    for target, action in list(_hooks.items()):
        if target in names:
            cut = names.index(target)
            first = _register(names[:cut], attributes)
            action()
            return first + _register(names[cut:], attributes)
    return _register(names, attributes)


def hook(name, action):
    _hooks[name] = action
    _reservation._register = _hooked
"""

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
    + _HOOK
    + """
import shutil

from symbolica import Expression

from pyamplicol._internal import selftest_virtual_li as li
from pyamplicol._internal.physics import reservation
from pyamplicol.api import check

# A copy: the shipped card's relative model cache would land in the package.
copy = Path(sys.argv[1]) / "li"
shutil.copytree(li.fixture_root() / "artifact", copy)
at_c100, checked = threading.Event(), threading.Event()


def paused():
    # The loader's reservation stops after c99 of the loop block until the
    # check ran (or 20 s).
    if threading.current_thread().name == "loader":
        at_c100.set()
        checked.wait(timeout=20)


hook("pyamplicol_v2_canonical::c100", paused)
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
    + _HOOK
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
    from pyamplicol._internal.physics import reservation

    inside, resume = threading.Event(), threading.Event()

    def paused():
        inside.set()
        resume.wait(bound)

    hook("pyamplicol_v2_canonical::c100", paused)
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


_FOREIGN = (
    _HOOK
    + """
import json

from symbolica import S

from pyamplicol._internal.physics import reservation
from pyamplicol.api.errors import SymbolTableError

# Another thread's own Symbolica symbol, created among the loop block's.
hook("pyamplicol_v2_canonical::c300", lambda: S("foreign_thread::x"))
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
)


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
    assert "do not hold the consecutive Symbolica ids" in outcomes[0], result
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


# ---------------------------------------------------------------------------
# The allocator owns what it publishes (r5 review, 1).

_SEEDED = """
import json

from symbolica import Expression, S

# A user's own aligned loop canonical block, c17 declared real, created
# before pyAmpliCol reserved anything: the ids are right, the symbols are not
# pyAmpliCol's.
gap = -len(Expression.get_all_symbol_names()) % (1 << 16)
S(*[f"user_padding::p{k}" for k in range(gap)])
for k in range(1 << 16):
    if k == 17:
        S(f"pyamplicol_v2_canonical::c{k}", is_real=True)
    else:
        S(f"pyamplicol_v2_canonical::c{k}")
import pyamplicol
from pyamplicol.api.errors import SymbolTableError
from pyamplicol.loops.v2 import assemble

outcomes = {}
for name, call in (
    ("reserve_symbols", pyamplicol.reserve_symbols),
    ("canonical_symbols", lambda: assemble._canonical_symbols(18)),
):
    try:
        call()
        outcomes[name] = "served"
    except SymbolTableError as error:
        outcomes[name] = f"{type(error).__name__}: {error}"
outcomes["pool"] = len(assemble._CANONICAL_SYMBOLS)
print(json.dumps(outcomes))
"""


def test_a_preexisting_aligned_block_is_never_claimed(tmp_path):
    """The review's seed: an aligned loop canonical block created by other
    code before the reservation, ``c17`` declared real (a canonical stage on
    18 complex inputs then turned ``conj(p17)`` into ``p17``, +i for -i).
    The allocator publishes only names it first registered itself: the
    reservation refuses with ``SymbolTableError`` naming the name, every
    later reserving call too, and no canonical stage runs on that block."""

    outcomes = _probe(_SEEDED, timeout=600)
    assert outcomes["pool"] == 0, outcomes
    for name in ("reserve_symbols", "canonical_symbols"):
        assert outcomes[name].startswith("SymbolTableError: "), outcomes
        assert "pyamplicol_v2_canonical::c0 existed" in outcomes[name], outcomes


# ---------------------------------------------------------------------------
# One account for growth, loads and forks (r5 review, 2).

_GROWTH = (
    _EW
    + _HOOK
    + """
from symbolica import Expression, S

from pyamplicol._internal.physics import reservation
from pyamplicol.api.errors import SymbolTableError
from pyamplicol.loops.v2 import assemble

mode, folder = sys.argv[1], Path(sys.argv[2])
result = {}
reservation.reserve()


def grow(count):
    try:
        assemble._canonical_symbols(count)
        return "served"
    except Exception as error:
        return f"{type(error).__name__}: {error}"


if mode == "load-during-growth":
    # A load of the constant 1 while another thread is inside the claim of
    # c65536: it waits for the claim, and is charged with nothing.
    one = folder / "one.dat"
    Expression.num(1).save(str(one))
    inside, order = threading.Event(), []

    def paused():
        inside.set()
        time.sleep(1.0)
        order.append("claim")

    hook("pyamplicol_v2_canonical::c65536", paused)
    grower = threading.Thread(target=lambda: result.update(first=grow((1 << 16) + 1)))
    grower.start()
    assert inside.wait(60)
    reservation.load_expression(one)
    order.append("load")
    grower.join(120)
    result["order"] = order
    result["capped"] = dict(reservation._STATE["capped"])
    result["second"] = grow((1 << 17) + 1)
elif mode == "symbol-inside-growth":
    # An ordinary symbol created among block 1's members.
    hook("pyamplicol_v2_canonical::c65600", lambda: S("other_code::y"))
    result["first"] = grow((1 << 16) + 1)
    result["again"] = grow((1 << 16) + 1)
    result["block0"] = grow(10)
elif mode == "c070000":
    # A name the allocator never creates (a leading zero) is ordinary.
    # Written by another process, so that this load registers the name.
    import subprocess

    path = folder / "c070000.dat"
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from symbolica import S; "
            "(S('pyamplicol_v2_canonical::c070000') + 1).save(sys.argv[1])",
            str(path),
        ],
        check=True,
    )
    before = set(Expression.get_all_symbol_names())
    reservation.load_expression(path)
    added = set(Expression.get_all_symbol_names()) - before
    result["registered"] = "pyamplicol_v2_canonical::c070000" in added
    result["capped"] = dict(reservation._STATE["capped"])
    result["growth"] = grow(70001)
elif mode == "fork-in-growth":
    # A child forked while another thread claims block 1.
    from pyamplicol.api.errors import SymbolTableForkError

    inside, resume = threading.Event(), threading.Event()

    def paused():
        inside.set()
        resume.wait(120)

    hook("pyamplicol_v2_canonical::c65537", paused)
    grower = threading.Thread(target=lambda: result.update(parent=grow((1 << 16) + 1)))
    grower.start()
    assert inside.wait(60)
    pid = os.fork()
    if pid == 0:
        code = 0
        for call in (
            lambda: __import__("pyamplicol").reserve_symbols(),
            lambda: assemble._canonical_symbols((1 << 16) + 1),
        ):
            try:
                call()
            except SymbolTableForkError:
                code = code * 10 + 3
            except BaseException:
                code = code * 10 + 1
        os._exit(code)
    deadline = time.monotonic() + 120
    status = "hung"
    while time.monotonic() < deadline:
        done, code = os.waitpid(pid, os.WNOHANG)
        if done:
            status = os.waitstatus_to_exitcode(code)
            break
        time.sleep(0.05)
    else:
        os.kill(pid, 9)
        os.waitpid(pid, 0)
    resume.set()
    grower.join(120)
    result["child"] = status
    reservation.check_aligned_ids(assemble._CANONICAL_SYMBOLS[1 << 16 : 1 << 17])
    result["block1"] = "aligned"
print(json.dumps(result))
"""
)


def test_a_load_during_a_growth_waits_and_is_charged_with_nothing(tmp_path):
    """A load of the constant 1 while another thread claims the block of
    ``c65536`` (on r5 it added no name yet capped the pool): it waits for
    the claim (one lock for claims and a load's accounting) and caps
    nothing; the pool then grows to 2^17 + 1."""

    result = _probe(_GROWTH, "load-during-growth", tmp_path, timeout=600)
    assert result == {
        "first": "served",
        "order": ["claim", "load"],
        "capped": {},
        "second": "served",
    }, result


def test_a_symbol_inside_a_grown_block_is_refused_typed(tmp_path):
    """An ordinary symbol created among the members of block 1 while it is
    claimed (on r5 a raw ``RuntimeError``): ``SymbolTableError`` naming the
    cause, nothing of the block published, the pool capped with that reason
    (its next growth refused typed), block 0 served."""

    result = _probe(_GROWTH, "symbol-inside-growth", tmp_path, timeout=600)
    assert result["first"].startswith("SymbolTableError: "), result
    assert "another thread created Symbolica symbols" in result["first"], result
    assert result["again"].startswith("SymbolTableError: "), result
    assert "growing it failed" in result["again"], result
    assert result["block0"] == "served", result


def test_only_names_the_allocator_creates_cap_a_pool(tmp_path):
    """A load registering ``c070000`` (a name the allocator never writes)
    caps nothing (on r5 it capped the pool for ``c70000``); the pool grows
    past ``c70000``."""

    result = _probe(_GROWTH, "c070000", tmp_path, timeout=600)
    assert result == {"registered": True, "capped": {}, "growth": "served"}, result


def test_a_child_forked_during_a_growth_is_refused_typed(tmp_path):
    """A child forked while another thread claims block 1 (on r5 its
    ``reserve_symbols`` reported success and its growth raised a raw
    ``RuntimeError``): ``reserve_symbols`` and the growth both raise
    ``SymbolTableForkError`` at once (exit 33); the parent's growth
    completes and block 1 is aligned."""

    result = _probe(_GROWTH, "fork-in-growth", tmp_path, timeout=600)
    assert result == {"parent": "served", "child": 33, "block1": "aligned"}, result


_STRESS = """
import json, sys, threading, time
from pathlib import Path

from symbolica import S

from pyamplicol._internal.physics import canonical_order, reservation
from pyamplicol.loops.v2 import assemble

folder, seconds = Path(sys.argv[1]), float(sys.argv[2])
reservation.reserve()
payloads = []
for k in range(4):
    path = folder / f"ordinary{k}.dat"
    (S(f"stress::x{k}") * S("pyamplicol_v2_canonical::c5") + k).save(str(path))
    payloads.append(path)
stop = time.monotonic() + seconds
errors, loads, grown = [], [0], {"loop": 0, "canonical": 0}


def grower(pool, function, step):
    count = 1 << 16
    while time.monotonic() < stop and count < 5 * (1 << 16):
        count += step
        try:
            function(count)
            grown[pool] = count
        except Exception as error:
            errors.append(f"{pool}: {type(error).__name__}: {error}")
            return


def loader(index):
    while time.monotonic() < stop:
        try:
            reservation.load_expression(payloads[index % len(payloads)])
            loads[0] += 1
        except Exception as error:
            errors.append(f"load: {type(error).__name__}: {error}")
            return


growers = (
    ("loop", assemble._canonical_symbols, 40000),
    ("canonical", canonical_order.canonical_symbols, 50000),
    ("loop", assemble._canonical_symbols, 70000),
)
threads = [threading.Thread(target=grower, args=arguments) for arguments in growers]
threads += [threading.Thread(target=loader, args=(k,)) for k in range(3)]
for thread in threads:
    thread.start()
for thread in threads:
    thread.join(600)
blocks = []
for pool in (assemble._CANONICAL_SYMBOLS, canonical_order._POOL):
    for start in range(0, len(pool), 1 << 16):
        try:
            reservation.check_aligned_ids(pool[start : start + (1 << 16)])
            blocks.append("aligned")
        except Exception as error:
            blocks.append(f"{type(error).__name__}: {error}")
print(json.dumps({
    "errors": errors,
    "loads": loads[0],
    "capped": dict(reservation._STATE["capped"]),
    "blocks": blocks,
    "sizes": [len(assemble._CANONICAL_SYMBOLS), len(canonical_order._POOL)],
}))
"""


def test_growths_and_loads_at_once_keep_every_block_owned_and_aligned(tmp_path):
    """Three threads grow the two canonical pools while three load stored
    expressions (ordinary names and a reserved name below the published
    range) for several seconds: no error, every published block holds
    consecutive ids from a multiple of 2^16, and no pool is capped (no load
    registered a reserved name past a range)."""

    result = _probe(_STRESS, tmp_path, 6.0, timeout=900)
    assert result["errors"] == [], result
    assert result["loads"] > 0, result
    assert result["capped"] == {}, result
    assert result["blocks"] and set(result["blocks"]) == {"aligned"}, result
    assert result["sizes"][0] > 1 << 16 and result["sizes"][1] > 1 << 16, result


# ---------------------------------------------------------------------------
# Re-entry on the claiming thread (r5 review, 3).

_ALARM = """
import json, signal, sys
from pathlib import Path

from symbolica import S

from pyamplicol._internal.physics import reservation

folder = Path(sys.argv[1])
seen = {}
c53 = folder / "c53.dat"
import subprocess
# The producer (another process) saves c53 + 1 and prints its canonical form.
saved = subprocess.run(
    [sys.executable, "-c",
     "import sys; from pyamplicol.loops.v2 import assemble; "
     "e = assemble._canonical_symbols(54)[53] + 1; e.save(sys.argv[1]); "
     "print(e.to_canonical_string())", str(c53)],
    check=True, capture_output=True, text=True,
).stdout.strip().splitlines()[-1]
seen["saved"] = saved
import pyamplicol
from pyamplicol.api.errors import SymbolTableError


def handler(signum, frame):
    # A user's handler, run on the thread that is reserving.
    seen["busy"] = reservation._STATE.get("claim") is not None
    for name, call in (
        ("reserve_symbols", pyamplicol.reserve_symbols),
        ("load", lambda: reservation.load_expression(c53)),
    ):
        try:
            call()
            seen[name] = "served"
        except SymbolTableError as error:
            seen[name] = f"{type(error).__name__}: {error}"


signal.signal(signal.SIGALRM, handler)
signal.setitimer(signal.ITIMER_REAL, 0.3)
pyamplicol.reserve_symbols()
signal.setitimer(signal.ITIMER_REAL, 0)
seen["published"] = reservation.published()
seen["after"] = reservation.load_expression(c53).to_canonical_string()
print(json.dumps(seen))
"""


def test_a_signal_handler_during_the_reservation_is_refused_not_served(tmp_path):
    """A real SIGALRM fires while the main thread reserves; its handler calls
    ``reserve_symbols`` and loads a saved ``c53`` (on r5 the first reported
    success before publication and the outer reservation then failed for
    good). Both raise ``SymbolTableError`` at once, saying the claim is in
    progress; the handler catches them, the outer reservation completes,
    and the same load is then served."""

    seen = _probe(_ALARM, tmp_path, timeout=600)
    assert seen["busy"] is True, seen
    for name in ("reserve_symbols", "load"):
        assert seen[name].startswith("SymbolTableReentry: "), seen
        assert "in progress" in seen[name], seen
    assert seen["published"] is True, seen
    # The same stored expression, loaded through the product's loader after
    # the reservation: equal to what the producer saved.
    assert seen["after"] == seen["saved"], seen
    assert "pyamplicol_v2_canonical::{}::c53" in seen["saved"], seen


# ---------------------------------------------------------------------------
# The promised type reaches the caller (r5 review, 4).

_EARLY_C53 = """
import json, math, shutil, sys
from pathlib import Path

from symbolica import S

S("pyamplicol_v2_canonical::c53")  # a user's own symbol, before any reservation
case, out = sys.argv[1], Path(sys.argv[2])
import pyamplicol
from pyamplicol import Generator, ModelSource, Runtime
from pyamplicol._internal import selftest_virtual_li as li
from pyamplicol.api import ProcessRequest, ProcessSet, check
from pyamplicol.config import resolve_config

try:
    if case == "generate":
        config = resolve_config(li.card(out / "li"), base_dir=out)
        request = ProcessRequest.parse(li.PROCESS, name=li.NAME)
        Generator(config).generate(ProcessSet((request,)), out / "li")
    elif case == "plan-heft":
        Generator().plan("g g > H g g", model=ModelSource.built_in_sm_heft())
    elif case == "check":
        shutil.copytree(li.fixture_root() / "artifact", out / "copy")
        check(out / "copy", points=1)
    elif case == "compile":
        scalars = Path(pyamplicol.__file__).parent / "assets/models/ufo/scalars"
        ModelSource.from_path(scalars).compile(use_cache=False)
    elif case == "evaluate32":
        runtime = Runtime.load(Path(sys.argv[3]), process="d d~ > z g")
        mz, energy = 91.188, 500.0
        p = (energy * energy - mz * mz) / (2 * energy)
        point = [
            [250.0, 0.0, 0.0, 250.0],
            [250.0, 0.0, 0.0, -250.0],
            [math.sqrt(p * p + mz * mz), 0.6 * p, 0.8 * p, 0.0],
            [p, -0.6 * p, -0.8 * p, 0.0],
        ]
        runtime.evaluate([point])
        runtime.evaluate([point], precision=32)
    elif case == "reserve":
        pyamplicol.reserve_symbols()
    outcome = "served"
except Exception as error:
    outcome = type(error).__name__
print(json.dumps({"outcome": outcome}))
"""


@pytest.fixture(scope="module")
def tree_artifact(tmp_path_factory):
    out = tmp_path_factory.mktemp("tree") / "tree"
    _probe(
        "import sys, json\n"
        "from pyamplicol import Generator\n"
        "Generator().generate('d d~ > z g', sys.argv[1])\n"
        "print(json.dumps({}))\n",
        out,
    )
    return out


@pytest.mark.parametrize(
    "case", ["reserve", "generate", "plan-heft", "check", "compile", "evaluate32"]
)
def test_every_reserving_public_entry_raises_the_symbol_table_error_itself(
    tmp_path, tree_artifact, case
):
    """With ``c53`` created by other code first, every public entry that can
    reserve (``reserve_symbols``, a loop generation, a plan on a contact
    model, ``check``, a UFO compile, a 32-digit evaluation of a valid tree
    artifact whose binary64 evaluation is served) raises exactly
    ``SymbolTableError``, never wrapped in another error (on r5 the 32-digit
    evaluation raised ``CompatibilityError`` and the plan ``GenerationError``)."""

    result = _probe(_EARLY_C53, case, tmp_path, tree_artifact, timeout=900)
    assert result == {"outcome": "SymbolTableError"}, result


def test_no_broad_handler_wraps_the_symbol_table_error():
    """Every handler of the package that catches ``Exception`` (or
    ``BaseException``, or everything) and raises another error lets
    ``SymbolTableError`` pass: an ``except SymbolTableError: raise`` before
    it, or, where the handler cleans up first (a progress end, discarded
    output), an ``isinstance(..., SymbolTableError)`` re-raise after the
    clean-up. A new wrapper between a reservation and a public entry cannot
    change the promised type. The reservation's own handlers record the
    failure and are exempt."""

    import ast

    package = ROOT / "src" / "pyamplicol"
    broad = {"Exception", "BaseException"}

    def names(handler):
        kind = handler.type
        if kind is None:
            return {"<all>"}
        items = kind.elts if isinstance(kind, ast.Tuple) else [kind]
        return {getattr(item, "id", getattr(item, "attr", "")) for item in items}

    missing = []
    for path in sorted(package.rglob("*.py")):
        if path.name == "reservation.py":
            continue
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Try):
                continue
            passed = False
            for handler in node.handlers:
                caught = names(handler)
                if caught & {"SymbolTableError", "PyAmpliColError"}:
                    passed = True
                wraps = any(
                    isinstance(item, ast.Raise)
                    and item.exc is not None
                    and not (
                        isinstance(item.exc, ast.Name) and item.exc.id == handler.name
                    )
                    for item in ast.walk(ast.Module(body=handler.body, type_ignores=[]))
                )
                checks = any(
                    isinstance(item, ast.Call)
                    and getattr(item.func, "id", "") == "isinstance"
                    and len(item.args) == 2
                    and "SymbolTableError" in ast.dump(item.args[1])
                    for item in ast.walk(ast.Module(body=handler.body, type_ignores=[]))
                )
                if (caught & (broad | {"<all>"})) and wraps and not (passed or checks):
                    missing.append(f"{path.relative_to(package)}:{handler.lineno}")
    assert missing == [], missing


# ---------------------------------------------------------------------------
# One claim, one state (r6 review, 3).

_HEFT_SIGNAL = """
import json, os, signal, sys

from pyamplicol import Generator, ModelSource
from pyamplicol._internal.physics import reservation

when = sys.argv[1]
seen = {}


def plan():
    Generator().plan("g g > H g g", model=ModelSource.built_in_sm_heft())


def handler(signum, frame):
    # The same public HEFT plan, in a SIGUSR1 handler on the planning thread.
    try:
        plan()
        seen["handler"] = "served"
    except Exception as error:
        seen["handler"] = type(error).__name__


fired = []


def deliver(what):
    if not fired and what == "reserving the aligned blocks":
        fired.append(what)
        os.kill(os.getpid(), signal.SIGUSR1)


signal.signal(signal.SIGUSR1, handler)
reservation._HOOKS[when] = deliver
try:
    plan()
    seen["outer"] = "served"
except Exception as error:
    seen["outer"] = f"{type(error).__name__}: {error}"
reservation._HOOKS.clear()
seen["published"] = reservation.published()
seen["failed"] = reservation._STATE["failed"] is not None
try:
    plan()
    seen["again"] = "served"
except Exception as error:
    seen["again"] = type(error).__name__
print(json.dumps(seen))
"""


@pytest.mark.parametrize(
    ("when", "handler"),
    [
        ("enter", "served"),
        ("claimed", "SymbolTableReentry"),
        ("published", "SymbolTableReentry"),
        ("released", "served"),
    ],
)
def test_a_signal_handler_running_the_same_heft_plan_never_breaks_the_outer(
    tmp_path, when, handler
):
    """The review's case: a public HEFT plan is interrupted by a real SIGUSR1
    whose handler runs the same plan (on r6 the handler was served and the
    outer plan refused its own ``truth`` predicate, leaving the process both
    published and failed; ``main`` served both). The signal arrives just
    before the reservation takes its claim, as its first act, at the end of
    its publication, or after the release. The outer plan is always served,
    the process is published and never failed, and a later plan is served.
    The handler's plan is served when no claim is held; while the claim is
    held by its own thread it gets ``SymbolTableError`` at once (the claim
    cannot be waited for on its own thread), where ``main`` served it on
    misordered symbols."""

    seen = _probe(_HEFT_SIGNAL, when, timeout=600)
    assert seen == {
        "handler": handler,
        "outer": "served",
        "published": True,
        "failed": False,
        "again": "served",
    }, seen


_HOOKS_X_ACTORS = """
import json, os, signal, subprocess, sys
from pathlib import Path

from symbolica import Expression, S

from pyamplicol._internal.physics import reservation
from pyamplicol.api.errors import SymbolTableError
from pyamplicol.loops.v2 import assemble

phase, hook, actor, folder = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
c53 = folder / "c53.dat"
subprocess.run(
    [sys.executable, "-c",
     "import sys; from symbolica import S; "
     "(S('pyamplicol_v2_canonical::c53') + 1).save(sys.argv[1])", str(c53)],
    check=True,
)
if phase == "growth":
    reservation.reserve()
    claim_what = "growing the pyamplicol_v2_canonical pool"
    block_first = "pyamplicol_v2_canonical::c65536"
    target = "pyamplicol_v2_canonical::c65553"
    run = lambda: assemble._canonical_symbols((1 << 16) + 1)  # noqa: E731
else:
    claim_what = "reserving the aligned blocks"
    block_first = "pyamplicol_v2_canonical::c0"
    target = "pyamplicol_v2_canonical::c17"
    run = reservation.reserve
seen = {}
fired = []


def handler(signum, frame):
    if actor == "escape":
        # An application's handler whose exception leaves the interrupted
        # call (the application catches it around that call).
        raise RuntimeError("raised by the application's signal handler")
    for name, call in (
        ("reserve", lambda: __import__("pyamplicol").reserve_symbols()),
        ("load", lambda: reservation.load_expression(c53)),
    ):
        try:
            call()
            seen[name] = "served"
        except SymbolTableError as error:
            seen[name] = type(error).__name__


def act(what):
    # Once, at the hook, for the loop canonical block's claim.
    relevant = what == claim_what or what.startswith(block_first + " ")
    if fired or not relevant:
        return
    fired.append(what)
    seen["held"] = reservation._STATE.get("claim") is not None
    if actor in ("handler", "escape"):
        os.kill(os.getpid(), signal.SIGUSR1)
    elif actor == "sigint":
        os.kill(os.getpid(), signal.SIGINT)  # a real Ctrl-C
    else:
        try:
            S(target, is_real=True)  # another thread's symbol, a wrong attribute
            seen["foreign"] = "registered"
        except Exception as error:
            seen["foreign"] = type(error).__name__


signal.signal(signal.SIGUSR1, handler)
reservation._HOOKS[hook] = act
try:
    run()
    seen["outcome"] = "published"
except SymbolTableError as error:
    seen["outcome"] = f"refused: {error}"
except (KeyboardInterrupt, RuntimeError) as error:
    seen["outcome"] = f"interrupted: {type(error).__name__}"
reservation._HOOKS.clear()
seen["claim_left"] = "claim" in reservation._STATE
seen["failed_after"] = reservation._STATE["failed"] is not None
seen["published_after"] = reservation.published()
if seen["outcome"].startswith("interrupted"):
    # Both retries: a fresh call on this thread, then one from a second
    # thread (bounded: waiting for ever fails the test).
    import threading

    try:
        run()
        seen["retry_same"] = "served"
    except Exception as error:
        seen["retry_same"] = f"{type(error).__name__}: {error}"
    other = {}

    def second():
        try:
            run()
            other["outcome"] = "served"
        except Exception as error:
            other["outcome"] = f"{type(error).__name__}: {error}"

    thread = threading.Thread(target=second, daemon=True)
    thread.start()
    thread.join(120)
    seen["retry_thread"] = other.get("outcome", "hung")
seen["published"] = reservation.published()
seen["failed"] = reservation._STATE["failed"] is not None
seen["capped"] = sorted(reservation._STATE["capped"])
seen["pool"] = len(assemble._CANONICAL_SYMBOLS)
try:
    pool = assemble._CANONICAL_SYMBOLS
    for block in (pool[s : s + (1 << 16)] for s in range(0, len(pool), 1 << 16)):
        reservation.check_aligned_ids(block)
    seen["aligned"] = True
except SymbolTableError:
    seen["aligned"] = False
if seen["pool"] > int(target.rsplit("c", 1)[1]):
    seen["target_attributes"] = [str(a) for a in S(target).get_attributes()]
print(json.dumps(seen))
"""

_HOOK_POINTS = (
    "enter",
    "claimed",
    "precheck",
    "padding",
    "registered",
    "verified",
    "published",
    "released",
)


@pytest.mark.parametrize("actor", ["handler", "mismatch", "sigint", "escape"])
@pytest.mark.parametrize("hook", _HOOK_POINTS)
@pytest.mark.parametrize("phase", ["reserve", "growth"])
def test_every_step_of_a_claim_against_reentry_and_a_foreign_symbol(
    tmp_path, phase, hook, actor
):
    """At every step of a claim (block 0 at the reservation, block 1 at a
    growth), on the claiming thread: a real SIGUSR1 whose handler calls
    ``reserve_symbols`` and loads a stored expression; a symbol of other code
    registered under the claim's next name with a wrong attribute
    (``is_real``); a real SIGINT (``KeyboardInterrupt``); or a SIGUSR1 whose
    handler raises, the exception leaving the call and the application
    catching it. With the handler or the foreign symbol the outcome is one
    of exactly two: the block published, owned, aligned and carrying its own
    attributes, or a typed refusal with nothing of the block published (a
    growth's pool capped, never block 0 lost); the handler's calls are
    refused, typed, exactly while its thread holds the claim. After an
    exception that left the call, no claim is left without its call, nothing
    is failed or capped, and both a fresh call on the same thread and a call
    from a second thread are served (the interrupted claim resumes).
    ``published`` and ``failed`` are never both set."""

    seen = _probe(_HOOKS_X_ACTORS, phase, hook, actor, tmp_path, timeout=600)
    assert not (seen["published"] and seen["failed"]), seen
    published_size = 1 << 17 if phase == "growth" else 1 << 16
    if actor in ("sigint", "escape"):
        # An exception left the call at this hook: no claim is left, nothing
        # is marked failed or capped, the state is unpublished or published
        # (block 0 stays published at a growth), and both retries are served
        # and leave the block published, owned and aligned.
        assert seen["outcome"].startswith("interrupted: "), seen
        assert seen["claim_left"] is False, seen
        assert seen["failed_after"] is False, seen
        if phase == "growth":
            assert seen["published_after"] is True, seen
        assert seen["retry_same"] == "served", seen
        assert seen["retry_thread"] == "served", seen
        assert seen["published"] is True and seen["failed"] is False, seen
        assert seen["pool"] == published_size, seen
        assert seen["aligned"] is True and seen["capped"] == [], seen
        return
    if seen["outcome"] == "published":
        assert seen["pool"] == published_size, seen
        assert seen["aligned"] is True, seen
        assert seen["capped"] == [], seen
        assert seen.get("target_attributes", []) == [], seen
    else:
        assert seen["outcome"].startswith("refused: "), seen
        assert actor == "mismatch", seen
        assert seen["pool"] == published_size - (1 << 16), seen
        if phase == "growth":
            assert seen["capped"] == ["pyamplicol_v2_canonical"], seen
            assert seen["published"] is True, seen
        else:
            assert seen["published"] is False and seen["failed"] is True, seen
    if actor == "handler":
        assert seen["outcome"] == "published", seen
        expected = "SymbolTableReentry" if seen["held"] else "served"
        assert seen["load"] == expected, seen
        assert seen["reserve"] == expected, seen
    else:
        before_registration = hook in ("enter", "claimed", "precheck", "padding")
        if before_registration:
            assert seen["outcome"].startswith("refused: "), seen
            assert "pyamplicol_v2_canonical::c" in seen["outcome"], seen
        else:
            assert seen["outcome"] == "published", seen
            assert seen["foreign"] == "TypeError", seen


# ---------------------------------------------------------------------------
# Small follow-ups (r6 review).

_FAILURE_COPIES = """
import json, traceback

from symbolica import S

S("pyamplicol_v2_canonical::c53")
import pyamplicol
from pyamplicol.api.errors import SymbolTableError

errors = []
for _ in range(3):
    try:
        pyamplicol.reserve_symbols()
    except SymbolTableError as error:
        errors.append(error)
print(json.dumps({
    "count": len(errors),
    "distinct": len({id(error) for error in errors}),
    "messages": len({str(error) for error in errors}),
    "frames": [len(traceback.extract_tb(e.__traceback__)) for e in errors],
}))
"""


def test_a_failed_reservation_raises_fresh_errors_without_growing_tracebacks():
    """A failed reservation is raised again on every later call as a fresh
    error with the same message: no stored exception accumulates the
    tracebacks (and their frames' buffers) of every later caller."""

    result = _probe(_FAILURE_COPIES, timeout=600)
    assert result["count"] == 3 and result["distinct"] == 3, result
    assert result["messages"] == 1, result
    assert result["frames"][2] <= result["frames"][1] + 1, result


_PROGRESS_END = """
import json

from symbolica import S

S("pyamplicol_v2_canonical::c53")
from pyamplicol import Generator, ModelSource
from pyamplicol.reporting import CallbackProgressSink, ProgressEnd, ProgressStart

events = []


def record(event):
    if isinstance(event, (ProgressStart, ProgressEnd)):
        success = getattr(event, "success", None)
        events.append([type(event).__name__, event.task_id, success])


try:
    sink = CallbackProgressSink(record)
    Generator(progress=sink).plan("g g > H g g", model=ModelSource.built_in_sm_heft())
    outcome = "served"
except Exception as error:
    outcome = type(error).__name__
print(json.dumps({"outcome": outcome, "events": events}))
"""


def test_the_typed_heft_plan_error_ends_its_progress_task():
    """A HEFT plan refused with ``SymbolTableError`` (``c53`` created first)
    still ends the progress task it started, unsuccessfully."""

    result = _probe(_PROGRESS_END, timeout=600)
    assert result["outcome"] == "SymbolTableError", result
    starts = [task for kind, task, _ in result["events"] if kind == "ProgressStart"]
    ends = {task: ok for kind, task, ok in result["events"] if kind == "ProgressEnd"}
    assert starts and all(task in ends for task in starts), result
    assert ends[starts[0]] is False, result


_ZEROS = """
import json, subprocess, sys
from pathlib import Path

from pyamplicol._internal.physics import reservation

path = Path(sys.argv[1]) / "zeros.dat"
name = "pyamplicol_v2_canonical::c" + "0" * 5000 + "7"
subprocess.run(
    [sys.executable, "-c",
     "import sys; from symbolica import S; (S(sys.argv[2]) + 1).save(sys.argv[1])",
     str(path), name],
    check=True,
)
outcomes = []
for _ in range(2):
    try:
        reservation.load_expression(path)
        outcomes.append("served")
    except Exception as error:
        outcomes.append(f"{type(error).__name__}: {error}")
print(json.dumps({"outcomes": outcomes, "capped": dict(reservation._STATE["capped"])}))
"""


def test_a_name_with_thousands_of_leading_zeros_is_ordinary_on_every_load(
    tmp_path,
):
    """A stored name ``c`` followed by 5,000 zeros and a digit (on r6 its
    first load raised an untyped error converting the index, and a retry
    loaded): not a name the allocator writes, so it is ordinary; both loads
    are served and nothing is capped."""

    result = _probe(_ZEROS, tmp_path, timeout=600)
    assert result == {"outcomes": ["served", "served"], "capped": {}}, result


# ---------------------------------------------------------------------------
# The review's interruption (r7): an exception leaves the claiming call.

_INTERRUPTED_PLAN = """
import json, os, signal, sys, threading

from pyamplicol import Generator, ModelSource
from pyamplicol._internal.physics import reservation

mode = sys.argv[1]


def plan():
    return Generator().plan("g g > H g g", model=ModelSource.built_in_sm_heft())


if mode == "usr1":
    def handler(signum, frame):
        plan()  # the same plan; its exception leaves the interrupted call

    signal.signal(signal.SIGUSR1, handler)
fired = []


def schedule(frame, event, argument):
    # The instant the claim's test-and-set returns (the review's schedule).
    if (
        not fired
        and frame.f_code.co_name == "_claimed"
        and event == "c_return"
        and getattr(argument, "__name__", "") == "setdefault"
        and getattr(argument, "__self__", None) is reservation._STATE
    ):
        fired.append(frame.f_lineno)
        sys.setprofile(None)
        os.kill(os.getpid(), signal.SIGINT if mode == "int" else signal.SIGUSR1)


def try_plan():
    try:
        plan()
    except BaseException as error:
        return type(error).__name__
    return "served"


sys.setprofile(schedule)
seen = {"first": try_plan()}
sys.setprofile(None)
seen["fired"] = bool(fired)
seen["claim_left"] = "claim" in reservation._STATE
seen["published"] = reservation.published()
seen["failed"] = reservation._STATE["failed"] is not None
seen["retry"] = try_plan()
other = {}
worker = threading.Thread(target=lambda: other.update(outcome=try_plan()), daemon=True)
worker.start()
worker.join(120)
seen["worker"] = other.get("outcome", "hung")
print(json.dumps(seen))
"""


@pytest.mark.parametrize(
    ("mode", "first"), [("int", "KeyboardInterrupt"), ("usr1", "SymbolTableReentry")]
)
def test_an_interrupted_heft_plan_leaves_no_claim_and_both_retries_are_served(
    mode, first
):
    """The review's reproducer through the public API: a HEFT plan is
    interrupted exactly when the reservation's test-and-set returns, by a
    real SIGINT, or by a SIGUSR1 whose handler runs the same plan and whose
    exception leaves the interrupted call (on r7 the claim then stayed
    without its call: a retry on the same thread was refused and a second
    thread waited for ever; ``main`` served both). No claim is left, nothing
    is failed, and both a retry on the same thread and one from a second
    thread are served (bounded wait)."""

    seen = _probe(_INTERRUPTED_PLAN, mode, timeout=600)
    assert seen == {
        "first": first,
        "fired": True,
        "claim_left": False,
        "published": False,
        "failed": False,
        "retry": "served",
        "worker": "served",
    }, seen

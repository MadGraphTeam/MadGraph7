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

# Imported before the timer: on a loaded machine the import of the public
# services alone can take longer than the timer, and the alarm must fire in
# the reservation.
reserve_symbols = pyamplicol.reserve_symbols


def handler(signum, frame):
    # A user's handler, run on the main thread while it waits for the
    # reservation (which runs on the helper thread).
    seen["busy"] = reservation._STATE["owner"] is not None
    for name, call in (
        ("reserve_symbols", reserve_symbols),
        ("load", lambda: reservation.load_expression(c53)),
    ):
        try:
            call()
            seen[name] = "served"
        except SymbolTableError as error:
            seen[name] = f"{type(error).__name__}: {error}"
    seen["published_in_handler"] = reservation.published()


signal.signal(signal.SIGALRM, handler)
signal.setitimer(signal.ITIMER_REAL, 0.3)
reserve_symbols()
signal.setitimer(signal.ITIMER_REAL, 0)
seen["published"] = reservation.published()
seen["after"] = reservation.load_expression(c53).to_canonical_string()
print(json.dumps(seen))
"""


def test_a_signal_during_the_reservation_runs_at_once_and_its_calls_are_served(
    tmp_path,
):
    """A real SIGALRM fires 0.3 s into the reservation; its handler calls
    ``reserve_symbols`` and loads a saved ``c53`` (on r5 the first reported
    success before publication and the outer reservation then failed for
    good). The handler runs at once, on the main thread, while the helper
    thread holds the claim; its two calls wait for the claim and are served,
    with the blocks published; the outer reservation is served and the same
    load is served again afterwards."""

    seen = _probe(_ALARM, tmp_path, timeout=600)
    assert seen["busy"] is True, seen
    assert seen["reserve_symbols"] == "served", seen
    assert seen["load"] == "served", seen
    assert seen["published_in_handler"] is True, seen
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
    "when", ["enter", "claimed", "published", "releasing", "released", "returned"]
)
def test_a_signal_handler_running_the_same_heft_plan_never_breaks_the_outer(
    tmp_path, when
):
    """The review's case: a public HEFT plan is interrupted by a real SIGUSR1
    whose handler runs the same plan (on r6 the handler was served and the
    outer plan refused its own ``truth`` predicate, leaving the process both
    published and failed; ``main`` served both). The signal arrives just
    before the plan hands the reservation over, when the helper has taken
    the claim, at its publication, during its release, after it, or when the
    outer call has its result. The handler runs at once on the planning
    thread; its plan waits for the claim and is served, the outer plan is
    served, the process is published and never failed, and a later plan is
    served."""

    seen = _probe(_HEFT_SIGNAL, when, timeout=600)
    assert seen == {
        "handler": "served",
        "outer": "served",
        "published": True,
        "failed": False,
        "again": "served",
    }, seen


_HOOKS_X_ACTORS = """
import json, os, signal, subprocess, sys, threading, time
from pathlib import Path

from symbolica import Expression, S

from pyamplicol._internal.physics import reservation
from pyamplicol.api.errors import SymbolTableError
from pyamplicol.loops.v2 import assemble

phase, hook, actor, folder = sys.argv[1], sys.argv[2], sys.argv[3], Path(sys.argv[4])
# Ctrl-C raises KeyboardInterrupt (also when the test runner ignores SIGINT).
signal.signal(signal.SIGINT, signal.default_int_handler)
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
seen = {"handler_threads": []}
fired = []


def owner_is_here():
    owner = reservation._STATE["owner"]
    return owner is not None and owner[1] == threading.get_ident()


def handler(signum, frame):
    # The application's handler: on the main thread, never the claim's
    # owner; then its work.
    seen["handler_threads"].append(threading.current_thread().name)
    seen["owner_in_handler"] = owner_is_here()
    if actor == "plan":
        try:
            from pyamplicol import Generator, ModelSource

            Generator().plan("g g > H g g", model=ModelSource.built_in_sm_heft())
            seen["handler"] = "served"
        except Exception as error:
            seen["handler"] = f"{type(error).__name__}: {error}"
        return
    for name, call in (
        ("reserve", lambda: __import__("pyamplicol").reserve_symbols()),
        ("load", lambda: reservation.load_expression(c53)),
    ):
        try:
            call()
            seen[name] = "served"
        except SymbolTableError as error:
            seen[name] = type(error).__name__


def stop(signum, frame):
    seen["handler_threads"].append(threading.current_thread().name)
    seen["owner_in_handler"] = owner_is_here()
    raise RuntimeError("raised by the application's signal handler")


def act(what):
    # Once, at the hook, for the loop canonical block's claim.
    relevant = what == claim_what or what.startswith(block_first + " ")
    if fired or not relevant:
        return
    fired.append(time.monotonic())
    seen["hook_thread"] = threading.current_thread().name
    if actor in ("handler", "plan", "partial"):
        os.kill(os.getpid(), signal.SIGUSR1)
    elif actor == "sigint":
        os.kill(os.getpid(), signal.SIGINT)  # a real Ctrl-C
    else:
        try:
            S(target, is_real=True)  # other code's symbol, a wrong attribute
            seen["foreign"] = "registered"
        except Exception as error:
            seen["foreign"] = type(error).__name__


import functools

signal.signal(
    signal.SIGUSR1, functools.partial(stop) if actor == "partial" else handler
)
reservation._HOOKS[hook] = act
try:
    run()
    seen["outcome"] = "published"
except SymbolTableError as error:
    seen["outcome"] = f"refused: {error}"
except (KeyboardInterrupt, RuntimeError) as error:
    seen["outcome"] = f"interrupted: {type(error).__name__}"
if fired:
    # From the signal's sending to the interrupted call's end.
    seen["latency"] = time.monotonic() - fired[0]
if actor != "mismatch":
    # Both retries: a fresh call on this thread, then one from a second
    # thread (bounded: waiting for ever fails the test).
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
reservation._HOOKS.clear()
seen["owner_left"] = reservation._STATE["owner"] is not None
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
    "releasing",
    "released",
    "returned",
)
# Hooks on the calling thread (before the claim is handed over, after its
# result came back); every other one runs on the helper thread.
_CALLER = ("enter", "returned")


@pytest.mark.parametrize("actor", ["handler", "plan", "partial", "sigint", "mismatch"])
@pytest.mark.parametrize("hook", _HOOK_POINTS)
@pytest.mark.parametrize("phase", ["reserve", "growth"])
def test_every_step_of_a_claim_against_signals_and_a_foreign_symbol(
    tmp_path, phase, hook, actor
):
    """At every step of a claim (block 0 at the reservation, block 1 at a
    growth), from before it is handed over to after its result came back: a
    real SIGUSR1 whose handler calls ``reserve_symbols`` and loads a stored
    expression, or runs a public HEFT plan; a real SIGUSR1 handled by a
    ``functools.partial`` that raises; a real SIGINT; or a symbol of other
    code registered under the claim's next name with a wrong attribute
    (``is_real``).

    With a signal, the handler runs on the main thread, which never owns the
    claim (the claim runs on the helper); its calls wait for the claim and
    are served, and the interrupted call returns normally or raises what the
    handler raised, at once (within 0.5 s of the signal, while a raised
    claim completes on the helper). Both a retry on the same thread and one
    from a second thread (bounded) are then served; no owner is left,
    nothing is failed or capped, and the blocks are published, owned and
    aligned. With the foreign symbol the outcome is one of exactly two: the
    block published, owned, aligned and carrying its own attributes, or a
    typed refusal with nothing of the block published (a growth's pool
    capped, never block 0 lost). ``published`` and ``failed`` are never both
    set."""

    seen = _probe(_HOOKS_X_ACTORS, phase, hook, actor, tmp_path, timeout=900)
    assert not (seen["published"] and seen["failed"]), seen
    assert seen["owner_left"] is False, seen
    published_size = 1 << 17 if phase == "growth" else 1 << 16
    expected_thread = "MainThread" if hook in _CALLER else "pyamplicol-symbol-claims"
    assert seen["hook_thread"] == expected_thread, seen
    if actor != "mismatch":
        assert seen["handler_threads"] in ([], ["MainThread"]), seen
        if actor != "sigint":
            assert seen["handler_threads"] == ["MainThread"], seen
            assert seen["owner_in_handler"] is False, seen
        expected = {
            "handler": "published",
            "plan": "published",
            "partial": "interrupted: RuntimeError",
            "sigint": "interrupted: KeyboardInterrupt",
        }[actor]
        assert seen["outcome"] == expected, seen
        if actor in ("partial", "sigint"):
            assert seen["latency"] < 0.5, seen
        if actor == "handler":
            assert seen["reserve"] == "served" and seen["load"] == "served", seen
        if actor == "plan":
            assert seen["handler"] == "served", seen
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
        assert seen["pool"] == published_size - (1 << 16), seen
        if phase == "growth":
            assert seen["capped"] == ["pyamplicol_v2_canonical"], seen
            assert seen["published"] is True, seen
        else:
            assert seen["published"] is False and seen["failed"] is True, seen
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
signal.signal(signal.SIGINT, signal.default_int_handler)


def plan():
    return Generator().plan("g g > H g g", model=ModelSource.built_in_sm_heft())


if mode == "usr1":
    def handler(signum, frame):
        plan()  # the same plan; its exception leaves the interrupted call

    signal.signal(signal.SIGUSR1, handler)
fired = []


def schedule(frame, event, argument):
    # The instant the claim has been handed to the helper (the review's
    # schedule, moved to where the calling thread now gives the claim away).
    if (
        not fired
        and frame.f_code is reservation._Helper.run.__code__
        and event == "c_return"
        and getattr(argument, "__name__", "") == "put"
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
seen["retry"] = try_plan()
other = {}
worker = threading.Thread(target=lambda: other.update(outcome=try_plan()), daemon=True)
worker.start()
worker.join(120)
seen["worker"] = other.get("outcome", "hung")
seen["owner_left"] = reservation._STATE["owner"] is not None
seen["published"] = reservation.published()
seen["failed"] = reservation._STATE["failed"] is not None
print(json.dumps(seen))
"""


@pytest.mark.parametrize(
    ("mode", "first"), [("int", "KeyboardInterrupt"), ("usr1", "served")]
)
def test_an_interrupted_heft_plan_leaves_no_claim_and_both_retries_are_served(
    mode, first
):
    """The r7 review's reproducer through the public API: a real SIGINT, or a
    SIGUSR1 whose handler runs the same plan, arrives exactly when the
    calling thread has handed the reservation to the helper (on r7, at the
    instant its claim was taken, the claim then stayed without its call: a
    retry on the same thread was refused and a second thread waited for
    ever; ``main`` served both). The plan raises ``KeyboardInterrupt`` at
    once while the reservation completes on the helper, or is served after
    the handler's own plan. Both a retry on the same thread and one from a
    second thread are served (bounded wait); no owner is left, the blocks
    are published and nothing is failed."""

    seen = _probe(_INTERRUPTED_PLAN, mode, timeout=600)
    assert seen == {
        "first": first,
        "fired": True,
        "retry": "served",
        "worker": "served",
        "owner_left": False,
        "published": True,
        "failed": False,
    }, seen


# ---------------------------------------------------------------------------
# An interruption ends the caller's wait, never the claim (r8 review).

_R8_REVIEW = """
import functools, json, os, signal, sys, threading, time

from symbolica import Expression, S

from pyamplicol import Generator, ModelSource, reserve_symbols
from pyamplicol._internal.physics import reservation as r
from pyamplicol.loops.scalar_frontend import scalar_predicates
from pyamplicol.loops.v2 import assemble

case = sys.argv[1]
signal.signal(signal.SIGINT, signal.default_int_handler)
seen = {}


def plan():
    return Generator().plan("g g > H g g", model=ModelSource.built_in_sm_heft())


def attempt(function):
    try:
        function()
    except BaseException as error:
        return type(error).__name__
    return "served"


def in_thread(function):
    outcome = {}
    thread = threading.Thread(
        target=lambda: outcome.update(value=attempt(function)), daemon=True
    )
    thread.start()
    thread.join(120)
    return outcome.get("value", "hung")


def truth_at_zero():
    x = S("review_case::x")
    evaluator = Expression.evaluator_multiple(
        [scalar_predicates()["truth"](x)], [x], jit_compile=False
    )
    value = evaluator.evaluate_complex([[0j]])[0][0]
    return [value.real, value.imag]


def claim_ended():
    # Waits without calling pyAmpliCol (bounded).
    deadline = time.monotonic() + 120
    while (r._STATE["owner"] is not None or not (
        r._STATE["published"] or r._STATE["failed"]
    )) and time.monotonic() < deadline:
        time.sleep(0.01)


if case == "release":
    # 1: a real SIGINT while the claim of a successful public HEFT plan is
    # being released (on the helper).
    def fire(what):
        r._HOOKS.pop("releasing")
        seen["fired"] = True
        os.kill(os.getpid(), signal.SIGINT)

    r._HOOKS["releasing"] = fire
    seen["outer"] = attempt(plan)
    seen["retry"] = attempt(plan)
    seen["other_thread"] = in_thread(lambda: assemble._canonical_symbols(r.BLOCK + 1))
    seen["owner_left"] = r._STATE["owner"] is not None
    seen["published"] = r.published()
elif case == "partial" or case.startswith(("between", "during")):
    # 3: a SIGUSR1 handled by a functools.partial that raises; 2: a real
    # SIGINT just after the predicates' padding, then a name registered by
    # other code, directly with Symbolica: after the claim ended
    # ("between"), or while it still runs on the helper ("during", the
    # helper held at the padding until the other code ran).
    number = signal.SIGUSR1 if case == "partial" else signal.SIGINT
    if case == "partial":
        def boom(*_):
            raise RuntimeError("stop from the application")

        signal.signal(number, functools.partial(boom))
    other_ran = threading.Event()

    def fire(what):
        r._HOOKS.pop("padding")
        os.kill(os.getpid(), number)
        if case.startswith("during"):
            other_ran.wait(60)

    r._HOOKS["padding"] = fire
    seen["first"] = attempt(reserve_symbols)
    kind = case.partition("-")[2]
    other = {
        "": lambda: S(
            "pyamplicol_scalar_v1::truth", eval={"complex": lambda a: complex(17)}
        ),
        "real": lambda: S("pyamplicol_scalar_v1::truth", is_real=True),
        "ordinary": lambda: S("review_case::ordinary"),
    }[kind]
    if case.startswith("between"):
        claim_ended()
    if case != "partial":
        seen["other_code"] = attempt(other)
    other_ran.set()
    seen["retry"] = attempt(reserve_symbols)
    seen["other_thread"] = in_thread(reserve_symbols)
    seen["owner_left"] = r._STATE["owner"] is not None
    seen["failed"] = r._STATE["failed"] is not None
    seen["published"] = r.published()
    try:
        seen["truth(0)"] = truth_at_zero()
    except Exception as error:
        seen["truth(0)"] = type(error).__name__
elif case == "unwind":
    # A growth interrupted by a real SIGINT while a second thread waits for it.
    reserve_symbols()
    grow = lambda: assemble._canonical_symbols(r.BLOCK + 1)  # noqa: E731
    waiter = {}

    def fire(what):
        r._HOOKS.pop("registered")
        started = threading.Event()

        def wait_for_it():
            started.set()
            waiter["value"] = attempt(grow)

        waiter["thread"] = threading.Thread(target=wait_for_it, daemon=True)
        waiter["thread"].start()
        started.wait()
        os.kill(os.getpid(), signal.SIGINT)

    r._HOOKS["registered"] = fire
    seen["first"] = attempt(grow)
    waiter["thread"].join(120)
    seen["waiter"] = waiter.get("value", "hung")
    seen["retry"] = attempt(grow)
    seen["capped"] = dict(r._STATE["capped"])
    seen["pool"] = len(assemble._CANONICAL_SYMBOLS)
print(json.dumps(seen))
"""


def test_a_sigint_during_the_release_of_a_served_plan_leaves_nothing_behind():
    """The r8 review's case 1: a real SIGINT while the claim of an otherwise
    served public HEFT plan is being released (on r8 the finished call's
    token stayed: the next plan raised ``SymbolTableReentry`` and a growth on
    another thread waited). The plan raises ``KeyboardInterrupt``; the next
    plan and a growth on another thread are served, no owner is left and
    the blocks are published."""

    seen = _probe(_R8_REVIEW, "release", timeout=600)
    assert seen == {
        "fired": True,
        "outer": "KeyboardInterrupt",
        "retry": "served",
        "other_thread": "served",
        "owner_left": False,
        "published": True,
    }, seen


@pytest.mark.parametrize(
    ("case", "other_code"),
    [
        ("between", "TypeError"),
        ("between-real", "TypeError"),
        ("between-ordinary", "served"),
    ],
)
def test_a_name_registered_after_an_interrupted_call_never_becomes_ours(
    case, other_code
):
    """The r8 review's case 2: a real SIGINT just after the predicates'
    padding; once the reservation, which continues on the helper, has ended,
    other code registers ``pyamplicol_scalar_v1::truth`` with another
    evaluator (on r8 the retry published it and the producer evaluated
    truth(0) as 17), with ``is_real``, or an unrelated name. The reservation
    published its own predicates, so the other code's ``truth`` is refused by
    Symbolica (another evaluator or attribute than pyAmpliCol's), the
    retries are served, and truth(0) is 0."""

    seen = _probe(_R8_REVIEW, case, timeout=600)
    assert seen == {
        "first": "KeyboardInterrupt",
        "other_code": other_code,
        "retry": "served",
        "other_thread": "served",
        "owner_left": False,
        "failed": False,
        "published": True,
        "truth(0)": [0.0, 0.0],
    }, seen


@pytest.mark.parametrize("case", ["during", "during-real", "during-ordinary"])
def test_a_name_registered_while_the_claim_continues_is_refused_typed(case):
    """The same, but the other code registers its name directly with
    Symbolica while the interrupted reservation still runs on the helper
    (held at the padding until it has): that is another thread's symbol
    during the claim (the module's documented limit). The reservation is
    refused, typed, the retries raise ``SymbolTableError``, nothing is
    published and the other code's ``truth`` is never pyAmpliCol's."""

    seen = _probe(_R8_REVIEW, case, timeout=600)
    assert seen == {
        "first": "KeyboardInterrupt",
        "other_code": "served",
        "retry": "SymbolTableError",
        "other_thread": "SymbolTableError",
        "owner_left": False,
        "failed": True,
        "published": False,
        "truth(0)": "SymbolTableError",
    }, seen


def test_a_partial_signal_handler_that_raises_never_poisons_the_reservation():
    """The r8 review's case 3: a real SIGUSR1 handled by a
    ``functools.partial`` whose function raises (on r8 the error was taken
    for the reservation's own and every retry raised the cached
    ``SymbolTableError``). The call raises the application's
    ``RuntimeError`` at once, the reservation completes on the helper,
    nothing is failed, and the retries are served."""

    seen = _probe(_R8_REVIEW, "partial", timeout=600)
    assert seen == {
        "first": "RuntimeError",
        "retry": "served",
        "other_thread": "served",
        "owner_left": False,
        "failed": False,
        "published": True,
        "truth(0)": [0.0, 0.0],
    }, seen


def test_a_growth_interrupted_while_another_thread_waits_completes_for_both():
    """A growth interrupted by a real SIGINT while a second thread waits for
    its claim (the r8 review's control): the growth completes on the helper,
    the waiting thread is served, the retry is served and no pool is
    capped."""

    seen = _probe(_R8_REVIEW, "unwind", timeout=600)
    assert seen == {
        "first": "KeyboardInterrupt",
        "waiter": "served",
        "retry": "served",
        "capped": {},
        "pool": 1 << 17,
    }, seen


_OWN_FAILURE = """
import json

from symbolica import S

from pyamplicol import reserve_symbols
from pyamplicol._internal.physics import reservation as r
from pyamplicol.api.errors import SymbolTableError

seen = {}
if __import__("sys").argv[1] == "failed-claim":
    # The claim itself fails after the predicates' padding (its own error,
    # at a point the code chose); the predicates' first name is then
    # registered by other code.
    def fail(what):
        r._HOOKS.pop("padding")
        raise SymbolTableError("the claim's own failure")

    r._HOOKS["padding"] = fail
    try:
        reserve_symbols()
    except SymbolTableError as error:
        seen["first"] = str(error)
    S("pyamplicol_scalar_v1::truth", eval={"complex": lambda a: complex(17)})
else:
    # Registered by other code before any reservation.
    S("pyamplicol_scalar_v1::truth", eval={"complex": lambda a: complex(17)})
try:
    reserve_symbols()
    seen["retry"] = "served"
except SymbolTableError as error:
    seen["retry"] = str(error)
seen["published"] = r.published()
print(json.dumps(seen))
"""


@pytest.mark.parametrize("case", ["failed-claim", "fresh"])
def test_a_predicate_registered_by_other_code_is_never_published(case):
    """Without any resume record, a reserved name registered by other code
    is never taken: after a claim that failed (its own error) the failure is
    raised again, typed; in a fresh process the name is refused as having
    existed before the claim, typed. Nothing is published."""

    seen = _probe(_OWN_FAILURE, case, timeout=600)
    assert seen["published"] is False, seen
    if case == "failed-claim":
        assert seen["first"] == "the claim's own failure", seen
        assert seen["retry"] == "the claim's own failure", seen
    else:
        assert "pyamplicol_scalar_v1::truth existed" in seen["retry"], seen


# ---------------------------------------------------------------------------
# The process's signal handling is never touched (r9 review).

_R9_REVIEW = """
import ctypes, functools, json, os, signal, sys, threading, time

from pyamplicol import Generator, ModelSource, reserve_symbols
from pyamplicol._internal.physics import reservation as r
from pyamplicol.api.errors import SymbolTableError, SymbolTableForkError
from pyamplicol.loops.v2 import assemble

case = sys.argv[1]
parent = os.getpid()
seen = {}
libc = ctypes.CDLL(None, use_errno=True)


class Action(ctypes.Structure):
    # glibc's struct sigaction on Linux.
    _fields_ = [
        ("handler", ctypes.c_void_p),
        ("mask", ctypes.c_ulong * 16),
        ("flags", ctypes.c_int),
        ("restorer", ctypes.c_void_p),
    ]


def table():
    # Every signal's Python handler (the object itself) and its kernel
    # disposition (handler address and flags: SA_RESTART among them).
    out = {}
    for number in signal.valid_signals():
        try:
            handler = signal.getsignal(number)
        except (OSError, ValueError):
            continue
        action = Action()
        if libc.sigaction(int(number), None, ctypes.byref(action)) != 0:
            continue
        out[int(number)] = (handler, action.handler, action.flags)
    return out


def same(before, after):
    return sorted(before) == sorted(after) and all(
        after[n][0] is before[n][0] and after[n][1:] == before[n][1:] for n in before
    )


def plan():
    return Generator().plan("g g > H g g", model=ModelSource.built_in_sm_heft())


def attempt(function):
    try:
        function()
    except BaseException as error:
        return type(error).__name__
    return "served"


if case == "dispositions":
    def application(*_):
        pass

    signal.signal(signal.SIGUSR1, functools.partial(application))
    signal.signal(signal.SIGUSR2, application)
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.siginterrupt(signal.SIGUSR1, False)  # SA_RESTART set
    before = table()
    seen["restart_set"] = bool(before[signal.SIGUSR1][2] & 0x10000000)
    during = {}

    def look(point, what):
        during.setdefault(point, same(before, table()))

    for point in ("claimed", "registered", "releasing"):
        r._HOOKS[point] = functools.partial(look, point)
    r.reserve()  # succeeds
    r._HOOKS.clear()
    seen["during"] = during
    seen["after_success"] = same(before, table())

    def raises():
        raise RuntimeError("raised inside a claim")

    seen["raised"] = attempt(lambda: r._claim("a test claim", raises))
    seen["after_raise"] = same(before, table())
    r._STATE["capped"]["pyamplicol_v2_canonical"] = "capped by the test"
    seen["refused"] = attempt(lambda: assemble._canonical_symbols((1 << 16) + 1))
    seen["after_refusal"] = same(before, table())
elif case == "two":
    # Two signals sent during one claim, each to a Python handler: each
    # handled once, in order; the first raises.
    order = []

    def first(number, frame):
        order.append(int(number))
        raise RuntimeError("the application's handler raised")

    def second(number, frame):
        order.append(int(number))

    signal.signal(signal.SIGUSR1, first)
    signal.signal(signal.SIGUSR2, second)

    def send(what):
        r._HOOKS.clear()
        os.kill(os.getpid(), signal.SIGUSR1)
        os.kill(os.getpid(), signal.SIGUSR2)

    r._HOOKS["registered"] = send
    seen["first"] = attempt(reserve_symbols)
    deadline = time.monotonic() + 5
    while len(order) < 2 and time.monotonic() < deadline:
        time.sleep(0.01)
    seen["order"] = order
    seen["retry"] = attempt(reserve_symbols)
    seen["published"] = r.published()
elif case == "asyncio":
    import asyncio

    async def go():
        loop = asyncio.get_running_loop()
        callbacks = []
        loop.add_signal_handler(signal.SIGUSR1, lambda: callbacks.append("usr1"))
        sent = []

        def send(what):
            if len(sent) < 2:
                sent.append(what)
                os.kill(os.getpid(), signal.SIGUSR1)
                time.sleep(0.2)  # two separate deliveries

        r._HOOKS["claimed"] = send
        reserve_symbols()  # its claim: one signal
        assemble._canonical_symbols((1 << 16) + 1)  # a growth: the second
        r._HOOKS.clear()
        await asyncio.sleep(0.3)
        loop.remove_signal_handler(signal.SIGUSR1)
        return {"sent": len(sent), "callbacks": callbacks}

    seen.update(asyncio.run(go()))
elif case in ("fork-worker", "fork-handler"):
    # A child forked while the helper holds the reservation's claim: from
    # another thread, or from a signal handler on the waiting main thread.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    children = []

    def child_checks():
        code = 0
        if signal.getsignal(signal.SIGINT) is signal.default_int_handler:
            code += 1
        try:
            signal.raise_signal(signal.SIGINT)
        except KeyboardInterrupt:
            code += 2
        try:
            reserve_symbols()
        except SymbolTableForkError:
            code += 4
        return code

    def fork():
        pid = os.fork()
        if pid == 0:
            os._exit(child_checks())
        children.append(pid)

    if case == "fork-worker":
        r._HOOKS["registered"] = lambda what: (
            r._HOOKS.clear(), threading.Thread(target=fork).start()
        )
    else:
        def handler(number, frame):
            pid = os.fork()
            if pid == 0:
                return  # the child returns into the main thread's wait
            children.append(pid)

        signal.signal(signal.SIGUSR1, handler)
        r._HOOKS["registered"] = lambda what: (
            r._HOOKS.clear(), os.kill(os.getpid(), signal.SIGUSR1)
        )
    try:
        reserve_symbols()
        outcome = "served"
    except BaseException as error:
        outcome = type(error).__name__
    if os.getpid() != parent:
        # The child forked by the handler: its wait for the parent's claim.
        os._exit(8 if outcome == "SymbolTableForkError" else 9)
    seen["parent"] = outcome
    deadline = time.monotonic() + 60
    while not children and time.monotonic() < deadline:
        time.sleep(0.01)
    statuses = []
    for pid in children:
        for _ in range(1200):
            done, status = os.waitpid(pid, os.WNOHANG)
            if done:
                statuses.append(os.waitstatus_to_exitcode(status))
                break
            time.sleep(0.05)
        else:
            os.kill(pid, 9)
            statuses.append("hung")
    seen["children"] = statuses
    seen["published"] = r.published()
elif case == "no-signal-calls":
    # The functions that change a process's signal handling, recorded while
    # a reservation, a growth, a load, a refused claim and an interrupted
    # claim run.
    signal.signal(signal.SIGINT, signal.default_int_handler)
    calls = []
    for name in ("signal", "siginterrupt", "set_wakeup_fd", "pthread_sigmask"):
        original = getattr(signal, name)

        def recording(*args, _name=name, _original=original):
            calls.append(_name)
            return _original(*args)

        setattr(signal, name, recording)
    import tempfile

    from symbolica import S

    seen["reserve"] = attempt(reserve_symbols)
    seen["growth"] = attempt(lambda: assemble._canonical_symbols((1 << 16) + 1))
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "x.dat")
        S("review_case::x").save(path)
        seen["load"] = attempt(lambda: r.load_expression(path))
    r._STATE["capped"]["pyamplicol_v2_canonical"] = "capped by the test"
    seen["refused"] = attempt(lambda: assemble._canonical_symbols((1 << 17) + 1))
    r._HOOKS["claimed"] = lambda what: (
        r._HOOKS.clear(), os.kill(os.getpid(), signal.SIGINT)
    )
    seen["interrupted"] = attempt(
        lambda: r._claim("a test claim", lambda: time.sleep(0.2))
    )
    seen["calls"] = calls
print(json.dumps(seen))
"""


def test_the_signal_dispositions_are_identical_before_during_and_after_a_claim():
    """The r9 review's case: the claim swapped the Python handlers (and so
    cleared ``SA_RESTART``, set by ``siginterrupt(..., False)``). Every
    signal's Python handler (the same object: a ``functools.partial``, a
    function, ``default_int_handler``) and its kernel disposition (handler
    address and flags) are identical before, during (when the helper has
    taken the claim, after a registration, during the release) and after a
    claim that succeeds, one that raises inside and one that is refused (a
    capped growth)."""

    seen = _probe(_R9_REVIEW, "dispositions", timeout=600)
    assert seen == {
        "restart_set": True,
        "during": {"claimed": True, "registered": True, "releasing": True},
        "after_success": True,
        "raised": "RuntimeError",
        "after_raise": True,
        "refused": "SymbolTableError",
        "after_refusal": True,
    }, seen


def test_two_signals_during_a_claim_are_each_handled_once_in_order():
    """The r9 review's case: two signals sent during one claim, SIGUSR1 (its
    handler raises) then SIGUSR2 (on r9 one was lost or handled twice). Each
    handler runs once, in that order; the call raises the first handler's
    ``RuntimeError`` at once; the retry is served and the blocks are
    published."""

    seen = _probe(_R9_REVIEW, "two", timeout=600)
    assert seen == {
        "first": "RuntimeError",
        "order": [10, 12],
        "retry": "served",
        "published": True,
    }, seen


def test_an_asyncio_signal_callback_runs_once_per_signal_sent_during_claims():
    """The r9 review's case: an asyncio loop's ``add_signal_handler``
    (set_wakeup_fd and a C-level no-op handler) and one SIGUSR1 sent during
    the reservation's claim and one during a growth's (on r9 the callback
    ran twice per signal): the callback runs exactly twice."""

    seen = _probe(_R9_REVIEW, "asyncio", timeout=600)
    assert seen == {"sent": 2, "callbacks": ["usr1", "usr1"]}, seen


@pytest.mark.parametrize("case", ["fork-worker", "fork-handler"])
def test_a_child_forked_during_a_claim_keeps_the_parents_dispositions(case):
    """The r9 review's case: a child forked while a claim runs inherited the
    recording handler. A child forked from another thread while the helper
    holds the reservation's claim has the parent's ``SIGINT`` handler
    (``default_int_handler``), a Ctrl-C raises ``KeyboardInterrupt`` in it,
    and its pyAmpliCol call raises ``SymbolTableForkError`` (exit 7). In a
    child forked by a signal handler running on the waiting main thread, the
    handler returns into the wait for its parent's claim, which raises
    ``SymbolTableForkError`` instead of waiting for ever (exit 8). The
    parent is served and published."""

    seen = _probe(_R9_REVIEW, case, timeout=600)
    children = [7] if case == "fork-worker" else [8]
    assert seen == {"parent": "served", "children": children, "published": True}, seen


def test_a_claim_calls_no_function_that_changes_signal_handling():
    """At run time: ``signal.signal``, ``siginterrupt``, ``set_wakeup_fd``
    and ``pthread_sigmask``, recorded while a reservation, a growth, a load,
    a refused growth and a claim interrupted by a real SIGINT run: none is
    called."""

    seen = _probe(_R9_REVIEW, "no-signal-calls", timeout=600)
    assert seen == {
        "reserve": "served",
        "growth": "served",
        "load": "served",
        "refused": "SymbolTableError",
        "interrupted": "KeyboardInterrupt",
        "calls": [],
    }, seen


# The package's only changes of signal handling: worker processes' mains
# that ignore SIGINT (the parent handles it), never in the parent process.
_SIGNAL_SITES = {
    ("loop_profile.py", "_runtime_worker"),
    ("loop_profile.py", "_stability_worker"),
    ("reporting/progress.py", "_renderer_main"),
}


def test_the_package_never_changes_signal_handling_outside_its_worker_processes():
    """A walk of the package's source for calls of ``signal.signal``,
    ``signal.siginterrupt`` and ``signal.set_wakeup_fd`` (also imported by
    name): only the three worker-process mains that ignore SIGINT call one;
    the reservation and every module it imports call none."""

    import ast

    names = {"signal", "siginterrupt", "set_wakeup_fd"}
    package = ROOT / "src" / "pyamplicol"
    found = set()
    for path in sorted(package.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        imported = {
            alias.asname or alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module == "signal"
            for alias in node.names
            if alias.name in names
        }
        functions = [
            node
            for node in ast.walk(tree)
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        ]
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            function = node.func
            if not (
                (
                    isinstance(function, ast.Attribute)
                    and function.attr in names
                    and isinstance(function.value, ast.Name)
                    and function.value.id == "signal"
                )
                or (isinstance(function, ast.Name) and function.id in imported)
            ):
                continue
            enclosing = [
                f.name
                for f in functions
                if f.lineno <= node.lineno <= (f.end_lineno or f.lineno)
            ]
            found.add(
                (
                    path.relative_to(package).as_posix(),
                    enclosing[-1] if enclosing else "",
                )
            )
    assert found == _SIGNAL_SITES, sorted(found)


# ---------------------------------------------------------------------------
# Where a claim runs: on the helper, or inline in Symbolica's restricted mode.

_MODES = """
import json, os, signal, sys, threading

mode, hook, actor = sys.argv[1], sys.argv[2], sys.argv[3]
import symbolica

if mode == "restricted":
    # pyAmpliCol's key is not registered (as when its registration fails,
    # for example an expired key): with no licence, Symbolica is restricted.
    symbolica.set_library_key = lambda key: None
import pyamplicol
from symbolica import S

from pyamplicol._internal.physics import reservation as r
from pyamplicol.api.errors import SymbolTableError
from pyamplicol.loops.v2 import assemble

seen = {}
if mode == "restricted":
    # This thread takes Symbolica's one restricted thread permit first.
    S("mode_case::first")


def attempt(function):
    try:
        function()
    except BaseException as error:
        return f"{type(error).__name__}: {error}"
    return "served"


fired = []


def handler(number, frame):
    # A handler on the claiming (main) thread that calls pyAmpliCol.
    seen["handler"] = attempt(pyamplicol.reserve_symbols).split(":")[0]


def act(what):
    if fired:
        return
    fired.append(what)
    seen["size_at_hook"] = len(symbolica.Expression.get_all_symbol_names())
    signal.raise_signal(signal.SIGINT if actor == "sigint" else signal.SIGUSR1)


signal.signal(signal.SIGINT, signal.default_int_handler)
signal.signal(signal.SIGUSR1, handler)
before = len(symbolica.Expression.get_all_symbol_names())
if hook != "none":
    r._HOOKS[hook] = act
seen["first"] = attempt(pyamplicol.reserve_symbols)
r._HOOKS.clear()
seen["registered_before_hook"] = seen.get("size_at_hook", before) > before
seen["retry"] = attempt(pyamplicol.reserve_symbols)
if mode == "licensed" or seen["retry"] == "served":
    seen["growth"] = attempt(lambda: assemble._canonical_symbols((1 << 16) + 1))
pid = os.getpid()
seen["licensed"] = r._LICENSED.get(pid)
seen["threads"] = sorted(t.name for t in threading.enumerate())
seen["owner_left"] = r._STATE["owner"] is not None
probe = {}


def try_lock():
    # From another thread: the lock is re-entrant for its owner.
    lock = r._LOCKS.get(pid)
    probe["free"] = lock is None or lock.acquire(blocking=False)
    if lock is not None and probe["free"]:
        lock.release()


prober = threading.Thread(target=try_lock)
prober.start()
prober.join(60)
seen["lock_held"] = not probe.get("free", False)
seen["published"] = r.published()
seen["failed"] = r._STATE["failed"] is not None
if seen["published"]:
    pool = assemble._CANONICAL_SYMBOLS
    try:
        for block in (pool[s : s + (1 << 16)] for s in range(0, len(pool), 1 << 16)):
            r.check_aligned_ids(block)
        seen["aligned"] = True
    except SymbolTableError:
        seen["aligned"] = False
print(json.dumps(seen))
"""

# Symbolica's restricted mode in a subprocess: no licence, a private lock
# directory for its thread permit (as ``test_spenso_restricted_mode`` and
# ``tools/loop_artifact_portability.RestrictedPermit`` set it up).
_RESTRICTED_SIGNS = (
    "restricted Symbolica",
    "Cannot start another restricted Symbolica thread",
)


def _unlicensed(tmp_path: Path) -> dict[str, str]:
    lock = tmp_path / "symbolica-locks"
    lock.mkdir(exist_ok=True)
    lock.chmod(0o700)
    env = dict(os.environ)
    env.pop("SYMBOLICA_LICENSE", None)
    env.pop("SYMBOLICA_MASTER_LICENSE", None)
    env["SYMBOLICA_HIDE_BANNER"] = "1"
    env["SYMBOLICA_LOCK_DIR"] = str(lock)
    return env


def test_in_restricted_mode_claims_run_inline_on_the_calling_thread(tmp_path):
    """Symbolica without a licence and without pyAmpliCol's key admits one
    thread (a second one aborts the process: the control below). The mode
    is decided once, before the first claim: claims run inline, no helper
    thread is started, and the main thread, which took Symbolica's permit
    first, reserves and grows the blocks, published and aligned."""

    env = _unlicensed(tmp_path)
    control = subprocess.run(
        [
            sys.executable,
            "-c",
            "import threading, symbolica\n"
            "symbolica.S('mode_case::first')\n"
            "t = threading.Thread(target=lambda: symbolica.S('mode_case::second'))\n"
            "t.start(); t.join()\n",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=300,
        env=env,
    )
    assert control.returncode != 0, control
    assert any(sign in control.stdout + control.stderr for sign in _RESTRICTED_SIGNS)

    seen = _probe(_MODES, "restricted", "none", "none", timeout=900, env=env)
    assert seen == {
        "first": "served",
        "registered_before_hook": False,
        "retry": "served",
        "growth": "served",
        "licensed": False,
        "threads": ["MainThread"],
        "owner_left": False,
        "lock_held": False,
        "published": True,
        "failed": False,
        "aligned": True,
    }, seen


def test_with_the_package_key_and_the_permit_held_elsewhere_claims_run_on_the_helper(
    tmp_path,
):
    """No licence, and another process holds this user's restricted thread
    permit (``RestrictedPermit``: any unlocked Symbolica use aborts). The
    package key unlocks Symbolica for the package's frames on every thread,
    so the claims run on the helper thread and never need the permit: the
    reservation and a growth are served, published and aligned, and no
    process aborts."""

    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "loop_artifact_portability", ROOT / "tools" / "loop_artifact_portability.py"
    )
    assert spec is not None and spec.loader is not None
    portability = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(portability)
    env = _unlicensed(tmp_path)
    with portability.RestrictedPermit(lock_dir=env["SYMBOLICA_LOCK_DIR"]) as permit:
        assert permit.record["verified"], permit.record
        seen = _probe(_MODES, "licensed", "none", "none", timeout=900, env=env)
    assert seen == {
        "first": "served",
        "registered_before_hook": False,
        "retry": "served",
        "growth": "served",
        "licensed": True,
        "threads": ["MainThread", "pyamplicol-symbol-claims"],
        "owner_left": False,
        "lock_held": False,
        "published": True,
        "failed": False,
        "aligned": True,
    }, seen


@pytest.mark.parametrize("actor", ["sigint", "handler"])
@pytest.mark.parametrize("hook", _HOOK_POINTS)
def test_an_inline_claim_interrupted_at_any_step_is_clean_or_refused_typed(
    tmp_path, hook, actor
):
    """In restricted mode (claims inline on the main thread), at every step
    of the reservation (the first claim at each hook): a real SIGINT, or a
    SIGUSR1 whose handler calls ``reserve_symbols`` on the claiming thread.

    While the claim is owned, the handler's call is refused with
    ``SymbolTableError`` (re-entry) and the reservation continues, published;
    outside it the handler's call is served. A Ctrl-C before the reservation
    registered anything, or after its publication, leaves a clean state: the
    retries are served. In between (a partial block) the reservation fails
    and every retry is refused, typed, saying that it was interrupted and
    the process must be restarted. Never a hang, never an owner or a held
    lock left, never a block published unaligned."""

    seen = _probe(
        _MODES, "restricted", hook, actor, timeout=900, env=_unlicensed(tmp_path)
    )
    assert seen["owner_left"] is False and seen["lock_held"] is False, seen
    assert seen["threads"] == ["MainThread"] and seen["licensed"] is False, seen
    assert not (seen["published"] and seen["failed"]), seen
    if seen["published"]:
        assert seen["aligned"] is True, seen
    if actor == "handler":
        # Refused while the claim is owned; outside it the handler's own
        # call is served (before: it reserves; after: published).
        owned = hook in (
            "claimed",
            "precheck",
            "padding",
            "registered",
            "verified",
            "published",
        )
        assert seen["handler"] == ("SymbolTableReentry" if owned else "served"), seen
        assert seen["first"] == seen["retry"] == "served", seen
        assert seen["published"] is True, seen
        return
    assert seen["first"].startswith("KeyboardInterrupt"), seen
    partial = seen["registered_before_hook"] and hook not in (
        "published",
        "releasing",
        "released",
        "returned",
    )
    # The steps that interrupt a partial block, for the first claim (the
    # predicates; its padding is registered before the "padding" hook).
    assert partial == (hook in ("padding", "registered", "verified")), seen
    if partial:
        assert seen["retry"].startswith("SymbolTableError: "), seen
        assert "was interrupted (KeyboardInterrupt)" in seen["retry"], seen
        assert "Restart the process" in seen["retry"], seen
        assert seen["published"] is False and seen["failed"] is True, seen
    else:
        assert seen["retry"] == "served" and seen["growth"] == "served", seen
        assert seen["published"] is True and seen["failed"] is False, seen


# ---------------------------------------------------------------------------
# The claim path is closed: on the helper, a claim imports nothing, starts no
# thread and takes no lock but its own (r10 review, item 1).

_CLOSED = """
import _thread, builtins, json, logging, os, sys, tempfile, threading

mode = sys.argv[1]
from symbolica import S

from pyamplicol._internal.physics import canonical_order, symbols
from pyamplicol._internal.physics import reservation as r
from pyamplicol.loops.v2 import assemble

pid = os.getpid()
helper = r._HELPERS[pid].thread
assert helper is not None and helper.is_alive()
HELPER = helper.ident
events = {"imports": [], "threads": [], "locks": []}
claims = []
folder = tempfile.mkdtemp()
saved = os.path.join(folder, "x.dat")
S("closed_case::x").save(saved)
symbols._construction_lock()  # the registry's lock exists


def on_helper():
    return _thread.get_ident() == HELPER


# Every import statement (``__import__``) and every module load (a finder).
original_import = builtins.__import__


def recording_import(name, *args, **kwargs):
    if on_helper():
        caller = sys._getframe(1)
        events["imports"].append(
            f"{name} from {caller.f_globals.get('__name__')}:{caller.f_code.co_name}"
        )
    return original_import(name, *args, **kwargs)


class Finder:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if on_helper():
            events["imports"].append("load " + name)
        return None


# Every thread start.
original_start = threading.Thread.start
original_new = _thread.start_new_thread


def recording_start(self):
    if on_helper():
        events["threads"].append(self.name)
    return original_start(self)


def recording_new(*args, **kwargs):
    if on_helper():
        events["threads"].append("_thread.start_new_thread")
    return original_new(*args, **kwargs)


# Every acquisition of a known lock: those in the globals of every loaded
# module (and one level into the dicts and lists of pyAmpliCol's modules:
# the registry's and the audit's per-process locks), and those of every
# logging handler; not the claim's own (``reservation._LOCKS``).
LOCKS = (type(threading.Lock()), type(threading.RLock()), threading.Condition)


class Recorder:
    def __init__(self, lock, name):
        self._lock, self._name = lock, name

    def acquire(self, *args, **kwargs):
        if on_helper():
            events["locks"].append(self._name)
        return self._lock.acquire(*args, **kwargs)

    def release(self):
        return self._lock.release()

    def __enter__(self):
        self.acquire()
        return self

    def __exit__(self, *exc):
        self._lock.release()

    def __getattr__(self, name):
        return getattr(self._lock, name)


wrapped = []
for name, module in list(sys.modules.items()):
    try:
        namespace = vars(module)
    except TypeError:
        continue
    ours = name.startswith("pyamplicol")
    for attribute, value in list(namespace.items()):
        if isinstance(value, LOCKS):
            namespace[attribute] = Recorder(value, f"{name}.{attribute}")
            wrapped.append(f"{name}.{attribute}")
        elif ours and isinstance(value, dict) and not (
            module is r and attribute == "_LOCKS"
        ):
            for key, item in list(value.items()):
                if isinstance(item, LOCKS):
                    value[key] = Recorder(item, f"{name}.{attribute}[{key!r}]")
                    wrapped.append(f"{name}.{attribute}[...]")
loggers = [logging.getLogger()] + [
    logger for logger in logging.Logger.manager.loggerDict.values()
    if isinstance(logger, logging.Logger)
]
for logger in loggers:
    for handler in logger.handlers:
        if handler.lock is not None:
            handler.lock = Recorder(handler.lock, f"handler {handler!r}")
            wrapped.append("a logging handler's lock")


def claimed(what):
    claims.append((what, on_helper()))
    if mode == "control" and len(claims) == 1:
        # The positive control: each instrument sees its event on the helper.
        import json as _json  # noqa: F401

        thread = threading.Thread(target=lambda: None)
        thread.start()
        thread.join()
        with symbols._construction_lock():
            pass


# Whether the modules Symbolica itself imports when it registers a Python
# callback (``S(name, eval=...)`` fingerprints it) are fully initialised
# before any claim: an import of such a module is a lookup in sys.modules
# that takes no lock.
ready = {}
for name in ("marshal", "types"):
    spec = getattr(sys.modules.get(name), "__spec__", None)
    ready[name] = name in sys.modules and not getattr(spec, "_initializing", False)
r._HOOKS["claimed"] = claimed
builtins.__import__ = recording_import
sys.meta_path.insert(0, Finder())
threading.Thread.start = recording_start
_thread.start_new_thread = recording_new
outcome = {}
for label, call in (
    ("reserve", r.reserve),
    ("loop growth", lambda: assemble._canonical_symbols(r.BLOCK + 1)),
    ("canonical growth", lambda: canonical_order.canonical_symbols(r.BLOCK + 1)),
    ("load", lambda: r.load_expression(saved)),
):
    try:
        call()
        outcome[label] = "served"
    except Exception as error:
        outcome[label] = f"{type(error).__name__}: {error}"
builtins.__import__ = original_import
sys.meta_path.pop(0)
threading.Thread.start = original_start
_thread.start_new_thread = original_new
r._HOOKS.clear()
print(json.dumps({
    "outcome": outcome,
    "claims": [[what, here] for what, here in claims],
    "wrapped": sorted(set(wrapped)),
    "ready": ready,
    "events": {key: sorted(set(value)) for key, value in events.items()},
}))
"""


def test_a_claim_on_the_helper_imports_nothing_starts_no_thread_takes_no_foreign_lock():
    """An instrumented claim: during the reservation, a growth of each pool
    and a load, all on the helper, every import statement (``__import__``),
    every module load (a meta-path finder), every thread start
    (``Thread.start``, ``_thread.start_new_thread``) and every acquisition
    of a known lock (each lock in the globals of every loaded module, in the
    dicts of pyAmpliCol's modules, and of every logging handler; the claim's
    own lock excepted) is recorded on the helper thread. Threads and locks:
    empty. Imports: none by pyAmpliCol's code; the only ones are made by
    Symbolica inside ``S(name, eval=...)`` (``reservation._register``, the
    predicates' producer evaluations), of ``marshal`` and ``types``, both
    fully initialised before the claim, so each is a lookup in sys.modules
    that takes no lock (CPython takes a module's import lock only while it
    initialises). No module is loaded. The positive control below shows each
    instrument sees its event on the helper."""

    seen = _probe(_CLOSED, "closed", timeout=900)
    assert seen["outcome"] == {
        "reserve": "served",
        "loop growth": "served",
        "canonical growth": "served",
        "load": "served",
    }, seen
    assert [here for _what, here in seen["claims"]] == [True] * 4, seen
    assert (
        "pyamplicol._internal.physics.symbols._SYMBOL_CONSTRUCTION_LOCKS[...]"
        in (seen["wrapped"])
    ), seen
    assert "threading._active_limbo_lock" in seen["wrapped"], seen
    assert "logging._lock" in seen["wrapped"], seen
    assert seen["events"]["threads"] == [] and seen["events"]["locks"] == [], seen
    assert seen["ready"] == {"marshal": True, "types": True}, seen
    # The list comprehension of ``_register`` (inlined from Python 3.12).
    assert set(seen["events"]["imports"]) <= {
        f"{name} from pyamplicol._internal.physics.reservation:{function}"
        for name in ("marshal", "types")
        for function in ("<listcomp>", "_register")
    }, seen


def test_the_instruments_of_the_closed_claim_see_their_events():
    """The positive control of the instrumented claim: an import, a thread
    start and the registry's construction lock, done by a test hook on the
    helper inside the first claim, are each recorded."""

    seen = _probe(_CLOSED, "control", timeout=900)
    events = seen["events"]
    assert any(name.startswith("json from") for name in events["imports"]), seen
    assert events["threads"], seen
    assert any("_SYMBOL_CONSTRUCTION_LOCKS" in name for name in events["locks"]), seen


# The review's two schedules (a signal handler calling pyAmpliCol is not a
# supported use; these two must not hang): a handler that calls
# reserve_symbols at the return of the module loops.v2.assemble (the caller
# holds that module's import lock), and one during threading.enumerate at
# the first use (the caller holds threading's registry lock). A hang fails:
# faulthandler ends the probe after 120 s.
_SCHEDULES = """
import faulthandler, json, signal, sys, threading

case = sys.argv[1]
from pyamplicol import reserve_symbols
from pyamplicol._internal.physics import reservation as r

seen = {}


def handler(*_):
    seen["limbo_lock_held"] = threading._active_limbo_lock._is_owned()
    reserve_symbols()
    seen["handler"] = "served"


signal.signal(signal.SIGUSR1, handler)
faulthandler.dump_traceback_later(120, exit=True)
if case == "import":
    assert "pyamplicol.loops.v2.assemble" not in sys.modules

    def trace(frame, event, argument):
        if (
            event == "return"
            and frame.f_code.co_name == "<module>"
            and frame.f_code.co_filename.endswith("/loops/v2/assemble.py")
        ):
            sys.settrace(None)
            seen["initializing"] = frame.f_globals["__spec__"]._initializing
            signal.raise_signal(signal.SIGUSR1)
        return trace

    sys.settrace(trace)
    from pyamplicol.loops.v2 import assemble  # noqa: F401
else:
    import inspect

    source, first = inspect.getsourcelines(threading.enumerate)
    line = next(first + i for i, text in enumerate(source) if "return list(" in text)

    def trace(frame, event, argument):
        if frame.f_code is threading.enumerate.__code__ and event == "line" and (
            frame.f_lineno == line
        ):
            sys.settrace(None)
            signal.raise_signal(signal.SIGUSR1)
        return trace

    sys.settrace(trace)
    threading.enumerate()
sys.settrace(None)
faulthandler.cancel_dump_traceback_later()
seen["published"] = r.published()
print(json.dumps(seen))
"""


@pytest.mark.parametrize(
    ("case", "held"),
    [("import", {"initializing": True}), ("enumerate", {"limbo_lock_held": True})],
)
def test_the_reviews_two_signal_schedules_cannot_hang(case, held):
    """The r10 review's two hangs (a handler calling reserve_symbols while
    the caller holds the import lock of loops.v2.assemble, at its module
    return; and while it holds threading's registry lock, in
    threading.enumerate at the first use): the claim path needs neither (no
    import, no thread start), so the handler's call is served and the
    blocks are published; a hang would end the probe through faulthandler
    (exit 1)."""

    seen = _probe(_SCHEDULES, case, timeout=300)
    for key, value in held.items():
        assert seen[key] == value, seen
    assert seen["handler"] == "served" and seen["published"] is True, seen


# Restricted mode allows one thread per process (r10 review, item 2).
_AFFINITY = """
import json, threading

import symbolica

symbolica.set_library_key = lambda key: None  # restricted mode, as above
from pyamplicol import Generator, ModelSource, reserve_symbols
from pyamplicol._internal.physics import reservation as r
from pyamplicol.loops.scalar_frontend import scalar_predicates
from pyamplicol.loops.v2 import assemble

seen = {}
reserve_symbols()  # thread A (main) uses Symbolica through pyAmpliCol
seen["licensed"] = r._LICENSED[__import__("os").getpid()]


def on_b(label, call):
    def run():
        try:
            call()
            seen[label] = "served"
        except Exception as error:
            seen[label] = f"{type(error).__name__}: {error}"

    thread = threading.Thread(target=run)
    thread.start()
    thread.join(120)


on_b("plan", lambda: Generator().plan(
    "g g > H g g", model=ModelSource.built_in_sm_heft()
))
on_b("growth", lambda: assemble._canonical_symbols(r.BLOCK + 1))
on_b("predicates", scalar_predicates)  # the published fast path
assemble._canonical_symbols(r.BLOCK + 1)  # thread A still served
seen["main_growth"] = len(assemble._CANONICAL_SYMBOLS)
print(json.dumps(seen))
"""


def test_in_restricted_mode_a_second_thread_is_refused_typed_before_symbolica(
    tmp_path,
):
    """Symbolica's restricted mode allows one thread per process, and
    aborts the process on a second (on r10 thread B's public HEFT plan and
    a second-thread growth exited 134). Thread A reserves; on thread B a
    public HEFT plan, a growth and the published fast path of the scalar
    predicates each raise ``SymbolTableError`` saying why, before anything
    touches Symbolica; the process survives and thread A's growth is
    served."""

    seen = _probe(_AFFINITY, timeout=900, env=_unlicensed(tmp_path))
    assert seen["licensed"] is False, seen
    for label in ("plan", "growth", "predicates"):
        assert seen[label].startswith("SymbolTableError: "), seen
        assert "restricted mode" in seen[label], seen
        assert "one thread per process" in seen[label], seen
    assert seen["main_growth"] == 1 << 17, seen


# ---------------------------------------------------------------------------
# A forked child (r11 review): in licensed mode it gets its own helper at
# fork time and the parent's guarantees; in restricted mode it is refused.

_FORKED = """
import json, multiprocessing, os, signal, sys, threading, time
from pathlib import Path

case, how, folder = sys.argv[1], sys.argv[2], Path(sys.argv[3])
CLOSED = sys.argv[4] if len(sys.argv) > 4 else ""
from pyamplicol._internal.physics import reservation as r  # the parent's helper starts


def attempt(function):
    try:
        function()
    except BaseException as error:
        return type(error).__name__
    return "served"


def in_thread(function):
    box = {}
    thread = threading.Thread(target=lambda: box.update(value=attempt(function)))
    thread.start()
    thread.join(120)
    return box.get("value", "hung")


def helper_state():
    helper = r._HELPERS.get(os.getpid())
    thread = helper.thread if helper is not None else None
    # The child's own helper: registered for this process id, on another OS
    # thread than the parent's (thread idents can repeat across processes).
    return {
        "helper": thread is not None and thread.is_alive(),
        "helper_is_new": helper is not None
        and helper.pid == os.getpid()
        and thread is not None
        and thread.native_id != parent_helper,
    }


def interrupted_then_retried(run):
    # A real Ctrl-C after the first registration of the claim (on the
    # helper), then a retry on this thread and one from another thread.
    from pyamplicol._internal.physics import reservation as r

    signal.signal(signal.SIGINT, signal.default_int_handler)
    fired = []

    def fire(what):
        if not fired:
            fired.append(what)
            os.kill(os.getpid(), signal.SIGINT)

    r._HOOKS["registered"] = fire
    seen = {"first": attempt(run)}
    r._HOOKS.clear()
    seen["retry"] = attempt(run)
    seen["other_thread"] = in_thread(run)
    seen["published"] = r.published()
    seen["failed"] = r._STATE["failed"] is not None
    seen["owner_left"] = r._STATE["owner"] is not None
    return seen


def child_work():
    from pyamplicol import reserve_symbols
    from pyamplicol.loops.v2 import assemble

    seen = helper_state()
    if case == "closed":
        sys.argv = [sys.argv[0], "closed"]
        exec(compile(CLOSED, "<closed>", "exec"), {"__name__": "__main__"})
        return None
    if case == "interrupt":
        seen.update(interrupted_then_retried(reserve_symbols))
    elif case == "grandchild":
        reserve_symbols()
        pid = os.fork()
        if pid == 0:
            seen = helper_state()
            seen.update(
                interrupted_then_retried(
                    lambda: assemble._canonical_symbols(r.BLOCK + 1)
                )
            )
            seen["pool"] = len(assemble._CANONICAL_SYMBOLS)
            print(json.dumps(seen), flush=True)
            os._exit(0)
        _done, status = os.waitpid(pid, 0)
        return {"exit": os.waitstatus_to_exitcode(status)}
    return seen


def child():
    try:
        result = child_work()
        if result is not None:
            print(json.dumps(result), flush=True)
    finally:
        sys.stdout.flush()


parent_helper = r._HELPERS[os.getpid()].thread.native_id
if how == "os.fork":
    pid = os.fork()
    if pid == 0:
        try:
            child()
        finally:
            os._exit(0)
    _done, status = os.waitpid(pid, 0)
    code = os.waitstatus_to_exitcode(status)
else:
    process = multiprocessing.get_context("fork").Process(target=child)
    process.start()
    process.join(600)
    code = process.exitcode
sys.exit(code)
"""


def _forked(case, how, tmp_path, extra=()):
    run = subprocess.run(
        [sys.executable, "-c", _FORKED, case, how, str(tmp_path), *extra],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    lines = [line for line in run.stdout.splitlines() if line.startswith("{")]
    return [json.loads(line) for line in lines]


@pytest.mark.parametrize("how", ["os.fork", "multiprocessing-fork"])
def test_a_forked_childs_claims_run_on_its_own_helper_on_the_closed_path(tmp_path, how):
    """The instrumented closed-path claim (reservation, a growth of each
    pool, a load) in a licensed child forked after the allocator was
    imported, by ``os.fork`` and by a multiprocessing 'fork' worker: every
    claim runs on the child's own helper (started at fork time), with no
    thread start, no foreign lock and no import but Symbolica's lookups of
    ``marshal`` and ``types``."""

    seen = _forked("closed", how, tmp_path, (_CLOSED,))[-1]
    assert seen["outcome"] == {
        "reserve": "served",
        "loop growth": "served",
        "canonical growth": "served",
        "load": "served",
    }, seen
    assert [here for _what, here in seen["claims"]] == [True] * 4, seen
    assert seen["events"]["threads"] == [] and seen["events"]["locks"] == [], seen
    assert set(seen["events"]["imports"]) <= {
        f"{name} from pyamplicol._internal.physics.reservation:{function}"
        for name in ("marshal", "types")
        for function in ("<listcomp>", "_register")
    }, seen


@pytest.mark.parametrize("how", ["os.fork", "multiprocessing-fork"])
def test_a_ctrl_c_in_a_forked_childs_reservation_returns_and_the_retries_are_served(
    tmp_path, how
):
    """The r11 review's case: in a licensed child forked after the
    allocator's import (on r11 it ran its claims inline), a real Ctrl-C
    after the predicates' registration. The call raises
    ``KeyboardInterrupt`` at once; the reservation completes on the child's
    own helper; a retry on the same thread and one from another thread are
    served; published, never failed."""

    seen = _forked("interrupt", how, tmp_path)[-1]
    assert seen == {
        "helper": True,
        "helper_is_new": True,
        "first": "KeyboardInterrupt",
        "retry": "served",
        "other_thread": "served",
        "published": True,
        "failed": False,
        "owner_left": False,
    }, seen


def test_the_child_of_a_forked_child_has_its_own_helper_and_guarantees(tmp_path):
    """A grandchild (forked by a child that reserved): its own helper; a
    real Ctrl-C during a growth returns at once, the growth completes and
    the retries are served."""

    grandchild, child = _forked("grandchild", "os.fork", tmp_path)[-2:]
    assert child == {"exit": 0}, child
    assert grandchild == {
        "helper": True,
        "helper_is_new": True,
        "first": "KeyboardInterrupt",
        "retry": "served",
        "other_thread": "served",
        "published": True,
        "failed": False,
        "owner_left": False,
        "pool": 1 << 17,
    }, grandchild


_SPAWNED = """
import os, queue


def work(results):
    from pyamplicol import reserve_symbols
    from pyamplicol._internal.physics import reservation as r

    helper = r._HELPERS.get(os.getpid())
    thread = helper.thread if helper is not None else None
    alive = thread is not None and thread.is_alive()
    reserve_symbols()
    results.put({"helper": alive, "published": r.published()})
"""

_SPAWN = """
import json, multiprocessing, sys

sys.path.insert(0, sys.argv[1])
import spawned_worker

context = multiprocessing.get_context("spawn")
results = context.Queue()
process = context.Process(target=spawned_worker.work, args=(results,))
process.start()
print(json.dumps(results.get(timeout=600)))
process.join(120)
"""


def test_a_spawned_worker_gets_its_helper_when_it_imports_the_allocator(tmp_path):
    """A multiprocessing 'spawn' worker imports pyAmpliCol afresh: its
    helper starts with the allocator's import, and its reservation is
    served."""

    (tmp_path / "spawned_worker.py").write_text(_SPAWNED)
    seen = _probe(_SPAWN, tmp_path, timeout=900)
    assert seen == {"helper": True, "published": True}, seen


_RESTRICTED_FORK = """
import json, os, threading

import symbolica

symbolica.set_library_key = lambda key: None  # restricted mode, as above
from pyamplicol import Generator, ModelSource, reserve_symbols
from pyamplicol._internal.physics import reservation as r

reserve_symbols()  # the parent uses Symbolica through pyAmpliCol


def plan():
    try:
        Generator().plan("g g > H g g", model=ModelSource.built_in_sm_heft())
    except Exception as error:
        return f"{type(error).__name__}: {error}"
    return "served"


pid = os.fork()
if pid == 0:
    seen = {"main": plan()}
    box = {}
    thread = threading.Thread(target=lambda: box.update(value=plan()))
    thread.start()
    thread.join(120)
    seen["worker"] = box.get("value", "hung")
    print(json.dumps(seen), flush=True)
    os._exit(0)
_done, status = os.waitpid(pid, 0)
child = os.waitstatus_to_exitcode(status)
print(json.dumps({"child_exit": child, "parent": plan()}))
"""


def test_in_restricted_mode_a_forked_child_is_refused_typed_before_symbolica(
    tmp_path,
):
    """The r11 review's case: in restricted mode a parent reserves and
    forks while idle; its child's public HEFT plan aborted the process
    (signal 6) on its main thread or a worker. Symbolica's single permit
    belongs to the parent: the child's plan raises ``SymbolTableError``
    saying so, on its main thread and on a worker, before Symbolica is
    touched; the child exits normally and the parent is still served."""

    run = subprocess.run(
        [sys.executable, "-c", _RESTRICTED_FORK],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
        env=_unlicensed(tmp_path),
    )
    assert run.returncode == 0, run.stderr[-4000:]
    child, parent = (json.loads(line) for line in run.stdout.splitlines()[-2:])
    for label in ("main", "worker"):
        assert child[label].startswith("SymbolTableError: "), child
        assert "forked child" in child[label], child
        assert "single permit to the parent process" in child[label], child
        assert "spawn" not in child[label], child
    assert parent == {"child_exit": 0, "parent": "served"}, parent


# ---------------------------------------------------------------------------
# Licensed mode never runs a claim inline before its helper start has been
# attempted in the process (r12 review, item 1).

_EARLY_HOOK = """
import json, os, signal, sys, threading

case = sys.argv[1]
early = {}


def table_size():
    from symbolica import Expression

    return len(Expression.get_all_symbol_names())


def application_hook():
    # An application's at-fork handler, registered before pyAmpliCol's
    # allocator is imported: it runs first in the child.
    from pyamplicol import Generator, ModelSource, reserve_symbols
    from pyamplicol._internal.physics import reservation as r
    from pyamplicol.loops.v2 import assemble

    call = {
        "reserve": reserve_symbols,
        "growth": lambda: assemble._canonical_symbols(r.BLOCK + 1),
        "plan": lambda: Generator().plan(
            "g g > H g g", model=ModelSource.built_in_sm_heft()
        ),
    }[case]
    before = table_size()
    try:
        call()
        early["outcome"] = "served"
    except BaseException as error:
        early["outcome"] = type(error).__name__
        early["message"] = str(error)
    early["table_unchanged"] = table_size() == before
    early["failed"] = r._STATE["failed"] is not None
    early["owner"] = r._STATE["owner"] is not None


os.register_at_fork(after_in_child=application_hook)
from pyamplicol import Generator, ModelSource, reserve_symbols
from pyamplicol._internal.physics import reservation as r
from pyamplicol.loops.v2 import assemble

if case == "growth":
    reserve_symbols()  # the parent published block 0
run = {
    "reserve": reserve_symbols,
    "growth": lambda: assemble._canonical_symbols(r.BLOCK + 1),
    "plan": lambda: Generator().plan(
        "g g > H g g", model=ModelSource.built_in_sm_heft()
    ),
}[case]


def attempt(function):
    try:
        function()
    except BaseException as error:
        return type(error).__name__
    return "served"


pid = os.fork()
if pid == 0:
    try:
        seen = {"early": early}
        signal.signal(signal.SIGINT, signal.default_int_handler)
        if case in ("reserve", "growth"):
            # The ordinary call in the child, with a real Ctrl-C after the
            # claim's first registration: it runs on the child's helper.
            fired = []

            def fire(what):
                if not fired:
                    fired.append(what)
                    os.kill(os.getpid(), signal.SIGINT)

            r._HOOKS["registered"] = fire
            seen["first"] = attempt(run)
            r._HOOKS.clear()
        seen["retry"] = attempt(run)
        box = {}
        thread = threading.Thread(target=lambda: box.update(value=attempt(run)))
        thread.start()
        thread.join(120)
        seen["other_thread"] = box.get("value", "hung")
        seen["published"] = r.published()
        seen["failed"] = r._STATE["failed"] is not None
        print(json.dumps(seen), flush=True)
    finally:
        os._exit(0)
_done, status = os.waitpid(pid, 0)
sys.exit(os.waitstatus_to_exitcode(status))
"""


@pytest.mark.parametrize("case", ["reserve", "growth", "plan"])
def test_a_call_from_an_earlier_at_fork_handler_is_refused_transiently(case):
    """The r12 review's sequence: an application registers an at-fork
    handler before importing pyAmpliCol's allocator, and the handler calls
    the public reservation (on r12 it ran inline and a Ctrl-C there left a
    partial block, so the child had to restart), a growth or a public HEFT
    plan in an idle fork. That call is refused, typed and transiently
    (``SymbolTableNotReady``, saying the child's initialisation has not
    finished): nothing registered, nothing failed. The child's ordinary
    call then runs on its own helper: a real Ctrl-C after the claim's first
    registration returns at once, and the retries on this thread and on
    another are served."""

    run = subprocess.run(
        [sys.executable, "-c", _EARLY_HOOK, case],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    assert run.returncode == 0, run.stderr[-4000:]
    seen = json.loads(run.stdout.strip().splitlines()[-1])
    early = seen["early"]
    assert early["outcome"] == "SymbolTableNotReady", seen
    assert "initialisation" in early["message"], seen
    assert early["table_unchanged"] is True, seen
    assert early["failed"] is False and early["owner"] is False, seen
    if case in ("reserve", "growth"):
        assert seen["first"] == "KeyboardInterrupt", seen
    assert seen["retry"] == "served", seen
    assert seen["other_thread"] == "served", seen
    assert seen["published"] is True and seen["failed"] is False, seen


_NOT_READY = """
import json, os, sys, tempfile, threading

from symbolica import Expression, S

from pyamplicol import Generator, ModelSource, reserve_symbols
from pyamplicol._internal.physics import canonical_order, symbols
from pyamplicol._internal.physics import reservation as r
from pyamplicol.loops.scalar_frontend import scalar_predicates
from pyamplicol.loops.v2 import assemble
from pyamplicol.models import compiler_symbolica, tensors

case = sys.argv[1]
folder = tempfile.mkdtemp()
saved = os.path.join(folder, "x.dat")
S("not_ready_case::x").save(saved)
pid = os.getpid()
imported = r._HELPERS.pop(pid)  # no start made for this process id
imported.jobs.put(None)  # the import's helper ends
release, starting = threading.Event(), threading.Event()
if case == "starting":
    # A start genuinely in progress on another live thread.
    real = r.start_auxiliary

    def slow(*args, **kwargs):
        starting.set()
        release.wait(600)
        return real(*args, **kwargs)

    r.start_auxiliary = slow
    starter = threading.Thread(target=r._start_helper)
    starter.start()
    starting.wait(600)
elif case == "forking":
    r._FORKING.add(0)  # a forked child before pyAmpliCol's fork handlers ran
claims = []


def claimed(what):
    helper = r._HELPERS.get(pid)
    claims.append(helper is not None and threading.current_thread() is helper.thread)


r._HOOKS["claimed"] = claimed
ENTRIES = (
    ("reserve_symbols", reserve_symbols),
    ("grow", lambda: r.grow(r.LOOP_CANONICAL_NAMESPACE, r.BLOCK + 1)),
    ("load_expression", lambda: r.load_expression(saved)),
    ("scalar_predicates", scalar_predicates),
    ("loop canonical symbols", lambda: assemble._canonical_symbols(1)),
    ("canonical symbols", lambda: canonical_order.canonical_symbols(1)),
    ("canonical tensor heads", lambda: canonical_order.canonical_tensor_names(1)),
    ("registry", lambda: symbols.symbols.qualified("not_ready_case::y")),
    ("model compiler", compiler_symbolica._ensure_symbolica),
    ("tensors", tensors._ensure_symbolica),
    ("heft plan", lambda: Generator().plan(
        "g g > H g g", model=ModelSource.built_in_sm_heft()
    )),
)


def each():
    seen, messages = {}, set()
    for label, call in ENTRIES:
        try:
            call()
            seen[label] = "served"
        except Exception as error:
            seen[label] = type(error).__name__
            messages.add(str(error))
    return seen, sorted(messages)


before = len(Expression.get_all_symbol_names())
seen = {"first": None, "second": None}
if case != "absent":
    seen["first"], seen["messages"] = each()
    seen["table_unchanged"] = len(Expression.get_all_symbol_names()) == before
    seen["published_early"] = r.published()
    release.set()
    r._FORKING.clear()
    if case == "starting":
        starter.join(600)
seen["second"], _messages = each()
helper = r._HELPERS[pid]
seen["helper_new"] = (
    helper is not imported
    and helper.thread is not None
    and helper.thread.is_alive()
    and helper.thread.name == "pyamplicol-symbol-claims"
)
seen["started_by_entry"] = helper.starter == (pid, threading.main_thread().ident)
seen["claims"] = len(claims)
seen["claims_on_helper"] = bool(claims) and all(claims)
seen["published"] = r.published()
seen["failed"] = r._STATE["failed"] is not None
print(json.dumps(seen))
"""


@pytest.mark.parametrize("case", ["absent", "starting", "forking"])
def test_an_entry_finds_or_starts_its_helper_and_refuses_only_while_one_is_under_way(
    case,
):
    """The r14 invariant, in licensed mode, at every allocator entry (the
    reservation, a growth, a load, the predicates, the three pools, the
    registry, the model compiler's and the tensor normalisation's Symbolica
    set-up, a public HEFT plan). ``absent``: no start was made for this
    process id (on r13 every entry refused, for ever): the first entry
    starts this process's helper itself, on the calling thread before its
    claim, and every entry is served, each claim on that helper.
    ``starting``: a start in progress on another live thread: every entry
    refuses with ``SymbolTableNotReady`` naming it, registering nothing;
    once that start has returned, every entry is served on its helper.
    ``forking``: the fork mark of a child whose fork handlers have not
    reached pyAmpliCol's: refused the same way; once the mark is cleared
    (pyAmpliCol's last ``after_in_child`` handler), the entry starts the
    helper and is served."""

    seen = _probe(_NOT_READY, case, timeout=600)
    if case != "absent":
        first = seen["first"]
        assert len(first) == 11, seen
        assert all(outcome == "SymbolTableNotReady" for outcome in first.values()), seen
        wanted = "starting" if case == "starting" else "fork-time initialisation"
        assert seen["messages"], seen
        assert all(wanted in message for message in seen["messages"]), seen
        assert seen["table_unchanged"] is True, seen
        assert seen["published_early"] is False, seen
    second = seen["second"]
    assert len(second) == 11, seen
    assert all(outcome == "served" for outcome in second.values()), seen
    assert seen["helper_new"] is True, seen
    assert seen["started_by_entry"] is (case != "starting"), seen
    assert seen["claims"] > 0 and seen["claims_on_helper"] is True, seen
    assert seen["published"] is True and seen["failed"] is False, seen


# The r13 review's family, closed by generation (r14): the cases are the line
# events a trace records, not a list kept by hand. ``list-a``: every line of
# the package executed from the import's ``_start_helper()`` to the end of
# the allocator module (the at-fork registrations), in the importing
# process; ``list-b``: every line of the package executed by a forked
# child's at-fork hook. ``run-a k``: os.fork() at event k; ``run-c k``: a
# real SIGINT in the importing process at event k; ``run-b k``: a real
# SIGINT in the child at event k of its hook. After each, two ordinary public
# calls (a HEFT plan, a reservation) in the child and in the parent.
_GENERATED = """
import importlib.util, json, linecache, os, signal, sys, threading

# mode: list-a | run-a (fork) | run-c (Ctrl-C in the importer): the import
# tail of the allocator; list-b | run-b (Ctrl-C in the child): its at-fork
# hook. index: the generated line event to act at.
mode = sys.argv[1]
index = int(sys.argv[2]) if len(sys.argv) > 2 else -1
PACKAGE = os.path.realpath(
    importlib.util.find_spec("pyamplicol").submodule_search_locations[0]
)
RESERVATION = os.path.join(PACKAGE, "_internal", "physics", "reservation.py")
root = os.getpid()
signal.signal(signal.SIGINT, signal.default_int_handler)
events = []
state = {"active": False, "done": False, "forked": None, "hook": None}
_paths = {}


def path_of(code):
    name = code.co_filename
    if name not in _paths:
        _paths[name] = os.path.realpath(name)
    return _paths[name]


def ours(frame):
    return path_of(frame.f_code).startswith(PACKAGE + os.sep)


def at(frame):
    path = path_of(frame.f_code)
    events.append(
        [
            os.path.relpath(path, PACKAGE),
            frame.f_lineno,
            frame.f_code.co_name,
            linecache.getline(path, frame.f_lineno).strip(),
        ]
    )
    if len(events) - 1 != index:
        return
    if mode == "run-a":
        state["done"] = True
        state["forked"] = os.fork()
    elif mode in ("run-b", "run-c"):
        state["done"] = True
        signal.raise_signal(signal.SIGINT)


# The import: from the module-level start of the helper to the end of the
# module (the hook registrations), every line of the package it executes.
def import_global(frame, event, arg):
    if state["done"] or not ours(frame):
        return None
    return import_local


def import_local(frame, event, arg):
    if state["done"]:
        return None
    code = frame.f_code
    module = code.co_name == "<module>" and path_of(code) == RESERVATION
    if event == "line":
        if (
            module
            and not state["active"]
            and linecache.getline(RESERVATION, frame.f_lineno).strip()
            == "_start_helper()"
        ):
            state["active"] = True
        if state["active"]:
            at(frame)
    elif event == "return" and module and state["active"]:
        state["done"] = True
    return import_local


# The child's at-fork hook: every line of the package it executes.
def child_global(frame, event, arg):
    if os.getpid() == root or state["done"]:
        return None
    if frame.f_code is state["hook"]:
        state["active"] = True
    if not state["active"] or not ours(frame):
        return None
    return child_local


def child_local(frame, event, arg):
    if state["done"]:
        return None
    if event == "line":
        at(frame)
    elif event == "return" and frame.f_code is state["hook"]:
        state["done"] = True
    return child_local


def work():
    # Two ordinary public calls; every claim must run on this process's own
    # helper (thread pyamplicol-symbol-claims, keyed by this process id).
    from pyamplicol import Generator, ModelSource, reserve_symbols
    from pyamplicol._internal.physics import reservation as r

    pid = os.getpid()
    claims = []

    def claimed(what):
        helper = r._HELPERS.get(pid)
        thread = threading.current_thread()
        claims.append(
            helper is not None
            and helper.pid == pid
            and thread is helper.thread
            and thread.name == "pyamplicol-symbol-claims"
        )

    r._HOOKS["claimed"] = claimed
    seen = {}
    for label, call in (
        (
            "plan",
            lambda: Generator().plan(
                "g g > H g g", model=ModelSource.built_in_sm_heft()
            ),
        ),
        ("reserve", reserve_symbols),
    ):
        try:
            call()
            seen[label] = "served"
        except BaseException as error:
            seen[label] = type(error).__name__
    r._HOOKS.pop("claimed", None)
    seen["claims"] = len(claims)
    seen["on_own_helper"] = bool(claims) and all(claims)
    seen["published"] = r.published()
    seen["failed"] = r._STATE["failed"] is not None
    return seen


def report(tag, value):
    print(tag + " " + json.dumps(value), flush=True)


if mode in ("list-a", "run-a", "run-c"):
    interrupted = False
    sys.settrace(import_global)
    try:
        from pyamplicol._internal.physics import reservation  # noqa: F401
    except KeyboardInterrupt:
        interrupted = True
    sys.settrace(None)
    if mode == "list-a":
        report("EVENTS", events)
        sys.exit(0)
    event = events[index] if index < len(events) else None
    if mode == "run-c":
        seen = {"event": event, "interrupted": interrupted, "importer": work()}
        report("RESULT", seen)
        sys.exit(0)
    pid = state["forked"]
    if pid == 0:
        try:
            report("CHILD", work())
        finally:
            os._exit(0)
    parent = work()
    if pid is None:
        report("RESULT", {"event": event, "forked": False, "parent": parent})
        sys.exit(0)
    _done, status = os.waitpid(pid, 0)
    report(
        "RESULT",
        {"event": event, "forked": True, "parent": parent,
         "child_exit": os.waitstatus_to_exitcode(status)},
    )
    sys.exit(0)

# list-b / run-b: fork with the trace on; the child's hook is traced.
from pyamplicol._internal.physics import reservation as r  # noqa: E402

state["hook"] = r._after_fork_in_child.__code__
sys.settrace(child_global)
late = False
try:
    pid = os.fork()
except KeyboardInterrupt:
    # A Ctrl-C handled after the hook returned, on os.fork's return.
    late = True
    pid = 0 if os.getpid() != root else -1
sys.settrace(None)
if pid == 0:
    try:
        if mode == "list-b":
            report("EVENTS", events)
        else:
            event = events[index] if index < len(events) else None
            report("CHILD", {"event": event, "late": late, **work()})
    finally:
        os._exit(0)
parent = work() if mode == "run-b" else None
_done, status = os.waitpid(pid, 0)
report("RESULT", {"parent": parent, "child_exit": os.waitstatus_to_exitcode(status)})
"""


def _generated(mode: str, index: int | None = None) -> dict:
    arguments = [mode] if index is None else [mode, str(index)]
    run = subprocess.run(
        [sys.executable, "-c", _GENERATED, *arguments],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=900,
    )
    tagged: dict = {
        "returncode": run.returncode,
        "interrupted": "KeyboardInterrupt" in run.stderr,
        "stderr": run.stderr[-600:],
    }
    for line in run.stdout.splitlines():
        tag, _, value = line.partition(" ")
        if tag in ("EVENTS", "CHILD", "RESULT"):
            tagged[tag] = json.loads(value)
    return tagged


def _each_generated(mode: str, events: list) -> list[dict]:
    from concurrent.futures import ThreadPoolExecutor

    workers = max(1, min(8, (os.cpu_count() or 2) // 2))
    with ThreadPoolExecutor(workers) as pool:
        return list(pool.map(lambda k: _generated(mode, k), range(len(events))))


def _served(seen: dict | None) -> bool:
    # Both calls served, every claim on this process's own helper (nothing
    # inline), published, nothing failed.
    return (
        seen is not None
        and seen["plan"] == "served"
        and seen["reserve"] == "served"
        and seen["on_own_helper"] is True
        and seen["published"] is True
        and seen["failed"] is False
    )


def _import_tail_events() -> list:
    events = _generated("list-a")["EVENTS"]
    assert events[0][2:] == ["<module>", "_start_helper()"], events
    assert events[-1][2] == "<module>" and "register_at_fork" in events[-1][3], events
    assert any(event[2] == "_start_helper" for event in events), events
    assert any(event[0].endswith("threads.py") for event in events), events
    return events


def test_a_fork_at_every_line_of_the_import_tail_leaves_child_and_parent_served():
    """(a) os.fork() at every line executed from the import's helper start
    to the end of the at-fork registrations (the module's tail,
    ``_start_helper`` and what it calls in this package). The child finishes
    the import, then its HEFT plan and reservation are served on its own
    helper, nothing inline, no ``SymbolTableNotReady``; the parent serves
    too. Among the cases: the r13 review's first schedule (a fork after the
    parent's helper started, before its hook was registered), which failed
    on r13."""

    events = _import_tail_events()
    assert any(
        event[2:] == ["<module>", 'if hasattr(os, "register_at_fork"):']
        for event in events
    ), events
    failures = []
    for k, (event, result) in enumerate(
        zip(events, _each_generated("run-a", events), strict=True)
    ):
        outcome = result.get("RESULT")
        if not (
            result["returncode"] == 0
            and outcome is not None
            and outcome["event"] == event
            and outcome["forked"] is True
            and outcome["child_exit"] == 0
            and _served(result.get("CHILD"))
            and _served(outcome["parent"])
        ):
            failures.append((k, event, result))
    assert not failures, f"{len(failures)} of {len(events)} forks failed: {failures}"


def test_a_ctrl_c_at_every_line_of_the_childs_fork_hook_leaves_the_child_served():
    """(b) A real SIGINT in a forked child at every line executed by
    pyAmpliCol's at-fork hook and the start it calls (in this package):
    CPython reports the hook's ``KeyboardInterrupt`` and returns from the
    fork; the child's HEFT plan and reservation are then served on its own
    helper, nothing inline, no ``SymbolTableNotReady``; the parent serves
    too. Among the cases: the r13 review's second schedule (the interrupt
    after the helper entry was created, before the thread's start), which
    failed on r13."""

    events = _generated("list-b")["EVENTS"]
    assert events[0][2] == "_after_fork_in_child", events
    assert any(event[0].endswith("threads.py") for event in events), events
    assert any(
        event[2] == "_start_helper" and event[3].startswith("thread = start_auxiliary(")
        for event in events
    ), events
    failures = []
    for k, (event, result) in enumerate(
        zip(events, _each_generated("run-b", events), strict=True)
    ):
        child, outcome = result.get("CHILD"), result.get("RESULT")
        if not (
            result["returncode"] == 0
            and result["interrupted"]
            and child is not None
            and child["event"] == event
            and _served(child)
            and outcome is not None
            and outcome["child_exit"] == 0
            and _served(outcome["parent"])
        ):
            failures.append((k, event, result))
    assert not failures, (
        f"{len(failures)} of {len(events)} interrupts failed: {failures}"
    )


def test_a_ctrl_c_at_every_line_of_the_import_tail_leaves_the_importer_served():
    """(a) for the importing process itself: a real SIGINT at every line of
    the same range ends the import with ``KeyboardInterrupt``; the process's
    HEFT plan and reservation (which import the allocator again) are then
    served on its helper, nothing inline."""

    events = _import_tail_events()
    failures = []
    for k, (event, result) in enumerate(
        zip(events, _each_generated("run-c", events), strict=True)
    ):
        outcome = result.get("RESULT")
        if not (
            result["returncode"] == 0
            and outcome is not None
            and outcome["event"] == event
            and outcome["interrupted"] is True
            and _served(outcome["importer"])
        ):
            failures.append((k, event, result))
    assert not failures, (
        f"{len(failures)} of {len(events)} interrupts failed: {failures}"
    )


# The mode is fixed when pyAmpliCol is imported (r12 review, item 3).
_LATE_LICENCE = """
import json, os, threading

import symbolica

symbolica.set_library_key = lambda key: None  # restricted mode at the import
from pyamplicol import reserve_symbols
from pyamplicol._internal.physics import reservation as r

seen = {"licensed_at_import": r._LICENSED[os.getpid()]}
symbolica.set_license_key(os.environ["PYAMPLICOL_LATE_LICENCE"])
seen["is_licensed_now"] = symbolica.is_licensed()
reserve_symbols()
seen["main"] = "served"
box = {}


def other():
    try:
        reserve_symbols()
        box["value"] = "served"
    except Exception as error:
        box["value"] = f"{type(error).__name__}: {error}"


thread = threading.Thread(target=other)
thread.start()
thread.join(120)
seen["second_thread"] = box.get("value", "hung")
print(json.dumps(seen))
"""


def test_a_licence_activated_after_the_import_is_named_in_the_refusal(tmp_path):
    """The r12 review's sequence: pyAmpliCol imported in restricted mode,
    then Symbolica's ``set_license_key`` succeeds and ``is_licensed()``
    answers true. The mode stays fixed (no switch in a live process): the
    first thread is served, a second thread is refused, and the refusal says
    a licence was activated after pyAmpliCol was imported and that the
    process must be restarted (or the key set before the import)."""

    key = os.environ.get("SYMBOLICA_LICENSE")
    if not key:
        pytest.skip("needs a Symbolica licence key to activate late")
    env = _unlicensed(tmp_path)
    env["PYAMPLICOL_LATE_LICENCE"] = key
    seen = _probe(_LATE_LICENCE, timeout=600, env=env)
    assert seen["licensed_at_import"] is False and seen["is_licensed_now"] is True
    assert seen["main"] == "served", seen
    message = seen["second_thread"]
    assert message.startswith("SymbolTableError: "), seen
    assert "activated in this process after pyAmpliCol was imported" in message
    assert "restart the process" in message, seen


def test_restricted_mode_text_never_recommends_the_spawn_start_method():
    """Restricted mode is one live process per permit (r12 review, item 2):
    neither the guide's restricted-mode text (from its first sentence to the
    end of its section) nor the restricted-mode refusals recommend the spawn
    start method (it is aborted by Symbolica while the first process lives);
    the remedy is a licence, or to let the first process end."""

    import inspect

    from pyamplicol._internal.physics import reservation

    guide = (ROOT / "docs" / "user" / "symbolica-and-licensing.md").read_text(
        encoding="utf-8"
    )
    start = guide.index("pyAmpliCol fixes its Symbolica mode when it is imported")
    text = guide[start : guide.index("\n## ", start)]
    assert "one live process uses Symbolica at a time" in text
    assert "spawn start method" not in text
    assert "spawn" not in inspect.getsource(reservation.refuse_other_thread)

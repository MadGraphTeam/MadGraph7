# SPDX-License-Identifier: 0BSD
"""The oracle of the complex-mass model domain: a request is refused exactly
when its value depends on what the refusal is about, row by row, on every
route.

``cms-five-flavour-massive-b`` (shipped loop_qcd_qed_sm_Gmu, restriction
with_b_mass, MB = 4.5, the complex-mass scheme at the physical widths):
with the guard switched off (this test only), every counterterm parameter of
the affected set (``model_domain.affected_parameters``) is perturbed, each
Laurent coefficient multiplied by 1 + 1e-3, in a saved copy of the compiled
model (the raw declarations the scalar front end lowers); a row's value
MOVES when a virtual Laurent coefficient of the perturbed model differs from
the genuine model's by more than 1e-10 relative. ``cms-model-helper`` (a
loop_sm copy declaring a helper B0F that multiplies the pole part of the top
field counterterm): the value moves when B0F's body is replaced by another
function. Asserted per row: refused == moves, the refusal the same in the dry
run, the generation and the live slice (``LoopSlice.massive_b_guard``, the
slice's own content). A served row's artifact loads and evaluates in the
Python runtime and in the native (Rust) runtime at the generation's MB, and
MB set to 4.7 there gives the value of a fresh generation at MB = 4.7; the
reviewer's rows are rows of it (g g > g g [QCD, QED] served; on the B0F
fixture u d~ > e+ ve [QCD] and u u~ > e- e+ [QCD] served).
A row whose bottom mass is adjustable at zero and whose content binds the
affected set is generated with MB fixed to zero and refuses MB = 4.5 at load
and when set, in both runtimes (``test_an_adjustable_zero_bottom_mass_...``).

Prints the table (row, value moves, refused). About an hour.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

pytestmark = pytest.mark.loop_nightly

ASSETS = Path(__file__).resolve().parents[2] / "src" / "pyamplicol" / "assets"
UFO = ASSETS / "models" / "ufo"
KEY = "cms-five-flavour-massive-b"
HELPER_KEY = "cms-model-helper"
PHYSICAL = {"WT": "0", "WZ": "2.49877", "WW": "2.09291", "WH": "0.00407468"}
ZERO_WIDTHS = {"WT": "0", "WZ": "0", "WW": "0", "WH": "0"}
FACTOR = "(1+1/1000)"
MOVES = 1e-10
SCALES = ["8315.0"]

# Massless 2 -> 2 (sqrt(s) = 1000).
MASSLESS = [
    ["500", "0", "0", "500"],
    ["500", "0", "0", "-500"],
    ["500", "0", "300", "400"],
    ["500", "0", "-300", "-400"],
]
# t t~ on shell at MT = 173.
TOPS = [
    ["180.91015625", "0", "0", "180.91015625"],
    ["180.91015625", "0", "0", "-180.91015625"],
    ["180.91015625", "0", "31.74609375", "42.328125"],
    ["180.91015625", "0", "-31.74609375", "-42.328125"],
]
# b b~ on shell at MB = 4.5 (E^2 - |p|^2 = 20.25 exactly).
BOTTOMS = [
    ["500.010125", "0", "0", "500.010125"],
    ["500.010125", "0", "0", "-500.010125"],
    ["500.010125", "0", "299.993925", "399.9919"],
    ["500.010125", "0", "-299.993925", "-399.9919"],
]
# u d~ > t b~: the first point of the udx_tbx_ew_mb reference (MT = 173,
# MB = 4.5).
TB = json.loads(
    (
        Path(__file__).resolve().parents[1]
        / "fixtures/loop/required/udx_tbx_ew_mb.json"
    ).read_text()
)["points"][0]

# u d~ > t b~ with a massless b (MT = 173, sqrt(s) = 1000).
TB_MASSLESS_B = [
    ["500", "0", "0", "500"],
    ["500", "0", "0", "-500"],
    ["514.9645", "0", "291.0213", "388.0284"],
    ["485.0355", "0", "-291.0213", "-388.0284"],
]

PROCESSES = {
    "gg_gg": ("g g > g g", MASSLESS),
    "uu_ee": ("u u~ > e+ e-", MASSLESS),
    "uu_tt": ("u u~ > t t~", TOPS),
    "gg_bb": ("g g > b b~", BOTTOMS),
    "ud_tb": ("u d~ > t b~", TB),
}
# (group, corrections, squared-order selection) -> its processes.
GROUPS = {
    "qcd": (("QCD",), None, tuple(PROCESSES)),
    "qed": (("QED",), None, tuple(PROCESSES)),
    "qcdqed": (("QCD", "QED"), None, tuple(PROCESSES)),
    # Order-selected sectors of the joint request: the QCD correction of the
    # electroweak Born (Born QED^2 x loop QCD^2 QED^2) and the electroweak
    # correction alone.
    "sector-qcd": (("QCD", "QED"), ("QCD^2==2", "QED^2==4"), ("ud_tb",)),
    "sector-qed": (("QCD", "QED"), ("QCD^2==0", "QED^2==6"), ("ud_tb",)),
    "sector-ee-qcd": (("QCD", "QED"), ("QCD^2==2",), ("uu_ee",)),
}

# B0F fixture (loop_sm): (name, process, point) with [QCD].
B0F_PROCESSES = {
    "ud_enu": ("u d~ > e+ ve", MASSLESS),
    "uu_ee": ("u u~ > e- e+", MASSLESS),
    "gg_tt": ("g g > t t~", TOPS),
}


def _card(
    path: Path,
    source,
    entries,
    corrections,
    *,
    fixed,
    restriction="with_b_mass",
    squared=None,
    declared=False,
    simplify=True,
    cache=None,
) -> Path:
    cache = cache or path.parent / "model-cache"
    orders = ", ".join(f'"{c}"' for c in corrections)
    lines = ", ".join(f'{{expression = "{e}", name = "{n}"}}' for n, e in entries)
    fixed_text = ", ".join(f'{k} = "{v}"' for k, v in fixed.items())
    restricted = "" if restriction is None else f'restriction = "{restriction}"\n'
    selection = (
        ""
        if squared is None
        else "squared_coupling_orders = " + json.dumps(list(squared)) + "\n"
    )
    scheme = '[loop.model.scheme]\nmass_scheme = "complex-mass"\n'
    if declared:
        scheme = f"""[loop.model]
loop_coupling_orders = [{orders}]
uv_complete = true
model_r2_complete = true
[loop.model.scheme]
dimensional_regularization = "HV"
external_states = "physical-four-dimensional"
gamma5 = "source-UFO-four-dimensional-prescription"
renormalization = "source-UFO mass-dependent decoupling"
mass_scheme = "complex-mass"
finite_restoration = "source-UFO-local-rules"
model_convention = "the source UFO's supplied QCD rules"
"""
    path.write_text(
        f"""
action = "generate"
[model]
source = "{source}"
{restricted}{"" if simplify else "simplify = false"}
cache_dir = "{cache}"
[process]
entries = [{lines}]
loop_coupling_orders = [{orders}]
coupling_order_policy = "minimal"
{selection}[loop]
r2_strategy = "model"
[loop.preparation]
fixed_parameters = {{{fixed_text}}}
{scheme}[generation]
output = "{path.parent / "out"}"
emit_api_bundle = false
[generation.validation]
post_build_validation = false
"""
    )
    return path


def _processes(entries):
    from pyamplicol.api import ProcessRequest, ProcessSet

    return ProcessSet(tuple(ProcessRequest.parse(e, name=n) for n, e in entries))


def _plan(card: Path, entries, model=None) -> tuple[str, ...]:
    from pyamplicol.api import Generator
    from pyamplicol.config import resolve_config

    generator = Generator(resolve_config(card))
    return generator.plan(_processes(entries), model=model).unsupported_features


def _generate(card: Path, entries, output: Path, model=None):
    """Generates; returns the refusal key, or None with ``output`` written."""

    from pyamplicol.api import Generator
    from pyamplicol.api.errors import GenerationError
    from pyamplicol.config import resolve_config

    try:
        Generator(resolve_config(card)).generate(
            _processes(entries), output, model=model
        )
    except GenerationError as error:
        assert not output.exists()
        return getattr(error, "key", None) or str(error)
    return None


def _values(runtime, point) -> list[complex]:
    result = runtime.evaluate([point], mu_r2=SCALES)
    ((born, virtual),) = zip(result.born_values, result.values, strict=True)
    return [complex(b) for b in born] + [
        complex(c) for laurent in virtual for c in laurent if c is not None
    ]


def _load(artifact: Path, name: str, **parameters):
    from pyamplicol import Runtime

    return Runtime.load(artifact, process=name, model_parameters=parameters or None)


def _moved(a: list[complex], b: list[complex]) -> bool:
    assert len(a) == len(b)
    return any(
        abs(x - y) > MOVES * max(abs(x), abs(y), 1e-300)
        for x, y in zip(a, b, strict=True)
    )


def _close(a, b, rel=1e-12):
    assert len(a) == len(b)
    for x, y in zip(a, b, strict=True):
        assert abs(x - y) <= rel * max(abs(x), abs(y), 1e-300), (x, y)


def _native(loop_native, artifact: Path, name: str, point, parameters):
    """The native (Rust) runtime, ``V2Runtime``, through
    ``evaluate_v2_artifact`` (no Python assembly); a refusal raises."""

    flat = [str(c) for momentum in point for c in momentum]
    ((values, failures),) = loop_native.evaluate_v2_artifact(
        str(artifact), [flat], list(SCALES), process=name, parameters=parameters
    )
    assert not failures, failures
    born, virtual = values
    return [complex(b) for b in born] + [
        complex(c) for laurent in virtual for c in laurent if c is not None
    ]


def _canonical(expression: str) -> str:
    """A process text as the slice request spells it (``G G > G G``),
    compared case-free."""

    return " ".join(expression.lower().split())


class _Spy:
    """The guard switch (tests only) and the live slices' own decisions."""

    def __init__(self, monkeypatch):
        from pyamplicol.loops.v2 import assemble

        self.patch = monkeypatch
        self.assemble = assemble
        self.live: dict[str, bool] = {}
        original = assemble.LoopSlice._generate.__func__
        spy = self

        def generate(cls, compiled, request, *args, **kwargs):
            found = original(cls, compiled, request, *args, **kwargs)
            key = _canonical(str(request.process))
            spy.live[key] = spy.live.get(key, False) or (
                found.massive_b_guard is not None
            )
            return found

        monkeypatch.setattr(assemble.LoopSlice, "_generate", classmethod(generate))

    def off(self):
        return self.patch.context()


def _guard_off(context, assemble):
    context.setattr(assemble, "request_model_domain", lambda *a, **k: None)


def _saved_models(tmp_path: Path, affected) -> tuple[Path, Path]:
    """Two saved copies of the compiled G_mu model (with_b_mass) with the
    shipped model's loop declaration (an edited copy is no shipped model):
    the genuine declarations, and the same with every Laurent coefficient
    of the affected counterterm parameters times 1 + 1e-3 in the raw
    declarations (``raw_loop_model``), nothing else changed."""

    from pyamplicol.loops.shipped_profiles import shipped_loop_profile
    from pyamplicol.models.loading import compile_model_source
    from pyamplicol.models.loop_declaration import with_loop_model_declaration

    compiled = compile_model_source(
        "loop_qcd_qed_sm_Gmu",
        restriction="with_b_mass",
        cache_dir=tmp_path / "model-cache",
    )
    profile = shipped_loop_profile(compiled.raw_loop_model)
    assert profile is not None
    declared = with_loop_model_declaration(compiled, profile.declaration)
    saved = Path(declared.write(tmp_path / "gmu.json"))
    payload = json.loads(saved.read_text())
    changed = 0
    for record in payload["raw_loop_model"]["collections"]["counterterm_parameters"]:
        if record["name"] not in affected:
            continue
        value = record["fields"]["value"]
        assert value["kind"] == "laurent", record["name"]
        value["terms"] = [[p, f"({text})*{FACTOR}"] for p, text in value["terms"]]
        changed += 1
    assert changed == len(affected)
    target = tmp_path / "gmu-perturbed.json"
    target.write_text(json.dumps(payload))
    return saved, target


def _row_table(rows):
    print("\n| row | value moves | refused | live slice | routes |")
    print("| --- | --- | --- | --- | --- |")
    for row in rows:
        live = {None: "n/a", True: "refuses", False: "serves"}[row["live"]]
        moves = {None: "n/a", True: "y", False: "n"}[row["moves"]]
        print(
            f"| {row['row']} | {moves} | "
            f"{'y' if row['refused'] else 'n'} | {live} | {row['routes']} |"
        )


@pytest.mark.parametrize("group", sorted(GROUPS))
def test_the_massive_b_refusal_is_the_value_moving_row_by_row(
    group, tmp_path, monkeypatch, loop_native
):
    from pyamplicol.loops.model_domain import affected_parameters
    from pyamplicol.models.loading import compile_model_source

    corrections, squared, names = GROUPS[group]
    compiled = compile_model_source(
        "loop_qcd_qed_sm_Gmu",
        restriction="with_b_mass",
        cache_dir=tmp_path / "model-cache",
    )
    affected = affected_parameters(compiled.raw_loop_model, "QCD")
    unperturbed, perturbed = _saved_models(tmp_path, affected)
    spy = _Spy(monkeypatch)

    def card(name, source, entries, **extra):
        root = tmp_path / name
        root.mkdir()
        return _card(
            root / "card.toml",
            source,
            entries,
            corrections,
            fixed=PHYSICAL,
            squared=squared,
            cache=tmp_path / "model-cache",
            **extra,
        )

    rows = []
    for name in names:
        expression, point = PROCESSES[name]
        one = [(name, expression)]
        label = f"{expression} [{', '.join(corrections)}]" + (
            "" if squared is None else f" {' '.join(squared)}"
        )
        # The genuine model, its saved copy and the perturbed copy, guard
        # off (this test only): the values.
        outputs = {}
        with spy.off() as context:
            _guard_off(context, spy.assemble)
            for kind, source, extra in (
                ("genuine", "loop_qcd_qed_sm_Gmu", {}),
                ("copied", unperturbed, {"restriction": None}),
                ("moved", perturbed, {"restriction": None}),
            ):
                output = tmp_path / f"{kind}-{name}"
                found = _generate(
                    card(f"{kind}-{name}-card", source, one, **extra), one, output
                )
                outputs[kind] = (output, found)
        live = spy.live.get(_canonical(expression))
        # The routes, guard on: the dry run, the generation.
        blockers = _plan(card(f"plan-{name}", "loop_qcd_qed_sm_Gmu", one), one)
        planned = blockers[0].split(":")[0] if blockers else None
        artifact = tmp_path / f"artifact-{name}"
        generated = _generate(
            card(f"on-{name}", "loop_qcd_qed_sm_Gmu", one), one, artifact
        )
        unrelated = outputs["genuine"][1]
        if unrelated is not None:
            # Not generated for another reason, the guard on or off (no
            # value to compare): reported with its key.
            assert {o[1] for o in outputs.values()} == {unrelated}, outputs
            assert generated in (unrelated, KEY), generated
            rows.append(
                {
                    "row": label,
                    "moves": None,
                    "refused": planned == KEY,
                    "live": None,
                    "routes": f"not generated with the guard off: {unrelated}",
                }
            )
            continue
        assert all(o[1] is None for o in outputs.values()), outputs
        before = _values(_load(outputs["genuine"][0], name), point)
        # The saved copy is the genuine model on another route.
        copy = _values(_load(outputs["copied"][0], name), point)
        _close(copy, before)
        moves = _moved(copy, _values(_load(outputs["moved"][0], name), point))
        assert planned == generated, (name, blockers, generated)
        assert planned in (None, KEY), blockers
        refused = planned is not None
        routes = "dry run, generation, live slice"
        assert live == refused, (name, spy.live)
        if not refused:
            # Served: the artifact loads at the generation's MB (4.5) in the
            # Python and the native runtime; MB = 4.7 set later gives a fresh
            # generation's value at MB = 4.7.
            runtime = _load(artifact, name)
            served = _values(runtime, point)
            _close(served, before)
            _close(_native(loop_native, artifact, name, point, {}), served)
            runtime.set_model_parameters({"MB": "4.7"})
            later = _values(runtime, point)
            fresh = tmp_path / f"fresh-{name}"
            (tmp_path / f"fresh-{name}-card").mkdir()
            fresh_card = _card(
                tmp_path / f"fresh-{name}-card" / "card.toml",
                "loop_qcd_qed_sm_Gmu",
                one,
                corrections,
                fixed={**PHYSICAL, "MB": "4.7"},
                squared=squared,
                cache=tmp_path / "model-cache",
            )
            assert _generate(fresh_card, one, fresh) is None
            _close(later, _values(_load(fresh, name), point))
            _close(_native(loop_native, artifact, name, point, {"MB": "4.7"}), later)
            routes += ", Runtime.load + set MB 4.7 (Python, native)"
        rows.append(
            {
                "row": label,
                "moves": moves,
                "refused": refused,
                "live": live,
                "routes": routes,
            }
        )
    _row_table(rows)
    for row in rows:
        if row["moves"] is not None:
            assert row["refused"] == row["moves"], row


def _b0f_copy(root: Path, name: str, body: str) -> Path:
    """loop_sm with a helper declared as B0F of value ``body`` multiplying
    the pole part of the top field counterterm tWcft_UV (the fixture of
    ``test_loop_cms_model_domain.py``)."""

    model = root / name
    shutil.copytree(UFO / "loop_sm", model)
    with (model / "function_library.py").open("a") as handle:
        handle.write(
            "\nB0F = Function(name = 'B0F',\n"
            "    arguments = ('P','A','B'),\n"
            f"    expression = {body!r})\n"
        )
    source = model / "CT_parameters.py"
    text = source.read_text()
    old = "value = {-1:'cond(MT,0.0,-((G**2)/(2.0*16.0*cmath.pi**2))*3.0*CF)',"
    assert text.count(old) == 1
    source.write_text(
        text.replace(
            old,
            "value = {-1:'cond(MT,0.0,-((G**2)/(2.0*16.0*cmath.pi**2))*3.0*CF"
            "*B0F(1,1,1))',",
        )
    )
    return model


def test_a_served_generation_builds_its_counterterm_program_once(tmp_path, monkeypatch):
    """The content the model domain is decided on is the slice's own: a
    served eligible generation (the strong sector of u d~ > t b~) builds one
    counterterm program for its preflight, its preparation and its slice,
    and two processes of one generation one each."""

    from pyamplicol.loops.v2.ct_closure import CountertermProgram

    built: list[str] = []
    original = CountertermProgram.build.__func__

    def build(cls, compiled, prepared, process, *args, **kwargs):
        built.append(_canonical(process))
        return original(cls, compiled, prepared, process, *args, **kwargs)

    monkeypatch.setattr(CountertermProgram, "build", classmethod(build))
    corrections, squared, _names = GROUPS["sector-qcd"]
    entries = [("tb", "u d~ > t b~"), ("cs", "c s~ > t b~")]
    card = _card(
        tmp_path / "card.toml",
        "loop_qcd_qed_sm_Gmu",
        entries,
        corrections,
        fixed=PHYSICAL,
        squared=squared,
    )
    assert _generate(card, entries, tmp_path / "artifact") is None
    assert sorted(built) == ["c s~ > t b~", "u d~ > t b~"]


def test_the_helper_refusal_is_the_value_moving_row_by_row(
    tmp_path, monkeypatch, loop_native
):
    """``cms-model-helper`` on the B0F fixture, [QCD] in the complex-mass
    scheme at zero widths: refused == the value moves when B0F's body is
    replaced (1 -> 2), row by row: u d~ > e+ ve and u u~ > e- e+ (the
    reviewer's rows: no top field counterterm) served, g g > t t~ refused."""

    from pyamplicol.api.models import _compiled_model_from_payload
    from pyamplicol.models.loading import compile_model_source

    genuine_model = _b0f_copy(tmp_path, "b0f", "1.0 + 0*(P + A + B)")
    replaced_model = _b0f_copy(tmp_path, "b0f2", "2.0 + 0*(P + A + B)")
    # The models compiled as the generation compiles them, as public handles
    # (the tree support check is deferred to the loop preparation).
    handles = {
        model: _compiled_model_from_payload(
            compile_model_source(
                str(model),
                restriction="default",
                cache_dir=tmp_path / "model-cache",
                require_supported=False,
            )
        )
        for model in (genuine_model, replaced_model)
    }
    entries = [(n, e) for n, (e, _point) in B0F_PROCESSES.items()]
    spy = _Spy(monkeypatch)

    def card(name, model, entries):
        root = tmp_path / name
        root.mkdir()
        return _card(
            root / "card.toml",
            model,
            entries,
            ("QCD",),
            fixed=ZERO_WIDTHS,
            restriction="default",
            declared=True,
            cache=tmp_path / "model-cache",
        )

    with spy.off() as context:
        _guard_off(context, spy.assemble)
        genuine, replaced = tmp_path / "genuine", tmp_path / "replaced"
        for model, output in ((genuine_model, genuine), (replaced_model, replaced)):
            card_ = card(output.name + "-card", model, entries)
            assert _generate(card_, entries, output, handles[model]) is None
    rows = []
    for name, expression in entries:
        point = B0F_PROCESSES[name][1]
        moves = _moved(
            _values(_load(genuine, name), point), _values(_load(replaced, name), point)
        )
        one = [(name, expression)]
        handle = handles[genuine_model]
        blockers = _plan(card(f"plan-{name}", genuine_model, one), one, handle)
        planned = blockers[0].split(":")[0] if blockers else None
        artifact = tmp_path / f"artifact-{name}"
        generated = _generate(
            card(f"on-{name}", genuine_model, one), one, artifact, handle
        )
        assert planned == generated, (name, blockers, generated)
        assert planned in (None, HELPER_KEY), blockers
        routes = "dry run, generation"
        if planned is None:
            runtime = _load(artifact, name)
            _close(
                _native(loop_native, artifact, name, point, {}), _values(runtime, point)
            )
            routes += ", Runtime.load (Python, native)"
        rows.append(
            {
                "row": f"B0F fixture {expression} [QCD]",
                "moves": moves,
                "refused": planned is not None,
                # The live slice is generated by the same preparation.
                "live": None,
                "routes": routes,
            }
        )
    _row_table(rows)
    assert {row["row"]: row["refused"] for row in rows} == {
        "B0F fixture u d~ > e+ ve [QCD]": False,
        "B0F fixture u u~ > e- e+ [QCD]": False,
        "B0F fixture g g > t t~ [QCD]": True,
    }
    for row in rows:
        assert row["refused"] == row["moves"], row


def test_an_adjustable_zero_bottom_mass_is_fixed_and_refused_in_both_runtimes(
    tmp_path, loop_native
):
    """u d~ > t b~ [QED] on loop_qcd_qed_sm_Gmu's default card compiled
    without simplification (MB = 0, an adjustable input) in the complex-mass
    scheme: its content binds the affected set, so generation fixes MB = 0;
    MB = 4.5 is then refused typed by the Python runtime at load and when
    set, and refused by the native runtime (its fixed-parameter refusal);
    MB = 0 is served."""

    from pyamplicol.models.loading import compile_model_source

    compiled = compile_model_source(
        "loop_qcd_qed_sm_Gmu",
        restriction="default",
        simplify=False,
        cache_dir=tmp_path / "model-cache",
    )
    assert compiled.parameter_defaults["MB"] == (0.0, 0.0)
    light = {name: "0" for name in ("MD", "MU", "MS", "MC", "Me", "MM", "MTA")}
    entries = [("ud_tb", "u d~ > t b~")]
    card = _card(
        tmp_path / "card.toml",
        "loop_qcd_qed_sm_Gmu",
        entries,
        ("QED",),
        fixed={**PHYSICAL, **light},
        restriction="default",
        simplify=False,
    )
    assert _plan(card, entries) == ()
    output = tmp_path / "out"
    assert _generate(card, entries, output) is None
    point = TB_MASSLESS_B
    with pytest.raises(ValueError) as at_load:
        _load(output, "ud_tb", MB="4.5")
    assert getattr(at_load.value, "key", None) == KEY, at_load.value
    runtime = _load(output, "ud_tb", MB="0")
    with pytest.raises(ValueError) as later:
        runtime.set_model_parameters({"MB": "4.5"})
    assert getattr(later.value, "key", None) == KEY, later.value
    with pytest.raises(ValueError) as native:
        _native(loop_native, output, "ud_tb", point, {"MB": "4.5"})
    assert "MB" in str(native.value), native.value
    _native(loop_native, output, "ud_tb", point, {"MB": "0"})


def _parity_module():
    """The SDK parity file's C client and helpers (its C source, compiler
    lookup, staged SDK and step runner)."""

    import importlib.util

    path = Path(__file__).resolve().parent / "test_loop_v2_sdk_parity.py"
    spec = importlib.util.spec_from_file_location("_cms_sdk_parity", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_c_abi_updates_follow_the_python_runtime(tmp_path):
    """The SDK's C ABI (open, then ``rusticol_virtual_update_parameters``)
    on the two kinds of new artifact: the reviewer's row g g > g g
    [QCD, QED] (shipped G_mu with_b_mass, MB = 4.5 adjustable) opens and,
    after MB is updated to 4.7, equals the Python runtime after
    ``set_model_parameters({"MB": "4.7"})``; u d~ > t b~ [QED] with MB
    adjustable at zero (default card, ``simplify = false``) refuses the
    update to MB = 4.5 and keeps its values."""

    import subprocess

    from pyamplicol.models.loading import compile_model_source

    parity = _parity_module()
    build = parity._staged_sdk()
    client = tmp_path / "client"
    source = tmp_path / "client.c"
    source.write_text(parity.CLIENT)
    subprocess.run(
        [
            parity._compiler("CC", "cc"),
            "-std=c11",
            "-O2",
            f"-I{parity.SDK / 'include'}",
            str(source),
            f"-L{build}",
            "-lrusticol_loop_sdk",
            f"-Wl,-rpath,{build}",
            "-o",
            str(client),
        ],
        check=True,
    )
    steps_root = tmp_path / "steps"
    steps_root.mkdir()

    def python_values(runtime, point):
        return parity._python_values(runtime, point, [float(s) for s in SCALES])

    # The reviewer's row, served with MB adjustable.
    compile_model_source(
        "loop_qcd_qed_sm_Gmu",
        restriction="with_b_mass",
        cache_dir=tmp_path / "model-cache",
    )
    entries = [("gg_gg", "g g > g g")]
    (tmp_path / "gg").mkdir()
    card = _card(
        tmp_path / "gg" / "card.toml",
        "loop_qcd_qed_sm_Gmu",
        entries,
        ("QCD", "QED"),
        fixed=PHYSICAL,
        cache=tmp_path / "model-cache",
    )
    served = tmp_path / "gg-artifact"
    assert _generate(card, entries, served) is None
    runtime = _load(served, "gg_gg")
    before = python_values(runtime, MASSLESS)
    runtime.set_model_parameters({"MB": "4.7"})
    after = python_values(runtime, MASSLESS)
    steps = parity._run_client(
        client,
        served,
        "gg_gg",
        MASSLESS,
        [float(s) for s in SCALES],
        ["-", parity._overrides({"MB": "4.7"})],
        steps_root,
    )
    assert steps[0][:2] == ["open", 0], steps[0]
    assert steps[1][:2] == ["update", 0], steps[1]
    for found, expected in ((steps[0][3], before), (steps[1][3], after)):
        for a, b in zip(found, expected, strict=True):
            _close(a, b)

    # MB adjustable at zero on a row whose content binds the affected set.
    compile_model_source(
        "loop_qcd_qed_sm_Gmu",
        restriction="default",
        simplify=False,
        cache_dir=tmp_path / "model-cache",
    )
    light = {name: "0" for name in ("MD", "MU", "MS", "MC", "Me", "MM", "MTA")}
    entries = [("ud_tb", "u d~ > t b~")]
    (tmp_path / "tb").mkdir()
    card = _card(
        tmp_path / "tb" / "card.toml",
        "loop_qcd_qed_sm_Gmu",
        entries,
        ("QED",),
        fixed={**PHYSICAL, **light},
        restriction="default",
        simplify=False,
        cache=tmp_path / "model-cache",
    )
    fixed = tmp_path / "tb-artifact"
    assert _generate(card, entries, fixed) is None
    expected = python_values(_load(fixed, "ud_tb", MB="0"), TB_MASSLESS_B)
    steps = parity._run_client(
        client,
        fixed,
        "ud_tb",
        TB_MASSLESS_B,
        [float(s) for s in SCALES],
        ["-", parity._overrides({"MB": "4.5"})],
        steps_root,
    )
    assert steps[0][:2] == ["open", 0], steps[0]
    assert steps[1][:2] == ["update", 1], steps[1]
    assert "MB" in steps[1][2], steps[1]
    for found in (steps[0][3], steps[1][3]):
        for a, b in zip(found, expected, strict=True):
            _close(a, b)

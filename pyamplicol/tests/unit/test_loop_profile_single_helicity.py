# SPDX-License-Identifier: 0BSD
"""``pyamplicol profile`` of one helicity selection on loop artifacts.

* ``--single-helicity`` picks one helicity configuration
  (``loop_profile.pick_helicity``): the highest mean share of the Born
  (loop-induced: of the virtual) at two probe flat points, structural zeros
  skipped, ties to the lowest index, refused below
  ``HELICITY_MINIMUM_SHARE``; it is exclusive with ``--helicity``.
* ``--helicity`` (a position, the values or an ID) is no longer ignored on
  loop artifacts: both the runtime timing and the stability run evaluate
  the selection, and the report records it (``helicity_selection``), its
  text header and setup lines name it.

The shipped self-test artifacts serve as inputs: e- e+ > e- e+ (Born-
interfered, ten structurally vanishing helicities) and g g > h
(loop-induced).
"""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.loop_fast

ASSETS = Path(__file__).resolve().parents[2] / "src" / "pyamplicol" / "assets"
EW = ASSETS / "selftest_virtual" / "ew" / "artifact"
LI = ASSETS / "selftest_virtual" / "li" / "artifact"


def _run(*arguments: str) -> tuple[int, str, str]:
    from pyamplicol.cli.main import run_cli

    stdout, stderr = io.StringIO(), io.StringIO()
    code = run_cli(list(arguments), stdout=stdout, stderr=stderr)
    return code, stdout.getvalue(), stderr.getvalue()


# ----------------------------------------------------------------- the pick


def test_the_pick_takes_the_largest_mean_share():
    from pyamplicol.loop_profile import pick_helicity

    # Point shares: (0.5, 0.25, 0.25) and (0.1, 0.6, 0.3): means 0.3, 0.425,
    # 0.275.
    index, share = pick_helicity([[2.0, 1.0, 1.0], [1.0, 6.0, 3.0]])
    assert index == 1
    assert share == pytest.approx(0.425)
    # Deterministic: the same weights, the same pick.
    assert pick_helicity([[2.0, 1.0, 1.0], [1.0, 6.0, 3.0]]) == (index, share)


def test_ties_go_to_the_lowest_index_and_zeros_are_skipped():
    from pyamplicol.loop_profile import pick_helicity

    assert pick_helicity([[0.0, 1.0, 1.0, 0.0]])[0] == 1
    # A structurally vanishing helicity is never picked, whatever its weight.
    assert pick_helicity([[5.0, 1.0, 2.0]], vanishing={0})[0] == 2
    # A point whose weights sum to zero (a failed probe point) is left out.
    index, share = pick_helicity([[0.0, 0.0], [1.0, 3.0]])
    assert (index, share) == (1, pytest.approx(0.75))


def test_a_pick_below_the_minimum_share_is_refused():
    from pyamplicol.api.errors import EvaluationError
    from pyamplicol.loop_profile import pick_helicity

    with pytest.raises(EvaluationError, match="--single-helicity found no"):
        pick_helicity([[0.0, 0.0], [0.0, 0.0]])
    with pytest.raises(EvaluationError, match="--helicity"):
        pick_helicity([[1.0, 1e-9]], vanishing={0})


# ------------------------------------------------------------ configuration


def test_single_helicity_is_exclusive_with_helicity_ids():
    from pyamplicol.config import BenchmarkConfig, ConfigurationError

    assert BenchmarkConfig().single_helicity is False
    assert BenchmarkConfig(single_helicity=True).single_helicity is True
    with pytest.raises(ConfigurationError, match="cannot be combined"):
        BenchmarkConfig(single_helicity=True, helicity_ids=("h0",))
    with pytest.raises(ConfigurationError, match="boolean"):
        BenchmarkConfig(single_helicity=1)  # type: ignore[arg-type]


def test_the_command_line_refuses_both_selections():
    code, _, stderr = _run(
        "profile", str(EW), "--single-helicity", "--helicity", "h0", "--progress", "off"
    )
    assert code != 0
    assert "cannot be combined" in stderr


def test_the_settings_key_and_history_follow_the_selection():
    from dataclasses import replace

    from pyamplicol.config import Action, BenchmarkConfig, RunConfig
    from pyamplicol.loop_profile import _selection_signature, _settings_key

    config = RunConfig(action=Action.BENCHMARK, benchmark=BenchmarkConfig())
    plain = _settings_key(config.benchmark, config)
    single = replace(config.benchmark, single_helicity=True)
    explicit = replace(config.benchmark, helicity_ids=("h1",))
    assert _selection_signature(config.benchmark, config) == ()
    assert _selection_signature(single, config)[0] == "single-helicity"
    keys = {
        plain,
        _settings_key(single, config),
        _settings_key(explicit, config),
    }
    assert len(keys) == 3


# --------------------------------------------------------- the selections


def test_explicit_helicities_accept_every_selector_form():
    from pyamplicol.api import Runtime
    from pyamplicol.api.errors import ConfigurationError
    from pyamplicol.loop_profile import explicit_helicities

    runtime = Runtime.load(EW)
    third = runtime.physics.helicities[3]
    values = ",".join(str(v) for v in third.values)
    for text in ("3", third.id, values, f"({values})"):
        selection = explicit_helicities(runtime, [text])
        assert selection.mode == "explicit"
        assert selection.ids == (third.id,)
        assert selection.values == (tuple(third.values),)
    with pytest.raises(ConfigurationError):
        explicit_helicities(runtime, ["h999"])
    with pytest.raises(ConfigurationError):
        explicit_helicities(runtime, ["999"])
    with pytest.raises(ConfigurationError):
        explicit_helicities(runtime, ["3", third.id])


@pytest.mark.parametrize("artifact", [EW, LI], ids=["born-interfered", "induced"])
def test_the_single_helicity_pick_is_deterministic(artifact):
    from pyamplicol.api import Runtime
    from pyamplicol.config import Action, RunConfig
    from pyamplicol.loop_profile import HELICITY_PROBE_POINTS, single_helicity

    runtime = Runtime.load(artifact)
    config = RunConfig(action=Action.BENCHMARK)
    first = single_helicity(runtime, artifact, config)
    assert single_helicity(runtime, artifact, config) == first
    physics = runtime.physics
    zeros = {h.id for h in physics.helicities if h.structural_zero}
    assert first.mode == "single-helicity"
    assert len(first.ids) == 1 and first.ids[0] not in zeros
    assert set(first.vanishing_rows) == zeros
    assert first.probe is not None
    assert first.probe["points"] == HELICITY_PROBE_POINTS
    assert 0.0 < float(first.share or 0.0) <= 1.0
    induced = runtime.contribution_kind == "loop-induced"
    assert ("virtual" in str(first.criterion)) is induced
    if not induced:
        # e- e+ > e- e+: ten configurations vanish (helicity conservation).
        assert len(zeros) == 10


# ----------------------------------------------------- the calls profiled


def _recording(monkeypatch):
    """Record the helicity options of every ``Runtime.evaluate`` call."""

    from pyamplicol.api import Runtime

    seen: list[object] = []
    original = Runtime.evaluate

    def evaluate(self, momenta, **options):
        seen.append(options.get("helicities"))
        return original(self, momenta, **options)

    monkeypatch.setattr(Runtime, "evaluate", evaluate)
    return seen


def test_the_runtime_timing_evaluates_the_selection(monkeypatch):
    """``benchmarking.profile_virtual`` (the runtime timing's worker body):
    every warm-up, timed and reference call evaluates the selection, and the
    stage split is the selection columns' (not all in ``rest``)."""

    from dataclasses import replace

    from pyamplicol.api import Runtime
    from pyamplicol.benchmarking import profile_virtual
    from pyamplicol.config import Action, BenchmarkConfig, RunConfig

    runtime = Runtime.load(EW)
    target = runtime.physics.helicities[5].id
    bench = replace(
        BenchmarkConfig(),
        helicity_ids=(target,),
        batch_size=4,
        minimum_samples=2,
        warmup_runs=1,
        target_runtime=0.05,
    )
    seen = _recording(monkeypatch)
    profile = profile_virtual(
        runtime,
        RunConfig(action=Action.BENCHMARK, benchmark=bench),
        artifact=EW,
        reduction="ninjars",
        optimistic=True,
        reference={"arithmetic": "double-double", "points": 2, "budget": 0.05},
    )
    assert seen and all(value == [target] for value in seen)
    assert profile.reference is not None
    stages = profile.stages
    assert sum(v for k, v in stages.items() if k != "rest") > 0.0


def test_the_stability_run_evaluates_the_selection(monkeypatch):
    """``profile --stability --helicity 5`` on one worker (in-process): its
    binary64 and reference calls all evaluate h5, and the report records
    the explicit selection (header, setup, JSON)."""

    from pyamplicol.api import Runtime

    target = Runtime.load(EW).physics.helicities[5].id
    seen = _recording(monkeypatch)
    code, stdout, stderr = _run(
        "profile",
        str(EW),
        "--stability",
        "--helicity",
        "5",
        "--stability-points",
        "5",
        "--n_core",
        "1",
        "--progress",
        "off",
        "--json",
    )
    assert code == 0, stderr
    report = json.loads(stdout)
    assert report["helicity_selection"]["mode"] == "explicit"
    assert report["helicity_selection"]["ids"] == [target]
    assert report["stability_setup"]["helicities"] == [target]
    assert seen and all(value == [target] for value in seen)


def test_single_helicity_profiles_runtime_and_stability(monkeypatch):
    """``profile --runtime --stability --single-helicity``: the pick, then
    both tables of that helicity; the text report names it."""

    code, stdout, stderr = _run(
        "profile",
        str(EW),
        "--runtime",
        "--stability",
        "--single-helicity",
        "--stability-points",
        "5",
        "--n_core",
        "1",
        "--batch-size",
        "4",
        "--minimum-samples",
        "1",
        "--warmup-runs",
        "1",
        "--target-runtime",
        "0.05",
        "--ground-truth",
        "none",
        "--progress",
        "off",
        "--json",
    )
    assert code == 0, stderr
    report = json.loads(stdout)
    selection = report["helicity_selection"]
    assert selection["mode"] == "single-helicity"
    assert len(selection["ids"]) == 1
    assert len(selection["vanishing_rows"]) == 10
    (picked,) = selection["ids"]
    assert report["stability_setup"]["helicities"] == [picked]
    assert f"helicity {picked} only" in report["runtime_setup"]
    assert report["runtime"]

    code, text, stderr = _run(
        "profile",
        str(LI),
        "--runtime",
        "--single-helicity",
        "--batch-size",
        "4",
        "--minimum-samples",
        "1",
        "--warmup-runs",
        "1",
        "--target-runtime",
        "0.05",
        "--ground-truth",
        "none",
        "--progress",
        "off",
    )
    assert code == 0, stderr
    assert "--single-helicity" in text and "of the virtual" in text


def test_the_report_omits_an_absent_selection():
    from pyamplicol.loop_profile import HelicitySelection, LoopProfileReport

    report = LoopProfileReport(
        "p", "a b > c d", "virtual", "ninjars", ("ninjars",), None, None, None, None
    )
    assert "helicity_selection" not in report.cli_json()
    selection = HelicitySelection("explicit", ("h2",), ((-1, 1),))
    chosen = LoopProfileReport(
        "p",
        "a b > c d",
        "virtual",
        "ninjars",
        ("ninjars",),
        None,
        None,
        None,
        None,
        helicity_selection=selection.record(),
    )
    assert chosen.cli_json()["helicity_selection"]["ids"] == ["h2"]
    assert selection.text() == "h2 (-1,+1), selected (--helicity)"

# SPDX-License-Identifier: 0BSD
"""What a one-loop [QCD] request leaves out is said (``loops.v2.qcd_subset``).

Where the Born trees of a squared-order sector join the coloured legs in more
than one way (u d > u d h at QCD = 0: a Z or a W between the quark lines), a
[QCD] request serves the loops of the model's QCD loop species only. The notice comes
once at generation and in the dry run, and for the stored artifact in
``inspect``, ``Runtime.inspect`` and ``check``; nothing else changes. No
notice for a pure-QCD process, a Born with one common partition (u b > d t), a
[QCD, QED] request or a tree request."""

from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from pyamplicol.loops.v2.qcd_subset import notice_text, stored_notice

NOTICE = (
    "u d > u d H, sector QCD^2 QED^6: a [QCD] request serves the loops of the "
    "model's QCD loop species (MadLoop's [virt=QCD] selection). The Born of this "
    "sector joins its quark lines in more than one way, so this is not the "
    "complete order-alpha_s correction. Completeness needs the electroweak "
    "particles in the loops as well: for the Standard Model, the joint [QCD, QED] "
    "correction of loop_qcd_qed_sm at full colour, selecting this squared order, "
    "where that request is admitted."
)
MARK = "not the complete order-alpha_s correction"


def _card(
    root: Path,
    expression: str,
    orders: str,
    *,
    source: str = "loop_sm",
    restriction: str | None = "no_b_mass",
    corrections: tuple[str, ...] | None = ("QCD",),
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    card = root / "card.toml"
    restricted = "" if restriction is None else f'restriction = "{restriction}"\n'
    loops = (
        ""
        if corrections is None
        else f"loop_coupling_orders = {json.dumps(list(corrections))}\n"
    )
    preparation = (
        ""
        if corrections is None
        else "[loop.preparation]\n"
        'fixed_parameters = { WT = "0", WZ = "0", WW = "0", WH = "0" }\n'
        '[color]\naccuracy = "full"\n'
    )
    card.write_text(
        f"""action = "generate"
[model]
source = "{source}"
{restricted}[process]
entries = [{{ expression = "{expression}", name = "p" }}]
{loops}coupling_order_policy = "explicit"
max_coupling_orders = {orders}
{preparation}[generation]
output = "artifact"
emit_api_bundle = false
[check]
points = 1
"""
    )
    return card


def _run(*arguments: str) -> tuple[int, str, str]:
    """``pyamplicol <arguments>``: exit code, stdout and stderr, with the
    wrapped lines of a notice joined."""

    from pyamplicol.cli.main import run_cli

    stdout, stderr = io.StringIO(), io.StringIO()
    code = run_cli([*arguments, "--progress", "off"], stdout=stdout, stderr=stderr)
    return code, stdout.getvalue(), " ".join(stderr.getvalue().split())


def _cells(text: str) -> str:
    """A table's text with its borders and wrapping removed."""

    return " ".join(text.replace("|", " ").split())


@pytest.mark.loop_fast
def test_the_notice_names_the_sectors_and_the_route():
    sector = (("QCD", 2), ("QED", 6))
    assert notice_text("u d > u d H", [sector]) == NOTICE
    two = notice_text("p", [sector, (("QCD", 4), ("QED", 4))])
    assert two.startswith("p, sectors QCD^2 QED^6, QCD^4 QED^4: a [QCD] request")
    assert "each of these sectors joins its quark lines" in two
    assert "selecting these squared orders, where that request is admitted." in two


@pytest.mark.loop_fast
@pytest.mark.parametrize(
    "record",
    [
        {"loop_orders": {"QCD": 4, "QED": 0}, "corrections": ["QCD"]},
        {"loop_orders": [{"QCD": 2, "QED": 3}], "corrections": ["QCD", "QED"]},
        {
            "loop_orders": {"QCD": 2, "QED": 3},
            "corrections": ["QCD"],
            "contribution": "loop-induced",
        },
    ],
)
def test_a_stored_request_that_cannot_be_concerned_reads_no_model(record):
    def model():
        raise AssertionError("the stored model is not read")

    assert stored_notice(record, "p", model) is None


@pytest.mark.loop_physics
def test_an_affected_request_says_so_at_generation_and_for_its_artifact(tmp_path):
    from pyamplicol.api import Generator, ProcessRequest, ProcessSet, Runtime
    from pyamplicol.api.services import check
    from pyamplicol.artifacts import inspect_artifact
    from pyamplicol.config import resolve_config
    from pyamplicol.reporting.checks import check_report_summary

    card = _card(tmp_path, "u d > u d h", "{ QCD = 0, QED = 3 }")
    code, _out, err = _run("generate", "--card", str(card))
    assert code == 0 and err.count(NOTICE) == 1 and err.count(MARK) == 1
    # The dry run takes the model the generation cached.
    plan = Generator(resolve_config(card)).plan(
        ProcessSet((ProcessRequest.parse("u d > u d h", name="p"),))
    )
    (row,) = plan.estimated_coverage["processes"]
    assert list(row["notices"]) == [NOTICE]
    code, _out, err = _run("generate", "--card", str(card), "--dry-run")
    assert code == 0 and err.count(NOTICE) == 1

    artifact = tmp_path / "artifact"
    runtime = Runtime.load(artifact)
    assert runtime.inspect()["notices"] == [NOTICE]
    (process,) = inspect_artifact(artifact).processes
    assert process.loop.notices == (NOTICE,)
    code, out, _err = _run("inspect", str(artifact))
    assert code == 0 and NOTICE in _cells(out)
    report = check(artifact, points=1)
    assert report.processes[0].notices == (NOTICE,)
    prettytable = pytest.importorskip("prettytable")
    text = check_report_summary(report, prettytable=prettytable, color=False)
    assert f"notice: {NOTICE}" in text


@pytest.mark.loop_physics
def test_a_born_with_one_partition_has_no_notice(tmp_path):
    from pyamplicol.api import Runtime
    from pyamplicol.api.services import check
    from pyamplicol.artifacts import inspect_artifact

    card = _card(tmp_path, "u b > d t", "{ QCD = 0, QED = 2 }")
    code, out, err = _run("generate", "--card", str(card))
    assert code == 0 and MARK not in out + err
    artifact = tmp_path / "artifact"
    assert "notices" not in Runtime.load(artifact).inspect()
    (process,) = inspect_artifact(artifact).processes
    assert process.loop.notices == ()
    report = check(artifact, points=1)
    assert report.passed and report.processes[0].notices == ()


@pytest.mark.loop_physics
@pytest.mark.parametrize(
    ("expression", "orders", "settings"),
    [
        ("u u~ > d d~", "{ QCD = 2, QED = 0 }", {}),
        (
            "u d > u d h",
            "{ QCD = 0, QED = 3 }",
            {
                "source": "loop_qcd_qed_sm",
                "restriction": "default",
                "corrections": ("QCD", "QED"),
            },
        ),
        (
            "u d > u d h",
            "{ QCD = 0, QED = 3 }",
            {"source": "built-in-sm", "restriction": None, "corrections": None},
        ),
    ],
    ids=["pure-qcd", "qcd-qed", "tree"],
)
def test_other_requests_have_no_notice(tmp_path, expression, orders, settings):
    from pyamplicol.api import ModelSource

    card = _card(tmp_path, expression, orders, **settings)
    # A dry run compiles no model: it takes the cached one.
    restriction = settings.get("restriction", "no_b_mass")
    if restriction is not None:
        ModelSource.from_path(
            settings.get("source", "loop_sm"), restriction=restriction
        ).compile()
    code, out, err = _run("generate", "--card", str(card), "--dry-run")
    assert code == 0, err
    assert MARK not in _cells(out) + err

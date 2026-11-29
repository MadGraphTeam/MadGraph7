# SPDX-License-Identifier: 0BSD
"""Human tables of ``pyamplicol check`` (``loops.v2.checks.CheckReport``)."""

from __future__ import annotations

from typing import Any

_VERDICT_COLOURS = {
    "pass": "GREEN",
    "fail": "RED",
    "undecided": "RED",
    "not applicable": "YELLOW",
    "no prediction": "YELLOW",
    "not run": "YELLOW",
    "inconclusive": "YELLOW",
    "vacuous": "YELLOW",
}
_STATUS_COLOURS = {
    "passed": "GREEN",
    "failed": "RED",
    "inconclusive": "YELLOW",
    "nothing checked": "YELLOW",
}


def _number(value: float | None) -> str:
    return "" if value is None else f"{value:.3g}"


def check_report_summary(report: Any, *, prettytable: Any, color: bool) -> str:
    """The header (what was checked and how, the tolerance K), one table per
    process (every row: check, subject, point, deciding carrier, the
    measured R over the scale that decided (physical P or term-relative T)
    with its R, P, E_P and T, the K it was judged with, the estimate E over
    that scale for information
    (``checks.CheckRow``), verdict, fallback or reason), its notices (what
    the request leaves out, ``loops.v2.qcd_subset``), a warning line per
    vacuous row (nothing to test) and the overall verdict with the exit
    code."""

    from .summary import _paint

    header = prettytable.PrettyTable(("field", "value"))
    header.title = _paint("pyAmpliCol check", "CYAN", enabled=color, bold=True)
    header.align = "l"
    header.max_width = 96
    header.add_rows(
        (
            ("source", f"{report.source} ({report.source_kind})"),
            (
                "points",
                f"{report.points} per process (seeds {report.seed} to "
                f"{report.seed + report.points - 1})",
            ),
            (
                "carriers",
                f"{report.precision}: " + " then ".join(report.carriers)
                if len(report.carriers) > 1
                else f"{report.precision}: {report.carriers[0]}",
            ),
            (
                "rule",
                "per row R < K P (R its residue, P its physical reference); a "
                "known-zero reference R < K T (T its term scale, term-relative); "
                "a tolerance, not a certificate"
                + (
                    ""
                    if getattr(report, "tolerance", None) is None
                    else f"; K = {report.tolerance:g}"
                ),
            ),
            ("seconds", f"{report.seconds:.3g}"),
        )
    )
    blocks = [header.get_string()]
    for process in report.processes:
        table = prettytable.PrettyTable(
            (
                "check",
                "subject",
                "point",
                "carrier",
                "R / scale",
                "R",
                "P",
                "E_P",
                "T",
                "scale",
                "K",
                "E / S (info)",
                "verdict",
                "fallback / reason",
            )
        )
        status = _paint(
            process.status,
            _STATUS_COLOURS.get(process.status),
            enabled=color,
            bold=True,
        )
        zeroed = (
            f", zeroed {', '.join(process.zeroed_widths)}"
            if process.zeroed_widths
            else ""
        )
        table.title = (
            f"{process.process}: {process.expression} ({process.contribution}; "
            f"widths {process.widths}{zeroed}; reduction {process.reduction}; "
            f"{process.seconds:.3g} s): {status}"
        )
        table.align = "l"
        table.max_width["fallback / reason"] = 56
        table.max_width["subject"] = 40
        for row in process.rows:
            verdict = _paint(
                row.verdict, _VERDICT_COLOURS.get(row.verdict), enabled=color
            )
            table.add_row(
                (
                    row.check,
                    row.subject,
                    "" if row.point is None else row.point,
                    f"{row.carrier} ({row.digits} digits)"
                    if row.digits
                    else row.carrier or "",
                    _number(row.deviation),
                    _number(getattr(row, "residue", None)),
                    _number(getattr(row, "physical", None)),
                    _number(getattr(row, "physical_error", None)),
                    _number(getattr(row, "terms", None)),
                    getattr(row, "scale_by", None) or "",
                    _number(getattr(row, "tolerance", None)),
                    _number(row.estimate),
                    verdict,
                    # An undecided row's reason holds both carriers' numbers.
                    row.reason
                    if row.verdict in ("undecided", "inconclusive")
                    else row.fallback or row.reason or "",
                )
            )
        blocks.append(table.get_string())
        for text in getattr(process, "notices", ()):
            blocks.append(_paint(f"notice: {text}", "YELLOW", enabled=color))
        for row in process.rows:
            if row.verdict == "vacuous":
                blocks.append(
                    _paint(
                        f"warning: {process.process}, {row.check} {row.subject}, "
                        f"point {row.point}: {row.reason}",
                        "YELLOW",
                        enabled=color,
                    )
                )
    verdict = {0: "PASSED", 1: "FAILED", 4: "INCONCLUSIVE"}.get(
        report.exit_code, "NOTHING CHECKED"
    )
    if getattr(report, "interrupted", False):
        done = sum(
            row.verdict not in ("not run",)
            for process in report.processes
            for row in process.rows
        )
        blocks.append(
            _paint(
                f"check interrupted (Ctrl-C): {done} test row(s) completed, the "
                "rest not run (exit code 130)",
                "YELLOW",
                enabled=color,
                bold=True,
            )
        )
        return "\n\n".join(blocks)
    blocks.append(
        _paint(
            f"check {verdict} (exit code {report.exit_code})",
            "GREEN" if report.exit_code == 0 else "RED",
            enabled=color,
            bold=True,
        )
    )
    return "\n\n".join(blocks)


__all__ = ["check_report_summary"]

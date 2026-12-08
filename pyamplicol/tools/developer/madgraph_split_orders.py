#!/usr/bin/env python3
# SPDX-License-Identifier: 0BSD
"""Squared coupling-order references from MadGraph standalone ``split orders``.

MadGraph exports per-squared-order Born matrix elements
(``SMATRIX_SPLITORDERS``) when a process carries squared-order constraints.
This tool generates one standalone output per process, links a small driver
that reads fixed momenta, and records ``ANS(0:NSQSO)`` with the squared-order
labels of the generated ``SQSPLITORDERS`` table. MadGraph's inverse label
getter reads a misspelled COMMON in v3.7, so labels come from the table.

Example::

    python tools/developer/madgraph_split_orders.py \\
        --madgraph "$WORKSPACE/reference/sources/MG5_aMC_v3_7_0" \\
        --points points.json --work split-orders --output references.json \\
        --process "u u~ > d d~" --process "g g > t t~"

``points.json`` maps each process to a list of points, each a list of
``[E, px, py, pz]`` momenta in MadGraph's leg order; ``--work`` receives one
MadGraph standalone output per process. ``--orders`` names the coupling orders
to split by (default ``QCD,QED``; ``QCD,QED,HIG`` for the ``heft`` model), and
``--set-param BLOCK:ID=VALUE`` overrides an entry of the generated
``param_card.dat`` before the evaluation (to match another model's inputs).
T-channel widths are kept (``zerowidth_tchannel False``) so propagators match
a fixed-width recursion.

Inputs are never written: each run works in a fresh directory of its own
under ``--work`` (the MadGraph command file, every process directory, copies
of the model and of the points), and MadGraph sees only the copies. The writes
outside it are ``--output`` (with a lock file beside it), which must not be,
or lie inside, a directory or file the inputs reach (symbolic links
followed, as the model copy follows them); an existing ``--output`` must be
a fixture of this tool's kind, of which only the entries of the given
processes are replaced (every other key is kept; a later run wins), under
an exclusive lock that re-reads it, atomically. ``--model`` is resolved as
MadGraph resolves it (a directory, or a name of the installation's
``models/``, with an optional ``-restriction`` suffix) and only a copy of the
resolved directory is loaded; MadGraph's ``set`` commands are issued with
``--no_save`` and no bytecode is written, so the installation is not
written either.

Colour-flow amplitudes ``JAMP`` are zeroed before MadGraph assigns them:
MadGraph 3.7 leaves the entries no diagram feeds unset (u u~ > d d~ s s~).

``--colour lc`` records pyAmpliCol's leading colour instead: the diagonal of
MadGraph's colour matrix, off-diagonal entries set to zero. That is the
colour-flow leading colour only where MadGraph's colour basis is the colour-flow
basis, products of Kronecker deltas ``T(i,j)``, so it is refused for processes
with external gluons.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Iterable, Sequence
from pathlib import Path

_SPLIT_ORDER_NAMES = ("QCD", "QED")
_DATA_RE = re.compile(r"DATA \(SQSPLITORDERS\(\s*(\d+),I\),I=\s*1,\s*\d+\) /([^/]*)/")
# One packed colour-matrix row and the basis element it belongs to.
_CF_RE = re.compile(
    r"(DATA \(CF\(I\),I=\s*\d+,\s*\d+\) /)([^/]*)(/\n)((?:C\s+-?\d.*\n)+)"
)
_DELTA_RE = re.compile(r"T\(\d+,\d+\)")
# The declaration of the colour-flow amplitudes and the first statement that
# assigns one of them, in each MATRIX routine.
_JAMP_RE = re.compile(
    r"(COMPLEX\*16 JAMP\(NCOLOR,NAMPSO\)\n.*?\n)(      (?:TMP_)?JAMP\()", re.S
)
_DRIVER = """      PROGRAM PYAMPLICOL_SPLIT_ORDERS
      IMPLICIT NONE
      INCLUDE 'nexternal.inc'
      INTEGER NSQSO, NPOINTS, I, J, K
      REAL*8 P(0:3,NEXTERNAL), ANS(0:999)
      CALL SETPARA('../../Cards/param_card.dat')
      CALL GET_NSQSO_BORN(NSQSO)
      OPEN(10, FILE='pyamplicol_momenta.dat', STATUS='OLD')
      READ(10,*) NPOINTS
      DO K=1,NPOINTS
        DO I=1,NEXTERNAL
          READ(10,*) (P(J,I),J=0,3)
        ENDDO
        CALL SMATRIX_SPLITORDERS(P,ANS)
        WRITE(*,'(A,1000ES26.17E3)') 'PYAMPLICOL_MG_ORDERS ',
     $   (ANS(J),J=0,NSQSO)
      ENDDO
      END
"""


def _run(args: list[str], cwd: Path) -> str:
    # No bytecode written into the MadGraph installation or the model.
    environment = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
    result = subprocess.run(
        args, cwd=cwd, capture_output=True, text=True, env=environment
    )
    if result.returncode != 0:
        raise SystemExit(
            f"command failed ({result.returncode}): {' '.join(args)}\n"
            f"{result.stdout[-4000:]}\n{result.stderr[-4000:]}"
        )
    return result.stdout


def _generate(
    madgraph: Path,
    model: str,
    process: str,
    output: Path,
    names: tuple[str, ...] = _SPLIT_ORDER_NAMES,
) -> Path:
    constraints = " ".join(f"{name}^2<=99" for name in names)
    # MadGraph writes into its working directory (output.parent) and copies
    # nsqso_born.inc into the directory above it: both lie inside the run's
    # own directory, which holds output.parent (``_MADGRAPH_DIRECTORY``).
    output.parent.mkdir(parents=True, exist_ok=True)
    card = output.with_suffix(".mg5")
    card.write_text(
        "\n".join(
            (
                # --no_save: the installation's input/mg5_configuration.txt
                # is not rewritten.
                "set automatic_html_opening False --no_save",
                "set auto_update 0 --no_save",
                "set zerowidth_tchannel False --no_save",
                f"import model {model}",
                f"generate {process} {constraints}",
                f"output standalone {output} -f",
                "",
            )
        )
    )
    _run(["python3", str(madgraph / "bin" / "mg5_aMC"), str(card)], output.parent)
    (subprocess_dir,) = sorted((output / "SubProcesses").glob("P*_*"))
    return subprocess_dir


def _set_parameters(card: Path, settings: list[str]) -> None:
    """Override ``BLOCK:ID=VALUE`` entries (``DECAY:ID=VALUE`` for a width)."""

    if not settings:
        return
    lines = card.read_text().splitlines()
    for setting in settings:
        key, value = setting.split("=", 1)
        block, ident = key.split(":", 1)
        block = block.strip().upper()
        found = False
        current = None
        for index, line in enumerate(lines):
            words = line.split()
            if not words or line.lstrip().startswith("#"):
                continue
            if words[0].upper() == "BLOCK":
                current = words[1].upper()
                continue
            if block == "DECAY" and words[0].upper() == "DECAY" and words[1] == ident:
                lines[index] = f"DECAY {ident} {float(value):.10e}"
                found = True
            elif current == block and words[0] == ident:
                lines[index] = f"    {ident} {float(value):.10e} # {block}:{ident}"
                found = True
        if not found:
            raise SystemExit(f"param_card entry {setting!r} not found")
    card.write_text("\n".join(lines) + "\n")


def _split_order_names(matrix: str) -> tuple[str, ...] | None:
    """The coupling-order names of MadGraph's split-order columns, from the
    comment MadGraph writes above the split-order tables."""

    match = re.search(r"^C\s+\[((?:'\w+'(?:,\s*)?)+)\]\s*$", matrix, re.M)
    if match is None:
        return None
    return tuple(re.findall(r"'(\w+)'", match.group(1)))


def _squared_orders(
    matrix: str, names: tuple[str, ...] = _SPLIT_ORDER_NAMES
) -> list[dict[str, int]]:
    recorded = _split_order_names(matrix)
    if recorded is not None and recorded != names:
        raise SystemExit(
            f"MadGraph's split-order columns are {list(recorded)}, not {list(names)}; "
            "pass them with --orders"
        )
    rows = {
        int(index): [int(value) for value in values.split(",")]
        for index, values in _DATA_RE.findall(matrix)
    }
    if not rows or sorted(rows) != list(range(1, len(rows) + 1)):
        raise SystemExit("MadGraph split-order table is missing or not dense")
    return [
        dict(zip(names, rows[index], strict=True)) for index in range(1, len(rows) + 1)
    ]


def _zero_colour_amplitudes(matrix: str) -> str:
    """Zero ``JAMP`` before it is assigned.

    MadGraph 3.7 skips the assignment of colour-flow amplitudes that no
    diagram of an amplitude order feeds (u u~ > d d~ s s~ leaves three entries
    of the pure-electroweak order unset), so they would hold whatever the
    stack held and the squared orders would differ between identical runs.
    """

    matrix, count = _JAMP_RE.subn(r"\1      JAMP(:,:) = (0D0,0D0)\n\2", matrix)
    if count == 0:
        raise SystemExit("MadGraph colour-flow amplitudes JAMP not found")
    return matrix


def _leading_colour(matrix: str) -> str:
    """Keep the diagonal of the packed colour matrix (one DATA row per basis
    element: diagonal entry first, then the doubled off-diagonal entries)."""

    rows = _CF_RE.findall(matrix)
    if not rows:
        raise SystemExit("MadGraph colour matrix not found")
    for _head, _values, _end, basis in rows:
        for line in basis.splitlines():
            factors = line[1:].split()[1:]
            if not factors or not all(_DELTA_RE.fullmatch(f) for f in factors):
                raise SystemExit(
                    "leading colour needs a basis of Kronecker deltas, got "
                    + line.strip()
                )

    def diagonal(match: re.Match[str]) -> str:
        values = match.group(2).split(",")
        kept = [values[0]] + [re.sub(r"-?\d+", "0", value) for value in values[1:]]
        return match.group(1) + ",".join(kept) + match.group(3) + match.group(4)

    return _CF_RE.sub(diagonal, matrix)


def _evaluate(
    subprocess_dir: Path, points: list[list[list[float]]]
) -> list[list[float]]:
    (subprocess_dir / "pyamplicol_split_orders.f").write_text(_DRIVER)
    momenta = [str(len(points))]
    momenta.extend(
        " ".join(repr(float(value)) for value in momentum)
        for point in points
        for momentum in point
    )
    (subprocess_dir / "pyamplicol_momenta.dat").write_text("\n".join(momenta) + "\n")
    _run(["make", "matrix.o"], subprocess_dir)
    _run(
        [
            "gfortran",
            "-O2",
            "-o",
            "pyamplicol_split_orders",
            "pyamplicol_split_orders.f",
            "matrix.o",
            "-L../../lib",
            "-ldhelas",
            "-lmodel",
        ],
        subprocess_dir,
    )
    stdout = _run(["./pyamplicol_split_orders"], subprocess_dir)
    rows = [
        [float(value) for value in line.split()[1:]]
        for line in stdout.splitlines()
        if line.startswith("PYAMPLICOL_MG_ORDERS")
    ]
    if len(rows) != len(points):
        raise SystemExit("MadGraph driver did not evaluate every point")
    return rows


_KIND = "pyamplicol-madgraph-split-orders-v1"
# The sub-directory of a run's own directory that MadGraph works in.
_MADGRAPH_DIRECTORY = "madgraph"
_ENTRY_KEYS = ("process", "squared_orders", "points", "total", "partials")
_RUN_KEYS = ("madgraph", "model", "parameters", "colour", "zerowidth_tchannel")


def overlapping(first: Path, second: Path) -> bool:
    """Whether two paths are the same directory or one lies inside the
    other, by their resolved real paths."""

    first, second = first.resolve(), second.resolve()
    return first == second or first in second.parents or second in first.parents


def protected_paths(inputs: Iterable[Path]) -> tuple[set[Path], set[Path]]:
    """The real paths of every directory and file the inputs reach, by the
    walk ``shutil.copytree`` makes (symbolic links followed)."""

    directories: set[Path] = set()
    files: set[Path] = set()

    def walk(path: Path) -> None:
        real = path.resolve()
        if path.is_dir():
            if real in directories:
                return
            directories.add(real)
            for child in path.iterdir():
                walk(child)
        elif path.exists():
            files.add(real)

    for source in inputs:
        walk(Path(source))
    return directories, files


def _inside(path: Path, directories: Iterable[Path]) -> Path | None:
    for directory in directories:
        if path == directory or directory in path.parents:
            return directory
    return None


def fresh_directory(work: Path, prefix: str, inputs: Iterable[Path]) -> Path:
    """A new directory under ``work`` for everything a run generates. A work
    directory that is, or lies inside, a directory an input reaches is
    refused first: the run would write into the input."""

    work = work.resolve()
    directories, _files = protected_paths(inputs)
    reached = _inside(work, directories)
    if reached is not None:
        raise SystemExit(
            f"--work {work} is (or lies inside) {reached}, which an input reaches; "
            "give a work directory outside it"
        )
    work.mkdir(parents=True, exist_ok=True)
    return Path(tempfile.mkdtemp(prefix=prefix, dir=work)).resolve()


def checked_output(output: Path, inputs: Sequence[Path]) -> Path:
    """The resolved output path, refused when it is, or lies inside, a
    directory or file an input reaches (the walk the model copy makes), or is
    the same file as one."""

    resolved = output.resolve()
    directories, files = protected_paths(inputs)
    reached = _inside(resolved, directories)
    if reached is not None or resolved in files:
        raise SystemExit(
            f"--output {output} is (or lies inside) {reached or resolved}, "
            "which an input reaches"
        )
    if resolved.exists():
        for path in files:
            if os.path.samefile(resolved, path):
                raise SystemExit(f"--output {output} is the input file {path}")
    return resolved


def existing_fixture(
    output: Path, kind: str, entry_keys: Sequence[str]
) -> dict[str, object] | None:
    """The fixture at ``output`` when it exists, refused unless it is one of
    ``kind`` whose every entry has ``entry_keys``."""

    if not output.exists():
        return None
    try:
        payload = json.loads(output.read_text())
    except (OSError, ValueError) as error:
        raise SystemExit(f"--output {output} is not a JSON fixture: {error}") from error
    entries = payload.get("processes") if isinstance(payload, dict) else None
    if (
        not isinstance(payload, dict)
        or payload.get("kind") != kind
        or not isinstance(entries, list)
        or not all(
            isinstance(entry, dict) and set(entry_keys) <= set(entry)
            for entry in entries
        )
    ):
        raise SystemExit(
            f"--output {output} is not a {kind} fixture; refusing to change it"
        )
    return payload


def replace_entries(
    entries: list[dict[str, object]],
    new: Sequence[dict[str, object]],
    identity,
    written_keys: Sequence[str],
    output: Path,
) -> list[dict[str, object]]:
    """``entries`` with each entry of the same identity as one of ``new``
    replaced (the later run wins), the others kept in order; refused when a
    replaced entry holds keys this tool does not write (they would be
    dropped)."""

    replacing = {identity(entry): entry for entry in new}
    for entry in entries:
        extra = set(entry) - set(written_keys)
        if identity(entry) in replacing and extra:
            raise SystemExit(
                f"--output {output}: the entry {identity(entry)!r} holds keys this "
                f"tool does not write ({sorted(extra)}); refusing to drop them"
            )
    kept = [entry for entry in entries if identity(entry) not in replacing]
    return kept + list(new)


def write_atomically(output: Path, text: str) -> None:
    """Write ``text`` to ``output`` through a temporary file in its directory."""

    output.parent.mkdir(parents=True, exist_ok=True)
    descriptor, temporary = tempfile.mkstemp(
        prefix=f".{output.name}.", dir=output.parent
    )
    try:
        with os.fdopen(descriptor, "w") as handle:
            handle.write(text)
        os.replace(temporary, output)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def update_fixture(
    output: Path,
    kind: str,
    entry_keys: Sequence[str],
    written_keys: Sequence[str],
    identity,
    entries: Sequence[dict[str, object]],
    new_payload,
    check=None,
) -> None:
    """The final step, serialized by an exclusive lock beside ``output``
    (held only here): read the output again, validate it again (kind,
    shape, ``check`` of its settings), merge ``entries`` into what is there
    now, and replace it atomically. A fresh file is ``new_payload()``."""

    output.parent.mkdir(parents=True, exist_ok=True)
    lock = output.parent / f".{output.name}.lock"
    # O_NOFOLLOW: a lock path planted as a symbolic link is not opened.
    descriptor = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o644)
    try:
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        existing = existing_fixture(output, kind, entry_keys)
        if existing is None:
            payload = new_payload()
        else:
            if check is not None:
                check(existing)
            payload = dict(existing)
            payload["processes"] = replace_entries(
                existing["processes"],  # type: ignore[arg-type]
                entries,
                identity,
                written_keys,
                output,
            )
        write_atomically(output, json.dumps(payload, indent=1) + "\n")
    finally:
        os.close(descriptor)


def resolved_model(model: str, madgraph: Path) -> tuple[Path, str]:
    """The model directory and restriction suffix MadGraph's ``import model``
    gives ``model``: a directory, or a name in the installation's
    ``models/``; otherwise the text after the last ``-`` is a restriction
    (``restrict_<name>.dat``) of the model the text before it names."""

    def directory(name: str) -> Path | None:
        if Path(name).is_dir():
            return Path(name)
        installed = madgraph / "models" / name
        return installed if installed.is_dir() else None

    found = directory(model)
    if found is not None:
        return found, ""
    if "-" in model:
        base, restriction = model.rsplit("-", 1)
        found = directory(base)
        if found is not None:
            return found, f"-{restriction}"
    raise SystemExit(
        f"--model {model!r} is neither a model directory nor a model of "
        f"{madgraph / 'models'} (with a -restriction suffix)"
    )


def copied_model(model: str, private: Path, madgraph: Path) -> str:
    """A copy of the model directory MadGraph would load inside ``private``,
    with the same restriction suffix: MadGraph writes its model cache into
    the copy."""

    source, restriction = resolved_model(model, madgraph)
    copy = private / "model" / source.resolve().name
    shutil.copytree(source, copy)
    return f"{copy}{restriction}"


def _references(options, names, model: str, private: Path, points) -> list:
    references = []
    for index, process in enumerate(options.process):
        output = private / _MADGRAPH_DIRECTORY / f"process-{index}"
        subprocess_dir = _generate(
            options.madgraph.resolve(), model, process, output, names
        )
        _set_parameters(output / "Cards" / "param_card.dat", options.set_param)
        matrix = subprocess_dir / "matrix.f"
        source = matrix.read_text()
        orders = _squared_orders(source, names)
        source = _zero_colour_amplitudes(source)
        if options.colour == "lc":
            source = _leading_colour(source)
        matrix.write_text(source)
        values = _evaluate(subprocess_dir, points[process])
        if any(len(row) != len(orders) + 1 for row in values):
            raise SystemExit("MadGraph split-order output has the wrong width")
        references.append(
            {
                "process": process,
                "squared_orders": orders,
                "points": points[process],
                "total": [row[0] for row in values],
                "partials": [row[1:] for row in values],
            }
        )
    return references


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--madgraph", type=Path, required=True)
    parser.add_argument("--model", default="sm")
    parser.add_argument("--points", type=Path, required=True)
    parser.add_argument("--process", action="append", required=True)
    parser.add_argument("--work", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--colour", choices=("full", "lc"), default="full")
    parser.add_argument(
        "--orders",
        default=",".join(_SPLIT_ORDER_NAMES),
        help="comma-separated coupling-order names of the model, in the order of "
        "MadGraph's split-order table columns (default: QCD,QED)",
    )
    parser.add_argument("--set-param", action="append", default=[])
    options = parser.parse_args(argv)
    names = tuple(name.strip() for name in options.orders.split(",") if name.strip())
    madgraph = options.madgraph.resolve()
    model_directory, _restriction = resolved_model(options.model, madgraph)
    inputs = [options.points, model_directory]
    run = {
        "madgraph": options.madgraph.name,
        "model": options.model,
        "parameters": options.set_param,
        "colour": options.colour,
        "zerowidth_tchannel": False,
    }

    def check(existing) -> None:
        differing = [key for key in _RUN_KEYS if existing.get(key) != run[key]]
        if differing:
            raise SystemExit(
                f"--output {output} was made with other {differing}; refusing to mix"
            )

    # Every check before anything is written (and again under the lock).
    output = checked_output(options.output, inputs)
    existing = existing_fixture(output, _KIND, _ENTRY_KEYS)
    if existing is not None:
        check(existing)
    private = fresh_directory(options.work, "split-orders-", inputs)
    points_copy = private / "points.json"
    shutil.copyfile(options.points, points_copy)
    points = json.loads(points_copy.read_text())
    references = _references(
        options, names, copied_model(options.model, private, madgraph), private, points
    )
    update_fixture(
        output,
        _KIND,
        _ENTRY_KEYS,
        _ENTRY_KEYS,
        lambda entry: entry["process"],
        references,
        lambda: {"kind": _KIND, **run, "processes": references},
        check,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

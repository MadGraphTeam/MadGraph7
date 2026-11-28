#!/usr/bin/env python3
# SPDX-License-Identifier: 0BSD
"""Colour dipoles <T_i.T_j>/<M|M> from MadGraph's colour-flow amplitudes.

The reference of ``tests/fixtures/tree/madgraph-heft-line-trace-dipoles.json``.
MadGraph standalone writes its colour-flow amplitudes ``JAMP`` (per helicity,
summed over the amplitude split orders) to a file; this tool contracts them
with explicit SU(3) matrices in MadGraph's own colour basis (``T(a..,i,j) =
(t^a ...)_{ij}``, ``Tr(a..) = tr(t^a ...)``, ``t = lambda/2``). No amplitude
or colour algebra of pyAmpliCol is involved. Checks: the explicit metric
equals MadGraph's ``CF/DENOM``, and every basis tensor conserves colour.
Ratios are at full colour, ``i <= j``, all outgoing physical charges
(``T`` on a quark, ``-T^T`` on an antiquark, ``-i f`` on a gluon), and the
Born is MadGraph's own value at the point.

Example (``$HEFT``: the ``heft`` model of UFOmodeldb,
https://github.com/mg5amcnlo/UFOmodeldb, ``heft.tgz`` unpacked; a copy in
``--work`` gets its HIG expansion order raised to 99; the parameters of
``built-in-sm-heft``, the pseudoscalar ``h1`` decoupled)::

    python tools/developer/madgraph_colour_dipoles.py \\
        --madgraph "$MADGRAPH" --model "$HEFT" --raise-expansion-order HIG=99 \\
        --process "g g > u u~ d d~ QCD=0 QED=3 HIG=1 HIW=0" \\
        --name "g g > u u~ d d~" --orders-json '{"QCD": 0, "QED": 3, "HIG": 1}' \\
        --points-fixture "$F/madgraph-split-orders-heft-lines-beside-trace.json" \\
        --work dipoles-work \\
        --output "$F/madgraph-heft-line-trace-dipoles.json" \\
        $(python tools/developer/madgraph_colour_dipoles.py --builtin-heft-parameters)

with ``F=tests/fixtures/tree``.

``--output`` is updated in place: the entry of the same process and orders is
replaced, the others (and every other key of the file) are kept, atomically;
an existing ``--output`` that is not a fixture of this tool's kind is refused.
Each call works in a fresh directory of its own under ``--work`` (the
MadGraph command file and output, a copy of the model) and writes nothing
else but ``--output``, which must not be an input or lie inside one.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import madgraph_split_orders as mg

# The parameters of built-in-sm-heft in the param_card of MadGraph's heft,
# and the pseudoscalar h1 (absent from built-in-sm-heft) decoupled.
BUILTIN_HEFT_PARAMETERS = (
    "MASS:6=173",
    "YUKAWA:6=173",
    "YUKAWA:5=4.7",
    "MASS:5=4.7",
    "MASS:23=91.188",
    "SMINPUTS:1=132.507",
    "SMINPUTS:2=1.16639e-05",
    "SMINPUTS:3=0.118",
    "DECAY:6=1.4915",
    "DECAY:25=0.00638233934",
    "MASS:25=125",
    "MASS:9000006=1e9",
)
_KIND = "pyamplicol-madgraph-colour-dipoles-v1"
_METHOD = (
    "MadGraph's colour-flow amplitudes (JAMP, per helicity, summed over "
    "amplitude split orders) contracted with explicit SU(3) matrices in "
    "MadGraph's colour basis (t = lambda/2; the explicit metric equals "
    "MadGraph's CF/DENOM); ratios <T_i.T_j>/<M|M> at full colour, i <= j, all "
    "outgoing physical charges"
)
# Every entry of a fixture of this kind has these keys; this tool writes these.
_ENTRY_KEYS = ("process", "orders", "basis", "points", "born", "ratios")
_WRITTEN_KEYS = (
    "process",
    "orders",
    "madgraph_process",
    "basis",
    "points",
    "born",
    "ratios",
)
_CF_ROW = re.compile(
    r"      DATA \(CF\(I\),I=\s*(\d+),\s*(\d+)\) /([^/]*)/\nC\s+1 ([^\n]*)"
)
_JAMP_DUMP = (
    "      OPEN(UNIT=97,FILE='jamps.txt',ACCESS='APPEND',STATUS='UNKNOWN')\n"
    "      WRITE(97,*) ((DBLE(JAMP(I,M)),DIMAG(JAMP(I,M)),I=1,NCOLOR),M=1,NAMPSO)\n"
    "      CLOSE(97)\n"
    "      RES(:) = 0.D0\n"
)


def _generators() -> tuple[np.ndarray, np.ndarray]:
    lam = np.zeros((8, 3, 3), dtype=complex)
    lam[0][0, 1] = lam[0][1, 0] = 1
    lam[1][0, 1], lam[1][1, 0] = -1j, 1j
    lam[2][0, 0], lam[2][1, 1] = 1, -1
    lam[3][0, 2] = lam[3][2, 0] = 1
    lam[4][0, 2], lam[4][2, 0] = -1j, 1j
    lam[5][1, 2] = lam[5][2, 1] = 1
    lam[6][1, 2], lam[6][2, 1] = -1j, 1j
    lam[7] = np.diag([1, 1, -2]) / math.sqrt(3)
    t = lam / 2
    f = np.array(
        [
            [
                [
                    (-2j * np.trace((t[a] @ t[b] - t[b] @ t[a]) @ t[c])).real
                    for c in range(8)
                ]
                for b in range(8)
            ]
            for a in range(8)
        ]
    )
    return t, f


def _basis(source: str) -> tuple[list[list[tuple[str, list[int]]]], np.ndarray]:
    """MadGraph's colour basis (one factor list per element) and CF/DENOM."""

    rows = list(_CF_ROW.finditer(source))
    if not rows:
        raise SystemExit("MadGraph colour matrix not found")
    basis = [
        [
            (kind, [int(label) for label in labels.split(",")])
            for kind, labels in re.findall(r"(T|Tr)\(([^)]*)\)", row.group(4))
        ]
        for row in rows
    ]
    size = len(basis)
    denominator = int(re.search(r"DATA DENOM/(\d+)/", source).group(1))
    metric = np.zeros((size, size))
    for i, row in enumerate(rows):
        values = [int(v) for v in re.sub(r"\n\s+\$\s*", "", row.group(3)).split(",")]
        for k, j in enumerate(range(i, size)):
            metric[i, j] = values[k] / denominator * (1 if i == j else 0.5)
            metric[j, i] = metric[i, j]
    return basis, metric


def _representations(basis) -> dict[int, int]:
    representation: dict[int, int] = {}
    for element in basis:
        for kind, labels in element:
            if kind == "T":
                representation[labels[-2]] = 3
                representation[labels[-1]] = -3
                for label in labels[:-2]:
                    representation[label] = 8
            else:
                for label in labels:
                    representation[label] = 8
    return representation


def dipoles(source: str, jamps_per_point, *, born) -> dict[str, object]:
    """The basis, the explicit-metric check, and the ratios at each point
    (``jamps_per_point``: one list of helicity JAMP vectors per point)."""

    basis, metric_cf = _basis(source)
    t, f = _generators()
    representation = _representations(basis)
    legs = sorted(representation)
    position = {label: k for k, label in enumerate(legs)}
    shape = tuple(8 if representation[label] == 8 else 3 for label in legs)

    def tensor(element) -> np.ndarray:
        out = np.zeros(shape, dtype=complex)
        for index in itertools.product(*(range(s) for s in shape)):
            value = 1 + 0j
            for kind, labels in element:
                generators = labels[:-2] if kind == "T" else labels
                product = np.eye(3, dtype=complex)
                for a in generators:
                    product = product @ t[index[position[a]]]
                value *= (
                    product[index[position[labels[-2]]], index[position[labels[-1]]]]
                    if kind == "T"
                    else np.trace(product)
                )
            out[index] = value
        return out

    tensors = [tensor(element) for element in basis]
    metric = np.array([[np.vdot(a, b) for b in tensors] for a in tensors])
    if not np.allclose(metric.real, metric_cf, rtol=1e-12, atol=1e-12):
        raise SystemExit("the explicit SU(3) metric differs from MadGraph's CF/DENOM")

    def charge(label: int, a: int) -> np.ndarray:
        if representation[label] == 3:
            return t[a]
        if representation[label] == -3:
            return -t[a].T
        return -1j * f[a]

    def act(label: int, x: np.ndarray, a: int) -> np.ndarray:
        moved = np.tensordot(charge(label, a), x, axes=([1], [position[label]]))
        return np.moveaxis(moved, 0, position[label])

    for c in tensors:
        for a in range(8):
            if np.abs(sum(act(label, c, a) for label in legs)).max() > 1e-12:
                raise SystemExit("a basis tensor does not conserve colour")
    matrices = {
        (i, j): np.array(
            [
                [
                    sum(
                        np.vdot(tensors[x], act(i, act(j, tensors[y], a), a))
                        for a in range(8)
                    )
                    for y in range(len(tensors))
                ]
                for x in range(len(tensors))
            ]
        )
        for i in legs
        for j in legs
        if j >= i
    }
    ratios = []
    for jamps in jamps_per_point:
        norm = sum(np.vdot(j, metric @ j).real for j in jamps)
        ratios.append(
            {
                f"{i},{j}": sum(np.vdot(jj, matrix @ jj).real for jj in jamps) / norm
                for (i, j), matrix in matrices.items()
            }
        )
    return {
        "basis": [
            " ".join(f"{k}({','.join(map(str, v))})" for k, v in e) for e in basis
        ],
        "born": list(born),
        "ratios": ratios,
    }


def _raise_expansion_orders(model: Path, settings: list[str]) -> None:
    path = model / "coupling_orders.py"
    text = path.read_text()
    for setting in settings:
        name, value = setting.split("=", 1)
        pattern = re.compile(
            rf"({re.escape(name)}\s*=\s*CouplingOrder\(name\s*=\s*'{re.escape(name)}',"
            r"\s*expansion_order\s*=\s*)\d+"
        )
        text, count = pattern.subn(rf"\g<1>{int(value)}", text)
        if count != 1:
            raise SystemExit(f"coupling order {name} not found in {path.name}")
    path.write_text(text)
    (model / "py3_model.pkl").unlink(missing_ok=True)


def _points(options) -> list[list[list[float]]]:
    if options.points is not None:
        return json.loads(options.points.read_text())
    payload = json.loads(options.points_fixture.read_text())
    for entry in payload["processes"]:
        if entry["process"].split(" QCD=")[0] == options.name:
            return entry["points"][: options.point_count]
    raise SystemExit(f"no points for {options.name!r} in {options.points_fixture}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--builtin-heft-parameters",
        action="store_true",
        help="print the --set-param arguments of built-in-sm-heft and exit",
    )
    parser.add_argument("--madgraph", type=Path)
    parser.add_argument(
        "--model", help="a UFO model directory (or MadGraph model name)"
    )
    parser.add_argument(
        "--raise-expansion-order",
        action="append",
        default=[],
        metavar="ORDER=N",
        help="raise a coupling order's expansion_order",
    )
    parser.add_argument("--process", help="the MadGraph process with its order limits")
    parser.add_argument("--name", help="the process as the fixture names it")
    parser.add_argument(
        "--orders-json", help="the request's orders, as the fixture keys them"
    )
    parser.add_argument(
        "--orders", default="QCD,QED,HIG", help="MadGraph's split-order column names"
    )
    parser.add_argument("--points", type=Path, help="a JSON list of points")
    parser.add_argument(
        "--points-fixture",
        type=Path,
        help="a split-order fixture whose entry for --name gives the points",
    )
    parser.add_argument("--point-count", type=int, default=2)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--set-param", action="append", default=[])
    options = parser.parse_args(argv)
    if options.builtin_heft_parameters:
        print(" ".join(f"--set-param {value}" for value in BUILTIN_HEFT_PARAMETERS))
        return 0
    for required in ("madgraph", "process", "name", "orders_json", "work", "output"):
        if getattr(options, required) is None:
            parser.error(f"--{required.replace('_', '-')} is required")
    inputs = [
        path for path in (options.points, options.points_fixture) if path is not None
    ]
    if options.model is not None and Path(options.model).is_dir():
        inputs.append(Path(options.model))
    # Every check before anything is written: the output is no input and, when
    # it exists, a fixture of this tool whose other entries and keys are kept.
    output = mg.checked_output(options.output, inputs)
    existing = mg.existing_fixture(output, _KIND, _ENTRY_KEYS)
    if options.raise_expansion_order and not (
        options.model is not None and Path(options.model).is_dir()
    ):
        raise SystemExit("--raise-expansion-order needs a model directory")
    points = _points(options)
    private = mg.fresh_directory(options.work, "colour-dipoles-", inputs)
    entry = _reference_entry(
        options, mg.copied_model(options.model or "sm", private), private, points
    )
    if existing is None:
        payload: dict[str, object] = {
            "kind": _KIND,
            "madgraph": options.madgraph.name,
            "method": _METHOD,
            "processes": [entry],
        }
    else:
        payload = dict(existing)
        payload["processes"] = mg.replace_entries(
            existing["processes"],  # type: ignore[arg-type]
            [entry],
            lambda item: (item["process"], json.dumps(item["orders"], sort_keys=True)),
            _WRITTEN_KEYS,
            output,
        )
    mg.write_atomically(output, json.dumps(payload, indent=1) + "\n")
    return 0


def _reference_entry(options, model: str, private: Path, points) -> dict[str, object]:
    """MadGraph's Born and colour dipoles of the request at the points, run in
    ``private`` on the model copy ``model``."""

    if options.raise_expansion_order:
        _raise_expansion_orders(Path(model), options.raise_expansion_order)
    names = tuple(name.strip() for name in options.orders.split(",") if name.strip())
    output = private / mg._MADGRAPH_DIRECTORY / "process"
    subprocess_dir = mg._generate(
        options.madgraph.resolve(), model, options.process, output, names
    )
    mg._set_parameters(output / "Cards" / "param_card.dat", options.set_param)
    matrix = subprocess_dir / "matrix.f"
    source = mg._zero_colour_amplitudes(matrix.read_text())
    if source.count("      RES(:) = 0.D0\n") != 1:
        raise SystemExit("MadGraph's matrix.f has no single colour-sum start")
    nampso = int(re.search(r"PARAMETER \(NAMPSO=(\d+)", source).group(1))
    ncomb = int(re.search(r"PARAMETER \(\s*NCOMB=(\d+)\)", source).group(1))
    ncolor = len(_basis(source)[0])
    matrix.write_text(source.replace("      RES(:) = 0.D0\n", _JAMP_DUMP))
    (subprocess_dir / "matrix.o").unlink(missing_ok=True)
    born, jamps_per_point = [], []
    for point in points:
        (subprocess_dir / "jamps.txt").unlink(missing_ok=True)
        born.append(mg._evaluate(subprocess_dir, [point])[0][0])
        rows = [
            [float(value) for value in line.split()]
            for line in (subprocess_dir / "jamps.txt").read_text().splitlines()
            if line.strip()
        ][:ncomb]
        jamps_per_point.append(
            [
                sum(
                    np.array(
                        [
                            complex(
                                row[2 * (m * ncolor + i)], row[2 * (m * ncolor + i) + 1]
                            )
                            for i in range(ncolor)
                        ]
                    )
                    for m in range(nampso)
                )
                for row in rows
            ]
        )
    entry = {
        "process": options.name,
        "orders": json.loads(options.orders_json),
        "madgraph_process": options.process,
        "points": points,
        **dipoles(source, jamps_per_point, born=born),
    }
    return {key: entry[key] for key in _WRITTEN_KEYS}


if __name__ == "__main__":
    raise SystemExit(main())

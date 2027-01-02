# SPDX-License-Identifier: 0BSD
"""The declarations of a UFO model directory, read from its module sources.

Tests that pin how many records an import keeps compare with these instead
of hard-coding the counts of one copy of the model. The same tests then hold
on the UFOmodeldb and MG5_aMC reference copies (the fixtures of pyAmpliCol's
own CI) and on pyAmpliCol's shipped copies (the fixtures of MadGraph7's CI),
which carry the counterterm fixes of the model PROVENANCE.toml.
"""

from __future__ import annotations

import ast
import warnings
from pathlib import Path


def declared_names(directory: str | Path, module: str, constructor: str) -> list[str]:
    """The ``name`` of every top-level ``<binding> = <constructor>(...)`` in
    ``<directory>/<module>.py``, in source order (repeated names included);
    an absent module declares nothing."""

    path = Path(directory) / f"{module}.py"
    if not path.is_file():
        return []
    with warnings.catch_warnings():
        # Released UFO sources carry invalid escape sequences in TeX names.
        warnings.simplefilter("ignore", SyntaxWarning)
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    names: list[str] = []
    for node in tree.body:
        if not isinstance(node, ast.Assign) or not isinstance(node.value, ast.Call):
            continue
        function = node.value.func
        called = (
            function.id
            if isinstance(function, ast.Name)
            else function.attr
            if isinstance(function, ast.Attribute)
            else None
        )
        if called != constructor:
            continue
        (name,) = (
            keyword.value.value
            for keyword in node.value.keywords
            if keyword.arg == "name"
        )
        names.append(name)
    return names

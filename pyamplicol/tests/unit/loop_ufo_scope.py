# SPDX-License-Identifier: 0BSD
"""A UFO package's parameters, couplings and vertices, read with cmath from
its own files: the physics regression tests of the shipped loop models
(test_loop_v2_stock_loop_sm.py, test_loop_v2_ew_public_models.py)."""

from __future__ import annotations

import cmath
import importlib.util
import math
import sys
from collections.abc import Iterator, Mapping
from contextlib import contextmanager, suppress
from pathlib import Path
from types import ModuleType


@contextmanager
def _imported(path: Path) -> Iterator[ModuleType]:
    """The UFO package at ``path``, imported for the duration of the block.

    A package with package-relative imports (loop_sm, the G_mu model's
    Python-3 conversion) is imported as a package, one with Python-2-style
    sibling imports (loop_qcd_qed_sm) with its directory first on
    ``sys.path``; ``sys.path`` and ``sys.modules`` are restored afterwards (a
    module of the same name loaded before is put back). No bytecode is
    written: in a checkout the package is the source asset tree, which
    test_model_assets keeps free of __pycache__."""

    alias = "_pyamplicol_test_ufo_scope"
    relative = "from .object_library" in (path / "function_library.py").read_text()
    siblings = {source.stem for source in path.glob("*.py")}

    def ours(key: str) -> bool:
        return (
            key == alias
            or key.startswith(alias + ".")
            or (not relative and key in siblings)
        )

    shadowed = {key: sys.modules.pop(key) for key in list(sys.modules) if ours(key)}
    search_path = list(sys.path)
    dont_write_bytecode = sys.dont_write_bytecode
    sys.dont_write_bytecode = True
    try:
        if not relative:
            sys.path.insert(0, str(path))
        spec = importlib.util.spec_from_file_location(
            alias, path / "__init__.py", submodule_search_locations=[str(path)]
        )
        ufo = importlib.util.module_from_spec(spec)
        sys.modules[alias] = ufo
        spec.loader.exec_module(ufo)
        yield ufo
    finally:
        sys.dont_write_bytecode = dont_write_bytecode
        sys.path[:] = search_path
        for key in [key for key in sys.modules if ours(key)]:
            del sys.modules[key]
        sys.modules.update(shadowed)


def ufo_scope(
    path: Path,
    couplings: tuple[str, ...] = (),
    overrides: Mapping[str, object] | None = None,
    ct_order: int | None = None,
) -> dict[str, object]:
    """A UFO package's parameters and the named couplings, evaluated with
    cmath (and math, which some loop functions use) from its files alone:
    external defaults (an external parameter named in ``overrides`` takes
    that value instead), internal parameters in declaration order, the
    counterterm parameters, then the couplings.

    Without ``ct_order`` the counterterm parameters are the order-0 R2
    factors (``R2_..._factor``); with it, every counterterm parameter's
    coefficient of that order in the regulator (0 where it has none), in
    declaration order; one whose expression cannot be evaluated (a loop
    function the package does not define) is left out, so a coupling that
    uses it fails."""

    overrides = dict(overrides or {})
    with _imported(path) as ufo:
        scope: dict[str, object] = {"cmath": cmath, "math": math, "complex": complex}
        for function in ufo.function_library.all_functions:
            arguments = ",".join(function.arguments)
            scope[function.name] = eval(f"lambda {arguments}: {function.expr}", scope)
        external = set()
        for parameter in ufo.all_parameters:
            if parameter.nature == "external":
                external.add(parameter.name)
                scope[parameter.name] = overrides.get(parameter.name, parameter.value)
        assert set(overrides) <= external, sorted(set(overrides) - external)
        for parameter in ufo.all_parameters:
            if parameter.nature == "internal":
                scope[parameter.name] = eval(parameter.value, scope)
        for parameter in ufo.CT_parameters.all_CTparameters:
            if ct_order is None:
                if parameter.name.startswith("R2_") and parameter.name.endswith(
                    "_factor"
                ):
                    scope[parameter.name] = eval(parameter.value[0], scope)
                continue
            with suppress(NameError, TypeError, ValueError, ZeroDivisionError):
                scope[parameter.name] = eval(parameter.value.get(ct_order, "0"), scope)
        records = {coupling.name: coupling for coupling in ufo.all_couplings}
        for name in couplings:
            scope[name] = complex(eval(records[name].value, scope))
        return scope


def ufo_vertices(path: Path) -> list[dict[str, object]]:
    """A UFO package's tree and counterterm vertices as plain records: name,
    type ("tree", "R2", "UV", ...), particle PDG codes and spins in the
    vertex's order, the Lorentz structures, the couplings as
    {(colour, Lorentz[, loop]): (name, orders)} and the loop particles' PDG
    codes."""

    with _imported(path) as ufo:
        records = []
        for vertex, kind in (
            *((vertex, "tree") for vertex in ufo.all_vertices),
            *((vertex, vertex.type) for vertex in ufo.CT_vertices.all_CTvertices),
        ):
            records.append(
                {
                    "name": vertex.name,
                    "type": kind,
                    "pdg": tuple(particle.pdg_code for particle in vertex.particles),
                    "spin": tuple(particle.spin for particle in vertex.particles),
                    "lorentz": tuple(lorentz.structure for lorentz in vertex.lorentz),
                    "couplings": {
                        key: (coupling.name, dict(coupling.order))
                        for key, coupling in vertex.couplings.items()
                    },
                    "loop_pdg": tuple(
                        tuple(
                            tuple(particle.pdg_code for particle in group)
                            for group in content
                        )
                        for content in getattr(vertex, "loop_particles", ())
                    ),
                }
            )
        return records

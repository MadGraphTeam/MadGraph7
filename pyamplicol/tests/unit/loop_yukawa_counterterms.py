# SPDX-License-Identifier: 0BSD
"""The QCD counterterms of a UFO loop model's quark-quark-scalar vertices
(the Yukawa vertices of H, G0 and G+-), checked against their tree vertices:
the physics regression of the shipped loop models' quark-Goldstone
counterterm fixes (test_loop_v2_stock_loop_sm.py,
test_loop_v2_ew_public_models.py).

A QCD loop correction leaves a quark-quark-scalar vertex's chirality
structure alone, so each chirality component of its QCD counterterm is the
tree component times a factor:

* R2: the whole tree component times 2 R2MixedFactor (the factor of the
  models' own Yukawa R2 counterterms);
* UV: the part of the tree component linear in the Yukawa of a quark q with
  a QCD mass counterterm (``UV_yuk_<q>``), times UV_yuk_q; a light-quark
  Yukawa has none in these models, by design.

The vertex is read in the tree vertex's particle order (the Lorentz
structures' spinor indices refer to it); a counterterm vertex of the same
particles in another order is reported."""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path

from tests.unit.loop_ufo_scope import ufo_scope, ufo_vertices

FLAVOURS = {1: "d", 2: "u", 3: "s", 4: "c", 5: "b", 6: "t"}


class _Chiral(tuple):
    """(ProjM, ProjP) coefficients of a scalar-fermion Lorentz structure."""

    def __add__(self, other):
        return _Chiral((self[0] + other[0], self[1] + other[1]))

    def __sub__(self, other):
        return _Chiral((self[0] - other[0], self[1] - other[1]))

    def __mul__(self, factor):
        return _Chiral((self[0] * factor, self[1] * factor))

    __rmul__ = __mul__

    def __neg__(self):
        return _Chiral((-self[0], -self[1]))


_PROJECTORS = {
    "ProjM": lambda i, j: _Chiral((1, 0)),
    "ProjP": lambda i, j: _Chiral((0, 1)),
    "Identity": lambda i, j: _Chiral((1, 1)),
}


def _chiral(structure: str) -> _Chiral:
    return eval(structure, {"__builtins__": {}}, _PROJECTORS)


def _sum(records, scope) -> _Chiral:
    total = _Chiral((0j, 0j))
    for lorentz, coupling in records:
        total = total + _chiral(lorentz) * scope[coupling]
    return total


def yukawa_counterterm_defects(
    path: Path,
    overrides: Mapping[str, object] | None = None,
    *,
    r2: bool,
    rel: float = 1e-9,
) -> list[str]:
    """Every quark-quark-scalar tree vertex of the UFO package at ``path``
    whose QCD UV counterterm (and R2 counterterm with ``r2``) is not the
    product the module docstring states, at the package's parameters (with
    ``overrides``): UV at the regulator's 1/eps and eps^0 orders, R2 at
    eps^0. One line per defect: the vertex, the kind, the found and the
    expected (ProjM, ProjP) components."""

    overrides = dict(overrides or {})
    vertices = ufo_vertices(path)
    heavy = {
        name[len("UV_yuk_") :]
        for name in ufo_scope(path, ct_order=0)
        if name.startswith("UV_yuk_")
    }
    trees = [
        vertex
        for vertex in vertices
        if vertex["type"] == "tree"
        and sorted(vertex["spin"]) == [1, 2, 2]
        and all(
            abs(pdg) in FLAVOURS
            for pdg, spin in zip(vertex["pdg"], vertex["spin"], strict=True)
            if spin == 2
        )
    ]
    by_particles: dict[tuple[int, ...], list[dict[str, object]]] = {}
    for vertex in vertices:
        if vertex["type"] in ("R2", "UV"):
            by_particles.setdefault(tuple(sorted(vertex["pdg"])), []).append(vertex)

    def records(vertex, orders):
        return [
            (vertex["lorentz"][key[1]], name)
            for key, (name, order) in vertex["couplings"].items()
            if order == orders
        ]

    wanted: dict[str, list] = {}
    for tree in trees:
        (order,) = {frozenset(order.items()) for _, order in tree["couplings"].values()}
        order = dict(order)
        loop = {**order, "QCD": order.get("QCD", 0) + 2}
        tree_records = records(tree, order)
        cts = by_particles.get(tuple(sorted(tree["pdg"])), [])
        wanted[tree["name"]] = (tree, tree_records, cts, loop)
    names = sorted(
        {
            name
            for tree, tree_records, cts, loop in wanted.values()
            for name in (
                *(coupling for _, coupling in tree_records),
                *(coupling for ct in cts for _, coupling in records(ct, loop)),
            )
        }
    )
    tree_names = sorted(
        {
            coupling
            for _, tree_records, _, _ in wanted.values()
            for _, coupling in tree_records
        }
    )
    scopes = {k: ufo_scope(path, tuple(names), overrides, ct_order=k) for k in (-1, 0)}
    without = {
        q: ufo_scope(path, tuple(tree_names), {**overrides, f"ym{q}": 0.0})
        for q in heavy
    }
    defects = []
    for tree, tree_records, cts, loop in wanted.values():
        label = "{} {}".format(tree["name"], tree["pdg"])
        for ct in cts:
            if ct["pdg"] != tree["pdg"] and records(ct, loop):
                defects.append(
                    f"{label}: {ct['type']} {ct['name']} in order {ct['pdg']}"
                )
        full = _sum(tree_records, scopes[0])
        flavours = {FLAVOURS[abs(pdg)] for pdg in tree["pdg"] if abs(pdg) in FLAVOURS}
        parts = {
            q: full - _sum(tree_records, without[q]) for q in sorted(flavours & heavy)
        }
        kinds = [("UV", -1), ("UV", 0)] + ([("R2", 0)] if r2 else [])
        for kind, k in kinds:
            if kind == "R2":
                expected = full * (2 * scopes[0]["R2MixedFactor"])
            else:
                expected = _Chiral((0j, 0j))
                for q, part in parts.items():
                    expected = expected + part * scopes[k][f"UV_yuk_{q}"]
            found = _Chiral((0j, 0j))
            for ct in cts:
                if ct["type"] == kind and ct["pdg"] == tree["pdg"]:
                    found = found + _sum(records(ct, loop), scopes[k])
            scale = max(abs(full[0]), abs(full[1])) * max(
                [abs(scopes[k].get(f"UV_yuk_{q}", 0)) for q in heavy]
                + [abs(scopes[0]["R2MixedFactor"])]
            )
            if any(
                abs(f - e) > rel * scale for f, e in zip(found, expected, strict=True)
            ):
                defects.append(
                    f"{label}: {kind} eps^{k} found {tuple(found)} "
                    f"expected {tuple(expected)}"
                )
    return defects


def goldstone_ew_uv_partner_defects(
    path: Path,
    overrides: Mapping[str, object] | None = None,
    *,
    rel: float = 1e-9,
) -> list[str]:
    """Every q q' G+ tree vertex of the UFO package at ``path`` whose
    electroweak UV counterterm (two QED orders above the tree vertex) is not
    the hermitian partner of its q' q G- vertex's: per chirality, the
    counterterm over the tree component of x~ y G+ is the complex conjugate
    of that of y~ x G- on the opposite chirality (the tree vertices'
    hermiticity carried to their counterterms; the CKM factors cancel in the
    ratio), at the regulator's 1/eps and eps^0 orders. One line per defect."""

    overrides = dict(overrides or {})
    vertices = ufo_vertices(path)

    def ew(vertex, tree):
        (order,) = {frozenset(order.items()) for _, order in tree["couplings"].values()}
        order = dict(order)
        loop = {**order, "QED": order.get("QED", 0) + 2}
        return [
            (vertex["lorentz"][key[1]], name)
            for key, (name, orders) in vertex["couplings"].items()
            if orders == (loop if vertex is not tree else order)
        ]

    trees = {
        vertex["pdg"]: vertex
        for vertex in vertices
        if vertex["type"] == "tree"
        and len(vertex["pdg"]) == 3
        and abs(vertex["pdg"][2]) == 251
        and all(abs(pdg) in FLAVOURS for pdg in vertex["pdg"][:2])
    }
    uvs: dict[tuple[int, ...], list[dict[str, object]]] = {}
    for vertex in vertices:
        if vertex["type"] == "UV" and vertex["pdg"] in trees:
            uvs.setdefault(vertex["pdg"], []).append(vertex)
    names = sorted(
        {
            name
            for pdg, tree in trees.items()
            for vertex in (tree, *uvs.get(pdg, []))
            for _, name in ew(vertex, tree)
        }
    )
    defects = []
    for k in (-1, 0):
        scope = ufo_scope(path, tuple(names), overrides, ct_order=k)

        def ratios(pdg, scope=scope):
            tree = trees[pdg]
            t = _sum(ew(tree, tree), scope)
            c = _Chiral((0j, 0j))
            for vertex in uvs.get(pdg, []):
                c = c + _sum(ew(vertex, tree), scope)
            return tuple(None if t[i] == 0 else c[i] / t[i] for i in (0, 1))

        for (x, y, s), tree in sorted(trees.items()):
            if s != 251:
                continue
            partner = (-y, -x, -251)
            assert partner in trees, (tree["name"], partner)
            mine, theirs = ratios((x, y, s)), ratios(partner)
            for side in (0, 1):
                a, b = mine[side], theirs[1 - side]
                if a is None or b is None:
                    continue
                b = b.conjugate()
                if abs(a - b) > rel * max(abs(a), abs(b)):
                    defects.append(
                        f"{tree['name']} {(x, y, s)} chirality {'LR'[side]} "
                        f"eps^{k}: {a} vs partner {b}"
                    )
    return defects

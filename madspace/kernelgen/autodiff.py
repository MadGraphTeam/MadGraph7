"""Reverse-mode differentiation of traced kernels.

The backward kernel recomputes the forward pass from its stored arguments (no
intermediate values are kept between the passes) and then sweeps the graph in
reverse. It is itself a `Trace`, so every backend can emit it.
"""

from . import dsl, ir
from .dsl import Trace, where
from .ir import emit


def _vjp(op, g, y, args, need):
    """Cotangents of the arguments of `y = op(*args)` given the cotangent g.
    need[i] says whether argument i needs one, None is returned otherwise."""
    a = args[0] if args else None
    b = args[1] if len(args) > 1 else None
    if op == "add":
        return [g, g]
    if op == "sub":
        return [g, -g if need[1] else None]
    if op == "mul":
        return [g * b if need[0] else None, g * a if need[1] else None]
    if op == "div":
        return [g / b if need[0] else None, -(g * y) / b if need[1] else None]
    if op == "neg":
        return [-g]
    if op == "sqrt":
        return [0.5 * g / y]
    if op == "sin":
        return [g * dsl.cos(a)]
    if op == "cos":
        return [-(g * dsl.sin(a))]
    if op == "tan":
        return [g * (1.0 + y * y)]
    if op == "atan":
        return [g / (1.0 + a * a)]
    if op == "acos":
        return [-g / dsl.sqrt(1.0 - a * a)]
    if op == "asinh":
        return [g / dsl.sqrt(a * a + 1.0)]
    if op == "atanh":
        return [g / (1.0 - a * a)]
    if op == "sinh":
        return [g * dsl.cosh(a)]
    if op == "cosh":
        return [g * dsl.sinh(a)]
    if op == "tanh":
        return [g * (1.0 - y * y)]
    if op == "exp":
        return [g * y]
    if op == "expm1":
        return [g * (y + 1.0)]
    if op == "log":
        return [g / a]
    if op == "log1p":
        return [g / (1.0 + a)]
    if op == "erf":
        return [g * (2.0 / 1.7724538509055159) * dsl.exp(-(a * a))]
    if op == "fabs":
        return [where(a < 0.0, -g, g)]
    if op == "atan2":
        r2 = a * a + b * b
        return [g * b / r2 if need[0] else None, -(g * a) / r2 if need[1] else None]
    if op == "pow":
        ga = g * b * dsl.pow(a, b - 1.0) if need[0] else None
        gb = g * y * dsl.log(a) if need[1] else None
        return [ga, gb]
    if op == "max":
        # C++ max(a, b) = a > b ? a : b, the derivative follows the chosen side
        take_a = a > b
        return [where(take_a, g, 0.0), where(take_a, 0.0, g)]
    if op == "min":
        take_a = a < b
        return [where(take_a, g, 0.0), where(take_a, 0.0, g)]
    if op == "where":
        return [None, where(args[0], g, 0.0), where(args[0], 0.0, g)]
    raise NotImplementedError(f"no derivative for {op}")


NON_DIFF = {"const", "load", "stop_grad"} | ir.BOOL_OPS


def backward(trace, stored_inputs=None, stored_outputs=(), nograd=()):
    """Backward kernel of a forward trace.

    Arguments of the result: the stored inputs, the stored outputs and one
    `<output>_grad` per output; results: `<input>_grad` per float input, to be
    accumulated into. A stored output is loaded instead of recomputed. Input
    grads that are identically zero are left out of `out_nodes`."""
    if stored_inputs is None:
        stored_inputs = [n for n, _ in trace.inputs]
    in_types = dict(trace.inputs)
    out_types = dict(trace.outputs)
    bw_inputs = [(n, in_types[n]) for n in stored_inputs]
    bw_inputs += [(n, out_types[n]) for n in stored_outputs]
    # integer arguments have no gradients
    bw_inputs += [(f"{n}_grad", t) for n, t in trace.outputs if t.dtype == "f"]
    bw_outputs = [(f"{n}_grad", t) for n, t in trace.inputs if t.dtype == "f"]

    stored_out_nodes = {}
    for (oname, idx), node in trace.out_nodes.items():
        if oname in stored_outputs and node.op not in ("const", "load"):
            stored_out_nodes.setdefault(node.id, (oname, idx))

    graph = ir.Graph()
    with ir.tracing(graph):
        remap, needs = {}, {}
        for n in trace.nodes:
            if n.id in stored_out_nodes:
                oname, idx = stored_out_nodes[n.id]
                remap[n.id] = emit("load", attr=(oname, idx), dtype=n.dtype)
            elif n.op == "stop_grad":
                remap[n.id] = remap[n.args[0].id]
            else:
                remap[n.id] = emit(
                    n.op, *[remap[a.id] for a in n.args], attr=n.attr, dtype=n.dtype
                )
            if n.op == "load":
                needs[n.id] = n.dtype == "f" and n.attr[0] not in nograd
            elif n.op in NON_DIFF or n.dtype != "f":
                needs[n.id] = False
            else:
                needs[n.id] = any(needs[a.id] for a in n.args)

        adj = {}

        def accumulate(node, g):
            if g is None or not needs[node.id]:
                return
            adj[node.id] = adj[node.id] + g if node.id in adj else g

        for (oname, idx), node in trace.out_nodes.items():
            if needs[node.id]:
                accumulate(node, emit("load", attr=(f"{oname}_grad", idx)))

        for n in reversed(trace.nodes):
            if n.id not in adj or n.op in ("load", "const"):
                continue
            g = adj.pop(n.id)
            need = [needs[a.id] for a in n.args]
            grads = _vjp(n.op, g, remap[n.id], [remap[a.id] for a in n.args], need)
            for arg, ga in zip(n.args, grads):
                if needs[arg.id]:
                    accumulate(arg, ga)

        out_nodes = {}
        for n in trace.nodes:
            if n.op == "load" and n.id in adj:
                name, idx = n.attr
                out_nodes[(f"{name}_grad", idx)] = adj[n.id]

    # every load that survives must be an argument of the backward kernel
    available = {n for n, _ in bw_inputs}
    live = ir.topo_live(out_nodes.values())
    for n in graph.nodes:
        if n.id in live and n.op == "load" and n.attr[0] not in available:
            raise ValueError(
                f"{trace.name}: backward needs input {n.attr[0]}, which is not stored"
            )
    return Trace(f"{trace.name}_backward", bw_inputs, bw_outputs, graph, out_nodes)

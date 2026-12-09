"""Reverse-mode differentiation of traced kernels.

The backward kernel recomputes the forward pass from its stored arguments (no
intermediate values are kept between the passes) and then sweeps the graph in
reverse. It is itself a `Trace`, so every backend can emit it.

A loop (scan) is differentiated with a loop in the other direction. Each of
its iterations recomputes the carried values of the forward loop at that
iteration with a forward loop over the iterations before it (quadratic in the
loop length, but nothing is kept between the passes, and nested loops work the
same way), recomputes the body and sweeps it in reverse. Its carried values are
the adjoints of the forward carries and the accumulated adjoints of the outer
values the body uses.
"""

from . import dsl, ir
from .dsl import Body, Trace, where
from .ir import FLOATS, emit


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
    if op == "cvt":
        return [emit("cvt", g, dtype=a.dtype)]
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


NON_DIFF = {
    "const",
    "load",
    "stop_grad",
    "size",
    "index",
    "itof",
    "ftoi",
    "table",
    "search",
} | ir.BOOL_OPS


def _shift(spec, by):
    """An index spec for a node with `by` more (or fewer) leading args."""
    return tuple(("a", i[1] + by) if isinstance(i, tuple) else i for i in spec)


class _Backward:
    def __init__(self, trace, nograd, stored_out_nodes):
        self.trace, self.nograd = trace, nograd
        self.stored_out_nodes = stored_out_nodes
        self.inputs = {n for n, _ in trace.inputs}
        self.otypes = dict(trace.outputs)
        self._carry_needs = (
            {}
        )  # id(carry param) -> needs (node ids repeat across bodies)
        self.body_needs = {}  # id(body) -> needs of its nodes
        self.scan_active = {}  # id(scan node) -> whether it needs gradients

    # ---------------------------------------------------------- needs

    def needs(self, graph, outer_needs=None):
        """Whether each node of a graph depends on a differentiable input. For a
        loop body, outer_needs gives the needs of the enclosing graph."""
        needs = {}
        for n in graph.nodes:
            if n.op == "load" and n.attr[0] in self.otypes:
                raise NotImplementedError(
                    f"{self.trace.name}: an output read back (scan(into=)) needs a "
                    "hand-written backward kernel"
                )
            if n.op == "load":
                needs[n.id] = (
                    n.dtype in FLOATS and n.attr[0] in self.inputs
                    and n.attr[0] not in self.nograd
                )  # fmt: skip
            elif n.op == "param":
                kind, k = n.attr
                if kind == "free":
                    outer = list(graph.free.values())[k][0]
                    needs[n.id] = outer_needs[outer.id]
                else:
                    needs[n.id] = n.dtype in FLOATS and self._carry_needs[id(n)]
            elif n.op == "scan":
                needs[n.id] = self.scan_active[id(n)] = self.scan_needs(n, needs)
            elif n.op == "proj":
                needs[n.id] = n.dtype in FLOATS and needs[n.args[0].id]
            elif n.op in NON_DIFF or n.op in ir.EFFECTS or n.dtype not in FLOATS:
                needs[n.id] = False
            else:
                needs[n.id] = any(needs[a.id] for a in n.args)
        return needs

    def scan_needs(self, node, outer_needs):
        """Needs of the body of a loop, fixed point over its carries; returns
        whether anything in it needs a gradient."""
        body = node.attr
        # the fixed points of enclosing loops evaluate nested loops repeatedly:
        # the same needs of its arguments give the same result
        key = (id(node), tuple(outer_needs[a.id] for a in node.args))
        cache = self.__dict__.setdefault("_scan_cache", {})
        if key in cache:
            return cache[key]
        for k, c in enumerate(body.carries):
            self._carry_needs[id(c)] = (
                c.dtype in FLOATS and outer_needs[node.args[1 + k].id]
            )
        while True:
            needs = self.needs(body.graph, outer_needs)
            changed = False
            for c, new in zip(body.carries, body.new_carries):
                if c.dtype in FLOATS and needs[new.id] and not self._carry_needs[id(c)]:
                    self._carry_needs[id(c)] = changed = True
            if not changed:
                break
        self.body_needs[id(body)] = needs
        cache[key] = any(needs.values())
        return cache[key]

    # ---------------------------------------------------------- replay

    def replay(self, nodes, remap, top=False):
        """Recompute forward nodes in the current graph; stores of forward
        outputs are dropped."""
        for n in nodes:
            if n.id in remap:
                continue
            if top and n.id in self.stored_out_nodes:
                oname, idx = self.stored_out_nodes[n.id]
                remap[n.id] = emit("load", attr=(oname, idx), dtype=n.dtype)
            elif n.op == "stop_grad":
                remap[n.id] = remap[n.args[0].id]
            elif n.op == "store":
                continue
            elif n.op == "scan":
                remap[n.id] = self.clone_scan(n, remap)
            else:
                remap[n.id] = emit(
                    n.op, *[remap[a.id] for a in n.args], attr=n.attr, dtype=n.dtype
                )

    def clone_scan(self, node, remap, count=None, offset=None):
        """The forward loop in the current graph, without its stores. With count
        and offset (values of the current graph): only the iterations offset to
        offset + count - 1, from the initial carries."""
        body = node.attr
        outer = ir.current_graph()
        graph = ir.Graph(parent=outer)
        with ir.tracing(graph):
            index = emit("index", dtype="i")
            carries = [
                graph.add(ir.Node("param", (), c.dtype, ("carry", k)))
                for k, c in enumerate(body.carries)
            ]
            shifted = index if offset is None else index + ir.capture(graph, offset)
            m = {body.index.id: shifted}
            m.update({c.id: new for c, new in zip(body.carries, carries)})
            for outer_node, param in body.graph.free.values():
                m[param.id] = ir.capture(graph, remap[outer_node.id])
            self.replay(body.graph.nodes, m)
            new = [ir.capture(graph, m[c.id]) for c in body.new_carries]
        info = Body(graph, index, carries, new, body.reverse)
        args = [ir.capture(outer, remap[a.id]) for a in node.args[: 1 + len(carries)]]
        if count is not None:
            args[0] = count
        free = [o for o, _ in graph.free.values()]
        scan = emit("scan", *args, *free, attr=info, dtype="t")
        if graph.effects:
            outer.effects.append(scan)
        return scan

    def carries_at(self, node, remap, index):
        """The carries of a forward loop at the start of its iteration `index`,
        recomputed by a loop over the iterations before it (after it, for a
        reverse loop): quadratic in the loop length, but no loop state to keep
        between the forward and the backward kernel."""
        body = node.attr
        if body.reverse:
            count = ir.capture(ir.current_graph(), remap[node.args[0].id])
            prefix = self.clone_scan(node, remap, count - index - 1, index + 1)
        else:
            prefix = self.clone_scan(node, remap, index)
        return [
            emit("proj", prefix, attr=k, dtype=c.dtype)
            for k, c in enumerate(body.carries)
        ]

    # ---------------------------------------------------------- sweep

    def sweep(self, nodes, remap, needs, adj, top=False):
        """Reverse sweep; adjoints of loads of inputs become input gradients."""
        scan_adj = {}

        def accumulate(node, g):
            if g is None or not needs[node.id]:
                return
            adj[node.id] = adj[node.id] + g if node.id in adj else g

        for n in reversed(nodes):
            if n.op == "proj":
                if n.id in adj:
                    scan_adj[(n.args[0].id, n.attr)] = adj.pop(n.id)
                continue
            if n.op == "scan":
                if needs[n.id]:
                    self.backward_scan(n, remap, needs, scan_adj, accumulate)
                continue
            if n.id not in adj or n.op in ("load", "const", "param", "index"):
                continue
            g = adj.pop(n.id)
            need = [needs[a.id] for a in n.args]
            grads = _vjp(n.op, g, remap[n.id], [remap[a.id] for a in n.args], need)
            for arg, ga in zip(n.args, grads):
                if needs[arg.id]:
                    accumulate(arg, ga)
        # input gradients at run-time indices: accumulating stores
        out_nodes = {}
        for n in nodes:
            if n.op != "load" or n.id not in adj:
                continue
            name, spec = n.attr
            if top and all(isinstance(i, int) for i in spec):
                out_nodes[(f"{name}_grad", spec)] = adj[n.id]
            else:
                dyn = [remap[a.id] for a in n.args]
                emit(
                    "store", adj[n.id], *dyn, attr=(f"{name}_grad", _shift(spec, 1), "add"),
                    dtype="v",
                )  # fmt: skip
        return out_nodes

    def active_carries(self, node, scan_adj):
        """Float carries whose adjoint can be nonzero: those with an adjoint
        after the loop, and those that a store or an active carry of the next
        iteration depends on."""
        body = node.attr
        stores = [st.args[0] for st in body.graph.effects if st.op == "store"]
        active = {k for k, c in enumerate(body.carries)
                  if c.dtype in FLOATS and (node.id, k) in scan_adj}  # fmt: skip
        while True:
            roots = stores + [body.new_carries[k] for k in active]
            live = ir.topo_live([r for r in roots if r.graph is body.graph])
            new = {k for k, c in enumerate(body.carries)
                   if c.dtype in FLOATS and c.id in live} | active  # fmt: skip
            if new == active:
                return sorted(active)
            active = new

    def backward_scan(self, node, remap, needs, scan_adj, accumulate):
        body = node.attr
        body_needs = self.body_needs[id(body)]
        count = remap[node.args[0].id]
        carries = self.active_carries(node, scan_adj)
        free = list(body.graph.free.values())
        free_grad = [m for m, (o, _) in enumerate(free) if needs[o.id]]
        ctypes = [body.carries[k].dtype for k in carries]
        ftypes = [free[mm][0].dtype for mm in free_grad]
        inits = [scan_adj.get((node.id, k), ir.const(0.0, body.carries[k].dtype))
                 for k in carries]  # fmt: skip
        outer = ir.current_graph()
        graph = ir.Graph(parent=outer)
        with ir.tracing(graph):
            index = emit("index", dtype="i")
            params = [
                graph.add(ir.Node("param", (), dt, ("carry", k)))
                for k, dt in enumerate(ctypes + ftypes)
            ]
            m = {body.index.id: index}
            for c, value in zip(body.carries, self.carries_at(node, remap, index)):
                m[c.id] = value
            for outer_node, param in free:
                m[param.id] = ir.capture(graph, remap[outer_node.id])
            self.replay(body.graph.nodes, m)
            adj = {}

            def seed(n, g):
                if body_needs[n.id]:
                    adj[n.id] = adj[n.id] + g if n.id in adj else g

            for k, p in zip(carries, params):
                seed(body.new_carries[k], p)
            for st in body.graph.effects:
                if st.op != "store":
                    continue
                oname, spec, _ = st.attr
                if self.otypes[oname].dtype not in FLOATS:
                    continue
                dyn = [m[a.id] for a in st.args[1:]]
                attr = (f"{oname}_grad", _shift(spec, -1))
                g = emit("load", *dyn, attr=attr, dtype=self.otypes[oname].dtype)
                seed(st.args[0], g)
            self.sweep(body.graph.nodes, m, body_needs, adj)
            new = [adj.pop(body.carries[k].id, ir.const(0.0, dt))
                   for k, dt in zip(carries, ctypes)]  # fmt: skip
            for i, mm in enumerate(free_grad):
                g = adj.pop(free[mm][1].id, None)
                p = params[len(carries) + i]
                new.append(p if g is None else p + g)
            new = [ir.capture(graph, x) for x in new]
        info = Body(graph, index, params, new, not body.reverse)
        args = inits + [ir.const(0.0, dt) for dt in ftypes]
        outer_free = [o for o, _ in graph.free.values()]
        scan = emit("scan", count, *args, *outer_free, attr=info, dtype="t")
        if graph.effects:
            outer.effects.append(scan)
        for i, k in enumerate(carries):
            accumulate(node.args[1 + k], emit("proj", scan, attr=i, dtype=ctypes[i]))
        for i, mm in enumerate(free_grad):
            g = emit("proj", scan, attr=len(carries) + i, dtype=ftypes[i])
            accumulate(free[mm][0], g)


def _all_nodes(graph):
    for n in graph.nodes:
        yield n
        if n.op == "scan":
            yield from _all_nodes(n.attr.graph)


def _loads(body):
    """Live load nodes of a loop body, nested loops included (replayed forward
    nodes that nothing uses are not emitted)."""
    live = ir.topo_live(list(body.new_carries) + list(body.graph.effects))
    for n in body.graph.nodes:
        if n.id not in live:
            continue
        if n.op == "load":
            yield n
        elif n.op == "scan":
            yield from _loads(n.attr)


def backward(trace, stored_inputs=None, stored_outputs=(), nograd=()):
    """Backward kernel of a forward trace.

    Arguments of the result: the stored inputs, the stored outputs and one
    `<output>_grad` per output; results: `<input>_grad` per float input, to be
    accumulated into. A stored output is loaded instead of recomputed. Input
    grads that are identically zero are left out of `out_nodes`."""
    outputs = {n for n, _ in trace.outputs}
    if any(n.op == "load" and n.attr[0] in outputs for n in _all_nodes(trace.graph)):
        # loops that read back what earlier loops wrote to an output: trace
        # again with those elements recomputed
        kdef = getattr(trace, "kdef", None)
        if kdef is None:
            raise NotImplementedError(f"{trace.name}: an output read back")
        trace = kdef.trace_for_autodiff()
    if stored_inputs is None:
        stored_inputs = [n for n, _ in trace.inputs]
    in_types = dict(trace.inputs)
    out_types = dict(trace.outputs)
    bw_inputs = [(n, in_types[n]) for n in stored_inputs]
    bw_inputs += [(n, out_types[n]) for n in stored_outputs]
    # integer arguments have no gradients
    bw_inputs += [(f"{n}_grad", t) for n, t in trace.outputs if t.dtype in FLOATS]
    bw_outputs = [(f"{n}_grad", t) for n, t in trace.inputs if t.dtype in FLOATS]

    stored_out_nodes = {}
    for (oname, idx), node in trace.out_nodes.items():
        if oname in stored_outputs and node.op not in ("const", "load"):
            stored_out_nodes.setdefault(node.id, (oname, idx))

    ctx = _Backward(trace, set(nograd), stored_out_nodes)
    needs = ctx.needs(trace.graph)
    graph = ir.Graph()
    with ir.tracing(graph), ir.precision(getattr(trace, "float_dtype", "f")):
        remap = {}
        ctx.replay(trace.nodes, remap, top=True)
        adj = {}
        for (oname, idx), node in trace.out_nodes.items():
            if needs[node.id]:
                g = emit(
                    "load", attr=(f"{oname}_grad", idx), dtype=out_types[oname].dtype
                )
                adj[node.id] = adj[node.id] + g if node.id in adj else g
        # stores outside loops, at run-time indices (concat)
        for st in trace.graph.effects:
            if st.op != "store" or not needs[st.args[0].id]:
                continue
            oname, spec, _ = st.attr
            dyn = [remap[a.id] for a in st.args[1:]]
            attr = (f"{oname}_grad", _shift(spec, -1))
            g = emit("load", *dyn, attr=attr, dtype=out_types[oname].dtype)
            node = st.args[0]
            adj[node.id] = adj[node.id] + g if node.id in adj else g
        out_nodes = ctx.sweep(trace.nodes, remap, needs, adj, top=True)

    # every load that survives must be an argument of the backward kernel
    available = {n for n, _ in bw_inputs}
    live = ir.topo_live(list(out_nodes.values()) + graph.effects)
    for n in graph.nodes:
        loads = [n] if n.op == "load" else []
        if n.op == "scan":
            loads = list(_loads(n.attr))
        for ld in loads:
            if n.id in live and ld.attr[0] not in available:
                raise ValueError(
                    f"{trace.name}: backward needs input {ld.attr[0]}, which is not "
                    "stored"
                )
    bw = Trace(
        f"{trace.name}_backward", bw_inputs, bw_outputs, graph, out_nodes,
        getattr(trace, "float_dtype", "f"),
    )  # fmt: skip
    return bw


def backward_of(kdef, stored_inputs=None, stored_outputs=(), nograd=()):
    """The hand-written backward kernel of kdef if it has one, else the
    generated one."""
    if kdef.backward_fn is None:
        return backward(kdef.trace(), stored_inputs, stored_outputs, nograd)
    if stored_inputs is None:
        stored_inputs = [n for n, _ in kdef.inputs]
    return dsl.trace_backward(kdef, stored_inputs, stored_outputs)

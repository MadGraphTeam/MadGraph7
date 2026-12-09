"""Interpreting backend on numpy arrays, for debugging and as a test reference.

Arrays have the batch dimension first; single arguments have no batch dimension.
Loops over run-time sizes run as Python loops over vectorized loop bodies.
"""

import math

import numpy as np

from .dsl import Dim

_OPS = {
    "add": np.add, "sub": np.subtract, "mul": np.multiply, "div": np.divide,
    "neg": np.negative, "lt": np.less, "le": np.less_equal, "eq": np.equal,
    "ne": np.not_equal, "and": np.logical_and, "or": np.logical_or,
    "not": np.logical_not, "isnan": np.isnan, "sqrt": np.sqrt, "sin": np.sin,
    "cos": np.cos, "tan": np.tan, "atan": np.arctan, "acos": np.arccos,
    "asinh": np.arcsinh, "atanh": np.arctanh, "sinh": np.sinh, "cosh": np.cosh,
    "tanh": np.tanh, "exp": np.exp, "expm1": np.expm1, "log": np.log,
    "log1p": np.log1p, "fabs": np.abs, "atan2": np.arctan2, "pow": np.power,
    "where": np.where,
    "erf": np.vectorize(math.erf, otypes=[np.float64]),
    # C++ semantics, NaN handling included: max(a, b) = a > b ? a : b
    "max": lambda a, b: np.where(a > b, a, b),
    "min": lambda a, b: np.where(a < b, a, b),
}  # fmt: skip


# numpy types of the IR dtypes
NP_TYPES = {"f": np.float64, "s": np.float32, "i": np.int64, "b": np.bool_}


def sizes_of(trace, args):
    """Values of the run-time dimensions, from the argument shapes."""
    sizes = {}
    for name, t in trace.inputs:
        if name not in args:
            continue
        if t.dtype == "z":
            # a size argument: its value is the dimension
            sizes[t.shape[0].name] = int(args[name])
            continue
        shape = np.shape(args[name])[np.ndim(args[name]) - len(t.shape) :]
        for d, n in zip(t.shape, shape):
            if isinstance(d, Dim):
                sizes[d.name] = (n - d.offset) // d.scale
    return sizes


def concrete_shape(shape, sizes):
    return tuple(
        (d.scale * sizes[d.name] + d.offset) if isinstance(d, Dim) else d for d in shape
    )


def _search(x, knots):
    """The bisection of the C++ binary_search for all events at once."""
    low = np.zeros(x.shape, dtype=np.int64)
    high = np.full(x.shape, len(knots), dtype=np.int64)
    result = np.zeros(x.shape, dtype=np.int64)
    active = np.ones(x.shape, dtype=bool)
    while active.any():
        active &= low <= high
        index = np.clip(low + (high - low) // 2, 0, len(knots) - 2)
        k_low, k_high = knots[index], knots[index + 1]
        hit = active & (k_low <= x) & (x <= k_high)
        miss = active & ~hit
        up = k_low < x
        result = np.where(hit, index, result)
        low = np.where(miss & up, index + 1, low)
        high = np.where(miss & ~up, index - 1, high)
        active &= ~hit
    return result


class _Run:
    def __init__(self, trace, args, out, event, dtype, sizes):
        self.args, self.out = args, out
        self.event, self.dtype, self.sizes = event, dtype, sizes
        self.types = dict(trace.inputs)
        self.otypes = dict(trace.outputs)
        self.tapes = {}
        # the events a loop with a count that differs per event still runs for
        self.mask = None

    def index(self, node, vals):
        """The index of a load or store: ints, and arrays of the event shape for
        indices that differ per event (gathers and scatters)."""
        spec = node.attr[1]
        idx = []
        for i in spec:
            if isinstance(i, tuple):
                v = vals[node.args[i[1]].id]
                if self.mask is not None and np.ndim(v):
                    # events a masked loop does not run for: any valid index
                    v = np.where(self.mask, v, 0)
                idx.append(np.asarray(v, dtype=np.int64) if np.ndim(v) else int(v))
            else:
                idx.append(i)
        return tuple(idx)

    def varying(self, idx, batched):
        """An index with per-event arrays as advanced indexing of the event
        grid, None if it has none."""
        if not any(np.ndim(i) for i in idx):
            return None
        idx = tuple(np.broadcast_to(i, self.event) for i in idx)
        if not batched:
            return idx
        return tuple(np.indices(self.event, sparse=True)) + idx

    def graph(self, graph, vals):
        """Evaluates the nodes of a graph; vals has its params already."""
        for n in graph.nodes:
            if n.op in ("param", "index"):
                continue
            a = [vals[x.id] for x in n.args]
            if n.op == "load":
                name = n.attr[0]
                # an output used as scratch memory is read back (scan(into=))
                if name in self.types:
                    # as the C++ arguments, in the type of the kernel argument
                    arr = np.asarray(self.args[name], dtype=NP_TYPES[n.dtype])
                else:
                    arr = self.out[name]
                idx = self.index(n, vals)
                single = name in self.types and self.types[name].single
                gather = self.varying(idx, not single)
                if gather is not None:
                    vals[n.id] = arr[gather]
                elif single:
                    vals[n.id] = np.broadcast_to(arr[idx], self.event)
                else:
                    # a copy: a later store to an output must not change it
                    vals[n.id] = arr[(Ellipsis,) + idx].copy()
            elif n.op == "const":
                vals[n.id] = NP_TYPES[n.dtype](n.attr)
            elif n.op == "size":
                vals[n.id] = np.int64(self.sizes[n.attr])
            elif n.op == "ftoi":
                with np.errstate(invalid="ignore"):
                    vals[n.id] = np.trunc(np.asarray(a[0])).astype(np.int64)
            elif n.op == "search":
                ktype = NP_TYPES[self.types[n.attr[0]].dtype]
                knots = np.asarray(self.args[n.attr[0]], dtype=ktype)
                vals[n.id] = _search(np.broadcast_to(a[0], self.event), knots)
            elif n.op == "itof":
                vals[n.id] = np.asarray(a[0]).astype(NP_TYPES[n.dtype])
            elif n.op == "cvt":
                vals[n.id] = np.asarray(a[0]).astype(NP_TYPES[n.dtype])
            elif n.op == "table":
                vals[n.id] = np.asarray(n.attr, dtype=NP_TYPES[n.dtype])[a[0]]
            elif n.op == "stop_grad":
                vals[n.id] = a[0]
            elif n.op == "store":
                self.store(n, vals, a[0])
            elif n.op == "tape_store":
                self.tapes[(*n.attr, int(a[1]))] = a[0]
            elif n.op == "tape_load":
                vals[n.id] = self.tapes[(*n.attr, int(a[0]))]
            elif n.op == "scan":
                vals[n.id] = self.scan(n, a)
            elif n.op == "proj":
                vals[n.id] = a[0][n.attr]
            else:
                v = _OPS[n.op](*a)
                if n.dtype == "s":
                    # numpy promotes mixed scalars, and erf is evaluated in double
                    v = np.asarray(v).astype(np.float32)
                vals[n.id] = v

    def scan(self, node, a):
        body = node.attr
        counts = np.asarray(a[0])
        # a count that differs per event: up to the largest, masked
        varying = counts.ndim and not (counts == counts.flat[0]).all()
        count = int(counts.max()) if varying else int(counts.flat[0])
        n_carry = len(body.carries)
        carries = list(a[1 : 1 + n_carry])
        free = a[1 + n_carry :]
        outer = self.mask
        order = range(count - 1, -1, -1) if body.reverse else range(count)
        for i in order:
            vals = {body.index.id: np.int64(i)}
            for p, c in zip(body.carries, carries):
                vals[p.id] = c
            for p, f in zip(body.free, free):
                vals[p.id] = f
            active = None
            if varying:
                active = np.broadcast_to(i < counts, self.event)
                self.mask = active if outer is None else active & outer
            self.graph(body.graph, vals)
            self.mask = outer
            new = [vals[c.id] for c in body.new_carries]
            if active is not None:
                new = [np.where(active, x, c) for x, c in zip(new, carries)]
            carries = new
        return carries

    def store(self, node, vals, value):
        name, _, mode = node.attr
        idx = self.index(node, vals)
        value = np.broadcast_to(value, self.event)
        target = self.out[name]
        single = self.otypes[name].single
        if self.mask is not None:
            # stores in a masked loop: unchanged for the events it does not run
            if single or mode == "add":
                value = np.where(self.mask, value, 0)
            else:
                gather = self.varying(idx, True)
                old = (
                    target[gather] if gather is not None else target[(Ellipsis,) + idx]
                )
                value = np.where(self.mask, value, old)
        scatter = self.varying(idx, not single)
        if scatter is not None:
            if single:
                np.add.at(target, scatter, value)
            elif mode == "add":
                target[scatter] += value
            else:
                target[scatter] = value
            return
        if single:
            # a single output (gradient of a single input) sums over the batch
            target[idx] += value.sum()
        elif mode == "add":
            target[(Ellipsis,) + idx] += value
        else:
            target[(Ellipsis,) + idx] = value


def run(trace, args, accumulate=None):
    """Evaluate a trace. `args` maps argument names to arrays. Returns a dict of
    output arrays; with `accumulate` (dict of arrays) the outputs are added to
    copies of those instead of zeros."""
    types = dict(trace.inputs)
    batch = None
    for name, arr in args.items():
        if name in types and not types[name].single:
            batch = len(arr)
    if batch is None:
        raise ValueError("need at least one batched argument")
    # every value has the shape of one event entry: the batch and the extra
    # dimensions of the ellipsis arguments, the same for all of them
    event = (batch,)
    for name, t in trace.inputs:
        if t.ellipsis and not t.single and name in args:
            arr = np.asarray(args[name])
            event = arr.shape[: arr.ndim - len(t.shape)]
    dtype = np.float64
    sizes = sizes_of(trace, args)
    out = {}
    for oname, otype in trace.outputs:
        np_dtype = NP_TYPES[otype.dtype]
        if accumulate is not None and oname in accumulate:
            out[oname] = np.array(accumulate[oname], dtype=np_dtype, copy=True)
        else:
            shape = concrete_shape(otype.shape, sizes)
            out[oname] = np.zeros(
                shape if otype.single else event + shape, dtype=np_dtype
            )
    vals = {}
    with np.errstate(all="ignore"):
        _Run(trace, args, out, event, dtype, sizes).graph(trace.graph, vals)
    otypes = dict(trace.outputs)
    for (oname, idx), node in trace.out_nodes.items():
        value = np.broadcast_to(vals[node.id], event)
        if otypes[oname].single:
            out[oname][idx] += value.sum()
            continue
        target = (Ellipsis,) + idx
        if accumulate is not None and oname in accumulate:
            out[oname][target] += value
        else:
            out[oname][target] = value
    return out

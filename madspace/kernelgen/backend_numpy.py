"""Interpreting backend on numpy arrays, for debugging and as a test reference.

Arrays have the batch dimension first; single arguments have no batch dimension.
"""

import numpy as np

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
    # C++ semantics, NaN handling included: max(a, b) = a > b ? a : b
    "max": lambda a, b: np.where(a > b, a, b),
    "min": lambda a, b: np.where(a < b, a, b),
}  # fmt: skip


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
    dtype = np.result_type(*[np.asarray(a).dtype for a in args.values()])
    if not np.issubdtype(dtype, np.floating):
        dtype = np.float64
    vals = {}
    with np.errstate(all="ignore"):
        for n in trace.nodes:
            if n.op == "load":
                name, idx = n.attr
                arr = np.asarray(args[name])
                if types[name].single:
                    vals[n.id] = np.broadcast_to(arr[idx], event)
                else:
                    vals[n.id] = arr[(Ellipsis,) + idx]
            elif n.op == "const":
                consts = {"b": bool, "i": np.int64, "f": dtype.type}
                vals[n.id] = consts[n.dtype](n.attr)
            elif n.op == "stop_grad":
                vals[n.id] = vals[n.args[0].id]
            else:
                vals[n.id] = _OPS[n.op](*[vals[a.id] for a in n.args])
    out = {}
    for oname, otype in trace.outputs:
        if accumulate is not None and oname in accumulate:
            out[oname] = np.array(accumulate[oname], dtype=dtype, copy=True)
        else:
            np_dtype = dtype if otype.dtype == "f" else np.int64
            out[oname] = np.zeros(event + otype.shape, dtype=np_dtype)
    otypes = dict(trace.outputs)
    for oname, otype in trace.outputs:
        if otype.single and not (accumulate is not None and oname in accumulate):
            out[oname] = np.zeros(otype.shape, dtype=out[oname].dtype)
    for (oname, idx), node in trace.out_nodes.items():
        value = np.broadcast_to(vals[node.id], event)
        if otypes[oname].single:
            # a single output (gradient of a single input) sums over the batch
            out[oname][idx] += value.sum()
            continue
        target = (Ellipsis,) + idx
        if accumulate is not None and oname in accumulate:
            out[oname][target] += value
        else:
            out[oname][target] = value
    return out

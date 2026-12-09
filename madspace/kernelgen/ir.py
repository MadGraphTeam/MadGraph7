"""Traced kernel IR.

A kernel is a Python function over proxy values. Calling it records every
operation into a `Graph` of SSA `Node`s, so Python acts as the metaprogramming
layer: helper functions are inlined and loops over Python ints are unrolled.
Values that differ per event can not steer Python control flow, use `where`.

Loops over a size known only at run time are `scan` nodes: their body is a
nested Graph with the loop index, the carried values and the outer values it
uses (free values) as `param` nodes, see dsl.scan.
"""

import math
import struct

# ops with a boolean result
BOOL_OPS = {"lt", "le", "eq", "ne", "and", "or", "not", "isnan"}
# elementwise math functions, name -> number of arguments
MATH_FUNCS = {
    "sqrt": 1, "sin": 1, "cos": 1, "tan": 1, "atan": 1, "acos": 1, "asinh": 1,
    "atanh": 1, "sinh": 1, "cosh": 1, "tanh": 1, "exp": 1, "expm1": 1, "log": 1,
    "log1p": 1, "fabs": 1, "erf": 1, "atan2": 2, "pow": 2, "max": 2, "min": 2,
}  # fmt: skip
# ops that also take integers; an int and a float never mix
INT_OPS = {"add", "sub", "mul", "neg", "lt", "le", "eq", "ne", "where", "const", "load"}
# ops without a type check: loops, run-time sizes, stores and conversions
STRUCTURAL = {
    "size", "index", "param", "scan", "proj", "store", "tape_store", "tape_load",
    "itof", "ftoi", "cvt", "table", "search",
}  # fmt: skip
# float dtypes: "f" double, "s" single precision
FLOATS = ("f", "s")
# constant folding in single precision: the operations that IEEE rounds
# correctly, so that folding in double and rounding gives the float result
_FOLD_FLOAT32 = {"add", "sub", "mul", "div", "neg", "sqrt", "fabs", "max", "min",
                 "lt", "le", "eq", "ne", "itof", "cvt"}  # fmt: skip
# ops with a side effect, never merged or removed as unused
EFFECTS = {"store", "tape_store"}
# not max and min: a > b ? a : b depends on the order for NaN and signed zeros
COMMUTATIVE = {"add", "mul", "eq", "ne", "and", "or"}


class Node:
    """One SSA value. `dtype` is "f" (double), "s" (float), "i" (int) or "b"
    (bool)."""

    __slots__ = ("op", "args", "dtype", "attr", "id", "graph")

    def __init__(self, op, args, dtype, attr):
        self.op, self.args, self.dtype, self.attr = op, args, dtype, attr

    def __add__(a, b):
        return emit("add", a, b)

    def __radd__(a, b):
        return emit("add", b, a)

    def __sub__(a, b):
        return emit("sub", a, b)

    def __rsub__(a, b):
        return emit("sub", b, a)

    def __mul__(a, b):
        return emit("mul", a, b)

    def __rmul__(a, b):
        return emit("mul", b, a)

    def __truediv__(a, b):
        return emit("div", a, b)

    def __rtruediv__(a, b):
        return emit("div", b, a)

    def __neg__(a):
        return emit("neg", a)

    def __pos__(a):
        return a

    def __lt__(a, b):
        return emit("lt", a, b)

    def __le__(a, b):
        return emit("le", a, b)

    def __gt__(a, b):
        return emit("lt", b, a)

    def __ge__(a, b):
        return emit("le", b, a)

    def __eq__(a, b):
        return emit("eq", a, b)

    def __ne__(a, b):
        return emit("ne", a, b)

    def __and__(a, b):
        return emit("and", a, b)

    def __rand__(a, b):
        return emit("and", b, a)

    def __or__(a, b):
        return emit("or", a, b)

    def __ror__(a, b):
        return emit("or", b, a)

    def __invert__(a):
        return emit("not", a)

    def __bool__(self):
        raise TypeError(
            "a per-event value can not steer Python control flow, use where()"
        )

    __hash__ = object.__hash__

    def __repr__(self):
        return f"%{self.id}={self.op}{tuple(a.id for a in self.args)}{self.attr or ''}"


class Graph:
    """Nodes in creation order, which is a topological order. A loop body has
    the enclosing graph as parent; `free` maps the id of an outer node it uses to
    (outer node, param node), `effects` are its stores and loops with stores."""

    def __init__(self, parent=None):
        self.nodes = []
        self._cse = {}
        self.parent = parent
        self.free = {}
        self.effects = []

    def add(self, node):
        node.id = len(self.nodes)
        node.graph = self
        self.nodes.append(node)
        return node


def add_effect(graph, node):
    """Adds a node to the effects of its graph once (by identity: == on nodes
    builds a comparison)."""
    if not any(x is node for x in graph.effects):
        graph.effects.append(node)


def drop_effect(graph, node):
    graph.effects[:] = [x for x in graph.effects if x is not node]


def has_effect(graph, node):
    return any(x is node for x in graph.effects)


def stored_names(graph):
    """Arguments that stores of a graph or of its loops write to."""
    names = set()
    for n in graph.effects:
        if n.op == "store":
            names.add(n.attr[0])
        elif n.op == "scan":
            names |= stored_names(n.attr.graph)
    return names


def _forget_loads(graph, names):
    """Loads of names are not reused after a store to them."""
    for key in [k for k in graph._cse if k[0] == "load" and k[2][0] in names]:
        del graph._cse[key]


def capture(graph, node):
    """`node` as seen from `graph`: itself, or a param for a node of an
    enclosing graph."""
    if node.graph is graph:
        return node
    if graph.parent is None:
        raise ValueError(f"{node} belongs to another kernel")
    outer = capture(graph.parent, node)
    entry = graph.free.get(outer.id)
    if entry is None:
        param = graph.add(Node("param", (), outer.dtype, ("free", len(graph.free))))
        entry = graph.free[outer.id] = (outer, param)
    return entry[1]


_graphs = []


def current_graph():
    if not _graphs:
        raise RuntimeError("kernel operation outside of a traced kernel")
    return _graphs[-1]


class tracing:
    """Context manager that makes `graph` the target of all emitted nodes."""

    def __init__(self, graph):
        self.graph = graph

    def __enter__(self):
        _graphs.append(self.graph)
        return self.graph

    def __exit__(self, *exc):
        _graphs.pop()


_float_dtypes = ["f"]


def float_dtype():
    """The float type of Python numbers and of new floats (itof) in the kernel
    being traced: "s" in the single-precision version of a kernel."""
    return _float_dtypes[-1]


class precision:
    """Context manager for the float type of a traced kernel."""

    def __init__(self, dtype):
        self.dtype = dtype

    def __enter__(self):
        _float_dtypes.append(self.dtype)

    def __exit__(self, *exc):
        _float_dtypes.pop()


def round_float32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def is_node(x):
    return isinstance(x, Node)


def const(value, dtype=None):
    if dtype is None:
        dtype = "b" if isinstance(value, bool) else float_dtype()
    if dtype == "s":
        value = round_float32(float(value))
    else:
        value = {"b": bool, "i": int, "f": float}[dtype](value)
    return emit("const", attr=value, dtype=dtype)


def _lift(x, int_context=False, float_context=None):
    if isinstance(x, Node):
        return x
    if isinstance(x, (bool, int, float)):
        # a Python int next to an integer value is an integer constant, a
        # number next to a float value has its precision
        is_int = isinstance(x, int) and not isinstance(x, bool)
        if int_context and is_int:
            return const(x, "i")
        if isinstance(x, bool):
            return const(x)
        return const(x, float_context)
    raise TypeError(f"can not use {type(x).__name__} in a kernel expression")


def _check_types(op, args):
    values = args[1:] if op == "where" else args
    dtypes = {a.dtype for a in values}
    if "i" in dtypes:
        if op not in INT_OPS:
            raise TypeError(f"{op} does not take integers")
        if dtypes & set(FLOATS):
            raise TypeError(f"{op}: integer and float operands")
    if "f" in dtypes and "s" in dtypes:
        raise TypeError(f"{op}: double and float operands, convert one explicitly")


def emit(op, *args, attr=None, dtype=None):
    """Append a node, after constant folding, identities and CSE."""
    graph = current_graph()
    values = args[1:] if op == "where" else args
    int_context = any(isinstance(a, Node) and a.dtype == "i" for a in values)
    floats = [a.dtype for a in values if isinstance(a, Node) and a.dtype in FLOATS]
    float_context = floats[0] if floats else None
    args = tuple(
        capture(
            graph,
            _lift(a, int_context and (op != "where" or k > 0), float_context),
        )
        for k, a in enumerate(args)
    )
    if op not in STRUCTURAL:
        _check_types(op, args)
    if dtype is None:
        if op in BOOL_OPS:
            dtype = "b"
        elif op == "itof":
            dtype = float_dtype()
        elif op == "where":
            dtype = args[1].dtype
        else:
            dtype = args[0].dtype if args else "f"
    if op in EFFECTS or op in ("scan", "param", "index"):
        node = graph.add(Node(op, args, dtype, attr))
        if op in EFFECTS:
            graph.effects.append(node)
        if op == "store":
            _forget_loads(graph, {attr[0]})
        elif op == "scan":
            _forget_loads(graph, stored_names(attr.graph))
        return node
    folded = _simplify(op, args, attr)
    if folded is not None:
        return folded
    if op in COMMUTATIVE and args[0].id > args[1].id:
        key_args = (args[1].id, args[0].id)
    else:
        key_args = tuple(a.id for a in args)
    key = (op, key_args, attr, dtype)
    node = graph._cse.get(key)
    if node is None:
        node = graph.add(Node(op, args, dtype, attr))
        graph._cse[key] = node
    return node


def _is_const(n, value=None):
    return n.op == "const" and (value is None or n.attr == value)


def _simplify(op, args, attr):
    # Only rewrites that are exact in IEEE arithmetic: x*1, x+0 (not for -0),
    # x-0, x/1, where on a constant mask, double negation. Pure-constant
    # expressions are folded in Python doubles, as the C++ compiler would.
    if op == "const":
        return None
    if args and all(_is_const(a) for a in args) and op in _FOLD:
        dtype = "b" if op in BOOL_OPS else float_dtype() if op == "itof" else None
        dtype = dtype or args[-1].dtype
        if "s" in {a.dtype for a in args} | {dtype} and op not in _FOLD_FLOAT32:
            return None
        try:
            value = _FOLD[op](*[a.attr for a in args])
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
        return const(value, dtype)
    if op == "mul":
        if _is_const(args[1], 1.0):
            return args[0]
        if _is_const(args[0], 1.0):
            return args[1]
    if op in ("sub", "div") and _is_const(args[1], 1.0 if op == "div" else 0.0):
        return args[0]
    if op == "neg" and args[0].op == "neg":
        return args[0].args[0]
    if op == "where" and _is_const(args[0]):
        return args[1] if args[0].attr else args[2]
    if op == "where" and args[1] is args[2]:
        return args[1]
    if op in ("and", "or") and any(_is_const(a) for a in args):
        c, other = (args[0], args[1]) if _is_const(args[0]) else (args[1], args[0])
        if op == "and":
            return other if c.attr else c
        return c if c.attr else other
    return None


def _cmax(a, b):
    return a if a > b else b


def _cmin(a, b):
    return a if a < b else b


_FOLD = {
    "add": lambda a, b: a + b,
    "sub": lambda a, b: a - b,
    "mul": lambda a, b: a * b,
    "div": lambda a, b: a / b,
    "neg": lambda a: -a,
    "itof": float,
    "ftoi": lambda a: int(a),
    "lt": lambda a, b: a < b,
    "le": lambda a, b: a <= b,
    "eq": lambda a, b: a == b,
    "ne": lambda a, b: a != b,
    "not": lambda a: not a,
    "sqrt": math.sqrt,
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "atan": math.atan,
    "log": math.log,
    "exp": math.exp,
    "fabs": abs,
    "atan2": math.atan2,
    "pow": math.pow,
    "max": _cmax,
    "min": _cmin,
}


def topo_live(roots):
    """Ids of all nodes of one graph the roots depend on."""
    live, stack = set(), list(roots)
    while stack:
        n = stack.pop()
        if n.id not in live:
            live.add(n.id)
            stack.extend(n.args)
    return live

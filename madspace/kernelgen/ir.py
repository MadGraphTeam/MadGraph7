"""Traced kernel IR.

A kernel is a Python function over proxy values. Calling it records every
operation into a `Graph` of SSA `Node`s, so Python acts as the metaprogramming
layer: helper functions are inlined and loops over Python ints are unrolled.
Values that differ per event can not steer Python control flow, use `where`.
"""

import math

# ops with a boolean result
BOOL_OPS = {"lt", "le", "eq", "ne", "and", "or", "not", "isnan"}
# elementwise math functions, name -> number of arguments
MATH_FUNCS = {
    "sqrt": 1, "sin": 1, "cos": 1, "tan": 1, "atan": 1, "acos": 1, "asinh": 1,
    "atanh": 1, "sinh": 1, "cosh": 1, "tanh": 1, "exp": 1, "expm1": 1, "log": 1,
    "log1p": 1, "fabs": 1, "erf": 1, "atan2": 2, "pow": 2, "max": 2, "min": 2,
}  # fmt: skip
# not max and min: a > b ? a : b depends on the order for NaN and signed zeros
COMMUTATIVE = {"add", "mul", "eq", "ne", "and", "or"}


class Node:
    """One SSA value. `dtype` is "f" (float), "i" (int) or "b" (bool)."""

    __slots__ = ("op", "args", "dtype", "attr", "id")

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
    def __init__(self):
        self.nodes = []
        self._cse = {}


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


def is_node(x):
    return isinstance(x, Node)


def const(value, dtype=None):
    if dtype is None:
        dtype = "b" if isinstance(value, bool) else "f"
    value = bool(value) if dtype == "b" else float(value)
    return emit("const", attr=value, dtype=dtype)


def _lift(x):
    if isinstance(x, Node):
        return x
    if isinstance(x, (bool, int, float)):
        return const(x)
    raise TypeError(f"can not use {type(x).__name__} in a kernel expression")


def emit(op, *args, attr=None, dtype=None):
    """Append a node, after constant folding, identities and CSE."""
    graph = current_graph()
    args = tuple(_lift(a) for a in args)
    if dtype is None:
        if op in BOOL_OPS:
            dtype = "b"
        elif op == "where":
            dtype = args[1].dtype
        else:
            dtype = args[0].dtype if args else "f"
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
        node = Node(op, args, dtype, attr)
        node.id = len(graph.nodes)
        graph.nodes.append(node)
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
        try:
            value = _FOLD[op](*[a.attr for a in args])
        except (ValueError, ZeroDivisionError, OverflowError):
            return None
        return const(value, "b" if op in BOOL_OPS else "f")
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
    """Ids of all nodes the roots depend on."""
    live, stack = set(), list(roots)
    while stack:
        n = stack.pop()
        if n.id not in live:
            live.add(n.id)
            stack.extend(n.args)
    return live

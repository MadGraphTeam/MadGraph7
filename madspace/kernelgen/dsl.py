"""User-facing kernel language: argument types, math functions, @kernel."""

import builtins
import inspect
import math

from . import ir
from .ir import Node, emit, is_node

PI = 3.14159265358979323846
EPS = 1e-12
EPS2 = 1e-24
# The smallest normal double, the floor of quantities such as 1 - x that have
# to stay positive and normal where a power of a random number underflows.
SMALLEST_NORMAL = 2.2250738585072014e-308


class ArgType:
    """Argument annotation: dtype ("f" or "i"), per-event shape, whether the
    argument is single (one value for the whole batch, no batch dimension) and
    whether it has extra leading dimensions (an ellipsis, `...` in the yaml).

    F is a float per event, F[4] a four-vector, FS a single float, I an int.
    F[..., 4] is a four-vector for every entry of the extra dimensions, F[...]
    a float for each; the kernel body sees one entry, the generated code loops
    over the extra dimensions."""

    def __init__(self, dtype, shape=(), single=False, ellipsis=False):
        self.dtype, self.shape, self.single = dtype, tuple(shape), single
        self.ellipsis = ellipsis

    def __getitem__(self, shape):
        shape = shape if isinstance(shape, tuple) else (shape,)
        ellipsis = self.ellipsis
        if shape and shape[0] is Ellipsis:
            if self.shape or ellipsis:
                raise TypeError("the ellipsis comes before every dimension")
            shape, ellipsis = shape[1:], True
        return ArgType(self.dtype, self.shape + shape, self.single, ellipsis)

    def _key(self):
        return (self.dtype, self.shape, self.single, self.ellipsis)

    def __eq__(self, other):
        return isinstance(other, ArgType) and self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    @property
    def size(self):
        return math.prod(self.shape)

    def __repr__(self):
        name = {"f": "F", "i": "I"}[self.dtype] + ("S" if self.single else "")
        dims = (["..."] if self.ellipsis else []) + [str(d) for d in self.shape]
        return name + (f"[{', '.join(dims)}]" if dims else "")


F = ArgType("f")
FS = ArgType("f", single=True)
I = ArgType("i")
IS = ArgType("i", single=True)


def _unary(op, py_func):
    def func(x):
        if is_node(x):
            return emit(op, x)
        return py_func(x)

    func.__name__ = op
    return func


def _binary(op, py_func):
    def func(x, y):
        if is_node(x) or is_node(y):
            return emit(op, x, y)
        return py_func(x, y)

    func.__name__ = op
    return func


sqrt = _unary("sqrt", math.sqrt)
sin = _unary("sin", math.sin)
cos = _unary("cos", math.cos)
tan = _unary("tan", math.tan)
atan = _unary("atan", math.atan)
acos = _unary("acos", math.acos)
asinh = _unary("asinh", math.asinh)
atanh = _unary("atanh", math.atanh)
sinh = _unary("sinh", math.sinh)
cosh = _unary("cosh", math.cosh)
tanh = _unary("tanh", math.tanh)
exp = _unary("exp", math.exp)
expm1 = _unary("expm1", math.expm1)
log = _unary("log", math.log)
log1p = _unary("log1p", math.log1p)
fabs = _unary("fabs", abs)
erf = _unary("erf", math.erf)
atan2 = _binary("atan2", math.atan2)
pow = _binary("pow", math.pow)
# C++ semantics: max(a, b) = a > b ? a : b
max = _binary("max", lambda a, b: a if a > b else b)
min = _binary("min", lambda a, b: a if a < b else b)


def where(cond, a, b):
    """Elementwise select, the only per-event branch."""
    if not is_node(cond):
        return a if cond else b
    return emit("where", cond, a, b)


# base^exponent, zero for a base that is not positive or not a number. The
# base is replaced before pow sees it: with a fractional exponent a negative
# base gives NaN, and one NaN in a SIMD lane is enough to spoil the whole
# batch.
def positive_pow(base, exponent):
    positive = base > 0.0
    return where(positive, pow(where(positive, base, 1.0), exponent), 0.0)


def iconst(value):
    """An integer constant, for integer outputs that are not computed from inputs."""
    return ir.const(value, "i")


def stop_gradient(x):
    """Identity in the forward pass, zero derivative in the backward pass."""
    return emit("stop_grad", x) if is_node(x) else x


# ------------------------------------------------------------------- kernels

REGISTRY = {}


class KernelDef:
    """A kernel function with its signature, traced on demand."""

    def __init__(self, fn, name, inputs, outputs):
        self.fn, self.name = fn, name
        self.inputs = inputs  # [(name, ArgType)]
        self.outputs = outputs  # [(name, ArgType)]
        self._trace = None
        self.backward_fn = None

    def trace(self):
        if self._trace is None:
            self._trace = trace(self)
        return self._trace

    def backward(self, fn):
        """Register a hand-written backward kernel instead of the generated one.
        `fn(*stored_args, *output_grads)` returns the input grads (None for none)."""
        self.backward_fn = fn
        return fn


def kernel(fn=None, *, name=None):
    """Declare a kernel. Inputs come from the parameter annotations, outputs from
    the return annotation, a dict of name -> ArgType. The function returns the
    outputs as a dict, a tuple or a single value."""

    def wrap(fn):
        sig = inspect.signature(fn)
        inputs = []
        for pname, param in sig.parameters.items():
            ann = param.annotation
            if not isinstance(ann, ArgType):
                raise TypeError(f"{fn.__name__}: parameter {pname} needs a type")
            inputs.append((pname, ann))
        ret = sig.return_annotation
        if not isinstance(ret, dict):
            raise TypeError(f"{fn.__name__}: return annotation must be a dict")
        outputs = list(ret.items())
        batched = [t for _, t in inputs + outputs if not t.single]
        if any(t.ellipsis for t in batched) and not all(t.ellipsis for t in batched):
            # they share the extra dimensions
            raise TypeError(f"{fn.__name__}: an ellipsis on all batched arguments")
        kdef = KernelDef(fn, name or fn.__name__, inputs, outputs)
        if kdef.name in REGISTRY:
            raise ValueError(f"kernel {kdef.name} defined twice")
        REGISTRY[kdef.name] = kdef
        return kdef

    return wrap(fn) if fn is not None else wrap


class Trace:
    """A traced kernel: graph, plus output nodes keyed by (output, index)."""

    def __init__(self, name, inputs, outputs, graph, out_nodes):
        self.name, self.inputs, self.outputs = name, inputs, outputs
        self.graph, self.out_nodes = graph, out_nodes

    @property
    def nodes(self):
        return self.graph.nodes

    @property
    def ellipsis(self):
        """Whether the arguments have extra leading dimensions."""
        return any(t.ellipsis for _, t in self.inputs + self.outputs)


def make_proxy(name, arg_type, prefix=()):
    """Nested lists of load nodes for one argument."""
    shape = arg_type.shape[len(prefix) :]
    if not shape:
        return emit(
            "load", attr=(name, prefix), dtype=arg_type.dtype if arg_type else "f"
        )
    return [make_proxy(name, arg_type, prefix + (i,)) for i in range(shape[0])]


def flatten_value(value, arg_type, name):
    """(index, node) pairs of a returned nested list, checked against its type."""
    out = []

    def rec(v, prefix):
        depth = len(prefix)
        if depth == len(arg_type.shape):
            if isinstance(v, (list, tuple)):
                raise ValueError(f"output {name}: too many dimensions")
            node = v if is_node(v) else ir.const(v)
            if arg_type.dtype == "f" and node.dtype != "f":
                raise TypeError(f"output {name}: expected float")
            out.append((prefix, node))
            return
        if len(v) != arg_type.shape[depth]:
            raise ValueError(
                f"output {name}: dimension {depth} has size {len(v)}, "
                f"expected {arg_type.shape[depth]}"
            )
        for i, x in enumerate(v):
            rec(x, prefix + (i,))

    rec(value, ())
    return out


def trace(kdef):
    graph = ir.Graph()
    with ir.tracing(graph):
        args = [make_proxy(n, t) for n, t in kdef.inputs]
        result = kdef.fn(*args)
        if isinstance(result, dict):
            if list(result) != [n for n, _ in kdef.outputs]:
                raise ValueError(f"{kdef.name}: returned outputs {list(result)}")
            values = list(result.values())
        elif isinstance(result, tuple) and len(kdef.outputs) > 1:
            values = list(result)
        else:
            values = [result]
        out_nodes = {}
        for (oname, otype), value in builtins.zip(kdef.outputs, values):
            for idx, node in flatten_value(value, otype, oname):
                out_nodes[(oname, idx)] = node
    return Trace(kdef.name, kdef.inputs, kdef.outputs, graph, out_nodes)

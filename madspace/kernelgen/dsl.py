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


class Dim:
    """A dimension whose size is known at run time, `scale * name + offset`.
    Dim("b") + 1 is the size b + 1; the generated code reads b from the
    arguments."""

    def __init__(self, name, scale=1, offset=0):
        self.name, self.scale, self.offset = name, scale, offset

    def __add__(self, k):
        return Dim(self.name, self.scale, self.offset + k)

    def __sub__(self, k):
        return Dim(self.name, self.scale, self.offset - k)

    def __rmul__(self, k):
        return Dim(self.name, self.scale * k, self.offset * k)

    def _key(self):
        return (self.name, self.scale, self.offset)

    def __eq__(self, other):
        return isinstance(other, Dim) and self._key() == other._key()

    def __hash__(self):
        return hash(self._key())

    def __repr__(self):
        scale = "" if self.scale == 1 else str(self.scale)
        offset = f"{self.offset:+d}" if self.offset else ""
        return f"{scale}{self.name}{offset}"

    def value(self):
        """The size as an integer value in the kernel."""
        n = emit("size", attr=self.name, dtype="i")
        if self.scale != 1:
            n = n * self.scale
        return n + self.offset if self.offset else n


class ArgType:
    """Argument annotation: dtype ("f" double, "s" float or "i"), per-event shape, whether the
    argument is single (one value for the whole batch, no batch dimension) and
    whether it has extra leading dimensions (an ellipsis, `...` in the yaml).

    Float is a float per event, Float[4] a four-vector, SingleFloat a single
    float, Int an int. Float32 is single precision; in a kernel with
    precisions, Float has the precision of each version.
    Float[..., 4] is a four-vector for every entry of the extra dimensions,
    Float[...] a float for each; the kernel body sees one entry, the generated
    code loops over the extra dimensions. Float[n, 4] with n = Dim("n") has n
    four-vectors,
    a number known at run time; the body indexes it with loop indices."""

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

    @property
    def static(self):
        """Whether every per-event dimension has a fixed size."""
        return all(isinstance(d, int) for d in self.shape)

    def __repr__(self):
        name = {"f": "Float", "s": "Float32", "i": "Int", "z": "Size"}[self.dtype]
        if self.single and self.dtype != "z":
            name = "Single" + name
        dims = (["..."] if self.ellipsis else []) + [str(d) for d in self.shape]
        return name + (f"[{', '.join(dims)}]" if dims else "")


Float = ArgType("f")
SingleFloat = ArgType("f", single=True)
Float32 = ArgType("s")
Int = ArgType("i")
SingleInt = ArgType("i", single=True)
# a size argument of the yaml ([size, k]): Size[k] sets the run-time dimension
# k of the outputs; its value is not read
Size = ArgType("z", single=True)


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


def table(values, index):
    """values[index] for a constant list of floats and an integer index that is
    the same for all events of a batch in vector code (it may depend on loop
    indices and sizes)."""
    values = tuple(float(v) for v in values)
    if not is_node(index):
        return values[index]
    if index.op == "const":
        return ir.const(values[index.attr], ir.float_dtype())
    return emit("table", index, attr=values, dtype=ir.float_dtype())


def isnan(x):
    return emit("isnan", x) if is_node(x) else math.isnan(x)


def ftoi(x):
    """A float as an integer, rounded towards zero (a C++ conversion)."""
    return emit("ftoi", x, dtype="i") if is_node(x) else int(x)


def search(x, knots):
    """The index i of a segment knots[i] <= x <= knots[i + 1] by bisection, the
    first one it finds (at a knot either neighbour), 0 if there is none (x not
    a number). knots: a single one-dimensional argument."""
    if not isinstance(knots, ArrayProxy) or knots.prefix or knots.arg_type.dtype \
            not in ir.FLOATS or not knots.arg_type.single or len(knots.arg_type.shape) != 1:  # fmt: skip
        raise TypeError("search: knots must be a single one-dimensional float argument")
    return emit("search", x, knots.size, attr=(knots.name, ()), dtype="i")


def itof(x):
    """An integer as a float of the kernel's precision."""
    return emit("itof", x) if is_node(x) else float(x)


def to_float32(x):
    """A double rounded to single precision."""
    return emit("cvt", x, dtype="s")


def to_float64(x):
    """A float in double precision."""
    return emit("cvt", x, dtype="f")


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

    def __init__(self, fn, name, inputs, outputs, float_dtype="f"):
        self.fn, self.name = fn, name
        self.inputs = inputs  # [(name, ArgType)]
        self.outputs = outputs  # [(name, ArgType)]
        self.float_dtype = float_dtype  # of Python numbers in the kernel
        self._trace = None
        self.backward_fn = None
        self.batch_inner, self.autovectorize = False, True  # see kernel
        self.versions = [self]  # one per precision

    def trace(self):
        if self._trace is None:
            with ir.precision(self.float_dtype):
                self._trace = trace(self)
            self._trace.float_dtype = self.float_dtype
            self._trace.kdef = self
        return self._trace

    def trace_for_autodiff(self):
        """The trace with the elements of loops that later loops read back
        recomputed instead of loaded from the outputs."""
        with ir.precision(self.float_dtype), recompute_read_back():
            result = trace(self)
        result.float_dtype = self.float_dtype
        return result

    def backward(self, fn):
        """Register a hand-written backward kernel instead of the generated one,
        see trace_backward."""
        for version in self.versions:
            version.backward_fn = fn
        return fn


PRECISIONS = {"float32": "s", "float64": "f"}


def _with_precision(args, dtype):
    return [(n, ArgType(dtype, t.shape, t.single, t.ellipsis) if t.dtype == "f" else t)
            for n, t in args]  # fmt: skip


def kernel(
    fn=None, *, name=None, precisions=None, batch_inner=False, autovectorize=True
):
    """Declare a kernel. Inputs come from the parameter annotations, outputs from
    the return annotation, a dict of name -> ArgType. The function returns the
    outputs as a dict, a tuple or a single value.

    precisions: e.g. ("float32", "float64"), as `precision` in the yaml: one
    kernel <name>_<precision> per entry, in which Float and Python numbers have that
    precision. The decorator returns the first.

    batch_inner: for a kernel that is one loop over a dimension of independent
    entries (a generate or scan without carries, as for an instruction with
    dims: 2 in the yaml), the scalar code runs the batch loop inside that loop,
    as the hand-written kernels iterate such dimensions like the batch.

    autovectorize=False: the scalar code is compiled without the compiler's loop
    vectorization (gcc), for kernels with short loops that it makes slower (such
    as the conditional reduction over the few bins of a VEGAS grid)."""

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
        base = name or fn.__name__
        if precisions is None:
            kdefs = [KernelDef(fn, base, inputs, outputs)]
        else:
            kdefs = [
                KernelDef(
                    fn,
                    f"{base}_{p}",
                    _with_precision(inputs, PRECISIONS[p]),
                    _with_precision(outputs, PRECISIONS[p]),
                    PRECISIONS[p],
                )  # fmt: skip
                for p in precisions
            ]
        for kdef in kdefs:
            kdef.versions = kdefs
            kdef.batch_inner, kdef.autovectorize = batch_inner, autovectorize
            if kdef.name in REGISTRY:
                raise ValueError(f"kernel {kdef.name} defined twice")
            REGISTRY[kdef.name] = kdef
        return kdefs[0]

    return wrap(fn) if fn is not None else wrap


class Trace:
    """A traced kernel: graph, plus output nodes keyed by (output, index)."""

    def __init__(self, name, inputs, outputs, graph, out_nodes, float_dtype="f"):
        self.name, self.inputs, self.outputs = name, inputs, outputs
        self.graph, self.out_nodes = graph, out_nodes
        self.float_dtype = float_dtype
        self.batch_inner, self.autovectorize = False, True  # see kernel

    @property
    def effects(self):
        """Loops that store outputs, and stores at run-time indices."""
        return self.graph.effects

    @property
    def roots(self):
        return list(self.out_nodes.values()) + self.effects

    @property
    def nodes(self):
        return self.graph.nodes

    @property
    def ellipsis(self):
        """Whether the arguments have extra leading dimensions."""
        return any(t.ellipsis for _, t in self.inputs + self.outputs)


def index_spec(prefix, first_arg=0):
    """Index of a load or store: ints, and ("a", j) for an index that is the
    value args[j] of the node. Returns (spec, dynamic index values)."""
    spec, dyn = [], []
    for i in prefix:
        if is_node(i):
            if i.dtype != "i":
                raise TypeError("an index must be an integer")
            spec.append(("a", first_arg + len(dyn)))
            dyn.append(i)
        else:
            spec.append(int(i))
    return tuple(spec), dyn


class ArrayProxy:
    """An argument dimension of run-time size, indexed by integer values."""

    def __init__(self, name, arg_type, prefix):
        self.name, self.arg_type, self.prefix = name, arg_type, prefix
        self.dim = arg_type.shape[len(prefix)]

    def __getitem__(self, i):
        return make_proxy(self.name, self.arg_type, self.prefix + (i,))

    @property
    def size(self):
        return self.dim.value()

    def __iter__(self):
        raise TypeError("loop over a run-time dimension with scan, fold or generate")


def make_proxy(name, arg_type, prefix=()):
    """Nested lists of load nodes for one argument, ArrayProxy for a dimension of
    run-time size."""
    if arg_type.dtype == "z":
        return None
    shape = arg_type.shape[len(prefix) :]
    if not shape:
        spec, dyn = index_spec(prefix)
        return emit("load", *dyn, attr=(name, spec), dtype=arg_type.dtype)
    if isinstance(shape[0], Dim):
        return ArrayProxy(name, arg_type, prefix)
    return [make_proxy(name, arg_type, prefix + (i,)) for i in range(shape[0])]


class Body:
    """Loop body of a scan node: its graph, the index and carry params, the new
    carries and whether the loop runs backwards."""

    def __init__(self, graph, index, carries, new_carries, reverse):
        self.graph, self.index, self.carries = graph, index, carries
        self.new_carries, self.reverse = new_carries, reverse

    @property
    def free(self):
        """Params of the outer values used, in the order of the scan arguments."""
        return [param for _, param in self.graph.free.values()]


class Seq:
    """The elements produced by a loop, one per index: nested lists of nodes of
    the loop body. Returned as a kernel output, the loop stores them there.
    A later loop can read them only from an output the loop wrote them to
    (scan(..., into=<output>)), which then serves as scratch memory."""

    def __init__(self, scan_node, elem, dim, into=None):
        self.scan_node, self.elem, self.dim, self.into = scan_node, elem, dim, into
        # (fn, init, reverse) of the loop, to recompute its elements (see
        # recompute_read_back)
        self.loop = None

    def part(self, k):
        """The elements of entry k of a loop that produces tuples of values."""
        return Seq(self.scan_node, self.elem[k], self.dim)

    def __getitem__(self, i):
        if self.into is None:
            raise TypeError(
                "elements of a loop read by a later loop must be written to an "
                "output first: scan(..., into=<output name>)"
            )
        if _recompute_read_back and self.loop is not None:
            return self.recompute(i)
        name, otype = self.into

        def load(v, tail):
            if isinstance(v, list):
                return [load(x, tail + (k,)) for k, x in enumerate(v)]
            spec, dyn = index_spec((i,) + tail)
            return emit("load", *dyn, attr=(name, spec), dtype=otype.dtype)

        return load(self.elem, ())

    def recompute(self, i):
        """The element i computed again, from the carries of the loop at
        iteration i (a loop over the iterations before it), instead of read
        back from the output: a graph without memory dependencies for autodiff."""
        fn, init, reverse = self.loop
        if reverse:
            raise NotImplementedError("read back of the elements of a reverse loop")
        graph = ir.current_graph()
        carries = [ir.capture(graph, x) for x in init]
        if carries:
            carries, _ = scan(i, lambda j, *c: (fn(j, *c)[0], None), carries)
        _, elem = fn(i, *carries)
        return _lift_tree(elem)


# while tracing for autodiff: Seq elements read back are recomputed (see
# Seq.recompute)
_recompute_read_back = False


class recompute_read_back:
    def __enter__(self):
        global _recompute_read_back
        self.old, _recompute_read_back = _recompute_read_back, True

    def __exit__(self, *exc):
        global _recompute_read_back
        _recompute_read_back = self.old


def _lift_tree(value):
    if isinstance(value, (list, tuple)):
        return [_lift_tree(v) for v in value]
    return ir.capture(ir.current_graph(), ir._lift(value))


def scan(count, fn, init=(), reverse=False, into=None):
    """Loop i over range(count), a Dim, int or integer value: fn(i, *carry)
    returns (new carry tuple, element), the element nested lists of values or
    None. Returns (final carry tuple, Seq of the elements or None).

    into: the name of an output whose first dimension the loop runs over. The
    elements are stored there, and later loops can read them back from it
    (until a later loop overwrites them, see _check_scratch)."""
    dim = count if isinstance(count, Dim) else None
    if dim is not None:
        count = dim.value()
    elif not is_node(count):
        count = ir.const(count, "i")
    inits = [ir._lift(x) for x in init]
    outer = ir.current_graph()
    body = ir.Graph(parent=outer)
    with ir.tracing(body):
        index = emit("index", dtype="i")
        carries = [
            body.add(ir.Node("param", (), x.dtype, ("carry", k)))
            for k, x in enumerate(inits)
        ]
        new_carry, elem = fn(index, *carries)
        new_carry = _lift_tree(list(new_carry))
        if len(new_carry) != len(inits):
            raise ValueError("the loop body changes the number of carried values")
        for k, (old, new) in enumerate(zip(inits, new_carry)):
            if old.dtype != new.dtype:
                raise TypeError(f"carry {k}: {old.dtype} becomes {new.dtype}")
        elem = None if elem is None else _lift_tree(elem)
    info = Body(body, index, carries, new_carry, reverse)
    free = [outer_node for outer_node, _ in body.free.values()]
    node = emit("scan", count, *inits, *free, attr=info, dtype="t")
    if body.effects:
        # stores to outputs written explicitly (Output)
        ir.add_effect(outer, node)
    final = tuple(
        emit("proj", node, attr=k, dtype=x.dtype) for k, x in enumerate(inits)
    )
    if elem is None:
        return final, None
    seq = Seq(node, elem, dim)
    if into is not None:
        root = outer
        while root.parent is not None:
            root = root.parent
        otype = dict(getattr(root, "outputs", ())).get(into)
        if otype is None:
            raise ValueError(f"into={into!r}: not an output of the kernel")
        if not otype.shape or otype.shape[0] != dim:
            raise ValueError(
                f"into={into!r}: the loop does not run over its first dimension"
            )
        # (for autodiff the elements read back are recomputed, and only the
        # values the kernel returns are stored)
        if not _recompute_read_back:
            _store_seq(into, otype, (), seq)
        seq.into = (into, otype)
        seq.loop = (fn, inits, reverse)
    return final, seq


def fold(count, fn, *init):
    """Loop with carried values only: fn(i, *carry) returns the new carry, a
    tuple or a single value; returns the final carry the same way."""

    def body(i, *carry):
        new = fn(i, *carry)
        return (new if isinstance(new, tuple) else (new,)), None

    final, _ = scan(count, body, init)
    return final if len(init) != 1 else final[0]


def when(cond, fn, *default):
    """fn() for the events where cond holds, else the defaults: a branch, a loop
    of 0 or 1 iterations, so that fn runs only where needed. fn returns values
    like the defaults (a tuple or a single value), or without defaults nothing
    (a branch for its stores to outputs, Output); in vector code only for a
    cond that is the same for all events."""
    if not is_node(cond):
        if cond:
            return fn()
        return None if not default else default if len(default) != 1 else default[0]
    count = where(cond, iconst(1), iconst(0))
    if not default:
        loop(count, lambda i: fn())
        return None
    return fold(count, lambda i, *carry: fn(), *default)


def loop(count, fn):
    """A loop for its stores only (Output): fn(i) returns nothing."""

    def body(i):
        fn(i)
        return (), None

    scan(count, body)


def generate(count, fn):
    """The values fn(i) for i in range(count), to be returned as an output."""
    _, seq = scan(count, lambda i: ((), fn(i)))
    return seq


class Concat:
    """An output dimension of run-time size assembled from parts, in order:
    single entries and the elements of loops (Seq). In the last dimension of an
    output a loop element that is a list fills len(list) entries; elsewhere
    every element fills one. concat(x1, x2, seq) is an output Float[3n+2] from a
    loop over n with elements of three values."""

    def __init__(self, parts):
        self.parts = list(parts)
        if not any(isinstance(p, Seq) for p in self.parts):
            raise TypeError("concat: needs at least one loop")

    def width(self, seq, last):
        return len(seq.elem) if last and isinstance(seq.elem, list) else 1

    def size(self, last):
        """The size as (dimension name, scale, offset)."""
        scale, offset, name = 0, 0, None
        for p in self.parts:
            if not isinstance(p, Seq):
                offset += 1
                continue
            if p.dim is None:
                raise ValueError("concat: a loop over a Dim is needed")
            if name not in (None, p.dim.name):
                raise ValueError("concat: loops over different dimensions")
            name = p.dim.name
            w = self.width(p, last)
            scale += w * p.dim.scale
            offset += w * p.dim.offset
        return name, scale, offset


def concat(*parts):
    return Concat(parts)


def flatten_value(value, arg_type, name):
    """(index, node) pairs of a returned nested list, checked against its type,
    and (index prefix, Seq) for the parts produced by loops."""
    out, seqs = [], []

    def rec(v, prefix):
        depth = len(prefix)
        if depth < len(arg_type.shape) and isinstance(arg_type.shape[depth], Dim):
            if isinstance(v, Concat):
                d = arg_type.shape[depth]
                last = depth == len(arg_type.shape) - 1
                if v.size(last) != (d.name, d.scale, d.offset):
                    raise ValueError(f"output {name}: concat does not fill {d}")
                seqs.append((prefix, v))
                return
            if not isinstance(v, Seq):
                raise TypeError(f"output {name}: dimension {depth} needs a loop")
            if v.dim is not None and v.dim != arg_type.shape[depth]:
                raise ValueError(f"output {name}: loop over {v.dim}, not {arg_type}")
            seqs.append((prefix, v))
            return
        if depth == len(arg_type.shape):
            if isinstance(v, (list, tuple)):
                raise ValueError(f"output {name}: too many dimensions")
            node = v if is_node(v) else ir.const(v, arg_type.dtype)
            if node.dtype != arg_type.dtype:
                raise TypeError(f"output {name}: expected {arg_type}, got {node.dtype}")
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
    return out, seqs


def _store_seq(name, arg_type, prefix, seq, mode="set"):
    """Stores of the loop elements into the output, in the loop body."""
    if isinstance(seq, Concat):
        _store_concat(name, arg_type, prefix, seq, mode)
        return
    body = seq.scan_node.attr
    rest = arg_type.shape[len(prefix) + 1 :]
    # an element that the loop read from the entry it is stored to, with no
    # other store to the output in the loop, is already there (a loop that
    # rewrites some entries of an output in place): no store
    keep_loaded = mode == "set" and name not in ir.stored_names(body.graph)

    def rec(v, tail):
        if len(tail) == len(rest):
            if isinstance(v, (list, tuple)):
                raise ValueError(f"output {name}: too many dimensions")
            index = prefix + (body.index,) + tail
            if keep_loaded and v.op == "load":
                spec, dyn = index_spec(index)
                if v.attr == (name, spec) and v.args == tuple(dyn):
                    return
            spec, dyn = index_spec(index, first_arg=1)
            emit("store", v, *dyn, attr=(name, spec, mode), dtype="v")
            return
        if isinstance(rest[len(tail)], Dim):
            raise TypeError(f"output {name}: only one run-time dimension")
        if len(v) != rest[len(tail)]:
            raise ValueError(f"output {name}: wrong element size")
        for i, x in enumerate(v):
            rec(x, tail + (i,))

    with ir.tracing(body.graph):
        rec(seq.elem, ())
    ir.add_effect(seq.scan_node.graph, seq.scan_node)


def _store_concat(name, arg_type, prefix, cat, mode):
    """Stores of the parts of a concat: a single entry at its offset, entry k of
    element i of a loop with width w at offset + w i + k."""
    rest = arg_type.shape[len(prefix) + 1 :]
    last = not rest
    graph = ir.current_graph()

    def store(v, index, tail=()):
        if len(tail) < len(rest):
            if len(v) != rest[len(tail)]:
                raise ValueError(f"output {name}: wrong element size")
            for k, x in enumerate(v):
                store(x, index, tail + (k,))
            return
        spec, dyn = index_spec(prefix + (index,) + tail, first_arg=1)
        emit("store", v, *dyn, attr=(name, spec, mode), dtype="v")

    # the offset of a part: single entries before it, and (Dim, width) of the
    # loops before it, built in the graph that uses it (loop bodies may not
    # use values of the enclosing graph they did not capture when traced)
    singles, loops = 0, []

    def offset():
        o = singles
        for dim, w in loops:
            o = dim.value() * w + o
        return o

    for part in cat.parts:
        if not isinstance(part, Seq):
            store(part, offset())
            singles += 1
            continue
        w = cat.width(part, last)
        body = part.scan_node.attr
        with ir.tracing(body.graph):
            elems = part.elem if w > 1 else [part.elem]
            start = offset()
            for k, v in enumerate(elems):
                store(v, body.index * w + start + k)
        if not ir.has_effect(part.scan_node.graph, part.scan_node):
            ir.add_effect(part.scan_node.graph, part.scan_node)
        loops.append((part.dim, w))


def _check_scratch(graph, outputs):
    """Outputs used as scratch memory (scan(into=...)) are read only before a
    later loop overwrites them, or in that loop at its own index before the
    store: the C++ kernels reuse outputs the same way (softmax)."""
    # outputs written explicitly (Output) are memory in program order
    out_names = {n for n, _ in outputs} - getattr(graph, "written", set())

    def stores(n):
        return {st.attr[0] for st in n.attr.graph.effects if st.op == "store"}

    def loads(g):
        for x in g.nodes:
            if x.op == "load" and x.attr[0] in out_names:
                yield x
            elif x.op == "scan":
                yield from loads(x.attr.graph)

    def check(ld):
        name = ld.attr[0]
        if written.get(name, 0) == 0:
            raise ValueError(f"output {name} read before a loop writes it")
        if written[name] > 1:
            raise ValueError(f"output {name} read after it was overwritten")

    written = {}  # output -> number of loops that stored it so far
    for n in graph.nodes:
        if n.op == "load" and n.attr[0] in out_names:
            check(n)
        if n.op != "scan":
            continue
        body = n.attr
        pos = {id(x): k for k, x in enumerate(body.graph.nodes)}
        for ld in loads(body.graph):
            check(ld)
            name = ld.attr[0]
            if name in stores(n):
                # read and overwritten in this loop: in its own element, before
                # the stores
                own = ld.graph is body.graph and ld.attr[1][:1] == (("a", 0),)
                own = own and ld.args[0] is body.index
                first = builtins.min(pos[id(x)] for x in body.graph.effects
                                     if x.op == "store" and x.attr[0] == name)  # fmt: skip
                if not own or pos[id(ld)] > first:
                    raise ValueError(f"output {name}: element read after its store")
        for name in stores(n):
            written[name] = written.get(name, 0) + 1


class Output:
    """An output used as memory, written and read in program order like in the
    C++ kernels: out = Output("name"); out[i, j] reads, out.set((i, j), v) and
    out.add((i, j), v) write. The kernel then returns WRITTEN for it. Not
    differentiable (loads of outputs have no generated gradients)."""

    def __init__(self, name):
        graph = ir.current_graph()
        while graph.parent is not None:
            graph = graph.parent
        self.otype = dict(graph.outputs).get(name)
        if self.otype is None:
            raise ValueError(f"Output({name!r}): not an output of the kernel")
        self.name = name
        graph.written = getattr(graph, "written", set()) | {name}

    def _index(self, index):
        index = index if isinstance(index, tuple) else (index,)
        if len(index) != len(self.otype.shape):
            raise ValueError(
                f"output {self.name}: needs {len(self.otype.shape)} indices"
            )
        return index

    def __getitem__(self, index):
        spec, dyn = index_spec(self._index(index))
        return emit("load", *dyn, attr=(self.name, spec), dtype=self.otype.dtype)

    def _store(self, index, value, mode):
        spec, dyn = index_spec(self._index(index), first_arg=1)
        value = value if is_node(value) else ir.const(value, self.otype.dtype)
        emit("store", value, *dyn, attr=(self.name, spec, mode), dtype="v")

    def set(self, index, value):
        self._store(index, value, "set")

    def add(self, index, value):
        self._store(index, value, "add")


class _Written:
    def __repr__(self):
        return "WRITTEN"


# returned for an output written with Output
WRITTEN = _Written()


def trace(kdef):
    graph = ir.Graph()
    graph.outputs = kdef.outputs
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
            if value is WRITTEN:
                if oname not in getattr(graph, "written", ()):
                    raise ValueError(f"{kdef.name}: output {oname} is not written")
                continue
            pairs, seqs = flatten_value(value, otype, oname)
            for idx, node in pairs:
                out_nodes[(oname, idx)] = node
            for prefix, seq in seqs:
                into = getattr(seq, "into", None)
                if into is not None and into[0] == oname and not prefix:
                    if not _recompute_read_back:
                        continue  # stored there already
                _store_seq(oname, otype, prefix, seq)
    _check_scratch(graph, kdef.outputs)
    result = Trace(kdef.name, kdef.inputs, kdef.outputs, graph, out_nodes)
    result.batch_inner, result.autovectorize = kdef.batch_inner, kdef.autovectorize
    return result


def trace_backward(kdef, stored_inputs, stored_outputs):
    """Trace of the hand-written backward kernel of kdef, with the arguments of
    the generated ones (see autodiff.backward). fn gets the stored inputs and
    outputs and the output grads it names as parameters (`<output>_grad`) and
    returns the input gradients, None for none and WRITTEN for one it added to
    with Output("<input>_grad").add."""
    in_types, out_types = dict(kdef.inputs), dict(kdef.outputs)
    bw_inputs = [(n, in_types[n]) for n in stored_inputs]
    bw_inputs += [(n, out_types[n]) for n in stored_outputs]
    bw_inputs += [(f"{n}_grad", t) for n, t in kdef.outputs if t.dtype in ir.FLOATS]
    bw_outputs = [(f"{n}_grad", t) for n, t in kdef.inputs if t.dtype in ir.FLOATS]
    graph = ir.Graph()
    graph.outputs = bw_outputs
    with ir.tracing(graph), ir.precision(kdef.float_dtype):
        proxies = {n: make_proxy(n, t) for n, t in bw_inputs}
        params = inspect.signature(kdef.backward_fn).parameters
        missing = [p for p in params if p not in proxies]
        if missing:
            raise ValueError(f"{kdef.name}: backward needs {missing}, not stored")
        result = kdef.backward_fn(*[proxies[p] for p in params])
        if isinstance(result, dict):
            values = [result.get(n[: -len("_grad")]) for n, _ in bw_outputs]
        elif isinstance(result, tuple):
            values = list(result)
        else:
            values = [result]
        out_nodes = {}
        for (oname, otype), value in builtins.zip(bw_outputs, values):
            if value is None:
                continue
            if value is WRITTEN:
                # added to with Output(<input>_grad).add: the gradients accumulate
                if oname not in getattr(graph, "written", ()):
                    raise ValueError(f"{kdef.name}: gradient {oname} is not written")
                continue
            pairs, seqs = flatten_value(value, otype, oname)
            for idx, node in pairs:
                out_nodes[(oname, idx)] = node
            for prefix, seq in seqs:
                _store_seq(oname, otype, prefix, seq, mode="add")
    return Trace(
        f"{kdef.name}_backward", bw_inputs, bw_outputs, graph, out_nodes,
        kdef.float_dtype,
    )  # fmt: skip

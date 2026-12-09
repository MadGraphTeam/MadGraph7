"""C++ code generation: plain functions without templates, one per target.

Every kernel becomes a loop over the batch range [begin, end). Arguments are
passed as an array of `KgArg` (data pointer, batch stride, SIMD vector step and
the strides of the per-event dimensions, see src/cpu/kernelgen.hpp). Each IR
node is one statement, so the result does not depend on the compiler fusing
multiplies and adds differently per target. Constants, single inputs and
everything computed from them only are hoisted out of the loop.
"""

import math

from . import ir

_INFIX = {
    "add": "+", "sub": "-", "mul": "*", "div": "/", "lt": "<", "le": "<=",
    "eq": "==", "ne": "!=",
}  # fmt: skip


class Target:
    """Type names and memory access for one kind of generated function."""

    def __init__(self, name, ftype, btype, itype, vector=False, cuda=False):
        self.name, self.ftype, self.btype, self.itype = name, ftype, btype, itype
        self.vector, self.cuda = vector, cuda
        self.scalar_ftype = "float" if ftype in ("float", "FVec32") else "double"

    def type_of(self, dtype):
        return {"f": self.ftype, "b": self.btype, "i": self.itype}[dtype]


SCALAR = Target("scalar", "double", "bool", "me_int_t")
SIMD = Target("simd", "FVec", "BVec", "IVec", vector=True)
CUDA = Target("cuda", "double", "bool", "me_int_t", cuda=True)


def _literal(value, dtype, target):
    if dtype == "b":
        return "true" if value else "false"
    if math.isnan(value):
        text = "NAN"
    elif math.isinf(value):
        text = "INFINITY" if value > 0 else "-INFINITY"
    else:
        text = repr(float(value))
    if target.scalar_ftype == "float":
        text = f"static_cast<float>({text})"
    return text


class _Emitter:
    def __init__(self, trace, target, accumulate, hoist=True):
        self.trace, self.target, self.accumulate = trace, target, accumulate
        self.hoist = hoist
        args = [(n, t, False) for n, t in trace.inputs]
        args += [(n, t, True) for n, t in trace.outputs]
        self.args = args
        self.arg_index = {n: i for i, (n, _, _) in enumerate(args)}
        self.arg_types = {n: t for n, t, _ in args}

    def offset(self, name, idx):
        terms = [f"{i} * a{self.arg_index[name]}_s{k}" for k, i in enumerate(idx) if i]
        return " + ".join(terms) if terms else "0"

    def address(self, name, idx):
        a = self.arg_index[name]
        t = self.target
        off = self.offset(name, idx)
        if self.arg_types[name].single:
            return f"a{a}[{off}]" if not t.vector else f"&a{a}[{off}]"
        step = f"a{a}_v" if t.vector else f"a{a}_b"
        return f"{'&' if t.vector else ''}a{a}[b * {step} + {off}]"

    def load(self, node):
        name, idx = node.attr
        t = self.target
        if not t.vector:
            return self.address(name, idx)
        vtype = t.type_of(node.dtype)
        func = "vload_broadcast" if self.arg_types[name].single else "vload"
        return f"{func}(VecTag<{vtype}>{{}}, {self.address(name, idx)})"

    def expr(self, node, v):
        t = self.target
        a = [v[x.id] for x in node.args]
        op = node.op
        if op == "load":
            return self.load(node)
        if op == "const":
            return _literal(node.attr, node.dtype, t)
        if op == "stop_grad":
            return a[0]
        if op in _INFIX:
            return f"{a[0]} {_INFIX[op]} {a[1]}"
        if op == "and":
            return f"{a[0]} {'&' if t.vector else '&&'} {a[1]}"
        if op == "or":
            return f"{a[0]} {'|' if t.vector else '||'} {a[1]}"
        if op == "not":
            return f"!{a[0]}"
        if op == "neg":
            return f"-{a[0]}"
        if op in ("where", "isnan") or op in ir.MATH_FUNCS:
            return f"{op}({', '.join(a)})"
        raise NotImplementedError(op)

    def emit(self, fname):
        t = self.target
        trace = self.trace
        live = ir.topo_live(trace.out_nodes.values())
        nodes = [n for n in trace.nodes if n.id in live]

        # loop-invariant nodes: constants, single inputs and pure functions of them
        invariant = set()
        for n in nodes if self.hoist else []:
            if n.op == "const":
                invariant.add(n.id)
            elif n.op == "load":
                if self.arg_types[n.attr[0]].single:
                    invariant.add(n.id)
            elif all(x.id in invariant for x in n.args):
                invariant.add(n.id)

        lines = []
        ind = "    "
        if t.cuda:
            lines.append(
                f"__global__ void {fname}(KgArgs args, std::size_t begin, std::size_t end) {{"
            )
        else:
            lines.append(
                f"[[maybe_unused]] static std::size_t {fname}(const KgArg* args, std::size_t begin, std::size_t end) {{"
            )
        used_args = {n.attr[0] for n in nodes if n.op == "load"}
        used_args |= {o for o, _ in trace.out_nodes}
        for name, atype, _ in self.args:
            if name not in used_args:
                continue
            i = self.arg_index[name]
            ctype = t.scalar_ftype if atype.dtype == "f" else "me_int_t"
            src = "args.args" if t.cuda else "args"
            lines.append(
                f"{ind}{ctype}* a{i} = static_cast<{ctype}*>({src}[{i}].data);"
            )
            if not atype.single:
                field = "vstep" if t.vector else "bstride"
                lines.append(
                    f"{ind}const std::size_t a{i}_{field[0]} = {src}[{i}].{field};"
                )
            for k in range(len(atype.shape)):
                lines.append(
                    f"{ind}const std::size_t a{i}_s{k} = {src}[{i}].stride[{k}];"
                )

        v = {}
        body = []
        for n in nodes:
            if n.op == "stop_grad":
                v[n.id] = v[n.args[0].id]
                continue
            name = f"v{n.id}"
            stmt = f"const {t.type_of(n.dtype)} {name} = {self.expr(n, v)};"
            v[n.id] = name
            if n.id in invariant:
                lines.append(ind + stmt)
            else:
                body.append(stmt)

        stores = []
        for (oname, idx), node in trace.out_nodes.items():
            value = v[node.id]
            addr = self.address(oname, idx)
            if t.vector:
                if self.accumulate:
                    vtype = t.type_of(node.dtype)
                    value = f"vload(VecTag<{vtype}>{{}}, {addr}) + {value}"
                stores.append(f"vstore({addr}, {value});")
            else:
                stores.append(f"{addr} {'+=' if self.accumulate else '='} {value};")

        if t.cuda:
            lines.append(
                f"{ind}std::size_t b = begin + blockIdx.x * blockDim.x + threadIdx.x;"
            )
            lines.append(f"{ind}if (b >= end) return;")
            lines += [ind + s for s in body + stores]
            lines.append("}")
            return "\n".join(lines)
        step = f"{t.ftype}::lanes" if t.vector else "1"
        cond = f"b + {step} <= end" if t.vector else "b < end"
        lines.append(f"{ind}std::size_t b = begin;")
        lines.append(f"{ind}for (; {cond}; b += {step}) {{")
        lines += [ind * 2 + s for s in body + stores]
        lines.append(f"{ind}}}")
        lines.append(f"{ind}return b;")
        lines.append("}")
        return "\n".join(lines)


def emit_function(trace, target, fname, accumulate=False, hoist=True):
    """Without hoist, loop invariants are recomputed in every iteration."""
    return _Emitter(trace, target, accumulate, hoist).emit(fname)

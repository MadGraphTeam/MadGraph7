"""Writes the generated kernels for the madspace runtime, see generate_headers.py."""

import re

from . import autodiff, backend_c, ir, kernels  # noqa: F401 (registers the kernels)
from .dsl import REGISTRY, ArgType, Dim, Trace


def _dim(d):
    """A yaml dimension: an int, or a size known at run time such as b+1 or 3n-4."""
    if isinstance(d, int):
        return d
    m = re.fullmatch(r"(\d*)([a-z_]\w*)([+-]\d+)?", str(d))
    if m is None:
        return None
    scale, name, offset = m.groups()
    return Dim(name, int(scale or 1), int(offset or 0))


def yaml_arg_type(arg, iter_dims=1):
    """ArgType of an instruction_set.yaml input or output, None if unsupported.
    With iter_dims > 1 (dims in the yaml) the first iter_dims - 1 dimensions are
    iterated over like the batch, an ellipsis in the kernel."""
    t = arg.get("type")
    if t and t[0] == "size":
        return ArgType("z", (_dim(t[1]),), single=True)
    # float is double precision, except in instructions with a precision list,
    # whose expanded versions name float32 or float64
    dtypes = {"float": "f", "float64": "f", "float32": "s", "int": "i"}
    if not t or t[0] not in dtypes:
        return None
    single = len(t) > 1 and t[1] == "single"
    dims = t[1 + single :]
    ellipsis = bool(dims) and dims[0] == "..."
    dims = dims[ellipsis:]
    if iter_dims > 1 and not single:
        if ellipsis or len(dims) < iter_dims - 1:
            return None
        dims, ellipsis = dims[iter_dims - 1 :], True
    dims = [_dim(d) for d in dims]
    if any(d is None for d in dims):
        return None
    return ArgType(dtypes[t[0]], tuple(dims), single, ellipsis)


def check_signature(kdef, cmd):
    for kind, ours in (("inputs", kdef.inputs), ("outputs", kdef.outputs)):
        theirs = cmd[kind]
        if len(theirs) != len(ours):
            raise ValueError(f"{kdef.name}: {len(ours)} {kind}, yaml has {len(theirs)}")
        for (name, atype), arg in zip(ours, theirs):
            # dims > 1: the kernel may loop over the iterated dimensions itself
            allowed = (yaml_arg_type(arg, cmd.get("dims", 1)), yaml_arg_type(arg))
            if arg["name"] != name or atype not in allowed:
                raise ValueError(
                    f"{kdef.name}: {kind[:-1]} {name}: {atype} does not match yaml "
                    f"{arg['name']}: {arg.get('type')}"
                )


def with_int_grads(bw, kdef, n_stored):
    """The backward trace with the argument list of the runtime, which passes a
    gradient for every output and every input: the integer ones are not used."""
    stored = bw.inputs[:n_stored]
    grads_in, grads_out = dict(bw.inputs[n_stored:]), dict(bw.outputs)
    inputs = stored + [
        (f"{n}_grad", grads_in.get(f"{n}_grad", t)) for n, t in kdef.outputs
    ]
    outputs = [(f"{n}_grad", grads_out.get(f"{n}_grad", t)) for n, t in kdef.inputs]
    # gradients of single inputs are addressed per event: the runtime passes a
    # batch-sized buffer, or one row with batch stride 0 and runs one job
    outputs = [
        (n, ArgType(t.dtype, t.shape, False, t.ellipsis) if t.single else t)
        for n, t in outputs
    ]
    if inputs == bw.inputs and outputs == bw.outputs:
        return bw
    result = Trace(bw.name, inputs, outputs, bw.graph, bw.out_nodes, bw.float_dtype)
    return result


def backward_args(cmd):
    """Stored input and output indices, as in generate_headers.py."""
    in_stored = [i for i, a in enumerate(cmd["inputs"]) if a.get("backward_arg")]
    out_stored = [i for i, a in enumerate(cmd["outputs"]) if a.get("backward_arg")]
    if not in_stored and not out_stored:
        in_stored = list(range(len(cmd["inputs"])))
    return in_stored, out_stored


def generated_kernels(commands):
    """name -> (kernel definition, has backward) for kernels in the yaml."""
    result = {}
    for name, kdef in REGISTRY.items():
        cmd = commands.get(name)
        if cmd is None:
            raise ValueError(f"kernelgen kernel {name} has no yaml instruction")
        check_signature(kdef, cmd)
        result[name] = (kdef, bool(cmd.get("differentiable")))
    return result


def _bools(values):
    return "{" + ", ".join("true" if v else "false" for v in values) + "}"


def _ints(name, values, lines):
    if not values:
        return "nullptr"
    lines.append(f"static const int {name}[] = {{{', '.join(map(str, values))}}};")
    return name


# CPU levels: the scalar baseline and the vector targets of the SIMD builds
LEVELS = {"scalar": None} | {t.name: t for _, t in backend_c.VECTOR_TARGETS}


def level_fma(level, scalar_fma=False):
    """Whether the code of a level fuses products into additions, fixed at code
    generation: the vector levels, whose hardware has FMA, in their scalar and
    vector functions alike; the scalar baseline with scalar_fma, for target
    platforms whose baseline has FMA (ARM64)."""
    return level != "scalar" or scalar_fma


# a kernel with ellipsis arguments gets versions for up to this many extra
# dimensions, as tensor_foreach_dynamic in src/cpu/tensor.hpp
MAX_EXTRA_DIMS = 3


def _variants(trace):
    return range(MAX_EXTRA_DIMS + 1) if trace.ellipsis else range(1)


def _functions(trace, fname, accumulate, lines, vector_target, fma):
    """Scalar and vector versions for every number of extra dimensions; no
    vector versions without a vector target, for mixed precision and for
    branches. Returns the initializers of the two function tables."""
    scalar, vector = [], []
    vectorize = vector_target is not None and backend_c.vectorizable(trace)
    # integers only, without loops or gathers: the compiler vectorizes the scalar
    # code over more lanes than the vector code has, which holds integers in
    # 64-bit lanes to match the masks
    batched = [t for _, t in trace.inputs + trace.outputs if not t.single]
    plain = all(
        n.op != "scan" and not (n.op == "load" and n.args) for n in trace.graph.nodes
    )
    if batched and plain and all(t.dtype not in ir.FLOATS for t in batched):
        vectorize = False
    for extra in _variants(trace):
        suffix = f"_e{extra}" if extra else ""
        for target, kind, names in (
            (backend_c.SCALAR, "scalar", scalar),
            (vector_target, "simd", vector),
        ):
            if kind == "simd" and not vectorize:
                vector.append("nullptr")
                continue
            name = f"{fname}_{kind}{suffix}"
            lines.append(
                backend_c.emit_function(
                    trace, target, name, accumulate, fma=fma, extra_dims=extra
                )
            )
            names.append(name)
    return "{" + ", ".join(scalar) + "}", "{" + ", ".join(vector) + "}"


# kg_max_args in src/cpu/kernelgen.hpp
MAX_ARGS = 32


def _ranks(name, types, lines):
    """Per-event ranks of the arguments of an ellipsis kernel, else nullptr."""
    if len(types) > MAX_ARGS:
        raise ValueError(f"{name}: {len(types)} arguments, at most {MAX_ARGS}")
    if not any(t.ellipsis for t in types):
        return "nullptr"
    return _ints(name, [len(t.shape) for t in types], lines)


def write_cpu(commands, path, level, vector_math="libm", scalar_fma=False):
    """The kernels of one CPU level (see LEVELS) with their dispatch tables, for
    the runtime of that level. vector_math: see backend_c.vector_math_prelude."""
    vector_target = LEVELS[level]
    fma = level_fma(level, scalar_fma)
    lines = [
        "// This file was automatically generated by kernelgen/generate.py",
        "// Do not modify its content directly",
        "",
    ]
    if vector_target is not None:
        lines.append(f"// vector math: {vector_math}")
        lines.append(backend_c.vector_math_prelude(vector_target, vector_math))
    lines += [
        "namespace madspace::cpu::kernelgen_kernels {",
        "using namespace madspace::kernels;",
        "",
    ]
    for name, (kdef, differentiable) in generated_kernels(commands).items():
        cmd = commands[name]
        trace = kdef.trace()
        single = _bools(t.single for _, t in kdef.inputs)
        lines.append(f"static const bool {name}_single[] = {single};")
        scalar, vector = _functions(trace, name, False, lines, vector_target, fma)
        types = [t for _, t in kdef.inputs + kdef.outputs]
        ranks = _ranks(f"{name}_ranks", types, lines)
        lines.append(
            f"static const KgSpec {name}_spec{{{len(kdef.inputs)}, "
            f"{len(kdef.outputs)}, {name}_single, {ranks}, {scalar}, {vector}}};"
        )
        if differentiable:
            in_stored, out_stored = backward_args(cmd)
            bw = with_int_grads(
                autodiff.backward_of(
                    kdef,
                    [kdef.inputs[i][0] for i in in_stored],
                    [kdef.outputs[i][0] for i in out_stored],
                ),
                kdef,
                len(in_stored) + len(out_stored),
            )
            fn = f"{name}_backward"
            scalar, vector = _functions(bw, fn, True, lines, vector_target, fma)
            ins = _ints(f"{fn}_in_stored", in_stored, lines)
            outs = _ints(f"{fn}_out_stored", out_stored, lines)
            # arguments: stored inputs and outputs, output and input gradients
            types = (
                [kdef.inputs[i][1] for i in in_stored]
                + [kdef.outputs[i][1] for i in out_stored]
                + [t for _, t in kdef.outputs + kdef.inputs]
            )
            ranks = _ranks(f"{fn}_ranks", types, lines)
            lines.append(
                f"static const KgBackwardSpec {fn}_spec{{{len(kdef.inputs)}, "
                f"{len(kdef.outputs)}, {len(in_stored)}, {len(out_stored)}, {ins}, "
                f"{outs}, {name}_single, {ranks}, {scalar}, {vector}}};"
            )
        lines.append("")
    lines += ["} // namespace madspace::cpu::kernelgen_kernels", ""]
    path.write_text("\n".join(lines))


def write_cuda(commands, path):
    """CUDA versions of the kernels. Not built yet: written for inspection."""
    lines = [
        "// generated by kernelgen/generate.py, not compiled yet",
        "",
    ]
    for name, (kdef, _) in generated_kernels(commands).items():
        lines.append(
            backend_c.emit_function(
                kdef.trace(), backend_c.CUDA, f"kg_{name}", fma=True
            )
        )
        lines.append("")
    path.write_text("\n".join(lines))

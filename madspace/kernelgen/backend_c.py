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
    """Type names and memory access for one kind of generated function. With
    `intrinsics` the vector code is written with those directly instead of the
    FVec wrappers; `lanes` is then the vector length."""

    def __init__(
        self, name, ftype, btype, itype, vector=False, cuda=False, intrinsics=None,
        lanes=None,
    ):  # fmt: skip
        self.name, self.ftype, self.btype, self.itype = name, ftype, btype, itype
        self.vector, self.cuda = vector, cuda
        self.intrinsics, self.lanes = intrinsics, lanes
        self.scalar_ftype = "float" if ftype in ("float", "FVec32") else "double"

    def type_of(self, dtype):
        return {"f": self.ftype, "b": self.btype, "i": self.itype}[dtype]


# NEON intrinsics for float64x2_t; masks are uint64x2_t
_NOT_U64 = "vreinterpretq_u64_u32(vmvnq_u32(vreinterpretq_u32_u64({0})))"
NEON_OPS = {
    "add": "vaddq_f64({0}, {1})",
    "sub": "vsubq_f64({0}, {1})",
    "mul": "vmulq_f64({0}, {1})",
    "div": "vdivq_f64({0}, {1})",
    "neg": "vnegq_f64({0})",
    "fma": "vfmaq_f64({2}, {0}, {1})",
    "fms": "vnegq_f64(vfmsq_f64({2}, {0}, {1}))",
    "fnma": "vfmsq_f64({2}, {0}, {1})",
    "lt": "vcltq_f64({0}, {1})",
    "le": "vcleq_f64({0}, {1})",
    "eq": "vceqq_f64({0}, {1})",
    "ne": _NOT_U64.format("vceqq_f64({0}, {1})"),
    "and": "vandq_u64({0}, {1})",
    "or": "vorrq_u64({0}, {1})",
    "not": _NOT_U64,
    "isnan": _NOT_U64.format("vceqq_f64({0}, {0})"),
    # C++ semantics a > b ? a : b, as the FVec max and min
    "max": "vbslq_f64(vcgtq_f64({0}, {1}), {0}, {1})",
    "min": "vbslq_f64(vcltq_f64({0}, {1}), {0}, {1})",
    "fabs": "vabsq_f64({0})",
    "sqrt": "vsqrtq_f64({0})",
    "where_f": "vbslq_f64({0}, {1}, {2})",
    "where_b": "vbslq_u64({0}, {1}, {2})",
    "load": "vld1q_f64({0})",
    "load_single": "vld1q_dup_f64({0})",
    "store": "vst1q_f64({0}, {1})",
    "const_f": "vdupq_n_f64({0})",
    "const_b": "vdupq_n_u64({0} ? ~0ULL : 0ULL)",
    # transcendental functions, see src/cpu/kernelgen_simd.hpp
    "math": "kg_vec::{op}({args})",
    # integers: int32 in memory, int64x2_t in registers to match the masks
    "load_i": "vmovl_s32(vld1_s32({0}))",
    "load_single_i": "vdupq_n_s64(*{0})",
    "store_i": "vst1_s32({0}, vmovn_s64({1}))",
    "const_i": "vdupq_n_s64({0})",
    "add_i": "vaddq_s64({0}, {1})",
    "sub_i": "vsubq_s64({0}, {1})",
    "neg_i": "vnegq_s64({0})",
    "lt_i": "vcltq_s64({0}, {1})",
    "le_i": "vcleq_s64({0}, {1})",
    "eq_i": "vceqq_s64({0}, {1})",
    "ne_i": _NOT_U64.format("vceqq_s64({0}, {1})"),
    "where_i": "vbslq_s64({0}, {1}, {2})",
}

# integers on x86: int32 in memory, 64-bit lanes in registers to match the masks
_M128 = "reinterpret_cast<__m128i*>({0})"
_INT256 = {
    "load_i": f"_mm256_cvtepi32_epi64(_mm_loadu_si128({_M128}))",
    "load_single_i": "_mm256_set1_epi64x(*{0})",
    "const_i": "_mm256_set1_epi64x({0})",
    "add_i": "_mm256_add_epi64({0}, {1})",
    "sub_i": "_mm256_sub_epi64({0}, {1})",
    "neg_i": "_mm256_sub_epi64(_mm256_setzero_si256(), {0})",
}
_ONES256 = "_mm256_castsi256_pd(_mm256_set1_epi64x(-1))"

# AVX2 on __m256d, masks are __m256d; max_pd/min_pd are a > b ? a : b (a < b)
_SIGN = "_mm256_set1_pd(-0.0)"
AVX2_OPS = {
    "add": "_mm256_add_pd({0}, {1})",
    "sub": "_mm256_sub_pd({0}, {1})",
    "mul": "_mm256_mul_pd({0}, {1})",
    "div": "_mm256_div_pd({0}, {1})",
    "neg": f"_mm256_xor_pd({{0}}, {_SIGN})",
    "fma": "_mm256_fmadd_pd({0}, {1}, {2})",
    "fms": "_mm256_fmsub_pd({0}, {1}, {2})",
    "fnma": "_mm256_fnmadd_pd({0}, {1}, {2})",
    "lt": "_mm256_cmp_pd({0}, {1}, _CMP_LT_OQ)",
    "le": "_mm256_cmp_pd({0}, {1}, _CMP_LE_OQ)",
    "eq": "_mm256_cmp_pd({0}, {1}, _CMP_EQ_OQ)",
    "ne": "_mm256_cmp_pd({0}, {1}, _CMP_NEQ_UQ)",
    "and": "_mm256_and_pd({0}, {1})",
    "or": "_mm256_or_pd({0}, {1})",
    "not": "_mm256_xor_pd({0}, _mm256_castsi256_pd(_mm256_set1_epi64x(-1)))",
    "isnan": "_mm256_cmp_pd({0}, {0}, _CMP_UNORD_Q)",
    "max": "_mm256_max_pd({0}, {1})",
    "min": "_mm256_min_pd({0}, {1})",
    "fabs": f"_mm256_andnot_pd({_SIGN}, {{0}})",
    "sqrt": "_mm256_sqrt_pd({0})",
    "where_f": "_mm256_blendv_pd({2}, {1}, {0})",
    "where_b": "_mm256_blendv_pd({2}, {1}, {0})",
    "load": "_mm256_loadu_pd({0})",
    "load_single": "_mm256_broadcast_sd({0})",
    "store": "_mm256_storeu_pd({0}, {1})",
    "const_f": "_mm256_set1_pd({0})",
    "const_b": "_mm256_castsi256_pd(_mm256_set1_epi64x({0} ? -1 : 0))",
    "math": "kg_vec::{op}({args})",
    **_INT256,
    # the low 32 bits of every lane
    "store_i": (
        f"_mm_storeu_si128({_M128}, _mm256_castsi256_si128(_mm256_permutevar8x32_epi32("
        "{1}, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6))))"
    ),
    "lt_i": "_mm256_castsi256_pd(_mm256_cmpgt_epi64({1}, {0}))",
    "le_i": f"_mm256_xor_pd(_mm256_castsi256_pd(_mm256_cmpgt_epi64({{0}}, {{1}})), {_ONES256})",
    "eq_i": "_mm256_castsi256_pd(_mm256_cmpeq_epi64({0}, {1}))",
    "ne_i": f"_mm256_xor_pd(_mm256_castsi256_pd(_mm256_cmpeq_epi64({{0}}, {{1}})), {_ONES256})",
    "where_i": (
        "_mm256_castpd_si256(_mm256_blendv_pd(_mm256_castsi256_pd({2}), "
        "_mm256_castsi256_pd({1}), {0}))"
    ),
}

# AVX-512VL on __m256d with __mmask8 masks (the avx512y build)
AVX512Y_OPS = dict(
    AVX2_OPS,
    lt="_mm256_cmp_pd_mask({0}, {1}, _CMP_LT_OQ)",
    le="_mm256_cmp_pd_mask({0}, {1}, _CMP_LE_OQ)",
    eq="_mm256_cmp_pd_mask({0}, {1}, _CMP_EQ_OQ)",
    ne="_mm256_cmp_pd_mask({0}, {1}, _CMP_NEQ_UQ)",
    isnan="_mm256_cmp_pd_mask({0}, {0}, _CMP_UNORD_Q)",
    where_f="_mm256_mask_blend_pd({0}, {2}, {1})",
    **{
        "and": "static_cast<__mmask8>({0} & {1})",
        "or": "static_cast<__mmask8>({0} | {1})",
        "not": "static_cast<__mmask8>(~{0} & 0xF)",
        "where_b": "static_cast<__mmask8>(({0} & {1}) | (~{0} & {2}))",
        "const_b": "static_cast<__mmask8>({0} ? 0xF : 0)",
    },
    store_i=f"_mm_storeu_si128({_M128}, _mm256_cvtepi64_epi32({{1}}))",
    lt_i="_mm256_cmp_epi64_mask({0}, {1}, _MM_CMPINT_LT)",
    le_i="_mm256_cmp_epi64_mask({0}, {1}, _MM_CMPINT_LE)",
    eq_i="_mm256_cmp_epi64_mask({0}, {1}, _MM_CMPINT_EQ)",
    ne_i="_mm256_cmp_epi64_mask({0}, {1}, _MM_CMPINT_NE)",
    where_i="_mm256_mask_blend_epi64({0}, {2}, {1})",
)

# AVX-512F on __m512d with __mmask8 masks
_SIGN512 = "_mm512_set1_epi64(0x8000000000000000LL)"
AVX512_OPS = {
    "add": "_mm512_add_pd({0}, {1})",
    "sub": "_mm512_sub_pd({0}, {1})",
    "mul": "_mm512_mul_pd({0}, {1})",
    "div": "_mm512_div_pd({0}, {1})",
    "neg": (
        f"_mm512_castsi512_pd(_mm512_xor_si512(_mm512_castpd_si512({{0}}), {_SIGN512}))"
    ),
    "fma": "_mm512_fmadd_pd({0}, {1}, {2})",
    "fms": "_mm512_fmsub_pd({0}, {1}, {2})",
    "fnma": "_mm512_fnmadd_pd({0}, {1}, {2})",
    "lt": "_mm512_cmp_pd_mask({0}, {1}, _CMP_LT_OQ)",
    "le": "_mm512_cmp_pd_mask({0}, {1}, _CMP_LE_OQ)",
    "eq": "_mm512_cmp_pd_mask({0}, {1}, _CMP_EQ_OQ)",
    "ne": "_mm512_cmp_pd_mask({0}, {1}, _CMP_NEQ_UQ)",
    "and": "static_cast<__mmask8>({0} & {1})",
    "or": "static_cast<__mmask8>({0} | {1})",
    "not": "static_cast<__mmask8>(~{0})",
    "isnan": "_mm512_cmp_pd_mask({0}, {0}, _CMP_UNORD_Q)",
    "max": "_mm512_max_pd({0}, {1})",
    "min": "_mm512_min_pd({0}, {1})",
    "fabs": "_mm512_abs_pd({0})",
    "sqrt": "_mm512_sqrt_pd({0})",
    "where_f": "_mm512_mask_blend_pd({0}, {2}, {1})",
    "where_b": "static_cast<__mmask8>(({0} & {1}) | (~{0} & {2}))",
    "load": "_mm512_loadu_pd({0})",
    "load_single": "_mm512_set1_pd(*{0})",
    "store": "_mm512_storeu_pd({0}, {1})",
    "const_f": "_mm512_set1_pd({0})",
    "const_b": "static_cast<__mmask8>({0} ? 0xFF : 0)",
    "math": "kg_vec::{op}({args})",
    "load_i": "_mm512_cvtepi32_epi64(_mm256_loadu_si256(reinterpret_cast<__m256i*>({0})))",
    "load_single_i": "_mm512_set1_epi64(*{0})",
    "store_i": "_mm256_storeu_si256(reinterpret_cast<__m256i*>({0}), _mm512_cvtepi64_epi32({1}))",
    "const_i": "_mm512_set1_epi64({0})",
    "add_i": "_mm512_add_epi64({0}, {1})",
    "sub_i": "_mm512_sub_epi64({0}, {1})",
    "neg_i": "_mm512_sub_epi64(_mm512_setzero_si512(), {0})",
    "lt_i": "_mm512_cmp_epi64_mask({0}, {1}, _MM_CMPINT_LT)",
    "le_i": "_mm512_cmp_epi64_mask({0}, {1}, _MM_CMPINT_LE)",
    "eq_i": "_mm512_cmp_epi64_mask({0}, {1}, _MM_CMPINT_EQ)",
    "ne_i": "_mm512_cmp_epi64_mask({0}, {1}, _MM_CMPINT_NE)",
    "where_i": "_mm512_mask_blend_epi64({0}, {2}, {1})",
}

SCALAR = Target("scalar", "double", "bool", "me_int_t")
SIMD = Target("simd", "FVec", "BVec", "IVec", vector=True)
NEON = Target(
    "neon", "float64x2_t", "uint64x2_t", "int64x2_t", vector=True,
    intrinsics=NEON_OPS, lanes=2,
)  # fmt: skip
AVX2 = Target(
    "avx2", "__m256d", "__m256d", "__m256i", vector=True, intrinsics=AVX2_OPS,
    lanes=4,
)  # fmt: skip
AVX512Y = Target(
    "avx512y", "__m256d", "__mmask8", "__m256i", vector=True,
    intrinsics=AVX512Y_OPS, lanes=4,
)  # fmt: skip
AVX512 = Target(
    "avx512", "__m512d", "__mmask8", "__m512i", vector=True,
    intrinsics=AVX512_OPS, lanes=8,
)  # fmt: skip
# vector targets of the generated kernels, with the define of their build
VECTOR_TARGETS = [
    ("USE_SIMD_NEON", NEON),
    ("USE_SIMD_AVX512", AVX512),
    ("USE_SIMD_AVX512Y", AVX512Y),
    ("USE_SIMD_AVX2", AVX2),
]
CUDA = Target("cuda", "double", "bool", "me_int_t", cuda=True)


def _literal(value, dtype, target):
    if dtype == "b":
        return "true" if value else "false"
    if dtype == "i":
        return str(int(value))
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
    def __init__(self, trace, target, accumulate, hoist=True, fma=False):
        self.trace, self.target, self.accumulate = trace, target, accumulate
        self.hoist, self.fma = hoist, fma
        self.extra_dims = 0
        args = [(n, t, False) for n, t in trace.inputs]
        args += [(n, t, True) for n, t in trace.outputs]
        self.args = args
        self.arg_index = {n: i for i, (n, _, _) in enumerate(args)}
        self.arg_types = {n: t for n, t, _ in args}

    def offset(self, name, idx):
        a = self.arg_index[name]
        terms = [f"{i} * a{a}_s{k}" for k, i in enumerate(idx) if i]
        atype = self.arg_types[name]
        if atype.ellipsis and not atype.single:
            terms = [f"e{j} * a{a}_e{j}" for j in range(self.extra_dims)] + terms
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
        if t.intrinsics:
            key = "load_single" if self.arg_types[name].single else "load"
            key += "_i" if node.dtype == "i" else ""
            return t.intrinsics[key].format(self.address(name, idx))
        vtype = t.type_of(node.dtype)
        func = "vload_broadcast" if self.arg_types[name].single else "vload"
        return f"{func}(VecTag<{vtype}>{{}}, {self.address(name, idx)})"

    def fused_expr(self, node, v):
        """a*b + c, a*b - c or c - a*b as one fused multiply-add."""
        kind, mul, c = self.fused[node.id]
        a, b = (v[x.id] for x in mul.args)
        c = v[c.id]
        t = self.target
        if t.intrinsics:
            return t.intrinsics[kind].format(a, b, c)
        fma = "fma" if t.cuda else "kg_fma"
        return {
            "fma": f"{fma}({a}, {b}, {c})",
            "fms": f"{fma}({a}, {b}, -{c})",
            "fnma": f"{fma}(-{a}, {b}, {c})",
        }[kind]

    def find_fused(self, nodes, roots):
        """Adds and subtractions with a product that has no other use."""
        uses = {}
        for n in nodes:
            for x in n.args:
                uses[x.id] = uses.get(x.id, 0) + 1
        for n in roots:
            uses[n.id] = uses.get(n.id, 0) + 1

        def single_mul(x):
            return x.op == "mul" and x.dtype == "f" and uses.get(x.id) == 1

        fused = {}
        for n in nodes:
            if n.op not in ("add", "sub"):
                continue
            x, y = n.args
            if single_mul(x):
                fused[n.id] = ("fma" if n.op == "add" else "fms", x, y)
            elif single_mul(y):
                fused[n.id] = ("fma" if n.op == "add" else "fnma", y, x)
        return fused

    def intrinsic_expr(self, node, a):
        ops = self.target.intrinsics
        op = node.op
        if op == "const":
            key = "const_" + node.dtype
            return ops[key].format(_literal(node.attr, node.dtype, self.target))
        if op == "where":
            return ops["where_" + node.dtype].format(*a)
        if any(x.dtype == "i" for x in node.args):
            return ops[op + "_i"].format(*a)
        if op in ops:
            return ops[op].format(*a)
        if op in ir.MATH_FUNCS:
            return ops["math"].format(op=op, args=", ".join(a))
        raise NotImplementedError(op)

    def expr(self, node, v):
        t = self.target
        a = [v[x.id] for x in node.args]
        op = node.op
        if op == "load":
            return self.load(node)
        if t.intrinsics and op != "stop_grad":
            return self.intrinsic_expr(node, a)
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
            if atype.ellipsis and not atype.single:
                for j in range(self.extra_dims):
                    lines.append(
                        f"{ind}const std::size_t a{i}_e{j} = {src}[{i}].estride[{j}];"
                    )
        if self.extra_dims:
            # the extra dimensions are the same for every batched argument
            ref = next(self.arg_index[n] for n, a, _ in self.args if not a.single)
            src = "args.args" if t.cuda else "args"
            for j in range(self.extra_dims):
                lines.append(
                    f"{ind}const std::size_t n_e{j} = {src}[{ref}].extent[{j}];"
                )

        self.fused = (
            self.find_fused(nodes, trace.out_nodes.values()) if self.fma else {}
        )
        fused_muls = {mul.id for _, mul, _ in self.fused.values()}
        v = {}
        body = []
        for n in nodes:
            if n.op == "stop_grad":
                v[n.id] = v[n.args[0].id]
                continue
            if n.id in fused_muls:
                continue
            name = f"v{n.id}"
            expr = self.fused_expr(n, v) if n.id in self.fused else self.expr(n, v)
            stmt = f"const {t.type_of(n.dtype)} {name} = {expr};"
            v[n.id] = name
            if n.id in invariant:
                lines.append(ind + stmt)
            else:
                body.append(stmt)

        stores = []
        for (oname, idx), node in trace.out_nodes.items():
            value = v[node.id]
            addr = self.address(oname, idx)
            if t.intrinsics:
                ops = t.intrinsics
                suffix = "_i" if node.dtype == "i" else ""
                if self.accumulate:
                    value = ops["add" + suffix].format(
                        ops["load" + suffix].format(addr), value
                    )
                stores.append(ops["store" + suffix].format(addr, value) + ";")
            elif t.vector:
                if self.accumulate:
                    vtype = t.type_of(node.dtype)
                    value = f"vload(VecTag<{vtype}>{{}}, {addr}) + {value}"
                stores.append(f"vstore({addr}, {value});")
            else:
                stores.append(f"{addr} {'+=' if self.accumulate else '='} {value};")

        # loops over the extra dimensions, outside the batch loop so that it
        # runs over contiguous entries
        depth = 1
        extra_open = []
        for j in range(self.extra_dims):
            extra_open.append(
                ind * depth + f"for (std::size_t e{j} = 0; e{j} < n_e{j}; ++e{j}) {{"
            )
            depth += 1
        extra_close = [ind * (depth - 1 - j) + "}" for j in range(self.extra_dims)]
        inner = ind * depth

        if t.cuda:
            lines.append(
                f"{ind}std::size_t b = begin + blockIdx.x * blockDim.x + threadIdx.x;"
            )
            lines.append(f"{ind}if (b >= end) return;")
            lines += extra_open
            lines += [inner + s for s in body + stores]
            lines += extra_close
            lines.append("}")
            return "\n".join(lines)
        step = str(t.lanes) if t.lanes else f"{t.ftype}::lanes" if t.vector else "1"
        cond = f"b + {step} <= end" if t.vector else "b < end"
        lines.append(f"{ind}std::size_t b = begin;")
        lines += extra_open
        if self.extra_dims:
            lines.append(f"{inner}b = begin;")
        lines.append(f"{inner}for (; {cond}; b += {step}) {{")
        lines += [inner + ind + s for s in body + stores]
        lines.append(f"{inner}}}")
        lines += extra_close
        lines.append(f"{ind}return b;")
        lines.append("}")
        return "\n".join(lines)


def emit_function(
    trace, target, fname, accumulate=False, hoist=True, fma=False, extra_dims=0
):
    """Without hoist, loop invariants are recomputed in every iteration. With fma,
    a product used only in an addition or subtraction is fused with it. A kernel
    with ellipsis arguments gets one function per number of extra dimensions,
    with loops over them around the batch loop."""
    if extra_dims and not trace.ellipsis:
        raise ValueError(f"{trace.name}: extra dimensions without an ellipsis")
    emitter = _Emitter(trace, target, accumulate, hoist, fma)
    emitter.extra_dims = extra_dims
    return emitter.emit(fname)

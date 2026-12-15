"""C++ code generation: plain functions without templates, one per target.

Every kernel becomes a loop over the batch range [begin, end). Arguments are
passed as an array of `KgArg` (data pointer, batch stride, SIMD vector step,
strides and sizes of the per-event dimensions, see src/cpu/kernelgen.hpp). Each
IR node is one statement, so the result does not depend on the compiler fusing
multiplies and adds differently per target.

Values that are the same for every event (uniform: constants, single inputs,
run-time sizes, loop indices, carried values of loops whose start and updates
are uniform, and everything computed from them only) are scalars also in
the vector code, broadcast where a vector operation uses them: loads at uniform
indices are plain vector loads, not lane-by-lane gathers. Uniform values outside
of loops are hoisted out of the batch loop.
"""

import math

from . import ir
from .dsl import Dim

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
        lanes=None, stype="float",
    ):  # fmt: skip
        self.name, self.ftype, self.btype, self.itype = name, ftype, btype, itype
        self.stype = stype
        self.vector, self.cuda = vector, cuda
        self.intrinsics, self.lanes = intrinsics, lanes
        self.f32 = None  # the float32 version of a vector target

    def type_of(self, dtype):
        t = {"f": self.ftype, "s": self.stype, "b": self.btype, "i": self.itype}[dtype]
        if t is None:
            raise NotImplementedError(f"{dtype} values on {self.name}")
        return t


def scalar_type(dtype):
    return {"f": "double", "s": "float", "b": "bool", "i": "me_int_t"}[dtype]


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
    # transcendental functions, see vector_math_prelude
    "math": "kg_math::{op}({args})",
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
    "itof": "vcvtq_f64_s64({0})",
    "ftoi": "vcvtq_s64_f64({0})",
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
    "math": "kg_math::{op}({args})",
    **_INT256,
    "ftoi": "_mm256_cvtepi32_epi64(_mm256_cvttpd_epi32({0}))",
    # ints fit in 32 bits: their low halves, converted
    "itof": (
        "_mm256_cvtepi32_pd(_mm256_castsi256_si128(_mm256_permutevar8x32_epi32("
        "{0}, _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6))))"
    ),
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
    "math": "kg_math::{op}({args})",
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
    "itof": "_mm512_cvtepi32_pd(_mm512_cvtepi64_epi32({0}))",
    "ftoi": "_mm512_cvtepi32_epi64(_mm512_cvttpd_epi32({0}))",
}

_FLOAT_KEYS = [
    k for k in NEON_OPS if not k.endswith("_i") and k not in ("itof", "ftoi")
]


def _float32_ops(ops, replace, **overrides):
    """The float64 intrinsics of the float keys, renamed for float32."""
    result = {}
    for key in _FLOAT_KEYS:
        text = ops[key]
        for old, new in replace:
            text = text.replace(old, new)
        result[key] = text
    result.update(overrides)
    result["where_s"], result["const_s"] = result["where_f"], result["const_f"]
    return result


# float32 vectors have twice the lanes, masks the same width as the floats
NEON32_OPS = _float32_ops(
    NEON_OPS,
    [("_f64", "_f32"), ("_u64", "_u32")],
    ne="vmvnq_u32(vceqq_f32({0}, {1}))",
    **{"not": "vmvnq_u32({0})"},
    isnan="vmvnq_u32(vceqq_f32({0}, {0}))",
    const_b="vdupq_n_u32({0} ? ~0U : 0U)",
)
AVX2_32_OPS = _float32_ops(
    AVX2_OPS,
    [("_pd", "_ps"), ("_sd", "_ss"), ("epi64x", "epi32"), ("-0.0", "-0.0f")],
)
AVX512Y_32_OPS = _float32_ops(
    AVX512Y_OPS,
    [("_pd", "_ps"), ("_sd", "_ss"), ("epi64x", "epi32"), ("-0.0", "-0.0f")],
    **{
        "not": "static_cast<__mmask8>(~{0})",
        "const_b": "static_cast<__mmask8>({0} ? 0xFF : 0)",
    },
)
AVX512_32_OPS = _float32_ops(
    AVX512_OPS,
    [("_pd", "_ps"), ("__mmask8", "__mmask16"), ("0xFF", "0xFFFF")],
    neg=(
        "_mm512_castsi512_ps(_mm512_xor_si512(_mm512_castps_si512({0}), "
        "_mm512_set1_epi32(0x80000000)))"
    ),
)

SCALAR = Target("scalar", "double", "bool", "me_int_t")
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
# float32 versions: no float64 and no integer values
for _t, _stype, _btype, _ops in (
    (NEON, "float32x4_t", "uint32x4_t", NEON32_OPS),
    (AVX2, "__m256", "__m256", AVX2_32_OPS),
    (AVX512Y, "__m256", "__mmask8", AVX512Y_32_OPS),
    (AVX512, "__m512", "__mmask16", AVX512_32_OPS),
):
    _t.f32 = Target(
        _t.name + "_f32", None, _btype, None, vector=True, intrinsics=_ops,
        lanes=2 * _t.lanes, stype=_stype,
    )  # fmt: skip
# vector targets of the generated kernels, with the define of their build
VECTOR_TARGETS = [
    ("USE_SIMD_NEON", NEON),
    ("USE_SIMD_AVX512", AVX512),
    ("USE_SIMD_AVX512Y", AVX512Y),
    ("USE_SIMD_AVX2", AVX2),
]
CUDA = Target("cuda", "double", "bool", "me_int_t", cuda=True)

# transcendental functions of the vector code (kg_math::f), one or two arguments
VECTOR_MATH_1 = (
    "sin", "cos", "tan", "atan", "acos", "atanh", "sinh", "cosh", "tanh", "exp",
    "expm1", "log", "log1p", "erf", "asinh",
)  # fmt: skip
VECTOR_MATH_2 = ("atan2", "pow")
VECTOR_MATH = ("libm", "apple", "sleef")
# headers of the intrinsics of each vector target
VECTOR_HEADERS = {
    "neon": ["<arm_neon.h>"],
    "avx2": ["<immintrin.h>"],
    "avx512y": ["<immintrin.h>"],
    "avx512": ["<immintrin.h>"],
}
# suffixes of the sleef functions: float64, float32
_SLEEF = {
    "neon": ("d2_u10", "f4_u10"),
    "avx2": ("d4_u10avx2", "f8_u10avx2"),
    "avx512y": ("d4_u10avx2", "f8_u10avx2"),
    "avx512": ("d8_u10avx512f", "f16_u10avx512f"),
}


def vector_math_prelude(target, policy):
    """Includes and the namespace kg_math with the transcendental functions of
    the vector code of a target, for float64 and float32 vectors:
      libm  libm on each lane, the same results as the scalar code
      apple Apple's <simd/math.h> (NEON only; asinh stays on libm, which is
            faster), up to a few ulp from libm
      sleef sleef, like the hand-written SIMD kernels"""
    if policy not in VECTOR_MATH:
        raise ValueError(f"vector math {policy!r}: one of {VECTOR_MATH}")
    if policy == "apple" and target.name != "neon":
        raise ValueError("vector math apple: NEON only")
    headers = ["<cmath>", "<cstring>", *VECTOR_HEADERS[target.name]]
    headers += {"apple": ["<simd/simd.h>"], "sleef": ["<sleef.h>"]}.get(policy, [])
    lines = [f"#include {h}" for h in headers]
    lines += ["", "namespace madspace::cpu::kg_math {", ""]
    if policy == "apple":
        lines += [
            "template <class T, class V>",
            "inline T bit_cast(V x) {",
            "    T r;",
            "    std::memcpy(&r, &x, sizeof(r));",
            "    return r;",
            "}",
            "",
        ]
    precisions = [(target, "double", _SLEEF[target.name][0], "simd_double"),
                  (target.f32, "float", _SLEEF[target.name][1], "simd_float")]  # fmt: skip
    for vt, scalar, sleef, simd in precisions:
        vtype = vt.ftype or vt.stype
        lanes = vt.lanes
        ops = vt.intrinsics
        for f in VECTOR_MATH_1 + VECTOR_MATH_2:
            two = f in VECTOR_MATH_2
            params = f"{vtype} x, {vtype} y" if two else f"{vtype} x"
            args = "x, y" if two else "x"
            if policy == "libm" or (policy == "apple" and f == "asinh"):
                body = [f"alignas(64) {scalar} a[{lanes}];"]
                body.append(ops["store"].format("a", "x") + ";")
                if two:
                    body.append(f"alignas(64) {scalar} b[{lanes}];")
                    body.append(ops["store"].format("b", "y") + ";")
                call = f"std::{f}(a[i], b[i])" if two else f"std::{f}(a[i])"
                body.append(f"for (int i = 0; i < {lanes}; ++i) a[i] = {call};")
                body.append(f"return {ops['load'].format('a')};")
            elif policy == "apple":
                stype = f"{simd}{lanes}"
                cast = ", ".join(f"bit_cast<{stype}>({v})" for v in args.split(", "))
                body = [f"return bit_cast<{vtype}>(simd::{f}({cast}));"]
            else:
                body = [f"return Sleef_{f}{sleef}({args});"]
            lines.append(f"inline {vtype} {f}({params}) {{")
            lines += ["    " + b for b in body]
            lines.append("}")
    lines += ["", "} // namespace madspace::cpu::kg_math", ""]
    return "\n".join(lines)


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
    if dtype == "s" and math.isfinite(value):
        text += "f"
    return text


_SCALAR_INFIX = dict(_INFIX, **{"and": "&&", "or": "||"})


class _Emitter:
    def __init__(self, trace, target, accumulate, hoist=True, fma=False, extra_dims=0):
        self.trace, self.target, self.accumulate = trace, target, accumulate
        self.hoist, self.fma, self.extra_dims = hoist, fma, extra_dims
        args = [(n, t, False) for n, t in trace.inputs]
        args += [(n, t, True) for n, t in trace.outputs]
        self.args = args
        self.arg_index = {n: i for i, (n, _, _) in enumerate(args)}
        self.arg_types = {n: t for n, t, _ in args}
        self.src = "args.args" if target.cuda else "args"
        self.names, self.bnames, self.uniform = {}, {}, {}
        self.graph_no = {id(trace.graph): 0}
        self.live, self.fused, self.fused_muls = {}, {}, set()
        self.need_bcast = set()
        # id of a carry param -> whether it is the same for every event
        self.carry_uniform = {}
        self.dims = set()
        self.tables = {}  # (values, dtype) -> array name
        # CUDA: the tables are __device__ arrays at namespace scope, named after
        # the function (set by emit)
        self.table_prefix = ""
        self.search_knots = {}  # id of a search -> (knots, low and high names)

    # ------------------------------------------------------------ analysis

    def root(self, n):
        """The node a free param stands for."""
        while n.op == "param" and n.attr[0] == "free":
            n = list(n.graph.free.values())[n.attr[1]][0]
        return n

    def analyse(self, graph, roots):
        no = self.graph_no.setdefault(id(graph), len(self.graph_no))
        live = ir.topo_live(roots)
        self.live[id(graph)] = live
        nodes = [n for n in graph.nodes if n.id in live]
        for n in nodes:
            u = self.uniform
            if n.op in ("const", "size", "index"):
                u[id(n)] = True
            elif n.op == "load":
                single = self.arg_types[n.attr[0]].single
                u[id(n)] = single and all(u[id(a)] for a in n.args)
            elif n.op == "param":
                if n.attr[0] == "free":
                    u[id(n)] = u[id(self.root(n))]
                else:
                    u[id(n)] = self.carry_uniform.get(id(n), False)
            elif n.op == "proj":
                u[id(n)] = self.carry_uniform.get(
                    id(n.args[0].attr.carries[n.attr]), False
                )
            elif n.op in ("scan", "store"):
                u[id(n)] = False
            else:
                u[id(n)] = all(u[id(a)] for a in n.args)
            if n.op == "size":
                self.dims.add(n.attr)
            elif n.op == "table":
                self.tables.setdefault(
                    (n.attr, n.dtype), f"{self.table_prefix}kg_table{len(self.tables)}"
                )
            elif n.op == "scan":
                if self.target.vector and not u[id(n.args[0])]:
                    # branches (loops of 0 or 1 iterations) are scalar only
                    raise NotImplementedError(
                        f"{self.trace.name}: loop counts that differ between events"
                    )
                self.analyse_scan(n)
        if self.fma:
            self.fused.update(self.find_fused(nodes, roots))
            self.fused_muls |= {id(mul) for _, mul, _ in self.fused.values()}
        del no

    def analyse_scan(self, n):
        """The body of a loop. A carried value is uniform if the loop count and
        its initial value are and the body computes a uniform new value from
        the uniform carries (a fixed point: assume all such carries uniform,
        drop those whose new value is not, repeat)."""
        u = self.uniform
        body = n.attr
        count_uniform = u[id(n.args[0])]
        inits = n.args[1 : 1 + len(body.carries)]
        flags = [count_uniform and u[id(x)] for x in inits]
        roots = list(body.new_carries) + body.graph.effects
        while True:
            for c, flag in zip(body.carries, flags):
                self.carry_uniform[id(c)] = flag
            self.analyse(body.graph, roots)
            new_flags = [
                flag and u[id(new)] for flag, new in zip(flags, body.new_carries)
            ]
            if new_flags == flags:
                return
            flags = new_flags

    def mark_broadcasts(self, graph, extra_roots=()):
        """Uniform values that vector operations use."""
        u = self.uniform

        def need(x):
            if u[id(x)]:
                self.need_bcast.add(id(self.root(x)))

        live = self.live[id(graph)]
        for n in graph.nodes:
            if n.id not in live or u[id(n)] or id(n) in self.fused_muls:
                continue
            if id(n) in self.fused:
                _, mul, c = self.fused[id(n)]
                for x in (*mul.args, c):
                    need(x)
            elif n.op == "scan":
                body = n.attr
                inits = n.args[1 : 1 + len(body.carries)]
                for c, x, new in zip(body.carries, inits, body.new_carries):
                    if not self.carry_uniform[id(c)]:
                        # a vector carry: initial and new values as vectors
                        need(x)
                        need(new)
                self.mark_broadcasts(body.graph)
            elif n.op == "store":
                need(n.args[0])
            elif n.op not in ("load", "proj", "param"):
                for x in n.args:
                    need(x)
        for x in extra_roots:
            need(x)

    def find_fused(self, nodes, roots):
        """Adds and subtractions with a product that has no other use."""
        uses = {}
        for n in nodes:
            for x in n.args:
                uses[id(x)] = uses.get(id(x), 0) + 1
            if n.op == "scan":
                for x in n.attr.new_carries:
                    uses[id(x)] = uses.get(id(x), 0) + 1
        for n in roots:
            uses[id(n)] = uses.get(id(n), 0) + 1

        def single_mul(x):
            return (
                x.op == "mul" and x.dtype in ir.FLOATS and uses.get(id(x)) == 1
                and x.graph is n.graph
            )  # fmt: skip

        fused = {}
        for n in nodes:
            if n.op not in ("add", "sub") or n.dtype != "f":
                continue
            x, y = n.args
            if single_mul(x):
                fused[id(n)] = ("fma" if n.op == "add" else "fms", x, y)
            elif single_mul(y):
                fused[id(n)] = ("fma" if n.op == "add" else "fnma", y, x)
        return fused

    # ------------------------------------------------------------ names

    def name(self, n):
        return self.names[id(self.root(n))]

    def vec(self, n):
        """The value as an operand of a vector operation."""
        if self.target.vector and self.uniform[id(n)]:
            return self.bnames[id(self.root(n))]
        return self.name(n)

    def broadcast(self, n, name):
        t = self.target
        key = "const_" + n.dtype
        return t.intrinsics[key].format(name)

    # ------------------------------------------------------------ memory

    def offset(self, name, spec, node, first_arg=0, lane=None):
        """Offset of an entry; with lane, the index arrays of a gather or
        scatter (see lanes_prelude) give the indices that differ per event."""
        a = self.arg_index[name]
        terms = []
        for k, i in enumerate(spec):
            if isinstance(i, tuple):
                x = node.args[i[1]]
                if self.target.vector and not self.uniform[id(x)]:
                    if lane is None:
                        raise NotImplementedError("indices that differ per event")
                    terms.append(f"kg_ix{i[1]}[{lane}] * a{a}_s{k}")
                    continue
                terms.append(f"{self.name(x)} * a{a}_s{k}")
            elif i:
                terms.append(f"{i} * a{a}_s{k}")
        atype = self.arg_types[name]
        if atype.ellipsis and not atype.single:
            terms = [f"e{j} * a{a}_e{j}" for j in range(self.extra_dims)] + terms
        return " + ".join(terms) if terms else "0"

    def address(self, name, spec, node=None):
        a = self.arg_index[name]
        t = self.target
        off = self.offset(name, spec, node)
        if self.arg_types[name].single:
            return f"a{a}[{off}]"
        step = f"a{a}_v" if t.vector else f"a{a}_b"
        return f"{'&' if t.vector else ''}a{a}[b * {step} + {off}]"

    def varying_index(self, node):
        """Whether a load or store has an index that differs between lanes."""
        if not self.target.vector or node is None:
            return False
        first = 0 if node.op == "load" else 1
        return any(not self.uniform[id(x)] for x in node.args[first:])

    def lanes_prelude(self, node):
        """Arrays kg_ix<j> with the lanes of the indices that differ per event."""
        t = self.target
        lines = []
        for j, x in enumerate(node.args):
            if x.dtype == "i" and not self.uniform[id(x)]:
                lines.append(f"alignas(64) me_int_t kg_ix{j}[{t.lanes}];")
                lines.append(
                    t.intrinsics["store_i"].format(f"kg_ix{j}", self.vec(x)) + ";"
                )
        return lines

    def lane_address(self, name, spec, node, lane):
        a = self.arg_index[name]
        off = self.offset(name, spec, node, lane=lane)
        if self.arg_types[name].single:
            return f"a{a}[{off}]"
        return f"a{a}[(b + {lane}) * a{a}_v + {off}]"

    def gather_expr(self, n):
        """A vector load with indices that differ per event, lane by lane."""
        t = self.target
        name, spec = n.attr
        suffix = "_i" if n.dtype == "i" else ""
        ctype = scalar_type(n.dtype)
        lines = self.lanes_prelude(n)
        lines.append(f"alignas(64) {ctype} kg_t[{t.lanes}];")
        addr = self.lane_address(name, spec, n, "l")
        lines.append(f"for (int l = 0; l < {t.lanes}; ++l) kg_t[l] = {addr};")
        lines.append(f"return {t.intrinsics['load' + suffix].format('kg_t')};")
        return "[&]() { " + " ".join(lines) + " }()"

    def scatter_stmt(self, name, spec, value_node, add, node):
        t = self.target
        if self.arg_types[name].single:
            raise NotImplementedError("vector stores to single outputs")
        suffix = "_i" if value_node.dtype == "i" else ""
        ctype = scalar_type(value_node.dtype)
        lines = self.lanes_prelude(node)
        lines.append(f"alignas(64) {ctype} kg_t[{t.lanes}];")
        lines.append(
            t.intrinsics["store" + suffix].format("kg_t", self.vec(value_node)) + ";"
        )
        addr = self.lane_address(name, spec, node, "l")
        op = "+=" if add else "="
        lines.append(f"for (int l = 0; l < {t.lanes}; ++l) {addr} {op} kg_t[l];")
        return "{ " + " ".join(lines) + " }"

    def store_stmt(self, name, spec, value_node, add, node=None):
        t = self.target
        if self.varying_index(node):
            return self.scatter_stmt(name, spec, value_node, add, node)
        addr = self.address(name, spec, node)
        if t.vector and not self.arg_types[name].single:
            ops = t.intrinsics
            suffix = "_i" if value_node.dtype == "i" else ""
            value = self.vec(value_node)
            if add:
                value = ops["add" + suffix].format(
                    ops["load" + suffix].format(addr), value
                )
            return ops["store" + suffix].format(addr, value) + ";"
        if t.vector:
            # a single output: a gradient summed over the batch, scalar code only
            raise NotImplementedError("vector stores to single outputs")
        value = self.name(value_node)
        if t.cuda and add and value_node.dtype != "b":
            # many threads add to the same entry of a single output and of a
            # broadcast gradient (batch stride 0): atomically there only
            a = self.arg_index[name]
            if self.arg_types[name].single:
                return f"atomicAdd(&{addr}, {value});"
            # threads of other entries of the extra dimensions (grid y) add to
            # an entry broadcast along them (extra stride 0) too
            bcast = [f"a{a}_b == 0"]
            if self.arg_types[name].ellipsis:
                bcast += [f"a{a}_e{j} == 0" for j in range(self.extra_dims)]
            return (
                f"if ({' || '.join(bcast)}) atomicAdd(&{addr}, {value}); "
                f"else {addr} += {value};"
            )
        return f"{addr} {'+=' if add else '='} {value};"

    def _index(self, node, spec):
        """The index of a load or store: ints, and ("node", id) for the nodes of
        run-time indices."""
        return tuple(
            ("node", id(self.root(node.args[i[1]]))) if isinstance(i, tuple) else i
            for i in spec
        )

    def same_entry(self, graph, load, store):
        """Whether a load reads the entry that a later store of the same graph
        writes, with no store between them that may change it."""
        name, spec, _ = store.attr
        if load.op != "load" or load.graph is not graph or load.attr[0] != name:
            return False
        index = self._index(store, spec)
        if self._index(load, load.attr[1]) != index:
            return False
        for e in graph.effects:
            if e is store or not (load.id < e.id < store.id):
                continue
            if e.op == "scan" and name in ir.stored_names(e.attr.graph):
                return False
            if e.op == "store" and e.attr[0] == name:
                other = self._index(e, e.attr[1])
                # another entry: an integer index that differs
                if not any(
                    isinstance(a, int) and isinstance(b, int) and a != b
                    for a, b in zip(index, other)
                ):
                    return False
        return True

    def store_back_stmt(self, graph, store):
        """Stores of an entry's own value (generate(n, f) with f returning the
        entries it does not change, as boost_beam): "" for none, and a store
        under the condition for where(c, x, entry). None for other stores. The
        compiler then drops the loads and selects that are no longer used, so
        that the kernel reads and writes only the entries that change."""
        name, spec, _ = store.attr
        value = store.args[0]
        if self.same_entry(graph, value, store):
            return ""
        if value.op != "where" or value.dtype == "b":
            return None
        cond, x, y = value.args
        if self.same_entry(graph, y, store):
            cond, new = self.name(cond), x
        elif self.same_entry(graph, x, store):
            cond, new = f"!{self.name(cond)}", y
        else:
            return None
        return f"if ({cond}) {self.store_stmt(name, spec, new, False, store)}"

    # ------------------------------------------------------------ expressions

    def scalar_expr(self, n):
        t = self.target
        a = [self.name(x) for x in n.args]
        op = n.op
        if op == "const":
            return _literal(n.attr, n.dtype, SCALAR if not t.cuda else t)
        if op == "load":
            return self.search_knot(n) or self.address(n.attr[0], n.attr[1], n)
        if op == "stop_grad":
            return a[0]
        if op in ("itof", "ftoi", "cvt"):
            return f"static_cast<{scalar_type(n.dtype)}>({a[0]})"
        if op == "table":
            return f"{self.tables[(n.attr, n.dtype)]}[{a[0]}]"
        if op == "div" and t.cuda and n.dtype == "f" and self.accumulate:
            # see kg_div in kernelgen_types.cuh: a zero numerator otherwise takes
            # the slow path of the division. Only in backward kernels, where
            # masked cotangents make zeros frequent: elsewhere the extra
            # selects cost more (Rambo 5% slower)
            return f"kg_div({a[0]}, {a[1]})"
        if op in _SCALAR_INFIX:
            return f"{a[0]} {_SCALAR_INFIX[op]} {a[1]}"
        if op == "not":
            return f"!{a[0]}"
        if op == "neg":
            return f"-{a[0]}"
        if op == "where":
            return f"{a[0]} ? {a[1]} : {a[2]}"
        if op == "isnan" or op in ir.MATH_FUNCS:
            return f"{op}({', '.join(a)})"
        raise NotImplementedError(op)

    def fused_expr(self, n, vector):
        kind, mul, c = self.fused[id(n)]
        get = self.vec if vector else self.name
        a, b = (get(x) for x in mul.args)
        c = get(c)
        t = self.target
        if vector:
            return t.intrinsics[kind].format(a, b, c)
        fma = "fma" if t.cuda else "std::fma"
        return {
            "fma": f"{fma}({a}, {b}, {c})",
            "fms": f"{fma}({a}, {b}, -{c})",
            "fnma": f"{fma}(-{a}, {b}, {c})",
        }[kind]

    def vector_expr(self, n):
        ops = self.target.intrinsics
        op = n.op
        if op == "load" and self.varying_index(n):
            return self.gather_expr(n)
        if op == "load":
            name, spec = n.attr
            key = "load" + ("_i" if n.dtype == "i" else "")
            return ops[key].format(self.address(name, spec, n))
        if op == "stop_grad":
            return self.vec(n.args[0])
        a = [self.vec(x) for x in n.args]
        if op == "where":
            return ops["where_" + n.dtype].format(*a)
        if op == "cvt":
            raise NotImplementedError("conversions in vector code")
        if op == "table":
            raise NotImplementedError("table lookups that differ between events")
        if op in ("itof", "ftoi"):
            if op not in ops:
                raise NotImplementedError(f"{op} on {self.target.name}")
            return ops[op].format(*a)
        if any(x.dtype == "i" for x in n.args):
            return ops[op + "_i"].format(*a)
        if op in ops:
            return ops[op].format(*a)
        if op in ir.MATH_FUNCS:
            return ops["math"].format(op=op, args=", ".join(a))
        raise NotImplementedError(op)

    # ------------------------------------------------------------ statements

    def stmts(self, graph, nodes, out):
        """Statements of the nodes of one graph, appended to out (lines and
        nested blocks as (header, lines) pairs)."""
        t = self.target
        g = self.graph_no[id(graph)]
        prefix = f"v{g}_" if g else "v"
        for n in nodes:
            key = id(n)
            if n.op == "param":
                if n.attr[0] != "carry":
                    continue
                self.names[key] = f"c{g}_{n.attr[1]}"
            elif n.op == "size":
                self.names[key] = f"n_{n.attr}"
            elif n.op == "index":
                self.names[key] = f"i{g}"
            elif n.op == "proj":
                gb = self.graph_no[id(n.args[0].attr.graph)]
                self.names[key] = f"c{gb}_{n.attr}"
            elif key in self.fused_muls:
                continue
            elif n.op == "scan":
                self.scan(n, out)
                continue
            elif n.op == "store":
                name, spec, mode = n.attr
                if t.cuda and mode == "set":
                    stmt = self.store_back_stmt(graph, n)
                    if stmt is not None:
                        if stmt:
                            out.append(stmt)
                        continue
                out.append(self.store_stmt(name, spec, n.args[0], mode == "add", n))
                continue
            elif n.op == "search":
                self.search(n, f"{prefix}{n.id}", out)
                continue
            elif n.op == "stop_grad":
                self.names[key] = self.name(n.args[0])
                if self.uniform[key] and t.vector and key in self.need_bcast:
                    self.bnames[key] = self.vec(n.args[0])
                continue
            else:
                uniform = self.uniform[key]
                vector = t.vector and not uniform
                if key in self.fused:
                    expr = self.fused_expr(n, vector)
                elif vector:
                    expr = self.vector_expr(n)
                else:
                    expr = self.scalar_expr(n)
                ctype = t.type_of(n.dtype) if vector else scalar_type(n.dtype)
                name = f"{prefix}{n.id}"
                self.names[key] = name
                out.append(f"const {ctype} {name} = {expr};")
            if t.vector and self.uniform[key] and key in self.need_bcast:
                bname = f"b{self.names[key]}"
                self.bnames[key] = bname
                vtype = t.type_of(n.dtype)
                out.append(
                    f"const {vtype} {bname} = {self.broadcast(n, self.names[key])};"
                )

    def search(self, n, name, out):
        """The bisection loop of the C++ binary_search, which stops at the first
        segment that contains x."""
        if self.target.vector and not self.uniform[id(n)]:
            raise NotImplementedError(f"{self.trace.name}: search in vector code")
        knots = n.attr[0]
        a = self.arg_index[knots]
        ftype = scalar_type(self.arg_types[knots].dtype)
        x, size = self.name(n.args[0]), self.name(n.args[1])
        self.names[id(n)] = name
        # the knots of the segment as the loop loaded them, for the loads of
        # knots[index] and knots[index + 1] (see search_knot): reloading costs more
        self.search_knots[id(n)] = (knots, f"{name}_low", f"{name}_high")
        out.append(f"me_int_t {name} = 0;")
        out.append(f"{ftype} {name}_low = a{a}[0], {name}_high = a{a}[a{a}_s0];")
        head = f"for (me_int_t low = 0, high = {size}; low <= high;) {{"
        found = (
            f"{name} = index; {name}_low = knot_low; {name}_high = knot_high; break;"
        )
        out.append((head, [
            "const me_int_t index = low + (high - low) / 2;",
            f"const {ftype} knot_low = a{a}[index * a{a}_s0];",
            f"const {ftype} knot_high = a{a}[(index + 1) * a{a}_s0];",
            f"if (knot_low <= {x} && {x} <= knot_high) {{ {found} }}",
            f"if (knot_low < {x}) low = index + 1; else high = index - 1;",
        ]))  # fmt: skip

    def search_knot(self, n):
        """The variable of a search that holds the knot a load of knots[index]
        or knots[index + 1] reads, None for other loads."""
        if n.op != "load" or len(n.args) != 1:
            return None
        index = n.args[0]
        if id(index) in self.search_knots:
            high = False
        elif index.op == "add" and any(
            x.op == "const" and x.attr == 1 for x in index.args
        ):
            index, high = next(x for x in index.args if x.op != "const"), True
        else:
            return None
        knots, low_name, high_name = self.search_knots.get(id(index), (None,) * 3)
        if knots != n.attr[0]:
            return None
        return high_name if high else low_name

    def scan(self, n, out):
        body = n.attr
        g = self.graph_no[id(body.graph)]
        count = self.name(n.args[0])
        for k, c in enumerate(body.carries):
            init = n.args[1 + k]
            ctype, value = self.carry_type(c), self.carry_value(c, init)
            out.append(f"{ctype} c{g}_{k} = {value};")
        if body.reverse:
            head = f"for (me_int_t i{g} = {count} - 1; i{g} >= 0; --i{g}) {{"
        else:
            head = f"for (me_int_t i{g} = 0; i{g} < {count}; ++i{g}) {{"
        inner = []
        live = self.live[id(body.graph)]
        self.stmts(body.graph, [x for x in body.graph.nodes if x.id in live], inner)
        news = []
        for k, (c, new) in enumerate(zip(body.carries, body.new_carries)):
            if new is c:
                continue
            ctype, value = self.carry_type(c), self.carry_value(c, new)
            inner.append(f"const {ctype} n{g}_{k} = {value};")
            news.append(f"c{g}_{k} = n{g}_{k};")
        inner += news
        out.append((head, inner))

    def carry_type(self, c):
        """Uniform carries are scalars also in the vector code."""
        if self.target.vector and not self.carry_uniform[id(c)]:
            return self.target.type_of(c.dtype)
        return scalar_type(c.dtype)

    def carry_value(self, c, x):
        return self.name(x) if self.carry_uniform[id(c)] else self.vec(x)

    # ------------------------------------------------------------ function

    def emit(self, fname):
        t = self.target
        trace = self.trace
        roots = trace.roots
        if t.cuda:
            self.table_prefix = f"{fname}_"
        self.analyse(trace.graph, roots)
        self.mark_broadcasts(trace.graph, list(trace.out_nodes.values()))
        live = self.live[id(trace.graph)]
        nodes = [n for n in trace.nodes if n.id in live]

        lines = []
        ind = "    "
        if t.cuda:
            for (values, dtype), tname in self.tables.items():
                lit = ", ".join(_literal(v, dtype, t) for v in values)
                lines.append(
                    f"__device__ const {scalar_type(dtype)} {tname}[] = {{{lit}}};"
                )
            lines.append(
                f"__global__ void {fname}(const KgArgsN<{len(self.args)}> args, "
                "std::size_t begin, std::size_t end) {"
            )
        else:
            if not trace.autovectorize and not t.vector:
                lines += [
                    "#if defined(__GNUC__) && !defined(__clang__)",
                    '__attribute__((optimize("no-tree-vectorize")))',
                    "#endif",
                ]
            lines.append(
                f"[[maybe_unused]] static std::size_t {fname}(const KgArg* args, std::size_t begin, std::size_t end) {{"
            )
        src = self.src
        used = self.used_args(trace.graph)
        used |= {o for o, _ in trace.out_nodes}
        for name, atype, is_output in self.args:
            if name not in used:
                continue
            i = self.arg_index[name]
            ctype = scalar_type(atype.dtype)
            if t.cuda and not is_output:
                # inputs are only read and never alias an output: the compiler
                # may then use the read-only cache and move loads across stores
                lines.append(
                    f"{ind}const {ctype}* __restrict__ a{i} = "
                    f"static_cast<const {ctype}*>({src}[{i}].data);"
                )
            else:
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
            for j in range(self.extra_dims):
                lines.append(
                    f"{ind}const std::size_t n_e{j} = {src}[{ref}].extent[{j}];"
                )
        for dim in sorted(self.dims):
            lines.append(ind + self.dim_size(dim))
        for (values, dtype), tname in self.tables.items():
            if t.cuda:
                continue  # before the function
            lit = ", ".join(_literal(v, dtype, SCALAR) for v in values)
            lines.append(
                f"{ind}static constexpr {scalar_type(dtype)} {tname}[] = {{{lit}}};"
            )

        # uniform values hoisted out of the batch loop, but not the carries of
        # loops (which run in it) and what is computed from them
        pinned = set()
        for n in nodes:
            if n.op == "proj" or any(id(x) in pinned for x in n.args):
                pinned.add(id(n))
        hoisted = [n for n in nodes if self.hoist and self.uniform[id(n)]
                   and n.op not in ("index",) and id(n) not in pinned]  # fmt: skip
        pre = []
        self.stmts(trace.graph, hoisted, pre)
        lines += [ind + x for x in pre]
        body = []
        hoisted_ids = {id(n) for n in hoisted}
        rest = [n for n in nodes if id(n) not in hoisted_ids]
        if trace.batch_inner and not t.vector and not t.cuda and not self.extra_dims:
            return "\n".join(lines + self.batch_inner_loops(rest))
        self.stmts(trace.graph, rest, body)
        for (oname, idx), node in trace.out_nodes.items():
            body.append(self.store_stmt(oname, idx, node, self.accumulate))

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
            if not self.extra_dims:
                lines += _flatten(body, ind)
                lines.append("}")
                return "\n".join(lines)
            # the extra dimensions run over the y index of the grid (see
            # kg_launch_kernel), as the hand-written kernels spread them over
            # threads: a loop inside the thread leaves too few threads
            n = " * ".join(f"n_e{j}" for j in range(self.extra_dims))
            lines.append(f"{ind}const unsigned kg_ne = static_cast<unsigned>({n});")
            lines.append(
                f"{ind}for (unsigned kg_e = blockIdx.y; kg_e < kg_ne; "
                "kg_e += gridDim.y) {"
            )
            inner = ind * 2
            lines.append(f"{inner}unsigned kg_r = kg_e;")
            for j in reversed(range(self.extra_dims)):
                if j:
                    lines.append(
                        f"{inner}const std::size_t e{j} = "
                        f"kg_r % static_cast<unsigned>(n_e{j});"
                    )
                    lines.append(f"{inner}kg_r /= static_cast<unsigned>(n_e{j});")
                else:
                    lines.append(f"{inner}const std::size_t e0 = kg_r;")
            lines += _flatten(body, inner)
            lines.append(f"{ind}}}")
            lines.append("}")
            return "\n".join(lines)
        step = str(t.lanes) if t.vector else "1"
        cond = f"b + {step} <= end" if t.vector else "b < end"
        lines.append(f"{ind}std::size_t b = begin;")
        lines += extra_open
        if self.extra_dims:
            lines.append(f"{inner}b = begin;")
        lines.append(f"{inner}for (; {cond}; b += {step}) {{")
        lines += _flatten(body, inner + ind)
        lines.append(f"{inner}}}")
        lines += extra_close
        lines.append(f"{ind}return b;")
        lines.append("}")
        return "\n".join(lines)

    def batch_inner_loops(self, rest):
        """The loop of a batch_inner kernel around the batch loop, the values
        of its body that are the same for every event before the batch loop."""
        name = self.trace.name
        if self.trace.out_nodes or len(rest) != 1 or rest[0].op != "scan":
            raise ValueError(f"{name}: batch_inner needs a kernel that is one loop")
        scan = rest[0]
        body = scan.attr
        if body.carries or body.reverse or not self.uniform[id(scan.args[0])]:
            raise ValueError(
                f"{name}: batch_inner needs a forward loop without carries over a "
                "size that is the same for every event"
            )
        outputs = {n for n, _ in self.trace.outputs}
        for n in body.graph.nodes:
            nested = n.op == "scan" and ir.stored_names(n.attr.graph)
            loads_output = n.op == "load" and n.attr[0] in outputs
            # every entry of the loop writes its own elements: the order of the
            # entries and of the events does not matter
            own = n.op != "store" or (
                n.attr[1] and isinstance(n.attr[1][0], tuple)
                and n.args[n.attr[1][0][1]] is body.index
            )  # fmt: skip
            if nested or loads_output or not own:
                raise ValueError(
                    f"{name}: batch_inner needs loop entries that are independent"
                )
        g = self.graph_no[id(body.graph)]
        count = self.name(scan.args[0])
        live = self.live[id(body.graph)]
        nodes = [x for x in body.graph.nodes if x.id in live]
        same = [
            x for x in nodes if self.uniform[id(x)] and x.op not in ("scan", "store")
        ]
        outer, inner = [], []
        self.stmts(body.graph, same, outer)
        same_ids = {id(x) for x in same}
        self.stmts(body.graph, [x for x in nodes if id(x) not in same_ids], inner)
        ind = "    "
        lines = [f"{ind}for (me_int_t i{g} = 0; i{g} < {count}; ++i{g}) {{"]
        lines += _flatten(outer, ind * 2)
        lines.append(f"{ind * 2}for (std::size_t b = begin; b < end; ++b) {{")
        lines += _flatten(inner, ind * 3)
        lines += [f"{ind * 2}}}", f"{ind}}}", f"{ind}return end;", "}"]
        return lines

    def used_args(self, graph):
        used = set()
        for n in graph.nodes:
            if n.op in ("load", "store", "search"):
                used.add(n.attr[0])
            elif n.op == "scan":
                used |= self.used_args(n.attr.graph)
        return used

    def dim_size(self, dim):
        """Definition of a run-time size, from the first argument that has it."""
        for name, atype, _ in self.args:
            if atype.dtype == "z":
                continue  # a size argument: only the outputs have the size
            for k, d in enumerate(atype.shape):
                if isinstance(d, Dim) and d.name == dim:
                    i = self.arg_index[name]
                    size = f"static_cast<me_int_t>({self.src}[{i}].size[{k}])"
                    if d.offset:
                        size = f"({size} - {d.offset})"
                    if d.scale != 1:
                        size = f"{size} / {d.scale}"
                    return f"const me_int_t n_{dim} = {size};"
        raise ValueError(f"no argument has the dimension {dim}")


def _flatten(items, indent):
    lines = []
    for x in items:
        if isinstance(x, tuple):
            head, inner = x
            lines.append(indent + head)
            lines += _flatten(inner, indent + "    ")
            lines.append(indent + "}")
        else:
            lines.append(indent + x)
    return lines


def _dtypes(graph):
    for n in graph.nodes:
        yield n.dtype
        if n.op == "scan":
            yield from _dtypes(n.attr.graph)


def vector_target(trace, target):
    """The float64 or the float32 version of a vector target, by the floats of
    the kernel; kernels with both have no vector version."""
    dtypes = {t.dtype for _, t in trace.inputs + trace.outputs}
    dtypes |= set(_dtypes(trace.graph))
    if "s" not in dtypes:
        return target
    if "f" in dtypes or "i" in dtypes:
        raise NotImplementedError(f"{trace.name}: mixed precision in vector code")
    return target.f32


def vectorizable(trace):
    """Whether a kernel has vector code: not for mixed precision and loop counts
    that differ between events."""
    try:
        emit_function(trace, NEON, "probe")
        return True
    except NotImplementedError:
        return False


def emit_function(
    trace, target, fname, accumulate=False, hoist=True, fma=False, extra_dims=0
):
    """Without hoist, loop invariants are recomputed in every iteration. With fma,
    a product used only in an addition or subtraction is fused with it. A kernel
    with ellipsis arguments gets one function per number of extra dimensions,
    with loops over them around the batch loop."""
    if extra_dims and not trace.ellipsis:
        raise ValueError(f"{trace.name}: extra dimensions without an ellipsis")
    if target.vector:
        target = vector_target(trace, target)
    return _Emitter(trace, target, accumulate, hoist, fma, extra_dims).emit(fname)

"""Compile generated scalar kernels into a shared library and call them through
ctypes, without the madspace runtime. Used by the tests and benchmarks."""

import ctypes
import hashlib
import platform
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import backend_c
from .backend_numpy import concrete_shape, sizes_of

_PRELUDE = """
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>
using me_int_t = std::int32_t; // as madspace
struct KgArg {
    void* data;
    std::size_t bstride;
    std::size_t vstep;
    std::size_t stride[3];
    std::size_t estride[3];
    std::size_t extent[3];
    std::size_t size[3];
};
inline double where(bool c, double a, double b) { return c ? a : b; }
inline float where(bool c, float a, float b) { return c ? a : b; }
inline me_int_t where(bool c, me_int_t a, me_int_t b) { return c ? a : b; }
inline double max(double a, double b) { return a > b ? a : b; }
inline double min(double a, double b) { return a < b ? a : b; }
inline float max(float a, float b) { return a > b ? a : b; }
inline float min(float a, float b) { return a < b ? a : b; }
using std::acos; using std::asinh; using std::atan; using std::atan2;
using std::atanh; using std::cos; using std::cosh; using std::erf; using std::exp;
using std::expm1; using std::fabs; using std::log; using std::log1p; using std::pow;
using std::sin; using std::sinh; using std::sqrt; using std::tan; using std::tanh;
using std::isnan;
"""


class KgArg(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("bstride", ctypes.c_size_t),
        ("vstep", ctypes.c_size_t),
        ("stride", ctypes.c_size_t * 3),
        ("estride", ctypes.c_size_t * 3),
        ("extent", ctypes.c_size_t * 3),
        ("size", ctypes.c_size_t * 3),
    ]


def _np_dtype(t):
    return {"f": np.float64, "s": np.float32, "i": np.int32, "z": np.int32}[t.dtype]


def _extra_dims(trace, args):
    """Extra dimensions of the ellipsis arguments, from the first batched input."""
    if not trace.ellipsis:
        return ()
    for name, t in trace.inputs:
        if not t.single and name in args:
            shape = np.shape(args[name])
            return tuple(shape[1 : len(shape) - len(t.shape)])
    raise ValueError("need a batched input")


class Library:
    """traces: {function name: (trace, accumulate)}."""

    def __init__(self, traces, flags=("-O3",), cache_dir=None, fma=False, extra_dims=0):
        src = [_PRELUDE]
        for fname, (trace, accumulate) in traces.items():
            # prefixed: kernels like log or sqrt would clash with libm
            body = backend_c.emit_function(
                trace,
                backend_c.SCALAR,
                f"kg_{fname}",
                accumulate,
                fma=fma,
                extra_dims=extra_dims if trace.ellipsis else 0,
            )
            # (after the attributes that precede some functions)
            src.append(body.replace("[[maybe_unused]] static ", 'extern "C" '))
        source = "\n".join(src)
        digest = hashlib.sha1((source + " ".join(flags)).encode()).hexdigest()[:16]
        cache = Path(cache_dir or tempfile.gettempdir()) / "kernelgen_standalone"
        cache.mkdir(parents=True, exist_ok=True)
        lib_path = cache / f"kg_{digest}.so"
        if not lib_path.exists():
            cpp = cache / f"kg_{digest}.cpp"
            cpp.write_text(source)
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    *flags,
                    *NO_CONTRACT,
                    "-shared",
                    "-fPIC",
                    "-o",
                    str(lib_path),
                    str(cpp),
                ],
                check=True,
            )
        self.lib = ctypes.CDLL(str(lib_path))
        self.traces = traces
        for fname in traces:
            fn = getattr(self.lib, f"kg_{fname}")
            fn.restype = ctypes.c_size_t
            fn.argtypes = [ctypes.POINTER(KgArg), ctypes.c_size_t, ctypes.c_size_t]

    def call(self, fname, args, accumulate=None, prepared=None):
        """Run a function on numpy arrays (batch dimension first, singles without),
        returns the output arrays. With accumulate the outputs start from copies
        of those arrays."""
        trace, _ = self.traces[fname]
        kg_args, outs, batch, keep = prepared or self.prepare(fname, args, accumulate)
        getattr(self.lib, f"kg_{fname}")(kg_args, 0, batch)
        return outs

    def prepare(self, fname, args, accumulate=None):
        trace, _ = self.traces[fname]
        types = dict(trace.inputs)
        batch = max(len(args[n]) for n, t in trace.inputs if not t.single and n in args)
        extra = _extra_dims(trace, args)
        outs = {}
        for name, t in trace.outputs:
            if accumulate is not None and name in accumulate:
                outs[name] = np.array(accumulate[name], dtype=_np_dtype(t), copy=True)
            else:
                shape = concrete_shape(t.shape, sizes_of(trace, args))
                outs[name] = np.zeros(
                    shape if t.single else (batch,) + extra + shape,
                    dtype=_np_dtype(t),
                )
        arrays = [
            np.ascontiguousarray(args[n], dtype=_np_dtype(t)) if n in args else None
            for n, t in trace.inputs
        ] + [outs[n] for n, _ in trace.outputs]
        kg_args = (KgArg * len(arrays))()
        all_types = list(types.values()) + [t for _, t in trace.outputs]
        for kg, arr, t in zip(kg_args, arrays, all_types):
            if arr is None:
                continue
            item = arr.itemsize
            strides = [s // item for s in arr.strides]
            kg.data = arr.ctypes.data
            if t.single:
                kg.bstride = 0
                inner = strides
            else:
                kg.bstride = strides[0] if arr.shape[0] > 1 else 0
                n_extra = len(extra) if t.ellipsis else 0
                for j in range(n_extra):
                    kg.estride[j] = strides[1 + j]
                    kg.extent[j] = extra[j]
                inner = strides[1 + n_extra :]
            for k, s in enumerate(inner):
                kg.stride[k] = s
            for k, n in enumerate(arr.shape[arr.ndim - len(t.shape) :]):
                kg.size[k] = n
        return kg_args, outs, batch, arrays


_ENTRY = """
struct KgEntry {
    std::size_t (*vector)(const KgArg*, std::size_t, std::size_t);
    std::size_t (*scalar)(const KgArg*, std::size_t, std::size_t);
};
"""

_MAIN = """
#include <cstdio>
#include <vector>
static std::uint64_t read_u64() {
    std::uint64_t x;
    if (std::fread(&x, 8, 1, stdin) != 1) std::exit(1);
    return x;
}
int main() {
    std::uint64_t index = read_u64(), batch = read_u64(), n_args = read_u64();
    std::uint64_t use_vector = read_u64();
    std::vector<KgArg> args(n_args);
    std::vector<std::vector<double>> data(n_args);
    for (std::uint64_t i = 0; i < n_args; ++i) {
        args[i].bstride = read_u64();
        args[i].vstep = read_u64();
        for (auto& s : args[i].stride) s = read_u64();
        for (auto& s : args[i].estride) s = read_u64();
        for (auto& s : args[i].extent) s = read_u64();
        for (auto& s : args[i].size) s = read_u64();
        std::uint64_t bytes = read_u64();
        data[i].resize((bytes + 7) / 8);
        // padded to 8 bytes, as written by VectorExecutable.call
        if (std::fread(data[i].data(), 8, data[i].size(), stdin) != data[i].size()) {
            return 1;
        }
        args[i].data = data[i].data();
    }
    std::size_t b = use_vector ? kg_table[index].vector(args.data(), 0, batch) : 0;
    std::fwrite(&b, 8, 1, stdout);
    kg_table[index].scalar(args.data(), b, batch);
    for (auto& d : data) std::fwrite(d.data(), 8, d.size(), stdout);
}
"""

# compiler flags of each vector target, as in CMakeLists.txt. The
# x86 targets are cross-compiled with -arch x86_64 on Macs (run through Rosetta
# on Apple ARM); gcc does not know -arch, and elsewhere the native compiler
# targets the machine itself.
_X86 = ["-arch", "x86_64"] if platform.system() == "Darwin" else []
VECTOR_FLAGS = {
    "neon": [],
    "avx2": [*_X86, "-mavx2", "-mfma"],
    "avx512y": [
        *_X86, "-mavx2", "-mfma", "-mavx512f", "-mavx512vl",
        "-mavx512dq",
    ],
    "avx512": [*_X86, "-mavx512f", "-mfma"],
}  # fmt: skip


def _is_gcc():
    try:
        version = subprocess.run(
            ["c++", "--version"], capture_output=True, text=True
        ).stdout
    except OSError:
        return False
    return "clang" not in version.lower()


# as the generated sources in CMakeLists.txt: the generator decides where
# products are fused into FMA, the compiler must not contract the others. And
# for the comparison of the vector functions (libm on each lane) with the scalar
# ones bit for bit: gcc merges sin(x) and cos(x) of the scalar code into one
# sincos(x), which glibc can round differently from cos(x) by an ulp. Only for
# gcc: with Apple clang for x86_64 these flags make the two differ instead.
NO_CONTRACT = ["-ffp-contract=off"]
if _is_gcc():
    NO_CONTRACT += ["-fno-builtin-sin", "-fno-builtin-cos"]


class VectorExecutable:
    """Generated vector kernels of one target with their scalar versions for the
    remaining entries, in an executable that gets its arguments on stdin. It can
    run kernels of another architecture, e.g. x86 through Rosetta. Transcendental
    functions are libm on each lane (vector math libm).

    traces: {function name: (trace, accumulate)}."""

    def __init__(
        self, traces, target, flags=("-O2",), cache_dir=None, fma=False, extra_dims=0
    ):
        vec = {t.name: t for t in backend_c.VECTOR_TARGETS}[target]
        src = [_PRELUDE, "#include <cstdlib>", _ENTRY]
        src.append(backend_c.vector_math_prelude(vec, "libm"))
        src.append("using namespace madspace::cpu;")
        names = list(traces)
        for fname, (trace, accumulate) in traces.items():
            extra = extra_dims if trace.ellipsis else 0
            src.append(
                backend_c.emit_function(
                    trace,
                    backend_c.SCALAR,
                    fname,
                    accumulate,
                    fma=fma,
                    extra_dims=extra,
                )
            )
            src.append(
                backend_c.emit_function(
                    trace,
                    vec,
                    f"{fname}_vec",
                    accumulate,
                    fma=fma,
                    extra_dims=extra,
                )
            )
        table = ", ".join(f"{{{n}_vec, {n}}}" for n in names)
        src.append(f"static const KgEntry kg_table[] = {{{table}}};")
        src.append(_MAIN)
        source = "\n".join(src)
        all_flags = ["-std=c++17", *flags, *NO_CONTRACT, *VECTOR_FLAGS[target]]
        key = source + " ".join(all_flags)
        digest = hashlib.sha1(key.encode()).hexdigest()[:16]
        cache = Path(cache_dir or tempfile.gettempdir()) / "kernelgen_standalone"
        cache.mkdir(parents=True, exist_ok=True)
        self.exe = cache / f"kgv_{target}_{digest}"
        if not self.exe.exists():
            cpp = cache / f"kgv_{target}_{digest}.cpp"
            cpp.write_text(source)
            subprocess.run(
                ["c++", *all_flags, "-o", str(self.exe), str(cpp)], check=True
            )
        self.traces, self.index = traces, {n: i for i, n in enumerate(names)}

    def call(self, fname, args, accumulate=None, vector=True):
        """Like Library.call; returns the outputs and the number of entries the
        vector function processed. Without vector, all go to the scalar one."""
        trace, _ = self.traces[fname]
        batch = max(len(args[n]) for n, t in trace.inputs if not t.single and n in args)
        extra = _extra_dims(trace, args)
        arrays = []
        for name, t in trace.inputs + trace.outputs:
            dtype = _np_dtype(t)
            if name in args:
                arr = np.asarray(args[name], dtype=dtype)
            elif accumulate is not None and name in accumulate:
                arr = np.asarray(accumulate[name], dtype=dtype)
            else:
                shape = concrete_shape(t.shape, sizes_of(trace, args))
                arr = np.zeros(
                    shape if t.single else (batch,) + extra + shape, dtype=dtype
                )
            arrays.append((arr, t))
        head = [self.index[fname], batch, len(arrays), int(vector)]
        blob = [np.array(head, dtype=np.uint64)]
        layouts = []
        for arr, t in arrays:
            n_extra = len(extra) if t.ellipsis and not t.single else 0
            if t.single:
                flat = np.ascontiguousarray(arr).ravel()
                strides = [s // arr.itemsize for s in np.ascontiguousarray(arr).strides]
                head = [0, 0]
            else:
                # batch-minor: batch stride 1, as madspace tensors
                moved = np.ascontiguousarray(np.moveaxis(arr, 0, -1))
                flat = moved.ravel()
                strides = [s // arr.itemsize for s in moved.strides[:-1]]
                head = [1, 1]
            estrides = (strides[:n_extra] + [0, 0, 0])[:3]
            extents = (list(extra[:n_extra]) + [0, 0, 0])[:3]
            strides = (strides[n_extra:] + [0, 0, 0])[:3]
            sizes = (list(arr.shape[arr.ndim - len(t.shape) :]) + [0, 0, 0])[:3]
            blob.append(
                np.array(
                    head + strides + estrides + extents + sizes + [flat.nbytes],
                    dtype=np.uint64,
                )
            )
            # padded to 8 bytes, as the buffers of the executable
            blob.append(flat.tobytes() + bytes(-flat.nbytes % 8))
            layouts.append((arr.shape, t.single, arr.dtype))
        data = b"".join(x if isinstance(x, bytes) else x.tobytes() for x in blob)
        out = subprocess.run(
            [str(self.exe)], input=data, capture_output=True, check=True, timeout=120
        )
        raw = out.stdout
        n_vector = int(np.frombuffer(raw[:8], dtype=np.uint64)[0])
        pos, results = 8, {}
        names = [n for n, _ in trace.inputs + trace.outputs]
        for name, (shape, single, dtype) in zip(names, layouts):
            size = int(np.prod(shape))
            chunk = np.frombuffer(raw, dtype=dtype, count=size, offset=pos)
            pos += -(-size * np.dtype(dtype).itemsize // 8) * 8
            if single:
                results[name] = chunk.reshape(shape)
            else:
                results[name] = np.moveaxis(
                    chunk.reshape(shape[1:] + (shape[0],)), -1, 0
                )
        return {n: results[n] for n, _ in trace.outputs}, n_vector

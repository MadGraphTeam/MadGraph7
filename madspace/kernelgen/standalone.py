"""Compile generated scalar kernels into a shared library and call them through
ctypes, without the madspace runtime. Used by the tests and benchmarks."""

import ctypes
import hashlib
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from . import backend_c

_PRELUDE = """
#include <cmath>
#include <cstddef>
#include <cstdint>
using me_int_t = std::int64_t;
struct KgArg {
    void* data;
    std::size_t bstride;
    std::size_t vstep;
    std::size_t stride[3];
};
inline double where(bool c, double a, double b) { return c ? a : b; }
inline double max(double a, double b) { return a > b ? a : b; }
inline double min(double a, double b) { return a < b ? a : b; }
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
    ]


class Library:
    """traces: {function name: (trace, accumulate)}."""

    def __init__(self, traces, flags=("-O3",), cache_dir=None):
        src = [_PRELUDE]
        for fname, (trace, accumulate) in traces.items():
            body = backend_c.emit_function(trace, backend_c.SCALAR, fname, accumulate)
            src.append('extern "C" ' + body.replace("[[maybe_unused]] static ", ""))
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
            fn = getattr(self.lib, fname)
            fn.restype = ctypes.c_size_t
            fn.argtypes = [ctypes.POINTER(KgArg), ctypes.c_size_t, ctypes.c_size_t]

    def call(self, fname, args, accumulate=None, prepared=None):
        """Run a function on numpy arrays (batch dimension first, singles without),
        returns the output arrays. With accumulate the outputs start from copies
        of those arrays."""
        trace, _ = self.traces[fname]
        kg_args, outs, batch, keep = prepared or self.prepare(fname, args, accumulate)
        getattr(self.lib, fname)(kg_args, 0, batch)
        return outs

    def prepare(self, fname, args, accumulate=None):
        trace, _ = self.traces[fname]
        types = dict(trace.inputs)
        batch = max(len(args[n]) for n, t in trace.inputs if not t.single and n in args)
        outs = {}
        for name, t in trace.outputs:
            if accumulate is not None and name in accumulate:
                outs[name] = np.array(accumulate[name], dtype=np.float64, copy=True)
            else:
                outs[name] = np.zeros(t.shape if t.single else (batch,) + t.shape)
        arrays = [
            np.ascontiguousarray(args[n], dtype=np.float64) if n in args else None
            for n, _ in trace.inputs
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
                inner = strides[1:]
            for k, s in enumerate(inner):
                kg.stride[k] = s
        return kg_args, outs, batch, arrays

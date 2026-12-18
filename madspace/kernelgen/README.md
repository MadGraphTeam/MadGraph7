# kernelgen

Kernels written in a subset of Python, compiled to C++ without templates.
Every per-event kernel is generated (167 of the 217 instructions), on the CPU
and on CUDA and HIP GPUs. The others are the runtime operations (custom ops:
BLAS matrix products, batch operations, matrix elements) and four hand-written
kernels that do not fit the tracing model (argsort, mlm_clustering and the two
merging scales: data-dependent loops and local arrays). These are per-event
functions in `src/kernels/` over `KgView` arguments, called through the same
`KgSpec` interface as the generated ones (`src/kernels/kg_view.hpp`, the specs
written by `generate_headers.py` into `handwritten_kernels.inc`).

Backward kernels are generated for all differentiable instructions. Those of
the instructions that are differentiable everywhere (`differentiable: true`)
are always built. The instructions that are only differentiable through
kernelgen (`differentiable: generated`) have a backward if the CMake option
`KERNELGEN_EXTRA_BACKWARD` builds it:

- **ON**, the default of CMake, the wheels and `install.py --system`: gradients
  flow through mappings that stopped them before, on the CPU and on GPUs
  (`madspace.kernelgen_extra_backward` is `True`).
- **OFF**, the default of `install.py` without `--system` (the installation
  MadGraph uses, which needs no gradients through these instructions; select
  with `--kernelgen-extra-backward` / `--no-kernelgen-extra-backward`): they stop
  the gradient. The build is smaller and faster.

## Writing a kernel

```python
from ..dsl import EPS, PI, Float, kernel, max, sqrt, where

@kernel
def two_body_decay_com(
    r_phi: Float, r_cos_theta: Float, m0: Float, m1: Float, m2: Float
) -> dict(p1=Float[4], p2=Float[4], det=Float):
    p1, det = two_body_decay_values(r_phi, r_cos_theta, m0, m1, m2)
    return p1, [max(m0 - p1[0], 0.0), -p1[1], -p1[2], -p1[3]], det
```

* The annotations give the signature: `Float` a float per event, `Float[4]` a
  four-vector per event, `SingleFloat` a single float (one value for the whole
  batch), `Int` and `SingleInt` integers, `Float32` single precision and
  `Size[k]` a count that sets the run-time dimension k of the outputs.
  It has to match the instruction in `instruction_set.yaml`.
* `Float[..., 4]` (`[float, ..., 4]` in the yaml) has extra dimensions between the
  batch and the event dimensions, the same for every batched argument. The body
  sees one entry; the generator writes a version for 0 to 3 extra dimensions
  with loops around the batch loop, and the runtime merges the leading
  dimensions that are contiguous in every argument into the batch first.
* The function is *traced*: it runs once on proxy values and records every
  operation. Plain Python is the metaprogramming layer: helper functions are
  inlined, loops over Python ints unrolled, four-vectors are lists.
* A per-event value can not steer Python control flow (`if x > 0:` raises);
  use `where(cond, a, b)` (or `when` for a condition that is the same for
  every event).
* `@kernel(batch_inner=True)` on a kernel that is one loop over independent
  entries (for an instruction with `dims: 2`, whose extra dimension is iterated
  like the batch, such as the VEGAS grids) puts the batch loop of
  the scalar code inside that loop: per entry, the same row of a single input
  for all events. `autovectorize=False` compiles the scalar code of a kernel
  without gcc's loop vectorization, which makes short loops such as the search
  over the bins of a VEGAS grid slower.
* `max`/`min` have the C++ semantics `a > b ? a : b`. `stop_gradient(x)` is the
  identity with a zero derivative.
* A port of a C++ kernel keeps the comments of the C++ code, at the same places.

## Pieces

| file | |
|---|---|
| `ir.py` | SSA graph, constant folding, exact identities, CSE |
| `dsl.py` | argument types, math functions, `@kernel`, tracing |
| `autodiff.py` | reverse mode: a backward `Trace` that recomputes the forward pass |
| `backend_numpy.py` | interpreter on numpy arrays, for debugging and tests |
| `backend_c.py` | C++ emitter: scalar, vector intrinsics (NEON, AVX2, AVX-512 on 256 and 512 bits; transcendental functions written per target and vector math policy by `vector_math_prelude`), CUDA |
| `standalone.py` | compile scalar kernels into a shared library, call through ctypes; vector kernels of any ISA in an executable fed through stdin (x86 under Rosetta on Macs) |
| `generate.py` | writes two C++ sources per CPU level that the build has (scalar, neon, avx2, avx512y, avx512), `kernelgen_<level>.cpp` with the forward and `kernelgen_<level>_backward.cpp` with the backward kernels, scalar and vector functions and their specs, declared in `cpu/kernelgen_kernels.hpp`; for GPU builds `kernelgen_gpu.cu` and `kernelgen_gpu_backward.cu` (`.hip` for HIP) with the kernels and their launch functions, declared in `gpu/kernelgen_kernels.hpp` (run by `generate_headers.py`, which rewrites a file only when its contents change, so editing a kernel recompiles only what depends on it) |
| `kernels/` | the ported kernels |

The runtime side is `src/cpu/kernelgen.hpp`: it turns tensors into `KgArg`s
(pointer, batch stride, vector step, inner strides, strides and sizes of the
extra dimensions) and runs the generated scalar or vector function over the
thread-pool jobs. On GPUs, `src/gpu/kernelgen.cuh` does the same with one
thread per batch entry and entry of the extra dimensions (the y index of the
grid); the backward kernels add to the gradients of single inputs and to
broadcast gradients (batch or extra stride 0) atomically. The CUDA code passes
a kernel only its own arguments, declares the inputs `const __restrict__` and
leaves out the stores of entries a kernel writes back unchanged; backward
kernels divide with `kg_div` (`src/gpu/kernelgen_types.cuh`), which avoids the
slow path of the division for zero numerators. The generated
GPU sources include only `src/gpu/kernelgen_types.cuh`.

Code generation fixes everything that differs between levels, without macros:
each CPU runtime library compiles the sources of its level, in translation
units of their own next to `runtime.cpp`, with `-ffp-contract=off` so that the
compiler fuses nothing beyond the FMAs the generator writes. FMA is used in the vector
levels and in the scalar level of platforms whose baseline has it (ARM64), in
the scalar and vector functions of a level alike. The vector math of
`KERNELGEN_VECTOR_MATH` (auto: Apple's on Apple ARM, libm on other ARM, sleef on
x86) is resolved by CMake.

## Tests and benchmarks

* `tests/test_kernelgen.py`: the generated kernels in the runtime vs the numpy
  ports, forward and backward, backward vs finite differences, standalone C++
  vs numpy, the vector intrinsics of each ISA vs numpy (AVX-512 is skipped
  where it cannot run).
* `tests/test_kernelgen_gpu.py`: the GPU kernels vs the CPU ones, and the GPU
  backward vs numpy.
* `tests/kernelgen_benchmark.py`, `tests/kernelgen_mapping_benchmark.py`:
  ns/event per SIMD mode, of kernels and whole mappings, in one installation or
  compared between installations.

The kernelgen package itself needs only the Python standard library; numpy is
needed for the numpy backend and the tests.

# p p > 5j on GPU: build study and kernel-split prototype (2026-12-14)

The study, the numbers and the recommendation are in the report doc
(https://claude.ai/artifact/2X6V56XueGLq5umvWm1yQp). In short: the
`g g > g g g g g` subprocess is one inlined `calculate_jamps` kernel of 7245
amplitudes. NVVM (cicc) does not finish compiling it in hours. Splitting it into
kernels of about 450 amplitudes, each in its own translation unit, builds it in
minutes and costs 3 to 18 % of throughput on the subprocesses that build today.

The generator now does the split itself (`--gpu_split`, `--gpu_split_size`:
`madmatrix/gpu_kernel_split.py` and `backend/gpu/SigmaKin.cc`). These files are
the prototype tools it came from, kept as they were used (main at `b83a7c3d19`):

- `split_kernels.py <output dir> <amplitudes per chunk>`: post-processes an mg7
  output written with `--jamp_optim=False`. It writes `EvaluateDiagrams_c<k>.inc`,
  `SigmaKinChunk_<k>.cc` and `ChunkLaunch.h` per P directory, and patches
  `backend/gpu/SigmaKin.cc` and `SubProcesses/madmatrix.mk` once. Copy outputs
  with `cp -RP`: a plain `cp -r` on macOS turns the `P*/makefile` symlinks into
  stale copies, and the patched `madmatrix.mk` is then ignored.
- `chunk_analysis.py`: how many wavefunction calls each chunk recomputes.
- `mecheck.cc`: loads a UMAMI library with `dlopen` and prints |M|^2 and ME/s on
  RAMBO points (CPU or CUDA). Build it with
  `nvcc -O2 -std=c++17 -I<output>/SubProcesses mecheck.cc -o mecheck -ldl`.
  `MECHECK_STACK=<bytes>` sets the CUDA stack limit.
- `nvcc_timed`, `build.sh`: an nvcc wrapper that records `nvcc --time`, ptxas
  `-v` and peak memory per translation unit, and the per-subprocess build driver
  used on manneback.

Bug found on the way: with `-Xcicc -O1`, `deref()` in `backend/gpu/SigmaKin.h`
returns a reference to the `__grid_constant__` kernel argument that is not
inlined. The kernel then reads the parameter-space offset (address `0xa0`) as a
pointer and fails with an illegal memory access. `-DMADMATRIX_PARAMS_IN_GLOBAL_MEMORY`
avoids it.

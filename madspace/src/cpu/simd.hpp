#pragma once

// Lane counts of the SIMD level of this CPU runtime library, which set the
// alignment of the jobs and the padding of literals (the generated vector
// kernels read them with vector loads).

#if defined(USE_SIMD_NEON)
constexpr int simd_vec_size = 2;
constexpr int simd_vec_size_f32 = 4;
#elif defined(USE_SIMD_AVX2) || defined(USE_SIMD_AVX512Y)
constexpr int simd_vec_size = 4;
constexpr int simd_vec_size_f32 = 8;
#elif defined(USE_SIMD_AVX512)
constexpr int simd_vec_size = 8;
constexpr int simd_vec_size_f32 = 16;
#else
constexpr int simd_vec_size = 1;
constexpr int simd_vec_size_f32 = 1;
#endif

// the largest lane count, used to align jobs and pad literals
constexpr int simd_vec_size_max = simd_vec_size_f32;

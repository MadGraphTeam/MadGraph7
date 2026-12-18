#pragma once

// GPU gzip compression library behind gzip.cu. CMake defines MADSPACE_GPUCOMP when
// the backend has one; without it the LHE output is gzipped on the CPU.

#if defined(__CUDACC__)

// nvCOMP is optional, so building without it is the normal setup.
#define GPUCOMP_FALLBACK_REASON "madspace built without nvCOMP"
#define GPUCOMP_FALLBACK_LEVEL Logger::level_info

#ifdef MADSPACE_GPUCOMP
#include <nvcomp/gzip.h>

#define gpucompStatus_t nvcompStatus_t
#define gpucompSuccess nvcompSuccess
#define gpucompAlignmentRequirements_t nvcompAlignmentRequirements_t
#define gpucompBatchedGzipCompressOpts_t nvcompBatchedGzipCompressOpts_t
#define gpucompBatchedGzipCompressDefaultOpts nvcompBatchedGzipCompressDefaultOpts
#define gpucompBatchedGzipCompressGetRequiredAlignments                                \
    nvcompBatchedGzipCompressGetRequiredAlignments
#define gpucompBatchedGzipCompressGetMaxOutputChunkSize                                \
    nvcompBatchedGzipCompressGetMaxOutputChunkSize
// nvCOMP 6 renamed the temp size query and added a stream argument.
#if NVCOMP_VER_MAJOR >= 6
#define gpucompBatchedGzipCompressGetTempSize nvcompBatchedGzipCompressGetTempSize
#else
#define gpucompBatchedGzipCompressGetTempSize(                                         \
    chunk_count, chunk_bytes, options, temp_bytes, total_bytes, stream                 \
)                                                                                      \
    nvcompBatchedGzipCompressGetTempSizeAsync(                                         \
        chunk_count, chunk_bytes, options, temp_bytes, total_bytes                     \
    )
#endif
#define gpucompBatchedGzipCompressAsync nvcompBatchedGzipCompressAsync
#endif

#elif defined(__HIPCC__)

// hipCOMP only decompresses gzip. Once it compresses, map its names here like nvCOMP
// and define MADSPACE_GPUCOMP for madspace_hip in CMakeLists.txt.
#define GPUCOMP_FALLBACK_REASON "hipCOMP gzip compression not supported"
#define GPUCOMP_FALLBACK_LEVEL Logger::level_warning

#endif

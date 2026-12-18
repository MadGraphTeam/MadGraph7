cmake_minimum_required (VERSION 3.15...3.27)
project (
    madspace
    VERSION 0.1
    LANGUAGES CXX
)

option(ENABLE_CUDA "Enable CUDA GPU backend" OFF)
option(ENABLE_HIP "Enable HIP/ROCm GPU backend" OFF)
option(ENABLE_SIMD "Enable SIMD CPU acceleration" ON)
# Extract API docstrings from the Doxygen comments (needs doxygen) and generate
# the .pyi type stubs. Off for internal MadGraph use; on for the wheels
# published to PyPI.
option(ENABLE_DOCS "Generate API docstrings and .pyi type stubs" OFF)
set(KERNELGEN_VECTOR_MATH "auto" CACHE STRING
    "Transcendental functions in the generated SIMD kernels: auto, libm (per lane), apple or sleef")
set_property(CACHE KERNELGEN_VECTOR_MATH PROPERTY STRINGS auto libm apple sleef)
# The generated backward kernels of the instructions marked
# `differentiable: generated` make them differentiable on the CPU. On for the
# wheels and for madspace used as a library; MadGraph does not need them and
# builds without (install.py without --system): those instructions then stop
# the gradient. The backward kernels of the instructions that are
# differentiable everywhere are always built.
option(KERNELGEN_EXTRA_BACKWARD
    "Build the backward kernels of the instructions only differentiable through kernelgen/" ON)
if(APPLE)
    option(ENABLE_OPENBLAS "Build OpenBLAS from source (default: OFF on Apple, ON elsewhere)" OFF)
else()
    option(ENABLE_OPENBLAS "Build OpenBLAS from source (default: OFF on Apple, ON elsewhere)" ON)
endif()

# The largest compile units, the CPU runtimes with their generated kernel
# sources, the runtimes of the GPU backends and the Python bindings
# (madspace.cpp), need up to 3 to 4 GB each with gcc -O3. Ninja compiles their targets in a pool of their
# own, with one job per 4.5 GB of memory by default, so that a machine like the
# macOS runners of GitHub (3 cores, 7 GB) does not run three of them at once
# and swap. Other generators ignore the pool.
cmake_host_system_information(RESULT MADSPACE_MEMORY_MB QUERY TOTAL_PHYSICAL_MEMORY)
math(EXPR MADSPACE_HEAVY_JOBS_DEFAULT "${MADSPACE_MEMORY_MB} / 4608")
if(MADSPACE_HEAVY_JOBS_DEFAULT LESS 1)
    set(MADSPACE_HEAVY_JOBS_DEFAULT 1)
endif()
set(
    MADSPACE_HEAVY_COMPILE_JOBS ${MADSPACE_HEAVY_JOBS_DEFAULT}
    CACHE STRING "Parallel compile jobs of the targets with the largest compile units"
)
set_property(
    GLOBAL APPEND PROPERTY JOB_POOLS madspace_heavy=${MADSPACE_HEAVY_COMPILE_JOBS}
)

if(ENABLE_CUDA)
    if (NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
        set(CMAKE_CUDA_ARCHITECTURES "75;80;86;87;89;90;100;120")
    endif()
    include(CheckLanguage)
    check_language(CUDA)
    if(CMAKE_CUDA_COMPILER)
        enable_language(CUDA)
        set(COMPILE_CUDA 1)
    else()
        message(FATAL_ERROR "ENABLE_CUDA is ON but no CUDA compiler was found")
    endif()
endif()

if(ENABLE_HIP)
    if (NOT DEFINED CMAKE_HIP_ARCHITECTURES)
        set(CMAKE_HIP_ARCHITECTURES "gfx900;gfx906;gfx908;gfx90a;gfx942;gfx1030;gfx1100;gfx1101;gfx1102;gfx1200;gfx1201;gfx1150;gfx1151")
    endif()
    include(CheckLanguage)
    check_language(HIP)
    if(CMAKE_HIP_COMPILER)
        enable_language(HIP)
        set(COMPILE_HIP 1)
    else()
        message(FATAL_ERROR "ENABLE_HIP is ON but no HIP compiler was found")
    endif()
endif()

set(CMAKE_POSITION_INDEPENDENT_CODE 1)

if (CMAKE_BUILD_TYPE STREQUAL "Release")
    include(CheckIPOSupported)
    check_ipo_supported(RESULT ipo_supported OUTPUT ipo_error)
    if(ipo_supported)
        set(CMAKE_INTERPROCEDURAL_OPTIMIZATION TRUE)
        message(STATUS "Enabling LTO")
    endif()
endif()

add_compile_options(-fno-omit-frame-pointer)

########################################################################################
# Load dependencies                                                                    #
########################################################################################

find_package(Python REQUIRED COMPONENTS Interpreter Development.Module)
include(FetchContent)
include(ExternalProject)

FetchContent_Declare(
    pybind11
    GIT_REPOSITORY https://github.com/pybind/pybind11
    GIT_TAG        v3.0.1
)
FetchContent_MakeAvailable(pybind11)

FetchContent_Declare(
    json
    URL https://github.com/nlohmann/json/releases/download/v3.11.3/json.tar.xz
)
FetchContent_MakeAvailable(json)

if(COMPILE_CUDA)
    find_package(CUDAToolkit REQUIRED)
endif()
if(COMPILE_HIP)
    find_package(rocblas REQUIRED)
    find_package(rocthrust REQUIRED)
    find_package(hipcub REQUIRED)
endif()

# SIMD builds (on by default) exist for ARM64 (NEON) and x86-64 (AVX2, AVX-512)
list(LENGTH CMAKE_OSX_ARCHITECTURES madspace_osx_arch_count)
if(ENABLE_SIMD AND madspace_osx_arch_count GREATER 1)
    message(STATUS "SIMD backend disabled: not supported in macOS universal builds")
    set(ENABLE_SIMD OFF)
elseif(ENABLE_SIMD AND NOT CMAKE_SYSTEM_PROCESSOR MATCHES
       "^(arm64|aarch64|ARM64|x86_64|AMD64|amd64)$")
    message(STATUS "SIMD backend disabled: no SIMD kernels for ${CMAKE_SYSTEM_PROCESSOR}")
    set(ENABLE_SIMD OFF)
endif()
# Vector math auto: Apple's simd/math.h on Apple ARM, libm on other ARM, sleef
# on x86
set(kernelgen_vector_math ${KERNELGEN_VECTOR_MATH})
if(kernelgen_vector_math STREQUAL "auto")
    if(NOT CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
        set(kernelgen_vector_math sleef)
    elseif(APPLE)
        set(kernelgen_vector_math apple)
    else()
        set(kernelgen_vector_math libm)
    endif()
endif()
# sleef: only the generated vector code calls it, with the sleef vector math
set(KERNELGEN_USE_SLEEF OFF)
if(ENABLE_SIMD AND kernelgen_vector_math STREQUAL "sleef")
    set(KERNELGEN_USE_SLEEF ON)
endif()
if(KERNELGEN_USE_SLEEF)
    set(
        sleef_libname
        ${CMAKE_STATIC_LIBRARY_PREFIX}sleef${CMAKE_STATIC_LIBRARY_SUFFIX}
    )
    ExternalProject_Add(libsleef
        GIT_REPOSITORY https://github.com/shibatch/sleef
        GIT_TAG 3.9.0
        UPDATE_DISCONNECTED true
        CMAKE_ARGS
            -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
            -DSLEEF_BUILD_TESTS=OFF
            -DCMAKE_POSITION_INDEPENDENT_CODE=1
            -DSLEEF_ENABLE_SSL=OFF
        INSTALL_BYPRODUCTS <INSTALL_DIR>/${CMAKE_INSTALL_LIBDIR}/${sleef_libname}
    )
    ExternalProject_Get_Property(libsleef install_dir)
    add_library(sleef::sleef INTERFACE IMPORTED GLOBAL)
    add_dependencies(sleef::sleef libsleef)
    file(MAKE_DIRECTORY ${install_dir}/include)
    target_include_directories(sleef::sleef INTERFACE ${install_dir}/include)
    target_link_libraries(
        sleef::sleef
        INTERFACE
        ${install_dir}/${CMAKE_INSTALL_LIBDIR}/${sleef_libname}
    )
    #find_package(sleef CONFIG REQUIRED)
endif()

if(ENABLE_OPENBLAS)
    set(
        openblas_libname
        ${CMAKE_STATIC_LIBRARY_PREFIX}openblas${CMAKE_STATIC_LIBRARY_SUFFIX}
    )
    ExternalProject_Add(libopenblas
        GIT_REPOSITORY https://github.com/OpenMathLib/OpenBLAS
        GIT_TAG v0.3.33
        UPDATE_DISCONNECTED true
        CMAKE_ARGS
            -DCMAKE_INSTALL_PREFIX=<INSTALL_DIR>
            -DCMAKE_INSTALL_LIBDIR=lib
            -DBUILD_SHARED_LIBS=OFF
            -DBUILD_WITHOUT_LAPACK=ON
            -DBUILD_SINGLE=ON
            -DBUILD_DOUBLE=ON
            -DBUILD_COMPLEX=OFF
            -DBUILD_COMPLEX16=OFF
            -DBUILD_TESTING=OFF
            -DBUILD_WITHOUT_CBLAS=ON
            -DUSE_THREAD=OFF
            -DUSE_LOCKING=ON
            -DDYNAMIC_ARCH=ON
            -DCMAKE_POSITION_INDEPENDENT_CODE=1
        INSTALL_BYPRODUCTS <INSTALL_DIR>/lib/${openblas_libname}
    )
    ExternalProject_Get_Property(libopenblas install_dir)
    add_library(madspace::blas INTERFACE IMPORTED GLOBAL)
    add_dependencies(madspace::blas libopenblas)
    file(MAKE_DIRECTORY ${install_dir}/include)
    target_include_directories(madspace::blas INTERFACE ${install_dir}/include)
    target_link_libraries(
        madspace::blas
        INTERFACE
        ${install_dir}/lib/${openblas_libname}
    )
else()
    set(BLA_STATIC ON)
    set(BLA_SIZEOF_INTEGER 4)
    find_package(BLAS REQUIRED)
    add_library(madspace::blas INTERFACE IMPORTED GLOBAL)
    target_link_libraries(madspace::blas INTERFACE BLAS::BLAS)
endif()

# CPU runtime targets: the baseline and the SIMD builds, with their compiler
# flags, defines and the level of the kernels generated by kernelgen/
if(NOT ENABLE_SIMD)
    set(CPU_TARGETS madspace_cpu)
    set(SIMD_FLAGS "")
    set(SIMD_DEFINES "")
    set(KERNELGEN_LEVELS scalar)
elseif(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$")
    set(CPU_TARGETS madspace_cpu madspace_cpu_simd_128)
    set(SIMD_FLAGS "" "")
    set(SIMD_DEFINES "" "USE_SIMD_NEON=1")
    set(KERNELGEN_LEVELS scalar neon)
else()
    set(
        CPU_TARGETS
        madspace_cpu madspace_cpu_simd_256 madspace_cpu_avx512y madspace_cpu_simd_512
    )
    set(
        SIMD_FLAGS
        ""
        "-mavx2 -mfma"
        "-mavx2 -mfma -mavx512f -mavx512vl -mavx512dq -mprefer-vector-width=256"
        "-mavx512f -mfma"
    )
    set(
        SIMD_DEFINES
        "" "USE_SIMD_AVX2=1" "USE_SIMD_AVX512Y=1" "USE_SIMD_AVX512=1"
    )
    set(KERNELGEN_LEVELS scalar avx2 avx512y avx512)
endif()

########################################################################################
# Code generation                                                                      #
########################################################################################

# Headers are generated into the build tree (not the source tree), each kind
# in its own subdirectory added to the relevant targets' include path below.
set(MADSPACE_GENERATED_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
set(
    MADSPACE_GENERATED_HEADERS
    ${MADSPACE_GENERATED_DIR}/compgraphs/function_builder_mixin.inc
    ${MADSPACE_GENERATED_DIR}/compgraphs/opcode_mixin.inc
    ${MADSPACE_GENERATED_DIR}/compgraphs/instruction_set_mixin.inc
    ${MADSPACE_GENERATED_DIR}/python/instruction_set.hpp
    ${MADSPACE_GENERATED_DIR}/cpu/runtime_mixin.inc
    ${MADSPACE_GENERATED_DIR}/cpu/runtime_backward_mixin.inc
    ${MADSPACE_GENERATED_DIR}/cpu/runtime_no_backward.inc
    ${MADSPACE_GENERATED_DIR}/cpu/handwritten_kernels.inc
    ${MADSPACE_GENERATED_DIR}/cpu/kernelgen_kernels.hpp
    ${MADSPACE_GENERATED_DIR}/gpu/runtime_mixin.inc
    ${MADSPACE_GENERATED_DIR}/gpu/runtime_backward_mixin.inc
    ${MADSPACE_GENERATED_DIR}/gpu/runtime_no_backward.inc
    ${MADSPACE_GENERATED_DIR}/gpu/handwritten_kernels.inc
)
# the kernels generated by kernelgen/: C++ sources per CPU level that is built,
# the forward and the backward kernels.
set(KERNELGEN_ARGS --kernelgen-cpu ${KERNELGEN_LEVELS}
    --kernelgen-vector-math ${kernelgen_vector_math})
# FMA is part of the ARM64 baseline: also in the scalar level there, unless a
# macOS universal build compiles the same code for x86_64 as well
set(kernelgen_targets_arm_only ON)
foreach(arch IN LISTS CMAKE_OSX_ARCHITECTURES)
    if(NOT arch MATCHES "^arm64")
        set(kernelgen_targets_arm_only OFF)
    endif()
endforeach()
if(CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$" AND kernelgen_targets_arm_only)
    list(APPEND KERNELGEN_ARGS --kernelgen-scalar-fma)
endif()
if(NOT KERNELGEN_EXTRA_BACKWARD)
    list(APPEND KERNELGEN_ARGS --kernelgen-no-extra-backward)
endif()
foreach(level IN LISTS KERNELGEN_LEVELS)
    set(KERNELGEN_SOURCES_${level}
        ${MADSPACE_GENERATED_DIR}/cpu/kernelgen_${level}.cpp
        ${MADSPACE_GENERATED_DIR}/cpu/kernelgen_${level}_backward.cpp)
    list(APPEND MADSPACE_GENERATED_HEADERS ${KERNELGEN_SOURCES_${level}})
    # the generator decides where products are fused into FMA: the compiler must
    # not contract the others (gcc does by default with -mfma), or the vector and
    # scalar functions of a level round differently
    if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
        set_source_files_properties(${KERNELGEN_SOURCES_${level}}
            PROPERTIES COMPILE_OPTIONS "-ffp-contract=off")
    endif()
endforeach()
# the GPU kernels, the same code as .cu sources for CUDA and .hip sources for HIP
set(kernelgen_gpu_exts)
if(COMPILE_CUDA)
    list(APPEND kernelgen_gpu_exts cu)
endif()
if(COMPILE_HIP)
    list(APPEND kernelgen_gpu_exts hip)
endif()
if(kernelgen_gpu_exts)
    list(APPEND KERNELGEN_ARGS --kernelgen-gpu ${kernelgen_gpu_exts})
    list(APPEND MADSPACE_GENERATED_HEADERS ${MADSPACE_GENERATED_DIR}/gpu/kernelgen_kernels.hpp)
endif()
foreach(ext IN LISTS kernelgen_gpu_exts)
    set(KERNELGEN_GPU_SOURCES_${ext}
        ${MADSPACE_GENERATED_DIR}/gpu/kernelgen_gpu.${ext}
        ${MADSPACE_GENERATED_DIR}/gpu/kernelgen_gpu_backward.${ext})
    list(APPEND MADSPACE_GENERATED_HEADERS ${KERNELGEN_GPU_SOURCES_${ext}})
endforeach()
file(GLOB KERNELGEN_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/kernelgen/*.py"
    "${CMAKE_CURRENT_SOURCE_DIR}/kernelgen/kernels/*.py"
)

# Every target below lists one of these files as a source, so CMake reruns
# this command (and thus regenerates all of them together) before building
# anything that needs them, but only when instruction_set.yaml, the
# generator itself or its options change.
# the generator options as a file that changes with them: Ninja reruns a command
# whose command line changes, Makefiles only for changed dependencies
set(kernelgen_options_file "${MADSPACE_GENERATED_DIR}/kernelgen_options.txt")
set(kernelgen_options_old "")
if(EXISTS "${kernelgen_options_file}")
    file(READ "${kernelgen_options_file}" kernelgen_options_old)
endif()
if(NOT kernelgen_options_old STREQUAL "${KERNELGEN_ARGS}")
    file(WRITE "${kernelgen_options_file}" "${KERNELGEN_ARGS}")
endif()
add_custom_command(
    OUTPUT ${MADSPACE_GENERATED_HEADERS}
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate_headers.py"
        --out-dir "${MADSPACE_GENERATED_DIR}" ${KERNELGEN_ARGS}
    DEPENDS
        "${CMAKE_CURRENT_SOURCE_DIR}/instruction_set.yaml"
        "${CMAKE_CURRENT_SOURCE_DIR}/generate_headers.py"
        ${KERNELGEN_SOURCES}
        "${kernelgen_options_file}"
    COMMENT "Generating madspace instruction-set headers from instruction_set.yaml"
    VERBATIM
)

########################################################################################
# Main madspace module                                                                 #
########################################################################################

add_library(
    madspace
    SHARED
    src/driver/adam_optimizer.cpp
    src/driver/format.cpp
    src/driver/tensor.cpp
    src/driver/context.cpp
    src/driver/event_generator.cpp
    src/driver/channel_generator.cpp
    src/driver/event_utils.cpp
    src/driver/event_stream.cpp
    src/driver/generator_data.cpp
    src/driver/status_file.cpp
    src/driver/thread_pool.cpp
    src/driver/io.cpp
    src/driver/tar.cpp
    src/driver/vegas_optimizer.cpp
    src/driver/discrete_optimizer.cpp
    src/driver/backend.cpp
    src/driver/lhe_output.cpp
    src/driver/systematics.cpp
    src/driver/event_histograms.cpp
    src/driver/madnis_training.cpp
    src/driver/random.cpp
    src/driver/weighting_pipeline.cpp
    src/compgraphs/type.cpp
    src/compgraphs/function.cpp
    src/compgraphs/instruction.cpp
    src/compgraphs/optimizer.cpp
    ${MADSPACE_GENERATED_DIR}/compgraphs/instruction_set_mixin.inc
    src/phasespace/base.cpp
    src/phasespace/batch_sampler.cpp
    src/phasespace/invariants.cpp
    src/phasespace/two_particle.cpp
    src/phasespace/three_particle.cpp
    src/phasespace/luminosity.cpp
    src/phasespace/beamstrahlung.cpp
    src/phasespace/topology.cpp
    src/phasespace/t_propagator_mapping.cpp
    src/phasespace/color_ordered_mapping.cpp
    src/phasespace/phasespace.cpp
    src/phasespace/multichannel.cpp
    src/phasespace/madnis.cpp
    src/phasespace/rambo.cpp
    src/phasespace/cuts.cpp
    src/phasespace/custom_function.cpp
    src/phasespace/observable.cpp
    src/phasespace/histograms.cpp
    src/phasespace/chili.cpp
    src/phasespace/integrand.cpp
    src/phasespace/unweighter.cpp
    src/phasespace/vegas.cpp
    src/phasespace/mlp.cpp
    src/phasespace/flow.cpp
    src/phasespace/discrete_flavor_levels.cpp
    src/phasespace/discrete_flow.cpp
    src/phasespace/discrete_sampler.cpp
    src/phasespace/channel_weights.cpp
    src/phasespace/channel_weight_network.cpp
    src/phasespace/pdf.cpp
    src/phasespace/matrix_element.cpp
    src/phasespace/mlm_clustering.cpp
    src/phasespace/merging_scale.cpp
    src/phasespace/cross_section.cpp
    src/phasespace/scale.cpp
    src/phasespace/weighting_step.cpp
    include/madspace/util.hpp
    include/madspace/driver.hpp
    include/madspace/driver/adam_optimizer.hpp
    include/madspace/driver/format.hpp
    include/madspace/driver/tensor.hpp
    include/madspace/driver/context.hpp
    include/madspace/driver/thread_pool.hpp
    include/madspace/driver/event_generator.hpp
    include/madspace/driver/channel_generator.hpp
    include/madspace/driver/generator_data.hpp
    include/madspace/driver/io.hpp
    include/madspace/driver/tar.hpp
    include/madspace/driver/vegas_optimizer.hpp
    include/madspace/driver/discrete_optimizer.hpp
    include/madspace/driver/backend.hpp
    include/madspace/driver/lhe_output.hpp
    include/madspace/driver/logger.hpp
    include/madspace/driver/madnis_training.hpp
    include/madspace/driver/random.hpp
    include/madspace/driver/weighting_pipeline.hpp
    include/madspace/compgraphs.hpp
    include/madspace/compgraphs/type.hpp
    include/madspace/compgraphs/function.hpp
    ${MADSPACE_GENERATED_DIR}/compgraphs/function_builder_mixin.inc
    ${MADSPACE_GENERATED_DIR}/compgraphs/opcode_mixin.inc
    include/madspace/compgraphs/instruction.hpp
    include/madspace/compgraphs/optimizer.hpp
    include/madspace/phasespace.hpp
    include/madspace/phasespace/base.hpp
    include/madspace/phasespace/batch_sampler.hpp
    include/madspace/phasespace/invariants.hpp
    include/madspace/phasespace/two_particle.hpp
    include/madspace/phasespace/three_particle.hpp
    include/madspace/phasespace/luminosity.hpp
    include/madspace/phasespace/topology.hpp
    include/madspace/phasespace/t_propagator_mapping.hpp
    include/madspace/phasespace/color_ordered_mapping.hpp
    include/madspace/phasespace/phasespace.hpp
    include/madspace/phasespace/multichannel.hpp
    include/madspace/phasespace/madnis.hpp
    include/madspace/phasespace/rambo.hpp
    include/madspace/phasespace/cuts.hpp
    include/madspace/phasespace/observable.hpp
    include/madspace/phasespace/histograms.hpp
    include/madspace/phasespace/chili.hpp
    include/madspace/phasespace/integrand.hpp
    include/madspace/phasespace/unweighter.hpp
    include/madspace/phasespace/vegas.hpp
    include/madspace/phasespace/mlp.hpp
    include/madspace/phasespace/flow.hpp
    include/madspace/phasespace/discrete_flavor_levels.hpp
    include/madspace/phasespace/discrete_flow.hpp
    include/madspace/phasespace/discrete_sampler.hpp
    include/madspace/phasespace/channel_weights.hpp
    include/madspace/phasespace/channel_weight_network.hpp
    include/madspace/phasespace/pdf.hpp
    include/madspace/phasespace/matrix_element.hpp
    include/madspace/phasespace/mlm_clustering.hpp
    include/madspace/phasespace/merging_scale.hpp
    include/madspace/phasespace/cross_section.hpp
    include/madspace/phasespace/scale.hpp
    include/madspace/phasespace/weighting_step.hpp
    include/madspace/mixmax/mixmax.hpp
    include/madspace/mixmax/mixmax_skip_N17.c
)

#target_compile_options(madspace PRIVATE -Wall -Wextra -Wpedantic -Werror)
target_include_directories(madspace PUBLIC include)
# PUBLIC: function.hpp/instruction.hpp #include these by quoted name, and
# that lookup also has to succeed for anything linking against madspace.
target_include_directories(madspace PUBLIC ${MADSPACE_GENERATED_DIR}/compgraphs)
target_compile_features(madspace PUBLIC cxx_std_20)
target_link_libraries(madspace PUBLIC nlohmann_json::nlohmann_json)
if (ENABLE_SIMD)
    target_compile_definitions(madspace PRIVATE SIMD_AVAILABLE=1)
endif()

install(TARGETS madspace DESTINATION madspace/lib)
install(
    DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/include/"
    DESTINATION "madspace/include"
    # *.h (not just *.hpp*) so umami.h -- the public UMAMI ABI header needed by
    # anyone implementing or consuming a MatrixElementApi-compatible shared
    # library -- is installed too, and *.c for mixmax/mixmax_skip_N17.c, which
    # mixmax.hpp #includes.
    FILES_MATCHING PATTERN "*.hpp*" PATTERN "*.h" PATTERN "*.c"
)
# Generated public headers: installed alongside function.hpp/instruction.hpp
# so a downstream #include "function_builder_mixin.inc" resolves the same
# way it does in this build (see MADSPACE_GENERATED_DIR above).
install(
    FILES
        ${MADSPACE_GENERATED_DIR}/compgraphs/function_builder_mixin.inc
        ${MADSPACE_GENERATED_DIR}/compgraphs/opcode_mixin.inc
    DESTINATION "madspace/include/madspace/compgraphs"
)


########################################################################################
# Compute kernel source files                                                          #
########################################################################################

set(
    KERNEL_SRC
    src/kernels/definitions.hpp
    src/kernels/elementwise.hpp
    src/kernels/kernels.hpp
    src/kernels/kg_view.hpp
    src/kernels/kinematics.hpp
    src/kernels/merging.hpp
    src/kernels/mlm.hpp
    src/kernels/nn.hpp
    src/kernels/operations.hpp
    src/kernels/util.hpp
)


########################################################################################
# GPU backends                                                                         #
########################################################################################

if(COMPILE_CUDA)
    add_library(
        madspace_cuda
        SHARED
        src/gpu/runtime.cu
        src/gpu/device.cu
        src/gpu/gzip.cu
        src/gpu/kernel_definitions.cuh
        src/gpu/runtime.hpp
        src/gpu/tensor.cuh
        src/gpu/device.hpp
        src/gpu/gpu_abstraction.cuh
        src/gpu/random.cuh
        ${MADSPACE_GENERATED_DIR}/gpu/runtime_mixin.inc
        ${MADSPACE_GENERATED_DIR}/gpu/runtime_backward_mixin.inc
        ${MADSPACE_GENERATED_DIR}/gpu/runtime_no_backward.inc
        ${MADSPACE_GENERATED_DIR}/gpu/handwritten_kernels.inc
        ${MADSPACE_GENERATED_DIR}/gpu/kernelgen_kernels.hpp
        ${KERNELGEN_GPU_SOURCES_cu}
        src/gpu/kernelgen.cuh
        src/gpu/kernelgen_handwritten.cuh
        src/gpu/elementwise.cuh
        src/gpu/kernelgen_types.cuh
        ${KERNEL_SRC}
    )
    target_include_directories(madspace_cuda PUBLIC include)
    # the generated kernel sources include kernelgen_types.cuh
    target_include_directories(madspace_cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/gpu)
    set_property(TARGET madspace_cuda PROPERTY JOB_POOL_COMPILE madspace_heavy)
    target_include_directories(madspace_cuda PRIVATE ${MADSPACE_GENERATED_DIR}/gpu)
    set_property(TARGET madspace_cuda PROPERTY CUDA_STANDARD 20)
    target_link_libraries(madspace_cuda PRIVATE madspace)
    target_link_libraries(madspace_cuda PRIVATE CUDA::cublas)
    # Optional GPU gzip of the LHE output (src/gpu/gpucomp.cuh), nvCOMP 5 or 6 found via
    # nvcomp_ROOT. One call per major: nvCOMP's SameMajorVersion check rejects a range.
    # Its config caches these dirs, stale once nvcomp_ROOT points at another install.
    unset(nvcomp_INCLUDE_DIR CACHE)
    unset(nvcomp_LIBRARY_DIR CACHE)
    unset(nvcomp_BINARY_DIR CACHE)
    foreach(nvcomp_major 6 5)
        find_package(nvcomp ${nvcomp_major} CONFIG QUIET)
        if(nvcomp_FOUND)
            break()
        endif()
    endforeach()
    if(nvcomp_FOUND)
        message(STATUS "nvCOMP ${nvcomp_VERSION} found: GPU gzip of LHE output enabled")
        target_compile_definitions(madspace_cuda PRIVATE MADSPACE_GPUCOMP)
        target_link_libraries(madspace_cuda PRIVATE nvcomp::nvcomp)
        set_property(TARGET madspace_cuda PROPERTY INSTALL_RPATH_USE_LINK_PATH TRUE)
        # USE_LINK_PATH skips dirs inside the project, like madspace/install of --nvcomp.
        set_property(TARGET madspace_cuda APPEND PROPERTY INSTALL_RPATH "${nvcomp_LIBRARY_DIR}")
    endif()
    install(TARGETS madspace_cuda DESTINATION madspace/lib)
endif()

if(COMPILE_HIP)
    add_library(
        madspace_hip
        SHARED
        src/gpu/runtime.hip
        src/gpu/device.hip
        src/gpu/gzip.hip
        src/gpu/kernel_definitions.cuh
        src/gpu/runtime.hpp
        src/gpu/tensor.cuh
        src/gpu/device.hpp
        src/gpu/gpu_abstraction.cuh
        src/gpu/random.cuh
        ${MADSPACE_GENERATED_DIR}/gpu/runtime_mixin.inc
        ${MADSPACE_GENERATED_DIR}/gpu/runtime_backward_mixin.inc
        ${MADSPACE_GENERATED_DIR}/gpu/runtime_no_backward.inc
        ${MADSPACE_GENERATED_DIR}/gpu/handwritten_kernels.inc
        ${MADSPACE_GENERATED_DIR}/gpu/kernelgen_kernels.hpp
        ${KERNELGEN_GPU_SOURCES_hip}
        src/gpu/kernelgen.cuh
        src/gpu/kernelgen_handwritten.cuh
        src/gpu/elementwise.cuh
        src/gpu/kernelgen_types.cuh
        ${KERNEL_SRC}
    )
    target_include_directories(madspace_hip PUBLIC include)
    # the generated kernel sources include kernelgen_types.cuh
    target_include_directories(madspace_hip PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/gpu)
    set_property(TARGET madspace_hip PROPERTY JOB_POOL_COMPILE madspace_heavy)
    target_include_directories(madspace_hip PRIVATE ${MADSPACE_GENERATED_DIR}/gpu)
    set_property(TARGET madspace_hip PROPERTY HIP_STANDARD 20)
    set_property(TARGET madspace_hip PROPERTY HIP_EXTENSIONS OFF)
    target_link_libraries(madspace_hip PRIVATE madspace)
    target_link_libraries(madspace_hip PRIVATE hip::device)
    target_link_libraries(madspace_hip PRIVATE roc::rocblas)
    target_link_libraries(madspace_hip PRIVATE roc::rocthrust)
    target_link_libraries(madspace_hip PRIVATE hip::hipcub)
    # No MADSPACE_GPUCOMP: hipCOMP only decompresses gzip, so LHE output is gzipped on
    # the CPU. Once it compresses, map it in src/gpu/gpucomp.cuh and enable it like CUDA.
    install(TARGETS madspace_hip DESTINATION madspace/lib)
endif()


########################################################################################
# CPU backend                                                                          #
########################################################################################


foreach(
    cpu_target simd_flag simd_define kernelgen_level
    IN ZIP_LISTS CPU_TARGETS SIMD_FLAGS SIMD_DEFINES KERNELGEN_LEVELS
)
    add_library(
        ${cpu_target}
        SHARED
        src/cpu/runtime.hpp
        src/cpu/device.hpp
        src/cpu/runtime.cpp
        src/cpu/device.cpp
        src/cpu/kernel_definitions.hpp
        ${MADSPACE_GENERATED_DIR}/cpu/runtime_mixin.inc
        ${MADSPACE_GENERATED_DIR}/cpu/runtime_backward_mixin.inc
        ${MADSPACE_GENERATED_DIR}/cpu/runtime_no_backward.inc
        ${MADSPACE_GENERATED_DIR}/cpu/handwritten_kernels.inc
        ${MADSPACE_GENERATED_DIR}/cpu/kernelgen_kernels.hpp
        ${KERNELGEN_SOURCES_${kernelgen_level}}
        src/cpu/kernelgen.hpp
        src/cpu/kernelgen_handwritten.hpp
        src/cpu/elementwise.hpp
        src/cpu/tensor.hpp
        src/cpu/simd.hpp
        ${KERNEL_SRC}
    )
    target_include_directories(${cpu_target} PUBLIC include)
    set_property(TARGET ${cpu_target} PROPERTY JOB_POOL_COMPILE madspace_heavy)
    target_include_directories(${cpu_target} PRIVATE ${MADSPACE_GENERATED_DIR}/cpu)
    # the generated kernel sources include kernelgen.hpp and ../kernels/
    target_include_directories(${cpu_target} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src/cpu)
    target_compile_features(${cpu_target} PUBLIC cxx_std_20)
    target_link_libraries(${cpu_target} PRIVATE madspace::blas)
    target_link_libraries(${cpu_target} PRIVATE madspace)
    if(NOT cpu_target STREQUAL "madspace_cpu")
        if(KERNELGEN_USE_SLEEF)
            target_link_libraries(${cpu_target} PRIVATE sleef::sleef)
        endif()
        target_compile_definitions(${cpu_target} PRIVATE ${simd_define})
        separate_arguments(simd_flag UNIX_COMMAND ${simd_flag})
        target_compile_options(${cpu_target} PRIVATE ${simd_flag})
    endif()
    install(TARGETS ${cpu_target} DESTINATION madspace/lib)
endforeach()


########################################################################################
# Python bindings                                                                      #
########################################################################################

# docstrings.hpp gives madspace.cpp the pydoc::doc() lookup. With ENABLE_DOCS
# it is filled from the Doxygen comments in the public headers (needs doxygen);
# otherwise a stub is written whose doc() returns "" and no doxygen is needed.
if(ENABLE_DOCS)
    file(GLOB_RECURSE MADSPACE_PUBLIC_HEADERS
        "${CMAKE_CURRENT_SOURCE_DIR}/include/madspace/*.hpp"
    )
    set(MADSPACE_DOCSTRINGS_ARGS
        --include-dir "${CMAKE_CURRENT_SOURCE_DIR}/include/madspace"
        --out "${MADSPACE_GENERATED_DIR}/python/docstrings.hpp"
        --require-doxygen
    )
    set(MADSPACE_DOCSTRINGS_DEPS
        "${CMAKE_CURRENT_SOURCE_DIR}/generate_docstrings.py"
        ${MADSPACE_PUBLIC_HEADERS}
    )
    set(MADSPACE_DOCSTRINGS_COMMENT
        "Generating madspace binding docstrings from Doxygen comments"
    )
else()
    set(MADSPACE_DOCSTRINGS_ARGS
        --stub --out "${MADSPACE_GENERATED_DIR}/python/docstrings.hpp"
    )
    set(MADSPACE_DOCSTRINGS_DEPS
        "${CMAKE_CURRENT_SOURCE_DIR}/generate_docstrings.py"
    )
    set(MADSPACE_DOCSTRINGS_COMMENT
        "Writing stub madspace binding docstrings (ENABLE_DOCS=OFF)"
    )
endif()
add_custom_command(
    OUTPUT ${MADSPACE_GENERATED_DIR}/python/docstrings.hpp
    COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate_docstrings.py"
        ${MADSPACE_DOCSTRINGS_ARGS}
    DEPENDS ${MADSPACE_DOCSTRINGS_DEPS}
    COMMENT "${MADSPACE_DOCSTRINGS_COMMENT}"
    VERBATIM
)

python_add_library(
    _madspace_py
    MODULE
    src/python/madspace.cpp
    ${MADSPACE_GENERATED_DIR}/python/instruction_set.hpp
    ${MADSPACE_GENERATED_DIR}/python/docstrings.hpp
    src/python/function_runtime.cpp
    src/python/function_runtime.hpp
    src/python/python_function.cpp
    src/python/python_function.hpp
    WITH_SOABI
)
target_include_directories(_madspace_py PRIVATE ${MADSPACE_GENERATED_DIR}/python)
if(KERNELGEN_EXTRA_BACKWARD)
    target_compile_definitions(_madspace_py PRIVATE MADSPACE_KERNELGEN_EXTRA_BACKWARD=1)
endif()
set_property(TARGET _madspace_py PROPERTY JOB_POOL_COMPILE madspace_heavy)
target_link_libraries(_madspace_py PRIVATE pybind11::headers)
target_link_libraries(_madspace_py PUBLIC madspace)
install(TARGETS _madspace_py DESTINATION madspace)

########################################################################################
# Python type stubs                                                                    #
########################################################################################

# Only built (and installed) with ENABLE_DOCS: pybind11-stubgen has to import
# the freshly built extension, and the stubs carry the docstrings extracted
# above, so they are only meaningful in a documentation build.
if(ENABLE_DOCS)
    set(MADSPACE_PYI_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated_pyi)

    # Runs whenever _madspace_py is relinked, e.g. when a binding source, the
    # generated instruction_set.hpp or docstrings.hpp change. Imports
    # the freshly built extension from an isolated staging copy of the madspace
    # package (see generate_pyi.py) so pybind11-stubgen can introspect it.
    add_custom_command(
        TARGET _madspace_py POST_BUILD
        COMMAND "${Python_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/generate_pyi.py"
            --package-dir "${CMAKE_CURRENT_SOURCE_DIR}/madspace"
            --module "$<TARGET_FILE:_madspace_py>"
            --lib "$<TARGET_FILE:madspace>"
            --stage-dir "${CMAKE_CURRENT_BINARY_DIR}/pyi_stage"
            --output-dir "${MADSPACE_PYI_DIR}"
        COMMENT "Generating madspace/_madspace_py.pyi"
        VERBATIM
    )
    install(FILES "${MADSPACE_PYI_DIR}/madspace/_madspace_py.pyi" DESTINATION madspace)
endif()

########################################################################################
# Source hash                                                                          #
########################################################################################

# Runs at install time (after everything has been compiled), so the embedded
# hash always reflects exactly what was just built rather than what was on
# disk when CMake was configured.
install(CODE "
    execute_process(
        COMMAND \"${Python_EXECUTABLE}\" \"${CMAKE_CURRENT_SOURCE_DIR}/source_hash.py\"
        OUTPUT_VARIABLE MADSPACE_SOURCE_HASH
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE MADSPACE_SOURCE_HASH_RESULT
    )
    if(NOT \${MADSPACE_SOURCE_HASH_RESULT} EQUAL 0)
        message(FATAL_ERROR \"Failed to compute madspace source hash\")
    endif()
    file(WRITE \"\${CMAKE_INSTALL_PREFIX}/madspace/_source_hash.py\"
        \"SOURCE_HASH = \\\"\${MADSPACE_SOURCE_HASH}\\\"\\n\"
    )
")

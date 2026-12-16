# CySkalyr - KernelFlags.cmake
# The batch kernels: one translation unit per instruction-set tier, each with its own compiler
# flags (never -march=native, never a global /arch). The rest of the library is built for the
# baseline of the architecture, and cysokl::activeCpuBackend() decides at run time which tier runs.
#
#   cyskalyr_add_kernels(<target>)
#     adds src/kernels/Kernels*.cpp for the target architecture to <target>, sets the per-file
#     flags and defines CYSKALYR_KERNELS_X64 / CYSKALYR_KERNELS_NEON for src/batch/Dispatch.cpp.
#     Sets CYSKALYR_KERNEL_TIERS in the caller's scope (for the configuration summary).
#
# Tier flags (the table of CySokl's ConsumerHandoff.md, minus FMA):
#   Sse42   GCC / Clang: -msse4.2 -mpopcnt             MSVC: baseline (no switch exists)
#   Avx2    GCC / Clang: -mavx2 -mf16c -mbmi -mbmi2 -mlzcnt      MSVC, clang-cl: /arch:AVX2
#   Avx512  GCC / Clang: Avx2 flags + -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl
#                                                       MSVC, clang-cl: /arch:AVX512
# FMA belongs to the Avx2 tier but is deliberately not enabled in those units: their kernels never
# use it (results are bit-identical on every tier) and without the flag no compiler can introduce
# one.
#
# Fused units (KernelArithmetic::Fused, see batch/Kernels.h): KernelsAvx2Fma.cpp, KernelsAvx512Fma.cpp
# and KernelsNeonFma.cpp are the same kernels with hand-written fused multiply-adds. They get the
# flags of their tier plus -mfma (GCC / Clang, clang-cl); MSVC needs nothing more than /arch.
# Contraction stays off there too: only the intrinsics fuse.
#
# Copyright (c) 2026 MrMybal CyberAlien - MIT License
include_guard(GLOBAL)
include(CheckCXXSourceCompiles)

function(cyskalyr_add_kernels target)
    set(_dir "${PROJECT_SOURCE_DIR}/src/kernels")

    # The architecture is asked to the compiler itself: it is right for cross-compilation and for
    # every generator. (A macOS universal build fails both checks and gets the scalar kernels.)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    check_cxx_source_compiles("
        #if !(defined(__x86_64__) || defined(_M_X64)) || defined(_M_ARM64EC)
        #error not x86-64
        #endif
        int cyskalyrArchitectureProbe() { return 0; }" CYSKALYR_TARGET_IS_X64)
    check_cxx_source_compiles("
        #if !(defined(__aarch64__) || defined(_M_ARM64) || defined(_M_ARM64EC))
        #error not ARM64
        #endif
        int cyskalyrArchitectureProbe() { return 0; }" CYSKALYR_TARGET_IS_ARM64)

    set(_sources "${_dir}/KernelsScalar.cpp")
    set(_tiers "scalar")

    if(CYSKALYR_TARGET_IS_X64)
        list(APPEND _sources "${_dir}/KernelsSse2.cpp" "${_dir}/KernelsSse42.cpp"
                             "${_dir}/KernelsAvx2.cpp" "${_dir}/KernelsAvx512.cpp"
                             "${_dir}/KernelsAvx2Fma.cpp" "${_dir}/KernelsAvx512Fma.cpp")
        list(APPEND _tiers sse2 sse42 avx2 avx512 avx2+fma avx512+fma)
        if(MSVC)
            set(_avx2 /arch:AVX2)
            set(_avx512 /arch:AVX512)
            if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
                set(_sse42 -msse4.2 -mpopcnt)
                set(_fma -mfma)
            else()
                set(_sse42)
                set(_fma)
            endif()
        else()
            set(_sse42 -msse4.2 -mpopcnt)
            set(_avx2 -mavx2 -mf16c -mbmi -mbmi2 -mlzcnt)
            set(_avx512 ${_avx2} -mavx512f -mavx512cd -mavx512bw -mavx512dq -mavx512vl)
            set(_fma -mfma)
        endif()
        if(_sse42)
            set_source_files_properties("${_dir}/KernelsSse42.cpp" PROPERTIES COMPILE_OPTIONS "${_sse42}")
        endif()
        set_source_files_properties("${_dir}/KernelsAvx2.cpp" PROPERTIES COMPILE_OPTIONS "${_avx2}")
        set_source_files_properties("${_dir}/KernelsAvx512.cpp" PROPERTIES COMPILE_OPTIONS "${_avx512}")
        set_source_files_properties("${_dir}/KernelsAvx2Fma.cpp" PROPERTIES COMPILE_OPTIONS "${_avx2};${_fma}")
        set_source_files_properties("${_dir}/KernelsAvx512Fma.cpp" PROPERTIES COMPILE_OPTIONS "${_avx512};${_fma}")
        target_compile_definitions(${target} PRIVATE CYSKALYR_KERNELS_X64=1)
    elseif(CYSKALYR_TARGET_IS_ARM64)
        list(APPEND _sources "${_dir}/KernelsNeon.cpp" "${_dir}/KernelsNeonFma.cpp")
        list(APPEND _tiers neon neon+fma)
        target_compile_definitions(${target} PRIVATE CYSKALYR_KERNELS_NEON=1)
    endif()

    # A unity build would merge files that must keep different flags.
    set_source_files_properties(${_sources} PROPERTIES SKIP_UNITY_BUILD_INCLUSION ON)
    target_sources(${target} PRIVATE ${_sources})
    string(REPLACE ";" ", " _tiers "${_tiers}")
    set(CYSKALYR_KERNEL_TIERS "${_tiers}" PARENT_SCOPE)
endfunction()

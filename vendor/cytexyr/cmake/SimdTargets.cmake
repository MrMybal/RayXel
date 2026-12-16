# CyTexyr SIMD per-source-file configuration (no global -march=native)

function(cytexyr_configure_simd target_name)
    if(MSVC AND CMAKE_CXX_COMPILER_ARCHITECTURE_ID)
        string(TOLOWER "${CMAKE_CXX_COMPILER_ARCHITECTURE_ID}" cytexyr_processor)
    else()
        string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" cytexyr_processor)
    endif()

    set(cytexyr_sse2 0)
    set(cytexyr_avx2 0)
    set(cytexyr_avx512 0)
    set(cytexyr_neon 0)
    set(cytexyr_sve 0)

    target_sources(${target_name} PRIVATE
        src/simd/Scalar.cpp
        src/simd/SimdDispatch.cpp
    )

    if(CYTEXYR_ENABLE_SIMD)
        if(cytexyr_processor MATCHES "^(amd64|x86_64|x64|x86|i[3-6]86)$")
            set(cytexyr_sse2 1)
            set(cytexyr_avx2 1)
            target_sources(${target_name} PRIVATE
                src/simd/Sse2.cpp
                src/simd/Avx2.cpp
            )
            if(CYTEXYR_ENABLE_AVX512 AND CMAKE_SIZEOF_VOID_P EQUAL 8)
                set(cytexyr_avx512 1)
                target_sources(${target_name} PRIVATE src/simd/Avx512.cpp)
                if(MSVC)
                    set_source_files_properties(src/simd/Avx512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
                else()
                    set_source_files_properties(src/simd/Avx512.cpp PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512dq;-mavx512cd;-mavx512bw;-mavx512vl")
                endif()
            endif()
            if(MSVC)
                set_source_files_properties(src/simd/Avx2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
                if(CMAKE_SIZEOF_VOID_P EQUAL 4)
                    set_source_files_properties(src/simd/Sse2.cpp PROPERTIES COMPILE_OPTIONS "/arch:SSE2")
                endif()
            else()
                set_source_files_properties(src/simd/Sse2.cpp PROPERTIES COMPILE_OPTIONS "-msse2")
                set_source_files_properties(src/simd/Avx2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mno-fma")
            endif()
        elseif(cytexyr_processor MATCHES "^(arm64|aarch64)$")
            # NEON kernels rely on AArch64-only instructions (vdivq_f32); 32-bit ARM uses scalar.
            set(cytexyr_neon 1)
            target_sources(${target_name} PRIVATE src/simd/Neon.cpp)
            if(CYTEXYR_ENABLE_SVE AND NOT MSVC AND CMAKE_SYSTEM_NAME MATCHES "^(Linux|Android)$")
                set(cytexyr_sve 1)
                target_sources(${target_name} PRIVATE src/simd/Sve.cpp)
                set_source_files_properties(src/simd/Sve.cpp PROPERTIES COMPILE_OPTIONS "-march=armv8-a+sve;-msve-vector-bits=scalable")
            endif()
        endif()
    endif()

    target_compile_definitions(${target_name} PRIVATE
        CYTEXYR_HAS_SSE2=${cytexyr_sse2}
        CYTEXYR_HAS_AVX2=${cytexyr_avx2}
        CYTEXYR_HAS_AVX512=${cytexyr_avx512}
        CYTEXYR_HAS_NEON=${cytexyr_neon}
        CYTEXYR_HAS_SVE=${cytexyr_sve}
    )

    set(CYTEXYR_COMPILED_SSE2 ${cytexyr_sse2} PARENT_SCOPE)
    set(CYTEXYR_COMPILED_AVX2 ${cytexyr_avx2} PARENT_SCOPE)
    set(CYTEXYR_COMPILED_AVX512 ${cytexyr_avx512} PARENT_SCOPE)
    set(CYTEXYR_COMPILED_NEON ${cytexyr_neon} PARENT_SCOPE)
    set(CYTEXYR_COMPILED_SVE ${cytexyr_sve} PARENT_SCOPE)
endfunction()

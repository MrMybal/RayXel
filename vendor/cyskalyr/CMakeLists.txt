cmake_minimum_required(VERSION 3.24)

# Single source of truth for the version: include/cyskalyr/core/Version.h
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/include/cyskalyr/core/Version.h" _cyskalyr_version_lines
     REGEX "^#define CYSKALYR_VERSION_(MAJOR|MINOR|PATCH) [0-9]+$")
foreach(_line IN LISTS _cyskalyr_version_lines)
    if(_line MATCHES "^#define CYSKALYR_VERSION_(MAJOR|MINOR|PATCH) ([0-9]+)$")
        set(_cyskalyr_version_${CMAKE_MATCH_1} ${CMAKE_MATCH_2})
    endif()
endforeach()

project(CySkalyr
    VERSION ${_cyskalyr_version_MAJOR}.${_cyskalyr_version_MINOR}.${_cyskalyr_version_PATCH}
    DESCRIPTION "SIMD 3D/4D maths library of the Cyngine ecosystem (left-handed Z-up, 1 unit = 1 cm, large world coordinates), built on CySokl"
    HOMEPAGE_URL "https://github.com/MrMybal/CySkalyr"
    LANGUAGES CXX
)

include(cmake/MsvcNinja.cmake)
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

# Accept the previous experiment's switch when the canonical option is not set.
if(DEFINED CYSKALYR_INSIGHT AND NOT DEFINED CYSKALYR_TRACE)
    set(CYSKALYR_TRACE "${CYSKALYR_INSIGHT}" CACHE BOOL "Enable CyInsightLib instrumentation")
    message(DEPRECATION "Use CYSKALYR_TRACE instead of the experimental CYSKALYR_INSIGHT switch")
endif()
option(CYSKALYR_TRACE "Instrument compiled batch operations with the application's shared CyInsightLib runtime" OFF)
option(CYSKALYR_TRACE_FETCH "Fetch pinned CyInsightLib when tracing needs it and no target/package is available" ON)

option(CYSKALYR_BUILD_TESTS "Build CySkalyr contract and regression tests" OFF)
option(CYSKALYR_BUILD_MEASUREMENTS "Build the CySkalyr performance measurement program" OFF)
option(CYSKALYR_BUILD_EXAMPLES "Build the CySkalyr example programs" OFF)
option(CYSKALYR_SANITIZE_ADDRESS "Build with AddressSanitizer (+ UndefinedBehaviorSanitizer where supported)" OFF)
option(CYSKALYR_SANITIZE_THREAD "Build with ThreadSanitizer (GCC/Clang, not Windows)" OFF)
option(CYSKALYR_WARNINGS_AS_ERRORS "Treat compiler warnings as errors for CySkalyr targets" OFF)
option(CYSKALYR_INSTALL "Generate the install / package export rules" ${PROJECT_IS_TOP_LEVEL})
option(CYSKALYR_BUILD_SHARED "Build CySkalyr as a shared library (requires a shared CySokl)" OFF)
option(CYSKALYR_SIMD_FORCE_SCALAR "Use the scalar fallback of the inline SIMD layer even where SSE2 / NEON exist (testing)" OFF)
option(CYSKALYR_PROPAGATE_FP_CONTRACT "Propagate -ffp-contract=off to GCC / Clang consumers (needed for bit-exact results)" ON)

if(CYSKALYR_SANITIZE_ADDRESS AND CYSKALYR_SANITIZE_THREAD)
    message(FATAL_ERROR "CYSKALYR_SANITIZE_ADDRESS and CYSKALYR_SANITIZE_THREAD are mutually exclusive")
endif()

# Cyngine build conditions (docs/BuildManifest.md). The engine compiles CySkalyr's sources itself;
# these options reproduce its compiler options and its four build tiers in a standalone build.
option(CYSKALYR_CYNGINE_STRICT "Compile CySkalyr targets with the warning, floating-point and C runtime options of Cyngine (Clang only)" OFF)
set(CYSKALYR_CYNGINE_TIER "" CACHE STRING "Reproduce a Cyngine build tier: empty, Debug, Development, Test or Shipping (implies CYSKALYR_CYNGINE_STRICT)")
set_property(CACHE CYSKALYR_CYNGINE_TIER PROPERTY STRINGS "" Debug Development Test Shipping)
if(NOT CYSKALYR_CYNGINE_TIER STREQUAL "")
    if(NOT CYSKALYR_CYNGINE_TIER MATCHES "^(Debug|Development|Test|Shipping)$")
        message(FATAL_ERROR "CYSKALYR_CYNGINE_TIER must be empty, Debug, Development, Test or Shipping (got '${CYSKALYR_CYNGINE_TIER}')")
    endif()
    if(NOT PROJECT_IS_TOP_LEVEL)
        message(FATAL_ERROR "CYSKALYR_CYNGINE_TIER is for a standalone CySkalyr build only")
    endif()
    if(CYSKALYR_SANITIZE_ADDRESS OR CYSKALYR_SANITIZE_THREAD)
        message(FATAL_ERROR "CYSKALYR_CYNGINE_TIER does not combine with the sanitizers")
    endif()
    set(CYSKALYR_CYNGINE_STRICT ON)
    # The tier alone decides optimisation and NDEBUG, whatever CMAKE_BUILD_TYPE says.
    foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set(CMAKE_CXX_FLAGS_${_cfg} "")
        set(CMAKE_EXE_LINKER_FLAGS_${_cfg} "")
        set(CMAKE_SHARED_LINKER_FLAGS_${_cfg} "")
    endforeach()
endif()
if(CYSKALYR_CYNGINE_STRICT AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "CYSKALYR_CYNGINE_STRICT needs Clang (clang-cl on Windows), as Cyngine does (found ${CMAKE_CXX_COMPILER_ID})")
endif()

# CY_TRY_ASSIGN and CY_DEFER (CySokl's platform/Macros.h, used by one test) expand __COUNTER__,
# which Clang 23 reports under -Wpedantic as a C2y extension.
set(CYSKALYR_COUNTER_WARNING_OFF "")
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    include(CheckCXXCompilerFlag)
    # Test the positive form: compilers accept any unknown -Wno-... silently.
    check_cxx_compiler_flag(-Wc2y-extensions CYSKALYR_HAS_WC2Y_EXTENSIONS)
    if(CYSKALYR_HAS_WC2Y_EXTENSIONS)
        set(CYSKALYR_COUNTER_WARNING_OFF -Wno-c2y-extensions)
    endif()
endif()

# ---------------------------------------------------------------------------
# The only dependency: CySokl (never vendored, never downloaded)
# ---------------------------------------------------------------------------
if(NOT TARGET CySokl::CySokl) # Provided by RayXel.
    find_package(CySokl 0.4.0 CONFIG REQUIRED)
endif()
get_target_property(_cyskalyr_cysokl_type CySokl::CySokl TYPE)
message(STATUS "CySkalyr: using CySokl (${_cyskalyr_cysokl_type})")
if(CYSKALYR_BUILD_SHARED AND NOT _cyskalyr_cysokl_type STREQUAL "SHARED_LIBRARY")
    # A shared CySkalyr linked to a static CySokl would embed a private copy of CySokl's
    # process-wide state (CPU backend clamp, Name table...): "one CySokl copy per process".
    message(FATAL_ERROR "CYSKALYR_BUILD_SHARED=ON requires a shared CySokl (CYSOKL_BUILD_SHARED=ON); "
                        "found a static one in ${CySokl_DIR}")
endif()

# ---------------------------------------------------------------------------
# Guard rails: baseline architecture and strict IEEE floats. Runtime dispatch selects the wider
# SIMD kernels; the build flags never do.
# ---------------------------------------------------------------------------
set(_cyskalyr_all_flags "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE}}")
if(_cyskalyr_all_flags MATCHES "-march=native|-mtune=native|-ffast-math|-Ofast|/fp:fast")
    if(PROJECT_IS_TOP_LEVEL)
        message(FATAL_ERROR "CySkalyr: -march=native / -ffast-math / -Ofast / /fp:fast are forbidden (found in '${_cyskalyr_all_flags}')")
    else()
        message(WARNING "CySkalyr: the parent project uses -march=native / fast-math flags; CySkalyr results may differ across machines")
    endif()
endif()

if(PROJECT_IS_TOP_LEVEL AND MSVC)
    # /EHsc and /GR are added explicitly per target so that the library and one test can be built
    # without exceptions and without RTTI.
    string(REPLACE "/EHsc" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(REPLACE "/GR" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()

# ---------------------------------------------------------------------------
# Sanitizers (directory scope: never exported to consumers of the installed package)
# ---------------------------------------------------------------------------
if(CYSKALYR_SANITIZE_ADDRESS)
    if(MSVC AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        add_compile_options(/fsanitize=address /Zi)
        add_link_options(/INCREMENTAL:NO /DEBUG)
        # /RTCx is incompatible with ASan.
        foreach(_cfg IN ITEMS CMAKE_CXX_FLAGS_DEBUG CMAKE_CXX_FLAGS_RELWITHDEBINFO)
            string(REGEX REPLACE "/RTC[1csu]+" "" ${_cfg} "${${_cfg}}")
        endforeach()
    elseif(MSVC)
        # clang-cl: ASan + UBSan (the UBSan handlers live in the ASan runtime). CMake links with
        # lld-link/link.exe directly, so the dynamic runtime must be named explicitly; it requires
        # the release CRT (/MD): use Release or RelWithDebInfo.
        if(CMAKE_BUILD_TYPE STREQUAL "Debug")
            message(FATAL_ERROR "clang-cl ASan needs the release CRT: use RelWithDebInfo or Release")
        endif()
        add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all /Oy-)
        foreach(_cfg IN ITEMS CMAKE_CXX_FLAGS_DEBUG CMAKE_CXX_FLAGS_RELWITHDEBINFO)
            string(REGEX REPLACE "/RTC[1csu]+" "" ${_cfg} "${${_cfg}}")
        endforeach()
        get_filename_component(_cyskalyr_llvm_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
        file(GLOB _cyskalyr_clang_rt_dirs "${_cyskalyr_llvm_bin}/../lib/clang/*/lib/windows")
        list(GET _cyskalyr_clang_rt_dirs 0 CYSKALYR_CLANG_RT_DIR)
        get_filename_component(CYSKALYR_CLANG_RT_DIR "${CYSKALYR_CLANG_RT_DIR}" ABSOLUTE)
        add_link_options("/LIBPATH:${CYSKALYR_CLANG_RT_DIR}"
                         clang_rt.asan_dynamic-x86_64.lib
                         /wholearchive:clang_rt.asan_dynamic_runtime_thunk-x86_64.lib)
    else()
        add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    endif()
endif()

if(CYSKALYR_SANITIZE_THREAD)
    if(MSVC)
        message(FATAL_ERROR "CYSKALYR_SANITIZE_THREAD is not supported on Windows toolchains")
    endif()
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
    add_link_options(-fsanitize=thread)
    # Recent kernels use 32 bits of mmap ASLR entropy, which older TSan runtimes reject
    # ("unexpected memory mapping"): run the tests with ASLR disabled when setarch exists.
    find_program(CYSKALYR_SETARCH setarch)
    if(CYSKALYR_SETARCH AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(CYSKALYR_TSAN_LAUNCHER ${CYSKALYR_SETARCH} ${CMAKE_SYSTEM_PROCESSOR} -R)
    endif()
endif()

# ---------------------------------------------------------------------------
# Compiler flags shared by every CySkalyr target (the same set as CySokl, plus: no FMA
# contraction, and optionally no exceptions / no RTTI)
# ---------------------------------------------------------------------------
if(MSVC AND CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    set(CYSKALYR_FP_CONTRACT_FLAG /clang:-ffp-contract=off)
elseif(MSVC)
    set(CYSKALYR_FP_CONTRACT_FLAG "") # /fp:precise does not contract
else()
    set(CYSKALYR_FP_CONTRACT_FLAG -ffp-contract=off)
endif()

# cyskalyr_apply_compiler_flags(<target> [NO_EXCEPTIONS])
#   NO_EXCEPTIONS also disables RTTI.
function(cyskalyr_apply_compiler_flags target)
    cmake_parse_arguments(ARG "NO_EXCEPTIONS" "" "" ${ARGN})
    target_compile_features(${target} PUBLIC cxx_std_20)
    set_target_properties(${target} PROPERTIES
        CXX_STANDARD 20
        CXX_STANDARD_REQUIRED ON
        CXX_EXTENSIONS OFF
    )
    if(MSVC)
        target_compile_options(${target} PRIVATE
            /W4 /permissive- /Zc:__cplusplus /Zc:inline /utf-8
            /wd4324) # C4324: "structure padded due to alignas" is the intended effect
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
            # clang-cl: the model is set by /clang:-ffp-contract=off /clang:-fno-fast-math below;
            # Clang 23 rejects /fp:precise next to -ffp-contract=off (-Woverriding-option).
            target_compile_options(${target} PRIVATE /clang:-fno-fast-math)
        else()
            target_compile_options(${target} PRIVATE /fp:precise)
        endif()
        if(CYSKALYR_CYNGINE_STRICT)
            target_compile_options(${target} PRIVATE /WX /Zi)
            target_compile_definitions(${target} PRIVATE _ITERATOR_DEBUG_LEVEL=0)
            set_target_properties(${target} PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
            target_link_options(${target} PRIVATE /DEBUG)
        endif()
        if(ARG_NO_EXCEPTIONS)
            target_compile_options(${target} PRIVATE /EHs-c- /GR-)
            target_compile_definitions(${target} PRIVATE _HAS_EXCEPTIONS=0)
            if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
                # clang-cl maps /GR- to "no RTTI data" only: typeid still compiles.
                target_compile_options(${target} PRIVATE /clang:-fno-rtti)
            endif()
        else()
            target_compile_options(${target} PRIVATE /EHsc /GR)
        endif()
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
            target_compile_options(${target} PRIVATE -Wconversion -Wsign-conversion -Wshadow -Wold-style-cast -Wcast-qual)
        endif()
        if(CYSKALYR_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wnon-virtual-dtor
            -Wold-style-cast -Wcast-qual -Woverloaded-virtual -Wnull-dereference -Wdouble-promotion
            -Wformat=2 -fno-fast-math)
        if(ARG_NO_EXCEPTIONS)
            target_compile_options(${target} PRIVATE -fno-exceptions -fno-rtti)
        endif()
        if(CYSKALYR_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
        if(CYSKALYR_CYNGINE_STRICT)
            target_compile_options(${target} PRIVATE -Werror -g -fno-omit-frame-pointer)
            target_link_options(${target} PRIVATE -fuse-ld=lld)
            # Cyngine links libstdc++ into the executable. Not when another C++ shared library
            # (CySkalyr, CySokl, the trace runtime) shares the process: one copy of libstdc++ only.
            get_target_property(_type ${target} TYPE)
            if(_type STREQUAL "EXECUTABLE" AND NOT CYSKALYR_BUILD_SHARED AND NOT CYSKALYR_TRACE
               AND NOT _cyskalyr_cysokl_type STREQUAL "SHARED_LIBRARY")
                target_link_options(${target} PRIVATE -static-libstdc++ -static-libgcc)
            endif()
        endif()
    endif()
    if(CYSKALYR_FP_CONTRACT_FLAG)
        target_compile_options(${target} PRIVATE ${CYSKALYR_FP_CONTRACT_FLAG})
    endif()
    if(CYSKALYR_COUNTER_WARNING_OFF)
        target_compile_options(${target} PRIVATE ${CYSKALYR_COUNTER_WARNING_OFF})
    endif()
    cyskalyr_apply_cyngine_tier(${target})
endfunction()

# cyskalyr_apply_cyngine_tier(<target>): optimisation and definitions of a Cyngine build tier.
function(cyskalyr_apply_cyngine_tier target)
    if(CYSKALYR_CYNGINE_TIER STREQUAL "")
        return()
    endif()
    string(TOUPPER "${CYSKALYR_CYNGINE_TIER}" _tier)
    target_compile_definitions(${target} PRIVATE CYNGINE_BUILD_${_tier}=1)
    if(CYSKALYR_CYNGINE_TIER MATCHES "^(Debug|Development)$")
        target_compile_definitions(${target} PRIVATE CYNGINE_ASSERTS=1)
    else()
        target_compile_definitions(${target} PRIVATE CYNGINE_ASSERTS=0 NDEBUG)
    endif()
    if(CYSKALYR_CYNGINE_TIER STREQUAL "Debug")
        target_compile_options(${target} PRIVATE $<IF:$<BOOL:${MSVC}>,/Od,-O0>)
    elseif(CYSKALYR_CYNGINE_TIER STREQUAL "Shipping")
        # ThinLTO: the archiver must be llvm-lib / llvm-ar (the Cyngine toolchain file sets them).
        target_compile_options(${target} PRIVATE $<IF:$<BOOL:${MSVC}>,/clang:-O3,-O3> -flto=thin)
        if(NOT MSVC)
            target_link_options(${target} PRIVATE -flto=thin)
        endif()
    else()
        target_compile_options(${target} PRIVATE $<IF:$<BOOL:${MSVC}>,/O2,-O2>)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# CySkalyr::CySkalyr
# ---------------------------------------------------------------------------
set(CYSKALYR_SOURCES
    src/core/Version.cpp
    src/batch/Dispatch.cpp
)

if(CYSKALYR_BUILD_SHARED)
    add_library(cyskalyr SHARED ${CYSKALYR_SOURCES})
    # CYSKALYR_SHARED switches CYSKALYR_API to dllexport/dllimport (visibility on ELF/Mach-O) and
    # is propagated to every consumer, including through the installed package.
    target_compile_definitions(cyskalyr PUBLIC CYSKALYR_SHARED=1)
    # While the major version is 0, every minor release may break the ABI.
    set_target_properties(cyskalyr PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
    # The installed library must find the shared CySokl it was linked with by itself: the run path
    # of an executable does not apply to the dependencies of the libraries it loads, and a
    # consumer linked with --as-needed (the default of GCC on Ubuntu) that calls no CySokl function
    # of its own does not load CySokl directly. First the library's own directory (both packages
    # installed together), then the directory of the CySokl it was built against.
    if(APPLE)
        set_target_properties(cyskalyr PROPERTIES INSTALL_RPATH "@loader_path"
                                                  INSTALL_RPATH_USE_LINK_PATH ON)
    elseif(UNIX)
        set_target_properties(cyskalyr PROPERTIES INSTALL_RPATH "$ORIGIN"
                                                  INSTALL_RPATH_USE_LINK_PATH ON)
    endif()
else()
    add_library(cyskalyr STATIC ${CYSKALYR_SOURCES})
endif()
add_library(CySkalyr::CySkalyr ALIAS cyskalyr)
# The library itself is always built without exceptions and without RTTI.
cyskalyr_apply_compiler_flags(cyskalyr NO_EXCEPTIONS)
target_compile_definitions(cyskalyr PRIVATE CYSKALYR_BUILDING=1)
# Batch kernels: one translation unit per instruction-set tier, each with its own flags.
include(cmake/KernelFlags.cmake)
cyskalyr_add_kernels(cyskalyr)
message(STATUS "CySkalyr: batch kernel tiers: ${CYSKALYR_KERNEL_TIERS}")
if(CYSKALYR_SIMD_FORCE_SCALAR)
    target_compile_definitions(cyskalyr PUBLIC CYSKALYR_SIMD_FORCE_SCALAR=1)
endif()
target_include_directories(cyskalyr
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
target_link_libraries(cyskalyr PUBLIC CySokl::CySokl)
include(cmake/CySkalyrTrace.cmake)
target_compile_definitions(cyskalyr PUBLIC CYSKALYR_TRACE_ENABLED=$<BOOL:${CYSKALYR_TRACE}>)
if(CYSKALYR_PROPAGATE_FP_CONTRACT)
    # The inline functions of the public headers are compiled by the consumer: without this flag
    # GCC / Clang fuse a * b + c into an FMA wherever the target has one (always on ARM64), and the
    # results stop being identical across machines. It is the only option CySkalyr propagates.
    # The spelling depends on the consumer's compiler driver (cmake/CySkalyrFpContract.cmake): it is
    # set here for the build tree only, and by the installed CySkalyrConfig.cmake in the consumer's
    # own project for the installed package.
    include(cmake/CySkalyrFpContract.cmake)
    cyskalyr_fp_contract_options(_cyskalyr_fp_contract)
    foreach(_option IN LISTS _cyskalyr_fp_contract)
        target_compile_options(cyskalyr INTERFACE $<BUILD_INTERFACE:${_option}>)
    endforeach()
endif()
set_target_properties(cyskalyr PROPERTIES
    EXPORT_NAME CySkalyr
    OUTPUT_NAME cyskalyr
    DEBUG_POSTFIX d
    POSITION_INDEPENDENT_CODE ON
)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(CYSKALYR_BUILD_TESTS)
    enable_testing()

    # Directories that must be on PATH to run a test on Windows (ASan runtime, shared CySokl).
    set(_cyskalyr_test_path_dirs)
    if(CYSKALYR_CLANG_RT_DIR)
        list(APPEND _cyskalyr_test_path_dirs "${CYSKALYR_CLANG_RT_DIR}")
    endif()
    if(WIN32 AND _cyskalyr_cysokl_type STREQUAL "SHARED_LIBRARY")
        list(APPEND _cyskalyr_test_path_dirs "$<TARGET_FILE_DIR:CySokl::CySokl>")
    endif()

    if(WIN32 AND TARGET CyInsightLib::CyInsightLib)
        list(APPEND _cyskalyr_test_path_dirs "$<TARGET_FILE_DIR:CyInsightLib::CyInsightLib>")
    endif()

    # cyskalyr_register_test(<name> <target>): adds the CTest entry of an existing executable.
    function(cyskalyr_register_test name target)
        if(CYSKALYR_TSAN_LAUNCHER)
            add_test(NAME ${name} COMMAND ${CYSKALYR_TSAN_LAUNCHER} $<TARGET_FILE:${target}> ${ARGN})
        else()
            add_test(NAME ${name} COMMAND ${target} ${ARGN})
        endif()
        set_tests_properties(${name} PROPERTIES TIMEOUT 600)
        set(_modifications)
        foreach(_dir IN LISTS _cyskalyr_test_path_dirs)
            list(APPEND _modifications "PATH=path_list_prepend:${_dir}")
        endforeach()
        if(_modifications)
            set_tests_properties(${name} PROPERTIES ENVIRONMENT_MODIFICATION "${_modifications}")
        endif()
    endfunction()

    # cyskalyr_add_test(<name> <source> [NO_EXCEPTIONS])
    function(cyskalyr_add_test name source)
        add_executable(${name} ${source})
        cyskalyr_apply_compiler_flags(${name} ${ARGN})
        target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        target_link_libraries(${name} PRIVATE CySkalyr::CySkalyr)
        cyskalyr_register_test(${name} ${name})
    endfunction()

    cyskalyr_add_test(cyskalyr_contracts tests/Contracts.cpp)
    cyskalyr_add_test(cyskalyr_scalar_math_regression tests/ScalarMathRegression.cpp)
    cyskalyr_add_test(cyskalyr_simd_layer_regression tests/SimdLayerRegression.cpp)
    cyskalyr_add_test(cyskalyr_linear_algebra_regression tests/LinearAlgebraRegression.cpp)
    cyskalyr_add_test(cyskalyr_rotation_and_matrix_regression tests/RotationAndMatrixRegression.cpp)
    cyskalyr_add_test(cyskalyr_conventions_regression tests/ConventionsRegression.cpp)
    cyskalyr_add_test(cyskalyr_geometry_regression tests/GeometryRegression.cpp)
    cyskalyr_add_test(cyskalyr_lwc_regression tests/LwcRegression.cpp)
    cyskalyr_add_test(cyskalyr_engine_tools_regression tests/EngineToolsRegression.cpp)
    cyskalyr_add_test(cyskalyr_physics_tools_regression tests/PhysicsToolsRegression.cpp)
    cyskalyr_add_test(cyskalyr_migration_tools_regression tests/MigrationToolsRegression.cpp)

    cyskalyr_add_test(cyskalyr_random_and_extras_regression tests/RandomAndExtrasRegression.cpp)
    cyskalyr_add_test(cyskalyr_kernel_parity_regression tests/KernelParityRegression.cpp)
    cyskalyr_add_test(cyskalyr_array_math_regression tests/ArrayMathRegression.cpp)
    cyskalyr_add_test(cyskalyr_register_and_wide_regression tests/RegisterAndWideRegression.cpp)
    if(NOT WIN32)
        find_package(Threads REQUIRED)
        target_link_libraries(cyskalyr_kernel_parity_regression PRIVATE Threads::Threads)
    endif()

    # Disabled instrumentation is usable without CyInsightLib headers or a runtime.
    add_executable(cyskalyr_trace_disabled tests/TraceDisabled.cpp)
    cyskalyr_apply_compiler_flags(cyskalyr_trace_disabled NO_EXCEPTIONS)
    target_compile_definitions(cyskalyr_trace_disabled PRIVATE CYSKALYR_TRACE_ENABLED=0)
    cyskalyr_register_test(cyskalyr_trace_disabled cyskalyr_trace_disabled)
    if(CYSKALYR_TRACE)
        add_executable(cyskalyr_trace_integration examples/insight/main.cpp)
        cyskalyr_apply_compiler_flags(cyskalyr_trace_integration)
        target_link_libraries(cyskalyr_trace_integration PRIVATE CySkalyr::CySkalyr
            CyInsightLib::CyInsightLib CyInsightLib::Trace)
        find_package(Threads REQUIRED)
        target_link_libraries(cyskalyr_trace_integration PRIVATE Threads::Threads)
        cyskalyr_register_test(cyskalyr_trace_capture cyskalyr_trace_integration --file integration.cytrace)
        cyskalyr_register_test(cyskalyr_trace_background cyskalyr_trace_integration --background --file background.cytrace)
        cyskalyr_register_test(cyskalyr_trace_live_only cyskalyr_trace_integration --live-only)
        cyskalyr_register_test(cyskalyr_trace_no_session cyskalyr_trace_integration --inactive)
        cyskalyr_register_test(cyskalyr_trace_failed_start cyskalyr_trace_integration --expect-start-failure)
        cyskalyr_deploy_trace_runtime(cyskalyr_trace_integration)
    endif()

    # The public API must work without exceptions and without RTTI.
    cyskalyr_add_test(cyskalyr_no_exceptions_smoke tests/NoExceptionsSmoke.cpp NO_EXCEPTIONS)

    # Public headers must never include OS headers; intrinsics only under include/cyskalyr/simd/.
    add_test(NAME cyskalyr_header_hygiene
        COMMAND ${CMAKE_COMMAND} -DCYSKALYR_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderHygiene.cmake)

    # A kernel translation unit (built with AVX flags...) may export nothing but its table accessor.
    find_package(Python3 COMPONENTS Interpreter QUIET)
    if(MSVC)
        get_filename_component(_cyskalyr_linker_dir "${CMAKE_LINKER}" DIRECTORY)
        find_program(CYSKALYR_DUMPBIN dumpbin HINTS "${_cyskalyr_linker_dir}")
        if(CYSKALYR_DUMPBIN)
            set(_cyskalyr_symbol_tool dumpbin "${CYSKALYR_DUMPBIN}")
            set(_cyskalyr_disassembler "${CYSKALYR_DUMPBIN}")
        else()
            # An LLVM toolchain without Visual Studio's tools (Cyngine's): its nm and objdump.
            get_filename_component(_cyskalyr_compiler_dir "${CMAKE_CXX_COMPILER}" DIRECTORY)
            find_program(CYSKALYR_LLVM_NM llvm-nm HINTS "${_cyskalyr_compiler_dir}" NO_DEFAULT_PATH)
            find_program(CYSKALYR_LLVM_OBJDUMP llvm-objdump HINTS "${_cyskalyr_compiler_dir}" NO_DEFAULT_PATH)
            set(_cyskalyr_symbol_tool nm "${CYSKALYR_LLVM_NM}")
            set(_cyskalyr_disassembler "${CYSKALYR_LLVM_OBJDUMP}")
        endif()
    else()
        set(_cyskalyr_symbol_tool nm "${CMAKE_NM}")
        set(_cyskalyr_disassembler "${CMAKE_OBJDUMP}")
    endif()
    set(_cyskalyr_disassembler_args)
    if(_cyskalyr_disassembler)
        set(_cyskalyr_disassembler_args --disassembler "${_cyskalyr_disassembler}")
    endif()
    list(GET _cyskalyr_symbol_tool 1 _cyskalyr_symbol_tool_path)
    if(Python3_Interpreter_FOUND AND _cyskalyr_symbol_tool_path)
        list(GET _cyskalyr_symbol_tool 0 _cyskalyr_symbol_tool_kind)
        add_test(NAME cyskalyr_kernel_symbols
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/scripts/check_kernel_symbols.py
                    --tool ${_cyskalyr_symbol_tool_kind} --tool-path ${_cyskalyr_symbol_tool_path}
                    ${_cyskalyr_disassembler_args}
                    $<TARGET_OBJECTS:cyskalyr>
            COMMAND_EXPAND_LISTS)
    else()
        message(STATUS "CySkalyr: cyskalyr_kernel_symbols test skipped (needs Python 3 and nm / dumpbin)")
    endif()

    # Every public header must compile on its own, twice, under the strictest warnings.
    file(GLOB_RECURSE _cyskalyr_public_headers RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/include"
         CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/cyskalyr/*.h")
    set(_cyskalyr_header_tus)
    foreach(_header IN LISTS _cyskalyr_public_headers)
        string(MAKE_C_IDENTIFIER "${_header}" _id)
        set(_tu "${CMAKE_CURRENT_BINARY_DIR}/header_check/${_id}.cpp")
        set(_content "#include \"${_header}\"\n#include \"${_header}\"\nint cyskalyr_header_check_${_id}() { return 0; }\n")
        if(EXISTS "${_tu}")
            file(READ "${_tu}" _old)
        else()
            set(_old "")
        endif()
        if(NOT _old STREQUAL _content)
            file(WRITE "${_tu}" "${_content}")
        endif()
        list(APPEND _cyskalyr_header_tus "${_tu}")
    endforeach()
    add_library(cyskalyr_header_check OBJECT ${_cyskalyr_header_tus})
    cyskalyr_apply_compiler_flags(cyskalyr_header_check NO_EXCEPTIONS)
    target_link_libraries(cyskalyr_header_check PRIVATE CySkalyr::CySkalyr)
    if(NOT MSVC)
        target_compile_options(cyskalyr_header_check PRIVATE -Werror)
    else()
        target_compile_options(cyskalyr_header_check PRIVATE /WX)
    endif()
endif()

# ---------------------------------------------------------------------------
# Measurements and examples
# ---------------------------------------------------------------------------
if(CYSKALYR_BUILD_MEASUREMENTS)
    add_executable(cyskalyr_measurements tests/Measurements.cpp)
    cyskalyr_apply_compiler_flags(cyskalyr_measurements)
    target_link_libraries(cyskalyr_measurements PRIVATE CySkalyr::CySkalyr)
endif()

if(CYSKALYR_BUILD_EXAMPLES)
    foreach(_example IN ITEMS CameraAndCulling TransformsAndConventions DeterministicRandomAndCurves CyInsightCapture)
        add_executable(cyskalyr_example_${_example} examples/${_example}.cpp)
        cyskalyr_apply_compiler_flags(cyskalyr_example_${_example})
        target_link_libraries(cyskalyr_example_${_example} PRIVATE CySkalyr::CySkalyr)
        if(_example STREQUAL "CyInsightCapture")
            if(CYSKALYR_TRACE)
                find_package(Threads REQUIRED)
                target_link_libraries(cyskalyr_example_${_example} PRIVATE CyInsightLib::CyInsightLib Threads::Threads)
            endif()
            cyskalyr_deploy_trace_runtime(cyskalyr_example_${_example})
        endif()
        if(CYSKALYR_BUILD_TESTS)
            # Examples double as smoke tests.
            cyskalyr_register_test(cyskalyr_example_${_example} cyskalyr_example_${_example})
        endif()
    endforeach()
endif()

# ---------------------------------------------------------------------------
# Install & package export: find_package(CySkalyr CONFIG REQUIRED) -> CySkalyr::CySkalyr
# ---------------------------------------------------------------------------
if(CYSKALYR_INSTALL)
    install(TARGETS cyskalyr
        EXPORT CySkalyrTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(DIRECTORY include/cyskalyr DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT CySkalyrTargets
        FILE CySkalyrTargets.cmake
        NAMESPACE CySkalyr::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CySkalyr
    )
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CySkalyrConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/CySkalyrConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CySkalyr
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/CySkalyrConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/CySkalyrConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/CySkalyrConfigVersion.cmake"
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CySkalyrFpContract.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CySkalyr
    )
    install(FILES LICENSE README.md README.fr.md VERSION.md DESTINATION ${CMAKE_INSTALL_DOCDIR} OPTIONAL)
    install(DIRECTORY Documentation/ DESTINATION ${CMAKE_INSTALL_DOCDIR}/Documentation OPTIONAL)
endif()

cmake_minimum_required(VERSION 3.24)

# Single source of truth for the version: include/cysokl/types/Version.h
file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/include/cysokl/types/Version.h" _cysokl_version_lines
     REGEX "^#define CYSOKL_VERSION_(MAJOR|MINOR|PATCH) [0-9]+$")
foreach(_line IN LISTS _cysokl_version_lines)
    if(_line MATCHES "^#define CYSOKL_VERSION_(MAJOR|MINOR|PATCH) ([0-9]+)$")
        set(_cysokl_version_${CMAKE_MATCH_1} ${CMAKE_MATCH_2})
    endif()
endforeach()

project(CySokl
    VERSION ${_cysokl_version_MAJOR}.${_cysokl_version_MINOR}.${_cysokl_version_PATCH}
    DESCRIPTION "Standalone C++20 foundation library of the Cyngine ecosystem (types, macros, CPU/SIMD detection, Name, Uuid, Result, low-level containers)"
    HOMEPAGE_URL "https://github.com/MrMybal/CySokl"
    LANGUAGES CXX
)

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

option(CYSOKL_BUILD_TESTS "Build CySokl contract and regression tests" OFF)
option(CYSOKL_BUILD_MEASUREMENTS "Build the CySokl performance measurement program" OFF)
option(CYSOKL_BUILD_EXAMPLES "Build the CySokl example programs" OFF)
option(CYSOKL_SANITIZE_ADDRESS "Build with AddressSanitizer (+ UndefinedBehaviorSanitizer where supported)" OFF)
option(CYSOKL_SANITIZE_THREAD "Build with ThreadSanitizer (GCC/Clang, not Windows)" OFF)
option(CYSOKL_WARNINGS_AS_ERRORS "Treat compiler warnings as errors for CySokl targets" OFF)
option(CYSOKL_INSTALL "Generate the install / package export rules" ${PROJECT_IS_TOP_LEVEL})
option(CYSOKL_BUILD_SHARED "Build CySokl as a shared library (one Name table / assert handler per process across DLLs and plugins)" OFF)
option(CYSOKL_TRACE "Instrument CySokl with the application's shared CyInsightLib runtime" OFF)
option(CYSOKL_TRACE_FETCH "Fetch the pinned CyInsightLib if tracing is enabled and no target/package is available" ON)
# Build tier (platform/Platform.h). Empty: derived from NDEBUG (Debug or Development).
# "Shipping" defines CYSOKL_BUILD_SHIPPING=1 for CySokl and for every consumer of CySokl::CySokl.
set(CYSOKL_BUILD_TIER "" CACHE STRING "Build tier: empty (Debug / Development from NDEBUG) or Shipping")
set_property(CACHE CYSOKL_BUILD_TIER PROPERTY STRINGS "" Shipping)
if(NOT CYSOKL_BUILD_TIER STREQUAL "" AND NOT CYSOKL_BUILD_TIER STREQUAL "Shipping")
    message(FATAL_ERROR "CYSOKL_BUILD_TIER must be empty or 'Shipping' (got '${CYSOKL_BUILD_TIER}')")
endif()

if(CYSOKL_SANITIZE_ADDRESS AND CYSOKL_SANITIZE_THREAD)
    message(FATAL_ERROR "CYSOKL_SANITIZE_ADDRESS and CYSOKL_SANITIZE_THREAD are mutually exclusive")
endif()

# Cyngine build conditions (docs/BuildManifest.md). The engine compiles CySokl's sources itself;
# these options reproduce its compiler options and its four build tiers in a standalone build.
option(CYSOKL_CYNGINE_STRICT "Compile CySokl targets with the warning, floating-point and C runtime options of Cyngine (Clang only)" OFF)
set(CYSOKL_CYNGINE_TIER "" CACHE STRING "Reproduce a Cyngine build tier: empty, Debug, Development, Test or Shipping (implies CYSOKL_CYNGINE_STRICT)")
set_property(CACHE CYSOKL_CYNGINE_TIER PROPERTY STRINGS "" Debug Development Test Shipping)
if(NOT CYSOKL_CYNGINE_TIER STREQUAL "")
    if(NOT CYSOKL_CYNGINE_TIER MATCHES "^(Debug|Development|Test|Shipping)$")
        message(FATAL_ERROR "CYSOKL_CYNGINE_TIER must be empty, Debug, Development, Test or Shipping (got '${CYSOKL_CYNGINE_TIER}')")
    endif()
    if(NOT PROJECT_IS_TOP_LEVEL)
        message(FATAL_ERROR "CYSOKL_CYNGINE_TIER is for a standalone CySokl build only")
    endif()
    if(NOT CYSOKL_BUILD_TIER STREQUAL "")
        message(FATAL_ERROR "Set CYSOKL_CYNGINE_TIER or CYSOKL_BUILD_TIER, not both")
    endif()
    set(CYSOKL_CYNGINE_STRICT ON)
    # The tier alone decides optimisation and NDEBUG, whatever CMAKE_BUILD_TYPE says.
    foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set(CMAKE_CXX_FLAGS_${_cfg} "")
        set(CMAKE_EXE_LINKER_FLAGS_${_cfg} "")
        set(CMAKE_SHARED_LINKER_FLAGS_${_cfg} "")
    endforeach()
endif()
if(CYSOKL_CYNGINE_STRICT AND NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
    message(FATAL_ERROR "CYSOKL_CYNGINE_STRICT needs Clang (clang-cl on Windows), as Cyngine does (found ${CMAKE_CXX_COMPILER_ID})")
endif()

# CY_ANON_VAR (platform/Macros.h) uses __COUNTER__, which Clang 23 reports under -Wpedantic as a
# C2y extension. __LINE__ is no substitute: two uses on one line (inside a macro) would collide.
set(CYSOKL_COUNTER_WARNING_OFF "")
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
    include(CheckCXXCompilerFlag)
    # Test the positive form: compilers accept any unknown -Wno-... silently.
    check_cxx_compiler_flag(-Wc2y-extensions CYSOKL_HAS_WC2Y_EXTENSIONS)
    if(CYSOKL_HAS_WC2Y_EXTENSIONS)
        set(CYSOKL_COUNTER_WARNING_OFF -Wno-c2y-extensions)
    endif()
endif()

# ---------------------------------------------------------------------------
# Guard rails: CySokl is always compiled for the architecture baseline, with strict IEEE floats.
# Runtime dispatch (platform/Cpu.h) selects wider SIMD paths, never the build flags.
# ---------------------------------------------------------------------------
set(_cysokl_all_flags "${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_${CMAKE_BUILD_TYPE}}")
if(_cysokl_all_flags MATCHES "-march=native|-mtune=native|-ffast-math|-Ofast|/fp:fast")
    if(PROJECT_IS_TOP_LEVEL)
        message(FATAL_ERROR "CySokl: -march=native / -ffast-math / -Ofast / /fp:fast are forbidden (found in '${_cysokl_all_flags}')")
    else()
        message(WARNING "CySokl: the parent project uses -march=native / fast-math flags; CySokl results may differ across machines")
    endif()
endif()

if(PROJECT_IS_TOP_LEVEL AND MSVC)
    # /EHsc is added explicitly per target so that one test can be built without exceptions.
    string(REPLACE "/EHsc" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
endif()

# ---------------------------------------------------------------------------
# Sanitizers (directory scope: never exported to consumers of the installed package)
# ---------------------------------------------------------------------------
if(CYSOKL_SANITIZE_ADDRESS)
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
        get_filename_component(_cysokl_llvm_bin "${CMAKE_CXX_COMPILER}" DIRECTORY)
        file(GLOB _cysokl_clang_rt_dirs "${_cysokl_llvm_bin}/../lib/clang/*/lib/windows")
        list(GET _cysokl_clang_rt_dirs 0 CYSOKL_CLANG_RT_DIR)
        get_filename_component(CYSOKL_CLANG_RT_DIR "${CYSOKL_CLANG_RT_DIR}" ABSOLUTE)
        add_link_options("/LIBPATH:${CYSOKL_CLANG_RT_DIR}"
                         clang_rt.asan_dynamic-x86_64.lib
                         /wholearchive:clang_rt.asan_dynamic_runtime_thunk-x86_64.lib)
    else()
        add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    endif()
endif()

if(CYSOKL_SANITIZE_THREAD)
    if(MSVC)
        message(FATAL_ERROR "CYSOKL_SANITIZE_THREAD is not supported on Windows toolchains")
    endif()
    add_compile_options(-fsanitize=thread -fno-omit-frame-pointer)
    add_link_options(-fsanitize=thread)
    # Recent kernels use 32 bits of mmap ASLR entropy, which older TSan runtimes reject
    # ("unexpected memory mapping"): run the tests with ASLR disabled when setarch exists.
    find_program(CYSOKL_SETARCH setarch)
    if(CYSOKL_SETARCH AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
        set(CYSOKL_TSAN_LAUNCHER ${CYSOKL_SETARCH} ${CMAKE_SYSTEM_PROCESSOR} -R)
    endif()
endif()

# ---------------------------------------------------------------------------
# Compiler flags shared by every CySokl target
# ---------------------------------------------------------------------------
# cysokl_apply_compiler_flags(<target> [NO_EXCEPTIONS])
function(cysokl_apply_compiler_flags target)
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
        if(CYSOKL_CYNGINE_STRICT)
            # Clang 23 rejects /fp:precise next to -ffp-contract=off (-Woverriding-option).
            target_compile_options(${target} PRIVATE /WX /Zi /clang:-ffp-contract=off /clang:-fno-fast-math)
            target_compile_definitions(${target} PRIVATE _ITERATOR_DEBUG_LEVEL=0)
            set_target_properties(${target} PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
            target_link_options(${target} PRIVATE /DEBUG)
        else()
            target_compile_options(${target} PRIVATE /fp:precise)
        endif()
        if(ARG_NO_EXCEPTIONS)
            target_compile_options(${target} PRIVATE /EHs-c-)
            target_compile_definitions(${target} PRIVATE _HAS_EXCEPTIONS=0)
        else()
            target_compile_options(${target} PRIVATE /EHsc)
        endif()
        if(CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
            target_compile_options(${target} PRIVATE -Wconversion -Wsign-conversion -Wshadow -Wold-style-cast -Wcast-qual)
        endif()
        if(CYSOKL_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target} PRIVATE
            -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Wshadow -Wnon-virtual-dtor
            -Wold-style-cast -Wcast-qual -Woverloaded-virtual -Wnull-dereference -Wdouble-promotion
            -Wformat=2 -fno-fast-math)
        if(ARG_NO_EXCEPTIONS)
            target_compile_options(${target} PRIVATE -fno-exceptions)
        endif()
        if(CYSOKL_WARNINGS_AS_ERRORS)
            target_compile_options(${target} PRIVATE -Werror)
        endif()
        if(CYSOKL_CYNGINE_STRICT)
            target_compile_options(${target} PRIVATE -Werror -g -fno-omit-frame-pointer -ffp-contract=off)
            target_link_options(${target} PRIVATE -fuse-ld=lld)
            # Cyngine links libstdc++ into the executable. Not when another C++ shared library
            # (CySokl itself, the trace runtime) shares the process: one copy of libstdc++ only.
            get_target_property(_type ${target} TYPE)
            if(_type STREQUAL "EXECUTABLE" AND NOT CYSOKL_BUILD_SHARED AND NOT CYSOKL_TRACE
               AND NOT CYSOKL_SANITIZE_ADDRESS AND NOT CYSOKL_SANITIZE_THREAD)
                target_link_options(${target} PRIVATE -static-libstdc++ -static-libgcc)
            endif()
        endif()
    endif()
    if(CYSOKL_COUNTER_WARNING_OFF)
        target_compile_options(${target} PRIVATE ${CYSOKL_COUNTER_WARNING_OFF})
    endif()
    cysokl_apply_cyngine_tier(${target})
endfunction()

# cysokl_apply_cyngine_tier(<target>): optimisation and definitions of a Cyngine build tier.
function(cysokl_apply_cyngine_tier target)
    if(CYSOKL_CYNGINE_TIER STREQUAL "")
        return()
    endif()
    string(TOUPPER "${CYSOKL_CYNGINE_TIER}" _tier)
    target_compile_definitions(${target} PRIVATE CYNGINE_BUILD_${_tier}=1)
    if(CYSOKL_CYNGINE_TIER MATCHES "^(Debug|Development)$")
        target_compile_definitions(${target} PRIVATE CYNGINE_ASSERTS=1)
    else()
        target_compile_definitions(${target} PRIVATE CYNGINE_ASSERTS=0 NDEBUG)
    endif()
    if(CYSOKL_CYNGINE_TIER STREQUAL "Debug")
        target_compile_options(${target} PRIVATE $<IF:$<BOOL:${MSVC}>,/Od,-O0>)
    elseif(CYSOKL_CYNGINE_TIER STREQUAL "Shipping")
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
# CySokl::CySokl
# ---------------------------------------------------------------------------
# Build a fetched runtime after sanitizer settings, so its STL ABI matches consumers.
include(cmake/CySoklTrace.cmake)
set(CYSOKL_SOURCES
    src/platform/Cpu.cpp
    src/memory/AlignedAlloc.cpp
    src/memory/Allocator.cpp
    src/thread/SpinLock.cpp
    src/thread/Thread.cpp
    src/thread/AddressWait.cpp
    src/diag/Assert.cpp
    src/types/Version.cpp
    src/types/Status.cpp
    src/types/Uuid.cpp
    src/hash/Hash.cpp
    src/hash/Name.cpp
    src/text/Parse.cpp
    src/io/Path.cpp
    src/io/FileSystem.cpp
)

if(CYSOKL_BUILD_SHARED)
    add_library(cysokl SHARED ${CYSOKL_SOURCES})
    # CYSOKL_SHARED switches CYSOKL_API to dllexport/dllimport (visibility on ELF/Mach-O) and is
    # propagated to every consumer, including through the installed package.
    target_compile_definitions(cysokl PUBLIC CYSOKL_SHARED=1)
    # While the major version is 0, every minor release may break the ABI.
    set_target_properties(cysokl PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION ${PROJECT_VERSION_MAJOR}.${PROJECT_VERSION_MINOR}
        CXX_VISIBILITY_PRESET hidden
        VISIBILITY_INLINES_HIDDEN ON
    )
else()
    add_library(cysokl STATIC ${CYSOKL_SOURCES})
endif()
add_library(CySokl::CySokl ALIAS cysokl)
cysokl_apply_compiler_flags(cysokl)
target_compile_definitions(cysokl PRIVATE CYSOKL_BUILDING=1)
if(CYSOKL_BUILD_TIER STREQUAL "Shipping")
    target_compile_definitions(cysokl PUBLIC CYSOKL_BUILD_SHIPPING=1)
endif()
target_include_directories(cysokl
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)
target_link_libraries(cysokl PUBLIC Threads::Threads)
if(WIN32)
    # WaitOnAddress / WakeByAddress* (thread/AddressWait.h) are not in kernel32's import library.
    target_link_libraries(cysokl PUBLIC synchronization)
endif()
target_compile_definitions(cysokl PUBLIC CYSOKL_TRACE_ENABLED=$<BOOL:${CYSOKL_TRACE}>)
if(CYSOKL_TRACE)
    # Templates and application scopes must use the same runtime and instrumentation mode.
    target_link_libraries(cysokl PUBLIC CyInsightLib::CyInsightLib)
endif()
set_target_properties(cysokl PROPERTIES
    EXPORT_NAME CySokl
    OUTPUT_NAME cysokl
    DEBUG_POSTFIX d
    POSITION_INDEPENDENT_CODE ON
)

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(CYSOKL_BUILD_TESTS)
    enable_testing()

    # cysokl_add_test(<name> <source> [NO_EXCEPTIONS])
    function(cysokl_add_test name source)
        add_executable(${name} ${source})
        cysokl_apply_compiler_flags(${name} ${ARGN})
        target_include_directories(${name} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        target_link_libraries(${name} PRIVATE CySokl::CySokl)
        if(CYSOKL_TSAN_LAUNCHER)
            add_test(NAME ${name} COMMAND ${CYSOKL_TSAN_LAUNCHER} $<TARGET_FILE:${name}>)
        else()
            add_test(NAME ${name} COMMAND ${name})
        endif()
        set_tests_properties(${name} PROPERTIES TIMEOUT 300)
        if(CYSOKL_CLANG_RT_DIR)
            # clang_rt.asan_dynamic-x86_64.dll must be found at run time.
            set_tests_properties(${name} PROPERTIES
                ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${CYSOKL_CLANG_RT_DIR}")
        endif()
    endfunction()

    cysokl_add_test(cysokl_contracts tests/Contracts.cpp)
    cysokl_add_test(cysokl_cpu_and_hash_regression tests/CpuAndHashRegression.cpp)
    cysokl_add_test(cysokl_types_and_diag_regression tests/TypesAndDiagRegression.cpp)
    cysokl_add_test(cysokl_containers_regression tests/ContainersRegression.cpp)
    cysokl_add_test(cysokl_foundation_regression tests/FoundationRegression.cpp)
    cysokl_add_test(cysokl_string_regression tests/StringRegression.cpp)
    cysokl_add_test(cysokl_parse_regression tests/ParseRegression.cpp)
    cysokl_add_test(cysokl_filesystem_regression tests/FileSystemRegression.cpp)
    cysokl_add_test(cysokl_thread_regression tests/ThreadRegression.cpp)

    # The public API must work in exception-free builds.
    cysokl_add_test(cysokl_no_exceptions_smoke tests/NoExceptionsSmoke.cpp NO_EXCEPTIONS)

    # Compile this fixture without CySokl's target: OFF needs neither SDK headers nor a runtime.
    add_executable(cysokl_trace_disabled tests/TraceDisabled.cpp)
    cysokl_apply_compiler_flags(cysokl_trace_disabled NO_EXCEPTIONS)
    target_include_directories(cysokl_trace_disabled PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_compile_definitions(cysokl_trace_disabled PRIVATE CYSOKL_TRACE_ENABLED=0)
    if(CYSOKL_TSAN_LAUNCHER)
        add_test(NAME cysokl_trace_disabled COMMAND ${CYSOKL_TSAN_LAUNCHER} $<TARGET_FILE:cysokl_trace_disabled>)
    else()
        add_test(NAME cysokl_trace_disabled COMMAND cysokl_trace_disabled)
    endif()

    if(CYSOKL_BUILD_SHARED)
        # Two modules (an executable and a plugin shared library) must share one CySokl state.
        add_library(cysokl_test_plugin SHARED tests/SharedPlugin.cpp)
        cysokl_apply_compiler_flags(cysokl_test_plugin)
        target_compile_definitions(cysokl_test_plugin PRIVATE CYSOKL_TEST_PLUGIN_BUILDING=1)
        target_include_directories(cysokl_test_plugin PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tests")
        target_link_libraries(cysokl_test_plugin PRIVATE CySokl::CySokl)
        set_target_properties(cysokl_test_plugin PROPERTIES CXX_VISIBILITY_PRESET hidden)
        cysokl_add_test(cysokl_shared_state_across_modules tests/SharedStateAcrossModules.cpp)
        target_link_libraries(cysokl_shared_state_across_modules PRIVATE cysokl_test_plugin)
    endif()

    if(CYSOKL_TRACE)
        cysokl_add_test(cysokl_trace_integration tests/TraceIntegration.cpp)
        target_link_libraries(cysokl_trace_integration PRIVATE CyInsightLib::Trace)
        if(CYSOKL_BUILD_SHARED)
            target_compile_definitions(cysokl_trace_integration PRIVATE CYSOKL_TRACE_TEST_PLUGIN=1)
            target_link_libraries(cysokl_trace_integration PRIVATE cysokl_test_plugin)
        endif()
    endif()

    # Public headers must never include OS headers (windows.h, unistd.h, pthread.h, sys/...).
    add_test(NAME cysokl_header_hygiene
        COMMAND ${CMAKE_COMMAND} -DCYSOKL_INCLUDE_DIR=${CMAKE_CURRENT_SOURCE_DIR}/include
                -P ${CMAKE_CURRENT_SOURCE_DIR}/cmake/CheckHeaderHygiene.cmake)

    # Every public header must compile on its own, under the strictest warnings.
    file(GLOB_RECURSE _cysokl_public_headers RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}/include"
         CONFIGURE_DEPENDS "${CMAKE_CURRENT_SOURCE_DIR}/include/cysokl/*.h")
    set(_cysokl_header_tus)
    foreach(_header IN LISTS _cysokl_public_headers)
        string(MAKE_C_IDENTIFIER "${_header}" _id)
        set(_tu "${CMAKE_CURRENT_BINARY_DIR}/header_check/${_id}.cpp")
        set(_content "#include \"${_header}\"\n#include \"${_header}\"\nint cysokl_header_check_${_id}() { return 0; }\n")
        if(EXISTS "${_tu}")
            file(READ "${_tu}" _old)
        else()
            set(_old "")
        endif()
        if(NOT _old STREQUAL _content)
            file(WRITE "${_tu}" "${_content}")
        endif()
        list(APPEND _cysokl_header_tus "${_tu}")
    endforeach()
    add_library(cysokl_header_check OBJECT ${_cysokl_header_tus})
    cysokl_apply_compiler_flags(cysokl_header_check)
    target_link_libraries(cysokl_header_check PRIVATE CySokl::CySokl)
    if(NOT MSVC)
        target_compile_options(cysokl_header_check PRIVATE -Werror)
    else()
        target_compile_options(cysokl_header_check PRIVATE /WX)
    endif()
endif()

# ---------------------------------------------------------------------------
# Measurements & examples (opt-in)
# ---------------------------------------------------------------------------
if(CYSOKL_BUILD_MEASUREMENTS)
    add_executable(cysokl_measurements tests/Measurements.cpp)
    cysokl_apply_compiler_flags(cysokl_measurements)
    target_link_libraries(cysokl_measurements PRIVATE CySokl::CySokl)
endif()

if(CYSOKL_BUILD_EXAMPLES)
    foreach(_example IN ITEMS CpuDetectAndHandles InternedNamesAndUuid ZeroAllocContainers CyInsightCapture)
        add_executable(cysokl_example_${_example} examples/${_example}.cpp)
        cysokl_apply_compiler_flags(cysokl_example_${_example})
        target_link_libraries(cysokl_example_${_example} PRIVATE CySokl::CySokl)
        if(CYSOKL_BUILD_TESTS)
            # Examples double as smoke tests.
            if(CYSOKL_TSAN_LAUNCHER)
                add_test(NAME cysokl_example_${_example} COMMAND ${CYSOKL_TSAN_LAUNCHER} $<TARGET_FILE:cysokl_example_${_example}>)
            else()
                add_test(NAME cysokl_example_${_example} COMMAND cysokl_example_${_example})
            endif()
            if(CYSOKL_CLANG_RT_DIR)
                set_tests_properties(cysokl_example_${_example} PROPERTIES
                    ENVIRONMENT_MODIFICATION "PATH=path_list_prepend:${CYSOKL_CLANG_RT_DIR}")
            endif()
        endif()
    endforeach()
endif()

# The application binaries, not the library, deploy the one shared tracing runtime.
if(WIN32 AND CYSOKL_TRACE)
    get_property(_cysokl_targets DIRECTORY PROPERTY BUILDSYSTEM_TARGETS)
    foreach(_target IN LISTS _cysokl_targets)
        get_target_property(_type ${_target} TYPE)
        if(_type STREQUAL "EXECUTABLE" AND NOT _target STREQUAL "cysokl_trace_disabled")
            add_custom_command(TARGET ${_target} POST_BUILD
                COMMAND ${CMAKE_COMMAND} -E copy_if_different
                    $<TARGET_FILE:CyInsightLib::CyInsightLib> $<TARGET_FILE_DIR:${_target}>
                VERBATIM)
        endif()
    endforeach()
endif()

# ---------------------------------------------------------------------------
# Install & package export: find_package(CySokl CONFIG REQUIRED) -> CySokl::CySokl
# ---------------------------------------------------------------------------
if(CYSOKL_INSTALL)
    install(TARGETS cysokl
        EXPORT CySoklTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
        LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
        RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
        INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
    )
    install(DIRECTORY include/cysokl DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT CySoklTargets
        FILE CySoklTargets.cmake
        NAMESPACE CySokl::
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CySokl
    )
    configure_package_config_file(
        "${CMAKE_CURRENT_SOURCE_DIR}/cmake/CySoklConfig.cmake.in"
        "${CMAKE_CURRENT_BINARY_DIR}/CySoklConfig.cmake"
        INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CySokl
    )
    write_basic_package_version_file(
        "${CMAKE_CURRENT_BINARY_DIR}/CySoklConfigVersion.cmake"
        VERSION ${PROJECT_VERSION}
        COMPATIBILITY SameMajorVersion
    )
    install(FILES
        "${CMAKE_CURRENT_BINARY_DIR}/CySoklConfig.cmake"
        "${CMAKE_CURRENT_BINARY_DIR}/CySoklConfigVersion.cmake"
        DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CySokl
    )
    install(FILES LICENSE README.md README.fr.md VERSION.md VERSION.fr.md
        DESTINATION ${CMAKE_INSTALL_DOCDIR} OPTIONAL)
    install(DIRECTORY Documentation DESTINATION ${CMAKE_INSTALL_DOCDIR} OPTIONAL)
endif()

cmake_minimum_required(VERSION 3.23)

project(CyNRC
    VERSION 0.2.0
    DESCRIPTION "Cy Neural Radiance Cache - Real-time multi-bounce dynamic GI library built on CyNNL (C++20 + Slang + Vulkan 1.3)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNRC_ENABLE_VULKAN    "Build Vulkan 1.3 + Slang runtime (cynrc_vk)" ON)
option(CYNRC_BUILD_TESTS      "Build unit, parity, and Cornell Box tests"   ON)
option(CYNRC_BUILD_BENCHMARKS "Build Vulkan benchmarks (requires Vulkan)"   ON)
option(CYNRC_ENABLE_SANITIZERS "Instrument everything (CyNRC, CyNNL, tests) with AddressSanitizer (+ UBSan on GCC/Clang)" OFF)
option(CYNRC_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on CyNRC targets (/WX, -Werror)" OFF)

# Cyngine conditions (docs/BuildManifest.md): the engine compiles CyNRC itself with Clang 23 and its own
# options. CYNRC_CYNGINE_STRICT reproduces them on CyNRC's and CyNNL's targets; CYNRC_CYNGINE_TIER also
# reproduces one of the engine's four build tiers (implies CYNRC_CYNGINE_STRICT).
option(CYNRC_CYNGINE_STRICT "Compile with the warning, floating-point and C runtime options of Cyngine (Clang only)" OFF)
set(CYNRC_CYNGINE_TIER "" CACHE STRING "Reproduce a Cyngine build tier: empty, Debug, Development, Test or Shipping")
set_property(CACHE CYNRC_CYNGINE_TIER PROPERTY STRINGS "" Debug Development Test Shipping)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CYNRC_CYNGINE_TIER STREQUAL "")
    if(NOT CYNRC_CYNGINE_TIER MATCHES "^(Debug|Development|Test|Shipping)$")
        message(FATAL_ERROR "CYNRC_CYNGINE_TIER must be empty, Debug, Development, Test or Shipping (got '${CYNRC_CYNGINE_TIER}')")
    endif()
    set(CYNRC_CYNGINE_STRICT ON)
    # The tier alone decides optimisation, NDEBUG and the engine's definitions, for every target of the
    # build (CyNRC, CyNNL and the third-party code CyNNL compiles), whatever CMAKE_BUILD_TYPE says.
    string(TOUPPER "${CYNRC_CYNGINE_TIER}" _tier_up)
    set(_tier_flags "-DCYNGINE_BUILD_${_tier_up}=1")
    set(_tier_link "")
    if(CYNRC_CYNGINE_TIER MATCHES "^(Debug|Development)$")
        string(APPEND _tier_flags " -DCYNGINE_ASSERTS=1")
    else()
        string(APPEND _tier_flags " -DCYNGINE_ASSERTS=0 -DNDEBUG")
    endif()
    if(CYNRC_CYNGINE_TIER STREQUAL "Debug")
        if(MSVC)
            string(APPEND _tier_flags " /Od")
        else()
            string(APPEND _tier_flags " -O0")
        endif()
    elseif(CYNRC_CYNGINE_TIER STREQUAL "Shipping")
        # ThinLTO: the archiver must be llvm-lib / llvm-ar (the Cyngine toolchain file sets them).
        if(MSVC)
            string(APPEND _tier_flags " /clang:-O3 -flto=thin")
        else()
            string(APPEND _tier_flags " -O3 -flto=thin")
            set(_tier_link "-flto=thin")
        endif()
    else()
        if(MSVC)
            string(APPEND _tier_flags " /O2")
        else()
            string(APPEND _tier_flags " -O2")
        endif()
    endif()
    foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set(CMAKE_C_FLAGS_${_cfg} "${_tier_flags}")
        set(CMAKE_CXX_FLAGS_${_cfg} "${_tier_flags}")
        set(CMAKE_EXE_LINKER_FLAGS_${_cfg} "${_tier_link}")
        set(CMAKE_SHARED_LINKER_FLAGS_${_cfg} "${_tier_link}")
    endforeach()
    message(STATUS "CyNRC: Cyngine tier ${CYNRC_CYNGINE_TIER} (${_tier_flags})")
endif()
if(CYNRC_CYNGINE_STRICT)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "CYNRC_CYNGINE_STRICT needs Clang (clang-cl on Windows), as Cyngine does (found ${CMAKE_CXX_COMPILER_ID})")
    endif()
    set(CYNRC_WARNINGS_AS_ERRORS ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# Sanitizers are global so that CyNNL (built in the same tree) is instrumented too: MSVC's ASan
# rejects linking instrumented and non-instrumented STL containers.
if(CYNRC_ENABLE_SANITIZERS)
    if(MSVC)
        foreach(_cfg_var CMAKE_C_FLAGS_DEBUG CMAKE_CXX_FLAGS_DEBUG)
            string(REGEX REPLACE "/RTC[1csu]*" "" ${_cfg_var} "${${_cfg_var}}") # /RTC is incompatible with ASan
        endforeach()
        add_compile_options(/fsanitize=address /Zi)
        add_link_options(/INCREMENTAL:NO /DEBUG)
    else()
        add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    endif()
    message(STATUS "CyNRC: sanitizers enabled")
endif()

# CyNRC modules are included by path, never through CMAKE_MODULE_PATH: CyNNL (a subproject in
# add_subdirectory mode) resolves its own include(Deps) / include(SlangCompile) through the inherited
# CMAKE_MODULE_PATH, so a cmake/Deps.cmake of ours on that path would shadow CyNNL's.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ImportCyNNL.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Deps.cmake")

# ---------------------------------------------------------------------------
# Warning / Cyngine options helper (everything PRIVATE)
# ---------------------------------------------------------------------------
function(cynrc_configure_target target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNRC_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        # -Wno-missing-field-initializers: the Vulkan idiom `VkFooInfo info{VK_STRUCTURE_TYPE_FOO_INFO};`
        # deliberately value-initializes the remaining members.
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNRC_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
    if(CYNRC_CYNGINE_STRICT)
        if(MSVC)
            # Clang 23 rejects /fp:precise next to -ffp-contract=off (-Woverriding-option).
            target_compile_options(${target_name} PRIVATE /utf-8 /Zi /clang:-ffp-contract=off /clang:-fno-fast-math
                $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
            target_compile_definitions(${target_name} PRIVATE _ITERATOR_DEBUG_LEVEL=0)
            set_target_properties(${target_name} PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
            target_link_options(${target_name} PRIVATE /DEBUG)
        else()
            target_compile_options(${target_name} PRIVATE -g -fno-omit-frame-pointer -ffp-contract=off -fno-fast-math)
            target_link_options(${target_name} PRIVATE -fuse-ld=lld)
            # Cyngine links libstdc++ statically into the executable (not with the sanitizers).
            get_target_property(_type ${target_name} TYPE)
            if(_type STREQUAL "EXECUTABLE" AND NOT CYNRC_ENABLE_SANITIZERS)
                target_link_options(${target_name} PRIVATE -static-libstdc++ -static-libgcc)
            endif()
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Target: cynrc_core (100% C++20, zero Vulkan dependency) - the runtime an engine copies
# ---------------------------------------------------------------------------
add_library(cynrc_core STATIC
    src/core/config.cpp
    src/core/math.cpp
    src/core/cpu_session.cpp
)
add_library(cynrc::core ALIAS cynrc_core)

target_include_directories(cynrc_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)

target_link_libraries(cynrc_core
    PUBLIC
        cynnl::core
)
cynrc_configure_target(cynrc_core)

# ---------------------------------------------------------------------------
# Target: cynrc_cornell (the analytic Cornell Box example and CPU reference renderer: tests,
# benchmarks and documentation images only, not part of the runtime)
# ---------------------------------------------------------------------------
add_library(cynrc_cornell STATIC
    src/core/cornell_scene.cpp
)
add_library(cynrc::cornell ALIAS cynrc_cornell)
target_link_libraries(cynrc_cornell PUBLIC cynrc::core)
cynrc_configure_target(cynrc_cornell)

# ---------------------------------------------------------------------------
# Target: cynrc_vk (optional when CYNRC_ENABLE_VULKAN=ON)
# ---------------------------------------------------------------------------
if(CYNRC_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
# The Vulkan tests and benchmarks create their device with cynnl::vk_headless, which CyNNL only
# provides when it is built as a subproject (it is not part of the installed package).
set(CYNRC_HAS_VK_HEADLESS FALSE)
if(TARGET cynnl::vk_headless)
    set(CYNRC_HAS_VK_HEADLESS TRUE)
elseif(CYNRC_ENABLE_VULKAN AND (CYNRC_BUILD_TESTS OR CYNRC_BUILD_BENCHMARKS))
    message(STATUS "CyNRC: cynnl::vk_headless unavailable (installed CyNNL package): Vulkan tests and benchmarks are skipped")
endif()

if(CYNRC_BUILD_TESTS)
    enable_testing()

    add_executable(cynrc-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_space_spread_demod.cpp
        tests/cpu/test_space_params.cpp
        tests/cpu/test_scene_change.cpp
        tests/cpu/test_self_training_bootstrap.cpp
        tests/cpu/test_cornell_cpu.cpp
    )
    target_link_libraries(cynrc-tests-cpu PRIVATE cynrc::cornell doctest::doctest)
    cynrc_configure_target(cynrc-tests-cpu)
    add_test(NAME cynrc-tests-cpu COMMAND cynrc-tests-cpu)

    if(CYNRC_ENABLE_VULKAN AND TARGET cynrc::vk AND CYNRC_HAS_VK_HEADLESS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(CYNRC_BUILD_BENCHMARKS AND CYNRC_ENABLE_VULKAN AND TARGET cynrc::vk AND CYNRC_HAS_VK_HEADLESS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()

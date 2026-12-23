cmake_minimum_required(VERSION 3.23)

project(CyBSSRDF
    VERSION 0.1.0
    DESCRIPTION "Cy Neural BSSRDF - Real-time shape-adaptive neural Subsurface Scattering on CyNNL 0.4.0 (C++20 + Slang + Vulkan 1.3/1.4)"
    LANGUAGES C CXX
)

option(CYBSSRDF_ENABLE_VULKAN      "Build Vulkan 1.3/1.4 + Slang runtime (cybssrdf_vk)"       ON)
option(CYBSSRDF_EMBED_SPIRV        "Embed compiled SPIR-V in cybssrdf_vk"                     ON)
option(CYBSSRDF_BUILD_TESTS        "Build CPU and Vulkan test suites"                         ${PROJECT_IS_TOP_LEVEL})
option(CYBSSRDF_BUILD_BENCHMARKS   "Build benchmark executable (cybssrdf-bench)"              ${PROJECT_IS_TOP_LEVEL})
option(CYBSSRDF_BUILD_CLI          "Build baker CLI executable (cybssrdf-bake)"               ${PROJECT_IS_TOP_LEVEL})
option(CYBSSRDF_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on CyBSSRDF targets"    OFF)

set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH
    "Path to CyNNL 0.4.0 source directory (optional if find_package(CyNNL 0.4 CONFIG) succeeds)")

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

# ---------------------------------------------------------------------------
# Resolve CyNNL 0.4.0 (sole dependency; zero duplication)
# ---------------------------------------------------------------------------
if(NOT TARGET cynnl::core)
    if(CYNNL_DIR AND EXISTS "${CYNNL_DIR}/CMakeLists.txt")
        set(CYNNL_ENABLE_VULKAN ${CYBSSRDF_ENABLE_VULKAN} CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
        set(CYNNL_INSTALL OFF CACHE BOOL "" FORCE)
        add_subdirectory("${CYNNL_DIR}" "${CMAKE_BINARY_DIR}/_cynnl" EXCLUDE_FROM_ALL)
    else()
        find_package(CyNNL 0.4 CONFIG REQUIRED)
    endif()
endif()

# ---------------------------------------------------------------------------
# Private compiler warnings helper
# ---------------------------------------------------------------------------
function(cybssrdf_configure_target target_name)
    target_compile_features(${target_name} PUBLIC cxx_std_20)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus)
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
        if(CYBSSRDF_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYBSSRDF_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Target: cybssrdf_core (ALIAS cybssrdf::core, 100% pure C++20, zero Vulkan)
# ---------------------------------------------------------------------------
add_library(cybssrdf_core STATIC
    src/core/optical.cpp
    src/core/geometry.cpp
    src/core/features.cpp
    src/core/lobes.cpp
    src/core/burley.cpp
    src/core/random_walk.cpp
    src/core/loss.cpp
    src/core/model.cpp
    src/core/serializer.cpp
    src/core/session_cpu.cpp
    src/core/scene.cpp
)
add_library(cybssrdf::core ALIAS cybssrdf_core)

target_include_directories(cybssrdf_core
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
    PRIVATE
        "${PROJECT_SOURCE_DIR}/shaders/shared" # constants shared with the shaders
)
target_link_libraries(cybssrdf_core PUBLIC cynnl::core)
cybssrdf_configure_target(cybssrdf_core)

# ---------------------------------------------------------------------------
# Target: cybssrdf_vk (ALIAS cybssrdf::vk, Vulkan 1.3/1.4 + Slang, optional)
# ---------------------------------------------------------------------------
set(_cybssrdf_has_vk OFF)
if(CYBSSRDF_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
    set(_cybssrdf_has_vk ON)
endif()

# ---------------------------------------------------------------------------
# Target: cybssrdf_bake (ALIAS cybssrdf::bake, CPU + optional GPU baker)
# ---------------------------------------------------------------------------
add_library(cybssrdf_bake STATIC
    src/bake/baker_cpu.cpp
)
add_library(cybssrdf::bake ALIAS cybssrdf_bake)

target_include_directories(cybssrdf_bake
    PUBLIC
        $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cybssrdf_bake PUBLIC cybssrdf::core)
if(_cybssrdf_has_vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/bake/baker_gpu.cpp")
    target_sources(cybssrdf_bake PRIVATE src/bake/baker_gpu.cpp)
    target_link_libraries(cybssrdf_bake PUBLIC cybssrdf::vk cynnl::vk_headless)
    target_compile_definitions(cybssrdf_bake PUBLIC CYBSSRDF_HAS_VULKAN=1)
else()
    target_compile_definitions(cybssrdf_bake PUBLIC CYBSSRDF_HAS_VULKAN=0)
endif()
cybssrdf_configure_target(cybssrdf_bake)

# ---------------------------------------------------------------------------
# CLI: cybssrdf-bake
# ---------------------------------------------------------------------------
if(CYBSSRDF_BUILD_CLI)
    add_executable(cybssrdf-bake src/bake/cli_main.cpp)
    target_link_libraries(cybssrdf-bake PRIVATE cybssrdf::bake)
    cybssrdf_configure_target(cybssrdf-bake)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(CYBSSRDF_BUILD_TESTS)
    enable_testing()

    add_executable(cybssrdf-tests-cpu tests/test_cpu.cpp)
    target_link_libraries(cybssrdf-tests-cpu PRIVATE cybssrdf::core cybssrdf::bake)
    cybssrdf_configure_target(cybssrdf-tests-cpu)
    add_test(NAME cybssrdf-tests-cpu COMMAND cybssrdf-tests-cpu)

    if(_cybssrdf_has_vk AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/test_vulkan.cpp")
        add_executable(cybssrdf-tests-vulkan tests/test_vulkan.cpp)
        target_link_libraries(cybssrdf-tests-vulkan PRIVATE cybssrdf::vk cybssrdf::bake cynnl::vk_headless)
        cybssrdf_configure_target(cybssrdf-tests-vulkan)
        add_test(NAME cybssrdf-tests-vulkan COMMAND cybssrdf-tests-vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(CYBSSRDF_BUILD_BENCHMARKS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/bench_cybssrdf.cpp")
    add_executable(cybssrdf-bench bench/bench_cybssrdf.cpp)
    target_link_libraries(cybssrdf-bench PRIVATE cybssrdf::core cybssrdf::bake)
    if(_cybssrdf_has_vk)
        target_link_libraries(cybssrdf-bench PRIVATE cybssrdf::vk cynnl::vk_headless)
    endif()
    cybssrdf_configure_target(cybssrdf-bench)
endif()

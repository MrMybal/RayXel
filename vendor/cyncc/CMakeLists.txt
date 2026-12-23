cmake_minimum_required(VERSION 3.23)

project(CyNCC
    VERSION 0.1.0
    DESCRIPTION "Cy Neural Caustics Cache - Real-time dynamic neural caustics library built on CyNNL 0.4 (C++20 + Slang + Vulkan 1.3)"
    LANGUAGES C CXX
)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(CYNCC_ENABLE_VULKAN       "Build Vulkan 1.3 + Slang runtime (cyncc_vk)"             ON)
option(CYNCC_BUILD_TESTS         "Build unit, parity, and caustic validation tests"        ${PROJECT_IS_TOP_LEVEL})
option(CYNCC_BUILD_BENCHMARKS    "Build Vulkan benchmarks (requires Vulkan)"               ${PROJECT_IS_TOP_LEVEL})
option(CYNCC_ENABLE_SANITIZERS   "Instrument CyNCC, CyNNL and tests with ASan (+ UBSan)"   OFF)
option(CYNCC_WARNINGS_AS_ERRORS  "Treat compiler warnings as errors (/WX, -Werror)"        OFF)
option(CYNCC_CYNGINE_STRICT      "Compile with Cyngine strict Clang flags"                 OFF)

if(PROJECT_IS_TOP_LEVEL)
    set(CMAKE_CXX_STANDARD 20)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
    set(CMAKE_CXX_EXTENSIONS OFF)
    set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
endif()

if(CYNCC_ENABLE_SANITIZERS)
    if(MSVC)
        foreach(_cfg_var CMAKE_C_FLAGS_DEBUG CMAKE_CXX_FLAGS_DEBUG)
            string(REGEX REPLACE "/RTC[1csu]*" "" ${_cfg_var} "${${_cfg_var}}")
        endforeach()
        add_compile_options(/fsanitize=address /Zi)
        add_link_options(/INCREMENTAL:NO /DEBUG)
    else()
        add_compile_options(-fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
        add_link_options(-fsanitize=address,undefined)
    endif()
    message(STATUS "CyNCC: sanitizers enabled")
endif()

# Include by explicit path so CyNNL's own CMAKE_MODULE_PATH lookup is never shadowed.
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/ImportCyNNL.cmake")
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/Deps.cmake")

# ---------------------------------------------------------------------------
# Warning / optimization flags helper (PRIVATE)
# ---------------------------------------------------------------------------
function(cyncc_configure_target target_name)
    target_compile_features(${target_name} PUBLIC cxx_std_20)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /Zc:__cplusplus)
        if(CMAKE_GENERATOR MATCHES "Visual Studio")
            target_compile_options(${target_name} PRIVATE /MP)
        endif()
        if(CYNCC_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE /WX)
        endif()
        target_compile_definitions(${target_name} PRIVATE NOMINMAX _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -Wno-missing-field-initializers)
        if(CYNCC_WARNINGS_AS_ERRORS)
            target_compile_options(${target_name} PRIVATE -Werror)
        endif()
    endif()
endfunction()

# ---------------------------------------------------------------------------
# Target: cyncc_core (100% C++20, zero Vulkan dependency, links cynnl::core)
# ---------------------------------------------------------------------------
add_library(cyncc_core STATIC
    src/core/config.cpp
    src/core/optics.cpp
    src/core/density_estimator.cpp
    src/core/cpu_session.cpp
    src/core/cache_file.cpp
    src/core/caustic_scene.cpp
)
add_library(cyncc::core ALIAS cyncc_core)

target_include_directories(cyncc_core
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:include>
)
target_link_libraries(cyncc_core
    PUBLIC
        cynnl::core
)
cyncc_configure_target(cyncc_core)

# ---------------------------------------------------------------------------
# Target: cyncc_vk (optional when CYNCC_ENABLE_VULKAN=ON)
# ---------------------------------------------------------------------------
if(CYNCC_ENABLE_VULKAN AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/vk/CMakeLists.txt")
    add_subdirectory(src/vk)
endif()

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
set(CYNCC_HAS_VK_HEADLESS FALSE)
if(TARGET cynnl::vk_headless)
    set(CYNCC_HAS_VK_HEADLESS TRUE)
elseif(CYNCC_ENABLE_VULKAN AND (CYNCC_BUILD_TESTS OR CYNCC_BUILD_BENCHMARKS))
    message(STATUS "CyNCC: cynnl::vk_headless unavailable (installed CyNNL package): Vulkan tests/benchmarks skipped")
endif()

if(CYNCC_BUILD_TESTS)
    enable_testing()

    add_executable(cyncc-tests-cpu
        tests/cpu/main.cpp
        tests/cpu/test_optics.cpp
        tests/cpu/test_density_negative.cpp
        tests/cpu/test_density_grid.cpp
        tests/cpu/test_caustic_cpu.cpp
        tests/cpu/test_config_and_files.cpp
    )
    target_link_libraries(cyncc-tests-cpu PRIVATE cyncc::core doctest::doctest)
    cyncc_configure_target(cyncc-tests-cpu)
    add_test(NAME cyncc-tests-cpu COMMAND cyncc-tests-cpu)

    if(CYNCC_ENABLE_VULKAN AND TARGET cyncc::vk AND CYNCC_HAS_VK_HEADLESS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/vulkan/CMakeLists.txt")
        add_subdirectory(tests/vulkan)
    endif()
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(CYNCC_BUILD_BENCHMARKS AND CYNCC_ENABLE_VULKAN AND TARGET cyncc::vk AND CYNCC_HAS_VK_HEADLESS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench/CMakeLists.txt")
    add_subdirectory(bench)
endif()

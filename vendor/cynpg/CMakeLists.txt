cmake_minimum_required(VERSION 3.24)
project(CyNPG VERSION 0.2.0 DESCRIPTION "Cy Neural Path Guiding" LANGUAGES C CXX)

option(CYNPG_ENABLE_VULKAN "Build the Vulkan 1.3 and Slang backend" ON)
option(CYNPG_BUILD_TESTS "Build numerical and integration tests" ${PROJECT_IS_TOP_LEVEL})
option(CYNPG_BUILD_BENCHMARKS "Build the door scene benchmark" ${PROJECT_IS_TOP_LEVEL})
option(CYNPG_INSTALL "Generate install rules and the CyNPG CMake package" ${PROJECT_IS_TOP_LEVEL})
option(CYNPG_WARNINGS_AS_ERRORS "Treat compiler warnings as errors on CyNPG targets (/WX, -Werror)" OFF)
# Cyngine build conditions (docs/BuildManifest.md). The engine compiles CyNPG's sources itself; these
# options reproduce its compiler options and its four build tiers in a standalone build.
option(CYNPG_CYNGINE_STRICT "Compile with the warning, floating-point and C runtime options of Cyngine (Clang only)" OFF)
set(CYNPG_CYNGINE_TIER "" CACHE STRING "Reproduce a Cyngine build tier: empty, Debug, Development, Test or Shipping (implies CYNPG_CYNGINE_STRICT)")
set_property(CACHE CYNPG_CYNGINE_TIER PROPERTY STRINGS "" Debug Development Test Shipping)
if(NOT CYNPG_CYNGINE_TIER STREQUAL "")
    if(NOT CYNPG_CYNGINE_TIER MATCHES "^(Debug|Development|Test|Shipping)$")
        message(FATAL_ERROR "CYNPG_CYNGINE_TIER must be empty, Debug, Development, Test or Shipping (got '${CYNPG_CYNGINE_TIER}')")
    endif()
    if(NOT PROJECT_IS_TOP_LEVEL)
        message(FATAL_ERROR "CYNPG_CYNGINE_TIER is for a standalone CyNPG build only")
    endif()
    set(CYNPG_CYNGINE_STRICT ON)
    # The tier alone decides optimisation and NDEBUG, whatever CMAKE_BUILD_TYPE says (CyNNL's
    # sources included when they are built here).
    foreach(_cfg IN ITEMS DEBUG RELEASE RELWITHDEBINFO MINSIZEREL)
        set(CMAKE_C_FLAGS_${_cfg} "")
        set(CMAKE_CXX_FLAGS_${_cfg} "")
        set(CMAKE_EXE_LINKER_FLAGS_${_cfg} "")
        set(CMAKE_SHARED_LINKER_FLAGS_${_cfg} "")
    endforeach()
endif()
if(CYNPG_CYNGINE_STRICT)
    if(NOT CMAKE_CXX_COMPILER_ID STREQUAL "Clang")
        message(FATAL_ERROR "CYNPG_CYNGINE_STRICT needs Clang (clang-cl on Windows), as Cyngine does (found ${CMAKE_CXX_COMPILER_ID})")
    endif()
    set(CYNPG_WARNINGS_AS_ERRORS ON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()
set(CYNPG_CYNNL_VERSION 0.4.2) # oldest CyNNL accepted; the installed package asks for the same one
option(CYNPG_USE_INSTALLED_CYNNL "Use an installed CyNNL (find_package) instead of the CYNNL_DIR source tree" OFF)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "CyNNL source tree, 0.4.2 or later")
get_filename_component(CYNNL_DIR "${CYNNL_DIR}" ABSOLUTE BASE_DIR "${CMAKE_CURRENT_SOURCE_DIR}")
# Tier of a Cyngine build (CYNPG_CYNGINE_TIER): optimisation, NDEBUG and the engine's definitions.
function(cynpg_apply_cyngine_tier target)
    if(CYNPG_CYNGINE_TIER STREQUAL "")
        return()
    endif()
    string(TOUPPER "${CYNPG_CYNGINE_TIER}" _tier)
    target_compile_definitions(${target} PRIVATE CYNGINE_BUILD_${_tier}=1)
    if(CYNPG_CYNGINE_TIER MATCHES "^(Debug|Development)$")
        target_compile_definitions(${target} PRIVATE CYNGINE_ASSERTS=1)
    else()
        target_compile_definitions(${target} PRIVATE CYNGINE_ASSERTS=0 NDEBUG)
    endif()
    if(CYNPG_CYNGINE_TIER STREQUAL "Debug")
        target_compile_options(${target} PRIVATE $<IF:$<BOOL:${MSVC}>,/Od,-O0>)
    elseif(CYNPG_CYNGINE_TIER STREQUAL "Shipping")
        # ThinLTO: the archiver must be llvm-lib / llvm-ar (the Cyngine toolchain file sets them).
        target_compile_options(${target} PRIVATE $<IF:$<BOOL:${MSVC}>,/clang:-O3,-O3> -flto=thin)
        if(NOT MSVC)
            target_link_options(${target} PRIVATE -flto=thin)
        endif()
    else()
        target_compile_options(${target} PRIVATE $<IF:$<BOOL:${MSVC}>,/O2,-O2>)
    endif()
endfunction()
# Options of a Cyngine build that are not warnings (C runtime, floating point, debug info).
function(cynpg_apply_cyngine_strict target)
    if(NOT CYNPG_CYNGINE_STRICT)
        return()
    endif()
    if(MSVC)
        # Clang 23 rejects /fp:precise next to -ffp-contract=off (-Woverriding-option).
        target_compile_options(${target} PRIVATE /utf-8 /Zi /clang:-ffp-contract=off /clang:-fno-fast-math
            $<$<COMPILE_LANGUAGE:CXX>:/EHsc>)
        target_compile_definitions(${target} PRIVATE _ITERATOR_DEBUG_LEVEL=0)
        set_target_properties(${target} PROPERTIES MSVC_RUNTIME_LIBRARY MultiThreadedDLL)
        target_link_options(${target} PRIVATE /DEBUG)
    else()
        target_compile_options(${target} PRIVATE -g -fno-omit-frame-pointer -ffp-contract=off -fno-fast-math)
        target_link_options(${target} PRIVATE -fuse-ld=lld)
        # Cyngine links libstdc++ statically into the executable.
        get_target_property(_type ${target} TYPE)
        if(_type STREQUAL "EXECUTABLE")
            target_link_options(${target} PRIVATE -static-libstdc++ -static-libgcc)
        endif()
    endif()
    cynpg_apply_cyngine_tier(${target})
endfunction()

# CyNNL, through the import it shares with the libraries built on it (cmake/ImportCyNNL.cmake of
# CyNNL): several of them fit in one build, the version is checked at configure time, and nothing is
# written into the cache of the application.
if(TARGET cynnl::core)
    set(_cynpg_adds_cynnl FALSE)
else()
    set(_cynpg_adds_cynnl TRUE)
endif()
if(CYNPG_USE_INSTALLED_CYNNL)
    if(_cynpg_adds_cynnl)
        find_package(CyNNL ${CYNPG_CYNNL_VERSION} CONFIG REQUIRED)
    endif()
elseif(NOT COMMAND cynnl_import)
    if(NOT EXISTS "${CYNNL_DIR}/cmake/ImportCyNNL.cmake")
        message(FATAL_ERROR "CyNNL ${CYNPG_CYNNL_VERSION} or later is required (not found in '${CYNNL_DIR}'). "
                            "Set -DCYNNL_DIR=/path/to/CyNNL or -DCYNPG_USE_INSTALLED_CYNNL=ON with CMAKE_PREFIX_PATH")
    endif()
    include("${CYNNL_DIR}/cmake/ImportCyNNL.cmake")
endif()
if(CYNPG_CYNGINE_STRICT)
    set(CYNNL_CYNGINE_STRICT ON) # CyNNL compiles its own targets with the same options
endif()
# An installed CyNPG package needs its CyNNL next to it, and cynnl_import() adds CyNNL without its
# install rules. In that case the sources are added here, the same way (variables of this function);
# cynnl_import() then checks them.
function(cynpg_add_installable_cynnl)
    set(CYNNL_ENABLE_VULKAN ${CYNPG_ENABLE_VULKAN})
    set(CYNNL_BUILD_TESTS OFF)
    set(CYNNL_BUILD_BENCHMARKS OFF)
    set(CYNNL_INSTALL ON)
    add_subdirectory("${CYNNL_DIR}" "${CMAKE_BINARY_DIR}/_cynnl")
endfunction()
if(_cynpg_adds_cynnl AND CYNPG_INSTALL AND NOT CYNPG_USE_INSTALLED_CYNNL)
    cynpg_add_installable_cynnl()
endif()
cynnl_import(FOR CyNPG VERSION ${CYNPG_CYNNL_VERSION} VULKAN ${CYNPG_ENABLE_VULKAN})
if(_cynpg_adds_cynnl AND NOT CYNPG_USE_INSTALLED_CYNNL)
    # CyNNL's own tier option is for a standalone CyNNL build: give its targets this build's tier.
    foreach(_t IN ITEMS cynnl_core cynnl_vk cynnl_volk)
        if(TARGET ${_t})
            cynpg_apply_cyngine_tier(${_t})
        endif()
    endforeach()
endif()
# The API level is also checked at compile time with <cynnl/version.hpp> (src/core/session.cpp), for a
# host that compiles the sources itself.

function(cynpg_configure target)
    cynpg_apply_cyngine_strict(${target})
    target_compile_features(${target} PUBLIC cxx_std_20)
    set_target_properties(${target} PROPERTIES CXX_EXTENSIONS OFF)
    if(MSVC)
        target_compile_options(${target} PRIVATE /W4 /permissive- /Zc:__cplusplus
            $<$<BOOL:${CYNPG_WARNINGS_AS_ERRORS}>:/WX>)
        target_compile_definitions(${target} PUBLIC NOMINMAX PRIVATE _CRT_SECURE_NO_WARNINGS)
    else()
        target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic
            $<$<BOOL:${CYNPG_WARNINGS_AS_ERRORS}>:-Werror>)
    endif()
endfunction()

add_library(cynpg_core STATIC src/core/math.cpp src/core/session.cpp src/core/scene.cpp)
add_library(cynpg::core ALIAS cynpg_core)
target_include_directories(cynpg_core PUBLIC "$<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>" "$<INSTALL_INTERFACE:include>")
target_link_libraries(cynpg_core PUBLIC cynnl::core)
set_target_properties(cynpg_core PROPERTIES EXPORT_NAME core DEBUG_POSTFIX d)
cynpg_configure(cynpg_core)

if(CYNPG_ENABLE_VULKAN)
    set(CYNPG_PUBLIC_SLANG_DIR "${PROJECT_SOURCE_DIR}/shaders/public" CACHE PATH "CyNPG public Slang module directory")
    set(CYNPG_SHADER_DIR "${PROJECT_BINARY_DIR}/generated" CACHE INTERNAL "Generated shader header directory")
    option(CYNPG_EMBED_SPIRV "Embed the SPIR-V of CyNPG's compute programs in cynpg_vk" ON)
    set(CYNPG_SPIRV_OUTPUT_DIR "${PROJECT_BINARY_DIR}/spirv" CACHE PATH
        "Directory of the compiled SPIR-V programs of cynpg_vk (<name>.spv)")
    set(CYNPG_TEST_SPIRV_OUTPUT_DIR "${PROJECT_BINARY_DIR}/spirv-tests" CACHE PATH
        "Directory of the compiled SPIR-V programs of the tests and the benchmark (<name>.spv)")
    file(GLOB _cynpg_slang_deps CONFIGURE_DEPENDS "${CYNPG_PUBLIC_SLANG_DIR}/*.slang")
    # Reads a program list (src/vk/programs.inc, tests/vulkan/programs.inc) and compiles every entry
    # with CyNNL's helper (slangc resolution, CyNNL public modules, depfile tracking):
    #   <MACRO>(name, "source", "entry", "profile", "capabilities", "defines"[, "slangc arguments"])
    # -> <spv_dir>/<name>.spv and <hpp_dir>/<name>_spv.hpp (cynpg::shaders::get<Name>Spv()).
    # Sets in the caller's scope: <prefix>_NAMES, <prefix>_SPV_FILES, <prefix>_HEADERS and
    # <prefix>_EMBED_TABLE (the entries of a {name, words} table).
    function(cynpg_add_programs list_file macro source_root spv_dir hpp_dir prefix)
        file(STRINGS "${list_file}" _lines REGEX "^${macro}[(]")
        set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${list_file}")
        file(MAKE_DIRECTORY "${spv_dir}")
        set(_names "")
        set(_files "")
        set(_headers "")
        set(_table "")
        foreach(_line IN LISTS _lines)
            if(NOT _line MATCHES "^${macro}[(]([a-z0-9_]+), \"([^\"]+)\", \"([^\"]+)\", \"([^\"]+)\", \"([^\"]*)\", \"([^\"]*)\"(, \"([^\"]*)\")?[)]$")
                message(FATAL_ERROR "CyNPG: malformed line in ${list_file}: ${_line}")
            endif()
            set(_name "${CMAKE_MATCH_1}")
            set(_src "${CMAKE_MATCH_2}")
            set(_entry "${CMAKE_MATCH_3}")
            set(_profile "${CMAKE_MATCH_4}")
            separate_arguments(_caps UNIX_COMMAND "${CMAKE_MATCH_5}")
            separate_arguments(_defs UNIX_COMMAND "${CMAKE_MATCH_6}")
            separate_arguments(_args UNIX_COMMAND "${CMAKE_MATCH_8}")
            set(_extra "")
            if(_caps)
                list(APPEND _extra CAPABILITIES ${_caps})
            endif()
            if(_defs)
                list(APPEND _extra DEFINES ${_defs})
            endif()
            if(_args)
                list(APPEND _extra EXTRA_ARGS ${_args})
            endif()
            cynnl_add_slang_shader(NAME ${_name} SOURCE "${source_root}/${_src}" ENTRY ${_entry}
                STAGE compute PROFILE ${_profile} ${_extra}
                OUTPUT_DIR "${spv_dir}" OUTPUT_HEADER "${hpp_dir}/${_name}_spv.hpp"
                NAMESPACE cynpg::shaders INCLUDE_DIRS "${CYNPG_PUBLIC_SLANG_DIR}"
                DEPENDS ${_cynpg_slang_deps})
            list(APPEND _names ${_name})
            list(APPEND _files "${spv_dir}/${_name}.spv")
            list(APPEND _headers "${hpp_dir}/${_name}_spv.hpp")
            string(REPLACE "_" ";" _parts "${_name}")
            set(_sym "")
            foreach(_p IN LISTS _parts)
                string(SUBSTRING "${_p}" 0 1 _first)
                string(SUBSTRING "${_p}" 1 -1 _rest)
                string(TOUPPER "${_first}" _first)
                string(APPEND _sym "${_first}${_rest}")
            endforeach()
            string(APPEND _table "    {\"${_name}\", shaders::get${_sym}Spv()},\n")
        endforeach()
        set(${prefix}_NAMES "${_names}" PARENT_SCOPE)
        set(${prefix}_SPV_FILES "${_files}" PARENT_SCOPE)
        set(${prefix}_HEADERS "${_headers}" PARENT_SCOPE)
        set(${prefix}_EMBED_TABLE "${_table}" PARENT_SCOPE)
    endfunction()
    add_subdirectory(src/vk)
endif()
if(CYNPG_BUILD_TESTS)
    enable_testing()
    add_executable(cynpg-tests-cpu tests/cpu/main.cpp)
    target_link_libraries(cynpg-tests-cpu PRIVATE cynpg::core)
    cynpg_configure(cynpg-tests-cpu)
    add_test(NAME cynpg-tests-cpu COMMAND cynpg-tests-cpu)
    # CyNPG in a build shared with other libraries based on CyNNL (configuration only).
    if(PROJECT_IS_TOP_LEVEL AND NOT CYNPG_USE_INSTALLED_CYNNL)
        foreach(_case IN ITEMS import present old)
            add_test(NAME cynpg-cmake-${_case}
                COMMAND "${CMAKE_COMMAND}" --fresh -S "${CMAKE_CURRENT_SOURCE_DIR}/tests/cmake/shared_cynnl"
                        -B "${CMAKE_BINARY_DIR}/cmake-tests/${_case}" -G "${CMAKE_GENERATOR}" "-DCASE=${_case}"
                        "-DCMAKE_MAKE_PROGRAM=${CMAKE_MAKE_PROGRAM}" -DCMAKE_BUILD_TYPE=Release
                        "-DCMAKE_C_COMPILER=${CMAKE_C_COMPILER}" "-DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}"
                        "-DCYNNL_DIR=${CYNNL_DIR}")
            # Outside of a developer shell the compiler cannot run: nothing to learn about CyNPG.
            set_tests_properties(cynpg-cmake-${_case} PROPERTIES
                SKIP_REGULAR_EXPRESSION "is not able to compile a simple test program")
        endforeach()
        set_tests_properties(cynpg-cmake-import cynpg-cmake-present PROPERTIES
            PASS_REGULAR_EXPRESSION "shared CyNNL: ok")
        set_tests_properties(cynpg-cmake-old PROPERTIES
            PASS_REGULAR_EXPRESSION "CyNNL >= 0.4.2 is required")
    endif()
    if(CYNPG_ENABLE_VULKAN)
        add_subdirectory(tests/vulkan)
    endif()
endif()
if(CYNPG_BUILD_BENCHMARKS)
    add_subdirectory(bench)
endif()

# Install / export: find_package(CyNPG 0.2) -> cynpg::core, cynpg::vk
#   include/cynpg/...          public headers
#   lib/                       cynpg_core, cynpg_vk (Debug: *d)
#   lib/cmake/CyNPG/           CyNPGConfig*.cmake, CyNPGTargets*.cmake
#   share/cynpg/slang/         public Slang modules (cynpg, cynpg_coopvec, cynpg_math, cynpg_door)
#   share/cynpg/spirv/         compiled programs of src/vk/programs.inc (<name>.spv)
# With the CyNNL source tree (default), CyNNL is installed into the same prefix.
if(CYNPG_INSTALL)
    include(GNUInstallDirs)
    include(CMakePackageConfigHelpers)
    set(CYNPG_INSTALL_CMAKEDIR "${CMAKE_INSTALL_LIBDIR}/cmake/CyNPG" CACHE STRING
        "Install directory of the CyNPG CMake package (relative to CMAKE_INSTALL_PREFIX)")
    set(CYNPG_INSTALL_SLANGDIR "${CMAKE_INSTALL_DATADIR}/cynpg/slang" CACHE STRING
        "Install directory of the public Slang modules (relative to CMAKE_INSTALL_PREFIX)")
    set(CYNPG_INSTALL_SPIRVDIR "${CMAKE_INSTALL_DATADIR}/cynpg/spirv" CACHE STRING
        "Install directory of the compiled SPIR-V programs (relative to CMAKE_INSTALL_PREFIX)")
    set(_cynpg_install_targets cynpg_core)
    set(_cynpg_cfg_vulkan FALSE)
    if(TARGET cynpg_vk)
        set(_cynpg_cfg_vulkan TRUE)
        list(APPEND _cynpg_install_targets cynpg_vk)
    endif()
    install(TARGETS ${_cynpg_install_targets}
        EXPORT CyNPGTargets
        ARCHIVE DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        LIBRARY DESTINATION "${CMAKE_INSTALL_LIBDIR}"
        RUNTIME DESTINATION "${CMAKE_INSTALL_BINDIR}")
    set(_cynpg_header_excludes "")
    if(NOT _cynpg_cfg_vulkan)
        set(_cynpg_header_excludes PATTERN "vk" EXCLUDE)
    endif()
    install(DIRECTORY include/cynpg DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
        FILES_MATCHING PATTERN "*.hpp" ${_cynpg_header_excludes})
    install(DIRECTORY shaders/public/ DESTINATION "${CYNPG_INSTALL_SLANGDIR}"
        FILES_MATCHING PATTERN "*.slang")
    if(_cynpg_cfg_vulkan)
        # The compiled programs, for a host that loads them (CYNPG_EMBED_SPIRV=OFF or its own
        # shader pipeline): SpirvLibrary::loadDirectory(<prefix>/share/cynpg/spirv).
        install(FILES ${CYNPG_SPIRV_FILES} DESTINATION "${CYNPG_INSTALL_SPIRVDIR}")
    endif()
    install(FILES LICENSE DESTINATION "${CMAKE_INSTALL_DATADIR}/cynpg/licenses" RENAME CyNPG-LICENSE)
    install(EXPORT CyNPGTargets NAMESPACE cynpg:: FILE CyNPGTargets.cmake
        DESTINATION "${CYNPG_INSTALL_CMAKEDIR}")
    configure_package_config_file(cmake/CyNPGConfig.cmake.in
        "${PROJECT_BINARY_DIR}/CyNPGConfig.cmake"
        INSTALL_DESTINATION "${CYNPG_INSTALL_CMAKEDIR}"
        PATH_VARS CYNPG_INSTALL_SLANGDIR CYNPG_INSTALL_SPIRVDIR)
    write_basic_package_version_file("${PROJECT_BINARY_DIR}/CyNPGConfigVersion.cmake"
        VERSION ${PROJECT_VERSION} COMPATIBILITY SameMinorVersion)
    install(FILES "${PROJECT_BINARY_DIR}/CyNPGConfig.cmake"
        "${PROJECT_BINARY_DIR}/CyNPGConfigVersion.cmake"
        DESTINATION "${CYNPG_INSTALL_CMAKEDIR}")
endif()

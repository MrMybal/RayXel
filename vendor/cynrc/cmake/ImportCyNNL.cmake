# Imports CyNNL >= 0.4 (cynnl::core, cynnl::vk, cynnl_add_slang_shader()).
#
#   - Default: add_subdirectory(${CYNNL_DIR}) (sibling checkout ../CyNNL). CyNNL supports being a
#     subproject in both CPU and Vulkan modes (since 0.3), and also provides cynnl::vk_headless (used by the
#     Vulkan tests and benchmarks).
#   - CYNRC_USE_INSTALLED_CYNNL=ON: find_package(CyNNL 0.4 CONFIG REQUIRED) on an installed package
#     (point CMAKE_PREFIX_PATH or CyNNL_DIR at it).

option(CYNRC_USE_INSTALLED_CYNNL "Use an installed CyNNL package (find_package) instead of add_subdirectory" OFF)
set(CYNNL_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../CyNNL" CACHE PATH "Path to the CyNNL source tree (add_subdirectory mode)")

if(TARGET cynnl::core)
    # Provided by RayXel.
elseif(CYNRC_USE_INSTALLED_CYNNL)
    find_package(CyNNL 0.4 CONFIG REQUIRED)
    message(STATUS "CyNRC: using installed CyNNL ${CyNNL_VERSION}")
else()
    get_filename_component(CYNNL_DIR_ABS "${CYNNL_DIR}" ABSOLUTE)
    if(NOT EXISTS "${CYNNL_DIR_ABS}/CMakeLists.txt")
        message(FATAL_ERROR "CyNRC: CyNNL not found at '${CYNNL_DIR_ABS}'. Pass -DCYNNL_DIR=/path/to/CyNNL "
                            "or -DCYNRC_USE_INSTALLED_CYNNL=ON.")
    endif()

    file(STRINGS "${CYNNL_DIR_ABS}/CMakeLists.txt" _cynnl_version_line REGEX "^[ \t]*VERSION[ \t]+[0-9]+\\.[0-9]+")
    string(REGEX MATCH "[0-9]+\\.[0-9]+\\.[0-9]+" _cynnl_version "${_cynnl_version_line}")
    if(_cynnl_version VERSION_LESS 0.4.0)
        message(FATAL_ERROR "CyNRC: CyNNL >= 0.4.0 is required (found '${_cynnl_version}' in ${CYNNL_DIR_ABS}).")
    endif()
    message(STATUS "CyNRC: using CyNNL ${_cynnl_version} from ${CYNNL_DIR_ABS}")

    set(CYNNL_ENABLE_VULKAN ${CYNRC_ENABLE_VULKAN} CACHE BOOL "" FORCE)
    set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(CYNNL_INSTALL OFF CACHE BOOL "" FORCE)
    # Cyngine conditions (CYNRC_CYNGINE_STRICT) apply to CyNNL's targets too; the tier's optimisation and
    # definitions come from the global per-configuration flags CyNRC sets (see CMakeLists.txt).
    if(CYNRC_CYNGINE_STRICT)
        set(CYNNL_CYNGINE_STRICT ON CACHE BOOL "" FORCE)
    endif()
    add_subdirectory("${CYNNL_DIR_ABS}" "${CMAKE_BINARY_DIR}/_cynnl" EXCLUDE_FROM_ALL)
endif()

if(CYNRC_ENABLE_VULKAN AND NOT TARGET cynnl::vk)
    message(FATAL_ERROR "CyNRC: CYNRC_ENABLE_VULKAN=ON but the CyNNL package has no cynnl::vk target "
                        "(CyNNL built with CYNNL_ENABLE_VULKAN=OFF).")
endif()

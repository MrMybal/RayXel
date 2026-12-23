cmake_minimum_required(VERSION 3.24)
project(CyTexyr VERSION 0.1.2 LANGUAGES C CXX)

if(CMAKE_GENERATOR_PLATFORM STREQUAL "ARM64EC" OR CMAKE_CXX_COMPILER_ARCHITECTURE_ID STREQUAL "ARM64EC")
    message(FATAL_ERROR "ARM64EC needs a separate CyTexyr ABI/dispatch implementation")
endif()

include(GNUInstallDirs)
include(CMakePackageConfigHelpers)
include(cmake/SimdTargets.cmake)

option(CYTEXYR_BUILD_TESTS "Build CyTexyr contract and regression tests" OFF)
option(CYTEXYR_BUILD_MEASUREMENTS "Build CyTexyr benchmark measurements" OFF)
option(CYTEXYR_BUILD_CLI "Build cytexyr_cli command-line tool" ON)
option(CYTEXYR_BUILD_EXAMPLES "Build CyTexyr example executables" OFF)
option(CYTEXYR_ENABLE_SIMD "Build architecture-specific SIMD kernels" ON)
option(CYTEXYR_ENABLE_AVX512 "Build optional x64 AVX-512 kernels" ON)
option(CYTEXYR_ENABLE_SVE "Build optional ARM64 Linux/Android scalable SVE kernels" ON)
option(CYTEXYR_ENABLE_ASTC "Build the optional ASTC encoder backend (vendored astc-encoder, Apache-2.0)" OFF)
option(CYTEXYR_SANITIZE_ADDRESS "Enable AddressSanitizer/UBSan for validation builds" OFF)
option(CYTEXYR_TRACE "Instrument CyTexyr with the shared CyInsightLib runtime" OFF)
include(cmake/Tracing.cmake)

function(cytexyr_apply_strict_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /fp:strict /utf-8 /Zc:__cplusplus)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic -ffp-contract=off)
    endif()
endfunction()

function(cytexyr_apply_sanitizer target_name)
    if(CYTEXYR_SANITIZE_ADDRESS AND TARGET ${target_name})
        if(MSVC)
            target_compile_options(${target_name} PRIVATE /fsanitize=address /Zi)
            target_link_options(${target_name} PRIVATE /DEBUG /INCREMENTAL:NO)
        else()
            target_compile_options(${target_name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer)
            target_link_options(${target_name} PRIVATE -fsanitize=address,undefined)
        endif()
    endif()
endfunction()

function(cytexyr_common_properties target_name export_name)
    set_target_properties(${target_name} PROPERTIES
        EXPORT_NAME ${export_name}
        DEBUG_POSTFIX "d"
        CXX_EXTENSIONS OFF
        POSITION_INDEPENDENT_CODE ON
    )
    target_compile_features(${target_name} PUBLIC cxx_std_20)
    cytexyr_instrument(${target_name})
endfunction()

# Vendored third-party sources are compiled quietly with their own options; they never leak
# into CyTexyr::Runtime.
function(cytexyr_quiet_sources)
    if(MSVC)
        set_source_files_properties(${ARGN} PROPERTIES COMPILE_OPTIONS "/W0;/fp:precise")
    else()
        set_source_files_properties(${ARGN} PROPERTIES COMPILE_OPTIONS "-w")
    endif()
endfunction()

# ---------------------------------------------------------------------------
# CyTexyr::Runtime - zero third-party dependency (STL C++20 only)
# ---------------------------------------------------------------------------
add_library(CyTexyrRuntime STATIC
    src/core/Cpu.cpp
    src/core/Hash.cpp
    src/core/JobSystem.cpp
    src/core/Names.cpp
    src/runtime/CytexReader.cpp
    src/runtime/Ktx2DdsReader.cpp
    src/runtime/MipStreamer.cpp
    src/runtime/ReadSource.cpp
    src/runtime/SvtPageTable.cpp
)
add_library(CyTexyr::Runtime ALIAS CyTexyrRuntime)
cytexyr_common_properties(CyTexyrRuntime Runtime)
target_include_directories(CyTexyrRuntime
    PUBLIC
        $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
        $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/src
)
find_package(Threads REQUIRED)
target_link_libraries(CyTexyrRuntime PUBLIC Threads::Threads)
cytexyr_configure_simd(CyTexyrRuntime)
cytexyr_apply_strict_warnings(CyTexyrRuntime)
cytexyr_apply_sanitizer(CyTexyrRuntime)

# ---------------------------------------------------------------------------
# CyTexyr::ImageIo - image files (stb, tinyexr, miniz vendored, private)
# ---------------------------------------------------------------------------
set(CYTEXYR_IMAGEIO_THIRD_PARTY_SOURCES
    src/imageio/ThirdPartyImpl.cpp
    third_party/miniz/miniz.c
    third_party/miniz/miniz_tdef.c
    third_party/miniz/miniz_tinfl.c
)
cytexyr_quiet_sources(${CYTEXYR_IMAGEIO_THIRD_PARTY_SOURCES})
add_library(CyTexyrImageIo STATIC
    src/imageio/ContainerWriter.cpp
    src/imageio/Image.cpp
    src/imageio/ImageCodec.cpp
    ${CYTEXYR_IMAGEIO_THIRD_PARTY_SOURCES}
)
add_library(CyTexyr::ImageIo ALIAS CyTexyrImageIo)
cytexyr_common_properties(CyTexyrImageIo ImageIo)
target_link_libraries(CyTexyrImageIo PUBLIC CyTexyr::Runtime)
target_include_directories(CyTexyrImageIo PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(CyTexyrImageIo SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/tinyexr
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/miniz
)
target_compile_definitions(CyTexyrImageIo PRIVATE
    MINIZ_NO_ARCHIVE_APIS MINIZ_NO_STDIO MINIZ_NO_TIME
    $<$<C_COMPILER_ID:MSVC>:_CRT_SECURE_NO_WARNINGS>
)
cytexyr_apply_strict_warnings(CyTexyrImageIo)
cytexyr_apply_sanitizer(CyTexyrImageIo)

# ---------------------------------------------------------------------------
# CyTexyr::Cook - color pipeline, mips, block encoders, .cytex / KTX2 writers
# ---------------------------------------------------------------------------
set(CYTEXYR_COOK_THIRD_PARTY_SOURCES
    src/cook/CookThirdPartyImpl.cpp
    third_party/bc7enc_rdo/bc7enc.cpp
    third_party/bc7enc_rdo/rgbcx.cpp
)
if(CYTEXYR_ENABLE_ASTC)
    file(GLOB CYTEXYR_ASTCENC_SOURCES CONFIGURE_DEPENDS
        ${CMAKE_CURRENT_SOURCE_DIR}/third_party/astcenc/Source/astcenc_*.cpp)
    list(APPEND CYTEXYR_COOK_THIRD_PARTY_SOURCES ${CYTEXYR_ASTCENC_SOURCES})
endif()
cytexyr_quiet_sources(${CYTEXYR_COOK_THIRD_PARTY_SOURCES})
add_library(CyTexyrCook STATIC
    src/cook/Bc6hEncoder.cpp
    src/cook/BlockEncoder.cpp
    src/cook/CytexWriter.cpp
    src/cook/SvtBaker.cpp
    src/cook/TextureCooker.cpp
    src/process/ChannelPacker.cpp
    src/process/ColorSpace.cpp
    src/process/CubemapTools.cpp
    src/process/MipGenerator.cpp
    ${CYTEXYR_COOK_THIRD_PARTY_SOURCES}
)
add_library(CyTexyr::Cook ALIAS CyTexyrCook)
cytexyr_common_properties(CyTexyrCook Cook)
target_link_libraries(CyTexyrCook PUBLIC CyTexyr::ImageIo)
target_include_directories(CyTexyrCook PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
target_include_directories(CyTexyrCook SYSTEM PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/bc7enc_rdo
    ${CMAKE_CURRENT_SOURCE_DIR}/third_party/bcdec
)
if(CYTEXYR_ENABLE_ASTC)
    target_include_directories(CyTexyrCook SYSTEM PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/third_party/astcenc/Source)
    # Portable scalar ISA (no -march flags): deterministic and runs on every CPU.
    target_compile_definitions(CyTexyrCook PRIVATE
        CYTEXYR_HAS_ASTC=1
        ASTCENC_NEON=0 ASTCENC_SVE=0 ASTCENC_SSE=0 ASTCENC_AVX=0 ASTCENC_POPCNT=0 ASTCENC_F16C=0)
    target_compile_definitions(CyTexyrCook PUBLIC CYTEXYR_WITH_ASTC=1)
else()
    target_compile_definitions(CyTexyrCook PRIVATE CYTEXYR_HAS_ASTC=0)
    target_compile_definitions(CyTexyrCook PUBLIC CYTEXYR_WITH_ASTC=0)
endif()
cytexyr_apply_strict_warnings(CyTexyrCook)
cytexyr_apply_sanitizer(CyTexyrCook)

# ---------------------------------------------------------------------------
# cytexyr_cli - optional command-line tool
# ---------------------------------------------------------------------------
if(CYTEXYR_BUILD_CLI)
    add_executable(cytexyr_cli cli/main.cpp)
    target_link_libraries(cytexyr_cli PRIVATE CyTexyrCook)
    target_include_directories(cytexyr_cli PRIVATE src)
    cytexyr_instrument(cytexyr_cli)
    cytexyr_apply_strict_warnings(cytexyr_cli)
    cytexyr_apply_sanitizer(cytexyr_cli)
    install(TARGETS cytexyr_cli RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR})
    cytexyr_deploy_trace_runtime(cytexyr_cli)
endif()

# ---------------------------------------------------------------------------
# CyTexyr::CyTexyr - umbrella interface target
# ---------------------------------------------------------------------------
add_library(CyTexyr INTERFACE)
add_library(CyTexyr::CyTexyr ALIAS CyTexyr)
target_link_libraries(CyTexyr INTERFACE CyTexyr::Runtime CyTexyr::ImageIo CyTexyr::Cook)

# ---------------------------------------------------------------------------
# Install & package export
# ---------------------------------------------------------------------------
set(CYTEXYR_EXPORT_TARGETS CyTexyrRuntime CyTexyrImageIo CyTexyrCook CyTexyr)

install(TARGETS ${CYTEXYR_EXPORT_TARGETS}
    EXPORT CyTexyrTargets
    ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
    LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)
install(DIRECTORY include/ DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
install(DIRECTORY shaders/ DESTINATION ${CMAKE_INSTALL_DATADIR}/CyTexyr/shaders)
install(EXPORT CyTexyrTargets
    NAMESPACE CyTexyr::
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CyTexyr
)
configure_package_config_file(
    cmake/CyTexyrConfig.cmake.in
    ${CMAKE_CURRENT_BINARY_DIR}/CyTexyrConfig.cmake
    INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CyTexyr
    PATH_VARS CMAKE_INSTALL_INCLUDEDIR CMAKE_INSTALL_DATADIR
)
write_basic_package_version_file(
    ${CMAKE_CURRENT_BINARY_DIR}/CyTexyrConfigVersion.cmake
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMinorVersion
)
install(FILES
    ${CMAKE_CURRENT_BINARY_DIR}/CyTexyrConfig.cmake
    ${CMAKE_CURRENT_BINARY_DIR}/CyTexyrConfigVersion.cmake
    DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/CyTexyr
)
install(DIRECTORY third_party/licenses/ DESTINATION ${CMAKE_INSTALL_DATADIR}/CyTexyr/licenses)
install(FILES LICENSE README.md README.fr.md VERSION.md VERSION.fr.md third_party/manifest.json
    DESTINATION ${CMAKE_INSTALL_DATADIR}/CyTexyr
)
install(DIRECTORY docs/ DESTINATION ${CMAKE_INSTALL_DATADIR}/CyTexyr/docs FILES_MATCHING PATTERN "*.md")
install(DIRECTORY Documentation/ DESTINATION ${CMAKE_INSTALL_DATADIR}/CyTexyr/Documentation OPTIONAL)

# ---------------------------------------------------------------------------
# Validation tests (opt-in)
# ---------------------------------------------------------------------------
if(CYTEXYR_BUILD_TESTS)
    enable_testing()
    add_executable(cytexyr_trace_disabled tests/TraceDisabled.cpp)
    target_compile_features(cytexyr_trace_disabled PRIVATE cxx_std_20)
    target_include_directories(cytexyr_trace_disabled PRIVATE src)
    target_compile_definitions(cytexyr_trace_disabled PRIVATE CYTEXYR_TRACE=0)
    cytexyr_apply_strict_warnings(cytexyr_trace_disabled)
    add_test(NAME cytexyr_trace_disabled COMMAND cytexyr_trace_disabled)
    # Without CYTEXYR_TRACE, the trace follows CYINSIGHTLIB_ENABLED (how a host build compiles us).
    add_executable(cytexyr_trace_follows_insight tests/TraceDisabled.cpp)
    target_compile_features(cytexyr_trace_follows_insight PRIVATE cxx_std_20)
    target_include_directories(cytexyr_trace_follows_insight PRIVATE src)
    target_compile_definitions(cytexyr_trace_follows_insight PRIVATE CYINSIGHTLIB_ENABLED=0)
    cytexyr_apply_strict_warnings(cytexyr_trace_follows_insight)
    add_test(NAME cytexyr_trace_follows_insight COMMAND cytexyr_trace_follows_insight)

    function(cytexyr_add_test test_name test_source)
        add_executable(${test_name} ${test_source})
        target_link_libraries(${test_name} PRIVATE CyTexyr::CyTexyr)
        target_include_directories(${test_name} PRIVATE src tests)
        cytexyr_apply_strict_warnings(${test_name})
        cytexyr_apply_sanitizer(${test_name})
        cytexyr_deploy_trace_runtime(${test_name})
        add_test(NAME ${test_name} COMMAND ${test_name})
    endfunction()

    cytexyr_add_test(cytexyr_contracts tests/Contracts.cpp)
    cytexyr_add_test(cytexyr_imageio_color_regression tests/ImageIoAndColorRegression.cpp)
    cytexyr_add_test(cytexyr_mipmap_toksvig_regression tests/MipmapAndToksvigRegression.cpp)
    cytexyr_add_test(cytexyr_block_encode_quality_regression tests/BlockEncodeQualityRegression.cpp)
    cytexyr_add_test(cytexyr_streaming_svt_regression tests/StreamingAndSvtRegression.cpp)
    # The SIMD backends must not share a kernel instance: read their objects' symbol tables.
    if(CMAKE_NM)
        add_test(NAME cytexyr_simd_linkage
            COMMAND ${CMAKE_COMMAND} -DNM=${CMAKE_NM}
                    "-DOBJECTS=$<JOIN:$<TARGET_OBJECTS:CyTexyrRuntime>,|>"
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/SimdLinkage.cmake)
    else()
        message(STATUS "CyTexyr: no nm tool (CMAKE_NM), cytexyr_simd_linkage is not built")
    endif()
    if(CYTEXYR_TRACE)
        cytexyr_add_test(cytexyr_trace_integration tests/TraceIntegration.cpp)
        target_link_libraries(cytexyr_trace_integration PRIVATE CyInsightLib::CyInsightLib CyInsightLib::Trace)
    endif()
    if(CYTEXYR_BUILD_CLI)
        add_test(NAME cytexyr_cli_smoke
            COMMAND ${CMAKE_COMMAND} -DCLI=$<TARGET_FILE:cytexyr_cli> -DWORK=${CMAKE_CURRENT_BINARY_DIR}/cli_smoke -DTRACE=${CYTEXYR_TRACE}
                    "-DTRACE_READER=$<TARGET_FILE:$<IF:$<BOOL:${CYTEXYR_TRACE}>,cytexyr_trace_integration,cytexyr_trace_disabled>>"
                    -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/CliSmoke.cmake)
    endif()
endif()

# ---------------------------------------------------------------------------
# Reproducible benchmarks (opt-in)
# ---------------------------------------------------------------------------
if(CYTEXYR_BUILD_MEASUREMENTS)
    add_executable(cytexyr_measurements tests/Measurements.cpp)
    target_link_libraries(cytexyr_measurements PRIVATE CyTexyr::CyTexyr)
    cytexyr_apply_strict_warnings(cytexyr_measurements)
    cytexyr_apply_sanitizer(cytexyr_measurements)
    cytexyr_deploy_trace_runtime(cytexyr_measurements)
endif()

# ---------------------------------------------------------------------------
# Examples (opt-in)
# ---------------------------------------------------------------------------
if(CYTEXYR_BUILD_EXAMPLES)
    foreach(ex_name IN ITEMS
        LoadAndInspectImage
        CookPbrTextureSetOrmBc7
        HdriToCubemapBc6h
        SvtStreamingSimulation)
        add_executable(cytexyr_example_${ex_name} examples/${ex_name}.cpp)
        target_link_libraries(cytexyr_example_${ex_name} PRIVATE CyTexyr::CyTexyr)
        cytexyr_apply_strict_warnings(cytexyr_example_${ex_name})
        cytexyr_apply_sanitizer(cytexyr_example_${ex_name})
        cytexyr_deploy_trace_runtime(cytexyr_example_${ex_name})
        if(CYTEXYR_BUILD_TESTS)
            add_test(NAME cytexyr_example_${ex_name} COMMAND cytexyr_example_${ex_name})
        endif()
    endforeach()
endif()

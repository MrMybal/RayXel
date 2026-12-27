cmake_minimum_required(VERSION 3.24)
project(RayXel VERSION 0.2.0 LANGUAGES C CXX)

include(GNUInstallDirs)
include(CTest)

option(RAYXEL_BUILD_CLI "Build rayxel_cli headless batch renderer" ON)
option(RAYXEL_BUILD_SANDBOX "Build rayxel_sandbox interactive viewer" ON)
option(RAYXEL_BUILD_TESTS "Build RayXel unit and headless GPU regression tests" ON)
option(RAYXEL_ENABLE_VALIDATION "Enable Vulkan Validation Layers by default" ON)
option(RAYXEL_BUILD_CYNNL "Build vendored CyNNL 0.4 neural runtime (Jalon 2 ready)" ON)
option(RAYXEL_ENABLE_OIDN "Enable Open Image Denoise for final frames" ${WIN32})
option(RAYXEL_RUNTIME_SLANGC "Allow runtime slangc invocation in ShaderSystem" OFF)

option(RAYXEL_DISTRIBUTION "Resolve packaged assets without embedding checkout paths" OFF)

include(cmake/SlangShaders.cmake)

# ---------------------------------------------------------------------------
# Shared Vulkan-Headers & volk targets (shared by RayXelRhi AND CyNNL!)
# ---------------------------------------------------------------------------
add_library(RayXelVulkanHeaders INTERFACE)
add_library(Vulkan::Headers ALIAS RayXelVulkanHeaders)
target_include_directories(RayXelVulkanHeaders SYSTEM INTERFACE
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/third_party/vulkan-headers/include"
)
target_compile_definitions(RayXelVulkanHeaders INTERFACE
    VK_NO_PROTOTYPES
    $<$<PLATFORM_ID:Windows>:VK_USE_PLATFORM_WIN32_KHR>
    $<$<PLATFORM_ID:Android>:VK_USE_PLATFORM_ANDROID_KHR>
)

add_library(RayXelVolk STATIC
    vendor/third_party/volk/volk.c
)
add_library(volk::volk ALIAS RayXelVolk)
set_target_properties(RayXelVolk PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(RayXelVolk SYSTEM PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/third_party/volk"
)
target_link_libraries(RayXelVolk PUBLIC Vulkan::Headers)
if(MSVC)
    set_source_files_properties(vendor/third_party/volk/volk.c PROPERTIES COMPILE_OPTIONS "/W0")
else()
    set_source_files_properties(vendor/third_party/volk/volk.c PROPERTIES COMPILE_OPTIONS "-w")
endif()

# ---------------------------------------------------------------------------
# Vendored Cyngine foundation & neural runtime (100% autonomous copies)
# ---------------------------------------------------------------------------
set(CYSOKL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYSOKL_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CYSOKL_BUILD_MEASUREMENTS OFF CACHE BOOL "" FORCE)
set(CYSOKL_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(vendor/cysokl EXCLUDE_FROM_ALL)

set(CYSKALYR_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYSKALYR_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CYSKALYR_BUILD_MEASUREMENTS OFF CACHE BOOL "" FORCE)
set(CYSKALYR_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(vendor/cyskalyr EXCLUDE_FROM_ALL)

set(CYTEXYR_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(CYTEXYR_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(CYTEXYR_INSTALL OFF CACHE BOOL "" FORCE)
add_subdirectory(vendor/cytexyr EXCLUDE_FROM_ALL)

if(RAYXEL_BUILD_CYNNL)
    set(CYNNL_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
    set(CYNNL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNNL_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(CYNNL_INSTALL OFF CACHE BOOL "" FORCE)
    add_subdirectory(vendor/cynnl EXCLUDE_FROM_ALL)
    add_subdirectory(vendor/cyndof EXCLUDE_FROM_ALL)
    foreach(model IN ITEMS rt.cnd pt.cnd)
        configure_file("models/${model}" "models/${model}" COPYONLY)
    endforeach()

    set(CYNDL_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
    set(CYNDL_EMBED_SPIRV ON CACHE BOOL "" FORCE)
    set(CYNDL_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(CYNDL_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    add_subdirectory(vendor/cyndl EXCLUDE_FROM_ALL)
    if(RAYXEL_DISTRIBUTION)
        # CyNDL uses embedded kernels. Keep its optional disk fallback relative.
        get_target_property(_cyndl_defs cyndl_vk COMPILE_DEFINITIONS)
        list(FILTER _cyndl_defs EXCLUDE REGEX "^CYNDL_BIN_DIR=")
        set_property(TARGET cyndl_vk PROPERTY COMPILE_DEFINITIONS "${_cyndl_defs}")
        target_compile_definitions(cyndl_vk PRIVATE CYNDL_BIN_DIR="shaders/cyndl")
    endif()

    set(CYNRC_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
    set(CYNRC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNRC_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    add_subdirectory(vendor/cynrc EXCLUDE_FROM_ALL)

    set(CYNPG_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
    set(CYNPG_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNPG_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(CYNPG_INSTALL OFF CACHE BOOL "" FORCE)
    add_subdirectory(vendor/cynpg EXCLUDE_FROM_ALL)

    set(CYNVC_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
    set(CYNVC_EMBED_SPIRV ON CACHE BOOL "" FORCE)
    set(CYNVC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNVC_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    add_subdirectory(vendor/cynvc EXCLUDE_FROM_ALL)

    set(CYNCC_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
    set(CYNCC_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNCC_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    add_subdirectory(vendor/cyncc EXCLUDE_FROM_ALL)

    set(CYBSSRDF_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
    set(CYBSSRDF_EMBED_SPIRV ON CACHE BOOL "" FORCE)
    set(CYBSSRDF_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYBSSRDF_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(CYBSSRDF_BUILD_CLI ON CACHE BOOL "" FORCE) # cybssrdf-bake, built on demand only
    add_subdirectory(vendor/cybssrdf EXCLUDE_FROM_ALL)

    set(CYNKP_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
    set(CYNKP_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNKP_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(CYNKP_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    add_subdirectory(vendor/cynkp EXCLUDE_FROM_ALL)
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        target_compile_options(cynkp_vk PRIVATE -Wno-missing-field-initializers)
    endif()

    set(CY3DGNE_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
    set(CY3DGNE_EMBED_SPIRV ON CACHE BOOL "" FORCE)
    set(CY3DGNE_BUILD_TRAIN OFF CACHE BOOL "" FORCE)
    set(CY3DGNE_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CY3DGNE_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    add_subdirectory(vendor/cy3dgne EXCLUDE_FROM_ALL)

    set(CYNFI_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
    set(CYNFI_EMBED_SPIRV ON CACHE BOOL "" FORCE)
    set(CYNFI_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNFI_BUILD_BENCHMARKS OFF CACHE BOOL "" FORCE)
    set(CYNFI_BUILD_CLI OFF CACHE BOOL "" FORCE)
    add_subdirectory(vendor/cynfi EXCLUDE_FROM_ALL)

    set(CYNM_ENABLE_VULKAN ON CACHE BOOL "" FORCE)
    set(CYNM_EMBED_SPIRV ON CACHE BOOL "" FORCE)
    set(CYNM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(CYNM_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(CYNM_INSTALL OFF CACHE BOOL "" FORCE)
    add_subdirectory(vendor/cynm EXCLUDE_FROM_ALL)
endif()

function(rayxel_apply_warnings target_name)
    if(MSVC)
        target_compile_options(${target_name} PRIVATE /W4 /permissive- /utf-8)
    else()
        target_compile_options(${target_name} PRIVATE -Wall -Wextra -Wpedantic)
    endif()
endfunction()

# ---------------------------------------------------------------------------
# RayXel::Rhi — Vulkan 1.3/1.4 Backend, Bindless Heap, Swapchain, ShaderSystem
# ---------------------------------------------------------------------------
set_source_files_properties(src/rhi/vulkan/VulkanVma.cpp PROPERTIES
    COMPILE_OPTIONS "$<IF:$<BOOL:${MSVC}>,/W0,-w>"
)

add_library(RayXelRhi STATIC
    src/rhi/vulkan/VulkanVma.cpp
    src/rhi/vulkan/VulkanBindlessHeap.cpp
    src/rhi/vulkan/VulkanCommandList.cpp
    src/rhi/vulkan/VulkanSwapchain.cpp
    src/rhi/vulkan/VulkanDevice.cpp
    src/rhi/vulkan/VulkanFeatureChain.cpp
    src/interop/VulkanInterop.cpp
    src/shader/ShaderSystem.cpp
    src/core/Log.cpp
)
add_library(RayXel::Rhi ALIAS RayXelRhi)
set_target_properties(RayXelRhi PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_compile_features(RayXelRhi PUBLIC cxx_std_20)
target_include_directories(RayXelRhi
    PUBLIC
        "${CMAKE_CURRENT_SOURCE_DIR}/include"
    PRIVATE
        "${CMAKE_CURRENT_SOURCE_DIR}/src"
)
target_include_directories(RayXelRhi SYSTEM PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/third_party/vma/include"
)
target_link_libraries(RayXelRhi PUBLIC volk::volk Vulkan::Headers)
target_compile_definitions(RayXelRhi PRIVATE
    RAYXEL_HAS_SLANG_RUNTIME=0
    RAYXEL_RUNTIME_SLANGC=$<BOOL:${RAYXEL_RUNTIME_SLANGC}>
)
if(UNIX AND NOT APPLE AND NOT ANDROID)
    target_link_libraries(RayXelRhi PRIVATE dl)
endif()
rayxel_apply_warnings(RayXelRhi)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR NOT MSVC)
    target_compile_options(RayXelRhi PRIVATE -Wno-missing-field-initializers)
endif()

# ---------------------------------------------------------------------------
# RayXel::RenderGraph — Declarative Frame Graph, Sync2 Barriers, GpuProfiler
# ---------------------------------------------------------------------------
add_library(RayXelRenderGraph STATIC
    src/graph/GpuProfiler.cpp
    src/graph/RenderGraph.cpp
)
add_library(RayXel::RenderGraph ALIAS RayXelRenderGraph)
set_target_properties(RayXelRenderGraph PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_compile_features(RayXelRenderGraph PUBLIC cxx_std_20)
target_link_libraries(RayXelRenderGraph PUBLIC RayXel::Rhi)
target_include_directories(RayXelRenderGraph PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
rayxel_apply_warnings(RayXelRenderGraph)

# ---------------------------------------------------------------------------
# RayXel::Core — Production Scene, Wavefront Path Tracer, AOVs, C ABI
# ---------------------------------------------------------------------------
add_library(RayXelCore STATIC
    src/scene/Camera.cpp
    src/scene/Scene.cpp
    src/scene/SkySampling.cpp
    src/scene/BuiltinScenes.cpp
    src/io/ExrWriter.cpp
    src/neural/NeuralHub.cpp
    src/render/RenderSession.cpp
    src/render/OidnDenoiser.cpp
    src/render/RenderMode.cpp
    src/api/CApi.cpp
)
add_library(RayXel::Core ALIAS RayXelCore)
set_target_properties(RayXelCore PROPERTIES CXX_EXTENSIONS OFF POSITION_INDEPENDENT_CODE ON)
target_compile_features(RayXelCore PUBLIC cxx_std_20)
target_link_libraries(RayXelCore PUBLIC RayXel::RenderGraph CySokl::CySokl CySkalyr::CySkalyr)
if(RAYXEL_BUILD_CYNNL)
    target_link_libraries(RayXelCore PRIVATE
        cyndof::core cynnl::vk cynrc::vk cynpg::vk cynvc::vk cyncc::vk cybssrdf::vk cybssrdf::bake
        cynkp::vk cy3dgne::vk cynfi::vk cyndl::vk cynm::vk
    )
endif()
if(RAYXEL_ENABLE_OIDN)
    if(WIN32)
        set(_oidn_root "${CMAKE_CURRENT_SOURCE_DIR}/vendor/oidn")
        find_package(OpenImageDenoise 2.5.1 EXACT CONFIG REQUIRED
                     PATHS "${_oidn_root}/lib/cmake/OpenImageDenoise-2.5.1" NO_DEFAULT_PATH)
        # All three programs share one runtime directory. Stage the DLLs and
        # license notices once, including device modules loaded dynamically.
        file(GLOB _oidn_dlls CONFIGURE_DEPENDS "${_oidn_root}/bin/*.dll")
        file(GLOB _oidn_notices CONFIGURE_DEPENDS "${_oidn_root}/doc/*.txt")
        set(_oidn_dir "${CMAKE_CURRENT_BINARY_DIR}")
        if(CMAKE_CONFIGURATION_TYPES)
            string(APPEND _oidn_dir "/$<CONFIG>")
        endif()
        add_custom_target(RayXelOidnRuntime
            COMMAND ${CMAKE_COMMAND} -E make_directory "${_oidn_dir}/licenses/oidn"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_oidn_dlls} "${_oidn_dir}"
            COMMAND ${CMAKE_COMMAND} -E copy_if_different ${_oidn_notices} "${_oidn_dir}/licenses/oidn"
            VERBATIM)
        add_dependencies(RayXelCore RayXelOidnRuntime)
    else()
        find_package(OpenImageDenoise 2 CONFIG REQUIRED)
    endif()
    target_link_libraries(RayXelCore PRIVATE OpenImageDenoise)
    target_compile_definitions(RayXelCore PRIVATE RAYXEL_HAS_OIDN=1)
endif()
if(RAYXEL_DISTRIBUTION)
    target_compile_definitions(RayXelCore PUBLIC RAYXEL_DISTRIBUTION=1)
    file(COPY models DESTINATION "${CMAKE_CURRENT_BINARY_DIR}")
else()
    target_compile_definitions(RayXelCore PRIVATE RAYXEL_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models")
endif()
target_include_directories(RayXelCore PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src")
rayxel_apply_warnings(RayXelCore)
if(CMAKE_CXX_COMPILER_ID MATCHES "Clang" OR NOT MSVC)
    target_compile_options(RayXelCore PRIVATE -Wno-missing-field-initializers)
endif()

# ---------------------------------------------------------------------------
# Slang -> SPIR-V Shader Compilation (Wavefront PT + PostProcess)
# ---------------------------------------------------------------------------
set(RAYXEL_SHADER_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
set(RAYXEL_SHADER_OUT_DIR "${CMAKE_BINARY_DIR}/shaders")
set(RAYXEL_SLANG_INCLUDE_DIRS
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/cyndof/shaders"
    "${RAYXEL_SHADER_SRC_DIR}"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/cynnl/shaders/public"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/cynrc/shaders/public"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/cynpg/shaders/public"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/cynvc/shaders/public"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/cyncc/shaders/public"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/cybssrdf/shaders/public"
    "${CMAKE_CURRENT_SOURCE_DIR}/vendor/cynm/shaders/public"
)

set(_rayxel_spv_outputs)
macro(rayxel_add_shader rel_src entry stage rel_out) # then macros to define
    set(_out_path "${RAYXEL_SHADER_OUT_DIR}/${rel_out}")
    rayxel_compile_slang_shader(
        SOURCE "${RAYXEL_SHADER_SRC_DIR}/${rel_src}"
        ENTRY "${entry}"
        STAGE "${stage}"
        OUTPUT "${_out_path}"
        INCLUDE_DIRS ${RAYXEL_SLANG_INCLUDE_DIRS}
        DEFINES ${ARGN}
    )
    list(APPEND _rayxel_spv_outputs "${_out_path}")
endmacro()

rayxel_add_shader("rayxel/lighting/NeuralDeferred.slang" "csNdlGbuffer" "compute" "lighting/NdlGbuffer.cs.spv")
rayxel_add_shader("rayxel/lighting/NeuralDeferred.slang" "csNdlTrack" "compute" "lighting/NdlTrack.cs.spv")
rayxel_add_shader("rayxel/lighting/NeuralDeferred.slang" "csNdlTargets" "compute" "lighting/NdlTargets.cs.spv")
rayxel_add_shader("rayxel/lighting/NeuralDeferred.slang" "csNdlProbes" "compute" "lighting/NdlProbes.cs.spv")
rayxel_add_shader("rayxel/lighting/NeuralDeferred.slang" "csNdlGuide" "compute" "lighting/NdlGuide.cs.spv")
rayxel_add_shader("rayxel/lighting/NeuralDeferred.slang" "csNdlResolve" "compute" "lighting/NdlResolve.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontGenerate.slang"  "csWavefrontGenerate"          "compute"  "wavefront/WavefrontGenerate.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontControl.slang"   "csPrepIntersect"              "compute"  "wavefront/WavefrontPrepIntersect.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontControl.slang"   "csPrepShade"                  "compute"  "wavefront/WavefrontPrepShade.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontControl.slang"   "csPrepShadow"                 "compute"  "wavefront/WavefrontPrepShadow.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontIntersect.slang" "csWavefrontIntersect"         "compute"  "wavefront/WavefrontIntersect.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontShade.slang"     "csWavefrontShadeBackground"   "compute"  "wavefront/WavefrontShadeBackground.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontShade.slang"     "csWavefrontShadeSurface"      "compute"  "wavefront/WavefrontShadeSurface.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontShadePlain.slang" "csWavefrontShadeSurface"     "compute"  "wavefront/WavefrontShadeSurfacePlain.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontShadeNeural.slang" "csWavefrontShadeSurface"    "compute"  "wavefront/WavefrontShadeSurfaceNeural.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontShadeNeuralPlain.slang" "csWavefrontShadeSurface" "compute" "wavefront/WavefrontShadeSurfaceNeuralPlain.cs.spv")
# The same kernels for scenes whose HDRI has bright parts to aim at.
foreach(_variant "" "Plain" "Neural" "NeuralPlain")
    rayxel_add_shader("rayxel/wavefront/WavefrontShade${_variant}.slang" "csWavefrontShadeSurface" "compute"
                      "wavefront/WavefrontShadeSurface${_variant}Sky.cs.spv" RAYXEL_SKY_SAMPLING)
endforeach()
rayxel_add_shader("rayxel/realtime/RestirDiGi.slang"  "csRestirGiInitial"         "compute" "realtime/RestirGiInitialSky.cs.spv"         RAYXEL_SKY_SAMPLING)
rayxel_add_shader("rayxel/realtime/RestirDiGi.slang"  "csRestirGiReuse"           "compute" "realtime/RestirGiReuseSky.cs.spv"           RAYXEL_SKY_SAMPLING)
rayxel_add_shader("rayxel/realtime/RestirPt.slang"    "csRestirPtInitialTemporal" "compute" "realtime/RestirPtInitialTemporalSky.cs.spv" RAYXEL_SKY_SAMPLING)
rayxel_add_shader("rayxel/realtime/RestirPt.slang"    "csRestirPtSpatialResample" "compute" "realtime/RestirPtSpatialResampleSky.cs.spv" RAYXEL_SKY_SAMPLING)
rayxel_add_shader("rayxel/realtime/RestirPtSun.slang" "csRestirPtInitialTemporal" "compute" "realtime/RestirPtSunTemporalSky.cs.spv"     RAYXEL_SKY_SAMPLING)
rayxel_add_shader("rayxel/realtime/RestirPtSun.slang" "csRestirPtSpatialResample" "compute" "realtime/RestirPtSunSpatialSky.cs.spv"      RAYXEL_SKY_SAMPLING)
rayxel_add_shader("rayxel/wavefront/WavefrontShadow.slang"    "csWavefrontShadow"            "compute"  "wavefront/WavefrontShadow.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontNeural.slang"    "csWavefrontPrepNeuralQueries" "compute"  "wavefront/WavefrontPrepNeuralQueries.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontNeural.slang"    "csWavefrontFinalizeTraining"     "compute"  "wavefront/WavefrontFinalizeTraining.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontCaustics.slang"  "csWavefrontTraceCausticPhotons"  "compute"  "wavefront/WavefrontTraceCausticPhotons.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontAccumulate.slang" "csWavefrontAccumulate"          "compute"  "wavefront/WavefrontAccumulate.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontPostAov.slang"   "csWavefrontPackPostAovs"         "compute"  "wavefront/WavefrontPackPostAovs.cs.spv")
rayxel_add_shader("rayxel/wavefront/WavefrontPostAov.slang"   "csWavefrontResolvePostHdr"       "compute"  "wavefront/WavefrontResolvePostHdr.cs.spv")
rayxel_add_shader("rayxel/realtime/RestirDiGi.slang"          "csRestirPrimaryGbuffer"          "compute"  "realtime/RestirPrimaryGbuffer.cs.spv")
rayxel_add_shader("rayxel/realtime/RestirDiGi.slang"          "csRestirDiInitial"               "compute"  "realtime/RestirDiInitial.cs.spv")
rayxel_add_shader("rayxel/realtime/RestirDiGi.slang"          "csRestirDiReuse"                 "compute"  "realtime/RestirDiReuse.cs.spv")
rayxel_add_shader("rayxel/realtime/RestirDiGi.slang"          "csRestirGiInitial"               "compute"  "realtime/RestirGiInitial.cs.spv")
rayxel_add_shader("rayxel/realtime/RestirDiGi.slang"          "csRestirGiReuse"                 "compute"  "realtime/RestirGiReuse.cs.spv")
rayxel_add_shader("rayxel/realtime/RestirPt.slang"            "csRestirPtInitialTemporal"       "compute"  "realtime/RestirPtInitialTemporal.cs.spv")
rayxel_add_shader("rayxel/realtime/RestirPt.slang"            "csRestirPtSpatialResample"       "compute"  "realtime/RestirPtSpatialResample.cs.spv")
rayxel_add_shader("rayxel/realtime/RestirPtSun.slang"         "csRestirPtInitialTemporal"       "compute"  "realtime/RestirPtSunTemporal.cs.spv")
rayxel_add_shader("rayxel/realtime/RestirPtSun.slang"         "csRestirPtSpatialResample"       "compute"  "realtime/RestirPtSunSpatial.cs.spv")
rayxel_add_shader("rayxel/postprocess/DepthOfField.slang"    "csDepthOfField"                  "compute"  "postprocess/DepthOfField.cs.spv")
rayxel_add_shader("rayxel/postprocess/ToneMapResolve.slang"   "csToneMapResolve"                "compute"  "postprocess/ToneMapResolve.cs.spv")
rayxel_add_shader("rayxel/postprocess/PresentBlit.slang"      "vsPresentBlit"                "vertex"   "postprocess/PresentBlit.vs.spv")
rayxel_add_shader("rayxel/postprocess/PresentBlit.slang"      "fsPresentBlit"                "fragment" "postprocess/PresentBlit.fs.spv")

add_custom_target(RayXelShaders ALL DEPENDS ${_rayxel_spv_outputs})

# ---------------------------------------------------------------------------
# Applications: rayxel_cli & rayxel_sandbox
# ---------------------------------------------------------------------------
if(WIN32)
    add_executable(rayxel_worker apps/rayxel_worker/main.cpp)
    target_link_libraries(rayxel_worker PRIVATE RayXel::Core)
    add_dependencies(rayxel_worker RayXelShaders)
    rayxel_apply_warnings(rayxel_worker)
endif()

if(RAYXEL_BUILD_CLI)
    add_executable(rayxel_cli apps/rayxel_cli/main.cpp)
    target_link_libraries(rayxel_cli PRIVATE RayXel::Core CyTexyr::ImageIo)
    add_dependencies(rayxel_cli RayXelShaders)
    rayxel_apply_warnings(rayxel_cli)
endif()

if(RAYXEL_BUILD_SANDBOX)
    add_executable(rayxel_sandbox apps/rayxel_sandbox/main.cpp apps/rayxel_sandbox/StudioScenes.cpp)
    target_link_libraries(rayxel_sandbox PRIVATE RayXel::Core CyTexyr::ImageIo)
    if(WIN32)
        target_link_libraries(rayxel_sandbox PRIVATE user32 gdi32 shell32 shlwapi)
    endif()
    if(NOT RAYXEL_DISTRIBUTION)
        target_compile_definitions(rayxel_sandbox PRIVATE RAYXEL_MODS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/mods")
    endif()
    add_dependencies(rayxel_sandbox RayXelShaders)
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/Documentation/Documentation.html")
        add_custom_target(RayXelManual
            COMMAND ${CMAKE_COMMAND} -E copy_directory
                    "${CMAKE_CURRENT_SOURCE_DIR}/Documentation" "${CMAKE_CURRENT_BINARY_DIR}/Documentation"
            VERBATIM)
        add_dependencies(rayxel_sandbox RayXelManual)
    endif()
    rayxel_apply_warnings(rayxel_sandbox)
endif()

# ---------------------------------------------------------------------------
# Headless GPU Regression Tests
# ---------------------------------------------------------------------------
if(RAYXEL_BUILD_TESTS)
    add_executable(rayxel_gpu_tests tests/test_wavefront_gpu.cpp)
    target_link_libraries(rayxel_gpu_tests PRIVATE RayXel::Core CyTexyr::ImageIo cynm::core)
    target_compile_definitions(rayxel_gpu_tests PRIVATE RAYXEL_MODELS_DIR="${CMAKE_CURRENT_SOURCE_DIR}/models")
    target_include_directories(rayxel_gpu_tests SYSTEM PRIVATE vendor/cytexyr/third_party/tinyexr)
    add_dependencies(rayxel_gpu_tests RayXelShaders)
    rayxel_apply_warnings(rayxel_gpu_tests)
    add_test(NAME RayXel.RenderModes COMMAND rayxel_gpu_tests --modes-only)
    add_test(NAME RayXel.WavefrontGpuAndCApi
             COMMAND rayxel_gpu_tests "${RAYXEL_SHADER_OUT_DIR}")
    set_tests_properties(RayXel.WavefrontGpuAndCApi PROPERTIES SKIP_RETURN_CODE 77)
    foreach(_part RANGE 6) # the suite above only runs part 1
        add_test(NAME RayXel.Hdri${_part} COMMAND rayxel_gpu_tests "${RAYXEL_SHADER_OUT_DIR}" --sky ${_part})
        set_tests_properties(RayXel.Hdri${_part} PROPERTIES SKIP_RETURN_CODE 77)
    endforeach()
endif()

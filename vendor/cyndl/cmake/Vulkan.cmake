if(COMMAND cynnl_resolve_slangc)
    cynnl_resolve_slangc()
elseif(NOT CYNNL_SLANGC)
    find_program(CYNNL_SLANGC slangc REQUIRED)
endif()
set(CYNDL_SPIRV_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/spirv" CACHE PATH "CyNDL SPIR-V")
file(MAKE_DIRECTORY "${CYNDL_SPIRV_OUTPUT_DIR}")
add_library(cyndl_vk STATIC src/vk.cpp src/quality_vk.cpp)
add_library(cyndl::vk ALIAS cyndl_vk)
target_link_libraries(cyndl_vk PUBLIC cyndl::core cynnl::vk)
if(TARGET cynnl::vk_headless)
    target_sources(cyndl_bake PRIVATE src/gpu_bake.cpp)
    target_link_libraries(cyndl_bake PUBLIC cyndl::vk cynnl::vk_headless)
    target_compile_definitions(cyndl_bake PRIVATE CYNDL_HAS_VULKAN=1 CYNNL_BIN_DIR="${CYNNL_SPIRV_OUTPUT_DIR}")
else()
    message(STATUS "CyNNL package has no vk_headless. GPU tools need a CyNNL source checkout. cyndl::vk is available.")
endif()
target_compile_definitions(cyndl_vk PRIVATE CYNDL_BIN_DIR="${CYNDL_SPIRV_OUTPUT_DIR}")
set(programs PackGbufferInputs PrepareOnlineTrainSamples BilateralUpsampleAndCompose
    GenerateGBuffer TraceSamples GroundTruth InlineFp16 InlineCoopVec
    QualitySelect QualityPrepare QualityGradient QualityPack QualityResolve QualityResidual QualityFilter
    QualityGather QualityMark QualityCollect QualitySmooth QualityGate QualityCorrect)
set(src "${CMAKE_CURRENT_SOURCE_DIR}/shaders")
foreach(entry IN LISTS programs)
    set(file "${CYNDL_SPIRV_OUTPUT_DIR}/${entry}.spv")
    set(caps "")
    set(source "${src}/passes.slang")
    if(entry MATCHES "^Quality")
        set(source "${src}/quality.slang")
    endif()
    if(entry STREQUAL InlineCoopVec)
        set(caps -capability spvCooperativeVectorNV -DCYNDL_COOP=1)
    endif()
    add_custom_command(OUTPUT "${file}"
        COMMAND "${CYNNL_SLANGC}" "${source}" -entry ${entry} -stage compute
            -target spirv -profile spirv_1_6 -fvk-use-scalar-layout -fvk-use-entrypoint-name
            -I "${CYNNL_PUBLIC_SLANG_DIR}" -I "${src}/public" -DPASS_${entry}=1 ${caps} -o "${file}"
        DEPENDS "${source}" "${src}/shared.h" "${src}/scene.h" "${src}/quality.h"
                "${src}/public/cyndl.slang" ${CYNNL_PUBLIC_SLANG_DEPS}
        VERBATIM)
    list(APPEND binaries "${file}")
endforeach()
add_custom_target(cyndl-shaders DEPENDS ${binaries})
add_dependencies(cyndl_vk cyndl-shaders)
if(CYNDL_EMBED_SPIRV)
    set(header "${CMAKE_CURRENT_BINARY_DIR}/cyndl_spv.hpp")
    add_custom_command(OUTPUT "${header}" COMMAND "${CMAKE_COMMAND}"
        "-Dfiles=${binaries}" "-Dheader=${header}" -P "${CMAKE_CURRENT_LIST_DIR}/Embed.cmake"
        DEPENDS ${binaries} "${CMAKE_CURRENT_LIST_DIR}/Embed.cmake" VERBATIM)
    target_sources(cyndl_vk PRIVATE "${header}")
    target_include_directories(cyndl_vk PRIVATE "${CMAKE_CURRENT_BINARY_DIR}")
    target_compile_definitions(cyndl_vk PRIVATE CYNDL_EMBEDDED=1)
endif()

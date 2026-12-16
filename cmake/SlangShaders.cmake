# RayXel Slang shader compilation toolchain (offline .slang -> .spv + optional libslang discovery)

set(RAYXEL_SLANG_DIR "" CACHE PATH "Path to Slang SDK root directory (containing bin/slangc)")

set(_rayxel_slang_hints)
if(RAYXEL_SLANG_DIR)
    list(APPEND _rayxel_slang_hints "${RAYXEL_SLANG_DIR}/bin" "${RAYXEL_SLANG_DIR}")
endif()
if(DEFINED ENV{RAYXEL_SLANG_DIR} AND NOT "$ENV{RAYXEL_SLANG_DIR}" STREQUAL "")
    list(APPEND _rayxel_slang_hints "$ENV{RAYXEL_SLANG_DIR}/bin" "$ENV{RAYXEL_SLANG_DIR}")
endif()
if(DEFINED ENV{SLANG_DIR} AND NOT "$ENV{SLANG_DIR}" STREQUAL "")
    list(APPEND _rayxel_slang_hints "$ENV{SLANG_DIR}/bin" "$ENV{SLANG_DIR}")
endif()
if(DEFINED ENV{VULKAN_SDK} AND NOT "$ENV{VULKAN_SDK}" STREQUAL "")
    list(APPEND _rayxel_slang_hints "$ENV{VULKAN_SDK}/Bin" "$ENV{VULKAN_SDK}/bin")
endif()

find_program(RAYXEL_SLANGC_EXECUTABLE
    NAMES slangc slangc.exe
    HINTS ${_rayxel_slang_hints}
)

if(RAYXEL_SLANGC_EXECUTABLE)
    set(RAYXEL_HAS_SLANGC TRUE)
    message(STATUS "RayXel: Found Slang compiler: ${RAYXEL_SLANGC_EXECUTABLE}")
else()
    set(RAYXEL_HAS_SLANGC FALSE)
    message(FATAL_ERROR "RayXel: slangc not found! Set RAYXEL_SLANG_DIR or SLANG_DIR or put slangc on PATH.")
endif()

# Shared slangc compilation flags (mirrors ShaderSystem runtime compilation if enabled)
set(RAYXEL_SLANGC_COMMON_FLAGS
    -target spirv
    -profile spirv_1_6
    -emit-spirv-directly
    -Wno-41012
    -Wno-39001
)
set(RAYXEL_SLANGC_LAYOUT_FLAGS
    -fvk-use-entrypoint-name
    -fvk-use-scalar-layout
)

function(rayxel_compile_slang_shader)
    cmake_parse_arguments(ARG
        ""
        "SOURCE;ENTRY;STAGE;OUTPUT"
        "INCLUDE_DIRS;DEFINES;DEPENDS;CAPABILITIES"
        ${ARGN}
    )

    if(NOT ARG_SOURCE OR NOT ARG_ENTRY OR NOT ARG_STAGE OR NOT ARG_OUTPUT)
        message(FATAL_ERROR "rayxel_compile_slang_shader requires SOURCE, ENTRY, STAGE, and OUTPUT")
    endif()

    set(_known_stages compute vertex fragment pixel geometry hull domain mesh amplification task
        raygeneration closesthit anyhit miss intersection callable)
    if(NOT ARG_STAGE IN_LIST _known_stages)
        message(FATAL_ERROR "rayxel_compile_slang_shader: unknown STAGE '${ARG_STAGE}' for ${ARG_SOURCE}")
    endif()

    get_filename_component(_out_dir "${ARG_OUTPUT}" DIRECTORY)
    set(_slang_args
        "${ARG_SOURCE}"
        ${RAYXEL_SLANGC_COMMON_FLAGS}
        -entry "${ARG_ENTRY}"
        -stage "${ARG_STAGE}"
        ${RAYXEL_SLANGC_LAYOUT_FLAGS}
    )

    foreach(_cap IN LISTS ARG_CAPABILITIES)
        list(APPEND _slang_args -capability "${_cap}")
    endforeach()
    foreach(_inc IN LISTS ARG_INCLUDE_DIRS)
        list(APPEND _slang_args -I "${_inc}")
    endforeach()
    foreach(_def IN LISTS ARG_DEFINES)
        list(APPEND _slang_args -D "${_def}")
    endforeach()

    set(_depfile_path "${ARG_OUTPUT}.d")
    list(APPEND _slang_args -depfile "${_depfile_path}")
    list(APPEND _slang_args -o "${ARG_OUTPUT}")

    add_custom_command(
        OUTPUT "${ARG_OUTPUT}"
        COMMAND ${CMAKE_COMMAND} -E make_directory "${_out_dir}"
        COMMAND "${RAYXEL_SLANGC_EXECUTABLE}" ${_slang_args}
        DEPENDS "${ARG_SOURCE}" ${ARG_DEPENDS}
        DEPFILE "${_depfile_path}"
        COMMENT "Slang [${ARG_ENTRY}:${ARG_STAGE}] -> ${ARG_OUTPUT}"
        VERBATIM
    )
endfunction()

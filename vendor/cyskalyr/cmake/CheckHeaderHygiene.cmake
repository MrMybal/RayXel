# Fails if a public CySkalyr header includes an operating-system header, or includes a compiler
# intrinsics header from anywhere but include/cyskalyr/simd/ (the dedicated SIMD layer).
# Usage: cmake -DCYSKALYR_INCLUDE_DIR=<repo>/include -P CheckHeaderHygiene.cmake
if(NOT CYSKALYR_INCLUDE_DIR)
    message(FATAL_ERROR "CYSKALYR_INCLUDE_DIR is required")
endif()

set(_forbidden_everywhere
    "windows\.h" "winnt\.h" "windef\.h" "winbase\.h" "winsock2?\.h" "ws2tcpip\.h" "processthreadsapi\.h"
    "synchapi\.h" "cpuid\.h"
    "unistd\.h" "pthread\.h" "dlfcn\.h" "fcntl\.h" "sched\.h" "signal\.h" "sys/[a-z_]+\.h"
    "mach/[a-z_]+\.h" "android/[a-z_]+\.h" "dispatch/dispatch\.h" "TargetConditionals\.h")
set(_intrinsics
    "intrin\.h" "[a-z0-9]+intrin\.h" "arm_neon\.h" "arm_sve\.h" "arm64_neon\.h")

file(GLOB_RECURSE _headers "${CYSKALYR_INCLUDE_DIR}/cyskalyr/*.h")
set(_violations 0)
set(_simd_headers 0)
foreach(_header IN LISTS _headers)
    file(RELATIVE_PATH _relative "${CYSKALYR_INCLUDE_DIR}/cyskalyr" "${_header}")
    set(_patterns ${_forbidden_everywhere})
    if(_relative MATCHES "^simd/")
        math(EXPR _simd_headers "${_simd_headers} + 1")
    else()
        list(APPEND _patterns ${_intrinsics})
    endif()
    file(STRINGS "${_header}" _includes REGEX "^[ \t]*#[ \t]*include[ \t]*[<\"]")
    foreach(_line IN LISTS _includes)
        foreach(_pattern IN LISTS _patterns)
            if(_line MATCHES "[<\"/]${_pattern}[>\"]")
                message(SEND_ERROR "Forbidden include in ${_header}: ${_line}")
                math(EXPR _violations "${_violations} + 1")
            endif()
        endforeach()
    endforeach()
endforeach()

list(LENGTH _headers _count)
if(_violations GREATER 0)
    message(FATAL_ERROR "${_violations} forbidden include(s) found in public headers")
endif()
message(STATUS "Header hygiene OK: ${_count} public headers (${_simd_headers} in simd/), no OS header, intrinsics confined to simd/")

# Fails if a public CySokl header includes an operating-system header.
# Usage: cmake -DCYSOKL_INCLUDE_DIR=<repo>/include -P CheckHeaderHygiene.cmake
if(NOT CYSOKL_INCLUDE_DIR)
    message(FATAL_ERROR "CYSOKL_INCLUDE_DIR is required")
endif()

set(_forbidden
    "windows\.h" "winnt\.h" "windef\.h" "winbase\.h" "winsock2?\.h" "ws2tcpip\.h" "processthreadsapi\.h"
    "synchapi\.h" "intrin\.h" "immintrin\.h" "x86intrin\.h" "arm_neon\.h" "cpuid\.h"
    "unistd\.h" "pthread\.h" "dlfcn\.h" "fcntl\.h" "sched\.h" "signal\.h" "sys/[a-z_]+\.h"
    "mach/[a-z_]+\.h" "android/[a-z_]+\.h" "dispatch/dispatch\.h" "TargetConditionals\.h")

file(GLOB_RECURSE _headers "${CYSOKL_INCLUDE_DIR}/cysokl/*.h")
set(_violations 0)
foreach(_header IN LISTS _headers)
    file(STRINGS "${_header}" _includes REGEX "^[ \t]*#[ \t]*include[ \t]*[<\"]")
    foreach(_line IN LISTS _includes)
        foreach(_pattern IN LISTS _forbidden)
            if(_line MATCHES "[<\"/]${_pattern}[>\"]")
                message(SEND_ERROR "OS header leak in ${_header}: ${_line}")
                math(EXPR _violations "${_violations} + 1")
            endif()
        endforeach()
    endforeach()
endforeach()

list(LENGTH _headers _count)
if(_violations GREATER 0)
    message(FATAL_ERROR "${_violations} forbidden include(s) found in public headers")
endif()
message(STATUS "Header hygiene OK: ${_count} public headers, no OS header included")

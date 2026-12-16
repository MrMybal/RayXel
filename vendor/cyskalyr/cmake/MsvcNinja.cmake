# Keep Ninja's localized /showIncludes prefix in the compiler's UTF-8 encoding.
# Copyright (c) 2026 MrMybal CyberAlien - MIT License
if(MSVC AND CMAKE_GENERATOR MATCHES "Ninja")
    string(ASCII 194 160 _cyskalyr_nbsp)
    string(ASCII 226 148 172 195 161 _cyskalyr_oem_nbsp)
    string(REPLACE "${_cyskalyr_oem_nbsp}" "${_cyskalyr_nbsp}"
        CMAKE_CXX_CL_SHOWINCLUDES_PREFIX "${CMAKE_CXX_CL_SHOWINCLUDES_PREFIX}")
    string(REGEX REPLACE " +$" " " CMAKE_CXX_CL_SHOWINCLUDES_PREFIX "${CMAKE_CXX_CL_SHOWINCLUDES_PREFIX}")
    set(CMAKE_CL_SHOWINCLUDES_PREFIX "${CMAKE_CXX_CL_SHOWINCLUDES_PREFIX}")
endif()

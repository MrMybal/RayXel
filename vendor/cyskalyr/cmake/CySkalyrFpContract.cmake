# CySkalyr - CySkalyrFpContract.cmake
# The option that stops the CONSUMER's compiler from fusing a * b + c into an FMA in the inline
# functions of the public headers. Used twice: by CMakeLists.txt for the build tree, and by the
# installed CySkalyrConfig.cmake, in the consumer's project, for the installed package.
#
# The spelling depends on the consumer's compiler driver, not on CySkalyr's: GCC, AppleClang and
# clang++ take -ffp-contract=off; clang-cl ignores it ("unknown argument ignored") and needs
# /clang:-ffp-contract=off; MSVC does not contract under /fp:precise and gets nothing. So it must
# not be decided when CySkalyr is configured (CySkalyr 0.10.0 exported ${MSVC} of its own build).
#
# Copyright (c) 2026 MrMybal CyberAlien - MIT License
include_guard(GLOBAL)

# Sets <out> to the generator expressions of the option, for the compiler that will compile each
# consumer target.
function(cyskalyr_fp_contract_options out)
    if(CMAKE_VERSION VERSION_GREATER_EQUAL 3.30)
        # Decided per target when the build system is generated.
        set(msvc_driver "$<CXX_COMPILER_FRONTEND_VARIANT:MSVC>")
    elseif(CMAKE_CXX_COMPILER_FRONTEND_VARIANT STREQUAL "MSVC")
        # Older CMake: the C++ compiler of the project that includes this file.
        set(msvc_driver 1)
    else()
        set(msvc_driver 0)
    endif()
    set(${out}
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:GNU,AppleClang>>:-ffp-contract=off>"
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang>,$<NOT:${msvc_driver}>>:-ffp-contract=off>"
        "$<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:Clang>,${msvc_driver}>:/clang:-ffp-contract=off>"
        PARENT_SCOPE)
endfunction()

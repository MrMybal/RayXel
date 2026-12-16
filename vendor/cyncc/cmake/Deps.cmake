# Third-party dependencies of CyNCC (strictly MIT, zero downloads).
#   doctest::doctest (tests only): reused if already defined, else third_party/doctest/doctest.h.

if(CYNCC_BUILD_TESTS AND NOT TARGET doctest::doctest)
    set(CYNCC_DOCTEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/doctest" CACHE PATH
        "Directory containing doctest.h (default: CyNCC's third_party/doctest)")
    if(NOT EXISTS "${CYNCC_DOCTEST_DIR}/doctest.h")
        message(FATAL_ERROR "CyNCC: ${CYNCC_DOCTEST_DIR}/doctest.h not found (CYNCC_DOCTEST_DIR)")
    endif()
    add_library(cyncc_doctest INTERFACE)
    cmake_path(GET CYNCC_DOCTEST_DIR FILENAME _cyncc_doctest_leaf)
    if(_cyncc_doctest_leaf STREQUAL "doctest")
        cmake_path(GET CYNCC_DOCTEST_DIR PARENT_PATH _cyncc_doctest_inc)
    else()
        set(_cyncc_doctest_inc "${PROJECT_BINARY_DIR}/cyncc_doctest_include")
        file(MAKE_DIRECTORY "${_cyncc_doctest_inc}/doctest")
        file(CONFIGURE OUTPUT "${_cyncc_doctest_inc}/doctest/doctest.h"
            CONTENT "#include \"${CYNCC_DOCTEST_DIR}/doctest.h\"\n")
    endif()
    target_include_directories(cyncc_doctest SYSTEM INTERFACE "${_cyncc_doctest_inc}")
    add_library(doctest::doctest ALIAS cyncc_doctest)
endif()

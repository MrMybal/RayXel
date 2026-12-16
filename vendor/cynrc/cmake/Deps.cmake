# Third-party dependencies of CyNRC. Nothing is downloaded: FETCHCONTENT_FULLY_DISCONNECTED=ON works.
#
#   doctest::doctest (tests only): reused when the parent project or CyNNL already defines it,
#   otherwise CyNRC's copy in third_party/doctest (2.4.11, MIT, licenses/doctest-MIT.txt), included as
#   <doctest/doctest.h>. CYNRC_DOCTEST_DIR points to another directory containing doctest.h.

if(CYNRC_BUILD_TESTS AND NOT TARGET doctest::doctest)
    set(CYNRC_DOCTEST_DIR "${CMAKE_CURRENT_SOURCE_DIR}/third_party/doctest" CACHE PATH
        "Directory containing doctest.h (default: CyNRC's third_party/doctest)")
    if(NOT EXISTS "${CYNRC_DOCTEST_DIR}/doctest.h")
        message(FATAL_ERROR "CyNRC: ${CYNRC_DOCTEST_DIR}/doctest.h not found (CYNRC_DOCTEST_DIR)")
    endif()
    add_library(cynrc_doctest INTERFACE)
    cmake_path(GET CYNRC_DOCTEST_DIR FILENAME _cynrc_doctest_leaf)
    if(_cynrc_doctest_leaf STREQUAL "doctest")
        cmake_path(GET CYNRC_DOCTEST_DIR PARENT_PATH _cynrc_doctest_inc)
    else()
        set(_cynrc_doctest_inc "${PROJECT_BINARY_DIR}/cynrc_doctest_include")
        file(MAKE_DIRECTORY "${_cynrc_doctest_inc}/doctest")
        file(CONFIGURE OUTPUT "${_cynrc_doctest_inc}/doctest/doctest.h"
            CONTENT "#include \"${CYNRC_DOCTEST_DIR}/doctest.h\"\n")
    endif()
    target_include_directories(cynrc_doctest SYSTEM INTERFACE "${_cynrc_doctest_inc}")
    add_library(doctest::doctest ALIAS cynrc_doctest)
endif()

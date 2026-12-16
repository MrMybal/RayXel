# Optional instrumentation. The default C++ build never resolves or downloads an SDK.
if(NOT CYSOKL_TRACE)
    return()
endif()

if(NOT TARGET CyInsightLib::CyInsightLib)
    find_package(CyInsightLib 0.1.1 CONFIG QUIET)
endif()
if(NOT TARGET CyInsightLib::CyInsightLib)
    if(NOT CYSOKL_TRACE_FETCH)
        message(FATAL_ERROR "CYSOKL_TRACE requires a shared CyInsightLib package or a parent-provided CyInsightLib::CyInsightLib target. Set CMAKE_PREFIX_PATH or enable CYSOKL_TRACE_FETCH.")
    endif()
    include(FetchContent)
    FetchContent_Declare(CyInsightLib
        GIT_REPOSITORY https://github.com/MrMybal/CyInsightLib.git
        GIT_TAG v0.1.1
        GIT_SUBMODULES "")
    # Function scope keeps the dependency's choices out of the parent application's options.
    function(cysokl_provide_trace_runtime)
        if(MSVC)
            # The host removes /EHsc globally to test its own exception-free API.
            # The SDK collector uses exceptions internally; retain its normal C++ mode.
            string(APPEND CMAKE_CXX_FLAGS " /EHsc")
        endif()
        set(BUILD_SHARED_LIBS ON)
        set(CYINSIGHTLIB_ENABLED ON)
        set(CYINSIGHTLIB_BUILD_TESTS OFF)
        set(CYINSIGHTLIB_BUILD_EXAMPLE OFF)
        set(CYINSIGHTLIB_BUILD_BENCHMARK OFF)
        set(CYINSIGHTLIB_INSTALL ${CYSOKL_INSTALL})
        FetchContent_MakeAvailable(CyInsightLib)
    endfunction()
    cysokl_provide_trace_runtime()
endif()

if(NOT TARGET CyInsightLib::Headers)
    message(FATAL_ERROR "CyInsightLib must provide CyInsightLib::Headers; use the documented integration revision or a compatible package.")
endif()
get_target_property(_cysokl_trace_type CyInsightLib::CyInsightLib TYPE)
if(NOT _cysokl_trace_type STREQUAL "SHARED_LIBRARY")
    message(FATAL_ERROR "CySokl tracing requires one shared CyInsightLib runtime. Build CyInsightLib with BUILD_SHARED_LIBS=ON to share the application's session across DLLs/plugins.")
endif()

# A host may provide the shared target before adding CyTexyr. No dependency is
# configured or downloaded in a normal (CYTEXYR_TRACE=OFF) build.
if(CYTEXYR_TRACE AND NOT TARGET CyInsightLib::CyInsightLib)
    # EXACT: CyInsightLib promises no binary compatibility between versions, and every
    # instrumented module must use the same headers as the shared runtime.
    find_package(CyInsightLib 0.1.1 EXACT CONFIG QUIET)
    if(NOT TARGET CyInsightLib::CyInsightLib)
        include(FetchContent)
        FetchContent_Declare(CyInsightLib
            GIT_REPOSITORY https://github.com/MrMybal/CyInsightLib.git
            GIT_TAG bc844721f2c1be0d037cc506be4f7d0d921329a4 # v0.1.1
            GIT_SUBMODULES "")
        function(cytexyr_provide_insight)
            set(BUILD_SHARED_LIBS ON)
            set(CYINSIGHTLIB_ENABLED ON)
            set(CYINSIGHTLIB_BUILD_TESTS OFF)
            set(CYINSIGHTLIB_BUILD_EXAMPLE OFF)
            set(CYINSIGHTLIB_BUILD_BENCHMARK OFF)
            # Instrumented static archives also need this package after installation.
            set(CYINSIGHTLIB_INSTALL ON)
            FetchContent_MakeAvailable(CyInsightLib)
        endfunction()
        cytexyr_provide_insight()
    endif()
endif()

# An installed dependency may live under another prefix. Deploy the shared binary
# for the installed CLI as well; package consumers still resolve its CMake package.
if(CYTEXYR_TRACE AND CYTEXYR_BUILD_CLI)
    get_target_property(cytexyr_insight_imported CyInsightLib::CyInsightLib IMPORTED)
    get_target_property(cytexyr_insight_type CyInsightLib::CyInsightLib TYPE)
    if(cytexyr_insight_imported AND cytexyr_insight_type STREQUAL "SHARED_LIBRARY")
        if(WIN32)
            install(FILES $<TARGET_FILE:CyInsightLib::CyInsightLib> DESTINATION ${CMAKE_INSTALL_BINDIR})
        else()
            install(FILES $<TARGET_FILE:CyInsightLib::CyInsightLib> DESTINATION ${CMAKE_INSTALL_LIBDIR})
        endif()
    endif()
endif()

function(cytexyr_instrument target_name)
    target_compile_definitions(${target_name} PRIVATE CYTEXYR_TRACE=$<BOOL:${CYTEXYR_TRACE}>)
    if(CYTEXYR_TRACE)
        target_link_libraries(${target_name} PRIVATE CyInsightLib::CyInsightLib)
    endif()
endfunction()

function(cytexyr_deploy_trace_runtime target_name)
    if(CYTEXYR_TRACE)
        get_target_property(cytexyr_insight_type CyInsightLib::CyInsightLib TYPE)
        if(cytexyr_insight_type STREQUAL "SHARED_LIBRARY")
            if(WIN32)
                add_custom_command(TARGET ${target_name} POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_if_different
                        $<TARGET_FILE:CyInsightLib::CyInsightLib>
                        $<TARGET_FILE_DIR:${target_name}>
                    VERBATIM)
            elseif(APPLE)
                set_property(TARGET ${target_name} APPEND PROPERTY INSTALL_RPATH "@loader_path/../${CMAKE_INSTALL_LIBDIR}")
            elseif(UNIX AND NOT ANDROID)
                set_property(TARGET ${target_name} APPEND PROPERTY INSTALL_RPATH "$ORIGIN/../${CMAKE_INSTALL_LIBDIR}")
            endif()
        endif()
    endif()
endfunction()

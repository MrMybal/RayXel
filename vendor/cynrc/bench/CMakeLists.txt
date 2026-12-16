add_executable(cynrc-bench
    main.cpp
    "${PROJECT_SOURCE_DIR}/tests/vulkan/vk_test_harness.cpp"
)

target_include_directories(cynrc-bench
    PRIVATE
        "${PROJECT_SOURCE_DIR}/tests/vulkan"
)

target_link_libraries(cynrc-bench
    PRIVATE
        cynrc::cornell_vk
        cynnl::vk_headless
)

cynrc_configure_target(cynrc-bench)
target_compile_definitions(cynrc-bench PRIVATE "CYNRC_TEST_SPIRV_DIR=\"${CYNRC_SPIRV_OUTPUT_DIR}\"")
add_dependencies(cynrc-bench cynrc_spirv)

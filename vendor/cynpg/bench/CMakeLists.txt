add_executable(cynpg-bench main.cpp)
target_link_libraries(cynpg-bench PRIVATE cynpg::core)
cynpg_configure(cynpg-bench)
if(CYNPG_ENABLE_VULKAN)
    target_sources(cynpg-bench PRIVATE vulkan.cpp ../tests/vulkan/host.cpp)
    add_dependencies(cynpg-bench cynpg_test_spirv)
    target_link_libraries(cynpg-bench PRIVATE cynpg::vk)
    target_include_directories(cynpg-bench PRIVATE ../tests/vulkan ../src/vk)
    target_compile_definitions(cynpg-bench PRIVATE CYNPG_HAS_VULKAN=1
        CYNPG_TEST_SPIRV_DIR="${CYNPG_TEST_SPIRV_OUTPUT_DIR}"
        CYNPG_SPIRV_DIR="${CYNPG_SPIRV_OUTPUT_DIR}"
        CYNNL_SPIRV_DIR="${CYNNL_SPIRV_OUTPUT_DIR}")
endif()

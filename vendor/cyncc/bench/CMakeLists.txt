add_executable(cyncc-bench
    main.cpp
)
target_link_libraries(cyncc-bench PRIVATE
    cyncc::vk
    cynnl::vk_headless
)
cyncc_configure_target(cyncc-bench)

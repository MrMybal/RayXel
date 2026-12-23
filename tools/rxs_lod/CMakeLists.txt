cmake_minimum_required(VERSION 3.20)
project(RayXelLod LANGUAGES CXX)
set(MESHOPTIMIZER_DIR "" CACHE PATH "Directory containing meshoptimizer src/ and LICENSE.md")
add_executable(rayxel_lod main.cpp
    "${MESHOPTIMIZER_DIR}/src/simplifier.cpp"
    "${MESHOPTIMIZER_DIR}/src/allocator.cpp"
    "${MESHOPTIMIZER_DIR}/src/vfetchoptimizer.cpp")
target_compile_features(rayxel_lod PRIVATE cxx_std_20)
target_include_directories(rayxel_lod PRIVATE ../../include ../../apps "${MESHOPTIMIZER_DIR}/src")
if(MSVC)
    target_compile_options(rayxel_lod PRIVATE /EHsc)
endif()

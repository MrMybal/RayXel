# Linux with Clang + libstdc++ (the system default C++ library).
#   cmake -S . -B build/clang -G Ninja -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/linux-clang.cmake
set(CMAKE_CXX_COMPILER clang++)

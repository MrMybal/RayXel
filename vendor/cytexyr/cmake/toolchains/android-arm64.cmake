# Android ARM64 (arm64-v8a) NDK toolchain wrapper for CyTexyr.
# Usage: -DCMAKE_TOOLCHAIN_FILE=cmake/toolchains/android-arm64.cmake -DANDROID_NDK_HOME=<ndk>
if(NOT DEFINED ANDROID_NDK_HOME AND DEFINED ENV{ANDROID_NDK_HOME})
    set(ANDROID_NDK_HOME "$ENV{ANDROID_NDK_HOME}")
endif()

if(NOT ANDROID_NDK_HOME)
    message(FATAL_ERROR "Set ANDROID_NDK_HOME to your Android NDK installation path.")
endif()

# try_compile() projects re-read this toolchain: forward the NDK location to them.
set(ENV{ANDROID_NDK_HOME} "${ANDROID_NDK_HOME}")
list(APPEND CMAKE_TRY_COMPILE_PLATFORM_VARIABLES ANDROID_NDK_HOME)

set(ANDROID_ABI "arm64-v8a" CACHE STRING "Android ABI")
set(ANDROID_PLATFORM "android-26" CACHE STRING "Android API level")
set(ANDROID_STL "c++_static" CACHE STRING "Android C++ STL")

include("${ANDROID_NDK_HOME}/build/cmake/android.toolchain.cmake")
